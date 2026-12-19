"""Benchmark diffusion grasp-sampling throughput (JIT steady-state).

Measures the Annealed Langevin SE(3) sampler under realistic inference
conditions: loads the converted weights, conditions on a (synthetic or
provided) object point cloud, and times grasp generation across batch sizes.

Each measurement runs a WARMUP phase first (triggers XLA compilation and warms
the device), then reports only the JIT'd steady-state timings. Sampling speed
depends on shapes, not point-cloud content, so a synthetic cloud is the default.

Run from the repo root:
    python scripts/benchmark_sampling.py
    python scripts/benchmark_sampling.py --n-grasps 1 20 100 --warmup 3 --repeats 20
    python scripts/benchmark_sampling.py --sampler-cfg configs/sample.yml
"""
import argparse
import os
import sys
import time
import statistics

# Silence XLA's Triton GEMM autotuner ERROR-level chatter (benign candidate-tiling
# logs emitted during compilation). Must be set before JAX/XLA initializes.
# Override by exporting TF_CPP_MIN_LOG_LEVEL yourself (0=all ... 3=fatal-only).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp
import yaml
from flax import nnx

from lib_nn.meta_modules import MetaSE3DiffField
from lib_nn.langevin_dynamics import AnnLangDynSE3
from scripts.jax_inference import load_weights

CONFIG_PATH = "configs/train.yml"
JAX_WEIGHTS = "runs-dir/jax_weights/ae_ckpt_best_jax.npz"

# Backend registry: name -> (config yml, weights npz). The baseline uses the VNN
# encoder; vsigd_* use the ported ConvPointnet+BetaVAE (VAE) encoder.
BACKENDS = {
    "baseline": ("configs/train.yml", "runs-dir/jax_weights/ae_ckpt_best_jax.npz"),
    "vsigd_full": ("configs/vsigd_full.yml", "runs-dir/jax_weights/vsigd_full_jax.npz"),
    "vsigd_partial": ("configs/vsigd_partial.yml", "runs-dir/jax_weights/vsigd_partial_jax.npz"),
}


def _fab_dom_params(pc_b):
    """Fabricated mesh-normalization params for a centred, data_scale'd cloud.

    Throughput is shape- not value-dependent, so identity-ish domain params are
    fine here. Real conditioning (with true per-object params) is exercised by
    scripts/benchmark_quality.py.
    """
    return {
        "pc_surf_mean": jnp.zeros((1, 3)),
        "mesh_load_scale": jnp.array([8.0]),
        "norm_center": jnp.zeros((1, 3)),
        "norm_scale": jnp.array([1.0]),
        "data_scale": jnp.array([8.0]),
    }


def build_backend(name, samp_kwargs, pc):
    """Build a backend model and its conditioning. Returns (model, pc_b, sample_ds)."""
    from scripts.jax_inference_vsigd import build_vsigd

    cfg_path, weights = BACKENDS[name]
    pc_b = jnp.asarray(pc[None])
    if name == "baseline":
        cfg = yaml.safe_load(open(cfg_path))
        model = MetaSE3DiffField(net_cfg=cfg["model"]["network"], samp_cfg=samp_kwargs, rngs=nnx.Rngs(0))
        load_weights(model, weights)
        model.precompute_pc_feats(pc_b)
        ds = {"pc_surf": jnp.asarray(pc)}
        return model, pc_b, ds

    model, _ = build_vsigd(cfg_path, weights, samp_cfg=samp_kwargs)
    dom = _fab_dom_params(pc_b)
    model.set_dom_params(dom)
    model.precompute_pc_feats(pc_b, vae_key=None)
    ds = {"pc_surf": jnp.asarray(pc), **{k: v[0] if v.ndim else v for k, v in dom.items()}}
    return model, pc_b, ds


def _subsample(pc, n_pts):
    if pc.shape[0] >= n_pts:
        idx = np.random.default_rng(0).choice(pc.shape[0], n_pts, replace=False)
        pc = pc[idx]
    return pc.astype(np.float32)


def _load_file(path, n_pts):
    """Load a point cloud from .npy/.ply."""
    if path.endswith(".npy"):
        pc = np.load(path).astype(np.float32)
    elif path.endswith(".ply"):
        import open3d as o3d

        pc = np.asarray(o3d.io.read_point_cloud(path).points, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported point-cloud format: {path}")
    return _subsample(pc, n_pts)


def _load_object(data_dir, object_name, n_pts, data_scale):
    """Load a named object's presampled surface cloud, conditioned like training.

    Mirrors the dataset/visualize path: a cloud from
    ``<data_dir>/mesh_sampled_pc/<object>/`` subsampled to ``n_pts``, scaled to
    model units by ``data_scale`` and mean-centred.
    """
    import glob

    obj_dir = os.path.join(data_dir, "mesh_sampled_pc", object_name)
    files = sorted(glob.glob(os.path.join(obj_dir, "*.npy")))
    if not files:
        raise FileNotFoundError(f"No presampled .npy clouds under {obj_dir}")
    pc = _subsample(np.load(files[0]), n_pts)
    pc = pc * data_scale
    pc = pc - pc.mean(axis=0)
    return pc


def resolve_point_cloud(args, cfg):
    """Return (pc[n_pts,3], source_description) per CLI precedence."""
    n_pts = args.n_pts
    data_scale = cfg["data"]["dataset"]["data_scale"]
    data_dir = cfg["data"]["dataset"]["data_dir"]

    if args.pointcloud is not None:
        return _load_file(args.pointcloud, n_pts), f"file:{args.pointcloud}"
    if args.synthetic:
        rng = np.random.default_rng(0)
        return (rng.standard_normal((n_pts, 3)) * 0.1).astype(np.float32), "synthetic Gaussian blob"
    try:
        return _load_object(data_dir, args.object, n_pts, data_scale), f"object:{args.object}"
    except FileNotFoundError as e:
        rng = np.random.default_rng(0)
        print(f"  [warn] {e}; falling back to synthetic cloud")
        return (rng.standard_normal((n_pts, 3)) * 0.1).astype(np.float32), "synthetic Gaussian blob (fallback)"


def warmup_then_measure(fn, warmup, repeats):
    """Warm up (compile + device warm), then time JIT'd steady-state calls.

    Returns dict with compile_s (first warmup call) and steady-state stats. All
    calls are device-synchronized via block_until_ready.
    """
    key = jax.random.PRNGKey(0)

    # --- warmup: first call compiles; remaining calls warm the device ---
    t0 = time.perf_counter()
    jax.block_until_ready(fn(key))
    compile_s = time.perf_counter() - t0
    for i in range(max(0, warmup - 1)):
        jax.block_until_ready(fn(jax.random.fold_in(key, i + 1)))

    # --- measure: steady-state, fresh key each call ---
    times = []
    for i in range(repeats):
        k = jax.random.fold_in(key, 1000 + i)
        t0 = time.perf_counter()
        jax.block_until_ready(fn(k))
        times.append(time.perf_counter() - t0)

    return {
        "compile_s": compile_s,
        "median": statistics.median(times),
        "mean": statistics.fmean(times),
        "std": statistics.pstdev(times),
        "p10": float(np.percentile(times, 10)),
        "p90": float(np.percentile(times, 90)),
    }


HEADER = (
    f"  {'grasps':>6}  {'compile_s':>9}  {'median_ms':>9}  {'std_ms':>7}  "
    f"{'p10_ms':>7}  {'p90_ms':>7}  {'grasps/s':>10}  {'ms/step':>8}"
)


def _print_row(n, stats, n_steps):
    med = stats["median"]
    print(
        f"  {n:>6}  {stats['compile_s']:>9.2f}  {med * 1e3:>9.2f}  "
        f"{stats['std'] * 1e3:>7.2f}  {stats['p10'] * 1e3:>7.1f}  "
        f"{stats['p90'] * 1e3:>7.1f}  {n / med:>10.1f}  {med / n_steps * 1e3:>8.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-grasps", type=int, nargs="+", default=[1, 10, 50, 100, 200])
    ap.add_argument("--warmup", type=int, default=3, help="warmup calls per batch size (>=1)")
    ap.add_argument("--repeats", type=int, default=20, help="measured calls per batch size")
    ap.add_argument("--n-pts", type=int, default=1024, help="surface points for conditioning")
    ap.add_argument("--object", type=str, default="Mug",
                    help="named object from data-dir/mesh_sampled_pc (default: Mug)")
    ap.add_argument("--synthetic", action="store_true",
                    help="condition on a synthetic Gaussian blob instead of an object")
    ap.add_argument("--pointcloud", type=str, default=None,
                    help=".npy/.ply cloud; overrides --object/--synthetic")
    ap.add_argument("--weights", type=str, default=JAX_WEIGHTS)
    ap.add_argument("--config", type=str, default=CONFIG_PATH)
    ap.add_argument("--sampler-cfg", type=str, default=None, help="yaml with sampler params override")
    ap.add_argument("--backend", type=str, nargs="+", default=["baseline", "vsigd_full"],
                    choices=list(BACKENDS) + ["all"],
                    help="which backend(s) to benchmark (baseline = VNN, vsigd_* = VAE)")
    args = ap.parse_args()
    if "all" in args.backend:
        args.backend = list(BACKENDS)
    args.warmup = max(1, args.warmup)

    cfg = yaml.safe_load(open(args.config))
    samp_cfg = dict(cfg["model"]["sampler"])
    if args.sampler_cfg:
        override = yaml.safe_load(open(args.sampler_cfg))
        samp_cfg.update(override.get("params", override))
    samp_kwargs = {
        k: samp_cfg[k]
        for k in ("T", "k_steps", "T_fit", "noise_std", "eps", "alpha", "deterministic")
        if k in samp_cfg
    }
    n_steps = samp_kwargs["T"] + samp_kwargs.get("T_fit", 0)

    print("=" * 88)
    print("Diffusion grasp-sampling benchmark (JIT steady-state)")
    print("=" * 88)
    print(f"  device      : {jax.devices()[0].device_kind}  ({jax.default_backend()})")
    print(f"  sampler     : T={samp_kwargs['T']} k_steps={samp_kwargs.get('k_steps')} "
          f"T_fit={samp_kwargs.get('T_fit')}  -> {n_steps} Langevin steps")
    print(f"  protocol    : warmup={args.warmup} call(s), then measure={args.repeats} call(s)")

    print(f"  backends    : {', '.join(args.backend)}")
    pc, source = resolve_point_cloud(args, cfg)
    print(f"  conditioning: {args.n_pts} surface pts  from {source}")

    for name in args.backend:
        print("\n" + "=" * 88)
        print(f"BACKEND: {name}")
        print("=" * 88)
        model, pc_b, ds = build_backend(name, samp_kwargs, pc)

        # ---- 1. rollout only (pc features precomputed once) ----------------
        print("[1] Langevin rollout only (object features precomputed)")
        print(HEADER)
        sampler = AnnLangDynSE3(model=model, **samp_kwargs)
        for n in args.n_grasps:
            stats = warmup_then_measure(
                lambda key, n=n: sampler.sample(batch_size=n, key=key), args.warmup, args.repeats
            )
            _print_row(n, stats, n_steps)

        # ---- 2. end-to-end sample_grasps (encoder + rollout) --------------
        print("\n[2] End-to-end sample_grasps (encoder + rollout, per object)")
        print(HEADER)
        for n in args.n_grasps:
            stats = warmup_then_measure(
                lambda key, n=n: model.sample_grasps(ds, num_samples=n, key=key), args.warmup, args.repeats
            )
            _print_row(n, stats, n_steps)

    print("\nNotes:")
    print("  - compile_s is the one-time XLA compile (first warmup call); excluded from timings.")
    print("  - median_ms/std_ms/p10/p90 are JIT'd steady-state, device-synchronized.")
    print("  - grasps/s = grasps / median ; ms/step = median / Langevin steps.")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
