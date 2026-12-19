"""Benchmark grasp *quality* of the baseline vs the VSIGD (VAE) backend.

Without a physics simulator, "quality" is measured as how well each model's
sampled SE(3) grasp distribution matches the dataset's ground-truth good grasps
for the same object, plus the model's own energy on its samples. Metrics:

  - coverage@(t,r) : fraction of GT grasps with a sampled grasp within t (metres,
                     model units) translation AND r (rad) rotation.
  - chamfer_t      : symmetric mean nearest-neighbour translation distance.
  - emd_t          : mean matched (Hungarian) translation distance, if scipy.
  - mean_energy    : mean model energy of sampled grasps (lower = better).

Conditioning comes from per-object fixtures (see scripts/dump_baseline_fixtures.py
and scripts/dump_vsigd_fixtures.py) so the baseline and VSIGD backends are each
fed their own correctly-normalised input; metrics are computed in that frame
against GT grasps stored in the same frame, so the numbers are comparable.

Run (JAX env):
    python scripts/benchmark_quality.py --backend baseline \
        --fixtures runs-dir/fixtures/baseline_fixtures.npz
    python scripts/benchmark_quality.py --backend vsigd_full \
        --fixtures runs-dir/fixtures/vsigd_full_fixtures.npz
"""
import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
import yaml

DOM_KEYS = ("pc_surf_mean", "mesh_load_scale", "norm_center", "norm_scale", "data_scale")


# --------------------------------------------------------------------- metrics
def _rot_angle(Ra, Rb):
    """Pairwise geodesic angle (rad) between rotation sets Ra[N,3,3], Rb[M,3,3]."""
    m = np.einsum("nij,mkj->nmik", Ra, Rb)  # Ra @ Rb^T
    tr = np.trace(m, axis1=2, axis2=3)
    cos = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(cos)


def grasp_metrics(pred, gt, t_thresh, r_thresh):
    """pred[N,4,4], gt[M,4,4] in the same frame -> dict of quality metrics."""
    tp, tg = pred[:, :3, 3], gt[:, :3, 3]
    dt = np.linalg.norm(tp[:, None] - tg[None], axis=-1)  # [N, M]
    dr = _rot_angle(pred[:, :3, :3], gt[:, :3, :3])       # [N, M]

    hit = (dt <= t_thresh) & (dr <= r_thresh)             # [N, M]
    coverage = float(hit.any(axis=0).mean())              # GT covered by some pred
    precision = float(hit.any(axis=1).mean())             # pred near some GT
    chamfer_t = float(dt.min(axis=1).mean() + dt.min(axis=0).mean()) / 2.0

    out = {"coverage": coverage, "precision": precision, "chamfer_t": chamfer_t}
    try:
        from scipy.optimize import linear_sum_assignment

        ri, ci = linear_sum_assignment(dt)  # match on translation distance
        out["emd_t"] = float(dt[ri, ci].mean())
    except Exception:
        out["emd_t"] = float("nan")
    return out


# --------------------------------------------------------------------- backends
def load_backend(name, weights=None):
    if name == "baseline":
        cfg = yaml.safe_load(open("configs/train.yml"))
        from lib_nn.meta_modules import MetaSE3DiffField
        from scripts.jax_inference import load_weights

        w = weights or "runs-dir/jax_weights/ae_ckpt_best_jax.npz"
        model = MetaSE3DiffField(net_cfg=cfg["model"]["network"],
                              samp_cfg=cfg["model"]["sampler"], rngs=nnx.Rngs(0))
        load_weights(model, w)
        return model, "baseline"

    from scripts.jax_inference_vsigd import build_vsigd

    cfg_path = f"configs/{name}.yml"
    cfg = yaml.safe_load(open(cfg_path))
    model, _ = build_vsigd(cfg_path, weights or cfg["model"]["weights"],
                           samp_cfg=cfg["model"]["sampler"])
    return model, name


def make_sample(obj, name):
    ds = {"pc_surf": jnp.asarray(obj["pc_surf"])}
    if name != "baseline":
        for k in DOM_KEYS:
            ds[k] = jnp.asarray(obj[k])
    return ds


def precompute(model, ds, name):
    pc_b = ds["pc_surf"][None]
    if name == "baseline":
        model.precompute_pc_feats(pc_b)
    else:
        from lib_nn.meta_modules import _batch_dom_params

        model.set_dom_params(_batch_dom_params(ds))  # same batching as sample_grasps
        model.precompute_pc_feats(pc_b, vae_key=None)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True,
                    choices=["baseline", "vsigd_full", "vsigd_partial"])
    ap.add_argument("--fixtures", required=True, help="per-object fixtures npz")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--n-grasps", type=int, default=100)
    ap.add_argument("--n-objects", type=int, default=0, help="0 = all objects in fixtures")
    ap.add_argument("--t-thresh", type=float, default=0.5, help="translation thresh (model units)")
    ap.add_argument("--r-thresh", type=float, default=0.5, help="rotation thresh (rad)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    fx = np.load(args.fixtures, allow_pickle=True)
    n_obj = len(fx["pc_surf"]) if "pc_surf" in fx else len(fx["object_names"])
    if args.n_objects > 0:
        n_obj = min(n_obj, args.n_objects)

    model, name = load_backend(args.backend, args.weights)

    print("=" * 78)
    print(f"Grasp-quality benchmark: backend={name}  objects={n_obj}  n_grasps={args.n_grasps}")
    print(f"thresholds: trans<={args.t_thresh} (model units)  rot<={args.r_thresh} rad")
    print("=" * 78)
    hdr = f"  {'object':22s} {'cover':>6} {'prec':>6} {'chamf_t':>8} {'emd_t':>8} {'energy':>9}"
    print(hdr)

    agg = {"coverage": [], "precision": [], "chamfer_t": [], "emd_t": [], "energy": []}
    names = fx["object_names"] if "object_names" in fx else [f"obj{i}" for i in range(n_obj)]
    key = jax.random.PRNGKey(args.seed)

    for i in range(n_obj):
        obj = {"pc_surf": fx["pc_surf"][i]}
        if name != "baseline":
            for k in DOM_KEYS:
                obj[k] = fx[k][i]
        ds = make_sample(obj, name)
        gt = np.asarray(fx["gt_grasps"][i], dtype=np.float32)

        key, sk = jax.random.split(key)
        H = np.asarray(model.sample_grasps(ds, num_samples=args.n_grasps, key=sk))

        # energy of samples
        precompute(model, ds, name)
        k_eval = jnp.full((len(H),), 1e-3)
        energy = float(np.asarray(model(jnp.asarray(H), k_eval)).mean())
        model.unset_precompute()
        if name != "baseline":
            model.unset_dom_params()

        m = grasp_metrics(H, gt, args.t_thresh, args.r_thresh)
        m["energy"] = energy
        for k in agg:
            agg[k].append(m[k])
        print(f"  {str(names[i]):22s} {m['coverage']:6.3f} {m['precision']:6.3f} "
              f"{m['chamfer_t']:8.3f} {m['emd_t']:8.3f} {energy:9.3f}")

    print("-" * 78)
    print(f"  {'MEAN':22s} {np.mean(agg['coverage']):6.3f} {np.mean(agg['precision']):6.3f} "
          f"{np.mean(agg['chamfer_t']):8.3f} {np.nanmean(agg['emd_t']):8.3f} "
          f"{np.mean(agg['energy']):9.3f}")
    print("\nLower chamfer_t / emd_t and higher coverage = better match to GT grasps.")
    print("Energy is each model's own scale (not comparable across backends).")


if __name__ == "__main__":
    main()
