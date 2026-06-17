"""Validate the JAX VSIGD port against the PyTorch oracle dumps.

Run (JAX env), after _parity_oracle.py + extract_vsigd_weights.py:
    python scripts/_parity_check_vsigd.py --ckpt FULL
    python scripts/_parity_check_vsigd.py --ckpt PARTIAL
"""
import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax.numpy as jnp
from flax import nnx

from scripts.jax_inference_vsigd import build_vsigd

# NOTE: comparisons that exercise the feat-net / energy-net are evaluated under
# nnx.jit. Eager XLA-CPU reductions are run-to-run nondeterministic and, amplified
# through the deep weight-normed feat-net, can make an otherwise-correct port look
# off by O(0.1). The real sampler uses the jitted Langevin rollout, so jitted
# parity is the meaningful check (and is bit-reproducible).

CFG = {
    "FULL": ("external/vsigd/runs-dir/train-full/train_full.yml",
             "runs-dir/jax_weights/vsigd_full_jax.npz",
             "external/vsigd/_parity_FULL.npz"),
    "PARTIAL": ("external/vsigd/runs-dir/train-partial/train_partial.yml",
                "runs-dir/jax_weights/vsigd_partial_jax.npz",
                "external/vsigd/_parity_PARTIAL.npz"),
}


def rep(name, a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        print(f"  {name:28s} SHAPE MISMATCH jax{a.shape} vs pt{b.shape}")
        return
    amax = np.abs(a - b).max()
    rel = amax / (np.abs(b).max() + 1e-9)
    print(f"  {name:28s} max|Δ|={amax:.3e}  rel={rel:.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", choices=list(CFG), default="FULL")
    args = ap.parse_args()
    cfg_path, w_path, oracle_path = CFG[args.ckpt]

    model, _ = build_vsigd(cfg_path, w_path, samp_cfg=None, verbose=True)
    o = np.load(oracle_path)

    dom = {
        "pc_surf_mean": jnp.asarray(o["pc_surf_mean"]),
        "mesh_load_scale": jnp.asarray(o["mesh_load_scale"]),
        "norm_center": jnp.asarray(o["norm_center"]),
        "norm_scale": jnp.asarray(o["norm_scale"]),
        "data_scale": jnp.asarray(o["data_scale"]),
    }
    model.set_dom_params(dom)
    pc_surf = jnp.asarray(o["pc_surf"])

    # domain transform
    pc_sdf = model.tform_pc_to_sdf_domain(pc_surf)
    rep("pc_sdf", pc_sdf, o["pc_sdf"])

    # pointnet plane features
    planes = model.pointnet.get_plane_features(pc_sdf)
    rep("plane_xz", planes[0], o["plane_xz"])
    rep("plane_xy", planes[1], o["plane_xy"])
    rep("plane_yz", planes[2], o["plane_yz"])
    ori_feat = jnp.concatenate(planes, axis=1)
    rep("ori_feat", ori_feat, o["ori_feat"])

    # vae
    mu, logvar = model.vae_model.encode(ori_feat)
    rep("vae_mu", mu, o["vae_mu"])
    rep("vae_logvar", logvar, o["vae_logvar"])
    recon = model.vae_model.decode(mu)
    rep("recon_plane_feat", recon, o["recon_plane_feat"])

    # precompute (deterministic, z=mu)
    model.precompute_pc_feats(pc_surf, vae_key=None)
    rep("recon_precompute", model.recon_plane_feat, o["recon_plane_feat_precompute"])

    # forward energy (jitted -- see note at top of file)
    H = jnp.asarray(o["H"])
    k = jnp.asarray(o["k"])

    @nnx.jit
    def energy_fn(m, H, k):
        return m(H, k)

    e = energy_fn(model, H, k)
    rep("energy [jit]", e, o["energy"])

    p = model.geometry_encoder(H, model.points_gripper)
    rep("p_gripper_mapped", p, o["p_gripper_mapped"])


if __name__ == "__main__":
    main()
