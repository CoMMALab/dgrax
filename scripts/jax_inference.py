"""Load converted weights into JAX model and run forward inference.

Run from grasp-diffusion-jax/ directory:
    python scripts/jax_inference.py

Requires flax to be installed (pip install flax).
Expects the released SE3DiffField weights (.npz) under runs-dir/jax_weights/.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp
import yaml
from flax import nnx

from lib_nn.meta_modules import MetaSE3DiffField

JAX_WEIGHTS = "runs-dir/jax_weights/ae_ckpt_best_jax.npz"
CONFIG_PATH = "configs/train.yml"


# ---------------------------------------------------------------------------
# Helpers to navigate the NNX state pytree
# ---------------------------------------------------------------------------

def _set_leaf(obj, path_parts, value):
    """Recursively set a leaf variable's value in the NNX module tree."""
    if not path_parts:
        return

    attr = path_parts[0]
    rest = path_parts[1:]

    # Handle list index (nnx.List)
    if attr.isdigit():
        child = obj[int(attr)]
    else:
        child = getattr(obj, attr)

    if not rest:
        # child should be an nnx.Variable; set its value
        child.value = jnp.array(value, dtype=jnp.float32)
    else:
        _set_leaf(child, rest, value)


def load_weights(model: MetaSE3DiffField, npz_path: str):
    """Load converted numpy weights into an NNX model in-place."""
    data = np.load(npz_path, allow_pickle=True)
    print(f"Loading {len(data.files)} arrays from {npz_path}")

    # Map flat dotted keys to module tree paths.
    # Example: "vision_encoder.vnn_resnet.block_0.fc_0.map_to_feat.kernel"
    #       -> model.vision_encoder.vnn_resnet.block_0.fc_0.map_to_feat.kernel
    # "feat_net.linear_layers.3.kernel"
    #       -> model.feat_net.linear_layers[3].kernel
    # "feat_net.time_embed.0.W"
    #       -> model.feat_net.time_embed.layers[0].W  (nnx.Sequential stores in .layers)
    # "energy_net.0.kernel"
    #       -> model.energy_net.layers[0].kernel

    loaded = 0
    skipped = []
    for key in data.files:
        arr = data[key]
        parts = key.split(".")

        # Remap nnx.Sequential indexed access: Sequential stores modules in .layers
        remapped = []
        i = 0
        while i < len(parts):
            p = parts[i]
            # Detect pattern like "time_embed.0" or "x_embed.0" or "energy_net.0"
            # These are nnx.Sequential, whose children live under .layers
            if (
                i + 1 < len(parts)
                and parts[i + 1].isdigit()
                and p in ("time_embed", "x_embed", "energy_net")
            ):
                remapped.append(p)
                remapped.append("layers")
                i += 1  # don't advance yet; next iteration picks up the digit
            else:
                remapped.append(p)
                i += 1
        parts = remapped

        try:
            _set_leaf(model, parts, arr)
            loaded += 1
        except Exception as e:
            skipped.append((key, str(e)))

    print(f"  Loaded: {loaded}   Skipped: {len(skipped)}")
    for k, e in skipped:
        print(f"  SKIP {k}: {e}")

    # Handle points_gripper separately (it's an nnx.Param, not a named linear)
    if "points_gripper" in data:
        model.points_gripper.value = jnp.array(
            data["points_gripper"], dtype=jnp.float32
        )
        print("  points_gripper loaded directly.")


def run_forward_inference(model: MetaSE3DiffField):
    """Run a forward pass with a synthetic point cloud and grasp poses."""
    print("\n--- Running forward inference ---")

    B = 1   # batch size (number of objects)
    N_pts_surf = 1024   # surface point cloud points
    N_grasps = 4        # number of grasp candidates

    rng = jax.random.PRNGKey(42)

    # Synthetic surface point cloud  [B, N_pts, 3]
    rng, k1 = jax.random.split(rng)
    pc_surf = jax.random.normal(k1, (B, N_pts_surf, 3)) * 0.1

    # Synthetic SE(3) grasp matrices  [B*N, 4, 4]  -- identity + small perturbation
    n_total = B * N_grasps
    H_grasps = jnp.tile(jnp.eye(4)[None], (n_total, 1, 1))
    rng, k2 = jax.random.split(rng)
    H_grasps = H_grasps.at[:, :3, 3].set(jax.random.normal(k2, (n_total, 3)) * 0.05)

    # Synthetic diffusion timesteps  [B*N]
    rng, k3 = jax.random.split(rng)
    k_steps = jax.random.uniform(k3, (n_total,))

    print(f"  Input pc_surf:  {pc_surf.shape}")
    print(f"  Input H_grasps: {H_grasps.shape}")
    print(f"  Input k_steps:  {k_steps.shape}")

    # 1. Vision encoder: pc -> latent
    print("\n[1] Vision encoder (VNNPointnet2)...")
    latent = model.vision_encoder(pc_surf)
    print(f"  latent: {latent.shape}  min={latent.min():.4f}  max={latent.max():.4f}")
    assert latent.shape == (B, 132), f"Unexpected latent shape: {latent.shape}"

    # 2. Full forward pass: energy E(H, k | z)
    print("\n[2] Full energy forward pass...")
    model.precompute_pc_feats(pc_surf)
    energy = model(H_grasps, k_steps)
    print(f"  energy: {energy.shape}  min={energy.min():.4f}  max={energy.max():.4f}")
    print(f"  energy values: {energy.flatten()[:N_grasps]}")
    model.unset_precompute()

    # 3. Score function (gradient of energy)
    print("\n[3] Score function (-grad E)...")
    x_se3 = jnp.zeros((n_total, 6))  # tangent-space representation

    model.precompute_pc_feats(pc_surf)
    score = model.score(x_se3, k_steps)
    print(f"  score: {score.shape}  norm={jnp.linalg.norm(score, axis=-1).mean():.4f}")
    model.unset_precompute()

    print("\n--- Inference complete ---")
    return latent, energy, score  # latent from vision encoder, energy, score


def main():
    print("=" * 60)
    print("JAX Grasp Diffusion – Weight Loading + Forward Inference")
    print("=" * 60)

    # Load config
    cfg = yaml.safe_load(open(CONFIG_PATH))
    cfg_net = cfg["model"]["network"]

    # Instantiate model with random weights first
    print("\n[Setup] Instantiating JAX model...")
    rngs = nnx.Rngs(0)
    model = MetaSE3DiffField(net_cfg=cfg_net, rngs=rngs)
    print("  Model instantiated.")

    # Load converted PyTorch weights
    print("\n[Setup] Loading converted weights...")
    load_weights(model, JAX_WEIGHTS)

    # Run inference
    latent, energy, score = run_forward_inference(model)

    print("\n[Verification]")
    print(f"  Latent shape:  {latent.shape}  (expected: [{1}, 132])")
    print(f"  Energy shape:  {energy.shape}  (expected: [{4}, 1])")
    print(f"  Score shape:   {score.shape}   (expected: [{4}, 6])")
    print(f"  Energy is finite: {jnp.isfinite(energy).all()}")
    print(f"  Latent is finite: {jnp.isfinite(latent).all()}")
    print("\nAll done.")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
