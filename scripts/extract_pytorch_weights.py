"""Extract PyTorch checkpoint weights to JAX-compatible numpy format.

Run with: conda run -n curobo python scripts/extract_pytorch_weights.py

Handles:
- Weight normalization reconstruction: weight = (weight_v / ||weight_v||) * weight_g
- Linear weight transposition: PyTorch [out, in] -> JAX/numpy [in, out]
- LayerNorm weight/bias (no transpose needed)
- Saves to runs-dir/checkpoints/ae_ckpt_best_jax.npz
"""
import os
import numpy as np
import torch

CKPT_PATH = "runs-dir/checkpoints/ae_ckpt_best.pth"
OUT_PATH = "runs-dir/checkpoints/ae_ckpt_best_jax.npz"


def weight_norm_g_v(weight_v: torch.Tensor, weight_g: torch.Tensor):
    """Convert PyTorch weight_norm params to the JAX WeightNormLinear layout.

    PyTorch (dim=0): weight_v [out, in], weight_g [out, 1], norm over `in`.
    JAX WeightNormLinear: v is the kernel [in, out]; g is [1, out]; the norm is
    taken over axis 0 (the `in` dim). This keeps the trainable g/v structure so
    re-training matches the source's weight-norm dynamics (rather than folding
    g*v into a single dense kernel).
    """
    v = weight_v.T.numpy()              # [in, out]
    g = weight_g.reshape(1, -1).numpy()  # [1, out]
    return v, g


def linear_kernel(weight: torch.Tensor) -> np.ndarray:
    """Transpose PyTorch Linear weight [out, in] -> JAX kernel [in, out]."""
    return weight.T.numpy()


def main():
    print(f"Loading checkpoint: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    sd = ckpt["model"]
    print(f"  Epoch: {ckpt['epoch']},  val_loss: {ckpt['val_loss']:.6f}")
    print(f"  Total parameter tensors: {len(sd)}")

    converted = {}

    # -----------------------------------------------------------------------
    # points_gripper  [30, 3]  -- no transpose needed
    # -----------------------------------------------------------------------
    converted["points_gripper"] = sd["points_gripper"].numpy()

    # -----------------------------------------------------------------------
    # vision_encoder.vnn_resnet.*  -- all VNLinear / VNLeakyReLU weights
    # These are Linear layers with no bias; PyTorch weight [out, in] -> JAX [in, out]
    # -----------------------------------------------------------------------
    vnn_keys = [k for k in sd if k.startswith("vision_encoder")]
    for k in vnn_keys:
        v = sd[k]
        if k.endswith(".weight"):
            converted[k.replace(".weight", ".kernel")] = linear_kernel(v)
        else:
            converted[k] = v.numpy()

    # -----------------------------------------------------------------------
    # feat_net.time_embed.*
    # -----------------------------------------------------------------------
    # GaussianFourierProjection.W  [66]  -- no transpose
    converted["feat_net.time_embed.0.W"] = sd["feat_net.time_embed.0.W"].numpy()
    # nn.Linear(132, 132)
    converted["feat_net.time_embed.1.kernel"] = linear_kernel(sd["feat_net.time_embed.1.weight"])
    converted["feat_net.time_embed.1.bias"] = sd["feat_net.time_embed.1.bias"].numpy()

    # -----------------------------------------------------------------------
    # feat_net.x_embed.*
    # -----------------------------------------------------------------------
    converted["feat_net.x_embed.0.kernel"] = linear_kernel(sd["feat_net.x_embed.0.weight"])
    converted["feat_net.x_embed.0.bias"] = sd["feat_net.x_embed.0.bias"].numpy()

    # -----------------------------------------------------------------------
    # feat_net.lin0 .. lin7  (weight_norm layers) and lin8 (plain)
    # -----------------------------------------------------------------------
    for i in range(8):
        key_v = f"feat_net.lin{i}.weight_v"
        key_g = f"feat_net.lin{i}.weight_g"
        key_b = f"feat_net.lin{i}.bias"
        v, g = weight_norm_g_v(sd[key_v], sd[key_g])
        converted[f"feat_net.linear_layers.{i}.v"] = v
        converted[f"feat_net.linear_layers.{i}.g"] = g
        converted[f"feat_net.linear_layers.{i}.bias"] = sd[key_b].numpy()

    # lin8: plain Linear (no weight_norm)
    converted["feat_net.linear_layers.8.kernel"] = linear_kernel(sd["feat_net.lin8.weight"])
    converted["feat_net.linear_layers.8.bias"] = sd["feat_net.lin8.bias"].numpy()

    # -----------------------------------------------------------------------
    # energy_net.*  Sequential: Linear -> LayerNorm -> ReLU -> Linear
    # energy_net.0 = Linear, energy_net.1 = LayerNorm, energy_net.3 = Linear
    # -----------------------------------------------------------------------
    converted["energy_net.0.kernel"] = linear_kernel(sd["energy_net.0.weight"])
    converted["energy_net.0.bias"] = sd["energy_net.0.bias"].numpy()
    # LayerNorm: scale (weight) and bias -- no transpose
    converted["energy_net.1.scale"] = sd["energy_net.1.weight"].numpy()
    converted["energy_net.1.bias"] = sd["energy_net.1.bias"].numpy()
    converted["energy_net.3.kernel"] = linear_kernel(sd["energy_net.3.weight"])
    converted["energy_net.3.bias"] = sd["energy_net.3.bias"].numpy()

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    print(f"\nConverted {len(converted)} arrays. Saving to {OUT_PATH}")
    np.savez(OUT_PATH, **converted)
    print("Done.")

    # Print summary
    print("\nKey summary:")
    for k, v in converted.items():
        print(f"  {k}: {v.shape} {v.dtype}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
