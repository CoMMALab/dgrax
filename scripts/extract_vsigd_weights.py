"""Convert a VSIGD PyTorch checkpoint to JAX-compatible flat numpy weights.

Emits keys that are exact dotted paths into the JAX ``MetaVSIGD`` module tree
(``nnx.Sequential`` -> ``.layers.{i}``, ``nnx.List`` -> ``.{i}``), so the loader
in ``scripts/jax_inference_vsigd`` / ``grasp_diffusion.api`` can set each leaf by
walking the path. Handles conv (OIHW kept as-is), transpose-conv (torch IOHW kept
as-is; flipped at call), BatchNorm running stats, Linear transpose, and
weight-norm g/v reconstruction.

Run in the PyTorch env, e.g.:
    conda run -n grasp-diffusion-pytorch python scripts/extract_vsigd_weights.py \
        --ckpt external/vsigd/runs-dir/train-full/checkpoints/ckpt_30000_0.14349757300482857.pth \
        --out runs-dir/jax_weights/vsigd_full_jax.npz
"""
import argparse
import os
import numpy as np
import torch


def T(w):  # torch Linear [out,in] -> jax kernel [in,out]
    return w.t().contiguous().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt["model"]
    print(f"Loaded {args.ckpt}  (epoch {ckpt.get('epoch')}, loss {ckpt.get('train_loss')})")

    out = {}

    def lin(dst, src):  # Linear
        out[dst + ".kernel"] = T(sd[src + ".weight"])
        if src + ".bias" in sd:
            out[dst + ".bias"] = sd[src + ".bias"].numpy()

    def conv(dst, src):  # Conv2d / ConvTranspose2d: keep torch weight layout
        out[dst + ".weight"] = sd[src + ".weight"].numpy()
        if src + ".bias" in sd:
            out[dst + ".bias"] = sd[src + ".bias"].numpy()

    def bn(dst, src):  # BatchNorm2d
        out[dst + ".weight"] = sd[src + ".weight"].numpy()
        out[dst + ".bias"] = sd[src + ".bias"].numpy()
        out[dst + ".running_mean"] = sd[src + ".running_mean"].numpy()
        out[dst + ".running_var"] = sd[src + ".running_var"].numpy()

    def wn(dst, src):  # weight_norm Linear -> v/g/bias
        out[dst + ".v"] = sd[src + ".weight_v"].t().contiguous().numpy()
        out[dst + ".g"] = sd[src + ".weight_g"].reshape(1, -1).numpy()
        out[dst + ".bias"] = sd[src + ".bias"].numpy()

    # ------------------------------------------------------------ buffers
    out["points_gripper"] = sd["points_gripper"].numpy()

    # ------------------------------------------------------------ pointnet
    lin("pointnet.fc_pos", "pointnet.fc_pos")
    lin("pointnet.fc_c", "pointnet.fc_c")
    n_blocks = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("pointnet.blocks."))
    for i in range(n_blocks):
        lin(f"pointnet.blocks.{i}.fc_0", f"pointnet.blocks.{i}.fc_0")
        lin(f"pointnet.blocks.{i}.fc_1", f"pointnet.blocks.{i}.fc_1")
        if f"pointnet.blocks.{i}.shortcut.weight" in sd:
            out[f"pointnet.blocks.{i}.shortcut.kernel"] = T(sd[f"pointnet.blocks.{i}.shortcut.weight"])
    n_down = 1 + max(int(k.split(".")[3]) for k in sd if k.startswith("pointnet.unet.down_convs."))
    for i in range(n_down):
        conv(f"pointnet.unet.down_convs.{i}.conv1", f"pointnet.unet.down_convs.{i}.conv1")
        conv(f"pointnet.unet.down_convs.{i}.conv2", f"pointnet.unet.down_convs.{i}.conv2")
    n_up = 1 + max(int(k.split(".")[3]) for k in sd if k.startswith("pointnet.unet.up_convs."))
    for i in range(n_up):
        conv(f"pointnet.unet.up_convs.{i}.upconv", f"pointnet.unet.up_convs.{i}.upconv")
        conv(f"pointnet.unet.up_convs.{i}.conv1", f"pointnet.unet.up_convs.{i}.conv1")
        conv(f"pointnet.unet.up_convs.{i}.conv2", f"pointnet.unet.up_convs.{i}.conv2")
    conv("pointnet.unet.conv_final", "pointnet.unet.conv_final")

    # ------------------------------------------------------------ vae_model
    n_enc = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("vae_model.encoder."))
    for i in range(n_enc):
        conv(f"vae_model.encoder.{2*i}", f"vae_model.encoder.{i}.0")
        bn(f"vae_model.encoder.{2*i+1}", f"vae_model.encoder.{i}.1")
    lin("vae_model.fc_mu", "vae_model.fc_mu")
    lin("vae_model.fc_var", "vae_model.fc_var")
    lin("vae_model.decoder_input", "vae_model.decoder_input")
    n_dec = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("vae_model.decoder."))
    for i in range(n_dec):
        conv(f"vae_model.decoder.{2*i}", f"vae_model.decoder.{i}.0")
        bn(f"vae_model.decoder.{2*i+1}", f"vae_model.decoder.{i}.1")
    conv("vae_model.final_convT", "vae_model.final_layer.0")
    bn("vae_model.final_bn", "vae_model.final_layer.1")
    conv("vae_model.final_conv", "vae_model.final_layer.3")

    # ------------------------------------------------------------ feat_net
    out["feat_net.time_embed.layers.0.W"] = sd["feat_net.time_embed.0.W"].numpy()
    lin("feat_net.time_embed.layers.1", "feat_net.time_embed.1")
    lin("feat_net.x_embed.layers.0", "feat_net.x_embed.0")
    n_lin = 1 + max(int(k.split(".")[1][3:]) for k in sd if k.startswith("feat_net.lin"))
    for j in range(n_lin):
        wn(f"feat_net.lins.{j}", f"feat_net.lin{j}")
    for j in range(n_lin):
        if f"feat_net.cond_fns.{j}.mlp.1.weight" in sd:
            lin(f"feat_net.cond_fns.{j}.lin", f"feat_net.cond_fns.{j}.mlp.1")

    # ------------------------------------------------------------ energy_net
    lin("energy_net.layers.0", "energy_net.0")
    out["energy_net.layers.1.scale"] = sd["energy_net.1.weight"].numpy()
    out["energy_net.layers.1.bias"] = sd["energy_net.1.bias"].numpy()
    lin("energy_net.layers.3", "energy_net.3")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **out)
    print(f"Saved {len(out)} arrays to {args.out}")


if __name__ == "__main__":
    main()
