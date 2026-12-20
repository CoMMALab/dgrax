"""Convert a grasp-mf (Bukhari et al.) PyTorch GraspMF checkpoint (arch VnnRMFSe3) to a JAX npz.

Run with a Python that has torch (e.g. external/GraspGenX/.venv/bin/python), from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python scripts/extract_graspmf_weights.py --ckpt CKPT.pth \
        --out runs-dir/jax_weights/graspmf_full_jax.npz [--src GRASP_MF_REPO --ref REF.npz]

With --src/--ref it also runs the source model (imported read-only from GRASP_MF_REPO) on random
inputs and saves its outputs, for scripts/check_graspmf_parity.py.
"""
import argparse
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--src", help="grasp-mf repo (ggtorch-test-check) for the reference run")
ap.add_argument("--ref")
a = ap.parse_args()

sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
K = lambda w: w.T.numpy()  # torch Linear [out, in] -> JAX kernel [in, out]
out = {"points_gripper": sd["points_gripper"].numpy()}
for k, v in sd.items():
    if k.startswith("vision_encoder."):
        out[k.replace(".weight", ".kernel") if k.endswith(".weight") else k] = K(v) if k.endswith(".weight") else v.numpy()
for e in ("time_embed_t", "time_embed_s"):
    out[f"feat_net.{e}.0.W"] = sd[f"feat_net.{e}.0.W"].numpy()
    out[f"feat_net.{e}.1.kernel"] = K(sd[f"feat_net.{e}.1.weight"])
    out[f"feat_net.{e}.1.bias"] = sd[f"feat_net.{e}.1.bias"].numpy()
out["feat_net.x_embed.0.kernel"] = K(sd["feat_net.x_embed.0.weight"])
out["feat_net.x_embed.0.bias"] = sd["feat_net.x_embed.0.bias"].numpy()
i = 0
while f"feat_net.lin{i}.bias" in sd:
    p = f"feat_net.lin{i}."
    if p + "parametrizations.weight.original0" in sd:  # weight_norm: g [out,1], v [out,in]
        out[f"feat_net.linear_layers.{i}.g"] = sd[p + "parametrizations.weight.original0"].reshape(1, -1).numpy()
        out[f"feat_net.linear_layers.{i}.v"] = K(sd[p + "parametrizations.weight.original1"])
    else:
        out[f"feat_net.linear_layers.{i}.kernel"] = K(sd[p + "weight"])
    out[f"feat_net.linear_layers.{i}.bias"] = sd[p + "bias"].numpy()
    i += 1
for k, v in sd.items():
    if k.startswith("energy_net."):
        idx, name = k.split(".")[1:]
        is_ln = v.ndim == 1 and f"energy_net.{idx}.weight" in sd and sd[f"energy_net.{idx}.weight"].ndim == 1
        name = {"weight": "scale" if is_ln else "kernel"}.get(name, name)
        out[f"energy_net.{idx}.{name}"] = K(v) if name == "kernel" else v.numpy()
used = len(out)
expected = len(sd) - 0  # every source tensor maps to exactly one array
assert used == expected, f"converted {used} arrays from {expected} source tensors"
np.savez(a.out, **out)
print(f"wrote {used} arrays -> {a.out}")

if a.ref:
    sys.path.insert(0, a.src)
    from lib_nn import vnn_pointnet
    from lib_nn.nets_feature_net import MeanFlowFeatureEncoder
    from lib_nn.geometry_encoder_maps import map_projected_points
    import yaml
    from pathlib import Path

    cfg = yaml.safe_load(open(Path(a.ckpt).parent.parent / "train_rmf_se3.yml"))["model"]["network"]
    fc, ec = cfg["feat_net"], cfg["energy_net"]
    venc = vnn_pointnet.VNNPointnet2(out_features=cfg["vision_encoder"]["latent_size"], device="cpu")
    feat = MeanFlowFeatureEncoder(latent_size=fc["latent_size"], dims=fc["dims"], in_dim=fc["in_dim"],
                                  enc_dim=fc["enc_dim"], enc_dim_t=fc["enc_dim_t"], out_dim=fc["out_dim"],
                                  latent_in=fc["latent_in"], dropout=fc["dropout"], dropout_prob=fc["dropout_prob"],
                                  norm_layers=fc["norm_layers"], weight_norm=fc["weight_norm"],
                                  activation=fc["activation"], use_tanh=fc["use_tanh"])
    layers, d = [], cfg["points"]["n_points"] * fc["out_dim"]
    for h in ec["hidden_dim"]:
        layers += [torch.nn.Linear(d, h), torch.nn.LayerNorm(h), torch.nn.SiLU()]; d = h
    head = torch.nn.Sequential(*layers, torch.nn.Linear(d, 12))
    for m, pre in ((venc, "vision_encoder."), (feat, "feat_net."), (head, "energy_net.")):
        m.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
        m.eval()

    g = torch.Generator().manual_seed(0)
    B, N = 2, 16
    pc = torch.randn(B, 1024, 3, generator=g) * 0.4
    q = torch.randn(B * N, 4, generator=g); q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    H = torch.eye(4).repeat(B * N, 1, 1); H[:, :3, :3] = R; H[:, :3, 3] = torch.randn(B * N, 3, generator=g)
    t = torch.rand(B * N, generator=g) * 0.9
    s = t + (1 - t) * torch.rand(B * N, generator=g)
    with torch.no_grad():
        z = venc(pc)
        pts = map_projected_points(H, sd["points_gripper"])
        npts = pts.shape[1]
        zx = z[:, None, None].repeat(1, N, npts, 1).reshape(B * N, npts, -1)
        psi = feat(pts, t[:, None].repeat(1, npts), zx, timesteps_s=s[:, None].repeat(1, npts))
        raw = head(psi.reshape(B * N, -1))
    np.savez(a.ref, pc=pc.numpy(), H=H.numpy(), t=t.numpy(), s=s.numpy(), latent=z.numpy(), raw12=raw.numpy())
    print(f"reference: latent {tuple(z.shape)}, head {tuple(raw.shape)} -> {a.ref}")
