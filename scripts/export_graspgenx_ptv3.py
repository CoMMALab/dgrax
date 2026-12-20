"""Export GraspGenX's PTV3 object encoder to numpy for lib_nn/ptv3.py, plus reference outputs.

Runs in GraspGenX's own environment (PyTorch), not ours:
    external/GraspGenX/.venv/bin/python scripts/export_graspgenx_ptv3.py \
        --ckpt external/GraspGenX/ext/graspgenx_checkpoints/release/gen/epoch_736.pth \
        --out runs-dir/jax_weights/graspgenx_ptv3_gen.npz [--inputs pcs.npz --ref ref.npz]

--inputs: npz with pcs [B, N, 3] (meters, centered at the mean, GraspGenX's object frame).
--ref: writes the PyTorch embeddings [B, 512] and per-stage voxel counts for the parity test.
The reference runs fp32 attention on the CPU (enable_flash=False): same math as the flash path.
"""
import argparse

import numpy as np
import torch

from graspgenx.models.model_utils import convert_to_ptv3_pc_format
from graspgenx.models.ptv3.ptv3_vanilla import PointTransformerV3Vanilla

PREFIX = "object_encoder."

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--inputs")
ap.add_argument("--ref")
ap.add_argument("--stable_sort", action="store_true",
                help="sparse-conv neighbors pick the lowest-index point of a shared voxel (as the JAX port "
                     "does); torch's default unstable sort picks an arbitrary one")
a = ap.parse_args()

if a.stable_sort:
    _sort = torch.Tensor.sort
    torch.Tensor.sort = lambda self, *args, **kw: _sort(self, *args, **{**kw, "stable": True})

sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
enc = {k[len(PREFIX):]: v for k, v in sd.items() if k.startswith(PREFIX)}
np.savez(a.out, **{k: v.float().numpy() for k, v in enc.items() if "num_batches_tracked" not in k})
print(f"wrote {len(enc)} tensors -> {a.out}")

if a.inputs:
    model = PointTransformerV3Vanilla(in_channels=3, output_dim=512, grid_size=0.01, enable_flash=False)
    missing, unexpected = model.load_state_dict(enc, strict=True), None
    model.eval()
    pcs = torch.from_numpy(np.load(a.inputs)["pcs"]).float()
    counts = []

    def hook(mod, inp, out):  # voxel count entering each stage
        counts[-1].append(out.feat.shape[0])

    for name, m in model.enc.named_children():
        m.register_forward_hook(hook)
    out = []
    with torch.no_grad():
        for pc in pcs:
            counts.append([])
            out.append(model(convert_to_ptv3_pc_format(pc[None], grid_size=0.01))[0].numpy())
    np.savez(a.ref, emb=np.stack(out), counts=np.array(counts))
    print("reference embeddings", np.stack(out).shape, "voxels per stage", counts)
