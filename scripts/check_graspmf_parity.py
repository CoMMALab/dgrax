"""Converted grasp-mf GraspMF weights reproduce the PyTorch model (latent + raw 12-D head).

    python scripts/check_graspmf_parity.py runs-dir/jax_weights/graspmf_full_jax.npz REF.npz
REF.npz comes from scripts/extract_graspmf_weights.py --ref.
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
from grasp_diffusion import DGrax  # noqa: E402

gd = DGrax.from_pretrained(sys.argv[1], config_path="configs/graspmf_train.yml")
m, ref = gd._model, np.load(sys.argv[2])
z = m.vision_encoder(jnp.asarray(ref["pc"]))
m.precompute_pc_feats(jnp.asarray(ref["pc"]))
raw = m._head(jnp.asarray(ref["H"]), jnp.asarray(ref["t"]), jnp.asarray(ref["s"]))
for name, a, b in (("latent", z, ref["latent"]), ("head", raw, ref["raw12"])):
    err = float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())
    print(f"{name:7s} rel.err {err:.1e}")
    assert err < 1e-4, name
print("GraspMF parity ok")
