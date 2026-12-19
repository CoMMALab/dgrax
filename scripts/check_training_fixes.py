"""Self-check for the training-path fixes (no dataset, no retraining).

    CUDA_VISIBLE_DEVICES=<free gpu> python scripts/check_training_fixes.py

Per arch: trainable/frozen split, a few optimizer steps on a fixed batch (loss
finite and falling, frozen weights bit-identical), Haar-uniform init, and
key-dependent sampling.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
import jaxlie
from flax import nnx

import train
from lib_nn import jax_utils, math_utils, meta_modules

STEPS = 40


def flat(model, filt):
    return {"/".join(map(str, p)): np.asarray(v.value) for p, v in nnx.to_flat_state(nnx.state(model, filt))}


def run(name, model, lrs, batch, arch):
    wrt = train.trainable_filter(lrs)
    trainable = flat(model, wrt)
    frozen_before = flat(model, nnx.Any(jax_utils.Frozen, nnx.All(nnx.Param, nnx.Not(wrt))))
    assert not any(k.endswith("/W") for k in trainable), "Fourier W is trainable"
    assert any(k.endswith("/W") for k in frozen_before), "Fourier W missing"

    tx = optax.adam(1e-4)
    if arch == "VSIGD":
        n_dec = sum(jax.tree_util.tree_leaves(train._cond_fn_mask(nnx.state(model, wrt))))
        assert n_dec > 0, "no cond_fn params under weight decay"
        tx = optax.chain(optax.add_decayed_weights(1e-4, mask=train._cond_fn_mask), tx)
    opt = nnx.Optimizer(model, tx, wrt=wrt)
    step = train.make_train_step(wrt)

    losses = []
    for i in range(STEPS):
        m = step(model, opt, batch, jax.random.PRNGKey(i))
        losses.append(float(m["loss"]))
    assert np.all(np.isfinite(losses)), losses
    first, last = np.mean(losses[:5]), np.mean(losses[-5:])

    frozen_after = flat(model, nnx.Any(jax_utils.Frozen, nnx.All(nnx.Param, nnx.Not(wrt))))
    assert all(np.array_equal(frozen_before[k], frozen_after[k]) for k in frozen_before), "frozen weights moved"
    moved = [k for k, v in flat(model, wrt).items() if not np.array_equal(v, trainable[k])]
    groups = sorted({k.split("/")[0] for k in moved})

    saved = flat(model, nnx.Any(nnx.Param, jax_utils.Frozen))
    assert any(k.endswith("/W") for k in saved), "ckpt would drop Fourier W"
    print(f"[{name}] trainable={len(trainable)} frozen={len(frozen_before)} updated groups={groups}")
    print(f"[{name}] loss first5={first:.4f} last5={last:.4f} metrics={ {k: round(float(v), 4) for k, v in m.items()} }")
    assert last < first, "loss did not decrease on a fixed batch"


def baseline():
    cfg = yaml.safe_load(open("configs/train.yml"))
    model = meta_modules.get_meta_module(
        "VnnEbmSe3", cfg["model"]["network"], cfg["optimizer"], cfg["model"]["sampler"]
    )
    fx = np.load("runs-dir/fixtures/baseline_fixtures.npz", allow_pickle=True)
    rng = np.random.default_rng(0)
    pc = jnp.asarray(fx["pc_surf"][:2], jnp.float32)
    batch = {
        "pc_surf": pc,
        "H_grasps": jnp.asarray(fx["gt_grasps"][:2, :32], jnp.float32),
        "sdf_xyz": pc + 0.05 * jnp.asarray(rng.standard_normal(pc.shape), jnp.float32),
        "sdf_dist": jnp.asarray(rng.uniform(-0.5, 0.5, pc.shape[:2]), jnp.float32),
    }
    run("baseline", model, cfg["optimizer"]["lr_per_group"], batch, "VnnEbmSe3")
    assert "vision_encoder" in str(train.trainable_filter(cfg["optimizer"]["lr_per_group"]))
    return model, {"pc_surf": pc[0]}


def vsigd():
    cfg = yaml.safe_load(open("configs/vsigd_train_full.yml"))
    model = meta_modules.get_meta_module(
        "VSIGD", cfg["model"]["network"], cfg["optimizer"], cfg["model"]["sampler"]
    )
    train.load_encoder_weights(model, cfg["model"]["encoder_weights"])
    fx = np.load("external/vsigd/_parity_FULL.npz")
    rng = np.random.default_rng(0)
    B = 2
    rep = lambda a: jnp.asarray(np.repeat(fx[a], B, 0), jnp.float32)
    pc = rep("pc_surf")
    H = jnp.asarray(np.tile(fx["H"][None], (B, 4, 1, 1)), jnp.float32)  # [B, 32, 4, 4]
    batch = {k: rep(k) for k in meta_modules._DOM_KEYS} if hasattr(meta_modules, "_DOM_KEYS") else {
        k: rep(k) for k in ("pc_surf_mean", "mesh_load_scale", "norm_center", "norm_scale", "data_scale")
    }
    batch.update({
        "pc_surf": pc, "H_grasps": H,
        "sdf_xyz": pc + 0.05 * jnp.asarray(rng.standard_normal(pc.shape), jnp.float32),
        "sdf_dist": jnp.asarray(rng.uniform(-0.5, 0.5, pc.shape[:2]), jnp.float32),
    })
    run("vsigd", model, cfg["optimizer"]["lr_per_group"], batch, "VSIGD")
    sample = {k: np.asarray(batch[k][0]) for k in batch if k not in ("H_grasps", "sdf_xyz", "sdf_dist")}
    return model, sample


def sampling(model, sample, name):
    a = model.sample_grasps(sample, num_samples=64, key=jax.random.PRNGKey(1))
    b = model.sample_grasps(sample, num_samples=64, key=jax.random.PRNGKey(1))
    c = model.sample_grasps(sample, num_samples=64, key=jax.random.PRNGKey(2))
    assert np.all(np.isfinite(a)) and np.array_equal(a, b) and not np.allclose(a, c)
    print(f"[{name}] sampling: finite, same key reproducible, new key differs")


def meanflow_oracle():
    """Loss math: for one data point the conditional path has constant spatial
    velocity (omega, v), so an oracle returning it must give L_bd = L_sg = 0."""
    from lib_nn import losses

    H0 = math_utils.SO3_R3().sample(1, key=jax.random.PRNGKey(3))
    k = jax.random.PRNGKey(4)
    keys = jax.random.split(k, 5)
    R1 = jax.vmap(jaxlie.SO3.sample_uniform)(jax.random.split(keys[0], 1)).as_matrix()
    x1 = jax.random.normal(keys[1], (1, 3))
    w = math_utils.so3_log(R1 @ jnp.swapaxes(H0[:, :3, :3], 1, 2))
    v = x1 - H0[:, :3, 3]

    class Oracle:
        def velocity(self, H, s, t, dk=None):
            return jnp.broadcast_to(w, (H.shape[0], 3)), jnp.broadcast_to(v, (H.shape[0], 3))
        flow_map = meta_modules.MetaMeanFlowSe3.flow_map

    l_bd, l_sg = losses.loss_meanflow_sg(H0, Oracle(), k)
    assert float(l_bd) < 1e-10 and float(l_sg) < 1e-8, (l_bd, l_sg)
    print(f"[meanflow] oracle losses bd={float(l_bd):.1e} sg={float(l_sg):.1e}")


def graspmf_oracle():
    """GraspMF: a net that always returns the data grasp H1 makes every geodesic
    chord toward H1 consistent, so L_cfm = L_semi = 0 and one step lands on H1."""
    from lib_nn import losses

    H1 = math_utils.SO3_R3().sample(1, key=jax.random.PRNGKey(5))
    H1 = H1.at[:, :3, 3].set(jnp.array([[0.3, -0.2, 0.5]]))

    class Oracle:
        def endpoint(self, H, s, t, dk=None):
            n = H.shape[0]
            return jnp.broadcast_to(H1[:, :3, :3], (n, 3, 3)), jnp.broadcast_to(H1[:, :3, 3], (n, 3))
        flow_map = meta_modules.MetaGraspMF.flow_map

    l_c, l_s = losses.loss_graspmf(jnp.repeat(H1, 64, 0), Oracle(), jax.random.PRNGKey(6))
    assert float(l_c) < 1e-4 and float(l_s) < 1e-3, (l_c, l_s)
    H0 = math_utils.SO3_R3().sample(8, key=jax.random.PRNGKey(7))
    one = jnp.ones(8)
    Hn = Oracle().flow_map(H0, 0 * one, one)
    assert np.allclose(np.asarray(Hn), np.asarray(jnp.repeat(H1, 8, 0)), atol=1e-4)
    print(f"[graspmf] oracle losses cfm={float(l_c):.1e} semi={float(l_s):.1e}; 1-step lands on H1")


def graspmf_projection():
    """Solver-free SO(3) projection == SVD with det fix (incl. det(M) < 0, near-rotations)."""
    rng = np.random.RandomState(0)
    M = np.concatenate([rng.randn(2000, 3, 3),
                        np.asarray(math_utils.SO3_R3().sample(500, key=jax.random.PRNGKey(1)))[:, :3, :3]
                        + 0.05 * rng.randn(500, 3, 3)]).astype(np.float32)
    U, _, Vt = np.linalg.svd(M.astype(np.float64))
    d = np.sign(np.linalg.det(U @ Vt))
    ref = U @ (Vt * np.stack([np.ones_like(d), np.ones_like(d), d], -1)[..., None])
    R = np.asarray(meta_modules._project_so3(jnp.asarray(M)))
    err = np.abs(R - ref).max(axis=(1, 2))
    # random Gaussian M sometimes has nearly tied singular values -> ill-conditioned optimum
    assert np.median(err) < 1e-5 and np.mean(err < 1e-3) > 0.99, (np.median(err), np.mean(err < 1e-3))
    assert err[2000:].max() < 1e-4, err[2000:].max()
    assert (d < 0).sum() > 500  # det<0 cases covered
    print(f"[graspmf] SO(3) projection vs SVD: median err {np.median(err):.1e}, "
          f"near-rotation max {err[2000:].max():.1e}, det<0 cases {(d < 0).sum()}")


if __name__ == "__main__":
    meanflow_oracle()
    graspmf_oracle()
    graspmf_projection()
    H = math_utils.SO3_R3().sample(20000, key=jax.random.PRNGKey(0))
    R = np.asarray(H[:, :3, :3])
    ang = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    assert abs(ang.mean() - (np.pi / 2 + 2 / np.pi)) < 0.02, ang.mean()
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-5)
    print(f"[init] mean rotation angle {ang.mean():.3f} (Haar {np.pi / 2 + 2 / np.pi:.3f})")
    print("device:", jax.devices()[0])

    for fn, name in ((baseline, "baseline"), (vsigd, "vsigd")):
        model, sample = fn()
        sampling(model, sample, name)
    print("ALL CHECKS PASSED")
