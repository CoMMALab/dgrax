"""High-level grasp-synthesis API.

Wraps the grasp generators behind one small, pipeline-friendly interface
(arch names follow the tables in Bukhari et al., arXiv 2608.26076):

  * ``SE3DiffField`` -- SE(3)-DiffusionFields: VNN-Pointnet encoder, energy model,
    annealed Langevin; conditions on a bare surface point cloud.
  * ``vsigd`` -- pretrained ConvPointnet + BetaVAE encoder; additionally needs
    per-object mesh-normalization params (``dom_params``) to map points into the
    SDF domain.
  * ``GraspMF`` -- Lie-group MeanFlow on the SE3DiffField backbone; few-step
    generation, no energy (no ``score``).

    from grasp_diffusion import DGrax

    # baseline (auto-detected from the config's arch)
    gd = DGrax.from_pretrained("runs-dir/jax_weights/ae_ckpt_best_jax.npz")
    grasps = gd.generate(pointcloud, n_grasps=20)          # (20, 4, 4), input frame

    # VSIGD (VAE) backend
    gd = DGrax.from_config("configs/vsigd_full.yml")
    grasps = gd.generate(
        pointcloud, n_grasps=20,
        dom_params={"mesh_load_scale": s, "norm_scale": ns, "norm_center": nc},
    )

For pipelines that already produce model-frame samples (e.g. dataset fixtures),
``generate_from_sample`` / ``score_from_sample`` operate directly on a sample dict
and return model-frame results, no coordinate conversion.

All bare-cloud helpers work in the caller's world/object frame (metres): clouds
are mean-centred before inference and returned grasps are mapped back, so callers
never deal with the model's internal ``data_scale``-scaled frame.
"""
from __future__ import annotations

import os
from importlib import resources
from typing import Optional, Tuple, Union

import numpy as np
import yaml

ArrayLike = Union[np.ndarray, "object"]

_VSIGD_DOM_KEYS = ("pc_surf_mean", "mesh_load_scale", "norm_center", "norm_scale", "data_scale")


class DGrax:
    """Loaded grasp-diffusion model with ``generate`` / ``score`` helpers.

    Backend-agnostic: ``self.backend`` is ``"SE3DiffField"``, ``"vsigd"`` or ``"GraspMF"``.
    """

    def __init__(self, model, samp_cfg: dict, data_scale: float, backend: str):
        self._model = model
        self._samp_cfg = samp_cfg
        self.data_scale = float(data_scale)
        self._backend = backend
        self._enc_key = None  # cache key of the object whose features are loaded

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        weights_path: str,
        *,
        config_path: Optional[str] = None,
        backend: Optional[str] = None,
        seed: int = 0,
        verbose: bool = False,
    ) -> "DGrax":
        """Build a model and load ``.npz`` weights.

        Args:
            weights_path: Converted flat JAX weights (``*_jax.npz``).
            config_path: Architecture/sampler YAML. Defaults to the bundled
                baseline config (``grasp_diffusion/configs/default.yml``).
            backend: Force ``"SE3DiffField"`` / ``"vsigd"`` / ``"GraspMF"``. If ``None``, taken from
                the config's ``model.network.arch``.
            seed: PRNG seed used to initialise the module before weights load.
            verbose: Print how many weight arrays were loaded/skipped.
        """
        from flax import nnx

        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Weights not found: {weights_path}")

        cfg = _load_config(config_path)
        net_cfg = cfg["model"]["network"]
        samp_cfg = cfg["model"]["sampler"]
        data_scale = cfg["data"]["dataset"]["data_scale"]
        from lib_nn.meta_modules import canonical_arch

        arch = canonical_arch(backend or net_cfg.get("arch", "SE3DiffField"))

        rngs = nnx.Rngs(seed)
        if arch == "SE3DiffField":
            from lib_nn.meta_modules import MetaSE3DiffField

            model = MetaSE3DiffField(net_cfg=net_cfg, samp_cfg=samp_cfg, rngs=rngs)
            _load_weights(model, weights_path, verbose=verbose)
        elif arch == "vsigd":
            from lib_nn.meta_modules import MetaVSIGD

            model = MetaVSIGD(net_cfg=net_cfg, samp_cfg=samp_cfg, rngs=rngs)
            _load_weights_vsigd(model, weights_path, verbose=verbose)
        elif arch == "GraspMF":
            from lib_nn.meta_modules import MetaGraspMF

            model = MetaGraspMF(net_cfg=net_cfg, samp_cfg=samp_cfg, rngs=rngs)
            if weights_path.endswith(".npz"):  # converted grasp-mf weights (scripts/extract_graspmf_weights.py)
                loaded, skipped = _load_weights(model, weights_path, verbose=verbose)
                assert skipped == 0, f"{skipped} arrays in {weights_path} did not fit the model"
                _assert_all_loaded(model, weights_path)
            else:
                _load_train_ckpt(model, weights_path)
        else:
            raise ValueError(f"Unknown arch/backend: {arch}")

        return cls(model=model, samp_cfg=samp_cfg, data_scale=data_scale, backend=arch)

    @classmethod
    def from_config(
        cls,
        config_path: str,
        *,
        weights_path: Optional[str] = None,
        **kwargs,
    ) -> "DGrax":
        """Build from a config that names its weights (``model.weights``).

        Convenient for the VSIGD configs (``configs/vsigd_full.yml`` etc.). Pass
        ``weights_path`` to override the config's path.
        """
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        w = weights_path or cfg["model"].get("weights")
        if w is None:
            raise ValueError(
                f"{config_path} has no 'model.weights'; pass weights_path=..."
            )
        return cls.from_pretrained(w, config_path=config_path, **kwargs)

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_vsigd(self) -> bool:
        return self._backend == "vsigd"

    @property
    def model(self):
        """Underlying meta-module (for advanced/score-gradient use)."""
        return self._model

    # ------------------------------------------------------------------
    # Bare-cloud API (world/object frame, metres)
    # ------------------------------------------------------------------
    def generate(
        self,
        pointcloud: ArrayLike,
        n_grasps: int = 10,
        *,
        dom_params: Optional[dict] = None,
        n_points: int = 1024,
        center: bool = True,
        return_energy: bool = False,
        vae_seed: Optional[int] = None,
        seed: int = 0,
    ) -> Union["np.ndarray", Tuple["np.ndarray", "np.ndarray"]]:
        """Sample grasps for ``pointcloud`` via annealed Langevin dynamics.

        Args:
            pointcloud: Object surface points ``(N, 3)`` in metres.
            n_grasps: Number of grasps to sample.
            dom_params: VSIGD only -- the object's mesh-normalization params
                ``{"mesh_load_scale": float, "norm_scale": float,
                "norm_center": (3,)}``. Ignored for the baseline.
            n_points: Surface points fed to the encoder (truncated).
            center: Baseline only -- mean-centre before inference and map grasps
                back. (VSIGD always recentres; grasps are returned in the input
                frame regardless.)
            return_energy: Also return the energy of each sampled grasp.
            vae_seed: VSIGD only -- seed to sample the VAE latent (stochastic
                source behaviour). ``None`` uses the posterior mean (reproducible).
            seed: Sampler seed; same seed + same input -> same grasps.

        Returns:
            ``(n_grasps, 4, 4)`` SE(3) poses in the input frame (metres), or a
            ``(grasps, energies)`` tuple if ``return_energy``.
        """
        import jax.numpy as jnp

        pc = _as_pointcloud(pointcloud)

        if self.is_vsigd:
            sample, mean = self._vsigd_sample_from_cloud(pc, n_points, dom_params)
            H = np.array(self._sample(sample, n_grasps, vae_seed, seed))  # model frame
            H[:, :3, 3] = (H[:, :3, 3] + mean) / self.data_scale     # -> world metres
            if not return_energy:
                return H
            energies = self.score_from_sample(sample, self._to_model_frame_vsigd(H, mean))
            return H, energies

        # ---- baseline ----
        pc_centered, centroid = _maybe_center(pc, center)
        pc_model = pc_centered[:n_points] * self.data_scale
        H = np.array(self._sample({"pc_surf": pc_model}, n_grasps, None, seed))
        H[:, :3, 3] /= self.data_scale
        H[:, :3, 3] += centroid
        if not return_energy:
            return H
        energies = self._score_model_frame(pc_model, H, centroid)
        return H, energies

    def score(
        self,
        pointcloud: ArrayLike,
        grasps: ArrayLike,
        *,
        dom_params: Optional[dict] = None,
        n_points: int = 1024,
        center: bool = True,
        vae_seed: Optional[int] = None,
    ) -> "np.ndarray":
        """Energy of ``grasps`` conditioned on ``pointcloud`` (lower = better).

        ``grasps`` are SE(3) poses ``(M, 4, 4)`` in the same (input) frame as the
        point cloud. VSIGD requires ``dom_params`` (see :meth:`generate`).
        """
        if self._backend == "GraspMF":
            raise NotImplementedError("GraspMF is a flow model, not an energy; it has no score")
        grasps = _as_grasps(grasps)
        pc = _as_pointcloud(pointcloud)

        if self.is_vsigd:
            sample, mean = self._vsigd_sample_from_cloud(pc, n_points, dom_params, vae_seed)
            H_model = self._to_model_frame_vsigd(np.asarray(grasps, np.float32), mean)
            return self.score_from_sample(sample, H_model)

        pc_centered, centroid = _maybe_center(pc, center)
        pc_model = pc_centered[:n_points] * self.data_scale
        return self._score_model_frame(pc_model, grasps, centroid)

    # ------------------------------------------------------------------
    # Sample-dict API (model frame; composable primitive)
    # ------------------------------------------------------------------
    def generate_from_sample(
        self,
        sample: dict,
        n_grasps: int = 10,
        *,
        return_energy: bool = False,
        vae_seed: Optional[int] = None,
        seed: int = 0,
    ) -> Union["np.ndarray", Tuple["np.ndarray", "np.ndarray"]]:
        """Sample grasps from a model-frame ``sample`` dict, returns model frame.

        ``sample`` must contain ``pc_surf`` (and, for VSIGD, the domain-param keys
        ``pc_surf_mean``/``mesh_load_scale``/``norm_center``/``norm_scale``/
        ``data_scale``). This is the primitive for pipelines that already hold
        normalised samples (e.g. dataset fixtures); no coordinate conversion is
        applied.
        """
        H = np.array(self._sample(sample, n_grasps, vae_seed, seed))
        if not return_energy:
            return H
        return H, self.score_from_sample(sample, H)

    def score_from_sample(self, sample: dict, grasps_model: ArrayLike) -> "np.ndarray":
        """Energy of model-frame ``grasps_model`` for a model-frame ``sample``."""
        import jax.numpy as jnp

        H = np.asarray(grasps_model, dtype=np.float32)
        self._precompute(sample)
        k_eval = jnp.full((len(H),), 1e-3)
        return np.array(self._model(jnp.asarray(H), k_eval)).flatten()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _sample(self, sample: dict, n_grasps: int, vae_seed: Optional[int], seed: int = 0):
        """Encode (cached per object) then run the compiled sampler; stays on device."""
        import jax

        self._precompute(sample, vae_seed)
        key = jax.random.PRNGKey(seed)
        if self._backend == "GraspMF":
            return _mf_sample(self._model, key, n_grasps)
        from lib_nn.langevin_dynamics import AnnLangDynSE3  # rollout is jitted + lru-cached

        return AnnLangDynSE3(model=self._model, **self._samp_cfg).sample(n_grasps, key=key)

    def _precompute(self, sample: dict, vae_seed: Optional[int] = None):
        """Load the object's encoder features, skipping work if they are already loaded.

        Single-entry cache keyed on the point cloud (+ VSIGD dom params / VAE seed):
        repeated generate/score calls on the same object skip the encoder.
        VSIGD's encoder stays eager: jitting it made the following rollout
        bimodal (2.3 s / 4.0 s per process) on the A5000; eager is a stable ~2.5 s.
        """
        import hashlib

        import jax
        import jax.numpy as jnp

        h = hashlib.blake2b(digest_size=16)
        for k in sorted(sample):
            h.update(k.encode()); h.update(np.asarray(sample[k], np.float32).tobytes())
        cache_key = (h.hexdigest(), vae_seed)
        if cache_key == self._enc_key:
            return
        pc_b = jnp.asarray(sample["pc_surf"], jnp.float32)[None]
        if self.is_vsigd:
            from lib_nn.meta_modules import _batch_dom_params

            vae_key = None if vae_seed is None else jax.random.PRNGKey(vae_seed)
            self._model.set_dom_params(_batch_dom_params(sample))
            self._model.precompute_pc_feats(pc_b, vae_key=vae_key)
        else:
            _encode(self._model, pc_b)
        self._enc_key = cache_key

    def _vsigd_sample_from_cloud(self, pc, n_points, dom_params, vae_seed=None):
        """Build a VSIGD model-frame sample from a world-frame cloud + dom_params."""
        if dom_params is None:
            raise ValueError(
                "VSIGD backend needs dom_params={'mesh_load_scale': float, "
                "'norm_scale': float, 'norm_center': (3,)} for the object. These "
                "come from the object's mesh2sdf normalization. For an already-"
                "normalised sample dict, use generate_from_sample()."
            )
        pc_model = pc[:n_points] * self.data_scale
        mean = pc_model.mean(axis=0)
        sample = {
            "pc_surf": (pc_model - mean).astype(np.float32),
            "pc_surf_mean": mean.astype(np.float32),
            "mesh_load_scale": np.float32(dom_params["mesh_load_scale"]),
            "norm_scale": np.float32(dom_params["norm_scale"]),
            "norm_center": np.asarray(dom_params["norm_center"], np.float32),
            "data_scale": np.float32(dom_params.get("data_scale", self.data_scale)),
        }
        return sample, mean

    def _to_model_frame_vsigd(self, H_world: np.ndarray, mean: np.ndarray) -> np.ndarray:
        H = np.array(H_world, dtype=np.float32, copy=True)
        H[:, :3, 3] = H[:, :3, 3] * self.data_scale - mean
        return H

    def _score_model_frame(
        self, pc_model: np.ndarray, grasps_world: np.ndarray, centroid: np.ndarray
    ) -> np.ndarray:
        """Baseline: evaluate energy for grasps given in the input frame (metres)."""
        import jax.numpy as jnp

        H = np.array(grasps_world, dtype=np.float32, copy=True)
        H[:, :3, 3] -= centroid
        H[:, :3, 3] *= self.data_scale
        self._precompute({"pc_surf": pc_model})
        k_eval = jnp.full((len(H),), 1e-3)
        return np.array(self._model(jnp.asarray(H), k_eval)).flatten()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set_leaf(obj, path_parts, value):
    """Recursively set a leaf variable's value in the NNX module tree."""
    import jax.numpy as jnp

    if not path_parts:
        return
    attr, rest = path_parts[0], path_parts[1:]
    child = obj[int(attr)] if attr.isdigit() else getattr(obj, attr)
    if not rest:
        child.value = jnp.array(value, dtype=jnp.float32)
    else:
        _set_leaf(child, rest, value)


def _load_weights(model, npz_path: str, *, verbose: bool = False) -> None:
    """Load converted baseline weights into an NNX model in-place.

    Remaps ``nnx.Sequential`` indexed keys (``time_embed.0`` ->
    ``time_embed.layers.0``) and loads ``points_gripper``.
    """
    import jax.numpy as jnp

    data = np.load(npz_path, allow_pickle=True)
    loaded = skipped = 0
    for key in data.files:
        parts = key.split(".")
        remapped = []
        i = 0
        while i < len(parts):
            p = parts[i]
            if (
                i + 1 < len(parts)
                and parts[i + 1].isdigit()
                and p in ("time_embed", "time_embed_t", "time_embed_s", "x_embed", "energy_net")
            ):
                remapped += [p, "layers"]
            else:
                remapped.append(p)
            i += 1
        try:
            _set_leaf(model, remapped, data[key])
            loaded += 1
        except Exception:
            skipped += 1
    if "points_gripper" in data.files:
        model.points_gripper.value = jnp.array(
            data["points_gripper"], dtype=jnp.float32
        )
    if verbose:
        print(f"Loaded {loaded} weight arrays from {npz_path} (skipped {skipped}).")
    return loaded, skipped


def _encode(model, pc_b):
    """Compiled encoder (SE3DiffField / GraspMF)."""
    from flax import nnx

    global _encode_jit
    if _encode_jit is None:
        _encode_jit = nnx.jit(lambda m, p: m.precompute_pc_feats(p))
    _encode_jit(model, pc_b)


_encode_jit = None


def _mf_sample(model, key, n):
    """Compiled GraspMF init + K-step rollout (features already loaded)."""
    import functools

    from flax import nnx
    from lib_nn import math_utils
    from lib_nn.meta_modules import _mf_rollout

    global _mf_sample_jit
    if _mf_sample_jit is None:
        @functools.partial(nnx.jit, static_argnums=2)
        def f(m, k, n):
            return _mf_rollout(m, math_utils.SO3_R3().sample(n, key=k), int(m.samp_cfg.get("steps", 1)))
        _mf_sample_jit = f
    return _mf_sample_jit(model, key, n)


_mf_sample_jit = None


def _assert_all_loaded(model, npz_path: str) -> None:
    """Every Param / Frozen leaf of the model has a counterpart in the npz (no silent random init)."""
    from flax import nnx
    from lib_nn.jax_utils import Frozen

    have = {k for k in np.load(npz_path).files}
    leaves = nnx.state(model, nnx.Any(nnx.Param, Frozen)).flat_state()
    names = [".".join(str(p) for p in path).replace(".layers.", ".") for path, _ in leaves]
    missing = [n for n in names if n not in have]
    assert not missing, f"model leaves not in {npz_path}: {missing[:5]} ({len(missing)} total)"


def _load_train_ckpt(model, path: str) -> None:
    """Load a ``train.py`` checkpoint (pickled flax state dict of Param + Frozen)."""
    import pickle

    from flax import nnx
    from lib_nn.jax_utils import Frozen

    with open(path, "rb") as f:
        payload = pickle.load(f)
    target = nnx.state(model, nnx.Any(nnx.Param, Frozen))
    from lib_nn.jax_utils import load_state_payload

    nnx.update(model, load_state_payload(target, payload["model"]))


def _load_weights_vsigd(model, npz_path: str, *, verbose: bool = False) -> None:
    """Load converted VSIGD weights. Keys are exact JAX dotted paths (no remap)."""
    data = np.load(npz_path, allow_pickle=True)
    loaded = skipped = 0
    for key in data.files:
        try:
            _set_leaf(model, key.split("."), data[key])
            loaded += 1
        except Exception as e:  # noqa: BLE001
            skipped += 1
            if verbose:
                print(f"  [skip] {key}: {e}")
    if verbose:
        print(f"Loaded {loaded} weight arrays from {npz_path} (skipped {skipped}).")
    if skipped:
        raise RuntimeError(f"{skipped} VSIGD weights failed to load from {npz_path}")


def _load_config(config_path: Optional[str]) -> dict:
    if config_path is not None:
        with open(config_path) as f:
            return yaml.safe_load(f)
    with resources.files("grasp_diffusion.configs").joinpath("default.yml").open() as f:
        return yaml.safe_load(f)


def _as_pointcloud(pc: ArrayLike) -> np.ndarray:
    arr = np.asarray(pc, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"pointcloud must have shape (N, 3), got {arr.shape}")
    return arr


def _as_grasps(grasps: ArrayLike) -> np.ndarray:
    arr = np.asarray(grasps, dtype=np.float32)
    if arr.ndim == 2 and arr.shape == (4, 4):
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"grasps must have shape (M, 4, 4), got {arr.shape}")
    return arr


def _maybe_center(pc: np.ndarray, center: bool) -> Tuple[np.ndarray, np.ndarray]:
    if center:
        centroid = pc.mean(axis=0)
        return pc - centroid, centroid
    return pc, np.zeros(3, dtype=np.float32)


# Backwards-compatible alias for the previous class name.
GraspDiffusion = DGrax
