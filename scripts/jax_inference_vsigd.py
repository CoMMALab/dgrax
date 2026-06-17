"""Helpers to build and weight-load the JAX VSIGD (VAE) backend."""
import os

import numpy as np
import jax.numpy as jnp
import yaml
from flax import nnx

from lib_nn.meta_modules import MetaVSIGD


def _set_leaf(obj, parts, value):
    cur = obj
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    leaf = parts[-1]
    target = cur[int(leaf)] if leaf.isdigit() else getattr(cur, leaf)
    target.value = jnp.asarray(value, dtype=jnp.float32)


def load_vsigd_weights(model, npz_path, verbose=False):
    """Load flat VSIGD weights (exact JAX dotted paths) into ``model`` in place."""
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
        print(f"Loaded {loaded} arrays from {npz_path} (skipped {skipped}).")
    if skipped:
        raise RuntimeError(f"{skipped} VSIGD weights failed to load from {npz_path}")
    return model


def load_vsigd_config(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def build_vsigd(config_path, weights_path, samp_cfg=None, seed=0, verbose=False):
    """Construct ``MetaVSIGD`` from a config yml and load converted weights."""
    cfg = load_vsigd_config(config_path)
    net_cfg = cfg["model"].get("NetworkSpecs", cfg["model"].get("network"))
    if samp_cfg is None:
        samp_cfg = cfg["model"].get("sampler", None)
    model = MetaVSIGD(net_cfg=net_cfg, samp_cfg=samp_cfg, rngs=nnx.Rngs(seed))
    load_vsigd_weights(model, weights_path, verbose=verbose)
    return model, cfg
