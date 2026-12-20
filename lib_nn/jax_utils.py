"""JAX utilities and helpers."""
from typing import Dict, Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
import logging


def gradient(y, x, create_graph=False):
    """Compute gradient of y w.r.t. x using JAX."""
    del create_graph  # JAX always creates graph for second-order gradients
    grad_fn = jax.grad(lambda x_: y)
    return grad_fn(x)


def tensors_dict_to_device(
    tensors: Dict[str, Any], device: Optional[str] = None
) -> Dict[str, Any]:
    """Convert dict of arrays to JAX arrays (on device)."""
    if device is None:
        device = "cpu"
    result = {}
    for k, v in tensors.items():
        if isinstance(v, np.ndarray):
            result[k] = jax.device_put(v, jax.devices(device)[0])
        elif isinstance(v, (int, float, bool)):
            result[k] = jax.device_put(jnp.array(v), jax.devices(device)[0])
        else:
            result[k] = v
    return result


def jax_save_dict(d: Dict, filepath: Path):
    """Save dict to numpy (.npz) format."""
    filepath = Path(filepath)
    np.savez(filepath, allow_pickle=True, **{k: np.asarray(v) for k, v in d.items()})
    logging.info(f" > Dict Saved: {filepath}")


from flax import nnx


class Frozen(nnx.Variable):
    """Non-trainable state saved with the model (torch ``requires_grad=False`` param / buffer)."""


class External(nnx.Variable):
    """Non-trainable weights reloaded from their own file when the model is built (e.g. the
    155 MB frozen GraspGenX encoder): neither trained nor written into checkpoints."""


def state_to_pure(state) -> Dict:
    """nnx.State -> nested dict of numpy arrays (no flax objects: portable across flax versions)."""
    return jax.tree_util.tree_map(np.asarray, state.to_pure_dict())


def load_state_payload(target_state, saved):
    """Fill ``target_state`` from a checkpoint entry: pure dict (current) or a
    legacy flax ``to_state_dict`` entry (only loads under the flax that wrote it)."""
    import flax

    if isinstance(saved, dict) and saved.get("__format__") == "pure":
        target_state.replace_by_pure_dict(saved["state"])
        return target_state
    return flax.serialization.from_state_dict(target_state, saved)
