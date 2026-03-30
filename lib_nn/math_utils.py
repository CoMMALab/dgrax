"""JAX/JAXlie math utilities for SE(3) operations."""
import jax
import jax.numpy as jnp
from typing import Tuple
import jaxlie


class SO3_R3:
    """SE(3) representation using JAXlie."""

    def __init__(self, R=None, t=None):
        if R is not None and t is not None:
            if isinstance(R, jaxlie.SO3):
                rotation = R
            else:
                rotation = jaxlie.SO3.from_matrix(R)
            self.matrix = jaxlie.SE3.from_rotation_and_translation(
                rotation=rotation,
                translation=t
            ).as_matrix()
        else:
            self.matrix = jaxlie.SE3.identity().as_matrix()

    @property
    def R(self) -> jaxlie.SO3:
        """Return the rotation as a jaxlie.SO3 object."""
        return jaxlie.SO3.from_matrix(self.matrix[..., :3, :3])

    @property
    def t(self) -> jax.Array:
        """Return the translation vector."""
        return self.matrix[..., :3, 3]

    def compose(self, other):
        """Compose two SE(3) transforms."""
        SE3_self = jaxlie.SE3.from_matrix(self.matrix)
        SE3_other = jaxlie.SE3.from_matrix(other.matrix)
        result = SE3_self @ SE3_other
        return SO3_R3(R=None, t=None)._from_matrix(result.as_matrix())

    def _from_matrix(self, matrix):
        """Set from SE(3) matrix."""
        self.matrix = matrix
        return self

    def log_map(self):
        """Log map: SE(3) -> [translation(3), rotation_axis_angle(3)].

        Uses the same product-space convention as the PyTorch/Theseus version:
        simply concatenates the raw translation and the SO3 log map.
        This differs from the proper SE3 Lie-algebra log (which applies an
        inverse left-Jacobian to the translation), and must match the
        convention the model was trained with.
        """
        t = self.matrix[..., :3, 3]
        w = jaxlie.SO3.from_matrix(self.matrix[..., :3, :3]).log()
        return jnp.concatenate([t, w], axis=-1)

    def exp_map(self, x):
        """Exp map: [translation(3), rotation_axis_angle(3)] -> SE(3).

        Uses the same product-space convention as the PyTorch/Theseus version:
        translation is taken directly and rotation is the SO3 exponential.
        """
        t = x[..., :3]
        w = x[..., 3:]
        R = jaxlie.SO3.exp(w)
        self.matrix = jaxlie.SE3.from_rotation_and_translation(R, t).as_matrix()
        return self

    def to_matrix(self):
        """Return SE(3) matrix."""
        return self.matrix

    def sample(self, batch=1, key=None):
        """Sample random SE(3) transforms."""
        if key is None:
            key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, batch)
        
        rotations = []
        translations = []
        for k in keys:
            k1, k2, k3 = jax.random.split(k, 3)
            angle = jax.random.uniform(k1, (), minval=0, maxval=2 * jnp.pi)
            axis = jax.random.normal(k2, (3,))
            axis = axis / (jnp.linalg.norm(axis) + 1e-8)
            rotation = jaxlie.SO3.exp(angle * axis)
            translation = jax.random.normal(k3, (3,))
            rotations.append(rotation)
            translations.append(translation)
        
        matrices = []
        for rot, trans in zip(rotations, translations):
            se3_obj = jaxlie.SE3.from_rotation_and_translation(rot, trans)
            matrices.append(se3_obj.as_matrix())
        
        return jnp.stack(matrices)
