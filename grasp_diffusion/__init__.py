"""Grasp synthesis via an SE(3) energy-based diffusion model (JAX/Flax).

Public API:
    from grasp_diffusion import DGrax
"""
from grasp_diffusion.api import DGrax, GraspDiffusion  # GraspDiffusion: back-compat alias

__all__ = ["DGrax", "GraspDiffusion"]
__version__ = "0.1.0"
