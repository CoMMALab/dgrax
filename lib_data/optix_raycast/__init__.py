"""OptiX GPU raycaster for partial point clouds (same camera model as lib_data.partial_pc).

Build once with ``lib_data/optix_raycast/build.sh`` (needs the OptiX SDK headers; the runtime
ships with the NVIDIA driver). Single global OptiX state: one process, one thread, one mesh at
a time.
"""
import ctypes
from pathlib import Path

import numpy as np

from lib_data import partial_pc as P

_DIR = Path(__file__).resolve().parent
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    so, ptx = _DIR / "libraycast.so", _DIR / "raycast_programs.ptx"
    if not (so.exists() and ptx.exists()):
        raise RuntimeError(f"OptiX raycaster not built: run {_DIR / 'build.sh'}")
    lib = ctypes.CDLL(str(so))
    lib.orc_last_error.restype = ctypes.c_char_p
    f32p, i32p, u32p = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.float32, np.int32, np.uint32))
    lib.orc_set_mesh.argtypes = [f32p, ctypes.c_int, u32p, ctypes.c_int]
    lib.orc_render.argtypes = [f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
                               ctypes.c_float, ctypes.c_float, ctypes.c_int, f32p, i32p]
    _check(lib, lib.orc_init(str(ptx).encode()), "orc_init")
    _lib = lib
    return lib


def _check(lib, rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed ({rc}): {lib.orc_last_error().decode()}")


def render_partial_pointclouds_gpu(mesh, camera_poses, fx=P.FX, fy=P.FY, width=P.WIDTH, height=P.HEIGHT,
                                   near=P.NEAR, far=P.FAR, views_per_launch=100, cap=65536,
                                   return_pixels=False):
    """GPU equivalent of calling ``partial_pc.render_partial_pointcloud`` once per pose.

    mesh: trimesh.Trimesh (world frame); camera_poses: [N, 4, 4] world-from-camera.
    Returns a list of N float32 arrays [M_k, 3] of first-hit points, ordered by pixel
    (row-major, like the CPU renderer); with return_pixels, also the int32 pixel indices.
    ``cap`` bounds the hits per view (raises if exceeded). The default 65536 always suffices for
    the partial_pc camera: the mesh fits in a sphere of radius |extents|/2 seen from distance
    |extents|, a disc of radius ~0.58 fx = 115 px, i.e. < 42k pixels at fx = 200.
    """
    lib = _load()
    v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    f = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    _check(lib, lib.orc_set_mesh(v, len(v), f, len(f)), "orc_set_mesh")
    poses = np.asarray(camera_poses, dtype=np.float64)
    flat = np.concatenate([poses[:, :3, :3].reshape(-1, 9), poses[:, :3, 3]], 1).astype(np.float32)
    nb = min(views_per_launch, len(flat))
    out = np.empty((nb, cap, 4), np.float32)
    counts = np.empty(nb, np.int32)
    pts, pix = [], []
    for s in range(0, len(flat), nb):
        chunk = np.ascontiguousarray(flat[s:s + nb])
        _check(lib, lib.orc_render(chunk, len(chunk), width, height, fx, fy, near, far, cap, out, counts), "orc_render")
        for k in range(len(chunk)):
            n = int(counts[k])
            if n > cap:
                raise RuntimeError(f"view {s + k}: {n} hits exceed cap {cap}")
            hit = out[k, :n]
            idx = hit[:, 3].view(np.int32)
            order = np.argsort(idx, kind="stable")
            pts.append(hit[order, :3].copy())
            pix.append(idx[order].copy())
    return (pts, pix) if return_pixels else pts
