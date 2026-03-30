"""Gripper mesh validation and checks for JAX."""
from pathlib import Path
import numpy as np
import matplotlib.cm as cm
import pandas as pd
try:
    import open3d as o3d
except ImportError:
    o3d = None
import trimesh
from trimesh.collision import CollisionManager
from rich import print
from rich.progress import track as rich_trackbar
from lib_data.gripper import GripperGroup


DS_SCALE = 1.0
GRAY = 0.8
PANDA = True


def _get_clr_for_success(s):
    assert s in [0, 1]
    s = 0.5 * s
    colors = cm.get_cmap("viridis")(s)[:3]
    return colors


def o3d_to_trimesh(mesh_o3d):
    vertices = np.asarray(mesh_o3d.vertices, dtype=np.float32)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.float32)
    mesh_trimesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    return mesh_trimesh


class GripperMesh:
    def __init__(self, body, swept_vol):
        self.body = body
        self.swept_vol = swept_vol
        self.body_tm = None
        self.swept_vol_tm = None
        self.compute_vertex_normals()
        self.add_tm()

    def compute_vertex_normals(self):
        self.body.compute_vertex_normals()
        self.swept_vol.compute_vertex_normals()

    def add_tm(self):
        self.body_tm = o3d_to_trimesh(self.body)
        self.swept_vol_tm = o3d_to_trimesh(self.swept_vol)


def grasps_as_meshes(H):
    G = GripperGroup(scale=1.0)
    G.update_H(H)
    g_geoms = G.get_gripper_meshes(panda=PANDA)
    g_sv = G.get_gripper_swept_volumes()

    g_meshes = []
    for g, sv in zip(g_geoms, g_sv):
        sv.paint_uniform_color([1, 0, 0])
        gmesh = GripperMesh(body=g, swept_vol=sv)
        g_meshes.append(gmesh)
    return g_meshes


class GraspValidator:
    def __init__(self, mesh):
        if isinstance(mesh, o3d.geometry.TriangleMesh):
            mesh = o3d_to_trimesh(mesh)
        self.cm = CollisionManager()
        self.cm.add_object("object_to_grasp", mesh)

    def is_coll(self, mesh_in):
        return self.cm.in_collision_single(mesh_in)

    def validate(self, H):
        g_meshes = grasps_as_meshes(H)

        checks = {
            "coll_free": [],
            "in_sv": [],
        }
        for gmesh in g_meshes:
            coll_free = not self.is_coll(gmesh.body_tm)
            in_sv = self.is_coll(gmesh.swept_vol_tm)

            checks["coll_free"].append(coll_free)
            checks["in_sv"].append(in_sv)

        for k, v in checks.items():
            checks[k] = np.array(v, dtype=np.bool_)
        return checks


def vis_grasps_on_mesh(mesh, H, checks=None):
    G = GripperGroup(scale=1.0)
    G.update_H(H)
    g_geoms = G.get_gripper_meshes(panda=PANDA)
    g_sv = G.get_gripper_swept_volumes()

    if checks is not None:
        checks = checks["coll_free"] & checks["in_sv"]
        assert len(checks) == len(g_geoms)

    idx = 0
    for g, sv in zip(g_geoms, g_sv):
        if checks is not None:
            colors = _get_clr_for_success(checks[idx])
            g.paint_uniform_color(colors)
        g.compute_vertex_normals()
        idx += 1


def load_mesh_o3d(mesh_fp, mesh_scale):
    mesh = o3d.io.read_triangle_mesh(mesh_fp)
    mesh.scale(mesh_scale, center=[0, 0, 0])
    return mesh


def parse_filepath(fp: Path):
    objcatid = fp.name.split("-")[0]
    obj_cat = objcatid.split("_")[0]
    obj_id = objcatid.split("_")[1]

    if "e-" in fp.name.split("-s")[1]:
        mesh_scale = "-".join(fp.name.split("-")[1:3])
        assert "s" in mesh_scale
        mesh_scale = float(mesh_scale.replace("s", ""))
    else:
        mesh_scale = fp.name.split("-")[1]
        assert "s" in mesh_scale
        mesh_scale = float(mesh_scale.replace("s", ""))
    return objcatid, obj_cat, obj_id, mesh_scale


def get_mesh_filepath(obj_cat, obj_id):
    mesh_fp = Path("data-dir") / "meshes" / obj_cat / f"{obj_id}.obj"
    return mesh_fp


def check_grasps_on_mesh(H, mesh, headless=True):
    gval = GraspValidator(mesh)
    checks = gval.validate(H)

    if not headless:
        vis_grasps_on_mesh(mesh, H, checks)
    return checks


def check_file(grasp_file, n_grasps=100, headless=True):
    H_pred = np.load(grasp_file)[:n_grasps]

    objcatid, obj_cat, obj_id, mesh_scale = parse_filepath(fp=grasp_file)
    mesh_fp = get_mesh_filepath(obj_cat, obj_id)
    assert mesh_fp.exists()
    mesh = load_mesh_o3d(mesh_fp, mesh_scale)

    checks = check_grasps_on_mesh(H_pred, mesh, headless=headless)
    return checks


def check_dir(grasp_dir, n_grasps=100, headless=True, pred_or_gt="pred", save_fp=None):
    grasp_files = list(grasp_dir.glob(f"*-grasp-{pred_or_gt}.npy"))
    print(f"Found {len(grasp_files)} grasp files in directory: {grasp_dir}")

    df_checks = {
        "grasp_fp": [],
        "valid_rate": [],
        "coll_free": [],
        "in_sv": [],
    }

    for grasp_file in rich_trackbar(grasp_files):
        checks = check_file(grasp_file, n_grasps=n_grasps, headless=headless)

        valids = checks["coll_free"] & checks["in_sv"]
        valid_rate = np.mean(valids)

        df_checks["grasp_fp"].append(grasp_file.name)
        df_checks["coll_free"].append(np.mean(checks["coll_free"]))
        df_checks["in_sv"].append(np.mean(checks["in_sv"]))
        df_checks["valid_rate"].append(valid_rate)

    df = pd.DataFrame(df_checks)
    mean_valid_rate = df["valid_rate"].mean()
    print(f"Mean valid rate: {mean_valid_rate:.2f}")

    if save_fp is not None:
        df.to_csv(save_fp, index=False)
        print(f"> Saved checks to: {save_fp}")
