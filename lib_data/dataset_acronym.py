"""Dataset modules for grasp diffusion in JAX."""
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import jax.numpy as jnp
from scipy.stats import special_ortho_group
import pickle
import h5py
import os
import json
import trimesh
try:
    import open3d as o3d
except ImportError:
    o3d = None
import glob
from lib_data import partial_pc


class AcronymGrasps:
    """Handles grasp data loading from HDF5/JSON files."""

    def __init__(self, filename, data_dir=None):
        self.data_dir = data_dir

        scale = None
        if filename.endswith(".json"):
            data = json.load(open(filename, "r"))
            self.mesh_fname = data["object"].decode("utf-8")
            self.mesh_type = self.mesh_fname.split("/")[1]
            self.mesh_id = self.mesh_fname.split("/")[-1].split(".")[0]
            self.mesh_scale = data["object_scale"] if scale is None else scale
        elif filename.endswith(".h5"):
            data = h5py.File(filename, "r")
            self.mesh_fname = data["object/file"][()].decode("utf-8")
            self.mesh_type = self.mesh_fname.split("/")[1]
            self.mesh_id = self.mesh_fname.split("/")[-1].split(".")[0]
            self.mesh_scale = data["object/scale"][()] if scale is None else scale
        else:
            raise RuntimeError("Unknown file ending:", filename)

        self.grasps, self.success = self.load_grasps(filename)
        good_idxs = np.argwhere(self.success == 1)[:, 0]
        bad_idxs = np.argwhere(self.success == 0)[:, 0]
        self.good_grasps = self.grasps[good_idxs, ...]
        self.bad_grasps = self.grasps[bad_idxs, ...]

    def load_grasps(self, filename):
        if filename.endswith(".json"):
            data = json.load(open(filename, "r"))
            T = np.array(data["transforms"])
            success = np.array(data["quality_flex_object_in_gripper"])
        elif filename.endswith(".h5"):
            data = h5py.File(filename, "r")
            T = np.array(data["grasps/transforms"])
            success = np.array(data["grasps/qualities/flex/object_in_gripper"])
        else:
            raise RuntimeError("Unknown file ending:", filename)
        return T, success

    def load_mesh(self):
        mesh_path_file = os.path.join(self.data_dir, self.mesh_fname)
        mesh = trimesh.load(mesh_path_file, file_type="obj", force="mesh")
        mesh.apply_scale(self.mesh_scale)
        if type(mesh) == trimesh.scene.scene.Scene:
            mesh = trimesh.util.concatenate(mesh.dump())
        return mesh

    def load_mesh_o3d(self):
        mesh_path_file = os.path.join(self.data_dir, self.mesh_fname)
        if o3d is None:
            raise ImportError("open3d is not installed")
        mesh = o3d.io.read_triangle_mesh(mesh_path_file)
        mesh.scale(self.mesh_scale, center=[0, 0, 0])
        return mesh

    def sampled_pc_filename_from_mesh_fname(self):
        mesh_filepath = Path(os.path.join(self.data_dir, self.mesh_fname))
        obj_instance = mesh_filepath.stem
        obj_class = mesh_filepath.parent.stem
        mesh_sampled_pc_dir = Path(self.data_dir) / "mesh_sampled_pc"
        pc_filepath = (
            mesh_sampled_pc_dir / obj_class / f"{obj_instance}_{self.mesh_scale}.npy"
        )
        return pc_filepath

    def write_mesh_sampled_pc(self, n_points=5000):
        mesh = self.load_mesh()
        pc = mesh.sample(n_points)
        npy_filepath = self.sampled_pc_filename_from_mesh_fname()
        if not npy_filepath.parent.exists():
            if not npy_filepath.parent.parent.exists():
                npy_filepath.parent.parent.mkdir(parents=False, exist_ok=True)
            npy_filepath.parent.mkdir(parents=False, exist_ok=True)
        np.save(npy_filepath, pc)

    def sdf_filename_from_mesh_fname(self):
        mesh_fname = self.mesh_fname
        mesh_type = mesh_fname.split("/")[1]
        mesh_name = mesh_fname.split("/")[-1]
        filename = mesh_name.split(".obj")[0]
        sdf_filepath = Path(self.data_dir) / "sdf" / mesh_type / (filename + ".json")
        return sdf_filepath

    def write_sdf_npy_from_json_file(self):
        mesh_scale = self.mesh_scale
        sdf_filepath = self.sdf_filename_from_mesh_fname()
        with open(sdf_filepath, "rb") as f:
            sdf_dict = pickle.load(f)

        loc = sdf_dict["loc"]
        scale = sdf_dict["scale"]
        xyz = (sdf_dict["xyz"] + loc) * scale * mesh_scale
        sdf = sdf_dict["sdf"] * scale * mesh_scale

        xyz_sdf = np.hstack([xyz, sdf.reshape(-1, 1)]).astype(np.float32)
        npy_filepath = sdf_filepath.parent / f"{sdf_filepath.stem}_{mesh_scale}.npy"
        np.save(npy_filepath, xyz_sdf)


def get_grasp_files(data_dir, class_types, filter_good_grasps=True):
    grasps_dir = os.path.join(data_dir, "grasps")
    grasp_files = []
    for class_type_i in class_types:
        cls_grasps_files = sorted(glob.glob(grasps_dir + "/" + class_type_i + "/*.h5"))
        for grasp_file in cls_grasps_files:
            g_obj = AcronymGrasps(grasp_file, data_dir=data_dir)
            if filter_good_grasps and g_obj.good_grasps.shape[0] > 0:
                grasp_files.append(grasp_file)
            elif not filter_good_grasps:
                grasp_files.append(grasp_file)
    return grasp_files


class AcronymPcSdfDataset:
    """PointCloud + SDF + Grasps Dataset for JAX."""

    def __init__(
        self,
        data_dir: str,
        data_split: Dict,
        num_grasps: int = 200,
        num_pts: int = 1000,
        num_pts_dist: Optional[int] = None,
        data_scale: float = 8.0,
        aug_rotation: bool = True,
        one_obj: bool = False,
        partial_pc_subdir: Optional[str] = None,
    ):
        """partial_pc_subdir: train on precomputed partial views (scripts/precompute_partial_pc.py)
        instead of full-surface point clouds."""
        self.data_dir = data_dir
        self.partial_pc_subdir = partial_pc_subdir
        self.num_grasps = num_grasps
        self.num_pts = num_pts
        self.num_pts_dist = num_pts_dist
        self.aug_rotation = aug_rotation
        self.one_obj = one_obj
        self.data_scale = data_scale
        self.use_sdf = num_pts_dist is not None and num_pts_dist > 0

        self.grasp_files = []
        for objcat, objcat_data in data_split.items():
            for objid, fnames in objcat_data.items():
                for fname in fnames:
                    grasp_fp = f"{data_dir}/grasps/{objcat}/{fname}"
                    self.grasp_files.append(grasp_fp)

    def __len__(self):
        return len(self.grasp_files)

    def get_graspobj_for_object(self, obj_idx):
        grasps_obj = AcronymGrasps(
            self.grasp_files[obj_idx], data_dir=self.data_dir
        )
        return grasps_obj

    def _get_grasps(self, grasp_obj):
        rix = np.random.randint(
            low=0, high=grasp_obj.good_grasps.shape[0], size=self.num_grasps
        )
        H_grasps = grasp_obj.good_grasps[rix, ...]
        return H_grasps

    def _get_sdf(self, grasp_obj):
        mesh_scale = grasp_obj.mesh_scale
        sdf_file = grasp_obj.sdf_filename_from_mesh_fname()
        with open(sdf_file, "rb") as handle:
            sdf_dict = pickle.load(handle)

        loc = sdf_dict["loc"]
        scale = sdf_dict["scale"]
        xyz = (sdf_dict["xyz"] + loc) * scale * mesh_scale
        rix = np.random.permutation(xyz.shape[0])
        xyz = xyz[rix[: self.num_pts_dist], :]
        sdf = sdf_dict["sdf"][rix[: self.num_pts_dist]] * scale * mesh_scale
        return xyz, sdf

    def _get_sdf_from_npy(self, grasp_obj):
        sdf_filepath = grasp_obj.sdf_filename_from_mesh_fname()
        mesh_scale = grasp_obj.mesh_scale
        npy_filepath = sdf_filepath.parent / f"{sdf_filepath.stem}_{mesh_scale}.npy"
        xyz_sdf = np.load(npy_filepath, mmap_mode="r")
        rix = np.random.permutation(xyz_sdf.shape[0])
        xyz = xyz_sdf[rix[: self.num_pts_dist], :3]
        sdf = xyz_sdf[rix[: self.num_pts_dist], -1]
        return xyz, sdf

    def _get_mesh_pcl(self, grasp_obj):
        mesh = grasp_obj.load_mesh()
        return mesh.sample(self.num_pts)

    # ----- partial point clouds (vsigd's partial_pc training, from precomputed views) -----
    def _partial_path(self, grasp_obj):
        mesh_fp = Path(grasp_obj.mesh_fname)
        return (Path(self.data_dir) / self.partial_pc_subdir / mesh_fp.parent.name
                / f"{mesh_fp.stem}_{grasp_obj.mesh_scale}.npz")

    def _partial_pc_and_grasps(self, grasp_obj, tries: int = 5):
        """(pc [num_pts, 3] mesh frame, grasps seen by it), or None if no view yields grasps.

        A random view with >= num_pts hits, then upstream's grasp filter (vsigd
        _get_grasps(pc=...)): keep grasps with >= 10 points between the fingers.
        """
        d = np.load(self._partial_path(grasp_obj))
        pts, n_hits = d["pts"], d["n_hits"]
        assert pts.shape[1] >= self.num_pts, f"stored {pts.shape[1]} points/view < num_pts {self.num_pts}"
        valid = np.flatnonzero(n_hits >= self.num_pts)
        if len(valid) == 0:
            return None
        for _ in range(tries):
            k = np.random.choice(valid)
            pc = pts[k][np.random.permutation(pts.shape[1])[: self.num_pts]].astype(np.float32) + d["center"]
            H = self._grasps_seen_by(grasp_obj, pc)
            if H is not None:
                return pc, H
        return None

    def _grasps_seen_by(self, grasp_obj, pc, pts_thres: int = 10, w: int = 10, c_max: int = 5):
        """num_grasps good grasps observed by pc (port of vsigd _get_grasps with pc)."""
        H_all = grasp_obj.good_grasps
        rix = np.random.permutation(H_all.shape[0])
        H_grasps = np.zeros((0, 4, 4), dtype=H_all.dtype)
        s = c = 0
        while True:
            H_samp = H_all[rix[s: s + self.num_grasps * w]]
            H_samp = H_samp[partial_pc.get_pc_mask_per_H(H_samp, pc).sum(-1) >= pts_thres]
            s += self.num_grasps * w
            if H_samp.shape[0] == 0:
                c += 1
                if c >= c_max:
                    return None
                continue
            H_grasps = np.concatenate([H_grasps, H_samp], 0)
            if H_grasps.shape[0] >= self.num_grasps:
                return H_grasps[: self.num_grasps]
            if s >= len(rix):
                s = 0
                c += 1
                if c >= c_max:
                    return None

    def _resample_index(self):
        return 0 if self.one_obj else np.random.randint(len(self))

    def _get_mesh_pcl_from_npy(self, grasp_obj):
        pc_filepath = grasp_obj.sampled_pc_filename_from_mesh_fname()
        pc = np.load(pc_filepath, mmap_mode="r")
        rix = np.random.permutation(pc.shape[0])[: self.num_pts]
        pc = pc[rix]
        assert pc.shape == (self.num_pts, 3)
        return pc

    def __getitem__(self, index):
        if self.one_obj:
            index = 0

        while True:
            grasps_obj = self.get_graspobj_for_object(index)
            if not self.partial_pc_subdir:
                H_grasps = self._get_grasps(grasps_obj)
                pc_surf = self._get_mesh_pcl_from_npy(grasps_obj)
                break
            r = self._partial_pc_and_grasps(grasps_obj)
            if r is not None:
                pc_surf, H_grasps = r
                break
            index = self._resample_index()  # upstream: no view yields grasps -> another object

        if self.use_sdf:
            xyz, sdf = self._get_sdf_from_npy(grasps_obj)

        pc_surf = pc_surf * self.data_scale
        H_grasps[..., :3, -1] = H_grasps[..., :3, -1] * self.data_scale
        if self.use_sdf:
            xyz = xyz * self.data_scale
            sdf = sdf * self.data_scale

        pc_surf_mean = np.mean(pc_surf, axis=0)
        pc_surf = pc_surf - pc_surf_mean
        H_grasps[..., :3, -1] = H_grasps[..., :3, -1] - pc_surf_mean
        if self.use_sdf:
            xyz = xyz - pc_surf_mean

        if self.aug_rotation:
            rand_R = special_ortho_group.rvs(3)
            rand_H = np.eye(4)
            rand_H[:3, :3] = rand_R
            pc_surf = np.einsum("mn,bn->bm", rand_R, pc_surf)
            H_grasps = np.einsum("mn,bnk->bmk", rand_H, H_grasps)
            if self.use_sdf:
                xyz = np.einsum("mn,bn->bm", rand_R, xyz)

        data_sample = {
            "index": jnp.array([index], dtype=jnp.int32),
            "H_grasps": jnp.array(H_grasps, dtype=jnp.float32),
            "pc_surf": jnp.array(pc_surf, dtype=jnp.float32),
            "pc_surf_mean": jnp.array(pc_surf_mean, dtype=jnp.float32),
            "data_scale": self.data_scale,
        }
        if self.use_sdf:
            _data_sample = {
                "sdf_xyz": jnp.array(xyz, dtype=jnp.float32),
                "sdf_dist": jnp.array(sdf, dtype=jnp.float32),
            }
            data_sample.update(_data_sample)
        if self.aug_rotation:
            data_sample["rand_R"] = jnp.array(rand_R, dtype=jnp.float32)

        return data_sample


class AcronymNglodSdfDataset(AcronymPcSdfDataset):
    """Port of vsigd's PointcloudAcronymAndNglodSDFDataset (full point clouds only).

    Reads ``{sdf_data_subdir}/{cat}/{obj}-{trace,near,rand}-*.npy`` + ``-v_center``/
    ``-v_scale`` and returns the per-object domain params MetaVSIGD needs.
    SDF points: 70% near-surface / 30% random, each half positive / half negative.
    With ``partial_pc_subdir`` the point cloud is a precomputed partial view instead
    (vsigd partial_pc training; see AcronymPcSdfDataset._partial_pc_and_grasps).
    """

    def __init__(self, sdf_data_subdir: str, signed_dist: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.sdf_data_path = Path(self.data_dir) / sdf_data_subdir
        assert self.sdf_data_path.exists(), f"missing nglod SDF data: {self.sdf_data_path}"
        self.signed_dist = signed_dist
        assert self.use_sdf, "num_pts_dist must be > 0"

    @staticmethod
    def _pick(pts, sdf, n):
        """n/2 positive + n/2 negative samples (negatives fall back to positives)."""
        pos, neg = sdf[:, 0] > 0, sdf[:, 0] < 0
        if not neg.any():
            neg = pos
        out_p, out_s = [], []
        for m in (pos, neg):
            idx = np.flatnonzero(m)
            idx = idx[np.random.choice(len(idx), n // 2, replace=len(idx) < n // 2)]
            out_p.append(pts[idx]); out_s.append(sdf[idx])
        return out_p, out_s

    def _get_pc_sdf_data(self, grasp_obj):
        fn = grasp_obj.sdf_filename_from_mesh_fname()
        base = str(self.sdf_data_path / Path(fn).parent.stem / Path(fn).stem)
        ld = lambda s: np.load(base + s, mmap_mode="r")
        near_n = int(self.num_pts_dist * 0.7)
        p1, s1 = self._pick(ld("-near-pts.npy"), ld("-near-sdf.npy"), near_n)
        p2, s2 = self._pick(ld("-rand-pts.npy"), ld("-rand-sdf.npy"), self.num_pts_dist - near_n)
        if not self.signed_dist:
            s1[1], s2[1] = -s1[1], -s2[1]
        surf = ld("-trace-pts.npy")
        surf = np.asarray(surf[np.random.permutation(surf.shape[0])[: self.num_pts]])
        xyz = np.concatenate(p1 + p2, 0)
        sdf = np.concatenate(s1 + s2, 0)[:, 0]
        return surf, xyz, sdf, np.load(base + "-v_center.npy"), np.load(base + "-v_scale.npy")

    def __getitem__(self, index):
        if self.one_obj:
            index = 0
        while True:
            g = self.get_graspobj_for_object(index)
            pc, xyz, sdf, center, scale = self._get_pc_sdf_data(g)
            mls = g.mesh_scale
            # sdf-domain -> workspace -> data scale -> recentered (upstream order)
            to_ws = lambda x: x * (mls / scale) + mls * center
            if not self.partial_pc_subdir:
                pc, H = to_ws(pc), np.array(self._get_grasps(g))
                break
            r = self._partial_pc_and_grasps(g)  # partial views are already in the workspace frame
            if r is not None:
                pc, H = r
                break
            index = self._resample_index()

        pc, xyz, sdf = pc * self.data_scale, to_ws(xyz) * self.data_scale, sdf * (mls / scale) * self.data_scale
        H[..., :3, -1] *= self.data_scale
        mean = pc.mean(0)
        pc, xyz = pc - mean, xyz - mean
        H[..., :3, -1] -= mean

        out = {}
        if self.aug_rotation:
            R = special_ortho_group.rvs(3)
            rH = np.eye(4); rH[:3, :3] = R
            pc, xyz = pc @ R.T, xyz @ R.T
            H = np.einsum("mn,bnk->bmk", rH, H)
            out["rand_R"] = jnp.array(R, dtype=jnp.float32)
        f32 = lambda x: jnp.array(x, dtype=jnp.float32)
        out.update({
            "index": jnp.array([index], dtype=jnp.int32),
            "H_grasps": f32(H), "pc_surf": f32(pc), "pc_surf_mean": f32(mean),
            "mesh_load_scale": np.float32(mls), "norm_scale": np.float32(scale),
            "norm_center": f32(center), "data_scale": np.float32(self.data_scale),
            "sdf_xyz": f32(xyz), "sdf_dist": f32(sdf),
        })
        return out
