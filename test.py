"""Testing module for grasp-diffusion in JAX."""
import time
import argparse
from pathlib import Path
import numpy as np
try:
    import open3d as o3d
except ImportError:
    o3d = None
from flax import nnx
import jax
import jax.numpy as jnp
from rich import print

from train import Trainer
from lib_nn import meta_modules
from lib_nn import langevin_dynamics as langdyn
from lib_nn import jax_utils
from lib_data import gripper_mesh_checks as gcheck
from lib_data import dataset_acronym as ds
from lib_data import vis
from lib_data import common as cmn

N_VIS = 5


class Tester(Trainer):
    def __init__(self, cfg, split_objs, cfg_sampler=None):
        cfg_data = cfg["data"]
        cfg_ds = cfg_data["dataset"]

        cfg_ds_test = cfg_ds.copy()
        cfg_ds_test["data_split"] = split_objs
        cfg_ds_test.update({"aug_rotation": False})
        self.test_set = ds.AcronymPcSdfDataset(**cfg_ds_test)

        cfg_model = cfg["model"]
        devices = jax.devices()
        self.device = "gpu" if any(d.device_kind == "gpu" for d in devices) else "cpu"
        self.ckpt_dir = Path(cfg_model["ckpt_dir"])

        cfg_net = cfg_model["network"]
        arch = cfg_net.get("arch", None)
        self.model = meta_modules.get_meta_module(arch, cfg_net)

        if cfg_sampler is None:
            cfg_sampler = {
                "name": "lang_dyn",
                "params": {"T": 70, "k_steps": 2, "T_fit": 50},
            }
        sampler = langdyn.get_sampler(cfg_sampler["name"])
        self.sampler = sampler(
            model=self.model,
            **cfg_sampler["params"],
        )

        self.sess_dir = None
        self.ckpt_fname = None
        self.save_dir = Path("tests-dir")

    @staticmethod
    def _set_leaf(obj, path_parts, value):
        if not path_parts:
            return

        attr = path_parts[0]
        rest = path_parts[1:]

        if attr.isdigit():
            child = obj[int(attr)]
        else:
            child = getattr(obj, attr)

        if not rest:
            child.value = jnp.array(value, dtype=jnp.float32)
        else:
            Tester._set_leaf(child, rest, value)

    def _load_flat_jax_weights(self, state_dict):
        loaded = 0
        skipped = []

        for key, arr in state_dict.items():
            if key == "points_gripper":
                self.model.points_gripper.value = jnp.array(arr, dtype=jnp.float32)
                loaded += 1
                continue

            parts = key.split(".")

            remapped = []
            i = 0
            while i < len(parts):
                p = parts[i]
                if (
                    i + 1 < len(parts)
                    and parts[i + 1].isdigit()
                    and p in ("time_embed", "x_embed", "energy_net")
                ):
                    remapped.append(p)
                    remapped.append("layers")
                    i += 1
                else:
                    remapped.append(p)
                    i += 1

            try:
                self._set_leaf(self.model, remapped, arr)
                loaded += 1
            except Exception as exc:
                skipped.append((key, str(exc)))

        print(f"+ Loaded flat JAX weights: {loaded} tensors")
        if skipped:
            print(f"- Skipped tensors: {len(skipped)}")
            for key, reason in skipped[:5]:
                print(f"  * {key}: {reason}")

    def _resolve_ckpt_path(self, sess_dir, ckpt_fname):
        ckpt_path = Path(ckpt_fname)
        if ckpt_path.is_absolute() and ckpt_path.exists():
            return ckpt_path

        sess_path = Path(sess_dir)
        candidates = [
            self.ckpt_dir / sess_path / "checkpoints" / ckpt_fname,
            self.ckpt_dir / "checkpoints" / ckpt_fname,
            self.ckpt_dir / "jax_weights" / ckpt_fname,
            sess_path / "checkpoints" / ckpt_fname,
            sess_path / "jax_weights" / ckpt_fname,
            Path(ckpt_fname),
        ]

        unique_candidates = []
        seen = set()
        for cand in candidates:
            key = str(cand)
            if key in seen:
                continue
            seen.add(key)
            unique_candidates.append(cand)

        for cand in unique_candidates:
            if cand.exists():
                return cand

        searched = "\n - ".join(str(c) for c in unique_candidates)
        raise FileNotFoundError(f"Checkpoint file not found. Looked in:\n - {searched}")

    def load_ckpt(self, sess_dir, ckpt_fname):
        print(f"> Session: {sess_dir}")
        print(f"- Loading checkpoint: {ckpt_fname}")

        self.sess_dir = Path(sess_dir).name
        self.ckpt_fname = ckpt_fname
        ckpt_path = self._resolve_ckpt_path(sess_dir=sess_dir, ckpt_fname=ckpt_fname)
        print(f"- Resolved checkpoint path: {ckpt_path}")

        state_dict = np.load(ckpt_path, allow_pickle=True)
        state_dict = dict(state_dict)

        if "model" in state_dict:
            model_state = state_dict["model"]
            if isinstance(model_state, np.ndarray) and model_state.shape == ():
                model_state = model_state.item()
            self.model.update(model_state)

            epoch = state_dict.get("epoch", "?")
            val_loss = state_dict.get("val_loss", "?")
            print(f"+ Loaded @ epoch {epoch} (loss: {val_loss})")
        else:
            self._load_flat_jax_weights(state_dict)
            print("+ Loaded converted JAX weight archive (no epoch/loss metadata)")

    def sample_grasps(self, data_sample, num_samples=10, key=None):
        pc_surf = data_sample["pc_surf"]
        pc_surf = pc_surf[None, ...]

        self.model.precompute_pc_feats(pc_surf=pc_surf)

        H = self.sampler.sample(batch_size=num_samples, key=key)

        self.model.unset_precompute()
        return H

    def test_on_dataset(
        self,
        num_samples=100,
        render=True,
        save_render=True,
        desc="",
    ):
        if o3d is None:
            render = False
            save_render = False
            print("Warning: open3d not installed, skipping visualization")
        
        print(f"Full dataset size: {len(self.test_set)}")

        save_dir_stem = self.ckpt_fname
        if desc:
            save_dir_stem += f"-{desc}"
        save_path = self.save_dir / self.sess_dir / save_dir_stem
        save_path.mkdir(exist_ok=True, parents=True)

        sampling_times = []
        valid_rates = []
        for idx in range(len(self.test_set)):
            grasps_obj = self.test_set.get_graspobj_for_object(idx)
            obj_cat = grasps_obj.mesh_type
            obj_id = grasps_obj.mesh_id
            objcatid = f"{obj_cat}_{obj_id}"
            mesh_scale = self.test_set.get_graspobj_for_object(idx).mesh_scale

            print(f"Processing idx: {idx} | {objcatid}")

            data_sample = self.test_set[idx]
            data_sample = jax_utils.tensors_dict_to_device(
                data_sample, device=self.device
            )

            pc_surf = data_sample["pc_surf"]
            H_grasps_gt = data_sample["H_grasps"]

            t0 = time.perf_counter()

            H_grasps_pred = self.sample_grasps(
                data_sample=data_sample,
                num_samples=num_samples,
                key=jax.random.PRNGKey(idx),
            )

            t1 = time.perf_counter()
            tdelta = t1 - t0
            print(" - Sampling time:", tdelta)
            sampling_times.append(tdelta)

            pc_surf = data_sample["pc_surf"]
            pc_surf_mean = data_sample["pc_surf_mean"]
            data_scale = data_sample["data_scale"]

            pc_surf = self.cvt_pc_to_vis_frame(pc_surf, pc_surf_mean, data_scale)

            H_grasps_pred = self.cvt_grasp_to_vis_frame(
                H_grasps_pred, pc_surf_mean, data_scale
            )

            H_grasps_gt = data_sample["H_grasps"]
            H_grasps_gt = self.cvt_grasp_to_vis_frame(
                H_grasps_gt, pc_surf_mean, data_scale
            )

            H_grasps_pred = np.asarray(H_grasps_pred)
            H_grasps_gt = np.asarray(H_grasps_gt)
            H_grasps_gt = H_grasps_gt[:num_samples]

            assert len(H_grasps_pred) == num_samples
            assert len(H_grasps_gt) == num_samples

            grasp_checks = gcheck.check_grasps_on_mesh(
                H_grasps_pred, mesh=grasps_obj.load_mesh_o3d()
            )
            valids = grasp_checks["coll_free"] & grasp_checks["in_sv"]

            valid_rate_mean = np.mean(valids)
            print(" - Valid rate:", valid_rate_mean)
            valid_rates.append(valid_rate_mean)

            H_grasps_4sim = H_grasps_gt.copy()
            H_grasps_pred_4sim = H_grasps_pred.copy()

            np.save(
                save_path / f"{objcatid}-s{mesh_scale}-grasp-pred.npy",
                H_grasps_pred_4sim,
            )
            np.save(save_path / f"{objcatid}-s{mesh_scale}-grasp-gt.npy", H_grasps_4sim)
            np.save(
                save_path / f"{objcatid}-s{mesh_scale}-valids.npy",
                valids,
            )

            if not render:
                continue

            H_grasps_gt = H_grasps_gt[:N_VIS]
            H_grasps_pred = H_grasps_pred[:N_VIS]

            valids_colors = [
                [c * 255 for c in gcheck._get_clr_for_success(v)]
                for v in valids[:N_VIS]
            ]

            rand_H = np.eye(4, dtype=np.float32)
            if "rand_H" in data_sample.keys():
                rand_H[:3, :3] = np.asarray(data_sample["rand_R"])

            scene_geoms = vis.get_scene_geoms_o3d(
                mesh_obj=grasps_obj.load_mesh_o3d(),
                pc_surf=np.asarray(pc_surf),
                pc_surf_mean=np.asarray(pc_surf_mean),
                rand_H=rand_H,
                H_grasps_pred=H_grasps_pred,
                H_grasps_pred_colors=valids_colors,
                dataset_scale=self.test_set.data_scale,
            )

            if save_render:
                vis.render_write_o3d(scene_geoms, save_path / f"render-{objcatid}.jpg")
            else:
                geoms = [v for g in scene_geoms for k, v in g.items()]
                o3d.visualization.draw_geometries(geoms)

        sampling_time = f"{np.mean(sampling_times)} +- {np.std(sampling_times)}"
        valid_rate = f"{np.mean(valid_rates)} +- {np.std(valid_rates)}"
        print(f">> Sampling time: {sampling_time}")
        print(f">> Valid rate: {valid_rate}")

        sess_metadata = {
            "session_name": self.sess_dir,
            "ckpt_filename": self.ckpt_fname,
            "sampling_time": sampling_time,
            "valid_rate": valid_rate,
            "num_objects": len(valid_rates),
            "num_grasps_per_object": num_samples,
        }
        cmn.write_yaml_file(data=sess_metadata, filepath=save_path / "test-info.yaml")


def test(args):
    print(f"> Session path: {args.cfg_dir}")

    assert args.cfg_dir.exists(), f"Session directory not found: {args.cfg_dir}"
    cfg_fp = list(args.cfg_dir.glob("*.yml"))
    assert len(cfg_fp) == 1, f"Found {len(cfg_fp)} config files in {args.cfg_dir}"
    cfg_fp = cfg_fp[0]

    cfg = cmn.parse_yaml_file(filepath=cfg_fp)
    cmn.print_highlight(f"Configuration:\n{cfg}")

    if args.split == "train":
        split_fp = Path(cfg["data"]["split_fp"])
        split_objs = cmn.parse_yaml_file(split_fp)["objects"]["train"]
    elif args.split == "val":
        split_fp = Path(cfg["data"]["split_fp"])
        split_objs = cmn.parse_yaml_file(split_fp)["objects"]["val"]
    elif args.split == "test":
        split_fp = Path("data-splits") / "curated-test.yml"
        split_objs = cmn.parse_yaml_file(split_fp)["objects"]

    cfg_sampler = None
    if args.sampler_cfg is not None:
        cfg_sampler = cmn.parse_yaml_file(args.sampler_cfg)

    tester = Tester(cfg=cfg, split_objs=split_objs, cfg_sampler=cfg_sampler)
    tester.save_dir = tester.save_dir / f"{args.split}-split"
    tester.load_ckpt(args.cfg_dir.name, args.ckpt_fname)
    tester.test_on_dataset(
        num_samples=args.num_samples, render=True, save_render=True, desc=args.desc
    )

    cmn.print_highlight(f"[Done] {args.cfg_dir.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg-dir", type=Path, required=True)
    parser.add_argument("--ckpt-fname", type=str, required=True)
    parser.add_argument("--sampler-cfg", type=Path, required=False)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument(
        "--split", type=str, default="test", choices=["train", "val", "test"]
    )
    parser.add_argument("--desc", type=str, default="")
    args = parser.parse_args()

    test(args)
