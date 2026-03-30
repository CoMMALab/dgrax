"""Training module for grasp-diffusion in JAX."""
import argparse
from pathlib import Path
import time

import numpy as np
import flax
from flax import nnx
import jax
import jax.numpy as jnp

from rich import print
from rich.progress import track as rich_trackbar

from lib_nn import meta_modules
from lib_nn import jax_utils
from lib_nn import metrics
from lib_data import gripper_mesh_checks as gcheck
from lib_data import dataset_acronym as ds
from lib_data import vis
from lib_data import common as cmn


DL_PARAMS = {
    "drop_last": False,
    "pin_memory": True,
}

N_EMD = 100
N_CHK = 50
N_VIS = 5


class Trainer:
    def __init__(self, cfg, args):
        cfg_data = cfg["data"]
        cfg_ds = cfg_data["dataset"]
        split_fp = Path(cfg_data["split_fp"])
        split = cmn.parse_yaml_file(split_fp)

        cfg_train = cfg["train"]
        self.render_idxs_train = cfg_train.get("render_idxs", None)
        cfg_val = cfg["val"]
        self.do_val = cfg_val["do"] and not args.one_obj
        self.render_idxs_val = (
            cfg_val.get("render_idxs", None) if self.do_val else None
        )

        cfg_ds_train = cfg_ds.copy()
        cfg_ds_train["data_split"] = split["objects"]["train"]
        cfg_ds_train["one_obj"] = args.one_obj
        cfg_ds_train.update(cfg_train["dataset"])
        self.train_set = ds.AcronymPcSdfDataset(**cfg_ds_train)

        cfg_train_dl = DL_PARAMS.copy()
        cfg_train_dl.update(cfg_train["loader"])
        self.train_loader = DataLoader(self.train_set, **cfg_train_dl)

        if self.do_val:
            cfg_ds_val = cfg_ds.copy()
            cfg_ds_val["data_split"] = split["objects"]["val"]
            cfg_ds_val["one_obj"] = args.one_obj
            cfg_ds_val.update(cfg_val["dataset"])
            self.val_set = ds.AcronymPcSdfDataset(**cfg_ds_val)

            cfg_val_dl = DL_PARAMS.copy()
            cfg_val_dl.update(cfg_val["loader"])
            self.val_loader = DataLoader(self.val_set, **cfg_val_dl)

        cfg_opt = cfg["optimizer"]
        self.total_epochs = cfg_opt["epochs"]
        self.epoch_save_period = cfg_opt["epoch_save_period"]
        self.render_save_period = cfg_opt.get("render_save_period", None)
        self.epoch_now = 0

        cfg_model = cfg["model"]
        self.device = "cuda" if jax.device_count("gpu") > 0 else "cpu"

        cfg_net = cfg_model["network"]
        cfg_samp = cfg_model["sampler"]
        arch = cfg_net.get("arch", None)
        self.model = meta_modules.get_meta_module(arch, cfg_net, cfg_opt, cfg_samp)

        ckpt_dir = Path(cfg_model["ckpt_dir"])
        folder_name = cmn.get_datetime(format=True)
        if args.desc:
            folder_name = f"{folder_name}_{args.desc}"
        self.sess_dir = ckpt_dir / folder_name
        self.sess_dir.mkdir(exist_ok=False)
        self.ckpt_save_dir = self.sess_dir / "checkpoints"
        self.ckpt_save_dir.mkdir()

        if self.render_idxs_train is not None or self.render_idxs_val is not None:
            if args.one_obj:
                self.render_idxs_train = [0]
                self.render_idxs_val = None
            self.render_dir = self.sess_dir / "renders"
            self.render_dir.mkdir(exist_ok=False)

        opt_params = self.model.get_opt_params()
        self.opt = nnx.Optimizer(self.model, opt_params)

        self.lr_sched = None

        self.writer = SummaryWriter(log_dir=str(self.sess_dir / "tensorboard"))

        shutil.copy2(args.cfg, self.sess_dir)

        self.best_val_loss = float("inf")
        self.best_val_loss_denoise = float("inf")

    def per_epoch_metrics(self, metrics_dict, iterations, train_or_val):
        per_epoch_dict = {}
        for key in metrics_dict:
            per_epoch_dict[key + "/" + train_or_val] = (
                metrics_dict[key].item() / float(iterations)
            )
        print_list = [
            " {}: {} ".format(key, "%.4f" % per_epoch_dict[key])
            for key in per_epoch_dict
        ]
        print("|".join(print_list))
        return per_epoch_dict

    def save_checkpoint(self, idx, val_loss, best=False):
        if best:
            save_path = self.ckpt_save_dir / f"ckpt_best.pth"
        else:
            save_path = self.ckpt_save_dir / f"ckpt_{idx:03}_{val_loss}.pth"
        state_dict = {
            "model": self.model.parameters(),
            "opt": self.opt.state_dict(),
            "epoch": idx,
            "val_loss": val_loss,
        }
        if self.lr_sched is not None:
            state_dict["lr_sched"] = self.lr_sched.state_dict()
        jax_utils.jax_save_dict(d=state_dict, filepath=save_path)

    def resume(self, sess_dir):
        ckpt_files = [
            i
            for i in (sess_dir / "checkpoints").glob("*.pth")
            if "best" not in i.name
        ]
        ckpt_files = sorted(ckpt_files, key=lambda x: int(x.name.split("_")[2]))
        ckpt_file = ckpt_files[-1]
        state_dict = jnp.load(ckpt_file)

        self.model.update(state_dict["model"])
        try:
            self.opt.load_state_dict(state_dict["opt"])
        except:
            print(f"[red]x Optimizer state couldn't be loaded[/red]")
        if self.lr_sched is not None and "lr_sched" in state_dict:
            self.lr_sched.load_state_dict(state_dict["lr_sched"])
        else:
            print(f"[red]x LR scheduler not loaded[/red]")
        self.epoch_now = state_dict["epoch"]
        self.best_val_loss = state_dict["val_loss"]

        print(f"Resuming from checkpoint: {ckpt_file}")
        print(f"Epoch: {self.epoch_now}, Best Val Loss: {self.best_val_loss}")

        shutil.copy2(ckpt_file, self.sess_dir / "checkpoints")
        shutil.rmtree(self.sess_dir / "tensorboard")
        shutil.copytree(sess_dir / "tensorboard", self.sess_dir / "tensorboard")

    def log_scalars_to_tensorboard(self, scalar_dict, epoch):
        for key in scalar_dict:
            self.writer.add_scalar(key, scalar_dict[key], epoch)

    def train_step(self, data_batch):
        def loss_fn(model):
            data_batch_jax = jax_utils.tensors_dict_to_device(
                data_batch, device=self.device
            )
            loss, metrics_dict = model.train_step(data_batch_jax)
            return loss, metrics_dict

        grad_fn = nnx.value_and_grad(loss_fn, self.model)
        loss, metrics_dict, grads = grad_fn(self.model)
        self.opt.update(grads)
        return metrics_dict

    def val_step(self, data_batch):
        data_batch_jax = jax_utils.tensors_dict_to_device(
            data_batch, device=self.device
        )
        loss, metrics_dict = self.model.train_step(data_batch_jax)
        return metrics_dict

    def do_epoch(self, epoch, train_or_val):
        assert train_or_val in ["train", "val"], f"Invalid mode: {train_or_val}"
        if train_or_val == "train":
            dataloader = self.train_loader
        else:
            dataloader = self.val_loader

        epoch_metrics_dict = dict()

        for data_batch in rich_trackbar(
            dataloader, description=f"Working on {train_or_val} set"
        ):
            if train_or_val == "train":
                step_dict = self.train_step(data_batch=data_batch)
            else:
                step_dict = self.val_step(data_batch=data_batch)

            for met in step_dict:
                if met not in epoch_metrics_dict:
                    epoch_metrics_dict[met] = jnp.zeros(1, dtype=jnp.float32)
                epoch_metrics_dict[met] += step_dict[met]

        per_epoch_dict = self.per_epoch_metrics(
            metrics_dict=epoch_metrics_dict,
            iterations=len(dataloader),
            train_or_val=train_or_val,
        )
        if train_or_val == "train":
            mem_max_B = jax.jit(lambda: jax.clear_caches())()
            per_epoch_dict["mem_max_GB"] = mem_max_B / (1024**3)

        self.log_scalars_to_tensorboard(scalar_dict=per_epoch_dict, epoch=epoch)
        return per_epoch_dict

    def sample_grasps(self, *args, **kwargs):
        return self.model.sample_grasps(*args, **kwargs)

    @staticmethod
    def cvt_grasp_to_vis_frame(H, pc_mean, data_scale):
        H = H.at[..., :3, -1].set((H[..., :3, -1] + pc_mean) / data_scale)
        return H

    @staticmethod
    def cvt_pc_to_vis_frame(pc, pc_mean, data_scale):
        pc = pc + pc_mean
        pc = pc / data_scale
        return pc

    def do_eval(self, epoch, train_or_val):
        assert train_or_val in ["train", "val"], f"Invalid mode: {train_or_val}"
        if train_or_val == "train":
            dataset = self.train_set
            data_idxs = self.render_idxs_train
        else:
            dataset = self.val_set
            data_idxs = self.render_idxs_val

        if data_idxs is None:
            return

        epoch_metrics_dict = {
            "emd_mu": jnp.zeros(1, dtype=jnp.float32),
            "emd_std": jnp.zeros(1, dtype=jnp.float32),
            "valid_rate": jnp.zeros(1, dtype=jnp.float32),
        }

        for idx in rich_trackbar(
            data_idxs, description=f"Rendering grasps for: {train_or_val} set"
        ):
            g_obj = dataset.get_graspobj_for_object(obj_idx=idx)

            data_sample = dataset[idx]
            data_sample = jax_utils.tensors_dict_to_device(
                data_sample, device=self.device
            )

            pc_surf = data_sample["pc_surf"]
            H_grasps_gt = data_sample["H_grasps"]

            key = jax.random.PRNGKey(123)
            with jax.random.fold_in(key, idx):
                H_grasps_pred = self.sample_grasps(
                    data_sample=data_sample,
                    num_samples=N_EMD,
                )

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
            assert len(H_grasps_pred) == N_EMD
            H_grasps_gt = np.asarray(H_grasps_gt)
            H_grasps_gt = H_grasps_gt[:N_EMD]

            emd_mu, emd_std = metrics.empirical_emd(
                H_grasps_gt, H_grasps_pred, n_grasps=N_EMD
            )

            epoch_metrics_dict["emd_mu"] += emd_mu
            epoch_metrics_dict["emd_std"] += emd_std**2

            grasp_checks = gcheck.check_grasps_on_mesh(
                H_grasps_pred[:N_CHK], mesh=g_obj.load_mesh_o3d()
            )
            valids = grasp_checks["coll_free"] & grasp_checks["in_sv"]

            valid_rate = np.mean(valids)
            epoch_metrics_dict["valid_rate"] += valid_rate

            H_grasps_gt = H_grasps_gt[:N_VIS]
            H_grasps_pred = H_grasps_pred[:N_VIS]

            valids_colors = [
                [c * 255 for c in gcheck._get_clr_for_success(v)]
                for v in valids[:N_VIS]
            ]

            rand_H = np.eye(4, dtype=np.float32)
            if "rand_R" in data_sample.keys():
                rand_H[:3, :3] = np.asarray(data_sample["rand_R"])

            scene_geoms = vis.get_scene_geoms_o3d(
                mesh_obj=g_obj.load_mesh_o3d(),
                pc_surf=np.asarray(pc_surf),
                pc_surf_mean=np.asarray(pc_surf_mean),
                rand_H=rand_H,
                H_grasps_pred=H_grasps_pred,
                H_grasps_pred_colors=valids_colors,
                dataset_scale=dataset.data_scale,
            )

            grasps_obj = dataset.get_graspobj_for_object(idx)
            obj_cat = grasps_obj.mesh_type
            obj_id = grasps_obj.mesh_id
            objcatid = f"{obj_cat}_{obj_id}"

            vis.render_write_o3d(
                scene_geoms,
                self.render_dir
                / f"{train_or_val}_{epoch:06d}_{idx:04d}_{objcatid}.jpg",
            )

        per_epoch_dict = self.per_epoch_metrics(
            epoch_metrics_dict, len(data_idxs), train_or_val
        )
        self.log_scalars_to_tensorboard(scalar_dict=per_epoch_dict, epoch=epoch)

    def train_val_loop(self):
        print("Samples per epoch:")
        print(f"Train: {len(self.train_set)}")
        if self.do_val:
            print(f"Val: {len(self.val_set)}")
        print("Iterations per epoch:")
        print(f"Train: {len(self.train_loader)}")
        if self.do_val:
            print(f"Val: {len(self.val_loader)}")

        for epoch in range(self.epoch_now, self.total_epochs):
            print("-" * 20)
            print(" > Epoch {}/{}".format(epoch + 1, self.total_epochs))

            self.model.at_epoch_begin(epoch)

            self.log_scalars_to_tensorboard(
                {
                    f"lr/param_group_{i}": pg["lr"]
                    for i, pg in enumerate(self.opt.param_groups)
                },
                epoch,
            )

            t0 = cmn.get_datetime()

            train_dict = self.do_epoch(epoch=epoch, train_or_val="train")

            tn = cmn.get_datetime()

            print(" Epoch Time: {}".format(tn - t0))

            if (epoch + 1) % self.epoch_save_period == 0:
                if self.do_val:
                    val_dict = self.do_epoch(epoch=epoch, train_or_val="val")
                else:
                    val_dict = {
                        k.replace("/train", "/val"): v for k, v in train_dict.items()
                    }
                val_loss = val_dict["loss/val"]
                val_loss_denoise = val_dict["loss_denoise/val"]

                self.save_checkpoint(epoch + 1, val_loss)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch + 1, val_loss, best=True)
                if val_loss_denoise < self.best_val_loss_denoise:
                    self.best_val_loss_denoise = val_loss_denoise

            if self.lr_sched is not None:
                self.lr_sched.step(val_loss)
            self.model.at_epoch_end(epoch)

            if (
                self.render_save_period > 0
                and epoch > 0
                and epoch % self.render_save_period == 0
            ):
                self.do_eval(epoch=epoch, train_or_val="train")
                if self.do_val:
                    self.do_eval(epoch=epoch, train_or_val="val")

            self.epoch_now += 1

        self.writer.flush()
        self.writer.close()


def train(args):
    cfg = cmn.parse_yaml_file(filepath=args.cfg)
    cmn.print_highlight(f"Configuration:\n{cfg}\nArgs:\n{args}")

    trainer = Trainer(cfg=cfg, args=args)
    if args.resume_sess:
        trainer.resume(sess_dir=args.resume_sess)
    trainer.train_val_loop()

    cmn.print_highlight(f"[Done] {args.desc}")
    return trainer.best_val_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=Path, required=True, help="Path to config file")
    parser.add_argument(
        "--desc",
        type=str,
        required=False,
        default=cmn.get_datetime(format=True),
        help="Prefix description for run",
    )
    parser.add_argument(
        "--resume-sess",
        type=Path,
        required=False,
        default=False,
        help="Path to session (to resume)",
    )
    parser.add_argument(
        "--one_obj",
        action="store_true",
        help="Use only 1 object (for debugging)",
    )
    args = parser.parse_args()

    train(args)
