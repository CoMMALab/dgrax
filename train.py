"""Training module for grasp-diffusion in JAX.

Faithful JAX/Flax-NNX port of the PyTorch baseline trainer. Only the
``feat_net`` and ``energy_net`` are optimized; the VNN ``vision_encoder`` and
the gripper ``points_gripper`` buffer are frozen (as in the source, where
``get_opt_params`` returns only feat_net + energy_net params).
"""
import argparse
import pickle
import shutil
from pathlib import Path

import numpy as np
import flax
from flax import nnx
import jax
import jax.numpy as jnp
import optax

from rich import print
from rich.progress import track as rich_trackbar

try:  # tensorboard is optional; fall back to a dependency-free JSONL logger
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # ModuleNotFoundError if `tensorboard` is not installed
    SummaryWriter = None

from lib_nn import meta_modules
from lib_nn import jax_utils
from lib_nn import metrics
from lib_data import gripper_mesh_checks as gcheck
from lib_data import dataset_acronym as ds
from lib_data import vis
from lib_data import common as cmn


N_EMD = 100
N_CHK = 50
N_VIS = 5

def trainable_filter(lrs):
    """Params of every module group with a positive LR in ``lr_per_group``.

    Baseline: vision_encoder + feat_net + energy_net (SE3DIF trains the VNN
    encoder end-to-end). VSIGD: pointnet/vae_model have LR -1 -> frozen.
    """
    groups = [g for g, lr in lrs.items() if lr is not None and lr > 0]
    return nnx.All(nnx.Param, nnx.Any(*[nnx.PathContains(g) for g in groups]))


def make_train_step(wrt):
    @nnx.jit
    def jit_train_step(model, optimizer, data_batch, key):
        def loss_fn(m):
            return m.train_step(data_batch, key)

        (_, metrics_dict), grads = nnx.value_and_grad(
            loss_fn, argnums=nnx.DiffState(0, wrt), has_aux=True
        )(model)
        optimizer.update(model, grads)
        return metrics_dict

    return jit_train_step


@nnx.jit
def jit_eval_step(model, data_batch, key):
    """One compiled validation step (no parameter update; dropout disabled)."""
    _, metrics_dict = model.eval_step(data_batch, key)
    return metrics_dict


class JsonlWriter:
    """Minimal SummaryWriter fallback: appends scalars to a JSONL file.

    Used when `tensorboard` is not installed. Install tensorboard on the cloud
    box for real TensorBoard logs; this keeps local runs functional meanwhile.
    """

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.log_dir / "scalars.jsonl", "a")

    def add_scalar(self, key, value, step):
        import json

        self._fp.write(json.dumps({"step": int(step), "key": key, "value": float(value)}) + "\n")

    def flush(self):
        self._fp.flush()

    def close(self):
        self._fp.close()


class DataLoader:
    """Minimal in-process loader yielding collated dict batches as jnp arrays.

    Mirrors the torch DataLoader surface used by the trainer (batch_size,
    shuffle, drop_last). ``num_workers`` is accepted but ignored (single
    process); add multiprocessing prefetch for faster cloud training if needed.
    """

    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False, **_ignored):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self):
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    @staticmethod
    def _collate(samples):
        batch = {}
        for key in samples[0]:
            vals = [np.asarray(s[key]) for s in samples]
            batch[key] = jnp.asarray(np.stack(vals, axis=0))
        return batch

    def __iter__(self):
        idxs = np.arange(len(self.dataset))
        if self.shuffle:
            np.random.shuffle(idxs)
        for i in range(0, len(idxs), self.batch_size):
            batch_idx = idxs[i : i + self.batch_size]
            if self.drop_last and len(batch_idx) < self.batch_size:
                break
            samples = [self.dataset[int(j)] for j in batch_idx]
            yield self._collate(samples)


def _cond_fn_mask(params):
    """True for FiLM conditioner params (upstream's weight-decayed group)."""
    return jax.tree_util.tree_map_with_path(
        lambda p, _: "cond_fn" in jax.tree_util.keystr(p), params
    )


def load_encoder_weights(model, npz_path):
    """Load only pointnet.* / vae_model.* arrays from a converted VSIGD npz."""
    from scripts.jax_inference_vsigd import _set_leaf

    data = np.load(npz_path)
    keys = [k for k in data.files if k.startswith(("pointnet.", "vae_model."))]
    assert keys, f"no encoder weights in {npz_path}"
    for k in keys:
        _set_leaf(model, k.split("."), data[k])
    print(f"> Loaded {len(keys)} frozen encoder arrays from {npz_path}")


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

        # ----- datasets -----
        cfg_ds_train = cfg_ds.copy()
        cfg_ds_train["data_split"] = split["objects"]["train"]
        cfg_ds_train["one_obj"] = args.one_obj
        cfg_ds_train.update(cfg_train["dataset"])
        DS = ds.AcronymNglodSdfDataset if "sdf_data_subdir" in cfg_ds else ds.AcronymPcSdfDataset
        self.train_set = DS(**cfg_ds_train)
        self.train_loader = DataLoader(self.train_set, **cfg_train["loader"])

        if self.do_val:
            cfg_ds_val = cfg_ds.copy()
            cfg_ds_val["data_split"] = split["objects"]["val"]
            cfg_ds_val["one_obj"] = args.one_obj
            cfg_ds_val.update(cfg_val["dataset"])
            self.val_set = DS(**cfg_ds_val)
            self.val_loader = DataLoader(self.val_set, **cfg_val["loader"])

        # ----- model -----
        cfg_opt = cfg["optimizer"]
        self.total_epochs = cfg_opt["epochs"]
        self.epoch_save_period = cfg_opt["epoch_save_period"]
        self.render_save_period = cfg_opt.get("render_save_period", None)
        self.epoch_now = 0

        cfg_model = cfg["model"]
        self.device = "gpu" if jax.device_count("gpu") > 0 else "cpu"

        cfg_net = cfg_model["network"]
        cfg_samp = cfg_model["sampler"]
        arch = meta_modules.canonical_arch(cfg_net.get("arch", None))
        self.model = meta_modules.get_meta_module(arch, cfg_net, cfg_opt, cfg_samp)

        # ----- session dirs -----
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

        # frozen pretrained encoder (VSIGD): load pointnet + VAE from the converted npz
        enc_npz = cfg_model.get("encoder_weights", None)
        if enc_npz is not None:
            load_encoder_weights(self.model, enc_npz)

        # ----- optimizer -----
        lrs = cfg_opt["lr_per_group"]
        self.wrt = trainable_filter(lrs)
        active = {lr for lr in lrs.values() if lr is not None and lr > 0}
        # ponytail: single LR; per-group LRs need optax.multi_transform
        assert len(active) == 1, f"per-group LRs differ: {lrs}"
        self.lr = active.pop()
        amsgrad = cfg_opt.get("ams_grad", cfg_opt.get("amsgrad", False))
        tx = optax.amsgrad(self.lr) if amsgrad else optax.adam(self.lr)
        if arch == "vsigd":
            # upstream: torch Adam(weight_decay=1e-4) (coupled L2) on FiLM cond_fn params
            tx = optax.chain(optax.add_decayed_weights(1e-4, mask=_cond_fn_mask), tx)
        self.opt = nnx.Optimizer(self.model, tx, wrt=self.wrt)
        self._jit_train_step = make_train_step(self.wrt)

        self.lr_sched = None
        self.rng_key = jax.random.PRNGKey(cfg_opt.get("seed", 0))

        tb_dir = str(self.sess_dir / "tensorboard")
        self.writer = SummaryWriter(log_dir=tb_dir) if SummaryWriter else JsonlWriter(tb_dir)
        shutil.copy2(args.cfg, self.sess_dir)

        self.best_val_loss = float("inf")
        self.best_val_loss_denoise = float("inf")

    def _next_key(self):
        self.rng_key, sub = jax.random.split(self.rng_key)
        return sub

    def per_epoch_metrics(self, metrics_dict, iterations, train_or_val):
        per_epoch_dict = {}
        for key in metrics_dict:
            per_epoch_dict[key + "/" + train_or_val] = float(
                metrics_dict[key]
            ) / float(iterations)
        print_list = [
            " {}: {} ".format(key, "%.4f" % per_epoch_dict[key])
            for key in per_epoch_dict
        ]
        print("|".join(print_list))
        return per_epoch_dict

    # ------------------------------------------------------------------ ckpt
    def _model_state(self):
        # all weights incl. frozen encoder / Fourier W, so a ckpt is self-contained
        return nnx.state(self.model, nnx.Any(nnx.Param, jax_utils.Frozen))

    def save_checkpoint(self, idx, val_loss, best=False):
        if best:
            save_path = self.ckpt_save_dir / "ckpt_best.pth"
        else:
            save_path = self.ckpt_save_dir / f"ckpt_{idx:03}_{val_loss}.pth"
        payload = {
            # pure numpy dicts: loadable under other flax/jax versions
            "model": {"__format__": "pure", "state": jax_utils.state_to_pure(self._model_state())},
            "opt": {"__format__": "pure", "state": jax_utils.state_to_pure(nnx.state(self.opt))},
            "epoch": idx,
            "val_loss": float(val_loss),
        }
        with open(save_path, "wb") as f:
            pickle.dump(payload, f)

    def resume(self, sess_dir):
        ckpt_files = [
            i
            for i in (sess_dir / "checkpoints").glob("*.pth")
            if "best" not in i.name
        ]
        ckpt_files = sorted(ckpt_files, key=lambda x: int(x.name.split("_")[1]))
        ckpt_file = ckpt_files[-1]
        with open(ckpt_file, "rb") as f:
            payload = pickle.load(f)

        model_state = jax_utils.load_state_payload(self._model_state(), payload["model"])
        nnx.update(self.model, model_state)
        try:
            opt_state = jax_utils.load_state_payload(nnx.state(self.opt), payload["opt"])
            nnx.update(self.opt, opt_state)
        except Exception:
            print("[red]x Optimizer state couldn't be loaded[/red]")
        self.epoch_now = payload["epoch"]
        self.best_val_loss = payload["val_loss"]

        print(f"Resuming from checkpoint: {ckpt_file}")
        print(f"Epoch: {self.epoch_now}, Best Val Loss: {self.best_val_loss}")

        shutil.copy2(ckpt_file, self.sess_dir / "checkpoints")
        shutil.rmtree(self.sess_dir / "tensorboard")
        shutil.copytree(sess_dir / "tensorboard", self.sess_dir / "tensorboard")

    def log_scalars_to_tensorboard(self, scalar_dict, epoch):
        for key in scalar_dict:
            self.writer.add_scalar(key, scalar_dict[key], epoch)

    # ------------------------------------------------------------------ steps
    def train_step(self, data_batch):
        data_batch = jax_utils.tensors_dict_to_device(data_batch, device=self.device)
        step_key = self._next_key()
        return self._jit_train_step(self.model, self.opt, data_batch, step_key)

    def val_step(self, data_batch):
        data_batch = jax_utils.tensors_dict_to_device(data_batch, device=self.device)
        step_key = self._next_key()
        return jit_eval_step(self.model, data_batch, step_key)

    def do_epoch(self, epoch, train_or_val):
        assert train_or_val in ["train", "val"], f"Invalid mode: {train_or_val}"
        dataloader = self.train_loader if train_or_val == "train" else self.val_loader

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
                    epoch_metrics_dict[met] = jnp.zeros((), dtype=jnp.float32)
                epoch_metrics_dict[met] += step_dict[met]

        per_epoch_dict = self.per_epoch_metrics(
            metrics_dict=epoch_metrics_dict,
            iterations=len(dataloader),
            train_or_val=train_or_val,
        )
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
            "emd_mu": jnp.zeros((), dtype=jnp.float32),
            "emd_std": jnp.zeros((), dtype=jnp.float32),
            "valid_rate": jnp.zeros((), dtype=jnp.float32),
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

            H_grasps_pred = self.sample_grasps(
                data_sample=data_sample,
                num_samples=N_EMD,
                key=self._next_key(),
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
            if hasattr(self.model, "set_epoch"):
                self.model.set_epoch(epoch)
            print("-" * 20)
            print(" > Epoch {}/{}".format(epoch + 1, self.total_epochs))


            self.log_scalars_to_tensorboard({"lr/param_group_0": self.lr}, epoch)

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
                val_loss_denoise = val_dict.get("loss_denoise/val", val_loss)

                self.save_checkpoint(epoch + 1, val_loss)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch + 1, val_loss, best=True)
                if val_loss_denoise < self.best_val_loss_denoise:
                    self.best_val_loss_denoise = val_loss_denoise

            if self.lr_sched is not None:
                self.lr_sched.step(val_loss)

            if (
                self.render_save_period
                and self.render_save_period > 0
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
