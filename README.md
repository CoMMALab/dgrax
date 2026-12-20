# Diffusion Based Grasping in JAX (D-Grax)

JAX/Flax NNX implementations of three SE(3) grasp generators, behind one small
`generate` / `score` API that drops into a planning pipeline:

| Architecture | Paper | Sampling | `score()` |
|---|---|---|---|
| `"SE3DiffField"` | SE(3)-DiffusionFields [1] | Langevin diffusion | yes |
| `"vsigd"` | Variational Shape Inference for Grasp Diffusion [2] | Langevin diffusion | yes |
| `"GraspMF"` | Lie Group-Constrained MeanFlow [3] | 1 to 5 steps | no |

Each comes in a full point-cloud and a partial (single-view) point-cloud variant.

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/CoMMALab/grasp-diffusion-jax.git
cd grasp-diffusion-jax

python -m venv .venv && source .venv/bin/activate   # or a conda env
pip install -e ".[cuda]"     # NVIDIA GPU (CUDA 12)
# pip install -e .           # CPU only
```

That gives you the library (`generate` / `score`). Optional extras:

| Extra | For |
|---|---|
| `vis` | `visualize_grasps.py`, `visualize_test_data.py` (viser, trimesh, open3d) |
| `train` | `train.py`, `test.py`, partial point-cloud precompute |
| `data` | `data_prep.py`, `data_curate.py` |
| `all` | everything above |

e.g. `pip install -e ".[cuda,train,vis]"`. Training logs to TensorBoard if it is
installed, and to a JSONL file otherwise.

## Pretrained weights

Weights will be released on Hugging Face. Download them into `runs-dir/jax_weights/`.

## Quickstart

```python
import numpy as np
from grasp_diffusion import DGrax

gd = DGrax.from_pretrained("runs-dir/jax_weights/ae_ckpt_best_jax.npz")

# (N, 3) object surface points, in metres, in your own world frame.
# Example input (needs trimesh, from the vis extra):
import trimesh
pointcloud = np.asarray(trimesh.load("test-pc/segmented_pc.ply").vertices)

# Generate grasps: (n_grasps, 4, 4) SE(3) poses in the same frame as the input
grasps = gd.generate(pointcloud, n_grasps=20)

# Score your own candidate grasps (lower energy = better) and rank them
energies = gd.score(pointcloud, grasps)            # (M,)
best = grasps[np.argsort(energies)]
```

Things worth knowing:

- **Frames.** `DGrax` centres the point cloud internally and returns grasps in your
  input frame, so they go straight to an IK solver or motion planner. Pass
  `center=False` if your cloud is already object-centred.
- **Reproducibility.** Same `seed` and input give the same grasps; change `seed`
  for new samples.
- **Caching.** The encoder runs once per object; repeated `generate` / `score`
  calls on the same point cloud reuse its features.
- **Energies.** `gd.generate(..., return_energy=True)` also returns each grasp's energy.
- **Low-level access.** The underlying model is `gd.model`, for score-gradient or
  guided use.

### Choosing an architecture

```python
# GraspMF: one-step generation (no energy, so no score())
gd = DGrax.from_pretrained("runs-dir/jax_weights/graspmf_full_jax.npz",
                           config_path="configs/graspmf_train.yml")
grasps = gd.generate(pointcloud, n_grasps=100)
# model.sampler.steps in the config sets the number of steps (1 or 5 in [3])

# VSIGD: the config names its own weights
gd = DGrax.from_config("configs/vsigd_full.yml")
# VSIGD also needs the object's mesh-normalization parameters
dom = {"mesh_load_scale": s, "norm_scale": ns, "norm_center": nc}   # nc: (3,)
grasps = gd.generate(pointcloud, n_grasps=20, dom_params=dom)
```

Partial-view models use the `*_partial.yml` configs. If you already have
normalized, model-frame samples (e.g. from the dataset), `generate_from_sample` and
`score_from_sample` skip the coordinate conversion.

## Visualize

```bash
pip install -e ".[vis]"
python visualize_grasps.py --object Mug --n-grasps 10    # opens a viser viewer
```

The viewer loads object meshes from `data-dir/` (see [Data](#data)).

## Training

### Data

Training uses the [ACRONYM](https://github.com/NVlabs/acronym) grasp dataset with
[ShapeNetSem](https://shapenet.org/) meshes, laid out under `data-dir/`:

```text
data-dir/
|-- grasps/            # ACRONYM .h5 grasp files, by object class
|-- meshes/            # object meshes, by class
|-- sdf/               # SDF sources
`-- mesh_sampled_pc/   # created by data_prep.py
```

```bash
pip install -e ".[cuda,train,data]"
python data_prep.py --data-dir data-dir        # sample surface point clouds per mesh
```

The train/val/test splits are in `data-splits/`.

**Data license.** ACRONYM is released under CC BY-NC 4.0, and the ShapeNet meshes it
uses are under ShapeNet's terms of use, which limit them to non-commercial research
and education. The MIT license of this repository covers the code only, not the
data or any weights trained on it.

### Partial point clouds

The partial-view configs train on pre-rendered single-view point clouds. Render them
once before training:

```bash
# GPU (NVIDIA OptiX SDK): build the raycaster first
OPTIX_SDK=/path/to/optix GPU_ARCH=sm_80 bash lib_data/optix_raycast/build.sh
python scripts/precompute_partial_pc.py

# or CPU, about 150x slower
python scripts/precompute_partial_pc.py --backend cpu
```

### Train and evaluate

```bash
python train.py --cfg configs/train.yml                # SE3DiffField, full point cloud
python train.py --cfg configs/train_partial.yml        # SE3DiffField, partial
python train.py --cfg configs/graspmf_train.yml        # GraspMF
python train.py --cfg configs/vsigd_train_full.yml     # VSIGD

python test.py --cfg-dir <session dir> --ckpt-fname <checkpoint>
```

Runs go to `runs-dir/<session>/`. To load your own checkpoint:
`DGrax.from_pretrained("<session>/checkpoints/ckpt_best.pth", config_path=...)`.
`scripts/slurm/train.sbatch` is a template for Slurm clusters.

## Repository layout

```text
.
|-- grasp_diffusion/        # the DGrax library API
|-- lib_nn/                 # models, encoders, losses, samplers
|-- lib_data/               # dataset, gripper, rendering, raycasting
|-- configs/                # model / training configs
|-- data-splits/            # train/val/test object splits
|-- scripts/                # partial point-cloud precompute, benchmarks, Slurm template
|-- test-pc/, test-grasps/  # small example inputs
|-- train.py, test.py       # train / evaluate
|-- data_prep.py, data_curate.py
`-- visualize_grasps.py, visualize_test_data.py
```

## License

The code is released under the [MIT License](LICENSE). See the data license note above.

## References

Original implementations:
[SE(3)-DiffusionFields](https://github.com/robotgradient/grasp_diffusion) ·
[VSIGD](https://github.com/stalhabukhari/vsigd).
The GraspMF port and released weights are used with permission of the authors of [3].

[1] J. Urain, N. Funk, J. Peters, and G. Chalvatzaki, *SE(3)-DiffusionFields: Learning Smooth Cost Functions for Joint Grasp and Motion Optimization Through Diffusion*, ICRA 2023. https://arxiv.org/abs/2209.03855

[2] S. T. Bukhari, K. Agrawal, Z. Kingston, and A. Bera, *Variational Shape Inference for Grasp Diffusion on SE(3)*, IEEE Robotics and Automation Letters (RA-L), 2025. https://arxiv.org/abs/2508.17482

[3] S. T. Bukhari, Y. Wei, R. Ni, Z. Kingston, and A. Bera, *Fast Generative Grasping via Lie Group-Constrained MeanFlow*, arXiv:2608.26076, 2026. https://arxiv.org/abs/2608.26076
