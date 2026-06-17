# Grasp Diffusion JAX Quickstart

This repository contains a JAX/Flax NNX port of a grasp diffusion energy model, plus visualization and robot IK demos built around generated SE(3) grasp poses. The main workflow is:

1. Prepare ACRONYM-style grasp, mesh, point-cloud, and SDF data under `data-dir/`.
2. Train or load the SE(3) energy model from `configs/train.yml`.
3. Sample grasps with annealed Langevin dynamics.
4. Visualize, validate, or use the sampled grasps inside a Panda diffusion-guided IK demo.

## Repository Layout

```text
.
|-- configs/
|   |-- train.yml              # training/model/data config
|   `-- sample.yml             # Langevin sampler override config
|-- data-dir/
|   |-- grasps/                # ACRONYM .h5 grasp files by object class
|   |-- meshes/                # object meshes by class
|   |-- mesh_sampled_pc/       # cached mesh point clouds produced by data_prep.py
|   `-- sdf/                   # SDF json/pickle sources and cached .npy filesshopt -s dotglob nullglob
mv * ..
cd ..
rmdir grasp-diffusion-jax
|   |-- curated.yml            # curated train/val source object inventory
|   |-- splitted.yml           # train/val split used by configs/train.yml
|   `-- curated-test.yml       # test split inventory
|-- lib_data/                  # dataset, gripper, visualization, mesh check helpers
|-- lib_nn/                    # JAX model, VNN encoder, losses, sampler, utilities
|-- runs-dir/
|   |-- checkpoints/           # training checkpoints
|   |-- jax_weights/           # flat converted JAX .npz weights for demos
|   `-- renders/               # rendered train/test grasp previews
|-- scripts/                   # utility scripts for conversion, inference, integrity checks
|-- test.py                    # evaluate a checkpoint on train/val/test split
|-- train.py                   # train the diffusion model
|-- visualize_grasps.py        # sample and visualize diffusion grasps in viser
|-- visualize_problem.py       # inspect robot + object + point-cloud setup
|-- visualize_test_data.py     # inspect bundled test-pc/test-grasps arrays
|-- diffusion_ik.py            # JAX diffusion-augmented IK solver
`-- example_diffusion_ik.py    # interactive Panda IK demo
```

## Setup

Create an environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The pinned `requirements.txt` targets CUDA 13 JAX packages. If you are on CPU or a different CUDA stack, install the matching `jax`/`jaxlib` wheels for your machine before running the demos.

Some scripts also depend on local or optional packages:

- `example_diffusion_ik.py`, `visualize_problem.py`, and `diffusion_ik.py` expect a sibling checkout at `../pyroffi`.
- `scripts/extract_pytorch_weights.py` requires `torch`.
- Rendering and mesh validation use `open3d` when available; `test.py` skips render output if `open3d` is not installed.

## Data Expectations

The training dataset is loaded through `lib_data.dataset_acronym.AcronymPcSdfDataset`. Each split YAML points to grasp filenames under:

```text
data-dir/grasps/<ClassName>/<grasp_file>.h5
```

For each grasp file, the dataset also expects:

```text
data-dir/meshes/<ClassName>/<mesh>.obj
data-dir/mesh_sampled_pc/<ClassName>/<mesh_id>_<mesh_scale>.npy
data-dir/sdf/<ClassName>/<mesh_id>_<mesh_scale>.npy
```

Generate cached point clouds and SDF arrays after placing raw ACRONYM-style data in `data-dir/`:

```bash
python data_prep.py --data-dir data-dir
```

Create or refresh curated split files:

```bash
python data_curate.py --classes Book Bottle Bowl Cap CellPhone Cup Hammer Mug Scissors Shampoo
python data_curate.py --test --classes Car Mug Bottle
```

Check that a split can resolve its grasp files:

```bash
python scripts/check_dataset_integrity.py \
  --data-dir data-dir/grasps \
  --split-fp data-splits/curated-test.yml \
  --detailed
```

## Quick Commands

### Run a Forward Inference Smoke Test

This loads `configs/train.yml` and converted weights from `runs-dir/jax_weights/ae_ckpt_best_jax.npz`, then runs encoder, energy, and score calls on synthetic inputs.

```bash
python scripts/jax_inference.py
```

### Visualize the Problem Setup

Show a Panda robot, object mesh, and point cloud. This requires `../pyroffi`.

```bash
python visualize_problem.py --object Mug --n-points 1024
```

Open the printed viser URL, usually `http://localhost:8080`.

### Sample and Visualize Grasps

Use the converted JAX weights and sample grasps from the diffusion model:

```bash
python visualize_grasps.py --object Mug --n-grasps 20
```

To use an external point cloud instead of a named object:

```bash
python visualize_grasps.py \
  --pointcloud test-pc/segmented_pc.ply \
  --pc-scale 1.0 \
  --n-grasps 20
```

### Visualize Bundled Test Arrays

```bash
python visualize_test_data.py
```

This displays `test-pc/segmented_pc.ply` with `test-grasps/grasps_generated.npy`.

## Training

The default training config is `configs/train.yml`. It uses:

- `data-splits/splitted.yml`
- `data-dir/`
- `runs-dir/` for checkpoints, TensorBoard logs, and renders
- 1024 surface points, 1024 SDF samples, and 200 grasps per sample

Start a training run:

```bash
python train.py --cfg configs/train.yml --desc first-run
```

Debug on one object:

```bash
python train.py --cfg configs/train.yml --one_obj --desc debug-one-object
```

Resume from an existing session directory:

```bash
python train.py \
  --cfg configs/train.yml \
  --resume-sess runs-dir/<session-name> \
  --desc resumed-run
```

Training creates a timestamped session under `runs-dir/`, copies the config into that session, writes checkpoints under `checkpoints/`, and writes TensorBoard logs under `tensorboard/`.

## Evaluation

Evaluate a saved training session:

```bash
python test.py \
  --cfg-dir runs-dir/<session-name> \
  --ckpt-fname ckpt_best.pth \
  --split test \
  --num-samples 100
```

Use a sampler override:

```bash
python test.py \
  --cfg-dir runs-dir/<session-name> \
  --ckpt-fname ckpt_best.pth \
  --sampler-cfg configs/sample.yml \
  --split val \
  --num-samples 100
```

Results are written under:

```text
tests-dir/<split>-split/<session-name>/<checkpoint-name>/
```

Each evaluated object gets predicted grasps, ground-truth grasps, validity flags, optional renders, and a `test-info.yaml` summary.

## Checkpoint Conversion

The interactive demos load flat JAX `.npz` weights. Convert a PyTorch checkpoint with:

```bash
python scripts/extract_pytorch_weights.py
```

By default this reads:

```text
runs-dir/checkpoints/ae_ckpt_best.pth
```

and writes:

```text
runs-dir/checkpoints/ae_ckpt_best_jax.npz
```

The visualization and IK demos currently look for:

```text
runs-dir/jax_weights/ae_ckpt_best_jax.npz
```

Copy or move the converted file there if needed.

## Diffusion-Guided IK Demo

`diffusion_ik.py` builds a JIT-compiled Levenberg-Marquardt IK solver whose residual combines:

- end-effector position/orientation error
- diffusion model energy of the Panda hand pose
- collision penalty against static obstacles and a dynamic sphere

Run the interactive demo:

```bash
python example_diffusion_ik.py --object Mug --n-grasps 20
```

Useful speed/quality knobs:

```bash
python example_diffusion_ik.py \
  --object Mug \
  --n-grasps 10 \
  --diff-seed-samples 20 \
  --num-seeds 20 \
  --max-iter 12 \
  --line-search-points 3 \
  --diff-weight 1e8 \
  --coll-weight 3
```

The first solve compiles the fused JAX graph and can be slow. After warmup, move the target transform and obstacle sphere in the viser scene to inspect how the diffusion energy and collision term influence the Panda solution.

## Notes

- Model-space point clouds and grasp translations are scaled by `data_scale` from `configs/train.yml` (`8` by default).
- The model samples SE(3) grasp matrices with annealed Langevin dynamics from `lib_nn/langevin_dynamics.py`.
- `visualize_grasps.py` converts sampled grasp translations back to metres before display.
- `data_curate.py` defaults to a small class list defined in `CLASS_TYPES`; pass `--classes` explicitly if your dataset uses different object categories.
- The working tree may contain generated `__pycache__` files and large local data/checkpoint artifacts. Keep those out of commits unless you intentionally want to version them.
