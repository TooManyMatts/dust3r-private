# dust3r (fork)

A fork of [DUSt3R](https://github.com/naver/dust3r) that adds `run_global_alignment.py`:
a standalone script to run DUSt3R's global alignment on pairwise predictions from
**any** model and export the reconstructed scene.

## Installation

```bash
git clone --recursive <this-repo-url>
cd dust3r
# if you already cloned without --recursive:
# git submodule update --init --recursive

conda create -n dust3r python=3.11 cmake=3.14.0
conda activate dust3r
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia  # match your CUDA
pip install -r requirements.txt
# IMPORTANT: trimesh MUST be 4.12.2 (pinned in requirements.txt). Other versions
# produce broken/incorrect results. If needed: pip install trimesh==4.12.2

# optional: compile the RoPE CUDA kernels for faster runtime
cd croco/models/curope/
python setup.py build_ext --inplace
cd ../../../
```

## Running `run_global_alignment.py`

```bash
python run_global_alignment.py \
    --pairwise_path path/to/pairwise_output.pth \
    --output_dir path/to/output
```

Options:
- `--pairwise_path` (required): saved pairwise-prediction `.pth` file. Its contents
  must match the dict format specified in [OUTPUT_FORMAT.md](OUTPUT_FORMAT.md).
- `--output_dir` (required): where results are written.
- `--niter` (default `300`): global-alignment iterations.
- `--downsample_factor` (default `2`, choices `1 2 3 4 8 16`): stride for downsampling
  the pointmaps before global alignment. Only applied on large datasets (see below);
  set to `1` to never downsample.
- `--downsample_min_images` (default `40`): downsample only when the pairwise file
  contains at least this many images. Smaller datasets run at full resolution.

### Downsampling on large datasets

Global alignment holds every pair's pointmaps and confidence maps on the GPU, so
memory grows with `num_pairs × H × W` and large datasets (~40+ images with a complete
pair graph) can OOM at full pointmap resolution. When the image count reaches
`--downsample_min_images`, all per-pixel fields are stride-sliced by
`--downsample_factor` before alignment, cutting GPU memory by roughly `factor²`
(e.g. 4× at the default factor of 2). The starting resolution `H × W` is whatever
the pairwise predictions were made at — the script never resizes on its own. With
the standard DUSt3R 512 model that is 512 px on the long side (e.g. `384 × 512`),
so the default factor of 2 takes the pointmaps to `192 × 256`. The aligned outputs
(`pts3d`, `confidence_masks`) are then at the downsampled `H/f × W/f` resolution,
and a marker file `downsample_factor_<f>` is written to `--output_dir` to record
that this happened.

## What it does

Given a saved file of **pairwise predictions** (the raw per-image-pair output, e.g.
from DUSt3R inference or another foundation model), the script runs DUSt3R's global
alignment and writes to `--output_dir`:

- `scene.glb` — pointcloud + camera frustums (for viewing)
- `scene.ply` — pointcloud only
- `results.pth` — dict with the aligned geometry: `focals` `(N, 1)`, `poses` `(N, 4, 4)`,
  `pts3d` `(N, H, W, 3)`, `confidence_masks` `(N, H, W)`

Load the geometry later with:

```python
import torch
x = torch.load('path/to/output/results.pth', weights_only=False)
```

All input views must share the same resolution (the script asserts this so
`pts3d`/`confidence_masks` can be stacked into dense tensors).
