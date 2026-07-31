"""Run DUSt3R global alignment on pairwise predictions from any model.

Takes a saved pairwise-prediction file (the raw per-pair output, e.g. produced by
DUSt3R inference or another foundation model), runs global alignment, and writes
the reconstructed scene plus the aligned geometry to an output folder.

Large datasets OOM during global alignment at full pointmap resolution, so when
the pairwise file contains >= --downsample_min_images images (default 40), all
per-pixel fields are stride-sliced by --downsample_factor (default 2) before
alignment, cutting GPU memory by ~factor^2. A marker file
downsample_factor_<f> is written to --output_dir whenever this happens.

Outputs (into --output_dir):
  scene.glb    - pointcloud + camera frustums for viewing
  scene.ply    - pointcloud only
  results.pth  - dict with 'focals', 'poses', 'pts3d', 'confidence_masks'
                 (load later with torch.load(path, weights_only=False)).
                 Each field is itself a dict keyed by image filename (taken
                 from view['filename'] in the pairwise file, see
                 OUTPUT_FORMAT.md), so downstream code makes no ordering
                 assumptions:
                   pts3d[name]            - (H, W, 3) pointmap
                   poses[name]            - (4, 4) cam-to-world pose
                   focals[name]           - focal length
                   confidence_masks[name] - (H, W) boolean mask

Example:

  python run_global_alignment.py \
      --pairwise_path results/a01_ipad_lts_s06/pairwise_output_vggt_1b.pth \
      --output_dir temp \
      --downsample_factor 2 \
      --downsample_min_images 40
"""
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.demo import get_3D_model_from_scene
from dust3r.utils.device import to_cpu

import os
import argparse
import numpy as np
import torch
import trimesh


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pairwise_path', type=str, required=True,
                        help='path to the saved pairwise-prediction .pth file')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='where to write scene.glb, scene.ply and results.pth')
    parser.add_argument('--niter', type=int, default=300, help='global alignment iterations')
    parser.add_argument('--downsample_factor', type=int, default=2, choices=[1, 2, 3, 4, 8, 16],
                        help='stride for downsampling the pointmaps before global alignment '
                             '(applied only when the dataset is large, see --downsample_min_images)')
    parser.add_argument('--downsample_min_images', type=int, default=40,
                        help='downsample only when the pairwise file contains at least this many '
                             'images; smaller datasets run global alignment at full resolution')
    return parser


def load_output(save_path, device='cpu'):
    """Load a pairwise-prediction dict and move its tensors to `device`."""
    output = torch.load(save_path, map_location=device, weights_only=False)
    return output


def get_image_names(output):
    """Recover the idx -> filename mapping from the pairwise-prediction dict.

    Returns a list of N filenames such that names[i] is the filename of image i,
    the same indexing the global aligner uses for its per-image outputs.
    """
    names = {}
    for view in (output['view1'], output['view2']):
        if 'filename' not in view:
            raise KeyError("pairwise file has no view['filename'] field; it predates "
                           "the named-output format (see OUTPUT_FORMAT.md)")
        for idx, name in zip(view['idx'], view['filename']):
            prev = names.setdefault(int(idx), name)
            assert prev == name, \
                f'image {idx} has inconsistent filenames: {prev!r} vs {name!r}'
    assert sorted(names) == list(range(len(names))), \
        f'view idx values are not a contiguous range: {sorted(names)}'
    return [names[i] for i in range(len(names))]


def downsample_output(output, factor):
    """Stride-slice every per-pixel field of a pairwise-prediction dict by `factor`.

    Subsamples pts3d, conf and img spatially (H, W -> ceil(H/f), ceil(W/f)) to cut
    the GPU memory of global alignment by ~factor^2. Fields may be stacked tensors
    or lists of per-pair tensors (mixed image shapes); both are handled. Modifies
    `output` in place and returns it.
    """
    if factor <= 1:
        return output

    def _apply(field, fn):
        return [fn(e) for e in field] if isinstance(field, list) else fn(field)

    # .contiguous() because slicing returns views: the optimizer's _ravel_hw needs
    # .view()-able tensors, and a view would keep the full-res storage alive anyway
    hw = lambda e: e[..., ::factor, ::factor].contiguous()      # img [.., 3, H, W] / conf [.., H, W]
    hw3 = lambda e: e[..., ::factor, ::factor, :].contiguous()  # pts3d [.., H, W, 3]
    shape = lambda e: (e + factor - 1) // factor        # true_shape: ceil, matches slicing

    print("before, pred1['pts3d'][0].shape:", output['pred1']['pts3d'][0].shape)
    for view in (output['view1'], output['view2']):
        if 'img' in view:
            view['img'] = _apply(view['img'], hw)
        if 'true_shape' in view:
            view['true_shape'] = _apply(view['true_shape'], shape)
    output['pred1']['pts3d'] = _apply(output['pred1']['pts3d'], hw3)
    output['pred1']['conf'] = _apply(output['pred1']['conf'], hw)
    output['pred2']['pts3d_in_other_view'] = _apply(output['pred2']['pts3d_in_other_view'], hw3)
    output['pred2']['conf'] = _apply(output['pred2']['conf'], hw)
    print("after, pred1['pts3d'][0].shape:", output['pred1']['pts3d'][0].shape)
    return output


def glb_to_ply(glb_path, ply_path=None):
    """Convert a .glb file to a .ply pointcloud using trimesh.

    The .glb produced by get_3D_model_from_scene contains the pointcloud plus
    camera-frustum geometry; we keep only the PointCloud(s) for the .ply.
    """
    if ply_path is None:
        ply_path = os.path.splitext(glb_path)[0] + '.ply'
    loaded = trimesh.load(glb_path)
    if isinstance(loaded, trimesh.Scene):
        clouds = [g for g in loaded.geometry.values() if isinstance(g, trimesh.PointCloud)]
        if clouds:
            geom = clouds[0] if len(clouds) == 1 else trimesh.PointCloud(
                np.concatenate([c.vertices for c in clouds]),
                colors=np.concatenate([c.colors for c in clouds]))
        else:
            # no pointcloud (e.g. as_pointcloud=False) -> concatenate meshes
            geom = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    else:
        geom = loaded
    geom.export(ply_path)
    return ply_path


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(f'>> reading pairwise predictions from {args.pairwise_path}')
    print(f'>> writing outputs to {args.output_dir}')

    device = 'cuda'
    schedule = 'cosine'
    lr = 0.01
    niter = args.niter

    output = load_output(args.pairwise_path)
    names = get_image_names(output)

    # large datasets OOM during global alignment at full pointmap resolution,
    # so downsample the per-pixel fields once the image count crosses the threshold
    if len(names) >= args.downsample_min_images and args.downsample_factor > 1:
        print(f'>> {len(names)} images >= {args.downsample_min_images}: '
              f'downsampling pointmaps by {args.downsample_factor}')
        with open(os.path.join(args.output_dir, f'downsample_factor_{args.downsample_factor}'), 'w') as f:
            f.write(str(args.downsample_factor))
        output = downsample_output(output, args.downsample_factor)

    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
    loss = scene.compute_global_alignment(init="mst", niter=niter, schedule=schedule, lr=lr)

    # retrieve useful values from scene:
    imgs = scene.imgs
    focals = scene.get_focals()
    poses = scene.get_im_poses()
    pts3d = scene.get_pts3d()
    confidence_masks = scene.get_masks()

    # persist the aligned geometry so downstream code can reuse it without
    # re-running global alignment. every field is keyed by image filename
    # (no ordering assumptions downstream). move to CPU so the file is
    # device-portable.
    assert len(names) == len(pts3d), \
        f'{len(names)} image names but {len(pts3d)} aligned views'
    results = {
        'focals': {name: focals[i] for i, name in enumerate(names)},
        'poses': {name: poses[i] for i, name in enumerate(names)},
        'pts3d': {name: pts3d[i] for i, name in enumerate(names)},
        'confidence_masks': {name: confidence_masks[i] for i, name in enumerate(names)},
    }
    results_path = os.path.join(args.output_dir, 'results.pth')
    torch.save(to_cpu(results), results_path)
    print(f'>> saved aligned geometry to {results_path}')

    # export the reconstructed scene as a .glb file (writes scene.glb into outdir)
    glb_file = get_3D_model_from_scene(outdir=args.output_dir, silent=False, scene=scene,
                                       as_pointcloud=True, clean_depth=True)
    print(f'exported scene to {glb_file}')

    # also export a .ply pointcloud (converted from the .glb)
    ply_file = glb_to_ply(glb_file)
    print(f'exported scene to {ply_file}')
