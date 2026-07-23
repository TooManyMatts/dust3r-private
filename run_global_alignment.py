"""Run DUSt3R global alignment on pairwise predictions from any model.

Takes a saved pairwise-prediction file (the raw per-pair output, e.g. produced by
DUSt3R inference or another foundation model), runs global alignment, and writes
the reconstructed scene plus the aligned geometry to an output folder.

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
      --pairwise_path vggt_assets/pairwise_output.pth \
      --output_dir temp \
      --device cpu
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
    parser.add_argument('--device', type=str, default='cuda',
                        help="pytorch device for global alignment, e.g. 'cuda' (default) or 'cpu'")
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

    device = args.device
    schedule = 'cosine'
    lr = 0.01
    niter = args.niter

    output = load_output(args.pairwise_path)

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
    names = get_image_names(output)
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
