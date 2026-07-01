"""Minimal DUSt3R demo: reconstruct a scene from a folder of images and export it as .glb and .ply.

Example:
python demo_mm.py --input_folder croco/assets
python demo_mm.py --input_folder assets_mm/a01_ipad_lts_s06 --output_dir results/a01_ipad_lts_s06
"""
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.demo import get_3D_model_from_scene
from dust3r.utils.device import to_cpu

import os
import argparse
import numpy as np
import torch
import trimesh
from ipdb import set_trace


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input_folder', type=str, default='croco/assets',
                        help='path to a folder containing the input images')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='where to write scene.glb and scene.ply '
                             '(default: ./output/<input folder name>)')
    parser.add_argument('--model_name', type=str,
                        default='checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth',
                        help='HuggingFace model id or path to a local checkpoint')
    parser.add_argument('--image_size', type=int, default=512, help='input image size')
    parser.add_argument('--niter', type=int, default=300, help='global alignment iterations')
    return parser


def save_output(output, save_path):
    """Save the pairwise inference output dict (see mm_info.txt for its structure).

    Uses torch.save so tensors keep their exact shape/dtype and the nested
    structure (dicts, lists, None) round-trips unchanged. This is the artifact
    we later swap out for another model's predictions before global alignment.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    # move every tensor to CPU so the file is portable across devices
    torch.save(to_cpu(output), save_path)
    return save_path


def load_output(save_path, device='cpu'):
    """Load an output dict saved by save_output and move its tensors to `device`."""
    output = torch.load(save_path, map_location=device, weights_only=False)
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
    if args.output_dir is None:
        # default to ./output/<name of the input folder>
        args.output_dir = os.path.join('output', os.path.basename(os.path.normpath(args.input_folder)))
    os.makedirs(args.output_dir, exist_ok=True)
    print(f'>> writing outputs to {args.output_dir}')

    device = 'cuda'
    batch_size = 1
    schedule = 'cosine'
    lr = 0.01
    niter = args.niter

    model = AsymmetricCroCo3DStereo.from_pretrained(args.model_name).to(device)
    # load_images can take a list of images or a directory
    if 0: # just testing 
        images = load_images(args.input_folder, size=args.image_size)
        pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
        output = inference(pairs, model, device, batch_size=batch_size)
    #set_trace()

    # step 1 artifact: save the raw pairwise predictions so they can later be
    # swapped out for another model's output before global alignment.
    #output_path = os.path.join(args.output_dir, 'pairwise_output.pth')
    #save_output(output, output_path)
    #print(f'>> saved pairwise output to {output_path}')

    #output_path = os.path.join(args.output_dir, 'pairwise_output_vggt_1b.pth')
    output_path = os.path.join(args.output_dir, 'pairwise_output_vggt_1bc.pth')
    output = load_output(output_path)

    #set_trace()
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
    loss = scene.compute_global_alignment(init="mst", niter=niter, schedule=schedule, lr=lr)

    # retrieve useful values from scene:
    imgs = scene.imgs
    focals = scene.get_focals()
    poses = scene.get_im_poses()
    pts3d = scene.get_pts3d()
    set_trace()
    confidence_masks = scene.get_masks()

    # export the reconstructed scene as a .glb file (writes scene.glb into outdir)
    glb_file = get_3D_model_from_scene(outdir=args.output_dir, silent=False, scene=scene,
                                       as_pointcloud=True, clean_depth=True)
    print(f'exported scene to {glb_file}')

    # also export a .ply pointcloud (converted from the .glb)
    ply_file = glb_to_ply(glb_file)
    print(f'exported scene to {ply_file}')
