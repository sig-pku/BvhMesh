import os
import sys
import importlib
import argparse
from functools import partial

import pandas as pd
from easydict import EasyDict as edict
import utils3d
import torch
from ocnn.octree import key2xyz

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from octbvh.utils import mesh_utils, edge_utils
from utils import load_instances
from octbvh.octbvh import OctBVH


def _voxelize(file_path, metadatum, root):
    sha256 = metadatum['sha256']
    output_path = os.path.join(root, 'voxels', f'{sha256}.ply')
    if os.path.exists(output_path):
        points = utils3d.io.read_ply(output_path)[0]
        return {'sha256': sha256, 'voxelized': True, 'num_voxels': len(points)}

    mesh = mesh_utils.load_processed_mesh(
        file_path, depth=opt.depth, mesh_rotation=(0, 0, 0),
        mesh_normalization=opt.mesh_normalization)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f'Empty mesh for {sha256}')

    _, face_to_vpos = edge_utils.build_sorted_faces(mesh, device='cuda')
    num_faces = face_to_vpos.shape[0]
    vertices = face_to_vpos.reshape(-1, 3)
    triangles = torch.arange(num_faces * 3, dtype=torch.long, device='cuda').view(num_faces, 3)

    octbvh = OctBVH(
        depth=opt.depth,
        full_depth=opt.full_depth,
        bvh_depth=opt.bvh_depth,
        device='cuda',
        mode='global',
    )
    octbvh.build_octree(vertices, triangles)

    nempty_mask = octbvh.children[opt.bvh_depth] >= 0
    keys = octbvh.keys[opt.bvh_depth][nempty_mask]
    x, y, z, _ = key2xyz(keys, opt.bvh_depth)
    xyz = torch.stack([x, y, z], dim=-1)
    voxel_coords = (xyz.float() + 0.5) / (2 ** opt.bvh_depth) - 0.5
    voxel_coords = voxel_coords.cpu().numpy()

    utils3d.io.write_ply(output_path, voxel_coords)
    torch.cuda.empty_cache()
    return {'sha256': sha256, 'voxelized': True, 'num_voxels': len(voxel_coords)}


if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')

    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to load the metadata')
    parser.add_argument('--mesh_dump_root', type=str, default=None,
                        help='Directory to load the mesh dumps')
    parser.add_argument('--voxel_root', type=str, default=None,
                        help='Directory to save the voxels')
    parser.add_argument('--filter_low_aesthetic_score', type=float, default=None,
                        help='Filter objects with aesthetic score lower than this value')
    parser.add_argument('--instances', type=str, default=None,
                        help='Instances to process')
    parser.add_argument('--depth', type=int, default=9,
                        help='Octree depth (deepest level, where triangles live)')
    parser.add_argument('--full_depth', type=int, default=3,
                        help='Full octree depth (dense levels)')
    parser.add_argument('--bvh_depth', type=int, default=6,
                        help='BVH start depth; sparse voxels are extracted at '
                             'this depth (resolution = 2**bvh_depth)')
    parser.add_argument('--mesh_normalization', type=str, default='unit_cube',
                        choices=['unit_cube', 'unit_sphere'],
                        help='Must match the normalization used everywhere else '
                             'in the training pipeline (see configs/bvhvae.yaml)')
    dataset_utils.add_args(parser)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_workers', type=int, default=1)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))
    opt.mesh_dump_root = opt.mesh_dump_root or opt.root
    opt.voxel_root = opt.voxel_root or opt.root

    os.makedirs(os.path.join(opt.voxel_root, 'voxels', 'new_records'), exist_ok=True)

    if not os.path.exists(os.path.join(opt.root, 'metadata.csv')):
        raise ValueError('metadata.csv not found')
    metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv')).set_index('sha256')
    if os.path.exists(os.path.join(opt.root, 'aesthetic_scores', 'metadata.csv')):
        metadata = metadata.combine_first(
            pd.read_csv(os.path.join(opt.root, 'aesthetic_scores', 'metadata.csv')).set_index('sha256'))
    if os.path.exists(os.path.join(opt.mesh_dump_root, 'mesh_dumps', 'metadata.csv')):
        metadata = metadata.combine_first(
            pd.read_csv(os.path.join(opt.mesh_dump_root, 'mesh_dumps', 'metadata.csv')).set_index('sha256'))
    if os.path.exists(os.path.join(opt.voxel_root, 'voxels', 'metadata.csv')):
        metadata = metadata.combine_first(
            pd.read_csv(os.path.join(opt.voxel_root, 'voxels', 'metadata.csv')).set_index('sha256'))
    metadata = metadata.reset_index()

    if opt.instances is None:
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata['aesthetic_score'] >= opt.filter_low_aesthetic_score]
        metadata = metadata[metadata['mesh_dumped'] == True]
        # if 'voxelized' in metadata.columns:
        #     metadata = metadata[metadata['voxelized'] != True]
    else:
        metadata = metadata[metadata['sha256'].isin(load_instances(opt.instances))]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata.iloc[start:end].copy()
    metadata['local_path'] = metadata['sha256'].apply(lambda sha256: f'mesh_dumps/{sha256}.pickle')

    print(f'Processing {len(metadata)} objects...')

    func = partial(_voxelize, root=opt.voxel_root)
    voxelized = dataset_utils.foreach_instance(
        metadata,
        opt.mesh_dump_root,
        func,
        max_workers=opt.max_workers,
        desc='Voxelizing',
    )
    voxelized = voxelized.reindex(columns=['sha256', 'voxelized', 'num_voxels'])
    voxelized.to_csv(
        os.path.join(opt.voxel_root, 'voxels', 'new_records', f'part_{opt.rank}.csv'),
        index=False,
    )
