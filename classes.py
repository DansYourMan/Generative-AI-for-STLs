import os
import numpy as np
import torch
from torch.utils.data import Dataset

class VoxelDataset(Dataset):
    def __init__(self, directory):
        self.directory = directory
        self.files = [f for f in os.listdir(directory) if f.endswith('.npy')]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = os.path.join(self.directory, self.files[idx])
        voxels = np.load(file_path)
        voxels = torch.tensor(voxels, dtype=torch.float32).unsqueeze(0)  # add channel dimension
        return voxels

import trimesh
from skimage import measure

def voxel_to_mesh(voxel_grid, threshold=0.5):
    # Binarize voxels
    verts, faces, normals, values = measure.marching_cubes(voxel_grid, level=threshold)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    return mesh

def save_mesh_as_stl(mesh, filename):
    mesh.export(filename)
