"""Torch-only SMPL-24 kinematics; no mesh, CUDA or PyTorch3D dependency."""
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

CONSTANTS = json.loads((Path(__file__).parent/'vendor/edge/skeleton.json').read_text())
PARENTS = CONSTANTS['smpl_parents']
FEET = (7, 8, 10, 11)


def axis_angle_to_matrix(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero,-z,y,z,zero,-x,-y,x,zero), -1).reshape(*v.shape[:-1],3,3)
    angle = v.norm(dim=-1)[..., None, None]
    eye = torch.eye(3, device=v.device, dtype=v.dtype)
    return eye + torch.sinc(angle/math.pi)*skew + .5*torch.sinc(angle/(2*math.pi)).square()*(skew@skew)


def matrix_to_rotation_6d(matrix):
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def rotation_6d_to_matrix(v):
    a, b = v[..., :3], v[..., 3:]
    a = F.normalize(a, dim=-1, eps=1e-6)
    b = F.normalize(b - (a*b).sum(-1,keepdim=True)*a, dim=-1, eps=1e-6)
    return torch.stack((a,b,torch.cross(a,b,dim=-1)), -2)


def t_pose(device=None, dtype=torch.float32):
    out = torch.zeros(151, device=device, dtype=dtype)
    out[7:] = matrix_to_rotation_6d(torch.eye(3,device=device,dtype=dtype)).repeat(24)
    return out


def forward_kinematics(motion):
    rotations = rotation_6d_to_matrix(motion[..., 7:].reshape(*motion.shape[:-1],24,6))
    offsets = motion.new_tensor(CONSTANTS['smpl_offsets'])
    worlds, positions = [], []
    for joint, parent in enumerate(PARENTS):
        if parent == -1:
            worlds.append(rotations[...,joint,:,:]); positions.append(motion[...,4:7])
        else:
            worlds.append(worlds[parent] @ rotations[...,joint,:,:])
            positions.append(positions[parent] + (worlds[parent] @ offsets[joint,:,None]).squeeze(-1))
    return torch.stack(positions, dim=-2)


def encode_pymafx(poses, camera_translation):
    rotations = axis_angle_to_matrix(poses.reshape(-1,24,3))
    # Fixed right-handed camera Y-down -> Y-up transform; no world-camera recovery.
    flip = poses.new_tensor([[1.,0.,0.],[0.,-1.,0.],[0.,0.,-1.]])
    rotations[:,0] = flip @ rotations[:,0]
    root = camera_translation @ flip.T
    root = root - torch.stack((root[0,0],root.new_zeros(()),root[0,2]))
    motion = torch.cat((torch.zeros(len(poses),4,dtype=poses.dtype,device=poses.device),root,matrix_to_rotation_6d(rotations).reshape(-1,144)),dim=-1)
    positions = forward_kinematics(motion)
    motion[:,5] -= positions[:,FEET,1].amin()
    return motion


def add_contacts(motion, valid, fps=30):
    positions = forward_kinematics(motion)
    feet = positions[:,FEET]
    speed = (feet[1:]-feet[:-1]).norm(dim=-1)*fps
    contacts = (speed < .3) & (feet[:-1,:,1] < .08) & valid[1:,None] & valid[:-1,None]
    result = motion.clone()
    result[:,:4] = 0
    result[:-1,:4] = contacts.to(motion.dtype)
    return result


def smooth_motion_savgol(motion, root_window=11, rot_window=7, polyorder=2):
    """Apply optional Savitzky-Golay smoothing to root translation and 6D rotations.

    Rotations are re-orthogonalized back onto SO(3) via 6D -> matrix -> 6D after
    filtering. Windows < 3 disable filtering on that channel group.
    """
    import numpy as np
    from scipy.signal import savgol_filter

    arr = np.asarray(motion, dtype=np.float64).copy()
    n = len(arr)
    if root_window >= 3 and n >= root_window:
        w = root_window if root_window % 2 == 1 else root_window + 1
        if n >= w:
            arr[:, 4:7] = savgol_filter(arr[:, 4:7], w, min(polyorder, w - 1), axis=0, mode='interp')
    if rot_window >= 3 and n >= rot_window:
        w = rot_window if rot_window % 2 == 1 else rot_window + 1
        if n >= w:
            r6 = savgol_filter(arr[:, 7:], w, min(polyorder, w - 1), axis=0, mode='interp')
            rot = rotation_6d_to_matrix(torch.from_numpy(r6.reshape(-1, 24, 6)))
            arr[:, 7:] = matrix_to_rotation_6d(rot).numpy().reshape(-1, 144)
    return arr.astype(np.float32)
