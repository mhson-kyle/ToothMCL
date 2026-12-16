import numpy as np
import torch
from sklearn.decomposition import PCA


class RandomScaling:
    def __init__(self, scale_range):
        self.scale_range = scale_range
        assert self.scale_range[1] > self.scale_range[0]

    def __call__(self, vert_arr):
        self.scale_val = np.random.uniform(self.scale_range[0], self.scale_range[1])
        vert_arr[:, :3] *= self.scale_val
        return vert_arr


class RandomRotation:
    def __init__(self, angle_range, angle_axis='rand'):
        self.angle_range = angle_range
        self.angle_axis = angle_axis

        assert self.angle_range[1] > self.angle_range[0]
        if self.angle_axis == "rand":
            self.angle_axis_val = np.random.rand(3)
            self.angle_axis_val /= np.linalg.norm(self.angle_axis_val)
        elif self.angle_axis == "fixed":
            self.angle_axis_val = np.array([0, 0, 1])
        elif self.angle_axis == "pca":
            pass  # PCA axis is determined during augmentation
        else:
            raise ValueError("Invalid angle_axis parameter")

    def __call__(self, vert_arr):
        self.rot_val = np.random.uniform(self.angle_range[0], self.angle_range[1])
        if self.angle_axis == "pca":
            pca_axis = PCA(n_components=3).fit(vert_arr[:, :3]).components_
            rotation_mat = pca_axis
            flip_rand = np.random.choice([-1, 1], size=3)
            pca_axis = pca_axis * flip_rand[:, np.newaxis]
        else:
            rotation_mat = self.get_rotation_matrix()

        if isinstance(vert_arr, torch.Tensor):
            rotation_mat = torch.from_numpy(rotation_mat).float().cuda()

        vert_arr[:, :3] = np.dot(vert_arr[:, :3], rotation_mat.T)

        if vert_arr.shape[1] == 6:
            vert_arr[:, 3:] = np.dot(vert_arr[:, 3:], rotation_mat.T)

        return vert_arr

    def get_rotation_matrix(self):
        axis = self.angle_axis_val / np.linalg.norm(self.angle_axis_val)
        angle = np.deg2rad(self.rot_val)
        cos_theta = np.cos(angle)
        sin_theta = np.sin(angle)
        ux, uy, uz = axis

        rotation_mat = np.array([
            [cos_theta + ux**2 * (1 - cos_theta), ux * uy * (1 - cos_theta) - uz * sin_theta, ux * uz * (1 - cos_theta) + uy * sin_theta],
            [uy * ux * (1 - cos_theta) + uz * sin_theta, cos_theta + uy**2 * (1 - cos_theta), uy * uz * (1 - cos_theta) - ux * sin_theta],
            [uz * ux * (1 - cos_theta) - uy * sin_theta, uz * uy * (1 - cos_theta) + ux * sin_theta, cos_theta + uz**2 * (1 - cos_theta)]
        ])
        return rotation_mat


class RandomTranslation:
    def __init__(self, trans_range):
        self.trans_range = trans_range
        assert self.trans_range[1] > self.trans_range[0]

    def __call__(self, vert_arr):
        self.trans_val = np.random.uniform(self.trans_range[0], self.trans_range[1], size=(1, 3))
        vert_arr[:, :3] += self.trans_val
        return vert_arr
