from py4dgeo.epoch import Epoch
from py4dgeo.registration import *

import numpy as np


def test_icp(epochs):
    epoch1, epoch2 = epochs
    epoch1.calculate_normals(radius=2.5)
    epoch2.calculate_normals(radius=2.5)

    trafo2 = point_to_plane_icp(epoch1, epoch2)

    assert trafo2.affine_transformation.shape == (4, 4)


def test_icp_ignores_points_without_normal():
    # A curved surface and one isolated point that has no normal
    rng = np.random.default_rng(42)
    xy = rng.uniform(0, 10, (2000, 2))
    cloud = np.column_stack([xy, np.sin(xy[:, 0]) + np.cos(xy[:, 1])])
    cloud = np.vstack([cloud, [[5.0, 5.0, 8.0]]])
    shift = np.array([0.02, -0.01, 0.03])

    reference = Epoch(cloud)
    reference.calculate_normals(radius=1.0)
    assert np.isnan(reference.normals[-1]).all()

    epoch = Epoch(cloud + shift)
    epoch.calculate_normals(radius=1.0)
    trafo = point_to_plane_icp(reference, epoch)

    assert np.allclose(trafo.affine_transformation[:3, 3], -shift, atol=1e-3)


def test_stable_area_icp(epochs):
    epoch1, epoch2 = epochs
    epoch1.calculate_normals(radius=10)
    epoch2.calculate_normals(radius=10)
    trafo2 = icp_with_stable_areas(epoch1, epoch2, 10, 10, 0.2, 0.2, 1)

    assert trafo2.affine_transformation.shape == (4, 4)
