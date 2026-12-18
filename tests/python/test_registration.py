from py4dgeo.registration import *

import _py4dgeo
import numpy as np


def test_icp(epochs):
    epoch1, epoch2 = epochs
    epoch1.calculate_normals(radius=2.5)
    epoch2.calculate_normals(radius=2.5)

    trafo2 = point_to_plane_icp(epoch1, epoch2)

    assert trafo2.affine_transformation.shape == (4, 4)


def test_stable_area_icp(epochs):
    epoch1, epoch2 = epochs
    epoch1.calculate_normals(radius=10)
    epoch2.calculate_normals(radius=10)
    trafo2 = icp_with_stable_areas(epoch1, epoch2, 10, 10, 0.2, 0.2, 1)

    assert trafo2.affine_transformation.shape == (4, 4)


def test_stable_area_icp_diagnosis(epochs):
    epoch1, epoch2 = epochs
    epoch1.calculate_normals(radius=10)
    epoch2.calculate_normals(radius=10)
    trafo = icp_with_stable_areas(epoch1, epoch2, 10, 10, 0.2, 0.2, 1)
    trafo_diag, diagnostics = icp_with_stable_areas(
        epoch1, epoch2, 10, 10, 0.2, 0.2, 1, diagnosis=True
    )

    # Diagnosis does not change the result
    assert isinstance(trafo_diag, Transformation)
    assert np.allclose(trafo_diag.affine_transformation, trafo.affine_transformation)

    mask = diagnostics.stable_mask
    assert mask.dtype == bool
    assert mask.shape == (epoch2.cloud.shape[0],)
    assert mask.any()


def test_supervoxel_indices_match_points(epochs):
    epoch, _ = epochs
    epoch.calculate_normals(radius=10)
    epoch.build_kdtree()
    clouds, normals, _, _, indices = _py4dgeo.segment_pc_in_supervoxels(
        epoch, epoch.kdtree, epoch.normals, 0.2, 50, 1
    )

    assert len(indices) == len(clouds)
    for cloud, normal, idx in zip(clouds, normals, indices):
        assert np.array_equal(cloud, epoch.cloud[idx])
        assert np.array_equal(normal, epoch.normals[idx])

    # Each point is in at most one supervoxel
    all_indices = np.concatenate(indices)
    assert len(np.unique(all_indices)) == len(all_indices)
