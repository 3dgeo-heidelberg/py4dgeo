from py4dgeo.m3c2 import *
from py4dgeo.util import Py4DGeoError, set_memory_policy, MemoryPolicy

import pytest


@pytest.mark.parametrize("robust_aggr", (True, False))
def test_m3c2(epochs, robust_aggr):
    epoch1, epoch2 = epochs
    # Try with wrong number of epochs
    with pytest.raises(Py4DGeoError):
        M3C2(epochs=(epoch1,), corepoints=epoch1.cloud, cyl_radius=1.0)

    # Instantiate an M3C2 instance
    m3c2 = M3C2(
        epochs=(epoch1, epoch2),
        corepoints=epoch1.cloud,
        cyl_radius=3.0,
        normal_radii=(2.0,),
        robust_aggr=robust_aggr,
    )

    # Run it
    distances, uncertainties = m3c2.run()

    # Running with the same epoch twice should yield all zeroes
    distances, uncertainties = M3C2(
        epochs=(epoch1, epoch1),
        corepoints=epoch1.cloud,
        cyl_radius=3.0,
        normal_radii=(2.0,),
        robust_aggr=robust_aggr,
    ).run()
    assert np.allclose(distances, 0)


def test_minimal_m3c2(epochs):
    epoch1, epoch2 = epochs
    set_memory_policy(MemoryPolicy.MINIMAL)

    # Instantiate an M3C2 instance
    m3c2 = M3C2(
        epochs=(epoch1, epoch2),
        corepoints=epoch1.cloud,
        cyl_radius=3.0,
        normal_radii=(2.0,),
    )

    # Run it
    distances, uncertainties = m3c2.run()


def test_registration_error(epochs):
    epoch1, _ = epochs

    m3c2 = M3C2(
        epochs=(epoch1, epoch1),
        corepoints=epoch1.cloud,
        cyl_radius=3.0,
        normal_radii=(2.0,),
        registration_error=1.0,
    )

    # Run it and check that lodetection is at least 1.96
    _, uncertainties = m3c2.run()
    assert (uncertainties["lodetection"] > 1.96).all()


def test_external_normals(epochs):
    epoch1, epoch2 = epochs
    # Instantiate an M3C2 instance
    d, u = M3C2(
        epochs=(epoch1, epoch2),
        corepoints=epoch1.cloud,
        cyl_radius=3.0,
        normal_radii=(2.0,),
        corepoint_normals=np.array([[0, 0, 1]]),
    ).run()

    with pytest.raises(Py4DGeoError):
        d, u = M3C2(
            epochs=(epoch1, epoch2),
            corepoints=epoch1.cloud,
            cyl_radius=3.0,
            normal_radii=(2.0,),
            corepoint_normals=np.array([[0, 0, 1], [0, 0, 1]]),
        ).run()


def test_directions_radii(epochs):
    epoch1, epoch2 = epochs
    # Instantiate an M3C2 instance
    m3c2 = M3C2(
        epochs=(epoch1, epoch2),
        corepoints=epoch1.cloud,
        cyl_radii=(3.0,),
        normal_radii=(1.0, 2.0, 3.0),
    )

    # Run it
    m3c2.directions()

    assert m3c2._directions_radii is not None
    for i in range(m3c2.directions_radii().shape[0]):
        assert m3c2.directions_radii()[i] in (1.0, 2.0, 3.0)


@pytest.fixture(params=("kdtree", "octree"))
def radius_search_tree(request):
    Epoch.set_default_radius_search_tree(request.param)
    yield request.param
    Epoch.set_default_radius_search_tree("kdtree")


@pytest.mark.parametrize("robust_aggr", (True, False))
def test_corepoints_without_valid_normal(radius_search_tree, robust_aggr):
    # Two flat surfaces with an offset of 0.1 and one isolated point above them
    rng = np.random.default_rng(42)
    surface = np.column_stack(
        [rng.uniform(0, 10, (2000, 2)), rng.normal(0, 0.01, 2000)]
    )
    isolated = np.array([[5.0, 5.0, 3.0]])
    cloud = np.vstack([surface, isolated])
    epochs = (Epoch(cloud), Epoch(cloud + [0, 0, 0.1]))

    def run(corepoints):
        m3c2 = M3C2(
            epochs=epochs,
            corepoints=corepoints,
            cyl_radius=1.0,
            max_distance=5.0,
            normal_radii=(0.5, 1.0),
            robust_aggr=robust_aggr,
        )
        distances, uncertainties = m3c2.run()
        return distances, uncertainties, m3c2.directions(), m3c2.directions_radii()

    # The last two core points have one and no neighbor within the normal radii
    valid = surface[:100]
    distances, uncertainties, normals, radii = run(
        np.vstack([valid, isolated, [[2.0, 2.0, 3.0]]])
    )

    assert np.isnan(normals[-2:]).all()
    assert (radii[-2:] == 0).all()
    assert np.isnan(distances[-2:]).all()
    assert np.isnan(uncertainties["lodetection"][-2:]).all()

    # The other core points are not affected
    assert np.isfinite(distances[:-2]).all()
    assert np.allclose(np.linalg.norm(normals[:-2], axis=1), 1)
    ref_distances, ref_uncertainties, ref_normals, ref_radii = run(valid)
    assert np.array_equal(distances[:-2], ref_distances)
    assert np.array_equal(uncertainties[:-2], ref_uncertainties)
    assert np.array_equal(normals[:-2], ref_normals)
    assert np.array_equal(radii[:-2], ref_radii)
