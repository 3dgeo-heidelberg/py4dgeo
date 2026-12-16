from py4dgeo.segmentation import *
from py4dgeo.m3c2 import M3C2
from py4dgeo.util import Py4DGeoError

import pytest
import ruptures
import sys

from .helpers import complex_timeseries, simple_jump


def test_segmentation(analysis):
    # Basic assertions about the analysis loaded in fixture
    assert len(analysis.distances.shape) == 2
    assert len(analysis.uncertainties.shape) == 2
    assert len(analysis.corepoints.cloud.shape) == 2
    assert len(analysis.timedeltas) > 0


def test_access_unassigned_properties(tmp_path, epochs):
    analysis = SpatiotemporalAnalysis(os.path.join(tmp_path, "unassigned.zip"))

    with pytest.raises(Py4DGeoError):
        analysis.corepoints

    with pytest.raises(Py4DGeoError):
        analysis.reference_epoch

    assert len(analysis.timedeltas) == 0

    # Set reference_epoch and corepoints to check unassigned distances
    # and uncertainties
    epoch, _ = epochs
    epoch.timestamp = "March 9th 2022, 16:33"
    analysis.reference_epoch = epochs[0]
    analysis.corepoints = epochs[0]

    assert analysis.distances.shape[1] == 0
    assert analysis.uncertainties.shape[1] == 0


def test_construct_from_epochs(epochs, tmp_path):
    ref_epoch, epoch1 = epochs

    ref_epoch.timestamp = "March 9th 2022, 16:32"
    epoch1.timestamp = "March 9th 2022, 16:33"

    m3c2 = M3C2(
        epochs=(ref_epoch, epoch1),
        corepoints=ref_epoch.cloud,
        cyl_radius=2.0,
        normal_radii=[2.0],
    )

    analysis = SpatiotemporalAnalysis(os.path.join(tmp_path, "testanalysis.zip"))
    analysis.m3c2 = m3c2
    analysis.reference_epoch = ref_epoch
    analysis.corepoints = ref_epoch.cloud
    analysis.add_epochs(epoch1)

    assert analysis.distances.shape[1] == 1
    assert analysis.uncertainties.shape[1] == 1

    # Adding epoch again to trigger the code path overriding existing results
    analysis.add_epochs(epoch1)


def test_construct_from_scratch(tmp_path, epochs):
    ref_epoch, epoch = epochs
    ref_epoch.timestamp = "March 9th 2022, 16:32"
    epoch.timestamp = "March 9th 2022, 16:33"
    analysis = SpatiotemporalAnalysis(os.path.join(tmp_path, "scratch.zip"))

    analysis.reference_epoch = ref_epoch
    analysis.corepoints = epoch.cloud
    analysis.distances = np.zeros(shape=(analysis.corepoints.cloud.shape[0], 1))
    analysis.uncertainties = np.empty(
        (analysis.corepoints.cloud.shape[0], 0),
        dtype=np.dtype(
            [
                ("lodetection", "<f8"),
                ("spread1", "<f8"),
                ("num_samples1", "<i8"),
                ("spread2", "<f8"),
                ("num_samples2", "<i8"),
            ]
        ),
    )
    analysis.timedeltas = [epoch.timestamp - ref_epoch.timestamp]


def test_modification_raises(analysis):
    # The property setters intended for construction from scratch cannot
    # be used on an existing analysis object
    with pytest.raises(Py4DGeoError):
        analysis.distances = analysis.distances

    with pytest.raises(Py4DGeoError):
        analysis.timedeltas = analysis.timedeltas


def test_region_growing_algorithm(analysis, tmp_path):
    algo = RegionGrowingAlgorithm(neighborhood_radius=2.0, seed_subsampling=20)

    # We need better testing data for this
    objects = algo.run(analysis)

    # Check that seeds and objects were stored
    assert analysis.seeds
    assert len(objects) == len(analysis.objects)

    imgfile = os.path.join(tmp_path, "object.png")
    objects[0].plot(filename=imgfile)
    assert os.path.isfile(imgfile)


def test_region_growing_seed():
    # Construct a seed
    seed = RegionGrowingSeed(0, 0, 1)

    # Assert the given properties
    assert seed.index == 0
    assert seed.start_epoch == 0
    assert seed.end_epoch == 1

    # Pickle and unpickle, then assert equality
    restored = pickle.loads(pickle.dumps(seed))

    assert seed.index == restored.index
    assert seed.start_epoch == restored.start_epoch
    assert seed.end_epoch == restored.end_epoch


def test_regular_corepoint_grid():
    grid = regular_corepoint_grid((0, 0), (1, 1), (4, 4))
    assert grid.shape == (16, 3)


def test_volume_cpd(analysis):
    # test of volume_cpd method, works if no method is called, to ensure that the function backward compatible
    # volume_cpd does not use the timedelta, so it's not affected by the timedeöta-vector being dublicated
    algo = RegionGrowingAlgorithm(neighborhood_radius=2.0, seed_subsampling=20)
    algo._analysis = analysis
    seeds = algo.find_seedpoints()

    n_corepoints, n_epochs = analysis.distances_for_compute.shape

    # asserting that epochs and indexes of seeds are reasonable and exist
    assert isinstance(seeds, list)
    assert len(seeds) > 0
    for s in seeds:
        assert 0 <= s.index < n_corepoints
        assert 0 <= s.start_epoch <= s.end_epoch <= n_epochs - 1


@pytest.mark.parametrize("method", ("linear_rdp", "linear_dtr"))
def test_linear_seed_detection(tmp_path, epochs, method):
    # test data needs to be created 'manually'. Timedelta from conftest.py is repeated and therfore twice as long, as the distance vector, wich then fails.
    ref_epoch, epoch = epochs
    ref_epoch.timestamp = "March 9th 2022, 16:32"
    epoch.timestamp = "March 9th 2022, 16:33"

    analysis = SpatiotemporalAnalysis(os.path.join(tmp_path, "scratch.zip"))
    analysis.reference_epoch = ref_epoch
    analysis.corepoints = epoch.cloud

    n_corepoints = analysis.corepoints.cloud.shape[0]
    n_epochs = 95

    ramp = np.linspace(0.0, 5.0, n_epochs)
    distances = np.tile(ramp, (n_corepoints, 1))
    distances[0, 40:45] = np.nan  # a data gap in one time series
    distances[1, :] = np.nan  # a time series without any valid data
    analysis.distances = distances

    analysis.uncertainties = np.zeros(
        (n_corepoints, n_epochs),
        dtype=np.dtype(
            [
                ("lodetection", "<f8"),
                ("spread1", "<f8"),
                ("num_samples1", "<i8"),
                ("spread2", "<f8"),
                ("num_samples2", "<i8"),
            ]
        ),
    )
    analysis.uncertainties["lodetection"] = 0.1
    analysis.timedeltas = [datetime.timedelta(days=float(i)) for i in range(n_epochs)]
    algo = RegionGrowingAlgorithm(
        neighborhood_radius=2.0, seed_subsampling=20, method=method
    )
    algo._analysis = analysis
    seeds = algo.find_seedpoints()

    # asserting that epochs and indexes of seeds are reasonable and exist
    assert isinstance(seeds, list)
    assert len(seeds) > 0
    for s in seeds:
        assert 0 <= s.index < n_corepoints
        assert 0 <= s.start_epoch <= s.end_epoch <= n_epochs - 1

    # linear methods sort seeds by descending change magnitude
    scorefunction = algo.seed_sorting_scorefunction()
    for s in seeds:
        magnitude = abs(
            distances[s.index, s.start_epoch] - distances[s.index, s.end_epoch]
        )
        assert scorefunction(s) == pytest.approx(-magnitude, nan_ok=True)

    # the change amplitude of the ramp is 5, so this threshold removes all seeds
    algo.height_threshold = 100.0
    assert algo.find_seedpoints() == []
    algo.height_threshold = 0.0

    # seeds longer than the maximum change period are discarded
    algo.max_change_period = 10
    assert all(s.end_epoch - s.start_epoch <= 10 for s in algo.find_seedpoints())
    algo.max_change_period = 200

    # seeds spanning the data gap are discarded
    algo.data_gap = 50
    for s in algo.find_seedpoints():
        assert not (s.start_epoch <= 49 and s.end_epoch >= 50)
    algo.data_gap = None

    # selected seed candidates are used instead of subsampling, and a time series
    # without valid data does not produce any seeds
    algo.seed_candidates = [1]
    assert algo.find_seedpoints() == []


def test_merged_object_by_change():
    test_distances = np.array(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [0.0, 2.0, 4.0, 6.0, 8.0],
            [0.0, -1.0, -2.0, -3.0, -4.0],
        ]
    )
    obj = MergedObjectByChange(
        indices=np.array([0, 1]),
        start_epoch=1,
        end_epoch=3,
        obj_4dobc=[0, 2],
        analysis=None,
        distances=test_distances,
    )

    assert np.array_equal(obj.indices, [0, 1])
    assert obj.start_epoch == 1
    assert obj.distance(0) == pytest.approx(2.0)
    assert obj.distance(1) == pytest.approx(4.0)


@pytest.mark.parametrize("ts", (simple_jump(), complex_timeseries()))
@pytest.mark.parametrize("window_size", (12, 24, 48))
@pytest.mark.parametrize("min_size", (6, 9, 12))
@pytest.mark.parametrize("jump", (1, 3))
@pytest.mark.parametrize("penalty", (1.0, 2.0))
def test_change_point_detection_against_ruptures(
    ts, window_size, min_size, jump, penalty
):
    algo = ruptures.Window(
        width=window_size,
        model="l1",
        min_size=min_size,
        jump=jump,
    )
    rcp = algo.fit_predict(ts, pen=penalty)

    from _py4dgeo import change_point_detection, ChangePointDetectionData

    data = ChangePointDetectionData(
        ts=ts, window_size=window_size, min_size=min_size, jump=jump, penalty=penalty
    )
    cpp = change_point_detection(data)

    # Assert that the two gave the same result
    assert len(rcp) == len(cpp)
    for r, c in zip(rcp, cpp):
        assert r == c


def test_custom_distance_function(analysis):
    def custom_distance(params):
        mask = ~np.isnan(params.ts1) & ~np.isnan(params.ts2)
        if not np.any(mask):
            return np.nan

        # Mask the two input arrays
        masked_ts1 = params.ts1[mask]
        masked_ts2 = params.ts2[mask]

        return np.sum(np.abs(masked_ts1 - masked_ts2)) / np.sum(
            np.abs(np.maximum(masked_ts1, masked_ts2))
        )

    class Custom4DOBC(RegionGrowingAlgorithm):
        def distance_measure(self):
            return custom_distance

    algo = Custom4DOBC(neighborhood_radius=2.0, seed_subsampling=20)
    objects = algo.run(analysis)


def test_aggregate_4dobcs(analysis):
    # aggregation requires 4D-OBCs
    with pytest.raises(Py4DGeoError):
        analysis.aggregate_4dobcs()

    algo = RegionGrowingAlgorithm(neighborhood_radius=2.0, seed_subsampling=20)
    objects = algo.run(analysis)
    assert len(objects) > 0

    merged = analysis.aggregate_4dobcs()
    assert all(isinstance(m, MergedObjectByChange) for m in merged)

    # every 4D-OBC is part of exactly one merged object
    assert sorted(i for m in merged for i in m.obj_4dobc) == list(range(len(objects)))

    # a merged object covers all of its 4D-OBCs in space and time
    for m in merged:
        parts = [objects[i] for i in m.obj_4dobc]
        assert set(m.indices) == set(i for obj in parts for i in obj.indices)
        assert m.start_epoch == min(obj.start_epoch for obj in parts)
        assert m.end_epoch == max(obj.end_epoch for obj in parts)

    # a temporal overlap can not exceed 1, so no 4D-OBCs are merged
    merged = analysis.aggregate_4dobcs(temporal_threshold=1.0)
    assert [m.obj_4dobc for m in merged] == [[i] for i in range(len(objects))]

    # a duplicated 4D-OBC overlaps completely with the original and is merged with it
    analysis.objects = objects + [objects[0]]
    merged = analysis.aggregate_4dobcs()
    assert any({0, len(objects)} <= set(m.obj_4dobc) for m in merged)


def test_merged_objects(analysis, tmp_path):
    # no merged objects stored yet
    assert analysis.merged_objects is None

    algo = RegionGrowingAlgorithm(neighborhood_radius=2.0, seed_subsampling=20)
    algo.run(analysis)
    merged = analysis.aggregate_4dobcs()

    # merged objects are stored in the analysis file
    restored = analysis.merged_objects
    assert len(restored) == len(merged)
    for m, r in zip(merged, restored):
        assert np.array_equal(m.indices, r.indices)
        assert m.start_epoch == r.start_epoch
        assert m.end_epoch == r.end_epoch
        assert m.obj_4dobc == r.obj_4dobc
        assert r._analysis is analysis

    index = merged[0].indices[0]
    assert restored[0].distance(index) == pytest.approx(merged[0].distance(index))

    # only MergedObjectByChange instances can be stored
    with pytest.raises(Py4DGeoError):
        analysis.merged_objects = analysis.objects

    # pickling drops the analysis backlink, it can be attached again
    unpickled = pickle.loads(pickle.dumps(merged[0]))
    assert unpickled._analysis is None
    unpickled.attach_analysis(analysis)
    assert unpickled.distance(index) == pytest.approx(merged[0].distance(index))

    imgfile = os.path.join(tmp_path, "merged_object.png")
    merged[0].plot(filename=imgfile)
    assert os.path.isfile(imgfile)

    # merged objects can be removed separately
    analysis.invalidate_results(seeds=False, objects=False, merged_objects=True)
    assert analysis.merged_objects is None
    assert analysis.objects is not None

    # removing the 4D-OBCs also removes the merged objects derived from them
    analysis.aggregate_4dobcs()
    analysis.invalidate_results(seeds=False, objects=True, merged_objects=False)
    assert analysis.merged_objects is None
    assert analysis.objects is None


def test_find_seedpoints_invalid_input(analysis, monkeypatch):
    algo = RegionGrowingAlgorithm(seed_subsampling=0)
    algo._analysis = analysis
    with pytest.raises(Py4DGeoError):
        algo.find_seedpoints()

    algo = RegionGrowingAlgorithm(method="unknown_method")
    algo._analysis = analysis
    with pytest.raises(ValueError):
        algo.find_seedpoints()

    # simulate that the optional rdp package is not installed
    monkeypatch.setitem(sys.modules, "rdp", None)
    algo = RegionGrowingAlgorithm(method="linear_rdp")
    algo._analysis = analysis
    with pytest.raises(Py4DGeoError):
        algo.find_seedpoints()


def test_region_growing_stop_at_seed(analysis):
    algo = RegionGrowingAlgorithm(
        neighborhood_radius=2.0, seed_subsampling=20, stop_at_seed=1
    )
    objects = algo.run(analysis)

    # only the first seed is processed
    assert len(objects) <= 1


def test_median_smoothing():
    ref = datetime.datetime(2022, 3, 9)
    timestamps = [ref + datetime.timedelta(days=i) for i in range(10)]

    distances = np.ones((3, 10))
    distances[0, :] = np.nan  # leading all-NaN row is kept as NaN
    distances[2, :] = 2.0
    distances[2, 5] = 100.0  # outlier

    smoothed = median_smoothing(distances, timestamps, ref, smoothing_window=4)

    assert smoothed.shape == distances.shape
    assert np.all(np.isnan(smoothed[0, :]))
    assert np.allclose(smoothed[1, :], 1.0)
    # the outlier is removed by the median
    assert smoothed[2, 5] == pytest.approx(2.0)

    with pytest.raises(ValueError):
        median_smoothing(np.full((2, 10), np.nan), timestamps, ref, smoothing_window=4)
