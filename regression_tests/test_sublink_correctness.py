import numpy as np
import pytest

from illustris_python import sublink


def nested_merger_tree():
    ids = np.arange(7, dtype=np.int64)
    masses = np.ones((7, 6), dtype=np.float64)
    return {
        'SubhaloID': ids,
        'FirstProgenitorID': np.array([1, -1, 3, -1, 5, -1, -1]),
        'NextProgenitorID': np.array([-1, 2, -1, 4, -1, 6, -1]),
        'MainLeafProgenitorID': np.array([1, 1, 3, 3, 5, 5, 6]),
        'SubhaloMassType': masses,
        'SnapNum': np.array([3, 2, 2, 1, 1, 0, 0]),
    }


def mass_definition_tree():
    masses = np.zeros((5, 6), dtype=np.float64)
    masses[:, 4] = [0, 10, 20, 4, 1]
    return {
        'SubhaloID': np.arange(5, dtype=np.int64),
        'FirstProgenitorID': np.array([1, 2, -1, 4, -1]),
        'NextProgenitorID': np.array([-1, 3, -1, -1, -1]),
        'MainLeafProgenitorID': np.array([2, 2, 2, 4, 4]),
        'SubhaloMassType': masses,
        'SnapNum': np.array([51, 50, 49, 50, 49]),
    }


def test_along_full_tree_recurses_through_every_secondary_subtree():
    tree = nested_merger_tree()

    assert sublink.numMergers(tree, alongFullTree=True) == 3


def test_default_mass_ratio_uses_both_masses_at_secondary_peak():
    tree = mass_definition_tree()

    assert sublink.numMergers(tree, minMassRatio=0.25) == 1


def test_legacy_independent_peak_definition_remains_available():
    tree = mass_definition_tree()

    assert sublink.numMergers(
        tree,
        minMassRatio=0.25,
        massRatioDefinition='independent_peaks',
    ) == 0


def test_secondary_peak_uses_first_earlier_primary_node_after_skip():
    tree = mass_definition_tree()
    tree['SnapNum'][1:3] = [51, 49]
    tree['SubhaloMassType'][1:3, 4] = [20, 10]

    ratio = sublink.mergerMassRatio(tree, 1, 3)

    assert ratio == pytest.approx(0.4)


def test_secondary_peak_requires_snapshot_numbers():
    tree = mass_definition_tree()
    del tree['SnapNum']

    with pytest.raises(Exception, match='require field: SnapNum'):
        sublink.numMergers(tree)


def test_wind_mass_ratio_is_rejected_instead_of_using_stellar_mass():
    tree = mass_definition_tree()

    with pytest.raises(ValueError, match='stellar, not wind'):
        sublink.numMergers(tree, massPartType='wind')
