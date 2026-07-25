from pathlib import Path

import h5py
import numpy as np
import pytest

from illustris_python import cartesian, groupcat, lhalotree, snapshot, sublink, util


def write_parttype4_snapshot(base):
    snapdir = Path(base) / 'snapdir_000'
    snapdir.mkdir()
    with h5py.File(snapdir / 'snap_000.0.hdf5', 'w') as handle:
        header = handle.create_group('Header')
        counts = np.zeros(6, dtype=np.uint32)
        counts[4] = 4
        header.attrs['NumPart_ThisFile'] = counts
        header.attrs['NumPart_Total'] = counts
        header.attrs['NumPart_Total_HighWord'] = np.zeros(6, dtype=np.uint32)
        particles = handle.create_group('PartType4')
        particles.create_dataset(
            'GFM_StellarFormationTime',
            data=np.array([0.5, -0.1, 0.0, 0.75]),
        )
        particles.create_dataset('ParticleIDs', data=np.array([10, 20, 30, 40]))


def test_named_stars_and_wind_are_disjoint_filtered_populations(tmp_path):
    write_parttype4_snapshot(tmp_path)

    stars = snapshot.loadSubset(
        str(tmp_path), 0, 'stars', fields=['ParticleIDs'])
    wind = snapshot.loadSubset(
        str(tmp_path), 0, 'wind', fields=['ParticleIDs'])
    raw = snapshot.loadSubset(
        str(tmp_path), 0, 4, fields=['ParticleIDs'])

    assert stars.tolist() == [10, 40]
    assert wind.tolist() == [20, 30]
    assert raw.tolist() == [10, 20, 30, 40]


def test_filtered_population_reports_filtered_count(tmp_path):
    write_parttype4_snapshot(tmp_path)

    stars = snapshot.loadSubset(str(tmp_path), 0, 'stars', sq=False)

    assert stars['count'] == 2
    assert stars['ParticleIDs'].tolist() == [10, 40]


def test_filtered_population_rejects_preallocated_raw_buffer(tmp_path):
    write_parttype4_snapshot(tmp_path)

    with pytest.raises(ValueError, match='raw numeric partType 4'):
        snapshot.loadSubset(
            str(tmp_path),
            0,
            'stars',
            fields=['ParticleIDs'],
            result={'ParticleIDs': np.zeros(4, dtype=np.int64)},
        )


def test_unsigned_groupfirstsub_sentinel_is_normalized(tmp_path):
    groupdir = Path(tmp_path) / 'groups_000'
    groupdir.mkdir()
    with h5py.File(groupdir / 'groups_000.0.hdf5', 'w') as handle:
        header = handle.create_group('Header')
        header.attrs['Ngroups_Total'] = 2
        header.attrs['Ngroups_ThisFile'] = 2
        header.attrs['Nsubgroups_Total'] = 0
        header.attrs['Nsubgroups_ThisFile'] = 0
        header.attrs['NumFiles'] = 1
        groups = handle.create_group('Group')
        groups.create_dataset(
            'GroupFirstSub',
            data=np.array([0, 2**32 - 1], dtype=np.uint32),
        )
        handle.create_group('Subhalo')

    first_sub = groupcat.loadHalos(
        str(tmp_path), 0, fields=['GroupFirstSub'])

    assert first_sub.dtype == np.int32
    assert first_sub.tolist() == [0, -1]


def test_user_paths_are_expanded_consistently(monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path))

    assert '~' not in groupcat.gcPath('~/simulation/output', 0)
    assert '~' not in str(groupcat.offsetPath('~/simulation/output', 0))
    assert '~' not in snapshot.snapPath('~/simulation/output', 0)


def test_numpy_bbox_and_narrow_integer_volume_are_safe(tmp_path):
    cartdir = Path(tmp_path) / 'cartesian_000'
    cartdir.mkdir()
    with h5py.File(cartdir / 'cartesian_000.0.hdf5', 'w') as handle:
        header = handle.create_group('Header')
        header.attrs['NumPixels'] = 2
        handle.create_dataset('Value', data=np.arange(8))

    result = cartesian.loadSubset(
        str(tmp_path),
        0,
        fields=['Value'],
        bbox=np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32),
    )
    _, volume, _ = cartesian._normalizeBBox(
        [np.zeros(3, dtype=np.int32), np.full(3, 2047, dtype=np.int32)],
        4096,
    )

    assert result.tolist() == list(range(8))
    assert volume == 2**33


def test_reversed_bbox_is_rejected_before_allocation():
    with pytest.raises(ValueError, match='greater than or equal'):
        cartesian._normalizeBBox([[1, 0, 0], [0, 1, 1]], 2)


def test_particle_type_numbers_are_range_checked():
    with pytest.raises(ValueError, match='between 0 and 5'):
        util.partTypeNum(6)


def test_sublink_branch_modes_are_mutually_exclusive():
    with pytest.raises(ValueError, match='mutually exclusive'):
        sublink.loadTree('/unused', 0, 0, onlyMPB=True, onlyMDB=True)


def test_lhalotree_can_remap_connectivity_to_flat_result(tmp_path):
    groupdir = Path(tmp_path) / 'groups_000'
    groupdir.mkdir()
    with h5py.File(groupdir / 'groups_000.0.hdf5', 'w') as handle:
        header = handle.create_group('Header')
        header.attrs['FileOffsets_Subhalo'] = np.array([0], dtype=np.int64)
        offsets = handle.create_group('Offsets')
        offsets.create_dataset('Subhalo_LHaloTreeFile', data=[0])
        offsets.create_dataset('Subhalo_LHaloTreeIndex', data=[2])
        offsets.create_dataset('Subhalo_LHaloTreeNum', data=[0])

    treedir = Path(tmp_path) / 'trees' / 'treedata'
    treedir.mkdir(parents=True)
    with h5py.File(treedir / 'trees_sf1_135.0.hdf5', 'w') as handle:
        tree = handle.create_group('Tree0')
        tree.create_dataset('FirstProgenitor', data=[-1, -1, 4, -1, -1])
        tree.create_dataset('NextProgenitor', data=[-1, -1, -1, -1, -1])
        tree.create_dataset('SubhaloNumber', data=[10, 11, 12, 13, 14])

    raw = lhalotree.loadTree(
        str(tmp_path), 0, 0, fields=['FirstProgenitor', 'SubhaloNumber'])
    remapped = lhalotree.loadTree(
        str(tmp_path),
        0,
        0,
        fields=['FirstProgenitor', 'SubhaloNumber'],
        remapIndices=True,
    )

    assert raw['FirstProgenitor'].tolist() == [4, -1]
    assert remapped['FirstProgenitor'].tolist() == [1, -1]
