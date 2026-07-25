from pathlib import Path

import h5py
import numpy as np
import pytest

from illustris_python import groupcat, snapshot


def write_snapshot(base, chunks):
    snapdir = Path(base) / 'snapdir_000'
    snapdir.mkdir()
    total_count = sum(len(chunk['Scalar']) for chunk in chunks)

    for chunk_number, chunk in enumerate(chunks):
        with h5py.File(snapdir / f'snap_000.{chunk_number}.hdf5', 'w') as handle:
            header = handle.create_group('Header')
            local = np.zeros(6, dtype=np.uint32)
            total = np.zeros(6, dtype=np.uint32)
            local[0] = len(chunk['Scalar'])
            total[0] = total_count
            header.attrs['NumPart_ThisFile'] = local
            header.attrs['NumPart_Total'] = total
            header.attrs['NumPart_Total_HighWord'] = np.zeros(6, dtype=np.uint32)
            particles = handle.create_group('PartType0')
            for field, values in chunk.items():
                particles.create_dataset(field, data=np.asarray(values))


def write_groupcat(base, chunks, declared_total=None):
    groupdir = Path(base) / 'groups_000'
    groupdir.mkdir()
    physical_total = sum(len(chunk['GroupMass']) for chunk in chunks)
    if declared_total is None:
        declared_total = physical_total

    for chunk_number, chunk in enumerate(chunks):
        with h5py.File(groupdir / f'groups_000.{chunk_number}.hdf5', 'w') as handle:
            header = handle.create_group('Header')
            header.attrs['Ngroups_Total'] = declared_total
            header.attrs['Ngroups_ThisFile'] = len(chunk['GroupMass'])
            header.attrs['Nsubgroups_Total'] = 0
            header.attrs['Nsubgroups_ThisFile'] = 0
            header.attrs['NumFiles'] = len(chunks)
            groups = handle.create_group('Group')
            for field, values in chunk.items():
                groups.create_dataset(field, data=np.asarray(values))
            handle.create_group('Subhalo')


def test_preallocated_fields_use_their_own_write_offsets(tmp_path):
    write_snapshot(
        tmp_path,
        [{'Scalar': [1.5, 2.5], 'Vector': [[1, 2], [3, 4]]}],
    )
    result = {
        'Scalar': np.full(8, -1.0),
        'Vector': np.full((8, 2), -1),
        'Scalar_write_offset': 2,
        'Vector_write_offset': 4,
    }

    returned = snapshot.loadSubset(
        str(tmp_path),
        0,
        'gas',
        fields=['Scalar', 'Vector'],
        result=result,
        sq=False,
    )

    assert returned['Scalar'].tolist() == [-1, -1, 1.5, 2.5, -1, -1, -1, -1]
    assert returned['Vector'].tolist() == [
        [-1, -1], [-1, -1], [-1, -1], [-1, -1],
        [1, 2], [3, 4], [-1, -1], [-1, -1],
    ]


def test_offset_can_allocate_destination_when_field_is_absent(tmp_path):
    write_snapshot(tmp_path, [{'Scalar': [1.5, 2.5]}])

    returned = snapshot.loadSubset(
        str(tmp_path),
        0,
        'gas',
        fields=['Scalar'],
        result={'Scalar_write_offset': 2},
    )

    assert returned.tolist() == [0.0, 0.0, 1.5, 2.5]


def test_preallocated_destination_rejects_unsafe_dtype_conversion(tmp_path):
    write_snapshot(tmp_path, [{'Scalar': [1.5, 2.5]}])

    with pytest.raises(TypeError, match='Unsafe dtype conversion'):
        snapshot.loadSubset(
            str(tmp_path),
            0,
            'gas',
            fields=['Scalar'],
            result={'Scalar': np.zeros(2, dtype=np.int64)},
        )


def test_preallocated_destination_rejects_insufficient_capacity(tmp_path):
    write_snapshot(tmp_path, [{'Scalar': [1.5, 2.5]}])

    with pytest.raises(ValueError, match='too small'):
        snapshot.loadSubset(
            str(tmp_path),
            0,
            'gas',
            fields=['Scalar'],
            result={
                'Scalar': np.zeros(3),
                'Scalar_write_offset': 2,
            },
        )


def test_unsigned_subset_offsets_do_not_underflow(tmp_path):
    write_snapshot(
        tmp_path,
        [{'Scalar': [0, 1]}, {'Scalar': [2, 3]}],
    )
    subset = {
        'offsetType': np.array([1, 0, 0, 0, 0, 0], dtype=np.uint64),
        'lenType': np.array([3, 0, 0, 0, 0, 0], dtype=np.uint64),
        'snapOffsets': np.array(
            [[0, 2], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
            dtype=np.uint64,
        ),
    }

    result = snapshot.loadSubset(
        str(tmp_path), 0, 'gas', fields=['Scalar'], subset=subset)

    assert result.tolist() == [1, 2, 3]


def test_single_file_groupcat_default_loads_all_fields(tmp_path):
    write_groupcat(
        tmp_path,
        [{'GroupMass': [1.0, 2.0], 'GroupFirstSub': [10, 20]}],
    )

    result = groupcat.loadHalos(str(tmp_path), 0)

    assert result['count'] == 2
    assert result['GroupMass'].tolist() == [1.0, 2.0]
    assert result['GroupFirstSub'].tolist() == [10, 20]


def test_groupcat_rejects_header_data_count_mismatch(tmp_path):
    write_groupcat(
        tmp_path,
        [{'GroupMass': [1.0]}, {'GroupMass': [2.0]}],
        declared_total=3,
    )

    with pytest.raises(Exception, match=r'Read \[2\].*expecting \[3\]'):
        groupcat.loadHalos(str(tmp_path), 0, fields=['GroupMass'])
