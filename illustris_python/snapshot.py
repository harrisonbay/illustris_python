""" Illustris Simulation: Public Data Release.
snapshot.py: File I/O related to the snapshot files. """
from __future__ import print_function

import numpy as np
import h5py
import six
from os.path import expanduser, isfile

from .util import partTypeNum
from .groupcat import gcPath, offsetPath, loadSingle

def snapPath(basePath, snapNum, chunkNum=0):
    """ Return absolute path to a snapshot HDF5 file (modify as needed). """
    basePath = expanduser(basePath)
    snapPath = basePath + '/snapdir_' + str(snapNum).zfill(3) + '/'
    filePath1 = snapPath + 'snap_' + str(snapNum).zfill(3) + '.' + str(chunkNum) + '.hdf5'
    filePath2 = filePath1.replace('/snap_', '/snapshot_')

    if isfile(filePath1):
        return filePath1
    return filePath2

def getNumPart(header):
    """ Calculate number of particles of all types given a snapshot header. """
    if 'NumPart_Total_HighWord' not in header:
        return np.int64(header['NumPart_Total']) # new uint64 convention

    nTypes = 6

    nPart = np.zeros(nTypes, dtype=np.int64)
    for j in range(nTypes):
        nPart[j] = header['NumPart_Total'][j] | (np.int64(header['NumPart_Total_HighWord'][j]) << 32)

    return nPart


def loadSubset(basePath, snapNum, partType, fields=None, subset=None, mdi=None, sq=True, float32=False, result=None):
    """ Load a subset of fields for all particles/cells of a given partType.
        Named 'stars' aliases return only PartType4 entries with
        GFM_StellarFormationTime > 0; 'wind' returns entries with values <= 0.
        Use numeric partType 4 to load the raw combined stars+winds dataset.
        If offset and length specified, load only that subset of the partType.
        If mdi is specified, must be a list of integers of the same length as fields,
        giving for each field the multi-dimensional index (on the second dimension) to load.
          For example, fields=['Coordinates', 'Masses'] and mdi=[1, None] returns a 1D array
          of y-Coordinates only, together with Masses.
        If sq is True, return a numpy array instead of a dict if len(fields)==1.
        If float32 is True, load any float64 datatype arrays directly as float32 (save memory).
        If result is not None, should be a dict containing pre-allocated ndarrays for each
        requested field. And optionally: {field}_write_offset specifying the starting write offset
        to place the result within result[{field}]. Pre-allocated arrays must have sufficient
        capacity and a safely compatible dtype. A float64 to float32 destination requires
        float32=True."""
    partTypeName = str(partType).lower()
    phaseFilter = None
    if not partTypeName.isdigit():
        if partTypeName in ('star', 'stars', 'stellar'):
            phaseFilter = 'stars'
        elif partTypeName == 'wind':
            phaseFilter = 'wind'

    preallocatedResult = result is not None
    if result is None: result = {}
    if phaseFilter is not None and preallocatedResult:
        raise ValueError(
            "Pre-allocated result arrays require raw numeric partType 4; "
            "named stars/wind loads are filtered after reading."
        )

    ptNum = partTypeNum(partType)
    gName = "PartType" + str(ptNum)

    # make sure fields is not a single element
    if isinstance(fields, six.string_types):
        fields = [fields]
    elif fields is not None:
        fields = list(fields)
    if mdi is not None:
        mdi = list(mdi)

    # load header from first chunk
    with h5py.File(snapPath(basePath, snapNum), 'r') as f:

        header = dict(f['Header'].attrs.items())
        nPart = getNumPart(header)

        # decide global read size, starting file chunk, and starting file chunk offset
        if subset:
            offsetType = np.asarray(subset['offsetType'], dtype=np.int64)
            snapOffsets = np.asarray(subset['snapOffsets'], dtype=np.int64)
            offsetsThisType = offsetType[ptNum] - snapOffsets[ptNum, :]

            fileNum = np.max(np.where(offsetsThisType >= 0))
            fileOff = offsetsThisType[fileNum]
            numToRead = subset['lenType'][ptNum]
        else:
            fileNum = 0
            fileOff = 0
            numToRead = nPart[ptNum]

        result['count'] = numToRead

        if not numToRead:
            # print('warning: no particles of requested type, empty return.')
            return result

        # find a chunk with this particle type
        i = 1
        while gName not in f:
            f = h5py.File(snapPath(basePath, snapNum, i), 'r')
            i += 1

        # if fields not specified, load everything
        if not fields:
            fields = list(f[gName].keys())

        filterField = 'GFM_StellarFormationTime'
        filterFieldAdded = False
        if phaseFilter is not None and filterField not in fields:
            fields.append(filterField)
            filterFieldAdded = True
            if mdi is not None:
                mdi.append(None)

        fieldWriteOffsets = {}

        for i, field in enumerate(fields):
            # verify existence
            if field not in f[gName].keys():
                raise Exception("Particle type ["+str(ptNum)+"] does not have field ["+field+"]")

            # replace local length with global
            source = f[gName][field]
            shape = list(source.shape)

            # multi-dimensional index slice load
            if mdi is not None and mdi[i] is not None:
                if len(shape) != 2:
                    raise Exception("Read error: mdi requested on non-2D field ["+field+"]")
                shape = [numToRead]
            else:
                shape[0] = numToRead

            offsetKey = field + '_write_offset'
            writeOffset = result.get(offsetKey, 0)
            if not isinstance(writeOffset, (int, np.integer)) or writeOffset < 0:
                raise ValueError(offsetKey + " must be a non-negative integer")
            writeOffset = int(writeOffset)
            fieldWriteOffsets[field] = writeOffset

            # allocate within return dict
            if field not in result:
                shape[0] += writeOffset
                dtype = source.dtype
                if dtype == np.float64 and float32: dtype = np.float32
                result[field] = np.zeros(shape, dtype=dtype)
                continue

            destination = result[field]
            if not isinstance(destination, np.ndarray):
                raise TypeError("Pre-allocated result ["+field+"] must be an ndarray")
            if destination.ndim != len(shape) or destination.shape[1:] != tuple(shape[1:]):
                raise ValueError("Pre-allocated result ["+field+"] has incompatible shape")
            if destination.shape[0] < writeOffset + numToRead:
                raise ValueError("Pre-allocated result ["+field+"] is too small for requested write")

            safeCast = np.can_cast(source.dtype, destination.dtype, casting='safe')
            explicitFloat32Cast = (
                float32 and source.dtype == np.float64 and destination.dtype == np.float32
            )
            if not safeCast and not explicitFloat32Cast:
                raise TypeError(
                    "Unsafe dtype conversion for pre-allocated result ["
                    + field + "]: " + str(source.dtype) + " -> " + str(destination.dtype)
                )

    # loop over chunks
    readOffset = 0
    origNumToRead = numToRead

    while numToRead:
        f = h5py.File(snapPath(basePath, snapNum, fileNum), 'r')

        # no particles of requested type in this file chunk?
        if gName not in f:
            f.close()
            fileNum += 1
            fileOff  = 0
            continue

        # set local read length for this file chunk, truncate to be within the local size
        numTypeLocal = f['Header'].attrs['NumPart_ThisFile'][ptNum]

        numToReadLocal = numToRead

        if fileOff + numToReadLocal > numTypeLocal:
            numToReadLocal = int(numTypeLocal - fileOff)

        #print('['+str(fileNum).rjust(3)+'] off='+str(fileOff)+' read ['+str(numToReadLocal)+\
        #      '] of ['+str(numTypeLocal)+'] remaining = '+str(numToRead-numToReadLocal), flush=True)

        # loop over each requested field for this particle type and load
        for i, field in enumerate(fields):
            # define slice in destination array
            writeOffset = fieldWriteOffsets[field] + readOffset
            out_slice = np.s_[writeOffset:writeOffset+numToReadLocal]

            # define hyperslab in source file
            source_slice = np.s_[fileOff:fileOff+numToReadLocal]
            if mdi is not None and mdi[i] is not None:
                source_slice = np.s_[fileOff:fileOff+numToReadLocal, mdi[i]]

            #result[field][out_slice] = f[gName][field][source_slice]
            f[gName][field].read_direct(result[field], source_sel=source_slice, dest_sel=out_slice)

        readOffset += numToReadLocal
        numToRead -= numToReadLocal
        fileNum   += 1
        fileOff    = 0  # start at beginning of all file chunks other than the first

        f.close()

    # verify we read the correct number
    if origNumToRead != readOffset:
        raise Exception("Read ["+str(readOffset)+"] particles, but was expecting ["+str(origNumToRead)+"]")

    if phaseFilter is not None:
        formationTime = result[filterField]
        mask = formationTime > 0 if phaseFilter == 'stars' else formationTime <= 0
        for field in fields:
            result[field] = result[field][mask]
        result['count'] = int(np.count_nonzero(mask))
        if filterFieldAdded:
            del result[filterField]
            fields.remove(filterField)

    # only a single field? then return the array instead of a single item dict
    if sq and len(fields) == 1:
        return result[fields[0]]

    return result


def getSnapOffsets(basePath, snapNum, id, type):
    """ Compute offsets within snapshot for a particular group/subgroup. """
    r = {}

    # old or new format
    if 'fof_subhalo' in gcPath(basePath, snapNum):
        # use separate 'offsets_nnn.hdf5' files
        with h5py.File(offsetPath(basePath, snapNum), 'r') as f:
            groupFileOffsets = np.asarray(
                f['FileOffsets/'+type][()], dtype=np.int64)
            r['snapOffsets'] = np.asarray(
                np.transpose(f['FileOffsets/SnapByType'][()]), dtype=np.int64)  # consistency
    else:
        # load groupcat chunk offsets from header of first file
        with h5py.File(gcPath(basePath, snapNum), 'r') as f:
            groupFileOffsets = np.asarray(
                f['Header'].attrs['FileOffsets_'+type], dtype=np.int64)
            r['snapOffsets'] = np.asarray(
                f['Header'].attrs['FileOffsets_Snap'], dtype=np.int64)

    # calculate target groups file chunk which contains this id
    groupFileOffsets = int(id) - groupFileOffsets
    fileNum = np.max(np.where(groupFileOffsets >= 0))
    groupOffset = groupFileOffsets[fileNum]

    # load the length (by type) of this group/subgroup from the group catalog
    with h5py.File(gcPath(basePath, snapNum, fileNum), 'r') as f:
        r['lenType'] = f[type][type+'LenType'][groupOffset, :]

    # old or new format: load the offset (by type) of this group/subgroup within the snapshot
    if 'fof_subhalo' in gcPath(basePath, snapNum):
        with h5py.File(offsetPath(basePath, snapNum), 'r') as f:
            r['offsetType'] = np.asarray(
                f[type+'/SnapByType'][id, :], dtype=np.int64)

            # add TNG-Cluster specific offsets if present
            if 'OriginalZooms' in f:
                for key in f['OriginalZooms']:
                    r[key] = f['OriginalZooms'][key][()] 
    else:
        with h5py.File(gcPath(basePath, snapNum, fileNum), 'r') as f:
            r['offsetType'] = np.asarray(
                f['Offsets'][type+'_SnapByType'][groupOffset, :], dtype=np.int64)

    return r


def loadSubhalo(basePath, snapNum, id, partType, fields=None):
    """ Load all particles/cells of one type for a specific subhalo
        (optionally restricted to a subset fields). """
    # load subhalo length, compute offset, call loadSubset
    subset = getSnapOffsets(basePath, snapNum, id, "Subhalo")
    return loadSubset(basePath, snapNum, partType, fields, subset=subset)


def loadHalo(basePath, snapNum, id, partType, fields=None):
    """ Load all particles/cells of one type for a specific halo
        (optionally restricted to a subset fields). """
    # load halo length, compute offset, call loadSubset
    subset = getSnapOffsets(basePath, snapNum, id, "Group")
    return loadSubset(basePath, snapNum, partType, fields, subset=subset)


def loadOriginalZoom(basePath, snapNum, id, partType, fields=None):
    """ Load all particles/cells of one type corresponding to an
        original (entire) zoom simulation. TNG-Cluster specific.
        (optionally restricted to a subset fields). """
    # load fuzz length, compute offset, call loadSubset                                                                     
    subset = getSnapOffsets(basePath, snapNum, id, "Group")

    # identify original halo ID and corresponding index
    halo = loadSingle(basePath, snapNum, haloID=id)
    assert 'GroupOrigHaloID' in halo, 'Error: loadOriginalZoom() only for the TNG-Cluster simulation.'
    orig_index = np.where(subset['HaloIDs'] == halo['GroupOrigHaloID'])[0][0]

    # (1) load all FoF particles/cells
    subset['lenType'] = subset['GroupsTotalLengthByType'][orig_index, :]
    subset['offsetType'] = subset['GroupsSnapOffsetByType'][orig_index, :]

    data1 = loadSubset(basePath, snapNum, partType, fields, subset=subset)

    # (2) load all non-FoF particles/cells
    subset['lenType'] = subset['OuterFuzzTotalLengthByType'][orig_index, :]
    subset['offsetType'] = subset['OuterFuzzSnapOffsetByType'][orig_index, :]

    data2 = loadSubset(basePath, snapNum, partType, fields, subset=subset)

    # combine and return
    if isinstance(data1, np.ndarray):
        # protect against empty data
        if isinstance(data2, dict):
            return data1
        return np.concatenate((data1,data2), axis=0)
    
    # protect against empty data
    if data1["count"] == 0:
        return data2
    elif data2["count"] == 0:
        return data1
    
    data = {'count':data1['count']+data2['count']}
    for key in data1.keys():
        if key == 'count': continue
        data[key] = np.concatenate((data1[key],data2[key]), axis=0)
    return data

