"""Read images and disparity maps stored inside zip archives.

All datasets are kept as uncompressed zips (tools/remote_zip.py --zip, tools/pack_dirs.py),
so the loaders read members by name instead of opening loose files.
"""
import os
import zipfile

import cv2
import numpy as np


class ZipReader:
    """Caches open ZipFile handles, re-opening them after a fork (DataLoader workers)."""

    def __init__(self):
        self._handles = {}
        self._pid = os.getpid()

    def _get(self, archive):
        if os.getpid() != self._pid:  # forked worker: never reuse the parent's handles
            self._handles, self._pid = {}, os.getpid()
        handle = self._handles.get(archive)
        if handle is None:
            handle = self._handles[archive] = zipfile.ZipFile(archive)
        return handle

    def read(self, archive, member):
        return self._get(archive).read(member)

    def namelist(self, archive):
        return self._get(archive).namelist()

    def __getstate__(self):
        # Open handles cannot be pickled (spawned workers); they are re-opened lazily.
        return {"_handles": {}, "_pid": None}


def decode_rgb(buf):
    """Decode an encoded color image into an HxWx3 uint8 RGB array."""
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_png16(buf):
    """Decode a 16-bit single-channel PNG as uint16."""
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16 or img.ndim != 2:
        raise ValueError("Expected a single-channel 16-bit PNG")
    return img


def decode_disparity(buf, scale=256.0):
    """Decode a KITTI-style disparity PNG (uint16 / scale); 0 marks invalid pixels."""
    return decode_png16(buf).astype(np.float32) / scale


def decode_mask(buf):
    """Decode an 8/16-bit label PNG into a boolean mask of non-zero pixels."""
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode mask")
    if img.ndim == 3:
        img = img.max(axis=2)
    return img > 0
