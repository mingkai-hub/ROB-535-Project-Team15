"""Stereo datasets with ground-truth disparity, read from uncompressed zip archives under DATA_DIR.

Every sample is a dict:
    left, right  HxWx3 uint8 RGB, rectified
    disp         HxW float32 ground-truth disparity in pixels, 0 where invalid
    masks        dict of HxW bool masks (always "all" = valid GT; optional subsets
                 such as "noc", "fg", "bg", "obj")
    focal        rectified focal length in pixels
    baseline     stereo baseline in meters (depth = focal * baseline / disparity)
    meta         dict(dataset, split, sequence, frame, condition)

Each dataset class also defines `depth_bins` (meters) used for distance-binned metrics.
"""
import csv
import glob
import json
import os
import re

import numpy as np
import yaml

from fseval.io import ZipReader, decode_disparity, decode_mask, decode_rgb


class StereoDataset:
    """Map-style dataset (works with torch DataLoader) over a list of sample records."""

    name = "base"
    depth_bins = (0, 10, 20, 30, 50, 80)

    def __init__(self, records):
        self.records = records
        self.zips = ZipReader()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.load(self.records[index])

    def load(self, record):
        raise NotImplementedError

    def load_gt(self, record):
        """Ground truth only (no image decoding): dict(disp, masks, focal, baseline, meta)."""
        raise NotImplementedError

    def _meta(self, r):
        return dict(dataset=self.name, split=r["split"], sequence=r["sequence"],
                    frame=r["frame"], condition=r["condition"])

    def subset(self, stride=1, limit=0, frames=None):
        """Keep every `stride`-th record, optionally only listed frame keys, and cap at `limit`."""
        records = self.records[::stride]
        if frames is not None:
            records = [r for r in records if frame_key(r) in frames]
        if limit:
            records = records[:limit]
        self.records = records
        return self


def frame_key(record):
    """Stable identifier of a frame across runs: '<sequence>/<frame>'."""
    return f"{record['sequence']}/{record['frame']}"


# --------------------------------------------------------------------------------------
# KITTI Stereo 2015 (training split, frame _10)
# --------------------------------------------------------------------------------------
class Kitti2015(StereoDataset):
    """KITTI 2015 training set: 200 scenes with semi-dense LiDAR + CAD-model ground truth.

    Masks: "all" (disp_occ_0 > 0), "noc" (disp_noc_0 > 0, non-occluded),
           "fg"/"bg" (valid pixels on / off obj_map, for D1-fg / D1-bg).
    """

    name = "kitti2015"
    depth_bins = (0, 10, 20, 30, 50, 80)

    def __init__(self, data_dir, split="train"):
        if split != "train":
            raise ValueError("Only the KITTI 2015 training split has ground truth")
        root = os.path.join(data_dir, "kitti2015")
        self.stereo_zip = os.path.join(root, "stereo_train.zip")
        self.calib_zip = os.path.join(root, "calib_train.zip")
        super().__init__([])
        names = set(self.zips.namelist(self.stereo_zip))
        records = []
        for i in range(200):
            frame = f"{i:06d}"
            assert f"training/disp_occ_0/{frame}_10.png" in names, frame
            focal, baseline = self._read_calib(frame)
            records.append(dict(sequence="training", frame=frame, split=split,
                                condition="day", focal=focal, baseline=baseline))
        self.records = records

    def _read_calib(self, frame):
        text = self.zips.read(self.calib_zip, f"training/calib_cam_to_cam/{frame}.txt").decode()
        mats = {}
        for line in text.splitlines():
            key, _, values = line.partition(":")
            if key in ("P_rect_02", "P_rect_03"):
                mats[key] = np.array(values.split(), dtype=np.float64).reshape(3, 4)
        p2, p3 = mats["P_rect_02"], mats["P_rect_03"]
        focal = p2[0, 0]
        baseline = (p2[0, 3] - p3[0, 3]) / focal  # P[0,3] = focal * t_x
        return float(focal), float(baseline)

    def load_gt(self, r):
        f = r["frame"]
        read = lambda member: self.zips.read(self.stereo_zip, member)
        disp = decode_disparity(read(f"training/disp_occ_0/{f}_10.png"))
        disp_noc = decode_disparity(read(f"training/disp_noc_0/{f}_10.png"))
        obj = decode_mask(read(f"training/obj_map/{f}_10.png"))
        valid = disp > 0
        return dict(disp=disp,
                    masks={"all": valid, "noc": disp_noc > 0, "fg": valid & obj, "bg": valid & ~obj},
                    focal=r["focal"], baseline=r["baseline"], meta=self._meta(r))

    def load(self, r):
        f = r["frame"]
        read = lambda member: self.zips.read(self.stereo_zip, member)
        return dict(self.load_gt(r),
                    left=decode_rgb(read(f"training/image_2/{f}_10.png")),
                    right=decode_rgb(read(f"training/image_3/{f}_10.png")))


# --------------------------------------------------------------------------------------
# DSEC (training split, frame cameras)
# --------------------------------------------------------------------------------------
class Dsec(StereoDataset):
    """DSEC training sequences: rectified frame-camera pairs with LiDAR-based disparity
    (accumulated and SGM-filtered by the dataset authors, up to ~50 m).

    Ground-truth file names equal the image indices (verified against the timestamps).
    Only frames present in the left, right and disparity zips are used (images downloaded at 5 Hz).
    Day / dusk / night labels come from configs/dsec_conditions.csv when it exists.
    """

    name = "dsec"
    depth_bins = (0, 10, 20, 30, 40, 50)

    def __init__(self, data_dir, split="train", conditions_csv=None):
        if split != "train":
            raise ValueError("Only the DSEC training split has public ground truth")
        root = os.path.join(data_dir, "dsec", "train")
        conditions = read_conditions(conditions_csv)
        super().__init__([])
        records = []
        for seq_dir in sorted(glob.glob(os.path.join(root, "*", ""))):
            seq = os.path.basename(os.path.normpath(seq_dir))
            left_zip = os.path.join(seq_dir, "images", "left.zip")
            right_zip = os.path.join(seq_dir, "images", "right.zip")
            disp_zip = os.path.join(seq_dir, "disparity", "image.zip")
            if not (os.path.exists(left_zip) and os.path.exists(right_zip)):
                print(f"[dsec] {seq}: image zips not (yet) downloaded, skipped")
                continue
            focal, baseline = self._read_calib(os.path.join(seq_dir, "calibration", "cam_to_cam.yaml"))
            frames = (set(self.zips.namelist(left_zip)) & set(self.zips.namelist(right_zip))
                      & set(self.zips.namelist(disp_zip)))
            for name in sorted(frames):
                records.append(dict(sequence=seq, frame=name[:-4], split=split,
                                    condition=conditions.get(seq, "unknown"),
                                    focal=focal, baseline=baseline, left_zip=left_zip,
                                    right_zip=right_zip, disp_zip=disp_zip))
        self.records = records

    @staticmethod
    def _read_calib(path):
        with open(path) as fh:
            calib = yaml.safe_load(fh)
        q = np.array(calib["disparity_to_depth"]["cams_12"], dtype=np.float64)
        # Q maps (x, y, d, 1) to homogeneous 3D: Z = Q[2,3] / (Q[3,2] * d), i.e. focal / (d / B).
        focal = q[2, 3]
        baseline = 1.0 / q[3, 2]
        return float(focal), float(baseline)

    def load_gt(self, r):
        disp = decode_disparity(self.zips.read(r["disp_zip"], r["frame"] + ".png"))
        return dict(disp=disp, masks={"all": disp > 0},
                    focal=r["focal"], baseline=r["baseline"], meta=self._meta(r))

    def load(self, r):
        name = r["frame"] + ".png"
        return dict(self.load_gt(r),
                    left=decode_rgb(self.zips.read(r["left_zip"], name)),
                    right=decode_rgb(self.zips.read(r["right_zip"], name)))


def read_conditions(path):
    """Read a 'sequence,condition' CSV (e.g. day/night labels); missing file -> {}."""
    if not path or not os.path.exists(path):
        return {}
    with open(path) as fh:
        return {row["sequence"]: row["condition"] for row in csv.DictReader(fh)}


# --------------------------------------------------------------------------------------
# Argoverse 1.1 Stereo (train / val splits)
# --------------------------------------------------------------------------------------
ARGOVERSE_BASELINE_M = 0.2986  # rectified stereo baseline from the Argoverse stereo docs/API


class Argoverse(StereoDataset):
    """Argoverse 1.1 Stereo: 2464x2056 rectified pairs at 5 Hz with sparse LiDAR disparity
    (up to ~200 m). Ground truth is keyed by the left-image timestamp; the right image is
    the one with the nearest timestamp (gaps are < 0.3 ms vs. 200 ms frame spacing).

    Masks: "all" (disparity > 0) and "obj" (pixels on annotated objects).
    """

    name = "argoverse"
    depth_bins = (0, 10, 25, 50, 100, 150, 200)
    _TS = re.compile(r"(\d+)\.(?:jpg|png)$")

    def __init__(self, data_dir, split="trainval"):
        splits = {"train": ["train"], "val": ["val"], "trainval": ["train", "val"]}[split]
        root = os.path.join(data_dir, "argoverse")
        super().__init__([])
        records = []
        for sp in splits:
            for img_zip in sorted(glob.glob(os.path.join(root, "rectified_stereo_images_v1.1", sp, "*.zip"))):
                log = os.path.basename(img_zip)[:-4]
                disp_zip = os.path.join(root, "disparity_maps_v1.1", sp, f"{log}.zip")
                records.extend(self._index_log(img_zip, disp_zip, log, sp))
        self.records = records

    def _index_log(self, img_zip, disp_zip, log, split):
        names = self.zips.namelist(img_zip)
        calib = json.loads(self.zips.read(img_zip, "vehicle_calibration_stereo_info.json"))
        cams = {c["key"]: c["value"] for c in calib["camera_data_"]}
        focal = float(cams["image_raw_stereo_front_left_rect"]["focal_length_x_px_"])
        stamps = lambda tag, nl: np.array(sorted(int(self._TS.search(n).group(1))
                                                 for n in nl if f"/{tag}" in "/" + n))
        right = stamps("stereo_front_right_rect/", names)
        disp_ts = stamps("stereo_front_left_rect_disparity/", self.zips.namelist(disp_zip))
        records = []
        for t in disp_ts:
            j = int(np.argmin(np.abs(right - t)))
            gap_ms = abs(int(right[j]) - int(t)) / 1e6
            if gap_ms > 5.0:
                raise ValueError(f"No right image within 5 ms of {log}/{t} (gap {gap_ms:.2f} ms)")
            records.append(dict(sequence=log, frame=str(t), split=split, condition="na",
                                focal=focal, baseline=ARGOVERSE_BASELINE_M, img_zip=img_zip,
                                disp_zip=disp_zip, right_ts=int(right[j])))
        return records

    def load_gt(self, r):
        t = r["frame"]
        disp = decode_disparity(self.zips.read(
            r["disp_zip"], f"stereo_front_left_rect_disparity/disparity_{t}.png"))
        obj = decode_disparity(self.zips.read(
            r["disp_zip"], f"stereo_front_left_rect_objects_disparity/disparity_{t}.png")) > 0
        valid = disp > 0
        return dict(disp=disp, masks={"all": valid, "obj": valid & obj},
                    focal=r["focal"], baseline=r["baseline"], meta=self._meta(r))

    def load(self, r):
        t = r["frame"]
        return dict(self.load_gt(r),
                    left=decode_rgb(self.zips.read(
                        r["img_zip"], f"stereo_front_left_rect/stereo_front_left_rect_{t}.jpg")),
                    right=decode_rgb(self.zips.read(
                        r["img_zip"], f"stereo_front_right_rect/stereo_front_right_rect_{r['right_ts']}.jpg")))


DATASETS = {"kitti2015": Kitti2015, "dsec": Dsec, "argoverse": Argoverse}


def build_dataset(name, data_dir, split, **kwargs):
    return DATASETS[name](data_dir, split=split, **kwargs)
