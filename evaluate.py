"""Measure apparent image motion and report match support for return trials."""
import argparse
import csv
import json
from pathlib import Path

import av
import cv2
import numpy as np


def grayscale_video(video):
    with av.open(str(video)) as container:
        return [frame.to_ndarray(format="gray") for frame in container.decode(video=0)]


def step_motion(first, second):
    points = cv2.goodFeaturesToTrack(first, maxCorners=300, qualityLevel=0.015, minDistance=8)
    if points is None:
        return None
    target, valid, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None)
    back, valid_back, _ = cv2.calcOpticalFlowPyrLK(second, first, target, None)
    keep = (valid.ravel() > 0) & (valid_back.ravel() > 0)
    keep &= np.linalg.norm((points - back)[:, 0], axis=1) < 1
    if keep.sum() < 12:
        return None
    return float(np.median((target - points)[keep, 0, 0]))


def describe(frame):
    return cv2.ORB_create(nfeatures=1200).detectAndCompute(frame, None)


def matched_view(left, right):
    keys_a, desc_a = left
    keys_b, desc_b = right
    if desc_a is None or desc_b is None:
        return 0, None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    if len(matches) < 8:
        return 0, None
    a = np.float32([keys_a[m.queryIdx].pt for m in matches])
    b = np.float32([keys_b[m.trainIdx].pt for m in matches])
    _, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if mask is None or mask.sum() < 8:
        return 0, None
    offsets = np.linalg.norm((a-b)[mask.ravel().astype(bool)], axis=1)
    return int(mask.sum()), float(np.median(offsets))


def measure(directory):
    trial = json.loads((directory / "actions.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    frames = grayscale_video(directory / "demo.mp4")
    if len(frames) != trial["condition_frames"]:
        raise ValueError(f"Frame count changed in {directory}")
    flow = [step_motion(a, b) for a,b in zip(frames, frames[1:])]
    mid = len(flow) // 2
    def median(values):
        valid = [v for v in values if v is not None]
        return float(np.median(valid)) if len(valid) >= len(values) * .8 else None
    first, last = median(flow[:mid]), median(flow[mid:])
    # A left pan moves the background right. Threshold units are px/frame at 640px.
    expected = {"still": (0,0), "left": (1,1), "right": (-1,-1), "return": (1,-1)}
    agrees = None
    if first is not None and last is not None:
        observed = tuple(int(np.sign(v)) if abs(v) >= .5 else 0 for v in (first,last))
        agrees = observed == expected[trial["action"]]
    n_matches, displacement = matched_view(describe(frames[0]), describe(frames[-1]))
    return {"scene_sha256":trial["image_sha256"], "seed":trial["seed"], "action":trial["action"],
            "policy":trial["policy"], "decoded_frames":len(frames), "latent_frames":trial["latent_frames"],
            "dx_first":first, "dx_last":last, "flow_agrees":agrees,
            "endpoint_inliers":n_matches, "endpoint_median_px":displacement,
            "rollout_fps":len(frames)*1000/result["rollout_gpu_ms"],
            "first_block_ms":result["first_block_gpu_ms"], "peak_mib":result["cuda_peak_allocated_mib"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    receipts = sorted(args.root.rglob("result.json"))
    if not receipts:
        parser.error("No completed trials")
    rows = [measure(p.parent) for p in receipts]
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
