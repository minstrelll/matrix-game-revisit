"""Fit a two-parameter ranker from *generated* reference-policy rollouts."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from cache_policy import block_headings, candidate_features
from evaluate import describe, grayscale_video, matched_view


def examples(directory):
    trial = json.loads((directory / "actions.json").read_text())
    headings = block_headings(trial["mouse_yaw"], trial["latent_frames"])
    frames = grayscale_video(directory / "demo.mp4")
    if len(frames) != trial["condition_frames"]:
        raise ValueError("Incomplete reference video")
    # One center frame per block. First block decodes 9 frames; later blocks decode 12.
    centers = [describe(frames[(max(0, 12*b-3) + 12*(b+1)-4)//2]) for b in range(len(headings))]
    for b in range(2, len(centers)):
        overlap = [matched_view(centers[i], centers[b])[0] for i in range(b)]
        for older, newer in itertools.combinations(range(b), 2):
            gap = overlap[older] - overlap[newer]
            if abs(gap) < 5:
                continue
            delta = np.subtract(candidate_features(headings,b,older), candidate_features(headings,b,newer))
            yield delta, int(gap > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout-sha", required=True)
    args = parser.parse_args()
    splits = {"train": [], "holdout": []}
    sources = {"train": [], "holdout": []}
    for receipt in sorted(args.runs.rglob("result.json")):
        directory = receipt.parent
        trial = json.loads((directory / "actions.json").read_text())
        if trial["policy"] != "recent":
            continue
        split = "holdout" if trial["image_sha256"] == args.holdout_sha else "train"
        splits[split].extend(examples(directory))
        sources[split].append(str(directory.relative_to(args.runs)))
    if not all(splits.values()):
        raise ValueError("Both training and held-out examples are required")
    def unpack(rows):
        inputs, targets = zip(*rows)
        return np.array(inputs), np.array(targets)
    x,y = unpack(splits["train"])
    weights = np.zeros(2)
    for step in range(1000):
        prob = 1 / (1 + np.exp(-np.clip(x @ weights, -40, 40)))
        weights -= .1 * (x.T @ (prob-y) / len(y) + .005 * weights)
    report = {"weights": weights.tolist(), "features":["absolute_heading_difference","age_in_blocks_divided_by_4"],
              "target":"larger geometric inlier count; ignore gaps below five", "sources":sources,
              "holdout_sha":args.holdout_sha, "optimizer":"full batch logistic regression; 1000 steps, lr 0.1, L2 0.005"}
    for split,rows in splits.items():
        x,y = unpack(rows)
        report[split] = {"pairs":len(y), "older_preferred":int(y.sum()),
                         "learned_correct":int(np.sum(((x @ weights) > 0)==y)),
                         "recent_correct":int(np.sum(y==0))}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:report[k] for k in ("weights","train","holdout")},indent=2))


if __name__ == "__main__":
    main()
