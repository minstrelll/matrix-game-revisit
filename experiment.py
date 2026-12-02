"""Controlled camera actions for the universal Matrix-Game 2.0 checkpoint."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cache_policy import instrument, retention_plan

UPSTREAM = "51913b2bfa78a6d54de912b8348b1d318f4d36e2"
ACTIONS = ("still", "left", "right", "return")


def camera_yaw(action, latent_frames):
    if action not in ACTIONS or latent_frames < 3 or latent_frames % 3:
        raise ValueError("Choose a listed action and a positive multiple of 3 latent frames.")
    n = (latent_frames - 1) * 4
    if action == "return":
        return [0.0] + [-0.1] * (n // 2) + [0.1] * (n // 2)
    value = {"still": 0.0, "left": -0.1, "right": 0.1}[action]
    return [0.0] + [value] * n


def action_tensors(yaw, num_frames):
    import torch

    if len(yaw) != num_frames:
        raise ValueError("Action and video lengths differ")
    mouse = torch.zeros((num_frames, 2))
    mouse[:, 1] = torch.tensor(yaw)
    return {"mouse_condition": mouse, "keyboard_condition": torch.zeros((num_frames, 4))}


def decoded_frames(path):
    import av

    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def manifest(action, latent_frames, policy, seed, weights=None):
    yaw = camera_yaw(action, latent_frames)
    trace = retention_plan(yaw, latent_frames, policy, weights)
    return {"action": action, "seed": seed, "latent_frames": latent_frames,
             "condition_frames": len(yaw), "policy": policy, "visual_cache": trace, "mouse_yaw": yaw, "upstream": UPSTREAM}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preview", "run", "suite"))
    parser.add_argument("--action", choices=ACTIONS, default="return")
    parser.add_argument("--latent-frames", type=int, default=15)
    parser.add_argument("--policy", choices=("recent", "anchor", "action", "learned"), default="recent")
    parser.add_argument("--seed", type=int, default=42)
    for option in ("upstream", "weights", "image", "output"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--selector", type=Path, help="Fitted selector JSON for learned policy")
    args = parser.parse_args()
    coefficients = json.loads(args.selector.read_text())["weights"] if args.selector else None
    if args.policy == "learned" and coefficients is None:
        parser.error("--policy learned requires --selector")
    trial = manifest(args.action, args.latent_frames, args.policy, args.seed, coefficients)
    if args.mode == "preview":
        print(json.dumps(trial, indent=2))
        return

    if not all((args.upstream, args.weights, args.image, args.output)):
        parser.error("run requires --upstream --weights --image --output")
    upstream, weights, image, output = (
        p.resolve() for p in (args.upstream, args.weights, args.image, args.output)
    )
    revision = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        parser.error("Use the pinned upstream revision listed in README.md")
    checkpoint = weights / "base_distilled_model/base_distill.safetensors"
    for path in (checkpoint, weights / "Wan2.1_VAE.pth",
                 weights / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                 upstream / "inference.py", image):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    os.chdir(upstream)
    sys.path.insert(0, str(upstream))
    import inference
    import torch

    options = SimpleNamespace(config_path="configs/inference_yaml/inference_universal.yaml",
                              checkpoint_path=str(checkpoint), pretrained_model_path=str(weights),
                              img_path=str(image), output_folder=str(output),
                              num_output_frames=args.latent_frames, seed=args.seed)
    inference.set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    game = inference.InteractiveGameInference(options)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    cases = [(args.action, args.policy)]
    if args.mode == "suite":
        cases = [(action, "recent") for action in ACTIONS] + [("return", "anchor"), ("return", "action")]
    for action, policy in cases:
        case_output = output / f"{action}-{policy}" if args.mode == "suite" else output
        case_output.mkdir(parents=True, exist_ok=False)
        trial = manifest(action, args.latent_frames, policy, args.seed, coefficients)
        if policy == "learned":
            trial["selector_weights"] = coefficients
        trial["image_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
        (case_output / "actions.json").write_text(json.dumps(trial, indent=2))
        game.args.output_folder = str(case_output)
        game.config.mode = "universal"
        inference.set_seed(args.seed)
        run_trial(game, inference, trial, case_output, load_seconds)


def run_trial(game, inference, trial, output, load_seconds):
    import torch
    yaw = trial["mouse_yaw"]
    trace = trial["visual_cache"]
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    events, observed, handles = instrument(game.pipeline, trace)
    # Substitute only the upstream offline entry point's random action provider.
    with torch.inference_mode(), patch.object(inference, "Bench_actions_universal", lambda n: action_tensors(yaw, n)):
        game.generate_videos()
    torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - start
    for handle in handles:
        handle.remove()
    if len(observed) != len(trace) or len(events) != len(trace) + 1:
        raise RuntimeError("Timing trace incomplete")
    counts = {name: decoded_frames(output / name) for name in ("demo.mp4", "demo_icon.mp4")}
    if set(counts.values()) != {len(yaw)}:
        raise RuntimeError(f"Expected {len(yaw)} frames in both exports, got {counts}")
    result = {"first_block_gpu_ms": events[0].elapsed_time(events[1]),
              "rollout_gpu_ms": events[0].elapsed_time(events[-1]),
              "observed_blocks": observed, "decoded_frames": counts,
              "model_load_seconds": load_seconds, "generate_export_seconds": wall_seconds,
              "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    (output / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
