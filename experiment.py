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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preview", "run"))
    parser.add_argument("--action", choices=ACTIONS, default="return")
    parser.add_argument("--latent-frames", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    for option in ("upstream", "weights", "image", "output"):
        parser.add_argument("--" + option, type=Path)
    args = parser.parse_args()
    yaw = camera_yaw(args.action, args.latent_frames)
    trial = {"action": args.action, "seed": args.seed, "latent_frames": args.latent_frames,
             "condition_frames": len(yaw), "mouse_yaw": yaw, "upstream": UPSTREAM}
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
    trial["image_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    (output / "actions.json").write_text(json.dumps(trial, indent=2))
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
    # Substitute only the upstream offline entry point's random action provider.
    with patch.object(inference, "Bench_actions_universal", lambda n: action_tensors(yaw, n)):
        game.generate_videos()
    torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - start
    counts = {name: decoded_frames(output / name) for name in ("demo.mp4", "demo_icon.mp4")}
    if set(counts.values()) != {len(yaw)}:
        raise RuntimeError(f"Expected {len(yaw)} frames in both exports, got {counts}")
    result = {"decoded_frames": counts, "load_generate_export_seconds": wall_seconds,
              "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    (output / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
