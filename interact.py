"""Step through the upstream streaming pipeline with one command per video block."""
import argparse
import builtins
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiment import UPSTREAM, decoded_frames

CONTROLS = {"left":(-.1,None), "right":(.1,None), "still":(0,None), "forward":(0,0),
            "back":(0,1), "strafe-left":(0,2), "strafe-right":(0,3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "weights", "image", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replay", nargs="+", choices=CONTROLS)
    args = parser.parse_args()
    blocks = len(args.replay) if args.replay else args.blocks
    if blocks < 1:
        parser.error("Set a positive block count")
    upstream, weights, image, output = (p.resolve() for p in (args.upstream,args.weights,args.image,args.output))
    if not image.is_file():
        parser.error("Missing input image")
    if subprocess.check_output(["git","-C",upstream,"rev-parse","HEAD"],text=True).strip() != UPSTREAM:
        parser.error("Unrecognized upstream revision")
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(upstream)
    sys.path.insert(0,str(upstream))
    import inference_streaming as streaming
    import pipeline.causal_inference as causal
    import torch

    options = SimpleNamespace(config_path="configs/inference_yaml/inference_universal.yaml",
                              checkpoint_path=str(weights / "base_distilled_model/base_distill.safetensors"),
                              pretrained_model_path=str(weights), output_folder=str(output),
                              max_num_output_frames=3*blocks, seed=args.seed)
    records = []
    console = builtins.input
    encode = causal.process_video

    def prompt(text):
        if "image path" in text:
            return str(image)
        if "Continue?" in text:
            return "n" if len(records) >= blocks else ""
        return console(text)

    def action(mode):
        if args.replay:
            command = args.replay[len(records)]
        else:
            command = console(" / ".join(CONTROLS) + " > ").strip().lower()
            while command not in CONTROLS:
                command = console("Choose a listed control > ").strip().lower()
        yaw, key = CONTROLS[command]
        record = {"block":len(records), "command":command, "start":time.perf_counter()}
        records.append(record)
        keyboard = torch.zeros(4, device="cuda", dtype=torch.long)
        if key is not None:
            keyboard[key] = 1
        return {"keyboard":keyboard, "mouse":torch.tensor([0.,yaw],device="cuda")}

    def publish(video, filename, *params, **kwargs):
        encode(video, filename, *params, **kwargs)
        if filename.endswith("_current.mp4"):
            record = records[-1]
            record["input_to_file_seconds"] = time.perf_counter() - record.pop("start")
            record["decoded_block_frames"] = decoded_frames(Path(filename))
            print(f"Block ready: {filename}", flush=True)
            (output/"interactions.json").write_text(json.dumps(records, indent=2))

    streaming.set_seed(args.seed)
    game = streaming.InteractiveGameInference(options)
    with torch.inference_mode(), patch("builtins.input", prompt), patch.object(causal,"get_current_action",action), patch.object(causal,"process_video",publish):
        game.generate_videos("universal")
    count = decoded_frames(output / (image.name + ".mp4"))
    if count != 12*blocks-3:
        raise RuntimeError(f"Incomplete interactive video: {count} frames")


if __name__ == "__main__":
    main()
