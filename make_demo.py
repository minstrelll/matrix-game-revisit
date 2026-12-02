"""Create a synchronized 2x2 replay from four completed single-scene trials."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import av
from PIL import Image, ImageDraw


def render(root, destination):
    names = [("still-recent", "STILL"), ("left-recent", "LOOK LEFT"),
             ("right-recent", "LOOK RIGHT"), ("return-recent", "LEFT / RIGHT")]
    with ExitStack() as stack:
        readers = [stack.enter_context(av.open(str(root / name / "demo.mp4"))) for name,_ in names]
        videos = [r.decode(video=0) for r in readers]
        writer = stack.enter_context(av.open(str(destination), "w"))
        stream = writer.add_stream("libx264", rate=12)
        stream.width, stream.height, stream.pix_fmt = 960, 584, "yuv420p"
        for idx, group in enumerate(zip(*videos, strict=True)):
            canvas = Image.new("RGB", (960,584), (19,25,32))
            draw = ImageDraw.Draw(canvas)
            for i, frame in enumerate(group):
                x, y = 480 * (i % 2), 292 * (i // 2)
                canvas.paste(frame.to_image().resize((480,264), Image.Resampling.LANCZOS), (x,y+28))
                draw.text((x+10,y+7), f"{names[i][1]}     frame {idx+1}", fill="white")
            video_frame = av.VideoFrame.from_image(canvas)
            for packet in stream.encode(video_frame):
                writer.mux(packet)
            if idx in (0,28,56):
                canvas.save(destination.with_name(f"{destination.stem}-{idx:02}.jpg"), quality=87)
        for packet in stream.encode():
            writer.mux(packet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.suite, args.output)
