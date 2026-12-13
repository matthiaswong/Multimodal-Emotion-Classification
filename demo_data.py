"""Create 30 invented posts and small local test fixtures, without external data."""
import csv
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw

from emotion_data import LABELS

EXAMPLES = {
    "Anger": ["That was unfair", "I am furious", "Another infuriating delay", "So frustrated", "This is outrageous", "I can't stand this change"],
    "Joy": ["We finally did it!", "What a lovely day", "My friends made me smile", "That was so much fun", "I feel delighted", "I am thrilled we won"],
    "Neutral/Other": ["Here are the notes", "An update is available", "The meeting starts at noon", "List of changes", "This is the timetable", "Version two is online"],
    "Sadness": ["I miss my friend", "Today was heartbreaking", "I feel so lonely", "We lost again", "I am feeling down", "I wish they were still here"],
    "Surprise": ["I never expected that", "Wait, what just happened?", "That came out of nowhere", "How is this possible?", "I am stunned", "What a twist!"],
}
COLOURS = ("#d65640", "#f7b939", "#a9b5b7", "#447abd", "#975ed5")


def fixture(label, variant, frame=0):
    # Intentionally simple, label-correlated shapes. These are not Reddit media.
    im = Image.new("RGB", (96, 96), "white")
    x = 25 + variant * 4 + frame * 2
    ImageDraw.Draw(im).ellipse((x - 18, 19, x + 18, 55 + variant * 2), fill=COLOURS[label])
    return im


def make_demo(root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    for split, indices in [("train", range(4)), ("validation", range(4, 6))]:
        with (root / f"{split}_set.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["post_id", "title", "text", "media_type", "local_media_path", "post_sentiment"])
            for lab, name in enumerate(LABELS):
                for i in indices:
                    key = f"example-{lab}-{i}"
                    kind = ["text", "image", "image", "video", "image", "video"][i]
                    path = ""
                    if kind == "image":
                        path = key + ".png"
                        fixture(lab, i).save(root / path)
                    if kind == "video":
                        path = key + ".mp4"
                        encoder = ffmpeg.write_frames(str(root / path), (96, 96), fps=6,
                                                      codec="libx264", output_params=["-threads", "1"])
                        encoder.send(None)
                        try:
                            for t in range(12):
                                encoder.send(fixture(lab, i, t).tobytes())
                        finally:
                            encoder.close()
                    writer.writerow([key, EXAMPLES[name][i], "", kind, path, name])
    (root / "unlabelled.csv").write_text(
        "post_id,title,text,image_path,video_path\n"
        "a,We made it!,I am so happy,,\n"
        "b,Look at this,,example-4-4.png,example-4-5.mp4\n"
        "c,,,example-1-4.png,\n"
        "d,,,,example-3-5.mp4\n", encoding="utf-8")


if __name__ == "__main__":
    make_demo("runs/demo/posts")
