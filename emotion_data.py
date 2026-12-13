"""CSV input, image conversion and deterministic video sampling."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageOps

LABELS = ("Anger", "Joy", "Neutral/Other", "Sadness", "Surprise")
LABEL_IDS = {label.casefold(): i for i, label in enumerate(LABELS)}
LABEL_IDS.update({"neutral": 2, "other": 2, "neutral/other": 2})
N_FRAMES = 8


@dataclass(frozen=True)
class Post:
    key: str
    text: str
    image: Path | None
    video: Path | None
    label: int | None


def local_path(raw: str, csv_dir: Path) -> Path | None:
    if raw.lower() in {"", "none", "null", "nan", "n/a"}:
        return None
    path = Path(raw.replace(chr(92), "/")).expanduser()
    for candidate in (csv_dir / path, path):
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(f"Media not found: {raw!r}. Use a local path relative to the CSV.")


def read_posts(csv_path: Path, require_labels: bool = True) -> list[Post]:
    """Accept the original one-media schema or separate image_path/video_path."""
    csv_path = Path(csv_path)
    rows, seen = [], set()
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for line, row in enumerate(reader, 2):
            def get(name):
                return (row.get(name) or "").strip()

            try:
                key = get("post_id") or get("id") or f"row-{line}"
                if key in seen:
                    raise ValueError(f"Duplicate post ID {key!r}")
                seen.add(key)
                text = " ".join((get("title") + " " + get("text")).split())
                image = local_path(get("image_path"), csv_path.parent)
                video = local_path(get("video_path"), csv_path.parent)
                media = local_path(get("local_media_path"), csv_path.parent)
                kind = get("media_type").lower()
                if media:
                    if kind in {"video", "mp4", "gif"} or (
                        not kind and media.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".gif"}
                    ):
                        if video:
                            raise ValueError("Specify only one video path")
                        video = media
                    elif kind in {"image", "photo", "picture", "jpg", "png", ""}:
                        if image:
                            raise ValueError("Specify only one image path")
                        image = media
                    else:
                        raise ValueError("Use media_type image or video with local_media_path")
                if not (text or image or video):
                    raise ValueError("A post needs text, an image or a video")
                value = get("post_sentiment") or get("label")
                label = LABEL_IDS.get(value.casefold())
                if (require_labels or value) and label is None:
                    raise ValueError(f"Expected a label from {LABELS}, got {value!r}")
                rows.append(Post(key, text, image, video, label))
            except ValueError as exc:
                raise ValueError(f"{csv_path}, line {line}: {exc}") from exc
    if not rows:
        raise ValueError(f"{csv_path} contains no posts")
    return rows


def check_splits(train, valid):
    def signature(post):
        return post.text.casefold(), post.image, post.video

    if {signature(x) for x in train}.intersection(signature(x) for x in valid):
        raise ValueError("Identical post content found in training and validation")
    train_ids = {x.key for x in train if not x.key.startswith("row-")}
    if any(x.key in train_ids for x in valid):
        raise ValueError("Same post ID found in training and validation")
    if len({x.label for x in train}) < 2:
        raise ValueError("At least two different training labels are required")


def read_image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def sample_frames(path: Path, count=N_FRAMES):
    """Two passes keep memory bounded. Short clips contribute fewer real frames."""
    total, _ = ffmpeg.count_frames_and_secs(str(path))
    if not total:
        raise ValueError(f"No video frames in {path}")
    wanted = set(np.linspace(0, total - 1, min(count, total), dtype=int).tolist())
    stream = ffmpeg.read_frames(str(path), pix_fmt="rgb24",
                                output_params=["-threads", "1", "-vsync", "0"])
    frames = []
    try:
        size = next(stream)["size"]
        for index, rgb in enumerate(stream):
            if index in wanted:
                frames.append(Image.frombytes("RGB", size, rgb))
            if len(frames) == len(wanted):
                break
    finally:
        stream.close()
    if not frames:
        raise ValueError(f"No decodable frames in {path}")
    return frames
