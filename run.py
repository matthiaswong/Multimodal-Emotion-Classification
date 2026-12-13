"""Train, evaluate or run inference. Use python run.py --help to see commands."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from emotion_data import LABELS, N_FRAMES, check_splits, read_posts
from fusion import Encoders, FusionClassifier, TEXT_REV, VISION_REV

ENCODER_ID = f"v1:{TEXT_REV}:{VISION_REV}:128:{N_FRAMES}"


def cached_features(encoder, posts, folder, batch_size):
    """Reuse completed 128-post chunks on restart. Never load pickled model objects."""
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for offset in range(0, len(posts), 128):
        chunk = posts[offset:offset + 128]
        digest = hashlib.sha256(ENCODER_ID.encode())
        for post in chunk:
            digest.update(repr(post).encode())
            for path in (post.image, post.video):
                if path:
                    info = path.stat()
                    digest.update(f"{info.st_size}:{info.st_mtime_ns}".encode())
        file = folder / (digest.hexdigest() + ".pt")
        if file.is_file():
            tensors = torch.load(file, map_location="cpu", weights_only=True)
        else:
            print(f"Extracting posts {offset + 1}–{offset + len(chunk)} of {len(posts)}")
            tensors = encoder.extract(chunk, batch_size)
            tmp = file.with_suffix(".tmp")
            torch.save(tensors, tmp)
            tmp.replace(file)
        parts.append(tensors)
    return tuple(torch.cat(t, dim=0) for t in zip(*parts))


def scores(truth, predicted):
    labels = list(range(len(LABELS)))
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predicted, labels=labels, average="weighted", zero_division=0)),
        "label_order": list(LABELS),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "per_class": classification_report(truth, predicted, labels=labels,
                                            target_names=LABELS, zero_division=0, output_dict=True),
    }


@torch.no_grad()
def probabilities(model, inputs, device, batch=128):
    model.eval()
    preds = []
    for data in DataLoader(TensorDataset(*inputs), batch_size=batch):
        preds.append(model(*(x.to(device) for x in data)).softmax(-1).cpu())
    return torch.cat(preds).numpy()


def save_predictions(path, posts, probs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["post_id", "true_label", "predicted_label"] + ["p_" + s for s in LABELS])
        for post, row in zip(posts, probs, strict=True):
            actual = "" if post.label is None else LABELS[post.label]
            writer.writerow([post.key, actual, LABELS[int(row.argmax())], *row.tolist()])


def load_head(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["labels"] != list(LABELS) or checkpoint["encoders"] != ENCODER_ID:
        raise ValueError("This checkpoint uses different labels or feature encoders")
    model = FusionClassifier()
    model.load_state_dict(checkpoint["state"])
    return model.eval().to(device)


def fit(train_x, train_y, valid_x, valid_y, args):
    model = FusionClassifier().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    counts = torch.bincount(train_y, minlength=len(LABELS))
    if (counts == 0).any():
        print("Warning: some classes have no training examples.", counts.tolist())
    criterion = nn.CrossEntropyLoss(weight=counts.clamp(min=1).float().rsqrt().to(args.device))
    loader = DataLoader(TensorDataset(*train_x, train_y), batch_size=args.batch_size, shuffle=True)
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for *features, labels in loader:
            opt.zero_grad(set_to_none=True)
            logits = model(*(x.to(args.device) for x in features))
            loss = criterion(logits, labels.to(args.device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += loss.item() * len(labels)
        pred = probabilities(model, valid_x, args.device).argmax(1)
        result = scores(valid_y, pred)
        metric = result["macro_f1"]
        history.append(dict(epoch=epoch, train_loss=total / len(train_y),
                            val_macro_f1=metric, val_accuracy=result["accuracy"]))
        print(f"Epoch {epoch:2d}  loss {total / len(train_y):.4f}  validation macro-F1 {metric:.4f}")
        if metric > best:
            best, best_epoch = metric, epoch
            checkpoint = {"state": model.state_dict(), "labels": list(LABELS),
                          "epoch": epoch, "encoders": ENCODER_ID}
            torch.save(checkpoint, args.out / "best.pt")
    return best_epoch, history


def train(args):
    train_posts = read_posts(args.data / "train_set.csv")
    valid_posts = read_posts(args.data / "validation_set.csv")
    check_splits(train_posts, valid_posts)
    print(f"Training: {len(train_posts)}  Validation: {len(valid_posts)}  Device: {args.device}")
    args.out.mkdir(parents=True, exist_ok=True)
    encoder = Encoders(args.device)
    train_x = cached_features(encoder, train_posts, args.out / "cache", args.encode_batch)
    valid_x = cached_features(encoder, valid_posts, args.out / "cache", args.encode_batch)
    del encoder
    train_y = torch.tensor([p.label for p in train_posts])
    valid_y = np.array([p.label for p in valid_posts])
    # The same seed gives the same initial head even if features were cached.
    torch.manual_seed(args.seed)
    epoch, history = fit(train_x, train_y, valid_x, valid_y, args)
    model = load_head(args.out / "best.pt", args.device)
    probs = probabilities(model, valid_x, args.device)
    save_predictions(args.out / "validation_predictions.csv", valid_posts, probs)
    result = scores(valid_y, probs.argmax(axis=1))
    result.update(best_epoch=epoch, split="validation", history=history,
                  training_size=len(train_posts), validation_size=len(valid_posts),
                  synthetic_demo=args.command == "demo", seed=args.seed, batch_size=args.batch_size,
                  learning_rate=args.lr)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Selected epoch {epoch} by validation macro-F1. Results: {args.out}")


def predict(args):
    if args.csv.resolve() == args.output.resolve():
        raise ValueError("Prediction output must differ from the input CSV")
    model = load_head(args.checkpoint, args.device)
    posts = read_posts(args.csv, require_labels=False)
    features = Encoders(args.device).extract(posts, args.encode_batch)
    probs = probabilities(model, features, args.device)
    save_predictions(args.output, posts, probs)
    if all(p.label is not None for p in posts):
        result = scores([p.label for p in posts], probs.argmax(axis=1))
        args.output.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {len(posts)} predictions to {args.output}")


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("Must be greater than zero")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    common.add_argument("--encode-batch", type=positive, default=16)
    common.add_argument("--seed", type=int, default=42)
    for name in ("demo", "train"):
        p = sub.add_parser(name, parents=[common])
        if name == "train":
            p.add_argument("--data", type=Path, default=Path("data"))
        p.add_argument("--out", type=Path, default=Path("runs") / name)
        p.add_argument("--epochs", type=positive, default=3 if name == "demo" else 20)
        p.add_argument("--batch-size", type=positive, default=64)
        p.add_argument("--lr", type=float, default=1e-3)
    p = sub.add_parser("predict", parents=[common])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/predictions.csv"))
    args = parser.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.command == "predict":
        predict(args)
        return
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.command == "demo":
        from demo_data import make_demo
        print("DEMO ONLY: invented examples. Scores do not measure real-world performance.")
        args.data = args.out / "posts"
        make_demo(args.data)
    train(args)
    if args.command == "demo":
        args.csv = args.data / "unlabelled.csv"
        args.checkpoint = args.out / "best.pt"
        args.output = args.out / "predictions.csv"
        predict(args)


if __name__ == "__main__":
    main()
