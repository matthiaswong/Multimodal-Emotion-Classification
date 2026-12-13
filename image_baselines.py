"""Image-only comparison. Use the same frozen ResNet50 features for three classifiers."""
import argparse
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from emotion_data import LABELS, check_splits, read_image, read_posts
from run import positive, scores


@torch.no_grad()
def extract_images(model, transform, posts, device, batch):
    features = []
    for i in range(0, len(posts), batch):
        images = torch.stack([transform(read_image(p.image)) for p in posts[i:i + batch]])
        features.append(model(images.to(device)).cpu())
    return torch.cat(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/images"))
    parser.add_argument("--epochs", type=positive, default=20)
    parser.add_argument("--batch-size", type=positive, default=16)
    parser.add_argument("--device", default="auto", choices=["cpu", "cuda", "mps", "auto"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    train = [p for p in read_posts(args.data / "train_set.csv") if p.image]
    valid = [p for p in read_posts(args.data / "validation_set.csv") if p.image]
    if not valid:
        parser.error("Validation must include at least one still image")
    check_splits(train, valid)
    if {p.image for p in train} & {p.image for p in valid}:
        parser.error("The same image path occurs in both splits")
    weights = ResNet50_Weights.IMAGENET1K_V2
    cnn = resnet50(weights=weights, progress=False)
    cnn.fc = nn.Identity()
    cnn.eval().requires_grad_(False).to(device)
    transform = weights.transforms()
    x = extract_images(cnn, transform, train, device, args.batch_size)
    xv = extract_images(cnn, transform, valid, device, args.batch_size)
    y = torch.tensor([p.label for p in train])
    actual = [p.label for p in valid]
    # The CNN stays frozen. Only the linear classification layer is optimised.
    head = nn.Linear(x.shape[1], len(LABELS))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    for _ in range(args.epochs):
        for idx in torch.randperm(len(x)).split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(head(x[idx]), y[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        predictions = {"resnet50_linear": head(xv).argmax(1).numpy()}
    models = {
        "resnet50_random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=args.seed, n_jobs=2
        ),
        "resnet50_svm": make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    }
    for name, model in models.items():
        predictions[name] = model.fit(x.numpy(), y.numpy()).predict(xv.numpy())
    report = {name: scores(actual, pred) for name, pred in predictions.items()}
    for name, result in report.items():
        print(f"{name}: validation macro-F1 {result['macro_f1']:.4f}")
    report.update(train_images=len(train), validation_images=len(valid),
                  note="Still images only. Generated demo images are not a benchmark.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "image_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Compared {len(train)} training and {len(valid)} validation images. Results: {args.out}")


if __name__ == "__main__":
    main()
