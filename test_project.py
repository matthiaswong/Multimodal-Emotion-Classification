"""Small CPU checks. No pretrained downloads or private dataset required."""
import csv
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from demo_data import make_demo
from emotion_data import LABELS, check_splits, read_posts, sample_frames
from fusion import FusionClassifier
from run import cached_features, fit, load_head, probabilities, save_predictions


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        make_demo(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_demo_csv_and_sampling(self):
        train = read_posts(self.root / "train_set.csv")
        val = read_posts(self.root / "validation_set.csv")
        check_splits(train, val)
        self.assertEqual(len(train), 20)
        self.assertEqual(len(val), 10)
        self.assertEqual(set(p.label for p in train), set(range(5)))
        self.assertEqual(len(sample_frames(train[3].video)), 8)
        self.assertEqual(len(sample_frames(train[3].video, count=20)), 12)
        with self.assertRaisesRegex(ValueError, "Identical post"):
            check_splits(train, train)

    def test_unknown_labels_and_paths(self):
        path = self.root / "broken.csv"
        for row, issue in [("test,Unknown,", "Expected a label"),
                           ("post,Joy,missing.png", "Media not found"),
                           (",Joy,", "needs text")]:
            path.write_text("title,post_sentiment,image_path\n" + row, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, issue):
                read_posts(path)

    def test_mixed_modalities(self):
        data = read_posts(self.root / "unlabelled.csv", require_labels=False)
        self.assertTrue(data[1].image and data[1].video and data[1].text)
        self.assertTrue(all(p.label is None for p in data))
        self.assertEqual(data[2].text, "")
        self.assertIsNone(data[0].video)

    def test_mask_and_temporal_attention(self):
        model = FusionClassifier().eval()
        frames = torch.randn(2, 8, 512)
        mask = torch.zeros(2, 8, dtype=torch.bool)
        mask[0, :3] = True
        first = model.pool_video(frames, mask)
        self.assertTrue(torch.equal(first[1], torch.zeros(512)))
        altered = frames.clone()
        altered[~mask] = 900
        torch.testing.assert_close(first, model.pool_video(altered, mask))
        first.sum().backward()
        self.assertGreater(model.attention[0].weight.grad.abs().sum().item(), 0)
        out = model(torch.zeros(2, 768), torch.zeros(2, 512), frames, mask)
        self.assertEqual(tuple(out.shape), (2, 5))
        self.assertTrue(torch.isfinite(out).all())

    def test_cache_avoids_reencoding(self):
        class FakeEncoder:
            calls = 0

            def extract(self, rows, batch):
                self.calls += 1
                return (torch.ones(len(rows), 768),)

        encoder = FakeEncoder()
        posts = read_posts(self.root / "validation_set.csv")
        for _ in range(2):
            x = cached_features(encoder, posts, self.root / "cache", 8)
            self.assertEqual(tuple(x[0].shape), (10, 768))
        self.assertEqual(encoder.calls, 1)

    def test_training_reload_and_probabilities(self):
        torch.manual_seed(42)
        args = SimpleNamespace(epochs=2, lr=1e-3, batch_size=3, device="cpu", out=self.root)
        def features(n):
            return (torch.randn(n, 768), torch.randn(n, 512),
                    torch.randn(n, 8, 512), torch.ones(n, 8, dtype=torch.bool))

        x, xv = features(10), features(5)
        epoch, history = fit(x, torch.arange(10) % 5, xv, np.arange(5), args)
        self.assertEqual(epoch, int(np.argmax([r["val_macro_f1"] for r in history])) + 1)
        head = load_head(self.root / "best.pt", "cpu")
        probs = probabilities(head, xv, "cpu")
        np.testing.assert_allclose(probs.sum(1), np.ones(5), atol=1e-6)
        np.testing.assert_allclose(probs, probabilities(head, xv, "cpu"))
        path = self.root / "preds.csv"
        posts = read_posts(self.root / "validation_set.csv")[:5]
        save_predictions(path, posts, probs)
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(row["predicted_label"] in LABELS for row in rows))


if __name__ == "__main__":
    unittest.main()
