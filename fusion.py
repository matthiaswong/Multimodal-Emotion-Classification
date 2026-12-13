"""Frozen pretrained encoders plus trainable temporal attention and fusion."""
import os

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    CLIPImageProcessor, CLIPVisionModelWithProjection,
    DistilBertModel, DistilBertTokenizerFast,
)

from emotion_data import LABELS, N_FRAMES, read_image, sample_frames

TEXT_ID = "distilbert/distilbert-base-uncased"
VISION_ID = "openai/clip-vit-base-patch32"
TEXT_REV = "12040accade4e8a0f71eabdb258fecc2e7e948be"
VISION_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
TEXT_DIM, VISION_DIM = 768, 512
FUSION_DIM = TEXT_DIM + 2 * VISION_DIM


class Encoders:
    """Load each encoder on demand. No download is needed for an absent modality."""
    def __init__(self, device):
        self.device = device
        self.text = self.vision = None

    @torch.no_grad()
    def encode_text(self, texts):
        if self.text is None:
            self.tokenizer = DistilBertTokenizerFast.from_pretrained(TEXT_ID, revision=TEXT_REV)
            self.text = DistilBertModel.from_pretrained(TEXT_ID, revision=TEXT_REV)
            self.text.eval().requires_grad_(False).to(self.device)
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=128,
                                return_tensors="pt").to(self.device)
        return self.text(**tokens).last_hidden_state[:, 0].cpu()

    @torch.no_grad()
    def encode_images(self, images):
        if self.vision is None:
            self.processor = CLIPImageProcessor.from_pretrained(VISION_ID, revision=VISION_REV)
            self.vision = CLIPVisionModelWithProjection.from_pretrained(
                VISION_ID, revision=VISION_REV, weights_only=True
            )
            self.vision.eval().requires_grad_(False).to(self.device)
        pixels = self.processor(images=images, return_tensors="pt").pixel_values
        # The projected CLIP representation is 512-D. The raw ViT pooler is 768-D.
        return self.vision(pixel_values=pixels.to(self.device)).image_embeds.cpu()

    def extract(self, posts, batch=16):
        n = len(posts)
        texts = torch.zeros(n, TEXT_DIM)
        images = torch.zeros(n, VISION_DIM)
        frames = torch.zeros(n, N_FRAMES, VISION_DIM)
        mask = torch.zeros(n, N_FRAMES, dtype=torch.bool)
        for start in range(0, n, batch):
            ids = range(start, min(start + batch, n))
            t = [i for i in ids if posts[i].text]
            v = [i for i in ids if posts[i].image]
            if t:
                texts[t] = self.encode_text([posts[i].text for i in t])
            if v:
                images[v] = self.encode_images([read_image(posts[i].image) for i in v])
            for i in ids:
                if posts[i].video:
                    clip = sample_frames(posts[i].video)
                    for k in range(0, len(clip), batch):
                        part = clip[k:k + batch]
                        frames[i, k:k + len(part)] = self.encode_images(part)
                    mask[i, :len(clip)] = True
            if (start // batch) % 20 == 0 or start + batch >= n:
                print(f"Encoded {min(start + batch, n)}/{n} posts", flush=True)
        return texts, images, frames, mask


class FusionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(VISION_DIM, 128), nn.Tanh(), nn.Linear(128, 1))
        self.classifier = nn.Sequential(
            nn.Linear(FUSION_DIM, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, len(LABELS))
        )

    def pool_video(self, frames, mask):
        # Finite logits avoid NaNs on posts without video. Mask after softmax too.
        scores = self.attention(frames).squeeze(-1).masked_fill(~mask, -1e4)
        weights = scores.softmax(dim=1) * mask
        return (weights.unsqueeze(-1) * frames).sum(dim=1)

    def forward(self, text, image, frames, mask):
        video = self.pool_video(frames, mask)
        features = [F.normalize(x, dim=-1) for x in (text, image, video)]
        return self.classifier(torch.cat(features, dim=1))
