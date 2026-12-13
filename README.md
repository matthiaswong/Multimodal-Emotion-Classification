# Multimodal emotion classification

**Matthias Wong** · Python · PyTorch · Natural language processing · Computer vision

A short post can express one emotion in its title and a different one in an attached clip. This project combines the text, still image and video before predicting one of five classes — **Anger**, **Joy**, **Neutral/Other**, **Sadness** or **Surprise**. Any one of the three inputs is enough to run the model.

This repository reconstructs the modelling approach from an academic project on Reddit posts. It contains the training and inference code, six tests and a runnable demonstration with invented examples. The original Reddit posts, media, specialist checkpoints and trained fusion weights are not included. The demonstration uses public pretrained encoders and a newly trained classification head. Its scores are for checking the pipeline only.

## Run the demo

**Notebook option.** Open [Multimodal_Emotion_AI.ipynb](Multimodal_Emotion_AI.ipynb) in Jupyter or upload it to [Google Colab](https://colab.research.google.com/). Run all cells in order. The notebook includes copies of the Python modules and creates a separate CPU environment. It works independently of the rest of the repository.

**Local option.** Use a fresh Python 3.11 or 3.12 environment. The first run downloads pretrained model weights from Hugging Face and, for the optional image comparison, PyTorch. Allow several GB of disk space. A GPU is optional.

On macOS or Linux, from the project directory, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell, run

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For a CPU-only installation on Linux or Windows, install the smaller PyTorch wheels first. Skip this step on macOS.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
```

On all platforms, finish with

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py demo
```

The demo generates 20 training and 10 validation examples, runs three training epochs, reloads the best checkpoint and predicts four new posts. Look for `runs/demo/predictions.csv`. The test suite needs no model downloads once the packages are installed. The demo uses real DistilBERT and CLIP weights with synthetic text, simple shapes and MP4 clips. The fixture colours deliberately correlate with the labels. Do not treat demo metrics as research results.

## How the model works

```mermaid
flowchart TD
    T["Title and body"] --> B["DistilBERT · 768"]
    I["Still image"] --> C["CLIP ViT-B/32 · 512"]
    V["Video"] --> F["Up to 8 frames"]
    F --> E["Shared CLIP encoder"]
    E --> A["Masked attention · 512"]
    B --> M["Feature fusion · 1,792"]
    C --> M
    A --> M
    M --> H["MLP · 512 → 256 → 128"]
    H --> Y["Five emotion scores"]
```

- **Text.** DistilBERT encodes the title and body together, up to 128 tokens. The model uses the first token’s hidden state.
- **Images.** CLIP projects vision transformer outputs into 512 dimensions. A missing image contributes zeros.
- **Video.** FFmpeg samples up to eight evenly spaced frames. The same CLIP encoder processes each frame. A trainable attention layer weights frames by content and ignores padding. It does not encode motion, frame order or audio.
- **Fusion.** Each modality is normalised independently. The concatenated vector feeds a multilayer perceptron with layer normalisation, GELU activations and dropout. The attention module and classifier learn while both large encoders stay frozen.
- **Optimisation.** AdamW uses a default learning rate of 0.001 and a batch size of 64. Cross-entropy weights classes by the inverse square root of training frequency. The selected epoch maximises validation macro-F1 across all five labels.

## Train on your own posts

Put the two files `train_set.csv` and `validation_set.csv` in a private `data/` directory. Only use text and media you have permission to process. The original project used 5,000 training posts and 625 validation posts. The loader accepts other sample sizes.

The following rows illustrate the input format. Replace the paths with files you actually have.

```csv
post_id,title,text,media_type,local_media_path,post_sentiment
p01,An update,Version two is online,text,,Neutral/Other
p02,Unexpected,How did that happen?,image,media/photo.jpg,Surprise
p03,Great news,We made it!,video,media/replay.mp4,Joy
```

- Use UTF-8. Each row needs a label for training and at least one of text, image or video. Labels are case-insensitive.
- `post_id` is optional but recommended. Keep IDs, duplicates and reposts out of other splits. The loader checks exact repeated content and explicit IDs across training and validation.
- Media paths resolve relative to the CSV first, then the working directory. Leave an absent path blank. A missing file with a specified path raises an error.
- For both a still and a video on one row, use separate `image_path` and `video_path` columns in place of `local_media_path`.
- For labelled evaluation, reserve a separate `test_set.csv` until model selection is complete. For unlabelled prediction, omit `post_sentiment`.

```bash
python run.py train --data data --out runs/reddit --epochs 20 --batch-size 64
python run.py predict --checkpoint runs/reddit/best.pt --csv data/test_set.csv --output runs/reddit/test_predictions.csv
```

For a quick custom prediction after the demo, edit your own copy of `runs/demo/posts/unlabelled.csv` and use the following command. The demo head is a pipeline check and will not produce reliable emotion judgements.

```bash
python run.py predict --checkpoint runs/demo/best.pt --csv runs/demo/posts/unlabelled.csv --output runs/demo/recheck.csv
```

## Compare image classifiers

```bash
python image_baselines.py --data runs/demo/posts --out runs/demo/images
```

For your own data, replace the paths with `--data data --out runs/images`. The script extracts 2,048 features from a frozen ImageNet-pretrained ResNet50 CNN. It compares a trainable linear head, a Random Forest with 200 trees and a standardised RBF support vector machine. It uses only still-image rows. For a fair comparison with fusion, evaluate both methods on the same held-out posts.

## Outputs and interpretation

| File inside the run folder | Contents |
| --- | --- |
| `best.pt` | Attention and fusion weights, encoder revisions, labels and selected epoch |
| `metrics.json` | Training history, validation accuracy, macro-F1, weighted F1, per-class results and confusion matrix |
| `validation_predictions.csv` | Validation IDs, ground truth, predicted labels and five softmax scores |
| `cache/` | Frozen features stored in chunks for later training runs |
| `images/image_metrics.json` | Results of the optional image-only demo |

Rows of the confusion matrix are true classes. Columns are predicted classes. Softmax scores are uncalibrated. A labelled prediction CSV also produces a separate metrics JSON file. Emotion labels describe the perceived content of posts, not the psychological state of the author.

## Practical notes

- The CLI selects CUDA when available and otherwise uses CPU. Use `--device cpu` to force CPU. If memory is limited, try `--encode-batch 4 --batch-size 16` during training.
- Feature extraction usually takes the most time. Rerunning training with the same output directory reuses completed feature chunks. Use a new directory after changing preprocessing. Training starts from a fresh head and replaces the previous checkpoint in that directory.
- Keep `data/`, `runs/`, private notebooks, trained weights and extracted features outside public commits. Only load trusted checkpoints. The notebook writes into `emotion_ai_work/`.
- CPU testing used Python 3.12, PyTorch 2.8.0 and Transformers 4.57.6. Exact scores can vary with hardware and library versions.

### Pretrained models

[DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased) · [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) · [Torchvision ResNet50](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
