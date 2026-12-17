# easy_transformer

A Transformer German-to-English training and inference program designed to
make the Transformer computation process easy to read and understand.

Features:

- Multi30k German-to-English training and inference
- Single-process training: supports CPU and a single GPU (`cuda:0` / `cuda:1`)
- Multi-GPU DDP training: `--distributed`
- Multi-sentence multi-GPU parallel inference: `--device cuda:all`
- Vocabulary and checkpoints use standard PyTorch serialization format

## Code Structure

```
easy_transformer/
├── train.py               # Training entry point
├── translate.py           # Translation/validation entry point
├── config.py              # Model and training hyperparameters
├── inference.py           # Load model, single-sentence translation, validation comparison
├── transformer/
│   ├── masks.py           # padding mask, causal mask
│   ├── attention.py       # Scaled dot-product attention, multi-head attention
│   ├── modules.py         # LayerNorm, residual connection, FFN, Embedding, positional encoding
│   ├── layers.py          # EncoderLayer / DecoderLayer / Encoder / Decoder
│   ├── model.py           # EncoderDecoder / Generator / make_model
│   ├── decoding.py        # Greedy decoding greedy_decode
│   ├── batch.py           # Training batches and masks
│   ├── loss.py            # LabelSmoothing, SimpleLossCompute
│   └── schedule.py        # Noam learning rate schedule
├── data/
│   ├── vocab.py           # Vocabulary implementation
│   └── dataset.py         # Multi30k, spaCy tokenization, collate, DataLoader
├── training/
│   └── loop.py            # Training/validation loops, single-process and DDP training
└── data/Multi30k/         # Multi30k data files provided with the project
```

Reading suggestion: start with `transformer/model.py` to understand the overall
architecture, then read each layer's computation in the order
`masks.py -> attention.py -> modules.py -> layers.py`.

## Environment Setup

### Create a venv

```bash
cd easy_transformer

python3 -m venv .venv --system-site-packages --without-pip
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py --quiet

# Tokenization dependencies for this project
.venv/bin/pip install "spacy>=3.7,<3.9"

# Download spaCy German/English tokenization models
.venv/bin/python -m spacy download de_core_news_sm
.venv/bin/python -m spacy download en_core_web_sm
```

Notes:

- `--system-site-packages` lets the venv use the system-installed PyTorch
  directly, avoiding reinstalling the GPU version of PyTorch inside the venv.
- If the system supports `ensurepip`, you can also simply run
  `python3 -m venv .venv --system-site-packages`, then use
  `.venv/bin/pip install ...` as usual.
- If PyTorch is not installed on the system, install it in the venv according
  to your device needs:
  - GPU version: install the PyTorch wheel matching your CUDA version;
  - CPU version: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Verify that PyTorch and the GPU are available:

```bash
.venv/bin/python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
PY
```

### About PyTorch: GPU Version vs CPU Version

The project code itself does not restrict the device; it depends on the torch
installed in the environment:

- **GPU version of torch**: can run on CPU, a single GPU, or multiple GPUs.
- **CPU version of torch**: can only run in CPU mode (`--device cpu`);
  `torch.cuda.is_available()` returns `False`.
- CPU training works but is very slow; it is only recommended for verifying
  the workflow.

## Training

By default it uses `cuda:0` (if CUDA is available), otherwise falls back to
`cpu`. Default configuration: 8 epochs, batch size 32, 6 layers, 512 dimensions.

Training outputs: each epoch saves `<prefix><epoch>.pt`, and finally saves
`<prefix>final.pt`. The first run generates `vocab.pt` in the current
directory; the data is already under `data/Multi30k/`, so no download is needed.

### 1. Single-GPU Training

```bash
# Use cuda:0
.venv/bin/python train.py

# Specify cuda:1
.venv/bin/python train.py --device cuda:1
```

### 2. Multi-GPU Training (DDP)

```bash
# Use all visible GPUs for DDP; takes precedence over --device
.venv/bin/python train.py --distributed
```

### 3. CPU Training

```bash
# Only recommended for workflow verification; much slower than GPU
.venv/bin/python train.py --device cpu --epochs 1
```

### 4. Common Training Arguments

```bash
.venv/bin/python train.py \
  --epochs 2 \
  --batch-size 32 \
  --device cuda:0 \
  --prefix exp1_
```

- `--epochs`: number of training epochs, default 8
- `--batch-size`: batch size, default 32
- `--device`: `cpu` / `cuda` / `cuda:0` / `cuda:1` ...
- `--distributed`: use all available GPUs for DDP
- `--prefix`: checkpoint filename prefix, default `multi30k_model_`

## Inference Translation

Prerequisite: the trained `multi30k_model_final.pt` and `vocab.pt` exist in
the current directory.

### 1. Translate Specified German Sentences

```bash
.venv/bin/python translate.py "Zwei junge Männer spielen Fußball im Park."

# Translate multiple sentences at once
.venv/bin/python translate.py "Ein Mädchen liest ein Buch." "Ein Mann geht."
```

### 2. Validation Set Comparison

```bash
# Compare the first 3 sentences by default
.venv/bin/python translate.py

# Compare the first 10 sentences
.venv/bin/python translate.py -n 10
```

### 3. Specify Device

```bash
.venv/bin/python translate.py --device cpu  "Ein Mädchen liest ein Buch."
.venv/bin/python translate.py --device cuda:0 "Ein Mädchen liest ein Buch."
.venv/bin/python translate.py --device cuda:1 "Ein Mädchen liest ein Buch."
```

### 4. Multi-GPU Parallel Translation of Multiple Sentences

```bash
.venv/bin/python translate.py --device cuda:all "Sentence 1" "Sentence 2" "Sentence 3"
```

`cuda:all` starts one child process per visible GPU and splits the sentences
evenly across GPUs for parallel translation; it is only suitable for
translating multiple sentences at once, as single-sentence autoregressive
decoding cannot be accelerated across multiple GPUs.
If fewer than 2 GPUs are available, it automatically falls back to `cuda:0`.

## GPU / CPU Quick Reference

| Mode | Training command | Inference command |
|---|---|---|
| CPU | `python train.py --device cpu` | `python translate.py --device cpu "..."` |
| Single GPU | `python train.py --device cuda:0` | `python translate.py --device cuda:0 "..."` |
| Multi-GPU training | `python train.py --distributed` | - |
| Multi-GPU parallel translation | - | `python translate.py --device cuda:all "..." "..."` |
