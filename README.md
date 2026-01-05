# HOPE: Nested Learning Implementation 🧠

A PyTorch implementation of the **HOPE architecture** based on the [Nested Learning paper](https://arxiv.org/abs/XXXX) (NeurIPS 2025).

## 🏗️ Architecture

```
Input → IBM Granite (Frozen) → SelfModifyingLayer → 32x CMS Blocks → Output
         └─ Slow Memory ─┘     └─ Fast Memory ─┘    └─ Continuum ─┘
```

**Key Components:**
- **Slow Memory**: Frozen IBM Granite embeddings (pre-trained semantic knowledge)
- **Fast Memory**: Self-modifying layer with learnable decay (real-time adaptation)
- **Continuum Memory System**: 32 MLP blocks for multi-level abstraction

## 🚀 Quick Start

### Install Dependencies
```bash
pip install torch sentence-transformers colorama datasets psutil transformers
```

### Train
```bash
python train_hope.py
# Press Ctrl+C to save and exit anytime
```

### Chat
```bash
python chat.py
```

## 📁 Project Structure

```
hope/
├── train_hope.py     # Training script with live dashboard
├── chat.py           # Interactive chat interface
├── app.py            # Optional Gradio web UI
├── README.md         # This file
├── docs/
│   └── 17710_Nested_Learning_The_Illu.pdf  # Original paper
└── legacy/
    ├── hope_gen.py          # Original simple implementation
    ├── train_gen.py         # Original training script
    └── run_tool.py          # Original tool-calling demo
```

## ⚙️ Configuration

Edit `CONFIG` in `train_hope.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `d_model` | 384 | Model dimension |
| `n_layers` | 32 | CMS layer count |
| `batch_size` | 4 | Batch size (reduce if OOM) |
| `max_steps` | 10000 | Training iterations |
| `max_samples` | 50000 | Wikipedia articles |

## 📖 References

- [Nested Learning: The Illusion of Deep Learning Architectures](docs/17710_Nested_Learning_The_Illu.pdf)
- [IBM Granite Embeddings](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2)

## 📜 License

MIT
