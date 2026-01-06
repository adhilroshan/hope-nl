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

### Train (Stage 1: Language Understanding)
```bash
python train_hope.py
# Press Ctrl+C to save and exit anytime
```

### Train (Stage 2: Tool Calling)
```bash
python train_tools.py
# Requires Stage 1 checkpoint
```

### Chat
```bash
python chat.py           # Normal mode
python chat.py --tools   # Tool calling mode
```

## 🛠️ Tool Calling

After Stage 2 training, HOPE can call tools:

```bash
python chat.py --tools
> What's the weather in Paris?
# Model: <tool_call>{"name": "weather", "arguments": {"city": "Paris"}}</tool_call>
# [Tool Call Detected]
#   Function: weather
#   Result: Sunny, 20°C
```

**Available Tools:** `weather`, `iot_control`, `calculator`, `search`

## 📁 Project Structure

```
hope/
├── train_hope.py     # Stage 1: Wikipedia training
├── train_tools.py    # Stage 2: Tool calling fine-tune
├── chat.py           # Interactive chat (supports --tools)
├── tools.py          # Tool registry + execution
├── app.py            # Optional Gradio web UI
├── README.md
├── docs/
│   └── 17710_Nested_Learning_The_Illu.pdf
└── legacy/           # Original implementation
```

## ⚙️ Configuration

Edit `CONFIG` in `train_hope.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `d_model` | 384 | Model dimension |
| `n_layers` | 32 | CMS layer count |
| `batch_size` | 4 | Batch size (reduce if OOM) |
| `max_steps` | 10000 | Training iterations |

## 📖 References

- [Nested Learning Paper](docs/17710_Nested_Learning_The_Illu.pdf)
- [Salesforce xLAM Dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- [IBM Granite Embeddings](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2)

## 📜 License

MIT
