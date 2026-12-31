<p align="center">
  <img src="image.png" alt="HOPE Architecture" width="400"/>
</p>

<h1 align="center">HOPE 🧠</h1>
<h3 align="center">Hierarchical Optimization through Persistent Embeddings</h3>

<p align="center">
  <em>A PyTorch implementation of the Nested Learning architecture from <a href="docs/17710_Nested_Learning_The_Illu.pdf">NeurIPS 2025</a></em>
</p>

<p align="center">
  <a href="#-key-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-tool-calling">Tool Calling</a> •
  <a href="#-configuration">Config</a>
</p>

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🧊 **Slow Memory** | Frozen IBM Granite embeddings preserve pre-trained semantic knowledge |
| ⚡ **Fast Memory** | Self-modifying linear attention layer with O(N) complexity for real-time adaptation |
| 🌊 **Continuum Memory** | 32-layer MLP stack enables multi-level abstraction learning |
| 🛠️ **Tool Calling** | Stage 2 fine-tuning enables function calling (weather, IoT, calculator, search) |
| 📊 **Rich Dashboard** | Beautiful terminal UI with live metrics, sparklines, and progress tracking |
| 💾 **Checkpoint Resume** | Interrupt anytime with `Ctrl+C` — training resumes seamlessly |

---

## 📍 Current Status

- **State:** Complete research prototype (last updated January 2026)
- **Checkpoints:** Not committed to the repo; run `train_hope.py` (saves `hope_granite_hybrid.pth`) and `train_tools.py` locally.
- **UI:** CLI chat (`chat.py`) and optional Gradio interface (`app.py`) included.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              HOPE Architecture                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   Input Tokens                                                              │
│        │                                                                    │
│        ▼                                                                    │
│   ┌─────────────────────────────────────┐                                   │
│   │  🧊 SLOW MEMORY (Frozen)            │                                   │
│   │  IBM Granite Embeddings             │ ──► Pre-trained semantic vectors  │
│   │  (384-dim, requires_grad=False)     │                                   │
│   └─────────────────────────────────────┘                                   │
│        │                                                                    │
│        ▼                                                                    │
│   ┌─────────────────────────────────────┐                                   │
│   │  ⚡ FAST MEMORY (Trainable)         │                                   │
│   │  Self-Modifying Linear Attention    │ ──► Real-time context adaptation  │
│   │  O(N) complexity via kernel trick   │                                   │
│   └─────────────────────────────────────┘                                   │
│        │                                                                    │
│        ▼                                                                    │
│   ┌─────────────────────────────────────┐                                   │
│   │  🌊 CONTINUUM MEMORY SYSTEM         │                                   │
│   │  32× CMS Blocks (MLP + LayerNorm)   │ ──► Multi-level abstraction       │
│   │  GELU activation, Residual conn.    │                                   │
│   └─────────────────────────────────────┘                                   │
│        │                                                                    │
│        ▼                                                                    │
│   Vocabulary Logits                                                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Memory System Design

| Memory Type | Update Speed | Purpose | Implementation |
|-------------|--------------|---------|----------------|
| **Slow** | Never (frozen) | Stable world knowledge | IBM Granite embeddings |
| **Fast** | Every token | Working memory, context | Linear attention w/ decay |
| **Continuum** | Per batch | Abstraction hierarchy | 32 residual MLP blocks |

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install torch sentence-transformers rich datasets psutil transformers
```

> **GPU Recommended**: Training uses mixed-precision (FP16) on CUDA for optimal performance

### Training Pipeline

```bash
# Stage 1: Language Understanding (Wikipedia pre-training)
python train_hope.py

# Stage 2: Tool Calling Fine-tuning (requires Stage 1 checkpoint)
python train_tools.py
```

**Training Dashboard Preview:**
```
╭──────────────────────────────────────────────────────────────╮
│ HOPE Training  │  Stage 1: Wikipedia                         │
├──────────────────────────────────────────────────────────────┤
│ Device     NVIDIA GeForce RTX 4060        Loss    2.3451     │
│ VRAM       3.2/8.0 GB                     Best    2.1892 ▼   │
│ LR         1.89e-04                       Speed   12,450 tok/s│
├──────────────────────────────────────────────────────────────┤
│ ▁▂▃▃▄▄▅▅▅▆▆▆▆▇▇▇▇▇███████████                                │
├──────────────────────────────────────────────────────────────┤
│ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  45.2%  4,520/10,000      │
│ Elapsed: 1:23:45  ETA: 1:42:31                               │
╰──────────────────────────────────────────────────────────────╯
```

### Interactive Chat

```bash
python chat.py           # Standard language mode
python chat.py --tools   # Enable tool calling
```

---

## 🛠️ Tool Calling

After Stage 2 training, HOPE can invoke external functions:

```bash
$ python chat.py --tools

You: What's the weather in Tokyo?
HOPE: <tool_call>{"name": "weather", "arguments": {"city": "Tokyo"}}</tool_call>

[Tool Executed]
  Function: weather
  Result: Partly cloudy, 18°C

HOPE: The weather in Tokyo is partly cloudy with a temperature of 18°C.
```

### Available Tools

Defined in `tools.py`:

| Tool | Description | Arguments |
|------|-------------|-----------|
| `weather_api` | Get current weather | `city: str` |
| `iot_control` | Smart home control | `device: str, state: str` |
| `calculator` | Basic math operations | `operation: str, a: float, b: float` |
| `search` | Web search | `query: str` |

---

## 📁 Project Structure

```
hope/
├── train_hope.py      # 📚 Stage 1: Wikipedia pre-training with Rich UI
├── train_tools.py     # 🔧 Stage 2: Tool calling fine-tuning
├── chat.py            # 💬 Interactive chat interface (--tools flag)
├── tools.py           # 🛠️ Tool registry and execution engine
├── app.py             # 🌐 Optional Gradio web interface
├── docs/
│   └── 17710_Nested_Learning_The_Illu.pdf  # 📄 Original paper
└── legacy/            # 🗄️ Previous implementation versions
```

---

## ⚙️ Configuration

Edit the `CONFIG` dictionary in `train_hope.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `d_model` | `384` | Model dimension (matches Granite embeddings) |
| `n_layers` | `32` | Number of Continuum Memory blocks |
| `batch_size` | `4` | Samples per batch (reduce if OOM) |
| `accumulate_grad` | `8` | Gradient accumulation steps |
| `learning_rate` | `2e-4` | Peak learning rate |
| `warmup_steps` | `500` | Linear warmup steps |
| `max_steps` | `10000` | Total training iterations |
| `max_samples` | `50000` | Wikipedia articles to stream |

### Memory Optimization Tips

```python
# For GPUs with <8GB VRAM:
"batch_size": 2,
"accumulate_grad": 16,  # Maintains effective batch size

# For faster iteration (less stable):
"batch_size": 8,
"accumulate_grad": 4,
```

---

## 📖 References

- 📄 **Paper**: [Nested Learning: The Illumination of Layered Intelligence](docs/17710_Nested_Learning_The_Illu.pdf) (NeurIPS 2025)
- 🗂️ **Dataset**: [Salesforce xLAM Function Calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- 🪨 **Backbone**: [IBM Granite Embedding Small](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2)

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <sub>Built with 🔥 PyTorch and ❤️ for open research</sub>
</p>
