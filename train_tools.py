"""
Stage 2: Tool Fine-tuning for HOPE
Loads checkpoint from Wikipedia training and fine-tunes on function-calling dataset
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
import json
import time
import os
import psutil
from datetime import timedelta

# Rich for beautiful terminal UI
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Import model architecture from main training script
from train_hope import HOPE, CONFIG, DEVICE

console = Console()

# ==========================================
# TOOL TRAINING CONFIG
# ==========================================
TOOL_CONFIG = {
    "dataset": "Salesforce/xlam-function-calling-60k",
    "checkpoint_in": "hope_granite_hybrid.pth",     # From Stage 1
    "checkpoint_out": "hope_tool_calling.pth",      # Stage 2 output
    
    "batch_size": 4,
    "accumulate_grad": 4,
    "learning_rate": 5e-5,      # Lower LR for fine-tuning
    "max_steps": 5000,
    "warmup_steps": 200,
    "max_seq_len": 512,
}

# ==========================================
# TOOL DATASET
# ==========================================

class ToolCallingDataset(Dataset):
    """Converts xLAM format to training sequences"""
    
    def __init__(self, tokenizer, max_samples=60000):
        console.print(f"[yellow]Loading dataset: {TOOL_CONFIG['dataset']}...[/yellow]")
        self.dataset = load_dataset(TOOL_CONFIG["dataset"], split="train")
        self.tokenizer = tokenizer
        self.max_samples = min(max_samples, len(self.dataset))
        self.max_len = TOOL_CONFIG["max_seq_len"]
        
        console.print(f"[green]Loaded {self.max_samples} tool-calling examples[/green]")
    
    def __len__(self):
        return self.max_samples
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # Parse xLAM format
        query = item.get("query", "")
        tools = item.get("tools", "[]")
        answers = item.get("answers", "[]")
        
        # Convert to strings if needed
        if isinstance(tools, list):
            tools = json.dumps(tools)
        if isinstance(answers, list):
            answers = json.dumps(answers)
        
        # Format as training sequence
        text = f"Query: {query}\nTools: {tools}\nResponse: <tool_call>{answers}</tool_call>"
        
        # Tokenize
        tokens = self.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_len
        )
        
        # Pad to max_len
        if len(tokens) < self.max_len:
            tokens = tokens + [self.tokenizer.pad_token_id or 0] * (self.max_len - len(tokens))
        
        return torch.tensor(tokens, dtype=torch.long), query, answers

# ==========================================
# RICH DASHBOARD
# ==========================================

def get_memory_stats():
    """Get RAM and GPU memory usage"""
    ram = psutil.Process().memory_info().rss / 1024 / 1024 / 1024  # GB
    
    if DEVICE == "cuda":
        vram_used = torch.cuda.memory_allocated() / 1024 / 1024 / 1024
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024 / 1024
        gpu_name = torch.cuda.get_device_name(0)
        return ram, vram_used, vram_total, gpu_name
    return ram, 0, 0, "CPU"

def format_sparkline(values, width=20):
    """Create a Unicode sparkline from a list of values"""
    if not values:
        return "─" * width
    
    blocks = "▁▂▃▄▅▆▇█"
    min_val, max_val = min(values), max(values)
    range_val = max_val - min_val if max_val != min_val else 1
    
    recent = values[-width:]
    sparkline = ""
    for v in recent:
        idx = int((v - min_val) / range_val * (len(blocks) - 1))
        sparkline += blocks[idx]
    
    return sparkline

def make_tool_dashboard(step, max_steps, loss, best_loss, loss_history, speed, lr, query, answer, elapsed):
    """Create a Rich dashboard for tool fine-tuning"""
    ram, vram_used, vram_total, gpu_name = get_memory_stats()
    
    # Stats table
    stats = Table(show_header=False, box=None, padding=(0, 1))
    stats.add_column(style="magenta")
    stats.add_column(style="white")
    stats.add_row("Device", f"{gpu_name}" if DEVICE == "cuda" else DEVICE.upper())
    stats.add_row("Memory", f"RAM: {ram:.1f}GB" + (f" | VRAM: {vram_used:.1f}/{vram_total:.1f}GB" if DEVICE == "cuda" else ""))
    stats.add_row("Dataset", TOOL_CONFIG["dataset"].split("/")[-1])
    stats.add_row("LR", f"{lr:.2e}")
    
    # Loss section
    trend = "↓" if len(loss_history) > 1 and loss_history[-1] < loss_history[-2] else "↑" if len(loss_history) > 1 else "─"
    trend_color = "green" if trend == "↓" else "red" if trend == "↑" else "white"
    sparkline = format_sparkline(loss_history)
    
    loss_text = Text()
    loss_text.append(f"Loss: {loss:.4f}", style="bold red")
    loss_text.append(f" │ Best: {best_loss:.4f}", style="green")
    loss_text.append(f" │ Trend: ", style="white")
    loss_text.append(trend, style=trend_color)
    loss_text.append(f"\n{sparkline}", style="yellow")
    
    # Current example
    query_short = query[:50] + "..." if len(query) > 50 else query
    answer_short = answer[:50] + "..." if len(answer) > 50 else answer
    
    example_text = Text()
    example_text.append("Query: ", style="cyan")
    example_text.append(f"{query_short}\n", style="white")
    example_text.append("Answer: ", style="green")
    example_text.append(answer_short, style="dim")
    
    # Progress
    pct = step / max_steps * 100
    eta = timedelta(seconds=int((max_steps - step) * (elapsed / max(step, 1))))
    elapsed_fmt = str(timedelta(seconds=int(elapsed)))
    
    progress_text = Text()
    bar_width = 30
    filled = int(bar_width * step / max_steps)
    progress_text.append("█" * filled, style="magenta")
    progress_text.append("░" * (bar_width - filled), style="dim")
    progress_text.append(f" {pct:.1f}% │ {step}/{max_steps}\n", style="white")
    progress_text.append(f"Speed: {speed:.0f} tok/s │ Elapsed: {elapsed_fmt} │ ETA: {eta}", style="dim")
    
    # Combine into panels
    layout = Table.grid(padding=0)
    layout.add_column()
    layout.add_row(Panel(stats, title="[bold magenta]🔧 HOPE Tool Fine-Tuning[/bold magenta]", subtitle="Stage 2", border_style="magenta"))
    layout.add_row(Panel(loss_text, title="[bold yellow]📊 Loss[/bold yellow]", border_style="yellow"))
    layout.add_row(Panel(example_text, title="[bold cyan]📝 Current Example[/bold cyan]", border_style="cyan"))
    layout.add_row(Panel(progress_text, title="[bold green]⏱️ Progress[/bold green]", border_style="green"))
    
    return layout

# ==========================================
# TRAINING LOOP
# ==========================================

def train():
    console.print("\n[bold magenta]═══ HOPE Tool Fine-Tuning (Stage 2) ═══[/bold magenta]")
    console.print(f"Device: [cyan]{DEVICE}[/cyan]")
    
    # Load model
    model = HOPE(CONFIG['granite_model'], CONFIG['d_model'], CONFIG['n_layers']).to(DEVICE)
    
    # Load Stage 1 checkpoint
    if os.path.exists(TOOL_CONFIG["checkpoint_in"]):
        console.print(f"[green]Loading Stage 1 checkpoint: {TOOL_CONFIG['checkpoint_in']}[/green]")
        checkpoint = torch.load(TOOL_CONFIG["checkpoint_in"], map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
        else:
            model.load_state_dict(checkpoint)
    else:
        console.print("[red]Warning: No Stage 1 checkpoint found! Starting from scratch.[/red]")
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TOOL_CONFIG["learning_rate"],
        weight_decay=0.01
    )
    
    # LR scheduler with warmup
    def get_lr(step):
        warmup = TOOL_CONFIG["warmup_steps"]
        if step < warmup:
            return step / warmup
        return max(0.1, 1.0 - (step - warmup) / (TOOL_CONFIG["max_steps"] - warmup))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr)
    
    # Dataset
    dataset = ToolCallingDataset(model.granite.tokenizer)
    loader = DataLoader(dataset, batch_size=TOOL_CONFIG["batch_size"], shuffle=True)
    
    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if DEVICE == "cuda" else None
    
    model.train()
    step = 0
    running_loss = 0
    loss_history = []
    best_loss = float('inf')
    start_time = time.time()
    
    current_query = "Loading..."
    current_answer = "Loading..."
    
    console.print("[dim]Press Ctrl+C to save and exit[/dim]\n")
    
    try:
        with Live(make_tool_dashboard(0, TOOL_CONFIG['max_steps'], 0, best_loss, loss_history, 0, TOOL_CONFIG['learning_rate'], current_query, current_answer, 0),
                  console=console, refresh_per_second=4) as live:
            
            while step < TOOL_CONFIG["max_steps"]:
                for batch_data in loader:
                    if step >= TOOL_CONFIG["max_steps"]:
                        break
                    
                    batch, queries, answers = batch_data
                    current_query = queries[0] if queries else "..."
                    current_answer = answers[0] if answers else "..."
                    
                    t0 = time.time()
                    optimizer.zero_grad()
                    
                    for _ in range(TOOL_CONFIG["accumulate_grad"]):
                        inputs = batch[:, :-1].to(DEVICE)
                        targets = batch[:, 1:].to(DEVICE)
                        
                        tokens_dict = {
                            'input_ids': inputs,
                            'attention_mask': torch.ones_like(inputs).to(DEVICE)
                        }
                        
                        if DEVICE == "cuda":
                            with torch.autocast(device_type="cuda"):
                                logits = model(tokens_dict)
                                loss = F.cross_entropy(
                                    logits.reshape(-1, model.head.out_features),
                                    targets.reshape(-1),
                                    ignore_index=0
                                )
                            scaler.scale(loss).backward()
                        else:
                            logits = model(tokens_dict)
                            loss = F.cross_entropy(
                                logits.reshape(-1, model.head.out_features),
                                targets.reshape(-1),
                                ignore_index=0
                            )
                            loss.backward()
                        
                        running_loss += loss.item()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    if scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    
                    scheduler.step()
                    step += 1
                    
                    # Calculate metrics
                    dt = max(time.time() - t0, 0.001)
                    tokens_per_sec = (TOOL_CONFIG['batch_size'] * TOOL_CONFIG['max_seq_len'] * TOOL_CONFIG['accumulate_grad']) / dt
                    avg_loss = running_loss / TOOL_CONFIG["accumulate_grad"]
                    running_loss = 0
                    
                    loss_history.append(avg_loss)
                    if len(loss_history) > 100:
                        loss_history.pop(0)
                    
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                    
                    elapsed = time.time() - start_time
                    current_lr = scheduler.get_last_lr()[0] * TOOL_CONFIG['learning_rate']
                    
                    live.update(make_tool_dashboard(
                        step, TOOL_CONFIG['max_steps'],
                        avg_loss, best_loss, loss_history,
                        tokens_per_sec, current_lr,
                        current_query, current_answer, elapsed
                    ))
    
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. Saving checkpoint...[/yellow]")
    
    # Save checkpoint
    console.print(f"\n[green]Saving to {TOOL_CONFIG['checkpoint_out']}...[/green]")
    torch.save({
        'model_state': model.state_dict(),
        'step': step,
        'optimizer_state': optimizer.state_dict(),
    }, TOOL_CONFIG["checkpoint_out"])
    
    console.print(f"[bold green]Done! Model saved to {TOOL_CONFIG['checkpoint_out']}[/bold green]")


if __name__ == "__main__":
    train()

