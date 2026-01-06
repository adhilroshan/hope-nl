import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from datasets import load_dataset
import time
import sys
import os
import psutil
from datetime import timedelta
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

# Rich for beautiful terminal UI
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn, SpinnerColumn
from rich.table import Table
from rich.text import Text
from rich.layout import Layout
from rich import box

console = Console()

# ==========================================
# 1. CONFIGURATION
# ==========================================
CONFIG = {
    "granite_model": "ibm-granite/granite-embedding-small-english-r2",
    "d_model": 384,           # Dimension of Granite-small
    "n_layers": 32,           # Fast Memory layers
    "seq_len": 512,           # Adjusted for Granite transformer
    
    # Speed Adjustments
    "batch_size": 4,          
    "accumulate_grad": 8,     
    
    # Optimized Learning Rate
    "learning_rate": 2e-4,    
    "max_steps": 10000,       
    
    # Warmup and scheduler
    "warmup_steps": 500,      
    "weight_decay": 0.01,     

    # --- DATASET SETTINGS ---
    "dataset_name": "wikimedia/wikipedia",
    "dataset_config": "20231101.en",  
    "dataset_columns": "title, text",
    "max_samples": 50000,    

    "save_path": "hope_granite_hybrid.pth"
}

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# ==========================================
# 2. NESTED LEARNING ARCHITECTURE (HOPE)
# ==========================================

class SelfModifyingLayer(nn.Module):
    """
    Linear attention layer with O(N) complexity.
    Uses the kernel trick: softmax(QK^T)V ≈ φ(Q)(φ(K)^T V)
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.proj_q = nn.Linear(dim, dim)
        self.proj_k = nn.Linear(dim, dim)
        self.proj_v = nn.Linear(dim, dim)
        self.proj_out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)  # Stabilize outputs for float16
        self.scale = dim ** -0.5

    def forward(self, x):
        batch_size, seq_len, dim = x.shape
        q, k, v = self.proj_q(x), self.proj_k(x), self.proj_v(x)
        
        # Scale inputs to prevent explosion
        q = q * self.scale
        
        # Feature map: ELU + 1 (ensures positive values for linear attention)
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        
        # Normalize k to unit length per position (prevents accumulation explosion)
        k = k / (k.norm(dim=-1, keepdim=True).clamp(min=1e-6))
        
        # Linear attention: O(N*D^2) instead of O(N^2*D)
        # Compute K^T @ V first: [B, D, D]
        kv = torch.einsum('bnd,bne->bde', k, v)  # [B, D, D]
        
        # Then Q @ (K^T V): [B, N, D]
        out = torch.einsum('bnd,bde->bne', q, kv)  # [B, N, D]
        
        # Normalize by sum of keys (for proper attention distribution)
        k_sum = k.sum(dim=1, keepdim=True)  # [B, 1, D]
        normalizer = torch.einsum('bnd,bmd->bnm', q, k_sum).squeeze(-1)  # [B, N]
        normalizer = normalizer.clamp(min=1e-6)  # Prevent division by zero
        out = out / normalizer.unsqueeze(-1)
        
        # LayerNorm to stabilize for float16
        out = self.norm(out)
        
        return self.proj_out(out)

class ContinuumMemoryBlock(nn.Module):
    def __init__(self, dim, expansion=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Linear(dim * expansion, dim),
            nn.Dropout(0.1)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.net(x))

class HOPE(nn.Module):
    def __init__(self, granite_model_name, d_model, n_layers):
        super().__init__()
        console.print(f"[yellow]Loading Granite Backbone: {granite_model_name}...[/yellow]")
        self.granite = SentenceTransformer(granite_model_name, device=DEVICE)
        
        # Freeze Granite weights (Slow Memory)
        for param in self.granite.parameters():
            param.requires_grad = False
            
        self.fast_memory = SelfModifyingLayer(d_model)
        self.norm_fast = nn.LayerNorm(d_model)
        self.cms_layers = nn.ModuleList([
            ContinuumMemoryBlock(d_model) for _ in range(n_layers)
        ])
        
        # Prediction head: predicts next token in Granite's vocab
        vocab_size = self.granite.tokenizer.vocab_size
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens_dict):
        # 1. Get static embeddings from IBM Granite (Slow Memory)
        with torch.no_grad():
            outputs = self.granite[0](tokens_dict)
            slow_embeddings = outputs['token_embeddings'] # (Batch, Seq, 384)
            
        # 2. Pass through Fast Memory (Real-time adaptation)
        fast_out = self.fast_memory(slow_embeddings)
        h = self.norm_fast(slow_embeddings + fast_out)
        
        # 3. Continuum Memory Layers
        for layer in self.cms_layers:
            h = layer(h)
            
        return self.head(h)

# ==========================================
# 3. ROBUST DATASET
# ==========================================

class SmartTextDataset(IterableDataset):
    def __init__(self, dataset_name, dataset_config, seq_len, target_columns=None, max_samples=50000):
        self.seq_len = seq_len
        self.max_samples = max_samples
        self.detected_columns = []
        
        # Load tokenizer once
        self.tokenizer = AutoTokenizer.from_pretrained(CONFIG['granite_model'], model_max_length=100000)
        
        # Parse the user's column preference
        self.target_columns = None
        if target_columns and isinstance(target_columns, str):
            self.target_columns = [c.strip() for c in target_columns.split(',') if c.strip()]
            console.print(f"[yellow]Forcing columns: {self.target_columns}[/yellow]")
        
        console.print(f"[yellow]Connecting to Hugging Face Stream: {dataset_name}...[/yellow]")
        if dataset_config:
            self.hf_dataset = load_dataset(dataset_name, name=dataset_config, split="train", streaming=True)
        else:
            self.hf_dataset = load_dataset(dataset_name, split="train", streaming=True)

    def _process_item(self, item):
        if not self.detected_columns:
            self.detected_columns = list(item.keys())

        if self.target_columns:
            text_parts = []
            for col in self.target_columns:
                val = item.get(col)
                if val and isinstance(val, str) and len(val.strip()) > 0:
                    text_parts.append(val.strip())
            if text_parts:
                return "\n".join(text_parts)
            return ""

        if 'text' in item and 'title' in item:
            return f"{item['title']}\n{item['text']}"
            
        text_parts = []
        for key, value in item.items():
            if isinstance(value, str) and len(value) > 20:
                text_parts.append(value)
        
        return "\n".join(text_parts)

    def __iter__(self):
        iterator = iter(self.hf_dataset)
        count = 0
        while count < self.max_samples:
            try:
                item = next(iterator)
                text = self._process_item(item)
                
                if not text or len(text) < 100: 
                    continue 
                
                tokens = self.tokenizer.encode(
                    text, 
                    add_special_tokens=False, 
                    truncation=True, 
                    max_length=8192
                )
                
                for i in range(0, len(tokens) - self.seq_len, self.seq_len):
                    chunk = tokens[i : i + self.seq_len + 1]
                    if len(chunk) == self.seq_len + 1:
                        yield torch.tensor(chunk, dtype=torch.long)
                        count += 1
                        if count >= self.max_samples: break
            except StopIteration:
                break
            except Exception:
                continue

# ==========================================
# 4. RICH DASHBOARD UTILITIES
# ==========================================

def get_memory_stats():
    """Get RAM and GPU memory usage"""
    ram = psutil.Process().memory_info().rss / 1024 / 1024 / 1024  # GB
    
    if DEVICE == "cuda":
        vram_used = torch.cuda.memory_allocated() / 1024 / 1024 / 1024  # GB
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
    
    # Take last 'width' values
    recent = values[-width:]
    sparkline = ""
    for v in recent:
        idx = int((v - min_val) / range_val * (len(blocks) - 1))
        sparkline += blocks[idx]
    
    return sparkline

def make_dashboard(step, max_steps, loss, best_loss, loss_history, speed, lr, preview, elapsed):
    """Create a clean, modern Rich dashboard layout"""
    ram, vram_used, vram_total, gpu_name = get_memory_stats()
    
    # Calculate progress
    pct = step / max_steps * 100
    eta = timedelta(seconds=int((max_steps - step) * (elapsed / max(step, 1))))
    elapsed_fmt = str(timedelta(seconds=int(elapsed)))
    
    # Trend indicator
    trend = "▼" if len(loss_history) > 1 and loss_history[-1] < loss_history[-2] else "▲" if len(loss_history) > 1 else "-"
    trend_color = "green" if trend == "▼" else "red" if trend == "▲" else "dim"
    sparkline = format_sparkline(loss_history, width=30)
    
    # Main stats table
    main_table = Table(box=box.ROUNDED, border_style="bright_black", padding=(0, 1), expand=True)
    main_table.add_column("", style="dim", width=12)
    main_table.add_column("", style="white")
    main_table.add_column("", style="dim", width=12, justify="right")
    main_table.add_column("", style="white", justify="right")
    
    # Row 1: Device & Loss
    loss_str = f"[bold]{loss:.4f}[/bold]"
    main_table.add_row(
        "Device", gpu_name if DEVICE == "cuda" else DEVICE.upper(),
        "Loss", loss_str
    )
    
    # Row 2: Memory & Best
    mem_str = f"{vram_used:.1f}/{vram_total:.1f} GB" if DEVICE == "cuda" else f"{ram:.1f} GB RAM"
    best_str = f"[green]{best_loss:.4f}[/green] [{trend_color}]{trend}[/{trend_color}]"
    main_table.add_row(
        "VRAM" if DEVICE == "cuda" else "RAM", mem_str,
        "Best", best_str
    )
    
    # Row 3: LR & Speed
    main_table.add_row(
        "LR", f"{lr:.2e}",
        "Speed", f"{speed:,.0f} tok/s"
    )
    
    # Progress bar
    bar_width = 40
    filled = int(bar_width * step / max_steps)
    bar = f"[green]{'━' * filled}[/green][dim]{'━' * (bar_width - filled)}[/dim]"
    progress_str = f"{bar}  [bold]{pct:.1f}%[/bold]  {step:,}/{max_steps:,}"
    time_str = f"[dim]Elapsed:[/dim] {elapsed_fmt}  [dim]ETA:[/dim] {eta}"
    
    # Sparkline panel
    spark_text = Text()
    spark_text.append(sparkline, style="yellow")
    
    # Preview (truncated)
    preview_short = preview[:70] + "..." if len(preview) > 70 else preview
    
    # Build layout
    layout = Table.grid(padding=0, expand=True)
    layout.add_column()
    
    # Header
    header = Text()
    header.append("HOPE Training", style="bold cyan")
    header.append("  │  ", style="dim")
    header.append("Stage 1: Wikipedia", style="dim italic")
    
    layout.add_row(Panel(header, box=box.HORIZONTALS, border_style="cyan", padding=(0, 1)))
    layout.add_row(main_table)
    layout.add_row(Panel(spark_text, title="[dim]Loss History[/dim]", box=box.ROUNDED, border_style="bright_black", padding=(0, 1)))
    layout.add_row(Panel(f'[dim]"[/dim]{preview_short}[dim]"[/dim]', title="[dim]Sample[/dim]", box=box.ROUNDED, border_style="bright_black", padding=(0, 1)))
    layout.add_row(Panel(f"{progress_str}\n{time_str}", box=box.ROUNDED, border_style="green", padding=(0, 1)))
    
    return layout

def decode_preview(tensor, tokenizer):
    """Decode a batch of tokens into readable preview text"""
    try:
        tokens = tensor[0].tolist()[:25]
        text = tokenizer.decode(tokens)
        return text.replace('\n', ' ')
    except:
        return "..."

def train():
    # Setup
    model = HOPE(CONFIG['granite_model'], CONFIG['d_model'], CONFIG['n_layers']).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG.get('weight_decay', 0.01)
    )
    
    # Learning rate scheduler with warmup
    def get_lr(step):
        warmup_steps = CONFIG.get('warmup_steps', 500)
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.1, 1.0 - (step - warmup_steps) / (CONFIG['max_steps'] - warmup_steps))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr)
    
    # Resume Logic
    start_step = 0
    if os.path.exists(CONFIG['save_path']):
        console.print(f"[green]Resuming from {CONFIG['save_path']}...[/green]")
        checkpoint = torch.load(CONFIG['save_path'], map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
            start_step = checkpoint['step']
            if 'optimizer_state' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state'])
            if 'scheduler_state' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state'])
        else:
            model.load_state_dict(checkpoint)

    # Data
    dataset = SmartTextDataset(
        CONFIG['dataset_name'],
        CONFIG['dataset_config'],
        CONFIG['seq_len'],
        target_columns=CONFIG.get('dataset_columns'),
        max_samples=CONFIG.get('max_samples', 50000)
    )
    
    loader = DataLoader(dataset, batch_size=CONFIG['batch_size'])
    scaler = torch.amp.GradScaler('cuda') if DEVICE == "cuda" else None
    
    model.train()
    iter_loader = iter(loader)
    step = start_step
    running_loss = 0
    
    # Rich dashboard state
    loss_history = []
    best_loss = float('inf')
    current_preview = "Waiting for data..."
    start_time = time.time()
    
    console.print("[bold green]Starting training with Rich dashboard...[/bold green]")
    console.print("[dim]Press Ctrl+C to save and exit[/dim]\n")
    
    try:
        with Live(make_dashboard(step, CONFIG['max_steps'], 0, best_loss, loss_history, 0, CONFIG['learning_rate'], current_preview, 0), 
                  console=console, refresh_per_second=4) as live:
            
            while step < CONFIG['max_steps']:
                t0 = time.time()
                optimizer.zero_grad()
                
                for _ in range(CONFIG['accumulate_grad']):
                    try:
                        batch = next(iter_loader)
                    except StopIteration:
                        iter_loader = iter(loader) 
                        batch = next(iter_loader)
                    
                    inputs_ids = batch[:, :-1].to(DEVICE)
                    targets = batch[:, 1:].to(DEVICE)
                    
                    tokens_dict = {
                        'input_ids': inputs_ids,
                        'attention_mask': torch.ones_like(inputs_ids).to(DEVICE)
                    }
                    
                    # Capture preview text
                    current_preview = decode_preview(inputs_ids, model.granite.tokenizer)
                    
                    # Mixed precision
                    autocast_device = "cuda" if DEVICE == "cuda" else "mps" if DEVICE == "mps" else None
                    
                    if autocast_device:
                        with torch.autocast(device_type=autocast_device):
                            logits = model(tokens_dict)
                            loss = F.cross_entropy(logits.reshape(-1, model.head.out_features), targets.reshape(-1))
                        
                        if scaler:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                    else:
                        logits = model(tokens_dict)
                        loss = F.cross_entropy(logits.reshape(-1, model.head.out_features), targets.reshape(-1))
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
                tokens_per_sec = (CONFIG['batch_size'] * CONFIG['seq_len'] * CONFIG['accumulate_grad']) / dt
                avg_loss = running_loss / CONFIG['accumulate_grad']
                running_loss = 0
                
                # Track loss history
                loss_history.append(avg_loss)
                if len(loss_history) > 100:
                    loss_history.pop(0)
                
                if avg_loss < best_loss:
                    best_loss = avg_loss
                
                elapsed = time.time() - start_time
                current_lr = scheduler.get_last_lr()[0] * CONFIG['learning_rate']
                
                # Update dashboard
                live.update(make_dashboard(
                    step, CONFIG['max_steps'], 
                    avg_loss, best_loss, loss_history,
                    tokens_per_sec, current_lr,
                    current_preview, elapsed
                ))

    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted. Saving...[/yellow]")
    
    # Save checkpoint
    console.print(f"[green]Saving to {CONFIG['save_path']}...[/green]")
    checkpoint_data = {
        'model_state': model.state_dict(),
        'step': step,
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict()
    }
    torch.save(checkpoint_data, CONFIG['save_path'])
    console.print("[bold green]Done![/bold green]")

if __name__ == "__main__":
    train()

