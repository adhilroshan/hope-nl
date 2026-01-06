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
from colorama import Fore, Style, init

# Import model architecture from main training script
from train_hope import HOPE, CONFIG, DEVICE

init(autoreset=True)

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
        print(f"{Fore.YELLOW}Loading dataset: {TOOL_CONFIG['dataset']}...{Style.RESET_ALL}")
        self.dataset = load_dataset(TOOL_CONFIG["dataset"], split="train")
        self.tokenizer = tokenizer
        self.max_samples = min(max_samples, len(self.dataset))
        self.max_len = TOOL_CONFIG["max_seq_len"]
        
        print(f"{Fore.GREEN}Loaded {self.max_samples} tool-calling examples{Style.RESET_ALL}")
    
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
        # Input: query + tools context
        # Output: <tool_call>answer</tool_call>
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
        
        return torch.tensor(tokens, dtype=torch.long)

# ==========================================
# TRAINING LOOP
# ==========================================

def train():
    print(f"{Fore.CYAN}=== HOPE Tool Fine-Tuning (Stage 2) ==={Style.RESET_ALL}")
    print(f"Device: {DEVICE}")
    
    # Load model
    model = HOPE(CONFIG['granite_model'], CONFIG['d_model'], CONFIG['n_layers']).to(DEVICE)
    
    # Load Stage 1 checkpoint
    if os.path.exists(TOOL_CONFIG["checkpoint_in"]):
        print(f"{Fore.GREEN}Loading Stage 1 checkpoint: {TOOL_CONFIG['checkpoint_in']}{Style.RESET_ALL}")
        checkpoint = torch.load(TOOL_CONFIG["checkpoint_in"], map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"{Fore.RED}Warning: No Stage 1 checkpoint found! Starting from scratch.{Style.RESET_ALL}")
    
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
    scaler = torch.cuda.amp.GradScaler() if DEVICE == "cuda" else None
    
    model.train()
    step = 0
    running_loss = 0
    start_time = time.time()
    
    print(f"\n{Fore.GREEN}Starting training...{Style.RESET_ALL}")
    print(f"Max steps: {TOOL_CONFIG['max_steps']}")
    
    try:
        while step < TOOL_CONFIG["max_steps"]:
            for batch in loader:
                if step >= TOOL_CONFIG["max_steps"]:
                    break
                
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
                                ignore_index=0  # Ignore padding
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
                
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                
                scheduler.step()
                step += 1
                
                # Log progress
                if step % 50 == 0:
                    avg_loss = running_loss / (50 * TOOL_CONFIG["accumulate_grad"])
                    running_loss = 0
                    elapsed = time.time() - start_time
                    eta = (TOOL_CONFIG["max_steps"] - step) * (elapsed / step)
                    
                    print(f"Step {step}/{TOOL_CONFIG['max_steps']} | "
                          f"Loss: {Fore.RED}{avg_loss:.4f}{Style.RESET_ALL} | "
                          f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                          f"ETA: {int(eta//60)}m {int(eta%60)}s")
    
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Interrupted. Saving checkpoint...{Style.RESET_ALL}")
    
    # Save checkpoint
    print(f"\n{Fore.GREEN}Saving to {TOOL_CONFIG['checkpoint_out']}...{Style.RESET_ALL}")
    torch.save({
        'model_state': model.state_dict(),
        'step': step,
        'optimizer_state': optimizer.state_dict(),
    }, TOOL_CONFIG["checkpoint_out"])
    
    print(f"{Fore.GREEN}Done! Model saved to {TOOL_CONFIG['checkpoint_out']}{Style.RESET_ALL}")


if __name__ == "__main__":
    train()
