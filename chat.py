import torch
import torch.nn.functional as F
import sys
import os
import psutil
import time
import argparse
from colorama import Fore, Style, init

# Import from your training script
from train_hope import HOPE, CONFIG, DEVICE

# Import tool system
from tools import TOOLS, parse_tool_call, execute_tool, format_tools_for_prompt

# Initialize colors
init(autoreset=True)

def get_memory_usage():
    """Returns the RAM usage of the current Python process in MB."""
    process = psutil.Process(os.getpid())
    mb = process.memory_info().rss / 1024 / 1024
    return mb

def print_model_stats(model):
    """Calculates and prints model size and memory footprint."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        
    current_ram = get_memory_usage()
    
    print(f"\n{Fore.GREEN}=== MODEL STATISTICS ==={Style.RESET_ALL}")
    print(f"Architecture:   HOPE (Nested Learning)")
    print(f"Parameters:     {Fore.YELLOW}{total_params / 1_000_000:.2f} Million{Style.RESET_ALL}")
    
    size_on_disk = (total_params * 4) / 1024 / 1024
    print(f"Est. File Size: {size_on_disk:.1f} MB")
    print(f"Active Memory:  {Fore.CYAN}{current_ram:.1f} MB{Style.RESET_ALL} (Unified/System RAM)")
    
    if DEVICE == "cuda":
        vram = torch.cuda.memory_allocated() / 1024 / 1024
        print(f"GPU VRAM:       {vram:.1f} MB")
        
    print("="*30 + "\n")

def load_model(path):
    print(f"{Fore.YELLOW}Loading model from {path}...{Style.RESET_ALL}")
    try:
        model = HOPE(CONFIG['granite_model'], CONFIG['d_model'], CONFIG['n_layers'])
        
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=DEVICE)
            
            if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
                print(f"{Fore.CYAN}Detected Smart Checkpoint. Unpacking...{Style.RESET_ALL}")
                state_dict = checkpoint['model_state']
            else:
                state_dict = checkpoint
                
            model.load_state_dict(state_dict, strict=False)
        else:
            print(f"{Fore.CYAN}No checkpoint found at {path}. Using raw backbone.{Style.RESET_ALL}")        
        
        if DEVICE in ["mps", "cuda"]:
            print(f"{Fore.YELLOW}Optimizing for GPU (Half Precision)...{Style.RESET_ALL}")
            model = model.half()
            
        model.to(DEVICE)
        model.eval()
        return model
        
    except FileNotFoundError:
        print(f"{Fore.RED}Error: Model file '{path}' not found.{Style.RESET_ALL}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"{Fore.RED}Architecture Mismatch: {e}{Style.RESET_ALL}")
        sys.exit(1)

def generate_response(model, prompt, max_new_tokens=150, temperature=0.7, tools_enabled=False):
    tokenizer = model.granite.tokenizer
    
    # If tools are enabled, inject tool definitions
    if tools_enabled:
        tools_prompt = format_tools_for_prompt()
        full_prompt = f"{tools_prompt}\n\nQuery: {prompt}\nResponse:"
    else:
        full_prompt = prompt
    
    input_ids = tokenizer.encode(full_prompt, add_special_tokens=False)
    x = torch.tensor([input_ids], dtype=torch.long).to(DEVICE)
    
    print(f"\n{Fore.CYAN}HOPE: {Style.RESET_ALL}", end="")
    
    generated_ids = []
    start_time = time.time()
    
    for _ in range(max_new_tokens):
        tokens_dict = {
            'input_ids': x,
            'attention_mask': torch.ones_like(x).to(DEVICE)
        }
        
        with torch.inference_mode():
            logits = model(tokens_dict)
        
        last_token_logits = logits[:, -1, :] / temperature
        probs = F.softmax(last_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        x = torch.cat((x, next_token), dim=1)
        token_int = next_token.item()
        
        if token_int == tokenizer.eos_token_id:
            break
        
        generated_ids.append(token_int)
        
        decoded_part = tokenizer.decode([token_int])
        sys.stdout.write(decoded_part)
        sys.stdout.flush()

    end_time = time.time()
    duration = end_time - start_time
    num_tokens = len(generated_ids)
    tps = num_tokens / duration if duration > 0 else 0
    
    response_text = tokenizer.decode(generated_ids)
    
    # Check for tool calls
    if tools_enabled and "<tool_call>" in response_text:
        tool_call = parse_tool_call(response_text)
        if tool_call:
            print(f"\n{Fore.MAGENTA}[Tool Call Detected]{Style.RESET_ALL}")
            print(f"  Function: {tool_call.get('name', 'unknown')}")
            print(f"  Args: {tool_call.get('arguments', tool_call.get('args', {}))}")
            
            result = execute_tool(tool_call)
            print(f"  {Fore.GREEN}Result: {result}{Style.RESET_ALL}")
    
    print(f"\n\n{Fore.YELLOW}[Stats: {num_tokens} tokens | {duration:.2f}s | {tps:.1f} tok/s]{Style.RESET_ALL}")
    return response_text

def main():
    parser = argparse.ArgumentParser(description="HOPE Chat with Tool Calling")
    parser.add_argument("--tools", action="store_true", help="Enable tool calling mode")
    parser.add_argument("--model", type=str, default=None, help="Model checkpoint path")
    args = parser.parse_args()
    
    # Determine model path
    if args.model:
        model_path = args.model
    elif args.tools and os.path.exists("hope_tool_calling.pth"):
        model_path = "hope_tool_calling.pth"
    else:
        model_path = CONFIG['save_path']
    
    model = load_model(model_path)
    print_model_stats(model)
    
    if args.tools:
        print(f"{Fore.GREEN}Tool Calling Mode ENABLED{Style.RESET_ALL}")
        print(format_tools_for_prompt())
        print("-" * 50)
    
    print("Interactive Console - Type 'quit' to exit")
    print("-" * 50)
    
    while True:
        try:
            user_input = input(f"\n{Fore.WHITE}You: {Style.RESET_ALL}")
            if user_input.lower() in ["quit", "exit"]:
                break
            
            if not user_input.strip():
                continue
                
            generate_response(model, user_input, tools_enabled=args.tools)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()

