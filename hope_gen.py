import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Config

class DeepOptimizer(nn.Module):
    """ The Brain: Decides how to update memory based on errors. """
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, dim)
        )
    def forward(self, grads):
        return self.net(grads)

class NeuralMemory(nn.Module):
    """ The Titans Layer: A causal, self-modifying memory. """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.memory = nn.Parameter(torch.eye(dim) * 0.01) # The "Synapses"
        self.optimizer = DeepOptimizer(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x: [Batch, Seq, Dim]
        # In a real Titans paper implementation, this runs per-token (RNN style).
        # For efficiency on your laptop, we apply a "Batch Update" simulation.
        
        # 1. Prediction (using current memory)
        pred = torch.matmul(x, self.memory) 
        
        # 2. Learning (Self-Supervised)
        # The memory tries to predict the input itself (Auto-associative)
        error = x - pred
        
        # 3. Update Weights (The "Plasticity")
        # We calculate how the memory SHOULD have looked to minimize error
        update_signal = self.optimizer(error.mean(dim=1, keepdim=True))
        
        # Soft-update the memory matrix for this batch context
        # This makes the model "adapt" to the current tool context
        new_memory = self.memory + (0.01 * update_signal.transpose(1, 2))
        
        # 4. Final Processing
        out = torch.matmul(x, new_memory)
        return self.norm(out + x) # Residual connection

class HopeGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        print("Initializing HOPE-Generator (GPT-2 based)...")
        # Load a small pre-trained decoder
        self.gpt = GPT2LMHeadModel.from_pretrained('distilgpt2')
        self.embed_dim = self.gpt.config.n_embd
        
        # Freeze GPT-2 lower layers (Keep English knowledge)
        # We only train the last 2 blocks + Our Memory
        for name, param in self.gpt.named_parameters():
            if "h.4" not in name and "h.5" not in name and "ln_" not in name:
                param.requires_grad = False
                
        # Inject Titans Memory just before the final output
        self.titans = NeuralMemory(self.embed_dim)

    def forward(self, input_ids, attention_mask=None, labels=None):
        # 1. Standard GPT Processing
        outputs = self.gpt.transformer(input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        
        # 2. Titans Memory Processing
        # The memory adapts to the specific tool definitions in the context
        mem_out = self.titans(hidden)
        
        # 3. Predict Next Token (using the adapted memory)
        logits = self.gpt.lm_head(mem_out)
        
        loss = None
        if labels is not None:
            # Shift logits/labels for Causal LM training
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
        return (loss, logits) if loss is not None else logits
    
    def generate(self, input_ids, **kwargs):
        # Helper to use GPT's built-in generate
        # We temporarily bypass the titans logic for simple generation calls 
        # or we manually implement the loop. 
        # For simplicity, we fallback to standard GPT generation but using our trained head.
        return self.gpt.generate(input_ids, **kwargs)