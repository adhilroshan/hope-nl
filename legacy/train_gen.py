import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from hope_gen import HopeGenerator
import random

# --- CONFIG ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 3
BATCH_SIZE = 4

# --- DATASET WITH PARAMETERS ---
class ParameterToolDataset(Dataset):
    def __init__(self, tokenizer, size=500):
        self.tokenizer = tokenizer
        self.size = size
        self.cities = ["London", "Paris", "Tokyo", "Berlin", "Lagos", "Mumbai"]
        self.items = ["lights", "AC", "music", "garage_door"]
        self.status = ["on", "off", "active", "standby"]
        
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        # Template 1: Weather (Parameter: String)
        if random.random() < 0.5:
            city = random.choice(self.cities)
            # The prompt includes the user intent
            text = f"User: Check weather in {city}. Tool: <call>weather(city='{city}')</call>"
        
        # Template 2: IoT Control (Parameters: String, String)
        else:
            item = random.choice(self.items)
            stat = random.choice(self.status)
            text = f"User: Turn the {item} {stat}. Tool: <call>iot_set(device='{item}', state='{stat}')</call>"
            
        return self.tokenizer(text, truncation=True, padding="max_length", max_length=64, return_tensors="pt")

def train():
    tokenizer = GPT2Tokenizer.from_pretrained('distilgpt2')
    tokenizer.pad_token = tokenizer.eos_token # Fix for GPT-2
    
    dataset = ParameterToolDataset(tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = HopeGenerator().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    print("Starting Training...")
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch in loader:
            b_ids = batch['input_ids'].squeeze(1).to(DEVICE)
            b_mask = batch['attention_mask'].squeeze(1).to(DEVICE)
            
            optimizer.zero_grad()
            
            # Causal LM Training (Predict next token)
            loss, _ = model(b_ids, attention_mask=b_mask, labels=b_ids)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(loader):.4f}")
        
    torch.save(model.state_dict(), "hope_gen_params.pth")
    print("Model Saved!")

if __name__ == "__main__":
    train()