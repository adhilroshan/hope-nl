import torch
import re
from transformers import GPT2Tokenizer
from hope_gen import HopeGenerator

# --- 1. DEFINE REAL TOOLS ---
def weather_api(city):
    # This simulates calling a real API
    weather_db = {"Paris": "Sunny, 20C", "London": "Rainy, 15C", "Tokyo": "Cloudy, 22C"}
    return weather_db.get(city, "Unknown City")

def iot_api(device, state):
    return f"COMMAND SENT: Turning {device} to {state}..."

# --- 2. EXECUTION ENGINE ---
def execute_tool(tool_string):
    """ Parses <call>func(arg='val')</call> and runs it """
    print(f"\n[System] Model Generated: {tool_string}")
    
    # Extract function name and params using Regex
    # Matches: func_name(param='value')
    match = re.search(r"<call>(.*?)\((.*?)\)</call>", tool_string)
    
    if match:
        func_name = match.group(1)
        params_str = match.group(2)
        
        # Parse parameters into a dictionary
        # Simple parser for: key='value', key2='value2'
        kwargs = {}
        for pair in params_str.split(','):
            if '=' in pair:
                k, v = pair.split('=')
                kwargs[k.strip()] = v.strip().strip("'").strip('"')
        
        # Route to actual Python function
        if func_name == "weather":
            result = weather_api(kwargs.get('city'))
            print(f"[Execution] Result: {result}")
        elif func_name == "iot_set":
            result = iot_api(kwargs.get('device'), kwargs.get('state'))
            print(f"[Execution] Result: {result}")
        else:
            print(f"[Error] Unknown tool: {func_name}")
    else:
        print("[System] No valid tool call found.")

# --- 3. MAIN LOOP ---
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load Model
    tokenizer = GPT2Tokenizer.from_pretrained('distilgpt2')
    model = HopeGenerator().to(device)
    model.load_state_dict(torch.load("hope_gen_params.pth", map_location=device))
    model.eval()
    
    print("HOPE Tool Agent Ready! (Type 'exit' to quit)")
    print("Try: 'Check weather in Paris' or 'Turn the lights on'")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == 'exit': break
        
        # Format input for model
        prompt = f"User: {user_input}. Tool:"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        # Generate
        with torch.no_grad():
            # Generate up to 20 new tokens (enough for the tool call)
            outputs = model.gpt.generate(
                inputs.input_ids, 
                max_new_tokens=30, 
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Isolate the new part (The Tool Call)
        tool_call = decoded.split("Tool:")[-1].strip()
        
        # Execute
        execute_tool(tool_call)

if __name__ == "__main__":
    main()