"""
Tool Registry and Execution Engine for HOPE
"""

import json
import re
from typing import Dict, Any, Callable, Optional

# ==========================================
# BUILT-IN TOOLS (Examples)
# ==========================================

def weather_api(city: str) -> str:
    """Simulated weather API"""
    weather_db = {
        "paris": "Sunny, 20°C",
        "london": "Rainy, 15°C", 
        "tokyo": "Cloudy, 22°C",
        "new york": "Clear, 18°C",
        "dubai": "Hot, 35°C",
    }
    return weather_db.get(city.lower(), f"Weather data not available for {city}")


def iot_control(device: str, state: str) -> str:
    """Simulated IoT control"""
    valid_states = ["on", "off"]
    if state.lower() not in valid_states:
        return f"Invalid state '{state}'. Use: {valid_states}"
    return f"✓ {device.title()} turned {state.upper()}"


def calculator(operation: str, a: float, b: float) -> str:
    """Basic calculator"""
    ops = {
        "add": a + b,
        "subtract": a - b,
        "multiply": a * b,
        "divide": a / b if b != 0 else "Error: Division by zero"
    }
    result = ops.get(operation.lower(), f"Unknown operation: {operation}")
    return f"{a} {operation} {b} = {result}"


def search(query: str) -> str:
    """Simulated search"""
    return f"Search results for '{query}': [Result 1, Result 2, Result 3]"


# ==========================================
# TOOL REGISTRY
# ==========================================

TOOLS = {
    "weather": {
        "description": "Get current weather for a city",
        "parameters": {
            "city": {"type": "string", "description": "City name", "required": True}
        },
        "handler": weather_api
    },
    "iot_control": {
        "description": "Control smart home IoT devices",
        "parameters": {
            "device": {"type": "string", "description": "Device name", "required": True},
            "state": {"type": "string", "description": "on or off", "required": True}
        },
        "handler": iot_control
    },
    "calculator": {
        "description": "Perform mathematical calculations",
        "parameters": {
            "operation": {"type": "string", "description": "add/subtract/multiply/divide", "required": True},
            "a": {"type": "number", "description": "First number", "required": True},
            "b": {"type": "number", "description": "Second number", "required": True}
        },
        "handler": calculator
    },
    "search": {
        "description": "Search the web for information",
        "parameters": {
            "query": {"type": "string", "description": "Search query", "required": True}
        },
        "handler": search
    }
}


# ==========================================
# TOOL EXECUTION ENGINE
# ==========================================

def parse_tool_call(text: str) -> Optional[Dict]:
    """
    Extract tool call from model output.
    Supports formats:
    - <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    - <tool_call>[{"name": "...", "arguments": {...}}]</tool_call>
    """
    match = re.search(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL)
    if not match:
        return None
    
    try:
        data = json.loads(match.group(1).strip())
        # Handle array format (xLAM style)
        if isinstance(data, list) and len(data) > 0:
            data = data[0]
        return data
    except json.JSONDecodeError:
        return None


def execute_tool(tool_call: Dict, registry: Dict = None) -> str:
    """Execute a tool call and return the result"""
    if registry is None:
        registry = TOOLS
    
    name = tool_call.get("name", "")
    args = tool_call.get("arguments", tool_call.get("args", {}))
    
    # Find tool in registry
    if name not in registry:
        return f"Error: Unknown tool '{name}'. Available: {list(registry.keys())}"
    
    tool = registry[name]
    handler = tool.get("handler")
    
    if not handler:
        return f"Error: Tool '{name}' has no handler"
    
    try:
        result = handler(**args)
        return str(result)
    except TypeError as e:
        return f"Error calling {name}: {e}"
    except Exception as e:
        return f"Error: {e}"


def format_tools_for_prompt(tools: list = None) -> str:
    """Format tool definitions for injection into prompt"""
    if tools is None:
        tools = list(TOOLS.keys())
    
    lines = ["Available Tools:"]
    for name in tools:
        if name in TOOLS:
            tool = TOOLS[name]
            params = ", ".join(f"{k}: {v['type']}" for k, v in tool["parameters"].items())
            lines.append(f"- {name}({params}): {tool['description']}")
    
    return "\n".join(lines)


# ==========================================
# QUICK TEST
# ==========================================

if __name__ == "__main__":
    # Test parsing
    test_outputs = [
        '<tool_call>{"name": "weather", "arguments": {"city": "Paris"}}</tool_call>',
        '<tool_call>[{"name": "calculator", "arguments": {"operation": "add", "a": 5, "b": 3}}]</tool_call>',
    ]
    
    print("=== Tool Parsing Test ===")
    for output in test_outputs:
        call = parse_tool_call(output)
        if call:
            result = execute_tool(call)
            print(f"Input: {output[:50]}...")
            print(f"Parsed: {call}")
            print(f"Result: {result}\n")
    
    print("=== Available Tools ===")
    print(format_tools_for_prompt())
