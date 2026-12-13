import json

from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from the environment
MODEL = "gpt-5.4-mini"


# ---------- 1. The tools: plain Python functions ----------

FAKE_WEATHER = {"delhi": 31, "mumbai": 29, "bengaluru": 24}


def get_weather(city):
    temp = FAKE_WEATHER.get(city.lower())
    if temp is None:
        return f"No weather data for {city}."
    return f"{city}: {temp} C"


def calculator(expression):
    # Demo only: a tiny guard so the model can't run arbitrary Python.
    if not set(expression) <= set("0123456789+-*/(). "):
        return "Error: only numbers and + - * / ( ) are allowed."
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception as e:
        return f"Error: {e}"


FUNCTIONS = {"get_weather": get_weather, "calculator": calculator}


# ---------- 2. The menu: how we describe the tools to the model ----------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current temperature in Celsius for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name, e.g. Delhi"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression, e.g. '31 * 9 / 5 + 32'.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
]


# ---------- 3. The loop: this is the agent ----------

def run_agent(goal, max_turns=10):
    messages = [{"role": "user", "content": goal}]

    for turn in range(1, max_turns + 1):
        response = client.chat.completions.create(
            model=MODEL,
            tools=TOOLS,
            messages=messages,
        )
        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print(f"[turn {turn}] final answer: {message.content}")
            return  # the model is done

        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            print(f"[turn {turn}] model wants: {call.function.name}({args})")

            output = FUNCTIONS[call.function.name](**args)
            print(f"          tool returned: {output}")

            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

    print("Stopped: hit max turns.")


if __name__ == "__main__":
    run_agent("Is it hotter in Delhi or Mumbai right now? Give me the difference in Fahrenheit.")
