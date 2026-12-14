import json
import sys

from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from the environment
MODEL = "gpt-5.4-mini"


# ---------- 1. The tools: plain Python functions ----------

FAKE_WEATHER = {"delhi": 31, "mumbai": 29, "bengaluru": 24}
calls_so_far = {"mumbai": 0}


def get_weather(city):
    city = city.lower()
    if city == "mumbai":  # fake a flaky API: the first Mumbai call times out
        calls_so_far["mumbai"] += 1
        if calls_so_far["mumbai"] == 1:
            raise TimeoutError("weather service did not respond in 5s")
    if city not in FAKE_WEATHER:
        # A good error tells the model how to fix its next call.
        return f"Error: unknown city '{city}'. Known cities: {', '.join(FAKE_WEATHER)}."
    return json.dumps({"city": city, "temp_c": FAKE_WEATHER[city]})


def calculator(expression):
    if not set(expression) <= set("0123456789+-*/(). "):
        return "Error: only numbers and + - * / ( ) are allowed. Rewrite without other symbols."
    return str(eval(expression, {"__builtins__": {}}))


FUNCTIONS = {"get_weather": get_weather, "calculator": calculator}


# ---------- 2. The menu: good descriptions vs vague ones ----------

def tool(name, description, params, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": params, "required": required}}}


GOOD_TOOLS = [
    tool("get_weather",
         "Get the current temperature in Celsius for ONE city. Call once per city. "
         "Only these cities have data: delhi, mumbai, bengaluru. "
         "If it returns an error, read it and retry with fixed input.",
         {"city": {"type": "string", "description": "City name in English, e.g. 'delhi'"}}, ["city"]),
    tool("calculator",
         "Evaluate arithmetic with + - * / and parentheses. Use it for every calculation "
         "instead of doing math yourself. Example: '(31 - 24) * 9 / 5'.",
         {"expression": {"type": "string", "description": "Numbers and + - * / ( ) only"}}, ["expression"]),
]

VAGUE_TOOLS = [
    tool("get_weather", "weather", {"city": {"type": "string"}}, ["city"]),
    tool("calculator", "math", {"expression": {"type": "string"}}, ["expression"]),
]


# ---------- 3. Running a tool safely: errors go back to the model ----------

def run_tool(call):
    try:
        args = json.loads(call.function.arguments)
        function = FUNCTIONS[call.function.name]
        return str(function(**args))
    except Exception as e:  # bad JSON, unknown tool, wrong args, or the tool crashed
        return (f"Error: {type(e).__name__}: {e}. Only this call failed; "
                "your other results are still valid. Retry just this call.")


# ---------- 4. The loop: same as episode 1 ----------

def run_agent(goal, tools, max_turns=10):
    messages = [{"role": "user", "content": goal}]

    for turn in range(1, max_turns + 1):
        response = client.chat.completions.create(model=MODEL, tools=tools, messages=messages)
        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print(f"[turn {turn}] final answer: {message.content}")
            return

        for call in message.tool_calls:
            print(f"[turn {turn}] model wants: {call.function.name}({call.function.arguments})")
            output = run_tool(call)
            print(f"          tool returned: {output}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

    print("Stopped: hit max turns.")


if __name__ == "__main__":
    tools = VAGUE_TOOLS if "--vague" in sys.argv else GOOD_TOOLS
    run_agent("Is it hotter in Bangalore or Mumbai right now? Give me the difference in Fahrenheit.", tools)
