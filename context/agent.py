import json
import sys

from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from the environment
MODEL = "gpt-6-luna"  # tool calling in Chat Completions needs reasoning_effort="none"


# ---------- 1. Tools: same as episode 2 (minus the fake timeout) ----------

FAKE_WEATHER = {"delhi": 31, "mumbai": 29, "bengaluru": 24}


def get_weather(city):
    city = city.lower()
    if city not in FAKE_WEATHER:
        return f"Error: unknown city '{city}'. Known cities: {', '.join(FAKE_WEATHER)}."
    return json.dumps({"city": city, "temp_c": FAKE_WEATHER[city]})


def calculator(expression):
    if not set(expression) <= set("0123456789+-*/(). "):
        return "Error: only numbers and + - * / ( ) are allowed."
    return str(eval(expression, {"__builtins__": {}}))


FUNCTIONS = {"get_weather": get_weather, "calculator": calculator}


def tool(name, description, params):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": params, "required": list(params)}}}


TOOLS = [
    tool("get_weather", "Current temperature in Celsius for ONE city. Cities: delhi, mumbai, bengaluru.",
         {"city": {"type": "string"}}),
    tool("calculator", "Arithmetic with + - * / ( ). Use it for every calculation.",
         {"expression": {"type": "string"}}),
]


def run_tool(call):
    try:
        return str(FUNCTIONS[call.function.name](**json.loads(call.function.arguments)))
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


# ---------- 2. Memory: deciding what the model sees ----------

SYSTEM = "You are a short, friendly weather assistant. Use the tools for data and math."


def trim(history, keep=2):
    """Keep the last `keep` user questions and everything after them. Return (kept, dropped)."""
    starts = [i for i, m in enumerate(history) if m["role"] == "user"]
    if len(starts) <= keep:
        return history, []
    cut = starts[-keep]  # cut only at a user message, so tool calls stay next to their results
    return history[cut:], history[:cut]


def summarize(old_summary, dropped):
    lines = [f"{m['role']}: {m.get('content') or m.get('tool_calls')}" for m in dropped]
    prompt = ("Update this summary of a conversation in 2-3 sentences. Keep names, places, "
              f"dates, numbers and anything the user told you about themselves.\n\n"
              f"Summary so far: {old_summary or 'none'}\n\nNew messages:\n" + "\n".join(lines))
    response = client.chat.completions.create(
        model=MODEL, reasoning_effort="none", messages=[{"role": "user", "content": prompt}])
    return response.choices[0].message.content


# ---------- 3. The loop: same as before, but history now outlives one question ----------

def ask(question, history, summary, max_turns=10):
    history.append({"role": "user", "content": question})

    for turn in range(1, max_turns + 1):
        system = SYSTEM + (f"\n\nSummary of the earlier conversation: {summary}" if summary else "")
        messages = [{"role": "system", "content": system}] + history
        response = client.chat.completions.create(
            model=MODEL, reasoning_effort="none", tools=TOOLS, messages=messages)
        message = response.choices[0].message
        entry = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            entry["tool_calls"] = [c.model_dump() for c in message.tool_calls]
        history.append(entry)  # plain dicts, so trim() and summarize() can read every message
        print(f"  [turn {turn}] model saw {len(messages)} messages, {response.usage.prompt_tokens} tokens")

        if not message.tool_calls:
            print(f"  answer: {message.content}\n")
            return

        for call in message.tool_calls:
            output = run_tool(call)
            print(f"  [turn {turn}] {call.function.name}({call.function.arguments}) -> {output}")
            history.append({"role": "tool", "tool_call_id": call.id, "content": output})


QUESTIONS = [
    "I'm flying to Delhi next Friday. How hot is it there right now?",
    "And Mumbai?",
    "What's the difference between them in Fahrenheit?",
    "Remind me: where am I flying, and when?",
]

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"  # none | full | trim | summary
    history, summary = [], ""

    for question in QUESTIONS:
        print(f"YOU: {question}")
        if mode == "none":
            history = []  # episode 1 and 2 behaviour: every question starts from zero
        elif mode in ("trim", "summary"):
            history, dropped = trim(history)
            if mode == "summary" and dropped:
                summary = summarize(summary, dropped)
                print(f"  (summary now: {summary})")
        ask(question, history, summary)
