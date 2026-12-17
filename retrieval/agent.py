import json
import re
import sys

from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from the environment
MODEL = "gpt-6-luna"  # tool calling in Chat Completions needs reasoning_effort="none"


# ---------- 1. The knowledge base: text the model has never seen ----------

DOCS = [
    {"id": "baggage-1", "text": "SkyFake Air economy tickets include one checked bag up to 23 kg and one cabin bag up to 7 kg."},
    {"id": "baggage-2", "text": "Overweight checked baggage costs 800 rupees per kg above 23 kg. Bags above 32 kg are not accepted."},
    {"id": "pets-1", "text": "Cats and small dogs may travel in the cabin if pet and carrier weigh 7 kg or less together. Book 48 hours ahead."},
    {"id": "checkin-1", "text": "Online check-in opens 48 hours before departure and closes 2 hours before departure."},
    {"id": "cancel-1", "text": "Cancel up to 24 hours before departure for a refund minus a 3000 rupee fee. No refund after that."},
]

STOPWORDS = {"a", "an", "the", "is", "are", "i", "my", "me", "can", "do", "how", "much", "what", "to", "of", "on", "in", "for", "if", "it"}


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


# just an example, in a production env, we would use semantic search which would rank on basis of cosine similarity between embeddings of passage and query
def search_docs(query, k=2):
    q = words(query)
    scored = sorted(((len(q & words(d["text"])), d) for d in DOCS), key=lambda s: -s[0])
    hits = [d for score, d in scored[:k] if score > 0]
    if not hits:
        return "No matching documents. Tell the user you could not find this in the policy."
    return "\n".join(f"[{d['id']}] {d['text']}" for d in hits)


# ---------- 2. Tools: weather + calculator from before, plus search_docs ----------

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


FUNCTIONS = {"get_weather": get_weather, "calculator": calculator, "search_docs": search_docs}


def tool(name, description, params):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": params, "required": list(params)}}}


TOOLS = [
    tool("get_weather", "Current temperature in Celsius for ONE city. Cities: delhi, mumbai, bengaluru.",
         {"city": {"type": "string"}}),
    tool("calculator", "Arithmetic with + - * / ( ). Use it for every calculation.",
         {"expression": {"type": "string"}}),
    tool("search_docs", "Search SkyFake Air's policy handbook (baggage, pets, check-in, cancellation). "
         "Use it for ANY airline rule question; never answer those from memory. Returns passages with [ids].",
         {"query": {"type": "string", "description": "A few keywords, e.g. 'checked baggage weight'"}}),
]


def run_tool(call):
    try:
        return str(FUNCTIONS[call.function.name](**json.loads(call.function.arguments)))
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


# ---------- 3. The loop: unchanged from episode 3 (full history) ----------

SYSTEM = ("You are a short, friendly travel assistant for SkyFake Air passengers. "
          "Use the tools for data and math. When you use the policy, cite the [id].")


def ask(question, history, tools, max_turns=10):
    history.append({"role": "user", "content": question})

    for turn in range(1, max_turns + 1):
        messages = [{"role": "system", "content": SYSTEM}] + history
        response = client.chat.completions.create(
            model=MODEL, reasoning_effort="none", tools=tools, messages=messages)
        message = response.choices[0].message
        entry = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            entry["tool_calls"] = [c.model_dump() for c in message.tool_calls]
        history.append(entry)

        if not message.tool_calls:
            print(f"  answer: {message.content}\n")
            return

        for call in message.tool_calls:
            output = run_tool(call)
            print(f"  [turn {turn}] {call.function.name}({call.function.arguments}) -> {output}")
            history.append({"role": "tool", "tool_call_id": call.id, "content": output})


QUESTIONS = [
    "I'm flying SkyFake Air to Delhi next Friday. How much checked baggage can I take?",
    "My bag weighs 27 kg. How much extra will I pay?",
    "Can I bring my cat in the cabin?",
    "How hot is it in Delhi right now?",
    "Do you serve vegan meals on board?",
]

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "rag"  # rag | none (no search_docs tool)
    tools = TOOLS if mode == "rag" else TOOLS[:2]
    history = []
    for question in QUESTIONS:
        print(f"YOU: {question}")
        ask(question, history, tools)
