# ============================================================
# ReAct Agent (Reasoning + Acting)
# Loop: Thought → Action (Search) → Observation → Answer
# ============================================================
# !pip install langchain langchain-openai langchain-community tavily-python

import os, json
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import SystemMessage, HumanMessage

# ── API Keys ─────────────────────────────────────────────────
NVIDIA_API_KEY = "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"
TAVILY_API_KEY = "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"

# ── Your Question ─────────────────────────────────────────────
QUESTION = "What are the latest breakthroughs in quantum computing in 2025?"

# ─────────────────────────────────────────────────────────────

os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

llm = ChatOpenAI(
    api_key=NVIDIA_API_KEY,
    base_url="https://integrate.api.nvidia.com/v1",
    model="meta/llama-3.3-70b-instruct",
    temperature=0.2
)

search = TavilySearchResults(max_results=3)

# ── STEP 1: THOUGHT — LLM reasons about the question ─────────
thought_resp = llm.invoke([
    SystemMessage(content=(
        "You are a reasoning agent. Given a user question, do two things:\n"
        "1. Write a short thought about what you need to find out.\n"
        "2. Decide if a web search is needed. If yes, write a short search query.\n\n"
        "Reply ONLY as JSON: {\"thought\": \"...\", \"needs_search\": true/false, \"search_query\": \"...\"}"
    )),
    HumanMessage(content=QUESTION)
])

try:
    parsed = json.loads(thought_resp.content.strip())
except Exception:
    parsed = {"thought": thought_resp.content, "needs_search": False, "search_query": ""}

print("=== THOUGHT ===")
print(parsed.get("thought", ""))

# ── STEP 2: ACTION — Search if needed ─────────────────────────
observation = ""
if parsed.get("needs_search"):
    query = parsed.get("search_query", QUESTION)
    print(f"\n=== ACTION: Searching for → '{query}' ===")
    results = search.invoke(query)
    observation = "\n\n".join([f"Source: {r['url']}\n{r['content']}" for r in results])
    print("=== OBSERVATION ===")
    print(observation[:600], "...\n")
else:
    print("\n=== ACTION: No search needed ===\n")

# ── STEP 3: ANSWER — LLM gives final answer using observation ─
system_content = "You are a helpful assistant. Answer the user's question clearly and concisely."
if observation:
    system_content += f"\n\nUse these search results:\n{observation}"

final = llm.invoke([
    SystemMessage(content=system_content),
    HumanMessage(content=QUESTION)
])

print("=== FINAL ANSWER ===")
print(final.content)
