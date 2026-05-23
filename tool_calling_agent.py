# ============================================================
# Tool-Calling Agent
# LLM picks the right tool → calls it → formats the answer
# Available tools: "search" (Tavily), "calculator" (Python)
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
QUESTION = "What is 15% of 4897?"
# Try also: "Who won the FIFA World Cup 2022?"
# Try also: "What is the capital of Japan?"

# ─────────────────────────────────────────────────────────────

os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

llm = ChatOpenAI(
    api_key=NVIDIA_API_KEY,
    base_url="https://integrate.api.nvidia.com/v1",
    model="meta/llama-3.3-70b-instruct",
    temperature=0.1
)

search = TavilySearchResults(max_results=3)

# ── Tool definitions (shown to LLM) ───────────────────────────
TOOLS_DESCRIPTION = """
You have 3 tools available:
1. "search"     — use for current events, facts, news, real-world data
2. "calculator" — use for any math calculation (provide a Python math expression)
3. "none"       — use if you can answer directly from your own knowledge

Reply ONLY as JSON:
{"tool": "search" | "calculator" | "none", "input": "<search query or math expression or empty>"}
"""

# ── STEP 1: LLM picks the tool ────────────────────────────────
tool_resp = llm.invoke([
    SystemMessage(content=TOOLS_DESCRIPTION),
    HumanMessage(content=QUESTION)
])

try:
    decision = json.loads(tool_resp.content.strip())
except Exception:
    decision = {"tool": "none", "input": ""}

tool_name = decision.get("tool", "none")
tool_input = decision.get("input", "")

print(f"=== TOOL SELECTED: {tool_name} ===")
print(f"=== INPUT: {tool_input} ===\n")

# ── STEP 2: Execute the chosen tool ───────────────────────────
tool_result = ""

if tool_name == "search":
    results = search.invoke(tool_input)
    tool_result = "\n\n".join([f"Source: {r['url']}\n{r['content']}" for r in results])

elif tool_name == "calculator":
    try:
        tool_result = str(eval(tool_input, {"__builtins__": {}}, {}))
    except Exception as e:
        tool_result = f"Calculator error: {e}"

# ── STEP 3: LLM formats the final answer ──────────────────────
system_msg = "You are a helpful assistant. Answer the user's question clearly."
if tool_result:
    system_msg += f"\n\nTool output:\n{tool_result}"

final = llm.invoke([
    SystemMessage(content=system_msg),
    HumanMessage(content=QUESTION)
])

print("=== FINAL ANSWER ===")
print(final.content)
