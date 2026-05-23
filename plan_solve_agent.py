# ============================================================
# Plan-and-Solve Agent
# Flow: Break question into steps → Execute each → Final Answer
# ============================================================
# !pip install langchain langchain-openai

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# ── API Keys ─────────────────────────────────────────────────
NVIDIA_API_KEY = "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"

# ── Your Question ─────────────────────────────────────────────
# Pick any one question below (uncomment it) or write your own:

QUESTION = "How does a neural network learn? Explain from scratch."

# QUESTION = "How does the internet work, from typing a URL to seeing a webpage?"
# QUESTION = "How would you build a mobile app from idea to launch?"
# QUESTION = "Explain how vaccines work and why herd immunity matters."
# QUESTION = "How do search engines like Google index and rank websites?"
# QUESTION = "How does a stock market work? Explain for a beginner."

#─────────────────────────────────────────────────────────────

llm = ChatOpenAI(
    api_key=NVIDIA_API_KEY,
    base_url="https://integrate.api.nvidia.com/v1",
    model="meta/llama-3.3-70b-instruct",
    temperature=0.3
)

# ── STEP 1: PLAN — LLM breaks the question into steps ─────────
plan_resp = llm.invoke([
    SystemMessage(content=(
        "You are a planning agent. Break the user's question into a numbered list "
        "of 3 to 5 clear sub-steps needed to answer it fully. "
        "Reply ONLY with the numbered list. No extra text."
    )),
    HumanMessage(content=QUESTION)
])

plan = plan_resp.content.strip()
steps = [line.strip() for line in plan.split("\n") if line.strip() and line.strip()[0].isdigit()]

print("=== PLAN ===")
for s in steps:
    print(s)

# ── STEP 2: SOLVE — Execute each step one by one ──────────────
step_results = []
for step in steps:
    print(f"\n=== SOLVING: {step} ===")
    resp = llm.invoke([
        SystemMessage(content="You are a helpful assistant. Answer this specific sub-question briefly and clearly."),
        HumanMessage(content=step)
    ])
    result = resp.content.strip()
    step_results.append(f"{step}\n{result}")
    print(result)

# ── STEP 3: COMBINE — Final synthesized answer ────────────────
combined_context = "\n\n".join(step_results)

final = llm.invoke([
    SystemMessage(content=(
        "You are a helpful assistant. Using the sub-answers below, write a single "
        "clear and concise final answer to the user's original question.\n\n"
        f"Sub-answers:\n{combined_context}"
    )),
    HumanMessage(content=QUESTION)
])

print("\n=== FINAL ANSWER ===")
print(final.content)
