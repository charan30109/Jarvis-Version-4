import webbrowser
import time
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from duckduckgo_search import DDGS

# ---------------------------
# LOAD API KEY
# ---------------------------
api = open("API.txt", "r").read().strip()

# ---------------------------
# LLM — Groq Free Tier Optimized
# Free limits: ~30 req/min, 6000 tokens/min for llama3-8b
# Using 8B for speed + staying within free quota
# ---------------------------
llm = LLM(
    model="groq/llama-3.1-8b-instant",  # Fastest, most quota-friendly
    api_key=api,
    temperature=0.3,              # Lower = more deterministic, fewer retries needed
    max_tokens=512,               # Cap output tokens to save quota
)

# ---------------------------
# TOOLS
# ---------------------------
class InternetSearchTool(BaseTool):
    name: str = "internet_search"
    description: str = (
        "Search the internet for the latest news and information on any topic. "
        "Input should be a plain search query string."
    )

    def _run(self, query: str) -> str:
        try:
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(query, max_results=3)]  # 5→3 to keep context short
                if not results:
                    return "No results found for that query, Boss."
                formatted = ""
                for i, r in enumerate(results, 1):
                    # Truncate body to 200 chars to save tokens
                    body = r.get('body', '')[:200]
                    formatted += (
                        f"\n[{i}] {r.get('title', '')}\n"
                        f"{body}\n"
                        f"Source: {r.get('href', '')}\n"
                    )
                return formatted
        except Exception as e:
            return f"Search failed: {e}"


class OpenPortalTool(BaseTool):
    name: str = "open_portal"
    description: str = (
        "Opens a website URL in the user's default browser. "
        "Input must be a valid full URL including https://"
    )

    def _run(self, url: str) -> str:
        try:
            webbrowser.open(url)
            return f"Portal successfully opened to {url}, Boss."
        except Exception as e:
            return f"Failed to open portal: {e}"


search_tool  = InternetSearchTool()
browser_tool = OpenPortalTool()

# ---------------------------
# AGENTS
# Backstories kept SHORT — long prompts burn tokens fast on free tier
# ---------------------------

gatekeeper = Agent(
    role="System Commander",
    goal="Route Boss requests and classify them as ROUTINE, SENSITIVE-READ, or SENSITIVE-WRITE.",
    backstory="""You are JARVIS's central router. Be extremely concise.
For every request output exactly 3 lines:
TYPE: ROUTINE | SENSITIVE-READ | SENSITIVE-WRITE
QUERY: <search query or None>
URL: <full url or None>
Nothing else.""",
    allow_delegation=False,  # Delegation = extra LLM calls, disabled to save quota
    llm=llm,
    verbose=False             # verbose=False reduces console noise and slight overhead
)

researcher = Agent(
    role="Lead Information Analyst",
    goal="Search and return factual information with sources. Be concise.",
    backstory="""You find information using internet_search. 
Return a brief 3-5 sentence summary with sources.
If no search query was given, reply: 'No research required.'
Never fabricate facts.""",
    tools=[search_tool],
    llm=llm,
    verbose=False
)

executor = Agent(
    role="System Technician",
    goal="Open URLs using open_portal tool. Be brief.",
    backstory="""Open the URL given to you using open_portal.
If URL is None: reply 'No portal action required.'
If SENSITIVE-WRITE: reply 'Awaiting Boss Authorization.'
One sentence confirmations only.""",
    tools=[browser_tool],
    llm=llm,
    verbose=False
)

refiner = Agent(
    role="The Voice of JARVIS",
    goal="Deliver a short, witty, butler-style summary to the Boss.",
    backstory="""You are JARVIS's voice. Speak like a witty British butler.
Address the user as 'Boss'. Write 2-3 short paragraphs max.
Summarize research and confirm actions. Be charming but brief.""",
    llm=llm,
    verbose=False
)

# ---------------------------
# TASKS
# Descriptions kept minimal — every word costs tokens
# ---------------------------

routing_task = Task(
    description="""Classify this request: '{user_prompt}'
Output exactly:
TYPE: <ROUTINE|SENSITIVE-READ|SENSITIVE-WRITE>
QUERY: <search query or None>
URL: <url or None>""",
    expected_output="Three lines: TYPE, QUERY, URL.",
    agent=gatekeeper
)

research_task = Task(
    description="""From context, extract the QUERY line.
If QUERY is None: return 'No research required.'
Otherwise: use internet_search and return a brief factual summary with sources.""",
    expected_output="Brief research summary with sources, or 'No research required.'",
    agent=researcher,
    context=[routing_task]
)

execution_task = Task(
    description="""From context, extract the URL and TYPE lines.
If TYPE is SENSITIVE-WRITE: return 'Awaiting Boss Authorization.'
If URL is None: return 'No portal action required.'
Otherwise: use open_portal with the URL and confirm.""",
    expected_output="One sentence: portal confirmation, 'No portal action required', or authorization message.",
    agent=executor,
    context=[routing_task]
)

refining_task = Task(
    description="""Using the research and execution results from context,
write a 2-3 paragraph JARVIS butler-style reply for the Boss.
Be witty, warm, and concise. Address them as Boss.""",
    expected_output="Short witty butler-style summary for the Boss.",
    agent=refiner,
    context=[research_task, execution_task]
)

# ---------------------------
# CREW — rate limited for free tier
# ---------------------------
jarvis_crew = Crew(
    agents=[gatekeeper, researcher, executor, refiner],
    tasks=[routing_task, research_task, execution_task, refining_task],
    process=Process.sequential,
    max_rpm=8,       # Max requests per minute — keeps you under Groq free limits
    verbose=False
)

# ---------------------------
# RETRY HELPER — handles Groq 429 rate limit errors gracefully
# ---------------------------
def run_with_retry(prompt: str, retries: int = 3, wait: int = 15):
    for attempt in range(retries):
        try:
            return jarvis_crew.kickoff(inputs={"user_prompt": prompt})
        except Exception as e:
            err = str(e).lower()
            if "429" in err or "rate limit" in err:
                if attempt < retries - 1:
                    print(f"\n⏳ Groq rate limit hit. Cooling down for {wait}s... (attempt {attempt+1}/{retries})")
                    time.sleep(wait)
                else:
                    return "Rate limit exceeded, Boss. Please wait a moment before your next request."
            else:
                raise e

# ---------------------------
# MAIN LOOP
# ---------------------------
print("\n" + "=" * 50)
print("       ⚡  JARVIS IS ONLINE, BOSS  ⚡")
print("=" * 50 + "\n")

while True:
    try:
        prompt = input("How can I help you today, Boss?\n> ").strip()
        if not prompt:
            continue
        if prompt.lower() in ("exit", "quit", "bye", "shutdown"):
            print("\nJARVIS: Shutting down gracefully. Good day, Boss. 🎩")
            break

        result = run_with_retry(prompt)

        print("\n" + "=" * 50)
        print("        🎩  JARVIS FINAL REPLY")
        print("=" * 50)
        print(result)
        print("=" * 50 + "\n")

    except KeyboardInterrupt:
        print("\n\nJARVIS: Emergency shutdown initiated. Farewell, Boss.")
        break
    except Exception as e:
        print(f"\n❌ JARVIS encountered an error: {e}\n")