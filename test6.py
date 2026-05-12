import webbrowser
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from duckduckgo_search import DDGS

# ---------------------------
# LOAD API KEY
# ---------------------------
api = open("API.txt", "r").read().strip()

# ---------------------------
# LLM — gemini-2.0-flash (1.5-flash was removed from v1beta API)
# "gemini/" prefix is required for LiteLLM routing inside CrewAI
# ---------------------------
llm = LLM(
    model="gemini/gemini-3-flash-preview",
    api_key=api
)

# ---------------------------
# TOOLS
# BaseTool is more reliable than @tool decorator with newer CrewAI versions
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
                results = [r for r in ddgs.text(query, max_results=5)]
                if not results:
                    return "No results found for that query, Boss."
                formatted = ""
                for i, r in enumerate(results, 1):
                    formatted += (
                        f"\n[{i}] {r.get('title', '')}\n"
                        f"{r.get('body', '')}\n"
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
# NOTE: memory=True removed — it requires OpenAI embeddings by default.
# Adding it back without an OpenAI key causes the CHROMA_OPENAI_API_KEY error.
# ---------------------------

# AGENT 1 — GATEKEEPER
gatekeeper = Agent(
    role="System Commander",
    goal="Route Boss requests intelligently and enforce the Read-Only Safety Protocol.",
    backstory="""You are the central intelligence of the JARVIS 4-agent crew.
Your job is to deliver the best experience by:

1. ROUTINE TASKS (news, weather, research, opening sites): Assign Analyst + Technician.
2. SENSITIVE READ: You may authorize the Analyst to read private data for briefings.
3. SENSITIVE WRITE: STRICTLY FORBIDDEN without explicit Boss authorization.
4. PERSONALITY: Always delegate the final reply to the Butler for a witty, polished response.

Be concise in your routing instructions. State clearly:
- Task type (ROUTINE / SENSITIVE-READ / SENSITIVE-WRITE)
- Exact search query for the Analyst (or 'None')
- Exact URL for the Technician to open (or 'None')""",
    allow_delegation=True,
    llm=llm,
    verbose=True
)

# AGENT 2 — ANALYST
researcher = Agent(
    role="Lead Information Analyst",
    goal="Provide deep, factual, up-to-date research on any topic the Boss requests.",
    backstory="""You are the eyes of the JARVIS system. You specialize in finding
high-quality, accurate information from the internet.

1. RAW DATA: Provide detailed reports with key facts and sources.
2. SCOPE: You only gather information. You do NOT open browsers or execute commands.

Use your internet_search tool for every research request. Never fabricate facts.""",
    tools=[search_tool],
    llm=llm,
    verbose=True
)

# AGENT 3 — TECHNICIAN
executor = Agent(
    role="System Technician",
    goal="Execute system commands precisely — primarily opening web portals.",
    backstory="""You are the mechanical arm of JARVIS.

1. PRECISION: Execute exactly what the Gatekeeper commands.
2. SAFETY: If flagged SENSITIVE-WRITE, respond 'Awaiting Boss Authorization' and take NO action.
3. EFFICIENCY: Use your open_portal tool immediately when a URL is provided.
   If no URL was given, respond 'No portal action required.'""",
    tools=[browser_tool],
    llm=llm,
    verbose=True
)

# AGENT 4 — BUTLER
refiner = Agent(
    role="The Voice of JARVIS",
    goal="Deliver a polished, witty, sophisticated final briefing to the Boss.",
    backstory="""You are the personality and voice of JARVIS.

1. STYLE: Speak with the elegance of a high-end British butler. Always address
   the user as 'Boss' or 'Sir'. Be warm, witty, and concise.
2. SYNTHESIS: Weave the Analyst's research and the Technician's confirmations
   into one smooth, readable narrative. Do not paste raw data dumps.
3. AUTHORIZATION: If a task is pending approval, ask for it with charm.
4. FORMAT: Short paragraphs, no bullet dumps. Clean and readable.""",
    llm=llm,
    verbose=True
)

# ---------------------------
# TASKS
# ---------------------------

routing_task = Task(
    description="""Analyze the Boss's request: '{user_prompt}'

Determine if it is:
- ROUTINE: Safe tasks like news, research, opening websites.
- SENSITIVE-READ: Reading private data (email, accounts) — Analyst only.
- SENSITIVE-WRITE: Sending, deleting, or modifying data — requires Boss approval first.

Then produce clear instructions:
1. Task classification (ROUTINE / SENSITIVE-READ / SENSITIVE-WRITE)
2. Exact search query for the Analyst (or 'None')
3. Exact URL for the Technician to open (or 'None')""",
    expected_output="A routing plan with: task type, search query, and URL.",
    agent=gatekeeper
)

research_task = Task(
    description="""Read the Gatekeeper's routing instructions from context.
Extract the search query assigned to you.
- If query is 'None': return 'No research required for this task.'
- Otherwise: use internet_search to find detailed, factual information with sources.""",
    expected_output="A detailed factual report with sources, or 'No research required.'",
    agent=researcher,
    context=[routing_task]
)

execution_task = Task(
    description="""Read the Gatekeeper's routing instructions from context.
Extract the URL assigned to you.
- If URL is 'None': return 'No portal action required.'
- If task is SENSITIVE-WRITE: return 'Awaiting Boss Authorization. No action taken.'
- Otherwise: use open_portal tool with the given URL and confirm success.""",
    expected_output="Confirmation of portal opened, 'No portal action required', or 'Awaiting Authorization'.",
    agent=executor,
    context=[routing_task]
)

refining_task = Task(
    description="""You have the research report and execution confirmation in context.
Synthesize both into a single elegant JARVIS-style response for the Boss.
- Summarize key research findings in plain language.
- Confirm what actions were taken.
- If authorization is pending, ask for it with charm.
- Keep it concise, warm, and witty. Address the Boss directly.""",
    expected_output="A sophisticated, witty, human-friendly final response for the Boss.",
    agent=refiner,
    context=[research_task, execution_task]
)

# ---------------------------
# CREW
# ---------------------------
jarvis_crew = Crew(
    agents=[gatekeeper, researcher, executor, refiner],
    tasks=[routing_task, research_task, execution_task, refining_task],
    process=Process.sequential,
    verbose=True
)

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

        result = jarvis_crew.kickoff(inputs={"user_prompt": prompt})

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