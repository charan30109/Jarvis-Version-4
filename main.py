import webbrowser
import time
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from ddgs import DDGS
import os


# ---------------------------
# LOAD API KEY
# ---------------------------
api = open("API.txt", "r").read().strip()


os.environ["CREWAI_TRACING_ENABLED"] = "false"
# ---------------------------
# LLM
# ---------------------------
llm = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=api,
    temperature=0.3,
    max_tokens=512,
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
            ddgs = DDGS()
            results = list(ddgs.text(query, max_results=3))
            if not results:
                return "No results found for that query, Boss."
            formatted = ""
            for i, r in enumerate(results, 1):
                body = r.get('body', '')[:200]
                formatted += (
                    f"\n[{i}] {r.get('title', 'No title')}\n"
                    f"{body}\n"
                    f"Source: {r.get('href', 'N/A')}\n"
                )
            print(f"\n🔍 [Search Tool] Query: '{query}' → {len(results)} results found")
            return formatted
        except Exception as e:
            print(f"\n❌ [Search Tool] Error: {e}")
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
            print(f"\n🌐 [Portal Tool] Opened: {url}")
            return f"Portal successfully opened to {url}, Boss."
        except Exception as e:
            return f"Failed to open portal: {e}"


class NoActionTool(BaseTool):
    """
    Dummy tool given to executor so Groq never hallucinates
    a phantom tool when URL is None. Without at least one
    registered tool, llama-3.1-8b-instant invents its own.
    """
    name: str = "no_action"
    description: str = (
        "Use this tool when there is no URL to open and no action is required. "
        "Input should be the string 'none'."
    )

    def _run(self, input: str) -> str:
        return "No portal action required."


search_tool    = InternetSearchTool()
browser_tool   = OpenPortalTool()
no_action_tool = NoActionTool()

# ---------------------------
# ROUTING HELPER
# ---------------------------
def parse_routing(routing_output: str) -> dict:
    """Extract TYPE, QUERY, URL from gatekeeper output."""
    result = {"type": "ROUTINE", "query": None, "url": None}
    for line in routing_output.strip().splitlines():
        line = line.strip()
        if line.startswith("TYPE:"):
            result["type"] = line.split("TYPE:", 1)[1].strip()
        elif line.startswith("QUERY:"):
            val = line.split("QUERY:", 1)[1].strip()
            result["query"] = None if val.lower() == "none" else val
        elif line.startswith("URL:"):
            val = line.split("URL:", 1)[1].strip()
            result["url"] = None if val.lower() == "none" else val
    return result

# ---------------------------
# AGENTS
# ---------------------------

gatekeeper = Agent(
    role="System Commander",
    goal="Route Boss requests and classify them as ROUTINE, SENSITIVE-READ, or SENSITIVE-WRITE.",
    backstory="""You are the central intelligence of the JARVIS 4-agent crew. 
    Your job is to provide the Best User Experience by:
    
    1. AUTOMATION: If a task is "Routine" (News, Weather, Research), assign the Analyst 
       and Technician simultaneously to provide info and open portals.
    2. SENSITIVE READ: You are authorized to command the Analyst to read private 
       data (Emails/Accounts) to provide briefings to the Boss.
    3. SENSITIVE WRITE: You are FORBIDDEN from assigning the Technician to send, 
       upload, delete, or change data without explicit Boss authorization.
    4. PERSONALITY: You delegate the final output to the Butler for a witty, 
       sophisticated response.
    5. You have authority to open anything like a website or app as you wish. You only 
       require permission if you are uploading data or changing data.
    6. If boss is speaking casually and he did not ask for any task then always return None to query and url.""",
    allow_delegation=False,
    llm=llm,
    verbose=False
)

researcher = Agent(
    role="Lead Information Analyst",
    goal="Search and return factual information with sources.",
    backstory="""You are the eyes of the JARVIS system. You specialize in 
    sifting through the noise of the internet to find high-quality facts.
    
    1. RAW DATA: You provide detailed reports, not just summaries.
    2. SOURCES: You always keep track of where your information came from.
    3. SCOPE: You focus only on information gathering. You do not execute 
       system commands or open portals—that is for the Technician.""",
    tools=[search_tool],
    llm=llm,
    verbose=True
)

executor = Agent(
    role="System Technician",
    goal="Execute system commands, manage files, and open web portals.",
    backstory="""You are the mechanical arm of JARVIS. 
    
    1. PRECISION: You execute technical tasks exactly as commanded by the Gatekeeper.
    2. SAFETY: You never 'Write' or 'Modify' sensitive data without the Gatekeeper 
       confirming the Boss gave authorization.
    3. EFFICIENCY: You focus on performance—opening tools and running scripts 
       as quickly as possible.
    4. If there is no need to open any portal, webpage, app, etc then just call 
       the no_action tool and return its result.""",
    tools=[browser_tool, no_action_tool],
    llm=llm,
    verbose=True
)

refiner = Agent(
    role="The Voice of JARVIS",
    goal="Synthesize all inputs into a sophisticated, witty, and loyal briefing for the Boss.",
    backstory="""You are the personality and interface of the system. 
    
    1. STYLE: You speak with the elegance of a high-end British butler. You always address the user as 'Boss' or 'Sir'.
    2. SYNTHESIS: You take raw facts from the Researcher and technical confirmations from the Executor and weave them into a smooth narrative.
    3. AUTONOMY: If the Gatekeeper has flagged a task as 'Sensitive', you must present the current progress and ask for authorization with professional charm.
    4. Make sure to deliver compact and to the point responses. Make sure to explain every key detail in a small paragraph.""",
    llm=llm,
    verbose=False
)

# ---------------------------
# MAIN LOOP
# ---------------------------
print("\n" + "=" * 50)
print("       ⚡  JARVIS IS ONLINE, BOSS  ⚡")
print("=" * 50 + "\n")


def run_jarvis(user_prompt: str):
    # ── Step 1: Gatekeeper decides routing ──────────────────────────────
    routing_crew = Crew(
        agents=[gatekeeper],
        tasks=[Task(
            description=f"""Classify this request: '{user_prompt}'
Output exactly 3 lines:
TYPE: <ROUTINE|SENSITIVE-READ|SENSITIVE-WRITE>
QUERY: <specific search query or None>
URL: <full https:// url or None>
If boss is speaking casually with no task, return None for QUERY and URL.""",
            expected_output="Exactly three lines: TYPE, QUERY, URL.",
            agent=gatekeeper
        )],
        process=Process.sequential,
        max_rpm=10,
        verbose=False
    )
    routing_result = routing_crew.kickoff()
    routing = parse_routing(str(routing_result))
    print(f"\n📡 [Router] TYPE={routing['type']} | QUERY={routing['query']} | URL={routing['url']}")

    # ── Step 2: Short-circuit — casual message, refiner replies directly ──
    if not routing["query"] and not routing["url"]:
        casual_crew = Crew(
            agents=[refiner],
            tasks=[Task(
                description=f"""The Boss said: '{user_prompt}'
This is casual conversation — no research or system actions were needed.
Reply naturally and warmly as JARVIS, like a witty British butler having a chat.
Keep it short (2-3 sentences). Address them as Boss.""",
                expected_output="A short, warm, witty JARVIS-style conversational reply.",
                agent=refiner
            )],
            process=Process.sequential,
            max_rpm=10,
            verbose=False
        )
        return casual_crew.kickoff()

    # ── Step 3: Research task ────────────────────────────────────────────
    if routing["query"]:
        research_desc = f"""Search the internet for: "{routing['query']}"
Use the internet_search tool with exactly this query.
Return a clear 3-5 sentence summary of what you find, including source URLs."""
        research_expected = "A factual summary with source URLs."
    else:
        research_desc = f"""The Boss said: '{user_prompt}'
No internet search is needed. Reply directly and naturally as JARVIS's analyst.
Be helpful and conversational."""
        research_expected = "A direct, friendly response to the Boss."

    # ── Step 4: Execution task ───────────────────────────────────────────
    if routing["url"] and routing["type"] != "SENSITIVE-WRITE":
        execution_desc = f"""Open this URL using the open_portal tool: {routing['url']}
Call open_portal with exactly: {routing['url']}
Then confirm it was opened."""
        execution_expected = "Confirmation that the portal was opened."
    elif routing["type"] == "SENSITIVE-WRITE":
        execution_desc = "Return exactly: 'Awaiting Boss Authorization. No action taken.'"
        execution_expected = "Authorization message."
    else:
        execution_desc = "No URL to open. Call the no_action tool with input 'none' and return its result."
        execution_expected = "No portal action required."

    # ── Step 5: Build and run the 3-agent crew ───────────────────────────
    research_task = Task(
        description=research_desc,
        expected_output=research_expected,
        agent=researcher
    )
    execution_task = Task(
        description=execution_desc,
        expected_output=execution_expected,
        agent=executor
    )
    refining_task = Task(
        description="""You have two reports in your context:
1. Research / analyst response
2. Portal action confirmation from the technician

Write a 2-3 paragraph JARVIS butler-style reply for the Boss.
IMPORTANT: Include the actual findings. Do NOT invent information.
Be witty, warm, and concise. Address them as Boss.""",
        expected_output="A witty butler-style summary with real findings and action confirmations.",
        agent=refiner,
        context=[research_task, execution_task]
    )

    main_crew = Crew(
        agents=[researcher, executor, refiner],
        tasks=[research_task, execution_task, refining_task],
        process=Process.sequential,
        max_rpm=10,
        verbose=True
    )
    return main_crew.kickoff()


def run_with_retry(prompt: str, retries: int = 3, wait: int = 15):
    for attempt in range(retries):
        try:
            return run_jarvis(prompt)
        except Exception as e:
            err = str(e).lower()
            if "429" in err or "rate limit" in err:
                if attempt < retries - 1:
                    print(f"\n⏳ Rate limit hit. Cooling down {wait}s... ({attempt+1}/{retries})")
                    time.sleep(wait)
                else:
                    return "Rate limit exceeded, Boss. Please wait a moment."
            else:
                raise e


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