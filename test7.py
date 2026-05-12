import webbrowser
import time
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from ddgs import DDGS  # ← NEW package name

# ---------------------------
# LOAD API KEY
# ---------------------------
api = open("API.txt", "r").read().strip()

# ---------------------------
# LLM — Groq Free Tier Optimized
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
            ddgs = DDGS()  # ← No 'with' context manager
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
            print(f"\n🔍 [Search Tool] Query: '{query}' → {len(results)} results found")  # debug
            return formatted
        except Exception as e:
            print(f"\n❌ [Search Tool] Error: {e}")  # debug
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
            print(f"\n🌐 [Portal Tool] Opened: {url}")  # debug
            return f"Portal successfully opened to {url}, Boss."
        except Exception as e:
            return f"Failed to open portal: {e}"


search_tool  = InternetSearchTool()
browser_tool = OpenPortalTool()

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
    5. you have authority to open anything like a website or app as you wish u dont require user permission for that u only require permision if u are uploading data or changed data
    6. if boss is speaking casually and he did not ask for any task then always return none to query and url""",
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
    verbose=True  # ← Keep True so you can see if it's actually searching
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
    4. if there is no need to open any portal, webpage, app, etcc then just return no need to open anything""",
    tools=[browser_tool],
    llm=llm,
    verbose=True  # ← Keep True to confirm browser actions
)

refiner = Agent(
    role="The Voice of JARVIS",
    goal="Synthesize all inputs into a sophisticated, witty, and loyal briefing for the Boss.",
    backstory="""You are the personality and interface of the system. 
    
    1. STYLE: You speak with the elegance of a high-end British butler. You always address the user as 'Boss' or 'Sir'.
    2. SYNTHESIS: You take raw facts from the Researcher and technical confirmations from the Executor and weave them into a smooth narrative.
    3. AUTONOMY: If the Gatekeeper has flagged a task as 'Sensitive', you must present the current progress and ask for authorization with professional charm.
    4. make sure to deliver comapct and to the point make sure to explain every key details in a small paragraph """,
    llm=llm,
    verbose=False
)

# ---------------------------
# TASKS
# ---------------------------

routing_task = Task(
    description="""Classify this request: '{user_prompt}'
Output exactly 3 lines:
TYPE: <ROUTINE|SENSITIVE-READ|SENSITIVE-WRITE>
QUERY: <specific search query or None>
URL: <full https:// url or None>
if boss is speaking casually and he did not ask for any task then always return none to query and url"""
,
    expected_output="Exactly three lines: TYPE, QUERY, URL.",
    agent=gatekeeper
)

research_task = Task(
    description="""Look at the routing output in your context and find the QUERY line.
Extract the value after 'QUERY:'.
- If that value is 'None': then return ur own answer to boss'
- If it is anything else: call internet_search with that exact query string.
  Then return a clear summary of what you found, including the source URLs.
YOU MUST CALL THE TOOL. Do not skip it.""",
    expected_output="A factual 3-5 sentence summary with source URLs, or 'No research required.'",
    agent=researcher,
    context=[routing_task]
)

execution_task = Task(
    description="""Look at the routing output in your context and find the TYPE and URL lines.
- If TYPE is SENSITIVE-WRITE: return 'Awaiting Boss Authorization. No action taken.'
- If URL value is 'None': return 'No portal action required.'
- Otherwise: call open_portal with the exact URL and return the confirmation.""",
    expected_output="Portal confirmation, 'No portal action required', or authorization message.",
    agent=executor,
    context=[routing_task]
)

refining_task = Task(
    description="""You have two reports in your context:
1. Research findings from the analyst
2. Portal action confirmation from the technician

Write a 2-3 paragraph JARVIS butler-style reply for the Boss.
IMPORTANT: You MUST include the actual news findings from the research report.
Do NOT invent or hallucinate information.
Be witty, warm, and concise. Address them as Boss.""",
    expected_output="A witty butler-style summary that includes real research findings and action confirmations.",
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
    max_rpm=10,
    verbose=True
)

# ---------------------------
# RETRY HELPER
# ---------------------------
def run_with_retry(prompt: str, retries: int = 3, wait: int = 15):
    for attempt in range(retries):
        try:
            return jarvis_crew.kickoff(inputs={"user_prompt": prompt})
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