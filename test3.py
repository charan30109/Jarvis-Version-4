from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from duckduckgo_search import DDGS
import webbrowser

# ---------------------------
# LOAD API KEY SAFELY
# ---------------------------
try:
    with open("API.txt", "r") as f:
        api = f.read().strip()
except:
    raise Exception("❌ API.txt file missing or invalid")

# ---------------------------
# INITIALIZE LLM (GEMINI)
# ---------------------------
llm = LLM(
    model="gemini/gemini-pro",
    api_key=api
)

# ---------------------------
# TOOLS (Pydantic v2 FIXED)
# ---------------------------

class InternetSearchTool(BaseTool):
    name: str = "internet_search"
    description: str = "Search the internet for latest information"

    def _run(self, query: str) -> str:
        try:
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(query, max_results=3)]
                return str(results)
        except Exception as e:
            return f"Search Error: {e}"


class OpenPortalTool(BaseTool):
    name: str = "open_portal"
    description: str = "Open a website in the browser"

    def _run(self, url: str) -> str:
        try:
            webbrowser.open(url)
            return f"✅ Opened {url}"
        except Exception as e:
            return f"Browser Error: {e}"

# ---------------------------
# AGENTS
# ---------------------------

gatekeeper = Agent(
    role='System Commander',
    goal='Route user requests and decide execution flow.',
    backstory='Central controller deciding whether tasks are routine or sensitive.',
    allow_delegation=True,
    llm=llm,
    verbose=True
)

researcher = Agent(
    role='Information Analyst',
    goal='Find accurate and updated information.',
    backstory='Expert in extracting useful data from the internet.',
    tools=[InternetSearchTool()],
    llm=llm,
    verbose=True
)

executor = Agent(
    role='System Technician',
    goal='Execute commands like opening websites.',
    backstory='Handles technical execution tasks safely.',
    tools=[OpenPortalTool()],
    llm=llm,
    verbose=True
)

refiner = Agent(
    role='JARVIS Voice',
    goal='Deliver final polished response.',
    backstory='Elegant assistant who presents responses clearly.',
    llm=llm,
    verbose=True
)

# ---------------------------
# TASKS
# ---------------------------

routing_task = Task(
    description="""
Analyze user input: {user_prompt}
Decide:
- Routine → allow research + execution
- Sensitive → do NOT execute, only describe
""",
    expected_output="Clear instructions for next agents",
    agent=gatekeeper
)

research_task = Task(
    description="Perform research based on routing instructions.",
    expected_output="Detailed factual information",
    agent=researcher,
    context=[routing_task]
)

execution_task = Task(
    description="Execute allowed actions like opening URLs.",
    expected_output="Execution confirmation or skip",
    agent=executor,
    context=[routing_task]
)

refining_task = Task(
    description="Combine all outputs into final response.",
    expected_output="Clean, polished answer",
    agent=refiner,
    context=[research_task, execution_task]
)

# ---------------------------
# CREW SETUP
# ---------------------------

jarvis_crew = Crew(
    agents=[gatekeeper, researcher, executor, refiner],
    tasks=[routing_task, research_task, execution_task, refining_task],
    process=Process.sequential,
    verbose=True
)

# ---------------------------
# RUN SYSTEM
# ---------------------------

print("🤖 JARVIS IS ONLINE")

user_input = input("How can I help you, Boss?\n> ")

try:
    result = jarvis_crew.kickoff(inputs={"user_prompt": user_input})

    print("\n========================")
    print("🤖 JARVIS RESPONSE:")
    print("========================\n")
    print(result)

except Exception as e:
    print("\n❌ ERROR OCCURRED:")
    print(e)