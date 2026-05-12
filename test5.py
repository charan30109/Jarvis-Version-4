import os
import webbrowser
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from duckduckgo_search import DDGS

# ================================
# SET API KEY
# ================================
os.environ["OPENAI_API_KEY"] = "sk-no-key-needed"  # dummy (CrewAI requires it)

# ================================
# TOOLS
# ================================

class InternetSearchTool(BaseTool):
    name: str = "internet_search"
    description: str = "Search internet for latest info"

    def _run(self, query: str) -> str:
        try:
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(query, max_results=3)]
            return str(results)
        except Exception as e:
            return f"Error: {e}"


class OpenPortalTool(BaseTool):
    name: str = "open_portal"
    description: str = "Open website in browser"

    def _run(self, url: str) -> str:
        webbrowser.open(url)
        return f"Opened {url}"


search_tool = InternetSearchTool()
portal_tool = OpenPortalTool()

# ================================
# AGENTS
# ================================

gatekeeper = Agent(
    role="System Commander",
    goal="Route tasks safely",
    backstory="You control task flow and safety.",
    verbose=True,
    allow_delegation=True
)

researcher = Agent(
    role="Information Analyst",
    goal="Find latest info",
    backstory="You search internet and give facts.",
    tools=[search_tool],
    verbose=True
)

executor = Agent(
    role="Technician",
    goal="Execute commands",
    backstory="You open websites and perform actions.",
    tools=[portal_tool],
    verbose=True
)

refiner = Agent(
    role="JARVIS Voice",
    goal="Give final polished output",
    backstory="You summarize everything nicely.",
    verbose=True
)

# ================================
# TASKS
# ================================

routing_task = Task(
    description="Analyze: {user_prompt}",
    expected_output="Routing decision",
    agent=gatekeeper
)

research_task = Task(
    description="Get latest info",
    expected_output="Detailed report",
    agent=researcher,
    context=[routing_task]
)

execution_task = Task(
    description="Open relevant website",
    expected_output="Execution confirmation",
    agent=executor,
    context=[routing_task]
)

refining_task = Task(
    description="Generate final response",
    expected_output="Final output",
    agent=refiner,
    context=[research_task, execution_task]
)

# ================================
# CREW
# ================================

crew = Crew(
    agents=[gatekeeper, researcher, executor, refiner],
    tasks=[routing_task, research_task, execution_task, refining_task],
    process=Process.sequential,
    verbose=True
)

# ================================
# RUN
# ================================

print("🤖 JARVIS ONLINE")

prompt = input("How can I help you?\n> ")

result = crew.kickoff(inputs={"user_prompt": prompt})

print("\n====================")
print(result)