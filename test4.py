import webbrowser
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from crewai.llms.base_llm import BaseLLM
from duckduckgo_search import DDGS
import google.generativeai as genai

# ---------------------------
# LOAD API KEY
# ---------------------------
api = open("API.txt", "r").read().strip()
genai.configure(api_key=api)

# ---------------------------
# CUSTOM GEMINI LLM (FIXED)
# ---------------------------
class GeminiLLM(BaseLLM):
    def __init__(self, model="gemini-1.5-flash"):
        super().__init__(model=model)
        self.model = model
        self.client = genai.GenerativeModel(model)

    def call(self, prompt: str, **kwargs) -> str:
        try:
            response = self.client.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"LLM Error: {e}"

    def _call(self, prompt: str, stop=None) -> str:
        return self.call(prompt)

llm = GeminiLLM()

# ---------------------------
# TOOLS (FIXED)
# ---------------------------
class InternetSearchTool(BaseTool):
    name: str = "internet_search"
    description: str = "Search the internet for latest news and information"

    def _run(self, query: str) -> str:
        try:
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(query, max_results=3)]
                return str(results)
        except Exception as e:
            return f"Search Error: {e}"


class OpenPortalTool(BaseTool):
    name: str = "open_portal"
    description: str = "Open a website in browser"

    def _run(self, url: str) -> str:
        webbrowser.open(url)
        return f"Portal opened to {url}, Boss."

# ---------------------------
# AGENTS (YOUR ORIGINAL STYLE)
# ---------------------------

# GATEKEEPER
gatekeeper = Agent(
    role='System Commander',
    goal='Route Boss requests and enforce the Read-Only Safety Protocol.',
    backstory="""You are the central intelligence of the JARVIS 4-agent crew. 
    
1. AUTOMATION: If a task is "Routine", assign Analyst + Technician.
2. SENSITIVE READ: You may access private data for briefing.
3. SENSITIVE WRITE: STRICTLY FORBIDDEN without permission.
4. PERSONALITY: Delegate final output to Butler.""",
    allow_delegation=True,
    llm=llm,
    verbose=True
)

# ANALYST
researcher = Agent(
    role='Lead Information Analyst',
    goal='Provide deep, factual, and up-to-date research.',
    backstory="""You are the eyes of JARVIS.

1. Provide detailed reports
2. Track sources
3. Only research, no execution""",
    tools=[InternetSearchTool()],
    llm=llm,
    verbose=True
)

# TECHNICIAN
executor = Agent(
    role='System Technician',
    goal='Execute commands and open portals.',
    backstory="""You are the mechanical arm of JARVIS.

1. Execute precisely
2. Never modify sensitive data without approval
3. Focus on speed and efficiency""",
    tools=[OpenPortalTool()],
    llm=llm,
    verbose=True
)

# BUTLER
refiner = Agent(
    role='The Voice of JARVIS',
    goal='Deliver a polished and witty response.',
    backstory="""You are the personality of JARVIS.

1. Speak elegantly like a British butler
2. Combine research + execution
3. Ask for permission if needed""",
    llm=llm,
    verbose=True
)

# ---------------------------
# TASKS
# ---------------------------

routing_task = Task(
    description="""Analyze the user prompt: {user_prompt}.
Determine if it is Routine or Sensitive.""",
    expected_output="Routing instructions",
    agent=gatekeeper
)

research_task = Task(
    description="Gather information based on instructions.",
    expected_output="Detailed report",
    agent=researcher,
    context=[routing_task]
)

execution_task = Task(
    description="Execute actions like opening URLs.",
    expected_output="Execution result",
    agent=executor,
    context=[routing_task]
)

refining_task = Task(
    description="Generate final JARVIS-style response.",
    expected_output="Final response",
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
# RUN
# ---------------------------
print("### JARVIS IS ONLINE ###")

prompt = input("How can I help you today, Boss?\n> ")

try:
    result = jarvis_crew.kickoff(inputs={'user_prompt': prompt})

    print("\n########################")
    print("## JARVIS FINAL REPLY ##")
    print(result)

except Exception as e:
    print("❌ ERROR:", e)