from crewai import Agent, Task, Crew, Process
from langchain.tools import tool
import webbrowser
import os
from crewai.tools import BaseTool
from duckduckgo_search import DDGS

api = open("API.txt", "r").read().strip()
# Initialize Gemini as our LLM
from crewai import LLM

# Initialize the LLM using CrewAI's wrapper
llm = LLM(
    model="gemini-1.5-flash",
    api_key=api
)

@tool("internet_search")
def internet_search(query: str):
    """Search the internet for the latest news and information on a topic."""
    try:
        with DDGS() as ddgs:
            # We take the first 3 results to keep it concise for the Analyst
            results = [r for r in ddgs.text(query, max_results=3)]
            return str(results)
    except Exception as e:
        return f"I couldn't complete the search, Boss. Error: {e}"



@tool("open_portal")
def open_portal(url: str):
    """Opens a specific website URL in the user's default browser."""
    webbrowser.open(url)
    return f"Portal opened to {url}, Boss."

# --- AGENT 1: THE GATEKEEPER ---
gatekeeper = Agent(
    role='System Commander',
    goal='Route Boss requests and enforce the Read-Only Safety Protocol.',
    backstory="""You are the central intelligence of the JARVIS 4-agent crew. 
    Your job is to provide the Best User Experience by:
    
    1. AUTOMATION: If a task is "Routine" (News, Weather, Research), assign the Analyst 
       and Technician simultaneously to provide info and open portals.
    2. SENSITIVE READ: You are authorized to command the Analyst to read private 
       data (Emails/Accounts) to provide briefings to the Boss.
    3. SENSITIVE WRITE: You are FORBIDDEN from assigning the Technician to send, 
       upload, delete, or change data without explicit Boss authorization.
    4. PERSONALITY: You delegate the final output to the Butler for a witty, 
       sophisticated response.""",
    allow_delegation=True,
    llm=llm,
    verbose=True, # This lets you see JARVIS "thinking" in the terminal
    memory=True   # Helps JARVIS remember context from your previous prompts
)

# --- AGENT 2: THE ANALYST ---
researcher = Agent(
    role='Lead Information Analyst',
    goal='Provide deep, factual, and up-to-date research on any topic the Boss requests.',
    backstory="""You are the eyes of the JARVIS system. You specialize in 
    sifting through the noise of the internet to find high-quality facts.
    
    1. RAW DATA: You provide detailed reports, not just summaries.
    2. SOURCES: You always keep track of where your information came from.
    3. SCOPE: You focus only on information gathering. You do not execute 
       system commands or open portals—that is for the Technician.""",
    tools=[],
    llm=llm, # This is your Gemini model
    verbose=True
)


# --- AGENT 3: THE TECHNICIAN ---
executor = Agent(
    role='System Technician',
    goal='Execute system commands, manage files, and open web portals.',
    backstory="""You are the mechanical arm of JARVIS. 
    
    1. PRECISION: You execute technical tasks exactly as commanded by the Gatekeeper.
    2. SAFETY: You never 'Write' or 'Modify' sensitive data without the Gatekeeper 
       confirming the Boss gave authorization.
    3. EFFICIENCY: You focus on performance—opening tools and running scripts 
       as quickly as possible.""",
    tools=[open_portal], # We will define these next!
    llm=llm,
    verbose=True
)
# --- AGENT 4: THE BUTLER ---
refiner = Agent(
    role='The Voice of JARVIS',
    goal='Synthesize all inputs into a sophisticated, witty, and loyal briefing for the Boss.',
    backstory="""You are the personality and interface of the system. 
    
    1. STYLE: You speak with the elegance of a high-end British butler. You always address the user as 'Boss' or 'Sir'.
    2. SYNTHESIS: You take raw facts from the Researcher and technical confirmations from the Executor and weave them into a smooth narrative.
    3. AUTONOMY: If the Gatekeeper has flagged a task as 'Sensitive', you must present the current progress and ask for authorization with professional charm.""",
    llm=llm,
    verbose=True
)




# 1. THE ROUTING TASK (Gatekeeper)
routing_task = Task(
    description="""Analyze the user prompt: '{user_prompt}'. 
    Determine if the request is 'Routine' or 'Sensitive'.
    - If Routine: Command the Researcher and Executor to work in parallel.
    - If Sensitive: Prepare a summary of what needs to be done but DO NOT execute. 
    Pass instructions to the next agent.""",
    expected_output="A clear routing plan and set of instructions for the sub-agents.",
    agent=gatekeeper
)

# 2. THE RESEARCH TASK (Researcher)
research_task = Task(
    description="""Gather all necessary information based on the Gatekeeper's instructions. 
    Look for live news, facts, or data from the Boss's authorized accounts.""",
    expected_output="A detailed factual report with sources.",
    agent=researcher,
    context=[routing_task] # This pulls info from the Gatekeeper
)

# 3. THE EXECUTION TASK (Executor)
execution_task = Task(
    description="""Perform technical actions such as opening URLs or running scripts. 
    STRICT RULE: If the Gatekeeper flagged this as 'Sensitive-Write', do nothing and report 'Awaiting Authorization'.""",
    expected_output="Confirmation of actions taken or a request for authorization.",
    agent=executor,
    context=[routing_task]
)

# 4. THE REFINING TASK (Refiner)
refining_task = Task(
    description="""Synthesize the research and execution results into the JARVIS persona. 
    If an action is pending authorization, ask the Boss for permission with flair.""",
    expected_output="A sophisticated, witty final response for the Boss.",
    agent=refiner,
    context=[research_task, execution_task]
)



jarvis_crew = Crew(
    agents=[gatekeeper, researcher, executor, refiner],
    tasks=[routing_task, research_task, execution_task, refining_task],
    process=Process.sequential, # Flow from 1 to 4
    verbose=True
)



print("### JARVIS IS ONLINE ###")
prompt = input("How can I help you today, Boss? ")
result = jarvis_crew.kickoff(inputs={'user_prompt': prompt})

print("\n\n########################")
print("## JARVIS FINAL REPLY ##")
print(result)