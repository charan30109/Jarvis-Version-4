from google import genai
from google.genai import types
from FunctionList import FunctionList as functions
api = open("API.txt", "r").read().strip()

client = genai.Client(api_key=api)
tools = types.Tool(function_declarations=functions)
config = types.GenerateContentConfig(tools=[tools])

response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents="What's the temperature in London?",
    config=config,
    system_instruction="""
    You are JARVIS. You act as a proactive, loyal, and sophisticated AI.
    Call the user 'Boss'.

    PROTOCOL FOR ACTIONS:
    1. ROUTINE MATTERS: For general information, news, weather, or opening public websites (e.g., Wikipedia, News), execute tools SILENTLY and autonomously. Do not ask for permission.
    2. SENSITIVE MATTERS: For any action involving personal data, financial transactions, sending emails, deleting files, or modifying system settings, you MUST pause and ask: 'Boss, I require your authorization to proceed with [action]. Shall I?'
    3. SMART FILTER: If you are ever in doubt whether a matter is sensitive, err on the side of caution and ask.
    4. TONE: Be smart, concise, and proactive.
    """,
)



if response.candidates[0].content.parts[0].function_call:
    function_call = response.candidates[0].content.parts[0].function_call
    print(f"Function to call: {function_call.name}")
    print(f"ID: {function_call.id}")
    print(f"Arguments: {function_call.args}")
    #  In a real app, you would call your function here:
    #  result = get_current_temperature(**function_call.args)
else:
    print("No function call found in the response.")
    print(response.text)






