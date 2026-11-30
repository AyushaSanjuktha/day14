import os
from dotenv import load_dotenv
from google import genai, types
load_dotenv()
client = genai.Client(api_key=os.getenv("AI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 5
def check_ticket(ticket_id):
    tickets = {"T-101": "open", "T-102": "closed"}
    return tickets.get(ticket_id, "Ticket not found")
tools = [types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="check_ticket",description="Check ticket status",
        parameters={"type": "OBJECT", "properties": {"ticket_id": {"type": "STRING"}},"required": ["ticket_id"]})])]
def run_agent(question):
    messages = [question]
    for step in range(1, MAX_STEPS + 1):
        response = client.models.generate_content(model=MODEL,contents=messages,config=types.GenerateContentConfig(tools=tools))
        messages.append(response.candidates[0].content)
        if not response.function_calls:
            print("Final Answer:", response.text)
            return
        for call in response.function_calls:
            print("Action:", call.name, call.args)
            result = check_ticket(**call.args)
            print("Observation:", result)
            messages.append(types.Content(
                role="user",parts=[types.Part.from_function_response(name=call.name,response={"result": result})]))
    print("Maximum steps reached")
run_agent("Check the status of T-101 and T-999")