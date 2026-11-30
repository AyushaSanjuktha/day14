import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
load_dotenv()
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("AI_API_KEY"))
@tool
def check_ticket(ticket_id: str):
    """Check the status of a helpdesk ticket."""
    tickets = {"T-101": "open", "T-102": "closed"}
    return tickets.get(ticket_id, "Ticket not found")
tools = [check_ticket]
llm = llm.bind_tools(tools)
def chatbot(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}
builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
graph = builder.compile()
result = graph.invoke(
    {"messages": [("user", "Check the status of T-101 and T-999")]},
    config={"recursion_limit": 10})
print("\nFinal Answer:")
print(result["messages"][-1].content)