from typing import Annotated,Sequence,TypedDict #Annnoted -Helps to give context ot varible (Add metadata) 
from langchain_core.messages import BaseMessage # The foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage # Passes data back to LLM after it calls a tool such as the content and the tool_call_id
from langchain_core.messages import SystemMessage # Message for providing instructions to the LLM
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END,START
from langgraph.prebuilt import ToolNode

class AgentState(TypedDict):
    messages:Annotated[Sequence[BaseMessage],add_messages]

@tool
def add(a:int,b:int):
    """THis is an Addition Fuction That adds two numbers"""
    return a+b
@tool
def multiply(a:int ,b:int):
    """THis is  Multipliciaton Funciton to Multiply Two Numbers"""
    return a*b
@tool
def subtract(a: int, b: int):
    """THis is Subtraction function to Substract Two Numbers """
    return a - b

tools=[add,subtract,multiply]

llm = ChatOllama(
     model="llama3.2", #:8b-instruct-q4_K_M",  
    temperature=0,               
).bind_tools(tools)

def first_node(State: AgentState)->AgentState:
    """THis is the first node of grpah,it sends System Instuction"""
    system_prompt = SystemMessage(content=
        "You are my AI assistant, please answer my query to the best of your ability."
    )
    response = llm.invoke([system_prompt] + State["messages"])
    return {"messages": [response]}


def should_continue(State:AgentState):
    messages=State["messages"]
    latest_message=messages[-1]
    if not latest_message.tool_calls:
        return "end"
    else:
        return "continue"
    
graph=StateGraph(AgentState)
graph.add_node("first_node",first_node)

tool_node=ToolNode(tools=tools)
graph.add_node("tools",tool_node)

graph.add_edge(START,"first_node")
graph.add_conditional_edges(
    "first_node",
    should_continue,
    {
        "continue":"tools",
        "end":END,
    },
)

graph.add_edge("tools","first_node")
app = graph.compile()


def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()


inputs = {"messages": [("user", "Add 40 + 12 and then multiply the result by 6. Also tell me a joke please.")]}
print_stream(app.stream(inputs, stream_mode="values"))