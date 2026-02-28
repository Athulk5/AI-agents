from typing import TypedDict, List, Union
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END



class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]



llm = ChatOllama(
    model="llama3:8b-instruct-q4_K_M",
    temperature=0.1,     
    num_predict=100,     
)


MAX_MESSAGES = 4   



def process(state: AgentState) -> AgentState:
    recent_messages = state["messages"][-MAX_MESSAGES:]

    print("\nAI: ", end="", flush=True)

    chunks = []

    for chunk in llm.stream(recent_messages):
        if not chunk.content:
            continue
        print(chunk.content, end="", flush=True)
        chunks.append(chunk.content)

    print("\n")

    state["messages"].append(
        AIMessage(content="".join(chunks))
    )
    return state



graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()



conversation_history: List[Union[HumanMessage, AIMessage]] = []

while True:
    user_input = input("You: ")

    if user_input == "exit":
        break

    conversation_history.append(HumanMessage(content=user_input))

    result = agent.invoke({"messages": conversation_history})
    conversation_history = result["messages"]