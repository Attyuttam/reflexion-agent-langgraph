from typing import List

from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.constants import END
from langgraph.graph import MessageGraph

from graph.chains import first_responder, reviser
from graph.memory import memory
from tools.tools_executor import execute_tools

MAX_ITERATIONS = 2

def event_loop(state: List[BaseMessage]) -> str:
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state)
    num_iterations = count_tool_visits
    if num_iterations > MAX_ITERATIONS:
        return END
    return "execute_tools"


builder = MessageGraph()

builder.add_node("draft", first_responder)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", reviser)

builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")
builder.add_conditional_edges("revise", event_loop, {
    END: END,
    "execute_tools": "execute_tools",
})
builder.set_entry_point("draft")
graph = builder.compile(checkpointer=memory)

if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())