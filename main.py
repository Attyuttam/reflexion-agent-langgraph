from langchain_core.messages import HumanMessage, AIMessage

from config.reflexion_agent_config import thread_config
from graph.builder import graph

# def stream_graph_updates(user_input: str):
#     final_message = None
#     for event in graph.stream([HumanMessage(content=user_input)],thread_config,stream_mode="values"):
#         for value in event:
#             message = value.content
#             if message:
#                 last_msg = message
#                 # Use attribute access instead of dict indexing
#                 if isinstance(last_msg,AIMessage) and isinstance(last_msg.content, str):
#                     final_message = last_msg.content
#     if final_message:
#         print("Assistant:", final_message)


if __name__ == '__main__':
    print("Hello Reflexion Agent!")
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        #stream_graph_updates(user_input)
        res = graph.invoke(user_input, thread_config)
        print(res[-1].tool_calls[0]["args"]["answer"])
        #print(res)