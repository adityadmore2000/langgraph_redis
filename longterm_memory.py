from langchain_ollama import OllamaEmbeddings
from langgraph.store.redis import RedisStore
from langgraph.store.base import IndexConfig

index_config: IndexConfig = {
    "dims": 768,
    "embed": OllamaEmbeddings(model="nomic-embed-text:latest"),
    "ann_index_config": {
        "vector_type": "vector",
    },
    "distance_type": "cosine",
}

REDIS_URI = "redis://localhost:6379"
redis_store = None
with RedisStore.from_conn_string(REDIS_URI, index=index_config) as _redis_store:
    _redis_store.setup()
    redis_store = _redis_store

import uuid
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.redis import RedisSaver
from langgraph.store.base import BaseStore

model = ChatOllama(model="gemma3:4b", temperature=0)

def call_model(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    namespace = ("memories", user_id)
    memories = store.search(namespace, query=str(state["messages"][-1].content))
    info = "\n".join([d.value["data"] for d in memories])
    system_msg = f"You are a helpful assistant talking to the user. User info: {info}"

    last_message = state["messages"][-1]
    if "remember" in last_message.content.lower():
        memory = "User name is Aditya"
        store.put(namespace, str(uuid.uuid4()), {"data": memory})

    response = model.invoke(
        [{"role": "system", "content": system_msg}] + state["messages"]
    )
    return {"messages": response}

builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

REDIS_URI = "redis://localhost:6379"
checkpointer = None
with RedisSaver.from_conn_string(REDIS_URI) as _checkpointer:
    _checkpointer.setup()
    checkpointer = _checkpointer

graph = builder.compile(checkpointer=checkpointer, store=redis_store)
image_bytes = graph.get_graph().draw_mermaid_png()


with open("graph_output.png", "wb") as f:
    f.write(image_bytes)

print("Graph saved as graph_output.png")

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

# --- Make LLM remember something via redis integration---
# config = {"configurable": {"thread_id": "1", "user_id": "1"}}
# input_message = {"role": "user", "content": "Hi! Remember: my name is Aditya"}
# print_stream(graph.stream({"messages": [input_message]}, config, stream_mode="values"))


# -- Recall the memory---
# config = {"configurable": {"thread_id": "2", "user_id": "1"}}
# input_message = {"role": "user", "content": "what is my name?"}
# print_stream(graph.stream({"messages": [input_message]}, config, stream_mode="values"))

