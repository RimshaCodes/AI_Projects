from typing import TypedDict
# allow to create a graph around a particular state schema
from langgraph.graph import StateGraph, START


class Eassy(TypedDict):
    topic: str
    content: str | None
    score: float | None


def write_eassy(eassy: Eassy):
    return {
        'content': f"the essay is about {eassy['topic']}"
    }


def score_eassy(eassy: Eassy):
    return {
        'score': 10
    }


builder = StateGraph(Eassy)

builder.add_node(write_eassy)
builder.add_node(score_eassy)

builder.add_edge(START, 'write_eassy')
builder.add_edge('write_eassy', 'score_eassy')

graph = builder.compile()

state = graph.invoke({
    'topic': "Programming",
    'Content': None,
    'score': None
})

print(state)
