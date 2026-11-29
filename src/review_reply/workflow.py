from typing import Literal, TypedDict
from typing_extensions import NotRequired
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the review.")


class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"]
    tone: Literal["angry", "frustrated", "disappointed", "calm"]
    urgency: Literal["low", "medium", "high"]


class ReviewState(TypedDict):
    review: str
    sentiment: NotRequired[Literal["positive", "negative"]]
    diagnosis: NotRequired[dict]
    response: NotRequired[str]


def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
    return "positive_response" if state["sentiment"] == "positive" else "run_diagnosis"


def build_workflow(model_name="qwen2.5:3b", base_url="http://localhost:11434", *, model=None):
    if model is None:
        model = ChatOllama(model=model_name, base_url=base_url, temperature=0)
    sentiment_model = model.with_structured_output(SentimentSchema)
    diagnosis_model = model.with_structured_output(DiagnosisSchema)

    def find_sentiment(state: ReviewState):
        result = sentiment_model.invoke(f"Classify the sentiment of this customer review as positive or negative.\nReview: {state['review']}")
        return {"sentiment": result.sentiment}

    def positive_response(state: ReviewState):
        result = model.invoke(f"Write a warm, concise thank-you reply to this customer review.\nReview: {state['review']}")
        return {"response": result.content}

    def run_diagnosis(state: ReviewState):
        result = diagnosis_model.invoke(f"Diagnose this negative review. Infer issue type, tone, and urgency.\nReview: {state['review']}")
        return {"diagnosis": result.model_dump()}

    def negative_response(state: ReviewState):
        result = model.invoke(f"Write a concise, empathetic customer support reply. Suggest only reasonable next steps; do not claim actions have been taken or promise refunds.\nReview: {state['review']}\nDiagnosis: {state['diagnosis']}")
        return {"response": result.content}

    graph = StateGraph(ReviewState)
    graph.add_node("find_sentiment", find_sentiment)
    graph.add_node("positive_response", positive_response)
    graph.add_node("run_diagnosis", run_diagnosis)
    graph.add_node("negative_response", negative_response)
    graph.add_edge(START, "find_sentiment")
    graph.add_conditional_edges("find_sentiment", check_sentiment)
    graph.add_edge("positive_response", END)
    graph.add_edge("run_diagnosis", "negative_response")
    graph.add_edge("negative_response", END)
    return graph.compile()
