"""
Agent-based orchestration for the travel planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from src.model import ItineraryModel
from src.rag import TravelRAG
from src.utils import build_strict_prompt, postprocess_output


@dataclass
class AgentState:
    """Keeps shared objects across agents."""

    rag_engine: TravelRAG
    model: ItineraryModel
    details_df: pd.DataFrame


def budget_agent(details_df: pd.DataFrame, budget: float) -> pd.DataFrame:
    """
    Filter destinations based on user budget.
    """
    if budget <= 0:
        return pd.DataFrame(columns=details_df.columns.tolist())

    filtered = details_df[details_df["total_cost"] <= budget].copy()
    return filtered.sort_values(by="total_cost", ascending=True)


def retrieval_agent(rag_engine: TravelRAG, query: str, top_k: int = 3) -> List[Dict]:
    """
    Retrieve relevant context documents using FAISS.
    """
    return rag_engine.retrieve(query=query, top_k=top_k)


def itinerary_agent(
    query: str,
    context_results: List[Dict],
    model: ItineraryModel,
    study_hours: float,
) -> str:
    """
    Generate itinerary from query and retrieved context.
    """
    context_docs = [item["document"] for item in context_results]
    prompt = build_strict_prompt(
        user_query=query,
        context_docs=context_docs,
        study_hours=study_hours,
    )
    raw_output = model.generate(prompt=prompt)
    return postprocess_output(raw_output)


def run_travel_planner(state: AgentState, user_query: str, study_hours: float, top_k: int = 3) -> Dict:
    """
    Main orchestrator:
    1) Budget filtering
    2) Retrieval
    3) Itinerary generation
    """
    if not user_query or not user_query.strip():
        return {"error": "Study query is empty. Please enter the AI/ML topic you want to learn."}

    if study_hours <= 0:
        return {"error": "Study time must be greater than 0 hours."}

    budget_filtered = budget_agent(state.details_df, study_hours)
    if budget_filtered.empty:
        return {
            "error": (
                "No indexed resources match this study-time limit. "
                "Please increase your available study hours."
            )
        }

    retrieval_results = retrieval_agent(state.rag_engine, user_query, top_k=top_k)
    if not retrieval_results:
        return {
            "error": (
                "No relevant AI/ML context found for this query. "
                "Try a more specific algorithm, model, or focus area."
            )
        }

    itinerary = itinerary_agent(
        query=user_query,
        context_results=retrieval_results,
        model=state.model,
        study_hours=study_hours,
    )

    return {
        "itinerary": itinerary,
        "retrieved_context": retrieval_results,
        "relevant_resources_count": int(budget_filtered.shape[0]),
    }
