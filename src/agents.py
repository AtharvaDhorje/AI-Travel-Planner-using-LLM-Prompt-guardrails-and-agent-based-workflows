"""
Agent-based orchestration for the dataset-backed travel planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import pandas as pd

from src.model import ItineraryModel
from src.rag import TravelRAG
from src.utils import build_strict_prompt, postprocess_output, sanitize_user_query


@dataclass
class AgentState:
    """Keeps shared objects across agents."""

    rag_engine: TravelRAG
    model: ItineraryModel
    details_df: pd.DataFrame


def budget_agent(details_df: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Filter destinations based on user budget (total_cost <= budget)."""
    if budget <= 0 or details_df.empty or "total_cost" not in details_df.columns:
        return pd.DataFrame(columns=details_df.columns.tolist())

    filtered = details_df[details_df["total_cost"] <= budget].copy()
    return filtered.sort_values(by="total_cost", ascending=True)


def retrieval_agent(
    rag_engine: TravelRAG,
    query: str,
    top_k: int = 3,
    allowed_destinations: Optional[Iterable[str]] = None,
    max_total_cost: Optional[float] = None,
) -> List[Dict]:
    """Retrieve relevant context documents using FAISS, respecting budget constraints."""
    return rag_engine.retrieve(
        query=query,
        top_k=top_k,
        allowed_destinations=allowed_destinations,
        max_total_cost=max_total_cost,
    )


def itinerary_agent(
    query: str,
    context_results: List[Dict],
    model: ItineraryModel,
    budget: float,
) -> str:
    """Generate a structured travel itinerary from query and retrieved context."""
    context_docs = [item["document"] for item in context_results]
    prompt = build_strict_prompt(
        user_query=query,
        context_docs=context_docs,
        budget=budget,
    )
    raw_output = model.generate(prompt=prompt)
    return postprocess_output(raw_output)


def run_travel_planner(
    state: AgentState,
    user_query: str,
    budget: float,
    top_k: int = 3,
) -> Dict:
    """
    Main orchestrator:
    1) Input guardrail validation
    2) Budget filtering (Budget Agent)
    3) Budget-constrained semantic retrieval (Retrieval Agent)
    4) Strict structured itinerary generation (Itinerary Agent)
    """
    cleaned_query = sanitize_user_query(user_query)
    if not cleaned_query:
        return {"error": "Travel query is empty. Please describe your desired trip."}

    if budget <= 0:
        return {"error": "Budget must be greater than 0."}

    budget_filtered = budget_agent(state.details_df, budget)
    if budget_filtered.empty:
        return {
            "error": (
                "No indexed destinations match this budget limit. "
                "Please increase your budget and try again."
            )
        }

    allowed_destinations = (
        budget_filtered["Destination"].astype(str).tolist()
        if "Destination" in budget_filtered.columns
        else None
    )

    retrieval_results = retrieval_agent(
        state.rag_engine,
        cleaned_query,
        top_k=top_k,
        allowed_destinations=allowed_destinations,
        max_total_cost=budget,
    )
    if not retrieval_results:
        return {
            "error": (
                "No relevant travel context matched your query within the specified budget. "
                "Try broadening your preferences or increasing your budget."
            )
        }

    itinerary = itinerary_agent(
        query=cleaned_query,
        context_results=retrieval_results,
        model=state.model,
        budget=budget,
    )

    return {
        "itinerary": itinerary,
        "retrieved_context": retrieval_results,
        "matching_destinations_count": int(budget_filtered.shape[0]),
    }
