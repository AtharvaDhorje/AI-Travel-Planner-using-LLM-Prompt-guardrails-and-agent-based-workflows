"""
RAG pipeline using sentence-transformers + FAISS (for local dataset mode).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def _safe_field(row: pd.Series, column: str, default: object) -> object:
    """Return a non-null field value from a pandas Series, falling back on NaN/None."""
    if column not in row.index:
        return default
    val = row[column]
    if pd.isna(val):
        return default
    if isinstance(val, str) and not val.strip():
        return default
    return val


class TravelRAG:
    """Builds and queries a FAISS index for travel destination context."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.embedder = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatL2 | None = None
        self.documents: List[str] = []
        self.metadata: List[Dict] = []

    @staticmethod
    def build_documents(
        tourism_df: pd.DataFrame, details_df: pd.DataFrame
    ) -> Tuple[List[str], List[Dict]]:
        """
        Convert dataframe rows into plain text documents for retrieval.
        Deduplicates tourism rows per location before left-joining to avoid row multiplication.
        """
        merged = details_df.copy()
        merged["Destination_clean"] = (
            merged["Destination"].astype(str).str.split(",").str[0].str.strip().str.lower()
        )

        tourism_tmp = tourism_df.copy()
        tourism_tmp["Location_clean"] = (
            tourism_tmp["Location"].astype(str).str.lower().str.strip()
        )
        # Keep the highest-rated entry per location so the left merge stays 1-to-1.
        if "Rating" in tourism_tmp.columns:
            tourism_tmp = tourism_tmp.sort_values(by="Rating", ascending=False)
        tourism_tmp = tourism_tmp.drop_duplicates(subset=["Location_clean"], keep="first")

        merged = merged.merge(
            tourism_tmp,
            left_on="Destination_clean",
            right_on="Location_clean",
            how="left",
        )

        docs: List[str] = []
        meta: List[Dict] = []

        for _, row in merged.iterrows():
            destination = str(_safe_field(row, "Destination", "Unknown"))
            location = str(_safe_field(row, "Location", destination))
            country = str(_safe_field(row, "Country", "Unknown"))
            category = str(_safe_field(row, "Category", "General"))
            visitors = _safe_field(row, "Visitors", "Unknown")
            rating = _safe_field(row, "Rating", "Unknown")
            acc_cost = _safe_field(row, "Accommodation cost", "Unknown")
            trans_cost = _safe_field(row, "Transportation cost", "Unknown")
            total_cost = _safe_field(row, "total_cost", "Unknown")

            doc = (
                f"Destination: {destination}. "
                f"Location: {location}, Country: {country}. "
                f"Category: {category}. "
                f"Visitors: {visitors}. Rating: {rating}. "
                f"Accommodation cost: {acc_cost}. "
                f"Transportation cost: {trans_cost}. "
                f"Total estimated base cost: {total_cost}."
            )
            docs.append(doc)
            meta.append(
                {
                    "destination": destination,
                    "location": location,
                    "country": country,
                    "category": category,
                    "rating": rating,
                    "total_cost": total_cost,
                }
            )

        return docs, meta

    def fit(self, documents: List[str], metadata: List[Dict]) -> None:
        """Embed documents and create FAISS index."""
        if not documents:
            raise ValueError("No documents available to build the FAISS index.")
        if len(documents) != len(metadata):
            raise ValueError("documents and metadata must have the same length.")

        vectors = self.embedder.encode(documents, convert_to_numpy=True)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors)

        self.documents = list(documents)
        self.metadata = list(metadata)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        allowed_destinations: Optional[Iterable[str]] = None,
        max_total_cost: Optional[float] = None,
    ) -> List[Dict]:
        """
        Retrieve top-k relevant documents for a user query, optionally constrained
        to budget-eligible destinations.
        """
        if self.index is None or not self.documents:
            return []

        if not query or not query.strip():
            return []

        k = max(1, min(int(top_k), len(self.documents)))
        allowed_set = (
            {str(d).strip().lower() for d in allowed_destinations}
            if allowed_destinations is not None
            else None
        )

        # Search the full index when post-filtering so we still return up to k valid matches.
        search_k = len(self.documents) if (allowed_set is not None or max_total_cost is not None) else k

        query_vec = np.asarray(
            self.embedder.encode([query], convert_to_numpy=True), dtype=np.float32
        )
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        distances, indices = self.index.search(query_vec, search_k)

        results: List[Dict] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            item_meta = self.metadata[idx]

            if allowed_set is not None:
                dest_key = str(item_meta.get("destination", "")).strip().lower()
                if dest_key not in allowed_set:
                    continue

            if max_total_cost is not None:
                cost_val = item_meta.get("total_cost")
                try:
                    if float(cost_val) > float(max_total_cost):
                        continue
                except (TypeError, ValueError):
                    continue

            results.append(
                {
                    "document": self.documents[idx],
                    "metadata": item_meta,
                    "distance": float(dist),
                }
            )
            if len(results) >= k:
                break

        return results
