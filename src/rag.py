"""
RAG pipeline using sentence-transformers + FAISS.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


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
        """
        merged = details_df.copy()
        merged["Destination_clean"] = (
            merged["Destination"].astype(str).str.split(",").str[0].str.strip().str.lower()
        )

        tourism_tmp = tourism_df.copy()
        tourism_tmp["Location_clean"] = tourism_tmp["Location"].astype(str).str.lower().str.strip()

        merged = merged.merge(
            tourism_tmp,
            left_on="Destination_clean",
            right_on="Location_clean",
            how="left",
        )

        docs: List[str] = []
        meta: List[Dict] = []

        for _, row in merged.iterrows():
            location = row.get("Location", row.get("Destination", "Unknown"))
            country = row.get("Country", "Unknown")
            category = row.get("Category", "General")
            visitors = row.get("Visitors", "Unknown")
            rating = row.get("Rating", "Unknown")
            acc_cost = row.get("Accommodation cost", "Unknown")
            trans_cost = row.get("Transportation cost", "Unknown")
            total_cost = row.get("total_cost", "Unknown")
            destination = row.get("Destination", "Unknown")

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

        vectors = self.embedder.encode(documents, convert_to_numpy=True)
        vectors = vectors.astype(np.float32)

        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors)

        self.documents = documents
        self.metadata = metadata

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve top-k relevant documents for a user query.
        """
        if self.index is None or not self.documents:
            return []

        if not query or not query.strip():
            return []

        query_vec = self.embedder.encode([query], convert_to_numpy=True).astype(np.float32)
        distances, indices = self.index.search(query_vec, top_k)

        results: List[Dict] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                {
                    "document": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "distance": float(dist),
                }
            )

        return results
