import logging
import re
from typing import Any, Dict, List

from services.azure_openai import AzureOpenAIService
from vector_extraction.db import get_db_collection

logger = logging.getLogger(__name__)

# Initialize dependencies at module level or pass them in. 
# We'll instantiate AzureOpenAIService here to keep the API simple.
_llm = None
def _get_llm():
    global _llm
    if _llm is None:
        _llm = AzureOpenAIService()
    return _llm

def hybrid_search(query: str, top_k: int = 5, rrf_k: int = 60, min_score: float = 0.01) -> List[Dict[str, Any]]:
    """
    Performs a hybrid search (Vector + Keyword) and combines results using RRF.
    """
    try:
        collection = get_db_collection()
    except Exception as e:
        logger.error("Failed to connect to Cosmos DB for search: %s", e)
        return []

    llm = _get_llm()

    # 1. Vector Search
    try:
        query_embedding = llm.get_embedding(query, dimensions=1536)
        vector_pipeline = [
            {
                "$search": {
                    "cosmosSearch": {
                        "vector": query_embedding,
                        "path": "embedding",
                        "k": top_k * 2  # fetch more for RRF pool
                    }
                }
            },
            {
                "$project": {
                    "embedding": 0  # exclude embedding from results
                }
            }
        ]
        vector_results = list(collection.aggregate(vector_pipeline))
    except Exception as e:
        logger.error("Vector search failed: %s", e)
        vector_results = []

    # 2. Text Search (using regex for keyword matching)
    try:
        # Create a simple regex pattern from the query (split by spaces)
        keywords = [re.escape(word) for word in query.split() if len(word) > 2]
        if keywords:
            regex_pattern = "|".join(keywords)
            text_results = list(collection.find(
                {"text": {"$regex": regex_pattern, "$options": "i"}},
                {"embedding": 0}
            ).limit(top_k * 2))
        else:
            text_results = []
    except Exception as e:
        logger.error("Text search failed: %s", e)
        text_results = []

    # 3. Reciprocal Rank Fusion (RRF)
    scores = {}
    chunks = {}

    # Process vector results
    for rank, doc in enumerate(vector_results, start=1):
        doc_id = str(doc["_id"])
        if doc_id not in scores:
            scores[doc_id] = 0
            chunks[doc_id] = doc
        scores[doc_id] += 1.0 / (rrf_k + rank)

    # Process text results
    for rank, doc in enumerate(text_results, start=1):
        doc_id = str(doc["_id"])
        if doc_id not in scores:
            scores[doc_id] = 0
            chunks[doc_id] = doc
        scores[doc_id] += 1.0 / (rrf_k + rank)

    # 4. Filter by minimum threshold, sort, and select top K
    sorted_docs = sorted(
        [(doc_id, score) for doc_id, score in scores.items() if score >= min_score],
        key=lambda x: x[1],
        reverse=True
    )

    top_chunks = [chunks[doc_id] for doc_id, score in sorted_docs[:top_k]]
    logger.info("Hybrid search retrieved %d chunks (above threshold %s).", len(top_chunks), min_score)
    return top_chunks
