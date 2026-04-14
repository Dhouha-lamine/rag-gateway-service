#solr_client.py — Client Solr asynchrone pour le système RAG Télécom

import os
import time
import logging
import httpx
from typing import List, Tuple

from app.models.schemas import SolrChunk


# Configuration — lue depuis .env (chargé dans main.py)
SOLR_BASE_URL  = os.getenv("SOLR_BASE_URL", "http://localhost:8983")
SOLR_CORE      = os.getenv("SOLR_CORE", "rag_chunks")
SOLR_QUERY_URL = f"{SOLR_BASE_URL}/solr/{SOLR_CORE}/select"
SOLR_PING_URL  = f"{SOLR_BASE_URL}/solr/{SOLR_CORE}/admin/ping"
SOLR_TIMEOUT   = 10.0

logger = logging.getLogger(__name__)

# Exceptions typées
class SolrConnectionError(Exception):
    pass

class SolrQueryError(Exception):
    pass

class SolrEmptyResultError(Exception):
    pass


# Recherche BM25 asynchrone
async def search_chunks(query: str, top_k: int = 5) -> Tuple[List[SolrChunk], int]:
    #Interroge Solr en mode asynchrone et retourne les chunks les plus pertinents.Retourne:Tuple : (liste de SolrChunk, latence en ms)
    
    params = {
        "defType": "edismax",
        "qf":      "chunk_text",
        "q":       query,
        "fl":      "id,doc_id,chunk_id,chunk_size,score,chunk_text",
        "rows":    top_k,
        "wt":      "json",
    }

    logger.info(f"[Solr] Recherche : '{query[:80]}' | top_k={top_k}")
    t_start = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=SOLR_TIMEOUT) as client:
            resp = await client.get(SOLR_QUERY_URL, params=params)

    except httpx.ConnectError:
        raise SolrConnectionError(
            f"Impossible de joindre Solr sur {SOLR_BASE_URL}.Vérifie que le serveur est démarré."
        )
    except httpx.TimeoutException:
        raise SolrConnectionError(
            f"Solr n'a pas répondu dans les {SOLR_TIMEOUT}s impartis."
        )

    latence_ms = int((time.perf_counter() - t_start) * 1000)
    logger.info(f"[Solr] Réponse en {latence_ms}ms — HTTP {resp.status_code}")

    if resp.status_code != 200:
        raise SolrQueryError(
            f"Solr HTTP {resp.status_code} : {resp.text[:200]}"
        )

    docs = resp.json()["response"]["docs"]

    if not docs:
        raise SolrEmptyResultError(f"Aucun chunk trouvé pour : '{query}'")

    chunks: List[SolrChunk] = []
    for doc in docs:
        # Solr peut retourner ces champs comme listes selon la config du schéma
        chunk_text = doc.get("chunk_text", "")
        if isinstance(chunk_text, list):
            chunk_text = chunk_text[0]

        chunk_id = doc.get("chunk_id")
        if isinstance(chunk_id, list):
            chunk_id = chunk_id[0]

        chunk_size = doc.get("chunk_size")
        if isinstance(chunk_size, list):
            chunk_size = chunk_size[0]

        doc_id = doc.get("doc_id")
        if isinstance(doc_id, list):
            doc_id = doc_id[0]

        chunks.append(SolrChunk(
            id=doc.get("id", ""),
            doc_id=doc_id,
            chunk_id=chunk_id,
            chunk_size=chunk_size,
            score=doc.get("score", 0.0),
            chunk_text=chunk_text,
        ))

    logger.info(f"[Solr] {len(chunks)} chunks | "
                f"scores: {chunks[0].score:.4f} → {chunks[-1].score:.4f}")

    return chunks, latence_ms


# Health Check
async def ping() -> bool:
    #Vérifie que Solr est joignable et que le core répond.
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(SOLR_PING_URL)
            return resp.status_code == 200 and resp.json().get("status") == "OK"
    except Exception:
        return False


# Construction du contexte LLM
def build_context(chunks: List[SolrChunk]) -> str:
    #Formate les chunks Solr en bloc de contexte pour le prompt LLM.
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[Source {i} | score={chunk.score:.2f}]\n{chunk.chunk_text}")
    return "\n\n".join(parts)