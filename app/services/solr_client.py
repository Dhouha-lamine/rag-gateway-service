# solr_client.py — Client Solr asynchrone pour le système RAG Télécom

import os
import time
import logging
import httpx
from typing import List, Tuple

from app.models.schemas import SolrChunk

_model = None

def _get_model():
    global _model
    if _model is None:
        import os
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(
            "BAAI/bge-m3" #BAAI/bge-m3 ou sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 
        )
    return _model

# Configuration — lue depuis .env (chargé dans main.py)
SOLR_BASE_URL  = os.getenv("SOLR_BASE_URL", "http://localhost:8983")
SOLR_CORE      = os.getenv("SOLR_CORE",     "rag_chunks")
SEARCH_MODE    = os.getenv("SEARCH_MODE",   "lexical")   # "lexical" ou "hybrid"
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


# Parsing commun — Solr peut retourner certains champs comme listes
def _parse_docs(docs: list) -> List[SolrChunk]:
    chunks = []
    for doc in docs:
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
    return chunks


# Recherche BM25 (lexicale)
async def _search_lexical(query: str, top_k: int) -> Tuple[List[SolrChunk], int]:
    params = {
        "defType": "edismax",
        "qf":      "chunk_text",
        "q":       query,
        "fl":      "id,doc_id,chunk_id,chunk_size,score,chunk_text",
        "rows":    top_k,
        "wt":      "json",
    }

    logger.info(f"[Solr-lexical] Recherche : '{query[:80]}' | top_k={top_k}")
    t_start = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=SOLR_TIMEOUT) as client:
            resp = await client.get(SOLR_QUERY_URL, params=params)
    except httpx.ConnectError:
        raise SolrConnectionError(
            f"Impossible de joindre Solr sur {SOLR_BASE_URL}. "
            "Vérifie que le serveur est démarré."
        )
    except httpx.TimeoutException:
        raise SolrConnectionError(
            f"Solr n'a pas répondu dans les {SOLR_TIMEOUT}s impartis."
        )

    latence_ms = int((time.perf_counter() - t_start) * 1000)
    logger.info(f"[Solr-lexical] Réponse en {latence_ms}ms — HTTP {resp.status_code}")

    if resp.status_code != 200:
        raise SolrQueryError(f"Solr HTTP {resp.status_code} : {resp.text[:200]}")

    docs = resp.json()["response"]["docs"]
    if not docs:
        raise SolrEmptyResultError(f"Aucun chunk trouvé pour : '{query}'")

    chunks = _parse_docs(docs)
    logger.info(f"[Solr-lexical] {len(chunks)} chunks | "
                f"scores: {chunks[0].score:.4f} → {chunks[-1].score:.4f}")
    return chunks, latence_ms


# Recherche hybride (kNN sémantique + BM25)
import asyncio
import time
from typing import List, Tuple

async def _search_hybrid(query: str, top_k: int) -> Tuple[List[SolrChunk], int]:
    model = _get_model()
    # Note : Si l'encodage est lourd sur CPU, pensez à l'isoler via asyncio.to_thread
    vector = model.encode(query, normalize_embeddings=True).tolist()
    vector_str = "[" + ",".join(map(str, vector)) + "]"

    t_start = time.perf_counter()

    # 1. Préparation des paramètres pour Solr
    limit = top_k * 4
    
    bm25_params = {
        "defType": "edismax",
        "q": query,
        "qf": "chunk_text",
        "fl": "id,doc_id,chunk_id,chunk_size,chunk_text,score",
        "rows": str(limit),
        "wt": "json"
    }
    
    knn_params = {
        "q": f"{{!knn f=vector topK={limit}}}{vector_str}",
        "fl": "id,doc_id,chunk_id,chunk_size,chunk_text,score",
        "rows": str(limit),
        "wt": "json"
    }

    # 2. Exécution PARALLÈLE via HTTP POST en passant les données dans le corps (data=)
    async with httpx.AsyncClient(timeout=SOLR_TIMEOUT) as client:
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        tasks = [
            client.post(SOLR_QUERY_URL, data=bm25_params, headers=headers),
            client.post(SOLR_QUERY_URL, data=knn_params, headers=headers)
        ]
        r_bm25, r_knn = await asyncio.gather(*tasks)

    latence_ms = int((time.perf_counter() - t_start) * 1000)

    # Vérification sommaire des statuts HTTP pour intercepter rapidement un problème Solr
    r_bm25.raise_for_status()
    r_knn.raise_for_status()

    # 3. Extraction des résultats
    bm25_docs = r_bm25.json()["response"]["docs"]
    knn_docs  = r_knn.json()["response"]["docs"]

    logger.info(f"[kNN] Top chunks: {[d['id'] for d in knn_docs]}")
    logger.info(f"[BM25] Top chunks: {[d['id'] for d in bm25_docs]}")

    # 4. RRF — Reciprocal Rank Fusion
    K = 60
    rrf_scores = {}
    all_docs = {}

    for rank, doc in enumerate(bm25_docs):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (K + rank + 1)
        all_docs[doc_id] = doc

    for rank, doc in enumerate(knn_docs):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (K + rank + 1)
        all_docs[doc_id] = doc

    # 5. Trier par score RRF décroissant et prendre le top_k
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # 6. Reconstruire les documents finaux avec le score RRF calculé
    final_docs = []
    for doc_id, rrf_score in ranked:
        doc = all_docs[doc_id].copy()
        doc["score"] = rrf_score
        final_docs.append(doc)

    if not final_docs:
        raise SolrEmptyResultError(f"Aucun chunk trouvé pour : '{query}'")

    chunks = _parse_docs(final_docs)
    logger.info(f"[Solr-hybrid-RRF] {len(chunks)} chunks | latence={latence_ms}ms")
    return chunks, latence_ms



# Point d'entrée unique — routes.py appelle toujours cette fonction
async def search_chunks(query: str, top_k: int = 3) -> Tuple[List[SolrChunk], int]:
    if SEARCH_MODE == "hybrid":
        return await _search_hybrid(query, top_k)
    return await _search_lexical(query, top_k)


# Health Check
async def ping() -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(SOLR_PING_URL)
            return resp.status_code == 200 and resp.json().get("status") == "OK"
    except Exception:
        return False


# Construction du contexte LLM
def build_context(chunks: List[SolrChunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[Source {i} | score={chunk.score:.2f}]\n{chunk.chunk_text}")
    return "\n\n".join(parts)