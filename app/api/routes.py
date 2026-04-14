#routes.py — Orchestrateur des routes API du système RAG Télécom

import json
import logging
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.models.schemas import AskRequest, HealthResponse , SSESourcesMessage, SSEErrorMessage
from app.services.solr_client import search_chunks, ping as solr_ping
from app.services.solr_client import SolrConnectionError, SolrQueryError, SolrEmptyResultError
from app.services.llm_stream  import stream_answer, reformulate_query, ping as llama_ping

logger = logging.getLogger(__name__)

router = APIRouter()



# Utilitaire SSE — formate un dict Python en ligne SSE valide
def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# POST /ask — Route principale de streaming SSE
@router.post("/ask")
async def ask(request: AskRequest):

    async def event_generator():
        #Générateur interne — produit le flux SSE complet pour une requête.

        # Reformulation (si on a opté la solution de traduction)
        if request.reformulate:
            logger.info(f"[Route /ask] Reformulation activée pour : '{request.question[:60]}'")
            question_finale = await reformulate_query(request.question)
        else:
            question_finale = request.question

        # Étape 1 : Recherche Solr 
        try:
            chunks, latence_solr_ms = await search_chunks(
                query=question_finale,
                top_k=request.top_k
            )

        except SolrConnectionError as e:
            logger.error(f"[Route /ask] Solr injoignable : {e}")
            yield _sse(SSEErrorMessage(message="Solr est injoignable. Vérifie qu'il est démarré sur le port 8983.").model_dump())
            return

        except SolrQueryError as e:
            logger.error(f"[Route /ask] Erreur requête Solr : {e}")
            yield _sse(SSEErrorMessage(message="Erreur lors de la recherche documentaire.").model_dump())
            return

        except SolrEmptyResultError:
            logger.warning(f"[Route /ask] Aucun chunk trouvé pour : '{question_finale}'")
            yield _sse(SSEErrorMessage(message="Aucun document pertinent trouvé pour cette question.").model_dump())
            return

        # Étape 2 : Envoi immédiat des sources 
        # React peut afficher les badges de sources pendant que le LLM réfléchit
        yield _sse(SSESourcesMessage(data=chunks, latence_solr_ms=latence_solr_ms,).model_dump())
        logger.info(f"[Route /ask] Sources envoyées ({len(chunks)} chunks, {latence_solr_ms}ms)")

        # Étape 3 : Streaming LLM token par token 
        async for event in stream_answer(question=question_finale, chunks=chunks):
            yield _sse(event)

    # StreamingResponse gère le flux SSE — les en-têtes sont critiques
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",   # Désactive le buffer nginx si présent
            "Access-Control-Allow-Origin": "*",    # CORS pour React en dev
        }
    )


# GET /health — État des services
@router.get("/health", response_model=HealthResponse)
async def health():
    #Vérifie que Solr et llama-server sont opérationnels.
    #Affiché dans l'indicateur de statut de l'interface React.
    import asyncio
    solr_ok, llama_ok = await asyncio.gather(solr_ping(), llama_ping())
    # Les deux pings sont lancés en parallèle pour aller plus vite

    status = "ok" if (solr_ok and llama_ok) else "degraded"

    logger.info(f"[Route /health] solr={'online' if solr_ok else 'offline'} | "
                f"llama={'online' if llama_ok else 'offline'}")

    return HealthResponse(
        status=status,
        solr="online"         if solr_ok  else "offline",
        llama_server="online" if llama_ok else "offline",
    )