#llm_stream.py — Générateur de tokens asynchrone pour le système RAG Télécom

import os
import re
import json
import time
import logging
import httpx
from typing import AsyncGenerator, List

from app.services.solr_client import build_context
from app.models.schemas import SolrChunk, SSETokenMessage, SSEDoneMessage, SSEErrorMessage

# Configuration — lue depuis .env (chargé dans main.py)
LLAMA_URL         = os.getenv("LLAMA_URL",         "http://localhost:8080/completion")
LLAMA_HEALTH_URL  = os.getenv("LLAMA_HEALTH_URL",  "http://localhost:8080/health")
TEMPERATURE       = float(os.getenv("TEMPERATURE",       "0.3"))
N_PREDICT         = int(os.getenv("N_PREDICT",           "800"))
N_PREDICT_REFORM  = int(os.getenv("N_PREDICT_REFORM",    "80"))
LLAMA_TIMEOUT     = float(os.getenv("LLAMA_TIMEOUT",     "500.0"))
CONTEXT_MAX_CHARS = int(os.getenv("CONTEXT_MAX_CHARS",   "12000"))

STOP_TOKENS = ["<|im_end|>", "<|im_start|>"]

logger = logging.getLogger(__name__)

# Nettoyage 
#maintenant on va pas l'utiliser dans la réponse final mais on va le laisser peut etre on va l'utiliser si le modele hallucine
def clean_answer(answer: str) -> str:
    answer = re.sub(r"\[\d+\]", "", answer)
    answer = re.sub(r"\s+", " ", answer)

    stop_words = [
        "Cordialement", "Note", "Sources",
        "Dans le contexte", "Si vous avez besoin", "En résumé"
    ]
    for w in stop_words:
        answer = answer.split(w)[0]

    return answer.strip()


# Prompts — format ChatML Qwen2.5
def _build_answer_prompt(question: str, context: str) -> str:
    system_prompt = (
        "Tu es un expert en réseaux télécom.\n"
        "Tu dois répondre en te basant STRICTEMENT sur le contexte fourni.\n\n"
        "Règles :\n"
        "- Utilise uniquement les informations présentes dans le contexte.\n"
        "- Tu peux reformuler, résumer ou combiner plusieurs parties du contexte.\n"
        "- Si l'information est partielle ou implicite, déduis une réponse raisonnable SANS inventer.\n"
        "- Ne jamais ajouter d'informations externes.\n"
        "- Réponse courte, claire et technique.\n\n"
        "IMPORTANT :\n"
        "- Si une réponse partielle existe → réponds avec ce qui est disponible.\n"
        "- Réponds 'Information non trouvée dans le contexte.' UNIQUEMENT si aucune information utile n'est présente."
    )

    user_prompt = (
        f"Contexte:\n{context}\n\n"
        f"Question: {question}\n"
        "Réponse:"
    )

    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# Reformulation — peut etre utilisé en traduisant la requete du dialect au fr 
async def reformulate_query(query: str) -> str:
    # maintenant vide
    return query.lower()


# Générateur de streaming
async def stream_answer(question: str, chunks: List[SolrChunk]) -> AsyncGenerator[dict, None]:
    """
    Séquence de yield :
      {"type": "token",       "data": "Bonjour"}        × N
      {"type": "done",        "total_tokens": 87, ...}
      {"type": "full_answer", "data": "<réponse nettoyée>"}
    """
    context = build_context(chunks)
    context = context[:CONTEXT_MAX_CHARS]    

    prompt  = _build_answer_prompt(question, context)

    payload = {
        "prompt":      prompt,
        "n_predict":   N_PREDICT,
        "temperature": TEMPERATURE,
        "stop":        STOP_TOKENS,
        "stream":      True,
    }

    logger.info(f"[LLM] Démarrage streaming pour : '{question[:60]}'")

    t_start       = time.perf_counter()
    first_token   = True
    ttft_ms       = None
    total_tokens  = 0
    full_response = ""

    try:
        async with httpx.AsyncClient(timeout=LLAMA_TIMEOUT) as client:
            async with client.stream("POST", LLAMA_URL, json=payload) as resp:

                if resp.status_code != 200:
                    yield SSEErrorMessage(message=f"llama-server HTTP {resp.status_code}").model_dump()
                    return

                async for line in resp.aiter_lines():

                    if not line.strip():
                        continue

                    if line.startswith("data: "):
                        line = line[6:]

                    try:
                        chunk_data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    token_text = chunk_data.get("content", "")

                    if first_token and token_text:
                        ttft_ms     = int((time.perf_counter() - t_start) * 1000)
                        first_token = False
                        logger.info(f"[LLM] TTFT = {ttft_ms}ms")

                    if token_text:
                        total_tokens  += 1
                        full_response += token_text
                        yield SSETokenMessage(data=token_text).model_dump()

                    if chunk_data.get("stop", False):
                        generation_ms  = int((time.perf_counter() - t_start) * 1000)
                        tokens_per_sec = round(
                            total_tokens / (generation_ms / 1000), 1
                        ) if generation_ms > 0 else 0

                        logger.info(
                            f"[LLM] Terminé — {total_tokens} tokens | "
                            f"{generation_ms}ms | {tokens_per_sec} tok/s"
                        )

                        yield SSEDoneMessage(
                            total_tokens=total_tokens,
                            generation_ms=generation_ms,
                            ttft_ms=ttft_ms,
                            tokens_per_sec=tokens_per_sec,
                        ).model_dump()

                        # Réponse final (peut etre nettoyée) 
                        yield {"type": "full_answer", "data": full_response}
                        return

    except httpx.ConnectError:
        logger.error("[LLM] llama-server injoignable")
        yield SSEErrorMessage(message="llama-server n'est pas démarré.").model_dump()
    except httpx.TimeoutException:
        logger.error(f"[LLM] Timeout après {LLAMA_TIMEOUT}s")
        yield SSEErrorMessage(message=f"Le modèle n'a pas répondu dans les {int(LLAMA_TIMEOUT)}s impartis.").model_dump()
    except Exception as e:
        logger.error(f"[LLM] Erreur inattendue : {e}")
        yield SSEErrorMessage(message=f"Erreur lors de la génération : {str(e)}").model_dump()


# Health Check
async def ping() -> bool:
    #Vérifie que llama-server est joignable.
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(LLAMA_HEALTH_URL)
            return resp.status_code == 200
    except Exception:
        return False
