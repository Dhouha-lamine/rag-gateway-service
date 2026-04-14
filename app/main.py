#main.py — Point d'entrée du serveur RAG Gateway

import os
import logging
from dotenv import load_dotenv

# Chargement du .env — une seule fois pour tout le projet 
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router


# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# CORS — lu depuis .env
_cors_raw     = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000")
CORS_ORIGINS  = [origin.strip() for origin in _cors_raw.split(",")]


# Application FastAPI
app = FastAPI(
    title="RAG Gateway — Télécom",
    description="API de questions-réponses sur corpus télécom (Solr BM25 + Qwen2.5)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router)

# Route racine
@app.get("/")
async def root():
    return {
        "status":  "online",
        "message": "RAG Gateway opérationnel — POST /ask pour poser une question",
        "docs":    "http://localhost:8000/docs"
    }
