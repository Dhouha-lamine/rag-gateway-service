#schemas.py — Contrats de données du système RAG Télécom

from pydantic import BaseModel, Field
from typing import List, Optional



#ENTRÉE — Ce que le Frontend envoie à l'API
#Requête envoyée par React vers POST /ask
class AskRequest(BaseModel):
    question: str = Field(
        ...,                          # Champ obligatoire
        min_length=3,                 
        max_length=500,               
        description="La question posée par l'utilisateur en langage naturel"
    )
    top_k: int = Field(
        default=1,
        ge=1,                         # Minimum 1 chunk
        le=10,                        # Maximum 10 chunks
        description="Nombre de chunks Solr à récupérer"
    )
    reformulate: bool = Field(
        default=False,                # Désactivé par défaut
        description="Activer la reformulation LLM de la question avant Solr"
    )



#DONNÉES SOLR — Structure d'un chunk retourné par search_solr.py
class SolrChunk(BaseModel):
    id: str = Field(
        description="Identifiant unique du chunk dans Solr (ex: 'ftth_pon_architecture.pdf#chunk_1')"
    )
    doc_id: Optional[str] = Field(
        default=None,
        description="Nom du document source (ex: 'ftth_pon_architecture_orange_engineering_2008.pdf')"
    )
    chunk_id: Optional[int] = Field(
        default=None,
        description="Numéro du chunk dans le document"
    )
    chunk_size: Optional[int] = Field(
        default=None,
        description="Nombre de mots dans ce chunk"
    )
    score: float = Field(
        description="Score de pertinence BM25 calculé par Solr"
    )
    chunk_text: str = Field(
        description="Contenu textuel brut du chunk, affiché dans le Side-Drawer"
    )



#SORTIE CLASSIQUE — réponse json complète renvoyée par POST /ask en mode non-streaming.
#Utilisé pour les tests Postman/curl avant d'implémenter le streaming.
class AskResponse(BaseModel):
    question_originale: str = Field(
        description="La question telle que posée par l'utilisateur"
    )
    question_reformulee: str = Field(
        description="La question après reformulation (identique si reformulate=False)"
    )
    reponse: str = Field(
        description="La réponse générée par le modele basée sur le contexte Solr"
    )
    sources: List[SolrChunk] = Field(
        description="Liste des chunks utilisés pour générer la réponse"
    )
    latence_solr_ms: Optional[int] = Field(
        default=None,
        description="Temps de recherche Solr en millisecondes"
    )
    ttft_ms: Optional[int] = Field(
        default=None,
        description="Time To First Token en millisecondes"
    )


#SORTIE STREAMING — messages SSE envoyés token par token
class SSESourcesMessage(BaseModel):
    #Premier message SSE envoyé dès que Solr répond.Le Frontend peut afficher les badges de sources AVANT la fin de la génération.
    
    type: str = Field(default="sources")
    data: List[SolrChunk]
    latence_solr_ms: Optional[int] = Field(
        default=None,
        description="Latence Solr mesurée, envoyée avec les sources"
    )


class SSETokenMessage(BaseModel):
    #Message SSE envoyé pour chaque token généré par Llama-Server.React concatène ces tokens pour afficher la réponse progressivement.

    type: str = Field(default="token")
    data: str = Field(description="Un token (mot ou partie de mot) généré par le LLM")


class SSEDoneMessage(BaseModel):
    #Message SSE final signalant la fin de la génération.React utilise ce signal pour arrêter l'animation de chargement.
    
    type: str = Field(default="done")
    total_tokens: Optional[int] = Field(
        default=None,
        description="Nombre total de tokens générés"
    )
    generation_ms: Optional[int] = Field(
        default=None,
        description="Durée totale de génération en millisecondes"
    )
    ttft_ms: Optional[int] = Field(
        default=None, 
        description="Time To First Token en millisecondes"
    )       
    tokens_per_sec: Optional[float] = Field(
        default=None,
        description="nombre de tokens générés par secondes"
    )  

class SSEErrorMessage(BaseModel):
    #Message SSE envoyé en cas d'erreur (Solr injoignable, timeout LLM, etc.)React affiche une notification d'erreur conviviale.

    type: str = Field(default="error")
    message: str = Field(description="Description de l'erreur pour l'affichage utilisateur")


# HEALTH CHECK — état des services au démarrage

class HealthResponse(BaseModel):
    #Réponse de GET /health — vérifie que Solr et Llama-Server sont joignables.Affiché dans l'indicateur de statut de l'interface React.
    
    status: str = Field(description="'ok' si tout fonctionne, 'degraded' sinon")
    solr: str = Field(description="'online' ou 'offline'")
    llama_server: str = Field(description="'online' ou 'offline'")
    modele: str = Field(default="Qwen2.5-14B-Instruct-Q5_K_M")
    corpus: str = Field(default="22 PDFs télécom — 307 chunks indexés")
