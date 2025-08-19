
# This is the main file for the FastAPI application, implementing the persistent memory client.
# This version uses Ollama for embeddings and Ontop for graph virtualization.

import os
from typing import List, Dict, Optional
import asyncio
import uuid
import json
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import (
    text,
    select,
    delete,
    update,
    Column,
    String,
    Text,
    UUID,
    DateTime,
    func
)
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from pgvector.sqlalchemy import Vector
import httpx # A modern, async-friendly HTTP client library
from dotenv import load_dotenv
from string import Template
from datetime import datetime, timezone

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://user:password@localhost/memory_db")
ONTOP_ENDPOINT_URL = os.getenv("ONTOP_ENDPOINT_URL", "http://localhost:8080/sparql")
OLLAMA_ENDPOINT_URL = os.getenv("OLLAMA_ENDPOINT_URL", "http://localhost:11434")
EMBEDDING_MODEL_NAME = "nomic-embed-text:latest"

# --- Database Setup (pgvector) ---
# SQLAlchemy Base and Session
Base = declarative_base()
async_engine = create_async_engine(
    DATABASE_URL,
    echo=True,
    future=True,
)
AsyncSessionLocal = sessionmaker(
    async_engine, expire_on_commit=False, class_=AsyncSession
)

# Define the MemoryItem table with the updated embedding dimension
class MemoryItem(Base):
    __tablename__ = "memory_items"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True, nullable=False)
    text_content = Column(Text, nullable=False)
    embedding = Column(Vector(768), nullable=False)  # Nomic embedding dimension
    created_at = Column(DateTime, server_default=func.now(), nullable=False)

# Function to initialize the database
async def init_db():
    """Initializes the PostgreSQL database with the pgvector extension and the necessary table."""
    async with async_engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        # await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
        print("Database initialized and table created.")

# --- Embedding Function ---
async def get_ollama_embedding(text: str) -> List[float]:
    """Generates an embedding using the Ollama service."""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{OLLAMA_ENDPOINT_URL}/api/embeddings",
                json={
                    "model": EMBEDDING_MODEL_NAME,
                    "prompt": text
                },
            )
            response.raise_for_status()
            return response.json()["embedding"]
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=f"Ollama embedding failed: {e.response.text}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred with Ollama: {str(e)}")

# --- FastAPI App and Models ---
app = FastAPI()

class AddMemoryRequest(BaseModel):
    user_id: str
    text_content: str

class MemorySearchRequest(BaseModel):
    user_id: str
    query: str
    limit: int = 10

class MemoryTimeSearchRequest(BaseModel):
    user_id: str
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    limit: int = 10

class MemoryResponse(BaseModel):
    id: uuid.UUID
    text_content: str
    score: Optional[float] = None
    created_at: datetime

class UpdateMemoryRequest(BaseModel):
    memory_id: uuid.UUID
    user_id: str
    new_text_content: str

class SparqlTimeSearchRequest(BaseModel):
    user_id: str
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

# --- API Endpoints ---
@app.on_event("startup")
async def startup_event():
    """Initializes the database on application startup."""
    print("Starting up and initializing database...")
    await init_db()

@app.post("/memory/add", response_model=MemoryResponse)
async def add_memory(request: AddMemoryRequest):
    """Adds a new memory to the relational database."""
    try:
        embedding = await get_ollama_embedding(request.text_content)
        new_memory = MemoryItem(
            user_id=request.user_id,
            text_content=request.text_content,
            embedding=embedding,
        )
        async with AsyncSessionLocal() as session:
            session.add(new_memory)
            await session.commit()
            await session.refresh(new_memory)
        return MemoryResponse(id=new_memory.id, text_content=new_memory.text_content, created_at=new_memory.created_at, score=1.0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/memory/update", response_model=MemoryResponse)
async def update_memory(request: UpdateMemoryRequest):
    """Updates an existing memory in the relational database."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(MemoryItem).where(
                MemoryItem.id == request.memory_id, MemoryItem.user_id == request.user_id
            )
        )
        existing_memory = result.scalar_one_or_none()
        if not existing_memory:
            raise HTTPException(status_code=404, detail="Memory not found for this user.")

        new_embedding = await get_ollama_embedding(request.new_text_content)
        await session.execute(
            update(MemoryItem)
            .where(MemoryItem.id == request.memory_id)
            .values(
                text_content=request.new_text_content,
                embedding=new_embedding,
            )
        )
        await session.commit()
        await session.refresh(existing_memory)

        return MemoryResponse(
            id=request.memory_id,
            text_content=request.new_text_content,
            created_at=existing_memory.created_at,
            score=1.0
        )

@app.delete("/memory/remove/{user_id}/{memory_id}")
async def remove_memory(user_id: str, memory_id: uuid.UUID):
    """Removes a memory from the relational database."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            delete(MemoryItem).where(
                MemoryItem.id == memory_id, MemoryItem.user_id == user_id
            )
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="Memory not found for this user.")
        await session.commit()

    return {"message": "Memory removed successfully."}

@app.post("/search/keyword", response_model=List[MemoryResponse])
async def keyword_search(request: MemorySearchRequest):
    """Performs a keyword search on memory items for a given user."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(MemoryItem)
            .where(
                MemoryItem.user_id == request.user_id,
                MemoryItem.text_content.ilike(f"%{request.query}%"),
            )
            .limit(request.limit)
        )
        memories = result.scalars().all()
        return [MemoryResponse(id=m.id, text_content=m.text_content, created_at=m.created_at, score=None) for m in memories]

# @app.post("/search/similarity", response_model=List[MemoryResponse])
# async def similarity_search(request: MemorySearchRequest):
#     """Performs a semantic similarity search on memory items for a given user."""
#     query_embedding = await get_ollama_embedding(request.query)

#     async with AsyncSessionLocal() as session:
#         sql_query = text("""
#             SELECT
#                 id, text_content, created_at, embedding <=> :embedding AS score
#             FROM
#                 memory_items
#             WHERE
#                 user_id = :user_id
#             ORDER BY
#                 score
#             LIMIT :limit
#         """)

#         result = await session.execute(
#             sql_query,
#             {
#                 "embedding": query_embedding,
#                 "user_id": request.user_id,
#                 "limit": request.limit,
#             }
#         )

#         memories = [
#             MemoryResponse(id=row.id, text_content=row.text_content, created_at=row.created_at, score=row.score)
#             for row in result.all()
#         ]
#         return memories

@app.post("/search/similarity", response_model=List[MemoryResponse])
async def similarity_search(request: MemorySearchRequest):
    """Performs a semantic similarity search on memory items for a given user."""
    # Get embedding for the query
    query_embedding = await get_ollama_embedding(request.query)

    async with AsyncSessionLocal() as session:
        stmt = (
            select(
                MemoryItem.id,
                MemoryItem.text_content,
                MemoryItem.created_at,
                MemoryItem.embedding.cosine_distance(query_embedding).label("score"),
            )
            .where(MemoryItem.user_id == request.user_id)
            .order_by("score")
            .limit(request.limit)
        )

        result = await session.execute(stmt)
        rows = result.all()

    # Format results
    return [
        MemoryResponse(
            id=row.id,
            text_content=row.text_content,
            created_at=row.created_at,
            score=row.score,
        )
        for row in rows
    ]

@app.post("/search/hybrid", response_model=List[MemoryResponse])
async def hybrid_search(request: MemorySearchRequest):
    """Combines keyword and similarity search results using a simple fusion algorithm."""
    limit = request.limit * 2
    similarity_task = similarity_search(request=MemorySearchRequest(user_id=request.user_id, query=request.query, limit=limit))
    keyword_task = keyword_search(request=MemorySearchRequest(user_id=request.user_id, query=request.query, limit=limit))
    similarity_results, keyword_results = await asyncio.gather(similarity_task, keyword_task)

    fused_scores = {}
    k = 60
    for i, res in enumerate(similarity_results):
        rank = i + 1
        rrf_score = 1 / (k + rank)
        fused_scores[res.id] = fused_scores.get(res.id, 0) + rrf_score
    for i, res in enumerate(keyword_results):
        rank = i + 1
        rrf_score = 1 / (k + rank)
        fused_scores[res.id] = fused_scores.get(res.id, 0) + rrf_score

    sorted_mem_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(MemoryItem).where(MemoryItem.id.in_(sorted_mem_ids[:request.limit]))
        )
        memories = {m.id: m for m in result.scalars().all()}

    final_results = []
    for mem_id in sorted_mem_ids[:request.limit]:
        if mem_id in memories:
            m = memories[mem_id]
            final_results.append(
                MemoryResponse(
                    id=mem_id,
                    text_content=m.text_content,
                    created_at=m.created_at,
                    score=fused_scores[mem_id],
                )
            )
    return final_results

@app.post("/search/time", response_model=List[MemoryResponse])
async def time_search(request: MemoryTimeSearchRequest):
    """Performs a time-based search for memories within a given datetime range."""
    async with AsyncSessionLocal() as session:
        query = select(MemoryItem).where(MemoryItem.user_id == request.user_id)
        if request.start_time:
            query = query.where(MemoryItem.created_at >= request.start_time)
        if request.end_time:
            query = query.where(MemoryItem.created_at <= request.end_time)

        result = await session.execute(
            query.order_by(MemoryItem.created_at.desc()).limit(request.limit)
        )
        memories = result.scalars().all()
        return [MemoryResponse(id=m.id, text_content=m.text_content, created_at=m.created_at, score=None) for m in memories]


# @app.post("/search/sparql", response_model=List[Dict])
# async def sparql_search(request: SparqlTimeSearchRequest):
#     """Executes a SPARQL query via the Ontop service for memories within a time range."""
#     try:
#         # Define the SPARQL query template
#         sparql_template = """
# PREFIX : <http://example.org/voc#>
# PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
# SELECT ?id ?text ?createdAt
# WHERE {
#   ?id a :MemoryItem .
#   ?id :forUser "{user_id}" .
#   ?id :text_content ?text .
#   ?id :created_at ?createdAt .
#   FILTER (?createdAt >= "{start_time}"^^xsd:dateTime && ?createdAt <= "{end_time}"^^xsd:dateTime)
# }
# ORDER BY DESC(?createdAt)
#         """

#         # Format the query with user-provided parameters
#         start_time_str = request.start_time.isoformat() if request.start_time else "1970-01-01T00:00:00Z"
#         end_time_str = request.end_time.isoformat() if request.end_time else datetime.now().isoformat()

#         sparql_query = sparql_template.format(
#             user_id=request.user_id,
#             start_time=start_time_str,
#             end_time=end_time_str
#         )

#         # Use httpx for asynchronous HTTP requests to the Ontop endpoint
#         async with httpx.AsyncClient() as client:
#             response = await client.post(
#                 ONTOP_ENDPOINT_URL,
#                 content=sparql_query,
#                 headers={
#                     "Content-Type": "application/sparql-query",
#                     "Accept": "application/sparql-results+json",
#                 },
#             )
#             response.raise_for_status()

#         # Parse the JSON response from Ontop and extract bindings
#         results = response.json().get("results", {}).get("bindings", [])

#         # Format the results to be more user-friendly
#         formatted_results = []
#         for binding in results:
#             formatted_item = {k: v.get("value") for k, v in binding.items()}
#             formatted_results.append(formatted_item)

#         return formatted_results
#     except httpx.HTTPStatusError as e:
#         raise HTTPException(
#             status_code=e.response.status_code,
#             detail=f"Ontop query failed: {e.response.text}",
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")



@app.post("/search/sparql", response_model=List[Dict])
async def sparql_search(request: SparqlTimeSearchRequest):
    try:
        # normalize times to UTC Z format
        start_dt = (request.start_time or datetime(1970, 1, 1, tzinfo=timezone.utc))
        end_dt = (request.end_time or datetime.now(timezone.utc))
        start_time_str = start_dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        end_time_str = end_dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

        tmpl = Template("""
PREFIX : <http://example.org/memory#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT ?id ?text ?createdAt
WHERE {
  ?id a :MemoryItem .
  ?id :forUser "$user_id" .
  ?id :text_content ?text .
  ?id :created_at ?createdAt .
  FILTER (?createdAt >= "$start_time"^^xsd:dateTime && ?createdAt <= "$end_time"^^xsd:dateTime)
}
ORDER BY DESC(?createdAt)
""")
        sparql_query = tmpl.substitute(
            user_id=request.user_id,
            start_time=start_time_str,
            end_time=end_time_str,
        )

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                ONTOP_ENDPOINT_URL,
                content=sparql_query,
                headers={
                    "Content-Type": "application/sparql-query",
                    "Accept": "application/sparql-results+json",
                },
                timeout=30.0,
            )
            resp.raise_for_status()

        bindings = resp.json().get("results", {}).get("bindings", [])
        return [{k: v.get("value") for k, v in b.items()} for b in bindings]

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=f"Ontop query failed: {e.response.text}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
