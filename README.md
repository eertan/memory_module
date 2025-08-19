# Memory Module

A persistent memory service for AI agents, featuring semantic search, keyword search, time-based retrieval, and SPARQL graph queries.  
Built with FastAPI, PostgreSQL (with pgvector), Ontop (for SPARQL virtualization), and Ollama for embeddings.

---

## Features

- **Semantic Similarity Search:** Find memories using vector embeddings.
- **Keyword Search:** Retrieve memories by text content.
- **Time-based Search:** Query memories by creation date.
- **SPARQL Graph Search:** Query your memory as a knowledge graph using SPARQL.
- **Persistent Storage:** Data is stored in PostgreSQL and survives container restarts.
- **Embeddings:** Uses Ollama for generating text embeddings.

---

## Architecture

- **FastAPI**: REST API for memory operations.
- **PostgreSQL + pgvector**: Stores memory items and supports vector similarity search.
- **Ontop**: Exposes your memory as a SPARQL endpoint, mapping SQL data to RDF.
- **Ollama**: Provides text embeddings for semantic search.

---

## Getting Started

### Prerequisites

- [Docker](https://www.docker.com/)
- [Docker Compose](https://docs.docker.com/compose/)
- [Ollama](https://ollama.com/) running locally (for embeddings)

### Quick Start

1. **Clone the repository:**
    ```sh
    git clone https://github.com/yourusername/memory_module.git
    cd memory_module
    ```

2. **Start the services:**
    ```sh
    docker-compose up --build
    ```

3. **Ensure [Ollama](https://ollama.com/) is running locally** (default: `http://localhost:11434`).

4. **Access the API:**
    - FastAPI: [http://localhost:8000/docs](http://localhost:8000/docs)
    - SPARQL endpoint: [http://localhost:8080/sparql](http://localhost:8080/sparql)

---

## Usage

### Add a Memory

```http
POST /memory
Content-Type: application/json

{
  "user_id": "user123",
  "text_content": "This is a memory."
}
```

### Semantic Search

```http
POST /search/similarity
Content-Type: application/json

{
  "user_id": "user123",
  "query": "memory about something",
  "limit": 5
}
```

### SPARQL Search

Query the SPARQL endpoint with:

```sparql
PREFIX : <http://example.org/memory#>
SELECT ?id ?text ?createdAt
WHERE {
  ?id a :MemoryItem .
  ?id :forUser "user123" .
  ?id :text_content ?text .
  ?id :created_at ?createdAt .
}
ORDER BY DESC(?createdAt)
```

---

## Configuration

- **Database:** Configured in `docker-compose.yml` and `.env`.
- **Ontop Mapping:** See `ontop_config/obda/memory.ttl`.
- **Environment Variables:**  
  - `DATABASE_URL` (default: `postgresql+psycopg://user:password@localhost/memory_db`)
  - `ONTOP_ENDPOINT_URL` (default: `http://localhost:8080/sparql`)
  - `OLLAMA_ENDPOINT_URL` (default: `http://localhost:11434`)

---

## Development

- Code is in `memory.py`.
- Mapping files are in `ontop_config/obda/`.
- To persist database data, Docker volumes are used.

---

## Troubleshooting

- **Database resets:** Ensure you do not run `docker-compose down -v`, which deletes volumes.
- **SPARQL returns empty:** Make sure your SPARQL prefixes match those in `memory.ttl`.
- **JDBC errors in Ontop:** Use the official Ontop image, which includes the PostgreSQL driver.

---

## License

MIT License

---

## Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com/)
- [pgvector](https://github.com/pgvector/pgvector)
- [Ontop](https://ontop-vkg.org/)
-