# agentic-rag-ops

A modular Python package and reference architecture demonstrating **Hybrid RAG**, **Stateful Agent Orchestration (LangGraph)**, **Model Context Protocol (MCP)** tool integration, **Human-in-the-Loop (HITL)** governance, and **Automated RAGAS CI/CD Quality Gates**.

## Architecture

```mermaid
flowchart TD
    User([User Query]) --> Cache{Semantic Cache Hit?}
    Cache -- Yes --> FastOut([Cached Response])
    Cache -- No --> Router[LangGraph Supervisor]

    Router -->|Needs Docs| RAG[Hybrid RAG Node]
    RAG --> Dense[Qdrant Dense Search]
    RAG --> Sparse[BM25 Keyword Search]
    Dense & Sparse --> RRF[RRF Fusion + BGE Cross-Encoder Rerank]
    RRF --> Router

    Router -->|Needs Action| HITL[[HITL Approval Interrupt]]
    HITL -->|Approved| MCP[MCP Tool Client -> Server]
    MCP --> Router

    Router -->|Synthesize| Final([Final Grounded Answer + Trace])
```

## Key Engineering Components
- **Hybrid Retrieval + Semantic Cache (`src/agentic_rag_ops/retrieval/`):** Combines dense embeddings (Qdrant) with BM25 keyword search via Reciprocal Rank Fusion (RRF), cross-encoder re-ranking, and cosine-similarity caching.
- **MCP Tool Server (`src/agentic_rag_ops/mcp_server/`):** Decouples external enterprise actions (incident creation, SLO lookup) using the Model Context Protocol.
- **Stateful LangGraph Agent (`src/agentic_rag_ops/agent/`):** Implements cyclic routing, SQLite checkpointing, and `interrupt_before` Human-in-the-Loop approval gates.
- **LLMOps CI/CD Gate (`src/agentic_rag_ops/eval/` & `.github/workflows/`):** Automated RAGAS regression checks blocking deployments if Faithfulness or Context Precision drops below threshold.

## Quickstart
```bash
pip install -e ".[dev]"
pytest
```
