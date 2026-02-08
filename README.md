# IASCIS v2

**Intelligent Autonomous Self-Constructing Infrastructure System** — a self-building AI agent pipeline that decomposes tasks, retrieves or forges tools on-the-fly, and executes them in a sandboxed Docker environment.

## Architecture

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart LR
    classDef default fill:#2d2d2d,stroke:#b0b0b0,stroke-width:1px,color:#fff;
    classDef logic fill:#003c8f,stroke:#4fc3f7,stroke-width:2px,rx:5,ry:5,color:#fff;
    classDef storage fill:#4a3b00,stroke:#ffb300,stroke-width:2px,rx:5,ry:5,color:#fff;
    classDef action fill:#003300,stroke:#66bb6a,stroke-width:2px,rx:5,ry:5,color:#fff;
    classDef error fill:#4a0000,stroke:#ef5350,stroke-width:2px,rx:5,ry:5,color:#fff;
    classDef terminal fill:#000000,stroke:#fff,stroke-width:2px,color:#fff,rx:10,ry:10;

    Input([Input]) --> O1

    subgraph Orchestrator ["Orchestrator"]
        direction TB
        O1["Decompose Task"]
        O2["Interact with Subsystem"]
        O1 --> O2
    end

    O2 --> Decision{Tools Found?}
    
    Decision -->|"Yes"| VectorStore
    Decision -->|"No"| Toolsmith

    subgraph Storage ["Knowledge Base"]
        direction TB
        VectorStore[("Vector Store")]
        KG[("Knowledge Graph")]
        VectorStore <--> KG
    end

    VectorStore -.->|"Usage Stats"| Decay["Decay Algorithm"]
    Decay -.->|"Prune Stale"| VectorStore

    subgraph ToolForge ["Tool Forge"]
        direction TB
        Toolsmith["Toolsmith"]
        Gatekeeper["Gatekeeper"]
        Toolsmith --> Gatekeeper
    end

    Gatekeeper --> Sandbox["Sandbox"]

    Sandbox -->|"Error"| Reflector["Reflector"]
    Reflector -->|"Fix"| Toolsmith

    Sandbox -->|"Success"| Profiler["Profiler"]
    Profiler -->|"Metadata"| VectorStore

    VectorStore -->|"Tools"| O1
    O2 --> EA1

    subgraph ExecutorAgent ["Executor Agent"]
        direction TB
        EA1["State Management"]
        EA2["Tool Calls"]
        EA1 --> EA2
    end

    EA2 --> Output([Output])

    class Input,Output terminal;
    class O1,O2,EA1,EA2,Toolsmith,Gatekeeper logic;
    class VectorStore,KG,Decay storage;
    class Sandbox,Profiler action;
    class Reflector error;
    class Decision storage;
```

## How It Works

1. **Orchestrator** routes the query (direct LLM response vs complex task), decomposes into subtasks, searches the Knowledge Base for existing tools, forges missing ones via Toolsmith, and builds an execution plan.
2. **Knowledge Base** uses hybrid retrieval — FAISS semantic search + BM25 keyword search + NetworkX graph edges, fused via Reciprocal Rank Fusion (RRF).
3. **Tool Forge** loop: **Toolsmith** generates Python tool code via LLM → **Gatekeeper** runs 3-layer static analysis (AST, vulnerability scan, state tracking) → **Sandbox** tests in Docker → **Reflector** analyzes failures and feeds fixes back.
4. **Executor** runs the plan step-by-step inside the Sandbox with profiling, handles failures via arg re-extraction or tool regeneration.

## Project Structure

```
├── main.py                     # CLI entrypoint (REPL or single query)
├── agents/
│   ├── orchestrator.py         # Route → Decompose → Search → Forge → Plan
│   ├── toolsmith.py            # LLM tool generation + forge loop
│   ├── gatekeeper.py           # 3-layer static analysis
│   ├── sandbox.py              # Docker-based isolated execution
│   ├── reflector.py            # Error classification + corrective guidance
│   └── executor.py             # Runs ExecutionPlan via Sandbox
├── schema/
│   └── context.py              # PipelineContext, SubTask, ExecutionPlan, etc.
├── utils/
│   ├── llm.py                  # LiteLLM wrapper + key rotation
│   ├── logger.py               # Loguru logging
│   ├── prompts.py              # All system prompts
│   ├── api_registry.py         # Free public API search for Toolsmith
│   └── knowledge_graph.py      # FAISS + BM25 + NetworkX hybrid retrieval
├── workspace/
│   ├── registery.json          # Tool metadata registry
│   ├── tools/                  # Generated .py tool files
│   └── outputs/                # Sandbox artifacts (charts, files, etc.)
└── public-apis/
    ├── no_auth_apis.json       # Curated free APIs (no auth required)
    └── scrapable_urls.json     # Scrapable URL catalog
```

## Setup

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- Docker (for sandbox execution)

### Install

```bash
git clone https://github.com/rakheOmar/IASCISv2.git
cd IASCISv2
uv sync
```

### Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_key_here
# Or multiple keys for rotation:
GROQ_API_KEY_1=key1
GROQ_API_KEY_2=key2
SERP_API_KEY=your_serp_key    # for SerpSearchTool
```

## Usage

```bash
uv run main.py                              # interactive REPL
uv run main.py "get trending GitHub repos"  # single query
uv run main.py --no-sandbox                 # dry-run (shows plan, no execution)
uv run main.py -v "query"                   # verbose debug output
```

## Tech Stack

- **LLM**: Groq / Llama 3.3 70B via LiteLLM
- **Embeddings**: BAAI/bge-small-en-v1.5 (sentence-transformers)
- **Retrieval**: FAISS + BM25 + NetworkX with RRF fusion
- **Sandbox**: Docker (python:3.11-slim)
- **Schemas**: Pydantic v2