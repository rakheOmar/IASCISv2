"""Knowledge Graph — hybrid retrieval (semantic + BM25 + graph) with RRF fusion."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import faiss
import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Defaults ─────────────────────────────────────────────────────────────────

_DEFAULT_REGISTRY = Path(__file__).parent.parent / "workspace" / "registery.json"
_MODELS_DIR = Path(__file__).parent.parent / "models"
_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
_SIMILARITY_EDGE_THRESHOLD = 0.75
_RRF_K = 60
_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "for",
        "in",
        "on",
        "to",
        "from",
        "with",
        "and",
        "or",
        "of",
        "my",
        "me",
        "i",
        "is",
        "it",
        "this",
        "that",
    }
)


def _get_model_path(model_name: str) -> Path:
    """Return local model path. Download once if not cached."""
    safe_name = model_name.replace("/", "_")
    local_path = _MODELS_DIR / safe_name

    if local_path.exists() and any(local_path.iterdir()):
        return local_path

    logger.info(f"Downloading {model_name} → {local_path}")
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(model_name)
    model.save(str(local_path))
    logger.info(f"Model saved to {local_path}")
    return local_path


# ── Text helpers ─────────────────────────────────────────────────────────────


def _build_embedding_text(name: str, data: dict) -> str:
    """Rich text for embedding — captures all metadata."""
    parts = [
        f"name: {name}",
        f"description: {data.get('description', '')}",
        f"tags: {' '.join(data.get('tags', []))}",
        f"domain: {data.get('domain', '')}",
        f"inputs: {' '.join(data.get('input_types', []))}",
        f"outputs: {' '.join(data.get('output_types', []))}",
    ]
    return " ".join(parts)


def _tokenize(text: str) -> list[str]:
    """Lowercase tokenizer with stop‑word removal for BM25."""
    return [
        w
        for w in re.findall(r"\w+", text.lower())
        if w not in _STOP_WORDS and len(w) > 1
    ]


def _can_compose(tool_a: dict, tool_b: dict) -> bool:
    """True if output types of A overlap with input types of B."""
    return bool(
        set(tool_a.get("output_types", [])) & set(tool_b.get("input_types", []))
    )


# ── Knowledge Graph ──────────────────────────────────────────────────────────


class KnowledgeGraph:
    """Hybrid tool retrieval: FAISS semantic + BM25 sparse + NetworkX graph, fused via RRF."""

    def __init__(
        self,
        registry_path: str | Path = _DEFAULT_REGISTRY,
        model_name: str = _EMBEDDING_MODEL,
    ):
        self.registry_path = Path(registry_path)
        self.registry: dict[str, dict] = {}
        self.tool_names: list[str] = []

        # Semantic
        model_path = _get_model_path(model_name)
        self._model = SentenceTransformer(str(model_path))
        self._index: faiss.IndexFlatIP | None = None
        self._embeddings: np.ndarray | None = None

        # Sparse
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[list[str]] = []

        # Graph
        self.graph = nx.DiGraph()

        # Build
        self._load_and_build()

    # ── Build ────────────────────────────────────────────────────────────

    def _load_and_build(self) -> None:
        """Load registry → build embeddings + BM25 index + graph."""
        self.registry = self._load_registry()
        if not self.registry:
            logger.warning("Empty registry — KnowledgeGraph has no tools")
            return

        self.tool_names = list(self.registry.keys())
        texts = [_build_embedding_text(n, self.registry[n]) for n in self.tool_names]

        # 1. Semantic index (FAISS)
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        self._embeddings = embeddings

        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(embeddings)

        # 2. BM25 sparse index
        self._bm25_corpus = [_tokenize(t) for t in texts]
        self._bm25 = BM25Okapi(self._bm25_corpus)

        # 3. Graph
        self._build_graph(embeddings)

        logger.info(
            f"KnowledgeGraph ready: {len(self.tool_names)} tools, "
            f"{self.graph.number_of_edges()} edges"
        )

    def _load_registry(self) -> dict:
        """Load tool registry JSON."""
        try:
            if not self.registry_path.exists():
                return {}
            text = self.registry_path.read_text(encoding="utf-8").strip()
            if not text:
                return {}
            return json.loads(text)
        except Exception as e:
            logger.warning(f"Could not load registry: {e}")
            return {}

    def _build_graph(self, embeddings: np.ndarray) -> None:
        """Build NetworkX graph with domain, cosine‑similarity, and composition edges."""
        g = nx.DiGraph()

        # Tool nodes
        for name, data in self.registry.items():
            g.add_node(name, node_type="tool", **data)

        # Domain nodes + BELONGS_TO_DOMAIN edges
        domains = {d.get("domain", "unknown") for d in self.registry.values()}
        for domain in domains:
            g.add_node(f"domain:{domain}", node_type="domain")
        for name, data in self.registry.items():
            g.add_edge(
                name,
                f"domain:{data.get('domain', 'unknown')}",
                relation="BELONGS_TO_DOMAIN",
            )

        # SIMILAR_TO via cosine similarity (from embeddings, not Jaccard)
        if len(self.tool_names) > 1:
            sim_matrix = embeddings @ embeddings.T  # cosine sim (already normalized)
            for i in range(len(self.tool_names)):
                for j in range(i + 1, len(self.tool_names)):
                    score = float(sim_matrix[i, j])
                    if score >= _SIMILARITY_EDGE_THRESHOLD:
                        g.add_edge(
                            self.tool_names[i],
                            self.tool_names[j],
                            relation="SIMILAR_TO",
                            weight=score,
                        )
                        g.add_edge(
                            self.tool_names[j],
                            self.tool_names[i],
                            relation="SIMILAR_TO",
                            weight=score,
                        )

        # COMPOSES_WITH (output/input type overlap)
        for name_a, data_a in self.registry.items():
            for name_b, data_b in self.registry.items():
                if name_a != name_b and _can_compose(data_a, data_b):
                    g.add_edge(name_a, name_b, relation="COMPOSES_WITH")

        self.graph = g

    # ── Reload ───────────────────────────────────────────────────────────

    def reload(self) -> None:
        """Re‑read registry and rebuild all indices. Call after Toolsmith registers a new tool."""
        logger.info("Reloading KnowledgeGraph...")
        self._load_and_build()

    # ── Search (main API) ────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5, expand: bool = True) -> list[dict]:
        """
        Hybrid search with Reciprocal Rank Fusion.

        Returns list of dicts: [{"tool", "description", "similarity", "bm25_score",
                                  "rrf_score", "tags", "domain", "combined_score"}, ...]
        """
        if not self.tool_names:
            return []

        # 1. Semantic ranks
        semantic_scores = self._semantic_search(
            query, top_k=min(top_k * 2, len(self.tool_names))
        )

        # 2. BM25 ranks
        bm25_scores = self._bm25_search(
            query, top_k=min(top_k * 2, len(self.tool_names))
        )

        # 3. Fuse via RRF
        all_tools = set(semantic_scores.keys()) | set(bm25_scores.keys())
        rrf: dict[str, float] = {}
        for tool in all_tools:
            score = 0.0
            if tool in semantic_scores:
                score += 1.0 / (_RRF_K + semantic_scores[tool]["rank"])
            if tool in bm25_scores:
                score += 1.0 / (_RRF_K + bm25_scores[tool]["rank"])
            rrf[tool] = score

        # 4. Graph expansion — inject neighbors with penalty rank
        if expand:
            top_tools = sorted(rrf, key=rrf.get, reverse=True)[:top_k]
            for tool in top_tools:
                neighbors = self._get_graph_neighbors(tool)
                for neighbor in neighbors:
                    if neighbor not in rrf:
                        # Inject with a weaker RRF contribution
                        rrf[neighbor] = 1.0 / (_RRF_K + top_k + 5)

        # 5. Build results
        ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for tool_name, rrf_score in ranked:
            data = self.registry.get(tool_name, {})
            sem = semantic_scores.get(tool_name, {})
            bm = bm25_scores.get(tool_name, {})
            results.append(
                {
                    "tool": tool_name,
                    "description": data.get("description", ""),
                    "tags": data.get("tags", [])[:5],
                    "domain": data.get("domain", ""),
                    "similarity": sem.get("score", 0.0),
                    "bm25_score": bm.get("score", 0.0),
                    "rrf_score": rrf_score,
                    "combined_score": rrf_score,  # alias for orchestrator compat
                }
            )

        return results

    # ── LLM re‑rank ─────────────────────────────────────────────────────

    def llm_select(
        self,
        query: str,
        candidates: list[dict],
        llm: Any,
    ) -> str:
        """Ask the LLM to pick the best tool from pre‑filtered candidates."""
        if not candidates:
            return ""
        if len(candidates) == 1:
            return candidates[0]["tool"]

        tool_list = "\n".join(
            f"- {c['tool']}: {c.get('description', 'No description')[:100]}"
            for c in candidates[:5]
        )

        prompt = (
            f'Given this task: "{query}"\n\n'
            f"Which tool is the BEST match? Match the task's intent to the tool's purpose.\n\n"
            f"Available tools:\n{tool_list}\n\n"
            f"Return ONLY the exact tool name, nothing else."
        )

        try:
            response = llm.generate(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=50,
                temperature=0.0,
            )
            selected = response.get("content", "").strip()
            valid = {c["tool"] for c in candidates}
            if selected in valid:
                return selected
        except Exception:
            logger.exception("LLM tool selection failed")

        return candidates[0]["tool"]

    # ── Domain / composition queries ─────────────────────────────────────

    def get_tools_by_domain(self, domain: str) -> list[str]:
        """All tools belonging to a domain."""
        domain_node = f"domain:{domain}"
        if domain_node not in self.graph:
            return []
        return [
            n
            for n in self.graph.predecessors(domain_node)
            if self.graph[n][domain_node].get("relation") == "BELONGS_TO_DOMAIN"
        ]

    def get_similar(self, tool_name: str) -> list[tuple[str, float]]:
        """Tools connected by SIMILAR_TO, sorted by weight desc."""
        if tool_name not in self.graph:
            return []
        return sorted(
            [
                (t, d.get("weight", 0))
                for _, t, d in self.graph.out_edges(tool_name, data=True)
                if d.get("relation") == "SIMILAR_TO"
            ],
            key=lambda x: x[1],
            reverse=True,
        )

    def get_composable(self, tool_name: str) -> list[str]:
        """Tools that can be chained after tool_name (output→input match)."""
        if tool_name not in self.graph:
            return []
        return [
            t
            for _, t, d in self.graph.out_edges(tool_name, data=True)
            if d.get("relation") == "COMPOSES_WITH"
        ]

    # ── Private search helpers ───────────────────────────────────────────

    def _semantic_search(self, query: str, top_k: int) -> dict[str, dict]:
        """FAISS inner‑product search → {tool_name: {"rank": int, "score": float}}."""
        if self._index is None:
            return {}

        q_emb = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q_emb, k)

        result = {}
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if 0 <= idx < len(self.tool_names):
                result[self.tool_names[idx]] = {"rank": rank, "score": float(score)}
        return result

    def _bm25_search(self, query: str, top_k: int) -> dict[str, dict]:
        """BM25 sparse search → {tool_name: {"rank": int, "score": float}}."""
        if self._bm25 is None:
            return {}

        tokens = _tokenize(query)
        if not tokens:
            return {}

        scores = self._bm25.get_scores(tokens)
        ranked_idx = np.argsort(scores)[::-1][:top_k]

        result = {}
        for rank, idx in enumerate(ranked_idx, start=1):
            if scores[idx] > 0 and idx < len(self.tool_names):
                result[self.tool_names[idx]] = {
                    "rank": rank,
                    "score": float(scores[idx]),
                }
        return result

    def _get_graph_neighbors(self, tool_name: str) -> list[str]:
        """Get SIMILAR_TO and COMPOSES_WITH neighbors (1‑hop)."""
        if tool_name not in self.graph:
            return []
        return [
            t
            for _, t, d in self.graph.out_edges(tool_name, data=True)
            if d.get("relation") in ("SIMILAR_TO", "COMPOSES_WITH")
        ]

    # ── Registry mutation (used by Toolsmith after forge) ────────────────

    def register_tool(self, tool_name: str, metadata: dict) -> None:
        """Add a tool to the registry and rebuild indices."""
        self.registry[tool_name] = metadata
        self._save_registry()
        self._load_and_build()
        logger.info(f"Registered tool: {tool_name}")

    def remove_tool(self, tool_name: str) -> bool:
        """Remove a tool and rebuild. Returns True if tool existed."""
        if tool_name not in self.registry:
            return False
        del self.registry[tool_name]
        self._save_registry()
        self._load_and_build()
        logger.info(f"Removed tool: {tool_name}")
        return True

    def _save_registry(self) -> None:
        """Persist registry to disk."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(
            json.dumps(self.registry, indent=2, default=str),
            encoding="utf-8",
        )
