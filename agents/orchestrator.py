"""Orchestrator — routes, decomposes, retrieves tools, and builds execution plans."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from schema.context import (
    DecompositionResult,
    Domain,
    ExecutionPlan,
    ExecutionStep,
    Phase,
    PipelineContext,
    SubTask,
    SubTaskStatus,
    ToolMatch,
)
from utils.llm import get_llm
from utils.logger import get_logger
from utils.prompts import (
    DECOMPOSITION_PROMPT,
    ROUTING_PROMPT,
    get_direct_generation_prompt,
)

if TYPE_CHECKING:
    from agents.toolsmith import Toolsmith
    from utils.knowledge_graph import KnowledgeGraph

logger = get_logger(__name__)

SIMILARITY_THRESHOLD = 0.5


class Orchestrator:
    """Routes queries, decomposes tasks, retrieves tools, and builds execution plans."""

    def __init__(
        self,
        knowledge_graph: KnowledgeGraph | None = None,
        toolsmith: Toolsmith | None = None,
    ):
        self.llm = get_llm()
        self.kg = knowledge_graph
        self.toolsmith = toolsmith
        logger.info("Orchestrator initialized")

    # ── Public API ───────────────────────────────────────────────────────

    def run(self, ctx: PipelineContext) -> PipelineContext:
        """Full orchestration pass: route → decompose → search → forge → plan."""
        logger.info(f"[{ctx.run_id}] Processing: {ctx.user_input[:80]}...")

        # 1. Route
        self.route(ctx)
        if ctx.is_direct:
            self._handle_direct(ctx)
            return ctx

        # 2. Decompose
        self.decompose(ctx)
        if ctx.phase == Phase.FAILED:
            return ctx

        # 3. Search knowledge base for tools
        self.search_tools(ctx)

        # 4. Forge missing tools via Toolsmith
        if ctx.missing_tools and self.toolsmith:
            self.forge_missing(ctx)

        # 5. Build execution plan
        self.build_plan(ctx)

        return ctx

    # ── Step 1: Routing ──────────────────────────────────────────────────

    def route(self, ctx: PipelineContext) -> None:
        """Classify query as DIRECT_RESPONSE or COMPLEX_TASK."""
        ctx.advance(Phase.ROUTING)

        try:
            prompt = ROUTING_PROMPT.format(query=ctx.user_input)
            response = self.llm.generate_json(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100,
            )

            content = response.get("content", "{}")
            if not content:
                ctx.route = "COMPLEX_TASK"
            else:
                data = json.loads(content)
                ctx.route = data.get("category", "COMPLEX_TASK")

        except Exception as e:
            logger.warning(f"Routing failed: {e}, defaulting to COMPLEX_TASK")
            ctx.route = "COMPLEX_TASK"

        logger.info(f"[{ctx.run_id}] Route: {ctx.route}")

    # ── Step 2: Decomposition ────────────────────────────────────────────

    def decompose(self, ctx: PipelineContext) -> None:
        """Break query into subtasks via LLM."""
        ctx.advance(Phase.DECOMPOSE)

        enhanced_prompt = self._build_decomposition_prompt(ctx.user_input)

        messages = [
            {"role": "system", "content": enhanced_prompt},
            {"role": "user", "content": f"Decompose:\n{ctx.user_input}"},
        ]

        response = self.llm.generate_json(messages=messages, max_tokens=2048)

        if response.get("error"):
            logger.error(f"Decomposition failed: {response['error']}")
            self._fallback_single_subtask(ctx)
            return

        try:
            data = json.loads(response["content"])
            result = DecompositionResult(**data)
            ctx.subtasks = result.subtasks
            logger.info(f"[{ctx.run_id}] Decomposed into {len(ctx.subtasks)} subtasks")
        except Exception as e:
            logger.error(f"Parse error: {e}")
            self._fallback_single_subtask(ctx)

    # ── Step 3: Tool Search ──────────────────────────────────────────────

    def search_tools(self, ctx: PipelineContext) -> None:
        """Look up existing tools in the Knowledge Graph for each subtask."""
        ctx.advance(Phase.TOOL_SEARCH)

        if not self.kg:
            logger.warning("No KnowledgeGraph — skipping tool search")
            return

        used_tools: set[str] = set()

        for st in ctx.subtasks:
            if st.step_type == "transform":
                # Transform steps don't need tools
                st.status = SubTaskStatus.READY
                continue

            match = self._search_single(st, used_tools)
            ctx.tool_matches.append(match)

            if match.matched:
                st.tools_found.append(match.tool_name)
                st.status = SubTaskStatus.TOOLS_FOUND
                used_tools.add(match.tool_name)

        found = sum(1 for m in ctx.tool_matches if m.matched)
        logger.info(
            f"[{ctx.run_id}] Tool search: {found}/{len(ctx.tool_matches)} matched"
        )

    # ── Step 4: Forge Missing ────────────────────────────────────────────

    def forge_missing(self, ctx: PipelineContext) -> None:
        """Route unmatched subtasks to Toolsmith for creation."""
        ctx.advance(Phase.TOOL_FORGE)
        match_map = {m.subtask_id: m for m in ctx.tool_matches}
        used_tools = {m.tool_name for m in ctx.tool_matches if m.matched}

        for st in ctx.missing_tools:
            st.status = SubTaskStatus.FORGING

            match = match_map.get(st.id)
            if not match:
                match = ToolMatch(
                    subtask_id=st.id,
                    tool_name="",
                    tool_file="",
                    matched=False,
                    confidence=0.0,
                )
                ctx.tool_matches.append(match)

            for attempt in range(2):
                description = st.description
                if attempt > 0:
                    avoid = ", ".join(used_tools)
                    description = (
                        f"{st.description} (Create a NEW tool, do not use: {avoid})"
                    )

                logger.info(f"Toolsmith creating for {st.id}: {description[:60]}...")
                result = self.toolsmith.create_tool(description)
                logger.info(f"Toolsmith: {result[:100]}...")

                tool_name = self._extract_tool_name(result)

                if tool_name and tool_name not in used_tools:
                    tool_file = self._get_tool_file(tool_name)
                    match.tool_name = tool_name
                    match.tool_file = tool_file
                    match.matched = True
                    match.confidence = 1.0
                    st.tools_found.append(tool_name)
                    st.status = SubTaskStatus.TOOLS_FOUND
                    used_tools.add(tool_name)
                    logger.info(f"Tool assigned: {tool_name}")
                    break

            # Fallback: re-search KG after forge may have registered new tools
            if not match.matched and self.kg:
                fallback = self._fallback_search(st, used_tools)
                if fallback:
                    match.tool_name = fallback.tool_name
                    match.tool_file = fallback.tool_file
                    match.matched = True
                    match.confidence = fallback.confidence
                    st.tools_found.append(fallback.tool_name)
                    st.status = SubTaskStatus.TOOLS_FOUND
                    used_tools.add(fallback.tool_name)

    # ── Step 5: Build Execution Plan ─────────────────────────────────────

    def build_plan(self, ctx: PipelineContext) -> None:
        """Convert subtasks + tool matches into an ExecutionPlan."""
        match_map = {m.subtask_id: m for m in ctx.tool_matches}
        step_num_map = {st.id: i + 1 for i, st in enumerate(ctx.subtasks)}

        steps: list[ExecutionStep] = []
        for i, st in enumerate(ctx.subtasks):
            match = match_map.get(st.id)
            dep_steps = [step_num_map[d] for d in st.depends_on if d in step_num_map]
            input_from_step = step_num_map.get(st.input_from) if st.input_from else None

            steps.append(
                ExecutionStep(
                    step_number=i + 1,
                    subtask_id=st.id,
                    description=st.description,
                    tool_name=match.tool_name
                    if match and st.step_type == "tool"
                    else "",
                    step_type=st.step_type,
                    expected_output=st.output_format
                    or f"Output of: {st.description[:50]}",
                    depends_on=dep_steps,
                    input_from=input_from_step,
                )
            )

        ctx.execution_plan = ExecutionPlan(
            original_query=ctx.user_input,
            steps=steps,
        )
        ctx.advance(Phase.EXECUTE)

        self._log_plan(ctx)

    # ── Direct Response ──────────────────────────────────────────────────

    def _handle_direct(self, ctx: PipelineContext) -> None:
        """Handle DIRECT_RESPONSE queries — pure LLM generation."""
        logger.info(f"[{ctx.run_id}] Handling as direct response")
        ctx.advance(Phase.SYNTHESIZE)

        prompt = get_direct_generation_prompt(ctx.user_input)
        result = self.llm.generate_text(prompt)
        content = result.get("content", "")

        if not content:
            ctx.fail(f"Direct generation failed: {result.get('error')}")
            return

        ctx.final_output = content
        ctx.advance(Phase.DONE)

    # ── Private Helpers ──────────────────────────────────────────────────

    def _build_decomposition_prompt(self, query: str) -> str:
        """Enhance decomposition prompt with available tool context from KG."""
        if not self.kg:
            return DECOMPOSITION_PROMPT

        try:
            candidates = self.kg.search(query=query, top_k=3)
            if not candidates:
                return DECOMPOSITION_PROMPT

            tool_lines = []
            for c in candidates:
                name = c.get("tool", "")
                desc = c.get("description", "")[:100]
                tool_lines.append(f"- {name}: {desc}")

            tool_context = "\n".join(tool_lines)
            return (
                f"{DECOMPOSITION_PROMPT}\n\n"
                f"AVAILABLE TOOLS (use this to avoid redundant steps):\n{tool_context}\n\n"
                f"IMPORTANT: If a tool already outputs the data you need, "
                f"do NOT create a separate extraction step."
            )
        except Exception as e:
            logger.warning(f"Could not get tool context: {e}")
            return DECOMPOSITION_PROMPT

    def _search_single(self, st: SubTask, used_tools: set[str]) -> ToolMatch:
        """Search KG for a single subtask, respecting already-used tools."""
        domain = st.domain.value if hasattr(st.domain, "value") else str(st.domain)

        # Force search domain to use a known search tool
        if domain == "search" or "search" in st.description.lower():
            serp = self._try_known_tool("SerpSearchTool", used_tools)
            if serp:
                serp.subtask_id = st.id
                logger.info(f"{st.id} -> SerpSearchTool (forced by domain:search)")
                return serp

        candidates = self.kg.search(query=st.description, top_k=5)
        available = [c for c in candidates if c.get("tool") not in used_tools]

        if not available:
            logger.info(f"{st.id} -> NO MATCH")
            return ToolMatch(
                subtask_id=st.id,
                tool_name="",
                tool_file="",
                matched=False,
                confidence=0.0,
            )

        # LLM-assisted selection from candidates
        selected = self.kg.llm_select(
            query=st.description,
            candidates=available,
            llm=self.llm,
        )
        best = next((c for c in available if c.get("tool") == selected), available[0])

        tool_name = best["tool"]
        score = best.get("combined_score", best.get("similarity", 0))
        # Trust LLM selection — if llm_select explicitly picked this tool, it's a match.
        # Only fall back to score threshold if LLM didn't confirm.
        llm_confirmed = selected == tool_name
        matched = llm_confirmed or score >= SIMILARITY_THRESHOLD

        logger.info(
            f"{st.id} -> {tool_name} (score: {score:.3f}, matched: {matched}, llm_confirmed: {llm_confirmed})"
        )

        return ToolMatch(
            subtask_id=st.id,
            tool_name=tool_name,
            tool_file=self._get_tool_file(tool_name),
            matched=matched,
            confidence=max(0.0, score),
        )

    def _try_known_tool(self, name: str, used: set[str]) -> ToolMatch | None:
        """Try to match a known tool by name if not already used."""
        if name in used:
            return None
        tool_file = self._get_tool_file(name)
        if not tool_file:
            return None
        return ToolMatch(
            subtask_id="",
            tool_name=name,
            tool_file=tool_file,
            matched=True,
            confidence=1.0,
        )

    def _fallback_search(self, st: SubTask, used: set[str]) -> ToolMatch | None:
        """Re-search KG after forge cycle (new tools may have been registered)."""
        candidates = self.kg.search(query=st.description, top_k=5)
        for c in candidates:
            name = c.get("tool", "")
            score = c.get("combined_score", c.get("similarity", 0))
            if name not in used and score >= SIMILARITY_THRESHOLD:
                logger.info(f"Fallback assigned: {name} (score: {score:.3f})")
                return ToolMatch(
                    subtask_id=st.id,
                    tool_name=name,
                    tool_file=self._get_tool_file(name),
                    matched=True,
                    confidence=max(0.0, score),
                )
        return None

    def _get_tool_file(self, tool_name: str) -> str:
        """Resolve tool file path from the workspace registry."""
        try:
            from pathlib import Path

            registry_path = (
                Path(__file__).parent.parent / "workspace" / "registery.json"
            )
            with open(registry_path, "r") as f:
                registry = json.load(f)
            return registry.get(tool_name, {}).get("file", "")
        except Exception:
            return ""

    @staticmethod
    def _extract_tool_name(toolsmith_output: str) -> str | None:
        """Parse tool name from Toolsmith result string."""
        m = re.search(r"(?:Successfully created|Created) (\w+)", toolsmith_output)
        if m:
            return m.group(1)
        m = re.search(r"EXISTING TOOL FOUND: '(\w+)'", toolsmith_output)
        if m:
            return m.group(1)
        return None

    def _fallback_single_subtask(self, ctx: PipelineContext) -> None:
        """When decomposition fails, treat the whole query as one subtask."""
        fallback = SubTask(
            id="st_1",
            description=ctx.user_input,
            domain=Domain.SYSTEM,
        )
        ctx.subtasks = [fallback]
        logger.warning(f"[{ctx.run_id}] Decomposition failed — single subtask fallback")

    def _log_plan(self, ctx: PipelineContext) -> None:
        """Pretty-print the execution plan."""
        if not ctx.execution_plan:
            return
        steps = ctx.execution_plan.steps
        logger.info("=" * 60)
        logger.info(f"EXECUTION PLAN: {len(steps)} steps")
        logger.info("=" * 60)
        for step in steps:
            deps = f"depends_on={step.depends_on}" if step.depends_on else "no deps"
            inp = (
                f"input_from=step_{step.input_from}"
                if step.input_from
                else "uses description"
            )
            logger.info(f"  Step {step.step_number}: {step.description[:50]}...")
            logger.info(f"    Tool: {step.tool_name or '(transform)'} | {deps}, {inp}")
        logger.info("=" * 60)
