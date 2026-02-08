"""IASCIS v2 — Self-building AI agent pipeline.

Usage:
    python main.py                          # interactive REPL
    python main.py "search for trending GitHub repos"  # single query
    python main.py --no-sandbox             # skip Docker (tools won't execute)
"""

from __future__ import annotations

import argparse
import time

from schema.context import PipelineContext, Phase
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Bootstrap ────────────────────────────────────────────────────────────────


def build_pipeline(*, use_sandbox: bool = True):
    """Instantiate the full agent graph and return (orchestrator, executor, sandbox)."""

    def _timed_import(label, import_fn):
        t0 = time.perf_counter()
        mod = import_fn()
        dt = (time.perf_counter() - t0) * 1000
        logger.info(f"  import {label}: {dt:.0f}ms")
        return mod

    logger.info("Building pipeline...")

    KnowledgeGraph = _timed_import(
        "KnowledgeGraph",
        lambda: (
            __import__(
                "utils.knowledge_graph", fromlist=["KnowledgeGraph"]
            ).KnowledgeGraph
        ),
    )
    Gatekeeper = _timed_import(
        "Gatekeeper",
        lambda: __import__("agents.gatekeeper", fromlist=["Gatekeeper"]).Gatekeeper,
    )
    Sandbox = _timed_import(
        "Sandbox", lambda: __import__("agents.sandbox", fromlist=["Sandbox"]).Sandbox
    )
    Toolsmith = _timed_import(
        "Toolsmith",
        lambda: __import__("agents.toolsmith", fromlist=["Toolsmith"]).Toolsmith,
    )
    Orchestrator = _timed_import(
        "Orchestrator",
        lambda: (
            __import__("agents.orchestrator", fromlist=["Orchestrator"]).Orchestrator
        ),
    )
    Executor = _timed_import(
        "Executor",
        lambda: __import__("agents.executor", fromlist=["Executor"]).Executor,
    )

    # 1. Knowledge Graph (loads registry + builds indices)
    kg = KnowledgeGraph()

    # 2. Gatekeeper (stateless — no heavy init)
    gatekeeper = Gatekeeper()

    # 3. Sandbox (Docker container lifecycle)
    sandbox = Sandbox() if use_sandbox else None
    if sandbox:
        sandbox.start()

    # 4. Toolsmith (needs KG + Gatekeeper + Sandbox for the forge loop)
    toolsmith = Toolsmith(
        knowledge_graph=kg,
        gatekeeper=gatekeeper,
        sandbox=sandbox,
    )

    # 5. Orchestrator (needs KG + Toolsmith)
    orchestrator = Orchestrator(
        knowledge_graph=kg,
        toolsmith=toolsmith,
    )

    # 6. Executor (needs Sandbox + Toolsmith for retry-regeneration)
    executor = (
        Executor(
            sandbox=sandbox,
            toolsmith=toolsmith,
        )
        if sandbox
        else None
    )

    logger.info("Pipeline ready")
    return orchestrator, executor, sandbox


# ── Single query ─────────────────────────────────────────────────────────────


def run_query(query: str, orchestrator, executor, *, verbose: bool = False) -> str:
    """Run one query through the full pipeline and return the final output."""
    ctx = PipelineContext(user_input=query)
    t0 = time.perf_counter()

    # Orchestrate (route → decompose → search → forge → plan)
    ctx = orchestrator.run(ctx)

    if ctx.is_direct:
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(f"[{ctx.run_id}] Direct response in {elapsed:.0f}ms")
        return ctx.final_output or "No response generated."

    if ctx.phase == Phase.FAILED:
        return f"Orchestration failed: {'; '.join(ctx.errors)}"

    # Execute plan
    if executor and ctx.execution_plan:
        ctx = executor.execute(ctx)
    elif not executor:
        return (
            "Sandbox is disabled — orchestration completed but tools cannot execute.\n\n"
            f"Plan ({len(ctx.execution_plan.steps)} steps):\n"
            + "\n".join(
                f"  {s.step_number}. [{s.tool_name}] {s.description}"
                for s in ctx.execution_plan.steps
            )
        )
    else:
        return "No execution plan was generated."

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(f"[{ctx.run_id}] Finished in {elapsed:.0f}ms — phase={ctx.phase.value}")

    if verbose:
        _print_debug(ctx)

    return (
        ctx.final_output
        or f"Pipeline finished ({ctx.phase.value}) but produced no output."
    )


def _print_debug(ctx: PipelineContext) -> None:
    """Print detailed debug info about the run."""
    print(f"\n{'─' * 60}")
    print(f"  Run ID    : {ctx.run_id}")
    print(f"  Route     : {ctx.route}")
    print(f"  Phase     : {ctx.phase.value}")
    print(f"  Subtasks  : {len(ctx.subtasks)}")
    print(f"  Errors    : {len(ctx.errors)}")
    if ctx.execution_plan:
        for s in ctx.execution_plan.steps:
            icon = (
                "+" if s.status == "completed" else "x" if s.status == "failed" else "."
            )
            print(
                f"    {icon} Step {s.step_number}: [{s.tool_name}] {s.description[:60]}"
            )
            if s.duration_ms:
                print(f"      {s.duration_ms:.0f}ms")
    if ctx.errors:
        print("  Errors:")
        for e in ctx.errors:
            print(f"    - {e}")
    print(f"{'─' * 60}\n")


# ── REPL ─────────────────────────────────────────────────────────────────────


def repl(orchestrator, executor, *, verbose: bool = False) -> None:
    """Interactive read-eval-print loop."""
    print(
        "\n  IASCIS v2 — type your query, 'quit' to exit, 'verbose' to toggle debug\n"
    )

    while True:
        try:
            query = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break
        if query.lower() == "verbose":
            verbose = not verbose
            print(f"  Verbose: {'on' if verbose else 'off'}")
            continue

        try:
            result = run_query(query, orchestrator, executor, verbose=verbose)
            print(f"\n{result}\n")
        except Exception as e:
            logger.exception(f"Pipeline error: {e}")
            print(f"\n  Error: {e}\n")


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="IASCIS v2 — Self-building AI agent pipeline"
    )
    parser.add_argument(
        "query", nargs="?", default=None, help="Single query to run (omit for REPL)"
    )
    parser.add_argument(
        "--no-sandbox", action="store_true", help="Disable Docker sandbox"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Show debug info after each run"
    )
    args = parser.parse_args()

    orchestrator, executor, sandbox = build_pipeline(use_sandbox=not args.no_sandbox)

    try:
        if args.query:
            result = run_query(args.query, orchestrator, executor, verbose=args.verbose)
            print(result)
        else:
            repl(orchestrator, executor, verbose=args.verbose)
    finally:
        if sandbox:
            sandbox.stop()
            logger.info("Sandbox stopped")


if __name__ == "__main__":
    main()
