"""Executor — runs an ExecutionPlan step-by-step via the Sandbox with profiling."""

from __future__ import annotations

import ast
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from schema.context import ExecutionStep, PipelineContext, Phase
from utils.llm import get_llm
from utils.logger import get_logger
from utils.prompts import (
    get_arg_extraction_prompt,
    get_chart_args_prompt,
    get_pipeline_aware_arg_prompt,
    get_response_synthesis_prompt,
)

if TYPE_CHECKING:
    from agents.sandbox import Sandbox
    from agents.toolsmith import Toolsmith

logger = get_logger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _infer_schema(data: Any) -> dict:
    """Infer a lightweight JSON-schema-like description from runtime data."""
    if isinstance(data, dict):
        return {k: type(v).__name__ for k, v in data.items()}
    if isinstance(data, list) and data:
        return {
            "type": "list",
            "item_sample": type(data[0]).__name__,
            "length": len(data),
        }
    return {"type": type(data).__name__}


# ── Executor ─────────────────────────────────────────────────────────────────


class Executor:
    """Executes an :class:`ExecutionPlan` by running tools inside a :class:`Sandbox`."""

    _ARG_ERROR_RX = re.compile(
        r"missing.*argument|KeyError|takes.*positional|"
        r"got.*unexpected.*argument|required field|validation error",
        re.IGNORECASE,
    )

    def __init__(
        self,
        sandbox: Sandbox,
        toolsmith: Toolsmith | None = None,
        max_retries: int = 2,
        model: str = "groq/llama-3.3-70b-versatile",
    ):
        self.sandbox = sandbox
        self.toolsmith = toolsmith
        self.max_retries = max_retries
        self.llm = get_llm(model)

        workspace = Path.cwd() / "workspace"
        self.tools_dir = workspace / "tools"
        self.registry_path = workspace / "registery.json"

        self._registry: dict[str, dict] = {}
        self._profiles: dict[str, list[dict]] = {}

        # Reflector (import here to avoid circular at module level)
        from agents.reflector import Reflector

        self.reflector = Reflector(max_retries=max_retries)

        self._load_registry()
        logger.info("Executor initialized")

    # ── Public API ───────────────────────────────────────────────────────

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        """
        Run all steps in ``ctx.execution_plan``, write results back into ``ctx``.

        Returns the mutated context with ``phase`` set to SYNTHESIZE or FAILED.
        """
        plan = ctx.execution_plan
        if not plan:
            ctx.fail("No execution plan")
            return ctx

        ctx.advance(Phase.EXECUTE)
        logger.info(f"Executing plan: {plan.original_query} ({len(plan.steps)} steps)")

        step_results: dict[int, str] = {}

        while not plan.is_complete() and not plan.has_failed():
            ready = plan.get_ready_steps()
            if not ready:
                logger.error("Deadlock: no ready steps but plan not complete")
                ctx.fail("Execution deadlock — no runnable steps remain")
                return ctx

            for step in ready:
                result = self._execute_step(step, step_results)
                step_results[step.step_number] = result

        # Synthesize final answer
        ctx.advance(Phase.SYNTHESIZE)
        final_step = max(plan.steps, key=lambda s: s.step_number)
        ctx.final_output = self._synthesize(plan.original_query, final_step.result)

        # Stash raw data for debugging
        ctx.scratch["step_results"] = step_results
        ctx.scratch["profiles"] = self._profiles

        if plan.has_failed():
            ctx.fail("One or more execution steps failed")
        else:
            ctx.advance(Phase.DONE)

        return ctx

    # ── Step dispatch ────────────────────────────────────────────────────

    def _execute_step(self, step: ExecutionStep, prev: dict[int, str]) -> str:
        """Execute a single step — delegates to tool or transform path."""
        if step.step_type == "transform":
            return self._execute_transform(step, prev)
        return self._execute_tool(step, prev)

    # ── Transform steps (LLM-only, no tool) ──────────────────────────────

    def _execute_transform(self, step: ExecutionStep, prev: dict[int, str]) -> str:
        logger.info(f"Step {step.step_number}: TRANSFORM — {step.description}")
        step.status = "running"

        input_data = self._resolve_input(step, prev)
        if not input_data:
            step.status = "failed"
            step.error = "Transform step has no input data"
            step.result = f"Error: {step.error}"
            return step.result

        prompt = (
            f"Process this data according to the instruction.\n\n"
            f"INSTRUCTION: {step.description}\n\n"
            f"INPUT DATA:\n{input_data[:8000]}\n\n"
            f"OUTPUT: Return ONLY the transformed data as valid JSON. No explanations."
        )

        resp = self.llm.generate_json(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
        )

        if resp.get("error"):
            step.status = "failed"
            step.error = resp["error"]
            step.result = f"Transform failed: {step.error}"
            return step.result

        step.result = resp.get("content", "{}")
        step.status = "completed"
        logger.info(f"Step {step.step_number}: Transform completed")
        return step.result

    # ── Tool steps ───────────────────────────────────────────────────────

    def _execute_tool(self, step: ExecutionStep, prev: dict[int, str]) -> str:
        logger.info(f"Step {step.step_number}: {step.description} → {step.tool_name}")
        step.status = "running"

        # Validate tool exists
        self._load_registry()
        defn = self._registry.get(step.tool_name)
        if not defn:
            step.status = "failed"
            step.error = f"Tool {step.tool_name} not in registry"
            step.result = f"Error: {step.error}"
            return step.result

        tool_file = defn["file"]
        if not (self.tools_dir / tool_file).exists():
            step.status = "failed"
            step.error = f"Tool file missing: {tool_file}"
            step.result = f"Error: {step.error}"
            return step.result

        input_data = self._resolve_input(step, prev)
        args = self._infer_args(step, input_data, defn)
        logger.debug(f"Step {step.step_number} args = {args}")

        t0 = time.perf_counter()
        result = self.sandbox.execute_with_args(step.tool_name, tool_file, args)
        host_ms = (time.perf_counter() - t0) * 1000

        # Record profile
        profile = result.get("profile")
        if profile:
            self._profiles.setdefault(step.tool_name, []).append(profile)
            logger.info(
                f"Step {step.step_number} profile: "
                f"time={profile['execution_time_ms']:.1f}ms, "
                f"mem={profile['peak_memory_mb']:.3f}MB, "
                f"grade={profile['latency_grade']} "
                f"(round-trip {host_ms:.0f}ms)"
            )

        step.duration_ms = host_ms
        step.timestamp = datetime.now()

        if result["success"]:
            step.result = result["output"]
            step.status = "completed"
            logger.info(f"Step {step.step_number}: Completed")
            return step.result

        # Failure → try to recover
        error_msg = result.get("error", "Unknown error")
        logger.error(f"Step {step.step_number}: Failed — {error_msg}")

        retry = self._handle_failure(step, error_msg, input_data, defn, tool_file, prev)
        if retry is not None:
            return retry

        step.status = "failed"
        step.error = error_msg
        step.result = f"Error: {error_msg}"
        return step.result

    # ── Input resolution ─────────────────────────────────────────────────

    @staticmethod
    def _resolve_input(step: ExecutionStep, prev: dict[int, str]) -> str:
        """Resolve the input for a step from previous results or its description."""
        if step.input_from is not None and step.input_from in prev:
            return prev[step.input_from]
        if step.depends_on:
            return prev.get(step.depends_on[-1], step.description)
        return step.description

    # ── Arg inference ────────────────────────────────────────────────────

    def _infer_args(self, step: ExecutionStep, input_data: str, defn: dict) -> dict:
        """Extract tool arguments via schema introspection + LLM."""
        tool_path = self.tools_dir / defn.get("file", "")
        arg_names = self._arg_names_from_file(tool_path)
        arg_types = self._arg_types_from_file(tool_path)

        if not arg_names:
            return {"input": input_data}

        is_pipeline = input_data and input_data != step.description
        source_schema: dict = {}

        # Fast path: try direct mapping from structured pipeline data
        if is_pipeline:
            mapped = self._try_direct_mapping(arg_names, arg_types, input_data, step)
            if mapped is not None:
                return mapped
            # Build schema for pipeline-aware prompt
            try:
                parsed = (
                    json.loads(input_data)
                    if isinstance(input_data, str)
                    else input_data
                )
                source_schema = _infer_schema(parsed)
            except (json.JSONDecodeError, TypeError):
                pass

        # URL arg enrichment
        available_urls = self._search_urls(arg_names, step.description)

        # Choose the right prompt
        if is_pipeline and source_schema:
            prompt = get_pipeline_aware_arg_prompt(
                arg_names,
                arg_types,
                step.description,
                input_data,
                source_schema,
            )
        else:
            prompt = get_arg_extraction_prompt(
                arg_names,
                step.description,
                input_data,
                available_urls,
                arg_types,
            )

        resp = self.llm.generate_json(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
        )

        if resp.get("error"):
            logger.error(f"Arg inference failed: {resp['error']}")
            return {arg_names[0]: input_data}

        try:
            args = json.loads(resp["content"])
            return {k: v for k, v in args.items() if k in arg_names}
        except Exception as e:
            logger.error(f"Failed to parse LLM args: {e}")
            return {arg_names[0]: input_data}

    def _try_direct_mapping(
        self,
        arg_names: list[str],
        arg_types: dict,
        input_data: str,
        step: ExecutionStep,
    ) -> dict | None:
        """Attempt to map previous step output directly to tool args without LLM."""
        try:
            parsed = (
                json.loads(input_data) if isinstance(input_data, str) else input_data
            )
        except (json.JSONDecodeError, TypeError):
            return None

        mapped: dict[str, Any] = {}

        # If tool accepts 'data' and input is a dict with collection keys, pass through
        if "data" in arg_names and isinstance(parsed, dict):
            collection_keys = {"repos", "results", "items", "data", "labels", "entries"}
            if any(k in parsed for k in collection_keys):
                mapped["data"] = parsed

        # Try matching dict keys → arg names directly
        if isinstance(parsed, dict):
            for arg in arg_names:
                if arg in parsed and arg not in mapped:
                    mapped[arg] = parsed[arg]
                # Also check nested url fields
                if arg in ("url", "target_url", "source_url"):
                    for key in ("url", "urls", "link", "links"):
                        val = parsed.get(key)
                        if val:
                            mapped[arg] = val[0] if isinstance(val, list) else val
                            break

        if not mapped:
            return None

        # Fill remaining args via LLM (e.g. chart_type, title, etc.)
        remaining = [a for a in arg_names if a not in mapped]
        if remaining:
            prompt = get_chart_args_prompt(remaining, step.description)
            resp = self.llm.generate_json(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
            )
            if not resp.get("error"):
                try:
                    extras = json.loads(resp["content"])
                    for k, v in extras.items():
                        if k in remaining:
                            mapped[k] = v
                except Exception:
                    pass

        logger.info(f"Direct-mapped args: {list(mapped.keys())}")
        return mapped

    def _search_urls(self, arg_names: list[str], description: str) -> str:
        """Search API registry for relevant URLs if a URL arg is needed."""
        url_args = {"url", "target_url", "source_url", "webpage"}
        if not any(a in url_args for a in arg_names):
            return ""
        try:
            from utils.api_registry import APIRegistry

            reg = APIRegistry()
            urls = reg.search_urls(description, limit=3)
            if urls:
                return "\n".join(f"- {u['name']}: {u['url']}" for u in urls)
        except Exception as e:
            logger.warning(f"URL search failed: {e}")
        return ""

    # ── Failure handling ─────────────────────────────────────────────────

    def _handle_failure(
        self,
        step: ExecutionStep,
        error: str,
        input_data: str,
        defn: dict,
        tool_file: str,
        prev: dict[int, str],
    ) -> str | None:
        """Route failure to the appropriate retry strategy via the Reflector."""
        reflection = self.reflector.reflect(error)

        if not reflection.should_retry:
            logger.warning(f"Step {step.step_number}: Reflector says no retry")
            return None

        is_arg_error = self._ARG_ERROR_RX.search(error) is not None
        logger.info(
            f"Step {step.step_number}: Retrying "
            f"({'re-extract args' if is_arg_error else 'regenerate tool'})"
        )

        if is_arg_error:
            return self._retry_args(
                step, error, input_data, defn, tool_file, reflection.corrective_prompt
            )
        return self._retry_regenerate(step, error, input_data, prev)

    def _retry_args(
        self,
        step: ExecutionStep,
        error: str,
        input_data: str,
        defn: dict,
        tool_file: str,
        corrective: str,
    ) -> str | None:
        """Re-extract arguments using error context and retry."""
        enhanced = f"{input_data}\n\nPrevious error: {error}\n{corrective}"
        new_args = self._infer_args(step, enhanced, defn)
        logger.info(f"Step {step.step_number}: Retry args = {new_args}")

        result = self.sandbox.execute_with_args(step.tool_name, tool_file, new_args)
        if result["success"]:
            step.result = result["output"]
            step.status = "completed"
            self.reflector.record_outcome(
                error, self.reflector.classifier.classify(error)[0], True
            )
            logger.info(f"Step {step.step_number}: Retry succeeded (new args)")
            return step.result

        logger.warning(f"Step {step.step_number}: Arg retry failed")
        return None

    def _retry_regenerate(
        self,
        step: ExecutionStep,
        error: str,
        input_data: str,
        prev: dict[int, str],
    ) -> str | None:
        """Regenerate the tool via Toolsmith and retry."""
        if not self.toolsmith:
            logger.warning("No Toolsmith — cannot regenerate tool")
            return None

        sample = str(input_data)[:500] if input_data else "No input"
        regen_prompt = (
            f"Task: {step.description}\n\n"
            f"Input data sample:\n{sample}\n\n"
            f"Previous implementation failed with error:\n{error}\n\n"
            f"Create a tool that correctly handles this input format and fixes the error."
        )

        result_msg = self.toolsmith.create_tool(regen_prompt)
        logger.info(f"Step {step.step_number}: Toolsmith → {result_msg}")

        if "Error" in result_msg or "failed" in result_msg.lower():
            return None

        # Extract tool name from "Successfully created ClassName with tags [...]"
        match = re.search(r"created (\w+)", result_msg, re.IGNORECASE)
        if not match:
            return None

        new_name = match.group(1)
        self._load_registry()
        if new_name not in self._registry:
            return None

        step.tool_name = new_name
        defn = self._registry[new_name]
        tool_file = defn["file"]
        new_args = self._infer_args(step, input_data, defn)

        result = self.sandbox.execute_with_args(new_name, tool_file, new_args)
        if result["success"]:
            step.result = result["output"]
            step.status = "completed"
            logger.info(f"Step {step.step_number}: Retry succeeded with {new_name}")
            return step.result

        logger.warning(
            f"Step {step.step_number}: Regen retry failed — {result.get('error')}"
        )
        return None

    # ── Response synthesis ────────────────────────────────────────────────

    def _synthesize(self, query: str, raw: Any) -> str:
        """Use LLM to convert raw tool output into a human-readable response."""
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            data = raw

        if isinstance(data, dict) and "error" in data:
            return f"Error: {data['error']}"

        data_str = (
            json.dumps(data, indent=2) if isinstance(data, (dict, list)) else str(data)
        )
        prompt = get_response_synthesis_prompt(query, data_str)

        resp = self.llm.generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=0.3,
        )

        if resp.get("error"):
            logger.warning(f"Synthesis failed: {resp['error']}")
            return str(raw)

        return resp.get("content", str(raw))

    # ── AST introspection ────────────────────────────────────────────────

    @staticmethod
    def _arg_names_from_file(path: Path) -> list[str]:
        """Extract arg names from the tool's Args Pydantic model or run() signature."""
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except Exception:
            return []

        # Prefer Args class fields
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and "Args" in node.name:
                names = [
                    item.target.id
                    for item in node.body
                    if isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                ]
                if names:
                    return names

        # Fallback: run() params
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "run":
                return [a.arg for a in node.args.args if a.arg != "self"]

        return []

    @staticmethod
    def _arg_types_from_file(path: Path) -> dict[str, str]:
        """Extract arg type annotations from the Args class."""
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and "Args" in node.name:
                types: dict[str, str] = {}
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(
                        item.target, ast.Name
                    ):
                        name = item.target.id
                        ann = item.annotation
                        if isinstance(ann, ast.Name):
                            types[name] = ann.id
                        elif isinstance(ann, ast.Subscript) and isinstance(
                            ann.value, ast.Name
                        ):
                            base = ann.value.id
                            if base == "Literal":
                                vals = Executor._extract_literal_values(ann)
                                types[name] = f"Literal[{', '.join(vals)}]"
                            else:
                                types[name] = base
                        else:
                            types[name] = "Any"
                if types:
                    return types
        return {}

    @staticmethod
    def _extract_literal_values(subscript: ast.Subscript) -> list[str]:
        """Extract values from a ``Literal[...]`` annotation node."""
        values: list[str] = []
        try:
            sl = subscript.slice
            if isinstance(sl, ast.Tuple):
                for elt in sl.elts:
                    if isinstance(elt, ast.Constant):
                        values.append(repr(elt.value))
            elif isinstance(sl, ast.Constant):
                values.append(repr(sl.value))
        except Exception:
            pass
        return values

    # ── Registry ─────────────────────────────────────────────────────────

    def _load_registry(self) -> None:
        """Load tool definitions from workspace/registery.json."""
        if not self.registry_path.exists():
            logger.warning(f"Registry not found: {self.registry_path}")
            return
        try:
            text = self.registry_path.read_text(encoding="utf-8").strip()
            self._registry = json.loads(text) if text else {}
            logger.debug(f"Registry: {len(self._registry)} tools loaded")
        except Exception as e:
            logger.warning(f"Could not load registry: {e}")

    # ── Profiling stats ──────────────────────────────────────────────────

    def get_profiles(self, tool_name: str | None = None) -> list[dict]:
        """Return sandbox profiles, optionally filtered by tool name."""
        if tool_name:
            return self._profiles.get(tool_name, [])
        return [p for profs in self._profiles.values() for p in profs]

    def get_stats(self) -> dict:
        """Aggregate profiling statistics across all tools."""
        all_p = self.get_profiles()
        if not all_p:
            return {"count": 0, "tools": list(self._profiles.keys())}

        times = [p["execution_time_ms"] for p in all_p if p]
        mems = [p["peak_memory_mb"] for p in all_p if p]

        return {
            "count": len(all_p),
            "tools": list(self._profiles.keys()),
            "time_ms": {
                "min": min(times),
                "max": max(times),
                "mean": sum(times) / len(times),
            },
            "memory_mb": {
                "min": min(mems),
                "max": max(mems),
                "mean": sum(mems) / len(mems),
            },
            "success_rate": sum(1 for p in all_p if p.get("success")) / len(all_p),
        }

    def export_profiles(self, filepath: str | None = None) -> str:
        """Export all profiles to a JSON file."""
        if filepath is None:
            logs_dir = Path.cwd() / "logs"
            logs_dir.mkdir(exist_ok=True)
            filepath = str(logs_dir / f"profiles_{datetime.now():%Y%m%d_%H%M%S}.json")

        data = {
            "exported_at": datetime.now().isoformat(),
            "statistics": self.get_stats(),
            "profiles": self._profiles,
        }
        Path(filepath).write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.info(f"Profiles exported: {filepath}")
        return filepath
