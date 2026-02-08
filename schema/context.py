"""Pipeline context — the single state object that flows through every agent."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────


class Phase(str, Enum):
    """Current pipeline stage."""

    IDLE = "idle"
    ROUTING = "routing"  # Classifying DIRECT_RESPONSE vs COMPLEX_TASK
    DECOMPOSE = "decompose"  # Orchestrator breaking down the task
    TOOL_SEARCH = "tool_search"  # Looking up tools in Knowledge Base
    TOOL_FORGE = "tool_forge"  # Toolsmith + Gatekeeper + Sandbox loop
    EXECUTE = "execute"  # Executor running tool calls
    SYNTHESIZE = "synthesize"  # Building final human-readable response
    DONE = "done"
    FAILED = "failed"


class Domain(str, Enum):
    """Tool domains matching Toolsmith categories."""

    MATH = "math"
    TEXT = "text"
    FILE = "file"
    WEB = "web"
    VISUALIZATION = "visualization"
    DATA = "data"
    SYSTEM = "system"
    CONVERSION = "conversion"
    SEARCH = "search"


class SubTaskStatus(str, Enum):
    PENDING = "pending"
    TOOLS_FOUND = "tools_found"
    FORGING = "forging"
    READY = "ready"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


# ── Tool Forge State ─────────────────────────────────────────────────────────


class ForgeAttempt(BaseModel):
    """Single Toolsmith → Gatekeeper → Sandbox cycle."""

    attempt: int = 1
    toolsmith_output: dict[str, Any] | None = None
    gatekeeper_pass: bool | None = None
    gatekeeper_notes: str = ""
    sandbox_pass: bool | None = None
    sandbox_error: str = ""
    reflector_fix: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ToolForgeState(BaseModel):
    """Tracks the full Toolsmith → Gatekeeper → Sandbox → Reflector loop for one tool."""

    tool_name: str
    description: str = ""
    attempts: list[ForgeAttempt] = Field(default_factory=list)
    max_retries: int = 3
    resolved: bool = False
    final_path: str | None = None  # workspace/tools/<name>.py on success

    @property
    def current_attempt(self) -> int:
        return len(self.attempts)

    @property
    def retries_left(self) -> int:
        return max(0, self.max_retries - self.current_attempt)


# ── Sub-Task (from Orchestrator decomposition) ──────────────────────────────


class SubTask(BaseModel):
    """One unit of work produced by the Orchestrator's decompose step."""

    id: str = Field(..., description="Unique subtask ID like 'st_1', 'st_2'")
    description: str = Field(..., description="What this subtask needs to do")
    domain: Domain = Field(..., description="Primary domain for this subtask")
    step_type: str = Field(
        "tool",
        alias="type",
        description="'tool' for external actions, 'transform' for LLM data processing",
    )
    depends_on: list[str] = Field(
        default_factory=list, description="IDs of subtasks this depends on"
    )
    input_from: str | None = Field(
        None, description="Which subtask's output to use as input"
    )
    output_format: str = Field("", description="Expected output format hint")
    status: SubTaskStatus = SubTaskStatus.PENDING
    tools_found: list[str] = Field(default_factory=list)
    forge_states: list[ToolForgeState] = Field(default_factory=list)
    result: Any = None
    error: str = ""

    model_config = {"populate_by_name": True}


class DecompositionResult(BaseModel):
    """Raw LLM output after decomposition — parsed into SubTasks."""

    original_query: str
    subtasks: list[SubTask]


# ── Tool Match (from Knowledge Base lookup) ──────────────────────────────────


class ToolMatch(BaseModel):
    """A tool matched to a subtask from the Knowledge Base."""

    subtask_id: str
    tool_name: str
    tool_file: str
    matched: bool
    confidence: float


# ── Execution Step / Plan (Executor Agent) ───────────────────────────────────


class ExecutionStep(BaseModel):
    """Single step in the execution plan."""

    step_number: int
    subtask_id: str
    description: str
    tool_name: str
    step_type: str = Field("tool", description="'tool' or 'transform'")
    tool_args_template: dict[str, Any] = Field(default_factory=dict)
    expected_output: str = ""
    depends_on: list[int] = Field(default_factory=list)
    input_from: int | None = Field(
        None, description="Step number to get input data from"
    )
    result: Any = None
    error: str = ""
    status: str = "pending"
    duration_ms: float = 0.0
    timestamp: datetime | None = None


class ExecutionPlan(BaseModel):
    """Ordered execution plan passed to the Executor."""

    original_query: str
    steps: list[ExecutionStep]

    def get_ready_steps(self) -> list[ExecutionStep]:
        """Return steps whose dependencies are all completed."""
        completed = {s.step_number for s in self.steps if s.status == "completed"}
        return [
            s
            for s in self.steps
            if s.status == "pending" and all(d in completed for d in s.depends_on)
        ]

    def is_complete(self) -> bool:
        return all(s.status == "completed" for s in self.steps)

    def has_failed(self) -> bool:
        return any(s.status == "failed" for s in self.steps)


# ── Top-Level Pipeline Context ───────────────────────────────────────────────


class PipelineContext(BaseModel):
    """
    The single state object that every agent reads from and writes to.

    Lifecycle:
        Input
        → Orchestrator.route      (DIRECT_RESPONSE → skip to synthesize, COMPLEX_TASK → continue)
        → Orchestrator.decompose  (fills subtasks via DecompositionResult)
        → Knowledge Base lookup   (fills tool_matches, updates subtask.tools_found)
        → Tool Forge loop         (fills forge_states for missing tools)
        → Executor                (builds & runs ExecutionPlan)
        → Synthesize              (final human-readable output)
        → Output
    """

    # ── identity ──
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # ── input / output ──
    user_input: str = ""
    final_output: Any = None

    # ── routing ──
    route: str = ""  # "DIRECT_RESPONSE" or "COMPLEX_TASK"

    # ── pipeline phase ──
    phase: Phase = Phase.IDLE

    # ── orchestrator ──
    subtasks: list[SubTask] = Field(default_factory=list)

    # ── knowledge base ──
    tool_matches: list[ToolMatch] = Field(default_factory=list)

    # ── executor ──
    execution_plan: ExecutionPlan | None = None

    # ── scratch pad — agents can stash arbitrary k/v data here ──
    scratch: dict[str, Any] = Field(default_factory=dict)

    # ── error tracking ──
    errors: list[str] = Field(default_factory=list)

    # ─── helpers ─────────────────────────────────────────────────────────

    def advance(self, phase: Phase) -> None:
        """Move pipeline to the next phase."""
        self.phase = phase

    def add_subtask(self, subtask: SubTask) -> SubTask:
        """Append a subtask (already constructed from decomposition)."""
        self.subtasks.append(subtask)
        return subtask

    def get_subtask(self, subtask_id: str) -> SubTask | None:
        return next((s for s in self.subtasks if s.id == subtask_id), None)

    def fail(self, reason: str) -> None:
        self.errors.append(reason)
        self.phase = Phase.FAILED

    @property
    def is_done(self) -> bool:
        return self.phase in (Phase.DONE, Phase.FAILED)

    @property
    def is_direct(self) -> bool:
        return self.route == "DIRECT_RESPONSE"

    @property
    def pending_subtasks(self) -> list[SubTask]:
        return [
            s
            for s in self.subtasks
            if s.status not in (SubTaskStatus.DONE, SubTaskStatus.FAILED)
        ]

    @property
    def missing_tools(self) -> list[SubTask]:
        """Subtasks that need tools but have none found yet."""
        return [
            s
            for s in self.subtasks
            if s.step_type == "tool"
            and not s.tools_found
            and s.status == SubTaskStatus.PENDING
        ]
