"""Toolsmith — generates, validates, and registers new tools via LLM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from schema.context import ForgeAttempt, ToolForgeState
from utils.api_registry import format_all_sources_for_prompt
from utils.llm import get_llm
from utils.logger import get_logger
from utils.prompts import get_tool_generator_prompt

if TYPE_CHECKING:
    from agents.gatekeeper import Gatekeeper
    from agents.sandbox import Sandbox
    from utils.knowledge_graph import KnowledgeGraph

logger = get_logger(__name__)

# ── Typo corrections for common LLM mistakes ────────────────────────────────

_TYPO_FIXES = {
    "Beautifulsoup": "BeautifulSoup",
    "beautifulsoup": "BeautifulSoup",
    "BeautifulSoup4": "BeautifulSoup",
    "import beautifulsoup": "from bs4 import BeautifulSoup",
    "import BeautifulSoup": "from bs4 import BeautifulSoup",
    "from beautifulsoup": "from bs4",
    "from BeautifulSoup": "from bs4",
    "Pydantic": "pydantic",
    "BaseModel.": "BaseModel,",
}


class Toolsmith:
    """Generates tool code via LLM, validates through Gatekeeper + Sandbox, registers in KG."""

    def __init__(
        self,
        knowledge_graph: KnowledgeGraph | None = None,
        gatekeeper: Gatekeeper | None = None,
        sandbox: Sandbox | None = None,
        max_retries: int = 2,
        model: str = "groq/llama-3.3-70b-versatile",
    ):
        self.kg = knowledge_graph
        self.gatekeeper = gatekeeper
        self.sandbox = sandbox
        self.max_retries = max_retries

        self.llm = get_llm(model)

        self.workspace_root = Path.cwd() / "workspace"
        self.tools_dir = self.workspace_root / "tools"
        self.tools_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Toolsmith initialized")

    # ── Public API ───────────────────────────────────────────────────────

    def create_tool(self, requirement: str) -> str:
        """
        Generate a tool for the given requirement.

        Returns a result string like:
            "Successfully created ClassName with tags [...]"
            "Tool creation failed after N attempts: ..."

        The Orchestrator parses this string to extract the tool name.
        """
        start = time.perf_counter()
        logger.info(f"Request: '{requirement[:80]}...'")

        forge = ToolForgeState(tool_name="", description=requirement)
        last_error: str | None = None

        for attempt_num in range(1, self.max_retries + 2):
            logger.info(
                f"Generating tool (attempt {attempt_num}/{self.max_retries + 1})..."
            )

            attempt = ForgeAttempt(attempt=attempt_num)

            try:
                # 1. Generate code via LLM
                tool_data = self._generate(requirement, last_error)
                if not tool_data:
                    last_error = "LLM returned empty/invalid response"
                    attempt.sandbox_error = last_error
                    forge.attempts.append(attempt)
                    continue

                attempt.toolsmith_output = tool_data
                class_name = tool_data["class_name"]
                file_name = tool_data["filename"]
                tool_code = self._fix_typos(tool_data["code"])
                forge.tool_name = class_name

                # 2. Gatekeeper validation
                if self.gatekeeper:
                    gk_result = self.gatekeeper.validate(tool_code)
                    attempt.gatekeeper_pass = gk_result.is_safe
                    attempt.gatekeeper_notes = (
                        "; ".join(gk_result.violations) if not gk_result.is_safe else ""
                    )

                    if not gk_result.is_safe:
                        last_error = f"Gatekeeper rejected: {attempt.gatekeeper_notes}"
                        logger.warning(last_error)
                        forge.attempts.append(attempt)
                        continue

                # 3. Write tool file
                file_path = self.tools_dir / file_name
                file_path.write_text(tool_code, encoding="utf-8")
                logger.info(f"Tool saved: {file_path}")

                # 4. Sandbox verification
                if self.sandbox:
                    test_result = self.sandbox.run_tool_test(file_name)
                    attempt.sandbox_pass = test_result["success"]

                    if not test_result["success"]:
                        last_error = test_result.get("error", "Unknown sandbox error")
                        attempt.sandbox_error = last_error
                        logger.warning(
                            f"Sandbox failed (attempt {attempt_num}): {last_error}"
                        )
                        forge.attempts.append(attempt)
                        continue

                    logger.info(f"Sandbox passed: {class_name}")
                else:
                    attempt.sandbox_pass = None  # no sandbox configured

                # 5. Register in Knowledge Graph
                forge.resolved = True
                forge.final_path = str(file_path)
                forge.attempts.append(attempt)

                metadata = {
                    "file": file_name,
                    "description": requirement,
                    "tags": tool_data.get("tags", []),
                    "input_types": tool_data.get("input_types", []),
                    "output_types": tool_data.get("output_types", []),
                    "domain": tool_data.get("domain", ""),
                    "status": "active",
                    "created_at": time.time(),
                    "use_count": 0,
                }

                if self.kg:
                    self.kg.register_tool(class_name, metadata)

                elapsed = (time.perf_counter() - start) * 1000
                logger.info(
                    f"Successfully created {class_name} in {elapsed:.0f}ms ({attempt_num} attempt(s))"
                )

                return f"Successfully created {class_name} with tags {tool_data.get('tags', [])}"

            except Exception as e:
                last_error = str(e)
                logger.error(f"Attempt {attempt_num} failed: {last_error}")

                if "429" in last_error or "rate_limit" in last_error.lower():
                    time.sleep(5)

                attempt.sandbox_error = last_error
                forge.attempts.append(attempt)

        return (
            f"Tool creation failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def forge(self, forge_state: ToolForgeState) -> ToolForgeState:
        """
        Run the full forge loop on an existing ToolForgeState.
        Used by the Orchestrator when it needs fine-grained control over the loop.
        """
        result_str = self.create_tool(forge_state.description)

        # If create_tool succeeded, extract the name
        if result_str.startswith("Successfully created"):
            parts = result_str.split()
            if len(parts) >= 3:
                forge_state.tool_name = parts[2]
            forge_state.resolved = True
            forge_state.final_path = str(self.tools_dir / f"{forge_state.tool_name}.py")

        return forge_state

    # ── Private ──────────────────────────────────────────────────────────

    def _generate(
        self, requirement: str, previous_error: str | None = None
    ) -> dict[str, Any] | None:
        """Call LLM to generate tool JSON."""
        existing_code = self._load_existing_tools_context()
        available_apis = format_all_sources_for_prompt(
            requirement, api_limit=4, url_limit=2
        )

        system_prompt = get_tool_generator_prompt(
            existing_code, available_apis=available_apis
        )

        if previous_error:
            user_msg = (
                f"Create a tool for: {requirement}\n\n"
                f"PREVIOUS ATTEMPT FAILED with error:\n{previous_error}\n\n"
                f"Fix the code to resolve this error."
            )
        else:
            user_msg = f"Create a tool for: {requirement}"

        response = self.llm.generate_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=4096,
        )

        if response.get("error"):
            logger.warning(f"LLM error: {response['error']}")
            if "429" in str(response["error"]):
                time.sleep(5)
            return None

        try:
            data = json.loads(response["content"])
            # Validate required keys
            for key in ("class_name", "filename", "code"):
                if key not in data:
                    logger.warning(f"Missing key '{key}' in LLM response")
                    return None
            return data
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            return None

    def _load_existing_tools_context(self) -> str:
        """Load existing tool code for style reference in prompt."""
        # Try to find any existing tool file for context
        tool_files = list(self.tools_dir.glob("*.py"))
        if not tool_files:
            return "# No existing tools yet"

        # Use the first tool as reference
        try:
            return tool_files[0].read_text(encoding="utf-8")[:2000]
        except Exception:
            return "# Could not read existing tools"

    @staticmethod
    def _fix_typos(code: str) -> str:
        """Fix common LLM typos in generated code."""
        for typo, fix in _TYPO_FIXES.items():
            code = code.replace(typo, fix)
        return code
