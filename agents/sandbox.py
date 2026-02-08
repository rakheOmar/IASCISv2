"""Sandbox — Docker-based isolated tool execution with profiling and artifact collection."""

from __future__ import annotations

import ast
import base64
import json
import os
import threading
import time
from pathlib import Path

import docker
from docker.errors import ImageNotFound

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Import → PyPI mapping ───────────────────────────────────────────────────

STDLIB_MODULES = frozenset(
    {
        "abc",
        "argparse",
        "ast",
        "asyncio",
        "base64",
        "collections",
        "contextlib",
        "copy",
        "csv",
        "dataclasses",
        "datetime",
        "decimal",
        "difflib",
        "enum",
        "errno",
        "fnmatch",
        "fractions",
        "functools",
        "glob",
        "gzip",
        "hashlib",
        "heapq",
        "hmac",
        "html",
        "http",
        "importlib",
        "inspect",
        "io",
        "itertools",
        "json",
        "keyword",
        "logging",
        "math",
        "mimetypes",
        "operator",
        "os",
        "pathlib",
        "pickle",
        "platform",
        "pprint",
        "queue",
        "random",
        "re",
        "shutil",
        "signal",
        "socket",
        "sqlite3",
        "ssl",
        "stat",
        "string",
        "struct",
        "subprocess",
        "sys",
        "tempfile",
        "textwrap",
        "threading",
        "time",
        "traceback",
        "typing",
        "typing_extensions",
        "unittest",
        "urllib",
        "uuid",
        "warnings",
        "weakref",
        "xml",
        "zipfile",
        "zlib",
    }
)

IMPORT_TO_PYPI = {
    "bs4": "beautifulsoup4",
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "dotenv": "python-dotenv",
}

ESSENTIAL_PACKAGES = {"pydantic", "numpy", "requests", "pandas", "beautifulsoup4"}

# ── Host env keys forwarded to sandbox ───────────────────────────────────────

_FORWARDED_ENV_KEYS = (
    "SERP_API_KEY",
    "HF_TOKEN",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
)


# ── Dependency extraction ────────────────────────────────────────────────────


def extract_dependencies(tool_path: Path) -> set[str]:
    """Parse a Python file's AST to extract pip-installable dependencies."""
    try:
        tree = ast.parse(tool_path.read_text(encoding="utf-8"))
    except SyntaxError as e:
        logger.error(f"Syntax error parsing {tool_path}: {e}")
        return set()

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])

    return {
        IMPORT_TO_PYPI.get(pkg, pkg) for pkg in imports if pkg not in STDLIB_MODULES
    }


# ── Runner template ─────────────────────────────────────────────────────────

_RUNNER_TEMPLATE = r"""
import sys, json, time, tracemalloc, traceback, os, shutil, base64
from pathlib import Path

sys.path.insert(0, "/tools")

# Snapshot files before execution
files_before = set()
for root, _, files in os.walk("/tools"):
    for f in files:
        if not f.startswith("_runner_"):
            files_before.add(os.path.join(root, f))

from {module} import *

# Find the tool class (has `name` + `run`, is not an Args schema)
tool_class = None
for _name, obj in list(globals().items()):
    if not isinstance(obj, type) or "Args" in _name or _name in ("BaseModel", "Tool"):
        continue
    if hasattr(obj, "name") and hasattr(obj, "run"):
        tool_class = obj
        break
    if hasattr(obj, "run") and callable(getattr(obj, "run", None)):
        tool_class = obj

if tool_class is None:
    print(json.dumps({{"error": "No Tool class found", "profile": None, "artifacts": []}}))
    sys.exit(1)

class _Enc(json.JSONEncoder):
    def default(self, o):
        try: return super().default(o)
        except TypeError: return str(o)

try:
    tracemalloc.start()
    t0 = time.perf_counter()
    mem0 = tracemalloc.get_traced_memory()[0]

    args = json.loads(base64.b64decode("{args_b64}").decode())
    result = tool_class().run(**args)

    dt_ms = (time.perf_counter() - t0) * 1000
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Detect new files
    files_after = set()
    for root, _, files in os.walk("/tools"):
        for f in files:
            if not f.startswith("_runner_"):
                files_after.add(os.path.join(root, f))
    cwd = os.getcwd()
    if os.path.isdir(cwd):
        for f in os.listdir(cwd):
            p = os.path.join(cwd, f)
            if os.path.isfile(p) and not f.startswith("_runner_"):
                files_after.add(p)

    artifacts = []
    for src in files_after - files_before:
        if os.path.isfile(src):
            try:
                shutil.copy2(src, f"/output/{{os.path.basename(src)}}")
                artifacts.append(os.path.basename(src))
            except Exception:
                pass

    peak_mb = peak / 1048576
    grade = "fast" if dt_ms < 10 else "moderate" if dt_ms < 100 else "slow" if dt_ms < 1000 else "critical"
    efficiency = round(min(1.0, max(0.0,
        max(0, 1 - dt_ms / 1000) * 0.5 + max(0, 1 - peak_mb / 100) * 0.4 + 0.1
    )), 4)

    print(json.dumps({{
        "success": True, "result": result, "artifacts": artifacts,
        "profile": {{
            "tool_name": "{tool_name}", "execution_time_ms": round(dt_ms, 3),
            "peak_memory_mb": round(peak_mb, 4),
            "memory_delta_mb": round((cur - mem0) / 1048576, 4),
            "latency_grade": grade, "efficiency_score": efficiency, "success": True,
        }},
    }}, cls=_Enc))

except Exception as e:
    try:
        dt_ms = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        peak_mb = peak / 1048576
    except Exception:
        dt_ms = 0; peak_mb = 0

    print(json.dumps({{
        "error": str(e), "traceback": traceback.format_exc(), "artifacts": [],
        "profile": {{
            "tool_name": "{tool_name}", "execution_time_ms": round(dt_ms, 3),
            "peak_memory_mb": round(peak_mb, 4), "memory_delta_mb": 0,
            "latency_grade": "critical", "success": False, "error_message": str(e),
        }},
    }}))
"""


# ── Sandbox ──────────────────────────────────────────────────────────────────


class Sandbox:
    """Docker-based sandbox for isolated tool execution with profiling."""

    def __init__(
        self,
        tools_dir: Path | str | None = None,
        output_dir: Path | str | None = None,
        image: str = "python:3.11-slim",
    ):
        workspace = Path.cwd() / "workspace"
        self.tools_dir = (
            Path(tools_dir).resolve() if tools_dir else (workspace / "tools")
        )
        self.output_dir = (
            Path(output_dir).resolve() if output_dir else (workspace / "outputs")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.image = image
        self.client: docker.DockerClient | None = None
        self.container = None
        self._installed_deps: set[str] = set()
        logger.info(f"Sandbox: tools={self.tools_dir}, output={self.output_dir}")

    # ── Lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the sandbox Docker container."""
        try:
            self.client = docker.from_env()
        except docker.errors.DockerException as e:
            logger.error(f"Docker connection failed: {e}")
            raise

        try:
            self.client.images.get(self.image)
        except ImageNotFound:
            logger.info(f"Pulling {self.image}...")
            self.client.images.pull(self.image)

        self.container = self.client.containers.run(
            self.image,
            command="tail -f /dev/null",
            volumes={
                str(self.tools_dir): {"bind": "/tools", "mode": "ro"},
                str(self.output_dir): {"bind": "/output", "mode": "rw"},
            },
            working_dir="/tools",
            detach=True,
            remove=True,
            network_mode="bridge",
            dns=["8.8.8.8", "8.8.4.4"],
        )
        logger.info(f"Container started: {self.container.short_id}")

        # Background pre-install
        threading.Thread(target=self._pre_install_essentials, daemon=True).start()

    def stop(self) -> None:
        """Stop and remove the container."""
        if self.container:
            try:
                self.container.stop(timeout=5)
                logger.info(f"Container stopped: {self.container.short_id}")
            except Exception as e:
                logger.warning(f"Error stopping container: {e}")
            self.container = None
        self._installed_deps.clear()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    # ── Tool test (used by Toolsmith) ────────────────────────────────────

    def run_tool_test(self, tool_file: str) -> dict:
        """Run `python tool_file.py` which triggers `test_tool()` via __main__."""
        if not self.container:
            return {"success": False, "error": "Sandbox not started", "output": ""}

        tool_path = self.tools_dir / tool_file
        if not tool_path.exists():
            return {
                "success": False,
                "error": f"Tool not found: {tool_file}",
                "output": "",
            }

        deps = extract_dependencies(tool_path) | {"pydantic"}
        self._install_deps(deps)

        logger.info(f"Testing: {tool_file}")
        try:
            exit_code, output = self.container.exec_run(
                f"python /tools/{tool_file}",
                stderr=True,
            )
            output_str = output.decode() if output else ""

            if exit_code == 0:
                logger.info(f"Test passed: {tool_file}")
                return {"success": True, "output": output_str, "error": ""}
            else:
                logger.error(f"Test failed: {tool_file}")
                return {"success": False, "output": "", "error": output_str}
        except Exception as e:
            logger.error(f"Test error: {e}")
            return {"success": False, "output": "", "error": str(e)}

    # ── Tool execution with args (used by Executor) ─────────────────────

    def execute_with_args(self, tool_name: str, tool_file: str, args: dict) -> dict:
        """Execute a tool with arguments inside the sandbox. Returns profiled result."""
        if not self.container:
            return {
                "success": False,
                "error": "Sandbox not started",
                "output": "",
                "profile": None,
            }

        tool_path = self.tools_dir / tool_file
        if not tool_path.exists():
            return {
                "success": False,
                "error": f"Tool not found: {tool_file}",
                "output": "",
                "profile": None,
            }

        # Install deps
        deps = extract_dependencies(tool_path) | {"pydantic"}
        self._install_deps(deps)

        # Build runner
        args_b64 = base64.b64encode(json.dumps(args).encode()).decode()
        runner_code = _RUNNER_TEMPLATE.format(
            module=tool_path.stem,
            tool_name=tool_name,
            args_b64=args_b64,
        )

        runner_name = f"_runner_{tool_name}.py"
        runner_path = self.tools_dir / runner_name
        runner_path.write_text(runner_code, encoding="utf-8")

        logger.info(f"Executing {tool_name} with args: {list(args.keys())}")

        # Forward host env keys
        container_env = {k: v for k in _FORWARDED_ENV_KEYS if (v := os.environ.get(k))}

        try:
            exit_code, output = self.container.exec_run(
                f"python /tools/{runner_name}",
                environment=container_env,
                stderr=True,
            )
            output_str = output.decode() if output else ""
            return self._parse_runner_output(output_str, exit_code)

        except Exception as e:
            logger.error(f"Execution error: {e}")
            return {"success": False, "output": "", "error": str(e), "profile": None}
        finally:
            if runner_path.exists():
                runner_path.unlink()

    # ── Simple execution (no args) ───────────────────────────────────────

    def execute(self, tool_file: str, input_data: str = "") -> dict:
        """Execute a tool file with INPUT_DATA env var."""
        if not self.container:
            return {"success": False, "error": "Sandbox not started", "output": ""}

        tool_path = self.tools_dir / tool_file
        if not tool_path.exists():
            return {
                "success": False,
                "error": f"Tool not found: {tool_file}",
                "output": "",
            }

        deps = extract_dependencies(tool_path)
        if deps:
            self._install_deps(deps)

        logger.info(f"Executing: {tool_file}")
        try:
            exit_code, output = self.container.exec_run(
                f"python /tools/{tool_file}",
                environment={"INPUT_DATA": input_data},
                stderr=True,
            )
            output_str = output.decode() if output else ""

            if exit_code == 0:
                return {"success": True, "output": output_str, "error": ""}
            else:
                return {"success": False, "output": "", "error": output_str}
        except Exception as e:
            logger.error(f"Execution error: {e}")
            return {"success": False, "output": "", "error": str(e)}

    # ── Private ──────────────────────────────────────────────────────────

    def _install_deps(self, deps: set[str]) -> None:
        """Install pip packages not yet installed in the container."""
        new = [d for d in deps if d not in self._installed_deps]
        if not new:
            return

        logger.info(f"Installing: {' '.join(new)}")
        exit_code, output = self.container.exec_run(
            f"pip install -q {' '.join(new)}",
            stderr=True,
        )
        if exit_code != 0:
            logger.warning(f"pip install failed: {output.decode()}")
        else:
            self._installed_deps.update(new)
            if "nltk" in new:
                self.container.exec_run(
                    "python -c \"import nltk; nltk.download('punkt_tab', quiet=True); "
                    "nltk.download('punkt', quiet=True); nltk.download('stopwords', quiet=True)\""
                )

    def _pre_install_essentials(self) -> None:
        """Background pre-install of common packages."""
        try:
            time.sleep(1)
            self._install_deps(ESSENTIAL_PACKAGES)
            logger.info("Essential packages pre-installed")
        except Exception as e:
            logger.warning(f"Pre-install failed: {e}")

    def _parse_runner_output(self, output_str: str, exit_code: int) -> dict:
        """Parse the JSON output from the runner script."""
        try:
            # Find last valid JSON line
            json_line = None
            for line in reversed(output_str.strip().split("\n")):
                try:
                    json.loads(line)
                    json_line = line
                    break
                except (json.JSONDecodeError, ValueError):
                    continue

            if not json_line:
                raise ValueError("No valid JSON in output")

            data = json.loads(json_line)
            profile = data.get("profile")
            artifacts = data.get("artifacts", [])

            if artifacts:
                logger.info(f"Artifacts: {artifacts}")

            if "error" in data:
                return {
                    "success": False,
                    "error": data["error"],
                    "output": "",
                    "profile": profile,
                    "artifacts": artifacts,
                }

            result = data.get("result", output_str)
            if isinstance(result, (dict, list)):
                result = json.dumps(result)
            elif not isinstance(result, str):
                result = str(result)

            return {
                "success": True,
                "output": result,
                "error": "",
                "profile": profile,
                "artifacts": artifacts,
            }

        except Exception as e:
            logger.warning(f"Failed to parse runner output: {e}")
            if exit_code == 0:
                return {
                    "success": True,
                    "output": output_str,
                    "error": "",
                    "profile": None,
                }
            return {
                "success": False,
                "output": "",
                "error": output_str,
                "profile": None,
            }
