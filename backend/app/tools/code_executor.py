from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import (
    ENABLE_EXPERIMENT_EXECUTION,
    EXPERIMENT_TIMEOUT,
    EXPERIMENT_RUNS_DIR,
)
from ..state import ExperimentPlan, ExperimentResult


logger = logging.getLogger(__name__)


# ============================================================
# CONSTANTS
# ============================================================

RESULT_FILE_NAME = "arda_result.json"
SOURCE_FILE_NAME = "experiment.py"
STDOUT_FILE_NAME = "stdout.txt"
STDERR_FILE_NAME = "stderr.txt"
METADATA_FILE_NAME = "execution_metadata.json"

RESULT_MARKER = "ARDA_RESULT_JSON="

MAX_OUTPUT_SIZE = 5 * 1024 * 1024  # 5 MB
MAX_RESULT_FILE_SIZE = 2 * 1024 * 1024  # 2 MB


# ============================================================
# EXCEPTIONS
# ============================================================


class ExperimentExecutionError(Exception):
    """Base exception for experiment execution errors."""


class ExperimentExecutionDisabledError(
    ExperimentExecutionError
):
    """Raised when experiment execution is disabled."""


class ExperimentValidationError(
    ExperimentExecutionError
):
    """Raised when generated experiment code is invalid."""


class ExperimentTimeoutError(
    ExperimentExecutionError
):
    """Raised when an experiment exceeds the configured timeout."""


# ============================================================
# TIME UTILITIES
# ============================================================


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso() -> str:
    return _utc_now().isoformat()


# ============================================================
# FILE UTILITIES
# ============================================================


def _safe_run_id() -> str:
    timestamp = _utc_now().strftime("%Y%m%d_%H%M%S")
    random_part = uuid.uuid4().hex[:8]

    return f"run_{timestamp}_{random_part}"


def _create_run_directory(run_id: str) -> Path:
    EXPERIMENT_RUNS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir = EXPERIMENT_RUNS_DIR / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_dir


def _write_text(
    path: Path,
    content: str,
) -> None:
    path.write_text(
        content,
        encoding="utf-8",
    )


def _write_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )


# ============================================================
# CODE VALIDATION
# ============================================================


# These are defense-in-depth restrictions.
#
# They are NOT a security boundary.
#
# LLM-generated Python must not be considered trustworthy merely
# because it passes this validation. Production deployments should
# execute experiments inside a hardened container/VM sandbox with
# network and filesystem restrictions.
#
# The current implementation intentionally blocks common high-risk
# operations before local execution.


BLOCKED_IMPORTS = {
    "subprocess",
    "socket",
    "ctypes",
    "multiprocessing",
    "asyncio.subprocess",
    "pty",
    "telnetlib",
    "ftplib",
    "paramiko",
}

BLOCKED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "breakpoint",
}

BLOCKED_ATTRIBUTE_CALLS = {
    "system",
    "popen",
    "spawn",
    "fork",
    "forkserver",
}


def _get_dotted_name(
    node: ast.AST,
) -> str | None:
    if isinstance(node, ast.Name):
        return node.id

    if isinstance(node, ast.Attribute):
        parent = _get_dotted_name(node.value)

        if parent:
            return f"{parent}.{node.attr}"

        return node.attr

    return None


def _validate_python_ast(
    source_code: str,
) -> None:
    try:
        tree = ast.parse(
            source_code,
            filename=SOURCE_FILE_NAME,
            mode="exec",
        )
    except SyntaxError as exc:
        raise ExperimentValidationError(
            f"Experiment code contains a syntax error: {exc}"
        ) from exc

    for node in ast.walk(tree):

        # ----------------------------------------------------
        # Imports
        # ----------------------------------------------------

        if isinstance(node, ast.Import):
            for alias in node.names:
                module_name = alias.name

                root_module = module_name.split(".")[0]

                if (
                    module_name in BLOCKED_IMPORTS
                    or root_module in BLOCKED_IMPORTS
                ):
                    raise ExperimentValidationError(
                        f"Blocked import detected: {module_name}"
                    )

        elif isinstance(node, ast.ImportFrom):
            module_name = node.module or ""
            root_module = module_name.split(".")[0]

            if (
                module_name in BLOCKED_IMPORTS
                or root_module in BLOCKED_IMPORTS
            ):
                raise ExperimentValidationError(
                    f"Blocked import detected: {module_name}"
                )

        # ----------------------------------------------------
        # Dangerous function calls
        # ----------------------------------------------------

        elif isinstance(node, ast.Call):

            function_name = _get_dotted_name(
                node.func
            )

            if not function_name:
                continue

            if function_name in BLOCKED_CALLS:
                raise ExperimentValidationError(
                    f"Blocked function call detected: "
                    f"{function_name}"
                )

            final_name = function_name.split(".")[-1]

            if final_name in BLOCKED_ATTRIBUTE_CALLS:
                raise ExperimentValidationError(
                    f"Blocked system operation detected: "
                    f"{function_name}"
                )


def _validate_experiment_code(
    source_code: str,
) -> None:
    if not source_code.strip():
        raise ExperimentValidationError(
            "Experiment code is empty."
        )

    if len(source_code.encode("utf-8")) > MAX_OUTPUT_SIZE:
        raise ExperimentValidationError(
            "Experiment source code is too large."
        )

    _validate_python_ast(source_code)


# ============================================================
# RESULT NORMALIZATION
# ============================================================


def _to_float_dict(
    value: Any,
) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}

    result: dict[str, float] = {}

    for key, raw_value in value.items():
        try:
            result[str(key)] = float(raw_value)
        except (
            TypeError,
            ValueError,
        ):
            continue

    return result


def _normalize_result_payload(
    payload: dict[str, Any],
) -> dict[str, Any]:
    normalized = dict(payload)

    normalized["metrics"] = _to_float_dict(
        payload.get("metrics", {})
    )

    normalized["baseline_results"] = _to_float_dict(
        payload.get("baseline_results", {})
    )

    normalized["proposed_results"] = _to_float_dict(
        payload.get("proposed_results", {})
    )

    return normalized


# ============================================================
# RESULT FILE PARSING
# ============================================================


def _load_result_file(
    run_dir: Path,
) -> dict[str, Any]:
    result_path = run_dir / RESULT_FILE_NAME

    if not result_path.exists():
        return {}

    if result_path.stat().st_size > MAX_RESULT_FILE_SIZE:
        logger.warning(
            "Experiment result file exceeds configured size limit."
        )

        return {}

    try:
        data = json.loads(
            result_path.read_text(
                encoding="utf-8"
            )
        )

    except (
        OSError,
        json.JSONDecodeError,
    ) as exc:
        logger.warning(
            "Could not parse experiment result file: %s",
            exc,
        )

        return {}

    if not isinstance(data, dict):
        logger.warning(
            "Experiment result file must contain a JSON object."
        )

        return {}

    return _normalize_result_payload(data)


def _parse_result_marker(
    stdout: str,
) -> dict[str, Any]:
    """
    Supports experiments that emit:

        ARDA_RESULT_JSON={"metrics": {...}}

    on stdout.
    """

    for line in reversed(
        stdout.splitlines()
    ):
        line = line.strip()

        if not line.startswith(RESULT_MARKER):
            continue

        raw_json = line[
            len(RESULT_MARKER):
        ].strip()

        try:
            payload = json.loads(raw_json)

        except json.JSONDecodeError:
            logger.warning(
                "Experiment emitted invalid ARDA_RESULT_JSON."
            )

            return {}

        if not isinstance(payload, dict):
            return {}

        return _normalize_result_payload(
            payload
        )

    return {}


def _load_structured_result(
    run_dir: Path,
    stdout: str,
) -> dict[str, Any]:
    file_result = _load_result_file(
        run_dir
    )

    if file_result:
        return file_result

    return _parse_result_marker(
        stdout
    )


# ============================================================
# ARTIFACT DISCOVERY
# ============================================================


def _discover_artifacts(
    run_dir: Path,
) -> list[str]:
    artifacts: list[str] = []

    excluded_files = {
        SOURCE_FILE_NAME,
        STDOUT_FILE_NAME,
        STDERR_FILE_NAME,
        RESULT_FILE_NAME,
        METADATA_FILE_NAME,
    }

    for path in run_dir.rglob("*"):

        if not path.is_file():
            continue

        if path.name in excluded_files:
            continue

        try:
            relative_path = path.relative_to(
                run_dir
            )

            artifacts.append(
                str(relative_path)
            )

        except ValueError:
            continue

    return sorted(artifacts)


# ============================================================
# SUBPROCESS EXECUTION
# ============================================================


def _run_subprocess(
    run_dir: Path,
) -> tuple[
    int,
    str,
    str,
    float,
    bool,
]:
    command = [
        sys.executable,
        "-u",
        SOURCE_FILE_NAME,
    ]

    started = time.perf_counter()

    timed_out = False

    process: subprocess.Popen[
        str
    ] | None = None

    try:
        process = subprocess.Popen(
            command,
            cwd=str(run_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            env=_build_execution_environment(),
        )

        try:
            stdout, stderr = process.communicate(
                timeout=EXPERIMENT_TIMEOUT
            )

        except subprocess.TimeoutExpired:
            timed_out = True

            process.kill()

            stdout, stderr = process.communicate()

            elapsed = (
                time.perf_counter()
                - started
            )

            raise ExperimentTimeoutError(
                "Experiment exceeded the configured "
                f"timeout of {EXPERIMENT_TIMEOUT} seconds."
            )

    except ExperimentTimeoutError:
        raise

    except OSError as exc:
        raise ExperimentExecutionError(
            f"Failed to start experiment process: {exc}"
        ) from exc

    finally:
        if process is not None:
            try:
                if process.poll() is None:
                    process.kill()
                    process.wait(
                        timeout=5
                    )
            except (
                OSError,
                subprocess.TimeoutExpired,
            ):
                pass

    elapsed = (
        time.perf_counter()
        - started
    )

    stdout = stdout[:MAX_OUTPUT_SIZE]
    stderr = stderr[:MAX_OUTPUT_SIZE]

    return (
        process.returncode,
        stdout,
        stderr,
        elapsed,
        timed_out,
    )


def _build_execution_environment() -> dict[str, str]:
    """
    Build a controlled environment while retaining the Python
    environment required by installed scientific dependencies.

    API secrets are intentionally removed from the child process.
    """

    environment = dict(os.environ)

    sensitive_keys = {
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "PERPLEXITY_API_KEY",
        "SEMANTIC_SCHOLAR_API_KEY",
        "SECRET_KEY",
    }

    for key in sensitive_keys:
        environment.pop(
            key,
            None,
        )

    environment[
        "PYTHONUNBUFFERED"
    ] = "1"

    environment[
        "PYTHONDONTWRITEBYTECODE"
    ] = "1"

    return environment


# ============================================================
# EXPERIMENT RESULT CONSTRUCTION
# ============================================================


def _build_experiment_result(
    *,
    experiment_id: str,
    status: str,
    started_at: str,
    completed_at: str,
    execution_time_seconds: float,
    structured_result: dict[str, Any],
    raw_output: str,
    generated_files: list[str],
    error: str = "",
) -> ExperimentResult:

    return ExperimentResult(
        experiment_id=experiment_id,
        status=status,
        started_at=started_at,
        completed_at=completed_at,
        execution_time_seconds=round(
            execution_time_seconds,
            6,
        ),
        metrics=_to_float_dict(
            structured_result.get(
                "metrics",
                {},
            )
        ),
        baseline_results=_to_float_dict(
            structured_result.get(
                "baseline_results",
                {},
            )
        ),
        proposed_results=_to_float_dict(
            structured_result.get(
                "proposed_results",
                {},
            )
        ),
        raw_output=raw_output,
        generated_files=generated_files,
        error=error,
    )


# ============================================================
# METADATA
# ============================================================


def _write_execution_metadata(
    run_dir: Path,
    *,
    experiment_id: str,
    started_at: str,
    completed_at: str,
    exit_code: int | None,
    timed_out: bool,
) -> None:

    metadata = {
        "experiment_id": experiment_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "timeout_seconds": EXPERIMENT_TIMEOUT,
        "execution_directory": str(
            run_dir.resolve()
        ),
    }

    _write_json(
        run_dir / METADATA_FILE_NAME,
        metadata,
    )


# ============================================================
# PUBLIC EXECUTION API
# ============================================================


def execute_experiment(
    experiment_plan: ExperimentPlan,
    experiment_id: str | None = None,
) -> ExperimentResult:

    if not ENABLE_EXPERIMENT_EXECUTION:
        raise ExperimentExecutionDisabledError(
            "Experiment execution is disabled. "
            "Set ENABLE_EXPERIMENT_EXECUTION=true "
            "to enable execution."
        )

    execution_code = str(
        experiment_plan.get(
            "execution_code",
            "",
        )
    )

    _validate_experiment_code(
        execution_code
    )

    resolved_experiment_id = (
        experiment_id
        or str(
            experiment_plan.get(
                "experiment_id",
                "",
            )
        )
        or _safe_run_id()
    )

    run_id = _safe_run_id()

    run_dir = _create_run_directory(
        run_id
    )

    source_path = (
        run_dir / SOURCE_FILE_NAME
    )

    stdout_path = (
        run_dir / STDOUT_FILE_NAME
    )

    stderr_path = (
        run_dir / STDERR_FILE_NAME
    )

    _write_text(
        source_path,
        execution_code,
    )

    started_at = _utc_iso()

    exit_code: int | None = None
    timed_out = False

    try:

        (
            exit_code,
            stdout,
            stderr,
            execution_time,
            timed_out,
        ) = _run_subprocess(
            run_dir
        )

        completed_at = _utc_iso()

        _write_text(
            stdout_path,
            stdout,
        )

        _write_text(
            stderr_path,
            stderr,
        )

        _write_execution_metadata(
            run_dir,
            experiment_id=resolved_experiment_id,
            started_at=started_at,
            completed_at=completed_at,
            exit_code=exit_code,
            timed_out=timed_out,
        )

        structured_result = (
            _load_structured_result(
                run_dir,
                stdout,
            )
        )

        artifacts = _discover_artifacts(
            run_dir
        )

        raw_output = stdout

        if stderr.strip():
            raw_output += (
                "\n\n===== STDERR =====\n\n"
                + stderr
            )

        if exit_code != 0:
            error = (
                f"Experiment process exited "
                f"with code {exit_code}."
            )

            if stderr.strip():
                error += (
                    f" {stderr.strip()[-2000:]}"
                )

            return _build_experiment_result(
                experiment_id=resolved_experiment_id,
                status="failed",
                started_at=started_at,
                completed_at=completed_at,
                execution_time_seconds=execution_time,
                structured_result=structured_result,
                raw_output=raw_output,
                generated_files=artifacts,
                error=error,
            )

        return _build_experiment_result(
            experiment_id=resolved_experiment_id,
            status="completed",
            started_at=started_at,
            completed_at=completed_at,
            execution_time_seconds=execution_time,
            structured_result=structured_result,
            raw_output=raw_output,
            generated_files=artifacts,
        )

    except ExperimentTimeoutError as exc:

        completed_at = _utc_iso()

        stdout = ""

        stderr = ""

        if stdout_path.exists():
            stdout = stdout_path.read_text(
                encoding="utf-8",
                errors="replace",
            )

        if stderr_path.exists():
            stderr = stderr_path.read_text(
                encoding="utf-8",
                errors="replace",
            )

        elapsed = (
            _elapsed_seconds_from_iso(
                started_at,
                completed_at,
            )
        )

        _write_execution_metadata(
            run_dir,
            experiment_id=resolved_experiment_id,
            started_at=started_at,
            completed_at=completed_at,
            exit_code=exit_code,
            timed_out=True,
        )

        artifacts = _discover_artifacts(
            run_dir
        )

        return _build_experiment_result(
            experiment_id=resolved_experiment_id,
            status="failed",
            started_at=started_at,
            completed_at=completed_at,
            execution_time_seconds=elapsed,
            structured_result={},
            raw_output=stdout + stderr,
            generated_files=artifacts,
            error=str(exc),
        )

    except Exception as exc:

        completed_at = _utc_iso()

        logger.exception(
            "Experiment execution failed."
        )

        elapsed = (
            _elapsed_seconds_from_iso(
                started_at,
                completed_at,
            )
        )

        return _build_experiment_result(
            experiment_id=resolved_experiment_id,
            status="failed",
            started_at=started_at,
            completed_at=completed_at,
            execution_time_seconds=elapsed,
            structured_result={},
            raw_output="",
            generated_files=_discover_artifacts(
                run_dir
            ),
            error=str(exc),
        )


def _elapsed_seconds_from_iso(
    started_at: str,
    completed_at: str,
) -> float:

    try:
        started = datetime.fromisoformat(
            started_at
        )

        completed = datetime.fromisoformat(
            completed_at
        )

        return max(
            0.0,
            (
                completed - started
            ).total_seconds(),
        )

    except (
        ValueError,
        TypeError,
    ):
        return 0.0


# ============================================================
# PLAN-LEVEL API
# ============================================================


def execute_experiment_plan(
    experiment_plan: ExperimentPlan,
) -> ExperimentResult:
    """
    Execute an ExperimentPlan and return an ExperimentResult.

    This is the primary API used by experiment_agent.py.
    """

    experiment_id = str(
        experiment_plan.get(
            "experiment_id",
            "",
        )
        or _safe_run_id()
    )

    return execute_experiment(
        experiment_plan=experiment_plan,
        experiment_id=experiment_id,
    )


def run_experiment_code(
    code: str,
    experiment_id: str | None = None,
) -> ExperimentResult:
    """
    Convenience API for directly executing Python experiment code.

    The code is converted into a minimal ExperimentPlan so the same
    validation and execution pipeline is always used.
    """

    plan = ExperimentPlan(
        experiment_id=experiment_id
        or _safe_run_id(),
        objective="Direct experiment execution",
        methodology="Python subprocess execution",
        execution_code=code,
    )

    return execute_experiment(
        experiment_plan=plan,
        experiment_id=plan["experiment_id"],
    )


# ============================================================
# RESULT SERIALIZATION
# ============================================================


def experiment_result_to_dict(
    result: ExperimentResult,
) -> dict[str, Any]:
    return dict(result)


def save_experiment_result(
    result: ExperimentResult,
    output_path: str | Path,
) -> Path:

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    _write_json(
        path,
        experiment_result_to_dict(
            result
        ),
    )

    return path


# ============================================================
# MODULE EXPORTS
# ============================================================


__all__ = [
    "ExperimentExecutionError",
    "ExperimentExecutionDisabledError",
    "ExperimentValidationError",
    "ExperimentTimeoutError",
    "execute_experiment",
    "execute_experiment_plan",
    "run_experiment_code",
    "experiment_result_to_dict",
    "save_experiment_result",
]