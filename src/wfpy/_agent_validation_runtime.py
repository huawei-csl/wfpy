"""Internal helpers for agent output validation and repair prompts."""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, ForwardRef, Union, get_args, get_origin

from wfpy import _child_group, _run_folder
from wfpy._action_keys import name_in
from wfpy._file_names import name_part
from wfpy.core import AgentOutputValidator, AgentSpec, LspServerConfig
from wfpy.types import Resource

logger = logging.getLogger("wfpy")


# `File` and `Resource` written as a name, with or without the module.
_RESOURCE_TYPE_NAMES = frozenset(
    f"{module}{name}"
    for module in ("", "wfpy.", "wfpy.types.")
    for name in ("file", "resource")
)


def _is_resource_type(port_type: Any) -> bool:
    """Check if a port type descriptor represents a Resource-like value.

    The answer comes from the type, never from how the type prints: a class
    named ``ProfileRun``, or one defined in a module named ``resources``, is
    not a resource for having ``file`` or ``resource`` in its spelling.

    A resource is ``Resource``, ``File`` or a subclass, and an instance of one
    (``File(ext=".md")``). So is what stands for one of them: either name
    written as a string (``"File"``, ``"wfpy.File"``), ``Optional[...]``,
    ``... | None``, ``Annotated[...]``, a ``NewType`` and a ``type`` alias.
    A container of resources (``list[File]``) is not one resource, and neither
    is a union with another type (``File | str``).

    A string is read as one name: ``"File | None"`` is not parsed.
    """

    if isinstance(port_type, Resource):
        return True
    if isinstance(port_type, ForwardRef):  # the "File" of `Optional["File"]`
        port_type = port_type.__forward_arg__
    if isinstance(port_type, str):
        return port_type.strip().lower() in _RESOURCE_TYPE_NAMES
    origin = get_origin(port_type)
    if origin is Annotated:
        return _is_resource_type(get_args(port_type)[0])
    if origin is Union or origin is UnionType:
        members = [arg for arg in get_args(port_type) if arg is not type(None)]
        return all(_is_resource_type(arg) for arg in members)
    if isinstance(port_type, type):
        return issubclass(port_type, Resource)
    # `NewType("Doc", File)` and `type Doc = File` stand for the type they name.
    named = getattr(port_type, "__supertype__", None) or getattr(port_type, "__value__", None)
    return named is not None and _is_resource_type(named)


def _get_effective_lsp_configs(spec: AgentSpec) -> list[LspServerConfig]:
    """Resolve effective LSP validation configs from AgentSpec."""

    if spec.lsp_servers:
        return list(spec.lsp_servers)

    if spec.lsp_command:
        return [
            LspServerConfig(
                command=spec.lsp_command,
                args=spec.lsp_args or [],
                language_id=spec.lsp_language_id,
                extra_flags=spec.lsp_extra_flags,
                severity_threshold=spec.lsp_severity_threshold,
                max_repair_attempts=spec.lsp_max_repair_attempts,
            )
        ]

    return []


def _has_lsp_validation(spec: AgentSpec) -> bool:
    """Check if the agent has any LSP validation configured."""

    return bool(_get_effective_lsp_configs(spec))


def _max_validator_attempts(spec: AgentSpec) -> int:
    """Return max retry count across all configured validators."""

    max_attempts = 0
    for lsp_cfg in _get_effective_lsp_configs(spec):
        max_attempts = max(max_attempts, lsp_cfg.max_repair_attempts)
    if spec.output_validators:
        max_attempts = max(
            max_attempts,
            max(v.max_repair_attempts for v in spec.output_validators),
        )
    if max_attempts == 0:
        return 0
    return max_attempts + 1


def _ports_checked(check: Any, output_ports: dict[str, Any]) -> list[str]:
    """The names of the outputs a validator or a language server reads: its
    ``ports``, each written as a name or an attribute, or every File port."""
    if check.ports:
        return [name_in(word, output_ports) for word in check.ports]
    return [p for p, pd in output_ports.items() if _is_resource_type(pd.port_type)]


def input_paths_by_word(file_inputs: dict[str, Any], input_ports: dict[str, Any]) -> dict[str, str]:
    """The file staged for each input of an agent, under each word that a
    validator's ``{input_<port>}`` may have for the port: its name, and an
    attribute that holds it where no other input has that name
    (`_action_keys.name_in`)."""
    paths: dict[str, str] = {}
    for name, given in file_inputs.items():
        path = given.get("path") if isinstance(given, dict) else None
        if path and isinstance(path, str) and os.path.isfile(path):
            paths[name] = path
    for port in input_ports.values():
        for word in (port.attr_name, *port.aliases):
            name = name_in(word, input_ports)
            if name in paths:
                paths[word] = paths[name]
    return paths


def validation_file_name(port_name: str, port: Any) -> str:
    """The file an agent saves the output of `port_name` to, to check it.

    Named after the port, with the port's extension (`Code.py`, `Plot.png`),
    so a check that reads the extension, as a compiler does, gets the right
    one, and two checked ports never share a file.
    """
    ext = getattr(port, "ext", None) or ".txt"
    return f"{name_part(port_name)}{ext}"


def build_validator_command(
    validator: AgentOutputValidator,
    output_ports: dict[str, Any],
    work_dir: str,
    file_name: str,
    agent_input_paths: dict[str, str] | None = None,
) -> str | None:
    """The command of a validator, as the shell line an agent runs.

    `{file}` is `file_name` in `work_dir`, the file the agent saves the
    output to. Returns None for LSP validators (they don't have commands).
    """
    del output_ports
    if validator.kind == "lsp":
        return None

    # Build command args with placeholder substitution
    file_dir = str(Path(work_dir).resolve())
    file_path = str(Path(file_dir) / file_name)

    cmd_args: list[str] = []
    for a in validator.args:
        a = a.replace("{file}", file_path).replace("{file_dir}", file_dir)
        if agent_input_paths:
            for input_name, input_path in agent_input_paths.items():
                a = a.replace(f"{{input_{input_name}}}", input_path)
        cmd_args.append(a)

    # Quoted for the shell the agent runs it in: an argument with a space,
    # or a script given to `python -c`, is one argument there too.
    return shlex.join([validator.cmd, *cmd_args])


def construct_agent_validation_prompt(
    original_prompt: str,
    validators: list[AgentOutputValidator],
    max_attempts: int,
    output_ports: dict[str, Any],
    work_dir: str,
    agent_input_paths: dict[str, str] | None = None,
) -> str:
    """Construct prompt that tells agent to validate and fix.

    This creates an enhanced prompt that instructs the agent to:
    1. Write each checked output to its own file (`validation_file_name`)
    2. Run validators itself
    3. Fix if validation fails
    4. Repeat until success or max attempts

    Each check is listed with the port it checks and the file it reads, as
    `_run_agent_output_validators` runs it afterwards: a validator's `ports`,
    or every File port when it names none.
    """
    checks: list[str] = []
    for validator in validators:
        if validator.kind == "lsp":
            continue
        target_ports = _ports_checked(validator, output_ports)
        for port_name in target_ports:
            port = output_ports.get(port_name)
            if port is None:
                continue
            file_name = validation_file_name(port_name, port)
            cmd = build_validator_command(
                validator, output_ports, work_dir, file_name, agent_input_paths
            )
            if cmd:
                file_path = Path(work_dir).resolve() / file_name
                # A fenced block: a command may span lines (a script given
                # to `python -c`), and a bullet would cut it.
                checks.append(f"Output `{port_name}`, saved as `{file_path}`:\n```sh\n{cmd}\n```")

    if not checks:
        # No command validators, return original prompt
        return original_prompt

    # Construct enhanced prompt
    enhanced_prompt = f"""{original_prompt}

## Validation Instructions

After generating the output, you MUST validate it before returning.

### Validators to Run
{(chr(10) * 2).join(checks)}

### Validation Process
1. Generate the output
2. Save the output of each port listed above to the file named for it
3. Run ALL validators listed above
4. Save validation output to a log file (e.g., `validation_attempt_1.log`)
5. If ANY validator fails:
   - Read the validation log file carefully
   - Fix the output to address the issues
   - Save the fixed output
   - Run ALL validators again
   - Save validation output to a new log file (e.g., `validation_attempt_2.log`)
   - Repeat until ALL validators pass OR you've tried {max_attempts} times
6. Return the final output (even if validation still fails after {max_attempts} attempts): as the value of a File port, the absolute path of the file you saved it to; as the value of any other port, the text you checked itself, never a path

### Important
- You MUST run the validators yourself using the bash tool
- You MUST read the validation output to understand what failed
- You MUST fix the output and re-validate if there are errors
- Do NOT return an output without validating it first
- If validation fails after {max_attempts} attempts, return the best output you have
- Log all validation attempts to separate files (validation_attempt_1.log, validation_attempt_2.log, etc.)
"""

    return enhanced_prompt


def _run_agent_output_validators(
    validators: list[AgentOutputValidator],
    materialized: dict[str, Any],
    output_ports: dict[str, Any],
    actor_name: str,
    verbose: bool,
    plan: Any | None = None,
    agent_input_paths: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Run configured output validators against materialized files.

    If ``agent_input_paths`` is provided (`input_paths_by_word`), the
    placeholders ``{input_<port>}`` in validator args are replaced with the
    staged file path for that input port.
    """

    errors: list[dict[str, Any]] = []
    for validator in validators:
        target_ports = _ports_checked(validator, output_ports)
        for port_name in target_ports:
            file_path = materialized.get(port_name)
            if file_path is None or not os.path.isfile(str(file_path)):
                continue

            if validator.kind == "lsp":
                _run_lsp_validator(
                    validator,
                    port_name,
                    str(file_path),
                    actor_name,
                    verbose,
                    errors,
                )
            else:
                _run_cmd_validator(
                    validator,
                    port_name,
                    str(file_path),
                    actor_name,
                    verbose,
                    errors,
                    plan,
                    agent_input_paths=agent_input_paths,
                )
    return errors


def _run_cmd_validator(
    v: AgentOutputValidator,
    port_name: str,
    file_path: str,
    actor_name: str,
    verbose: bool,
    errors: list[dict[str, Any]],
    plan: Any | None = None,
    agent_input_paths: dict[str, str] | None = None,
) -> None:
    """Run a command-based validator (kind=cmd).

    Supports the following placeholder substitutions in ``v.args``:
    - ``{file}`` → the materialized output file path
    - ``{file_dir}`` → the parent directory of the output file
    - ``{input_<port>}`` → the staged file path of that agent input port, by
      its name or by its attribute
      (only when ``agent_input_paths`` is provided and the port is present)
    """

    file_dir = str(Path(file_path).resolve().parent)
    cmd_args: list[str] = []
    for a in v.args:
        a = a.replace("{file}", file_path).replace("{file_dir}", file_dir)
        if agent_input_paths:
            for input_name, input_path in agent_input_paths.items():
                a = a.replace(f"{{input_{input_name}}}", input_path)
        cmd_args.append(a)
    full_cmd = [v.cmd] + cmd_args
    if verbose:
        logger.info(
            "[wfpy][validator:cmd] %s port=%s: %s",
            actor_name,
            port_name,
            " ".join(full_cmd),
        )

    run_env: dict[str, str] = _run_folder.environ()
    if plan:
        plan_env = getattr(plan, "env", None)
        if isinstance(plan_env, dict):
            run_env.update(plan_env)
        search_paths = getattr(plan, "search_paths", None)
        if isinstance(search_paths, list) and search_paths:
            prefix = os.pathsep.join(str(p) for p in search_paths)
            existing = run_env.get("PATH", "")
            run_env["PATH"] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
    if v.env:
        run_env.update(v.env)

    try:
        result = _child_group.run(
            full_cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=v.timeout_ms / 1000,
            env=run_env,
            cwd=file_dir,
        )
    except FileNotFoundError:
        errors.append(
            {
                "port": port_name,
                "cmd": " ".join(full_cmd),
                "kind": "cmd",
                "stderr": f"Command not found: {v.cmd}",
                "returncode": -1,
            }
        )
        return
    except subprocess.TimeoutExpired:
        errors.append(
            {
                "port": port_name,
                "cmd": " ".join(full_cmd),
                "kind": "cmd",
                "stderr": f"Validator timed out after {v.timeout_ms}ms",
                "returncode": -1,
            }
        )
        return

    if result.returncode != 0:
        stderr_text = (result.stderr or result.stdout or "").strip()
        parsed_diags = _parse_compiler_diagnostics(stderr_text, file_path)
        err_entry: dict[str, Any] = {
            "port": port_name,
            "cmd": " ".join(full_cmd),
            "kind": "cmd",
            "stderr": stderr_text,
            "returncode": result.returncode,
        }
        if parsed_diags:
            err_entry["diagnostics"] = parsed_diags
            err_entry["kind"] = "lsp"
        errors.append(err_entry)
        if verbose:
            logger.info(
                "[wfpy][validator:cmd] %s port=%s FAILED (rc=%d): %s",
                actor_name,
                port_name,
                result.returncode,
                stderr_text[:300],
            )
    elif verbose:
        logger.info("[wfpy][validator:cmd] %s port=%s PASSED", actor_name, port_name)


_COMPILER_DIAG_RE = re.compile(
    r"^(?P<file>[^:\s]+):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<sev>error|warning|note|info|fatal error):\s*(?P<msg>.+)$",
    re.MULTILINE,
)


def _parse_compiler_diagnostics(stderr: str, file_path: str) -> list[Any]:
    """Parse compiler diagnostics into LspDiagnostic-compatible objects."""

    from wfpy._lsp_client import LspDiagnostic

    del file_path
    diags: list[LspDiagnostic] = []
    for match in _COMPILER_DIAG_RE.finditer(stderr):
        severity = match.group("sev")
        if severity == "fatal error":
            severity = "error"
        elif severity == "note":
            severity = "info"
        diags.append(
            LspDiagnostic(
                line=int(match.group("line")),
                col=int(match.group("col")),
                severity=severity,
                message=match.group("msg").strip(),
                source="compiler",
            )
        )
    return diags


_LSP_SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2, "hint": 3}


def _run_lsp_validator(
    v: AgentOutputValidator,
    port_name: str,
    file_path: str,
    actor_name: str,
    verbose: bool,
    errors: list[dict[str, Any]],
) -> None:
    """Run an LSP-based validator (kind=lsp)."""

    from wfpy._lsp_client import validate_file_with_lsp

    if verbose:
        logger.info(
            "[wfpy][validator:lsp] %s port=%s: %s %s (lang=%s)",
            actor_name,
            port_name,
            v.cmd,
            " ".join(v.args),
            v.language_id,
        )

    diagnostics = validate_file_with_lsp(
        server_cmd=v.cmd,
        file_path=file_path,
        language_id=v.language_id,
        server_args=v.args or None,
        root_uri=v.root_uri,
        initialization_options=v.initialization_options,
        timeout_ms=v.timeout_ms,
        extra_flags=v.extra_flags,
    )

    threshold_rank = _LSP_SEVERITY_RANK.get(v.severity_threshold, 0)
    failing = [d for d in diagnostics if _LSP_SEVERITY_RANK.get(d.severity, 0) <= threshold_rank]

    if not failing:
        if verbose:
            logger.info(
                "[wfpy][validator:lsp] %s port=%s PASSED (%d diagnostics, none at threshold '%s')",
                actor_name,
                port_name,
                len(diagnostics),
                v.severity_threshold,
            )
        return

    diag_lines = [d.format(file_path) for d in failing[:30]]
    if len(failing) > 30:
        diag_lines.append(f"  ... and {len(failing) - 30} more diagnostics")
    stderr_text = "\n".join(diag_lines)

    errors.append(
        {
            "port": port_name,
            "cmd": f"{v.cmd} (LSP)",
            "kind": "lsp",
            "stderr": stderr_text,
            "returncode": len(failing),
            "diagnostics": failing,
        }
    )

    if verbose:
        logger.info(
            "[wfpy][validator:lsp] %s port=%s FAILED (%d errors):\n%s",
            actor_name,
            port_name,
            len(failing),
            stderr_text[:500],
        )


def _run_lsp_validation(
    lsp_configs: list[LspServerConfig],
    materialized: dict[str, Any],
    output_ports: dict[str, Any],
    actor_name: str,
    verbose: bool,
) -> list[dict[str, Any]]:
    """Run first-class LSP validation against materialized File outputs."""

    from wfpy._lsp_client import validate_file_with_lsp

    errors: list[dict[str, Any]] = []
    for cfg in lsp_configs:
        target_ports = _ports_checked(cfg, output_ports)
        for port_name in target_ports:
            file_path = materialized.get(port_name)
            if file_path is None or not os.path.isfile(str(file_path)):
                continue

            if verbose:
                logger.info(
                    "[wfpy][lsp] %s port=%s: %s %s (lang=%s)",
                    actor_name,
                    port_name,
                    cfg.command,
                    " ".join(cfg.args),
                    cfg.language_id,
                )

            diagnostics = validate_file_with_lsp(
                server_cmd=cfg.command,
                file_path=str(file_path),
                language_id=cfg.language_id,
                server_args=cfg.args or None,
                root_uri=cfg.root_uri,
                initialization_options=cfg.initialization_options,
                timeout_ms=cfg.timeout_ms,
                extra_flags=cfg.extra_flags,
            )

            threshold_rank = _LSP_SEVERITY_RANK.get(cfg.severity_threshold, 0)
            failing = [
                d for d in diagnostics if _LSP_SEVERITY_RANK.get(d.severity, 0) <= threshold_rank
            ]

            if not failing:
                if verbose:
                    logger.info(
                        "[wfpy][lsp] %s port=%s PASSED (%d diagnostics, none at threshold '%s')",
                        actor_name,
                        port_name,
                        len(diagnostics),
                        cfg.severity_threshold,
                    )
                continue

            diag_lines = [d.format(str(file_path)) for d in failing[:30]]
            if len(failing) > 30:
                diag_lines.append(f"  ... and {len(failing) - 30} more diagnostics")
            stderr_text = "\n".join(diag_lines)

            errors.append(
                {
                    "port": port_name,
                    "cmd": f"{cfg.command} (LSP)",
                    "kind": "lsp",
                    "stderr": stderr_text,
                    "returncode": len(failing),
                    "diagnostics": failing,
                }
            )

            if verbose:
                logger.info(
                    "[wfpy][lsp] %s port=%s FAILED (%d errors):\n%s",
                    actor_name,
                    port_name,
                    len(failing),
                    stderr_text[:500],
                )
    return errors


def _start_of(text: str, most: int) -> str:
    """The first *most* characters of *text*, saying where the rest was cut."""
    return text if len(text) <= most else f"{text[:most]}... (truncated)"


def _build_validation_repair_prompt(
    response_text: str,
    val_errors: list[dict[str, Any]],
    output_ports: dict[str, Any],
) -> str:
    """Build a prompt asking the agent to fix output that failed validation."""

    port_names = list(output_ports.keys())
    is_single_code_file = False
    if len(output_ports) == 1:
        single_desc = next(iter(output_ports.values()))
        ext = str(getattr(single_desc, "ext", "") or "").strip().lower()
        is_single_code_file = ext in {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".cu"}

    has_lsp = any(e.get("kind") == "lsp" for e in val_errors)
    if has_lsp:
        return _build_lsp_repair_prompt(
            response_text,
            val_errors,
            output_ports,
            is_single_code_file=is_single_code_file,
        )

    error_summary = "\n".join(
        f"- Port '{e['port']}': command `{e['cmd']}` failed (exit {e['returncode']}):\n"
        f"  {_start_of(e['stderr'], 800)}"
        for e in val_errors
    )
    preview = response_text[:2000]
    if len(response_text) > 2000:
        preview += "\n... (truncated)"
    output_instruction = (
        "Return ONLY the corrected raw file content for the failing port(s). "
        "Do not wrap it in JSON, markdown, XML, quotes, or commentary."
        if is_single_code_file
        else "Return the corrected content for the failing port(s)."
    )
    banner_instruction = (
        "If the previous file started with a required leading comment banner or other required "
        "non-code preamble before the first include or declaration, preserve it unless the "
        "validator errors explicitly require changing that banner.\n"
        if is_single_code_file
        else ""
    )
    return (
        "Your previous output failed compilation/validation checks and must be fixed.\n\n"
        "CRITICAL: Do NOT explain the error, do NOT analyze it, do NOT wrap the output in JSON, "
        "do NOT add markdown fences, XML tags, or commentary. Output ONLY the corrected code.\n"
        "Start the first line with code. No preamble whatsoever — the first character "
        "must be code or a comment.\n\n"
        "## Validation errors\n"
        f"{error_summary}\n\n"
        "## Instructions\n"
        "Fix ONLY the issues identified by the validator.\n"
        "Preserve the previously valid content for every non-failing output port; do not blank, omit, "
        "or replace sibling ports while repairing one port.\n"
        f"{banner_instruction}"
        f"{output_instruction}\n"
        f"Output ports: {', '.join(port_names)}\n\n"
        "## Previous (failing) response\n"
        f"{preview}"
    )


def _build_lsp_repair_prompt(
    response_text: str,
    val_errors: list[dict[str, Any]],
    output_ports: dict[str, Any],
    *,
    is_single_code_file: bool = False,
) -> str:
    """Build a structured LSP-diagnostic repair prompt with line context."""

    lines = response_text.splitlines()
    port_names = list(output_ports.keys())
    sections: list[str] = []
    sections.append(
        "Your previous output has compilation/syntax errors detected by the language server.  "
        "CRITICAL: Do NOT explain the errors, do NOT analyze them, do NOT wrap in JSON. "
        "Output ONLY the corrected code. Start with code on the first line — "
        "no preamble, no commentary, no markdown fences."
    )

    non_lsp_errors = [err for err in val_errors if err.get("kind") != "lsp"]
    if non_lsp_errors:
        sections.append("\n### Additional validator failures")
        for err in non_lsp_errors:
            sections.append(
                f"- Port '{err.get('port', '?')}': `{err.get('cmd', '?')}` failed "
                f"(exit {err.get('returncode', -1)}): {_start_of(str(err.get('stderr', '')), 800)}"
            )

    for err in val_errors:
        diags = err.get("diagnostics", [])
        port = err.get("port", "?")
        cmd = err.get("cmd", "?")

        if not diags:
            sections.append(
                f"\n### Port '{port}' — `{cmd}` failed (exit {err.get('returncode', -1)})\n"
                f"```\n{_start_of(err.get('stderr', ''), 800)}\n```"
            )
            continue

        sections.append(f"\n### Port '{port}' — {len(diags)} diagnostic(s) from {cmd}")

        for diag in diags[:20]:
            sev = getattr(diag, "severity", "error")
            msg = getattr(diag, "message", "")
            line_no = getattr(diag, "line", 0)
            col = getattr(diag, "col", 0)
            code = getattr(diag, "code", "")

            code_str = f" [{code}]" if code else ""
            sections.append(f"\n**Line {line_no}, col {col}** — {sev}{code_str}: {msg}")

            if 1 <= line_no <= len(lines):
                ctx_start = max(0, line_no - 4)
                ctx_end = min(len(lines), line_no + 3)
                ctx_lines: list[str] = []
                for i in range(ctx_start, ctx_end):
                    marker = ">>>" if (i + 1) == line_no else "   "
                    ctx_lines.append(f"  {marker} {i + 1:4d} | {lines[i]}")
                sections.append("```")
                sections.append("\n".join(ctx_lines))
                sections.append("```")

        if len(diags) > 20:
            sections.append(f"\n... and {len(diags) - 20} more diagnostics (fix the above first)")

    sections.append(f"\nOutput ports: {', '.join(port_names)}")
    sections.append(
        "Preserve the previously valid content for every non-failing output port; do not blank, "
        "omit, or replace sibling ports while repairing one port."
    )
    if is_single_code_file:
        sections.append(
            "If the previous file started with a required leading comment banner or other required "
            "non-code preamble before the first include or declaration, preserve it unless the "
            "diagnostics explicitly require changing that banner."
        )
        sections.append(
            "\nReturn the complete corrected raw file content for the failing port(s). "
            "Do not wrap it in JSON, markdown, XML, quotes, or commentary."
        )
    else:
        sections.append("\nReturn the complete corrected code for the failing port(s).")
    return "\n".join(sections)
