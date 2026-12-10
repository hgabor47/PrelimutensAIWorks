from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

MAX_OUTPUT_CHARS = 12_000
DEFAULT_TIMEOUT_SEC = 20.0

# Commands / cmdlets that mutate, delete, kill, or execute arbitrary hidden payloads.
# Blocked at the Python layer to prevent accidental LLM mistakes on the user's machine.
_BLOCKED_COMMANDS: set[str] = {
    "remove-item",
    "rm",
    "del",
    "erase",
    "ri",
    "rd",
    "rmdir",
    "clear-content",
    "clc",
    "clear-item",
    "cli",
    "set-content",
    "sc",
    "add-content",
    "ac",
    "out-file",
    "new-item",
    "ni",
    "mkdir",
    "md",
    "copy-item",
    "cp",
    "cpi",
    "move-item",
    "mv",
    "mi",
    "rename-item",
    "rni",
    "ren",
    "robocopy",
    "xcopy",
    "stop-process",
    "kill",
    "spps",
    "taskkill",
    "stop-service",
    "restart-service",
    "set-service",
    "start-service",
    "stop-computer",
    "restart-computer",
    "shutdown",
    "format-volume",
    "format",
    "diskpart",
    "bcdedit",
    "reg",
    "regedit",
    "set-itemproperty",
    "sp",
    "remove-itemproperty",
    "rp",
    "new-itemproperty",
    "set-executionpolicy",
    "netsh",
    "sc.exe",
    "schtasks",
    "icacls",
    "takeown",
    "cipher",
    "attrib",
    "invoke-expression",
    "iex",
    "invoke-command",
    "icm",
    "invoke-webrequest",
    "iwr",
    "invoke-restmethod",
    "irm",
    "curl",
    "wget",
    "set-item",
    "si",
    "set-variable",
    "sv",
    "remove-variable",
    "rv",
}

# Safe read-only PowerShell cmdlets & diagnostic tools (plus Start-Process for opening local files/apps)
_ALLOWED_EXACT: set[str] = {
    # PowerShell read-only pipeline / formatting / inspection
    "select-object",
    "select",
    "where-object",
    "where",
    "?",
    "sort-object",
    "sort",
    "measure-object",
    "measure",
    "format-table",
    "ft",
    "format-list",
    "fl",
    "format-wide",
    "fw",
    "group-object",
    "group",
    "out-string",
    "convertto-json",
    "convertto-csv",
    "resolve-path",
    "rvpa",
    "split-path",
    "join-path",
    "select-string",
    "sls",
    "write-output",
    "echo",
    "dir",
    "ls",
    "gci",
    "pwd",
    "gl",
    "cat",
    "type",
    "gc",
    "ps",
    "gps",
    "gsv",
    # Local file / folder / app launcher (any local file or app on user's own PC)
    "start-process",
    "start",
    "saps",
    "invoke-item",
    "ii",
    "explorer",
    "explorer.exe",
    # Windows built-in read-only diagnostics
    "ipconfig",
    "ipconfig.exe",
    "netstat",
    "netstat.exe",
    "tasklist",
    "tasklist.exe",
    "systeminfo",
    "systeminfo.exe",
    "nvidia-smi",
    "nvidia-smi.exe",
    "whoami",
    "whoami.exe",
    "hostname",
    "hostname.exe",
    "ping",
    "ping.exe",
    "nslookup",
    "nslookup.exe",
    "tracert",
    "tracert.exe",
    "where.exe",
    "driverquery",
    "driverquery.exe",
    "tree",
    "tree.com",
    "findstr",
    "findstr.exe",
    "ver",
}

_LAUNCH_COMMANDS: set[str] = {"start-process", "start", "saps", "invoke-item", "ii", "explorer", "explorer.exe"}

# Redirections (`>`, `>>`, `2>`, `*>`) outside quotes
_REDIR_RE = re.compile(r"(?:^|[\s\)\]])(?:\d|\*)?>>?(?!=)")
# Encoded / obfuscated PowerShell invocation flags
_ENCODED_RE = re.compile(r"(?:^|\s)-(?:e|ec|enc|encodedcommand)\b", re.IGNORECASE)
# Continuous ping (`ping -t` or `ping /t`) that would never exit
_PING_FOREVER_RE = re.compile(r"\bping(?:\.exe)?\b[^\n;|&]*\s[-/]t\b", re.IGNORECASE)


@dataclass
class ShellExecutionResult:
    command: str
    ok: bool
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    blocked_reason: str = ""
    elapsed_ms: int = 0
    launched: bool = False


def _strip_quoted_strings(text: str) -> str:
    """Replace single/double quoted string literals with spaces so operators inside paths/quotes don't false-trigger."""
    out: list[str] = []
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is None:
            if ch in ("'", '"'):
                quote = ch
                out.append(" ")
            else:
                out.append(ch)
        else:
            if ch == "`" and quote == '"' and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            out.append(" ")
        i += 1
    return "".join(out)


def _split_segments(command: str) -> list[str]:
    """Split a PowerShell command on top-level `|`, `;`, `&&`, `||` outside quotes/braces."""
    segs: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    brace_depth = 0
    paren_depth = 0
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if quote is not None:
            buf.append(ch)
            if ch == "`" and quote == '"' and i + 1 < n:
                buf.append(command[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue

        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch)
        elif ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
        elif brace_depth == 0 and paren_depth == 0 and ch in ("|", ";"):
            seg = "".join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
            # Skip second char of `||`
            if ch == "|" and i + 1 < n and command[i + 1] == "|":
                i += 1
        elif brace_depth == 0 and paren_depth == 0 and ch == "&" and i + 1 < n and command[i + 1] == "&":
            seg = "".join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
            i += 1
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segs.append(tail)
    return segs


def _is_allowed_head(head: str) -> bool:
    h = head.strip().lower().lstrip("&").strip()
    if not h:
        return False
    if h in _BLOCKED_COMMANDS:
        return False
    if h in _ALLOWED_EXACT:
        return True
    # Allow read-only PowerShell verbs: Get-*, Test-*, Measure-*, Select-*, Format-*, Resolve-*, Find-*
    if re.match(r"^(?:get|test|measure|select|format|resolve|find)-[a-z0-9]+$", h):
        return True
    return False


def is_launch_command(command: str) -> bool:
    segs = _split_segments(command or "")
    if not segs:
        return False
    first_tok = (segs[0].split()[0] if segs[0].split() else "").lower()
    return first_tok in _LAUNCH_COMMANDS


# Explicit multi-word / unmistakable dangerous cmdlets & tools that must NEVER appear even inside `{ ... }` or `$(...)`
_BLOCKED_ANYWHERE: set[str] = {
    "remove-item",
    "clear-content",
    "clear-item",
    "set-content",
    "add-content",
    "out-file",
    "new-item",
    "copy-item",
    "move-item",
    "rename-item",
    "robocopy",
    "xcopy",
    "stop-process",
    "taskkill",
    "stop-service",
    "restart-service",
    "set-service",
    "start-service",
    "stop-computer",
    "restart-computer",
    "shutdown",
    "format-volume",
    "diskpart",
    "bcdedit",
    "regedit",
    "set-itemproperty",
    "remove-itemproperty",
    "new-itemproperty",
    "set-executionpolicy",
    "schtasks",
    "icacls",
    "takeown",
    "invoke-expression",
    "invoke-command",
    "invoke-webrequest",
    "invoke-restmethod",
    "set-item",
}

def validate_safe_powershell(command: str) -> tuple[bool, str]:
    """
    Validate that a PowerShell command is strictly read-only or a local `Start-Process` launch.
    Returns `(is_safe, reason_if_blocked)`.
    """
    cmd = (command or "").strip()
    if not cmd:
        return False, "Empty command."
    if len(cmd) > 1200:
        return False, "Command exceeds safety length limit (1200 chars)."

    unquoted = _strip_quoted_strings(cmd)
    if _REDIR_RE.search(unquoted):
        return False, "File output redirection (`>` / `>>`) is blocked in read-only shell mode."
    if _ENCODED_RE.search(unquoted):
        return False, "Encoded PowerShell commands are blocked."
    if _PING_FOREVER_RE.search(unquoted):
        return False, "Continuous `ping -t` is blocked; use `ping -n 4 <host>` instead."

    # Block unmistakable destructive cmdlets anywhere outside quotes (ignoring -Parameter flags and \path segments)
    for m in re.finditer(r"(?<![\\/\-])\b([A-Za-z][A-Za-z0-9_-]*)\b", unquoted):
        tl = m.group(1).lower()
        if tl in _BLOCKED_ANYWHERE:
            return False, f"Command `{m.group(1)}` modifies or disrupts the system and is blocked in read-only mode."

    segments = _split_segments(cmd)
    if not segments:
        return False, "No executable command segments found."

    for seg in segments:
        parts = seg.split()
        if not parts:
            continue
        head = parts[0]
        if not _is_allowed_head(head):
            return (
                False,
                f"Command `{head}` is not in the read-only / local-launch PowerShell allowlist.",
            )

    return True, ""


def run_safe_powershell(
    command: str,
    cwd: Path,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> ShellExecutionResult:
    """
    Execute a validated read-only PowerShell command (or `Start-Process` local launcher)
    silently without flashing a console window, with strict timeout protection.
    """
    cmd = (command or "").strip()
    ok, reason = validate_safe_powershell(cmd)
    if not ok:
        return ShellExecutionResult(command=cmd, ok=False, returncode=-1, blocked_reason=reason)

    ps_exe = shutil.which("powershell.exe") or shutil.which("powershell") or shutil.which("pwsh")
    if not ps_exe:
        return ShellExecutionResult(
            command=cmd,
            ok=False,
            returncode=-1,
            stderr="PowerShell executable was not found on PATH.",
        )

    wrapped = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$OutputEncoding = [System.Text.Encoding]::UTF8; "
        f"{cmd}"
    )
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    launched = is_launch_command(cmd)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [ps_exe, "-NoProfile", "-NonInteractive", "-Command", wrapped],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if len(stdout) > MAX_OUTPUT_CHARS:
            stdout = stdout[:MAX_OUTPUT_CHARS] + "\n... [output truncated]"
        if len(stderr) > 3000:
            stderr = stderr[:3000] + "\n... [stderr truncated]"
        return ShellExecutionResult(
            command=cmd,
            ok=(proc.returncode == 0),
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            elapsed_ms=elapsed_ms,
            launched=launched,
        )
    except subprocess.TimeoutExpired:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return ShellExecutionResult(
            command=cmd,
            ok=False,
            returncode=-1,
            stderr=f"Command timed out after {int(timeout)}s.",
            elapsed_ms=elapsed_ms,
            launched=launched,
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return ShellExecutionResult(
            command=cmd,
            ok=False,
            returncode=-1,
            stderr=str(exc),
            elapsed_ms=elapsed_ms,
            launched=launched,
        )
