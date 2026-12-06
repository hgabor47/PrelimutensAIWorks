from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from qwen_ide.ast_parser import check_syntax_errors

INLINE_SCRIPT_RE = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)
_HTML_ID_RE = re.compile(r"""\bid\s*=\s*["']([^"'${}\s]+)["']""")
_JS_SET_ID_RE = re.compile(r"""(?:\.id\s*=\s*|setAttribute\(\s*["']id["']\s*,\s*)["']([^"'${}\s]+)["']""")
_GET_BY_ID_RE = re.compile(r"""document\.getElementById\(\s*["']([^"'${}\s]+)["']\s*\)""")
_BARE_IMPORT_RE = re.compile(r"""^\s*import\s+.*?\s+from\s+["']([^"']+)["']""")
_JS_NAMED_EXPORT_DECL_RE = re.compile(
    r"""^\s*export\s+(?:async\s+)?(?:function\*?|class|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)""",
    re.MULTILINE,
)
_JS_EXPORT_BLOCK_RE = re.compile(r"""export\s*\{([^}]+)\}""", re.DOTALL)
_JS_EXPORT_DEFAULT_RE = re.compile(r"""^\s*export\s+default\b""", re.MULTILINE)
_JS_NAMED_IMPORT_RE = re.compile(
    r"""import\s+(?:[A-Za-z_$][A-Za-z0-9_$]*\s*,\s*)?\{([^}]+)\}\s*from\s*["'](\.[^"']+)["']""",
    re.DOTALL,
)
_SKIP_CHECK_DIRS = {
    ".git", ".venv", "venv", "node_modules", ".qwen_ide_index",
    "_web_cache", "_memo_cache", "_plans", "dist", "build", "__pycache__",
}


@dataclass
class ValidationReport:
    ok: bool
    syntax_errors: list[str] = field(default_factory=list)
    linter_errors: list[str] = field(default_factory=list)

    def format_feedback(self) -> str:
        parts: list[str] = []
        if self.syntax_errors:
            parts.append("AST Syntax Errors:\n" + "\n".join(f"- {e}" for e in self.syntax_errors))
        if self.linter_errors:
            parts.append("Linter Errors (Ruff):\n" + "\n".join(f"- {e}" for e in self.linter_errors))
        return "\n\n".join(parts) if parts else "OK"


def _find_ruff() -> str | None:
    # Prefer ruff inside the active virtual environment
    venv_ruff = Path(sys.executable).parent / ("ruff.exe" if sys.platform == "win32" else "ruff")
    if venv_ruff.exists():
        return str(venv_ruff)
    return shutil.which("ruff")


def validate_code(file_path: str, code: str) -> ValidationReport:
    """
    Deterministic Gatekeeper (<30ms):
      1. Tree-sitter AST syntax error check (all supported languages)
      2. HTML structural completeness + inline <script> JS Tree-sitter check
      3. Ruff static analysis for Python (syntax, undefined names F821, broken imports)
    """
    syntax_errors = check_syntax_errors(code, file_path)
    linter_errors: list[str] = []
    suffix = Path(file_path).suffix.lower()

    if suffix in (".html", ".htm"):
        lower = code.lower()
        open_scripts = len(re.findall(r"<script\b", lower))
        close_scripts = len(re.findall(r"</script>", lower))
        if open_scripts != close_scripts:
            syntax_errors.append(
                f"Unclosed <script> tag: found {open_scripts} <script> but {close_scripts} </script> (file may be truncated)."
            )
        if "<html" in lower and "</html>" not in lower:
            syntax_errors.append("Missing closing </html> tag (file appears truncated).")
        if "<body" in lower and "</body>" not in lower:
            syntax_errors.append("Missing closing </body> tag (file appears truncated).")

        for idx, js_body in enumerate(INLINE_SCRIPT_RE.findall(code), start=1):
            js_errs = check_syntax_errors(js_body, f"inline_script_{idx}.js")
            for err in js_errs:
                syntax_errors.append(f"Inline <script> #{idx}: {err}")

    if suffix == ".py":
        ruff_bin = _find_ruff()
        if ruff_bin:
            try:
                # Focus on real bugs (E9 syntax, F63/F7/F82 undefined names & fatal logic errors)
                proc = subprocess.run(
                    [
                        ruff_bin,
                        "check",
                        "--select",
                        "E9,F63,F7,F82",
                        "--output-format",
                        "concise",
                        "--stdin-filename",
                        file_path,
                        "-",
                    ],
                    input=code,
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                if proc.returncode != 0:
                    for line in proc.stdout.splitlines():
                        line = line.strip()
                        if line and not line.startswith("Found ") and not line.startswith("[*]"):
                            linter_errors.append(line)
            except Exception:
                pass

    ok = not syntax_errors and not linter_errors
    return ValidationReport(ok=ok, syntax_errors=syntax_errors, linter_errors=linter_errors)


def run_workspace_command(command: str, cwd: Path, timeout: int = 45) -> tuple[int, str]:
    """Run an explicit test/build/lint command in workspace and return exit code + output."""
    proc = subprocess.run(
        command,
        shell=True,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    if len(output) > 4000:
        output = output[-4000:]
    return proc.returncode, output


def detect_project_validators(workspace: Path) -> list[dict[str, str]]:
    """
    Auto-detect polyglot compiler, linter, and unit-test toolchains present in `workspace`.
    Covers .NET/C#, Node.js/JS, TypeScript, PHP, Rust, Go, and Python.
    """
    detected: list[dict[str, str]] = []
    if not workspace.exists():
        return detected

    # .NET / C# (net6/7/8/9+): build + unit tests if any test project is present
    csproj_files = list(workspace.glob("*.csproj")) + list(workspace.glob("*/*.csproj"))
    has_dotnet_proj = any(workspace.glob("*.sln")) or bool(csproj_files)
    if has_dotnet_proj and shutil.which("dotnet"):
        detected.append({"name": ".NET Build (Roslyn)", "command": "dotnet build --no-restore -v q --nologo"})
        has_dotnet_tests = False
        for cp in csproj_files:
            if "test" in cp.name.lower():
                has_dotnet_tests = True
                break
            try:
                txt = cp.read_text(encoding="utf-8", errors="ignore")
                if "Microsoft.NET.Test.Sdk" in txt or "xunit" in txt.lower() or "nunit" in txt.lower():
                    has_dotnet_tests = True
                    break
            except OSError:
                pass
        if has_dotnet_tests:
            detected.append({"name": ".NET Tests (dotnet test)", "command": "dotnet test --no-restore -v q --nologo"})

    # TypeScript
    if (workspace / "tsconfig.json").exists() and (shutil.which("tsc") or shutil.which("npx")):
        cmd = "tsc --noEmit" if shutil.which("tsc") else "npx --no-install tsc --noEmit"
        detected.append({"name": "TypeScript (tsc)", "command": cmd})

    # Node.js / JavaScript native `node --test` (Node 18+, zero npm deps) or `npm test`
    node_bin = shutil.which("node")
    js_test_files: list[Path] = []
    for pat in ("test_*.mjs", "*.test.mjs", "*.test.js", "tests/test_*.mjs", "tests/*.test.mjs", "tests/*.test.js"):
        js_test_files.extend(workspace.glob(pat))
    if js_test_files and node_bin:
        quoted = " ".join(f'"{p.relative_to(workspace).as_posix()}"' for p in sorted(set(js_test_files))[:12])
        detected.append({"name": "Node.js Tests (node --test)", "command": f'"{node_bin}" --test {quoted}'})
    elif (workspace / "package.json").exists() and shutil.which("npm"):
        try:
            import json as _json

            pkg = _json.loads((workspace / "package.json").read_text(encoding="utf-8", errors="ignore"))
            test_script = str((pkg.get("scripts") or {}).get("test") or "").strip()
            if test_script and "no test specified" not in test_script.lower():
                detected.append({"name": "Node.js (npm test)", "command": "npm test"})
        except Exception:
            pass

    # PHP (PHPUnit if installed + PHP test files exist)
    has_php_tests = (workspace / "tests").is_dir() and any((workspace / "tests").glob("*Test.php"))
    if has_php_tests:
        local_phpunit = workspace / "vendor" / "bin" / "phpunit"
        phpunit_bin = str(local_phpunit) if local_phpunit.exists() else (shutil.which("phpunit") or "")
        if phpunit_bin:
            detected.append({"name": "PHP (PHPUnit)", "command": f'"{phpunit_bin}"'})

    # Rust
    if (workspace / "Cargo.toml").exists() and shutil.which("cargo"):
        detected.append({"name": "Rust (cargo test)", "command": "cargo test --no-fail-fast"})

    # Go
    if (workspace / "go.mod").exists() and shutil.which("go"):
        detected.append({"name": "Go (go vet & test)", "command": "go vet ./... && go test ./..."})

    # Python (Ruff + pytest ONLY if actual Python test files exist!)
    has_py = (workspace / "pyproject.toml").exists() or any(workspace.glob("*.py"))
    ruff_bin = _find_ruff()
    if has_py and ruff_bin:
        detected.append({"name": "Python (Ruff)", "command": f'"{ruff_bin}" check --select E9,F63,F7,F82 .'})
    has_py_tests = (
        any(workspace.glob("test_*.py"))
        or any(workspace.glob("*_test.py"))
        or ((workspace / "tests").is_dir() and any((workspace / "tests").glob("*.py")))
    )
    if has_py_tests:
        detected.append({"name": "Python (pytest)", "command": f'"{sys.executable}" -B -m pytest -q'})

    return detected


def check_html_js_dom_ids(workspace: Path) -> dict[str, object] | None:
    """
    Cross-file static contract check for HTML + JS projects:
    Verifies that literal `document.getElementById('foo')` calls match an `id="foo"`
    defined in workspace HTML (or dynamically assigned in JS).
    """
    html_files: list[Path] = []
    js_files: list[Path] = []
    for p in workspace.rglob("*"):
        if not p.is_file():
            continue
        if any(part in _SKIP_CHECK_DIRS for part in p.parts):
            continue
        ext = p.suffix.lower()
        if ext in (".html", ".htm"):
            html_files.append(p)
        elif ext in (".js", ".mjs", ".cjs"):
            js_files.append(p)

    if not html_files or not js_files:
        return None

    defined_ids: set[str] = set()
    html_ids: set[str] = set()
    for hf in html_files:
        txt = hf.read_text(encoding="utf-8", errors="ignore")
        ids = set(_HTML_ID_RE.findall(txt))
        html_ids.update(ids)
        defined_ids.update(ids)

    missing: list[str] = []
    for jf in js_files:
        txt = jf.read_text(encoding="utf-8", errors="ignore")
        defined_ids.update(_JS_SET_ID_RE.findall(txt))

    has_importmap = any(
        'type="importmap"' in hf.read_text(encoding="utf-8", errors="ignore")
        or "type='importmap'" in hf.read_text(encoding="utf-8", errors="ignore")
        for hf in html_files
    )
    has_bundler = (workspace / "vite.config.js").exists() or (workspace / "vite.config.ts").exists() or (workspace / "webpack.config.js").exists()

    for src_file in js_files + html_files:
        txt = src_file.read_text(encoding="utf-8", errors="ignore")
        rel = src_file.relative_to(workspace).as_posix()
        for line_no, line in enumerate(txt.splitlines(), start=1):
            for match in _GET_BY_ID_RE.finditer(line):
                ref_id = match.group(1)
                if ref_id not in defined_ids:
                    avail = ", ".join(sorted(html_ids)[:12]) or "(none)"
                    missing.append(
                        f"{rel}:{line_no}: Missing DOM element id '{ref_id}' in HTML (available HTML ids: {avail})"
                    )
            if not has_importmap and not has_bundler and src_file.suffix.lower() in (".js", ".mjs"):
                bm = _BARE_IMPORT_RE.match(line)
                if bm:
                    spec = bm.group(1).strip()
                    if not spec.startswith(("./", "../", "/", "http://", "https://", "node:")):
                        missing.append(
                            f"{rel}:{line_no}: Bare ES module import '{spec}' fails in browser without a bundler/importmap! "
                            f"Use a relative path ('./...') or global CDN variable (e.g. global `BABYLON` loaded via <script> in index.html)."
                        )

    return {
        "name": "HTML/JS DOM-ID Contract",
        "command": "internal:check_html_js_dom_ids",
        "ok": len(missing) == 0,
        "output": "\n".join(missing) if missing else f"OK ({len(defined_ids)} DOM IDs verified)",
    }


def extract_js_exports(code: str) -> list[str]:
    """Extract all named (and default) ES module exports from a JS/MJS/TS source file."""
    names: list[str] = []
    seen: set[str] = set()

    def _add(n: str) -> None:
        n = n.strip()
        if n and n not in seen:
            seen.add(n)
            names.append(n)

    for m in _JS_NAMED_EXPORT_DECL_RE.finditer(code):
        _add(m.group(1))
    for bm in _JS_EXPORT_BLOCK_RE.finditer(code):
        for item in bm.group(1).split(","):
            part = item.strip()
            if not part:
                continue
            if " as " in part:
                _add(part.split(" as ")[-1])
            else:
                _add(part)
    if _JS_EXPORT_DEFAULT_RE.search(code):
        _add("default")
    return names


def check_js_import_exports(workspace: Path) -> dict[str, object] | None:
    """
    Cross-file static ES module contract check:
    Verifies every relative `import { A, B } from './target.mjs'` against the actual
    exported symbols in `target.mjs` (including `export const`, `export function`, `export class`).
    """
    js_files: list[Path] = []
    for p in workspace.rglob("*"):
        if not p.is_file():
            continue
        if any(part in _SKIP_CHECK_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in (".js", ".mjs"):
            js_files.append(p)

    if len(js_files) < 2:
        return None

    exports_cache: dict[Path, list[str]] = {}

    def _get_exports(target: Path) -> list[str]:
        res = target.resolve()
        if res not in exports_cache:
            exports_cache[res] = extract_js_exports(res.read_text(encoding="utf-8", errors="ignore"))
        return exports_cache[res]

    errors: list[str] = []
    checked_imports = 0
    ws_res = workspace.resolve()

    for jf in js_files:
        txt = jf.read_text(encoding="utf-8", errors="ignore")
        rel = jf.relative_to(workspace).as_posix()
        for m in _JS_NAMED_IMPORT_RE.finditer(txt):
            checked_imports += 1
            raw_names = m.group(1)
            rel_spec = m.group(2).strip()
            line_no = txt[: m.start()].count("\n") + 1
            target = (jf.parent / rel_spec).resolve()
            if not str(target).startswith(str(ws_res)):
                continue
            if not target.exists() and not target.suffix:
                for ext in (".js", ".mjs"):
                    if (jf.parent / (rel_spec + ext)).exists():
                        target = (jf.parent / (rel_spec + ext)).resolve()
                        break
            if not target.exists() or not target.is_file():
                errors.append(f"{rel}:{line_no}: Imported module '{rel_spec}' does not exist.")
                continue

            avail = _get_exports(target)
            avail_set = set(avail)
            target_rel = target.relative_to(ws_res).as_posix()
            for item in raw_names.split(","):
                part = item.strip()
                if not part:
                    continue
                orig_name = part.split(" as ")[0].strip()
                if orig_name and orig_name not in avail_set:
                    avail_str = ", ".join(avail[:25]) or "(none)"
                    errors.append(
                        f"{rel}:{line_no}: Imports '{orig_name}' from '{target_rel}', which does NOT export it! "
                        f"Available exports in {target_rel}: [{avail_str}]"
                    )

    if checked_imports == 0 and not errors:
        return None

    return {
        "name": "ES Module Import/Export Contract",
        "command": "internal:check_js_import_exports",
        "ok": len(errors) == 0,
        "output": "\n".join(errors) if errors else f"OK ({checked_imports} relative module imports verified)",
    }


def run_project_check(
    workspace: Path,
    custom_command: str = "",
    touched_files: list[str] | None = None,
    enable_web_smoke: bool = False,
    task: str = "",
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key: str = "local",
    enable_vision: bool = True,
) -> dict[str, object]:
    """Run either the user's custom build/check command or all auto-detected project validators + JS/DOM/Playwright checks."""
    if custom_command.strip():
        code, out = run_workspace_command(custom_command.strip(), workspace)
        return {
            "ok": code == 0,
            "checks": [{"name": "Custom Check", "command": custom_command.strip(), "ok": code == 0, "output": out or "OK"}],
        }

    validators = detect_project_validators(workspace)
    # Also syntax-check touched .js/.mjs/.cjs (Node) and .php (PHP CLI) files if available
    node_bin = shutil.which("node")
    php_bin = shutil.which("php")
    if touched_files:
        for rel in touched_files:
            low = rel.lower()
            target = (workspace / rel).resolve()
            if not target.exists() or not target.is_file():
                continue
            if node_bin and low.endswith((".js", ".mjs", ".cjs")):
                validators.append({"name": f"Node JS Check ({rel})", "command": f'"{node_bin}" --check "{target}"'})
            elif php_bin and low.endswith(".php"):
                validators.append({"name": f"PHP Lint ({rel})", "command": f'"{php_bin}" -l "{target}"'})

    results: list[dict[str, object]] = []
    all_ok = True
    for v in validators:
        code, out = run_workspace_command(v["command"], workspace)
        ok = code == 0
        if not ok:
            all_ok = False
        results.append({"name": v["name"], "command": v["command"], "ok": ok, "output": out or "OK"})

    dom_check = check_html_js_dom_ids(workspace)
    if dom_check is not None:
        if not dom_check["ok"]:
            all_ok = False
        results.append(dom_check)

    esm_check = check_js_import_exports(workspace)
    if esm_check is not None:
        if not esm_check["ok"]:
            all_ok = False
        results.append(esm_check)

    # Headless Playwright + Qwen Vision Visual Smoke-Test (only for HTML web projects when static checks passed)
    if enable_web_smoke and all_ok and (workspace / "index.html").exists():
        from qwen_ide.web_smoke_test import run_web_smoke_test

        smoke = run_web_smoke_test(
            workspace=workspace,
            task=task,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
            enable_vision=enable_vision,
        )
        if smoke is not None:
            if not smoke["ok"]:
                all_ok = False
            results.append(smoke)

    if not results:
        return {
            "ok": True,
            "checks": [],
            "message": "Nincs automatikusan felismert fordító/tesztelő ebben a mappában (Tree-sitter AST aktív; egyedi parancs a Beállításokban adható meg).",
        }

    return {"ok": all_ok, "checks": results}


def format_project_check_feedback(report: dict[str, object], max_chars: int = 2400) -> str:
    """Format failing build/test checks into a concise feedback block for LLM Runtime Self-Heal."""
    checks = report.get("checks") or []
    if not isinstance(checks, list):
        return ""
    blocks: list[str] = []
    for c in checks:
        if not isinstance(c, dict) or c.get("ok"):
            continue
        out = str(c.get("output") or "").strip()
        lines = out.splitlines()
        if len(lines) > 40:
            out = "...(truncated)...\n" + "\n".join(lines[-40:])
        blocks.append(f"### FAILED: {c.get('name', 'Check')} (`{c.get('command', '')}`)\n```\n{out}\n```")
    text = "\n\n".join(blocks)
    if len(text) > max_chars:
        text = text[-max_chars:]
    return text
