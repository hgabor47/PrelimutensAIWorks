from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

BLOCK_RE = re.compile(
    r"<<<<<<<\s*SEARCH\s*\r?\n(.*?)\r?\n=======\s*\r?\n(.*?)(?:\r?\n)?>>>>>>>\s*REPLACE",
    re.DOTALL,
)
FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\r?\n(.*?)\r?\n```", re.DOTALL)


def extract_new_file_content(llm_output: str) -> str:
    """Extract clean full file content from a fenced code block (or raw text) for brand-new files."""
    # If model still used SEARCH/REPLACE on a new file, honor the REPLACE body
    blocks = extract_search_replace_blocks(llm_output)
    if blocks:
        return "\n".join(b.replace for b in blocks).strip() + "\n"

    matches = FENCED_CODE_RE.findall(llm_output)
    if matches:
        # Pick the longest code block (avoids tiny inline snippets)
        longest = max(matches, key=len)
        return longest.rstrip() + "\n"

    return llm_output.strip() + "\n" if llm_output.strip() else ""


@dataclass
class SearchReplaceBlock:
    search: str
    replace: str


@dataclass
class PatchResult:
    success: bool
    new_content: str
    applied_blocks: int
    total_blocks: int
    match_modes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    unified_diff: str = ""


def extract_search_replace_blocks(llm_output: str) -> list[SearchReplaceBlock]:
    """Extract all SEARCH/REPLACE blocks from model output."""
    blocks: list[SearchReplaceBlock] = []
    for match in BLOCK_RE.finditer(llm_output):
        blocks.append(SearchReplaceBlock(search=match.group(1), replace=match.group(2)))
    return blocks


def _find_line_aligned(content: str, search: str) -> int:
    """Find `search` only when aligned at the start of a line (index 0 or preceded by newline)."""
    start = 0
    while True:
        idx = content.find(search, start)
        if idx == -1:
            return -1
        if idx == 0 or content[idx - 1] == "\n":
            return idx
        start = idx + 1


def _apply_indent_normalized(content: str, search: str, replace: str) -> str | None:
    """Match line-by-line ignoring leading/trailing whitespace drift."""
    content_lines = content.splitlines(keepends=True)
    search_lines = [ln.strip() for ln in search.splitlines()]
    if not search_lines:
        return None

    n = len(search_lines)
    for i in range(0, len(content_lines) - n + 1):
        window = [content_lines[j].strip() for j in range(i, i + n)]
        if window == search_lines:
            # Preserve base indentation shift if needed
            orig_first = content_lines[i]
            search_first = search.splitlines()[0]
            orig_indent = len(orig_first) - len(orig_first.lstrip(" \t"))
            search_indent = len(search_first) - len(search_first.lstrip(" \t"))
            indent_diff = orig_indent - search_indent

            rep_lines = replace.splitlines(keepends=True)
            if rep_lines and not rep_lines[-1].endswith("\n") and content_lines[i + n - 1].endswith("\n"):
                rep_lines[-1] += "\n"

            if indent_diff > 0:
                pad = " " * indent_diff
                rep_lines = [(pad + ln if ln.strip() else ln) for ln in rep_lines]

            return "".join(content_lines[:i] + rep_lines + content_lines[i + n :])
    return None


def _apply_fuzzy(content: str, search: str, replace: str, min_ratio: float = 88.0) -> str | None:
    """Sliding-window rapidfuzz matcher for small 4-bit quantization drift."""
    content_lines = content.splitlines(keepends=True)
    search_lines = search.splitlines()
    n = len(search_lines)
    if n == 0 or n > len(content_lines):
        return None

    search_norm = "\n".join(ln.strip() for ln in search_lines)
    best_score = 0.0
    best_idx = -1

    for i in range(0, len(content_lines) - n + 1):
        cand_norm = "\n".join(content_lines[j].strip() for j in range(i, i + n))
        score = fuzz.ratio(search_norm, cand_norm)
        if score > best_score:
            best_score = score
            best_idx = i

    if best_score < min_ratio or best_idx < 0:
        return None

    rep_lines = replace.splitlines(keepends=True)
    if rep_lines and not rep_lines[-1].endswith("\n") and content_lines[best_idx + n - 1].endswith("\n"):
        rep_lines[-1] += "\n"

    return "".join(content_lines[:best_idx] + rep_lines + content_lines[best_idx + n :])


def apply_search_replace(original: str, llm_output: str, file_path: str = "file") -> PatchResult:
    """
    Apply SEARCH/REPLACE blocks with 3-tier tolerance:
      1. Exact match
      2. Whitespace/indentation normalized match
      3. RapidFuzz fuzzy line-window match (>=88%)
    """
    blocks = extract_search_replace_blocks(llm_output)
    if not blocks:
        extracted = extract_new_file_content(llm_output)
        # Case A: brand-new / empty file -> accept fenced code directly
        if not original.strip() and extracted.strip():
            diff = "".join(
                difflib.unified_diff(
                    [],
                    extracted.splitlines(keepends=True),
                    fromfile=f"a/{file_path}",
                    tofile=f"b/{file_path}",
                )
            )
            return PatchResult(
                success=True,
                new_content=extracted,
                applied_blocks=1,
                total_blocks=1,
                match_modes=["new_file_fenced"],
                errors=[],
                unified_diff=diff,
            )

        # Case B: model returned a complete, non-lazy full-file rewrite inside a fenced block
        orig_lines = original.splitlines()
        ext_lines = extracted.splitlines()
        has_lazy_stub = any(
            marker in extracted.lower()
            for marker in ("... rest of", "... remaining", "unchanged code", "a többi kód")
        )
        if (
            extracted.strip()
            and FENCED_CODE_RE.search(llm_output)
            and not has_lazy_stub
            and len(ext_lines) >= max(10, int(len(orig_lines) * 0.6))
        ):
            diff = "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    extracted.splitlines(keepends=True),
                    fromfile=f"a/{file_path}",
                    tofile=f"b/{file_path}",
                )
            )
            return PatchResult(
                success=True,
                new_content=extracted,
                applied_blocks=1,
                total_blocks=1,
                match_modes=["full_file_fallback"],
                errors=[],
                unified_diff=diff,
            )

        return PatchResult(
            success=False,
            new_content=original,
            applied_blocks=0,
            total_blocks=0,
            errors=["No valid <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks found in output."],
        )

    current = original
    applied = 0
    modes: list[str] = []
    errors: list[str] = []

    for idx, blk in enumerate(blocks, start=1):
        # Allow creating/appending to an empty file when SEARCH is empty
        if not blk.search.strip() and not current.strip():
            current = blk.replace
            applied += 1
            modes.append("new_file")
            continue

        # Tier 1: Line-aligned exact match (prevents accidental mid-line substring matches)
        exact_idx = _find_line_aligned(current, blk.search)
        if exact_idx != -1:
            current = current[:exact_idx] + blk.replace + current[exact_idx + len(blk.search) :]
            applied += 1
            modes.append("exact")
            continue

        # Tier 2: Whitespace/indent normalized
        res = _apply_indent_normalized(current, blk.search, blk.replace)
        if res is not None:
            current = res
            applied += 1
            modes.append("indent_normalized")
            continue

        # Tier 3: RapidFuzz sliding window
        res = _apply_fuzzy(current, blk.search, blk.replace)
        if res is not None:
            current = res
            applied += 1
            modes.append("fuzzy")
            continue

        preview = blk.search.splitlines()[0][:80] if blk.search.splitlines() else ""
        errors.append(f"Block #{idx} failed to match in {file_path} (starts with: `{preview}`)")

    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            current.splitlines(keepends=True),
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
        )
    )

    return PatchResult(
        success=(applied == len(blocks) and len(errors) == 0),
        new_content=current,
        applied_blocks=applied,
        total_blocks=len(blocks),
        match_modes=modes,
        errors=errors,
        unified_diff=diff,
    )
