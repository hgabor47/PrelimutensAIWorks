from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node
from tree_sitter_language_pack import get_parser

EXT_TO_LANG: dict[str, str] = {
    # Python
    ".py": "python",
    ".pyi": "python",
    # Web / JS / TS
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".html": "html",
    ".htm": "html",
    ".razor": "html",
    ".vue": "html",
    ".svelte": "html",
    ".css": "css",
    ".scss": "scss",
    # .NET / C#
    ".cs": "csharp",
    ".csproj": "xml",
    ".xaml": "xml",
    ".props": "xml",
    ".targets": "xml",
    ".sln": "text",
    # C / C++ / Rust / Go / Zig
    ".c": "c",
    ".h": "cpp",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".rs": "rust",
    ".go": "go",
    ".zig": "zig",
    # JVM / Mobile / Scripting
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".swift": "swift",
    ".dart": "dart",
    ".php": "php",
    ".rb": "ruby",
    ".lua": "lua",
    ".sh": "bash",
    ".bash": "bash",
    ".ps1": "powershell",
    # Data / Config / Build
    ".sql": "sql",
    ".xml": "xml",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".cmake": "cmake",
}

# AST node types representing top-level or member definitions across languages
DEF_NODE_TYPES: set[str] = {
    # Python
    "function_definition",
    "async_function_definition",
    "class_definition",
    "decorated_definition",
    # JS / TS
    "function_declaration",
    "method_definition",
    "class_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "export_statement",
    # C# / .NET 9 / Java / Kotlin / Swift
    "record_declaration",
    "property_declaration",
    "delegate_declaration",
    "enum_declaration",
    "struct_declaration",
    "method_declaration",
    "constructor_declaration",
    "namespace_declaration",
    "file_scoped_namespace_declaration",
    # C / C++
    "class_specifier",
    "struct_specifier",
    # Rust
    "struct_item",
    "enum_item",
    "impl_item",
    "trait_item",
    "function_item",
    "mod_item",
    "type_item",
    # Go
    "type_declaration",
}

IMPORT_NODE_TYPES: set[str] = {
    "import_statement",
    "import_from_statement",
    "using_directive",
    "preproc_include",
    "use_declaration",
    "import_declaration",
}

IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


@dataclass
class CodeSymbol:
    name: str
    kind: str  # "class", "function", "method", "interface", etc.
    signature: str
    file_path: str
    start_line: int
    end_line: int
    parent: str | None = None


@dataclass
class CodeChunk:
    chunk_id: str
    file_path: str
    kind: str  # "code"
    symbol: str
    start_line: int
    end_line: int
    content: str
    parent_context: str = ""  # Optional header/signature context


@dataclass
class ParsedFile:
    file_path: str
    language: str
    symbols: list[CodeSymbol] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    references: set[str] = field(default_factory=set)
    chunks: list[CodeChunk] = field(default_factory=list)
    syntax_errors: list[str] = field(default_factory=list)


def detect_language(path: str | Path) -> str | None:
    return EXT_TO_LANG.get(Path(path).suffix.lower())


def _extract_name(node: Node, source_bytes: bytes) -> str:
    for field_name in ("name", "declarator"):
        child = node.child_by_field_name(field_name)
        if child is not None:
            text = source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="ignore")
            # Strip C++/Rust parameter tails if declarator
            m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)", text)
            if m:
                return m.group(1)
    # Fallback: first identifier child
    for child in node.children:
        if "identifier" in child.type:
            return source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="ignore")
    return f"anon_{node.start_point[0] + 1}"


def _extract_signature(node: Node, lines: list[str]) -> str:
    """Extract clean header/signature line(s) without the function/class body."""
    start_row = node.start_point[0]
    end_row = min(node.end_point[0], start_row + 4)
    sig_lines: list[str] = []
    for row in range(start_row, end_row + 1):
        line = lines[row].strip()
        if not line:
            continue
        sig_lines.append(line)
        if line.endswith(":") or line.endswith("{") or line.endswith(";"):
            break
    sig = " ".join(sig_lines)
    # Trim opening brace for compactness
    if sig.endswith("{"):
        sig = sig[:-1].strip()
    if len(sig) > 160:
        sig = sig[:157] + "..."
    return sig


def check_syntax_errors(code: str, file_path: str | Path) -> list[str]:
    """Ultra-fast (<5ms) Tree-sitter syntax verification for any supported language."""
    lang = detect_language(file_path)
    if not lang:
        return []
    try:
        parser = get_parser(lang)
    except Exception:
        return []

    source_bytes = code.encode("utf-8", errors="ignore")
    tree = parser.parse(source_bytes)
    errors: list[str] = []

    def walk(node: Node) -> None:
        if node.type == "ERROR" or node.is_missing:
            line = node.start_point[0] + 1
            col = node.start_point[1] + 1
            snippet = source_bytes[node.start_byte : min(node.end_byte, node.start_byte + 60)].decode(
                "utf-8", errors="ignore"
            ).replace("\n", " ")
            kind = "Missing token" if node.is_missing else "Syntax error"
            errors.append(f"{kind} at line {line}, col {col}: `{snippet}`")
            return
        if node.has_error:
            for child in node.children:
                walk(child)

    if tree.root_node.has_error:
        walk(tree.root_node)
    return errors


def parse_code_file(file_path: str, content: str, max_chunk_lines: int = 80) -> ParsedFile:
    """Parse a source file into AST symbols, imports, identifier references, and clean chunks."""
    lang = detect_language(file_path) or "text"
    lines = content.splitlines()
    parsed = ParsedFile(file_path=file_path, language=lang)

    if not lines:
        return parsed

    # Collect identifier references for lightweight call/dependency graph
    parsed.references = set(IDENT_RE.findall(content))

    if lang == "text":
        parsed.chunks = _fallback_chunks(file_path, lines, max_chunk_lines)
        return parsed

    try:
        parser = get_parser(lang)
    except Exception:
        parsed.chunks = _fallback_chunks(file_path, lines, max_chunk_lines)
        return parsed

    source_bytes = content.encode("utf-8", errors="ignore")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    if root.has_error:
        parsed.syntax_errors = check_syntax_errors(content, file_path)

    covered_ranges: list[tuple[int, int]] = []

    def visit(node: Node, parent_class: str | None = None) -> None:
        ntype = node.type

        if ntype in IMPORT_NODE_TYPES:
            imp_text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="ignore").strip()
            if imp_text:
                parsed.imports.append(imp_text.splitlines()[0][:120])
            return

        # Unwrap decorated definitions (Python @decorator) or export statements (JS/TS)
        if ntype in ("decorated_definition", "export_statement"):
            for child in node.children:
                if child.type in DEF_NODE_TYPES:
                    # Use outer node span so decorator/export is included in the chunk
                    _record_definition(node, child, parent_class)
                    return
            # Fall through if export statement has no inner def
            for child in node.children:
                visit(child, parent_class)
            return

        if ntype in DEF_NODE_TYPES:
            _record_definition(node, node, parent_class)
            return

        for child in node.children:
            visit(child, parent_class)

    def _record_definition(span_node: Node, def_node: Node, parent_class: str | None) -> None:
        name = _extract_name(def_node, source_bytes)
        sig = _extract_signature(def_node, lines)
        start_line = span_node.start_point[0] + 1
        end_line = span_node.end_point[0] + 1

        is_class = any(k in def_node.type for k in ("class", "struct", "interface", "trait", "impl", "enum"))
        kind = "class" if is_class else ("method" if parent_class else "function")
        full_name = f"{parent_class}.{name}" if parent_class else name

        parsed.symbols.append(
            CodeSymbol(
                name=full_name,
                kind=kind,
                signature=sig,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                parent=parent_class,
            )
        )

        # If it's a large class, recurse into its methods so each method gets its own focused chunk
        span_len = end_line - start_line + 1
        if is_class and span_len > max_chunk_lines:
            # Add class header chunk
            header_end = min(end_line, start_line + 25)
            chunk_text = "\n".join(lines[start_line - 1 : header_end])
            parsed.chunks.append(
                CodeChunk(
                    chunk_id=f"{file_path}:{start_line}-{header_end}:{full_name}",
                    file_path=file_path,
                    kind="code",
                    symbol=full_name,
                    start_line=start_line,
                    end_line=header_end,
                    content=chunk_text,
                    parent_context=sig,
                )
            )
            covered_ranges.append((start_line, header_end))
            for child in def_node.children:
                visit(child, parent_class=full_name)
        else:
            # Chunk entire function/method/compact class intact
            chunk_end = min(end_line, start_line + max_chunk_lines * 2)
            chunk_text = "\n".join(lines[start_line - 1 : chunk_end])
            parsed.chunks.append(
                CodeChunk(
                    chunk_id=f"{file_path}:{start_line}-{chunk_end}:{full_name}",
                    file_path=file_path,
                    kind="code",
                    symbol=full_name,
                    start_line=start_line,
                    end_line=chunk_end,
                    content=chunk_text,
                    parent_context=f"class {parent_class}" if parent_class else "",
                )
            )
            covered_ranges.append((start_line, chunk_end))
            if is_class:
                # Still extract method symbols for Repo Map without duplicating chunks
                for child in def_node.children:
                    _extract_nested_symbols_only(child, full_name)

    def _extract_nested_symbols_only(node: Node, parent_class: str) -> None:
        if node.type in DEF_NODE_TYPES and node.type not in ("decorated_definition", "export_statement"):
            name = _extract_name(node, source_bytes)
            sig = _extract_signature(node, lines)
            parsed.symbols.append(
                CodeSymbol(
                    name=f"{parent_class}.{name}",
                    kind="method",
                    signature=sig,
                    file_path=file_path,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    parent=parent_class,
                )
            )
            return
        for child in node.children:
            _extract_nested_symbols_only(child, parent_class)

    visit(root)

    # If file had no top-level AST definitions (e.g., scripts, config, HTML), add clean fallback chunks
    if not parsed.chunks:
        parsed.chunks = _fallback_chunks(file_path, lines, max_chunk_lines)

    return parsed


def _fallback_chunks(file_path: str, lines: list[str], step: int = 60) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []
    overlap = 6
    for i in range(0, len(lines), step):
        end = min(len(lines), i + step + overlap)
        block = "\n".join(lines[i:end])
        if not block.strip():
            continue
        chunks.append(
            CodeChunk(
                chunk_id=f"{file_path}:{i + 1}-{end}:block",
                file_path=file_path,
                kind="code",
                symbol=f"{Path(file_path).name}#L{i + 1}",
                start_line=i + 1,
                end_line=end,
                content=block,
            )
        )
    return chunks
