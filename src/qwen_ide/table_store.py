from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

import duckdb

from qwen_ide.repo_map import estimate_tokens

SAFE_IDENT_RE = re.compile(r"[^a-z0-9_]+")
FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL)\b",
    re.IGNORECASE,
)


def _slugify_ident(name: str, fallback: str = "col") -> str:
    """Convert any Hungarian/Unicode filename, sheet name, or column header into a safe SQL identifier."""
    norm = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    slug = SAFE_IDENT_RE.sub("_", norm.lower()).strip("_")
    if not slug:
        slug = fallback
    if slug[0].isdigit():
        slug = f"t_{slug}"
    return slug[:60]


def _dedupe_headers(raw_headers: list[Any]) -> list[str]:
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, h in enumerate(raw_headers, start=1):
        base = _slugify_ident(str(h) if h is not None else "", fallback=f"col_{idx}")
        count = seen.get(base, 0)
        seen[base] = count + 1
        result.append(base if count == 0 else f"{base}_{count + 1}")
    return result


def _coerce_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val
    s = str(val).strip()
    if s == "":
        return None
    # Try numeric coercion for CSV strings (supports standard dot decimal)
    try:
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d+\.\d+", s):
            return float(s)
    except ValueError:
        pass
    return s


def _infer_sql_type(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "VARCHAR"
    if all(isinstance(v, bool) for v in non_null):
        return "BOOLEAN"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "BIGINT"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "DOUBLE"
    return "VARCHAR"


def _rows_to_markdown(columns: list[str], rows: list[tuple[Any, ...]], max_rows: int = 50) -> str:
    if not columns:
        return ""
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, sep]
    for r in rows[:max_rows]:
        cells = [("" if v is None else str(v)).replace("|", "\\|").replace("\n", " ")[:120] for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    if len(rows) > max_rows:
        lines.append(f"\n*(... további {len(rows) - max_rows} sor a DuckDB táblában)*")
    return "\n".join(lines)


class TableStore:
    """
    DuckDB-backed Analytical Spreadsheet Engine (0 MB VRAM, C++ OLAP speed).
    Ingests `.xlsx`, `.xlsm`, `.csv`, `.tsv` into queryable SQL tables, maintains
    a compact schema catalog, and executes strictly read-only SQL queries.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_catalog()

    def _connect(self, read_only: bool = False) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path), read_only=read_only)

    def _init_catalog(self) -> None:
        con = self._connect(read_only=False)
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS _qwen_table_catalog (
                    table_name VARCHAR PRIMARY KEY,
                    file_path VARCHAR NOT NULL,
                    sheet_name VARCHAR NOT NULL,
                    row_count BIGINT NOT NULL,
                    columns_json VARCHAR NOT NULL,
                    sample_md VARCHAR NOT NULL
                )
                """
            )
        finally:
            con.close()

    def clear(self) -> None:
        if self.db_path.exists():
            self.db_path.unlink(missing_ok=True)
        wal = Path(str(self.db_path) + ".wal")
        if wal.exists():
            wal.unlink(missing_ok=True)
        self._init_catalog()

    def remove_file(self, rel_path: str) -> None:
        con = self._connect(read_only=False)
        try:
            rows = con.execute(
                "SELECT table_name FROM _qwen_table_catalog WHERE file_path = ?",
                [rel_path],
            ).fetchall()
            for (tname,) in rows:
                con.execute(f'DROP TABLE IF EXISTS "{tname}"')
            con.execute("DELETE FROM _qwen_table_catalog WHERE file_path = ?", [rel_path])
        finally:
            con.close()

    def _read_sheets(self, abs_path: Path) -> list[tuple[str, list[str], list[list[Any]]]]:
        """Read all sheets from XLSX/XLSM or single table from CSV/TSV."""
        ext = abs_path.suffix.lower()
        if ext in (".csv", ".tsv"):
            delim = "\t" if ext == ".tsv" else None
            raw_text = abs_path.read_text(encoding="utf-8-sig", errors="ignore")
            if not raw_text.strip():
                return []
            if delim is None:
                try:
                    dialect = csv.Sniffer().sniff(raw_text[:4096], delimiters=",;\t")
                    delim = dialect.delimiter
                except csv.Error:
                    delim = ";" if raw_text.splitlines()[0].count(";") > raw_text.splitlines()[0].count(",") else ","
            reader = csv.reader(raw_text.splitlines(), delimiter=delim)
            all_rows = [r for r in reader if any(c.strip() for c in r)]
            if not all_rows:
                return []
            headers = _dedupe_headers(all_rows[0])
            data = [[_coerce_value(v) for v in (r + [None] * (len(headers) - len(r)))[: len(headers)]] for r in all_rows[1:]]
            return [(abs_path.stem, headers, data)]

        # Excel (.xlsx / .xlsm) via openpyxl streaming read_only mode
        import openpyxl

        wb = openpyxl.load_workbook(str(abs_path), read_only=True, data_only=True)
        sheets: list[tuple[str, list[str], list[list[Any]]]] = []
        try:
            for sname in wb.sheetnames:
                ws = wb[sname]
                raw_rows: list[list[Any]] = []
                for row in ws.iter_rows(values_only=True):
                    if any(cell is not None and str(cell).strip() != "" for cell in row):
                        raw_rows.append(list(row))
                if not raw_rows:
                    continue
                headers = _dedupe_headers(raw_rows[0])
                width = len(headers)
                data = [
                    [_coerce_value(v) for v in (r + [None] * (width - len(r)))[:width]]
                    for r in raw_rows[1:]
                ]
                sheets.append((sname, headers, data))
        finally:
            wb.close()
        return sheets

    def ingest_spreadsheet(self, abs_path: Path, rel_path: str) -> str:
        """
        Load all sheets into DuckDB and return a clean Markdown schema + preview document
        for indexing into HybridStore (with full Markdown table if <= 80 rows).
        """
        self.remove_file(rel_path)
        sheets = self._read_sheets(abs_path)
        if not sheets:
            return f"# {rel_path}\n\n(Üres táblázat)"

        file_slug = _slugify_ident(Path(rel_path).stem, fallback="sheet")
        md_sections: list[str] = [f"# {rel_path} (Táblázat / DuckDB)"]

        con = self._connect(read_only=False)
        try:
            for idx, (sheet_name, headers, data) in enumerate(sheets, start=1):
                sheet_slug = _slugify_ident(sheet_name, fallback=f"s{idx}")
                tname = f"{file_slug}__{sheet_slug}" if len(sheets) > 1 else file_slug
                # Ensure uniqueness if two files in different subfolders share a stem
                existing = con.execute(
                    "SELECT file_path FROM _qwen_table_catalog WHERE table_name = ?", [tname]
                ).fetchone()
                if existing and existing[0] != rel_path:
                    tname = f"{tname}_{abs(hash(rel_path)) % 10000}"

                # Infer column types from up to 200 sample rows
                col_types: list[tuple[str, str]] = []
                for c_idx, col in enumerate(headers):
                    col_vals = [row[c_idx] for row in data[:200]]
                    col_types.append((col, _infer_sql_type(col_vals)))

                cols_ddl = ", ".join(f'"{c}" {t}' for c, t in col_types)
                con.execute(f'DROP TABLE IF EXISTS "{tname}"')
                con.execute(f'CREATE TABLE "{tname}" ({cols_ddl})')

                if data:
                    placeholders = ", ".join("?" for _ in headers)
                    # Cast mismatched cells gracefully to None/str when inserting
                    typed_rows: list[tuple[Any, ...]] = []
                    for row in data:
                        fixed = []
                        for val, (_, ctype) in zip(row, col_types):
                            if val is None:
                                fixed.append(None)
                            elif ctype == "VARCHAR":
                                fixed.append(str(val))
                            elif ctype == "BIGINT":
                                try:
                                    fixed.append(int(val))
                                except (TypeError, ValueError):
                                    fixed.append(None)
                            elif ctype == "DOUBLE":
                                try:
                                    fixed.append(float(val))
                                except (TypeError, ValueError):
                                    fixed.append(None)
                            else:
                                fixed.append(val)
                        typed_rows.append(tuple(fixed))
                    con.executemany(f'INSERT INTO "{tname}" VALUES ({placeholders})', typed_rows)

                sample_rows = [tuple(r) for r in data[:5]]
                sample_md = _rows_to_markdown(headers, sample_rows, max_rows=5)
                con.execute(
                    """
                    INSERT OR REPLACE INTO _qwen_table_catalog
                        (table_name, file_path, sheet_name, row_count, columns_json, sample_md)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [tname, rel_path, sheet_name, len(data), json.dumps(col_types), sample_md],
                )

                cols_desc = ", ".join(f"`{c}` ({t})" for c, t in col_types)
                sec_lines = [
                    f"## Munkalap: {sheet_name} (SQL tábla: `{tname}`, {len(data)} sor)",
                    f"Oszlopok: {cols_desc}",
                ]
                if len(data) <= 80:
                    sec_lines.append(_rows_to_markdown(headers, [tuple(r) for r in data], max_rows=80))
                else:
                    sec_lines.append("### Minta sorok (első 5 sor)\n" + sample_md)
                md_sections.append("\n\n".join(sec_lines))
        finally:
            con.close()

        return "\n\n".join(md_sections)

    def has_tables(self) -> bool:
        if not self.db_path.exists():
            return False
        con = self._connect(read_only=True)
        try:
            cnt = con.execute("SELECT COUNT(*) FROM _qwen_table_catalog").fetchone()[0]
            return int(cnt) > 0
        except Exception:
            return False
        finally:
            con.close()

    def get_schema_catalog_text(
        self,
        filter_files: list[str] | None = None,
        max_tokens: int = 2500,
    ) -> str:
        """Render DuckDB table schemas + sample rows for Qwen's Text-to-SQL prompt."""
        if not self.db_path.exists():
            return "(Nincs indexelt táblázat.)"
        con = self._connect(read_only=True)
        try:
            if filter_files:
                placeholders = ", ".join("?" for _ in filter_files)
                rows = con.execute(
                    f"SELECT * FROM _qwen_table_catalog WHERE file_path IN ({placeholders}) ORDER BY file_path, sheet_name",
                    filter_files,
                ).fetchall()
                if not rows:
                    rows = con.execute(
                        "SELECT * FROM _qwen_table_catalog ORDER BY file_path, sheet_name LIMIT 20"
                    ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM _qwen_table_catalog ORDER BY file_path, sheet_name LIMIT 20"
                ).fetchall()
        finally:
            con.close()

        if not rows:
            return "(Nincs indexelt táblázat.)"

        parts = ["# DUCKDB TÁBLÁZAT SÉMÁK (SQL-lel lekérdezhető Excel/CSV fájlok)"]
        used = estimate_tokens(parts[0])
        for tname, fpath, sname, rcount, cols_json, sample_md in rows:
            cols = json.loads(cols_json)
            cols_str = ", ".join(f'"{c}" {t}' for c, t in cols)
            block = (
                f"\n## SQL tábla: `{tname}` (Forrás: `{fpath}`, munkalap: `{sname}`, sorok: {rcount})\n"
                f"Oszlopok: {cols_str}\n"
                f"{sample_md}"
            )
            bt = estimate_tokens(block)
            if used + bt > max_tokens:
                break
            parts.append(block)
            used += bt

        return "\n".join(parts)

    def execute_readonly_sql(self, sql: str, max_rows: int = 100) -> dict[str, Any]:
        """Strictly read-only DuckDB SQL execution (SELECT / WITH only, zero mutation risk)."""
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            return {"ok": False, "error": "Empty SQL query."}

        upper = cleaned.lstrip("(").upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            return {"ok": False, "error": "Security error: Only SELECT / WITH read-only queries are allowed."}

        # Strip single-quoted string literals before checking forbidden DDL/DML keywords
        no_strings = re.sub(r"'[^']*'", "''", cleaned)
        m = FORBIDDEN_SQL_RE.search(no_strings)
        if m:
            return {"ok": False, "error": f"Security error: Forbidden SQL keyword `{m.group(1)}`."}

        con = self._connect(read_only=True)
        try:
            rel = con.execute(cleaned)
            columns = [desc[0] for desc in (rel.description or [])]
            rows = rel.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            rows = rows[:max_rows]
            md = _rows_to_markdown(columns, rows, max_rows=max_rows)
            return {
                "ok": True,
                "sql": cleaned,
                "columns": columns,
                "rows": [list(r) for r in rows],
                "row_count": len(rows),
                "truncated": truncated,
                "markdown_table": md,
            }
        except Exception as exc:
            return {"ok": False, "sql": cleaned, "error": str(exc)}
        finally:
            con.close()
