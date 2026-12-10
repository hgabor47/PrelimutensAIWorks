from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qwen_ide.ast_parser import check_syntax_errors, parse_code_file
from qwen_ide.config import Settings
from qwen_ide.doc_parser import parse_document_file, render_document_map
from qwen_ide.hybrid_store import HybridStore
from qwen_ide.llm_client import LLMResponse, extract_json_text, split_thinking
from qwen_ide.orchestrator import OpusOrchestrator
from qwen_ide.patcher import apply_search_replace
from qwen_ide.repo_map import RepoMapEngine
from qwen_ide.validator import validate_code


def test_ast_parser_python_and_syntax_errors():
    code = '''
import math

class Calculator:
    def add(self, a: int, b: int) -> int:
        return a + b

def compute_area(r: float) -> float:
    return math.pi * r * r
'''
    parsed = parse_code_file("calc.py", code)
    names = {s.name for s in parsed.symbols}
    assert "Calculator" in names
    assert "Calculator.add" in names
    assert "compute_area" in names
    assert parsed.syntax_errors == []

    bad_code = "def broken(x:\n    return x\n"
    errs = check_syntax_errors(bad_code, "broken.py")
    assert len(errs) > 0


def test_polyglot_ast_csharp_rust_go():
    # C# 13 / .NET 9 (file-scoped namespace, record, class, method)
    cs_code = """
namespace MyApp.Domain;

public record OrderDto(int Id, decimal Total);

public class OrderService
{
    public decimal CalculateTax(OrderDto order) => order.Total * 0.27m;
}
"""
    cs_parsed = parse_code_file("OrderService.cs", cs_code)
    cs_names = {s.name for s in cs_parsed.symbols}
    assert "OrderDto" in cs_names
    assert "OrderService" in cs_names
    assert cs_parsed.syntax_errors == []
    assert len(check_syntax_errors("public class Broken { void M( }", "Broken.cs")) > 0

    # Rust
    rs_code = "pub struct Engine { rpm: u32 }\npub fn start(e: &Engine) -> u32 { e.rpm }\n"
    rs_parsed = parse_code_file("engine.rs", rs_code)
    rs_names = {s.name for s in rs_parsed.symbols}
    assert "Engine" in rs_names
    assert "start" in rs_names
    assert rs_parsed.syntax_errors == []


def test_repo_map_pagerank_and_impact():
    core = parse_code_file("core.py", "def shared_helper(x: int) -> int:\n    return x * 2\n")
    api = parse_code_file("api.py", "from core import shared_helper\ndef endpoint():\n    return shared_helper(5)\n")
    rm = RepoMapEngine()
    rm.build([core, api])

    rendered = rm.render_repo_map(max_tokens=1500)
    assert "core.py" in rendered
    assert "shared_helper" in rendered

    impact = rm.impact_analysis(["core.py"], ["shared_helper"])
    assert "api.py" in impact["dependent_files"]
    assert "api.py" in impact["symbol_callers"].get("shared_helper", [])


def test_doc_parser_hierarchy_and_cross_refs():
    md = """# 1. Bevezetés
Ez a rendszer leírása.

## 1.1 Kivételek
A díjszabást lásd 2.1 fejezetben.

# 2. Díjszabás
## 2.1 Alapdíj
Az alapdíj 100 EUR havonta.
"""
    doc = parse_document_file("spec.md", md)
    assert len(doc.sections) >= 3
    assert any("2.1" in s.cross_refs for s in doc.sections)
    dmap = render_document_map([doc], max_tokens=1000)
    assert "DOCUMENT MAP" in dmap
    assert "Alapdíj" in dmap


def test_fuzzy_patcher_three_tiers():
    original = "def greet(name):\n    msg = f'Hello {name}'\n    return msg\n"

    # Tier 1: exact
    p1 = apply_search_replace(
        original,
        "<<<<<<< SEARCH\n    msg = f'Hello {name}'\n=======\n    msg = f'Hi {name}!'\n>>>>>>> REPLACE",
        "greet.py",
    )
    assert p1.success and p1.match_modes == ["exact"]
    assert "Hi {name}!" in p1.new_content

    # Tier 2: indent drift (4-bit quantization tolerance)
    p2 = apply_search_replace(
        original,
        "<<<<<<< SEARCH\n  msg = f'Hello {name}'\n=======\n  msg = f'Szia {name}'\n>>>>>>> REPLACE",
        "greet.py",
    )
    assert p2.success and p2.match_modes == ["indent_normalized"]
    assert "    msg = f'Szia {name}'" in p2.new_content

    # Tier 3: fuzzy match (minor quote/spacing drift)
    p3 = apply_search_replace(
        original,
        "<<<<<<< SEARCH\n    msg = f\"Hello {name}\"\n    return msg\n=======\n    msg = f'Hey {name}'\n    return msg\n>>>>>>> REPLACE",
        "greet.py",
    )
    assert p3.success and p3.match_modes == ["fuzzy"]
    assert "Hey {name}" in p3.new_content

    # Brand-new file fenced code block (no SEARCH/REPLACE markers needed!)
    p4 = apply_search_replace(
        "",
        "Here is the new asteroid module:\n```python\nclass Asteroid:\n    def __init__(self, x: float):\n        self.x = x\n```\n",
        "entities/asteroid.py",
    )
    assert p4.success and p4.match_modes == ["new_file_fenced"]
    assert "class Asteroid:" in p4.new_content


def test_validator_catches_syntax_and_undefined_name():
    ok_rep = validate_code("ok.py", "def f(x: int) -> int:\n    return x + 1\n")
    assert ok_rep.ok

    bad_rep = validate_code("bad.py", "def f(x: int) -> int:\n    return unknown_var + x\n")
    assert not bad_rep.ok
    assert any("F821" in e or "unknown_var" in e for e in bad_rep.linter_errors)

    # HTML missing </script> (truncation bug!) must be caught deterministically
    trunc_html = "<!DOCTYPE html><html><body><script>const x = 1;\n"
    html_rep = validate_code("index.html", trunc_html)
    assert not html_rep.ok
    assert any("Unclosed <script>" in e for e in html_rep.syntax_errors)

    # Inline JS syntax error inside HTML must be caught
    bad_js_html = "<!DOCTYPE html><html><body><script>function broken( {</script></body></html>"
    js_rep = validate_code("index.html", bad_js_html)
    assert not js_rep.ok
    assert any("Inline <script>" in e for e in js_rep.syntax_errors)


def test_think_splitting_and_json_extraction():
    raw = "<think>Let me plan carefully.</think>\n```json\n{\"ok\": true}\n```"
    clean, thinking = split_thinking(raw)
    assert thinking == "Let me plan carefully."
    assert json.loads(extract_json_text(clean)) == {"ok": True}


def test_hybrid_store_incremental_and_fts(tmp_path: Path):
    (tmp_path / "auth.py").write_text(
        "def verify_jwt_token(token: str) -> bool:\n    return token.startswith('Bearer ')\n",
        encoding="utf-8",
    )
    (tmp_path / "guide.md").write_text(
        "# Hitelesítés\nA rendszer JWT tokent használ belépéshez.\n",
        encoding="utf-8",
    )
    cfg = Settings(workspace_dir=tmp_path, use_reranker=False)
    store = HybridStore(cfg, enable_vectors=False)

    stats1 = store.index_workspace()
    assert stats1["updated_files"] == 2
    assert stats1["total_chunks"] >= 2

    # Second run should skip unchanged files via SHA-256
    stats2 = store.index_workspace()
    assert stats2["updated_files"] == 0
    assert stats2["skipped_files"] == 2

    hits = store.search("verify_jwt_token", top_k=3, kind="code")
    assert len(hits) >= 1
    assert hits[0].file_path == "auth.py"


def test_document_engine_1000_files_needle_and_cold_restart(tmp_path: Path):
    """Verify 1,000-document indexing, pinpoint localization of file #847, and cold SQLite reload."""
    docs_dir = tmp_path / "archive"
    docs_dir.mkdir()
    for i in range(1000):
        if i == 847:
            body = (
                "# Szerződés 847\n\n"
                "## 4.2 Kötbér és garancia\n"
                "A speciális X-9942-HU kötbér mértéke napi 250 000 Ft késedelem esetén.\n"
            )
        else:
            body = f"# Dokumentum {i}\n\n## 1. Általános rész\nSzabványos műszaki leírás a {i}. projekthez.\n"
        (docs_dir / f"doc_{i:04d}.md").write_text(body, encoding="utf-8")

    cfg = Settings(workspace_dir=tmp_path, use_reranker=False)
    store = HybridStore(cfg, enable_vectors=False)
    stats = store.index_workspace()
    assert stats["doc_files"] == 1000

    # Simulate cold server restart (empty RAM, SQLite only!)
    cold_store = HybridStore(cfg, enable_vectors=False)
    hits = cold_store.search("X-9942-HU kötbér mértéke", top_k=5, kind="doc")
    assert len(hits) >= 1
    assert hits[0].file_path == "archive/doc_0847.md"

    # Query-Focused Document Map must surface doc_0847 even though it's #847 out of 1,000!
    focused_map = cold_store.get_document_map_text(filter_files=[h.file_path for h in hits])
    assert "Corpus: 1000 indexed documents" in focused_map
    assert "archive/doc_0847.md" in focused_map
    assert "4.2 Kötbér és garancia" in focused_map

    # Full section retrieval directly from SQLite after cold restart
    sec_text = cold_store.get_doc_section("archive/doc_0847.md#sec1")
    assert sec_text is not None
    assert "250 000 Ft" in sec_text

    # Deterministic counting across ALL 1,000 files (zero LLM hallucination!)
    counts = cold_store.count_documents(terms=["X-9942-HU", "Szabványos"])
    assert counts["total_indexed_docs"] == 1000
    assert counts["per_term"]["X-9942-HU"]["matching_files"] == 1
    assert counts["per_term"]["X-9942-HU"]["total_occurrences"] == 1
    assert counts["per_term"]["X-9942-HU"]["top_files"][0]["file"] == "archive/doc_0847.md"
    assert counts["per_term"]["Szabványos"]["matching_files"] == 999

    # Corpus Map-Reduce batching (1,000 files / 40 per batch = 25 batches)
    batches = cold_store.get_corpus_overview_batches(files_per_batch=40)
    assert len(batches) == 25


def test_rapidocr_and_vision_image_prep(tmp_path: Path):
    import io
    from PIL import Image, ImageDraw
    from qwen_ide.vision_ocr import VisionOCREngine

    cfg = Settings(workspace_dir=tmp_path, enable_ocr=True, enable_vlm_images=False)
    engine = VisionOCREngine(cfg, cache_db_path=tmp_path / "cache.db")

    # Tiny decorative icon (32x32) must be skipped automatically
    tiny = Image.new("RGB", (32, 32), color="white")
    tiny_buf = io.BytesIO()
    tiny.save(tiny_buf, format="PNG")
    assert engine._prepare_image(tiny_buf.getvalue()) is None

    # Generate a real text image and verify RapidOCR reads it on CPU!
    img = Image.new("RGB", (400, 100), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 35), "INVOICE 2026-881", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    assert engine._prepare_image(img_bytes) is not None
    ocr_text = engine.ocr_image_bytes(img_bytes)
    assert "2026" in ocr_text or "INVOICE" in ocr_text.upper()


def test_index_progress_tracker_and_gpu_pause():
    from qwen_ide.index_progress import IndexProgressTracker

    tr = IndexProgressTracker()
    tr.start(total_files=8)
    tr.update_file(3, 8, "contract.pdf", phase="parsing")
    tr.update_sub(4, 12, "Oldal 4/12 — Qwen Vision")
    snap = tr.snapshot()
    assert snap["running"] is True
    assert snap["file_index"] == 3
    assert snap["total_files"] == 8
    assert snap["sub_current"] == 4
    assert snap["sub_total"] == 12

    tr.pause_for_query()
    assert tr.snapshot()["paused"] is True
    tr.resume_after_query()
    assert tr.snapshot()["paused"] is False

    tr.finish({"updated_files": 8, "skipped_files": 0, "total_chunks": 42})
    done = tr.snapshot()
    assert done["running"] is False
    assert done["phase"] == "done"
    assert done["total_chunks"] == 42


def test_duckdb_xlsx_csv_and_readonly_guard(tmp_path: Path):
    import openpyxl

    # Create a real multi-row .xlsx spreadsheet
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Költségek"
    ws.append(["Vonal", "Késés_perc", "Összeg_Ft"])
    ws.append(["H5", 12, 45000])
    ws.append(["H8", 5, 15000])
    ws.append(["H5", 8, 30000])
    wb.save(tmp_path / "statisztika.xlsx")

    # Create a .csv file
    (tmp_path / "tarifa.csv").write_text("kod;ar\nA1;1200\nB2;2400\n", encoding="utf-8")

    cfg = Settings(workspace_dir=tmp_path, use_reranker=False)
    store = HybridStore(cfg, enable_vectors=False)
    stats = store.index_workspace()
    assert stats["doc_files"] == 2
    assert store.table_store.has_tables()

    schema = store.table_store.get_schema_catalog_text()
    assert "statisztika" in schema
    assert "tarifa" in schema

    # Exact DuckDB aggregation (SUM + GROUP BY)
    res = store.table_store.execute_readonly_sql(
        'SELECT "vonal", SUM("osszeg_ft") AS total, SUM("keses_perc") AS delay FROM "statisztika" GROUP BY "vonal" ORDER BY total DESC'
    )
    assert res["ok"] is True
    assert res["rows"][0] == ["H5", 75000, 20]
    assert res["rows"][1] == ["H8", 15000, 5]

    # Security guard must reject mutating SQL
    bad = store.table_store.execute_readonly_sql('DROP TABLE "statisztika"')
    assert bad["ok"] is False
    assert "Security error" in bad["error"]


def test_docx_markdown_table_extraction(tmp_path: Path):
    import zipfile
    from qwen_ide.doc_parser import extract_document_text

    doc_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:r><w:t>Menetrend táblázat</w:t></w:r></w:p>
        <w:tbl>
          <w:tr>
            <w:tc><w:p><w:r><w:t>Állomás</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Indulás</w:t></w:r></w:p></w:tc>
          </w:tr>
          <w:tr>
            <w:tc><w:p><w:r><w:t>Batthyány tér</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>08:15</w:t></w:r></w:p></w:tc>
          </w:tr>
        </w:tbl>
      </w:body>
    </w:document>"""
    docx_path = tmp_path / "menetrend.docx"
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)

    md = extract_document_text(docx_path)
    assert "| Állomás | Indulás |" in md
    assert "| Batthyány tér | 08:15 |" in md


def test_semantic_qa_cache_strict_threshold_and_invalidation(tmp_path: Path):
    import numpy as np
    from qwen_ide.qa_cache import SemanticQACache

    cache = SemanticQACache(tmp_path / "qa_cache.db", similarity_threshold=0.96)
    fp1 = cache.compute_corpus_fingerprint({"F1.pdf": "aaa111"})
    fp2 = cache.compute_corpus_fingerprint({"F1.pdf": "bbb222"})

    v_fog = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_fog_near = np.array([0.99, 0.05, 0.0], dtype=np.float32)  # cosine ~0.998 >= 0.96
    v_rain = np.array([0.85, 0.52, 0.0], dtype=np.float32)      # cosine ~0.85 < 0.96

    cache.put(
        query="Mi a teendő ködben?",
        standalone_query="Mi a teendő ködben az F1 szerint?",
        mode="locate_qa",
        corpus_fp=fp1,
        answer="Ködben csökkentett sebesség.",
        topic_label="F1 — köd",
        files=["F1.pdf"],
        query_vec=v_fog,
    )

    # Near-identical semantic query hits cache
    hit = cache.lookup("Köd esetén mi a szabály?", corpus_fp=fp1, query_vec=v_fog_near)
    assert hit is not None
    assert "csökkentett sebesség" in hit["answer"]
    assert hit["similarity"] >= 0.96

    # Distinct query ('rain') below 0.96 MUST miss
    miss = cache.lookup("Mi a teendő esőben?", corpus_fp=fp1, query_vec=v_rain)
    assert miss is None

    # Any file change (fp2) MUST invalidate cache immediately
    stale = cache.lookup("Mi a teendő ködben az F1 szerint?", corpus_fp=fp2, query_vec=v_fog)
    assert stale is None


def test_qdrant_backend_collection_naming_and_config(tmp_path: Path):
    from qwen_ide.qdrant_backend import QdrantVectorBackend, default_collection_name

    assert default_collection_name(Path(r"C:\munka\QWEN_IDE\doc")) == "qwen_ide_doc"
    qb = QdrantVectorBackend(url="http://localhost:6333/", collection="qwen_ide_doc", api_key="secret")
    assert qb.url == "http://localhost:6333"
    assert qb._headers()["api-key"] == "secret"

    cfg = Settings(workspace_dir=tmp_path, vector_backend="qdrant", qdrant_url="http://localhost:6333")
    store = HybridStore(cfg, enable_vectors=False)
    assert store.qdrant is not None
    assert store.qdrant.collection.startswith("qwen_ide_")


def test_postgres_plus_qdrant_profile_and_schema_sanitization(tmp_path: Path):
    from qwen_ide.pg_store import default_workspace_id, sanitize_schema

    assert sanitize_schema("qwen_ide") == "qwen_ide"
    assert sanitize_schema("my-schema; DROP TABLE x") == "my_schema_DROP_TABLE_x"
    assert default_workspace_id(Path(r"C:\munka\QWEN_IDE\doc")) == "doc"

    # Profile 3: Postgres + Qdrant wiring (does not connect until queried)
    cfg = Settings(
        workspace_dir=tmp_path,
        db_backend="postgres",
        postgres_dsn="postgresql://user:pass@localhost:5432/testdb",
        postgres_schema="qwen_ide",
        vector_backend="qdrant",
        qdrant_url="http://localhost:6333",
    )
    store = HybridStore(cfg, enable_vectors=False)
    assert store.pg is not None
    assert store.qdrant is not None
    assert store.vision_ocr.pg_store is store.pg
    assert store.qa_cache.pg_store is store.pg


def test_installer_asset_selection_and_llama_launcher_cmd(tmp_path: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from launcher import build_llama_command
    from setup_wizard import select_llama_release_assets

    fake_assets = [
        {"name": "llama-b5000-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/win-cuda.zip"},
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cudart.zip"},
        {"name": "llama-b5000-bin-win-vulkan-x64.zip", "browser_download_url": "https://example/win-vk.zip"},
        {"name": "llama-b5000-bin-win-cpu-x64.zip", "browser_download_url": "https://example/win-cpu.zip"},
        {"name": "llama-b5000-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://example/lin-vk.tar.gz"},
        {"name": "llama-b5000-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://example/lin-cpu.tar.gz"},
    ]

    win_cuda = select_llama_release_assets(fake_assets, "windows", "cuda")
    assert len(win_cuda) == 2
    assert any("cudart-llama" in a["name"] for a in win_cuda)

    win_vk = select_llama_release_assets(fake_assets, "windows", "vulkan")
    assert [a["name"] for a in win_vk] == ["llama-b5000-bin-win-vulkan-x64.zip"]

    lin_vk = select_llama_release_assets(fake_assets, "linux", "cuda")
    assert [a["name"] for a in lin_vk] == ["llama-b5000-bin-ubuntu-vulkan-x64.tar.gz"]

    lin_cpu = select_llama_release_assets(fake_assets, "linux", "cpu")
    assert [a["name"] for a in lin_cpu] == ["llama-b5000-bin-ubuntu-x64.tar.gz"]

    gguf = tmp_path / "Qwen3.8-27B-UD-IQ4_XS.gguf"
    mmproj = tmp_path / "mmproj-BF16.gguf"
    gguf.write_bytes(b"0")
    mmproj.write_bytes(b"0")
    cfg = Settings(
        managed_llama=True,
        llama_server_bin="bin/llama/llama-server.exe",
        gguf_model_path=str(gguf),
        mmproj_model_path=str(mmproj),
        llama_port=8080,
    )
    cmd = build_llama_command(cfg)
    assert "--mmproj" in cmd
    assert "-ctk" in cmd and "q8_0" in cmd
    assert "-fa" in cmd and "on" in cmd
    assert "20480" in cmd


class _MockLLM:
    """Simulates Qwen 27B: verifies Prefix-Cache invariance and tests Self-Healing."""

    def __init__(self) -> None:
        self.seen_prefixes: list[str] = []
        self.exec_calls = 0

    async def complete_structured(self, static_system_prefix, user_prompt, schema, temperature=0.1, max_tokens=2048):
        self.seen_prefixes.append(static_system_prefix)
        if schema.__name__ == "ExecutionPlan":
            obj = schema.model_validate({
                "summary": "Add multiply helper",
                "contracts": ["multiply(a: int, b: int) -> int"],
                "needed_files": [],
                "steps": [{"step": 1, "file_path": "math_ops.py", "goal": "Add multiply", "affected_symbols": ["add"]}],
            })
        elif schema.__name__ == "PlanCritique":
            obj = schema.model_validate({"ok": True, "issues": [], "revised_steps": []})
        else:
            obj = schema.model_validate({"reasoning": "Pick sec0", "section_ids": []})
        return obj, LLMResponse(
            content=obj.model_dump_json(),
            thinking="Checking contracts",
            prompt_tokens=1200,
            completion_tokens=120,
            cached_tokens=1000,
            elapsed_ms=250,
            tokens_per_sec=45.0,
        )

    async def complete(self, static_system_prefix, user_prompt, temperature=0.15, max_tokens=3072, json_schema_model=None):
        self.seen_prefixes.append(static_system_prefix)
        self.exec_calls += 1
        if self.exec_calls == 1:
            # First attempt intentionally has undefined variable `typo_b` to trigger Deterministic Self-Heal!
            patch = (
                "<<<<<<< SEARCH\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n"
                "=======\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n\n"
                "def multiply(a: int, b: int) -> int:\n"
                "    return a * typo_b\n"
                ">>>>>>> REPLACE"
            )
        else:
            # Second attempt fixes the Ruff F821 error cleanly
            patch = (
                "<<<<<<< SEARCH\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n"
                "=======\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n\n"
                "def multiply(a: int, b: int) -> int:\n"
                "    return a * b\n"
                ">>>>>>> REPLACE"
            )
        return LLMResponse(
            content=patch,
            thinking="",
            prompt_tokens=1400,
            completion_tokens=80,
            cached_tokens=1000,
            elapsed_ms=180,
            tokens_per_sec=44.4,
        )


@pytest.mark.asyncio
async def test_orchestrator_prefix_cache_and_self_heal(tmp_path: Path):
    (tmp_path / "math_ops.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    cfg = Settings(workspace_dir=tmp_path, use_reranker=False)
    store = HybridStore(cfg, enable_vectors=False)
    store.index_workspace()

    mock_llm = _MockLLM()
    orch = OpusOrchestrator(cfg, store, mock_llm)  # type: ignore[arg-type]

    events = [ev async for ev in orch.run_code_pipeline("Add multiply", active_file="math_ops.py")]

    # Guarantee 1: Fast CodeIntent router runs first, then all 4 coding LLM calls share the EXACT SAME byte-identical static prefix!
    assert len(mock_llm.seen_prefixes) == 5  # Router + Planner + Critique + Exec(fail) + Self-Heal(pass)
    assert len(set(mock_llm.seen_prefixes[1:])) == 1

    # Guarantee 2: Deterministic Validator caught `typo_b` and triggered Self-Heal -> final proposal valid!
    val_events = [e for e in events if e["type"] == "validation"]
    assert len(val_events) == 2
    assert val_events[0]["ok"] is False
    assert val_events[1]["ok"] is True

    previews = [e for e in events if e["type"] == "patch_preview"]
    assert len(previews) == 1
    assert previews[0]["proposal"]["valid"] is True
    assert "return a * b" in previews[0]["proposal"]["proposed_code"]


def test_fastapi_endpoints():
    from qwen_ide.server import app

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "PrelimutensAIWorks" in r_home.text

    r_val = client.post("/api/validate", json={"path": "t.py", "content": "x = 1\n"})
    assert r_val.status_code == 200
    assert r_val.json()["ok"] is True

    # Verify external i18n locale files (EN default + HU)
    r_loc = client.get("/api/locales")
    assert r_loc.status_code == 200
    assert "en" in r_loc.json()["available"] and "hu" in r_loc.json()["available"]
    r_en = client.get("/locales/en.json")
    r_hu = client.get("/locales/hu.json")
    assert r_en.status_code == 200 and r_hu.status_code == 200
    assert r_en.json()["mode_code"] == "Code IDE"
    assert r_hu.json()["mode_code"] == "Kód IDE"


def test_web_ingest_url_extraction_and_ssrf():
    import pytest
    from qwen_ide.web_ingest import extract_urls, validate_public_url

    prompt = (
        "Nézd meg ezt: https://en.wikipedia.org/wiki/Mercenary_(video_game), "
        "és hasonlítsd össze ezzel: (https://example.org/docs/intro.html). "
        "Duplikátum: https://en.wikipedia.org/wiki/Mercenary_(video_game)!"
    )
    urls = extract_urls(prompt)
    assert urls == [
        "https://en.wikipedia.org/wiki/Mercenary_(video_game)",
        "https://example.org/docs/intro.html",
    ]

    for bad in (
        "http://127.0.0.1:8765/api/status",
        "http://localhost/secret",
        "http://192.168.1.10/router",
        "http://169.254.169.254/latest/meta-data/",
        "file:///C:/Windows/win.ini",
    ):
        with pytest.raises(ValueError):
            validate_public_url(bad)


def test_web_ingest_html_to_markdown_and_slug():
    from qwen_ide.web_ingest import html_to_clean_markdown, slugify_url

    slug = slugify_url("https://en.wikipedia.org/wiki/Mercenary_(video_game)", date_str="2026-12-10")
    assert slug.startswith("2026-12-10__en_wikipedia_org__wiki_Mercenary_video_game_")
    assert slug.endswith(".md")

    sample_html = """
    <html><head><title>Mercenary (video game) - Wikipedia</title></head>
    <body>
      <nav>Navigation noise</nav>
      <main>
        <h1>Mercenary (video game)</h1>
        <p>Mercenary is an action-adventure video game designed by Paul Woakes and published by Novagen Software in 1985.</p>
        <p>The player crash-lands on the planet Targ and must escape by working for rival factions.</p>
      </main>
    </body></html>
    """
    title, md = html_to_clean_markdown(sample_html, url="https://en.wikipedia.org/wiki/Mercenary_(video_game)")
    assert "Mercenary" in title
    assert "Paul Woakes" in md
    assert "Targ" in md


def test_memo_store_and_discuss_guardrail(tmp_path):
    from qwen_ide.memo_store import append_memo_entry, slugify_topic
    from qwen_ide.orchestrator import _looks_like_discuss_only

    assert _looks_like_discuss_only("Szia, először csak gondoljuk át. Mit tudsz a Mercenaryról? csak beszélgetünk még")
    assert not _looks_like_discuss_only("Add a dark mode toggle to web/index.html")

    assert slugify_topic("Mercenary játék tervezés") == "mercenary_jatek_tervezes.md"

    r1 = append_memo_entry(
        tmp_path,
        topic="Mercenary játék tervezés",
        user_prompt="Mit tudsz a Mercenaryról?",
        summary_bullets="- 1985-ös vektoros 3D akció-kaland\n- Targ bolygó, frakciók",
    )
    assert r1.rel_path == "_memo_cache/mercenary_jatek_tervezes.md"
    assert not r1.appended

    r2 = append_memo_entry(
        tmp_path,
        topic="Mercenary játék tervezés",
        user_prompt="Legyen Three.js vagy WebGL?",
        summary_bullets="- Döntés: tiszta WebGL / Canvas wireframe retro stílus",
        existing_rel_path=r1.rel_path,
    )
    assert r2.appended
    assert r2.rel_path == r1.rel_path
    content = (tmp_path / r2.rel_path).read_text(encoding="utf-8")
    assert "Targ bolygó" in content
    assert "wireframe retro stílus" in content


def test_plan_store_save_load_and_mark_done(tmp_path):
    from qwen_ide.orchestrator import _looks_like_plan_request
    from qwen_ide.plan_store import MilestoneItem, MilestonePlan, load_plan_milestones, mark_milestone_done, save_milestone_plan

    assert _looks_like_plan_request("Készíts tervet és bontsuk mérföldkövekre a Mercenary játékot!")
    assert not _looks_like_plan_request("Fix typo in button label")

    plan = MilestonePlan(
        title="Mercenary 3D Clone",
        overview="Wireframe 3D action-adventure in HTML5 Canvas.",
        milestones=[
            MilestoneItem(
                id=1,
                title="3D Wireframe Engine",
                goal="Implement projection, camera, and cube renderer.",
                files=["engine.js", "index.html"],
                contracts=["Camera(x, y, z, yaw, pitch)"],
                verification="Render rotating wireframe cube at 60 FPS.",
            ),
            MilestoneItem(
                id=2,
                title="Targ City Map",
                goal="Add buildings and ground grid.",
                files=["world.js"],
                contracts=["World.getBuildings()"],
                verification="Fly around 10 wireframe buildings.",
            ),
        ],
    )
    saved = save_milestone_plan(tmp_path, plan, source_prompt="Build Mercenary clone")
    assert saved.rel_path == "_plans/mercenary_3d_clone_plan.md"
    assert saved.milestone_count == 2

    loaded = load_plan_milestones(tmp_path, saved.rel_path)
    assert loaded["next_milestone"]["id"] == 1
    assert loaded["milestones"][0]["done"] is False

    updated = mark_milestone_done(tmp_path, saved.rel_path, 1, done=True)
    assert updated["milestones"][0]["done"] is True
    assert updated["next_milestone"]["id"] == 2
    assert "## [x] M1: 3D Wireframe Engine" in (tmp_path / saved.rel_path).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_auto_apply_diff_writes_validated_file(tmp_path: Path):
    (tmp_path / "math_ops.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    cfg = Settings(workspace_dir=tmp_path, use_reranker=False, auto_apply_diff=True)
    store = HybridStore(cfg, enable_vectors=False)
    store.index_workspace()

    mock_llm = _MockLLM()
    orch = OpusOrchestrator(cfg, store, mock_llm)  # type: ignore[arg-type]

    events = [ev async for ev in orch.run_code_pipeline("Add multiply", active_file="math_ops.py")]
    applied_ev = [e for e in events if e["type"] == "diff_applied"]
    assert len(applied_ev) == 1
    assert applied_ev[0]["file_path"] == "math_ops.py"
    assert "def multiply" in (tmp_path / "math_ops.py").read_text(encoding="utf-8")


def test_openai_compatible_v1_endpoints(monkeypatch):
    from qwen_ide.openai_compat import extract_prompt_and_history
    from qwen_ide.server import app, runtime

    prompt, hist = extract_prompt_and_history([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is Mercenary?"},
        {"role": "assistant", "content": "A 1985 3D wireframe game."},
        {"role": "user", "content": "Which platforms?"},
    ])
    assert "Be brief." in prompt and "Which platforms?" in prompt
    assert len(hist) == 1 and hist[0]["question"] == "What is Mercenary?"

    client = TestClient(app)
    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    ids = [m["id"] for m in r_models.json()["data"]]
    assert {"prelimutens-doc", "prelimutens-architect", "prelimutens-code", "prelimutens-auto"}.issubset(set(ids))

    async def _fake_doc_pipe(**kwargs):
        yield {"type": "answer_delta", "delta": "Hello "}
        yield {"type": "answer_delta", "delta": "Prelimutens!"}
        yield {"type": "done", "answer": "Hello Prelimutens!"}

    monkeypatch.setattr(runtime.orchestrator, "run_doc_pipeline", _fake_doc_pipe)

    # Non-streaming /v1/chat/completions
    r_chat = client.post(
        "/v1/chat/completions",
        json={"model": "prelimutens-doc", "messages": [{"role": "user", "content": "Hi"}], "stream": False},
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Hello Prelimutens!"

    # Streaming /v1/chat/completions
    r_stream = client.post(
        "/v1/chat/completions",
        json={"model": "prelimutens-doc", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    assert r_stream.status_code == 200
    assert "chat.completion.chunk" in r_stream.text
    assert "Prelimutens!" in r_stream.text
    assert "data: [DONE]" in r_stream.text


@pytest.mark.asyncio
async def test_phase45_runtime_test_self_heal(tmp_path: Path):
    """Verify Phase 4.5 runs pytest after auto_apply_diff, catches a failing assertion, heals it, and passes."""
    (tmp_path / "calc.py").write_text("def double(x: int) -> int:\n    return x\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text("from calc import double\ndef test_double():\n    assert double(5) == 10\n", encoding="utf-8")

    class _TestHealMockLLM(_MockLLM):
        def __init__(self):
            super().__init__()
            self.step = 0

        async def complete_structured(self, static_system_prefix, user_prompt, schema, temperature=0.05, max_tokens=2048):
            from qwen_ide.orchestrator import CodeIntent, ExecutionPlan, PlanCritique, PlanStep
            if schema is CodeIntent:
                return CodeIntent(mode="edit", topic_label="calc", standalone_query="Fix double"), LLMResponse("{}", "", 50, 10, 0, 5, 100.0)
            if schema is ExecutionPlan:
                return ExecutionPlan(
                    summary="Update double",
                    contracts=["double(x) -> 2*x"],
                    steps=[PlanStep(step=1, file_path="calc.py", goal="Implement double(x)")],
                ), LLMResponse("{}", "", 100, 20, 0, 10, 100.0)
            return PlanCritique(ok=True, issues=[]), LLMResponse("{}", "", 100, 10, 0, 10, 100.0)

        async def complete(self, static_system_prefix, user_prompt, temperature=0.1, max_tokens=4096):
            self.step += 1
            if self.step == 1:
                # Syntactically valid, but logically wrong (returns x * 3 -> pytest fails!)
                patch = (
                    "<<<<<<< SEARCH\n"
                    "def double(x: int) -> int:\n"
                    "    return x\n"
                    "=======\n"
                    "def double(x: int) -> int:\n"
                    "    return x * 3\n"
                    ">>>>>>> REPLACE"
                )
            else:
                # Runtime Self-Heal receives pytest failure and fixes it to x * 2!
                assert "test_double" in user_prompt or "FAILED" in user_prompt
                patch = (
                    "<<<<<<< SEARCH\n"
                    "def double(x: int) -> int:\n"
                    "    return x * 3\n"
                    "=======\n"
                    "def double(x: int) -> int:\n"
                    "    return x * 2\n"
                    ">>>>>>> REPLACE"
                )
            return LLMResponse(patch, "", 200, 40, 0, 20, 100.0)

    cfg = Settings(workspace_dir=tmp_path, use_reranker=False, auto_apply_diff=True, auto_run_tests=True)
    store = HybridStore(cfg, enable_vectors=False)
    store.index_workspace()

    orch = OpusOrchestrator(cfg, store, _TestHealMockLLM())  # type: ignore[arg-type]
    events = [ev async for ev in orch.run_code_pipeline("Fix double in calc.py", active_file="calc.py")]

    pt_events = [e for e in events if e["type"] == "project_test"]
    assert len(pt_events) == 2
    assert pt_events[0]["ok"] is False
    assert pt_events[1]["ok"] is True
    assert "return x * 2" in (tmp_path / "calc.py").read_text(encoding="utf-8")


def test_html_js_dom_id_contract_check(tmp_path: Path):
    from qwen_ide.validator import check_html_js_dom_ids

    (tmp_path / "index.html").write_text('<canvas id="gameCanvas"></canvas>', encoding="utf-8")
    (tmp_path / "game.js").write_text("const c = document.getElementById('game-canvas');", encoding="utf-8")

    rep_bad = check_html_js_dom_ids(tmp_path)
    assert rep_bad is not None
    assert rep_bad["ok"] is False
    assert "game-canvas" in str(rep_bad["output"])
    assert "gameCanvas" in str(rep_bad["output"])

    (tmp_path / "index.html").write_text('<canvas id="game-canvas"></canvas>', encoding="utf-8")
    rep_ok = check_html_js_dom_ids(tmp_path)
    assert rep_ok is not None
    assert rep_ok["ok"] is True


@pytest.mark.asyncio
async def test_phase6_developer_handover_streams_guidance(tmp_path: Path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    class _StreamMockLLM(_MockLLM):
        async def complete_stream(self, static_system_prefix, user_prompt, temperature=0.2, max_tokens=700):
            assert "app.py" in user_prompt
            yield {"type": "delta", "text": "🚀 Indítás: `python app.py`"}
            yield {"type": "final", "response": LLMResponse("🚀 Indítás: `python app.py`", "", 80, 15, 0, 10, 100.0)}

    cfg = Settings(workspace_dir=tmp_path, use_reranker=False, auto_apply_diff=True, auto_run_tests=False)
    store = HybridStore(cfg, enable_vectors=False)
    store.index_workspace()

    orch = OpusOrchestrator(cfg, store, _StreamMockLLM())  # type: ignore[arg-type]
    # Reuse _MockLLM's math_ops target by creating math_ops.py
    (tmp_path / "math_ops.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    store.index_workspace()
    events = [ev async for ev in orch.run_code_pipeline("Add multiply", active_file="math_ops.py")]

    handover_phases = [e for e in events if e.get("type") == "phase" and e.get("phase") == "handover"]
    done_ev = next(e for e in events if e.get("type") == "done")
    assert len(handover_phases) == 1
    assert "python app.py" in done_ev["answer"]


def test_polyglot_validator_node_test_without_false_pytest(tmp_path: Path):
    import shutil
    from qwen_ide.validator import detect_project_validators, run_project_check

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "math.test.mjs").write_text(
        "import test from 'node:test';\n"
        "import assert from 'node:assert/strict';\n"
        "test('3d forward sign', () => { assert.equal(-(-10) > 0, true); });\n",
        encoding="utf-8",
    )

    detected = detect_project_validators(tmp_path)
    names = [d["name"] for d in detected]
    # Must NOT falsely detect Python pytest when tests/ only has .mjs files!
    assert "Python (pytest)" not in names
    if shutil.which("node"):
        assert "Node.js Tests (node --test)" in names
        rep = run_project_check(tmp_path)
        assert rep["ok"] is True


def test_web_smoke_blank_screenshot_detector():
    from io import BytesIO
    from PIL import Image, ImageDraw
    from qwen_ide.web_smoke_test import analyze_screenshot_blank

    # Solid black image -> blank!
    buf1 = BytesIO()
    Image.new("RGB", (320, 240), (0, 0, 0)).save(buf1, format="PNG")
    is_blank1, msg1 = analyze_screenshot_blank(buf1.getvalue())
    assert is_blank1 is True
    assert "Blank" in msg1

    # Rendered 3D scene with multiple shapes -> NOT blank!
    img2 = Image.new("RGB", (320, 240), (15, 30, 60))
    draw = ImageDraw.Draw(img2)
    draw.rectangle([20, 120, 300, 230], fill=(30, 140, 80))
    draw.rectangle([100, 50, 190, 150], fill=(220, 50, 70), outline=(255, 255, 255))
    buf2 = BytesIO()
    img2.save(buf2, format="PNG")
    is_blank2, _ = analyze_screenshot_blank(buf2.getvalue())
    assert is_blank2 is False


def test_patcher_empty_replace_deletes_line():
    from qwen_ide.patcher import apply_search_replace

    orig = "// header\nimport * as BABYLON from 'babylonjs';\nexport function f() { return 1; }\n"
    llm_out = (
        "<<<<<<< SEARCH\n"
        "import * as BABYLON from 'babylonjs';\n"
        "=======\n"
        ">>>>>>> REPLACE"
    )
    res = apply_search_replace(orig, llm_out)
    assert res.success is True
    assert "babylonjs" not in res.new_content
    assert "export function f()" in res.new_content


def test_model_presets_catalog_and_launcher_engram_flag():
    from qwen_ide.config import Settings
    from qwen_ide.model_presets import MODEL_PRESETS, get_model_preset
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from launcher import build_llama_command

    p4 = get_model_preset("qwen4_35b")
    assert p4.hf_repo == "unsloth/Qwen4-35B-A3B-GGUF"
    assert len(p4.gguf_files) == 2
    assert p4.primary_gguf_filename.endswith("00001-of-00002.gguf")

    p38 = get_model_preset("qwen38_27b")
    assert p38.hf_repo == "unsloth/Qwen3.8-27B-GGUF"
    assert len(p38.gguf_files) == 1
    assert set(MODEL_PRESETS.keys()) == {"qwen4_35b", "qwen38_27b"}

    # Verify launcher adds -ot per_layer_token_embd=CPU ONLY for Qwen 4, not Qwen 3.8
    cfg4 = Settings(llama_server_bin="llama-server", gguf_model_path="models/qwen4-35b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    cmd4 = build_llama_command(cfg4)
    assert "-ot" in cmd4 and "per_layer_token_embd=CPU" in cmd4

    cfg38 = Settings(llama_server_bin="llama-server", gguf_model_path="models/qwen3.8-27b/Qwen3.8-27B-UD-IQ4_XS.gguf")
    cmd38 = build_llama_command(cfg38)
    assert "-ot" not in cmd38


def test_js_import_export_contract_validator(tmp_path: Path):
    from qwen_ide.validator import check_js_import_exports, extract_js_exports

    src = tmp_path / "src"
    tests = tmp_path / "tests"
    src.mkdir()
    tests.mkdir()
    (src / "core.mjs").write_text(
        "export const WORLD_W = 1024;\n"
        "export const WORLD_H = 768;\n"
        "export function wrapPoint(p) { return p; }\n",
        encoding="utf-8",
    )
    assert extract_js_exports((src / "core.mjs").read_text(encoding="utf-8")) == ["WORLD_W", "WORLD_H", "wrapPoint"]

    (tests / "ship.test.mjs").write_text(
        "import {\n  TAU,\n  WORLD_W\n} from '../src/core.mjs';\n",
        encoding="utf-8",
    )
    bad = check_js_import_exports(tmp_path)
    assert bad is not None
    assert bad["ok"] is False
    assert "TAU" in str(bad["output"])
    assert "WORLD_W, WORLD_H, wrapPoint" in str(bad["output"])

    (src / "core.mjs").write_text(
        "export const TAU = Math.PI * 2;\n"
        "export const WORLD_W = 1024;\n"
        "export const WORLD_H = 768;\n"
        "export function wrapPoint(p) { return p; }\n",
        encoding="utf-8",
    )
    good = check_js_import_exports(tmp_path)
    assert good is not None
    assert good["ok"] is True


def test_delete_file_api_endpoint(tmp_path: Path):
    from qwen_ide.server import app, runtime

    orig_ws = runtime.settings.workspace_dir
    try:
        (tmp_path / "temp_note.md").write_text("# Temp\nHello\n", encoding="utf-8")
        runtime.reload_workspace(str(tmp_path))
        runtime.store.index_workspace(force=True)
        client = TestClient(app)

        r_del = client.delete("/api/file", params={"path": "temp_note.md"})
        assert r_del.status_code == 200
        assert not (tmp_path / "temp_note.md").exists()
        assert "temp_note.md" not in runtime.store.get_indexed_files()
    finally:
        runtime.reload_workspace(str(orig_ws))


@pytest.mark.asyncio
async def test_adaptive_no_think_fallback_on_length_truncation(tmp_path: Path):
    from qwen_ide.config import Settings
    from qwen_ide.hybrid_store import HybridStore
    from qwen_ide.llm_client import LLMResponse
    from qwen_ide.orchestrator import CodeIntent, ExecutionPlan, OpusOrchestrator, PlanCritique, PlanStep
    from qwen_ide.state_memory import StateMemory

    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    settings = Settings(workspace_dir=tmp_path, auto_apply_diff=True, auto_run_tests=False, max_heal_retries=3)
    store = HybridStore(settings)
    store.index_workspace(force=True)
    state = StateMemory(settings.index_dir)

    class _OverthinkingLLM:
        def __init__(self) -> None:
            self.thinking_flags: list[bool | None] = []
            self.prompts: list[str] = []

        async def complete_structured(self, static_system_prefix, user_prompt, schema, temperature=0.1, max_tokens=2048):
            if schema is CodeIntent:
                return CodeIntent(mode="edit", topic_label="greet", standalone_query="Update greet"), LLMResponse("{}", "", 20, 10, 0, 5, 100.0)
            if schema is ExecutionPlan:
                return ExecutionPlan(
                    summary="Update greet return value",
                    contracts=[],
                    steps=[PlanStep(step=1, file_path="app.py", goal="Return 'hello'", affected_symbols=["greet"])],
                ), LLMResponse("{}", "", 30, 15, 0, 5, 100.0)
            if schema is PlanCritique:
                return PlanCritique(ok=True, issues=[]), LLMResponse("{}", "", 20, 5, 0, 5, 100.0)
            raise AssertionError(schema)

        async def complete(
            self,
            static_system_prefix,
            user_prompt,
            temperature=0.15,
            max_tokens=3072,
            json_schema_model=None,
            enable_thinking=None,
        ):
            self.thinking_flags.append(enable_thinking)
            self.prompts.append(user_prompt)
            if len(self.thinking_flags) == 1:
                # Simulate Qwen 4 burning all max_tokens on thinking -> empty content + finish_reason="length"
                return LLMResponse(
                    content="",
                    thinking="I should change 'hi' to 'hello' inside greet().",
                    prompt_tokens=100,
                    completion_tokens=10240,
                    cached_tokens=80,
                    elapsed_ms=200,
                    tokens_per_sec=90.0,
                    finish_reason="length",
                )
            # Second call MUST have enable_thinking=False and receive prior reasoning notes
            return LLMResponse(
                content="<<<<<<< SEARCH\ndef greet():\n    return 'hi'\n=======\ndef greet():\n    return 'hello'\n>>>>>>> REPLACE",
                thinking="",
                prompt_tokens=120,
                completion_tokens=30,
                cached_tokens=100,
                elapsed_ms=40,
                tokens_per_sec=95.0,
                finish_reason="stop",
            )

    llm = _OverthinkingLLM()
    orch = OpusOrchestrator(settings, store, llm)
    events = [ev async for ev in orch.run_code_pipeline("Return hello", active_file="app.py")]
    done_ev = next(e for e in events if e.get("type") == "done")

    assert llm.thinking_flags == [None, False]
    assert "change 'hi' to 'hello'" in llm.prompts[1]
    assert done_ev["applied_files"] == ["app.py"]
    assert "return 'hello'" in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_web_smoke_test_mjs_mime_mapping():
    from qwen_ide.web_smoke_test import _SilentHTTPHandler

    assert _SilentHTTPHandler.extensions_map[".mjs"].startswith("text/javascript")
    assert _SilentHTTPHandler.extensions_map[".js"].startswith("text/javascript")
    assert _SilentHTTPHandler.extensions_map[".wasm"] == "application/wasm"


@pytest.mark.asyncio
async def test_unified_auto_router_chat_and_system2_refiner(tmp_path: Path):
    from qwen_ide.config import Settings
    from qwen_ide.hybrid_store import HybridStore
    from qwen_ide.llm_client import LLMResponse
    from qwen_ide.orchestrator import OpusOrchestrator, System2Review, TextCorrection, UnifiedRoute

    # Empty workspace -> Auto router must safely pick `chat` (never `doc`), stream fast System 1, and support System 2 refine
    settings = Settings(workspace_dir=tmp_path)
    store = HybridStore(settings)
    store.index_workspace(force=True)

    class _ChatRefineLLM:
        def __init__(self) -> None:
            self.stream_thinking: list[bool | None] = []
            self.refine_calls = 0

        async def complete_structured(self, static_system_prefix, user_prompt, schema, temperature=0.0, max_tokens=256, enable_thinking=None):
            if schema is UnifiedRoute:
                # Even if router mistakenly suggests `doc` on empty workspace, guardrail forces `chat`
                return UnifiedRoute(target="doc", reason="test"), LLMResponse("{}", "", 20, 10, 0, 5, 100.0)
            if schema is System2Review:
                self.refine_calls += 1
                if self.refine_calls == 1:
                    return System2Review(
                        status="ok",
                        refinement="",
                        suggestions=["Build a minimal WebSocket echo server"],
                        memory_summary="WebSockets enable full-duplex persistent connections over a single TCP socket.",
                    ), LLMResponse("{}", "Checked carefully, all good.", 60, 20, 40, 50, 90.0)
                return System2Review(
                    status="refined",
                    refinement="- Extra edge case: watch out for timeouts.",
                    corrections=[TextCorrection(wrong="Fast System-1 answer.", fixed="Verified System-2 answer.")],
                    suggestions=["Add heartbeat ping/pong handling", "Compare WebSocket vs SSE"],
                ), LLMResponse("{}", "Found edge case.", 60, 30, 40, 60, 90.0)
            raise AssertionError(schema)

        async def complete_stream(self, static_system_prefix, user_prompt, temperature=0.45, max_tokens=2048, enable_thinking=None):
            self.stream_thinking.append(enable_thinking)
            yield {"type": "delta", "text": "Fast System-1 answer."}
            yield {"type": "final", "response": LLMResponse("Fast System-1 answer.", "", 40, 10, 0, 12, 90.0)}

    llm = _ChatRefineLLM()
    orch = OpusOrchestrator(settings, store, llm)
    events = [ev async for ev in orch.run_unified_pipeline("Explain WebSockets briefly")]

    route_ev = next(e for e in events if e.get("type") == "route")
    done_ev = next(e for e in events if e.get("type") == "done")
    assert route_ev["target"] == "chat"
    assert llm.stream_thinking == [False]
    assert done_ev["mode"] == "chat"
    assert done_ev["can_refine"] is True
    assert "Fast System-1 answer." in done_ev["answer"]

    r_ok = await orch.refine_answer("Explain WebSockets", done_ev["answer"], mode="chat", lang="en")
    assert r_ok["status"] == "ok"
    assert r_ok["refinement"] == ""
    assert r_ok["suggestions"] == ["Build a minimal WebSocket echo server"]
    assert "full-duplex" in r_ok["memory_summary"]

    r_ref = await orch.refine_answer("Explain WebSockets", done_ev["answer"], mode="chat", lang="en")
    assert r_ref["status"] == "refined"
    assert "timeouts" in r_ref["refinement"]
    assert r_ref["corrections"] == [{"wrong": "Fast System-1 answer.", "fixed": "Verified System-2 answer."}]
    assert len(r_ref["suggestions"]) == 2


def test_web_ingest_js_shell_detection_and_browser_fallback(monkeypatch):
    from qwen_ide import web_ingest

    assert web_ingest._looks_like_js_shell('<div id="root"></div>', "Loading...") is True
    assert web_ingest._looks_like_js_shell("<html><body>Please enable JavaScript to continue.</body></html>", "Please enable JavaScript to continue.") is True
    assert web_ingest._looks_like_js_shell("<html><body>" + ("Normal article content. " * 40) + "</body></html>", "Normal article content. " * 40) is False

    # Verify fetch_url_to_markdown falls back to Playwright when HTTP returns a JS shell
    monkeypatch.setattr(web_ingest, "validate_public_url", lambda u: u)

    class _FakeResp:
        url = "https://example.com/spa"
        headers = {"content-type": "text/html; charset=utf-8"}
        encoding = "utf-8"
        def raise_for_status(self): return None
        def iter_bytes(self): yield b'<html><head><title>SPA</title></head><body><div id="root"></div><noscript>Enable JavaScript</noscript></body></html>'
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class _FakeClient:
        def __init__(self, **kw): pass
        def stream(self, method, url): return _FakeResp()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(web_ingest.httpx, "Client", _FakeClient)
    monkeypatch.setattr(
        web_ingest,
        "_fetch_html_with_playwright",
        lambda url, timeout_ms=20000: (
            url,
            "<html><head><title>Rendered SPA</title></head><body><article><h1>Rendered SPA</h1><p>"
            + ("Client-side rendered documentation paragraph. " * 15)
            + "</p></article></body></html>",
            "Rendered SPA\n" + ("Client-side rendered documentation paragraph. " * 15),
        ),
    )

    res = web_ingest.fetch_url_to_markdown("https://example.com/spa")
    assert res.rendered_by_browser is True
    assert "Client-side rendered documentation" in res.markdown
    assert "(Headless Browser)" in res.markdown

    # Bare domain extraction without http(s):// — must NOT match code filenames or emails
    bare = web_ingest.extract_urls("Az index.hu oldalon és a telex.hu/belfold oldalon mi a hír? (src/core.mjs, index.html, a@b.com)")
    assert bare == ["https://index.hu", "https://telex.hu/belfold"]


def test_web_ingest_link_map_and_followup_resolver(tmp_path: Path):
    from qwen_ide.web_ingest import WEB_CACHE_DIR, extract_page_links, resolve_cached_link

    sample_html = """
    <html><body>
      <nav><a href="/belfold">Belföld</a><a href="/sport">Sport</a></nav>
      <article>
        <a href="/belfold/2026/12/10/nka-rektorvalasztas/">Az NKA rektorválasztása miatt szakadt el a cérna.</a>
        <a href="https://index.hu/kulfold/2026/12/10/kamikazedron/">Az évi 100 ezer kamikazedrón csak a jéghegy csúcsa.</a>
      </article>
    </body></html>
    """
    links = extract_page_links(sample_html, "https://index.hu/")
    assert len(links) == 2
    assert links[0][1] == "https://index.hu/belfold/2026/12/10/nka-rektorvalasztas/"

    cache_dir = tmp_path / WEB_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "2026-12-10__index_hu__index_12345678.md").write_text(
        "# [2026-12-10] Index\n\n---\n\n## Extracted Links\n"
        + "\n".join(f"- [{t}]({u})" for t, u in links)
        + "\n",
        encoding="utf-8",
    )

    hit = resolve_cached_link("Miről szól ez a cikk: Az NKA rektorválasztása miatt szakadt el a cérna.", tmp_path)
    assert hit is not None
    assert hit[1] == "https://index.hu/belfold/2026/12/10/nka-rektorvalasztas/"

    # Reversed Hungarian word order + 3-letter acronym ("NKA") must also match!
    hit_rev = resolve_cached_link("Miért szakadt el a cérna Az NKA rektorválasztása miatt ?", tmp_path)
    assert hit_rev is not None
    assert hit_rev[1] == "https://index.hu/belfold/2026/12/10/nka-rektorvalasztas/"

    # Hungarian inflections + typos ("halllgattaék", "telefons") must also match!
    (cache_dir / "2026-12-10__index_hu__index_12345678.md").write_text(
        "# [2026-12-10] Index\n\n---\n\n## Extracted Links\n"
        "- [A kormányfőt október 7-én hallgatták ki a Dunába hajított telefon ügyében](https://index.hu/belfold/2026/12/10/telefon-ugy/)\n",
        encoding="utf-8",
    )
    hit_typo = resolve_cached_link("A kormányfőt miért halllgattaék ki? Mi volt ez a telefons ügy?", tmp_path)
    assert hit_typo is not None
    assert hit_typo[1] == "https://index.hu/belfold/2026/12/10/telefon-ugy/"

    # Unrelated question must NOT falsely trigger a cached link fetch
    miss = resolve_cached_link("Hogyan működik a Python asyncio event loop?", tmp_path)
    assert miss is None


def test_env_profile_hidden_cache_and_live_time(tmp_path: Path):
    from qwen_ide.env_context import (
        ENV_PROFILE_FILENAME,
        format_live_time_line,
        format_static_env_block,
        load_or_refresh_env_profile,
    )

    idx_dir = tmp_path / ".qwen_ide_index"
    prof = load_or_refresh_env_profile(idx_dir, tmp_path)
    assert (idx_dir / ENV_PROFILE_FILENAME).exists()
    assert prof["hostname"]
    assert prof["workspace_dir"] == str(tmp_path.resolve())

    block = format_static_env_block(prof)
    assert "## Local Environment" in block
    assert prof["hostname"] in block
    assert str(tmp_path.resolve()) in block

    time_line = format_live_time_line()
    assert "Current local date & time:" in time_line


def test_google_news_rss_url_builder_and_parser():
    from qwen_ide.env_context import detect_default_country
    from qwen_ide.web_ingest import (
        build_google_news_rss_url,
        normalize_news_country,
        parse_google_news_rss,
    )

    assert detect_default_country({"region": "Hungary (CET)"}) == "HU"
    assert detect_default_country({"region": "DE (CET)"}) == "DE"
    assert detect_default_country({}) == "US"

    assert normalize_news_country("UK") == ("GB", "en")
    assert normalize_news_country("de") == ("DE", "de")
    assert normalize_news_country("invalid", default_country="HU") == ("HU", "hu")

    top_hu = build_google_news_rss_url("", country="HU")
    assert top_hu == "https://news.google.com/rss?hl=hu&gl=HU&ceid=HU:hu"

    search_de = build_google_news_rss_url("Wirtschaft Inflation", country="DE")
    assert search_de == "https://news.google.com/rss/search?q=Wirtschaft+Inflation&hl=de&gl=DE&ceid=DE:de"

    archive_hu = build_google_news_rss_url("MNB kamatdöntés after:2025-01-01 before:2025-06-30", country="HU")
    assert "after%3A2025-01-01" in archive_hu and "before%3A2025-06-30" in archive_hu and "gl=HU" in archive_hu

    sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Új gazdasági bejelentés érkezett - Telex</title>
        <link>https://news.google.com/rss/articles/CBMiTest1</link>
        <pubDate>Thu, 10 Dec 2026 06:00:00 GMT</pubDate>
        <source url="https://telex.hu">Telex</source>
        <description>&lt;a href="https://news.google.com/rss/articles/CBMiTest1"&gt;Új gazdasági bejelentés érkezett&lt;/a&gt; &lt;font&gt;Telex&lt;/font&gt;</description>
      </item>
      <item>
        <title>Új gazdasági bejelentés érkezett - Telex</title>
        <link>https://news.google.com/rss/articles/CBMiDup</link>
        <pubDate>Thu, 10 Dec 2026 06:01:00 GMT</pubDate>
        <source url="https://telex.hu">Telex</source>
      </item>
      <item>
        <title>Második fontos hír a világról - Index</title>
        <link>https://news.google.com/rss/articles/CBMiTest2</link>
        <pubDate>Thu, 10 Dec 2026 05:30:00 GMT</pubDate>
      </item>
    </channel></rss>
    """
    items = parse_google_news_rss(sample_rss, max_items=10)
    assert len(items) == 2
    assert items[0].title == "Új gazdasági bejelentés érkezett"
    assert items[0].source == "Telex"
    assert items[1].title == "Második fontos hír a világról"
    assert items[1].source == "Index"


@pytest.mark.asyncio
async def test_unified_router_controlled_google_news_gating(tmp_path: Path, monkeypatch):
    from qwen_ide.config import Settings
    from qwen_ide.hybrid_store import HybridStore
    from qwen_ide.llm_client import LLMResponse
    from qwen_ide import orchestrator as orch_mod
    from qwen_ide.orchestrator import OpusOrchestrator, UnifiedRoute
    from qwen_ide.web_ingest import WebIngestResult

    settings = Settings(workspace_dir=tmp_path)
    store = HybridStore(settings)
    store.index_workspace(force=True)

    news_calls: list[tuple[str, str]] = []

    def _fake_ingest_news(query, workspace_dir, store_obj, country="HU", language=None, max_items=18):
        news_calls.append((query, country))
        return WebIngestResult(
            url=f"https://news.google.com/rss/search?q={query}&gl={country}",
            rel_path="_web_cache/2026-12-10__google_news_de_test.md",
            title=f"Google News ({country}): {query or 'Top Headlines'}",
            chars=120,
            cached=False,
            markdown=(
                f"# [2026-12-10] Google News ({country}): {query}\n\n"
                "1. **Live Berlin Headline** — *Spiegel*\n\n"
                "## Extracted Links\n"
                "- [Live Berlin Headline (Spiegel)](https://news.google.com/rss/articles/CBMi1)\n"
            ),
        )

    monkeypatch.setattr(orch_mod, "ingest_google_news_into_workspace", _fake_ingest_news)

    class _ControlledNewsLLM:
        def __init__(self, route_obj: UnifiedRoute) -> None:
            self.route_obj = route_obj
            self.seen_user_prompts: list[str] = []

        async def complete_structured(self, static_system_prefix, user_prompt, schema, temperature=0.0, max_tokens=256, enable_thinking=None):
            if schema is UnifiedRoute:
                return self.route_obj, LLMResponse("{}", "", 20, 10, 0, 5, 100.0)
            raise AssertionError(schema)

        async def complete_stream(self, static_system_prefix, user_prompt, temperature=0.45, max_tokens=2048, enable_thinking=None):
            self.seen_user_prompts.append(user_prompt)
            yield {"type": "delta", "text": "OK answer."}
            yield {"type": "final", "response": LLMResponse("OK answer.", "", 40, 10, 0, 12, 90.0)}

    # 1. Timeless question (news_search=False) -> MUST NOT trigger Google News!
    llm_no_news = _ControlledNewsLLM(UnifiedRoute(target="chat", reason="timeless", news_search=False))
    orch1 = OpusOrchestrator(settings, store, llm_no_news)
    _ = [ev async for ev in orch1.run_unified_pipeline("Mi a különbség a TCP és UDP között?")]
    assert news_calls == []

    # 2. Live news question (target='chat', news_search=True, country='DE') -> triggers Google News and grounds System 1 + 2!
    llm_news = _ControlledNewsLLM(
        UnifiedRoute(target="chat", reason="live news", news_search=True, news_query="Berlin Wirtschaft", news_country="DE")
    )
    orch2 = OpusOrchestrator(settings, store, llm_news)
    events = [ev async for ev in orch2.run_unified_pipeline("Mi a friss gazdasági hír Németországban?")]
    assert news_calls == [("Berlin Wirtschaft", "DE")]
    assert any(e.get("type") == "web_ingested" for e in events)
    assert "Live Berlin Headline" in llm_news.seen_user_prompts[0]
    assert "Live Berlin Headline" in orch2._last_web_context["Mi a friss gazdasági hír Németországban?"]


def test_safe_powershell_validator_and_live_execution(tmp_path: Path):
    import os
    from qwen_ide.shell_runner import run_safe_powershell, validate_safe_powershell

    # Allowed read-only queries & local Start-Process launches (any local file/app)
    for safe_cmd in (
        "Get-PSDrive -PSProvider FileSystem",
        "Get-Date -Format 'yyyy-MM-dd'",
        "Get-Process | Sort-Object CPU -Descending | Select-Object -First 10 Name, CPU",
        "Get-ChildItem -Path C:\\munka\\QWEN_IDE | Where-Object { $_.Length -gt 1KB }",
        "ipconfig",
        "netstat -ano",
        "nvidia-smi",
        "Start-Process 'C:\\munka\\QWEN_IDE\\code3\\countdown.html'",
        "start C:\\munka\\QWEN_IDE\\code3\\countdown.html",
        "Start-Process notepad.exe",
    ):
        ok, reason = validate_safe_powershell(safe_cmd)
        assert ok is True, f"Expected safe: {safe_cmd} (blocked: {reason})"

    # Blocked destructive / mutating / infinite commands
    for unsafe_cmd in (
        "Remove-Item C:\\temp\\test.txt",
        "Get-ChildItem | Remove-Item",
        "dir; del foo.txt",
        "Get-Process > procs.txt",
        "Stop-Process -Name python",
        "Invoke-Expression 'whoami'",
        "ping -t 8.8.8.8",
        "format C:",
        "powershell -EncodedCommand ZQBjAGgAbwA=",
    ):
        ok, _reason = validate_safe_powershell(unsafe_cmd)
        assert ok is False, f"Expected blocked: {unsafe_cmd}"

    # Live read-only PowerShell smoke check on Windows
    if os.name == "nt":
        res = run_safe_powershell("Get-Date -Format 'yyyy-MM-dd'", cwd=tmp_path)
        assert res.ok is True
        assert res.returncode == 0
        assert len(res.stdout) >= 10


@pytest.mark.asyncio
async def test_unified_router_shell_branch(tmp_path: Path, monkeypatch):
    from qwen_ide.config import Settings
    from qwen_ide.hybrid_store import HybridStore
    from qwen_ide.llm_client import LLMResponse
    from qwen_ide import orchestrator as orch_mod
    from qwen_ide.orchestrator import OpusOrchestrator, ShellCommandPlan, UnifiedRoute
    from qwen_ide.shell_runner import ShellExecutionResult

    settings = Settings(workspace_dir=tmp_path)
    store = HybridStore(settings)
    store.index_workspace(force=True)

    executed: list[str] = []

    def _fake_run_ps(cmd: str, cwd: Path, timeout: float = 20.0):
        executed.append(cmd)
        return ShellExecutionResult(
            command=cmd,
            ok=True,
            returncode=0,
            stdout="Name Free(GB)\nC    142.5",
            elapsed_ms=42,
        )

    monkeypatch.setattr(orch_mod, "run_safe_powershell", _fake_run_ps)

    class _ShellLLM:
        async def complete_structured(self, static_system_prefix, user_prompt, schema, temperature=0.0, max_tokens=320, enable_thinking=None):
            if schema is UnifiedRoute:
                return UnifiedRoute(target="shell", reason="disk space query"), LLMResponse("{}", "", 20, 10, 0, 5, 100.0)
            if schema is ShellCommandPlan:
                return ShellCommandPlan(
                    command="Get-PSDrive -PSProvider FileSystem",
                    explanation="Lists filesystem drives and free space.",
                    is_blocked_mutation=False,
                ), LLMResponse("{}", "", 25, 12, 0, 5, 100.0)
            raise AssertionError(schema)

        async def complete_stream(self, static_system_prefix, user_prompt, temperature=0.15, max_tokens=1536, enable_thinking=None):
            assert "142.5" in user_prompt
            yield {"type": "delta", "text": "A C: meghajtón 142,5 GB szabad hely van."}
            yield {"type": "final", "response": LLMResponse("A C: meghajtón 142,5 GB szabad hely van.", "", 40, 12, 0, 15, 90.0)}

    orch = OpusOrchestrator(settings, store, _ShellLLM())
    events = [ev async for ev in orch.run_unified_pipeline("Mennyi szabad hely van a C meghajtón?", lang="hu")]

    route_ev = next(e for e in events if e.get("type") == "route")
    done_ev = next(e for e in events if e.get("type") == "done")
    assert route_ev["target"] == "shell"
    assert executed == ["Get-PSDrive -PSProvider FileSystem"]
    assert done_ev["mode"] == "shell"
    assert done_ev["can_refine"] is False
    assert "142,5 GB" in done_ev["answer"]


def test_api_shell_run_endpoint():
    import os
    from fastapi.testclient import TestClient
    from qwen_ide.server import app

    client = TestClient(app)
    # Blocked destructive command must be rejected cleanly with blocked_reason
    r_blk = client.post("/api/shell/run", json={"command": "Remove-Item C:\\nonexistent.txt"})
    assert r_blk.status_code == 200
    d_blk = r_blk.json()
    assert d_blk["ok"] is False
    assert d_blk["blocked_reason"]

    # Safe read-only PowerShell command succeeds on Windows
    if os.name == "nt":
        r_ok = client.post("/api/shell/run", json={"command": "Get-Date -Format 'yyyy-MM-dd'"})
        assert r_ok.status_code == 200
        d_ok = r_ok.json()
        assert d_ok["ok"] is True
        assert d_ok["returncode"] == 0
        assert len(d_ok["stdout"]) >= 10


def test_web_search_rss_url_builder_and_parser():
    from qwen_ide.web_ingest import build_web_search_rss_url, parse_web_search_rss

    url = build_web_search_rss_url("napkelte Budapest", country="HU")
    assert url == "https://www.bing.com/search?q=napkelte+Budapest&format=rss&cc=HU&setlang=hu"

    sample_xml = """<?xml version="1.0" encoding="utf-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Napkelte és napnyugta - Budapest</title>
        <link>https://sussfelnap.hu/napkelte-es-napnyugta/Budapest/</link>
        <description>December 10-én a napkelte Budapesten 07:25-kor van.</description>
      </item>
      <item>
        <title>Napkelte és napnyugta - Budapest (dup)</title>
        <link>https://sussfelnap.hu/napkelte-es-napnyugta/Budapest/</link>
        <description>Duplicate URL should be skipped.</description>
      </item>
      <item>
        <title>Budapest napkelte december</title>
        <link>https://www.napkelte.com/</link>
        <description>Pontos napkelte és napnyugta táblázat.</description>
      </item>
    </channel></rss>
    """
    items = parse_web_search_rss(sample_xml, max_items=5)
    assert len(items) == 2
    assert items[0].link == "https://sussfelnap.hu/napkelte-es-napnyugta/Budapest/"
    assert "07:25" in items[0].snippet
    assert items[1].link == "https://www.napkelte.com/"


@pytest.mark.asyncio
async def test_unified_router_controlled_web_search_with_top_page(tmp_path: Path, monkeypatch):
    from qwen_ide.config import Settings
    from qwen_ide.hybrid_store import HybridStore
    from qwen_ide.llm_client import LLMResponse
    from qwen_ide import orchestrator as orch_mod
    from qwen_ide.orchestrator import OpusOrchestrator, UnifiedRoute
    from qwen_ide.web_ingest import WebIngestResult

    settings = Settings(workspace_dir=tmp_path)
    store = HybridStore(settings)
    store.index_workspace(force=True)

    calls: list[tuple[str, str]] = []

    def _fake_web_search(query, workspace_dir, store_obj, country="HU", max_items=8, fetch_top_page=True):
        calls.append((query, country))
        s_res = WebIngestResult(
            url="https://www.bing.com/search?q=napkelte+Budapest&format=rss",
            rel_path="_web_cache/2026-12-10__web_search_hu_napkelte.md",
            title="Web Search (HU): napkelte Budapest",
            chars=120,
            cached=False,
            markdown="# [2026-12-10] Web Search (HU): napkelte Budapest\n\n1. **Süssfelnap** (`sussfelnap.hu`)",
        )
        top_res = WebIngestResult(
            url="https://sussfelnap.hu/napkelte-es-napnyugta/Budapest/",
            rel_path="_web_cache/2026-12-10__sussfelnap_hu_budapest.md",
            title="Napkelte Budapest",
            chars=240,
            cached=False,
            markdown="# [2026-12-10] Napkelte Budapest\n\nMa (december 10.) Budapesten a napkelte pontosan **07:25**-kor van.",
        )
        return s_res, top_res

    monkeypatch.setattr(orch_mod, "ingest_web_search_into_workspace", _fake_web_search)

    class _WebSearchLLM:
        def __init__(self) -> None:
            self.seen_prompts: list[str] = []

        async def complete_structured(self, static_system_prefix, user_prompt, schema, temperature=0.0, max_tokens=320, enable_thinking=None):
            if schema is UnifiedRoute:
                return UnifiedRoute(
                    target="chat",
                    reason="sunrise time needs live webpage",
                    news_search=False,
                    web_search=True,
                    web_query="napkelte Budapest",
                ), LLMResponse("{}", "", 20, 10, 0, 5, 100.0)
            raise AssertionError(schema)

        async def complete_stream(self, static_system_prefix, user_prompt, temperature=0.45, max_tokens=2048, enable_thinking=None):
            self.seen_prompts.append(user_prompt)
            yield {"type": "delta", "text": "Budapesten ma 07:25-kor kel a nap."}
            yield {"type": "final", "response": LLMResponse("Budapesten ma 07:25-kor kel a nap.", "", 40, 10, 0, 12, 90.0)}

    llm = _WebSearchLLM()
    orch = OpusOrchestrator(settings, store, llm)
    events = [ev async for ev in orch.run_unified_pipeline("Mikor kel ma a nap?", lang="hu")]

    assert len(calls) == 1 and calls[0][0] == "napkelte Budapest"
    ingested_evs = [e for e in events if e.get("type") == "web_ingested"]
    assert len(ingested_evs) == 2
    assert "07:25" in llm.seen_prompts[0]
    assert "07:25" in orch._last_web_context["Mikor kel ma a nap?"]
