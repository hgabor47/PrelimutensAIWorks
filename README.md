# PrelimutensAIWorks — Local Agentic IDE & Multimodal Document Engine

100% lokális, ingyenes, nyílt forráskódú vezérlőmotor és Monaco Diff IDE, kifejezetten **Qwen 4 35B-A3B (`UD-IQ4_XS` MoE, ~90 tok/s) és Qwen 3.8 27B (`UD-IQ4_XS`)** modellekre hangolva (20k kontextus, RTX 3090 24 GB VRAM).

## Fő architektúra-elemek (0 MB VRAM-veszteség a 3090-en!)
1. **Prefix-Cache megőrző állapotgép + Adaptív Túlgondolkodás-védelem (`orchestrator.py` + `llm_client.py`):** A statikus projekt-térkép és állapotmemória (`ARCHITECTURE_STATE.md`) mindig a `system` prompt elején marad változatlanul (`llama.cpp` KV-cache találat). Ha egy reasoning modell (pl. Qwen 4) elégeti a `max_tokens` keretet belső gondolkodásra (`finish_reason == "length"`), az IDE automatikusan **közvetlen No-Think módra** (`reasoning_effort: "none"` + `chat_template_kwargs: {"enable_thinking": false}`) vált, átadva az előző gondolatmenet végét — így végtelen önjavító hurkok nélkül, azonnal kiírja a kódot.
2. **Tree-sitter AST + PageRank Repo Map (`ast_parser.py`, `repo_map.py`):** 100+ nyelv függvény/osztály szintű darabolása, ~2 000 tokenes globális architektúra-csontváz és hívói hatásvizsgálat (Impact Analysis).
3. **Hibrid Kereső + CPU/ONNX Reranker (`hybrid_store.py`):** `USearch` (C++ SIMD HNSW) + `SQLite FTS5` (BM25) + RRF fúzió + `FastEmbed` CPU/ONNX embedding (`paraphrase-multilingual-MiniLM-L12-v2` / `intfloat/multilingual-e5-large`) és cross-encoder reranker.
4. **3-szintű Fuzzy `SEARCH/REPLACE` Patcher + Polyglot Build/Test Gate & Playwright Vision QA (`patcher.py`, `validator.py`, `web_smoke_test.py`):** Behúzás-toleráns és `rapidfuzz` patch-illesztés, Tree-sitter AST + `Ruff` + cross-file DOM-ID és ES-modul export-szerződés ellenőrzés, automatikus projekt-tesztfuttatás (`.NET`, `Node`, `TS`, `Rust`, `Go`, `Python`) és headless böngészős + VLM képernyő-ellenőrzés.
5. **Egységes Dokumentum Motor (`doc_parser.py`, `table_engine.py`, `web_ingest.py`):** `PyMuPDF4LLM` PDF/Markdown hierarchikus fejezetfa, `DuckDB` SQL táblázatmotor, nyilvános Web-URL auto-ingest (`_web_cache/`) és iteratív Map-Reduce feldolgozás.

## Gyors telepítés és indítás (Windows & Linux)

### 1. Telepítés (LM Studio-val VAGY teljesen önállóan, LM Studio nélkül!)
* **Windows (PowerShell):** `.\install.ps1`
* **Linux (Bash):** `chmod +x install.sh start.sh && ./install.sh`

A telepítő-varázsló automatikusan felismeri a hardvert (NVIDIA CUDA / Vulkan / CPU, VRAM, szabad tárhely), és megkérdezi:
1. **Önálló (`managed`) `llama.cpp` mód:** Letölti a hardveredhez pontosan illő `llama-server`-t (+ CUDA runtime DLL-eket) a `bin/llama/` mappába, és választást kínál két fix, tesztelt modell-preset között (folytatható `hf_xet` letöltéssel):
   - **`[1]` Qwen 4 35B-A3B (`UD-IQ4_XS` 2-részes split GGUF + `mmproj-BF16`)** — ~90 tok/s MoE, Engram automatikus RAM/SSD offloaddal (`models/qwen4-35b/`)
   - **`[2]` Qwen 3.8 27B (`UD-IQ4_XS` + `mmproj-BF16`)** — kompakt 27B dense (~17 GB, `models/qwen3.8-27b/`)
   - **`[3]` Saját meglévő helyi GGUF** megadása.
2. **Meglévő LM Studio / Külső szerver mód:** Beköti a futó szerveredet (`http://localhost:1234/v1`), letöltés nélkül.
3. **Tárolási profil:** `1. Minden helyben (SQLite + USearch)` | `2. SQLite + Qdrant` | `3. PostgreSQL + Qdrant`.

### 2. Indítás
* **Windows:** `.\start.ps1`
* **Linux:** `./start.sh`

*(Ha `managed` mód aktív, automatikusan elindítja a `llama-server`-t is a `8080`-as porton, megvárja a VRAM betöltést, majd elindítja a PrelimutensAIWorks felületet a **http://127.0.0.1:8765** címen — `Ctrl+C`-re mindkettőt tisztán leállítja.)*

## Tesztek futtatása
```powershell
uv run pytest
```
