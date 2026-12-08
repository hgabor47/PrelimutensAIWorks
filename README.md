<p align="center">
  <img src="assets/logo.png" alt="PrelimutensAIWorks Logo" width="180" />
</p>

# ⚡ PrelimutensAIWorks

> **🇬🇧 English** | **[🇭🇺 Magyar (Hungarian)](README.hu.md)**

### Private Local AI Coding IDE & Multimodal Document Engine — *Download, Run, Done.*

> [!TIP]
> **🚀 Literally "Download & Run" — Zero Cloud, Zero API Bills, Zero Docker!**
> On **Windows**, simply run the **Inno Setup installer (`PrelimutensAIWorks-Setup.exe`)** or double-click **`install.bat`** for a modern Next → Next → Finish **Graphical Setup Wizard** (or run `.\install.ps1` / `./install.sh` on Linux). It automatically detects your GPU, downloads the matching `llama.cpp` engine + the exact tuned **Qwen 4 35B** or **Qwen 3.8 27B** GGUF model, and sets up Start Menu shortcuts.
> **No LM Studio, no Docker, no external database required** — everything works out of the box (while optionally supporting LM Studio, Qdrant, and PostgreSQL if you want them).

> [!IMPORTANT]
> **🎮 Hardware Requirement: Optimized for >= 24 GB VRAM GPUs**
> PrelimutensAIWorks is specifically engineered for local workstations with **at least 24 GB VRAM** (e.g., **NVIDIA RTX 3090 / RTX 4090 / RTX A5000**) and **32 GB+ system RAM** (for Qwen 4's Engram CPU/RAM offload). All auxiliary engines run on CPU/ONNX (**0 MB extra VRAM**) so 100% of your 24 GB+ GPU stays dedicated to the LLM.

### 💡 Why & What Is It For?

Most local LLMs fail on real projects because they lose track of files, hallucinate line numbers, break syntax, or loop forever inside `<think>` blocks. **PrelimutensAIWorks** turns a single local **24 GB GPU (e.g. RTX 3090)** running **Qwen 4 35B-A3B (~90 tok/s)** or **Qwen 3.8 27B** into two complete, private workstations:

1. **💻 Autonomous Agentic Coding IDE** — Brainstorm ideas, plan multi-step roadmaps, write and patch real multi-file projects with Monaco Side-by-Side Diff, run automated tests (`.NET`, `Node`, `Python`, `Rust`, `Go`, `TS`, `PHP`), verify web apps in a headless browser + Qwen Vision, and get a clean handover guide.
2. **📚 Hallucination-Free Document & Data Engine** — Drop in PDFs, Word docs, Excel/CSV spreadsheets, images, or public web URLs. Search with exact `file::section (Lstart–Lend)` citations, run real **DuckDB SQL** queries on spreadsheets, OCR scans on CPU, and summarize entire archives without ever leaving your machine.

Every auxiliary engine — **embeddings, cross-encoder reranker, RapidOCR, Tree-sitter AST, DuckDB SQL, and headless Playwright** — runs on **CPU / ONNX (0 MB extra VRAM)** so 100% of your GPU stays dedicated to the LLM.

---

## 🖼️ Screenshots

### 💻 Code IDE Mode (Running Qwen 4 35B at ~82 tok/s locally)
*Full-width workspace with automatic background indexing, continuous history, autonomous build/test gate, and Developer Handover.*

![PrelimutensAIWorks Code IDE Mode](assets/code_ide_screenshot.jpg)

### 📚 Document Engine Mode (Strict Source Grounding — Zero Hallucination)
*Hybrid search + structured Source Map table with exact file/section/line citations and explicit reporting when information is absent.*

![PrelimutensAIWorks Document Engine Mode](assets/document_engine_screenshot.jpg)

---

## 🎯 Target Models & Exact GGUF Quantizations

PrelimutensAIWorks is engineered around the strengths and constraints of two specific local Qwen models (both available as 1-click presets in the installer):

| Preset | Model | Hugging Face Repo | Exact GGUF Files | VRAM / Notes |
|---|---|---|---|---|
| **`qwen4_35b`** *(Recommended)* | **Qwen 4 35B-A3B** (MoE, ~90 tok/s on RTX 3090) | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`<br>`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`<br>`mmproj-BF16.gguf` | ~33 GB download. Requires **`-ot per_layer_token_embd=CPU`** to offload the ~11.5 GB Engram table to system RAM while keeping active MoE layers + `Q8_0` KV cache in 24 GB VRAM. |
| **`qwen38_27b`** | **Qwen 3.8 27B** (Dense) | `unsloth/Qwen3.8-27B-GGUF` | `Qwen3.8-27B-UD-IQ4_XS.gguf`<br>`mmproj-BF16.gguf` | ~17 GB download. Fits comfortably in 24 GB VRAM with `Q8_0` KV cache and Vision (`mmproj`). |

> **Tip:** You can run these models either via the **built-in managed `llama.cpp` (`llama-server`)** (downloaded automatically by the installer, with `-ot per_layer_token_embd=CPU` added automatically for Qwen 4) **or** via **LM Studio** / any OpenAI-compatible local server.

---

## ✨ Key Features

### 💻 Agentic Code IDE Mode
* **3-Branch Intent Router (`discuss` | `plan` | `edit`):**
  * **`discuss`** — Pure brainstorming grounded in your codebase, `_web_cache/`, and `_memo_cache/` (zero file edits; key decisions are auto-saved to `_memo_cache/<topic>.md`).
  * **`plan`** — Breaks larger projects into 2–6 small, testable milestones saved in `_plans/<slug>_plan.md`, with optional **Auto-Run Milestones** and **Smart Plan Resume** (just type *"continue"* / *"folytasd"*).
  * **`edit`** — Contract-First Planner (JSON Schema) → Skeptical Architect Critic → File-by-File Executor → Deterministic Gatekeeper → Automated Build/Test Gate → Developer Handover.
* **Adaptive Anti-Overthinking (No-Think Fallback):** Reasoning models like Qwen 4 can occasionally exhaust `max_tokens` inside `<think>` blocks. When `finish_reason == "length"` occurs, PrelimutensAIWorks automatically switches to direct **No-Think mode** (`reasoning_effort: "none"` + `chat_template_kwargs: {"enable_thinking": false}` — compatible with both LM Studio and `llama-server`), passes the tail of the prior reasoning conclusion, and emits clean code immediately without infinite self-heal loops.
* **Prefix-Cache Preserving State Machine:** The static PageRank Repo Map and `ARCHITECTURE_STATE.md` stay byte-identical at the start of the `system` prompt across phases for maximum KV-cache reuse.
* **3-Tier Fuzzy `SEARCH/REPLACE` Patcher + Deterministic Gatekeeper:** Indentation-tolerant and `rapidfuzz` matching, followed by instant Tree-sitter AST, `Ruff`, cross-file HTML/JS DOM-ID, and ES module import/export contract verification.
* **Polyglot Build/Test Gate + Playwright & Vision QA (Phase 4.5):** Auto-detects and runs `.NET`, `Node.js` (`node --test`), `TypeScript`, `PHP`, `Rust`, `Go`, and `Python` (`pytest`) tests, plus a headless Chromium (SwiftShader, 0 MB VRAM) + Qwen Vision screenshot smoke-test with automatic Runtime Self-Heal.
* **Developer Handover (Phase 6):** Streams a concise 4-section startup, summary, caveats, and next-steps guide at the end of every build.

### 📚 Multimodal Document Engine Mode
* **Zero-Conversion Instant Viewer:** Indexes `PDF`, `DOCX`, `XLSX`, `CSV`, `Markdown`, and images (`PyMuPDF4LLM` + CPU `RapidOCR` + optional Qwen Vision `mmproj`) and opens them in ~2 ms directly from the database.
* **Hybrid Search + CPU Reranker:** `USearch` (C++ SIMD HNSW) + `SQLite FTS5` (BM25) + RRF fusion + `FastEmbed` CPU/ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2` or `intfloat/multilingual-e5-large`) and cross-encoder reranking.
* **DuckDB SQL Analytics:** Queries `.xlsx` / `.csv` sheets directly with read-only SQL (`SUM`, `GROUP BY`, aggregations) and automatic SQL self-healing.
* **Public Web-URL Auto-Ingest:** Paste any public URL into the prompt (or use the URL button) to safely fetch, convert to Markdown (`_web_cache/`), and index it on the fly.
* **Map-Reduce Summarization & Strict Semantic QA Cache (`>= 0.96`):** Handles single large documents or entire archives without overflowing the 20k context window.

### 🗄️ 3 Switchable Storage Profiles & OpenAI `/v1` API
* **Storage Profiles** (switchable in `.env` or the web **⚙ Settings** modal):
  1. **All Local (`SQLite + USearch`)** — Default, zero external servers, portable `.qwen_ide_index/`.
  2. **`SQLite + Qdrant`** — Local metadata/FTS5 + Qdrant INT8 vectors (for 50k–1M+ chunks).
  3. **`PostgreSQL + Qdrant`** — Centralized server profile with native dual GIN Full-Text Search (`hungarian` + `simple`).
* **OpenAI-Compatible `/v1` API:** Expose PrelimutensAIWorks to external clients via `GET /v1/models` and `POST /v1/chat/completions` (`prelimutens-doc`, `prelimutens-architect`, `prelimutens-code`, `prelimutens-auto`).
* **Bilingual Cockpit UI (`EN | HU`):** Monaco Side-by-Side Diff, collapsed-by-default file viewer, `⏹ Stop` generation button, per-file delete, and persistent per-workspace chat history.

---

## 🚀 Installation

### Prerequisites
* **OS:** Windows 10/11 or Linux
* **Python / Package Manager:** [`uv`](https://docs.astral.sh/uv/) (recommended; auto-manages Python 3.11+ and dependencies)
* **Hardware:** NVIDIA GPU with 24 GB VRAM recommended (e.g. RTX 3090 / 4090) + 32 GB+ system RAM (for Qwen 4 Engram CPU offload)

### Step 1 — Clone the repository
```bash
git clone https://github.com/hgabor47/PrelimutensAIWorks.git
cd PrelimutensAIWorks
```

### Step 2 — Run the Installer (Graphical Wizard or CLI)
* **Windows — Graphical Setup Wizard (Recommended, double-click):**
  * Double-click **`install.bat`** (or build/run **`PrelimutensAIWorks-Setup.exe`** via `.\installer\build_installer.ps1` with Inno Setup 6) for the bilingual Next → Next → Finish GUI wizard.
* **Windows — PowerShell CLI:**
  ```powershell
  .\install.ps1
  ```
* **Linux (Bash):**
  ```bash
  chmod +x install.sh start.sh preinstall.sh
  ./install.sh
  ```

The wizard detects your OS, GPU (`nvidia-smi` / Vulkan / CPU), VRAM, and free disk space, then guides you through:
1. **LLM Backend:**
   * `1)` **Managed `llama.cpp`** — Automatically downloads the matching `llama-server` binary (+ CUDA DLLs) into `bin/llama/`.
   * `2)` **Existing local `llama-server`** binary path.
   * `3)` **LM Studio** or any external OpenAI-compatible server (`http://localhost:1234/v1`).
2. **Model Preset** *(in managed `llama-server` mode)*:
   * `1)` **Qwen 4 35B-A3B (`UD-IQ4_XS` 2-part GGUF + `mmproj-BF16`)** → `models/qwen4-35b/`
   * `2)` **Qwen 3.8 27B (`UD-IQ4_XS` + `mmproj-BF16`)** → `models/qwen3.8-27b/`
   * `3)` Your own local `.gguf` file path.
3. **Storage Profile:** `SQLite + USearch` | `SQLite + Qdrant` | `PostgreSQL + Qdrant`.
4. **Embedding Model:** Fast multilingual MiniLM (384 dim), high-accuracy `intfloat/multilingual-e5-large` (1024 dim), or external `/v1/embeddings` API.

### Optional — Offline Model Pre-downloader
```powershell
# CPU ONNX models only (FastEmbed, Reranker, RapidOCR)
.\preinstall.bat --cpu-only

# CPU models + Qwen 4 35B-A3B UD-IQ4_XS
.\preinstall.bat --all --model-preset qwen4_35b

# CPU models + Qwen 3.8 27B UD-IQ4_XS
.\preinstall.bat --all --model-preset qwen38_27b
```
*(On Linux, use `./preinstall.sh` with the same flags.)*

---

## ▶️ Running PrelimutensAIWorks

* **Windows (Standalone Desktop App):** Double-click **`start.bat`** (or use the Start Menu / Desktop shortcut) — launches directly in a **native desktop window (`pywebview` / WebView2)** with its own owl icon, zero browser tabs, zero CMD console, native folder picker, and clean auto-shutdown on close.
* **Linux / Headless Server (e.g. remote A100 via SSH):**
  ```bash
  ./start.sh --headless   # or: ./start.sh --web
  ```

*(In managed mode, the launcher automatically starts `llama-server` on port `8080`, waits for VRAM loading, and cleanly shuts down both processes when you close the window or press `Ctrl+C`.)*

### Recommended LM Studio Settings (Qwen 4 35B-A3B on RTX 3090 24 GB)
If you prefer running the model in **LM Studio** instead of managed `llama-server`:
* **Model:** `Qwen4-35B-A3B-UD-IQ4_XS` (+ `mmproj-BF16` for Vision)
* **Context Length:** `20480`
* **GPU Offload:** Max layers
* **KV Cache Quantization:** `Q8_0` (K & V) + Flash Attention **ON**
* **Offload / Extra Args:** Offload `per_layer_token_embd` (Engram) to CPU/RAM (`-ot per_layer_token_embd=CPU`)
* **Server URL in PrelimutensAIWorks Settings:** `http://localhost:1234/v1`

---

## 🧭 Recommended Usage Workflow

1. **Select your Workspace** in the top bar (or `⚙ Settings`) — PrelimutensAIWorks indexes your code and documents automatically in the background.
2. **Start with `Code IDE` mode:**
   * **Ask / Brainstorm** first (*"Let's design..."*) → routes to `discuss` and saves decisions to `_memo_cache/`.
   * **Plan bigger features** (*"Plan a..."*) → routes to `plan` and creates `_plans/*_plan.md`. With **Auto-Run Milestones** enabled in Settings, it executes M1..Mn end-to-end automatically.
   * **Direct edits & bug fixes** → routes to `edit`, applies diffs (if **Auto-Apply** is ON), runs tests & Playwright smoke-test, and finishes with a Handover guide.
3. **Switch to `Document Engine` mode** to search, summarize, count, or run DuckDB SQL queries across PDFs, Word docs, Excel sheets, and ingested web pages.
4. **Control long runs:** Use **`⏹ Stop`** anytime to cancel an active generation, **`Clear Chat`** to reset the thread, or the hover **`✕`** icon on any file to delete it from disk and the index.

---

## 🧪 Running Tests

```bash
uv run pytest
```

---

## 📄 License

Open-source software. See repository settings for license details.
