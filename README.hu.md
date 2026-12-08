<p align="center">
  <img src="assets/logo.png" alt="PrelimutensAIWorks Logo" width="180" />
</p>

# ⚡ PrelimutensAIWorks

> **[🇬🇧 English (README.md)](README.md)** | **🇭🇺 Magyar**

### Privát, Lokális AI Kódoló IDE és Multimodális Dokumentum Motor — *Csak letöltöd és megy!*

> [!TIP]
> **🚀 Tényleg „csak letöltöd és megy” — 0 felhő, 0 API-számla, 0 Docker!**
> **Windows-on** elég elindítani az **Inno Setup telepítőt (`PrelimutensAIWorks-Setup.exe`)** vagy duplán kattintani az **`install.bat`** fájlra, és egy modern „Tovább → Tovább → Kész” **Grafikus Telepítő Varázsló** végigvezet mindenen (Linuxon `./install.sh`). Automatikusan felismeri a GPU-dat, letölti a hozzá illő `llama.cpp` motort + a pontosan behangolt **Qwen 4 35B** vagy **Qwen 3.8 27B** GGUF modellt, és létrehozza a Start menü ikonokat.
> **Nem kell hozzá LM Studio, Docker vagy külső adatbázis** — azonnal működik dobozból (de ha szeretnéd, LM Studio-val, Qdranttal és PostgreSQL-lel is kompatibilis).

> [!IMPORTANT]
> **🎮 Hardver-követelmény: Legalább 24 GB VRAM-os GPU-ra optimalizálva**
> A PrelimutensAIWorks kifejezetten **legalább 24 GB VRAM-mal rendelkező videókártyákra** (pl. **NVIDIA RTX 3090 / RTX 4090 / RTX A5000**) és **32 GB+ rendszermemóriára** (a Qwen 4 Engram CPU/RAM offloadjához) készült. Minden segédmotor CPU/ONNX-en fut (**0 MB extra VRAM**), így a 24 GB+ VRAM 100%-ban az LLM-nek marad.

### 💡 Miért készült és mire használható?

A legtöbb lokális LLM azért vérzik el valódi projekteken, mert elveszíti a fonalat a fájlok között, hallucinál, elrontja a szintaxist, vagy végtelen `<think>` körökbe ragad. A **PrelimutensAIWorks** egyetlen lokális **24 GB-os videókártyából (pl. RTX 3090)** és a **Qwen 4 35B-A3B (~90 tok/s)** vagy **Qwen 3.8 27B** modellből két teljes értékű, 100%-ban privát munkaállomást csinál:

1. **💻 Autonóm Agentic Kódoló IDE** — Ötletelj, tervezz több lépéses ütemtervet, írj és javíts több fájlos projekteket Monaco Side-by-Side Diff-fel, futtass automatikus teszteket (`.NET`, `Node`, `Python`, `Rust`, `Go`, `TS`, `PHP`), ellenőrizd a webes appokat headless böngészőben + Qwen Visionnel, és kapj kész indítási útmutatót.
2. **📚 Hallucinációmentes Dokumentum & Adat Motor** — Dobj be PDF-eket, Word fájlokat, Excel/CSV táblázatokat, képeket vagy nyilvános weboldal-linkeket. Keress pontos `fájl::fejezet (Lstart–Lend)` hivatkozásokkal, futtass valódi **DuckDB SQL** elemzéseket Excelen, OCR-ezz szkennelt oldalakat CPU-n, és foglalj össze teljes irattárakat úgy, hogy egyetlen bájt sem hagyja el a gépedet.

Minden segédmotor — **embedding, cross-encoder reranker, RapidOCR, Tree-sitter AST, DuckDB SQL és headless Playwright** — **CPU / ONNX-en fut (0 MB extra VRAM)**, így a videókártyád 100%-ban az LLM-nek marad.

---

## 🖼️ Képernyőképek

### 💻 Kód IDE mód (Qwen 4 35B helyben, ~82 tok/s sebességgel)
*Teljes szélességű munkafelület, automatikus háttér-indexelés, folyamatos előzmény, autonóm build/teszt kapu és Fejlesztői Utógondozás.*

![PrelimutensAIWorks Kód IDE mód](assets/code_ide_screenshot.jpg)

### 📚 Dokumentum Motor mód (Szigorú forrás-hűség — 0 hallucináció)
*Hibrid keresés + strukturált Találati Térkép pontos fájl/fejezet/sorszám hivatkozásokkal, és egyértelmű jelzéssel, ha egy információ nem szerepel az anyagokban.*

![PrelimutensAIWorks Dokumentum Motor mód](assets/document_engine_screenshot.jpg)

---

## 🎯 Támogatott Modellek és Pontos GGUF Kvantálások

A PrelimutensAIWorks kifejezetten az alábbi két Qwen modellre és pontos GGUF verziójukra lett optimalizálva (mindkettő 1 kattintással választható a telepítőben):

| Preset | Modell | Hugging Face Repó | Pontos GGUF fájlok | VRAM / Megjegyzés |
|---|---|---|---|---|
| **`qwen4_35b`** *(Ajánlott)* | **Qwen 4 35B-A3B** (MoE, ~90 tok/s RTX 3090-en) | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`<br>`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`<br>`mmproj-BF16.gguf` | ~33 GB letöltés. Szükséges a **`-ot per_layer_token_embd=CPU`** kapcsoló, amely a ~11,5 GB-os Engram táblát a rendszermemóriába (RAM) teszi, míg az aktív MoE rétegek és a `Q8_0` KV-cache elférnek 24 GB VRAM-ban. |
| **`qwen38_27b`** | **Qwen 3.8 27B** (Dense) | `unsloth/Qwen3.8-27B-GGUF` | `Qwen3.8-27B-UD-IQ4_XS.gguf`<br>`mmproj-BF16.gguf` | ~17 GB letöltés. Kényelmesen elfér 24 GB VRAM-ban `Q8_0` KV-cache-sel és Vision (`mmproj`) támogatással. |

> **Tipp:** A modelleket futtathatod a **beépített, automatikusan menedzselt `llama.cpp` (`llama-server`)** segítségével (a telepítő letölti a hardveredhez illő binárist, és Qwen 4-nél automatikusan hozzáadja a `-ot per_layer_token_embd=CPU` kapcsolót), **vagy** meglévő **LM Studio** / bármely OpenAI-kompatibilis lokális szerverrel.

---

## ✨ Főbb Képességek

### 💻 Agentic Kód IDE Üzemmód
* **3-ágú Szándék-irányító (`discuss` | `plan` | `edit`):**
  * **`discuss`** — Tiszta ötletelés és tervezés a kódbázis, `_web_cache/` és `_memo_cache/` alapján (0 fájlmódosítás; a kulcsdöntéseket automatikusan elmenti a `_memo_cache/<téma>.md` fájlba).
  * **`plan`** — Összetett feladatok felbontása 2–6 kicsi, tesztelhető mérföldkőre (`_plans/<slug>_plan.md`), opcionális **Autonóm mérföldkő-futtatással** és **Okos folytatással** (elég annyit írni: *„folytasd”*).
  * **`edit`** — Szerződés-első Tervező (JSON Schema) → Szkeptikus Architekt Kritika → Fájlonkénti Executor → Gépi Kapuőr → Automatikus Build/Test Gate → Fejlesztői Utógondozás.
* **Adaptív Túlgondolkodás-védelem (No-Think Fallback):** A mélyen gondolkodó modellek (pl. Qwen 4) néha elégethetik a teljes `max_tokens` keretet `<think>` blokkokban. Ha `finish_reason == "length"` történik, a PrelimutensAIWorks automatikusan **közvetlen No-Think módra** vált (`reasoning_effort: "none"` + `chat_template_kwargs: {"enable_thinking": false}` — LM Studio és `llama-server` kompatibilis), átadja az előző gondolatmenet végét, és azonnal kiírja a kódot végtelen önjavító hurkok nélkül.
* **Prefix-Cache megőrző állapotgép:** A statikus PageRank Repo Map és `ARCHITECTURE_STATE.md` bájt-azonosan a `system` prompt elején marad minden fázisban a maximális KV-cache találatért.
* **3-szintű Fuzzy `SEARCH/REPLACE` Patcher + Gépi Kapuőr:** Behúzás-toleráns és `rapidfuzz` illesztés, majd azonnali Tree-sitter AST, `Ruff`, fájlok közötti HTML/JS DOM-ID és ES-modul import/export szerződés-ellenőrzés.
* **Polyglot Build/Test Gate + Playwright & Vision QA (4.5. fázis):** Automatikusan felismeri és futtatja a `.NET`, `Node.js` (`node --test`), `TypeScript`, `PHP`, `Rust`, `Go` és `Python` (`pytest`) teszteket, plusz headless Chromium (SwiftShader, 0 MB VRAM) + Qwen Vision képernyő-ellenőrzést futtat automatikus Runtime Self-Heal önjavítással.
* **Fejlesztői Utógondozás (6. fázis):** Minden feladat végén 4 rövid pontban összefoglalja az indítási parancsot, az elkészült fájlokat, a figyelmeztetéseket és a javasolt következő lépéseket.

### 📚 Multimodális Dokumentum Motor Üzemmód
* **0-konverziós azonnali nézegető:** Indexeli a `PDF`, `DOCX`, `XLSX`, `CSV`, `Markdown` és képfájlokat (`PyMuPDF4LLM` + CPU `RapidOCR` + opcionális Qwen Vision `mmproj`), és ~2 ms alatt nyitja meg őket közvetlenül az adatbázisból.
* **Hibrid kereső + CPU Reranker:** `USearch` (C++ SIMD HNSW) + `SQLite FTS5` (BM25) + RRF fúzió + `FastEmbed` CPU/ONNX embedding (`paraphrase-multilingual-MiniLM-L12-v2` vagy `intfloat/multilingual-e5-large`) és cross-encoder reranking.
* **DuckDB SQL Táblázatelemző:** Közvetlen, csak olvasható SQL lekérdezések `.xlsx` / `.csv` fájlokon (`SUM`, `GROUP BY`, aggregációk) automatikus SQL önjavítással.
* **Nyilvános Web-URL Auto-Ingest:** Ha publikus URL-t illesztesz a promptba (vagy az URL gombot használod), SSRF-védetten letölti, Markdownra alakítja (`_web_cache/`) és azonnal indexeli.
* **Map-Reduce összegzés & Szigorú Szemantikai QA-Cache (`>= 0.96`):** Hatalmas dokumentumok vagy teljes archívumok feldolgozása a 20k-s ablak túlcsordulása nélkül.

### 🗄️ 3 Választható Tárolási Profil & OpenAI `/v1` API
* **Tárolási profilok** (`.env`-ből vagy a webes **⚙ Beállítások** ablakból váltható):
  1. **Minden helyben (`SQLite + USearch`)** — Alapértelmezett, 0 külső szerver, hordozható `.qwen_ide_index/`.
  2. **`SQLite + Qdrant`** — Helyi metaadat/FTS5 + Qdrant INT8 vektorok (50k–1M+ chunkhoz).
  3. **`PostgreSQL + Qdrant`** — Központi szerveres profil natív kettős GIN teljes szöveges kereséssel (`hungarian` + `simple`).
* **OpenAI-kompatibilis `/v1` API:** Külső kliensekhez és IDE-khez `GET /v1/models` és `POST /v1/chat/completions` (`prelimutens-doc`, `prelimutens-architect`, `prelimutens-code`, `prelimutens-auto`).
* **Kétnyelvű Cockpit UI (`EN | HU`):** Monaco Side-by-Side Diff, induláskor összecsukott fájlnéző, `⏹ Stop` megszakítás gomb, fájlonkénti törlés és workspace-enként megőrzött beszélgetés-előzmény.

---

## 🚀 Telepítés

### Előfeltételek
* **Operációs rendszer:** Windows 10/11 vagy Linux
* **Python / Csomagkezelő:** [`uv`](https://docs.astral.sh/uv/) (ajánlott; automatikusan kezeli a Python 3.11+ környezetet és függőségeket)
* **Hardver:** NVIDIA GPU 24 GB VRAM-mal ajánlott (pl. RTX 3090 / 4090) + 32 GB+ RAM (Qwen 4 Engram CPU offloadhoz)

### 1. lépés — Repó klónozása
```bash
git clone https://github.com/hgabor47/PrelimutensAIWorks.git
cd PrelimutensAIWorks
```

### 2. lépés — Telepítő indítása (Grafikus Varázsló vagy CLI)
* **Windows — Grafikus Telepítő Varázsló (Ajánlott, dupla kattintás):**
  * Kattints duplán az **`install.bat`** fájlra (vagy futtasd a **`PrelimutensAIWorks-Setup.exe`** Inno Setup telepítőt, amely a `.\installer\build_installer.ps1` paranccsal bármikor újrafordítható) a kétnyelvű „Tovább → Tovább → Kész” varázslóhoz.
* **Windows — PowerShell CLI:**
  ```powershell
  .\install.ps1
  ```
* **Linux (Bash):**
  ```bash
  chmod +x install.sh start.sh preinstall.sh
  ./install.sh
  ```

A telepítő felismeri a rendszert, a GPU-t (`nvidia-smi` / Vulkan / CPU), a VRAM-ot és a szabad tárhelyet, majd végigvezet 4 lépésen:
1. **LLM futtatási mód:**
   * `1)` **Menedzselt `llama.cpp`** — Automatikusan letölti a hardveredhez illő `llama-server`-t (+ CUDA DLL-eket) a `bin/llama/` mappába.
   * `2)` **Saját, meglévő `llama-server`** bináris útvonala.
   * `3)` **LM Studio** vagy más külső OpenAI-kompatibilis szerver (`http://localhost:1234/v1`).
2. **Modell választás** *(menedzselt `llama-server` módban)*:
   * `1)` **Qwen 4 35B-A3B (`UD-IQ4_XS` 2-részes GGUF + `mmproj-BF16`)** → `models/qwen4-35b/`
   * `2)` **Qwen 3.8 27B (`UD-IQ4_XS` + `mmproj-BF16`)** → `models/qwen3.8-27b/`
   * `3)` Saját, meglévő helyi `.gguf` fájl megadása.
3. **Tárolási profil:** `SQLite + USearch` | `SQLite + Qdrant` | `PostgreSQL + Qdrant`.
4. **Embedding modell:** Gyors többnyelvű MiniLM (384 dim), nagy pontosságú magyar `intfloat/multilingual-e5-large` (1024 dim) vagy külső `/v1/embeddings` API.

### Opcionális — Offline Modell Elő-letöltő
```powershell
# Csak a CPU ONNX modellek (FastEmbed, Reranker, RapidOCR)
.\preinstall.bat --cpu-only

# CPU modellek + Qwen 4 35B-A3B UD-IQ4_XS
.\preinstall.bat --all --model-preset qwen4_35b

# CPU modellek + Qwen 3.8 27B UD-IQ4_XS
.\preinstall.bat --all --model-preset qwen38_27b
```
*(Linuxon `./preinstall.sh` ugyanezekkel a kapcsolókkal.)*

---

## ▶️ Indítás

* **Windows (Önálló Desktop Alkalmazás):** Kattints duplán a **`start.bat`** fájlra (vagy a Start menü / Asztali ikonra) — közvetlenül **saját, natív Windows ablakban (`pywebview` / WebView2)** indul el saját bagoly ikonnal, böngészőfülek és fekete CMD ablak nélkül, natív mappa-tallózóval, és bezáráskor automatikusan leállítja a szervert és a `llama-server`-t is.
* **Linux / Headless Szerver (pl. távoli A100 SSH-n):**
  ```bash
  ./start.sh --headless   # vagy: ./start.sh --web
  ```

*(Menedzselt módban az indító automatikusan elindítja a `llama-server`-t a `8080`-as porton, megvárja a VRAM betöltését, és ablakbezáráskor / `Ctrl+C`-re mindkét folyamatot tisztán leállítja.)*

### Ajánlott LM Studio beállítások (Qwen 4 35B-A3B, RTX 3090 24 GB)
Ha a menedzselt `llama-server` helyett **LM Studio**-ból használod:
* **Modell:** `Qwen4-35B-A3B-UD-IQ4_XS` (+ `mmproj-BF16` a Vision QA-hoz)
* **Context Length:** `20480`
* **GPU Offload:** Maximum réteg
* **KV Cache Quantization:** `Q8_0` (K és V) + Flash Attention **BE**
* **Offload / Extra paraméter:** `per_layer_token_embd` (Engram) CPU/RAM offload (`-ot per_layer_token_embd=CPU`)
* **Szerver URL a PrelimutensAIWorks Beállításokban:** `http://localhost:1234/v1`

---

## 🧭 Ajánlott Használati Munkamenet

1. **Válaszd ki a munkakönyvtárat (Workspace)** a felső sávban (vagy a `⚙ Beállítások` menüben) — a PrelimutensAIWorks automatikusan indexeli a kódot és a dokumentumokat a háttérben.
2. **`Kód IDE` mód:**
   * **Ötletelj / tervezz** először (*„Beszéljük át...”*) → `discuss` ágra fut és automatikusan elmenti a döntéseket a `_memo_cache/` mappába.
   * **Nagyobb funkciókhoz kérj tervet** (*„Tervezd meg...”*) → `plan` ágra fut (`_plans/*_plan.md`). Ha az **Auto-Run Milestones** be van kapcsolva, önállóan végrehajtja M1..Mn-ig.
   * **Közvetlen kódírás és hibajavítás** → `edit` ág: alkalmazza a diffet (ha az **Auto-Apply** aktív), lefuttatja a teszteket és a Playwright smoke-tesztet, majd kiírja az Utógondozás útmutatót.
3. **`Dokumentum Motor` mód:** Keress, összegezz, számolj össze vagy futtass DuckDB SQL lekérdezéseket PDF, Word, Excel és letöltött weboldalak felett.
4. **Folyamatvezérlés:** A **`⏹ Stop`** gombbal bármikor megszakíthatod a futó generálást, a **`Clear Chat`** törli az előzményt, a fájllistában lévő **`✕`** ikonnal pedig egy kattintással törölhetsz fájlt a lemezről és az indexből is.

---

## 🧪 Tesztek futtatása

```bash
uv run pytest
```

---

## 📄 Licenc

Nyílt forráskódú projekt. A részletek a repó beállításaiban találhatók.
