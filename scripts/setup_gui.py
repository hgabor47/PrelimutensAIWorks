from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from setup_wizard import (  # noqa: E402
    BIN_LLAMA_DIR,
    HardwareProfile,
    detect_hardware,
    download_hf_models,
    install_llama_cpp,
    probe_llm_endpoint,
)
from qwen_ide.config import Settings  # noqa: E402
from qwen_ide.model_presets import MODEL_PRESETS, get_model_preset  # noqa: E402

MIN_RECOMMENDED_VRAM_MB = 23000  # ~24 GB (e.g. RTX 3090 reports 24576 MB)


def detect_ram_gb() -> float:
    """Return total system RAM in GB (cross-platform, zero extra dependencies)."""
    try:
        if os.name == "nt":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1)
        elif Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
    except Exception:
        pass
    return 0.0


STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "title": "PrelimutensAIWorks — Setup Wizard",
        "subtitle": "100% Local Agentic Coding IDE & Multimodal Document Engine",
        "back": "< Back",
        "next": "Next >",
        "install": "Install & Configure",
        "cancel": "Cancel",
        "close": "Finish",
        "launch": "Launch PrelimutensAIWorks Now",
        "browse": "Browse...",
        "step1_title": "1. Welcome & Hardware Check",
        "step1_desc": (
            "PrelimutensAIWorks is engineered for local Qwen 4 35B-A3B and Qwen 3.8 27B models.\n"
            "All auxiliary engines (embeddings, reranker, OCR, AST, DuckDB, Playwright) run on CPU/ONNX (0 MB extra VRAM)."
        ),
        "hw_ok": "24 GB+ VRAM detected — optimal for Qwen 4 35B-A3B (~90 tok/s) & Qwen 3.8 27B!",
        "hw_warn": (
            "Notice: Optimized for GPUs with at least 24 GB VRAM (e.g. RTX 3090 / 4090).\n"
            "With less VRAM, use an external server (LM Studio) or a smaller GGUF model."
        ),
        "step2_title": "2. LLM Runtime Mode",
        "step2_desc": "Choose how you want to run your local Qwen LLM:",
        "mode_managed": "Download & manage llama.cpp automatically (Recommended — zero external tools)",
        "mode_custom": "Use my existing local llama-server binary",
        "mode_external": "Connect to running LM Studio / OpenAI-compatible server",
        "llama_bin_lbl": "llama-server executable:",
        "ext_url_lbl": "OpenAI-compatible API URL:",
        "ext_model_lbl": "Model ID (optional):",
        "step3_title": "3. Local Qwen Model Selection",
        "step3_desc": "Select which tuned GGUF quantization to download (resumable, hf_xet accelerated):",
        "m_qwen4": "Qwen 4 35B-A3B (UD-IQ4_XS 2-part GGUF + Vision mmproj) — ~33 GB\nRecommended: ~90 tok/s MoE on 24 GB VRAM + 32 GB RAM (auto Engram CPU offload)",
        "m_qwen38": "Qwen 3.8 27B (UD-IQ4_XS GGUF + Vision mmproj) — ~17 GB\nCompact 27B Dense model for 24 GB VRAM",
        "m_local": "Use my own local .gguf file (no model download)",
        "gguf_lbl": "Local .gguf path:",
        "mmproj_lbl": "Optional Vision mmproj .gguf:",
        "ext_skip_note": "External LLM server mode selected — model files are managed by your external server (e.g. LM Studio).",
        "step4_title": "4. Storage, Embeddings & Workspace",
        "step4_desc": "Configure your local index storage, embedding model, and default project folder:",
        "storage_lbl": "Storage Profile:",
        "st_local": "All Local: SQLite + USearch (Zero external servers — Recommended)",
        "st_qdrant": "Local SQLite + Qdrant Vector Server (50k–1M+ chunks)",
        "st_pg": "PostgreSQL + Qdrant (Centralized server, Hungarian + Simple GIN FTS)",
        "embed_lbl": "Embedding Model (CPU / ONNX — 0 MB VRAM):",
        "emb_minilm": "Fast Multilingual MiniLM-L12-v2 (384 dim — Recommended)",
        "emb_e5": "High-Accuracy Multilingual E5-Large (1024 dim, 512 tok)",
        "ws_lbl": "Default Workspace Folder:",
        "qdrant_url": "Qdrant URL:",
        "pg_dsn": "PostgreSQL DSN:",
        "step5_title": "5. Installing & Configuring",
        "step5_desc": "Ready to apply your configuration and download selected components.",
        "installing": "Installing... Please wait (downloads are resumable).",
        "done_ok": "Installation complete! PrelimutensAIWorks is ready to launch.",
        "done_err": "Setup encountered an error. Check the log below.",
        "skip_dl": "Skip downloads (configure .env only / dry test)",
    },
    "hu": {
        "title": "PrelimutensAIWorks — Telepítő Varázsló",
        "subtitle": "100% Lokális Agentic Kódoló IDE és Multimodális Dokumentum Motor",
        "back": "< Vissza",
        "next": "Tovább >",
        "install": "Telepítés és Beállítás",
        "cancel": "Mégse",
        "close": "Befejezés",
        "launch": "PrelimutensAIWorks indítása most",
        "browse": "Tallózás...",
        "step1_title": "1. Üdvözlő és Hardver-ellenőrzés",
        "step1_desc": (
            "A PrelimutensAIWorks kifejezetten a lokális Qwen 4 35B-A3B és Qwen 3.8 27B modellekre készült.\n"
            "Minden segédmotor (embedding, reranker, OCR, AST, DuckDB, Playwright) CPU/ONNX-en fut (0 MB extra VRAM)."
        ),
        "hw_ok": "24 GB+ VRAM észlelve — optimális a Qwen 4 35B-A3B (~90 tok/s) és Qwen 3.8 27B modellekhez!",
        "hw_warn": (
            "Figyelem: Legalább 24 GB VRAM-os GPU-ra (pl. RTX 3090 / 4090) optimalizálva!\n"
            "Kisebb VRAM esetén külső szerver (LM Studio) vagy kisebb GGUF modell ajánlott."
        ),
        "step2_title": "2. LLM Futtatási Mód",
        "step2_desc": "Válaszd ki, hogyan szeretnéd futtatni a lokális Qwen modellt:",
        "mode_managed": "Automatikus llama.cpp letöltés és kezelés (Ajánlott — nem kell LM Studio)",
        "mode_custom": "Saját, már meglévő llama-server bináris használata",
        "mode_external": "Csatlakozás futó LM Studio / OpenAI-kompatibilis szerverhez",
        "llama_bin_lbl": "llama-server futtatható fájl:",
        "ext_url_lbl": "OpenAI-kompatibilis API URL:",
        "ext_model_lbl": "Modell azonosító (opcionális):",
        "step3_title": "3. Lokális Qwen Modell Választása",
        "step3_desc": "Válaszd ki a letöltendő GGUF kvantálást (folytatható, hf_xet gyorsított letöltés):",
        "m_qwen4": "Qwen 4 35B-A3B (UD-IQ4_XS 2-részes GGUF + Vision mmproj) — ~33 GB\nAjánlott: ~90 tok/s MoE 24 GB VRAM + 32 GB RAM-on (auto Engram CPU offload)",
        "m_qwen38": "Qwen 3.8 27B (UD-IQ4_XS GGUF + Vision mmproj) — ~17 GB\nKompakt 27B Dense modell 24 GB VRAM-ra",
        "m_local": "Saját, már letöltött helyi .gguf fájl megadása",
        "gguf_lbl": "Helyi .gguf fájl:",
        "mmproj_lbl": "Opcionális Vision mmproj .gguf:",
        "ext_skip_note": "Külső LLM szerver mód van kiválasztva — a modellt a külső szervered (pl. LM Studio) kezeli.",
        "step4_title": "4. Tárolási Profil, Embedding és Munkakönyvtár",
        "step4_desc": "Állítsd be a helyi index tárolását, az embedding modellt és az alapértelmezett projektmappát:",
        "storage_lbl": "Tárolási profil:",
        "st_local": "Minden helyben: SQLite + USearch (0 külső szerver — Ajánlott)",
        "st_qdrant": "Helyi SQLite + Qdrant vektor-szerver (50k–1M+ chunk)",
        "st_pg": "PostgreSQL + Qdrant (Központi szerver, magyar + simple GIN FTS)",
        "embed_lbl": "Embedding modell (CPU / ONNX — 0 MB VRAM):",
        "emb_minilm": "Gyors többnyelvű MiniLM-L12-v2 (384 dim — Ajánlott)",
        "emb_e5": "Nagy pontosságú magyar E5-Large (1024 dim, 512 token)",
        "ws_lbl": "Alapértelmezett munkakönyvtár (Workspace):",
        "qdrant_url": "Qdrant URL:",
        "pg_dsn": "PostgreSQL DSN:",
        "step5_title": "5. Telepítés és Beállítás",
        "step5_desc": "Minden készen áll a beállítások mentésére és a kiválasztott komponensek letöltésére.",
        "installing": "Telepítés folyamatban... Kérlek várj (a letöltések megszakítás után folytathatók).",
        "done_ok": "A telepítés sikeres! A PrelimutensAIWorks indításra kész.",
        "done_err": "Hiba történt a telepítés során. Nézd meg az alábbi naplót.",
        "skip_dl": "Letöltések kihagyása (csak .env konfigurálás)",
    },
}


class _QueueWriter:
    def __init__(self, q: queue.Queue[str]) -> None:
        self._q = q

    def write(self, data: str) -> int:
        if data:
            self._q.put(data)
        return len(data)

    def flush(self) -> None:
        return


class SetupWizardApp(tk.Tk):
    def __init__(self, lang: str = "en") -> None:
        super().__init__()
        self.lang = "hu" if lang.lower().startswith("hu") else "en"
        self.hw: HardwareProfile = detect_hardware(PROJECT_ROOT)
        self.ram_gb: float = detect_ram_gb()
        self.lm_models = probe_llm_endpoint("http://localhost:1234/v1")
        self.cfg = Settings()

        self.step = 0
        self.installing = False
        self.install_done = False
        self.log_queue: queue.Queue[str] = queue.Queue()

        # Wizard state variables
        self.var_mode = tk.StringVar(value="external" if self.lm_models is not None else "managed")
        self.var_llama_bin = tk.StringVar(
            value=self.cfg.llama_server_bin or str(BIN_LLAMA_DIR / ("llama-server.exe" if self.hw.os_name == "windows" else "llama-server"))
        )
        self.var_ext_url = tk.StringVar(value="http://localhost:1234/v1")
        self.var_ext_model = tk.StringVar(value=(self.lm_models[0] if self.lm_models else self.cfg.llm_model))

        self.var_model_choice = tk.StringVar(value="qwen4_35b")
        self.var_local_gguf = tk.StringVar(value=self.cfg.gguf_model_path or "")
        self.var_local_mmproj = tk.StringVar(value=self.cfg.mmproj_model_path or "")

        self.var_storage = tk.StringVar(value="local")
        self.var_qdrant_url = tk.StringVar(value=self.cfg.qdrant_url)
        self.var_pg_dsn = tk.StringVar(value=self.cfg.postgres_dsn or "postgresql://postgres:postgres@localhost:5432/postgres")
        self.var_embed = tk.StringVar(value="minilm")
        default_ws = (PROJECT_ROOT / "work").resolve()
        if self.cfg.workspace_dir.resolve() != PROJECT_ROOT.resolve():
            default_ws = self.cfg.workspace_dir.resolve()
        self.var_workspace = tk.StringVar(value=str(default_ws))
        self.var_skip_dl = tk.BooleanVar(value=False)

        self._setup_style()
        ico_path = PROJECT_ROOT / "assets" / "prelimutens.ico"
        if ico_path.exists():
            try:
                self.iconbitmap(default=str(ico_path))
            except Exception:
                pass
        self.geometry("760x560")
        self.minsize(720, 520)
        self._build_chrome()
        self._render_step()

    def t(self, key: str) -> str:
        return STRINGS[self.lang].get(key, key)

    def _setup_style(self) -> None:
        self.configure(bg="#0f172a")
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#0f172a")
        style.configure("Card.TFrame", background="#1e293b", relief="flat")
        style.configure("TLabel", background="#0f172a", foreground="#e2e8f0", font=("Segoe UI", 10))
        style.configure("Card.TLabel", background="#1e293b", foreground="#e2e8f0", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#0f172a", foreground="#38bdf8", font=("Segoe UI", 14, "bold"))
        style.configure("Sub.TLabel", background="#0f172a", foreground="#94a3b8", font=("Segoe UI", 9))
        style.configure("TRadiobutton", background="#1e293b", foreground="#e2e8f0", font=("Segoe UI", 10))
        style.map("TRadiobutton", background=[("active", "#1e293b")])
        style.configure("TCheckbutton", background="#0f172a", foreground="#cbd5e1", font=("Segoe UI", 9))
        style.map("TCheckbutton", background=[("active", "#0f172a")])
        style.configure("Accent.TButton", background="#2563eb", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(14, 7))
        style.map("Accent.TButton", background=[("active", "#1d4ed8"), ("disabled", "#334155")])
        style.configure("Sec.TButton", background="#334155", foreground="#e2e8f0", font=("Segoe UI", 10), padding=(12, 7))
        style.map("Sec.TButton", background=[("active", "#475569")])

    def _build_chrome(self) -> None:
        self.title(self.t("title"))

        # Top header bar
        hdr = ttk.Frame(self, padding=(18, 14, 18, 10))
        hdr.pack(fill="x")
        left = ttk.Frame(hdr)
        left.pack(side="left", fill="x", expand=True)
        self.lbl_hdr_title = ttk.Label(left, text="⚡ PrelimutensAIWorks", style="Title.TLabel")
        self.lbl_hdr_title.pack(anchor="w")
        self.lbl_hdr_sub = ttk.Label(left, text=self.t("subtitle"), style="Sub.TLabel")
        self.lbl_hdr_sub.pack(anchor="w")

        lang_box = ttk.Frame(hdr)
        lang_box.pack(side="right")
        ttk.Button(lang_box, text="EN", width=4, style="Sec.TButton", command=lambda: self._switch_lang("en")).pack(side="left", padx=2)
        ttk.Button(lang_box, text="HU", width=4, style="Sec.TButton", command=lambda: self._switch_lang("hu")).pack(side="left", padx=2)

        ttk.Separator(self, orient="horizontal").pack(fill="x")

        # Main step body
        self.body = ttk.Frame(self, padding=(20, 14))
        self.body.pack(fill="both", expand=True)

        ttk.Separator(self, orient="horizontal").pack(fill="x")

        # Bottom navigation bar
        nav = ttk.Frame(self, padding=(18, 12))
        nav.pack(fill="x")
        self.lbl_step_ind = ttk.Label(nav, text="", style="Sub.TLabel")
        self.lbl_step_ind.pack(side="left")

        self.btn_cancel = ttk.Button(nav, text=self.t("cancel"), style="Sec.TButton", command=self.destroy)
        self.btn_cancel.pack(side="right", padx=(6, 0))
        self.btn_next = ttk.Button(nav, text=self.t("next"), style="Accent.TButton", command=self._on_next)
        self.btn_next.pack(side="right", padx=(6, 0))
        self.btn_back = ttk.Button(nav, text=self.t("back"), style="Sec.TButton", command=self._on_back)
        self.btn_back.pack(side="right")

    def _switch_lang(self, lang: str) -> None:
        if self.installing or self.lang == lang:
            return
        self.lang = lang
        self.title(self.t("title"))
        self.lbl_hdr_sub.config(text=self.t("subtitle"))
        self._render_step()

    def _clear_body(self) -> None:
        for w in self.body.winfo_children():
            w.destroy()

    def _render_step(self) -> None:
        self._clear_body()
        self.lbl_step_ind.config(text=f"Step {self.step + 1} / 5")
        self.btn_back.config(text=self.t("back"), state=("normal" if self.step > 0 and not self.installing else "disabled"))
        self.btn_cancel.config(text=self.t("close") if self.install_done else self.t("cancel"))

        if self.step == 0:
            self._render_step1()
            self.btn_next.config(text=self.t("next"), state="normal")
        elif self.step == 1:
            self._render_step2()
            self.btn_next.config(text=self.t("next"), state="normal")
        elif self.step == 2:
            self._render_step3()
            self.btn_next.config(text=self.t("next"), state="normal")
        elif self.step == 3:
            self._render_step4()
            self.btn_next.config(text=self.t("next"), state="normal")
        elif self.step == 4:
            self._render_step5()
            if self.install_done:
                self.btn_next.config(text=self.t("launch"), state="normal")
            else:
                self.btn_next.config(text=self.t("install"), state=("disabled" if self.installing else "normal"))

    def _render_step1(self) -> None:
        ttk.Label(self.body, text=self.t("step1_title"), font=("Segoe UI", 13, "bold"), foreground="#f8fafc").pack(anchor="w")
        ttk.Label(self.body, text=self.t("step1_desc"), wraplength=690, foreground="#cbd5e1").pack(anchor="w", pady=(6, 14))

        card = ttk.Frame(self.body, style="Card.TFrame", padding=14)
        card.pack(fill="x", pady=4)
        vram_gb = round(self.hw.vram_mb / 1024.0, 1) if self.hw.vram_mb else 0.0
        rows = [
            ("OS / Arch:", f"{self.hw.os_name.title()} ({self.hw.arch})"),
            ("GPU:", f"{self.hw.gpu_name}  [{self.hw.gpu_backend.upper()}]"),
            ("VRAM:", f"{vram_gb} GB ({self.hw.vram_mb} MB)" if self.hw.vram_mb else "Not detected"),
            ("System RAM:", f"{self.ram_gb} GB" if self.ram_gb else "Unknown"),
            ("Free Disk:", f"{self.hw.free_disk_gb} GB  ({PROJECT_ROOT})"),
        ]
        if self.lm_models is not None:
            rows.append(("LM Studio (:1234):", f"RUNNING ({', '.join(self.lm_models[:2]) or 'online'})"))

        for idx, (k, v) in enumerate(rows):
            ttk.Label(card, text=k, style="Card.TLabel", font=("Segoe UI", 10, "bold")).grid(row=idx, column=0, sticky="w", padx=(0, 14), pady=3)
            ttk.Label(card, text=v, style="Card.TLabel").grid(row=idx, column=1, sticky="w", pady=3)

        vram_ok = self.hw.vram_mb >= MIN_RECOMMENDED_VRAM_MB
        banner_bg = "#064e3b" if vram_ok else "#78350f"
        banner_fg = "#6ee7b7" if vram_ok else "#fde68a"
        banner = tk.Label(
            self.body,
            text=("✅  " if vram_ok else "⚠️  ") + self.t("hw_ok" if vram_ok else "hw_warn"),
            bg=banner_bg,
            fg=banner_fg,
            font=("Segoe UI", 10, "bold"),
            justify="left",
            wraplength=680,
            padx=12,
            pady=10,
            anchor="w",
        )
        banner.pack(fill="x", pady=(14, 0))

    def _render_step2(self) -> None:
        ttk.Label(self.body, text=self.t("step2_title"), font=("Segoe UI", 13, "bold"), foreground="#f8fafc").pack(anchor="w")
        ttk.Label(self.body, text=self.t("step2_desc"), foreground="#cbd5e1").pack(anchor="w", pady=(4, 12))

        card = ttk.Frame(self.body, style="Card.TFrame", padding=14)
        card.pack(fill="x")
        ttk.Radiobutton(card, text=self.t("mode_managed"), variable=self.var_mode, value="managed").pack(anchor="w", pady=5)
        ttk.Radiobutton(card, text=self.t("mode_custom"), variable=self.var_mode, value="custom_llama").pack(anchor="w", pady=5)
        ttk.Radiobutton(card, text=self.t("mode_external"), variable=self.var_mode, value="external").pack(anchor="w", pady=5)

        extra = ttk.Frame(self.body, padding=(0, 14, 0, 0))
        extra.pack(fill="x")
        ttk.Label(extra, text=self.t("llama_bin_lbl")).grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(extra, textvariable=self.var_llama_bin, width=54).grid(row=0, column=1, padx=8, pady=4, sticky="ew")
        ttk.Button(extra, text=self.t("browse"), style="Sec.TButton", command=self._browse_llama).grid(row=0, column=2, pady=4)

        ttk.Label(extra, text=self.t("ext_url_lbl")).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(extra, textvariable=self.var_ext_url, width=54).grid(row=1, column=1, padx=8, pady=4, sticky="ew")

        ttk.Label(extra, text=self.t("ext_model_lbl")).grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(extra, textvariable=self.var_ext_model, width=54).grid(row=2, column=1, padx=8, pady=4, sticky="ew")
        extra.columnconfigure(1, weight=1)

    def _render_step3(self) -> None:
        ttk.Label(self.body, text=self.t("step3_title"), font=("Segoe UI", 13, "bold"), foreground="#f8fafc").pack(anchor="w")
        if self.var_mode.get() == "external":
            card = ttk.Frame(self.body, style="Card.TFrame", padding=18)
            card.pack(fill="x", pady=16)
            ttk.Label(card, text=self.t("ext_skip_note"), style="Card.TLabel", wraplength=660).pack(anchor="w")
            return

        ttk.Label(self.body, text=self.t("step3_desc"), foreground="#cbd5e1").pack(anchor="w", pady=(4, 12))
        card = ttk.Frame(self.body, style="Card.TFrame", padding=14)
        card.pack(fill="x")
        ttk.Radiobutton(card, text=self.t("m_qwen4"), variable=self.var_model_choice, value="qwen4_35b").pack(anchor="w", pady=6)
        ttk.Radiobutton(card, text=self.t("m_qwen38"), variable=self.var_model_choice, value="qwen38_27b").pack(anchor="w", pady=6)
        ttk.Radiobutton(card, text=self.t("m_local"), variable=self.var_model_choice, value="local").pack(anchor="w", pady=6)

        extra = ttk.Frame(self.body, padding=(0, 12, 0, 0))
        extra.pack(fill="x")
        ttk.Label(extra, text=self.t("gguf_lbl")).grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(extra, textvariable=self.var_local_gguf, width=52).grid(row=0, column=1, padx=8, pady=4, sticky="ew")
        ttk.Button(extra, text=self.t("browse"), style="Sec.TButton", command=lambda: self._browse_gguf(self.var_local_gguf)).grid(row=0, column=2, pady=4)

        ttk.Label(extra, text=self.t("mmproj_lbl")).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(extra, textvariable=self.var_local_mmproj, width=52).grid(row=1, column=1, padx=8, pady=4, sticky="ew")
        ttk.Button(extra, text=self.t("browse"), style="Sec.TButton", command=lambda: self._browse_gguf(self.var_local_mmproj)).grid(row=1, column=2, pady=4)
        extra.columnconfigure(1, weight=1)

    def _render_step4(self) -> None:
        ttk.Label(self.body, text=self.t("step4_title"), font=("Segoe UI", 13, "bold"), foreground="#f8fafc").pack(anchor="w")
        ttk.Label(self.body, text=self.t("step4_desc"), foreground="#cbd5e1").pack(anchor="w", pady=(4, 10))

        card1 = ttk.Frame(self.body, style="Card.TFrame", padding=12)
        card1.pack(fill="x", pady=(0, 8))
        ttk.Label(card1, text=self.t("storage_lbl"), style="Card.TLabel", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Radiobutton(card1, text=self.t("st_local"), variable=self.var_storage, value="local").pack(anchor="w", pady=2)
        ttk.Radiobutton(card1, text=self.t("st_qdrant"), variable=self.var_storage, value="qdrant").pack(anchor="w", pady=2)
        ttk.Radiobutton(card1, text=self.t("st_pg"), variable=self.var_storage, value="postgres").pack(anchor="w", pady=2)

        card2 = ttk.Frame(self.body, style="Card.TFrame", padding=12)
        card2.pack(fill="x", pady=(0, 8))
        ttk.Label(card2, text=self.t("embed_lbl"), style="Card.TLabel", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Radiobutton(card2, text=self.t("emb_minilm"), variable=self.var_embed, value="minilm").pack(anchor="w", pady=2)
        ttk.Radiobutton(card2, text=self.t("emb_e5"), variable=self.var_embed, value="e5").pack(anchor="w", pady=2)

        ws = ttk.Frame(self.body, padding=(0, 4, 0, 0))
        ws.pack(fill="x")
        ttk.Label(ws, text=self.t("ws_lbl")).grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(ws, textvariable=self.var_workspace, width=48).grid(row=0, column=1, padx=8, pady=3, sticky="ew")
        ttk.Button(ws, text=self.t("browse"), style="Sec.TButton", command=self._browse_ws).grid(row=0, column=2, pady=3)
        ws.columnconfigure(1, weight=1)

    def _render_step5(self) -> None:
        ttk.Label(self.body, text=self.t("step5_title"), font=("Segoe UI", 13, "bold"), foreground="#f8fafc").pack(anchor="w")
        self.lbl_status = ttk.Label(self.body, text=self.t("step5_desc"), foreground="#cbd5e1")
        self.lbl_status.pack(anchor="w", pady=(4, 8))

        ttk.Checkbutton(self.body, text=self.t("skip_dl"), variable=self.var_skip_dl).pack(anchor="w", pady=(0, 8))

        self.progress = ttk.Progressbar(self.body, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 8))

        self.log_box = tk.Text(
            self.body,
            bg="#020617",
            fg="#e2e8f0",
            font=("Consolas", 9),
            height=13,
            relief="flat",
            padx=10,
            pady=8,
        )
        self.log_box.pack(fill="both", expand=True)
        self._append_log(
            f"Summary:\n"
            f"  LLM Mode  : {self.var_mode.get()}\n"
            f"  Model     : {self.var_model_choice.get() if self.var_mode.get() != 'external' else self.var_ext_model.get()}\n"
            f"  Storage   : {self.var_storage.get()}\n"
            f"  Embedding : {self.var_embed.get()}\n"
            f"  Workspace : {self.var_workspace.get()}\n"
        )

    def _browse_llama(self) -> None:
        path = filedialog.askopenfilename(title="Select llama-server", filetypes=[("Executable", "*.exe"), ("All", "*.*")])
        if path:
            self.var_llama_bin.set(path)

    def _browse_gguf(self, target: tk.StringVar) -> None:
        path = filedialog.askopenfilename(title="Select GGUF file", filetypes=[("GGUF model", "*.gguf"), ("All", "*.*")])
        if path:
            target.set(path)

    def _browse_ws(self) -> None:
        path = filedialog.askdirectory(title="Select Workspace Directory")
        if path:
            self.var_workspace.set(path)

    def _append_log(self, text: str) -> None:
        if hasattr(self, "log_box") and self.log_box.winfo_exists():
            self.log_box.insert("end", text)
            self.log_box.see("end")

    def _on_back(self) -> None:
        if self.step > 0 and not self.installing:
            self.step -= 1
            self._render_step()

    def _on_next(self) -> None:
        if self.step < 4:
            self.step += 1
            self._render_step()
            return

        if self.install_done:
            self._launch_app()
            return

        self._start_install()

    def _start_install(self) -> None:
        self.installing = True
        self.btn_back.config(state="disabled")
        self.btn_next.config(state="disabled")
        self.lbl_status.config(text=self.t("installing"), foreground="#38bdf8")
        self.progress.start(12)
        self._append_log("\n--- Starting installation ---\n")

        worker = threading.Thread(target=self._run_install_worker, daemon=True)
        worker.start()
        self.after(120, self._poll_logs)

    def _poll_logs(self) -> None:
        while True:
            try:
                chunk = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(chunk)
        if self.installing:
            self.after(120, self._poll_logs)

    def _run_install_worker(self) -> None:
        old_out, old_err = sys.stdout, sys.stderr
        writer = _QueueWriter(self.log_queue)
        sys.stdout = writer  # type: ignore[assignment]
        sys.stderr = writer  # type: ignore[assignment]
        ok = False
        try:
            cfg = Settings()
            mode = self.var_mode.get()
            skip_dl = bool(self.var_skip_dl.get())

            if mode in ("managed", "custom_llama"):
                if mode == "managed":
                    llama_bin = install_llama_cpp(self.hw, dry_run=skip_dl)
                else:
                    llama_bin = Path(self.var_llama_bin.get().strip()).expanduser()

                m_choice = self.var_model_choice.get()
                if m_choice in MODEL_PRESETS:
                    preset = get_model_preset(m_choice)
                    gguf_path, mmproj_path = download_hf_models(
                        repo_id=preset.hf_repo,
                        model_files=preset.gguf_files,
                        mmproj_file=preset.mmproj_file,
                        subdir=preset.subdir,
                        approx_gb=preset.approx_download_gb,
                        dry_run=skip_dl,
                    )
                    cfg.llm_model = preset.llm_model_id
                else:
                    gguf_path = Path(self.var_local_gguf.get().strip()).expanduser()
                    mm_raw = self.var_local_mmproj.get().strip()
                    mmproj_path = Path(mm_raw).expanduser() if mm_raw else Path("")
                    cfg.llm_model = gguf_path.stem or "local-qwen"

                cfg.managed_llama = True
                cfg.llama_server_bin = str(llama_bin)
                cfg.gguf_model_path = str(gguf_path)
                cfg.mmproj_model_path = str(mmproj_path) if str(mmproj_path).strip() else ""
                cfg.llm_base_url = f"http://127.0.0.1:{cfg.llama_port}/v1"
                cfg.llm_api_key = "local"
            else:
                cfg.managed_llama = False
                cfg.llm_base_url = self.var_ext_url.get().strip() or "http://localhost:1234/v1"
                if self.var_ext_model.get().strip():
                    cfg.llm_model = self.var_ext_model.get().strip()

            storage = self.var_storage.get()
            if storage == "local":
                cfg.db_backend = "sqlite"
                cfg.vector_backend = "usearch"
            elif storage == "qdrant":
                cfg.db_backend = "sqlite"
                cfg.vector_backend = "qdrant"
                cfg.qdrant_url = self.var_qdrant_url.get().strip() or cfg.qdrant_url
            else:
                cfg.db_backend = "postgres"
                cfg.vector_backend = "qdrant"
                cfg.postgres_dsn = self.var_pg_dsn.get().strip() or cfg.postgres_dsn
                cfg.qdrant_url = self.var_qdrant_url.get().strip() or cfg.qdrant_url

            cfg.embed_backend = "fastembed"
            cfg.embed_model = (
                "intfloat/multilingual-e5-large"
                if self.var_embed.get() == "e5"
                else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
            ws_dir = Path(self.var_workspace.get().strip() or str((PROJECT_ROOT / "work").resolve())).expanduser().resolve()
            ws_dir.mkdir(parents=True, exist_ok=True)
            cfg.workspace_dir = ws_dir

            env_path = PROJECT_ROOT / ".env"
            cfg.save_to_env(env_path)
            print(f"\n[OK] Configuration saved to {env_path}")
            ok = True
        except Exception as exc:
            print(f"\n[ERROR] {exc}")
        finally:
            sys.stdout = old_out
            sys.stderr = old_err
            self.after(0, lambda: self._on_install_finished(ok))

    def _on_install_finished(self, ok: bool) -> None:
        self.installing = False
        self.progress.stop()
        self._poll_logs()
        if ok:
            self.install_done = True
            self.lbl_status.config(text="✅  " + self.t("done_ok"), foreground="#34d399")
            self.btn_next.config(text=self.t("launch"), state="normal")
            self.btn_cancel.config(text=self.t("close"))
        else:
            self.lbl_status.config(text="❌  " + self.t("done_err"), foreground="#f87171")
            self.btn_back.config(state="normal")
            self.btn_next.config(state="normal")

    def _launch_app(self) -> None:
        try:
            start_bat = PROJECT_ROOT / "start.bat"
            if os.name == "nt" and start_bat.exists():
                subprocess.Popen(
                    ["cmd", "/c", "start", "", str(start_bat)],
                    cwd=str(PROJECT_ROOT),
                )
            else:
                subprocess.Popen([sys.executable, str(PROJECT_ROOT / "scripts" / "launcher.py")], cwd=str(PROJECT_ROOT))
            webbrowser.open("http://127.0.0.1:8765")
        except Exception as exc:
            messagebox.showerror("Launch Error", str(exc))
        self.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="PrelimutensAIWorks GUI Setup Wizard")
    parser.add_argument("--lang", choices=["en", "hu"], default="en")
    args = parser.parse_args()
    app = SetupWizardApp(lang=args.lang)
    app.mainloop()


if __name__ == "__main__":
    main()
