from __future__ import annotations

import ctypes
from datetime import datetime
import getpass
import json
import locale
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
from typing import Any

ENV_PROFILE_FILENAME = "env_profile.json"

_HU_DAYS = {
    0: "hétfő",
    1: "kedd",
    2: "szerda",
    3: "csütörtök",
    4: "péntek",
    5: "szombat",
    6: "vasárnap",
}


def _detect_ram_gb() -> float:
    try:
        if os.name == "nt":
            class _MEM(ctypes.Structure):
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

            st = _MEM()
            st.dwLength = ctypes.sizeof(_MEM)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return round(st.ullTotalPhys / (1024**3), 1)
        elif Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024**2), 1)
    except Exception:
        pass
    return 0.0


def _detect_gpu_summary() -> str:
    if not shutil.which("nvidia-smi"):
        return ""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpus: list[str] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        gb = round(float(parts[1]) / 1024.0, 1)
                        gpus.append(f"{parts[0]} ({gb} GB VRAM)")
                    except ValueError:
                        gpus.append(parts[0])
            return ", ".join(gpus)
    except Exception:
        pass
    return ""


def _detect_local_region() -> str:
    """Infer user's country/region locally from OS locale & timezone (0 external network calls)."""
    loc_name = ""
    try:
        loc_tuple = locale.getlocale()
        if loc_tuple and loc_tuple[0]:
            loc_name = str(loc_tuple[0])
    except Exception:
        pass

    tz_name = datetime.now().astimezone().tzname() or ""
    if os.name == "nt":
        try:
            # Windows GetUserDefaultGeoName returns ISO-3166 country code (e.g. "HU", "US", "DE")
            buf = ctypes.create_unicode_buffer(16)
            if ctypes.windll.kernel32.GetUserDefaultGeoName(buf, len(buf)) > 0 and buf.value:
                geo = buf.value.strip()
                if geo == "HU":
                    return f"Hungary ({tz_name})" if tz_name else "Hungary"
                return f"{geo} ({tz_name})" if tz_name else geo
        except Exception:
            pass

    if "hungar" in loc_name.lower() or loc_name.lower().startswith("hu"):
        return f"Hungary ({tz_name})" if tz_name else "Hungary"
    if loc_name:
        return f"{loc_name} ({tz_name})" if tz_name else loc_name
    return tz_name or "Local"


def _detect_installed_tools() -> list[str]:
    candidates = ("python", "uv", "node", "npm", "git", "dotnet", "cargo", "go", "php", "docker")
    return [tool for tool in candidates if shutil.which(tool)]


def collect_machine_profile(workspace_dir: Path) -> dict[str, Any]:
    """Collect static local machine & developer environment facts (fast, 100% local)."""
    now_local = datetime.now().astimezone()
    return {
        "hostname": socket.gethostname(),
        "username": getpass.getuser(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "region": _detect_local_region(),
        "timezone": f"{now_local.tzname() or 'Local'} (UTC{now_local.strftime('%z')[:3]}:{now_local.strftime('%z')[3:]})",
        "cpu_cores": os.cpu_count() or 0,
        "ram_gb": _detect_ram_gb(),
        "gpu": _detect_gpu_summary(),
        "tools": _detect_installed_tools(),
        "workspace_dir": str(workspace_dir.resolve()),
        "updated_at": now_local.isoformat(timespec="seconds"),
    }


def load_or_refresh_env_profile(index_dir: Path, workspace_dir: Path, force: bool = False) -> dict[str, Any]:
    """
    Persist machine & environment metadata in hidden `<workspace>/.qwen_ide_index/env_profile.json`
    (invisible in the UI file list, preserved across restarts, user-editable for custom location/notes).
    """
    profile_path = Path(index_dir) / ENV_PROFILE_FILENAME
    existing: dict[str, Any] = {}
    if profile_path.exists():
        try:
            existing = json.loads(profile_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    # Reuse cached hardware/tools profile if same host & workspace (avoids re-running nvidia-smi every turn)
    if (
        not force
        and existing
        and existing.get("hostname") == socket.gethostname()
        and existing.get("workspace_dir") == str(workspace_dir.resolve())
        and existing.get("tools") is not None
    ):
        return existing

    fresh = collect_machine_profile(workspace_dir)
    # Preserve any custom user fields (e.g. "city", "notes") if present in env_profile.json
    for k, v in existing.items():
        if k not in fresh:
            fresh[k] = v

    try:
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(json.dumps(fresh, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return fresh


def format_static_env_block(profile: dict[str, Any]) -> str:
    """KV-cache-friendly static machine & location block (byte-identical across turns)."""
    lines = [
        "## Local Environment",
        f"- Machine: {profile.get('hostname', 'unknown')} (user: {profile.get('username', 'unknown')})",
        f"- OS: {profile.get('os', platform.system())}",
        f"- Location / Region: {profile.get('city') + ', ' if profile.get('city') else ''}{profile.get('region', 'Local')} | Timezone: {profile.get('timezone', 'Local')}",
    ]
    hw_parts: list[str] = []
    if profile.get("cpu_cores"):
        hw_parts.append(f"{profile['cpu_cores']} CPU cores")
    if profile.get("ram_gb"):
        hw_parts.append(f"{profile['ram_gb']} GB RAM")
    if profile.get("gpu"):
        hw_parts.append(f"GPU: {profile['gpu']}")
    if hw_parts:
        lines.append(f"- Hardware: {' | '.join(hw_parts)}")
    if profile.get("tools"):
        lines.append(f"- Installed CLI tools: {', '.join(profile['tools'])}")
    ws_abs = profile.get("workspace_dir", "")
    if ws_abs:
        lines.append(f"- Workspace Root (absolute path): `{ws_abs}`")
        lines.append(
            f"- All relative project/document paths are inside `{ws_abs}`. "
            f"Use OS-appropriate commands and exact paths."
        )
    if profile.get("notes"):
        lines.append(f"- User Environment Notes: {profile['notes']}")
    return "\n".join(lines)


def format_live_time_line() -> str:
    """Live local date & time line (placed in user prompt so it never invalidates static KV-cache)."""
    now = datetime.now().astimezone()
    en_day = now.strftime("%A")
    hu_day = _HU_DAYS.get(now.weekday(), en_day)
    tz_off = now.strftime("%z")
    tz_fmt = f"UTC{tz_off[:3]}:{tz_off[3:]}" if len(tz_off) == 5 else (now.tzname() or "Local")
    return f"Current local date & time: {now.strftime('%Y-%m-%d %H:%M')} ({en_day} / {hu_day}, {tz_fmt})"


def detect_default_country(profile: dict[str, Any] | None) -> str:
    """Return 2-letter ISO-3166 country code inferred from env_profile (defaults to 'HU' / 'US')."""
    if not profile:
        return "US"
    region = str(profile.get("region") or "").strip()
    low = region.lower()
    if "hungar" in low or low.startswith("hu"):
        return "HU"
    token = region.split("(")[0].strip().upper()
    if len(token) == 2 and token.isalpha():
        return token
    return "US"
