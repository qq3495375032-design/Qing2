"""Windows hardware & local VLM readiness probe (v0.2 Revision 3)."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GPUInfo:
    name: str
    vram_total_mib: int
    vram_free_mib: int
    vram_used_mib: int
    driver_version: str


@dataclass(frozen=True)
class HardwareProbeReport:
    os_platform: str
    python_version: str
    cpu_name: str
    cpu_logical_cores: int
    ram_total_mib: int
    ram_available_mib: int
    gpus: list[GPUInfo] = field(default_factory=list)
    tools: dict[str, bool] = field(default_factory=dict)
    python_backends: dict[str, bool] = field(default_factory=dict)
    feasibility_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


def _query_windows_ram_mib() -> tuple[int, int]:
    if sys.platform != "win32":
        return 0, 0
    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return int(stat.ullTotalPhys // (1024 * 1024)), int(stat.ullAvailPhys // (1024 * 1024))
    return 0, 0


def _query_nvidia_gpus() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except Exception:
        return []

    gpus: list[GPUInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            gpus.append(
                GPUInfo(
                    name=parts[0],
                    vram_total_mib=int(float(parts[1])),
                    vram_free_mib=int(float(parts[2])),
                    vram_used_mib=int(float(parts[3])),
                    driver_version=parts[4],
                )
            )
    return gpus


def run_hardware_probe() -> HardwareProbeReport:
    ram_total, ram_avail = _query_windows_ram_mib()
    gpus = _query_nvidia_gpus()
    tools = {
        name: shutil.which(name) is not None
        for name in ("nvidia-smi", "ffmpeg", "ollama", "llama-server", "git", "gh")
    }
    py_backends = {
        mod: importlib.util.find_spec(mod) is not None
        for mod in ("cv2", "torch", "onnxruntime", "tkinter")
    }

    notes: list[str] = []
    if not gpus:
        notes.append("No NVIDIA GPU detected via nvidia-smi; local VLM acceleration unavailable.")
    else:
        top = gpus[0]
        if top.vram_total_mib <= 8500:
            notes.append(
                f"Primary GPU ({top.name}, {top.vram_total_mib} MiB total / {top.vram_free_mib} MiB free) "
                "is suitable for testing 2B-4B 4-bit quantized VLMs offline; 7B+ VLMs risk spilling into RAM."
            )
        else:
            notes.append(
                f"Primary GPU ({top.name}, {top.vram_total_mib} MiB total / {top.vram_free_mib} MiB free) "
                "has headroom for 4B-7B quantized VLM candidates."
            )

    if ram_total > 0 and ram_avail < 5000:
        notes.append(
            f"Available system RAM is currently tight ({ram_avail} MiB free of {ram_total} MiB total); "
            "run local VLM evaluation offline with games/heavy apps closed."
        )

    if not (tools["ollama"] or tools["llama-server"]):
        notes.append("No local VLM runtime (ollama / llama-server) installed yet.")
    if not (tools["ffmpeg"] or py_backends["cv2"]):
        notes.append("Neither ffmpeg nor opencv-python-headless (cv2) is installed for raw MP4 decoding.")

    return HardwareProbeReport(
        os_platform=platform.platform(),
        python_version=sys.version.split()[0],
        cpu_name=platform.processor() or "unknown",
        cpu_logical_cores=os.cpu_count() or 0,
        ram_total_mib=ram_total,
        ram_available_mib=ram_avail,
        gpus=gpus,
        tools=tools,
        python_backends=py_backends,
        feasibility_notes=notes,
    )


def save_hardware_probe(out_path: str | Path) -> HardwareProbeReport:
    report = run_hardware_probe()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return report
