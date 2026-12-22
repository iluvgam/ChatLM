"""Hardware detection and the precision/mixed-precision choices that follow from it."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

import torch


@dataclass
class Hardware:
    gpus: int
    names: list[str]
    vram_gb: float
    bf16: bool
    cpus: int
    ram_gb: float

    @property
    def precision(self) -> str:
        """'bf16', 'fp16' or 'no' — the flag to pass to Trainer arguments."""
        if self.gpus == 0:
            return "no"
        return "bf16" if self.bf16 else "fp16"

    @property
    def dtype(self):
        return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision, torch.float32)

    def describe(self) -> str:
        if self.gpus:
            gpu = f"{self.gpus}x {', '.join(sorted(set(self.names)))} ({self.vram_gb:.0f} GB each)"
        else:
            gpu = "no GPU (CPU only)"
        return (f"{gpu} | precision {self.precision} | {self.cpus} CPUs | {self.ram_gb:.0f} GB RAM")

    def trainer_precision_kwargs(self) -> dict:
        return {"bf16": self.precision == "bf16", "fp16": self.precision == "fp16"}


def _ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:  # noqa: BLE001 - informational only
        return 0.0


def _from_nvidia_smi() -> list[dict] | None:
    """GPU facts from nvidia-smi, which, unlike torch, leaves the calling process off the GPUs:
    a CUDA context here would sit on the first GPU for the whole session while training runs on it."""
    for query in ("name,memory.total,compute_cap", "name,memory.total"):  # older drivers lack compute_cap
        try:
            listing = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=30).stdout
            rows = []
            for line in listing.strip().splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) < 2:
                    continue
                cap = parts[2] if len(parts) > 2 else ""
                rows.append({"name": parts[0], "bytes": float(parts[1].split()[0]) * 2**20,
                             "cap": float(cap) if cap.replace(".", "").isdigit() else 0.0})
            if rows:
                return rows
        except Exception:  # noqa: BLE001 - informational only
            continue
    return None


def _has_bf16(cap: float, name: str) -> bool:
    """bfloat16 is native from Ampere on; older cards named below are the common exceptions."""
    if cap:
        return cap >= 8
    return not any(tag in name.upper() for tag in ("T4", "V100", "P100", "P40", "P4", "K80", "M60", "GTX", "RTX 20"))


def detect() -> Hardware:
    gpus = torch.cuda.device_count()  # counts the GPUs without initialising CUDA
    names, vram, bf16 = [], 0.0, False
    rows = _from_nvidia_smi() if gpus else None
    if rows and len(rows) != gpus:
        rows = None
    if rows:
        names = [row["name"] for row in rows]
        vram = rows[0]["bytes"] / 1e9
        bf16 = _has_bf16(rows[0]["cap"], rows[0]["name"])
    elif gpus:
        for i in range(gpus):
            names.append(torch.cuda.get_device_name(i))
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1e9
        bf16 = getattr(props, "major", 0) >= 8
    return Hardware(gpus=gpus, names=names, vram_gb=vram, bf16=bf16,
                    cpus=os.cpu_count() or 1, ram_gb=_ram_gb())
