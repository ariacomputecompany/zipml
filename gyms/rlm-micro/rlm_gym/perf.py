from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PerfSnapshot:
    captured_at_s: float
    tools: dict[str, str | None]
    rocm_smi: str | None
    amd_smi: str | None
    profile_request: str
    profile_applied: bool
    profile_error: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "captured_at_s": self.captured_at_s,
            "tools": self.tools,
            "rocm_smi": self.rocm_smi,
            "amd_smi": self.amd_smi,
            "profile_request": self.profile_request,
            "profile_applied": self.profile_applied,
            "profile_error": self.profile_error,
        }


def capture_perf_snapshot(profile: str = "observe") -> PerfSnapshot:
    tools = {
        "rocm-smi": shutil.which("rocm-smi"),
        "amd-smi": shutil.which("amd-smi"),
        "rocminfo": shutil.which("rocminfo"),
    }
    profile_applied = False
    profile_error: str | None = None

    if profile == "high" and tools["rocm-smi"]:
        try:
            subprocess.run(
                [tools["rocm-smi"], "--setperflevel", "high"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=15,
            )
            profile_applied = True
        except (subprocess.SubprocessError, OSError) as exc:
            profile_error = str(exc)

    return PerfSnapshot(
        captured_at_s=time.time(),
        tools=tools,
        rocm_smi=_run_capture([tools["rocm-smi"], "--showuse", "--showmemuse", "--showclocks"])
        if tools["rocm-smi"]
        else None,
        amd_smi=_run_capture([tools["amd-smi"], "static", "--gpu", "0"])
        if tools["amd-smi"]
        else None,
        profile_request=profile,
        profile_applied=profile_applied,
        profile_error=profile_error,
    )


def append_telemetry(path: Path, event: str, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, **payload}, sort_keys=True) + "\n")


def _run_capture(argv: list[str | None]) -> str | None:
    command = [part for part in argv if part]
    if not command:
        return None
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return f"capture_failed: {exc}"
    return completed.stdout[-12000:]
