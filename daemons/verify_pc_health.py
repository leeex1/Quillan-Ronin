#!/usr/bin/env python3
"""One-shot whole-PC health verifier for the maintenance daemon team.

Combines:
  - daemon team verifier
  - OpenCode queue verifier
  - CPU / RAM / disk thresholds
  - Core 0 reservation and shell-lane policy
  - key MCP facade config presence
  - network TCP/HTTP probes
  - daemon log error scan

Read-only. Writes only a JSON report to memory.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(r"F:\02_QUILLAN")
DAEMONS = ROOT / "daemons"
MEM = ROOT / "07 - Memory & LanceDB"
REPORT = MEM / "pc_health_report.json"
DAEMON_VERIFIER = DAEMONS / "verify_daemon_team.py"
QUEUE_VERIFIER = DAEMONS / "verify_opencode_queue.py"
OPENCODE_CONFIG = Path(r"C:\Users\Admin\.config\opencode\opencode.jsonc")

CPU_MAX_PCT = 85.0
RAM_MIN_FREE_GB = 3.0
DISK_MIN_FREE_GB = 2.0
NET_TIMEOUT_SEC = 4.0

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]


def run_json_verifier(path: Path) -> dict[str, Any]:
    try:
        cp = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        text = cp.stdout.strip()
        start = text.find("{")
        end = text.rfind("}")
        data = json.loads(text[start : end + 1]) if start >= 0 and end > start else {}
        return {
            "exit": cp.returncode,
            "ok": cp.returncode == 0 and bool(data.get("ok")),
            "data": data,
            "stderr_tail": cp.stderr.strip()[-500:],
        }
    except Exception as exc:
        return {"exit": -1, "ok": False, "error": str(exc)[:300]}


def tail_lines(path: Path, count: int = 200) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:]
    except Exception:
        return []


def tcp_probe(host: str, port: int) -> dict[str, Any]:
    try:
        with socket.create_connection((host, port), timeout=NET_TIMEOUT_SEC):
            return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


def http_probe(url: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=NET_TIMEOUT_SEC) as r:
            return {"ok": True, "status": getattr(r, "status", None)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


def main() -> int:
    failures: list[str] = []
    checks: dict[str, Any] = {}

    daemon = run_json_verifier(DAEMON_VERIFIER)
    checks["daemon_team"] = daemon
    if not daemon.get("ok"):
        failures.append("daemon_team verifier failed")

    queue = run_json_verifier(QUEUE_VERIFIER)
    checks["opencode_queue"] = queue
    if not queue.get("ok"):
        failures.append("opencode queue verifier failed")

    if psutil is None:
        checks["host"] = {"ok": False, "error": "psutil unavailable"}
        failures.append("psutil unavailable")
    else:
        cpu = float(psutil.cpu_percent(interval=0.5))
        vm = psutil.virtual_memory()
        ram_free_gb = round(vm.available / (1024**3), 2)
        disks: dict[str, Any] = {}
        for drive in ("C:", "E:", "F:"):
            try:
                du = psutil.disk_usage(drive)
                free_gb = round(du.free / (1024**3), 2)
                disks[drive] = {"free_gb": free_gb, "ok": free_gb >= DISK_MIN_FREE_GB}
                if free_gb < DISK_MIN_FREE_GB:
                    failures.append(
                        f"disk {drive} free {free_gb}GB below {DISK_MIN_FREE_GB}GB"
                    )
            except Exception as exc:
                disks[drive] = {"ok": False, "error": str(exc)[:200]}
                failures.append(f"disk {drive} probe failed")
        host_ok = cpu <= CPU_MAX_PCT and ram_free_gb >= RAM_MIN_FREE_GB
        if cpu > CPU_MAX_PCT:
            failures.append(f"cpu load {cpu}% above {CPU_MAX_PCT}%")
        if ram_free_gb < RAM_MIN_FREE_GB:
            failures.append(f"ram free {ram_free_gb}GB below {RAM_MIN_FREE_GB}GB")
        checks["host"] = {
            "ok": host_ok,
            "cpu_pct": round(cpu, 2),
            "ram_free_gb": ram_free_gb,
            "disks": disks,
        }

    net: dict[str, Any] = {}
    for host, port in (("google.com", 443), ("github.com", 443)):
        result = tcp_probe(host, port)
        net[f"tcp_{host}_{port}"] = result
        if not result.get("ok"):
            failures.append(f"tcp {host}:{port} failed")
    for url in ("https://www.google.com", "https://api.github.com"):
        result = http_probe(url)
        net[f"http_{url}"] = result
        if not result.get("ok"):
            failures.append(f"http {url} failed")
    checks["network"] = net

    try:
        cfg_text = OPENCODE_CONFIG.read_text(encoding="utf-8")
        facades = {
            name: name in cfg_text
            for name in ("QuillanCortex", "QuillanArchive", "QuillanSensory")
        }
        checks["mcp_facade_config"] = facades
        if not all(facades.values()):
            failures.append(
                "opencode config missing one or more consolidated MCP facades"
            )
    except Exception as exc:
        checks["mcp_facade_config"] = {"ok": False, "error": str(exc)[:200]}
        failures.append("opencode config unreadable")

    log_scan: dict[str, Any] = {}
    bad_markers = ("CYCLE_ERROR", "AUTO-HEAL failed", "Traceback", "ERROR:")
    for name, path in (
        ("fleet", DAEMONS / "fleet_maintenance.log"),
        ("supervisor", MEM / "supervisor_journal.log"),
        (
            "autoboost",
            ROOT
            / "09 - Projects"
            / "projects"
            / "testing"
            / "Validation-test-kit"
            / "backend"
            / "governor_cpu.log",
        ),
    ):
        lines = tail_lines(path, 200)
        hits = [line for line in lines if any(marker in line for marker in bad_markers)]
        log_scan[name] = {"ok": not hits, "error_hits": hits[-10:]}
        if hits:
            failures.append(f"{name} log contains error markers")
    checks["log_scan"] = log_scan

    report = {
        "ok": not failures,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": {
            "cpu_max_pct": CPU_MAX_PCT,
            "ram_min_free_gb": RAM_MIN_FREE_GB,
            "disk_min_free_gb": DISK_MIN_FREE_GB,
            "net_timeout_sec": NET_TIMEOUT_SEC,
        },
        "failures": failures,
        "checks": checks,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
