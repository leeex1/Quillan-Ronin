#!/usr/bin/env python3
"""One-shot verification for the PC maintenance daemon team.

Checks:
  - exactly one governor, fleet, autoboost, and supervisor process
  - fresh heartbeat/state files
  - fresh high-frequency heartbeat journal evidence for governor/fleet
  - supervisor self-heal registry covers all three maintenance daemons
  - Core 0 remains reserved in affinity policy
  - daemon scripts compile
  - supervised daemon priority/affinity hardening
  - no Zombie/Dead/Stopped maintenance daemon processes
  - no stale duplicate maintenance daemon processes

This script is read-only. It writes only a JSON report to memory.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

ROOT = Path(r"F:\02_QUILLAN")
DAEMONS = ROOT / "daemons"
MEM = ROOT / "07 - Memory & LanceDB"
BACKEND = ROOT / r"09 - Projects\projects\testing\Validation-test-kit\backend"
REPORT = MEM / "daemon_team_verify_report.json"

TARGETS = {
    "governor": {
        "needle": "quillan_governor_daemon.py",
        "script": DAEMONS / "quillan_governor_daemon.py",
        "state": MEM / "governor_state.json",
        "state_key": "timestamp",
        "max_age_sec": 90.0,
        "heartbeat": MEM / "governor_state.json",
        "heartbeat_key": "timestamp",
        "heartbeat_max_age_sec": 90.0,
    },
    "fleet": {
        "needle": "quillan_fleet_maintenance.py",
        "script": DAEMONS / "quillan_fleet_maintenance.py",
        "state": DAEMONS / "fleet_maintenance_state.json",
        "state_key": "last_cycle",
        "max_age_sec": 90.0,
        "heartbeat": DAEMONS / "fleet_maintenance.log",
        "heartbeat_marker": "HEARTBEAT",
        "heartbeat_max_age_sec": 90.0,
    },
    "autoboost": {
        "needle": "quillan_autoboost_daemon.py",
        "script": BACKEND / "quillan_autoboost_daemon.py",
        "state": BACKEND / "tier_state.json",
        "state_key": "ts",
        "max_age_sec": 180.0,
        "heartbeat": BACKEND / "tier_state.json",
        "heartbeat_key": "ts",
        "heartbeat_max_age_sec": 180.0,
    },
}

SUPERVISOR = {
    "needle": "quillan_daemon_supervisor.py",
    "script": DAEMONS / "quillan_daemon_supervisor.py",
    "heartbeat": MEM / "daemons_registry.json",
    "heartbeat_key": "timestamp",
    "heartbeat_max_age_sec": 90.0,
}


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def matching_processes(needle: str) -> list[dict[str, Any]]:
    if psutil is None:
        return []
    out: list[dict[str, Any]] = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "status"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
            name = (p.info.get("name") or "").lower()
            if needle in cmd and "python" in name:
                out.append(
                    {
                        "pid": p.info.get("pid"),
                        "name": name,
                        "cmd": cmd,
                        "status": p.info.get("status"),
                    }
                )
        except Exception:
            continue
    return out


def worker_cores() -> list[int]:
    n = psutil.cpu_count() if psutil is not None else 4
    return list(range(1, n)) if n and n > 1 else [0]


def process_hardening(pid: int) -> dict[str, Any]:
    if psutil is None:
        return {"checked": False, "reason": "psutil unavailable"}
    try:
        p = psutil.Process(pid)
        aff = sorted(p.cpu_affinity()) if hasattr(p, "cpu_affinity") else []
        nice = p.nice() if hasattr(p, "nice") else None
        expected = set(worker_cores())
        below = getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", None)
        return {
            "checked": True,
            "pid": pid,
            "priority": nice,
            "priority_ok": below is None or nice == below,
            "affinity": aff,
            "affinity_ok": bool(aff) and set(aff).issubset(expected) and 0 not in aff,
            "status": p.status(),
        }
    except Exception as exc:
        return {"checked": False, "error": str(exc)[:200]}


def file_age_sec(path: Path) -> float | None:
    try:
        return round(time.time() - path.stat().st_mtime, 2)
    except Exception:
        return None


def log_freshness(path: Path, marker: str, max_age_sec: float) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        matches = [line for line in lines if marker in line]
        if not matches:
            return {"ok": False, "error": f"marker {marker!r} absent"}
        last = matches[-1]
        ts = last[:19]
        parsed = time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))
        age = round(time.time() - parsed, 2)
        return {
            "ok": 0.0 <= age <= max_age_sec,
            "age_sec": age,
            "last_line": last[:500],
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


def main() -> int:
    checks: dict[str, Any] = {}
    failures: list[str] = []

    for name, cfg in TARGETS.items():
        procs = matching_processes(cfg["needle"])
        live = [
            p
            for p in procs
            if str(p.get("status", "")).lower()
            not in {"zombie", "dead", "stopped", "traced", "orphan"}
        ]
        item: dict[str, Any] = {
            "process_count": len(procs),
            "live_process_count": len(live),
            "processes": procs,
        }
        if len(procs) != 1:
            failures.append(f"{name}: expected 1 process, found {len(procs)}")
        if len(live) != 1:
            failures.append(f"{name}: expected 1 live process, found {len(live)}")

        hardening = (
            process_hardening(int(live[0]["pid"]))
            if live
            else {
                "checked": False,
                "error": "no live process",
            }
        )
        item["hardening"] = hardening
        if hardening.get("checked") and not hardening.get("priority_ok", False):
            failures.append(f"{name}: priority not BelowNormal")
        if hardening.get("checked") and not hardening.get("affinity_ok", False):
            failures.append(f"{name}: affinity includes Core 0 or exceeds worker cores")

        state = read_json(cfg["state"])
        ts_raw = state.get(cfg["state_key"], 0.0)
        try:
            age = round(time.time() - float(ts_raw), 2)
        except Exception:
            age = 1e9
        item["state_age_sec"] = age
        item["state_ok"] = 0.0 <= age <= cfg["max_age_sec"]
        if not item["state_ok"]:
            failures.append(f"{name}: state stale age={age}s")

        heartbeat_path = cfg["heartbeat"]
        if "heartbeat_marker" in cfg:
            hb = log_freshness(
                heartbeat_path,
                cfg["heartbeat_marker"],
                float(cfg["heartbeat_max_age_sec"]),
            )
        else:
            hb_state = read_json(heartbeat_path)
            try:
                hb_age = round(
                    time.time() - float(hb_state.get(cfg["heartbeat_key"], 0.0)), 2
                )
                hb = {
                    "ok": 0.0 <= hb_age <= float(cfg["heartbeat_max_age_sec"]),
                    "age_sec": hb_age,
                }
            except Exception:
                hb = {"ok": False, "error": "heartbeat timestamp unreadable"}
        item["heartbeat"] = hb
        if not hb.get("ok"):
            failures.append(f"{name}: live heartbeat stale or absent")

        try:
            compile(
                cfg["script"].read_text(encoding="utf-8"), str(cfg["script"]), "exec"
            )
            item["compile_ok"] = True
        except Exception as exc:
            item["compile_ok"] = False
            item["compile_error"] = str(exc)[:300]
            failures.append(f"{name}: compile failed")
        checks[name] = item

    sup_procs = matching_processes(SUPERVISOR["needle"])
    sup_live = [
        p
        for p in sup_procs
        if str(p.get("status", "")).lower()
        not in {"zombie", "dead", "stopped", "traced", "orphan"}
    ]
    sup_reg = read_json(SUPERVISOR["heartbeat"])
    try:
        sup_age = round(
            time.time() - float(sup_reg.get(SUPERVISOR["heartbeat_key"], 0.0)), 2
        )
        sup_hb_ok = 0.0 <= sup_age <= SUPERVISOR["heartbeat_max_age_sec"]
    except Exception:
        sup_age = 1e9
        sup_hb_ok = False
    checks["supervisor_process"] = {
        "process_count": len(sup_procs),
        "live_process_count": len(sup_live),
        "processes": sup_procs,
        "registry_age_sec": sup_age,
        "registry_fresh": sup_hb_ok,
        "registry_pid": sup_reg.get("supervisor_pid"),
    }
    if len(sup_procs) != 1 or len(sup_live) != 1:
        failures.append("supervisor: expected exactly one live supervisor process")
    if not sup_hb_ok:
        failures.append("supervisor: registry heartbeat stale")
    if sup_live and int(sup_reg.get("supervisor_pid", -1)) != int(sup_live[0]["pid"]):
        failures.append("supervisor: registry PID does not match live process")

    policy = read_json(MEM / "affinity_policy.json")
    all_cores = policy.get("all_cores_mode")
    checks["policy"] = {
        "all_cores_mode": all_cores,
        "fleet_spill_active": policy.get("fleet_spill_active"),
        "allowed_cores": policy.get("allowed_cores"),
        "core0_reserved": all_cores is False,
    }
    if all_cores is not False:
        failures.append("affinity_policy: all_cores_mode must be false")

    fleet_config = read_json(DAEMONS / "fleet_maintenance.json")
    fleet_text = TARGETS["fleet"]["script"].read_text(encoding="utf-8")
    shell_lane = {
        "enabled": fleet_config.get("shell_lane_enabled") is True,
        "threshold": fleet_config.get("shell_congestion_threshold"),
        "governor_present": "govern_shell_lane" in fleet_text,
        "heartbeat_field_present": "shells=" in fleet_text,
        "self_hardening_present": "def harden_self" in fleet_text,
    }
    checks["shell_lane"] = shell_lane
    if not shell_lane["enabled"]:
        failures.append(
            "shell_lane: fleet_maintenance.json shell_lane_enabled must be true"
        )
    if not shell_lane["governor_present"]:
        failures.append("shell_lane: fleet daemon missing govern_shell_lane")
    if not shell_lane["heartbeat_field_present"]:
        failures.append("shell_lane: fleet heartbeat missing shell count")
    if not shell_lane["self_hardening_present"]:
        failures.append("shell_lane: fleet daemon missing self-hardening")

    sup_text = SUPERVISOR["script"].read_text(encoding="utf-8")
    sup_checks = {name: cfg["needle"] in sup_text for name, cfg in TARGETS.items()}
    sup_text_checks = {
        "registry_targets": sup_checks,
        "autoheal_present": "AUTO-HEAL: restarted" in sup_text,
        "child_hardening_present": "harden_supervised_child" in sup_text,
        "hung_detection_present": "hung (state" in sup_text,
        "restart_cooldown_present": "restart cooldown" in sup_text.lower()
        or "< 90.0" in sup_text,
        "event_journal_present": "supervisor_journal.log" in sup_text,
    }
    checks["supervisor_logic"] = sup_text_checks
    if not all(sup_checks.values()):
        failures.append("supervisor: not all three daemons registered")
    if not sup_text_checks["autoheal_present"]:
        failures.append("supervisor: auto-heal journal marker absent")
    if not sup_text_checks["child_hardening_present"]:
        failures.append("supervisor: child hardening helper absent")
    if not sup_text_checks["hung_detection_present"]:
        failures.append("supervisor: hung-daemon detection absent")
    if not sup_text_checks["event_journal_present"]:
        failures.append("supervisor: event journal absent")

    report = {
        "ok": not failures,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "failures": failures,
        "checks": checks,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
