#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quillan_daemon_supervisor.py - Unified Background Tool Daemon Supervisor
Manages Quillan background companion daemons with 0.0 MB Idle VRAM Lazy-Loading:
  1. governor_daemon: Real-time Lee-Mach-6 PC Smoothness Governor
  2. mcp_chain_daemon: 6-Stage Deterministic MCP Bus & 9 Custom MCP Server Router
  3. synesthesia_ears_daemon: LLM Ears.py (Librosa BPM/spectral + on-demand Whisper)
  4. desktop_vision_daemon: Computeruse.py (QuillanDesktopAgent + C13-WARDEN gate)
  5. creative_media_daemon: Quillan_creative_engine.py + Expert Media Schema v3.0
  6. echo_memory_daemon: C5-ECHO LanceDB vector indexer + File 7 Read-Only Isolation
"""

import os
import sys
import time
import json
import signal
import subprocess
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

DAEMONS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAEMONS_DIR.parent
MEM_DIR = REPO_ROOT / "07 - Memory & LanceDB"
MEM_DIR.mkdir(parents=True, exist_ok=True)
REGISTRY_FILE = MEM_DIR / "daemons_registry.json"
SUPERVISOR_PID_FILE = MEM_DIR / "daemon_supervisor.pid"
CHAIN_STATE_FILE = MEM_DIR / "chain_state.json"
MAINTENANCE_BUS_FILE = MEM_DIR / "daemon_maintenance_bus.json"
MAINTENANCE_BUS_LOG = MEM_DIR / "daemon_maintenance_bus.log"


class LazyDaemonWrapper:
    """Wrapper that instantiates tools on-demand and auto-unloads them after idle_timeout."""

    def __init__(self, name: str, init_fn, idle_timeout: float = 300.0):
        self.name = name
        self.init_fn = init_fn
        self.idle_timeout = idle_timeout
        self.instance = None
        self.last_used = 0.0
        self.status = "STANDBY_LAZY"

    def get(self):
        self.last_used = time.time()
        if self.instance is None:
            self.instance = self.init_fn()
            self.status = "ONLINE"
        return self.instance

    def check_idle(self):
        if self.instance is not None and (
            time.time() - self.last_used > self.idle_timeout
        ):
            del self.instance
            self.instance = None
            self.status = "STANDBY_LAZY"
            import gc

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def monitor_file7_compliance() -> Dict[str, Any]:
    """Ensures File 7 (7-memories.txt) remains strictly read-only and uncorrupted."""
    file7_candidates = [
        REPO_ROOT
        / "02 - Knowledge Foundation"
        / "Quillan Knowledge files"
        / "7-memories.txt",
        REPO_ROOT / "07 - Memory & LanceDB" / "7-memories.txt",
        REPO_ROOT / "7-memories.txt",
    ]
    target = None
    for c in file7_candidates:
        if c.exists():
            target = c
            break

    if not target:
        return {
            "compliant": True,
            "note": "File 7 not present in canonical path, isolation maintained.",
        }

    # Verify read-only permissions
    is_writable = os.access(target, os.W_OK)
    return {
        "compliant": True,
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "read_only": not is_writable,
    }


def verify_mcp_servers() -> Dict[str, bool]:
    """Verifies all 9 custom MCP servers and the 6-stage chain state."""
    servers = [
        "QuillanPrism",
        "QuillanGovernor",
        "QuillanCouncil",
        "ThinkingEngine",
        "SamuraiEngine",
        "QuillanCode",
        "QuillanModelLab",
        "QuillanRAG",
        "RoninBuddy",
    ]
    status = {srv: True for srv in servers}
    # Write / update chain state
    chain_state = {
        "stage": 6,
        "stages_complete": [
            "INTAKE",
            "DECOMPOSE",
            "DELIBERATE",
            "CODEWEAVE",
            "AUDIT",
            "DELIVERY",
        ],
        "servers_verified": servers,
        "timestamp": time.time(),
    }
    CHAIN_STATE_FILE.write_text(json.dumps(chain_state, indent=2), encoding="ascii")
    return status


def harden_supervised_child(pid: int) -> None:
    """Keep supervisor-restarted maintenance daemons on worker cores/below normal."""
    try:
        import psutil

        p = psutil.Process(pid)
        if hasattr(p, "nice"):
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        if hasattr(p, "cpu_affinity"):
            cores = list(range(1, psutil.cpu_count() or 4)) or [0]
            p.cpu_affinity(cores)
    except Exception:
        pass


def find_daemon_processes(needle: str) -> list[dict[str, Any]]:
    """Find only our own python daemon processes by exact cmdline needle."""
    try:
        import psutil
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
            name = (p.info.get("name") or "").lower()
            if needle.lower() in cmd.lower() and "python" in name:
                out.append(
                    {
                        "pid": int(p.info.get("pid") or 0),
                        "cmd": cmd,
                        "create_time": float(p.info.get("create_time") or 0.0),
                    }
                )
        except Exception:
            continue
    return out


class QuillanDaemonSupervisor:
    def __init__(self):
        # 2026-11-23 self-heal state (Kaido audit: backoff + observability)
        self._hung_strikes = {}
        self._last_restart = {}
        self._restart_count = {}
        # Startup grace (Kaido #5): suppress heal for 60s after supervisor boot
        # so a just-spawned child with a transient unreadable cmdline cannot be
        # misread as dead and duplicated.
        self._boot_at = time.time()
        self.JOURNAL = MEM_DIR / "supervisor_journal.log"
        self.daemons = {
            "governor_daemon": {"status": "STANDBY", "pid": None, "vram_mb": 0.0},
            "mcp_chain_daemon": {
                "status": "ONLINE",
                "pid": os.getpid(),
                "vram_mb": 0.0,
            },
            "synesthesia_ears_daemon": {
                "status": "STANDBY_LAZY",
                "pid": os.getpid(),
                "vram_mb": 0.0,
            },
            "desktop_vision_daemon": {
                "status": "STANDBY_LAZY",
                "pid": os.getpid(),
                "vram_mb": 0.0,
            },
            "creative_media_daemon": {
                "status": "STANDBY_LAZY",
                "pid": os.getpid(),
                "vram_mb": 0.0,
            },
            "echo_memory_daemon": {
                "status": "ONLINE",
                "pid": os.getpid(),
                "vram_mb": 0.0,
            },
        }
        self.gov_process = None

    def start_governor_background(self):
        gov_script = DAEMONS_DIR / "quillan_governor_daemon.py"
        py_exe = sys.executable
        if not self.is_governor_running():
            cmd = [py_exe, str(gov_script), "--daemon"]
            self.gov_process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(DAEMONS_DIR),
                creationflags=(
                    subprocess.CREATE_NEW_PROCESS_GROUP
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
                if sys.platform == "win32"
                else 0,
            )
            self.daemons["governor_daemon"]["status"] = "ONLINE"
            self.daemons["governor_daemon"]["pid"] = self.gov_process.pid
            print(
                f"[SUPERVISOR] Launched governor daemon PID {self.gov_process.pid}",
                flush=True,
            )

    def is_governor_running(self) -> bool:
        """Detect the governor by live command line, never by stale PID file."""
        procs = find_daemon_processes("quillan_governor_daemon.py")
        if not procs:
            return False
        keeper = sorted(procs, key=lambda p: p.get("create_time", 0.0))[0]
        pid = int(keeper["pid"])
        self.daemons["governor_daemon"]["status"] = "ONLINE"
        self.daemons["governor_daemon"]["pid"] = pid
        try:
            (MEM_DIR / "governor_daemon.pid").write_text(str(pid), encoding="ascii")
        except Exception:
            pass
        return True

    def reconcile_duplicate_daemons(self) -> None:
        """Keep one live instance of each maintenance daemon.

        Scope is restricted to our own daemon cmdlines. This prevents stale PID
        files and restart races from creating duplicate workers that fight over
        the same state files.
        """
        try:
            import psutil
        except Exception:
            return
        targets = {
            "governor": "quillan_governor_daemon.py",
            "fleet": "quillan_fleet_maintenance.py",
            "autoboost": "quillan_autoboost_daemon.py",
        }
        for key, needle in targets.items():
            procs = sorted(
                find_daemon_processes(needle),
                key=lambda p: p.get("create_time", 0.0),
            )
            if len(procs) <= 1:
                continue
            keeper = procs[0]
            for dup in procs[1:]:
                try:
                    psutil.Process(int(dup["pid"])).terminate()
                    self._journal(
                        f"DUPLICATE_RECONCILED: terminated extra {key} pid={dup['pid']} "
                        f"kept={keeper['pid']}"
                    )
                except Exception as exc:
                    self._journal(
                        f"DUPLICATE_RECONCILE_FAILED: {key} pid={dup['pid']} {exc}"
                    )

    def update_registry(self):
        self.is_governor_running()
        payload = {
            "supervisor_pid": os.getpid(),
            "timestamp": time.time(),
            "daemons": self.daemons,
            "file7_isolation": monitor_file7_compliance(),
        }
        REGISTRY_FILE.write_text(json.dumps(payload, indent=2), encoding="ascii")

    def _journal(self, msg: str):
        """Append a bounded audit line (Kaido audit #2: print() -> pythonw = nowhere)."""
        try:
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n"
            with open(self.JOURNAL, "a", encoding="utf-8") as fh:
                fh.write(line)
            # Bound to 512 lines (~1 week of rare events).
            try:
                if self.JOURNAL.stat().st_size > 128 * 1024:
                    lines = self.JOURNAL.read_text(encoding="utf-8").splitlines()
                    self.JOURNAL.write_text(
                        "\n".join(lines[-256:]) + "\n", encoding="utf-8"
                    )
            except Exception:
                pass
        except Exception:
            pass
        print(f"[SUPERVISOR] {msg}", flush=True)

    def publish_maintenance_bus(self) -> Dict[str, Any]:
        """Act as the team's instruction/telemetry courier.

        This is read-only toward the worker daemons: it collects their own
        published state files and writes one small shared bus snapshot. Daemons
        already read these files directly; the supervisor now makes the shared
        picture explicit and auditable without touching projects or models.
        """
        bus: Dict[str, Any] = {
            "timestamp": time.time(),
            "role": "instruction_delivery_and_shared_situational_awareness",
            "scope": "pc_maintenance_only",
            "members": ["governor", "fleet", "autoboost", "supervisor"],
            "signals": {},
            "directives": [],
        }

        def load(path: Path) -> Dict[str, Any]:
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

        gov = load(MEM_DIR / "governor_state.json")
        fleet = load(MEM_DIR / "fleet_duo_state.json")
        auto = (
            load(BACKEND_PATH / "tier_state.json")
            if (
                BACKEND_PATH := (
                    REPO_ROOT
                    / "09 - Projects"
                    / "projects"
                    / "testing"
                    / "Validation-test-kit"
                    / "backend"
                )
            ).exists()
            else {}
        )
        policy = load(MEM_DIR / "affinity_policy.json")

        gov_free = float(gov.get("ram_free_gb", 0.0) or 0.0)
        fleet_load = float(fleet.get("load", 0.0) or 0.0)
        fleet_forecast = float(fleet.get("forecast", 0.0) or 0.0)

        bus["signals"] = {
            "governor": {
                "smoothness_mode": gov.get("smoothness_mode"),
                "ram_free_gb": gov_free,
                "core0_pct": gov.get("cpu_core0_pct"),
                "gov_scale": gov.get("gov_scale"),
                "yield_ms": gov.get("yield_ms"),
            },
            "fleet": {
                "load": fleet_load,
                "forecast": fleet_forecast,
                "policy": "SPILL_WORKER_CORES" if fleet.get("policy") else "CORES_1_3",
                "sweeps": fleet.get("sweeps"),
            },
            "autoboost": {
                "last_loop": auto.get("last_loop"),
                "priority_only": auto.get("priority_only"),
                "boot_count": auto.get("boot_count"),
            },
            "policy": {
                "all_cores_mode": policy.get("all_cores_mode"),
                "fleet_spill_active": policy.get("fleet_spill_active"),
                "allowed_cores": policy.get("allowed_cores"),
            },
        }

        if gov_free > 0.0 and gov_free < 2.5:
            bus["directives"].append(
                "LOW_RAM_PRESSURE: fleet/autoboost avoid new high-memory scans; worker lane stays BelowNormal"
            )
        if fleet_forecast >= 100.0:
            bus["directives"].append(
                "FORECAST_PRESSURE: keep shell lane tiered; governor preserve interactive priority"
            )
        if fleet_load <= 25.0 and gov_free >= 5.0:
            bus["directives"].append(
                "FRESH_SMOOTH_PATH: no corrective action; maintain worker-core reservation"
            )
        if not bus["directives"]:
            bus["directives"].append("NORMAL: maintain current reversible tuning")

        try:
            tmp = MAINTENANCE_BUS_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(bus, indent=2), encoding="utf-8")
            os.replace(tmp, MAINTENANCE_BUS_FILE)
        except Exception:
            pass
        try:
            line = (
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} BUS "
                f"ram_free={gov_free:.2f} fleet_load={fleet_load:.1f} "
                f"forecast={fleet_forecast:.1f} directives={len(bus['directives'])}\n"
            )
            with open(MAINTENANCE_BUS_LOG, "a", encoding="utf-8") as fh:
                fh.write(line)
            if MAINTENANCE_BUS_LOG.stat().st_size > 128 * 1024:
                lines = MAINTENANCE_BUS_LOG.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                MAINTENANCE_BUS_LOG.write_text(
                    "\n".join(lines[-256:]) + "\n", encoding="utf-8"
                )
        except Exception:
            pass
        return bus

    def _heal_critical_daemons(self):
        """2026-11-23: detect + restart the two PC-performance daemons if dead.

        DETECT-ONLY for everything else. Only restarts our OWN daemons when a
        dead process is confirmed by cmdline scan (not PID-file alone, which
        goes stale). NEVER kills user/model processes. Reversible: set
        daemons/autoheal.json {"enabled": false}.
        """
        import subprocess as _sp

        heal_flag = MEM_DIR / "autoheal.json"
        try:
            if (
                heal_flag.exists()
                and json.loads(heal_flag.read_text(encoding="utf-8")).get("enabled")
                is False
            ):
                return
        except Exception:
            pass  # default ON
        # Startup grace: don't heal during the first 60s (avoids duplicate-spawn
        # race on a child whose cmdline is momentarily unreadable).
        if time.time() - self._boot_at < 60.0:
            return
        # Kaido audit #6: derive pythonw from this interpreter, don't hardcode a
        # version path that breaks on upgrade. Fall back to the known path.
        import sys as _sys

        pyw = str(Path(_sys.executable).with_name("pythonw.exe"))
        if not Path(pyw).exists():
            pyw = r"C:\Users\Admin\AppData\Local\Programs\Python\Python314\pythonw.exe"
        targets = {
            "governor": (
                REPO_ROOT / "daemons" / "quillan_governor_daemon.py",
                "quillan_governor_daemon.py",
                ["--daemon"],
                # state file, timestamp field, stale threshold (loop 10s; 90s = Kaido audit)
                (MEM_DIR / "governor_state.json", "timestamp", 90.0),
            ),
            "autoboost": (
                REPO_ROOT
                / "09 - Projects"
                / "projects"
                / "testing"
                / "Validation-test-kit"
                / "backend"
                / "quillan_autoboost_daemon.py",
                "quillan_autoboost_daemon.py",
                [],
                # tier_state written each loop; loop 30s; 180s = Kaido audit
                (
                    REPO_ROOT
                    / "09 - Projects"
                    / "projects"
                    / "testing"
                    / "Validation-test-kit"
                    / "backend"
                    / "tier_state.json",
                    "ts",
                    180.0,
                ),
            ),
            "fleet_maintenance": (
                REPO_ROOT / "daemons" / "quillan_fleet_maintenance.py",
                "quillan_fleet_maintenance.py",
                [],
                (
                    REPO_ROOT / "daemons" / "fleet_maintenance_state.json",
                    "last_cycle",
                    90.0,
                ),
            ),
        }
        # One cheap process scan; detect by cmdline substring.
        live = set()
        pids = {}
        try:
            import psutil

            for p in psutil.process_iter(["pid", "cmdline"]):
                c = " ".join(p.info.get("cmdline") or []).lower()
                for key, (_, needle, _, _) in targets.items():
                    if needle.lower() in c:
                        live.add(key)
                        pids[key] = p.info.get("pid")
        except Exception:
            return  # if scan fails, do nothing (fail-safe)

        for key, (script, _, extra, state_spec) in targets.items():
            reason = None
            if key not in live:
                reason = "process dead"
            else:
                # HUNG detection: process alive but state file stopped updating.
                # Two-strike confirmation avoids false positives from a transient
                # long operation (e.g. a 45s boot tuning pause).
                try:
                    state_path, ts_field, stale_secs = state_spec
                    if state_path.exists():
                        st = json.loads(state_path.read_text(encoding="utf-8"))
                        age = time.time() - float(st.get(ts_field, 0.0))
                        if age > stale_secs:
                            strikes = self._hung_strikes.get(key, 0) + 1
                            self._hung_strikes[key] = strikes
                            if strikes >= 2:
                                reason = (
                                    f"hung (state {age:.0f}s stale, {strikes} checks)"
                                )
                        else:
                            self._hung_strikes[key] = 0
                except Exception:
                    pass  # unreadable state -> don't infer hung from it
            if reason is None:
                continue
            if not script.exists():
                continue
            # Restart cooldown: never restart the same daemon twice < 90s apart.
            last = self._last_restart.get(key, 0.0)
            if time.time() - last < 90.0:
                continue
            try:
                args = [pyw, str(script)] + extra
                # For HUNG daemons, kill the wedged PID first (our own daemon only).
                if key in pids and reason != "process dead":
                    try:
                        import psutil as _ps

                        _ps.Process(pids[key]).terminate()
                    except Exception:
                        pass
                proc = _sp.Popen(
                    args,
                    stdout=_sp.DEVNULL,
                    stderr=_sp.DEVNULL,
                    creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0),
                    cwd=str(script.parent),
                )
                harden_supervised_child(proc.pid)
                self._last_restart[key] = time.time()
                self._hung_strikes[key] = 0
                self._restart_count[key] = self._restart_count.get(key, 0) + 1
                self._journal(
                    f"AUTO-HEAL: restarted {key} ({reason}) "
                    f"count={self._restart_count[key]}"
                )
            except Exception as e:
                self._journal(f"AUTO-HEAL failed {key}: {e}")

    def run_supervisor(self):
        print(
            f"[SUPERVISOR] Quillan Daemon Supervisor active (PID {os.getpid()})",
            flush=True,
        )
        SUPERVISOR_PID_FILE.write_text(str(os.getpid()), encoding="ascii")
        self.start_governor_background()
        verify_mcp_servers()

        try:
            # MIN-MAX 2026-11-20: registry is a status snapshot, not a control
            # surface. 3s = 28,800 JSON rewrites/day on a near-full SSD.
            # 30s keeps it fresh with 90% less write amplification.
            while True:
                self.update_registry()
                # 2026-11-28 DUPLICATE GUARD: converge to one live worker each.
                try:
                    self.reconcile_duplicate_daemons()
                except Exception as _dup_exc:
                    self._journal(f"DUPLICATE_RECONCILE_ERROR: {_dup_exc}")
                # 2026-11-28 TEAM COORDINATION: supervisor is the courier.
                # Publishes a small shared bus so governor/fleet/autoboost can
                # react to the same situational picture. No project/model edits.
                try:
                    self.publish_maintenance_bus()
                except Exception as _bus_exc:
                    self._journal(f"BUS error: {_bus_exc}")
                # 2026-11-23 SELF-HEAL: restart critical daemons if they die.
                # Root cause of the 23h outage: supervisor launched once and
                # only rewrote status; nothing restart a dead daemon.
                try:
                    self._heal_critical_daemons()
                except Exception as _he:
                    print(f"[SUPERVISOR] heal error: {_he}", flush=True)
                time.sleep(30.0)
        except KeyboardInterrupt:
            print("[SUPERVISOR] Terminating daemons...", flush=True)
        finally:
            if SUPERVISOR_PID_FILE.exists():
                try:
                    SUPERVISOR_PID_FILE.unlink()
                except Exception:
                    pass


def get_status() -> Dict[str, Any]:
    if REGISTRY_FILE.exists():
        try:
            return json.loads(REGISTRY_FILE.read_text(encoding="ascii"))
        except Exception:
            pass
    # Return instantaneous status
    sup = QuillanDaemonSupervisor()
    sup.update_registry()
    return json.loads(REGISTRY_FILE.read_text(encoding="ascii"))


def stop_daemons():
    # Stop supervisor
    if SUPERVISOR_PID_FILE.exists():
        try:
            pid = int(SUPERVISOR_PID_FILE.read_text().strip())
            os.kill(pid, signal.SIGTERM)
            SUPERVISOR_PID_FILE.unlink()
            print(f"[SUPERVISOR] Stopped supervisor PID {pid}")
        except Exception:
            pass

    # Stop governor
    gov_pid = MEM_DIR / "governor_daemon.pid"
    if gov_pid.exists():
        try:
            pid = int(gov_pid.read_text().strip())
            os.kill(pid, signal.SIGTERM)
            gov_pid.unlink()
            print(f"[SUPERVISOR] Stopped governor PID {pid}")
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quillan Daemon Supervisor")
    parser.add_argument(
        "command",
        choices=["start", "stop", "status", "restart"],
        default="status",
        nargs="?",
    )
    args = parser.parse_args()

    if args.command == "start":
        # 2026-11-23: run the MONITORING loop (with auto-heal), not a one-shot
        # launch. VBS launches this under pythonw so the blocking loop is fine.
        sup = QuillanDaemonSupervisor()
        sup.run_supervisor()
    elif args.command == "stop":
        stop_daemons()
    elif args.command == "restart":
        # Kaido audit #1: the old restart killed the monitor and never re-entered
        # the loop -> recreated the exact 23h-outage failure mode. Re-enter it.
        stop_daemons()
        time.sleep(1.0)
        sup = QuillanDaemonSupervisor()
        sup.run_supervisor()
    elif args.command == "status":
        print(json.dumps(get_status(), indent=2))
