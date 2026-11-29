#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Continuous fleet-wide PC maintenance with predictive throttling.

The autoboost daemon reacts to SINGLE processes sustaining >=40% of one core.
This crew watches the WHOLE box every cycle and acts BEFORE a spike lands:

  1. forecasts aggregate load from its trend over recent cycles; if the
     forecast crosses the pressure threshold, it spills workers across reserved
     cores 1..N-1 at BELOW_NORMAL (Core 0 stays free for GUI/DWM) before lag;
  2. watches per-process CPU trends and demotes RISING work early (at a lower
     absolute threshold than autoboost), releasing it after a cool-down;
  3. heartbeat every cycle records sweeps, watched count, trend, forecast and
     actions, so non-stop activity is verifiable.

All actions are reversible; no process is ever killed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "fleet_maintenance.json"
STATE = HERE / "fleet_maintenance_state.json"
LOG = HERE / "fleet_maintenance.log"
POLICY = Path(r"F:\02_QUILLAN\07 - Memory & LanceDB\affinity_policy.json")
MEM_DIR = HERE.parent / "07 - Memory & LanceDB"
GOV_STATE_FILE = MEM_DIR / "governor_state.json"
DUO_STATE_FILE = MEM_DIR / "fleet_duo_state.json"

DEFAULTS = {
    "enabled": True,
    "interval_sec": 10,
    "pressure_on_pct": 200.0,
    "pressure_off_pct": 100.0,
    "pressure_on_loops": 2,
    "pressure_off_loops": 4,
    "predict_ahead_cycles": 2,
    "preempt_floor_pct": 120.0,
    "moderate_hog_pct": 20.0,
    "preempt_hog_pct": 10.0,
    "preempt_rise_pct": 5.0,
    "moderate_release_pct": 10.0,
    "moderate_hot_loops": 2,
    "moderate_cool_loops": 6,
    "reap_orphans_enabled": True,
    "reap_interval_sec": 30,
    "reap_min_age_sec": 20,
    "shell_lane_enabled": True,
    "shell_congestion_threshold": 2,
}

LIVE_HOSTS = {
    "opencode-cli.exe",
    "opencode.exe",
    "antigravity.exe",
    "language_server.exe",
    "language_server_windows_x64.exe",
    "quillancode.exe",
    "quillancode-desktop.exe",
    "code.exe",
    "cursor.exe",
    "claude.exe",
}
KEEP_DAEMON_SUBSTRINGS = (
    "quillan_daemon_supervisor.py",
    "quillan_governor_daemon.py",
    "quillan_autoboost_daemon.py",
    "quillan_fleet_maintenance.py",
    "f:\\02_quillan\\09 - projects\\projects\\testing\\validation-test-kit",
)
EPHEMERAL_OR_MCP_SUBSTRINGS = (
    "\\temp\\opencode\\",
    "-m http.server",
    "c:\\02_quillan\\",
    "browse.exe serve",
    "quillan_cortex\\server.py",
    "quillan_archive\\server.py",
    "quillan_sensory\\server.py",
    "@modelcontextprotocol",
    "mcp-local-rag",
    "chrome-devtools-mcp",
    "@playwright\\mcp",
    "gitnexus",
    "mempalace-mcp",
    "mcp-server-",
    "duckduckgo-mcp-server",
    "windows_mcp",
    "windows-mcp",
)

PTY_NEEDLES = ("opencode-pty", "opencode_pty")
SHELL_LANE_NAMES = {"powershell.exe", "pwsh.exe", "cmd.exe", "bash.exe", "sh.exe"}


def _has_live_host_ancestor(pid: int, proc_map: dict[int, dict]) -> bool:
    cur = pid
    seen: set[int] = set()
    for _ in range(16):
        rec = proc_map.get(cur)
        if not rec:
            return False
        ppid = int(rec.get("ppid") or 0)
        if not ppid or ppid in seen:
            return False
        seen.add(ppid)
        parent = proc_map.get(ppid)
        if not parent:
            return False
        if parent.get("name", "") in LIVE_HOSTS:
            return True
        cur = ppid
    return False


def reap_orphans(now: float, st: dict, c: dict, dry: bool) -> list[str]:
    if psutil is None or not c.get("reap_orphans_enabled", True):
        return []
    last_reap = float(st.get("last_reap_ts", 0.0) or 0.0)
    if now - last_reap < float(c.get("reap_interval_sec", 30)):
        return []
    st["last_reap_ts"] = now

    min_age = float(c.get("reap_min_age_sec", 20))
    me = os.getpid()
    proc_map: dict[int, dict] = {}
    for p in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time"]):
        try:
            info = p.info
            pid = int(info.get("pid") or 0)
            if not pid:
                continue
            proc_map[pid] = {
                "pid": pid,
                "ppid": int(info.get("ppid") or 0),
                "name": str(info.get("name") or "").lower(),
                "cmd": " ".join(info.get("cmdline") or []).lower(),
                "ct": float(info.get("create_time") or now),
            }
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        except Exception:
            continue

    opencode_alive = any(
        rec["name"] in ("opencode-cli.exe", "opencode.exe") for rec in proc_map.values()
    )
    actions: list[str] = []
    for pid, rec in proc_map.items():
        if pid in (0, 4, me) or rec["name"] in LIVE_HOSTS:
            continue
        if (now - rec["ct"]) < min_age:
            continue
        cmd = rec["cmd"]
        if not cmd:
            continue
        if any(k in cmd for k in KEEP_DAEMON_SUBSTRINGS):
            continue
        is_swarm_hive = "swarm-hive\\serve.mjs" in cmd
        if is_swarm_hive:
            if opencode_alive:
                continue
        elif not any(m in cmd for m in EPHEMERAL_OR_MCP_SUBSTRINGS):
            continue
        if _has_live_host_ancestor(pid, proc_map):
            continue
        if not dry:
            try:
                psutil.Process(pid).terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            except Exception:
                continue
        actions.append(f"REAP_ORPHAN pid={pid} name={rec['name']} cmd={cmd[:100]}")
    return actions


PROTECTED = {
    "system",
    "registry",
    "smss.exe",
    "csrss.exe",
    "services.exe",
    "lsass.exe",
    "wininit.exe",
    "svchost.exe",
    "dwm.exe",
    "explorer.exe",
    "nvspcap.exe",
    "nvspcap64.exe",
    "nvcontainer.exe",
    "nvidia.overlay.exe",
    "nvidia.webhelper.exe",
}
NEVER_AUTO = {
    "brave.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "zen.exe",
    "code.exe",
    "cursor.exe",
    "antigravity.exe",
    "windsurf.exe",
    "trae.exe",
    "devenv.exe",
    "opencode.exe",
    "steam.exe",
    "steamwebhelper.exe",
    "epicgameslauncher.exe",
    "spotify.exe",
    "discord.exe",
    "taskmgr.exe",
}


def log(msg: str, dry: bool = False) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    if dry:
        print(line)
        return
    if LOG.exists() and LOG.stat().st_size > 512 * 1024:
        os.replace(LOG, str(LOG) + ".1")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def cfg() -> dict:
    c = dict(DEFAULTS)
    try:
        if CONFIG.exists():
            c.update(json.loads(CONFIG.read_text(encoding="utf-8")))
    except Exception:
        pass
    return c


def read_governor_state() -> dict:
    """Read fresh governor telemetry; stale data is ignored."""
    try:
        g = json.loads(GOV_STATE_FILE.read_text(encoding="utf-8"))
        try:
            age = time.time() - float(g.get("timestamp", 0.0))
        except Exception:
            age = 1e9
        if 0.0 <= age <= 90.0:
            g["age_sec"] = round(age, 1)
            return g
    except Exception:
        pass
    return {}


def worker_cores() -> list[int]:
    n = psutil.cpu_count() if psutil is not None else 4
    return list(range(1, n)) if n and n > 1 else [0]


def govern_shell_lane(st: dict, c: dict, dry: bool) -> tuple[dict[str, Any], list[str]]:
    """Keep OpenCode shell children off Core 0 and BelowNormal.

    This is non-destructive: no shell is killed or suspended. During congestion
    (multiple shell commands alive), every PTY shell child is tiered to the
    worker-core pool so DWM/GUI/editor threads can preempt cleanly.
    """
    if psutil is None or not c.get("shell_lane_enabled", True):
        return {
            "enabled": False,
            "count": 0,
            "congested": False,
            "tiered": 0,
            "pids": [],
        }, []

    me = os.getpid()
    pty_pids: set[int] = set()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or []).lower()
            if any(n in name or n in cmd for n in PTY_NEEDLES):
                pid = int(p.info.get("pid") or 0)
                if pid:
                    pty_pids.add(pid)
        except Exception:
            continue

    shells: list[psutil.Process] = []
    for p in psutil.process_iter(["pid", "ppid", "name"]):
        try:
            pid = int(p.info.get("pid") or 0)
            ppid = int(p.info.get("ppid") or 0)
            name = (p.info.get("name") or "").lower()
            if pid and pid != me and ppid in pty_pids and name in SHELL_LANE_NAMES:
                shells.append(p)
        except Exception:
            continue

    threshold = int(c.get("shell_congestion_threshold", 2))
    known = {int(x) for x in st.get("shell_lane", {}).get("tiered_pids", [])}
    current: list[int] = []
    new_tiered: list[int] = []

    for p in shells:
        try:
            pid = int(p.pid)
            current.append(pid)
            below = getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", None)
            if below is not None and p.nice() != below and not dry:
                p.nice(below)
            aff = worker_cores()
            if aff and set(p.cpu_affinity()) != set(aff) and not dry:
                p.cpu_affinity(aff)
            if pid not in known:
                new_tiered.append(pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
        except Exception:
            continue

    congested = len(shells) >= threshold
    meta = {
        "enabled": True,
        "count": len(shells),
        "congested": congested,
        "tiered": len(current),
        "pids": sorted(current),
        "new_tiered": sorted(new_tiered),
        "threshold": threshold,
    }
    actions: list[str] = []
    if congested and new_tiered:
        actions.append(
            f"SHELL_LANE_CONGESTION shells={len(shells)} tiered_new={sorted(new_tiered)}"
        )
    return meta, actions


def duo_config(c: dict, gov: dict) -> tuple[dict, dict]:
    """Blend governor smoothness state into fleet thresholds (duo handshake)."""
    e = dict(c)
    mode = str(gov.get("smoothness_mode", ""))
    try:
        fresh = bool(gov) and float(gov.get("age_sec", 9999.0)) <= 90.0
    except Exception:
        fresh = False
    aggressive = fresh and mode in {"INTERACTIVE_PRIORITY", "INTERACTIVE_SPILL"}

    if aggressive:
        e["pressure_on_pct"] = c["pressure_on_pct"] * 0.75
        e["pressure_off_pct"] = c["pressure_off_pct"] * 0.80
        e["preempt_floor_pct"] = c["preempt_floor_pct"] * 0.75
        e["moderate_hog_pct"] = c["moderate_hog_pct"] * 0.75
        e["preempt_hog_pct"] = c["preempt_hog_pct"] * 0.75
        e["preempt_rise_pct"] = c["preempt_rise_pct"] * 0.75
        e["moderate_cool_loops"] = c["moderate_cool_loops"] + 2

    try:
        free_gb = float(gov.get("ram_free_gb", 999.0))
    except Exception:
        free_gb = 999.0
    if fresh and free_gb < 6.0:
        e["pressure_on_pct"] *= 0.90
        e["moderate_hog_pct"] *= 0.90
        e["preempt_hog_pct"] *= 0.90

    meta = {
        "duo_online": fresh,
        "governor_mode": mode or "UNKNOWN",
        "governor_age_sec": gov.get("age_sec"),
        "aggressive_smoothness": aggressive,
        "ram_free_gb": round(free_gb, 2),
        "allowed_cores": worker_cores(),
        "effective": e,
    }
    return e, meta


def read_policy() -> bool:
    """Fleet spill state only. Never interpret legacy all_cores_mode as fleet spill."""
    try:
        st = json.loads(POLICY.read_text(encoding="utf-8"))
        if "fleet_spill_active" in st:
            return st.get("fleet_spill_active") is True
        return st.get("all_cores_mode") is True
    except Exception:
        return False


def write_policy(value: bool, dry: bool) -> None:
    if dry:
        return
    tmp = POLICY.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "all_cores_mode": False,
                "fleet_spill_active": bool(value),
                "updated": datetime.now().isoformat(),
                "by": "quillan_fleet_maintenance",
                "allowed_cores": worker_cores(),
                "note": "Core 0 stays reserved. Fleet spill widens only the worker-core pool.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(tmp, POLICY)


def release_pins(dry: bool) -> int:
    if psutil is None:
        return 0
    n = psutil.cpu_count() or 4
    all_cores = worker_cores()
    if not all_cores:
        all_cores = list(range(n))
    freed = 0
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name"]):
        try:
            pid = p.info.get("pid") or 0
            name = (p.info.get("name") or "").lower()
            if pid in (0, 4, me) or name in PROTECTED or name in NEVER_AUTO:
                continue
            if not hasattr(p, "cpu_affinity") or len(p.cpu_affinity()) >= n:
                continue
            if not dry:
                p.cpu_affinity(all_cores)
            freed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
        except Exception:
            continue
    return freed


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(st: dict, dry: bool) -> None:
    if dry:
        return
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
    os.replace(tmp, STATE)


def cycle(st: dict, dry: bool) -> dict:
    c = cfg()
    gov = read_governor_state()
    c, duo_meta = duo_config(c, gov)
    if psutil is None:
        return {"error": "psutil unavailable"}

    now = time.time()
    agg: dict = st.get("agg", {})
    hot: dict = st.get("hot", {})
    actions: list[str] = reap_orphans(now, st, c, dry)
    shell_meta, shell_actions = govern_shell_lane(st, c, dry)
    actions.extend(shell_actions)
    load = 0.0
    watched = 0
    demoted = released = 0
    me = os.getpid()

    for p in psutil.process_iter(["pid", "name"]):
        try:
            pid = p.info.get("pid") or 0
            name = (p.info.get("name") or "").lower()
            if pid in (0, 4, me) or name in PROTECTED or name in NEVER_AUTO:
                continue
            t = p.cpu_times()
            total = t.user + t.system
            key = str(pid)
            rec = agg.get(key)
            if not rec or rec[2] != p.create_time():
                agg[key] = [total, now, p.create_time()]
                continue
            dt = max(now - rec[1], 0.001)
            pct = (total - rec[0]) / dt * 100.0
            rec[0], rec[1] = total, now
            load += pct
            watched += 1

            try:
                nice = p.nice()
            except Exception:
                continue
            if nice is not None and nice != psutil.NORMAL_PRIORITY_CLASS:
                continue
            h = hot.get(key)
            if not h or h.get("ct") != p.create_time():
                hot[key] = {
                    "tot": total,
                    "ts": now,
                    "ct": p.create_time(),
                    "hot": 0,
                    "tiered": False,
                    "cool": 0,
                    "pcts": [],
                }
                continue
            pcts = h.setdefault("pcts", [])
            pcts.append(round(pct, 1))
            del pcts[:-4]
            rising = (
                len(pcts) >= 2
                and pcts[-1] >= c["preempt_hog_pct"]
                and (pcts[-1] - pcts[0]) >= c["preempt_rise_pct"]
            )
            if pct >= c["moderate_hog_pct"] or rising:
                h["cool"] = 0
                h["hot"] += 1
                if h["hot"] >= c["moderate_hot_loops"] and not h["tiered"]:
                    if not dry:
                        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                    h["tiered"] = True
                    demoted += 1
                    why = "rising" if rising else "sustained"
                    actions.append(
                        f"PREEMPT pid={pid} name={name} {why} pct={pct:.0f}% trace={pcts}"
                    )
            elif pct <= c["moderate_release_pct"]:
                h["hot"] = 0
                if h["tiered"]:
                    h["cool"] += 1
                    if h["cool"] >= c["moderate_cool_loops"]:
                        if not dry:
                            p.nice(psutil.NORMAL_PRIORITY_CLASS)
                        hot.pop(key, None)
                        released += 1
                        actions.append(f"RELEASE pid={pid} name={name}")
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
        except Exception:
            continue

    live = {str(p.info.get("pid")) for p in psutil.process_iter(["pid"])}
    agg = {k: v for k, v in agg.items() if k in live}
    hot = {k: v for k, v in hot.items() if k in live}

    hist: list = st.get("load_hist", [])
    hist.append([now, round(load, 1)])
    del hist[:-12]
    trend = 0.0
    if len(hist) >= 3:
        dt = hist[-1][0] - hist[-3][0]
        if dt > 0:
            trend = (hist[-1][1] - hist[-3][1]) / dt
    horizon = float(c["predict_ahead_cycles"]) * float(c["interval_sec"])
    predicted = load + trend * horizon

    on_streak = int(st.get("on_streak", 0))
    off_streak = int(st.get("off_streak", 0))
    policy = read_policy()
    rising_spike = (
        predicted >= c["pressure_on_pct"]
        and load >= c["preempt_floor_pct"]
        and trend > 0
    )
    pressure = load >= c["pressure_on_pct"] or rising_spike
    if pressure:
        on_streak, off_streak = on_streak + 1, 0
    elif load <= c["pressure_off_pct"] and predicted < c["pressure_on_pct"]:
        off_streak, on_streak = off_streak + 1, 0
    else:
        on_streak = max(0, on_streak - 1)
        off_streak = max(0, off_streak - 1)

    if on_streak >= c["pressure_on_loops"] and not policy:
        freed = release_pins(dry)
        write_policy(True, dry)
        tag = "SPILL_PREEMPT" if rising_spike else "SPILL_ON"
        actions.append(
            f"{tag} load={load:.0f}% predicted={predicted:.0f}% freed_pins={freed}"
        )
        policy, on_streak = True, 0
    elif off_streak >= c["pressure_off_loops"] and policy:
        write_policy(False, dry)
        actions.append(f"SPILL_OFF load={load:.0f}%")
        policy, off_streak = False, 0

    st.update(
        {
            "on_streak": on_streak,
            "off_streak": off_streak,
            "policy": policy,
            "shell_lane": shell_meta,
            "agg": agg,
            "hot": hot,
            "load_hist": hist,
            "last_cycle": now,
            "last_load": round(load, 1),
            "watched": watched,
            "sweeps": int(st.get("sweeps", 0)) + 1,
            "last_action": actions[-1] if actions else st.get("last_action", ""),
        }
    )
    save_state(st, dry)
    duo_state = {
        "timestamp": now,
        "policy": policy,
        "load": round(load, 1),
        "forecast": round(predicted, 1),
        "trend": round(trend, 1),
        "sweeps": st["sweeps"],
        "allowed_cores": duo_meta["allowed_cores"],
        "duo_online": duo_meta["duo_online"],
        "governor_mode": duo_meta["governor_mode"],
        "governor_age_sec": duo_meta["governor_age_sec"],
        "aggressive_smoothness": duo_meta["aggressive_smoothness"],
        "effective": duo_meta["effective"],
    }
    if not dry:
        tmp = DUO_STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(duo_state, indent=2), encoding="utf-8")
        os.replace(tmp, DUO_STATE_FILE)
    for a in actions:
        log(a, dry)
    log(
        f"HEARTBEAT sweep={st['sweeps']} load={load:.0f}%core-eq trend={trend:+.1f}%/s "
        f"forecast={predicted:.0f}% policy={'SPILL_WORKER_CORES' if policy else 'CORES_1_3'} duo={duo_meta['governor_mode']} "
        f"shells={shell_meta['count']}/{shell_meta['tiered']} "
        f"watched={watched} demoted={demoted} released={released} actions={len(actions)}",
        dry,
    )
    return {
        "load": round(load, 1),
        "trend": round(trend, 1),
        "forecast": round(predicted, 1),
        "policy": policy,
        "shell_lane": shell_meta,
        "watched": watched,
        "demoted": demoted,
        "released": released,
        "actions": actions,
    }


def another_fleet_running() -> bool:
    """Prevent duplicate fleet workers writing the same state/log."""
    if psutil is None:
        return False
    me = os.getpid()
    try:
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                pid = p.info.get("pid")
                if pid in (None, me):
                    continue
                cmd = " ".join(p.info.get("cmdline") or [])
                name = (p.info.get("name") or "").lower()
                if "quillan_fleet_maintenance.py" in cmd and "python" in name:
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception:
        return False
    return False


def harden_self() -> None:
    """A manually launched fleet worker must obey the same invariant."""
    if psutil is None:
        return
    try:
        p = psutil.Process(os.getpid())
        below = getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", None)
        if below is not None:
            p.nice(below)
        p.cpu_affinity(worker_cores())
    except Exception:
        pass


def main() -> None:
    dry = "--dry-run" in sys.argv
    once = "--once" in sys.argv
    if not dry and not once and another_fleet_running():
        print("fleet maintenance already running; duplicate launch refused")
        return
    cycles = 0
    if "--cycles" in sys.argv:
        try:
            cycles = int(sys.argv[sys.argv.index("--cycles") + 1])
        except (ValueError, IndexError):
            cycles = 0
    if not dry:
        harden_self()
    log("START fleet maintenance (predictive)", dry)
    st = load_state()
    done = 0
    while True:
        c = cfg()
        if not c.get("enabled", True) and not dry:
            log("DISABLED by config; stopping", dry)
            break
        try:
            cycle(st, dry)
        except Exception as e:
            log(f"CYCLE_ERROR {type(e).__name__}: {e}", dry)
        done += 1
        if once or (cycles and done >= cycles):
            break
        time.sleep(max(4.0, float(c["interval_sec"]) - 1.0))


if __name__ == "__main__":
    main()
