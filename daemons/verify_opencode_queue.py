#!/usr/bin/env python3
"""Read-only verifier for OpenCode job/subagent queue liveness.

Does not modify the OpenCode DB. It classifies non-terminal jobs as ACTIVE
or STUCK using output-file/session-message recency, then writes a JSON report.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

DB = Path(r"C:\Users\Admin\.local\share\opencode\opencode.db")
SHELL_ROOT = Path(r"C:\Users\Admin\.local\share\opencode\shell")
REPORT = Path(r"F:\02_QUILLAN\07 - Memory & LanceDB\opencode_queue_verify_report.json")
NON_TERMINAL = {"running", "pending", "queued", "retrying"}
STALE_SEC = 600.0


def age_sec(ts_ms: Any, now_ms: float) -> float | None:
    try:
        return round((now_ms - float(ts_ms)) / 1000.0, 2)
    except Exception:
        return None


def find_shell_output(job_id: str) -> Path | None:
    for p in SHELL_ROOT.rglob(job_id + ".out"):
        return p
    return None


def main() -> int:
    now_ms = time.time() * 1000.0
    uri = "file:" + DB.as_posix() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    jobs: list[dict[str, Any]] = []
    for row in cur.execute(
        "select id,session_id,child_session_id,kind,title,status,time_created,time_updated,error,recovery "
        "from job order by time_updated desc limit 200"
    ):
        d = dict(row)
        if str(d.get("status", "")).lower() not in NON_TERMINAL:
            continue
        d["age_sec"] = age_sec(d.get("time_updated"), now_ms)
        signals: dict[str, Any] = {}

        if d["kind"] == "shell":
            out = find_shell_output(str(d["id"]))
            if out and out.exists():
                st = out.stat()
                signals["output_path"] = str(out)
                signals["output_bytes"] = st.st_size
                signals["output_age_sec"] = round(time.time() - st.st_mtime, 2)
            else:
                signals["output_path"] = None

        sid = d.get("child_session_id") or d.get("session_id")
        if sid:
            session = cur.execute(
                "select id,title,agent,time_updated,time_idle,idle_outcome "
                "from session_v2 where id=?",
                (sid,),
            ).fetchone()
            if session:
                sd = dict(session)
                signals["session"] = sd
                signals["session_age_sec"] = age_sec(sd.get("time_updated"), now_ms)
                last = cur.execute(
                    "select time_updated from session_message where session_id=? order by seq desc limit 1",
                    (sid,),
                ).fetchone()
                signals["last_message_age_sec"] = (
                    age_sec(last["time_updated"], now_ms) if last else None
                )

        newest = [
            v
            for v in (
                signals.get("output_age_sec"),
                signals.get("last_message_age_sec"),
                d.get("age_sec"),
            )
            if isinstance(v, (int, float))
        ]
        newest_age = min(newest) if newest else None
        stuck = newest_age is None or newest_age > STALE_SEC
        d["signals"] = signals
        d["newest_signal_age_sec"] = newest_age
        d["verdict"] = "STUCK" if stuck else "ACTIVE"
        jobs.append(d)

    con.close()
    report = {
        "ok": all(j["verdict"] == "ACTIVE" for j in jobs),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stale_sec": STALE_SEC,
        "nonterminal_count": len(jobs),
        "jobs": jobs,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
