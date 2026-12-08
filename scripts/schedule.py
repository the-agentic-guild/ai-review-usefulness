"""Create, show, or remove a daily sync schedule (macOS launchd or Linux cron)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional
from xml.sax.saxutils import escape as xml_escape

PLIST_LABEL = "com.ai-review-usefulness.daily-sync"


def _plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{PLIST_LABEL}.plist"


def _sync_command(work_dir: Path) -> List[str]:
    return [
        sys.executable,
        "-m",
        "scripts.sync",
        "--work-dir",
        str(work_dir),
        "sync",
        "--incremental",
    ]


def build_launchd_plist(skill_root: Path, work_dir: Path, hour: int = 8, minute: int = 0) -> str:
    cmd = _sync_command(work_dir)
    args_xml = "\n".join(f"    <string>{xml_escape(a)}</string>" for a in cmd)
    log_path = work_dir / ".review-metrics" / "sync-schedule.log"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{xml_escape(PLIST_LABEL)}</string>
  <key>WorkingDirectory</key>
  <string>{xml_escape(str(skill_root))}</string>
  <key>ProgramArguments</key>
  <array>
{args_xml}
  </array>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>{hour}</integer>
    <key>Minute</key>
    <integer>{minute}</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>{xml_escape(str(log_path))}</string>
  <key>StandardErrorPath</key>
  <string>{xml_escape(str(log_path))}</string>
</dict>
</plist>
"""


def build_cron_line(skill_root: Path, work_dir: Path, hour: int = 8, minute: int = 0) -> str:
    cmd_str = " ".join(shlex.quote(a) for a in _sync_command(work_dir))
    log_path = work_dir / ".review-metrics" / "sync-schedule.log"
    return (
        f"{minute} {hour} * * * cd {shlex.quote(str(skill_root))} && "
        f"{cmd_str} >> {shlex.quote(str(log_path))} 2>&1 # {PLIST_LABEL}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="schedule.py")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--action", choices=["show", "install", "remove"], default="show")
    p.add_argument("--hour", type=int, default=8)
    p.add_argument("--minute", type=int, default=0)
    args = p.parse_args(argv)

    skill_root = Path(__file__).resolve().parent.parent
    work_dir = Path(args.work_dir).expanduser().resolve()
    system = platform.system()

    if system == "Darwin":
        plist = _plist_path()
        if args.action == "show":
            print(
                json.dumps(
                    {
                        "platform": "macOS (launchd)",
                        "installed": plist.exists(),
                        "plist_path": str(plist),
                        "command": " ".join(shlex.quote(a) for a in _sync_command(work_dir)),
                    },
                    indent=2,
                )
            )
            return 0
        if args.action == "install":
            plist.parent.mkdir(parents=True, exist_ok=True)
            plist.write_text(build_launchd_plist(skill_root, work_dir, args.hour, args.minute), encoding="utf-8")
            subprocess.run(["launchctl", "unload", str(plist)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            res = subprocess.run(["launchctl", "load", str(plist)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            print(json.dumps({"ok": res.returncode == 0, "plist_path": str(plist), "stderr": res.stderr.strip()}, indent=2))
            return 0 if res.returncode == 0 else 1
        if args.action == "remove":
            if plist.exists():
                subprocess.run(["launchctl", "unload", str(plist)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                plist.unlink()
            print(json.dumps({"ok": True, "removed": str(plist)}, indent=2))
            return 0

    # Linux / other POSIX: print crontab line
    cron_line = build_cron_line(skill_root, work_dir, args.hour, args.minute)
    print(json.dumps({"platform": system, "cron_line": cron_line}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
