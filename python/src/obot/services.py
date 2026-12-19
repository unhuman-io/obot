"""The robot's services: what runs, and starting, stopping and restarting them (`obot services`).

They are systemd units (deploy/*.service): `rtd` is the control program obot-rtd, `ui` the
operator page, `voice` the spoken commands, `oled` the small display. Changing one needs sudo.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

# In the order to start them: the others talk to the first, or to the page.
WHAT = {"rtd": "control program: the motors", "ui": "operator page, cameras, map",
        "voice": "spoken commands", "oled": "small display"}
ACTIONS = ("status", "start", "stop", "restart", "logs")
PROPERTIES = ("Id", "ActiveState", "SubState", "UnitFileState", "MainPID", "NRestarts", "Result",
              "ActiveEnterTimestampMonotonic", "InactiveEnterTimestampMonotonic")


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, errors="replace")


def _sudo(command: list[str]) -> list[str]:
    return command if os.geteuid() == 0 else ["sudo", *command]


def unit(name: str) -> str:
    """rtd, obot-rtd or obot-rtd.service: obot-rtd."""
    name = name.removesuffix(".service")
    return name if name.startswith("obot-") else "obot-" + name


def installed(run=_run) -> list[str]:
    """The services this computer has, by their short names, in the order to start them."""
    listed = run(["systemctl", "list-unit-files", "obot-*.service", "--no-legend", "--no-pager"]).stdout
    units = {line.split()[0] for line in listed.splitlines() if line.strip()}
    return [name for name in WHAT if unit(name) + ".service" in units]


def show(names: list[str], run=_run) -> dict[str, dict]:
    """systemd's word on each."""
    out = run(["systemctl", "show", "-p", ",".join(PROPERTIES), *(unit(n) + ".service" for n in names)]).stdout
    found = {}
    for block in out.strip().split("\n\n"):
        values = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        found[values.get("Id", "")] = values
    return {n: found.get(unit(n) + ".service", {}) for n in names}


def ago(seconds: float) -> str:
    for size, word in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= size:
            return f"{seconds / size:.0f} {word}" if seconds >= 10 * size else f"{seconds / size:.1f} {word}"
    return f"{max(0.0, seconds):.0f} s"


def line(name: str, s: dict, now: float, detail: str = "") -> str:
    """One service on one line. `now`: the monotonic clock, which systemd's times are in."""
    active = s.get("ActiveState", "unknown")
    state = {"active": "running", "inactive": "stopped"}.get(active, active)
    if active == "activating" and s.get("SubState") == "auto-restart":
        state = "failing"   # systemd starts it again and again
    since = s.get("ActiveEnterTimestampMonotonic" if active == "active" else "InactiveEnterTimestampMonotonic", "0")
    when = ago(now - int(since) / 1e6) if since.isdigit() and int(since) else "-"
    notes = [detail] if detail else []
    if active != "active" and s.get("Result", "success") != "success":
        notes.append(f"ended by: {s['Result']}")
    if s.get("NRestarts", "0") not in ("0", ""):
        notes.append(f"started again by itself {s['NRestarts']} times")
    if s.get("UnitFileState") not in ("enabled", None):
        notes.append("not started at boot")
    return f"{name:<7}{state:<11}{when:>9}   {WHAT.get(name, ''):<31}{'; '.join(notes)}".rstrip()


def status(names: list[str], mode: str | None, run=_run, out=print) -> int:
    """Prints them; 0 if all run. `mode`: the robot's, if the control program says."""
    states = show(names, run)
    out(f"{'':<7}{'':<11}{'for':>9}")
    for n in names:
        detail = ""
        if n == "rtd" and states[n].get("ActiveState") == "active":
            detail = f"robot {mode}" if mode else "says nothing yet"
        out(line(n, states[n], time.monotonic(), detail))
    return 0 if all(s.get("ActiveState") == "active" for s in states.values()) else 3


def change(action: str, names: list[str], mode: str | None, force: bool = False, run=_run, out=print) -> int:
    """Start, stop or restart them. With the robot enabled the control program is left alone:
    without it an arm falls and the wheels turn freely."""
    if "rtd" in names and action != "start" and mode == "active" and not force:
        out("the robot is enabled: without its control program an arm falls and the wheels turn freely. "
            "`obot disable` first, or --force")
        return 1
    order = names if action != "stop" else names[::-1]
    done = run(_sudo(["systemctl", action, *(unit(n) + ".service" for n in order)]))
    if done.returncode:
        out((done.stderr or done.stdout).strip() or f"systemctl {action} failed ({done.returncode})")
    return done.returncode


def logs(names: list[str], lines: int, follow: bool) -> int:
    command = ["journalctl", "--no-pager", "-n", str(lines), *(a for n in names for a in ("-u", unit(n)))]
    try:
        return subprocess.call(_sudo(command + (["-f"] if follow else [])))
    except KeyboardInterrupt:
        return 0


def main(args, robot_mode) -> int:
    """`robot_mode()`: the robot's mode as a word, or None if the control program does not run."""
    try:
        have = installed()
    except FileNotFoundError:
        print("this computer has no systemd", file=sys.stderr)
        return 2
    action, wanted = args.action, args.names
    if action not in ACTIONS:   # `obot services ui`: how is that one?
        action, wanted = "status", [action, *wanted]
    names = have if not wanted or "all" in wanted else [unit(n).removeprefix("obot-") for n in wanted]
    unknown = [n for n in names if n not in have]
    if unknown or not names:
        print(f"no service {', '.join(unknown) or 'is installed'} here; there are: {', '.join(have) or 'none'}",
              file=sys.stderr)
        return 2
    names.sort(key=list(WHAT).index)
    if action == "logs":
        return logs(names, args.lines, args.follow)
    if action != "status":
        if not wanted:
            print(f"which? one or more of {', '.join(have)}, or all", file=sys.stderr)
            return 2
        failed = change(action, names, robot_mode(), args.force)
        if failed:
            return failed
        if action != "stop" and "rtd" in names:   # (it takes a moment to find its motors)
            end = time.monotonic() + 5
            while robot_mode() is None and time.monotonic() < end:
                time.sleep(0.2)
        names = have
    code = status(names, robot_mode())
    return code if action == "status" else 0
