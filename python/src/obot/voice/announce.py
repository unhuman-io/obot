"""What is worth saying aloud of what happens to the robot.

`Announcer.update` is given every state the page server sends and returns the sentences to
say: when the robot is enabled or disabled, stops for an emergency stop or a fault, comes to
the end of a drive or cannot go on, when its battery is low, a camera is lost, or the
control program is not there. It says what changed, once, and not what stays as it is.
"""

from __future__ import annotations

NAV_ACTIVE = ("planning", "driving", "looking", "backing", "moving")
BATTERY_AFTER_S, BATTERY_EVERY_S = 5.0, 120.0   # low for this long before it is said; said again this often
CAMERA_AFTER_S = 8.0                            # a camera without pictures for this long is said to be lost


def plain(name: str) -> str:
    return str(name).replace("_", " ")


def faults_of(state: dict) -> list[str]:
    """The robot's faults and those of its joints, as words."""
    found = [plain(f) for f in state.get("faults") or []]
    for joint in state.get("joints") or []:
        found += [f"{plain(joint.get('name', 'a joint'))} {plain(f)}" for f in joint.get("faults") or []]
    return found


def battery_of(state: dict) -> float | None:
    """The lowest voltage a motor board on the battery measures (V), or None if none says."""
    volts = [v for v in state.get("battery_voltages", state.get("bus_voltage")) or [] if v and v > 1.0]
    return min(volts) if volts else None


class Announcer:
    def __init__(self, battery_low: float = 0.0):
        self.battery_low = battery_low
        self._mode: str | None = None
        self._running: bool | None = None
        self._nav: tuple[str, str] = ("idle", "")
        self._cameras: dict[str, float] = {}   # cameras without pictures: since when, or inf once said
        self._low_since: float | None = None
        self._low_said = -1e9

    def update(self, state: dict, now: float) -> list[str]:
        say: list[str] = []
        running = "mode" in state
        if running != self._running:
            if not running:
                say.append("the control program is not running")
            elif self._running is not None:
                say.append("the control program is running")
            self._running = running
        say += self._cameras_lost(state, now)
        if not running:
            self._mode = None
            return say

        mode, before = state["mode"], self._mode
        if mode != before:
            if mode == "estop":
                say.append("emergency stop")
            elif mode == "fault":
                say.append("fault: " + (", ".join(faults_of(state)) or "unknown"))
            elif mode == "active":
                say.append("enabled")
            elif mode == "idle" and before in ("estop", "fault"):
                say.append("faults cleared")
            elif mode == "idle" and before == "active":
                say.append("disabled")
            self._mode = mode

        # (The daemon's warnings are not said: they are of single cycles, and one of them,
        # that no command has come, is how an enabled robot nobody drives always is.)

        nav = state.get("nav") or {}
        now_nav = (nav.get("state", "idle"), nav.get("note") or "")
        was, was_note = self._nav
        if now_nav != self._nav:
            what, note = now_nav
            if was in NAV_ACTIVE and what == "arrived":
                say.append(note or "arrived")
            elif was in NAV_ACTIVE and what == "failed":
                say.append(f"I can't: {note}" if note else "that did not work")
            elif was in NAV_ACTIVE and what not in NAV_ACTIVE:
                if note and note != "stopped":   # (why, when it was not somebody saying stop)
                    say.append(note)
            elif (what in NAV_ACTIVE and note and note != was_note
                  and not note.startswith(("mapping", "looking"))):
                say.append(note)                 # "something in the way", while it drives
            self._nav = now_nav

        volts = battery_of(state)
        if self.battery_low > 0 and volts is not None and volts < self.battery_low:
            if self._low_since is None:
                self._low_since = now
            if now - self._low_since >= BATTERY_AFTER_S and now - self._low_said >= BATTERY_EVERY_S:
                self._low_said = now
                say.append(f"battery low: {volts:.0f} volts")
        else:
            self._low_since = None
        return say

    def _cameras_lost(self, state: dict, now: float) -> list[str]:
        """(Not at once: a camera that is starting has no pictures yet either.)"""
        lost = {name for name, camera in (state.get("cameras") or {}).items() if camera.get("error")}
        self._cameras = {name: self._cameras.get(name, now) for name in lost}
        say = []
        for name, since in sorted(self._cameras.items()):
            if now - since >= CAMERA_AFTER_S:
                self._cameras[name] = float("inf")
                say.append(f"camera {plain(name)} is not working")
        return say


def status(state: dict) -> str:
    """The robot's state in a sentence or two, for "robot status"."""
    if "mode" not in state:
        return "the control program is not running"
    mode = state["mode"]
    said = {"idle": "disabled", "active": "enabled", "estop": "emergency stop is on"}.get(mode, plain(mode))
    if mode == "fault":
        said = "fault: " + (", ".join(faults_of(state)) or "unknown")
    volts = battery_of(state)
    if volts is not None:
        said += f". battery {volts:.0f} volts"
    nav = state.get("nav") or {}
    if nav.get("state") in NAV_ACTIVE:
        said += ". " + ("mapping" if nav.get("exploring") else nav["state"])
    return said
