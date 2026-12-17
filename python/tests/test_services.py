"""`obot services`, on a systemd that is made up."""

from types import SimpleNamespace

import pytest

from obot import services


class Systemd:
    """systemctl as far as it is used: which units there are and how each is."""

    def __init__(self, **states):
        self.states, self.ran = states, []

    def __call__(self, command):
        command = [c for c in command if c != "sudo"]
        self.ran.append(command)
        what, out = command[1], ""
        if what == "list-unit-files":
            out = "".join(f"obot-{n}.service enabled\n" for n in self.states) + "obot-rig-runner.service enabled\n"
        elif what == "show":
            for n, s in self.states.items():
                if f"obot-{n}.service" in command:
                    out += "\n".join(f"{k}={v}" for k, v in {
                        "Id": f"obot-{n}.service", "ActiveState": "active", "SubState": "running", "Result": "success",
                        "UnitFileState": "enabled", "NRestarts": "0", "ActiveEnterTimestampMonotonic": "1000000",
                        "InactiveEnterTimestampMonotonic": "0", **s}.items()) + "\n\n"
        return SimpleNamespace(stdout=out, stderr="", returncode=0)


def test_what_is_installed_in_the_order_to_start_it():
    assert services.installed(Systemd(voice={}, ui={}, rtd={})) == ["rtd", "ui", "voice"]


def test_status_says_what_runs_and_what_does_not():
    said = []
    run = Systemd(rtd={}, ui={"ActiveState": "failed", "Result": "signal", "NRestarts": "3"},
                  voice={"ActiveState": "inactive", "UnitFileState": "disabled"})
    assert services.status(["rtd", "ui", "voice"], "idle", run, said.append) == 3
    _, rtd, ui, voice = said
    assert "running" in rtd and "robot idle" in rtd
    assert "failed" in ui and "ended by: signal" in ui and "3 times" in ui
    assert "stopped" in voice and "not started at boot" in voice
    assert services.status(["rtd"], "idle", run, said.append) == 0


def test_the_control_program_is_not_taken_from_an_enabled_robot():
    run, said = Systemd(rtd={}, ui={}), []
    assert services.change("restart", ["rtd", "ui"], "active", run=run, out=said.append) == 1
    assert not run.ran and "obot disable" in said[0]
    assert services.change("restart", ["ui"], "active", run=run) == 0                  # the page may be
    assert services.change("restart", ["rtd"], "active", force=True, run=run) == 0
    assert services.change("stop", ["rtd", "ui"], "idle", run=run) == 0
    assert run.ran[-1] == ["systemctl", "stop", "obot-ui.service", "obot-rtd.service"]  # the control program last


@pytest.mark.parametrize(("seconds", "word"), [(5, "5 s"), (90, "1.5 min"), (3600 * 12, "12 h"), (86400 * 3, "3.0 d")])
def test_how_long(seconds, word):
    assert services.ago(seconds) == word


def test_the_command_line(monkeypatch, capsys):
    run = Systemd(rtd={}, ui={})
    monkeypatch.setattr(services, "_run", run)
    for f in (services.installed, services.show, services.status, services.change):
        monkeypatch.setattr(f, "__defaults__", tuple(run if getattr(d, "__name__", "") == "_run" else d
                                                     for d in f.__defaults__))

    def ask(action="status", *names):
        args = SimpleNamespace(action=action, names=list(names), force=False, lines=5, follow=False)
        code = services.main(args, lambda: "idle")
        return code, "".join(capsys.readouterr())

    assert ask()[0] == 0
    assert "ui" in ask("obot-ui")[1]                         # a name by itself: how is that one?
    assert ask("restart")[0] == 2                            # nothing is restarted without saying what
    code, said = ask("restart", "voice")
    assert code == 2 and "there are: rtd, ui" in said
    assert ask("restart", "all")[0] == 0
    assert ["systemctl", "restart", "obot-rtd.service", "obot-ui.service"] in run.ran
