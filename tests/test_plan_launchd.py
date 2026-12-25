"""Cron expressions become schedules that launchd can run."""

import plistlib
from types import SimpleNamespace

import pytest

from npcpy.work import plan


@pytest.fixture
def launchd(monkeypatch, tmp_path):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd[1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(plan, "_plist_path", lambda name, launchd_prefix="": str(tmp_path / f"{name}.plist"))
    monkeypatch.setattr(plan.subprocess, "run", run)
    return SimpleNamespace(calls=calls, plist=tmp_path / "demo.plist")


def _schedule(schedule):
    return plan._schedule_launchd("/jobs/a & b.sh", schedule, "demo", "/logs/demo.log")


@pytest.mark.parametrize(
    ("schedule", "entries"),
    [
        ("* * * * *", [{}]),
        ("30 8 * * *", [{"Minute": 30, "Hour": 8}]),
        ("*/20 * * * *", [{"Minute": 0}, {"Minute": 20}, {"Minute": 40}]),
        ("0 9 * * mon-wed", [{"Minute": 0, "Hour": 9, "Weekday": day} for day in (1, 2, 3)]),
        ("0 0 * * 0,7", [{"Minute": 0, "Hour": 0, "Weekday": 0}]),
        ("0 0 1 jan,jul *", [{"Minute": 0, "Hour": 0, "Day": 1, "Month": month} for month in (1, 7)]),
        ("0-59 0-23 * 1-12 *", [{}]),
        ("0 0 1 * 5", [{"Minute": 0, "Hour": 0, "Day": 1}, {"Minute": 0, "Hour": 0, "Weekday": 5}]),
    ],
)
def test_cron_expression(launchd, schedule, entries):
    ok, _ = _schedule(schedule)

    assert ok
    job = plistlib.loads(launchd.plist.read_bytes())
    assert job["StartCalendarInterval"] == entries
    assert job["ProgramArguments"] == ["/jobs/a & b.sh"]


def test_interval_in_seconds(launchd):
    assert _schedule("600")[0]
    assert plistlib.loads(launchd.plist.read_bytes())["StartInterval"] == 600


@pytest.mark.parametrize("schedule", ["@daily", "", "0", "61 * * * *", "*/0 * * * *", "5-1 * * * *", "x * * * *"])
def test_unusable_schedule_is_reported(launchd, schedule):
    ok, message = _schedule(schedule)

    assert not ok
    assert message.startswith("Failed: ")
    assert not launchd.plist.exists()
    assert launchd.calls == []


def test_scheduling_again_replaces_the_loaded_job(launchd):
    _schedule("0 8 * * *")
    _schedule("0 20 * * *")

    assert launchd.calls == ["load", "unload", "load"]
