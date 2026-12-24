"""Jobs in the crontab are told apart by their whole name."""

from types import SimpleNamespace

import pytest

from npcpy.work import plan


@pytest.fixture
def crontab(monkeypatch):
    """A crontab in memory that also has an entry of the user."""
    table = SimpleNamespace(text="0 1 * * * /home/me/backup.sh\n")

    def run(cmd, input=None, **kwargs):
        if cmd == ["crontab", "-"]:
            table.text = input
        return SimpleNamespace(returncode=0, stdout=table.text, stderr="")

    monkeypatch.setattr(plan.platform, "system", lambda: "Linux")
    monkeypatch.setattr(plan.subprocess, "run", run)
    return table


def _schedule(name, schedule="0 * * * *"):
    ok, _ = plan._schedule_crontab(f"/jobs/{name}.sh", schedule, name, f"/logs/{name}.log")
    assert ok


def _names():
    return [job["name"] for job in plan.list_jobs()]


def test_removing_a_job_keeps_jobs_whose_name_starts_with_it(crontab):
    _schedule("cpu")
    _schedule("cpu_usage")

    assert plan.unschedule_job("cpu")[0]

    assert _names() == ["cpu_usage"]
    assert "/home/me/backup.sh" in crontab.text


def test_job_is_active_compares_the_whole_name(crontab):
    _schedule("cpu_usage")

    assert plan.job_is_active("cpu_usage")
    assert not plan.job_is_active("cpu")


def test_scheduling_a_job_again_replaces_its_entry(crontab):
    _schedule("cpu", "0 * * * *")
    _schedule("cpu", "*/5 * * * *")

    assert _names() == ["cpu"]
    entries = [line for line in crontab.text.splitlines() if "/jobs/cpu.sh" in line]
    assert len(entries) == 1
    assert entries[0].startswith("*/5 * * * * ")
