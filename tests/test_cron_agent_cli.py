import importlib
import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest


EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "cron_agent_cli.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("cron_agent_cli", EXAMPLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_work_plan_module_removed():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("npcpy.work.plan")


def test_create_cron_agent_registers_tools():
    mod = _load_example()
    agent = mod.create_cron_agent(model="llama3.2", provider="ollama")
    tool_names = set(agent.tool_map.keys())
    assert {"schedule_job", "unschedule_job", "list_jobs", "job_status"} <= tool_names


def test_schedule_job_linux_reports_crontab_rejection(monkeypatch, tmp_path):
    mod = _load_example()
    monkeypatch.setattr(mod, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(mod, "LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")

    def fake_run(cmd, **kwargs):
        if cmd == ["crontab", "-l"]:
            return MagicMock(returncode=0, stdout="", stderr="")
        return MagicMock(returncode=1, stdout="", stderr="bad minute")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    out = mod.schedule_job("hi", "99 25 * * *", "echo hi")
    assert "Job was not created" in out
    assert "Job created successfully" not in out
    assert "bad minute" in out


def test_schedule_job_linux_success(monkeypatch, tmp_path):
    mod = _load_example()
    monkeypatch.setattr(mod, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(mod, "LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kwargs: MagicMock(returncode=0, stdout="", stderr=""),
    )

    out = mod.schedule_job("hi", "*/5 * * * *", "echo hi")
    assert "Job created successfully" in out
    assert (tmp_path / "jobs" / "hi.sh").is_file()


def test_schedule_job_windows_reports_schtasks_rejection(monkeypatch, tmp_path):
    mod = _load_example()
    monkeypatch.setattr(mod, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(mod, "LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kwargs: MagicMock(returncode=1, stdout="", stderr="ERROR: Invalid syntax."),
    )

    out = mod.schedule_job("hi", "/sc bogus", "Write-Output hi")
    assert "Job was not created" in out
    assert "Job created successfully" not in out
    assert "Invalid syntax" in out


def test_schedule_job_darwin_rejects_invalid_schedule(monkeypatch, tmp_path):
    mod = _load_example()
    monkeypatch.setattr(mod, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(mod, "LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        mod, "_plist_path", lambda name, launchd_prefix="com.job.": str(tmp_path / f"{name}.plist")
    )

    out = mod.schedule_job("hi", "not-a-number", "echo hi")
    assert "Job was not created" in out
    assert "Invalid launchd schedule" in out


def test_list_and_unschedule_jobs_linux(monkeypatch, tmp_path):
    mod = _load_example()
    monkeypatch.setattr(mod, "LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")

    crontab_text = "*/5 * * * * /tmp/hi.sh >> /tmp/hi.log 2>&1 # job:hi\n"

    def fake_run(cmd, **kwargs):
        if cmd == ["crontab", "-l"]:
            return MagicMock(returncode=0, stdout=crontab_text, stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    listed = mod.list_jobs()
    assert "hi (active)" in listed

    status = mod.job_status("hi")
    assert "Active: True" in status

    removed = mod.unschedule_job("hi")
    assert 'Removed "hi"' in removed
