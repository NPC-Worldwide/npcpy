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


def test_work_trigger_module_removed():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("npcpy.work.trigger")


def test_create_cron_agent_registers_tools():
    mod = _load_example()
    agent = mod.create_cron_agent(model="llama3.2", provider="ollama")
    tool_names = set(agent.tool_map.keys())
    assert {
        "schedule_job",
        "unschedule_job",
        "list_jobs",
        "job_status",
        "create_trigger",
        "remove_trigger",
    } <= tool_names


def test_schedule_job_linux_reports_crontab_rejection(monkeypatch, tmp_path):
    mod = _load_example()
    jobs_dir = str(tmp_path / "jobs")
    logs_dir = str(tmp_path / "logs")
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")

    def fake_run(cmd, **kwargs):
        if cmd == ["crontab", "-l"]:
            return MagicMock(returncode=0, stdout="", stderr="")
        return MagicMock(returncode=1, stdout="", stderr="bad minute")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    out = mod.schedule_job("hi", "99 25 * * *", "echo hi", jobs_dir=jobs_dir, logs_dir=logs_dir)
    assert "Job was not created" in out
    assert "Job created successfully" not in out
    assert "bad minute" in out


def test_schedule_job_linux_success(monkeypatch, tmp_path):
    mod = _load_example()
    jobs_dir = str(tmp_path / "jobs")
    logs_dir = str(tmp_path / "logs")
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kwargs: MagicMock(returncode=0, stdout="", stderr=""),
    )

    out = mod.schedule_job("hi", "*/5 * * * *", "echo hi", jobs_dir=jobs_dir, logs_dir=logs_dir)
    assert "Job created successfully" in out
    assert (tmp_path / "jobs" / "hi.sh").is_file()


def test_schedule_job_windows_reports_schtasks_rejection(monkeypatch, tmp_path):
    mod = _load_example()
    jobs_dir = str(tmp_path / "jobs")
    logs_dir = str(tmp_path / "logs")
    monkeypatch.setattr(mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kwargs: MagicMock(returncode=1, stdout="", stderr="ERROR: Invalid syntax."),
    )

    out = mod.schedule_job("hi", "/sc bogus", "Write-Output hi", jobs_dir=jobs_dir, logs_dir=logs_dir)
    assert "Job was not created" in out
    assert "Job created successfully" not in out
    assert "Invalid syntax" in out


def test_create_trigger_writes_script_and_service(monkeypatch, tmp_path):
    mod = _load_example()
    cwd = str(tmp_path)
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")

    ran = {}

    def fake_run(cmd, **kwargs):
        ran["cmd"] = cmd
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    script = "#!/bin/bash\necho hello\n"
    out = mod.create_trigger("hi", script, cwd=cwd, systemd_prefix="test-")
    assert "Trigger created" in out
    assert (tmp_path / "trigger_hi.sh").is_file()
    assert ran.get("cmd", [])[:3] == ["systemctl", "--user", "start"]


def test_remove_trigger_removes_files(monkeypatch, tmp_path):
    mod = _load_example()
    cwd = str(tmp_path)
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kwargs: MagicMock(returncode=0, stdout="", stderr=""),
    )

    script_path = tmp_path / "trigger_bye.sh"
    service_path = tmp_path / "test-trigger_bye.service"
    script_path.write_text("#!/bin/bash\n")
    service_path.write_text("[Unit]\n")

    out = mod.remove_trigger("bye", cwd=cwd, systemd_prefix="test-")
    assert 'Removed Linux trigger "bye"' in out
    assert not script_path.is_file()


def test_list_and_unschedule_jobs_linux(monkeypatch, tmp_path):
    mod = _load_example()
    logs_dir = str(tmp_path / "logs")
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")

    crontab_text = "*/5 * * * * /tmp/hi.sh >> /tmp/hi.log 2>&1 # job:hi\n"

    def fake_run(cmd, **kwargs):
        if cmd == ["crontab", "-l"]:
            return MagicMock(returncode=0, stdout=crontab_text, stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    listed = mod.list_jobs()
    assert "hi (active)" in listed

    status = mod.job_status("hi", logs_dir=logs_dir)
    assert "Active: True" in status

    removed = mod.unschedule_job("hi")
    assert 'Removed "hi"' in removed
