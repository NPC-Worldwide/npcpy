"""/plan only reports a job as created when the OS scheduler accepted it."""

from types import SimpleNamespace

import pytest

from npcpy.work import plan

REJECTED = {
    "Linux": (["crontab", "-"], "99 25 * * *", '"-":0: bad minute'),
    "Windows": (["schtasks", "/create"], "/sc minute /mo 0", "ERROR: Invalid value for /MO option."),
}


def _run_plan(monkeypatch, tmp_path, system, returncode):
    command, schedule, error = REJECTED[system]

    def run(cmd, **kwargs):
        if cmd[:2] == command:
            return SimpleNamespace(returncode=returncode, stdout="", stderr=error if returncode else "")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    job = {"script": "echo hi", "schedule": schedule, "description": "Say hi", "name": "hi"}
    monkeypatch.setattr(plan, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(plan, "LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(plan, "get_llm_response", lambda *args, **kwargs: {"response": job})
    monkeypatch.setattr(plan, "platform", SimpleNamespace(system=lambda: system))
    monkeypatch.setattr(plan, "subprocess", SimpleNamespace(run=run))
    messages = [{"role": "user", "content": "say hi"}]
    result = plan.execute_plan_command("/plan say hi", messages=messages)
    assert result["messages"] is messages
    return result["output"]


@pytest.mark.parametrize("system", REJECTED)
def test_rejected_schedule_is_reported(monkeypatch, tmp_path, system):
    _, schedule, error = REJECTED[system]

    output = _run_plan(monkeypatch, tmp_path, system, returncode=1)

    assert "created successfully" not in output
    assert schedule in output
    assert error in output


@pytest.mark.parametrize("system", REJECTED)
def test_accepted_schedule_is_reported_as_created(monkeypatch, tmp_path, system):
    output = _run_plan(monkeypatch, tmp_path, system, returncode=0)

    assert output.startswith("Job created successfully:")
