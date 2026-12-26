#!/usr/bin/env python3
"""Simple CLI example of a ToolAgent that manages scheduled cron/daemon jobs.

Demonstrates attaching custom OS-scheduler tools (crontab on Linux, launchd on
macOS, schtasks on Windows) to a ``ToolAgent`` for creating, inspecting, and
removing recurring background tasks.

Usage:
    python examples/cron_agent_cli.py
    python examples/cron_agent_cli.py --model gpt-4o-mini --provider openai
    python examples/cron_agent_cli.py "List my scheduled jobs"
"""

import argparse
import os
import platform
import subprocess
from typing import Dict, List, Tuple

from npcpy import ToolAgent
from npcpy.npc_sysenv import get_jobs_dir, get_logs_dir

JOBS_DIR = get_jobs_dir()
LOGS_DIR = get_logs_dir()

LAUNCHD_PREFIX = "com.job."
CRON_TAG_PREFIX = "# job:"
WIN_TASK_PREFIX = "TASK_"


def _plist_path(job_name: str, launchd_prefix: str = LAUNCHD_PREFIX) -> str:
    return os.path.expanduser(
        f"~/Library/LaunchAgents/{launchd_prefix}{job_name}.plist"
    )


def _cron_tag(job_name: str, cron_tag_prefix: str = CRON_TAG_PREFIX) -> str:
    return f"{cron_tag_prefix}{job_name}"


def _write_job_script(command: str, job_name: str, system: str) -> str:
    """Write an executable script for *command* into ``JOBS_DIR``."""
    os.makedirs(JOBS_DIR, exist_ok=True)
    if system == "Windows":
        script_path = os.path.join(JOBS_DIR, f"{job_name}.ps1")
        content = f"# scheduled job: {job_name}\n$ErrorActionPreference = 'Stop'\n{command}\n"
    else:
        script_path = os.path.join(JOBS_DIR, f"{job_name}.sh")
        content = (
            f"#!/bin/bash\n# scheduled job: {job_name}\n"
            f"set -euo pipefail\n\n{command}\n"
        )
    with open(script_path, "w") as f:
        f.write(content)
    if system != "Windows":
        os.chmod(script_path, 0o755)
    return script_path


def _schedule_launchd(
    script_path: str,
    schedule: str,
    job_name: str,
    log_path: str,
    launchd_prefix: str = LAUNCHD_PREFIX,
) -> Tuple[bool, str]:
    ppath = _plist_path(job_name, launchd_prefix=launchd_prefix)
    os.makedirs(os.path.dirname(ppath), exist_ok=True)

    parts = schedule.split()
    plist = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"'
        ' "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        "<plist version=\"1.0\">\n<dict>\n"
        "  <key>Label</key>\n"
        f"  <string>{launchd_prefix}{job_name}</string>\n"
        "  <key>ProgramArguments</key>\n  <array>\n"
        f"    <string>{script_path}</string>\n"
        "  </array>\n"
    )

    if len(parts) == 5:
        plist += "  <key>StartCalendarInterval</key>\n  <dict>\n"
        for key, idx in [
            ("Minute", 0),
            ("Hour", 1),
            ("Day", 2),
            ("Month", 3),
            ("Weekday", 4),
        ]:
            if parts[idx] != "*":
                plist += (
                    f"    <key>{key}</key>\n"
                    f"    <integer>{parts[idx]}</integer>\n"
                )
        plist += "  </dict>\n"
    else:
        try:
            interval = int(schedule)
        except ValueError:
            return False, f"Invalid launchd schedule: {schedule}"
        plist += f"  <key>StartInterval</key>\n  <integer>{interval}</integer>\n"

    plist += (
        f"  <key>StandardOutPath</key>\n  <string>{log_path}</string>\n"
        f"  <key>StandardErrorPath</key>\n  <string>{log_path}</string>\n"
        "</dict>\n</plist>\n"
    )

    with open(ppath, "w") as f:
        f.write(plist)
    r = subprocess.run(["launchctl", "load", ppath], capture_output=True, text=True)
    if r.returncode != 0:
        return False, f"Failed: {r.stderr.strip()}"
    return True, f'Scheduled "{job_name}": {schedule}'


def _unschedule_launchd(
    job_name: str, launchd_prefix: str = LAUNCHD_PREFIX
) -> Tuple[bool, str]:
    ppath = _plist_path(job_name, launchd_prefix=launchd_prefix)
    if os.path.exists(ppath):
        subprocess.run(["launchctl", "unload", ppath], capture_output=True)
        os.remove(ppath)
        return True, f'Removed "{job_name}"'
    return False, f'Job "{job_name}" not found.'


def _schedule_crontab(
    script_path: str,
    schedule: str,
    job_name: str,
    log_path: str,
    cron_tag_prefix: str = CRON_TAG_PREFIX,
) -> Tuple[bool, str]:
    r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    existing = r.stdout if r.returncode == 0 else ""
    entry = (
        f"{schedule} {script_path} >> {log_path} 2>&1 "
        f"{_cron_tag(job_name, cron_tag_prefix=cron_tag_prefix)}"
    )
    new_crontab = (existing.rstrip("\n") + "\n" if existing.strip() else "") + entry + "\n"
    p = subprocess.run(
        ["crontab", "-"], input=new_crontab, capture_output=True, text=True
    )
    if p.returncode == 0:
        return True, f'Scheduled "{job_name}": {schedule}'
    return False, f"Failed: {p.stderr.strip()}"


def _unschedule_crontab(
    job_name: str, cron_tag_prefix: str = CRON_TAG_PREFIX
) -> Tuple[bool, str]:
    r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    if r.returncode == 0:
        tag = _cron_tag(job_name, cron_tag_prefix=cron_tag_prefix)
        lines = [line for line in r.stdout.splitlines() if tag not in line]
        p = subprocess.run(
            ["crontab", "-"],
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
        )
        if p.returncode == 0:
            return True, f'Removed "{job_name}"'
        return False, f"Failed: {p.stderr.strip()}"
    return False, "No crontab found."


def _schedule_windows(
    script_path: str,
    schedule: str,
    job_name: str,
    log_path: str,
    win_task_prefix: str = WIN_TASK_PREFIX,
) -> Tuple[bool, str]:
    task_name = win_task_prefix + job_name
    cmd = (
        [
            "schtasks",
            "/create",
            "/tn",
            task_name,
            "/tr",
            f"powershell -NoProfile -ExecutionPolicy Bypass -File {script_path}",
        ]
        + schedule.split()
        + ["/f"]
    )
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        return True, f'Scheduled "{job_name}": {schedule}'
    return False, f"Failed: {r.stderr.strip()}"


def _unschedule_windows(
    job_name: str, win_task_prefix: str = WIN_TASK_PREFIX
) -> Tuple[bool, str]:
    task_name = win_task_prefix + job_name
    r = subprocess.run(
        ["schtasks", "/delete", "/tn", task_name, "/f"],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0:
        return True, f'Removed "{job_name}"'
    return False, f"Failed: {r.stderr.strip()}"


def schedule_job(name: str, schedule: str, command: str) -> str:
    """Create a script for *command* and register it with the OS scheduler.

    Args:
        name: Short identifier for the job (e.g. ``cpu_check``).
        schedule: Platform schedule expression (5-field crontab on Linux,
            5-field crontab or interval in seconds on macOS, or ``schtasks``
            flags like ``/sc minute /mo 10`` on Windows).
        command: Shell or PowerShell command to execute on each run.

    Returns:
        Human-readable status message indicating success or the scheduler error.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    system = platform.system()
    script_path = _write_job_script(command, name, system)
    log_path = os.path.join(LOGS_DIR, f"{name}.log")

    if system == "Darwin":
        ok, msg = _schedule_launchd(script_path, schedule, name, log_path)
    elif system == "Windows":
        ok, msg = _schedule_windows(script_path, schedule, name, log_path)
    else:
        ok, msg = _schedule_crontab(script_path, schedule, name, log_path)

    if not ok:
        return (
            f"Job was not created:\n"
            f"- Name: {name}\n"
            f"- Schedule: {schedule}\n"
            f"- Script: {script_path}\n"
            f"- Error: {msg}"
        )

    return (
        f"Job created successfully:\n"
        f"- Name: {name}\n"
        f"- Schedule: {schedule}\n"
        f"- Script: {script_path}\n"
        f"- Log: {log_path}"
    )


def unschedule_job(name: str) -> str:
    """Remove a previously scheduled job by *name*."""
    system = platform.system()
    if system == "Darwin":
        _, msg = _unschedule_launchd(name)
    elif system == "Windows":
        _, msg = _unschedule_windows(name)
    else:
        _, msg = _unschedule_crontab(name)
    return msg


def _collect_jobs() -> List[Dict[str, object]]:
    system = platform.system()
    jobs: List[Dict[str, object]] = []
    if system == "Darwin":
        agents = os.path.expanduser("~/Library/LaunchAgents/")
        if os.path.isdir(agents):
            for fname in sorted(os.listdir(agents)):
                if fname.startswith(LAUNCHD_PREFIX) and fname.endswith(".plist"):
                    name = fname[len(LAUNCHD_PREFIX) : -len(".plist")]
                    r = subprocess.run(
                        ["launchctl", "list", LAUNCHD_PREFIX + name],
                        capture_output=True,
                        text=True,
                    )
                    jobs.append({"name": name, "active": r.returncode == 0})
    elif system == "Windows":
        r = subprocess.run(
            ["schtasks", "/query", "/fo", "CSV", "/nh"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                if WIN_TASK_PREFIX in line:
                    parts = line.split(",")
                    if parts:
                        name = (
                            parts[0]
                            .strip('"')
                            .replace("\\" + WIN_TASK_PREFIX, "")
                            .replace(WIN_TASK_PREFIX, "")
                        )
                        jobs.append({"name": name, "active": True})
    else:
        r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                tag_pos = line.find(CRON_TAG_PREFIX)
                if tag_pos >= 0:
                    name = line[tag_pos + len(CRON_TAG_PREFIX) :].strip()
                    jobs.append({"name": name, "active": True})
    return jobs


def list_jobs() -> str:
    """List all scheduled jobs managed by this agent."""
    jobs = _collect_jobs()
    if not jobs:
        return "No scheduled jobs found."
    lines = [
        f"- {job['name']} ({'active' if job['active'] else 'inactive'})"
        for job in jobs
    ]
    return "\n".join(lines)


def job_status(name: str) -> str:
    """Return active status and recent log lines for a scheduled job."""
    jobs = {job["name"]: job["active"] for job in _collect_jobs()}
    active = bool(jobs.get(name, False))
    log_path = os.path.join(LOGS_DIR, f"{name}.log")
    recent = ""
    if os.path.exists(log_path):
        try:
            with open(log_path) as f:
                recent = "".join(f.readlines()[-10:]).strip()
        except OSError:
            pass
    status_text = (
        f"Job: {name}\n"
        f"Active: {active}\n"
        f"Log: {log_path}"
    )
    if recent:
        status_text += f"\nRecent log:\n{recent}"
    return status_text


CRON_AGENT_DIRECTIVE = (
    "You are a cron and background-task scheduling assistant. "
    "Use the provided tools (schedule_job, unschedule_job, list_jobs, job_status) "
    "to create, inspect, and remove scheduled jobs for the user. "
    "Always report the exact result or error returned by the OS scheduler."
)


def create_cron_agent(
    model: str = "llama3.2", provider: str = "ollama"
) -> ToolAgent:
    """Build a ``ToolAgent`` configured with OS job-scheduling tools."""
    return ToolAgent(
        name="cron_agent",
        primary_directive=CRON_AGENT_DIRECTIVE,
        tools=[schedule_job, unschedule_job, list_jobs, job_status],
        include_defaults=False,
        model=model,
        provider=provider,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI example of a ToolAgent managing cron/daemon jobs."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Optional one-shot request (omit to start an interactive CLI).",
    )
    parser.add_argument("--model", default="llama3.2", help="LLM model name.")
    parser.add_argument("--provider", default="ollama", help="LLM provider.")
    args = parser.parse_args()

    agent = create_cron_agent(model=args.model, provider=args.provider)
    messages: List[Dict[str, str]] = []

    if args.prompt:
        res = agent.get_llm_response(
            args.prompt, messages=messages, auto_process_tool_calls=True
        )
        print(res.get("response", ""))
        return

    print("Cron ToolAgent CLI (type 'quit' to exit)")
    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break
        res = agent.get_llm_response(
            user_input, messages=messages, auto_process_tool_calls=True
        )
        messages = res.get("messages", messages)
        print(res.get("response", ""))


if __name__ == "__main__":
    main()
