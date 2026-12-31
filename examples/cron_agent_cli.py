#!/usr/bin/env python3
"""Simple CLI example of a ToolAgent that manages scheduled cron/daemon jobs
and filesystem event triggers.

Demonstrates attaching custom OS-scheduler tools (crontab on Linux/macOS,
schtasks on Windows) and simple trigger tools to a ``ToolAgent``.

Usage:
    python examples/cron_agent_cli.py
    python examples/cron_agent_cli.py --model muse-glimmer --provider ollama
    python examples/cron_agent_cli.py "Schedule a job that runs every minute"

The agent decides where scripts and logs are written. By default it uses
the current working directory. The user can override a path by mentioning it
in the request.
"""

import argparse
import os
import platform
import subprocess
from typing import Dict, List, Tuple

from npcpy import ToolAgent

LAUNCHD_PREFIX = "com.job."
CRON_TAG_PREFIX = "# job:"
WIN_TASK_PREFIX = "TASK_"


def _resolve_cwd(cwd: str = None) -> str:
    return os.path.abspath(cwd or os.getcwd())


def _write_job_script(
    command: str, job_name: str, system: str, jobs_dir: str
) -> str:
    """Write an executable script for *command* into *jobs_dir*."""
    os.makedirs(jobs_dir, exist_ok=True)
    if system == "Windows":
        script_path = os.path.join(jobs_dir, f"{job_name}.ps1")
        content = (
            f"# scheduled job: {job_name}\n"
            f"$ErrorActionPreference = 'Stop'\n{command}\n"
        )
    else:
        script_path = os.path.join(jobs_dir, f"{job_name}.sh")
        content = (
            f"#!/bin/bash\n# scheduled job: {job_name}\n"
            f"set -euo pipefail\n\n{command}\n"
        )
    with open(script_path, "w") as f:
        f.write(content)
    if system != "Windows":
        os.chmod(script_path, 0o755)
    return script_path


def _cron_tag(job_name: str, cron_tag_prefix: str = CRON_TAG_PREFIX) -> str:
    return f"{cron_tag_prefix}{job_name}"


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
    new_crontab = (
        existing.rstrip("\n") + "\n" if existing.strip() else ""
    ) + entry + "\n"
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
    command: str,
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
            f"powershell -NoProfile -ExecutionPolicy Bypass -Command {command}",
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


def schedule_job(
    name: str,
    schedule: str,
    command: str,
    jobs_dir: str = None,
    logs_dir: str = None,
) -> str:
    """Create a scheduled job.

    Args:
        name: Short identifier for the job.
        schedule: Platform schedule expression (5-field crontab on Linux/macOS,
            or ``schtasks`` flags like ``/sc minute /mo 10`` on Windows).
        command: Shell or PowerShell command to execute on each run.
        jobs_dir: Directory for the wrapper script. Defaults to cwd.
        logs_dir: Directory for the job log. Defaults to cwd.

    Returns:
        Human-readable status message indicating success or the scheduler error.
    """
    jobs_dir = _resolve_cwd(jobs_dir)
    logs_dir = _resolve_cwd(logs_dir)
    os.makedirs(jobs_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    system = platform.system()
    script_path = _write_job_script(command, name, system, jobs_dir)
    log_path = os.path.join(logs_dir, f"{name}.log")

    if system == "Windows":
        ok, msg = _schedule_windows(command, schedule, name, log_path)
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
    if system == "Windows":
        _, msg = _unschedule_windows(name)
    else:
        _, msg = _unschedule_crontab(name)
    return msg


def _collect_jobs() -> List[Dict[str, object]]:
    system = platform.system()
    jobs: List[Dict[str, object]] = []
    if system == "Windows":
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


def job_status(name: str, logs_dir: str = None) -> str:
    """Return active status and recent log lines for a scheduled job."""
    jobs = {job["name"]: job["active"] for job in _collect_jobs()}
    active = bool(jobs.get(name, False))
    logs_dir = _resolve_cwd(logs_dir)
    log_path = os.path.join(logs_dir, f"{name}.log")
    recent = ""
    if os.path.exists(log_path):
        try:
            with open(log_path) as f:
                recent = "".join(f.readlines()[-10:]).strip()
        except OSError:
            pass
    status_text = f"Job: {name}\nActive: {active}\nLog: {log_path}"
    if recent:
        status_text += f"\nRecent log:\n{recent}"
    return status_text


# ---------------------------------------------------------------------------
# Trigger tools (filesystem event monitors)
# ---------------------------------------------------------------------------


def create_trigger(
    name: str,
    script: str,
    cwd: str = None,
    launchd_prefix: str = "com.trigger.",
    systemd_prefix: str = "",
    win_task_prefix: str = "TASK_",
) -> str:
    """Write a filesystem-event monitoring script and register it as a daemon.

    Args:
        name: Short identifier for the trigger.
        script: Shell/PowerShell script content to run on each filesystem event.
        cwd: Directory to write the script into. Defaults to cwd.
        launchd_prefix: macOS launchd label prefix.
        systemd_prefix: Linux systemd service name prefix.
        win_task_prefix: Windows task name prefix.

    Returns:
        Human-readable status message with paths or the scheduler error.
    """
    cwd = _resolve_cwd(cwd)
    os.makedirs(cwd, exist_ok=True)
    system = platform.system()
    log_path = os.path.join(cwd, f"trigger_{name}.log")

    if system == "Windows":
        script_path = os.path.join(cwd, f"trigger_{name}.ps1")
        with open(script_path, "w") as f:
            f.write(script)
        task_name = f"{win_task_prefix}trigger_{name}"
        cmd = [
            "schtasks",
            "/create",
            "/tn",
            task_name,
            "/tr",
            f"powershell -NoProfile -ExecutionPolicy Bypass -File {script_path}",
            "/sc",
            "onstart",
            "/ru",
            "System",
            "/f",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return f"Trigger was not created: {r.stderr.strip()}"
        subprocess.run(["schtasks", "/run", "/tn", task_name], check=False)
        return (
            f"Trigger created:\n"
            f"- Name: {name}\n"
            f"- Script: {script_path}\n"
            f"- Task: {task_name}\n"
            f"- Log: {log_path}"
        )

    if system == "Darwin":
        script_path = os.path.join(cwd, f"trigger_{name}.sh")
        with open(script_path, "w") as f:
            f.write(script)
        os.chmod(script_path, 0o755)
        plist_dir = os.path.expanduser("~/Library/LaunchAgents")
        os.makedirs(plist_dir, exist_ok=True)
        plist_path = os.path.join(plist_dir, f"{launchd_prefix}trigger_{name}.plist")
        plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{launchd_prefix}trigger_{name}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{script_path}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_path}</string>
    <key>StandardErrorPath</key>
    <string>{log_path}</string>
</dict>
</plist>"""
        with open(plist_path, "w") as f:
            f.write(plist)
        subprocess.run(["launchctl", "unload", plist_path], capture_output=True)
        r = subprocess.run(["launchctl", "load", plist_path], capture_output=True, text=True)
        if r.returncode != 0:
            return f"Trigger was not created: {r.stderr.strip()}"
        return (
            f"Trigger created:\n"
            f"- Name: {name}\n"
            f"- Script: {script_path}\n"
            f"- Launchd: {plist_path}\n"
            f"- Log: {log_path}"
        )

    # Linux
    script_path = os.path.join(cwd, f"trigger_{name}.sh")
    with open(script_path, "w") as f:
        f.write(script)
    os.chmod(script_path, 0o755)
    service_dir = os.path.expanduser("~/.config/systemd/user")
    os.makedirs(service_dir, exist_ok=True)
    service_path = os.path.join(
        service_dir, f"{systemd_prefix}trigger_{name}.service"
    )
    service = f"""[Unit]
Description=Trigger {name}
After=network.target

[Service]
Type=simple
ExecStart={script_path}
Restart=always
StandardOutput=append:{log_path}
StandardError=append:{log_path}

[Install]
WantedBy=default.target
"""
    with open(service_path, "w") as f:
        f.write(service)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    subprocess.run(
        ["systemctl", "--user", "enable", f"{systemd_prefix}trigger_{name}.service"],
        check=False,
    )
    r = subprocess.run(
        ["systemctl", "--user", "start", f"{systemd_prefix}trigger_{name}.service"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return f"Trigger was not created: {r.stderr.strip()}"
    return (
        f"Trigger created:\n"
        f"- Name: {name}\n"
        f"- Script: {script_path}\n"
        f"- Service: {service_path}\n"
        f"- Log: {log_path}"
    )


def remove_trigger(
    name: str,
    cwd: str = None,
    launchd_prefix: str = "com.trigger.",
    systemd_prefix: str = "",
    win_task_prefix: str = "TASK_",
) -> str:
    """Remove a previously created trigger by *name*."""
    cwd = _resolve_cwd(cwd)
    system = platform.system()

    if system == "Windows":
        task_name = f"{win_task_prefix}trigger_{name}"
        subprocess.run(
            ["schtasks", "/end", "/tn", task_name], capture_output=True
        )
        r = subprocess.run(
            ["schtasks", "/delete", "/tn", task_name, "/f"],
            capture_output=True,
            text=True,
        )
        script_path = os.path.join(cwd, f"trigger_{name}.ps1")
        if os.path.exists(script_path):
            os.remove(script_path)
        if r.returncode != 0:
            return f"Failed to remove trigger: {r.stderr.strip()}"
        return f'Removed Windows trigger "{name}"'

    if system == "Darwin":
        plist_path = os.path.expanduser(
            f"~/Library/LaunchAgents/{launchd_prefix}trigger_{name}.plist"
        )
        if os.path.exists(plist_path):
            subprocess.run(["launchctl", "unload", plist_path], capture_output=True)
            os.remove(plist_path)
        script_path = os.path.join(cwd, f"trigger_{name}.sh")
        if os.path.exists(script_path):
            os.remove(script_path)
        return f'Removed macOS trigger "{name}"'

    # Linux
    service_name = f"{systemd_prefix}trigger_{name}.service"
    subprocess.run(
        ["systemctl", "--user", "stop", service_name], capture_output=True
    )
    subprocess.run(
        ["systemctl", "--user", "disable", service_name], capture_output=True
    )
    service_path = os.path.expanduser(
        f"~/.config/systemd/user/{service_name}"
    )
    if os.path.exists(service_path):
        os.remove(service_path)
    script_path = os.path.join(cwd, f"trigger_{name}.sh")
    if os.path.exists(script_path):
        os.remove(script_path)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    return f'Removed Linux trigger "{name}"'


CRON_AGENT_DIRECTIVE = (
    "You are a workflow automation assistant. "
    "Use the provided tools (schedule_job, unschedule_job, list_jobs, job_status, "
    "create_trigger, remove_trigger) to create, inspect, and remove scheduled jobs "
    "and filesystem-event triggers for the user. "
    "Always report the exact result or error returned by the OS scheduler."
)


def create_cron_agent(
    model: str = "muse-glimmer", provider: str = "ollama"
) -> ToolAgent:
    """Build a ``ToolAgent`` configured with OS job-scheduling and trigger tools."""
    return ToolAgent(
        name="cron_agent",
        primary_directive=CRON_AGENT_DIRECTIVE,
        tools=[
            schedule_job,
            unschedule_job,
            list_jobs,
            job_status,
            create_trigger,
            remove_trigger,
        ],
        include_defaults=False,
        model=model,
        provider=provider,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI example of a ToolAgent managing cron jobs and triggers."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Optional one-shot request (omit to start an interactive CLI).",
    )
    parser.add_argument("--model", default="muse-glimmer", help="LLM model name.")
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

    print("Cron/Trigger ToolAgent CLI (type 'quit' to exit)")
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
