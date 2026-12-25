
import itertools
import platform
import plistlib
import shutil
import sys

from npcpy.llm_funcs import get_llm_response

import subprocess
import os
import tempfile

from typing import Any

from npcpy.npc_sysenv import get_jobs_dir, get_logs_dir

JOBS_DIR = get_jobs_dir()
LOGS_DIR = get_logs_dir()

def _npc_bin_path():
    """Full path to the ``npc`` binary in the current environment."""
    candidate = os.path.join(os.path.dirname(sys.executable), 'npc')
    if os.path.isfile(candidate):
        return candidate
    return shutil.which('npc') or 'npc'

def _plist_path(job_name, launchd_prefix='com.job.'):
    return os.path.expanduser(
        '~/Library/LaunchAgents/' + launchd_prefix + job_name + '.plist'
    )

def _cron_tag(job_name, cron_tag_prefix='# job:'):
    return cron_tag_prefix + job_name

def compile_job_script(command, job_name):
    """Turn *command* into a self-contained executable bash script.

    The command is a jinx name + args. The compiled script calls the ``npc``
    binary with its full absolute path so it works in a minimal cron environment.

    Returns the path to the generated script.
    """
    os.makedirs(JOBS_DIR, exist_ok=True)
    script_path = os.path.join(JOBS_DIR, job_name + '.sh')
    npc = _npc_bin_path()
    with open(script_path, 'w') as f:
        f.write('#!/bin/bash\n# scheduled job: ' + job_name
                + '\nset -euo pipefail\n\n'
                + npc + ' ' + command.lstrip('/') + '\n')
    os.chmod(script_path, 0o755)
    return script_path

def schedule_job(schedule, command, job_name,
                 launchd_prefix='com.job.',
                 cron_tag_prefix='# job:',
                 win_task_prefix='TASK_'):
    """Compile *command* and register it with the OS scheduler.

    Returns ``(success: bool, message: str)``.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    script_path = compile_job_script(command, job_name)
    log_path = os.path.join(LOGS_DIR, job_name + '.log')
    system = platform.system()

    if system == 'Darwin':
        return _schedule_launchd(script_path, schedule, job_name, log_path,
                                 launchd_prefix=launchd_prefix)
    elif system == 'Windows':
        return _schedule_windows(script_path, schedule, job_name, log_path,
                                 win_task_prefix=win_task_prefix)
    return _schedule_crontab(script_path, schedule, job_name, log_path,
                             cron_tag_prefix=cron_tag_prefix)

def unschedule_job(job_name,
                   launchd_prefix='com.job.',
                   cron_tag_prefix='# job:',
                   win_task_prefix='TASK_'):
    """Remove a scheduled job. Returns ``(success, message)``."""
    system = platform.system()
    if system == 'Darwin':
        return _unschedule_launchd(job_name, launchd_prefix=launchd_prefix)
    elif system == 'Windows':
        return _unschedule_windows(job_name, win_task_prefix=win_task_prefix)
    return _unschedule_crontab(job_name, cron_tag_prefix=cron_tag_prefix)

def list_jobs(launchd_prefix='com.job.',
              cron_tag_prefix='# job:',
              win_task_prefix='TASK_'):
    """Return a list of ``{'name': …, 'active': bool}`` for all scheduled jobs."""
    system = platform.system()
    jobs = []
    if system == 'Darwin':
        agents = os.path.expanduser('~/Library/LaunchAgents/')
        if os.path.isdir(agents):
            for f in sorted(os.listdir(agents)):
                if f.startswith(launchd_prefix) and f.endswith('.plist'):
                    name = f.replace(launchd_prefix, '').replace('.plist', '')
                    r = subprocess.run(
                        ['launchctl', 'list', launchd_prefix + name],
                        capture_output=True, text=True,
                    )
                    jobs.append({'name': name, 'active': r.returncode == 0})
    elif system == 'Windows':
        r = subprocess.run(
            ['schtasks', '/query', '/fo', 'CSV', '/nh'],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                if win_task_prefix in line:
                    parts = line.split(',')
                    if parts:
                        name = parts[0].strip('"').replace('\\' + win_task_prefix, '').replace(win_task_prefix, '')
                        jobs.append({'name': name, 'active': True})
    else:
        r = subprocess.run(['crontab', '-l'], capture_output=True, text=True)
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                tag_pos = line.find(cron_tag_prefix)
                if tag_pos >= 0:
                    name = line[tag_pos + len(cron_tag_prefix):].strip()
                    jobs.append({'name': name, 'active': True})
    return jobs

def job_is_active(job_name,
                  launchd_prefix='com.job.',
                  cron_tag_prefix='# job:',
                  win_task_prefix='TASK_'):
    """Quick check whether *job_name* is currently scheduled."""
    system = platform.system()
    if system == 'Darwin':
        return os.path.exists(_plist_path(job_name, launchd_prefix=launchd_prefix))
    elif system == 'Windows':
        r = subprocess.run(
            ['schtasks', '/query', '/tn', win_task_prefix + job_name],
            capture_output=True, text=True,
        )
        return r.returncode == 0
    r = subprocess.run(['crontab', '-l'], capture_output=True, text=True)
    if r.returncode == 0:
        return any(_cron_tag(job_name, cron_tag_prefix=cron_tag_prefix) in l for l in r.stdout.splitlines())
    return False

def job_status(job_name,
               launchd_prefix='com.job.',
               cron_tag_prefix='# job:',
               win_task_prefix='TASK_'):
    """Detailed status dict for a job."""
    log_path = os.path.join(LOGS_DIR, job_name + '.log')
    info = {
        'name': job_name,
        'active': job_is_active(job_name,
                                launchd_prefix=launchd_prefix,
                                cron_tag_prefix=cron_tag_prefix,
                                win_task_prefix=win_task_prefix),
        'log': log_path,
        'recent_log': [],
    }
    if os.path.exists(log_path):
        try:
            with open(log_path) as f:
                info['recent_log'] = f.readlines()[-10:]
        except OSError:
            pass
    return info

_CRON_FIELDS = (
    ('Minute', 0, 59, ()),
    ('Hour', 0, 23, ()),
    ('Day', 1, 31, ()),
    ('Month', 1, 12, 'jan feb mar apr may jun jul aug sep oct nov dec'.split()),
    ('Weekday', 0, 7, 'sun mon tue wed thu fri sat'.split()),
)

def _cron_values(field, low, high, names=()):
    """The sorted values a cron field stands for. Raises ValueError if it is not valid."""
    values = set()
    for part in field.lower().split(','):
        span, slash, step = part.partition('/')
        step = int(step) if slash else 1
        first, dash, last = span.partition('-')
        if span == '*':
            start, end = low, high
        else:
            start, end = (
                names.index(v) + low if v in names else int(v)
                for v in (first, last if dash else first)
            )
            if slash and not dash:
                end = high
        if step < 1 or not low <= start <= end <= high:
            raise ValueError('invalid cron field: ' + field)
        values.update(range(start, end + 1, step))
    return sorted(values)

def _launchd_schedule(schedule):
    """The launchd keys for a cron expression or an interval in seconds.

    launchd takes one integer per key, so each combination of values gets its
    own entry. Raises ValueError if *schedule* is neither.
    """
    fields = schedule.split()
    if len(fields) != 5:
        seconds = int(schedule)
        if seconds < 1:
            raise ValueError('invalid interval: ' + schedule)
        return {'StartInterval': seconds}
    choices = {}
    for field, (key, low, high, names) in zip(fields, _CRON_FIELDS):
        values = _cron_values(field, low, high, names)
        if key == 'Weekday':
            values = sorted({v % 7 for v in values})
            high = 6
        # A day field written as the full range still counts next to the other one.
        written_out = key in ('Day', 'Weekday') and not field.startswith('*')
        if len(values) <= high - low or written_out:
            choices[key] = values
    if 'Day' in choices and 'Weekday' in choices:
        # Like cron, run on a day that matches either one.
        groups = [{k: v for k, v in choices.items() if k != skip} for skip in ('Weekday', 'Day')]
    else:
        groups = [choices]
    return {'StartCalendarInterval': [
        dict(zip(group, values)) for group in groups for values in itertools.product(*group.values())
    ]}

def _schedule_launchd(script_path, schedule, job_name, log_path,
                      launchd_prefix='com.job.'):
    try:
        when = _launchd_schedule(schedule)
    except ValueError as e:
        return False, 'Failed: launchd cannot run "' + schedule + '" (' + str(e) + ')'

    ppath = _plist_path(job_name, launchd_prefix=launchd_prefix)
    os.makedirs(os.path.dirname(ppath), exist_ok=True)
    if os.path.exists(ppath):
        # launchd keeps the old schedule of a job that is still loaded.
        subprocess.run(['launchctl', 'unload', ppath], capture_output=True)
    with open(ppath, 'wb') as f:
        plistlib.dump({
            'Label': launchd_prefix + job_name,
            'ProgramArguments': [script_path],
            **when,
            'StandardOutPath': log_path,
            'StandardErrorPath': log_path,
        }, f, sort_keys=False)
    subprocess.run(['launchctl', 'load', ppath], capture_output=True)
    return True, 'Scheduled "' + job_name + '": ' + schedule

def _unschedule_launchd(job_name, launchd_prefix='com.job.'):
    ppath = _plist_path(job_name, launchd_prefix=launchd_prefix)
    if os.path.exists(ppath):
        subprocess.run(['launchctl', 'unload', ppath], capture_output=True)
        os.remove(ppath)
        return True, 'Removed "' + job_name + '"'
    return False, 'Job "' + job_name + '" not found.'

def _schedule_crontab(script_path, schedule, job_name, log_path,
                      cron_tag_prefix='# job:'):
    r = subprocess.run(['crontab', '-l'], capture_output=True, text=True)
    existing = r.stdout if r.returncode == 0 else ''
    entry = schedule + ' ' + script_path + ' >> ' + log_path + ' 2>&1 ' + _cron_tag(job_name, cron_tag_prefix=cron_tag_prefix)
    new_crontab = existing.rstrip('\n') + '\n' + entry + '\n'
    p = subprocess.run(['crontab', '-'], input=new_crontab, capture_output=True, text=True)
    if p.returncode == 0:
        return True, 'Scheduled "' + job_name + '": ' + schedule
    return False, 'Failed: ' + p.stderr

def _unschedule_crontab(job_name, cron_tag_prefix='# job:'):
    r = subprocess.run(['crontab', '-l'], capture_output=True, text=True)
    if r.returncode == 0:
        tag = _cron_tag(job_name, cron_tag_prefix=cron_tag_prefix)
        lines = [l for l in r.stdout.splitlines() if tag not in l]
        p = subprocess.run(['crontab', '-'], input='\n'.join(lines) + '\n', capture_output=True, text=True)
        if p.returncode == 0:
            return True, 'Removed "' + job_name + '"'
        return False, 'Failed: ' + p.stderr
    return False, 'No crontab found.'

def _schedule_windows(script_path, schedule, job_name, log_path,
                      win_task_prefix='TASK_'):
    task_name = win_task_prefix + job_name
    schedule_params = schedule.split()
    cmd = (
        ['schtasks', '/create', '/tn', task_name, '/tr',
         'powershell -NoProfile -ExecutionPolicy Bypass -File ' + script_path]
        + schedule_params + ['/f']
    )
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        return True, 'Scheduled "' + job_name + '": ' + schedule
    return False, 'Failed: ' + r.stderr

def _unschedule_windows(job_name, win_task_prefix='TASK_'):
    task_name = win_task_prefix + job_name
    r = subprocess.run(
        ['schtasks', '/delete', '/tn', task_name, '/f'],
        capture_output=True, text=True,
    )
    if r.returncode == 0:
        return True, 'Removed "' + job_name + '"'
    return False, 'Failed: ' + r.stderr

def execute_plan_command(
    command,
    **kwargs,
):
    parts = command.split(maxsplit=1)
    if len(parts) < 2:
        return {
            "messages": kwargs.get('messages'),
            "output": "Usage: /plan <command and schedule description>",
        }

    request = parts[1]
    platform_system = platform.system()

    linux_request = f"""Convert this scheduling request into a crontab-based script:
    Request: {request}

    """

    linux_prompt_static = """Example for "record CPU usage every 10 minutes":
    {
        "script": "
set -euo pipefail
IFS=$'\\n\\t'

LOGFILE=\"$HOME/logs/cpu_usage.log\"

log_info() {
    echo \"[$(date '+%Y-%m-%d %H:%M:%S')] [INFO] $*\" >> \"$LOGFILE\"
}

log_error() {
    echo \"[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] $*\" >> \"$LOGFILE\"
}

record_cpu() {
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    local cpu_usage=$(top -bn1 | grep 'Cpu(s)' | awk '{print $2}')
    log_info \"CPU Usage: $cpu_usage%\"
}

record_cpu",
        "schedule": "*/10 * * * *",
        "description": "Record CPU usage every 10 minutes",
        "name": "record_cpu_usage"
    }

    Your response must be valid json with the following keys:
    - script: The shell script content with proper functions and error handling. special characters must be escaped to ensure python json.loads will work correctly.
    - schedule: Crontab expression (5 fields: minute hour day month weekday)
    - description: A human readable description
    - name: A unique name for the job

    Do not include any additional markdown formatting in your response or leading ```json tags."""

    mac_request = f"""Convert this scheduling request into a launchd-compatible script:
    Request: {request}

    """

    mac_prompt_static = """Example for "record CPU usage every 10 minutes":
    {
        "script": "
set -euo pipefail
IFS=$'\\n\\t'

LOGFILE=\"$HOME/logs/cpu_usage.log\"

log_info() {
    echo \"[$(date '+%Y-%m-%d %H:%M:%S')] [INFO] $*\" >> \"$LOGFILE\"
}

log_error() {
    echo \"[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] $*\" >> \"$LOGFILE\"
}

record_cpu() {
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    local cpu_usage=$(top -l 1 | grep 'CPU usage' | awk '{print $3}' | tr -d '%')
    log_info \"CPU Usage: $cpu_usage%\"
}

record_cpu",
        "schedule": "600",
        "description": "Record CPU usage every 10 minutes",
        "name": "record_cpu_usage"
    }

    Your response must be valid json with the following keys:
    - script: The shell script content with proper functions and error handling. special characters must be escaped to ensure python json.loads will work correctly.
    - schedule: Interval in seconds (e.g. 600 for 10 minutes)
    - description: A human readable description
    - name: A unique name for the job

    Do not include any additional markdown formatting in your response or leading ```json tags."""

    windows_request = f"""Convert this scheduling request into a PowerShell script with Task Scheduler parameters:
    Request: {request}

    """

    windows_prompt_static = """Example for "record CPU usage every 10 minutes":
    {
        "script": "$ErrorActionPreference = 'Stop'

$LogFile = \"$HOME\\logs\\cpu_usage.log\"

function Write-Log {
    param($Message, $Type = 'INFO')
    $timestamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    \"[$timestamp] [$Type] $Message\" | Out-File -FilePath $LogFile -Append
}

function Get-CpuUsage {
    try {
        $cpu = (Get-Counter '\\Processor(_Total)\\% Processor Time').CounterSamples.CookedValue
        Write-Log \"CPU Usage: $($cpu)%\"
    } catch {
        Write-Log $_.Exception.Message 'ERROR'
        throw
    }
}

Get-CpuUsage",
        "schedule": "/sc minute /mo 10",
        "description": "Record CPU usage every 10 minutes",
        "name": "record_cpu_usage"
    }

    Your response must be valid json with the following keys:
    - script: The PowerShell script content with proper functions and error handling. special characters must be escaped to ensure python json.loads will work correctly.
    - schedule: Task Scheduler parameters (e.g. /sc minute /mo 10)
    - description: A human readable description
    - name: A unique name for the job

    Do not include any additional markdown formatting in your response or leading ```json tags."""

    prompts = {
        "Linux": linux_request + linux_prompt_static,
        "Darwin": mac_request + mac_prompt_static,
        "Windows": windows_request + windows_prompt_static,
    }

    prompt = prompts[platform_system]
    response = get_llm_response(
        prompt, format="json", **kwargs
    )
    schedule_info = response.get("response")
    print("Received schedule info:", schedule_info)

    job_name = f"job_{schedule_info['name']}"
    sched = schedule_info['schedule']

    os.makedirs(JOBS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    if platform_system == "Windows":
        script_path = os.path.join(JOBS_DIR, f"{job_name}.ps1")
    else:
        script_path = os.path.join(JOBS_DIR, f"{job_name}.sh")

    log_path = os.path.join(LOGS_DIR, f"{job_name}.log")

    with open(script_path, "w") as f:
        f.write(schedule_info["script"])
    os.chmod(script_path, 0o755)

    if platform_system == "Linux":
        ok, msg = _schedule_crontab(script_path, sched, job_name, log_path)
    elif platform_system == "Darwin":
        ok, msg = _schedule_launchd(script_path, sched, job_name, log_path)
    elif platform_system == "Windows":
        ok, msg = _schedule_windows(script_path, sched, job_name, log_path)

    output = f"""Job created successfully:
- Description: {schedule_info['description']}
- Schedule: {sched}
- Script: {script_path}
- Log: {log_path}"""

    return {"messages": kwargs.get('messages'), "output": output}
