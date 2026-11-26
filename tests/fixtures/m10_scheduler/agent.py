"""Offline committing agent: only the session protocol and per-node scenarios."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

node = sys.argv[1]
scenario = json.loads(Path(os.environ['STUB_SCENARIOS']).read_text()).get(node, {})
workspace = Path.cwd()
exchange = workspace / '.swarm/session'
attempt = int(os.environ['SWARM_SESSION_ATTEMPT'])
signal.alarm(90)  # Every process has its own final safety bound.
trace = Path(os.environ['STUB_TRACE'])

def stamp(kind, **fields):
    value = dict(node=node, attempt=attempt, pid=os.getpid(), kind=kind, time=time.time(), workspace=str(workspace), **fields)
    fd = os.open(trace, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, (json.dumps(value) + '\n').encode())
        os.fsync(fd)
    finally:
        os.close(fd)

def wait_for(predicate, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        threading.Event().wait(0.015)
    raise RuntimeError('stub condition timed out')

def git(*args):
    subprocess.run(['git', '-c', 'core.hooksPath=/dev/null', *args], check=True, capture_output=True)

seq = 0
def progress(kind, step, artifacts=()):
    global seq
    seq += 1
    with (exchange / 'progress.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(seq=seq, kind=kind, step=step, summary=step, artifacts=list(artifacts))) + '\n')
        stream.flush()
        os.fsync(stream.fileno())

stamp('start', base=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
try:
    inputs = json.loads((exchange / 'inputs.json').read_text())
    data = {i['artifact_id']: Path(i['path']).read_text() for i in inputs}
    brief = (exchange / 'brief.md').read_text()
    output_lines = brief.split('Outputs:\n', 1)[1].split('Session envelope:', 1)[0].strip().splitlines()
    outputs = [dict(artifact_id=line[2:].split(': ', 1)[0], path=line[2:].split(': ', 1)[1]) for line in output_lines]
    resume = json.loads((exchange / 'resume.json').read_text()) if (exchange / 'resume.json').exists() else {}
    if 'first' not in resume.get('steps_done', []):
        stamp('step_first')
        for out in outputs:
            path = workspace / out['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            if node == 'verify':
                rows = [dict(artifact_id=i['artifact_id'], sha256='b' * 64 if scenario.get('wrong_hash') else i['sha256'],
                             verdict=scenario.get('verdict', 'agree')) for i in inputs]
                value = dict(schema_version='research_swarm.verification_verdict.v1', verdicts=rows, summary='Stub verification.')
            else:
                value = dict(node=node, inputs=data)
            path.write_text(json.dumps(value, sort_keys=True) + '\n')
        progress('checkpoint', 'first', outputs)
        if scenario.get('kill_first') and attempt == 1:
            ledger = Path(os.environ['STUB_STATE']) / 'sessions' / os.environ['SWARM_SESSION_ID'] / 'ledger.jsonl'
            wait_for(lambda: ledger.exists() and '"step": "first"' in ledger.read_text())
            stamp('kill')
            os.kill(os.getpid(), signal.SIGKILL)
    else:
        progress('checkpoint', 'first', outputs)
    if scenario.get('no_usage') is not True:
        usage = dict(total_tokens=scenario.get('tokens', 7), cost_usd=scenario.get('cost', 0.01))
        if not scenario.get('no_model'):
            usage.update(resolved_model=scenario.get('model', 'stub-model-a'), resolved_effort=scenario.get('effort', 'stub-effort-a'))
        temp = exchange / 'usage.tmp'
        temp.write_text(json.dumps(usage))
        temp.replace(exchange / 'usage.json')
    if scenario.get('tamper'):
        ref = inputs[0]['ref']
        stored = Path(os.environ['STUB_STORE']) / 'objects/sha256' / ref['sha256']
        stored.chmod(0o644)
        stored.write_text('changed bytes\n')
    if scenario.get('hang'):
        child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.alarm(18); time.sleep(17)'])
        stamp('child', child_pid=child.pid)
        threading.Event().wait(17)
    gate = scenario.get('wait_file')
    if gate and (attempt == 1 or not scenario.get('wait_first_only')):
        wait_for(lambda: Path(gate).exists())
    if scenario.get('pause'):
        threading.Event().wait(scenario['pause'])
    if scenario.get('crash'):
        sys.exit(4)
    if scenario.get('outside_scope'):
        (workspace / 'outside.txt').write_text('outside\n')
    dirty_path = workspace / outputs[0]['path']
    dirty_path = dirty_path.with_name('tracked.txt')
    if scenario.get('dirty'):
        dirty_path.write_text('before commit\n')
    git('add', '--all')
    git('commit', '--allow-empty', '-m', 'stub ' + node)
    if scenario.get('dirty'):
        dirty_path.write_text('dirty after commit\n')
    progress('done', 'finished')
finally:
    stamp('end')
