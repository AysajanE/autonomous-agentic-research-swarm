"""Scenario-driven process fixture; no model or external service."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

# Every process, including descendants, stops independently even if its supervisor dies.
signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
signal.alarm(25)
if len(sys.argv) > 1 and sys.argv[1] == '--child':
    if '--ignore-term' in sys.argv:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        signal.pause()

scenario = json.loads(Path(sys.argv[1]).read_text())
exchange = Path(os.environ['SWARM_SESSION_PROGRESS']).parent
workspace = Path(os.environ['SWARM_SESSION_WORKSPACE'])
attempt = int(os.environ['SWARM_SESSION_ATTEMPT'])
resume = json.loads((exchange / 'resume.json').read_text()) if (exchange / 'resume.json').exists() else {}
seq = 0

def emit(kind, step='', summary='', **extra):
    global seq
    seq += 1
    with (exchange / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(dict(seq=seq, kind=kind, step=step, summary=summary, **extra)) + '\n')
        f.flush()
        os.fsync(f.fileno())

def write_json(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload))
    os.replace(temp, path)

if scenario.get('ignore_term'):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if scenario.get('child'):
    child = subprocess.Popen([sys.executable, __file__, '--child', *(['--ignore-term'] if scenario.get('ignore_term') else [])])
    (workspace / 'child.pid').write_text(str(child.pid))
    if not scenario.get('ignore_term'):
        def stop(*_):
            child.terminate()
            child.wait(timeout=2)
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, stop)
if scenario.get('stdin'):
    data = sys.stdin.read()
    (workspace / 'stdin.txt').write_text(data)
if scenario.get('environment'):
    # Record names only: the test's canary values must never reach persisted output.
    write_json(workspace / 'environment.json', sorted(os.environ))
if scenario.get('usage'):
    write_json(exchange / 'usage.json', scenario['usage'])
if scenario.get('note'):
    emit('note', 'begin', 'started')
if scenario.get('blocked'):
    emit('blocked', 'decision', 'requires input', question=scenario['blocked'])
    raise SystemExit(0)
for item in scenario.get('steps', []):
    step = item['step']
    if step in resume.get('steps_done', []):
        continue
    with (workspace / 'executions.jsonl').open('a') as f:
        f.write(json.dumps({'attempt': attempt, 'step': step}) + '\n')
    for artifact in item['artifacts']:
        output = workspace / artifact['path']
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(artifact['content'])
    emit('checkpoint', step, 'evidence complete', artifacts=[{'artifact_id': a['artifact_id'], 'path': a['path'], 'sha256': 'agent-hash-is-ignored'} for a in item['artifacts']])
    if scenario.get('self_kill_attempt') == attempt:
        os.kill(os.getpid(), signal.SIGKILL)
    if scenario.get('crash_attempt') == attempt:
        raise SystemExit(7)
    if scenario.get('pause_after_first') and attempt == 1:
        # The test waits for the ledger condition, then signals; this pause is fixture behavior.
        time.sleep(scenario['pause_after_first'])
if scenario.get('hang'):
    while True:
        if scenario.get('print_forever'):
            print('working', flush=True)
            time.sleep(0.02)
        else:
            signal.pause()
if scenario.get('pause'):
    time.sleep(scenario['pause'])
if scenario.get('done', True):
    emit('done', 'finish', 'finished')
raise SystemExit(scenario.get('exitcode', 0))
