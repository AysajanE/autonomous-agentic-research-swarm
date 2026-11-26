"""Real-process, offline scheduler controls; every write is in a temporary repo."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from runtime_test_utils import disable_git_background_maintenance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import workstream_scheduler as ws
import program_graph as pg
import process_control
import workstream_session as sessions
from program_integration import path_in_scope
from swarm_taskfile import parse_task_id_from_branch

FIXTURES = ROOT / 'tests/fixtures/m10_scheduler'
ENV = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True, stderr=subprocess.PIPE).strip()


def wait_for(predicate, seconds=35, process=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            value = predicate()
            if value:
                return value
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if process is not None and process.poll() is not None:
            raise AssertionError('scheduler exited before the awaited condition')
        threading.Event().wait(0.02)
    raise AssertionError('condition not reached by deadline')


def alive(pid):
    return process_control.identity(pid) is not None


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.repo = self.root / 'repo'
        self.state = self.root / 'state'
        self.trace = self.root / 'trace.jsonl'
        self.config_path = self.root / 'run.json'
        self.scenarios_path = self.root / 'scenarios.json'
        self.processes = []
        self.sessions = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for session in self.sessions:
            if session.record['state'] == 'running':
                session.terminate('test_cleanup')
            if session.record['attempts'] and not session.record['attempts'][-1].get('group_gone'):
                session._kill_group()
            session.release()
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.communicate(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=5)
        pids = {e['pid'] for e in self.stamps()} | {e['child_pid'] for e in self.stamps() if 'child_pid' in e}
        for path in list((self.state / 'sessions').glob('*/session.json')) + list((self.root / 'session-snapshots').glob('*/session.json')):
            pids.update(a['pid'] for a in read(path)['attempts'] if a.get('pid'))
        for pid in pids:
            if alive(pid):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        wait_for(lambda: not any(alive(p) for p in pids), seconds=10)
        self.assertFalse(any(alive(p) for p in pids), 'stub process survived test cleanup')
        self.temp.cleanup()

    def fixture(self, mode='empirical', subset=None, scenarios=None, mutate=None, **config_changes):
        self.repo.mkdir()
        git(self.repo, 'init', '-b', 'main')
        disable_git_background_maintenance(self.repo)
        git(self.repo, 'config', 'user.name', 'fixture')
        git(self.repo, 'config', 'user.email', 'fixture@example.invalid')
        shutil.copytree(ROOT / 'contracts/execution', self.repo / 'contracts/execution')
        shutil.copytree(FIXTURES / mode / 'briefs', self.repo / 'briefs')
        shutil.copyfile(FIXTURES / 'acceptance.py', self.repo / 'acceptance.py')
        template_path = self.repo / 'contracts/program_templates' / (mode + '.yaml')
        template = read(FIXTURES / mode / 'template.yaml')
        graph = read(FIXTURES / mode / 'program.json')
        if subset:
            graph['nodes'] = [n for n in graph['nodes'] if n['node_id'] in subset]
            aids = {o['artifact_id'] for n in graph['nodes'] for o in n['outputs']}
            for n in graph['nodes']:
                n['inputs'] = [i for i in n['inputs'] if i['artifact_id'] in aids]
            template['programs'][0]['nodes'] = template['programs'][0]['nodes'][:1]
        if mutate:
            mutate(graph)
        write(template_path, template)
        graph['template']['sha256'] = ws.digest(template_path)
        self.graph = graph
        self.program = self.repo / 'program.json'
        write(self.program, graph)
        self.refresh_briefs()
        (self.repo / '.gitignore').write_text('.swarm/\n')
        for raw in ('.orchestrator/sentinel', 'reports/status/sentinel'):
            path = self.repo / raw
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('unchanged\n')
        git(self.repo, 'add', '.')
        git(self.repo, 'commit', '-m', 'fixture')
        self.before = self.snapshot()
        write(self.scenarios_path, scenarios or {})
        charters = {}
        for role in graph['binding']['roles']:
            path = self.root / (role + '.md')
            path.write_text('Keep the assigned scope and report the evidence.\n')
            charters[role] = str(path)
        profiles = {}
        for role, bound in graph['binding']['roles'].items():
            family = bound['family']
            backend = pg.node_binding(graph, pg.load_policy(self.repo), next((n['node_id'] for n in graph['nodes'] if n.get('role') == role), 'alpha'))['backend'] if any(n.get('role') == role for n in graph['nodes']) else ('codex' if family == 'codex' else 'claude')
            path = self.root / (role + '.json')
            profile = dict(schema_version='research_swarm.launch_profile.v1',name=role,backend=backend,
                           argv=['{python}', str(FIXTURES / 'agent.py'), '{node_id}'], prompt_delivery='file',
                           env_passthrough=['PATH', 'HOME', 'TMPDIR'], usage_source='exchange_file',
                           env_set=dict(STUB_SCENARIOS=str(self.scenarios_path),STUB_TRACE=str(self.trace),
                                        STUB_STATE=str(self.state),STUB_STORE=str(self.root / 'store')),
                           max_attempt_seconds=60)
            write(path, profile)
            profiles[role + ':' + family] = str(path)
        self.config = dict(schema_version='research_swarm.scheduler_run.v1',program='program.json',repo=str(self.repo),
                           base_ref='main',state_dir=str(self.state),store=str(self.root / 'store'),
                           worktree_parent=str(self.root / 'worktrees'), launch_profiles=profiles,charters=charters,
                           limits=dict(lease_ttl_seconds=60,stall_after_seconds=60,checkpoint_due_seconds=60,
                                       term_grace_seconds=0.05,probe_refresh_seconds=0.1), strict=True)
        self.config.update(config_changes)
        write(self.config_path, self.config)
        return graph

    def node(self, nid):
        return next(n for n in self.graph['nodes'] if n['node_id'] == nid)

    def refresh_briefs(self):
        for n in self.graph['nodes']:
            if 'brief' not in n:
                continue
            text = (f"# Workstream brief: {n['node_id']}\n\n## Goal\n\nProduce the declared output.\n\n## Context\n\nInputs: " +
                    (', '.join(i['artifact_id'] for i in n['inputs']) or 'none') + '.\n\n## Allowed paths\n\n' +
                    '\n'.join('- `' + p + '`' for p in n['allowed_paths']) +
                    '\n\n## Constraints\n\nStay offline; commit the completed work.\n\n## Non-goals\n\nDo not change other scopes.\n\n## Done\n\n- `python acceptance.py`\n\n## Evidence obligations\n\n' +
                    '\n'.join('- `' + o['artifact_id'] + '` at `' + o['path'] + '`.' for o in n['outputs']) + '\n')
            (self.repo / n['brief']).write_text(text)

    def update_graph(self):
        write(self.program, self.graph)
        self.refresh_briefs()
        git(self.repo, 'add', '.')
        git(self.repo, 'commit', '--allow-empty', '-m', 'fixture configuration')
        self.before = self.snapshot()

    def snapshot(self):
        return dict(head=git(self.repo, 'rev-parse', 'HEAD'),status=git(self.repo, 'status', '--porcelain'),
                    base=git(self.repo, 'rev-parse', 'main'),
                    orchestrator=(self.repo / '.orchestrator/sentinel').read_bytes(),
                    reports=(self.repo / 'reports/status/sentinel').read_bytes())

    def cli(self, command='run', expected=0, **kwargs):
        args = [sys.executable, '-B', str(ROOT / 'scripts/workstream_scheduler.py'), command]
        if command in ('status', 'report'):
            args += ['--state-dir', str(self.state)]
        else:
            args += ['--config', str(self.config_path)]
        for key, value in kwargs.items():
            args += ['--' + key.replace('_', '-'), str(value)]
        cp = subprocess.run(args, text=True, capture_output=True, env=ENV, timeout=55)
        self.assertEqual(cp.returncode, expected, cp.stdout + cp.stderr)
        return json.loads(cp.stdout) if cp.stdout.strip() else None

    def start(self):
        process = subprocess.Popen([sys.executable, '-B', str(ROOT / 'scripts/workstream_scheduler.py'), 'run', '--config', str(self.config_path)],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV)
        self.processes.append(process)
        return process

    def finish(self, process, expected=0):
        stdout, stderr = process.communicate(timeout=55)
        self.assertEqual(process.returncode, expected, stdout + stderr)

    def stamps(self):
        if not self.trace.exists():
            return []
        return [json.loads(line) for line in self.trace.read_text().splitlines() if line]

    def snapshot_state(self):
        return read(self.state / 'scheduler.json')

    def session_record(self, nid):
        sid = self.snapshot_state()['nodes'][nid]['session_id']
        return read(self.state / 'sessions' / sid / 'session.json')

    def prepared_session(self, scheduler, nid='alpha'):
        """Allocate through the scheduler, then let the test exercise real launch."""
        refs, profile = scheduler.preflight(nid)
        with patch.object(scheduler, 'start_session'):
            scheduler.launch(nid, refs, profile)
        session = scheduler.sessions[nid]
        self.sessions.append(session)
        self.assertIsInstance(session, sessions.Session)
        return session

    def events(self):
        return [json.loads(line) for line in (self.state / 'events.jsonl').read_text().splitlines()]

    def assert_refused(self, nid, code):
        state = self.snapshot_state()['nodes'][nid]
        self.assertEqual(state['state'], 'refused', state)
        self.assertIn(code, state['refusal_codes'])
        self.assertFalse(any(s['node'] == nid for s in self.stamps()))

    def test_end_to_end_empirical(self):
        self.end_to_end('empirical')

    def test_end_to_end_modeling(self):
        self.end_to_end('modeling')

    def test_end_to_end_hybrid(self):
        self.end_to_end('hybrid')

    def end_to_end(self, mode):
        release = self.root / 'release'
        independent = {'alpha', 'beta', 'theta'}
        self.fixture(mode, scenarios={n:dict(wait_file=str(release)) for n in independent})
        process = self.start()
        wait_for(lambda: independent <= {s['node'] for s in self.stamps() if s['kind'] == 'start'}, process=process)
        self.assertFalse(any(s['node'] in independent and s['kind'] == 'end' for s in self.stamps()))
        refs = git(self.repo, 'for-each-ref', '--format=%(refname)', 'refs/swarm/claims').splitlines()
        self.assertTrue(refs)
        self.assertTrue(all(r.startswith('refs/swarm/claims/' + self.graph['program_id'] + '/') for r in refs))
        release.touch()
        self.finish(process)
        state = self.snapshot_state()
        self.assertTrue(all(r['state'] == 'complete' for r in state['nodes'].values()), state)
        result = self.cli('report')
        self.assertGreaterEqual(result['largest_concurrency'], 3)
        self.assertGreater(result['parallel_share'], 0)
        # Independent evidence from the agent processes' own stamps.
        intervals = {}
        for e in self.stamps():
            intervals.setdefault(e['node'], {})[e['kind']] = e['time']
        self.assertGreaterEqual(max(sum(v['start'] <= t < v['end'] for v in intervals.values())
                                    for t in [v['start'] for v in intervals.values()]), 3)
        print(f'M10 {mode}: parallel_share={result["parallel_share"]:.6f}, largest={result["largest_concurrency"]}', flush=True)
        candidate = state['integration_candidates']['integrate_first']
        for nid in ('alpha','beta','gamma','theta','verify','synthesis'):
            self.assertTrue(git(self.repo, 'show', candidate['commit'] + ':work/' + nid + '/result.json'))
        base = next(s['base'] for s in self.stamps() if s['node'] == 'omega' and s['kind'] == 'start')
        self.assertEqual(base, candidate['commit'])
        self.assertEqual(self.snapshot(), self.before)
        branches = git(self.repo, 'for-each-ref', '--format=%(refname:short)', 'refs/heads').splitlines()
        self.assertTrue(all(b == 'main' or b.startswith(('ws/','integration/')) for b in branches))
        self.assertTrue(all(parse_task_id_from_branch(b) is None for b in branches if b != 'main'))
        self.assertFalse(git(self.repo, 'for-each-ref', '--format=%(refname)', 'refs/swarm/claims'))
        self.assertEqual(pg._schema_errors(state, read(ROOT / 'contracts/schemas/scheduler_state_v1.json')), [])
        # The report remains identical with all non-event state removed.
        before = ws.report(self.state)
        (self.state / 'scheduler.json').rename(self.root / 'state-snapshot.json')
        (self.state / 'sessions').rename(self.root / 'session-snapshots')
        self.assertEqual(ws.report(self.state), before)

    def test_exit_wakes_with_long_timers(self):
        self.fixture(subset=['alpha','beta'])
        self.node('beta')['depends_on'] = ['alpha']
        self.update_graph()
        self.config['limits'].update(stall_after_seconds=60,checkpoint_due_seconds=60,lease_ttl_seconds=180,probe_refresh_seconds=60)
        write(self.config_path,self.config)
        # Real processes, but force the session's adaptive scan deadline beyond
        # the assertion window so only its exit callback can wake dispatch.
        with patch.object(ws.Session, 'next_deadline', lambda session: time.time() + 60):
            self.assertEqual(ws.Scheduler(self.config_path).run(), 0)
        exit_time = next(e['time'] for e in self.stamps() if e['node']=='alpha' and e['kind']=='end')
        start_time = next(e['time'] for e in self.stamps() if e['node']=='beta' and e['kind']=='start')
        self.assertLess(start_time-exit_time,5)

    def test_brief_lint_refuses_before_workspace_or_lease(self):
        self.fixture(subset=['alpha','beta','theta'])
        self.node('beta')['depends_on']=['alpha']
        self.update_graph()
        (self.repo/self.node('alpha')['brief']).write_text('# invalid brief\n')
        self.cli(expected=3)
        self.assert_refused('alpha','brief_lint_failed')
        state=self.snapshot_state()
        self.assertEqual(state['nodes']['beta']['state'],'pending')
        self.assertEqual(state['nodes']['theta']['state'],'complete')
        workspace,_=ws.names(ws.validate_run(self.config_path)[0],self.graph['program_id'],self.node('alpha'))
        self.assertFalse(Path(workspace).exists())
        self.assertIsNone(state['nodes']['alpha']['session_id'])
        self.assertFalse(git(self.repo,'for-each-ref','--format=%(refname)','refs/swarm/claims'))

    def test_scope_overlap_serializes_while_disjoint_overlaps(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha','beta','gamma'],scenarios={n:dict(wait_file=str(release)) for n in ('alpha','beta')})
        process = self.start()
        wait_for(lambda: {'alpha', 'beta'} <= {s['node'] for s in self.stamps() if s['kind'] == 'start'}, process=process)
        self.assertFalse(any(s['node'] == 'gamma' or s['kind'] == 'end' for s in self.stamps()))
        release.touch()
        self.finish(process)
        intervals={}
        for e in self.stamps(): intervals.setdefault(e['node'],{})[e['kind']]=e['time']
        self.assertLessEqual(intervals['beta']['end'],intervals['gamma']['start'])
        self.assertLess(max(intervals['alpha']['start'],intervals['beta']['start']),min(intervals['alpha']['end'],intervals['beta']['end']))
        holds=[e for e in self.events() if e['event']=='node_holds']
        self.assertTrue(any(dict(reason='scope_conflict',node_id='beta') in e['reasons'] for e in holds))

    def budget_control(self, metric, value, scenario):
        release_alpha, release_theta = self.root / 'alpha-release', self.root / 'theta-release'
        self.fixture(subset=['alpha','beta','theta'],scenarios={
            'alpha':{**scenario, 'wait_file':str(release_alpha)}, 'theta':dict(wait_file=str(release_theta))})
        self.node('beta')['depends_on']=['alpha']
        self.graph['envelope'][metric]=value
        self.graph['limits']['max_parallel']=2
        self.update_graph()
        process = self.start()
        wait_for(lambda: {'alpha', 'theta'} <= {s['node'] for s in self.stamps() if s['kind'] == 'start'}, process=process)
        release_alpha.touch()
        wait_for(lambda: self.snapshot_state()['nodes']['alpha']['state'] == 'complete' and
                 dict(reason='spend_ceiling') in self.snapshot_state()['nodes']['beta']['hold_reasons'], process=process)
        self.assertEqual(self.snapshot_state()['nodes']['theta']['state'], 'running')
        self.assertFalse(any(e['node'] == 'theta' and e['kind'] == 'end' for e in self.stamps()))
        release_theta.touch()
        self.finish(process, expected=3)
        self.assertFalse(any(e['node']=='beta' for e in self.stamps()))
        self.assertEqual(self.snapshot_state()['nodes']['alpha']['state'],'complete')
        self.assertEqual(self.snapshot_state()['nodes']['theta']['state'],'complete')
        self.assertIn(dict(reason='spend_ceiling'),self.snapshot_state()['nodes']['beta']['hold_reasons'])
        self.assertEqual(sum(e.get('escalation_class')=='budget_breach' for e in self.events()),1)

    def test_spend_ceiling_stops_dispatch(self):
        self.budget_control('max_spend_usd',1,dict(cost=1))

    def test_token_ceiling_stops_dispatch(self):
        self.budget_control('max_tokens',8,dict(tokens=8))

    def test_spend_unverifiable_strict(self):
        self.fixture(subset=['alpha','beta'],scenarios={'alpha':dict(no_usage=True)})
        self.graph['envelope']['max_spend_usd']=1
        self.graph['limits']['max_parallel']=1
        self.update_graph()
        self.cli(expected=3)
        self.assertEqual(self.snapshot_state()['nodes']['beta']['hold_reasons'],[dict(reason='spend_unverifiable')])

    def test_hash_mismatch_refuses_consumer(self):
        self.fixture(subset=['alpha','beta','theta'])
        self.node('theta')['inputs']=[dict(artifact_id='alpha_result',edge='context',requires_verified=False)]
        self.node('theta')['priority']=6
        self.node('beta')['inputs']=[dict(artifact_id='alpha_result',edge='evidentiary',requires_verified=False)]
        self.node('beta')['depends_on']=['theta']
        self.update_graph()
        write(self.scenarios_path,{'theta':dict(tamper=True)})
        self.cli(expected=3)
        self.assert_refused('beta','input_hash_mismatch')

    def test_external_input_missing_or_wrong_bytes(self):
        self.fixture(subset=['alpha'])
        self.graph['external_inputs']=[dict(artifact_id='external',sha256='a'*64,description='abstract input')]
        self.node('alpha')['inputs']=[dict(artifact_id='external',edge='context',requires_verified=False)]
        self.update_graph()
        self.cli(expected=3)
        self.assert_refused('alpha','external_input_missing')
        # A different filing cannot satisfy the graph's exact hash.
        shutil.rmtree(self.state)
        source=self.root/'external.txt';source.write_text('other bytes')
        ws.ArtifactStore(self.root/'store').put(source,program_id=self.graph['program_id'],artifact_id='external',
                                              author=dict(node_id='external',session_id='external',role='external',family='codex',backend='codex',resolved_model=None,resolved_effort=None))
        self.cli(expected=3)
        self.assert_refused('alpha','external_input_missing')

    def test_across_worktrees_by_hash_and_reference(self):
        self.fixture(subset=['alpha','beta'])
        self.node('beta')['inputs']=[dict(artifact_id='alpha_result',edge='context',requires_verified=False)]
        self.update_graph()
        self.cli()
        state=self.snapshot_state()
        ref=state['artifacts']['beta_result']['ref']
        result=read(ws.ArtifactStore(self.root/'store').verify(ref))
        expected=(Path(state['nodes']['alpha']['workspace'])/'work/alpha/result.json').read_text()
        self.assertEqual(result['inputs']['alpha_result'],expected)
        record=self.session_record('beta')
        self.assertEqual(record['spec']['inputs'][0]['ref'],state['artifacts']['alpha_result']['ref'])
        self.assertNotEqual(record['workspace'],self.session_record('alpha')['workspace'])
        self.assertFalse(git(record['workspace'],'ls-tree','-r','HEAD','--','.swarm/inputs'))
        filing=ws.ArtifactStore(self.root/'store').record_for(ref)[-1]
        self.assertEqual(filing['inputs'][0]['edge'],'context')

    def test_killed_session_resumes_checkpoint_once(self):
        self.fixture(subset=['alpha'],scenarios={'alpha':dict(kill_first=True)})
        self.cli()
        self.assertEqual(self.snapshot_state()['nodes']['alpha']['attempts'],2)
        self.assertEqual(sum(e['kind']=='step_first' for e in self.stamps()),1)
        self.assertTrue(all(a['stored'] for e in [json.loads(l) for l in (self.state/'sessions'/self.session_record('alpha')['session_id']/'ledger.jsonl').read_text().splitlines()] for a in e['artifacts']))

    def test_stall_reaps_child_and_escalates_siblings_finish(self):
        self.fixture(subset=['alpha','beta','theta'],scenarios={'alpha':dict(hang=True)})
        self.node('beta')['depends_on']=['alpha'];self.update_graph()
        self.config['limits'].update(stall_after_seconds=0.6,checkpoint_due_seconds=0.6)
        write(self.config_path,self.config)
        self.cli(expected=3)
        state=self.snapshot_state()
        self.assertEqual(state['nodes']['alpha']['state'],'stalled')
        self.assertEqual(state['nodes']['theta']['state'],'complete')
        self.assertEqual(state['nodes']['beta']['state'],'pending')
        self.assertTrue(any(e.get('reason')=='stalled' and e.get('escalation') for e in self.events()))
        self.assertFalse(any(alive(e['pid']) or alive(e['child_pid']) for e in self.stamps() if 'child_pid' in e))

    def test_scheduler_sigkill_restart_uses_checkpoint(self):
        release=self.root/'release'
        self.fixture(subset=['alpha','beta'],scenarios={'alpha':dict(wait_file=str(release),wait_first_only=True)})
        self.node('beta')['depends_on']=['alpha'];self.update_graph()
        process=self.start()
        wait_for(lambda: list((self.state/'sessions').glob('*/ledger.jsonl')) and any('"step": "first"' in p.read_text() for p in (self.state/'sessions').glob('*/ledger.jsonl')), process=process)
        process.kill();process.communicate(timeout=5)
        self.cli()
        self.assertEqual(sum(e['node']=='alpha' and e['kind']=='step_first' for e in self.stamps()),1)
        self.assertEqual(self.snapshot_state()['nodes']['alpha']['attempts'],2)

    def test_review_backpressure_drains_verification(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha','beta','verify'],scenarios={'verify':dict(wait_file=str(release))})
        self.node('beta')['depends_on']=['alpha']
        self.graph['limits']['max_awaiting_review']=1;self.update_graph()
        process = self.start()
        wait_for(lambda: any(e['node']=='verify' and e['kind']=='start' for e in self.stamps()) and
                 dict(reason='review_backpressure') in self.snapshot_state()['nodes']['beta']['hold_reasons'], process=process)
        self.assertFalse(any(e['node']=='beta' for e in self.stamps()))
        release.touch()
        self.finish(process)
        self.assertTrue(any(e['event']=='node_holds' and e['node_id']=='beta' and dict(reason='review_backpressure') in e['reasons'] for e in self.events()))
        times={(e['node'],e['kind']):e['time'] for e in self.stamps()}
        self.assertGreater(times['beta','start'],times['verify','end'])
        self.assertFalse(any(e['event']=='node_holds' and e['node_id']=='verify' and dict(reason='review_backpressure') in e['reasons'] for e in self.events()))

    def probe(self, path, fail=False):
        script=self.root/'probe.py'
        script.write_text('import pathlib,sys\np=pathlib.Path(sys.argv[1])\nprint(p.read_text())\n')
        return dict(argv=[sys.executable,str(script),str(path)],pointer='/queue',measure='length')

    def test_probe_count_and_strict_failure_hold_then_refresh(self):
        self.fixture(subset=['alpha'])
        value=self.root/'probe.json';write(value,dict(queue=[1]))
        self.graph['limits']['max_awaiting_review']=1;self.update_graph()
        self.config['probes']=dict(review_queue=self.probe(value));write(self.config_path,self.config)
        process=self.start()
        wait_for(lambda: self.snapshot_state()['nodes']['alpha']['hold_reasons']==[dict(reason='review_backpressure')], process=process)
        self.assertFalse(self.stamps())
        value.write_text('invalid json')
        wait_for(lambda: any(h['reason']=='probe_failed' for h in self.snapshot_state()['nodes']['alpha']['hold_reasons']), process=process)
        self.assertFalse(self.stamps())
        write(value,dict(queue=[]))
        self.finish(process)

    def test_external_spend_probe_contributes(self):
        self.fixture(subset=['alpha'])
        self.graph['envelope']['max_spend_usd']=1;self.update_graph()
        value=self.root/'spend.json';write(value,dict(queue=2))
        self.config['probes']=dict(external_spend={**self.probe(value),'measure':'number'})
        write(self.config_path,self.config)
        process=self.start()
        wait_for(lambda: self.snapshot_state()['nodes']['alpha']['hold_reasons']==[dict(reason='spend_ceiling')], process=process)
        self.assertFalse(self.stamps())
        write(value,dict(queue=0))
        self.finish(process)

    def test_verdict_disagree_holds_synthesis(self):
        self.fixture(subset=['alpha','verify','synthesis'],scenarios={'verify':dict(verdict='disagree')})
        self.cli(expected=3)
        self.assertEqual(self.snapshot_state()['artifacts']['alpha_result']['verified'],'disagree')
        self.assertEqual(self.snapshot_state()['nodes']['synthesis']['state'],'pending')
        self.assertFalse(any(e['node']=='synthesis' for e in self.stamps()))
        self.assertTrue(any(e.get('reason')=='verification_disagree' for e in self.events()))

    def test_verdict_cannot_verify(self):
        self.fixture(subset=['alpha','verify','synthesis'],scenarios={'verify':dict(verdict='cannot_verify')})
        self.cli(expected=3)
        self.assertEqual(self.snapshot_state()['artifacts']['alpha_result']['verified'],'cannot_verify')

    def test_verdict_wrong_hash_invalid(self):
        self.fixture(subset=['alpha','verify','synthesis'],scenarios={'verify':dict(wrong_hash=True)})
        self.cli(expected=3)
        self.assertEqual(self.snapshot_state()['nodes']['verify']['refusal_codes'],['verdict_invalid'])
        self.assertIsNone(self.snapshot_state()['artifacts']['alpha_result']['verified'])

    def test_independence_uses_store_author_record(self):
        self.fixture(subset=['alpha','verify'])
        scheduler=ws.Scheduler(self.config_path)
        source=self.root/'artifact';source.write_text('bytes')
        author=dict(node_id='alpha',session_id='crafted',role='workstream_owner',family='codex',backend='claude',resolved_model=None,resolved_effort=None)
        ref=scheduler.store.put(source,program_id=self.graph['program_id'],artifact_id='alpha_result',author=author)
        scheduler.state['artifacts']['alpha_result']=dict(ref=ref,producer='alpha',available=True,flagged=False,verified=None)
        with self.assertRaises(ws.SchedulerError) as caught: scheduler.preflight('verify')
        self.assertEqual(caught.exception.code,'verifier_not_independent')
        self.assertFalse(self.stamps())

    def test_principal_unavailable_has_no_fallback(self):
        self.fixture(subset=['alpha','verify','synthesis'])
        del self.config['launch_profiles']['principal:fable'];write(self.config_path,self.config)
        self.cli(expected=3)
        state=self.snapshot_state()['nodes']['synthesis']
        self.assertEqual((state['state'],state['refusal_codes']),('blocked',['principal_unavailable']))
        self.assertFalse(any(e['node']=='synthesis' for e in self.stamps()))

    def test_binding_requested_and_reported_and_acceptance(self):
        self.fixture(subset=['alpha','beta','theta'],scenarios={'beta':dict(model='stub-model-b')})
        self.node('beta')['depends_on']=['alpha']
        self.node('theta')['inputs']=[dict(artifact_id='beta_result',edge='context',requires_verified=False)]
        self.update_graph()
        self.cli(expected=3)
        state=self.snapshot_state()
        self.assertTrue(state['artifacts']['beta_result']['flagged'])
        self.assertEqual(state['nodes']['theta']['state'],'pending')
        binding=self.session_record('beta')['binding']
        self.assertEqual((binding['role'],binding['family_requested'],binding['effort_requested']),('workstream_owner','codex',None))
        self.assertEqual((binding['resolved_model'],binding['resolved_effort']),('stub-model-b','stub-effort-a'))
        self.cli('accept-binding',role='workstream_owner',family='codex',accepted_by='fixture',reason='approved stub change')
        # Subsequent sessions keep the newly accepted report.
        write(self.scenarios_path,{'beta':dict(model='stub-model-b'),'theta':dict(model='stub-model-b')})
        self.cli()
        self.assertFalse(self.snapshot_state()['artifacts']['beta_result']['flagged'])

    def test_unreported_binding_stays_null(self):
        self.fixture(subset=['alpha'],scenarios={'alpha':dict(no_model=True)})
        self.cli()
        binding=self.session_record('alpha')['binding']
        self.assertIsNone(binding['resolved_model']);self.assertIsNone(binding['resolved_effort'])
        author=ws.ArtifactStore(self.root/'store').record_for(self.snapshot_state()['artifacts']['alpha_result']['ref'])[-1]['author']
        self.assertIsNone(author['resolved_model']);self.assertIsNone(author['resolved_effort'])

    def test_integration_scope_violation_blocks_candidate(self):
        self.fixture(subset=['alpha','integrate_first'],scenarios={'alpha':dict(outside_scope=True)})
        self.node('integrate_first')['integrates']=['alpha'];self.update_graph()
        self.cli(expected=3)
        state=self.snapshot_state()
        self.assertEqual(state['nodes']['integrate_first']['state'],'blocked')
        self.assertIn('scope_violation',state['nodes']['integrate_first']['refusal_codes'])
        self.assertNotIn('integrate_first',state['integration_candidates'])

    def test_acceptance_dirty_candidate_is_blocked_without_retry(self):
        self.fixture(subset=['alpha','integrate_first'])
        self.node('integrate_first')['integrates']=['alpha']
        self.node('integrate_first')['acceptance']=['python acceptance.py --dirty']
        self.update_graph();self.cli(expected=3)
        self.assertIn('candidate_moved_during_acceptance',self.snapshot_state()['nodes']['integrate_first']['refusal_codes'])
        self.assertFalse(self.snapshot_state()['integration_candidates'])

    def test_uncommitted_changes_fails(self):
        self.fixture(subset=['alpha'],scenarios={'alpha':dict(dirty=True)})
        self.cli(expected=3)
        self.assertEqual(self.snapshot_state()['nodes']['alpha']['refusal_codes'],['uncommitted_changes'])

    def test_program_pins_pending_accept_completed_refuse(self):
        self.fixture(subset=['alpha','beta'])
        self.node('beta')['depends_on']=['alpha'];self.update_graph()
        (self.repo/self.node('alpha')['brief']).write_text('# invalid\n')
        self.cli(expected=3)
        path=self.repo/self.node('beta')['brief'];path.write_text(path.read_text()+'\nPending change.\n')
        self.cli(expected=2)
        self.cli('accept-program-change',approved_by='fixture',reason='pending update')
        # Repair the invalid pending brief with another explicit acceptance.
        self.refresh_briefs()
        self.cli('accept-program-change',approved_by='fixture',reason='brief repaired')
        self.cli()
        path=self.repo/self.node('alpha')['brief'];path.write_text(path.read_text()+'\nCompleted change.\n')
        result=self.cli(expected=2);self.assertEqual(result['code'],'program_changed')
        result=self.cli('accept-program-change',expected=2,approved_by='fixture',reason='must refuse')
        self.assertEqual(result['code'],'completed_node_changed')

    def test_orderly_stop_releases_and_restart_completes(self):
        release=self.root/'release'
        self.fixture(subset=['alpha','beta'],scenarios={n:dict(wait_file=str(release)) for n in ('alpha','beta')})
        process=self.start()
        wait_for(lambda: len([e for e in self.stamps() if e['kind']=='start'])==2, process=process)
        process.terminate();self.finish(process,expected=3)
        for path in (self.state/'sessions').glob('*/session.json'):
            self.assertEqual(read(path)['state'],'interrupted')
            self.assertFalse(read(path)['lease']['held'])
        self.assertFalse(any(alive(e['pid']) for e in self.stamps()))
        self.assertFalse(git(self.repo,'for-each-ref','--format=%(refname)','refs/swarm/claims'))
        release.touch();self.cli()

    def test_input_destinations_cannot_replace_attestations(self):
        self.fixture(subset=['alpha'])
        self.graph['external_inputs']=[dict(artifact_id='external',sha256='a'*64,description='abstract input')]
        self.node('alpha')['inputs']=[dict(artifact_id='external',edge='context',requires_verified=False,materialize_as='.swarm/containment.json')]
        write(self.program,self.graph)
        result=self.cli(expected=2)
        self.assertEqual(result['code'],'input_path_outside_inputs')
        self.assertFalse(self.state.exists())
        self.assertFalse((self.root/'worktrees').exists())
        for raw in ('.swarm/vendor_policy_ack.json','../escape','/tmp/escape','.swarm/inputs/../containment.json'):
            self.assertFalse(ws.inside_input_path(raw))

    def test_state_store_worktrees_outside_checkout(self):
        self.fixture(subset=['alpha'])
        for key in ('state_dir','store','worktree_parent'):
            with self.subTest(key=key):
                config={**self.config,key:str(self.repo/'forbidden')};write(self.config_path,config)
                result=self.cli('validate-run',expected=2)
                self.assertEqual(result['code'],key+'_inside_checkout')
        self.assertFalse((self.repo/'forbidden').exists())

    def test_scope_predicates_agree_and_branch_namespace(self):
        self.fixture(subset=['alpha','beta','gamma'])
        scopes=['src/a','src/a/','src/ab/','src/b/','x','./x/',' space/ ','win\\scope/']
        paths=['src/a','src/a/file','src/ab/file','src/b/file','x','x/y','space/a','win/scope/a']
        for left in scopes:
            for right in scopes:
                if not pg.scopes_overlap(left,right):
                    self.assertFalse(any(path_in_scope(p,[left]) and path_in_scope(p,[right]) for p in paths),(left,right))
        config=ws.validate_run(self.config_path)[0]
        for n in self.graph['nodes']:
            self.assertIsNone(parse_task_id_from_branch(ws.names(config,self.graph['program_id'],n)[1]))

    def test_launch_session_errors_retry_once_without_attempt(self):
        """Real preparation errors at start and resume consume no new attempt."""
        release = self.root / 'release'
        self.fixture(subset=['alpha', 'beta'], scenarios={'beta':dict(wait_file=str(release))})
        scheduler = ws.Scheduler(self.config_path)
        for nid, resume in [('alpha', False), ('beta', True)]:
            with self.subTest(operation='resume' if resume else 'start'):
                session = self.prepared_session(scheduler, nid)
                if resume:
                    scheduler.start_session(nid, resume=False)
                    wait_for(lambda: any(e['pid'] == session._process.pid for e in self.stamps()))
                    session.terminate('fixture_interrupted')
                prior = deepcopy(session.record['attempts'])
                dispatched_attempts = scheduler.state['nodes'][nid]['attempts']
                # Filesystem failure injection: exchange preparation wraps this
                # boundary with its own stable code. Session is never replaced.
                with patch.object(session, '_write_exchange', side_effect=OSError('cannot write exchange')) as write_exchange:
                    scheduler.start_session(nid, resume=resume)
                self.assertEqual(write_exchange.call_count, 2)
                self.assertEqual(session.record['attempts'], prior)
                self.assertEqual(scheduler.state['nodes'][nid]['attempts'], dispatched_attempts)
                self.assertEqual(scheduler.state['nodes'][nid]['state'], 'failed')
                self.assertEqual(scheduler.state['nodes'][nid]['launch_errors'], 2)
                self.assertFalse(session.record['lease']['held'])
                self.assertEqual(sum(e.get('reason') == 'exchange_prepare_failed' and e.get('node_id') == nid
                                     and bool(e.get('escalation')) for e in self.events()), 1)

    def test_launch_inspection_error_retries_once_without_attempt(self):
        self.fixture(subset=['alpha'])
        scheduler = ws.Scheduler(self.config_path)
        session = self.prepared_session(scheduler)
        # OS inspection denial cannot be safely forced on demand. Inject only
        # the native boundary; the real Session converts and raises its code.
        with patch.object(process_control, 'identity', side_effect=process_control.ProcessControlError(
                'process_inspection_unavailable', 'injected native denial')) as inspect:
            scheduler.start_session('alpha', resume=False)
        self.assertEqual(inspect.call_count, 2)
        self.assertEqual(session.record['attempts'], [])
        self.assertEqual(scheduler.state['nodes']['alpha']['attempts'], 0)
        self.assertEqual(scheduler.state['nodes']['alpha']['refusal_codes'], ['process_inspection_unavailable'])
        self.assertFalse(session.record['lease']['held'])
        self.assertFalse(self.stamps())

    def test_real_launcher_without_process_group_retries_once(self):
        self.fixture(subset=['alpha'])
        scheduler = ws.Scheduler(self.config_path)
        session = self.prepared_session(scheduler)
        launched = []
        def bad_launcher(**kwargs):
            with open(kwargs['stdout_path'], 'ab') as out, open(kwargs['stderr_path'], 'ab') as err:
                proc = subprocess.Popen(kwargs['argv'], cwd=kwargs['cwd'], env=kwargs['env'],
                                        stdin=kwargs['stdin'], stdout=out, stderr=err)
            launched.append(proc)
            return proc
        session.launcher = bad_launcher
        scheduler.start_session('alpha', resume=False)
        self.assertEqual(len(launched), 2)
        self.assertTrue(all(proc.returncode is not None and not alive(proc.pid) for proc in launched))
        self.assertEqual(scheduler.state['nodes']['alpha']['attempts'], 0)
        self.assertEqual(scheduler.state['nodes']['alpha']['launch_errors'], 2)
        self.assertEqual(scheduler.state['nodes']['alpha']['refusal_codes'], ['launcher_process_group_required'])
        self.assertFalse(session.record['lease']['held'])
        # The real session keeps two failed-launch audit records, distinct from
        # the scheduler's count of dispatched attempts.
        self.assertEqual(len(session.record['attempts']), 2)

    def test_uncertain_process_group_never_retries(self):
        """A real live group and real claim retain both capacity and scope."""
        release = self.root / 'release'
        self.fixture(subset=['alpha','beta'], scenarios={'alpha':dict(wait_file=str(release))})
        self.node('alpha')['allowed_paths'].append('work/shared/')
        self.graph['limits']['max_parallel']=1;self.update_graph()
        scheduler=ws.Scheduler(self.config_path)
        session = self.prepared_session(scheduler)
        scheduler.start_session('alpha', resume=False)
        pid = session._process.pid
        wait_for(lambda: any(e['pid'] == pid for e in self.stamps()))
        # Reproduce an ended record with a surviving local group. The real
        # settlement retains its claim; real resume inspects that live group.
        session._finish('failed', 'fixture_unconfirmed_group', None)
        self.assertTrue(alive(pid))
        self.assertTrue(session.record['lease']['held'])
        self.assertTrue(git(self.repo, 'show-ref', '--verify', session.record['lease']['ref']))
        with self.assertRaises(ws.SessionError) as caught:
            session.release()
        self.assertEqual(caught.exception.code, 'process_group_not_gone')
        for code in ('process_group_not_gone', 'launcher_process_group_required'):
            # The second case checks that a different launch label cannot erase
            # real exclusion. Such a label is not naturally raised by resume.
            boundary = (patch.object(session, 'resume', wraps=session.resume) if code == 'process_group_not_gone'
                        else patch.object(session, 'resume', side_effect=ws.SessionError(code)))
            with self.subTest(code=code), boundary as resume:
                scheduler.start_session('alpha', resume=True)
                self.assertEqual(resume.call_count, 1)
                self.assertEqual(len(session.record['attempts']), 1)
                self.assertEqual(scheduler.state['nodes']['alpha']['state'], 'blocked')
                self.assertTrue(session.record['lease']['held'])
                scheduler.dispatch()
                holds=scheduler.state['nodes']['beta']['hold_reasons']
                self.assertIn(dict(reason='capacity'),holds)
                self.assertIn(dict(reason='scope_conflict',node_id='alpha'),holds)
                self.assertFalse(any(e['node'] == 'beta' for e in self.stamps()))
        scheduler.ended('alpha')
        self.assertEqual(scheduler.state['nodes']['alpha']['state'], 'blocked')
        session._kill_group()
        self.assertTrue(process_control.group_gone(pid))
        session.release()
        self.assertFalse(session.record['lease']['held'])
        self.assertFalse(git(self.repo,'for-each-ref','--format=%(refname)','refs/swarm/claims'))

    def test_hardened_terminal_states_do_not_resume(self):
        """Last-defence input failures preserve real stricter terminal states."""
        release = self.root / 'release'
        self.fixture(subset=['alpha'], scenarios={'alpha':dict(wait_file=str(release))})
        scheduler=ws.Scheduler(self.config_path)
        for state, expected in [('stalled','stalled'),('blocked','blocked'),('envelope_breached','failed'),('lease_lost','blocked')]:
            with self.subTest(state=state):
                session = self.prepared_session(scheduler)
                scheduler.start_session('alpha', resume=False)
                pid = session._process.pid
                wait_for(lambda: any(e['pid'] == pid for e in self.stamps()))
                # Unexpected input exceptions cannot be forced portably. Fail
                # the input reader after the real stop kills the real group.
                with patch.object(session, '_surviving', side_effect=RuntimeError('input failure')):
                    with self.assertRaisesRegex(RuntimeError, 'input failure'):
                        session._stop(state, state)
                self.assertEqual(session.record['state'], state)
                self.assertEqual(session.record['attempts'][-1]['input_error'], 'RuntimeError')
                self.assertFalse(alive(pid))
                self.assertTrue(process_control.group_gone(pid))
                self.assertFalse(session.record['lease']['held'])
                with patch.object(session, 'resume', wraps=session.resume) as resume:
                    scheduler.ended('alpha')
                self.assertEqual(scheduler.state['nodes']['alpha']['state'],expected)
                resume.assert_not_called()

    def test_artifact_limit_passes_to_session_spec(self):
        """Real sessions use the default and enforce a forwarded graph bound."""
        self.fixture(subset=['alpha', 'beta'])
        self.graph['limits']['max_attempts'] = 1
        self.update_graph()
        scheduler=ws.Scheduler(self.config_path)
        default_session = self.prepared_session(scheduler)
        self.assertNotIn('max_artifact_bytes', default_session.spec['limits'])
        scheduler.start_session('alpha', resume=False)
        sessions.run_to_completion(default_session)
        scheduler.ended('alpha')
        self.assertEqual(scheduler.state['nodes']['alpha']['state'], 'complete')
        # The graph schema still forbids this extension. Keep only the graph
        # injection until its owner adds the field; use a real Session and agent.
        scheduler.graph['limits']['max_artifact_bytes'] = 1
        session = self.prepared_session(scheduler, 'beta')
        self.assertEqual(session.spec['limits']['max_artifact_bytes'], 1)
        self.assertEqual(session.spec['binding'], pg.node_binding(self.graph, scheduler.policy, 'beta'))
        scheduler.start_session('beta', resume=False)
        sessions.run_to_completion(session)
        scheduler.ended('beta')
        self.assertEqual(session.record['state'], 'incomplete')
        self.assertEqual(scheduler.state['nodes']['beta']['state'], 'failed')
        self.assertFalse(session.record['obligations'][0]['met'])
        events = [json.loads(line) for line in (session.session_dir / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(e.get('reason') == 'artifact_max_artifact_bytes_exceeded' for e in events))
        self.assertNotIn('beta_result', scheduler.state['artifacts'])

    def test_report_metrics_from_events_only(self):
        self.state.mkdir()
        values=[dict(event='node_declared',node_id='pending',binding=dict(family='codex'),time=0),
                dict(event='session_started',node_id='alpha',session_id='a',attempt=1,started_at=1,time=1,binding=dict(family_requested='codex',resolved_model=None,resolved_effort=None)),
                dict(event='session_started',node_id='beta',session_id='b',attempt=1,started_at=2,time=2,binding=dict(family_requested='codex',resolved_model=None,resolved_effort=None)),
                dict(event='session_ended',node_id='alpha',session_id='a',attempt=1,time=4,binding=dict(family_requested='codex',resolved_model='stub-model-a',resolved_effort=None)),
                dict(event='session_ended',node_id='beta',session_id='b',attempt=1,time=5,binding=dict(family_requested='codex',resolved_model='stub-model-a',resolved_effort=None))]
        for value in values:
            ws.append_event(self.state,value,journal_path=Path('events.jsonl'))
        report=ws.report(self.state)
        self.assertEqual(report['largest_concurrency'],2)
        self.assertEqual(report['parallel_share'],0.5)
        self.assertEqual(report['nodes']['pending']['family'],'codex')
        self.assertEqual(report['nodes']['pending']['attempts'],0)

    def test_run_cleanup_error_keeps_reservation_and_sibling_attempt(self):
        release = self.root / 'sibling-release'
        self.fixture(subset=['alpha', 'beta', 'theta'],
                     scenarios={'beta':dict(wait_file=str(release))})
        self.node('theta')['allowed_paths'].append('work/alpha/')
        self.graph['shared_surfaces'].append('work/alpha/')
        self.graph['limits']['max_parallel'] = 2
        self.update_graph()
        scheduler = ws.Scheduler(self.config_path)
        terminate = process_control.terminate_group
        def fail_alpha(pgid, *args, **kwargs):
            if pgid == scheduler.sessions['alpha'].record['attempts'][-1]['pgid']:
                release.touch()
                raise process_control.ProcessControlError('process_group_not_gone')
            return terminate(pgid, *args, **kwargs)
        try:
            with patch.object(process_control, 'terminate_group', side_effect=fail_alpha):
                self.assertEqual(scheduler.run(), 3)
            alpha = scheduler.state['nodes']['alpha']
            self.assertEqual((alpha['state'], alpha['refusal_codes']), ('blocked', ['process_group_not_gone']))
            self.assertTrue(scheduler.sessions['alpha'].record['lease']['held'])
            self.assertTrue(git(self.repo, 'show-ref', '--verify', scheduler.sessions['alpha'].record['lease']['ref']))
            self.assertEqual(scheduler.state['nodes']['beta']['state'], 'complete')
            self.assertEqual(scheduler.state['nodes']['beta']['attempts'], 1)
            self.assertFalse(any(e['node'] == 'theta' for e in self.stamps()))
            self.assertIn(dict(reason='scope_conflict', node_id='alpha'), scheduler.state['nodes']['theta']['hold_reasons'])
            self.assertTrue(any(e['event'] == 'node_holds' and e['node_id'] == 'theta' and
                                dict(reason='capacity') in e['reasons'] for e in self.events()))
            self.assertTrue(any(e.get('escalation') and e.get('node_id') == 'alpha' and
                                e.get('reason') == 'process_group_not_gone' for e in self.events()))
            self.assertTrue(any(e['event'] == 'dispatch_error' and e.get('session_id') == alpha['session_id'] and
                                e['code'] == 'process_group_not_gone' for e in self.events()))
        finally:
            self.sessions.extend(scheduler.sessions.values())

    def test_run_poll_artifact_timeout_preserves_sibling_attempt(self):
        release = self.root / 'sibling-release'
        self.fixture(subset=['alpha', 'beta'], scenarios={'beta':dict(wait_file=str(release))})
        self.graph['limits']['max_attempts'] = 1
        self.update_graph()
        scheduler = ws.Scheduler(self.config_path)
        surviving = sessions.Session._surviving
        def timeout_alpha(session):
            if session.record['node_id'] == 'alpha':
                release.touch()
                raise ws.SessionError('artifact_read_timeout')
            return surviving(session)
        try:
            with patch.object(sessions.Session, '_surviving', timeout_alpha):
                self.assertEqual(scheduler.run(), 3)
            self.assertEqual(scheduler.state['nodes']['beta']['state'], 'complete')
            self.assertEqual(scheduler.state['nodes']['beta']['attempts'], 1)
            self.assertEqual(scheduler.state['nodes']['alpha']['state'], 'failed')
            self.assertTrue(any(e['event'] == 'dispatch_error' and e.get('session_id') == scheduler.sessions['alpha'].session_id
                                and e['code'] == 'artifact_read_timeout' for e in self.events()))
        finally:
            self.sessions.extend(scheduler.sessions.values())

    def test_stop_attempts_all_sessions_after_cleanup_error(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha', 'beta'], scenarios={n:dict(wait_file=str(release)) for n in ('alpha', 'beta')})
        scheduler = ws.Scheduler(self.config_path)
        for nid in ('alpha', 'beta'):
            self.prepared_session(scheduler, nid)
            scheduler.start_session(nid, resume=False)
        wait_for(lambda: len([e for e in self.stamps() if e['kind'] == 'start']) == 2)
        terminate = process_control.terminate_group
        def fail_alpha(pgid, *args, **kwargs):
            if pgid == scheduler.sessions['alpha']._process.pid:
                raise process_control.ProcessControlError('process_group_not_gone')
            return terminate(pgid, *args, **kwargs)
        with patch.object(process_control, 'terminate_group', side_effect=fail_alpha):
            errors = scheduler.stop()
        self.assertEqual([e['code'] for e in errors], ['process_group_not_gone'])
        self.assertEqual(scheduler.sessions['beta'].record['state'], 'interrupted')
        self.assertFalse(scheduler.sessions['beta'].record['lease']['held'])
        self.assertEqual(scheduler.state['nodes']['alpha']['state'], 'blocked')

    def test_recover_error_is_journaled_with_session(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha', 'beta', 'theta'], scenarios={
            'alpha':dict(wait_file=str(release)),
            'beta':dict(wait_file=str(release), wait_first_only=True)})
        self.node('theta')['allowed_paths'].append('work/alpha/')
        self.graph['shared_surfaces'].append('work/alpha/')
        self.graph['limits']['max_parallel'] = 2
        self.update_graph()
        process = self.start()
        wait_for(lambda: {'alpha', 'beta'} <= {e['node'] for e in self.stamps() if e['kind'] == 'start'}, process=process)
        process.kill()
        self.finish(process, expected=-signal.SIGKILL)
        scheduler = ws.Scheduler(self.config_path)
        recover = sessions.Session.recover
        def fail_alpha(session):
            if session.spec['node_id'] == 'alpha':
                raise ws.SessionError('process_group_not_gone')
            return recover(session)
        try:
            with patch.object(sessions.Session, 'recover', fail_alpha):
                self.assertEqual(scheduler.run(), 3)
            alpha = scheduler.state['nodes']['alpha']
            session = scheduler.sessions['alpha']
            self.assertEqual((alpha['state'], alpha['refusal_codes']), ('blocked', ['process_group_not_gone']))
            self.assertTrue(session.record['lease']['held'])
            self.assertTrue(git(self.repo, 'show-ref', '--verify', session.record['lease']['ref']))
            self.assertTrue(alive(session.record['attempts'][-1]['pid']))
            self.assertEqual(scheduler.state['nodes']['beta']['state'], 'complete')
            self.assertEqual(scheduler.state['nodes']['beta']['attempts'], 2)
            self.assertFalse(any(e['node'] == 'theta' for e in self.stamps()))
            self.assertIn(dict(reason='scope_conflict', node_id='alpha'), scheduler.state['nodes']['theta']['hold_reasons'])
            self.assertEqual(sum(e.get('escalation') is True and e.get('node_id') == 'alpha' and
                                 e.get('reason') == 'process_group_not_gone' for e in self.events()), 1)
            self.assertTrue(any(e['event'] == 'dispatch_error' and e.get('session_id') == session.session_id and
                                e['code'] == 'process_group_not_gone' for e in self.events()))
            # A later stop must retain the failed recovery's unowned reservation.
            with patch.object(session, 'terminate', wraps=session.terminate) as terminate:
                scheduler.stop()
            terminate.assert_not_called()
            self.assertEqual(self.snapshot_state()['nodes']['alpha'], alpha)
            self.assertTrue(session.record['lease']['held'])
        finally:
            self.sessions.extend(scheduler.sessions.values())

    def test_failed_launch_survives_stop_and_restart(self):
        self.fixture(subset=['alpha', 'beta'])
        scheduler = ws.Scheduler(self.config_path)
        write_exchange = sessions.Session._write_exchange
        def fail_alpha(session, *args, **kwargs):
            if session.spec['node_id'] == 'alpha':
                raise OSError('cannot prepare exchange')
            return write_exchange(session, *args, **kwargs)
        try:
            with patch.object(sessions.Session, '_write_exchange', fail_alpha):
                self.assertEqual(scheduler.run(), 3)
            before = deepcopy(scheduler.state['nodes']['alpha'])
            self.assertEqual((before['state'], before['refusal_codes']), ('failed', ['exchange_prepare_failed']))
            scheduler.stop()
            self.assertEqual(self.snapshot_state()['nodes']['alpha'], before)
            self.cli(expected=3)
            self.assertEqual(self.snapshot_state()['nodes']['alpha'], before)
            self.assertEqual(sum(e.get('escalation') is True and e.get('node_id') == 'alpha' and
                                 e.get('reason') == 'exchange_prepare_failed' for e in self.events()), 1)
            self.assertFalse(any(e['node'] == 'alpha' for e in self.stamps()))
            self.assertEqual(self.snapshot_state()['nodes']['beta']['attempts'], 1)
        finally:
            self.sessions.extend(scheduler.sessions.values())

    def test_stop_does_not_terminate_prior_blocked_session(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha', 'beta'], scenarios={n:dict(wait_file=str(release)) for n in ('alpha', 'beta')})
        process = self.start()
        wait_for(lambda: len([e for e in self.stamps() if e['kind'] == 'start']) == 2, process=process)
        process.kill()
        self.finish(process, expected=-signal.SIGKILL)
        # Persist the earlier owner's blocked/lease-held decision; keep its real group.
        prior = ws.Scheduler(self.config_path)
        prior.transition('alpha', 'blocked', 'lease_held')
        alpha = deepcopy(self.session_record('alpha'))
        scheduler = ws.Scheduler(self.config_path)
        dispatch = scheduler.dispatch
        def stop_after_recovery():
            dispatch()
            wait_for(lambda: any(e['node'] == 'beta' and e['kind'] == 'start' and e['attempt'] == 2 for e in self.stamps()))
            scheduler.queue.put(('stop', signal.SIGTERM))
        try:
            with patch.object(scheduler, 'dispatch', side_effect=stop_after_recovery):
                self.assertEqual(scheduler.run(), 3)
            self.assertEqual(self.session_record('alpha'), alpha)
            self.assertTrue(alive(alpha['attempts'][-1]['pid']))
            self.assertEqual(self.snapshot_state()['nodes']['alpha']['refusal_codes'], ['lease_held'])
            self.assertEqual(self.session_record('beta')['state'], 'interrupted')
            self.assertFalse(self.session_record('beta')['lease']['held'])
            self.assertEqual(sum(e['node'] == 'alpha' and e['kind'] == 'start' for e in self.stamps()), 1)
        finally:
            self.sessions.extend(scheduler.sessions.values())

    def test_final_attempt_interruption_escalates_on_restart(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha'], scenarios={'alpha':dict(wait_file=str(release))})
        self.graph['limits']['max_attempts'] = 1
        self.update_graph()
        process = self.start()
        wait_for(lambda: any(e['kind'] == 'start' for e in self.stamps()), process=process)
        process.terminate()
        self.finish(process, expected=3)
        release.touch()
        self.cli(expected=3)
        self.cli(expected=3)
        node = self.snapshot_state()['nodes']['alpha']
        self.assertEqual((node['state'], node['refusal_codes'], node['attempts']), ('failed', ['interrupted'], 1))
        self.assertEqual(sum(e.get('escalation') is True and e.get('node_id') == 'alpha' and
                             e.get('reason') == 'interrupted' for e in self.events()), 1)
        self.assertEqual(sum(e['kind'] == 'start' for e in self.stamps()), 1)

    def test_resume_obeys_program_spend_ceiling(self):
        self.fixture(subset=['alpha'], scenarios={'alpha':dict(crash=True, cost=2)})
        self.graph['envelope']['max_spend_usd'] = 1
        self.update_graph()
        scheduler = ws.Scheduler(self.config_path)
        self.assertEqual(scheduler.run(), 3)
        self.assertEqual(scheduler.state['nodes']['alpha']['attempts'], 1)
        self.assertIn(dict(reason='spend_ceiling'), scheduler.state['nodes']['alpha']['hold_reasons'])
        self.assertTrue(any(e.get('escalation_class') == 'budget_breach' for e in self.events()))

    def test_resume_obeys_strict_missing_usage_hold(self):
        self.fixture(subset=['alpha'], scenarios={'alpha':dict(crash=True, no_usage=True)})
        self.graph['envelope']['max_spend_usd'] = 1
        self.update_graph()
        scheduler = ws.Scheduler(self.config_path)
        self.assertEqual(scheduler.run(), 3)
        self.assertEqual(scheduler.state['nodes']['alpha']['attempts'], 1)
        self.assertIn(dict(reason='spend_unverifiable'), scheduler.state['nodes']['alpha']['hold_reasons'])

    def test_restart_under_reached_ceiling_resumes_nothing(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha'], scenarios={'alpha':dict(wait_file=str(release), cost=1)})
        self.graph['envelope']['max_spend_usd'] = 1
        self.update_graph()
        process = self.start()
        wait_for(lambda: self.snapshot_state()['nodes']['alpha']['session_id'] and
                 self.session_record('alpha')['usage']['cost_usd'] == 1, process=process)
        process.terminate()
        self.finish(process, expected=3)
        release.touch()
        scheduler = ws.Scheduler(self.config_path)
        self.assertEqual(scheduler.run(), 3)
        self.assertEqual(scheduler.state['nodes']['alpha']['attempts'], 1)
        self.assertEqual(sum(e['kind'] == 'start' for e in self.stamps()), 1)
        self.assertIn(dict(reason='spend_ceiling'), scheduler.state['nodes']['alpha']['hold_reasons'])

    def test_created_session_after_sigkill_obeys_reached_ceiling(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha', 'beta'], scenarios={'beta':dict(wait_file=str(release), cost=1)})
        self.graph['envelope']['max_spend_usd'] = 1
        self.node('beta')['priority'] = 5
        self.update_graph()
        marker = self.root / 'created'
        # Kill at the exact allocation boundary, before the scheduler saves its link.
        code = '''
import signal, sys, threading
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
import workstream_scheduler as ws
signal.alarm(60)
create = ws.Session.create
def paused_create(*args, **kwargs):
    session = create(*args, **kwargs)
    if session.spec['node_id'] != 'alpha':
        return session
    sibling = scheduler.sessions['beta']
    while not (sibling.exchange_dir / 'usage.json').exists():
        threading.Event().wait(0.01)
    sibling._usage()
    sibling._save()
    Path(sys.argv[3]).write_text(session.session_id)
    signal.pause()
    return session
scheduler = ws.Scheduler(sys.argv[2])
with patch.object(ws.Session, 'create', side_effect=paused_create):
    raise SystemExit(scheduler.run())
'''
        process = subprocess.Popen([sys.executable, '-B', '-c', code, str(ROOT / 'scripts'), str(self.config_path), str(marker)],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV)
        self.processes.append(process)
        wait_for(marker.exists, process=process)
        process.kill()
        self.finish(process, expected=-signal.SIGKILL)
        sid = marker.read_text()
        self.assertIsNone(self.snapshot_state()['nodes']['alpha']['session_id'])
        self.assertTrue(read(self.state / 'sessions' / sid / 'session.json')['lease']['held'])
        self.assertEqual(self.session_record('beta')['usage']['cost_usd'], 1)
        starts = [e for e in self.stamps() if e['kind'] == 'start']
        self.cli(expected=3)
        node = self.snapshot_state()['nodes']['alpha']
        self.assertEqual((node['state'], node['attempts'], node['session_id']), ('pending', 0, sid))
        self.assertEqual(node['hold_reasons'], [dict(reason='spend_ceiling')])
        record = read(self.state / 'sessions' / sid / 'session.json')
        self.assertEqual(record['attempts'], [])
        self.assertFalse(record['lease']['held'])
        self.assertEqual([e for e in self.stamps() if e['kind'] == 'start'], starts)
        self.assertFalse(any(e['node'] == 'alpha' for e in self.stamps()))
        self.assertFalse(any(e['event'] == 'session_started' and e['node_id'] == 'alpha' for e in self.events()))

    def created_session_respects_reservation(self, reason):
        release = self.root / 'release'
        self.fixture(subset=['alpha', 'beta'], scenarios={'beta':dict(wait_file=str(release))})
        if reason == 'capacity':
            self.graph['limits']['max_parallel'] = 1
        else:
            self.node('alpha')['allowed_paths'].append('work/shared/')
        self.update_graph()
        prior = ws.Scheduler(self.config_path)
        self.prepared_session(prior)
        self.prepared_session(prior, 'beta')
        prior.start_session('beta', resume=False)
        wait_for(lambda: any(e['node'] == 'beta' and e['kind'] == 'start' for e in self.stamps()))
        scheduler = ws.Scheduler(self.config_path)
        try:
            scheduler.recover()
            alpha = scheduler.state['nodes']['alpha']
            self.assertEqual((alpha['state'], alpha['attempts']), ('pending', 0))
            hold = dict(reason=reason, **({'node_id':'beta'} if reason == 'scope_conflict' else {}))
            self.assertIn(hold, alpha['hold_reasons'])
            self.assertFalse(scheduler.sessions['alpha'].record['lease']['held'])
            self.assertEqual(scheduler.sessions['alpha'].record['attempts'], [])
            self.assertFalse(any(e['node'] == 'alpha' for e in self.stamps()))
            self.assertIn('beta', scheduler.waiting)  # The original supervisor is still alive.
        finally:
            if 'alpha' in scheduler.sessions:
                self.sessions.append(scheduler.sessions['alpha'])

    def test_created_session_recovery_obeys_capacity(self):
        self.created_session_respects_reservation('capacity')

    def test_created_session_recovery_obeys_scope(self):
        self.created_session_respects_reservation('scope_conflict')

    def test_serial_stop_restart_report_does_not_duplicate_attempt(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha'], scenarios={'alpha':dict(wait_file=str(release))})
        process = self.start()
        wait_for(lambda: any(e['kind'] == 'start' for e in self.stamps()), process=process)
        process.terminate()
        self.finish(process, expected=3)
        release.touch()
        self.cli()
        ended = [e for e in self.events() if e['event'] == 'session_ended']
        self.assertEqual(len(ended), 2)
        result = ws.report(self.state)
        self.assertEqual(result['largest_concurrency'], 1)
        self.assertEqual(result['parallel_share'], 0)
        # Old journals may already contain the duplicate. Ignore it on read too.
        ws.append_event(self.state, ended[0], journal_path=Path('events.jsonl'))
        self.assertEqual(ws.report(self.state), result)

    def test_report_ignores_already_closed_attempt(self):
        self.state.mkdir()
        binding = dict(family_requested='codex', resolved_model=None, resolved_effort=None)
        start = dict(event='session_started', node_id='alpha', session_id='a', attempt=1,
                     time=1, started_at=1, binding=binding)
        end = dict(start, event='session_ended', time=2)
        for event in (start, end, end):
            ws.append_event(self.state, event, journal_path=Path('events.jsonl'))
        result = ws.report(self.state)
        self.assertEqual(result['largest_concurrency'], 1)
        self.assertEqual(result['parallel_share'], 0)

    def test_repin_refuses_resumable_brief_and_profile_change(self):
        self.fixture(subset=['alpha'])
        scheduler = ws.Scheduler(self.config_path)
        session = self.prepared_session(scheduler)
        scheduler.start_session('alpha', resume=False)
        wait_for(lambda: any(e['kind'] == 'start' for e in self.stamps()))
        scheduler.stopping = True
        session.terminate('interrupted')
        scheduler.ended('alpha')
        for path in (self.repo / self.node('alpha')['brief'], Path(self.config['launch_profiles']['workstream_owner:codex'])):
            with self.subTest(path=path.name):
                before = path.read_text()
                path.write_text(before + '\n')
                candidate = ws.Scheduler(self.config_path, accept_change=True)
                with self.assertRaises(ws.SchedulerError) as caught:
                    candidate.accept_program_change('fixture', 'must refuse')
                self.assertEqual(caught.exception.code, 'node_session_active')
                path.write_text(before)
        # Re-pinning cannot hide resumability by lowering the new graph's limit;
        # resume still executes the existing session's frozen specification.
        self.graph['limits']['max_attempts'] = 1
        write(self.program, self.graph)
        candidate = ws.Scheduler(self.config_path, accept_change=True)
        with self.assertRaises(ws.SchedulerError) as caught:
            candidate.accept_program_change('fixture', 'cannot replace session limits')
        self.assertEqual(caught.exception.code, 'node_session_active')

    def test_repin_refuses_removal_of_blocked_lease_holder(self):
        release = self.root / 'release'
        self.fixture(subset=['alpha', 'beta'], scenarios={'beta':dict(wait_file=str(release))})
        scheduler = ws.Scheduler(self.config_path)
        session = self.prepared_session(scheduler, 'beta')
        scheduler.start_session('beta', resume=False)
        wait_for(lambda: any(e['node'] == 'beta' and e['kind'] == 'start' for e in self.stamps()))
        session._finish('failed', 'fixture_unconfirmed_group', None)
        scheduler.transition('beta', 'blocked', 'process_group_not_gone')
        self.assertTrue(session.record['lease']['held'])
        self.graph['nodes'] = [self.node('alpha')]
        write(self.program, self.graph)
        candidate = ws.Scheduler(self.config_path, accept_change=True)
        with self.assertRaises(ws.SchedulerError) as caught:
            candidate.accept_program_change('fixture', 'must refuse')
        self.assertEqual(caught.exception.code, 'node_session_active')

    def test_accept_binding_clears_only_accepted_resolution(self):
        self.fixture(subset=['alpha', 'beta', 'theta'], scenarios={
            'beta':dict(model='stub-model-b', effort='stub-effort-z'), 'theta':dict(model='stub-model-c')})
        self.node('beta')['depends_on'] = ['alpha']
        self.node('theta')['depends_on'] = ['beta']
        self.update_graph()
        scheduler = ws.Scheduler(self.config_path)
        self.assertEqual(scheduler.run(), 0)
        self.cli('accept-binding', role='workstream_owner', family='codex', accepted_by='fixture', reason='accept latest')
        state = self.snapshot_state()
        self.assertTrue(state['nodes']['beta']['binding_drift'])
        self.assertTrue(state['artifacts']['beta_result']['flagged'])
        self.assertFalse(state['nodes']['theta']['binding_drift'])
        self.assertFalse(state['artifacts']['theta_result']['flagged'])
        self.assertEqual(read(self.state / 'binding_observed.json')['workstream_owner:codex']['resolved_model'], 'stub-model-c')
        self.cli('accept-binding', role='workstream_owner', family='codex', accepted_by='fixture', reason='accept remaining')
        state = self.snapshot_state()
        self.assertFalse(state['nodes']['beta']['binding_drift'])
        self.assertFalse(state['artifacts']['beta_result']['flagged'])
        self.assertFalse(state['nodes']['theta']['binding_drift'])
        self.assertFalse(state['artifacts']['theta_result']['flagged'])
        self.assertFalse(state['binding_conflicts'])
        accepted = [e['accepted']['resolved_model'] for e in self.events() if e['event'] == 'binding_accepted']
        self.assertEqual(accepted, ['stub-model-c', 'stub-model-b'])
        self.assertEqual(read(self.state / 'binding_observed.json')['workstream_owner:codex']['resolved_model'], accepted[-1])

    def accept_verifier_without_stored_verdict(self, interrupted):
        release = self.root / 'release'
        scenario = dict(model='stub-model-b', **(dict(wait_file=str(release)) if interrupted else dict(crash=True)))
        self.fixture(subset=['alpha', 'verify'], scenarios={'verify':scenario})
        self.graph['limits']['max_attempts'] = 1
        self.update_graph()
        ws.Scheduler(self.config_path)
        write(self.state / 'binding_observed.json', {'verifier:fable':dict(resolved_model='stub-model-a', resolved_effort='stub-effort-a')})
        if interrupted:
            process = self.start()
            wait_for(lambda: self.snapshot_state()['nodes']['verify']['session_id'] and
                     (Path(self.session_record('verify')['workspace']) / '.swarm/session/usage.json').exists(), process=process)
            process.terminate()
            self.finish(process, expected=3)
        else:
            self.cli(expected=3)
        before = self.snapshot_state()['nodes']['verify']
        self.assertTrue(before['binding_drift'])
        self.assertEqual(before['state'], 'failed')
        self.assertEqual(before['refusal_codes'], ['interrupted' if interrupted else 'failed'])
        self.assertNotIn('verify_result', self.snapshot_state()['artifacts'])
        self.cli('accept-binding', role='verifier', family='fable', accepted_by='fixture', reason='accept failed attempt resolution')
        state = self.snapshot_state()
        self.assertEqual(state['nodes']['verify'], {**before, 'binding_drift':False})
        self.assertIsNone(state['artifacts']['alpha_result']['verified'])
        self.assertNotIn('verifier:fable', state['binding_conflicts'])
        observed = read(self.state / 'binding_observed.json')['verifier:fable']
        accepted = [e for e in self.events() if e['event'] == 'binding_accepted']
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]['accepted'], observed)
        self.assertEqual(observed['resolved_model'], 'stub-model-b')

    def test_accept_failed_verifier_binding_without_verdict(self):
        self.accept_verifier_without_stored_verdict(False)

    def test_accept_interrupted_verifier_binding_without_verdict(self):
        self.accept_verifier_without_stored_verdict(True)

    def test_accept_verifier_binding_validates_before_writing(self):
        self.fixture(subset=['alpha', 'verify'], scenarios={'verify':dict(model='stub-model-b')})
        ws.Scheduler(self.config_path)
        write(self.state / 'binding_observed.json', {'verifier:fable':dict(resolved_model='stub-model-a', resolved_effort='stub-effort-a')})
        self.cli()
        scheduler = ws.Scheduler(self.config_path)
        path = scheduler.store.verify(scheduler.state['artifacts']['verify_result']['ref'])
        path.chmod(0o644)
        path.write_text('corrupt stored verdict\n')
        before = {name:(self.state / name).read_bytes() for name in ('scheduler.json', 'binding_observed.json', 'events.jsonl', 'escalations.jsonl')}
        self.cli('accept-binding', expected=2, role='verifier', family='fable', accepted_by='fixture', reason='must validate first')
        self.assertEqual({name:(self.state / name).read_bytes() for name in before}, before)

    def test_accept_verifier_binding_uses_stored_verdict(self):
        self.fixture(subset=['alpha', 'verify'], scenarios={'verify':dict(verdict='disagree')})
        scheduler = ws.Scheduler(self.config_path)
        self.assertEqual(scheduler.run(), 0)
        record = scheduler.state['nodes']['verify']
        record['binding_drift'] = True
        bound = scheduler.sessions['verify'].record['binding']
        value = {k:bound[k] for k in ('resolved_model', 'resolved_effort')}
        scheduler.state['binding_conflicts']['verifier:fable'] = dict(values=[value])
        scheduler.state['artifacts']['verify_result']['flagged'] = True
        scheduler.state['artifacts']['alpha_result']['verified'] = None
        stored = deepcopy(scheduler.state['artifacts']['verify_result']['ref'])
        workspace = Path(record['workspace'])
        verdict = workspace / self.node('verify')['outputs'][0]['path']
        value = read(verdict)
        value['verdicts'][0]['verdict'] = 'agree'
        write(verdict, value)
        git(workspace, 'add', '.')
        git(workspace, 'commit', '-m', 'changed live verdict')
        scheduler.accept_binding('verifier', 'fable', 'fixture', 'accept stored report')
        self.assertEqual(scheduler.state['artifacts']['alpha_result']['verified'], 'disagree')
        self.assertEqual(scheduler.state['artifacts']['verify_result']['ref'], stored)

    def test_session_spend_alone_does_not_wait_for_probe(self):
        self.fixture(subset=['alpha', 'beta'], scenarios={'alpha':dict(cost=1)})
        self.graph['envelope']['max_spend_usd'] = 1
        self.node('beta')['depends_on'] = ['alpha']
        self.update_graph()
        value = self.root / 'spend.json'
        write(value, dict(queue=0))
        self.config['probes'] = dict(external_spend={**self.probe(value), 'measure':'number'})
        write(self.config_path, self.config)
        scheduler = ws.Scheduler(self.config_path)
        get = scheduler.queue.get
        def no_wait_after_internal_ceiling(*args, **kwargs):
            if scheduler.state['nodes']['alpha']['state'] == 'complete':
                self.fail('waited for a probe that cannot clear internal spend')
            return get(*args, **kwargs)
        with patch.object(scheduler.queue, 'get', side_effect=no_wait_after_internal_ceiling):
            self.assertEqual(scheduler.run(), 3)
        self.assertEqual(scheduler.state['nodes']['beta']['hold_reasons'], [dict(reason='spend_ceiling')])



    def integration_fixture_without_session(self):
        self.fixture(subset=['alpha','integrate_first'])
        self.node('integrate_first')['integrates']=['alpha']
        self.update_graph()
        scheduler=ws.Scheduler(self.config_path)
        workspace=Path(scheduler.workspace('alpha'))
        output=workspace/'work/alpha/result.json'
        output.parent.mkdir(parents=True);output.write_text('committed output\n')
        git(workspace,'add','work/alpha/result.json');git(workspace,'commit','-m','fixture output')
        author=dict(node_id='alpha',session_id='fixture',role='workstream_owner',family='codex',backend='codex',resolved_model=None,resolved_effort=None)
        ref=scheduler.store.put(output,program_id=self.graph['program_id'],artifact_id='alpha_result',author=author)
        scheduler.state['nodes']['alpha']['state']='complete'
        scheduler.state['nodes']['alpha']['commit']=git(workspace,'rev-parse','HEAD')
        scheduler.state['artifacts']['alpha_result']=dict(ref=ref,producer='alpha',available=True,flagged=False,verified=None)
        scheduler.save()
        return scheduler

    def test_integration_rejects_tip_moved_after_collection(self):
        scheduler = self.integration_fixture_without_session()
        record = scheduler.state['nodes']['alpha']
        extra = Path(record['workspace']) / 'work/alpha/extra.txt'
        extra.write_text('uncollected change\n')
        git(record['workspace'], 'add', '.')
        git(record['workspace'], 'commit', '-m', 'later commit')
        scheduler.integrate('integrate_first')
        result = scheduler.state['nodes']['integrate_first']
        self.assertEqual((result['state'], result['refusal_codes']), ('blocked', ['tip_moved_after_collection']))
        self.assertFalse(scheduler.state['integration_candidates'])

    def test_integration_same_named_tag_cannot_shadow_branch(self):
        scheduler = self.integration_fixture_without_session()
        record = scheduler.state['nodes']['alpha']
        git(self.repo, 'tag', record['branch'], scheduler.state['base_commit'])
        scheduler.integrate('integrate_first')
        self.assertEqual(scheduler.state['nodes']['integrate_first']['state'], 'complete')
        request = read(self.state / 'integration/integrate_first-request.json')
        self.assertEqual(request['branches'][0]['branch'], 'refs/heads/' + record['branch'])
        candidate = scheduler.state['integration_candidates']['integrate_first']['commit']
        self.assertEqual(git(self.repo, 'show', candidate + ':work/alpha/result.json'), 'committed output')

    def test_collect_waits_for_released_session_lease(self):
        self.fixture(subset=['alpha'])
        scheduler = ws.Scheduler(self.config_path)
        session = self.prepared_session(scheduler)
        scheduler.start_session('alpha', resume=False)
        sessions.run_to_completion(session)
        session._acquire()
        self.assertTrue(session.record['lease']['held'])
        scheduler.ended('alpha')
        self.assertEqual(scheduler.state['nodes']['alpha']['state'], 'blocked')
        self.assertEqual(scheduler.state['nodes']['alpha']['refusal_codes'], ['process_group_not_gone'])
        self.assertNotIn('alpha_result', scheduler.state['artifacts'])

    def test_integration_recovery_rejects_workspace_attestation(self):
        scheduler=self.integration_fixture_without_session()
        workspace,branch=ws.names(scheduler.config,self.graph['program_id'],self.node('integrate_first'))
        git(self.repo,'worktree','add','-b',branch,workspace,scheduler.state['base_commit'])
        forged=dict(ok=True,base_commit=scheduler.state['base_commit'],candidate_tip=git(workspace,'rev-parse','HEAD'),candidate_branch=branch)
        write(Path(workspace)/'.swarm/integration_record.json',forged)
        scheduler.integrate('integrate_first')
        self.assertEqual(scheduler.state['nodes']['integrate_first']['state'],'blocked')
        self.assertEqual(scheduler.state['nodes']['integrate_first']['refusal_codes'],['integration_interrupted'])
        self.assertFalse(scheduler.state['integration_candidates'])
        # Even an external record must bind the admitted source commits.
        write(scheduler.root/'integration/integrate_first.json',forged)
        scheduler.integrate('integrate_first')
        self.assertEqual(scheduler.state['nodes']['integrate_first']['state'],'blocked')
        self.assertFalse(scheduler.state['integration_candidates'])

    def test_integration_durable_external_record_reused(self):
        scheduler=self.integration_fixture_without_session()
        scheduler.integrate('integrate_first')
        self.assertEqual(scheduler.state['nodes']['integrate_first']['state'],'complete')
        candidate=deepcopy(scheduler.state['integration_candidates']['integrate_first'])
        self.assertEqual(git(self.repo,'show',candidate['commit']+':work/alpha/result.json'),'committed output')
        scheduler.state['nodes']['integrate_first']['state']='pending'
        scheduler.state['integration_candidates'].clear();scheduler.save()
        scheduler.integrate('integrate_first')
        self.assertEqual(scheduler.state['integration_candidates']['integrate_first'],candidate)
        self.assertEqual(self.snapshot(),self.before)


if __name__=='__main__':
    unittest.main()
