"""Durable, event-driven program execution, separate from the task supervisor.

POSIX / Python 3.11 standard library only. The caller thread owns all state;
process waiters only enqueue exits. Nothing is committed or landed by this module.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import queue
import re
import signal
import subprocess
import sys
import time

# Session uses script-local imports, including when this module is imported.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import program_graph as graph_api
from workstream_brief import lint_brief, render_brief
from artifact_store import ArtifactStore, ArtifactStoreError, collect_outputs, prepare_inputs
import program_integration as integration
from workstream_session import Session, SessionError, validate_profile
from swarm_events import append_event, read_events, ESCALATION_CLASSES
from swarm_claims import read_claims

SCHEMAS = Path(__file__).resolve().parents[1] / 'contracts/schemas'
ORDER = {'verification': 0, 'integration': 1, 'synthesis': 2, 'workstream': 3}
DEFAULT_LIMITS = dict(lease_ttl_seconds=60, stall_after_seconds=1800,
                      checkpoint_due_seconds=900, term_grace_seconds=5,
                      probe_refresh_seconds=30)
DEFAULT_WORKSPACE = dict(worktree='ws-{program_id}-{node_id}', branch='ws/{program_id}/{node_id}',
                         integration_worktree='int-{program_id}-{node_id}',
                         integration_branch='integration/{program_id}/{node_id}')


class SchedulerError(ValueError):
    def __init__(self, code, detail=None):
        self.code, self.detail = code, detail
        super().__init__(code if detail is None else f'{code}: {detail}')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def git(repo, *args, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    cp = subprocess.run(['git', '-C', str(repo), '-c', 'core.hooksPath=/dev/null', *args],
                        env=env, stdin=subprocess.DEVNULL, text=True, capture_output=True)
    if check and cp.returncode:
        raise SchedulerError('git_error', cp.stderr.strip())
    return cp.stdout.strip() if check else cp


def commit(repo, ref):
    return git(repo, 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}')


def inside_input_path(raw):
    p = PurePosixPath(raw)
    return (not p.is_absolute() and '..' not in p.parts and
            p.parts[:2] == ('.swarm', 'inputs') and len(p.parts) > 2)


def repository_file(repo, raw):
    path = (repo / raw).resolve()
    if not path.is_relative_to(repo) or path == repo:
        raise SchedulerError('invalid_repository_path', raw)
    return path


def names(config, program_id, node):
    integration_node = node['kind'] == 'integration'
    prefix = 'integration_' if integration_node else ''
    values = dict(program_id=program_id, node_id=node['node_id'])
    try:
        worktree = config['workspace'][prefix + 'worktree'].format_map(values)
        branch = config['workspace'][prefix + 'branch'].format_map(values)
    except (KeyError, ValueError) as exc:
        raise SchedulerError('invalid_workspace_template', str(exc)) from exc
    namespace = 'integration' if integration_node else 'ws'
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', worktree) or worktree in ('.', '..') or
            not branch.startswith(f'{namespace}/{program_id}/') or
            git(config['repo'], 'check-ref-format', '--branch', branch, check=False).returncode):
        raise SchedulerError('invalid_workspace_template', branch)
    return str(Path(config['worktree_parent']) / worktree), branch


def validate_run(config_path, *, allow_program_change=False):
    """Read-only validation. Brief lint failures are returned for node preflight.

    All other graph errors refuse the run. This preserves independent graph work
    when just one brief is invalid, as required by the scheduler contract.
    """
    if os.name != 'posix':
        raise SchedulerError('posix_required')
    config = load(config_path)
    errors = graph_api._schema_errors(config, load(SCHEMAS / 'scheduler_run_v1.json'))
    if errors:
        raise SchedulerError('invalid_config', errors)
    config = dict(config)
    config['repo'] = str(Path(config['repo']).resolve())
    repo = Path(config['repo'])
    if Path(git(repo, 'rev-parse', '--show-toplevel')).resolve() != repo:
        raise SchedulerError('invalid_repository', str(repo))
    checkouts = [Path(line[9:]).resolve() for line in git(repo, 'worktree', 'list', '--porcelain').splitlines()
                 if line.startswith('worktree ')]
    for key in ('state_dir', 'store', 'worktree_parent'):
        path = Path(config[key]).resolve()
        if any(path.is_relative_to(top) for top in checkouts):
            raise SchedulerError(key + '_inside_checkout', str(path))
        config[key] = str(path)
    # Keep the three stores disjoint, including their lock and temporary files.
    roots = [Path(config[k]) for k in ('state_dir', 'store', 'worktree_parent')]
    if any(a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[i + 1:]):
        raise SchedulerError('overlapping_roots')
    config['limits'] = {**DEFAULT_LIMITS, **config.get('limits', {})}
    config['workspace'] = {**DEFAULT_WORKSPACE, **config.get('workspace', {})}
    config.setdefault('session_protocol', 'contracts/execution/session/protocol.md')
    config.setdefault('lease_remote', None)
    config.setdefault('integration_ignore_paths', [])
    config.setdefault('confinement_evidence', {})
    config.setdefault('probes', {})
    config.setdefault('strict', True)
    # Check previously pinned bytes before validating a modified definition:
    # an invalid edit is still a program change, rather than a fresh run.
    prior_path = Path(config['state_dir']) / 'scheduler.json'
    if not allow_program_change and prior_path.exists():
        prior = load(prior_path)
        repo = Path(config['repo']).resolve()
        files = [(repo / config['program'], prior['pins']['program']),
                 (repo / graph_api.POLICY_PATH, prior['pins']['routing_policy']),
                 (graph_api.kernel_template_path(repo, prior['definition']), prior['pins']['template'])]
        files.extend((repo / n['brief'], prior['pins']['briefs'][n['node_id']])
                     for n in prior['definition']['nodes'] if 'brief' in n)
        try:
            changed = any(digest(path) != expected for path, expected in files)
        except OSError:
            changed = True
        if changed:
            raise SchedulerError('program_changed')
    program = repository_file(repo, config['program'])
    graph = load(program)
    for node in graph.get('nodes', []):
        for item in node.get('inputs', []):
            if 'materialize_as' in item and not inside_input_path(item['materialize_as']):
                raise SchedulerError('input_path_outside_inputs', item['materialize_as'])
    template = graph_api.kernel_template_path(repo, graph)
    failures = graph_api.validate_graph(graph, repo=repo, template_path=template, check_briefs=True)
    structural = [e for e in failures if 'section' not in e]
    if structural:
        raise SchedulerError('graph_invalid', structural)
    for node in graph['nodes']:
        if node['kind'] == 'integration' and node['outputs']:
            raise SchedulerError('integration_outputs_unsupported', node['node_id'])
    for envelope in [graph['envelope'], *(n['envelope'] for n in graph['nodes'])]:
        if any(value is not None and value < 0 for value in envelope.values()):
            raise SchedulerError('graph_invalid', 'negative envelope')
    policy = graph_api.load_policy(repo)
    profiles = {}
    for key, raw in config['launch_profiles'].items():
        path = Path(raw) if Path(raw).is_absolute() else repo / raw
        profile = load(path)
        errors = validate_profile(profile)
        if errors:
            raise SchedulerError('invalid_profile', {key: errors})
        profiles[key] = profile
    for raw in config['charters'].values():
        path = Path(raw) if Path(raw).is_absolute() else repo / raw
        if not path.is_file():
            raise SchedulerError('charter_missing', str(path))
        path.read_text(encoding='utf-8')
    protocol = repository_file(repo, config['session_protocol'])
    manifest = load(protocol.parent / 'manifest.json')
    if manifest.get('path') != protocol.name or manifest.get('sha256') != digest(protocol):
        raise SchedulerError('protocol_hash_mismatch')
    protocol.read_text(encoding='utf-8')
    for raw in config['confinement_evidence'].values():
        if not Path(raw).is_file():
            raise SchedulerError('confinement_evidence_missing', raw)
    # Fail early on unsafe or colliding custom templates, before creating state.
    destinations = [names(config, graph['program_id'], n) for n in graph['nodes']]
    if len({p for p, _ in destinations}) != len(destinations) or len({b for _, b in destinations}) != len(destinations):
        raise SchedulerError('invalid_workspace_template', 'duplicate workspace or branch')
    ArtifactStore(config['store'])
    return config, graph, policy, profiles, failures


def pins_for(config, graph):
    repo = Path(config['repo'])
    def external(raw):
        return Path(raw) if Path(raw).is_absolute() else repo / raw
    return dict(program=digest(repo / config['program']), routing_policy=digest(repo / graph_api.POLICY_PATH),
                template=digest(graph_api.kernel_template_path(repo, graph)),
                briefs={n['node_id']: digest(repo / n['brief']) for n in graph['nodes'] if 'brief' in n},
                protocol=digest(repo / config['session_protocol']),
                profiles={k: digest(external(p)) for k, p in config['launch_profiles'].items()},
                charters={k: digest(external(p)) for k, p in config['charters'].items()},
                confinement={k: digest(p) for k, p in config['confinement_evidence'].items()},
                run_config=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())


@contextlib.contextmanager
def owner_lock(state_dir):
    root = Path(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'scheduler.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SchedulerError('scheduler_held') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class Scheduler:
    def __init__(self, config_path, *, accept_change=False, session_class=Session):
        self.config, self.graph, self.policy, self.profiles, self.brief_failures = validate_run(config_path, allow_program_change=accept_change)
        self.root = Path(self.config['state_dir'])
        self.repo = Path(self.config['repo'])
        self.nodes = {n['node_id']: n for n in self.graph['nodes']}
        self.queue = queue.Queue()
        self.sessions = {}
        self.owned_sessions = set()
        self.waiting = {}
        self.stopping = False
        self.stop_pending = False
        self.session_class = session_class
        self.store = ArtifactStore(self.config['store'])
        self.probe_values = {}
        self.probe_errors = set()
        self.probe_due = None
        events, _ = read_events(self.root, journal_path=Path('events.jsonl'))
        self.closed_attempts = {(e['session_id'], e['attempt']) for e in events if e['event'] == 'session_ended'}
        self.current_pins = pins_for(self.config, self.graph)
        path = self.root / 'scheduler.json'
        if path.exists():
            self.state = load(path)
            if not accept_change and self.state['pins'] != self.current_pins:
                raise SchedulerError('program_changed')
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            self.state = dict(schema_version='research_swarm.scheduler_state.v1', program_id=self.graph['program_id'],
                              pins=self.current_pins, definition=self.graph,
                              base_commit=commit(self.repo, self.config['base_ref']), nodes={}, artifacts={},
                              integration_candidates={}, totals=dict(total_tokens=0, cost_usd=0),
                              escalation_keys=[], binding_conflicts={})
            for nid in self.nodes:
                self.state['nodes'][nid] = dict(state='pending', attempts=0, session_id=None,
                                                hold_reasons=[], refusal_codes=[], launch_errors=0)
            self.save()
            self.event('program_started', program_id=self.graph['program_id'])
            for nid, node in self.nodes.items():
                self.event('node_declared', node_id=nid, binding=graph_api.node_binding(self.graph, self.policy, nid))
        # Retain conflicts from snapshots written before distinct values were kept.
        for key, value in self.state['binding_conflicts'].items():
            if 'resolved_model' in value:
                self.state['binding_conflicts'][key] = dict(values=[value])
        self.observed = load(self.root / 'binding_observed.json') if (self.root / 'binding_observed.json').exists() else {}
        if not (self.root / 'binding_observed.json').exists():
            atomic(self.root / 'binding_observed.json', self.observed)
        for directory in ('sessions', 'integration'):
            (self.root / directory).mkdir(exist_ok=True)
        (self.root / 'escalations.jsonl').touch(exist_ok=True)
        if not accept_change:
            self._external_inputs()

    def save(self):
        atomic(self.root / 'scheduler.json', self.state)

    def event(self, event, **fields):
        return append_event(self.root, dict(event=event, time=time.time(), **fields),
                            actor_session='scheduler', journal_path=Path('events.jsonl'))

    def escalate(self, reason, *, node_id=None, escalation_class=None, once=None, **fields):
        key = once or f'{node_id}:{reason}'
        if key in self.state['escalation_keys']:
            return
        value = dict(escalation=True, reason=reason, node_id=node_id, **fields)
        if escalation_class is not None:
            if escalation_class not in ESCALATION_CLASSES:
                raise ValueError(escalation_class)
            value['escalation_class'] = escalation_class
        record = self.event('scheduler_escalated', **value)
        with (self.root / 'escalations.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.state['escalation_keys'].append(key)
        self.save()

    def transition(self, nid, state, *codes):
        node = self.state['nodes'][nid]
        node.update(state=state, hold_reasons=[], refusal_codes=list(codes))
        self.event('node_state', node_id=nid, state=state, codes=list(codes))
        self.save()

    def holds(self, nid, reasons):
        if self.state['nodes'][nid]['hold_reasons'] != reasons:
            self.state['nodes'][nid]['hold_reasons'] = reasons
            self.event('node_holds', node_id=nid, reasons=reasons)
            self.save()

    def _external_inputs(self):
        for item in self.graph['external_inputs']:
            aid = item['artifact_id']
            existing = self.state['artifacts'].get(aid, {}).get('ref')
            if existing is not None and existing['sha256'] == item['sha256']:
                continue
            records = self.store.resolve(self.graph['program_id'], aid) if self.store.objects.exists() else []
            record = next((r for r in reversed(records) if r['sha256'] == item['sha256']), None)
            ref = None if record is None else {k: record[k] for k in ('artifact_id', 'sha256', 'size_bytes')}
            if ref:
                ref['schema_version'] = 'research_swarm.artifact_ref.v1'
            # Missing external bytes must reach preflight for a named refusal.
            self.state['artifacts'][aid] = dict(ref=ref, producer=None, available=True,
                                                flagged=False, verified=None, external=True)
        self.save()

    def author(self, nid, session):
        binding = session.record['binding']
        return dict(node_id=nid, session_id=session.session_id, role=binding['role'],
                    family=binding['family_requested'], backend=binding['backend'],
                    resolved_model=binding['resolved_model'], resolved_effort=binding['resolved_effort'])

    def references(self, node):
        aids = list(dict.fromkeys([i['artifact_id'] for i in node['inputs']] + node.get('verifies', [])))
        refs = {}
        for aid in aids:
            artifact = self.state['artifacts'].get(aid, {})
            ref = artifact.get('ref')
            if ref is None:
                raise SchedulerError('external_input_missing' if artifact.get('external') else 'input_hash_mismatch', aid)
            try:
                self.store.verify(ref)
                if artifact.get('external') and not any(r['sha256'] == ref['sha256'] and r['size_bytes'] == ref['size_bytes']
                        for r in self.store.resolve(self.graph['program_id'], aid)):
                    raise SchedulerError('external_input_missing', aid)
            except ArtifactStoreError as exc:
                raise SchedulerError('external_input_missing' if artifact.get('external') else 'input_hash_mismatch', aid) from exc
            refs[aid] = ref
        return refs

    def preflight(self, nid):
        node = self.nodes[nid]
        if node['kind'] == 'integration':
            return {}, None
        brief = self.repo / node['brief']
        if digest(brief) != self.state['pins']['briefs'][nid]:
            raise SchedulerError('brief_hash_mismatch')
        if lint_brief(brief.read_text(), node, self.graph):
            raise SchedulerError('brief_lint_failed')
        binding = graph_api.node_binding(self.graph, self.policy, nid)
        key = binding['role'] + ':' + binding['family']
        profile = self.profiles.get(key)
        if profile is None:
            raise SchedulerError('principal_unavailable' if binding['role'] == 'principal' else 'no_launch_profile')
        if profile['backend'] != binding['backend']:
            raise SchedulerError('profile_backend_mismatch')
        if binding['role'] not in self.config['charters']:
            raise SchedulerError('no_charter')
        refs = self.references(node)
        if node['kind'] == 'verification':
            for aid in node['verifies']:
                records = [r for r in self.store.record_for(refs[aid])
                           if r['program_id'] == self.graph['program_id'] and
                           r['author']['node_id'] == self.state['artifacts'][aid]['producer']]
                if not records or any(r['author']['backend'] == binding['backend'] for r in records):
                    raise SchedulerError('verifier_not_independent', aid)
        if node['isolation'] == 'confined' and profile['name'] not in self.config['confinement_evidence']:
            raise SchedulerError('confinement_evidence_missing')
        return refs, profile

    def base(self, node):
        if isinstance(node['base'], dict):
            return self.state['integration_candidates'][node['base']['integration']]['commit']
        return self.state['base_commit']

    def workspace(self, nid):
        node, record = self.nodes[nid], self.state['nodes'][nid]
        workspace, branch = names(self.config, self.graph['program_id'], node)
        owned = record.get('workspace') == workspace and record.get('branch') == branch
        if not owned and (Path(workspace).exists() or
                          git(self.repo, 'show-ref', '--verify', 'refs/heads/' + branch, check=False).returncode == 0):
            raise SchedulerError('workspace_mismatch', 'workspace/branch belongs to another run')
        record.update(workspace=workspace, branch=branch)
        self.save()  # Persist allocation intent before git creates metadata.
        if Path(workspace).exists():
            if git(workspace, 'symbolic-ref', '--short', 'HEAD') != branch:
                raise SchedulerError('workspace_mismatch', workspace)
            if git(workspace, 'rev-parse', '--path-format=absolute', '--git-common-dir') != git(self.repo, 'rev-parse', '--path-format=absolute', '--git-common-dir'):
                raise SchedulerError('workspace_mismatch', workspace)
        else:
            Path(self.config['worktree_parent']).mkdir(parents=True, exist_ok=True)
            existing = git(self.repo, 'show-ref', '--verify', 'refs/heads/' + branch, check=False)
            args = [] if existing.returncode == 0 else ['-b', branch]
            git(self.repo, 'worktree', 'add', *args, workspace, *([] if not args else [self.base(node)]),
                *([branch] if not args else []))
        self.save()
        return workspace

    def sink(self, nid):
        def put(path, aid, sha):
            session = self.sessions[nid]
            return self.store.put(path, program_id=self.graph['program_id'], artifact_id=aid,
                                  author=self.author(nid, session), declared_sha256=sha,
                                  inputs=self.consumed(nid), source_path=Path(path).relative_to(session.workspace).as_posix())
        return put

    def consumed(self, nid):
        if nid in self.sessions:
            return [{**item['ref'], 'edge': item['edge']}
                    for item in self.sessions[nid].spec['inputs']]
        return [{**self.state['artifacts'][i['artifact_id']]['ref'], 'edge': i['edge']}
                for i in self.nodes[nid]['inputs']]

    def callback(self, session_id, returncode):
        self.queue.put(('exit', session_id, returncode))

    def launch(self, nid, refs, profile):
        node, record = self.nodes[nid], self.state['nodes'][nid]
        workspace = self.workspace(nid)
        # Explicit destinations never grant the store authority over attestations.
        inputs = []
        for aid, ref in refs.items():
            dest = f'.swarm/inputs/{aid}/artifact'
            target = (Path(workspace) / dest).resolve()
            input_root = (Path(workspace) / '.swarm/inputs').absolute()
            if not target.is_relative_to(input_root):
                raise SchedulerError('input_hash_mismatch', aid)
            inputs.append(dict(ref=ref, materialize_as=dest))
        try:
            prepared = prepare_inputs(self.store, workspace, inputs)
        except (ArtifactStoreError, OSError, ValueError) as exc:
            raise SchedulerError('input_hash_mismatch', str(exc)) from exc
        binding = graph_api.node_binding(self.graph, self.policy, nid)
        raw = self.config['charters'][binding['role']]
        charter = Path(raw) if Path(raw).is_absolute() else self.repo / raw
        rendered = render_brief((self.repo / node['brief']).read_text(), node, self.graph, policy=self.policy,
                                input_refs={p['artifact_id']: p for p in prepared}, charter_text=charter.read_text(),
                                extra_blocks=[(self.repo / self.config['session_protocol']).read_text()])
        limits = {**self.config['limits'], **self.graph['limits']}
        spec = dict(program_id=self.graph['program_id'], node_id=nid, supervisor_id='scheduler',
                    binding=binding, workspace=workspace, brief_text=rendered['text'],
                    brief_sha256=rendered['rendered_sha256'],
                    inputs=[{**p, 'ref': refs[p['artifact_id']],
                             'edge': next((i['edge'] for i in node['inputs'] if i['artifact_id'] == p['artifact_id']), 'evidentiary')}
                            for p in prepared], obligations=node['outputs'], envelope=node['envelope'], limits=limits,
                    lease=dict(repo=str(self.repo), remote=self.config['lease_remote'],
                               ttl_seconds=limits['lease_ttl_seconds']), strict=self.config['strict'],
                    isolation=node['isolation'], profile=profile,
                    confinement_evidence=self.config['confinement_evidence'].get(profile['name']))
        if self.stop_pending:
            return
        session = self.session_class.create(spec, self.root, checkpoint_sink=self.sink(nid), on_exit=self.callback)
        self.sessions[nid] = session
        record['session_id'] = session.session_id
        self.transition(nid, 'running')  # Durable link before start can create a process.
        self.start_session(nid, resume=False)

    def start_session(self, nid, *, resume):
        session = self.sessions[nid]
        record = self.state['nodes'][nid]
        if self.stop_pending:
            return
        before_attempts = len(session.record['attempts'])
        for retry in range(2):
            if resume:
                budget = self.budget_holds()
                if budget:
                    state = 'failed' if self.probe_can_clear(budget) else 'blocked'
                    codes = [h['reason'] for h in budget]
                    if record['state'] != state or record['refusal_codes'] != codes:
                        self.transition(nid, state, *codes)
                    self.holds(nid, budget)
                    return
            try:
                session.resume() if resume else session.start()
                break
            except SessionError as exc:
                record['launch_errors'] += 1
                self.event('dispatch_error', node_id=nid, session_id=session.session_id, code=exc.code, retry=retry)
                self.save()
                # Cleanup uncertainty retains exclusion; never launch around it.
                # A rejected ungrouped launcher is killed and waited by Session,
                # which clears pgid. Its audit PID is not an uncertain group.
                uncertain_group = any(a.get('pgid', a.get('pid')) and not a.get('group_gone')
                                      for a in session.record['attempts'])
                unsafe = exc.code in ('process_group_not_gone', 'lease_lost', 'lease_held') or uncertain_group
                if retry or unsafe:
                    if not unsafe:
                        session.release()
                    self.transition(nid, 'blocked' if unsafe else 'failed', exc.code)
                    self.escalate(exc.code, node_id=nid)
                    return
                resume = session.record['state'] in ('failed', 'interrupted', 'incomplete')
            except OSError:
                if len(session.record['attempts']) > before_attempts:
                    self.ended(nid)
                else:
                    self.transition(nid, 'failed', 'dispatch_failed')
                    self.escalate('dispatch_failed', node_id=nid)
                return
        record['attempts'] = len(session.record['attempts'])
        if session.record['state'] == 'running':
            self.owned_sessions.add(nid)
            self.event('session_started', node_id=nid, session_id=session.session_id,
                       attempt=record['attempts'], binding=session.record['binding'],
                       started_at=session.record['attempts'][-1]['started_at'])
            self.transition(nid, 'running')
        elif record['attempts'] == before_attempts:
            # Compatibility with an unhardened session returning failed rather
            # than raising: never recurse indefinitely without an attempt.
            self.transition(nid, 'failed', 'dispatch_failed')
            self.escalate('dispatch_failed', node_id=nid)
        else:
            self.ended(nid)

    def observe_binding(self, nid):
        session = self.sessions[nid]
        bound = session.record['binding']
        if bound['resolved_source'] == 'unavailable':
            return False
        key = bound['role'] + ':' + bound['family_requested']
        value = {k: bound[k] for k in ('resolved_model', 'resolved_effort')}
        if key not in self.observed:
            self.observed[key] = value
            atomic(self.root / 'binding_observed.json', self.observed)
        elif self.observed[key] != value:
            values = self.state['binding_conflicts'].setdefault(key, dict(values=[]))['values']
            if value in values:
                values.remove(value)
            values.append(value)
            self.escalate('binding_drift', node_id=nid, escalation_class='binding_change',
                          once='binding_drift:' + session.session_id, observed=value, expected=self.observed[key])
            return True
        return False

    def totals(self):
        tokens, spend, missing = 0, 0, []
        for nid, record in self.state['nodes'].items():
            sid = record.get('session_id')
            if not sid:
                continue
            session_record = self.sessions[nid].record if nid in self.sessions else load(self.root / 'sessions' / sid / 'session.json')
            usage = session_record['usage']
            tokens += usage.get('total_tokens') or 0
            spend += usage.get('cost_usd') or 0
            finished = session_record['state'] not in ('created', 'running') and bool(session_record['attempts'])
            if finished:
                for limit, metric in (('max_tokens', 'total_tokens'), ('max_spend_usd', 'cost_usd')):
                    if self.graph['envelope'][limit] is not None and any(metric not in a['usage'] for a in session_record['attempts']):
                        missing.append(nid + ':' + metric)
        spend += self.probe_values.get('external_spend', 0)
        self.state['totals'] = dict(total_tokens=tokens, cost_usd=spend, unavailable=missing)
        return missing

    def budget_holds(self):
        missing = self.totals()
        reasons = []
        envelope = self.graph['envelope']
        if any(envelope[limit] is not None and self.state['totals'][metric] >= envelope[limit]
               for limit, metric in (('max_tokens', 'total_tokens'), ('max_spend_usd', 'cost_usd'))):
            reasons.append(dict(reason='spend_ceiling'))
            self.escalate('spend_ceiling', escalation_class='budget_breach', once='program_budget_breach')
        if missing:
            if self.config['strict']:
                reasons.append(dict(reason='spend_unverifiable'))
                self.escalate('spend_unverifiable', once='spend_unverifiable')
            self.event_once_usage(missing)
        if 'external_spend' in self.probe_errors and self.config['strict']:
            reasons.append(dict(reason='probe_failed', probe='external_spend'))
        return reasons

    def event_once_usage(self, missing):
        if self.state.get('usage_unavailable') != missing:
            self.state['usage_unavailable'] = missing
            self.event('spend_unverifiable', sessions=missing)
            self.save()

    def run_probes(self):
        for name, probe in self.config['probes'].items():
            try:
                with subprocess.Popen(probe['argv'], cwd=self.root, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True) as proc:
                    try:
                        stdout, _ = proc.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.communicate()
                        raise ValueError('timeout')
                if proc.returncode:
                    raise ValueError('nonzero exit')
                value = json.loads(stdout)
                pointer = probe['pointer']
                for part in pointer.split('/')[1:] if pointer else []:
                    key = part.replace('~1', '/').replace('~0', '~')
                    value = value[int(key)] if isinstance(value, list) else value[key]
                if probe['measure'] == 'length':
                    if not isinstance(value, (dict, list, str)):
                        raise ValueError('length requires a collection')
                    value = len(value)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError('invalid number')
                self.probe_values[name] = value
                self.probe_errors.discard(name)
                self.event('probe_value', probe=name, value=value)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                self.probe_errors.add(name)
                self.event('probe_failed', probe=name, detail=str(exc))
        self.probe_due = time.time() + self.config['limits']['probe_refresh_seconds']

    def review_queue_size(self):
        attached = {aid for n in self.graph['nodes'] for aid in n.get('verifies', [])}
        return sum(aid in attached and r['available'] and r['verified'] is None
                   for aid, r in self.state['artifacts'].items())

    def probe_can_clear(self, holds):
        """Only wait when configured probes can clear every hold on a node."""
        if not holds:
            return False
        envelope = self.graph['envelope']
        internal_spend = self.state['totals']['cost_usd'] - self.probe_values.get('external_spend', 0)
        internal_budget_ok = (
            (envelope['max_tokens'] is None or self.state['totals']['total_tokens'] < envelope['max_tokens']) and
            (envelope['max_spend_usd'] is None or internal_spend < envelope['max_spend_usd']))
        for hold in holds:
            reason = hold['reason']
            if reason == 'spend_ceiling':
                if not ('external_spend' in self.config['probes'] and
                        envelope['max_spend_usd'] is not None and internal_budget_ok):
                    return False
            elif reason == 'review_backpressure':
                if not ('review_queue' in self.config['probes'] and
                        self.review_queue_size() < self.graph['limits']['max_awaiting_review']):
                    return False
            elif reason == 'probe_failed':
                probe = hold['probe']
                if probe not in self.config['probes']:
                    return False
                if probe == 'external_spend' and not internal_budget_ok:
                    return False
                if probe == 'review_queue' and self.review_queue_size() >= self.graph['limits']['max_awaiting_review']:
                    return False
            else:
                return False
        return True

    def integrate(self, nid):
        node = self.nodes[nid]
        targets = set(node['integrates'])
        consumed = {i['artifact_id'] for n in self.graph['nodes'] for i in n['inputs']}
        consumed.update(aid for n in self.graph['nodes'] for aid in n.get('verifies', []))
        deps = graph_api.dependencies(self.graph)
        request = dict(schema_version=integration.REQUEST_VERSION, program_id=self.graph['program_id'], node_id=nid,
                       base_ref=self.base(node), shared_surfaces=self.graph['shared_surfaces'],
                       ignore_paths=self.config['integration_ignore_paths'], acceptance=node['acceptance'], branches=[])
        for target in node['integrates']:
            source = self.nodes[target]
            outputs = [{**o, 'sha256': self.state['artifacts'][o['artifact_id']]['ref']['sha256']}
                       for o in source['outputs'] if o['artifact_id'] in consumed]
            outputs = [{k: o[k] for k in ('artifact_id', 'path', 'sha256')} for o in outputs]
            request['branches'].append(dict(node_id=target, branch='refs/heads/' + self.state['nodes'][target]['branch'],
                                           allowed_paths=source.get('allowed_paths', []),
                                           depends_on=sorted(deps[target] & targets), interface_outputs=outputs))
        workspace, branch = names(self.config, self.graph['program_id'], node)
        directory = self.root / 'integration'
        directory.mkdir(exist_ok=True)
        atomic(directory / (nid + '-request.json'), request)
        try:
            admission = integration.admit(self.repo, request, store=self.store)
            for admitted in admission['branches']:
                if admitted['tip'] != self.state['nodes'][admitted['node_id']].get('commit'):
                    admission['failures'].append(dict(code='tip_moved_after_collection', node_id=admitted['node_id']))
                    admission['ok'] = False
            atomic(directory / (nid + '-admission.json'), admission)
            if not admission['ok']:
                result = admission
            elif Path(workspace).exists():
                # assemble has no partial-run resume API. An atomically completed
                # record is reusable; an interrupted assembly is held for its owner.
                # Agent-writable workspace records are never admission evidence.
                out = directory / (nid + '.json')
                result = load(out) if out.exists() else dict(ok=False, failures=[dict(code='integration_interrupted')])
                admitted_tips = {b['node_id']: b['tip'] for b in admission['branches']}
                recorded_tips = {b['node_id']: b['tip'] for b in result.get('merged', [])}
                if result.get('ok') and (recorded_tips != admitted_tips or
                                        result.get('candidate_branch') != branch or
                                        result.get('base_commit') != self.base(node) or
                                        result.get('candidate_tip') != commit(workspace, 'HEAD') or
                                        git(workspace, 'status', '--porcelain')):
                    result = dict(ok=False, failures=[dict(code='integration_interrupted')])
            else:
                Path(self.config['worktree_parent']).mkdir(parents=True, exist_ok=True)
                result = integration.assemble(self.repo, request, admission, worktree_dir=workspace, branch_name=branch)
            atomic(directory / (nid + '.json'), result)
            if result['ok']:
                self.state['integration_candidates'][nid] = dict(branch=branch, commit=result['candidate_tip'])
                self.state['nodes'][nid].update(branch=branch, workspace=workspace)
                self.transition(nid, 'complete')
            else:
                codes = [f['code'] for f in result['failures']]
                self.transition(nid, 'blocked', *codes)
                self.escalate('integration_failed', node_id=nid, codes=codes)
        except (integration.IntegrationError, OSError, ValueError) as exc:
            code = getattr(exc, 'code', 'integration_failed')
            self.transition(nid, 'blocked', code)
            self.escalate(code, node_id=nid)

    def active_nodes(self):
        active = []
        for nid, record in self.state['nodes'].items():
            session = self.sessions.get(nid)
            uncertain = session is not None and session.record['lease']['held'] and (
                not session.record['attempts'] or not session.record['attempts'][-1].get('group_gone'))
            if record['state'] in ('running', 'collecting') or uncertain:
                active.append(nid)
        return active

    def dispatch(self):
        # Probe-held resumptions keep their original session and checkpoints.
        for nid, record in self.state['nodes'].items():
            if record['state'] == 'failed' and record['hold_reasons'] and nid in self.sessions:
                self.start_session(nid, resume=True)
        progressed = True
        while progressed and not (self.stopping or self.stop_pending):
            progressed = False
            budget = self.budget_holds()
            states = {nid: r['state'] for nid, r in self.state['nodes'].items()}
            ready = graph_api.ready_nodes(self.graph, states, self.state['artifacts'])
            ready = [nid for nid in ready if not any(
                self.state['artifacts'].get(aid, {}).get('flagged', False)
                for aid in self.nodes[nid].get('verifies', []))]
            ready.sort(key=lambda nid: ORDER[self.nodes[nid]['kind']])  # Stable: graph order within kind.
            for nid in ready:
                if self.stop_pending:
                    return
                node = self.nodes[nid]
                holds = list(budget)
                active = self.active_nodes()
                if node['kind'] != 'integration' and len(active) >= self.graph['limits']['max_parallel']:
                    holds.append(dict(reason='capacity'))
                for other in active:
                    if graph_api.scopes_overlap(node.get('allowed_paths', []), self.nodes[other].get('allowed_paths', [])):
                        holds.append(dict(reason='scope_conflict', node_id=other))
                if node['kind'] == 'workstream':
                    queue_size = self.review_queue_size()
                    if queue_size + self.probe_values.get('review_queue', 0) >= self.graph['limits']['max_awaiting_review']:
                        holds.append(dict(reason='review_backpressure'))
                    if 'review_queue' in self.probe_errors and self.config['strict']:
                        holds.append(dict(reason='probe_failed', probe='review_queue'))
                self.holds(nid, holds)
                if holds:
                    continue
                try:
                    refs, profile = self.preflight(nid)
                    if node['kind'] == 'integration':
                        self.integrate(nid)
                    else:
                        self.launch(nid, refs, profile)
                except (SchedulerError, SessionError, ArtifactStoreError, OSError, ValueError) as exc:
                    code = getattr(exc, 'code', 'dispatch_failed')
                    self.transition(nid, 'blocked' if code == 'principal_unavailable' else 'refused', code)
                    self.escalate(code, node_id=nid)
                progressed = True
            # Readiness barriers are visible without inventing a new dispatch hold.
            for nid, record in self.state['nodes'].items():
                if record['state'] == 'pending' and nid not in ready:
                    barriers = []
                    for item in self.nodes[nid]['inputs']:
                        artifact = self.state['artifacts'].get(item['artifact_id'], {})
                        if artifact.get('flagged'):
                            barriers.append(dict(reason='binding_drift', artifact_id=item['artifact_id']))
                        elif artifact.get('verified') in ('disagree', 'cannot_verify'):
                            barriers.append(dict(reason='verification_required', artifact_id=item['artifact_id']))
                    self.holds(nid, barriers)
            self.save()

    def verdict(self, nid, refs):
        node = self.nodes[nid]
        output = next(o for o in node['outputs'] if o.get('verdict'))
        path = self.store.verify(next(r for r in refs if r['artifact_id'] == output['artifact_id']))
        value = load(path)
        errors = graph_api._schema_errors(value, load(SCHEMAS / 'verification_verdict_v1.json'))
        if errors:
            raise SchedulerError('verdict_invalid', errors)
        rows = value['verdicts']
        if (len(rows) != len(node['verifies']) or {r['artifact_id'] for r in rows} != set(node['verifies']) or
                any(r['sha256'] != self.state['artifacts'][r['artifact_id']]['ref']['sha256'] for r in rows)):
            raise SchedulerError('verdict_invalid')
        return rows

    def collect(self, nid):
        node, session = self.nodes[nid], self.sessions[nid]
        if session.record['lease']['held']:
            self.transition(nid, 'blocked', 'process_group_not_gone')
            self.escalate('process_group_not_gone', node_id=nid)
            return
        try:
            workspace = session.workspace
            if (git(workspace, 'status', '--porcelain', '--untracked-files=all') or
                    git(workspace, 'symbolic-ref', '--short', 'HEAD') != self.state['nodes'][nid]['branch']):
                raise SchedulerError('uncommitted_changes')
            refs = collect_outputs(self.store, workspace, node['outputs'], program_id=self.graph['program_id'],
                                   author=self.author(nid, session), inputs=self.consumed(nid))
            rows = self.verdict(nid, refs) if node['kind'] == 'verification' else []
            flagged = self.state['nodes'][nid].get('binding_drift', False)
            for ref in refs:
                self.state['artifacts'][ref['artifact_id']] = dict(ref=ref, producer=nid, available=True,
                                                                 flagged=flagged, verified=None)
            # A drifted verifier cannot approve anyone else's evidence.
            if not flagged:
                for row in rows:
                    self.state['artifacts'][row['artifact_id']]['verified'] = row['verdict']
                    if row['verdict'] != 'agree':
                        self.escalate('verification_' + row['verdict'], node_id=nid, artifact_id=row['artifact_id'])
            self.state['nodes'][nid]['commit'] = commit(workspace, 'HEAD')
            self.transition(nid, 'complete')
        except (SchedulerError, ArtifactStoreError, OSError, ValueError) as exc:
            code = getattr(exc, 'code', 'collection_failed')
            if node['kind'] == 'verification' and code not in ('uncommitted_changes',):
                code = 'verdict_invalid'
            self.transition(nid, 'failed', code)
            self.escalate(code, node_id=nid)

    def ended(self, nid):
        session, record = self.sessions[nid], self.state['nodes'][nid]
        record['attempts'] = len(session.record['attempts'])
        state = session.record['state']
        if state == 'running':
            return
        key = (session.session_id, record['attempts'])
        if key not in self.closed_attempts:
            self.event('session_ended', node_id=nid, session_id=session.session_id, attempt=record['attempts'],
                       started_at=session.record['attempts'][-1]['started_at'] if record['attempts'] else None,
                       ended_at=session.record.get('ended_at_utc'), state=state, binding=session.record['binding'], usage=session.record['usage'])
            self.closed_attempts.add(key)
        record['binding_drift'] = self.observe_binding(nid) or record.get('binding_drift', False)
        self.totals()
        if state == 'complete':
            self.transition(nid, 'collecting')
            self.collect(nid)
        elif state in ('failed', 'interrupted', 'incomplete') and session.record['lease']['held']:
            self.transition(nid, 'blocked', 'process_group_not_gone')
            self.escalate('process_group_not_gone', node_id=nid)
        elif state in ('failed', 'interrupted', 'incomplete') and record['attempts'] < self.graph['limits']['max_attempts'] and not self.stopping:
            self.start_session(nid, resume=True)
        else:
            mapped = {'stalled': 'stalled', 'blocked': 'blocked', 'lease_lost': 'blocked'}
            self.transition(nid, mapped.get(state, 'failed'), state)
            if not self.stopping:
                self.escalate(state, node_id=nid, escalation_class='budget_breach' if state == 'envelope_breached' else None)

    def lease_deadline(self, nid):
        session = self.sessions[nid]
        remote = self.config['lease_remote'] or 'swarm-local-' + session.session_id
        claim = read_claims(self.repo, remote).get(self.graph['program_id'] + '/' + nid)
        if claim is None:
            # No lease expiry exists to wait on: recovery must make a decision now.
            raise SchedulerError('lease_held', 'no authoritative lease expiry')
        heartbeat = dt.datetime.fromisoformat(claim.payload['heartbeat_at_utc'].replace('Z', '+00:00')).timestamp()
        return heartbeat + claim.payload['lease_ttl_seconds'] + 0.05

    def recover_node(self, nid):
        session = self.sessions[nid]
        try:
            if session.record['state'] == 'running':
                session.recover()
                self.owned_sessions.add(nid)
            self.waiting.pop(nid, None)
            if session.record['state'] == 'created':
                holds = self.budget_holds()
                active = [other for other in self.active_nodes() if other != nid]
                if len(active) >= self.graph['limits']['max_parallel']:
                    holds.append(dict(reason='capacity'))
                for other in active:
                    if graph_api.scopes_overlap(self.nodes[nid]['allowed_paths'], self.nodes[other].get('allowed_paths', [])):
                        holds.append(dict(reason='scope_conflict', node_id=other))
                if holds:
                    session.release()
                    self.transition(nid, 'pending')
                    self.holds(nid, holds)
                else:
                    self.start_session(nid, resume=False)
            else:
                self.ended(nid)
        except SessionError as exc:
            self.event('dispatch_error', node_id=nid, session_id=session.session_id, code=exc.code)
            if exc.code == 'lease_held':
                try:
                    deadline = self.lease_deadline(nid)
                except (SchedulerError, KeyError, ValueError):
                    deadline = None
                if deadline is not None and deadline > time.time():
                    self.waiting[nid] = deadline
                    self.holds(nid, [dict(reason='lease_held', until=deadline)])
                    return
            self.waiting.pop(nid, None)
            self.session_error(nid, exc)

    def session_error(self, nid, exc):
        session = self.sessions[nid]
        if session.record['state'] not in ('created', 'running') and not session.record['lease']['held']:
            self.ended(nid)
        else:
            self.transition(nid, 'blocked', exc.code)
            self.escalate(exc.code, node_id=nid, session_id=session.session_id)

    def call_session(self, nid, operation, *args):
        session = self.sessions[nid]
        try:
            getattr(session, operation)(*args)
        except SessionError as exc:
            self.event('dispatch_error', node_id=nid, session_id=session.session_id, code=exc.code)
            self.session_error(nid, exc)
            return dict(node_id=nid, session_id=session.session_id, code=exc.code)
        if session.record['state'] != 'running':
            self.ended(nid)
        return None

    def recover(self):
        # Link an allocated session if a kill fell between Session.create and save.
        for path in (self.root / 'sessions').glob('*/session.json'):
            value = load(path)
            nid = value['node_id']
            if nid in self.state['nodes'] and not self.state['nodes'][nid]['session_id'] and value['state'] in ('created', 'running'):
                self.state['nodes'][nid]['session_id'] = value['session_id']
                self.transition(nid, 'running')
        for nid, record in self.state['nodes'].items():
            if not record['session_id']:
                continue
            session = self.session_class.load(self.root, record['session_id'], checkpoint_sink=self.sink(nid), on_exit=self.callback)
            self.sessions[nid] = session
        # Load all reservations before deciding whether a created session can start.
        for nid, record in self.state['nodes'].items():
            if nid not in self.sessions:
                continue
            session = self.sessions[nid]
            if record['state'] == 'collecting':
                self.collect(nid)
            elif record['state'] == 'running' or (record['state'] in ('failed', 'blocked') and
                    session.record['state'] in ('failed', 'interrupted', 'incomplete') and
                    (record['refusal_codes'] == ['interrupted'] or record['hold_reasons'] and
                     len(session.record['attempts']) < self.graph['limits']['max_attempts'])):
                self.recover_node(nid)

    def stop(self):
        self.stopping = True
        self.event('scheduler_stopping')
        errors = []
        for nid, session in self.sessions.items():
            if self.state['nodes'][nid]['state'] == 'running' and nid not in self.waiting:
                if session.record['state'] == 'created':
                    session.release()
                    self.transition(nid, 'pending')
                    continue
                if session.record['state'] == 'running' and nid in self.owned_sessions:
                    error = self.call_session(nid, 'terminate', 'interrupted')
                    if error:
                        errors.append(error)
        self.save()
        return errors

    def run(self):
        handlers = {}
        def signal_stop(signum, frame):
            self.stop_pending = True
            self.queue.put(('stop', signum))
        for signum in (signal.SIGTERM, signal.SIGINT):
            handlers[signum] = signal.signal(signum, signal_stop)
        try:
            if self.config['probes']:
                self.run_probes()
            self.recover()
            while True:
                if self.stop_pending:
                    self.stop()
                    return 3
                self.dispatch()
                if self.stop_pending:
                    self.stop()
                    return 3
                if all(r['state'] == 'complete' for r in self.state['nodes'].values()):
                    self.event('program_complete')
                    return 0
                deadlines = [s.next_deadline() for nid, s in self.sessions.items()
                             if self.state['nodes'][nid]['state'] == 'running' and nid not in self.waiting]
                deadlines = [d for d in deadlines if d is not None] + list(self.waiting.values())
                probe_hold = any(self.probe_can_clear(r['hold_reasons']) for r in self.state['nodes'].values())
                if probe_hold and self.config['probes']:
                    deadlines.append(self.probe_due)
                if not deadlines:
                    self.event('program_quiescent')
                    return 3
                try:
                    event = self.queue.get(timeout=max(0, min(deadlines) - time.time()))
                except queue.Empty:
                    event = ('deadline',)
                if event[0] == 'stop':
                    self.stop()
                    return 3
                if event[0] == 'exit':
                    for nid, session in self.sessions.items():
                        if session.session_id == event[1] and self.state['nodes'][nid]['state'] == 'running' and nid not in self.waiting:
                            # Stale callbacks from an earlier attempt are harmless:
                            # poll consumes the session's own current exit channel.
                            self.call_session(nid, 'poll')
                            break
                now = time.time()
                for nid, deadline in list(self.waiting.items()):
                    if now >= deadline:
                        self.recover_node(nid)
                for nid, session in list(self.sessions.items()):
                    deadline = session.next_deadline()
                    if self.state['nodes'][nid]['state'] == 'running' and nid not in self.waiting and deadline is not None and deadline <= now:
                        self.call_session(nid, 'poll')
                if probe_hold and self.probe_due is not None and now >= self.probe_due:
                    self.run_probes()
        except BaseException:
            self.stop()
            raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)

    def accept_program_change(self, approved_by, reason):
        old = self.state['definition']
        before = {n['node_id']: n for n in old['nodes']}
        old_external = {i['artifact_id']: i['sha256'] for i in old['external_inputs']}
        new_external = {i['artifact_id']: i['sha256'] for i in self.graph['external_inputs']}
        for nid, record in self.state['nodes'].items():
            session_record = (load(self.root / 'sessions' / record['session_id'] / 'session.json')
                              if record['session_id'] else None)
            active_session = session_record is not None and (
                session_record['lease']['held'] or session_record['state'] in ('created', 'running') or
                session_record['state'] in ('failed', 'interrupted', 'incomplete') and
                len(session_record['attempts']) < session_record['spec']['limits']['max_attempts'])
            if active_session or record['state'] in ('running', 'collecting', 'complete'):
                if (nid not in self.nodes or before[nid] != self.nodes[nid] or
                        self.state['pins']['briefs'].get(nid) != self.current_pins['briefs'].get(nid) or
                        old['binding'] != self.graph['binding'] or self.state['pins']['routing_policy'] != self.current_pins['routing_policy'] or
                        active_session and (old['limits'] != self.graph['limits'] or
                            any(self.state['pins'][key] != self.current_pins[key]
                                for key in ('template', 'protocol', 'profiles', 'charters', 'confinement', 'run_config'))) or
                        any(old_external.get(i['artifact_id']) != new_external.get(i['artifact_id'])
                            for i in before[nid]['inputs'] if i['artifact_id'] in old_external)):
                    raise SchedulerError('node_session_active' if active_session else 'completed_node_changed', nid)
        if old['program_id'] != self.graph['program_id']:
            raise SchedulerError('completed_node_changed', 'program_id')
        self.event('program_change_accepted', approved_by=approved_by, reason=reason,
                   previous_pins=self.state['pins'], pins=self.current_pins)
        self.state.update(pins=self.current_pins, definition=self.graph)
        for nid in list(self.state['nodes']):
            if nid not in self.nodes:
                del self.state['nodes'][nid]
        for nid in self.nodes:
            if nid not in self.state['nodes']:
                self.state['nodes'][nid] = dict(state='pending', attempts=0, session_id=None, hold_reasons=[], refusal_codes=[], launch_errors=0)
            elif self.state['nodes'][nid]['state'] == 'refused' and not self.state['nodes'][nid]['session_id']:
                self.transition(nid, 'pending')
        self._external_inputs()
        self.save()

    def accept_binding(self, role, family, accepted_by, reason):
        key = role + ':' + family
        conflicts = self.state['binding_conflicts'].get(key)
        if not conflicts:
            raise SchedulerError('binding_conflict_missing', key)
        value = conflicts['values'][-1]
        releases = []
        for nid, record in self.state['nodes'].items():
            if not record.get('binding_drift') or not record['session_id']:
                continue
            binding = load(self.root / 'sessions' / record['session_id'] / 'session.json')['binding']
            if (binding['role'] + ':' + binding['family_requested'] != key or
                    {k: binding[k] for k in ('resolved_model', 'resolved_effort')} != value):
                continue
            rows = []
            # Only completed verifiers have a validated verdict to reapply.
            if self.nodes[nid]['kind'] == 'verification' and record['state'] == 'complete':
                refs = [a['ref'] for a in self.state['artifacts'].values() if a['producer'] == nid and a['ref'] is not None]
                output = next(o for o in self.nodes[nid]['outputs'] if o.get('verdict'))
                if any(ref['artifact_id'] == output['artifact_id'] for ref in refs):
                    rows = self.verdict(nid, refs)
            releases.append((nid, rows))
        # Validate every affected session and stored verdict before any write.
        self.event('binding_accepted', key=key, accepted_by=accepted_by, reason=reason,
                   previous=self.observed.get(key), accepted=value)
        self.observed[key] = value
        atomic(self.root / 'binding_observed.json', self.observed)
        conflicts['values'].pop()
        if not conflicts['values']:
            del self.state['binding_conflicts'][key]
        for nid, rows in releases:
            self.state['nodes'][nid]['binding_drift'] = False
            for artifact in self.state['artifacts'].values():
                if artifact['producer'] == nid:
                    artifact['flagged'] = False
            for row in rows:
                self.state['artifacts'][row['artifact_id']]['verified'] = row['verdict']
                if row['verdict'] != 'agree':
                    self.escalate('verification_' + row['verdict'], node_id=nid, artifact_id=row['artifact_id'])
        self.save()


def report(state_dir):
    """Derive every field exclusively from scheduler events, never snapshots."""
    events, malformed = read_events(Path(state_dir), journal_path=Path('events.jsonl'))
    nodes, holds, escalations, intervals = {}, {}, [], []
    active = {}
    closed = set()
    for event in events:
        nid, stamp = event.get('node_id'), event.get('time')
        if nid:
            node = nodes.setdefault(nid, dict(times=[], attempts=0, family=None, resolved_model=None, resolved_effort=None))
            if event['event'] == 'node_declared':
                node['family'] = event['binding']['family']
                node['times'].append(dict(time=stamp, state='pending'))
            if event['event'] == 'node_state':
                node['times'].append(dict(time=stamp, state=event['state']))
            if event['event'] in ('session_started', 'session_ended'):
                key = (event['session_id'], event['attempt'])
                if key in closed:
                    continue
                binding = event['binding']
                node.update(family=binding['family_requested'], resolved_model=binding['resolved_model'], resolved_effort=binding['resolved_effort'])
                node['attempts'] = max(node['attempts'], event['attempt'])
                if event['event'] == 'session_started':
                    active[key] = event['started_at']
                else:
                    closed.add(key)
                    start = active.pop(key, event.get('started_at'))
                    if start is not None:
                        ended = event.get('ended_at')
                        stop = dt.datetime.fromisoformat(ended).timestamp() if ended else stamp
                        intervals.append((start, stop))
            if event['event'] == 'node_holds':
                for reason in event['reasons']:
                    holds[reason['reason']] = holds.get(reason['reason'], 0) + 1
        if event.get('escalation'):
            escalations.append(event)
    end = events[-1]['time'] if events else 0
    intervals.extend((start, end) for start in active.values())
    points = sorted([(start, 1) for start, stop in intervals] + [(stop, -1) for start, stop in intervals])
    count = maximum = 0
    busy = parallel = 0.0
    previous = points[0][0] if points else 0
    for moment, delta in points:
        elapsed = max(0, moment - previous)
        busy += elapsed if count else 0
        parallel += elapsed if count >= 2 else 0
        count += delta
        maximum = max(maximum, count)
        previous = moment
    return dict(nodes=nodes, largest_concurrency=maximum, parallel_share=parallel / busy if busy else 0,
                holds=holds, escalations=escalations, malformed_events=malformed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('validate-run', 'run', 'accept-program-change', 'accept-binding'):
        p = commands.add_parser(name)
        p.add_argument('--config', required=True)
        if name == 'accept-program-change':
            p.add_argument('--approved-by', required=True)
            p.add_argument('--reason', required=True)
        if name == 'accept-binding':
            p.add_argument('--role', required=True)
            p.add_argument('--family', required=True)
            p.add_argument('--accepted-by', required=True)
            p.add_argument('--reason', required=True)
    for name in ('status', 'report'):
        p = commands.add_parser(name)
        p.add_argument('--state-dir', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in ('status', 'report'):
            result = report(args.state_dir) if args.command == 'report' else load(Path(args.state_dir) / 'scheduler.json')
        elif args.command == 'validate-run':
            *_, failures = validate_run(args.config)
            result = dict(ok=not failures, failures=failures)
            print(json.dumps(result, indent=2))
            return 2 if failures else 0
        else:
            config, *_ = validate_run(args.config, allow_program_change=args.command == 'accept-program-change')
            with owner_lock(config['state_dir']):
                scheduler = Scheduler(args.config, accept_change=args.command == 'accept-program-change')
                if args.command == 'run':
                    return scheduler.run()
                if args.command == 'accept-program-change':
                    scheduler.accept_program_change(args.approved_by, args.reason)
                else:
                    scheduler.accept_binding(args.role, args.family, args.accepted_by, args.reason)
                result = dict(ok=True)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (SchedulerError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps(dict(ok=False, code=getattr(exc, 'code', 'scheduler_error'), detail=str(exc))))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
