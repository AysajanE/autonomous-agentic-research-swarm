#!/usr/bin/env python3
"""Read-only project observations and kernel comparisons; private append-only store."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import difflib
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

CONTRACTS = Path(__file__).resolve().parents[1] / 'contracts' / 'portfolio'
VERSION = 'research_swarm.portfolio_registry.v1'
STATES = ('backlog', 'active', 'integration_ready', 'ready_for_review', 'blocked', 'done')
ID = re.compile(r'^[a-z][a-z0-9_-]{1,39}$')


class Refusal(ValueError):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def moment(value=None):
    if value is None:
        return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    parsed = datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ')
    if parsed.strftime('%Y-%m-%dT%H:%M:%SZ') != value:
        raise Refusal('as_of_invalid')
    return value


def verify_contracts():
    try:
        manifest = json.loads((CONTRACTS / 'manifest.json').read_text())
    except (OSError, ValueError) as exc:
        raise Refusal('manifest_mismatch:manifest.json') from exc
    for name in ('stages.json', 'fact_probes.json', 'kernel_surface.json'):
        try:
            good = sha((CONTRACTS / name).read_bytes()) == manifest['sha256'][name]
        except (OSError, KeyError, TypeError):
            good = False
        if not good:
            raise Refusal('manifest_mismatch:' + name)
    return {name[:-5]: json.loads((CONTRACTS / name).read_text())
            for name in ('stages.json', 'fact_probes.json', 'kernel_surface.json')}


def in_git(path):
    path = Path(path).resolve()
    return any(os.path.lexists(p / '.git') for p in (path, *path.parents))


def home_path(value=None):
    value = value or os.environ.get('SWARM_PORTFOLIO_HOME')
    if not value:
        raise Refusal('portfolio_home_not_configured')
    home = Path(value).resolve()
    if not home.is_dir():
        raise Refusal('portfolio_home_missing')
    if in_git(home):
        raise Refusal('portfolio_home_in_git_worktree')
    if home.stat().st_mode & 0o077:
        raise Refusal('portfolio_home_permissions')
    return home


def private_path(home, relative, create=False):
    """Store paths never traverse symlinks, including ones planted in an old store."""
    target = home / 'portfolio' / relative
    if in_git(home):
        raise Refusal('portfolio_home_in_git_worktree')
    current = home
    for part in target.relative_to(home).parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise Refusal('private_store_symlink')
        if os.path.lexists(current / '.git'):
            raise Refusal('portfolio_home_in_git_worktree')
        if not current.exists() and create:
            current.mkdir(mode=0o700)
        if current.exists() and (not current.is_dir() or current.stat().st_mode & 0o077):
            raise Refusal('private_store_permissions')
    if target.is_symlink():
        raise Refusal('private_store_symlink')
    if os.path.lexists(target / '.git'):
        raise Refusal('portfolio_home_in_git_worktree')
    if target.exists() and target.stat().st_mode & 0o077:
        raise Refusal('private_store_permissions')
    return target


def append_event(home, event, validate=None):
    path = private_path(home, 'registry.jsonl', True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a', encoding='utf-8') as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        if validate:
            validate(registry(home))
        out.write(json.dumps(event, sort_keys=True, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())


def unique_record(home, folder, stamp, payload):
    if payload.get('schema_version') == 'research_swarm.portfolio_facts.v1':
        seen = set()
        for fact in payload['facts']:
            if fact['id'] in seen:
                raise Refusal('duplicate_fact_id:' + fact['id'])
            seen.add(fact['id'])
    # Filename allocation advances on collisions; as_of always remains the requested time.
    tick = datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ')
    while True:
        path = private_path(home, folder + '/' + tick.strftime('%Y%m%dT%H%M%SZ') + '.json', True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            break
        except FileExistsError:
            tick += timedelta(seconds=1)
    with os.fdopen(fd, 'w', encoding='utf-8') as out:
        out.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())
    return path


def registry(home):
    path = private_path(home, 'registry.jsonl')
    entries = {}
    if path.exists():
        for line in path.read_text().splitlines():
            e = json.loads(line)
            key = e['project_id']
            if e['event'] == 'registered':
                entries[key] = {k: e[k] for k in ('project_id', 'path', 'category', 'category_source', 'pack_interface')}
                if 'pack_interface_reason' in e:
                    entries[key]['pack_interface_reason'] = e['pack_interface_reason']
                entries[key].update(retired=False, deadlines=[], stage=None, stage_observed_at=None)
            elif e['event'] == 'deadline_added':
                entries[key]['deadlines'] = [d for d in entries[key]['deadlines'] if d['key'] != e['deadline']['key']]
                entries[key]['deadlines'].append(e['deadline'])
            elif e['event'] == 'deadline_removed':
                entries[key]['deadlines'] = [d for d in entries[key]['deadlines'] if d['key'] != e['key']]
            elif e['event'] == 'retired':
                entries[key]['retired'] = True
            elif e['event'] == 'stage_observed':
                entries[key].update(stage=e['stage'], stage_observed_at=e['as_of'])
    for entry in entries.values():
        entry['deadlines'].sort(key=lambda d: (d['date'], d['key']))
    return entries


class Project:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def path(self, relative):
        p = self.root / relative
        try:
            resolved = p.resolve()
        except RuntimeError as exc:
            raise Refusal('project_symlink_loop:' + str(relative)) from exc
        if not resolved.is_relative_to(self.root):
            raise Refusal('project_symlink_outside:' + str(relative))
        return p

    def read(self, relative):
        path = self.path(relative).resolve()
        directory_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            parts = path.relative_to(self.root).parts
            for part in parts[:-1]:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd)
                os.close(directory_fd)
                directory_fd = next_fd
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
            with os.fdopen(fd, 'rb') as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise Refusal('project_file_not_regular:' + str(relative))
                data = handle.read()
        finally:
            os.close(directory_fd)
        return data, {'path': str(relative), 'sha256': sha(data)}

    def files(self, pattern, skip_linked_prefix=False):
        # No symlink directory is traversed. File links are checked again by read().
        found = []
        parts = pattern.split('/')
        prefix = []
        for part in parts[:-1]:
            if any(c in part for c in '*?['):
                break
            prefix.append(part)
        walk_root = self.root
        for part in prefix:
            walk_root /= part
            if walk_root.is_symlink():
                if skip_linked_prefix:
                    return []
                raise Refusal('project_directory_symlink:' + walk_root.relative_to(self.root).as_posix())
        if not walk_root.exists():
            return []
        if not walk_root.is_dir():
            raise Refusal('project_directory_not_directory:' + '/'.join(prefix))
        def walk_error(error):
            if not skip_linked_prefix or error.filename is None or surface_directory(Path(error.filename).relative_to(self.root).as_posix(), pattern):
                raise Refusal('project_walk_error:' + str(error)) from error
        for directory, dirs, files in os.walk(walk_root, followlinks=False, onerror=walk_error):
            dirs[:] = sorted(d for d in dirs if d != '.git' and not (Path(directory) / d).is_symlink())
            for name in sorted(files):
                relative = (Path(directory) / name).relative_to(self.root).as_posix()
                if surface_match(relative, pattern):
                    found.append(relative)
        return sorted(found)

    def records(self, patterns):
        names = sorted({n for pattern in patterns for n in self.files(pattern)})
        rows, sources = [], []
        for name in names:
            data, source = self.read(name)
            rows.append(json.loads(data))
            sources.append(source)
        return rows, sources


def surface_match(path, pattern):
    if pattern.endswith('/**'):
        return path.startswith(pattern[:-2])
    # fnmatch's '*' crosses directories; enforce path-component matching instead.
    a, b = path.split('/'), pattern.split('/')
    return len(a) == len(b) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(a, b))


def surface_directory(path, pattern):
    """Whether a directory is a possible prefix of, or below, a surface pattern."""
    if path in ('', '.'):
        return True
    for part, wanted in zip(path.split('/'), pattern.split('/')):
        if wanted == '**':
            return True
        if not fnmatch.fnmatchcase(part, wanted):
            return False
    return True


def binding(project, skipped=()):
    sources = []
    for name in ('scripts/swarm.py', 'scripts/quality_gates.py'):
        if any(name == path or name.startswith(path + '/') for path in skipped):
            continue
        if project.path(name).is_file():
            _, source = project.read(name)
            sources.append(source)
    if sources:
        return {'kind': 'embedded_copy'}, sources
    if project.path('Makefile').is_file():
        data, source = project.read('Makefile')
        sources.append(source)
        match = re.search(r'^\s*KERNEL_ROOT\s*\?=\s*(.*?)\s*$', data.decode(), re.M)
        if match:
            value = match[1].split('#', 1)[0].strip()
            # This is a literal path probe, never make/shell expansion or execution.
            target = Path(value) if Path(value).is_absolute() else project.root / value
            return {'kind': 'external_kernel_root', 'value': value,
                    'directory_exists': target.is_dir()}, sources
    return {'kind': 'none'}, sources


def section(text, title):
    match = re.search(r'^## ' + re.escape(title) + r'\s*\n(.*?)(?=^## |\Z)', text, re.M | re.S)
    return match[1] if match else ''


def facts_for(entry, home, as_of, contracts):
    p = Project(entry['path'])
    if not p.root.is_dir():
        raise Refusal('project_path_missing')
    probes = contracts['fact_probes']
    facts = []

    def add(kind, value=None, sources=None, reason=None):
        row = {'id': 'portfolio:' + kind, 'kind': kind,
               'status': 'unknown' if reason else 'recorded',
               'value': None if reason else value, 'sources': sources or []}
        if reason:
            row['reason'] = reason
        facts.append(row)

    def probe(kind, function):
        try:
            value, sources, reason = function()
            add(kind, value, sources, reason)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            add(kind, reason='unreadable_or_invalid_record:' + str(exc))

    pack_sources = []
    try:
        if p.path(probes['pack']).is_file():
            data, source = p.read(probes['pack'])
            pack = json.loads(data)
            pack_sources = [source]
            category = pack['project']['mode']
            interface = {k: pack[k] for k in ('schema_version', 'kernel_requires')} if all(k in pack for k in ('schema_version', 'kernel_requires')) else None
            add('category', category, pack_sources)
            add('pack_interface', interface, pack_sources, 'pack_interface_missing' if interface is None else None)
        else:
            reg = private_path(home, 'registry.jsonl')
            sources = [{'path': str(reg), 'sha256': sha(reg.read_bytes())}]
            add('category', entry['category'], sources, None if entry['category'] else 'no_pack_manifest')
            add('pack_interface', reason='no_pack_manifest')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        add('category', reason='invalid_pack_manifest:' + str(exc))
        add('pack_interface', reason='invalid_pack_manifest:' + str(exc))
    probe('kernel_binding', lambda: (*binding(p), None))

    def lock():
        if not p.path(probes['design_lock']).is_file():
            return {'present': False}, [], None
        _, s = p.read(probes['design_lock'])
        return {'present': True}, [s], None
    probe('design_lock', lock)

    task_sources, task_rows = [], []
    task_error = None
    try:
        for directory in probes['task_directories']:
            parts = Path(directory).parts
            if any(p.root.joinpath(*parts[:i]).is_symlink() for i in range(1, len(parts) + 1)):
                raise Refusal('task_directory_symlink:' + directory)
            for name in p.files(directory.rstrip('/') + '/*.md'):
                if Path(name).name == 'README.md':
                    continue
                raw, source = p.read(name)
                text = raw.decode()
                state = re.search(r'^\s*-?\s*State:\s*([a-z_]+)\s*$', section(text, 'Status'), re.M)
                notes = [line.strip() for line in section(text, 'Notes / Decisions').splitlines() if line.strip()]
                task_rows.append((name, state[1] if state else 'unparsed', bool(notes and '@human' in notes[-1])))
                task_sources.append(source)
    except (OSError, ValueError) as exc:
        task_error = 'unreadable_task:' + str(exc)
    try:
        has_tasks = any(p.path(d).is_dir() for d in probes['task_directories'])
    except (OSError, ValueError, RuntimeError) as exc:
        has_tasks = False
        task_error = str(exc)
    counts = {s: 0 for s in (*STATES, 'unparsed')}
    for _, state, _ in task_rows:
        counts[state if state in STATES else 'unparsed'] += 1
    add('task_states', counts, task_sources, task_error or (None if has_tasks else 'no_task_directory'))
    add('unclassified_human_questions', [n for n, _, human in task_rows if human], task_sources,
        task_error or (None if has_tasks else 'no_task_directory'))

    def stage():
        selected, sources = None, []
        for rule in contracts['stages']['rules']:
            name = rule['stage']
            if name in ('released', 'execution'):
                patterns = probes['release_manifests' if name == 'released' else 'run_manifests']
                files = p.files(patterns)
                if files:
                    selected = name
                    sources = [p.read(f)[1] for f in files]
                elif name == 'execution' and task_error:
                    return None, [], task_error
                elif name == 'execution':
                    # State in Status is authoritative, independent of its folder.
                    sources = [s for s, (_, state, _) in zip(task_sources, task_rows) if state in STATES and state != 'backlog']
                    if sources:
                        selected = name
            elif name == 'design_locked' and p.path(probes['design_lock']).is_file():
                selected, sources = name, [p.read(probes['design_lock'])[1]]
            elif name == 'design':
                files = sorted({f for pat in probes['design_files'] for f in p.files(pat)})
                if files:
                    selected, sources = name, [p.read(f)[1] for f in files]
            elif name == 'intake':
                files = [f for f in (probes['pack'], probes['project']) if p.path(f).is_file()]
                if files:
                    selected, sources = name, [p.read(f)[1] for f in files]
            if selected:
                value = {'stage': selected}
                if selected in ('execution', 'released') and not p.path(probes['design_lock']).is_file():
                    value['no_design_lock'] = True
                return value, sources, None
        return None, [], 'not_a_pack'
    probe('stage', stage)

    def escalations():
        if not p.path(probes['events']).is_file():
            return None, [], 'no_event_journal'
        data, source = p.read(probes['events'])
        events = [json.loads(line) for line in data.splitlines() if line.strip()]
        rows = [e for e in events if e.get('escalation_class')]
        return {'by_class': dict(sorted(Counter(e['escalation_class'] for e in rows).items())),
                'last_event_time': max((e['ts_utc'] for e in rows), default=None),
                'resolution_not_tracked': True}, [source], None
    probe('escalations', escalations)

    def spend():
        rows, sources = p.records([probes['run_manifests']])
        values = [r.get('usage', {}).get('estimated_cost_usd') for r in rows if isinstance(r.get('usage', {}), dict)]
        values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < float('inf')]
        return {'estimated_cost_usd': sum(values), 'records_with_usage': len(values), 'records_total': len(rows)}, sources, None if values else 'no_usage_recorded'
    probe('spend_to_date', spend)

    def gates():
        rows, sources = p.records([probes['gate_runs']])
        if not rows:
            return None, [], 'no_gate_record'
        index = max(range(len(rows)), key=lambda i: rows[i]['generated_at_utc'])
        row = rows[index]
        moment(row['generated_at_utc'])
        if not isinstance(row['git_sha'], str) or not isinstance(row['gates'], list) or not all(isinstance(g['name'], str) and type(g['ok']) is bool for g in row['gates']):
            raise ValueError('gate_shape')
        if not row['gates']:
            return None, [sources[index]], 'no_gates_listed'
        return {'all_passed': all(g['ok'] for g in row['gates']), 'failing_names': [g['name'] for g in row['gates'] if not g['ok']],
                'generated_at_utc': row['generated_at_utc'], 'git_sha': row['git_sha']}, [sources[index]], None
    probe('gate_status', gates)

    def concerns():
        if not p.path(probes['panel_concerns']).is_file():
            return None, [], 'no_concern_record'
        data, source = p.read(probes['panel_concerns'])
        counts = {s: 0 for s in ('fatal', 'major', 'minor')}
        for row in json.loads(data)['concerns']:
            if not isinstance(row['id'], str) or not row['id'] or row['status'] not in ('open', 'resolved') or row['severity'] not in counts:
                raise ValueError('concern_shape')
            if row['status'] == 'open':
                counts[row['severity']] += 1
        return counts, [source], None
    probe('panel_concerns_outstanding', concerns)

    def verification():
        result, sources = {'proofs': None, 'rivals': None, 'reconstruction': None}, []
        rows, ss = p.records([probes['proof_status']])
        if rows:
            result['proofs'] = {'count': len(rows), 'by_level': dict(Counter(r['level'] for r in rows))}
            sources += ss
        if p.path(probes['rivals']).is_file():
            data, source = p.read(probes['rivals'])
            rivals = json.loads(data)['rivals']
            result['rivals'] = {'by_status': dict(Counter(r['status'] for r in rivals)),
                                'by_classification': dict(Counter(r['classification'] for r in rivals if 'classification' in r))}
            sources.append(source)
        rows, ss = p.records([probes['reconstruction']])
        if rows:
            result['reconstruction'] = {'count': len(rows), 'by_overall': dict(Counter(r['overall'] for r in rows))}
            sources += ss
        result['absent'] = [k for k, v in result.items() if v is None]
        return result, sources, None if sources else 'no_verification_record'
    probe('verification_status', verification)
    reg = private_path(home, 'registry.jsonl')
    add('deadlines', [{**d, 'days_until': (date.fromisoformat(d['date']) - date.fromisoformat(as_of[:10])).days}
                      for d in entry['deadlines']], [{'path': str(reg), 'sha256': sha(reg.read_bytes())}])
    return {'schema_version': 'research_swarm.portfolio_facts.v1', 'project_id': entry['project_id'],
            'producer': 'portfolio', 'as_of': as_of, 'facts': facts}


def git_read(root, *args):
    """Only reference-history reads go through this seam. No project commands exist."""
    if args[0] not in ('rev-list', 'ls-tree', 'cat-file'):
        raise Refusal('git_command_forbidden')
    return subprocess.run(['git', '-C', str(root), *args], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                          env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')}).stdout


def blob_id(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def line_delta(old, new):
    added = removed = 0
    for tag, i, j, a, b in difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False).get_opcodes():
        if tag in ('replace', 'delete'):
            removed += j - i
        if tag in ('replace', 'insert'):
            added += b - a
    return {'added': added, 'removed': removed}


def interface_verdict(requires, version):
    def number(s):
        if not isinstance(s, str) or not re.fullmatch(r'\d+(?:\.\d+)*', s):
            raise ValueError()
        return tuple(int(p) for p in s.split('.'))
    try:
        current = number(version)
        admitted = True
        if not isinstance(requires, str) or not requires:
            raise ValueError()
        for comparator in requires.split(','):
            match = re.fullmatch(r'\s*(>=|>|<=|<|==)\s*(\d+(?:\.\d+)*)\s*', comparator)
            if not match:
                raise ValueError()
            required = number(match[2])
            width = max(len(current), len(required))
            a, b = current + (0,) * (width - len(current)), required + (0,) * (width - len(required))
            admitted &= {'>=': a >= b, '>': a > b, '<=': a <= b, '<': a < b, '==': a == b}[match[1]]
        return 'admitted' if admitted else 'not_admitted'
    except (ValueError, TypeError):
        return 'invalid'


def kernel_scan(entry, reference, as_of, contracts, max_commits=2000):
    p, ref = Project(entry['path']), Project(reference)
    if not p.root.is_dir():
        raise Refusal('project_path_missing')
    if ref.root.is_relative_to(p.root):
        raise Refusal('reference_in_project')
    if max_commits < 1:
        raise Refusal('max_commits_invalid')
    interface, _ = ref.read('contracts/kernel_interface.json')
    version = json.loads(interface)['kernel_version']
    patterns = contracts['kernel_surface']['patterns']
    names = lambda tree: sorted({f for pat in patterns for f in tree.files(pat, skip_linked_prefix=True)})
    current, project, skipped = {}, {}, []
    for tree, files, label in ((ref, current, 'reference'), (p, project, 'project')):
        # Include links to directories as skips as well as file links.
        def walk_error(error):
            if error.filename is None or any(surface_directory(Path(error.filename).relative_to(tree.root).as_posix(), pat) for pat in patterns):
                raise Refusal('project_walk_error:' + str(error)) from error
        for directory, dirs, files_here in os.walk(tree.root, followlinks=False, onerror=walk_error):
            dirs[:] = [d for d in dirs if d != '.git']
            for name in dirs + files_here:
                path = Path(directory) / name
                relative = path.relative_to(tree.root).as_posix()
                if path.is_symlink() and (any(surface_match(relative, pat) for pat in patterns) or any(pat.startswith(relative + '/') for pat in patterns)):
                    skipped.append({'tree': label, 'path': relative})
        for name in names(tree):
            if (tree.root / name).is_symlink():
                continue
            files[name] = tree.read(name)[0]
    history, trees, truncated = [], [], False
    if in_git(ref.root):
        history = git_read(ref.root, 'rev-list', '--max-count=' + str(max_commits + 1), 'HEAD').decode().splitlines()
        truncated = len(history) > max_commits
        history = history[:max_commits]
        for commit in history:
            tree = {}
            for raw in git_read(ref.root, 'ls-tree', '-r', '-z', commit).split(b'\0'):
                if not raw:
                    continue
                meta, name = raw.split(b'\t', 1)
                mode, kind, blob = meta.decode().split()
                name = name.decode()
                if kind == 'blob' and mode != '120000' and any(surface_match(name, pat) for pat in patterns):
                    tree[name] = blob
            trees.append(tree)
    ids = {n: blob_id(data) for n, data in project.items()}
    scores = [sum(tree.get(n) == oid for n, oid in ids.items()) for tree in trees]
    best = max(range(len(scores)), key=lambda i: scores[i]) if scores and max(scores) > 0 else None
    base = trees[best] if best is not None else {}
    files, historical_absent = [], 0
    skipped_paths = {s['path'] for s in skipped}
    for name in sorted(set(current) | set(project) | {n for t in trees for n in t}):
        if name in skipped_paths:
            continue
        row = {'path': name}
        matches = [i for i, tree in enumerate(trees) if tree.get(name) == ids.get(name) and name in project]
        historical_only = name not in current and any(name in tree for tree in trees)
        if historical_only and name not in project:
            historical_absent += 1
            continue
        if name not in project:
            row['class'] = 'absent_in_project'
        elif name in current and project[name] == current[name]:
            row['class'] = 'identical_to_current'
        elif matches:
            newest = matches[0]
            row.update({'class': 'removed_in_reference' if historical_only else 'matches_history',
                        'newest_matching_commit': history[newest]})
            if not historical_only:
                row['later_commits_changed_path'] = int(git_read(ref.root, 'rev-list', '--count', history[newest] + '..HEAD', '--', name))
        elif name not in current and not any(name in t for t in trees):
            row['class'] = 'project_only'
        else:
            old = git_read(ref.root, 'cat-file', 'blob', base[name]) if name in base else b''
            row.update({'class': 'locally_modified', 'against_fork_base': line_delta(old, project[name]) if best is not None else None,
                        'against_current': line_delta(current.get(name, b''), project[name])})
            if historical_only:
                row['gone_from_reference'] = True
        files.append(row)
    bound, _ = binding(p, [s['path'] for s in skipped if s['tree'] == 'project'])
    if bound['kind'] == 'external_kernel_root':
        target = Path(bound['value'])
        bound['points_at_reference'] = (target if target.is_absolute() else p.root / target).resolve() == ref.root
    requires = None
    if p.path('contracts/pack.json').is_file():
        raw, _ = p.read('contracts/pack.json')
        requires = json.loads(raw).get('kernel_requires')
    return {'schema_version': 'research_swarm.kernel_scan.v1', 'project_id': entry['project_id'],
            'as_of': as_of, 'project_path': str(p.root), 'kernel_root': str(ref.root),
            'kernel_version': version, 'kernel_requires': requires,
            'interface_verdict': interface_verdict(requires, version), 'binding': bound,
            'history': 'available' if history else 'unavailable', 'history_truncated': truncated,
            'commits_examined': len(history), 'max_commits': max_commits,
            'fork_base': {'commit': history[best] if best is not None else None,
                          'match_count': scores[best] if best is not None else 0,
                          'files_compared': len(project), 'confidence': 'heuristic' if history else 'unavailable'},
            'files': files, 'historical_paths_absent_in_project': historical_absent,
            'skipped_symlinks': sorted(skipped, key=lambda s: (s['tree'], s['path']))}


def migration_text(scan):
    lines = ['# Kernel migration report', '', 'Project: ' + scan['project_id'],
             'Binding: ' + json.dumps(scan['binding'], sort_keys=True),
             'Interface: ' + scan['interface_verdict'], '',
             'Estimated fork base: ' + json.dumps(scan['fork_base'], sort_keys=True),
             'Confidence is heuristic: matching files do not prove ancestry. History truncated: ' + str(scan['history_truncated']), '']
    for label, classes in [('Local changes to carry over or deliberately drop', ('locally_modified',)),
                           ('Stale files safe to replace after reviewing local changes', ('matches_history',)),
                           ('Project-only pack code to keep', ('project_only',)),
                           ('Paths removed in the reference (review separately)', ('removed_in_reference',)),
                           ('Reference files absent in the project', ('absent_in_project',))]:
        lines += ['## ' + label, '']
        lines += ['- ' + r['path'] + (' (changes to a file the kernel no longer has)' if r.get('gone_from_reference') else '') + (' ' + json.dumps({k: v for k, v in r.items() if k.startswith('against_')}, sort_keys=True) if r['class'] == 'locally_modified' else '') for r in scan['files'] if r['class'] in classes] or ['- None recorded.']
        lines.append('')
    lines += ['## Migration steps', '', '1. Review the interface verdict, skipped symlinks and incomplete history.',
              '2. Preserve project-only code and decide each local change explicitly.',
              '3. In a separately authorized migration, replace stale files or bind the pack to the reference kernel.',
              '4. Validate the migrated pack and retain this comparison as provenance.', '',
              'No file in the project was changed.', '']
    return '\n'.join(lines)


def main(argv=None):
    try:
        contracts = verify_contracts()
        parser = argparse.ArgumentParser(description=__doc__)
        # Common arguments work before or after the subcommand.
        parser.add_argument('--home')
        parser.add_argument('--as-of')
        commands = parser.add_subparsers(dest='command', required=True)
        for name in ('register', 'list', 'deadline', 'retire', 'observe', 'kernel-scan', 'migration-report'):
            sub = commands.add_parser(name)
            sub.add_argument('--home', default=argparse.SUPPRESS)
            sub.add_argument('--as-of', default=argparse.SUPPRESS)
            if name == 'register':
                sub.add_argument('--project-id', required=True)
                sub.add_argument('--path', required=True)
                sub.add_argument('--registered-by')
                sub.add_argument('--category', choices=('empirical', 'modeling', 'hybrid'))
            elif name == 'list':
                sub.add_argument('--json', action='store_true')
            else:
                if name in ('observe', 'kernel-scan'):
                    group = sub.add_mutually_exclusive_group(required=True)
                    group.add_argument('--project')
                    group.add_argument('--all', action='store_true')
                else:
                    sub.add_argument('--project', required=True)
                if name == 'deadline':
                    group = sub.add_mutually_exclusive_group(required=True)
                    group.add_argument('--add')
                    group.add_argument('--remove')
                    sub.add_argument('--date')
                    sub.add_argument('--label')
                    group = sub.add_mutually_exclusive_group()
                    group.add_argument('--source')
                    group.add_argument('--asserted-by')
                    sub.add_argument('--reason')
                elif name == 'retire':
                    sub.add_argument('--reason', required=True)
                    sub.add_argument('--by', required=True)
                elif name == 'kernel-scan':
                    sub.add_argument('--kernel-root', required=True)
                    sub.add_argument('--max-commits', type=int, default=2000)
                elif name == 'migration-report':
                    sub.add_argument('--scan')
                    sub.add_argument('--out', required=True)
        args = parser.parse_args(argv)
        home, as_of = home_path(args.home), moment(args.as_of)
        entries = registry(home)
        event = {'schema_version': VERSION, 'as_of': as_of}
        if args.command == 'register':
            if not ID.fullmatch(args.project_id):
                raise Refusal('project_id_invalid')
            path = Path(args.path).resolve()
            if not path.is_dir():
                raise Refusal('project_path_not_directory')
            if home.is_relative_to(path):
                raise Refusal('portfolio_home_inside_project')
            p = Project(path)
            interface, source = None, 'asserted'
            if p.path(contracts['fact_probes']['pack']).is_file():
                if args.category:
                    raise Refusal('category_with_pack_manifest')
                raw, evidence = p.read(contracts['fact_probes']['pack'])
                pack = json.loads(raw)
                category, source = pack['project']['mode'], 'pack_manifest'
                if all(k in pack for k in ('schema_version', 'kernel_requires')):
                    interface = {k: pack[k] for k in ('schema_version', 'kernel_requires')}
                    interface['source'] = evidence
                else:
                    event['pack_interface_reason'] = 'pack_interface_missing'
            else:
                category = args.category
                if not category:
                    raise Refusal('category_required_without_pack')
            if category not in ('empirical', 'modeling', 'hybrid'):
                raise Refusal('category_invalid')
            def validate(current):
                if args.project_id in current:
                    raise Refusal('duplicate_project_id')
                if any(e['path'] == str(path) for e in current.values()):
                    raise Refusal('duplicate_project_path')
            event.update(event='registered', project_id=args.project_id, path=str(path), category=category,
                         category_source=source, pack_interface=interface, registered_by=args.registered_by)
            append_event(home, event, validate)
            print(json.dumps(event, sort_keys=True))
        elif args.command == 'list':
            result = {'schema_version': VERSION, 'projects': sorted(entries.values(), key=lambda e: e['project_id'])}
            if args.json:
                print(json.dumps(result, sort_keys=True))
            else:
                for e in result['projects']:
                    print('\t'.join(str(v) for v in (e['project_id'], e['path'], e['category'], e['pack_interface'], e['stage'] or 'unknown', e['stage_observed_at'], e['deadlines'], e['retired'])))
        else:
            selected = [e for e in entries.values() if not e['retired']] if getattr(args, 'all', False) else [entries[args.project]]
            failures = []
            for entry in selected:
                try:
                    project_id = entry['project_id']
                    event.update(project_id=project_id)
                    if args.command in ('observe', 'kernel-scan') and entry['retired']:
                        raise Refusal('project_retired')
                    if args.command == 'observe':
                        snapshot = facts_for(entry, home, as_of, contracts)
                        path = unique_record(home, 'facts/' + project_id, as_of, snapshot)
                        stage = next(f['value'] for f in snapshot['facts'] if f['kind'] == 'stage')
                        append_event(home, {**event, 'event': 'stage_observed', 'stage': stage, 'snapshot': str(path), 'snapshot_sha256': sha(path.read_bytes())})
                        print(str(path))
                    elif args.command == 'kernel-scan':
                        scan = kernel_scan(entry, args.kernel_root, as_of, contracts, args.max_commits)
                        print(unique_record(home, 'kernel_scans/' + project_id, as_of, scan))
                    elif args.command == 'retire':
                        append_event(home, {**event, 'event': 'retired', 'reason': args.reason, 'by': args.by})
                    elif args.command == 'deadline':
                        if args.add:
                            if not args.date or not args.label or not (args.source or args.asserted_by):
                                raise Refusal('deadline_provenance_required')
                            if date.fromisoformat(args.date).isoformat() != args.date:
                                raise Refusal('deadline_date_invalid')
                            deadline = {'key': args.add, 'date': args.date, 'label': args.label}
                            if args.source:
                                path = Path(args.source).resolve()
                                deadline['source'] = {'path': str(path), 'sha256': sha(path.read_bytes())}
                            else:
                                deadline['asserted_by'] = args.asserted_by
                            append_event(home, {**event, 'event': 'deadline_added', 'deadline': deadline})
                        else:
                            if not args.reason:
                                raise Refusal('deadline_remove_reason_required')
                            if not any(d['key'] == args.remove for d in entry['deadlines']):
                                raise Refusal('deadline_not_found')
                            append_event(home, {**event, 'event': 'deadline_removed', 'key': args.remove, 'reason': args.reason})
                    elif args.command == 'migration-report':
                        out = Path(args.out).resolve()
                        if in_git(out.parent):
                            raise Refusal('private_output_in_git_worktree')
                        if any(out.is_relative_to(Path(e['path'])) for e in entries.values()):
                            raise Refusal('private_output_in_project')
                        scans = private_path(home, 'kernel_scans/' + project_id + '/placeholder').parent
                        path = Path(args.scan) if args.scan else max(scans.glob('*.json'), default=None)
                        if path is None:
                            raise Refusal('no_kernel_scan')
                        scan = json.loads(path.read_text())
                        if scan['project_id'] != project_id or scan['schema_version'] != 'research_swarm.kernel_scan.v1':
                            raise Refusal('scan_project_mismatch')
                        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                        with os.fdopen(fd, 'w') as handle:
                            handle.write(migration_text(scan))
                            handle.flush()
                            os.fsync(handle.fileno())
                        print(str(out))
                except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
                    if not getattr(args, 'all', False):
                        raise
                    failures.append(entry['project_id'] + ': ' + str(exc))
            if failures:
                print('\n'.join(failures), file=sys.stderr)
                return 2
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
