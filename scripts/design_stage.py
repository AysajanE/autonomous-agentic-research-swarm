#!/usr/bin/env python3.11
"""Validate, review, rank and lock results-blind research designs (stdlib only)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
from statistics import median
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / 'contracts/schemas'
DESIGN_CONTRACT = ROOT / 'contracts/design'
PANEL = ROOT / 'scripts/venue_panel.py'
# Numbers in these two surfaces must be explicitly typed as prospective parameters.
PARAMETER = re.compile(
    r'\[design (?:sample_size|date|grid_size|budget|seed_count|instance_count)='
    r'[0-9][0-9eE+.,:/xX -]*(?: (?:units|seconds|minutes|hours|days|runs))?\]')
NUMBER = re.compile(r'\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|'
                    r'twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|'
                    r'twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|'
                    r'million|billion|half|double|triple)\b', re.I)
STRATEGY_RULE = ('Empirical components: normalized identification.strategy_type must have at least '
                 'two distinct values. Modeling components: at least two distinct pairs of '
                 '(sorted normalized benchmark names, normalized instance_design). '
                 'Hybrid candidates must satisfy both comparisons.')
OVERLAP_RULE = ('Heuristic: lowercase alphabetic tokens of at least five characters, excluding '
                'generic stopwords; a match needs at least two shared distinct tokens and '
                'intersection/minimum token-set size >= 0.25. Only the objection is compared.')
RANK_RULE = ('Ascending sum of vendor median fatal-concern counts; then descending relative '
             'non-rejection score in integer basis points, equally weighted per vendor; then '
             'ascending sum of vendor median major-concern counts; then candidate id.')
REGION_BEGIN = '<!-- BEGIN DESIGN-DERIVED -->'
REGION_END = '<!-- END DESIGN-DERIVED -->'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path):
    def bad(value):
        raise ValueError(f'non-finite JSON value: {value}')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(path.read_text(encoding='utf-8'), parse_constant=bad, object_pairs_hook=unique)


def outside_checkout(path: Path) -> None:
    path = path.resolve()
    if any((parent / '.git').exists() for parent in (path, *path.parents)):
        raise ValueError(f'output must be outside a checkout: {path}')


def write_text(path: Path, value: str) -> None:
    outside_checkout(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8', newline='')


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def schema_errors(value, schema, document=None, path='$') -> list[str]:
    """Evaluate only the JSON Schema keywords used by the three design contracts."""
    if schema is True:
        return []
    if schema is False:
        return [f'{path}: forbidden property']
    document = schema if document is None else document
    if '$ref' in schema:
        target = document
        for part in schema['$ref'].removeprefix('#/').split('/'):
            target = target[part.replace('~1', '/').replace('~0', '~')]
        return schema_errors(value, target, document, path)
    types = {'object': isinstance(value, dict), 'array': isinstance(value, list),
             'string': isinstance(value, str), 'boolean': type(value) is bool}
    if 'type' in schema and not types[schema['type']]:
        return [f'{path}: expected {schema["type"]}']
    errors = []
    for keyword in ('oneOf', 'anyOf'):
        if keyword in schema:
            count = sum(not schema_errors(value, item, document, path) for item in schema[keyword])
            if (keyword == 'oneOf' and count != 1) or (keyword == 'anyOf' and count == 0):
                errors.append(f'{path}: {keyword} mismatch (required fields or mode blocks)')
    if 'enum' in schema and value not in schema['enum']:
        errors.append(f'{path}: value outside enum')
    if 'const' in schema and value != schema['const']:
        errors.append(f'{path}: incorrect constant')
    if isinstance(value, dict):
        errors.extend(f'{path}.{key}: required' for key in schema.get('required', []) if key not in value)
        if len(value) < schema.get('minProperties', 0):
            errors.append(f'{path}: minProperties')
        for key, item in value.items():
            child = schema.get('properties', {}).get(key, schema.get('additionalProperties', True))
            errors.extend(schema_errors(item, child, document, f'{path}.{key}'))
    if isinstance(value, list):
        if len(value) < schema.get('minItems', 0):
            errors.append(f'{path}: minItems')
        if schema.get('uniqueItems') and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            errors.append(f'{path}: uniqueItems')
        for index, item in enumerate(value):
            errors.extend(schema_errors(item, schema.get('items', True), document, f'{path}[{index}]'))
    if isinstance(value, str):
        if len(value.strip()) < schema.get('minLength', 0):
            errors.append(f'{path}: nonblank text required')
        if 'pattern' in schema and re.fullmatch(schema['pattern'], value) is None:
            errors.append(f'{path}: pattern mismatch')
    return errors


def validate_schema(value, name: str, label: str) -> None:
    errors = schema_errors(value, read_json(SCHEMAS / name))
    if errors:
        raise ValueError(f'{label}: ' + '; '.join(errors))


def normalized(text: str) -> str:
    return ' '.join(text.casefold().split())


def texts(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item)


def single_line(value: str, label: str) -> None:
    if any(unicodedata.category(c).startswith('C') or c in '\u2028\u2029' for c in value):
        raise ValueError(f'{label}: single-line text without control characters required')


def validate_single_lines(value, path='$') -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            label = f'{path}.{key}'
            if key in {'id', 'title', 'name', 'literature_key', 'target_venue', 'target_venues'}:
                for text in texts(item):
                    single_line(text, label)
            validate_single_lines(item, label)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            validate_single_lines(item, f'{path}[{index}]')


def checked_file(base: Path, name: str) -> Path:
    rel = Path(name)
    path = base / rel
    if (rel.is_absolute() or '..' in rel.parts or path.resolve() != path.absolute()
            or not path.is_file()):
        raise ValueError(f'unsafe or missing design file: {name}')
    return path


def validate(design_dir: Path) -> tuple[dict, dict[str, tuple[Path, dict]]]:
    brief = read_json(checked_file(design_dir, 'brief.json'))
    validate_single_lines(brief)
    validate_schema(brief, 'design_brief_v1.json', 'brief.json')
    paths = sorted((design_dir / 'candidates').glob('*.json'))
    if len(paths) < 3:
        raise ValueError('at least three candidate memos are required')
    memos = {}
    for path in paths:
        path = checked_file(design_dir, path.relative_to(design_dir).as_posix())
        memo = read_json(path)
        validate_single_lines(memo, path.name)
        validate_schema(memo, 'design_memo_v1.json', path.name)
        if memo['id'] in memos:
            raise ValueError(f'duplicate candidate id: {memo["id"]}')
        if memo['mode'] != brief['mode']:
            raise ValueError(f'{path.name}: mode differs from brief')
        if memo['target_venue'] not in brief['target_venues']:
            raise ValueError(f'{path.name}: target_venue is outside brief target_venues')
        for field in ('central_claim', 'shell_exhibits'):
            if any(NUMBER.search(PARAMETER.sub('', text)) for text in texts(memo[field])):
                raise ValueError(f'{path.name}: {field} contains a numeric result or untyped number')
        if 'empirical' in memo:
            ids = [h['id'] for h in memo['empirical']['confirmatory_hypotheses']]
            if len(set(ids)) != len(ids):
                raise ValueError(f'{path.name}: duplicate hypothesis ids')
        memos[memo['id']] = (path, memo)
    if brief['mode'] in ('empirical', 'hybrid'):
        strategies = {normalized(m['empirical']['identification']['strategy_type']) for _, m in memos.values()}
        if len(strategies) < 2:
            raise ValueError('candidates have the same identification strategy type; ' + STRATEGY_RULE)
    if brief['mode'] in ('modeling', 'hybrid'):
        strategies = {(tuple(sorted({normalized(b['name']) for b in m['modeling']['benchmarks']})),
                       normalized(m['modeling']['instance_design'])) for _, m in memos.values()}
        if len(strategies) < 2:
            raise ValueError('candidates have the same benchmark set and instance design; ' + STRATEGY_RULE)
    return brief, memos


def pinned_text(name: str) -> str:
    data = (DESIGN_CONTRACT / name).read_bytes()
    if read_json(DESIGN_CONTRACT / 'manifest.json')['sha256'].get(name) != sha(data):
        raise ValueError(f'header manifest mismatch: {name}')
    return data.decode('utf-8')


def review_header() -> str:
    return pinned_text('REVIEW_HEADER.md')


def plain(value, indent=0) -> str:
    prefix = ' ' * indent
    if isinstance(value, dict):
        return ''.join(f'{prefix}{key.replace("_", " ").capitalize()}:\n{plain(item, indent + 2)}'
                       for key, item in value.items())
    if isinstance(value, list):
        return ''.join(f'{prefix}-\n{plain(item, indent + 2)}' for item in value) or f'{prefix}(none)\n'
    return f'{prefix}{value}\n'


def rendered(memo: dict) -> str:
    # No source paths, filenames, candidate ids, roster or cross-candidate information.
    return review_header() + plain({key: value for key, value in memo.items() if key != 'id'})


def render(design_dir: Path, candidate: str, out: Path) -> None:
    _, memos = validate(design_dir)
    if candidate not in memos:
        raise ValueError(f'unknown candidate: {candidate}')
    write_text(out, rendered(memos[candidate][1]))


def panel_call(*args: str):
    result = subprocess.run([sys.executable, str(PANEL), *map(str, args)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f'venue panel {args[0]} failed: {result.stderr.strip()} {result.stdout.strip()}')
    return json.loads(result.stdout)


def require_unlocked(design_dir: Path) -> None:
    outside_checkout(design_dir)
    if (design_dir / 'lock.json').exists():
        raise ValueError('design is already locked; create a new design directory for a revision')


def review(design_dir: Path, plan_template: Path, out_dir: Path | None = None,
           candidates: list[str] | None = None, retry_failed=False) -> None:
    require_unlocked(design_dir)
    brief, memos = validate(design_dir)
    template = read_json(plan_template)
    if template.get('instructions_version') not in ('v1', 'v2'):
        raise ValueError('plan_template_instructions_version_required: state instructions_version '
                         '(v1 or v2) in the plan template')
    review_header()
    work = out_dir.resolve() if out_dir else design_dir / 'panel'
    outside_checkout(work)
    input_files(design_dir)  # Apply the same symlink check as rank before reuse.
    selected = list(dict.fromkeys(candidates)) if candidates is not None else list(memos)
    pending = []
    for candidate in selected:
        if candidate not in memos:
            raise ValueError(f'unknown candidate: {candidate}')
        dest = design_dir / 'panel' / candidate
        failed = False
        if dest.exists() and (candidates is None or retry_failed):
            try:
                inspect_candidate(design_dir, candidate, *memos[candidate])
            except (OSError, ValueError, KeyError, TypeError):
                if not retry_failed:
                    raise
                failed = True
            else:
                continue
        if failed and work / candidate != dest and (work / candidate).exists():
            try:
                inspect_candidate(design_dir, candidate, *memos[candidate], record_dir=work / candidate)
            except (OSError, ValueError, KeyError, TypeError):
                pass
            else:
                raise ValueError(f'passing external panel record is preserved; choose a new --out-dir: {work / candidate}')
        for path in {work / candidate, dest}:
            if path.exists() and not failed:
                raise ValueError(f'panel record already exists: {path}')
        pending.append((candidate, failed))
    for candidate, failed in pending:
        memo_path, memo = memos[candidate]
        dest = design_dir / 'panel' / candidate
        current = work / candidate
        if failed:
            for record in dict.fromkeys((dest, current)):
                if not record.exists():
                    continue
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                archive = record.parent.parent / f'{candidate}-failed-{stamp}'
                outside_checkout(archive)
                if archive.exists():
                    raise ValueError(f'retry archive already exists: {archive}')
                record.rename(archive)
                line = f'{stamp}: moved failed panel record {record} to {archive}\n'
                journal = design_dir / 'journal.md'
                if journal.exists():
                    journal = checked_file(design_dir, 'journal.md')
                    with journal.open('a', encoding='utf-8', newline='') as stream:
                        stream.write(line)
                else:
                    print(line, end='')
        document = current / 'document.txt'
        write_text(document, rendered(memo))
        plan = json.loads(json.dumps(template))
        plan['venue'] = memo['target_venue']
        plan['out_dir'] = str(current / 'run')
        for seat in plan['seats']:
            seat['document'] = str(document)
            if 'fixture' in seat:
                seat['fixture'] = str((plan_template.parent / seat['fixture']).resolve())
        write_json(current / 'panel-plan.json', plan)
        write_json(current / 'design-inputs.json', {
            'brief_sha256': sha((design_dir / 'brief.json').read_bytes()),
            'memo_sha256': sha(memo_path.read_bytes()), 'document_sha256': sha(document.read_bytes())})
        try:
            panel_call('run', '--plan', current / 'panel-plan.json', '--out-dir', current / 'run')
            panel_call('validate', '--run-dir', current / 'run')
            panel_call('summarize', '--run-dir', current / 'run')
        finally:
            # Preserve failed runs too; ranking will refuse the incomplete evidence.
            if current != dest:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(current, dest)


def input_files(design_dir: Path, include_decision=False) -> list[str]:
    names = ['brief.json']
    names += [p.relative_to(design_dir).as_posix() for p in sorted((design_dir / 'candidates').glob('*.json'))]
    panel_root = design_dir / 'panel'
    for path in sorted(panel_root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'symlink panel record: {path.relative_to(design_dir)}')
        if path.is_file():
            names.append(path.relative_to(design_dir).as_posix())
    if include_decision:
        names += ['ranking.json', 'recommendation.json', 'decision.md']
    return names


def hashes(design_dir: Path, names: list[str]) -> dict[str, str]:
    return {name: sha(checked_file(design_dir, name).read_bytes()) for name in names}


def verify_hashes(design_dir: Path, expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        if sha(checked_file(design_dir, name).read_bytes()) != digest:
            raise ValueError(f'hash mismatch: {name}')


def tokens(text: str) -> set[str]:
    stop = {'would', 'could', 'should', 'their', 'there', 'these', 'those', 'which', 'study',
            'design', 'paper', 'claim', 'about', 'before', 'after', 'planned', 'results'}
    return set(re.findall(r'[a-z]{5,}', text.casefold())) - stop


def overlap(objection: str, concern: str) -> bool:
    left, right = tokens(objection), tokens(concern)
    return bool(left and right and len(left & right) >= 2
                and len(left & right) / min(len(left), len(right)) >= .25)


def basis_points(probability) -> int:
    return int((Decimal(str(probability)) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def inspect_candidate(design_dir: Path, candidate: str, memo_path: Path, memo: dict,
                      record_dir: Path | None = None) -> dict:
    directory = record_dir if record_dir is not None else design_dir / 'panel' / candidate
    run = directory / 'run'
    bindings = read_json(directory / 'design-inputs.json')
    document = rendered(memo).encode('utf-8')
    expected = {'brief_sha256': sha((design_dir / 'brief.json').read_bytes()),
                'memo_sha256': sha(memo_path.read_bytes()), 'document_sha256': sha(document)}
    if bindings != expected or (directory / 'document.txt').read_bytes() != document:
        raise ValueError(f'{candidate}: stale panel record: design inputs or document changed')
    validation = panel_call('validate', '--run-dir', run)
    if validation.get('valid') is not True:
        raise ValueError(f'{candidate}: panel validation failed')
    # summarize writes summary.json: recompute in scratch so ranking never changes records.
    with tempfile.TemporaryDirectory() as temporary:
        copied = Path(temporary) / 'run'
        shutil.copytree(run, copied)
        summary = panel_call('summarize', '--run-dir', copied)
    saved = read_json(run / 'summary.json')
    for key in ('venue', 'instructions_version', 'instruction_sha256', 'profile_sha256',
                'contains_mock', 'live_run', 'seats', 'vendor_probabilities', 'panel_probabilities'):
        if saved.get(key) != summary.get(key):
            raise ValueError(f'{candidate}: stale or invalid panel summary: {key}')
    plan = read_json(run / 'plan.json')
    if plan['venue'] != memo['target_venue']:
        raise ValueError(f'{candidate}: panel venue differs from memo')
    fatal, grouped = [], {}
    counts = defaultdict(lambda: {'fatal': [], 'major': []})
    severity = {'fatal': 0, 'major': 1, 'minor': 2}
    for seat in plan['seats']:
        meta = read_json(run / seat['id'] / 'meta.json')
        if meta['document_sha256'] != sha(document):
            raise ValueError(f'{candidate}: panel reviewed a different document')
        report = read_json(run / seat['id'] / 'report.json')
        for level in ('fatal', 'major'):
            counts[meta['vendor']][level].append(sum(c['severity'] == level for c in report['concerns']))
        for concern in report['concerns']:
            entry = {'seat': seat['id'], 'role': seat['role'], 'vendor': meta['vendor'], **concern}
            if concern['severity'] == 'fatal':
                fatal.append(entry)
            key = normalized(concern['claim'])
            if key not in grouped:
                grouped[key] = {'claim': concern['claim'], 'severity': concern['severity'], 'seats': [], 'nominations': 0}
            group = grouped[key]
            group['seats'].append(seat['id'])
            if severity[concern['severity']] < severity[group['severity']]:
                group['severity'] = concern['severity']
            group['nominations'] += concern['id'] in report['top_three_concern_ids']
    top = sorted(grouped.values(), key=lambda c: (severity[c['severity']], -len(set(c['seats'])),
                                                   -c['nominations'], normalized(c['claim'])))[:3]
    for concern in top:
        concern['matches_expected_objection'] = overlap(memo['expected_objection']['objection'], concern['claim'])
    vendor_scores = {}
    for vendor, probabilities in summary['vendor_probabilities'].items():
        vendor_scores[vendor] = {key: basis_points(value) for key, value in probabilities.items()}
        vendor_scores[vendor]['not_rejected'] = basis_points(sum(
            (Decimal(str(probabilities[key])) for key in ('major_revision', 'minor_revision', 'accept')),
            Decimal(0)))
    score = int((sum(Decimal(v['not_rejected']) for v in vendor_scores.values()) / len(vendor_scores))
                .quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    vendor_counts = {vendor: {level: median(values) for level, values in levels.items()}
                     for vendor, levels in counts.items()}
    return {'candidate': candidate, 'not_rejected_relative_score_bps': score,
            'instructions_version': summary['instructions_version'],
            'instruction_sha256': summary['instruction_sha256'], 'profile_sha256': summary['profile_sha256'],
            'vendor_relative_scores_bps': vendor_scores,
            'panel_relative_scores_bps': {key: basis_points(value) for key, value in summary['panel_probabilities'].items()},
            'contains_mock': summary['contains_mock'],
            'fatal_count': sum(v['fatal'] for v in vendor_counts.values()),
            'major_count': sum(v['major'] for v in vendor_counts.values()),
            'vendor_concern_counts': vendor_counts,
            'fatal_concerns': fatal, 'top_three_concerns': top,
            'expected_objection_matches': any(c['matches_expected_objection'] for c in top)}


def build_ranking(design_dir: Path, allow_mock=False) -> dict:
    _, memos = validate(design_dir)
    input_files(design_dir)  # Refuse symlinks before inspecting or copying panel evidence.
    directories = {p.name for p in (design_dir / 'panel').iterdir() if p.is_dir()}
    if directories != set(memos):
        raise ValueError('panel runs incomplete or have unplanned candidates')
    rows = [inspect_candidate(design_dir, candidate, path, memo) for candidate, (path, memo) in memos.items()]
    reference_row = rows[0]
    for row in rows[1:]:
        for field, reason in (('instructions_version', 'panel_instructions_mismatch'),
                              ('instruction_sha256', 'panel_instructions_mismatch'),
                              ('profile_sha256', 'panel_profile_mismatch')):
            if row[field] != reference_row[field]:
                raise ValueError(f'{reason}: {reference_row["candidate"]} and {row["candidate"]}: '
                                 f'{field}: {reference_row[field]!r} != {row[field]!r}')
    reference, roster = None, None
    fields = ('id', 'role', 'backend', 'vendor', 'model_alias', 'document_providers_allowed')
    for candidate in memos:
        run = design_dir / 'panel' / candidate / 'run'
        seats = []
        for seat in sorted(read_json(run / 'plan.json')['seats'], key=lambda s: s['id']):
            seats.append({**seat, 'vendor': read_json(run / seat['id'] / 'meta.json')['vendor'],
                          'document_providers_allowed': sorted(seat['document_providers_allowed'])})
        if roster is not None:
            for index in range(max(len(roster), len(seats))):
                for field in fields:
                    left = roster[index][field] if index < len(roster) else None
                    right = seats[index][field] if index < len(seats) else None
                    if left != right:
                        raise ValueError(f'panel_roster_mismatch: {reference} and {candidate}: '
                                         f'seats[{index}].{field}: {left!r} != {right!r}')
        else:
            reference, roster = candidate, seats
    contains_mock = any(row['contains_mock'] for row in rows)
    if contains_mock and not allow_mock:
        raise ValueError('mock panel records require --allow-mock')
    rows.sort(key=lambda row: (row['fatal_count'], -row['not_rejected_relative_score_bps'], row['major_count'], row['candidate']))
    return {'contains_mock': contains_mock, 'live_run': not contains_mock, 'rule': RANK_RULE,
            'instructions_version': reference_row['instructions_version'],
            'instruction_sha256': reference_row['instruction_sha256'], 'profile_sha256': reference_row['profile_sha256'],
            'strategy_rule': STRATEGY_RULE, 'objection_overlap_heuristic': OVERLAP_RULE,
            'forecast_interpretation': pinned_text('FORECAST_NOTE.md').strip(),
            'concern_rule': 'Exact normalized claim grouping; severity, seat frequency, top-three nominations, then text.',
            'candidates': rows, 'sha256': hashes(design_dir, input_files(design_dir))}


def rank(design_dir: Path, allow_mock=False) -> None:
    require_unlocked(design_dir)
    write_json(design_dir / 'ranking.json', build_ranking(design_dir, allow_mock))


def verified_ranking(design_dir: Path) -> dict:
    ranking = read_json(design_dir / 'ranking.json')
    verify_hashes(design_dir, ranking['sha256'])
    if ranking != build_ranking(design_dir, allow_mock=True):
        raise ValueError('ranking is stale or differs from panel records; run rank again')
    return ranking


def recommendation(design_dir: Path, memos: dict) -> tuple[dict, str, str]:
    path = design_dir / 'recommendation.json'
    if not path.is_file():
        raise ValueError('recommendation.json is required; the planning agent must write it')
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError('recommendation must be an object')
    for field in ('reasons', 'would_change_choice'):
        items = value.get(field)
        if not isinstance(items, list) or not items or not all(isinstance(x, str) and x.strip() for x in items):
            raise ValueError(f'recommendation.{field}: non-empty text list required')
    if ('chosen_candidate' in value) == ('merge' in value):
        raise ValueError('recommendation needs either chosen_candidate or a named merge')
    if 'merge' in value:
        merge = value['merge']
        if not isinstance(merge, dict) or not isinstance(merge.get('name'), str) or not merge['name'].strip():
            raise ValueError('merge needs a name')
        chosen, label = merge.get('candidate_id'), merge['name']
        single_line(label, 'merge.name')
        sources = merge.get('source_candidates')
        if not isinstance(sources, list) or len(set(sources)) < 2 or not all(s in memos for s in sources):
            raise ValueError('merge needs at least two distinct reviewed source_candidates')
    else:
        chosen = value['chosen_candidate']
        label = chosen
    if not isinstance(chosen, str) or chosen not in memos:
        raise ValueError('recommendation must select an existing, panel-reviewed candidate memo')
    return value, chosen, label


def quoted(text: str) -> str:
    """Keep interpolated prose in indented block quotes, with no active markup."""
    punctuation = {ord(c): f'&#{ord(c)};' for c in '#|*-_`[]()!\\='}
    lines = []
    for line in text.splitlines() or ['']:
        line = ''.join(f'[U+{ord(c):04X}]' if unicodedata.category(c).startswith('C') else c for c in line)
        lines.append('  > ' + html.escape(line, quote=False).translate(punctuation))
    return '\n'.join(lines)


def decision_text(design_dir: Path, ranking: dict) -> tuple[str, str]:
    brief, memos = validate(design_dir)
    rec, chosen, label = recommendation(design_dir, memos)
    lines = ['# Design decision', '', 'Question:', '', quoted(brief.get('question', brief.get('topic'))), '',
             pinned_text('FORECAST_NOTE.md').strip(),
             f'Evidence: {"CONTAINS MOCK; offline rehearsal only" if ranking["contains_mock"] else "live panel records"}.', '',
             '## Panel', '', f'Instruction version: {ranking["instructions_version"]}.',
             f'Instruction SHA-256: {ranking["instruction_sha256"]}.',
             f'Venue profile SHA-256: {ranking["profile_sha256"]}.', '',
             '## Ranked designs', '']
    for index, row in enumerate(ranking['candidates'], 1):
        memo = memos[row['candidate']][1]
        lines += [f'### Ranked design {index}', '', quoted(f'{row["candidate"]}: {memo["title"]}'), '',
                  'Fatal concerns (every seat, with role and vendor):', '']
        lines += [quoted(plain(c)) for c in row['fatal_concerns']] or ['None reported.']
        lines += ['', f'Fatal count (sum of vendor medians): {row["fatal_count"]}; '
                  f'major count (sum of vendor medians): {row["major_count"]}.',
                  f'Relative first-round non-rejection score: {row["not_rejected_relative_score_bps"]} bps '
                  '(comparison among these candidates only).', '', 'Kill criteria:', '']
        lines += [quoted(f'{c["condition"]} -> {c["action"]}') for c in memo['kill_criteria']]
        lines.append('')
    lines += ['', '## Recommendation', '', quoted(label), '', f'Lock candidate: {chosen}.',
              'Reasons:', '', *[quoted(reason) for reason in rec['reasons']], '',
              'Evidence that would change the choice:', '', *[quoted(reason) for reason in rec['would_change_choice']], '',
              '## Owner checks before approval', '',
              '1. Check the contribution against the closest work and read the raw panel disagreements.',
              '2. Check feasibility, falsifiable assumptions, strong and trivial comparators, and kill criteria.',
              '3. Check the chosen memo, confirmation reservation before probes, and initial preregistration content; '
              'any program graph requires separate preparation outside this stage.', '']
    return '\n'.join(lines), chosen


def decide(design_dir: Path) -> None:
    require_unlocked(design_dir)
    # Check the required planner input first, even when no ranking exists yet.
    _, memos = validate(design_dir)
    recommendation(design_dir, memos)
    text, _ = decision_text(design_dir, verified_ranking(design_dir))
    write_text(design_dir / 'decision.md', text)


def lock(design_dir: Path, approved_by: str, allow_mock=False) -> None:
    require_unlocked(design_dir)
    if not approved_by.strip():
        raise ValueError('approved-by must be a non-empty name')
    ranking = verified_ranking(design_dir)
    if ranking['contains_mock'] and not allow_mock:
        raise ValueError('locking mock records requires --allow-mock')
    text, chosen = decision_text(design_dir, ranking)
    if (design_dir / 'decision.md').read_bytes() != text.encode('utf-8'):
        raise ValueError('decision.md is stale; run decide again')
    value = {'schema_version': 'research_swarm.design_lock.v1', 'chosen_candidate': chosen,
             'approved_by': approved_by.strip(), 'approved_at_utc': datetime.now(timezone.utc).isoformat(),
             'contains_mock': ranking['contains_mock'], 'live_run': not ranking['contains_mock'],
             'sha256': hashes(design_dir, input_files(design_dir, include_decision=True)), 'derived': {}}
    validate_schema(value, 'design_lock_v1.json', 'lock.json')
    write_json(design_dir / 'lock.json', value)


def verify_lock(design_dir: Path, allow_mock=False) -> tuple[dict, dict]:
    value = read_json(design_dir / 'lock.json')
    validate_schema(value, 'design_lock_v1.json', 'lock.json')
    verify_hashes(design_dir, value['sha256'])
    if set(value['sha256']) != set(input_files(design_dir, include_decision=True)):
        raise ValueError('lock inventory differs from files on disk')
    _, memos = validate(design_dir)
    rec, chosen, _ = recommendation(design_dir, memos)
    if chosen != value['chosen_candidate']:
        raise ValueError('lock choice differs from recommendation')
    ranking = read_json(design_dir / 'ranking.json')
    mock = ranking['contains_mock'] or any(
        s['backend'] == 'mock' for candidate in memos
        for s in read_json(design_dir / 'panel' / candidate / 'run/plan.json')['seats'])
    if value['contains_mock'] != mock or value['live_run'] != (not mock):
        raise ValueError('lock mock/live flags differ from panel records')
    if mock and not allow_mock:
        raise ValueError('mock design lock cannot pass check')
    for draft in value['derived'].values():
        verify_hashes(design_dir, {draft['path']: draft['sha256']})
        body = prereg_body(checked_file(design_dir, draft['path']).read_bytes().decode('utf-8'))
        if sha(body.encode('utf-8')) != draft['body_sha256']:
            raise ValueError(f'derived body hash mismatch: {draft["path"]}')
    expected_drafts = draft_bodies(memos[chosen][1])
    if value['derived'] and set(value['derived']) != set(expected_drafts):
        raise ValueError('derived phases differ from the chosen mode')
    for phase, draft in value['derived'].items():
        name, body = expected_drafts[phase]
        if draft['path'] != 'derived/' + name or draft['body_sha256'] != sha(body.encode('utf-8')):
            raise ValueError(f'derived draft differs from chosen memo: {draft["path"]}')
    return value, memos[chosen][1]


def prereg_body(text: str) -> str:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != '---':
        raise ValueError('missing preregistration frontmatter')
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == '---'), None)
    if end is None:
        raise ValueError('unterminated preregistration frontmatter')
    return ''.join(lines[end + 1:])


def draft_bodies(memo: dict) -> dict[str, tuple[str, str]]:
    result = {}
    partition = plain(memo['confirmation_partition'])
    if 'empirical' in memo:
        empirical = memo['empirical']
        data = ('\n# Data-construction preregistration\n\n### unit_and_sample\n' + empirical['unit_and_sample']
                + '\n\n### data_sources\n' + plain(empirical['data_sources'])
                + '\n### confirmation_partition\n' + partition)
        analysis = ('\n# Analysis-plan preregistration\n\n## Confirmatory hypotheses\n'
                    + ''.join(f'- {h["id"]}: {h["statement"]}\n' for h in empirical['confirmatory_hypotheses'])
                    + '\n## Estimand\n' + empirical['estimand'] + '\n\n## Identification\n'
                    + plain(empirical['identification']) + '\n## Precision forecast\n'
                    + plain(empirical['precision_forecast']) + '\n## Confirmation partition\n' + partition)
        result['2a'] = ('data_construction.lock.md', data)
        result['2b'] = ('analysis_plan.lock.md', analysis)
    if 'modeling' in memo:
        model = memo['modeling']
        experiment = '\n# Experiment-design preregistration\n\n' + plain(model)
        experiment += '\n## Reserved confirmation seeds and instances\n' + partition
        result['lock_a'] = ('experiment_design.lock.md', experiment)
    for phase, (name, body) in list(result.items()):
        if 'bridge' in memo:
            body += '\n## Empirical-to-model bridge\n' + plain(memo['bridge'])
        body += '\n## Central claim\n' + memo['central_claim'] + '\n\n## Threat diagnostics\n' + plain(memo['threats'])
        body += '\n## Kill criteria\n' + plain(memo['kill_criteria'])
        body = '\n' + REGION_BEGIN + '\n' + body.lstrip('\n') + REGION_END + '\n'
        if phase == '2b':
            config = {'statistical_reporting': {
                'vce': None,
                'regime_breaks': {'method': 'bai_perron_dynamic_programming_piecewise_constant',
                                  'series': None, 'max_breaks': None, 'min_segment': None},
                'specification_curve': {'construction_variants': {'keying': [], 'missingness': []},
                                        'analysis_variants': [], 'survival_threshold': None}}}
            body += ('\n## Operator completion required: statistical reporting\n\n'
                     'PLACEHOLDERS: complete nulls and empty lists under the existing kernel contract before activation.\n\n'
                     '```json\n' + json.dumps(config, indent=2) + '\n```\n')
        if phase == 'lock_a':
            body += ('\n## Operator completion required: artifact bindings\n\n'
                     'PLACEHOLDERS: select the experiment specification and compute both hashes before activation.\n\n'
                     '- path: contracts/model_spec.md\n  sha256: pending\n'
                     '- path: contracts/experiments/pending.json\n  sha256: pending\n')
        result[phase] = (name, body)
    return result


def derive_prereg(design_dir: Path) -> None:
    outside_checkout(design_dir)
    value, memo = verify_lock(design_dir, allow_mock=True)
    derived = {}
    for phase, (name, body) in draft_bodies(memo).items():
        header = ('---\nschema_version: research_swarm.prereg_lock.v1\n' + f'phase: {phase}\n'
                  'status: draft\nlocked_at_utc: null\nlocked_sha256: null\nlocked_by: null\nlock_version: 0\n---\n')
        path = 'derived/' + name
        write_text(design_dir / path, header + body)
        derived[phase] = {'path': path, 'sha256': sha((header + body).encode('utf-8')),
                          'body_sha256': sha(body.encode('utf-8'))}
    value['derived'] = derived
    write_json(design_dir / 'lock.json', value)


def body_difference(expected: str, actual: str, phase: str) -> str | None:
    """Compare the entire body, allowing only the phase's named completion slots."""
    slots = []
    if phase == '2b':
        offset = expected.rindex(REGION_END)
        fence = re.search(r'```json\n(.*?)\n```', expected[offset:], re.S)
        start = offset + fence.start(1)
        slots = [('statistical_reporting', start, start + len(fence.group(1)), '\n```')]
    elif phase == 'lock_a':
        offset = expected.rindex(REGION_END)
        bindings = list(re.finditer(r'- path: ([^\n]*)\n  sha256: ([^\n]*)', expected[offset:]))
        slots = [('model_spec_sha256', offset + bindings[0].start(2), offset + bindings[0].end(2), '\n'),
                 ('experiment_specification_path', offset + bindings[1].start(1), offset + bindings[1].end(1), '\n'),
                 ('experiment_spec_sha256', offset + bindings[1].start(2), offset + bindings[1].end(2), '\n')]

    def literal_difference(wanted, found, position):
        index = next((i for i, (a, b) in enumerate(zip(wanted, found)) if a != b),
                     min(len(wanted), len(found)))
        byte = len(actual[:position + index].encode('utf-8'))
        return (f'{phase}: body differs outside slots at byte {byte}: '
                f'expected {wanted[max(0, index - 12):index + 12]!r}, '
                f'found {actual[max(0, position + index - 12):position + index + 12]!r}')

    def same_keys(placeholder, completed, path):
        if isinstance(placeholder, dict):
            if not isinstance(completed, dict) or placeholder.keys() != completed.keys():
                raise ValueError(f'{path}: keys must match placeholder exactly')
            for key in placeholder:
                same_keys(placeholder[key], completed[key], path + '.' + key)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key: {key}')
            result[key] = value
        return result

    previous, position = 0, 0
    for name, start, end, delimiter in slots:
        literal = expected[previous:start]
        if actual[position:position + len(literal)] != literal:
            return literal_difference(literal, actual[position:position + len(literal)], position)
        position += len(literal)
        stop = actual.find(delimiter, position)
        if stop < 0:
            return f'{phase}: slot {name}: missing terminator {delimiter!r}'
        content = actual[position:stop]
        try:
            if name == 'statistical_reporting':
                completed = json.loads(content, object_pairs_hook=unique)
                same_keys(json.loads(expected[start:end]), completed, name)
            elif name.endswith('_sha256'):
                if re.fullmatch(r'[0-9a-f]{64}', content) is None:
                    raise ValueError('expected 64 lowercase hexadecimal characters')
            elif (not content.strip() or Path(content).is_absolute() or '..' in Path(content).parts
                  or any(c in content for c in '\r\n\v\f\x1c\x1d\x1e\u0085\u2028\u2029')):
                raise ValueError('expected a relative path without .. components or line breaks')
        except ValueError as exc:
            return f'{phase}: slot {name}: {exc}'
        previous, position = end, stop
    if expected[previous:] != actual[position:]:
        return literal_difference(expected[previous:], actual[position:], position)
    return None


def prereg_body_difference(design_dir: Path, body: str, phase: str | None = None) -> str | None:
    """Return a whole-body/slot diagnostic, or None; verify the recorded design lock."""
    try:
        value, _ = verify_lock(design_dir, allow_mock=True)
        drafts = value['derived']
        entries = {phase: drafts[phase]} if phase is not None else drafts
        differences = []
        for draft_phase, draft in entries.items():
            expected = prereg_body(checked_file(design_dir, draft['path']).read_bytes().decode('utf-8'))
            difference = body_difference(expected, body, draft_phase)
            if difference is None:
                return None
            differences.append(difference)
        return '; '.join(differences) or 'no derived preregistration drafts recorded'
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f'preregistration body comparison failed: {exc}'


def prereg_body_matches(design_dir: Path, body: str, phase: str | None = None) -> bool:
    """Compare the whole body, allowing only named phase-specific completion slots."""
    return prereg_body_difference(design_dir, body, phase) is None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('validate', 'render', 'review', 'rank', 'decide', 'lock', 'derive-prereg', 'check'):
        command = commands.add_parser(name)
        command.add_argument('--design-dir', type=Path, required=True)
        if name == 'render':
            command.add_argument('--candidate', required=True)
            command.add_argument('--out', type=Path, required=True)
        if name == 'review':
            command.add_argument('--plan-template', type=Path, required=True)
            command.add_argument('--out-dir', type=Path)
            command.add_argument('--candidate', action='append')
            command.add_argument('--retry-failed', action='store_true')
        if name in ('rank', 'lock'):
            command.add_argument('--allow-mock', action='store_true')
        if name == 'lock':
            command.add_argument('--approved-by', required=True)
    args = parser.parse_args(argv)
    directory = args.design_dir.resolve()
    try:
        if args.command == 'validate':
            validate(directory)
        elif args.command == 'render':
            render(directory, args.candidate, args.out.resolve())
        elif args.command == 'review':
            review(directory, args.plan_template.resolve(), args.out_dir, args.candidate, args.retry_failed)
        elif args.command == 'rank':
            rank(directory, args.allow_mock)
        elif args.command == 'decide':
            decide(directory)
        elif args.command == 'lock':
            lock(directory, args.approved_by, args.allow_mock)
        elif args.command == 'derive-prereg':
            derive_prereg(directory)
        else:
            verify_lock(directory)
        print(json.dumps({'ok': True, 'command': args.command}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'design_stage: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
