#!/usr/bin/env python3
"""Adapter-neutral capped batch driver and local process-group executor."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import signal
import stat
import subprocess
import sys
import tempfile
import time

CAPS = ('max_parallel', 'max_wall_seconds_per_job', 'max_output_bytes_per_job',
        'max_bytes_scanned_total', 'max_spend_usd_total')
POLL_INTERVAL_SECONDS = 0.02
ADAPTERS = {}


class Refusal(ValueError):
    pass


def register_adapter(name, cls):
    ADAPTERS[name] = cls


def digest(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def utc(as_of=None, elapsed=0):
    stamp = datetime.strptime(as_of, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc) if as_of else datetime.now(timezone.utc)
    if as_of:
        if stamp.strftime('%Y-%m-%dT%H:%M:%SZ') != as_of:
            raise Refusal('as_of_invalid')
        from datetime import timedelta
        stamp += timedelta(seconds=elapsed)
    return stamp.strftime('%Y-%m-%dT%H:%M:%SZ')


def workspace_path(value):
    path = Path(value).resolve()
    homes = {Path.home().resolve(), *(Path(p.pw_dir).resolve() for p in pwd.getpwall() if p.pw_dir)}
    if path == Path('/') or path in homes:
        raise Refusal('workspace_unsafe')
    if not path.is_dir():
        raise Refusal('workspace_missing')
    return path


def inside(workspace, value):
    if not isinstance(value, str) or Path(value).is_absolute():
        raise Refusal('path_outside_workspace')
    path = (workspace / value).resolve()
    if not path.is_relative_to(workspace):
        raise Refusal('path_outside_workspace')
    return path


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def load_batch(path):
    raw = Path(path).read_bytes()
    batch = json.loads(raw)
    if batch.get('schema_version') != 'research_swarm.compute_batch.v1':
        raise Refusal('batch_schema_invalid')
    for cap in CAPS:
        if cap not in batch.get('caps', {}):
            raise Refusal('cap_missing:' + cap)
        value = batch['caps'][cap]
        if not numeric(value) or (cap in ('max_parallel', 'max_output_bytes_per_job', 'max_bytes_scanned_total') and not isinstance(value, int)) or (cap in ('max_parallel', 'max_wall_seconds_per_job') and value <= 0):
            raise Refusal('cap_invalid:' + cap)
    if not isinstance(batch.get('batch_id'), str) or not batch['batch_id'] or not isinstance(batch.get('jobs'), list):
        raise Refusal('batch_invalid')
    seen = set()
    for job in batch['jobs']:
        if not isinstance(job, dict) or not isinstance(job.get('job_id'), str) or not job['job_id'] or job['job_id'] in seen:
            raise Refusal('job_id_invalid')
        seen.add(job['job_id'])
        if not isinstance(job.get('argv'), list) or not job['argv'] or not all(isinstance(v, str) and '\0' not in v for v in job['argv']):
            raise Refusal('argv_invalid')
        if not all(isinstance(job.get(k), str) for k in ('cwd', 'outputs_dir')) or not isinstance(job.get('inputs'), list) or not isinstance(job.get('env'), dict):
            raise Refusal('job_invalid')
        if not all(isinstance(k, str) and k and '=' not in k and '\0' not in k and isinstance(v, str) and '\0' not in v for k, v in job['env'].items()):
            raise Refusal('env_invalid')
        if 'PATH' in job['env']:
            raise Refusal('env_path_reserved')
        for item in job['inputs']:
            if not isinstance(item, dict) or not isinstance(item.get('path'), str) or not isinstance(item.get('sha256'), str) or len(item['sha256']) != 64 or any(c not in '0123456789abcdef' for c in item['sha256']):
                raise Refusal('input_invalid')
    return batch, hashlib.sha256(raw).hexdigest()


class LocalAdapter:
    def __init__(self, workspace, caps):
        self.workspace, self.caps = workspace, caps

    def capabilities(self):
        return {'kind': 'local', 'charges_money': False, 'can_estimate': True, 'can_cancel': True,
                'output_cap_enforcement': 'polling', 'poll_interval_seconds': POLL_INTERVAL_SECONDS,
                'isolation': 'process_group_only'}

    def paths(self, job):
        cwd, outputs = inside(self.workspace, job['cwd']), inside(self.workspace, job['outputs_dir'])
        if not cwd.is_dir():
            raise Refusal('cwd_missing')
        inputs = [inside(self.workspace, item['path']) for item in job['inputs']]
        if any(not stat.S_ISREG(p.stat().st_mode) for p in inputs):
            raise Refusal('input_not_regular')
        return cwd, outputs, inputs

    def estimate(self, job):
        _, _, inputs = self.paths(job)
        return {'bytes_scanned': sum(p.stat().st_size for p in inputs), 'spend_usd': 0,
                'basis': {'pricing': 'local_no_charge', 'bytes_scanned': 'declared_input_sizes'}}

    def submit(self, job):
        cwd, outputs, inputs = self.paths(job)
        if outputs.exists() and (not outputs.is_dir() or next(outputs.iterdir(), None) is not None):
            raise Refusal('outputs_dir_not_empty')
        for item, path in zip(job['inputs'], inputs):
            if digest(path) != item['sha256']:
                raise Refusal('input_hash_mismatch')
        scanned = sum(p.stat().st_size for p in inputs)
        outputs.mkdir(parents=True, exist_ok=True)
        stdout, stderr = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        try:
            process = subprocess.Popen(job['argv'], cwd=cwd, env={**job['env'], 'PATH': os.defpath},
                                       stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                       start_new_session=True, close_fds=True)
        except BaseException:
            stdout.close()
            stderr.close()
            raise
        return {'process': process, 'stdout': stdout, 'stderr': stderr, 'outputs_dir': outputs,
                'started': time.monotonic(), 'scanned': scanned, 'job': job, 'state': None,
                'peak_output_bytes': 0}

    def output_paths(self, handle):
        root = handle['outputs_dir']
        # A process may replace an ancestor with a link. Refuse before collecting it.
        if not root.resolve().is_relative_to(self.workspace):
            raise Refusal('path_outside_workspace')
        result = []
        def listing_error(error):
            if not isinstance(error, FileNotFoundError):
                raise error
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=listing_error):
            for name in dirs + files:
                if (Path(directory) / name).is_symlink():
                    raise Refusal('output_symlink')
            for name in files:
                path = Path(directory) / name
                try:
                    mode = path.stat().st_mode
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(mode):
                    raise Refusal('output_not_regular')
                result.append(path)
        return sorted(result)

    def output_size(self, handle):
        streams = sum(os.fstat(handle[k].fileno()).st_size for k in ('stdout', 'stderr'))
        size = streams
        for path in self.output_paths(handle):
            try:
                size += path.stat().st_size
            except FileNotFoundError:
                continue
        handle['peak_output_bytes'] = max(handle['peak_output_bytes'], size)
        return size

    def kill_group(self, handle):
        # Reap an exited leader before signalling its remaining descendants.
        exited = handle['process'].poll() is not None
        try:
            os.killpg(handle['process'].pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        handle['process'].wait()
        return exited

    def poll(self, handle):
        process = handle['process']
        exited = process.poll() is not None
        if exited:
            handle.setdefault('finished', time.monotonic())
        try:
            size = self.output_size(handle)
            if size > self.caps['max_output_bytes_per_job']:
                handle['state'] = 'killed:output_cap'
            elif not exited and time.monotonic() - handle['started'] > self.caps['max_wall_seconds_per_job']:
                # The leader may have finished during output enumeration.
                exited = process.poll() is not None
                if exited:
                    handle.setdefault('finished', time.monotonic())
                else:
                    handle['state'] = 'killed:wall_cap'
        except (OSError, Refusal, RuntimeError):
            handle['state'] = 'failed:output_listing'
        if handle['state']:
            exited_before_kill = self.kill_group(handle)
            if handle['state'] == 'killed:wall_cap' and (exited_before_kill or process.returncode == 0):
                handle['state'] = 'succeeded' if process.returncode == 0 else 'failed'
            handle.setdefault('finished', time.monotonic())
            return {'done': True}
        if exited or process.poll() is not None:
            handle.setdefault('finished', time.monotonic())
            # Descendants must not keep producing outputs after collection.
            self.kill_group(handle)
            handle['state'] = 'succeeded' if process.returncode == 0 else 'failed'
            return {'done': True}
        return {'done': False, 'usage': {'bytes_written': size}}

    def cancel(self, handle):
        self.kill_group(handle)
        handle.setdefault('finished', time.monotonic())
        handle['state'] = 'failed'

    def collect(self, handle):
        outputs = []
        try:
            for path in self.output_paths(handle):
                try:
                    output = {'path': path.relative_to(self.workspace).as_posix(),
                              'sha256': digest(path), 'size_bytes': path.stat().st_size}
                except FileNotFoundError:
                    continue
                outputs.append(output)
        except (OSError, Refusal, RuntimeError):
            handle['state'] = 'failed:output_listing'
        streams = {}
        for name in ('stdout', 'stderr'):
            stream = handle[name]
            stream.seek(0)
            hasher, size = hashlib.sha256(), 0
            # Keep a bounded preview; hashes and byte counts cover the complete stream.
            preview = b''
            while block := stream.read(1024 * 1024):
                hasher.update(block)
                size += len(block)
                preview += block[:max(0, 4096 - len(preview))]
            streams[name] = {'sha256': hasher.hexdigest(), 'size_bytes': size,
                             'preview_base64': base64.b64encode(preview).decode(), 'preview_truncated': size > len(preview)}
            stream.close()
        written = sum(o['size_bytes'] for o in outputs) + sum(s['size_bytes'] for s in streams.values())
        if written > self.caps['max_output_bytes_per_job'] and handle['state'] != 'failed:output_listing':
            handle['state'] = 'killed:output_cap'
        return {'state': handle['state'], 'exit_status': handle['process'].returncode,
                'outputs': outputs, 'streams': streams,
                'usage': {'wall_seconds': handle['finished'] - handle['started'], 'bytes_scanned': handle['scanned'],
                          'bytes_written': written, 'spend_usd': 0, 'pricing': 'local_no_charge'},
                'peak_output_bytes': max(written, handle['peak_output_bytes'])}


register_adapter('local', LocalAdapter)


def adapter_for(batch, workspace):
    name = batch['adapter']
    if name not in ADAPTERS:
        raise Refusal('adapter_not_available:' + str(name))
    return ADAPTERS[name](workspace=workspace, caps=batch['caps'])


def estimate_batch(batch, adapter, workspace=None):
    capabilities = adapter.capabilities()
    estimates, total_bytes, total_spend, unavailable = [], 0, 0, False
    for job in batch['jobs']:
        try:
            estimate = adapter.estimate(job)
        except (OSError, ValueError) as exc:
            # Unsafe/missing inputs refuse only this job; it will never be submitted.
            estimates.append({'job_id': job['job_id'], 'refused': str(exc)})
            continue
        if estimate is None or not numeric(estimate.get('bytes_scanned')) or not numeric(estimate.get('spend_usd')):
            unavailable = True
            estimates.append({'job_id': job['job_id'], 'estimate': None})
            continue
        total_bytes += estimate['bytes_scanned']
        total_spend += estimate['spend_usd']
        estimates.append({'job_id': job['job_id'], 'estimate': estimate})
    reasons = []
    if workspace is not None:
        outputs = []
        for job in batch['jobs']:
            try:
                path = inside(workspace, job['outputs_dir'])
            except Refusal:
                continue  # The adapter's path preflight refuses this job.
            if any(path.is_relative_to(p) or p.is_relative_to(path) for p in outputs):
                reasons.append('outputs_dir_overlap')
                break
            outputs.append(path)
    if unavailable:
        reasons.append('estimate_unavailable')
    if total_bytes > batch['caps']['max_bytes_scanned_total']:
        reasons.append('estimate_exceeds:max_bytes_scanned_total')
    if total_spend > batch['caps']['max_spend_usd_total']:
        reasons.append('estimate_exceeds:max_spend_usd_total')
    return {'jobs': estimates, 'bytes_scanned': total_bytes, 'spend_usd': total_spend,
            'basis': 'sum_of_adapter_estimates', 'allowed': not reasons, 'reasons': reasons,
            'charges_money': capabilities['charges_money']}


def empty_job(job, state):
    return {'job_id': job['job_id'], 'argv': job['argv'], 'started_at_utc': None, 'finished_at_utc': None,
            'exit_status': None, 'outputs': [], 'usage': {'wall_seconds': 0, 'bytes_scanned': 0, 'bytes_written': 0, 'spend_usd': 0}, 'state': state}


def total_usage(jobs):
    return {key: sum(j['usage'][key] for j in jobs) for key in ('wall_seconds', 'bytes_scanned', 'bytes_written', 'spend_usd')}


def run_batch(batch, batch_path, batch_sha, workspace, adapter, as_of=None):
    estimate = estimate_batch(batch, adapter, workspace)
    results, active, next_job = [], [], 0
    caps = batch['caps']
    epoch = time.monotonic()
    estimate_rows = {r['job_id']: r for r in estimate['jobs']}

    def collect_job(job, handle, started_at):
        record = {**empty_job(job, 'failed'), 'started_at_utc': started_at,
                  'finished_at_utc': utc(as_of, time.monotonic() - epoch)}
        try:
            collected = adapter.collect(handle)
        except Exception:
            record['state'] = 'refused:adapter_collect_error'
            return record, True
        usage = collected.get('usage') if isinstance(collected, dict) else None
        if not isinstance(usage, dict) or any(not numeric(usage.get(k)) for k in record['usage']):
            record['state'] = 'refused:actual_usage_invalid'
            return record, True
        record.update(collected)
        return record, False

    if not estimate['allowed']:
        results = [empty_job(j, 'refused:' + estimate['reasons'][0]) for j in batch['jobs']]
        next_job = len(batch['jobs'])
    reached = False
    try:
        while next_job < len(batch['jobs']) or active:
            # Account for all completions before considering any new submission.
            for item in list(active):
                job, handle, started_at, started_monotonic = item
                progress = adapter.poll(handle)
                forced_state = None
                if not progress['done']:
                    written = progress.get('usage', {}).get('bytes_written')
                    if not numeric(written):
                        forced_state = 'refused:progress_usage_unavailable'
                    elif written > caps['max_output_bytes_per_job']:
                        forced_state = 'killed:output_cap'
                    elif time.monotonic() - started_monotonic > caps['max_wall_seconds_per_job']:
                        forced_state = 'killed:wall_cap'
                if forced_state:
                    adapter.cancel(handle)
                if progress['done'] or forced_state:
                    active.remove(item)
                    record, collection_failed = collect_job(job, handle, started_at)
                    if forced_state and not collection_failed and (forced_state != 'killed:wall_cap' or record['state'] == 'failed'):
                        # Exit can race the driver's final poll and cancellation.
                        record['state'] = 'succeeded' if forced_state == 'killed:wall_cap' and record['exit_status'] == 0 else forced_state
                    results.append(record)
                    if collection_failed:
                        raise Refusal('adapter_collection_failed')
            totals = total_usage(results)
            while next_job < len(batch['jobs']) and len(active) < caps['max_parallel']:
                job = batch['jobs'][next_job]
                if reached:
                    results.append(empty_job(job, 'not_started:cap_reached'))
                    next_job += 1
                    continue
                preflight = estimate_rows[job['job_id']]
                if 'refused' in preflight:
                    results.append(empty_job(job, 'refused:' + preflight['refused']))
                    next_job += 1
                    continue
                # Reserve estimates for in-flight jobs, in addition to completed usage.
                reserved_bytes = sum(estimate_rows[j['job_id']]['estimate']['bytes_scanned'] for j, _, _, _ in active)
                reserved_spend = sum(estimate_rows[j['job_id']]['estimate']['spend_usd'] for j, _, _, _ in active)
                projected = preflight['estimate']
                exceeds = (totals['bytes_scanned'] + reserved_bytes + projected['bytes_scanned'] > caps['max_bytes_scanned_total'] or
                           totals['spend_usd'] + reserved_spend + projected['spend_usd'] > caps['max_spend_usd_total'])
                spend_reached = totals['spend_usd'] > 0 and totals['spend_usd'] >= caps['max_spend_usd_total']
                if exceeds or spend_reached:
                    if active:
                        break
                    reached = True
                    continue
                next_job += 1
                try:
                    started_at = utc(as_of, time.monotonic() - epoch)
                    started_monotonic = time.monotonic()
                    handle = adapter.submit(job)
                    active.append((job, handle, started_at, started_monotonic))
                except (OSError, ValueError) as exc:
                    results.append(empty_job(job, 'refused:' + str(exc)))
                except Exception:
                    results.append(empty_job(job, 'refused:adapter_submit_error'))
            if active:
                time.sleep(POLL_INTERVAL_SECONDS)
    except Exception:
        # Stop submissions, but preserve completed jobs and cancel every live handle.
        known = {r['job_id'] for r in results} | {j['job_id'] for j, _, _, _ in active}
        results.extend(empty_job(j, 'not_started:adapter_error') for j in batch['jobs'] if j['job_id'] not in known)
    finally:
        for _, handle, _, _ in active:
            try:
                adapter.cancel(handle)
            except Exception:
                # A failing cancellation must not prevent cancellation of other jobs.
                pass
        for job, handle, started_at, _ in active:
            record, collection_failed = collect_job(job, handle, started_at)
            if not collection_failed:
                record['state'] = 'failed'
            results.append(record)
    order = {job['job_id']: i for i, job in enumerate(batch['jobs'])}
    results.sort(key=lambda row: order[row['job_id']])
    assert [r['job_id'] for r in results] == [j['job_id'] for j in batch['jobs']], 'record_job_coverage_invalid'
    overall = 'complete' if all(r['state'] == 'succeeded' for r in results) else 'incomplete'
    assert overall != 'complete' or all(r['state'] == 'succeeded' for r in results)
    return {'schema_version': 'research_swarm.compute_record.v1', 'batch_id': batch['batch_id'],
            'batch': {'path': str(Path(batch_path).resolve()), 'sha256': batch_sha}, 'as_of': utc(as_of),
            'adapter': batch['adapter'], 'capabilities': adapter.capabilities(), 'caps': caps, 'estimate': estimate,
            'jobs': results, 'totals': total_usage(results),
            'overall': overall}


def check_record(record, workspace):
    if record.get('schema_version') != 'research_swarm.compute_record.v1':
        raise Refusal('record_schema_invalid')
    errors = []
    caps = record['caps']
    for cap in CAPS:
        if cap not in caps:
            raise Refusal('cap_missing:' + cap)
    states = []
    ids = set()
    for job in record['jobs']:
        if job['job_id'] in ids:
            errors.append('duplicate_job_id')
        ids.add(job['job_id'])
        state = job['state']
        states.append(state)
        if state not in ('succeeded', 'failed', 'failed:output_listing', 'killed:wall_cap', 'killed:output_cap') and not state.startswith(('refused:', 'not_started:')):
            errors.append('job_state_invalid')
        if any(not numeric(job['usage'].get(k)) for k in ('wall_seconds', 'bytes_scanned', 'bytes_written', 'spend_usd')):
            raise Refusal('actual_usage_invalid')
        for output in job['outputs']:
            path = inside(workspace, output['path'])
            if not path.is_file() or digest(path) != output['sha256'] or path.stat().st_size != output['size_bytes']:
                errors.append('output_hash_mismatch:' + output['path'])
        # Wall seconds end at exit detection, which can lag the actual exit. The
        # adapter checks that the process is still running before a wall-cap kill.
        if state == 'succeeded' and job['usage']['bytes_written'] > caps['max_output_bytes_per_job']:
            errors.append('successful_job_exceeds_cap:' + job['job_id'])
    totals = total_usage(record['jobs'])
    if totals != record['totals']:
        errors.append('totals_mismatch')
    for usage, cap in (('bytes_scanned', 'max_bytes_scanned_total'), ('spend_usd', 'max_spend_usd_total')):
        if totals[usage] > caps[cap]:
            errors.append('total_cap_exceeded:' + cap)
    expected = 'complete' if all(s == 'succeeded' for s in states) else 'incomplete'
    if record['overall'] != expected:
        errors.append('overall_mismatch')
    return {'ok': not errors, 'errors': errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for command in ('estimate', 'run', 'check'):
        sub = subs.add_parser(command)
        sub.add_argument('--workspace', required=True)
        sub.add_argument('--as-of')
        if command != 'check':
            sub.add_argument('--batch', required=True)
        if command != 'estimate':
            sub.add_argument('--record', required=True)
    args = parser.parse_args(argv)
    try:
        workspace = workspace_path(args.workspace)
        if args.as_of:
            utc(args.as_of)
        if args.command == 'check':
            result = check_record(json.loads(Path(args.record).read_text()), workspace)
            print(json.dumps(result, sort_keys=True))
            return 0 if result['ok'] else 2
        batch, batch_sha = load_batch(args.batch)
        adapter = adapter_for(batch, workspace)
        if args.command == 'estimate':
            result = estimate_batch(batch, adapter, workspace)
            print(json.dumps(result, sort_keys=True))
            return 0 if result['allowed'] else 2
        path = Path(args.record)
        if os.path.lexists(path):
            raise Refusal('record_already_exists')
        try:
            out = tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False)
        except OSError as exc:
            raise Refusal('record_prepare_failed:' + str(exc)) from exc
        temporary = Path(out.name)
        try:
            record = run_batch(batch, args.batch, batch_sha, workspace, adapter, args.as_of)
        except BaseException:
            out.close()
            temporary.unlink(missing_ok=True)
            raise
        try:
            with out:
                json.dump(record, out, indent=2, sort_keys=True, allow_nan=False)
                out.write('\n')
                out.flush()
                os.fsync(out.fileno())
            os.link(temporary, path)
        except (OSError, ValueError) as exc:
            raise Refusal('record_publish_failed:' + str(temporary) + ':' + str(exc)) from exc
        temporary.unlink()
        print(str(path.resolve()))
        return 0 if record['overall'] == 'complete' else 2
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
