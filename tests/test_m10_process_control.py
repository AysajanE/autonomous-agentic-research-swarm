"""Native process tests use only owned children and temporary fixture proc trees."""
from __future__ import annotations

import copy
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import process_control as pc

DEADLINE = 60
BOOT_ID = '4ead5678-1234-4567-8123-abcdefabcdef'


def wait_for(condition):
    deadline = time.monotonic() + DEADLINE
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError('condition deadline expired')


class NativeProcessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.children = []
        self.groups = set()
        self.pids = set()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for pgid in self.groups:
            if not pc.group_gone(pgid):
                os.killpg(pgid, signal.SIGKILL)
        for child in self.children:
            child.wait(timeout=DEADLINE)
        wait_for(lambda: all(pc.group_gone(g) for g in self.groups))
        self.assertTrue(all(pc.group_gone(g) for g in self.groups), 'owned group survived')
        self.assertTrue(all(pc.identity(p) is None for p in self.pids), 'owned process survived')
        self.temp.cleanup()

    def spawn(self, source='signal.pause()', *, ignore=False):
        ready = self.root / f'ready-{len(self.children)}'
        script = f'''import os, signal, pathlib, time
signal.alarm(180)
{'signal.signal(signal.SIGTERM, signal.SIG_IGN)' if ignore else ''}
pathlib.Path({str(ready)!r}).write_text('ready')
{source}
'''
        child = subprocess.Popen([sys.executable, '-B', '-c', script], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.children.append(child)
        self.groups.add(child.pid)
        self.pids.add(child.pid)
        wait_for(ready.exists)
        return child

    def assert_code(self, code, callback):
        with self.assertRaises(pc.ProcessControlError) as caught:
            callback()
        self.assertEqual(caught.exception.code, code)

    def test_self_and_child_identity_stability_and_new_process(self):
        own = pc.identity(os.getpid())
        self.assertEqual((own['pid'], own['pgid'], own['platform']), (os.getpid(), os.getpgrp(), sys.platform))
        self.assertEqual(pc.identity(os.getpid()), own)
        child = self.spawn()
        first = pc.identity(child.pid)
        self.assertEqual((first['pid'], first['pgid']), (child.pid, child.pid))
        self.assertEqual(pc.identity(child.pid), first)
        pc.terminate_group(child.pid, first, 1, 10)
        child.wait(timeout=DEADLINE)
        self.assertIsNone(pc.identity(child.pid))
        second = self.spawn()
        self.assertNotEqual(pc.identity(second.pid), first)

    def test_pid_reuse_stamp_and_legacy_start_are_not_matches(self):
        child = self.spawn()
        recorded = pc.identity(child.pid)
        self.assertTrue(pc.same_process(child.pid, recorded))
        changed = copy.deepcopy(recorded)
        key = 'seconds' if recorded['platform'] == 'darwin' else 'ticks'
        changed['start'][key] += 1
        self.assertFalse(pc.same_process(child.pid, changed))
        self.assertFalse(pc.same_process(child.pid, 'legacy start string'))
        self.assertFalse(pc.same_process(child.pid, None))
        changed = copy.deepcopy(recorded)
        changed['pgid'] += 1
        self.assertFalse(pc.same_process(child.pid, changed))

    def test_members_include_grandchild_and_recorded_member_authorizes_after_leader_exit(self):
        child_pid = self.root / 'grandchild'
        leader = self.spawn(f'''pid = os.fork()
if pid == 0:
    signal.alarm(180)
    pathlib.Path({str(child_pid)!r} + '.tmp').write_text(str(os.getpid()))
    os.replace({str(child_pid)!r} + '.tmp', {str(child_pid)!r})
    signal.pause()
else:
    signal.pause()
''')
        wait_for(child_pid.exists)
        grandchild = int(child_pid.read_text())
        self.pids.add(grandchild)
        members = pc.group_members(leader.pid)
        self.assertEqual({m['pid'] for m in members}, {leader.pid, grandchild})
        os.kill(leader.pid, signal.SIGKILL)
        leader.wait(timeout=DEADLINE)
        result = pc.terminate_group(leader.pid, members, 1, 10)
        self.assertTrue(result['group_gone'])
        self.assertIsNone(pc.identity(grandchild))

    def test_zombie_excluded_before_and_after_reaping(self):
        child = self.spawn()
        expected = pc.identity(child.pid)
        os.kill(child.pid, signal.SIGKILL)
        # Do not call Popen.poll/wait until native inspection has observed death.
        wait_for(lambda: pc.identity(child.pid) is None)
        self.assertEqual(pc.group_members(child.pid), [])
        self.assertTrue(pc.group_gone(child.pid))
        result = pc.terminate_group(child.pid, expected, 1, 10)
        self.assertEqual(result['signals'], [])
        self.assertTrue(result['group_gone'])
        child.wait(timeout=DEADLINE)
        self.assertTrue(pc.group_gone(child.pid))

    def test_cooperative_termination(self):
        child = self.spawn()
        result = pc.terminate_group(child.pid, pc.identity(child.pid), 10, 10)
        self.assertEqual(result['signals'], [signal.SIGTERM])
        self.assertTrue(result['group_gone'])
        self.assertGreaterEqual(result['elapsed_seconds'], 0)

    def test_ignored_term_escalates(self):
        child = self.spawn(ignore=True)
        result = pc.terminate_group(child.pid, pc.identity(child.pid), 0.1, 10)
        self.assertEqual(result['signals'], [signal.SIGTERM, signal.SIGKILL])
        self.assertTrue(result['group_gone'])

    def test_already_gone(self):
        child = self.spawn()
        expected = pc.identity(child.pid)
        os.kill(child.pid, signal.SIGKILL)
        child.wait(timeout=DEADLINE)
        self.assertEqual(pc.terminate_group(child.pid, expected, 1, 10)['signals'], [])

    def test_three_group_refusals_never_signal(self):
        child = self.spawn()
        changed = copy.deepcopy(pc.identity(child.pid))
        changed['start'] = {'unrecognized': True}
        with mock.patch.object(pc.os, 'killpg', wraps=os.killpg) as send:
            for pgid, expected in ((1, []), (os.getpgrp(), []), (child.pid, [changed])):
                with self.subTest(pgid=pgid):
                    self.assert_code('process_group_refused', lambda: pc.terminate_group(pgid, expected, 1, 10))
            send.assert_not_called()
        self.assertIsNone(child.poll())

    def test_signal_races_and_end_failure_codes(self):
        child = self.spawn()
        expected = pc.identity(child.pid)
        for error in (PermissionError(), ProcessLookupError()):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(pc, 'group_members', side_effect=[[expected], []]), \
                     mock.patch.object(pc.os, 'killpg', side_effect=error):
                    self.assertTrue(pc.terminate_group(child.pid, expected, 0, 0)['group_gone'])
        with mock.patch.object(pc, 'group_members', return_value=[expected]), \
             mock.patch.object(pc.os, 'killpg'):
            self.assert_code('process_group_not_gone', lambda: pc.terminate_group(child.pid, expected, 0, 0))
        with mock.patch.object(pc, 'group_members', return_value=[expected]), \
             mock.patch.object(pc.os, 'killpg', side_effect=PermissionError):
            self.assert_code('process_group_not_gone', lambda: pc.terminate_group(child.pid, expected, 0, 0))
        with mock.patch.object(pc, 'group_members', return_value=[expected]), \
             mock.patch.object(pc.os, 'killpg', side_effect=ProcessLookupError):
            self.assert_code('process_group_not_gone', lambda: pc.terminate_group(child.pid, expected, 0, 0))

    def test_round1_permission_is_live_and_owned_group_is_terminated(self):
        leader = self.spawn()
        expected = pc.identity(leader.pid)
        backend = pc._native()
        # Deny the native detail read, not the group listing or termination.
        detail = '_info' if sys.platform == 'darwin' else 'identity'
        original = getattr(backend, detail)
        def denied(pid):
            if pid == leader.pid and original(pid) is not None:
                raise PermissionError(errno.EPERM, 'fixture detail denied')
            return original(pid)
        with mock.patch.object(backend, detail, side_effect=denied):
            members = pc.group_members(leader.pid)
            self.assertEqual([m['pid'] for m in members], [leader.pid])
            self.assertFalse(members[0]['inspectable'])
            self.assertFalse(pc.group_gone(leader.pid))
            self.assertFalse(pc.same_process(leader.pid, members[0]))
            # The pinned child handle is authority even when its details are denied.
            result = pc.terminate_group(leader.pid, [expected], 1, 10, owned_child=leader)
        self.assertTrue(result['signals'])
        wait_for(lambda: pc.group_gone(leader.pid))

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS setuid regression')
    def test_round1_real_setuid_top_group(self):
        try:
            top = subprocess.Popen(['/usr/bin/top', '-l', '0'], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, start_new_session=True)
        except PermissionError as exc:
            if os.environ.get('CODEX_SANDBOX'):
                print('SKIP real setuid top: sandbox refused execution:', exc, flush=True)
                self.skipTest('CODEX_SANDBOX refuses /usr/bin/top')
            raise
        self.children.append(top)
        self.groups.add(top.pid)
        self.pids.add(top.pid)
        self.addCleanup(top.stdout.close)
        self.addCleanup(top.stderr.close)
        wait_for(lambda: bool(pc.group_members(top.pid)) or top.poll() is not None)
        self.assertIsNone(top.returncode, 'setuid top did not start')
        members = pc.group_members(top.pid)
        self.assertIn(top.pid, [m['pid'] for m in members])
        # This is the host proof that the listing retains unreadable credentials.
        self.assertTrue(any(m.get('inspectable') is False for m in members))
        self.assertFalse(pc.group_gone(top.pid))
        pc.terminate_group(top.pid, [], 1, 10, owned_child=top)
        wait_for(lambda: pc.group_gone(top.pid))

    def test_round1_reaped_child_does_not_authorize_foreign_members(self):
        leader = self.spawn()
        expected = pc.identity(leader.pid)
        os.kill(leader.pid, signal.SIGKILL)
        leader.wait(timeout=DEADLINE)
        foreign = {**expected, 'start': {'foreign': True}}
        with mock.patch.object(pc, 'group_members', return_value=[foreign]), \
             mock.patch.object(pc.os, 'killpg') as send:
            self.assert_code('process_group_refused', lambda: pc.terminate_group(
                leader.pid, [expected], 1, 10, owned_child=leader))
        send.assert_not_called()

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS-only ABI self-check')
    def test_macos_wrong_structure_size_fails_closed(self):
        self.assert_code('process_inspection_unavailable', lambda: pc.MacOSBackend(info_size=1))

    def test_child_exit_reports_the_eight_bit_wait_status_like_popen(self):
        for value, expected in ((256, 0), (263, 7)):
            with self.subTest(value=value):
                child = subprocess.Popen([sys.executable, '-c', 'import os; os._exit(%d)' % value])
                self.children.append(child)
                self.assertEqual(pc.child_exit(child), expected)
                self.assertEqual(child.wait(timeout=30), expected)


class LinuxFixtureTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        boot = self.root / 'sys/kernel/random/boot_id'
        boot.parent.mkdir(parents=True)
        boot.write_text(BOOT_ID + '\n')

    def stat(self, pid, *, state='S', pgid=90, ticks=12345, threads=1, comm='worker (nested) with spaces )'):
        path = self.root / str(pid) / 'stat'
        path.parent.mkdir(exist_ok=True)
        fields = [state, '1', str(pgid)] + ['0'] * 16 + [str(ticks)] + ['0'] * 30
        fields[17] = str(threads)
        path.write_text(f'{pid} ({comm}) ' + ' '.join(fields) + '\n')
        return path

    def test_round1_zombie_leader_with_live_threads_is_live(self):
        self.stat(123, state='Z', threads=3)
        backend = pc.LinuxBackend(self.root)
        self.assertIsNotNone(backend.identity(123))
        self.assertEqual([m['pid'] for m in backend.group_members(90)], [123])

    def test_round1_linux_listing_survives_denied_identity(self):
        self.stat(123)
        backend = pc.LinuxBackend(self.root)
        with mock.patch.object(backend, 'identity', side_effect=PermissionError(errno.EPERM, 'denied')):
            members = backend.group_members(90)
        self.assertEqual([m['pid'] for m in members], [123])
        self.assertFalse(members[0]['inspectable'])

    def assert_unavailable(self, callback):
        with self.assertRaises(pc.ProcessControlError) as caught:
            callback()
        self.assertEqual(caught.exception.code, 'process_inspection_unavailable')

    def test_fields_parentheses_zombies_and_missing_process(self):
        self.stat(123)
        self.stat(124, state='Z')
        self.stat(125, pgid=91)
        # Kernel threads may have process group zero; arbitrary comm bytes are
        # legal and must not make an unrelated group uninspectable.
        kernel = self.stat(2, pgid=0)
        kernel.write_bytes(kernel.read_bytes().replace(b'worker', b'worker\xff'))
        backend = pc.LinuxBackend(self.root)
        expected = {'platform': 'linux', 'pid': 123, 'pgid': 90, 'start': {'boot_id': BOOT_ID, 'ticks': 12345}}
        self.assertEqual(backend.identity(123), expected)
        self.assertEqual(backend.group_members(90), [expected])
        self.assertEqual(backend.identity(2)['pgid'], 0)
        self.assertIsNone(backend.identity(124))
        self.assertIsNone(backend.identity(999))
        (self.root / 'sys/kernel/random/boot_id').unlink()
        self.assertEqual(backend.identity(123), expected, 'boot ID must be read once')

    def test_malformed_stat_refused(self):
        path = self.stat(123)
        backend = pc.LinuxBackend(self.root)
        for malformed in ('garbage', '123 (a) S 1 90', '999 (wrong pid) S ' + '0 ' * 22,
                          '123 (a) ? ' + '0 ' * 22, '123 (a) S 1 nope ' + '0 ' * 22):
            with self.subTest(malformed=malformed):
                path.write_text(malformed)
                self.assert_unavailable(lambda: backend.identity(123))
                self.assert_unavailable(lambda: backend.group_members(90))

    def test_boot_id_missing_or_invalid_refused(self):
        boot = self.root / 'sys/kernel/random/boot_id'
        boot.unlink()
        self.assert_unavailable(lambda: pc.LinuxBackend(self.root))
        boot.write_text('invalid')
        self.assert_unavailable(lambda: pc.LinuxBackend(self.root))

    def test_unsupported_platform_and_missing_library(self):
        self.assert_unavailable(lambda: pc._make_backend('unsupported'))
        with mock.patch.object(pc.ctypes, 'CDLL', side_effect=OSError('missing library')):
            self.assert_unavailable(pc.MacOSBackend)

    def test_module_contains_no_subprocess_or_ps(self):
        import ast
        tree = ast.parse(Path(pc.__file__).read_text())
        self.assertFalse(any(isinstance(n, (ast.Import, ast.ImportFrom)) and
                             any(a.name == 'subprocess' for a in getattr(n, 'names', [])) for n in ast.walk(tree)))
        self.assertFalse(any(isinstance(n, ast.Constant) and n.value == 'ps' for n in ast.walk(tree)))
