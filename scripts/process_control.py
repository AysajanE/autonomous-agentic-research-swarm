"""Process identities and bounded group termination through native OS interfaces."""
from __future__ import annotations

import ctypes
import errno
import math
import os
from pathlib import Path
import signal
import sys
import time


class ProcessControlError(ValueError):
    def __init__(self, code, detail=None):
        self.code = code
        self.detail = detail
        super().__init__(code if detail is None else f"{code}: {detail}")


def _unavailable(detail=None):
    return ProcessControlError("process_inspection_unavailable", detail)


def _uninspectable(platform, pid, pgid=None):
    return {"platform": platform, "pid": pid, "pgid": pgid, "start": None, "inspectable": False}


def recognized(members, recorded):
    return any(member.get("start") is not None and member.get("inspectable") is not False
               and member in recorded for member in members)


class _MacSigInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in ("signo", "error", "code", "pid", "uid", "status")] + [
        ("addr", ctypes.c_void_p), ("value", ctypes.c_void_p), ("band", ctypes.c_long),
        ("pad", ctypes.c_ulong * 7)]


def child_exit(child, *, nohang=False):
    """Observe an owned child's exit without reaping; None means still running."""
    flags = os.WEXITED | os.WNOWAIT | (os.WNOHANG if nohang else 0)
    if hasattr(os, "waitid"):
        info = os.waitid(os.P_PID, child.pid, flags)
        if info is None:
            return None
        pid, signo, code, status = info.si_pid, info.si_signo, info.si_code, info.si_status
    elif sys.platform == "darwin":
        # Python's macOS build omits waitid. The SDK siginfo_t has this layout;
        # validate the returned PID, signal and child-status code on every call.
        lib = ctypes.CDLL(None, use_errno=True)
        waitid = lib.waitid
        waitid.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.POINTER(_MacSigInfo), ctypes.c_int]
        waitid.restype = ctypes.c_int
        info = _MacSigInfo()
        while waitid(1, child.pid, ctypes.byref(info), flags) != 0:  # P_PID
            error = ctypes.get_errno()
            if error != errno.EINTR:
                raise OSError(error, os.strerror(error))
        if nohang and info.pid == 0:
            return None
        pid, signo, code, status = info.pid, info.signo, info.code, info.status
    else:
        raise _unavailable("non-reaping child wait unavailable")
    if pid != child.pid or signo != signal.SIGCHLD or code not in (1, 2, 3):
        raise _unavailable("waitid layout self-check")
    # macOS reports the untruncated exit value; the wait status keeps the low 8 bits, as Popen does.
    return (status & 0xFF) if code == 1 else -status  # CLD_EXITED / KILLED / DUMPED


def _owns_child_group(child, pgid):
    if child is None or child.pid != pgid or child.returncode is not None:
        return False
    try:
        child_exit(child, nohang=True)
        return True  # Running or exited-but-unreaped; this PID cannot be reused.
    except (OSError, ProcessControlError):
        return False


class _BsdInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "flags", "status", "xstatus", "pid", "ppid", "uid", "gid", "ruid", "rgid",
        "svuid", "svgid", "reserved") ] + [
        ("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32),
        *[(name, ctypes.c_uint32) for name in ("nfiles", "pgid", "jobc", "tdev", "tpgid")],
        ("nice", ctypes.c_int32), ("start_seconds", ctypes.c_uint64),
        ("start_microseconds", ctypes.c_uint64)]


class MacOSBackend:
    def __init__(self, *, info_size=None):
        try:
            self.lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            self.lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                             ctypes.c_void_p, ctypes.c_int]
            self.lib.proc_pidinfo.restype = ctypes.c_int
            self.lib.proc_listpgrppids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            self.lib.proc_listpgrppids.restype = ctypes.c_int
            # An injectable requested size exercises the real fail-closed self-check.
            self.info_size = ctypes.sizeof(_BsdInfo) if info_size is None else info_size
            own = self._info(os.getpid())
            if (self.info_size != ctypes.sizeof(_BsdInfo) or own is None or
                    (own.pid, own.ppid, own.pgid) != (os.getpid(), os.getppid(), os.getpgrp())):
                raise _unavailable("libproc layout self-check")
            if os.getpid() not in self._group_pids(os.getpgrp()):
                raise _unavailable("libproc PID listing self-check")
        except (OSError, AttributeError) as exc:
            raise _unavailable("libproc unavailable") from exc

    def _info(self, pid):
        info = _BsdInfo()
        ctypes.set_errno(0)
        size = self.lib.proc_pidinfo(pid, 3, 0, ctypes.byref(info), self.info_size)
        if size <= 0 and ctypes.get_errno() in (errno.EPERM, errno.EACCES):
            raise PermissionError(ctypes.get_errno(), "libproc detail denied")
        if size <= 0 and ctypes.get_errno() == errno.ESRCH:
            return None
        if (size != ctypes.sizeof(info) or size != self.info_size or info.pid != pid or
                info.pgid < 1 or info.start_seconds < 1 or info.start_microseconds >= 1_000_000):
            raise _unavailable("invalid libproc BSD info")
        return info

    def identity(self, pid):
        try:
            info = self._info(pid)
        except PermissionError:
            return _uninspectable("darwin", pid)
        if info is None or info.status == 5:  # SZOMB; libproc normally omits zombies.
            return None
        return {"platform": "darwin", "pid": info.pid, "pgid": info.pgid,
                "start": {"seconds": info.start_seconds, "microseconds": info.start_microseconds}}

    def _group_pids(self, pgid):
        # proc_listpgrppids returns PID COUNT, not bytes. Retry a full buffer;
        # never silently interpret a truncated snapshot as an empty group.
        for capacity in (256, 1024, 4096, 16384, 65536, 262144):
            pids = (ctypes.c_int * capacity)()
            ctypes.set_errno(0)
            count = self.lib.proc_listpgrppids(pgid, pids, ctypes.sizeof(pids))
            if count < 0 or count > capacity or (count == 0 and ctypes.get_errno() not in (0, errno.ESRCH)):
                raise _unavailable("libproc group enumeration")
            if count < capacity:
                if any(pid <= 0 for pid in pids[:count]):
                    raise _unavailable("invalid libproc member")
                return list(pids[:count])
        raise _unavailable("libproc group enumeration capacity")

    def group_members(self, pgid):
        members = []
        for pid in self._group_pids(pgid):
            try:
                member = self.identity(pid)
            except PermissionError:
                member = _uninspectable("darwin", pid, pgid)
            if member is not None:
                if member.get("inspectable") is False:
                    member = _uninspectable("darwin", pid, pgid)
                if member["pgid"] == pgid:
                    members.append(member)
        return sorted(members, key=lambda item: item["pid"])


class LinuxBackend:
    def __init__(self, proc_root="/proc"):
        self.proc_root = Path(proc_root)
        try:
            import uuid
            self.boot_id = str(uuid.UUID(self._read(self.proc_root / "sys/kernel/random/boot_id").strip()))
        except (OSError, ValueError) as exc:
            raise _unavailable("missing or invalid Linux boot id") from exc

    @staticmethod
    def _read(path):
        with path.open("rb") as stream:
            value = stream.read(65537)
        if len(value) > 65536:
            raise _unavailable("oversized proc field")
        return value.decode("utf-8", errors="surrogateescape")

    def _stat(self, pid):
        try:
            value = self._read(self.proc_root / str(pid) / "stat")
        except (FileNotFoundError, ProcessLookupError):
            return None
        except PermissionError:
            raise
        except (OSError, UnicodeError) as exc:
            raise _unavailable("unreadable Linux stat") from exc
        try:
            opening = value.index("(")
            closing = value.rindex(")")
            if closing < opening or int(value[:opening].strip()) != pid:
                raise ValueError("pid")
            fields = value[closing + 1:].split()
            # fields[0] is field 3 (state); pgrp is field 5, starttime field 22.
            if len(fields) < 20 or len(fields[0]) != 1 or fields[0] not in "RSDZTtXxKWPI":
                raise ValueError("state or field count")
            pgid, ticks, threads = int(fields[2]), int(fields[19]), int(fields[17])
            if pgid < 0 or ticks < 0 or threads < 0:
                raise ValueError("pgid or starttime")
            if fields[0] in {"X", "x"} or (fields[0] == "Z" and threads <= 1):
                return None
            return pgid, ticks
        except (ValueError, IndexError) as exc:
            raise _unavailable("malformed Linux stat") from exc

    def identity(self, pid):
        try:
            entry = self._stat(pid)
        except PermissionError:
            return _uninspectable("linux", pid)
        if entry is None:
            return None
        pgid, ticks = entry
        return {"platform": "linux", "pid": pid, "pgid": pgid,
                "start": {"boot_id": self.boot_id, "ticks": ticks}}

    def group_members(self, pgid):
        try:
            with os.scandir(self.proc_root) as entries:
                members = []
                for entry in entries:
                    if entry.name.isascii() and entry.name.isdecimal():
                        pid = int(entry.name)
                        # Membership is stat field 5, independently of identity detail.
                        listed = self._stat(pid)
                        if listed is None or listed[0] != pgid:
                            continue
                        try:
                            member = self.identity(pid)
                        except PermissionError:
                            member = _uninspectable("linux", pid, pgid)
                        if member is not None and member.get("inspectable") is False:
                            member = _uninspectable("linux", pid, pgid)
                        if member is not None and member["pgid"] == pgid:
                            members.append(member)
            return sorted(members, key=lambda item: item["pid"])
        except OSError as exc:
            raise _unavailable("unreadable proc root") from exc


_backend = None


def _make_backend(platform_tag, *, proc_root="/proc"):
    if platform_tag == "darwin":
        return MacOSBackend()
    if platform_tag == "linux":
        return LinuxBackend(proc_root)
    raise _unavailable("unsupported platform")


def _native():
    global _backend
    if _backend is None:
        _backend = _make_backend(sys.platform)
    return _backend


def identity(pid):
    if pid is None or (type(pid) is int and pid <= 0):
        return None
    if type(pid) is not int:
        raise _unavailable("invalid pid")
    try:
        return _native().identity(pid)
    except PermissionError:
        return _uninspectable(sys.platform, pid)


def same_process(pid, recorded_identity):
    # Legacy start strings and null identities are explicitly unconfirmed.
    if not isinstance(recorded_identity, dict):
        return False
    current = identity(pid)
    return current is not None and recognized([current], [recorded_identity])


def group_members(pgid):
    if type(pgid) is not int or pgid < 0:
        raise _unavailable("invalid pgid")
    return _native().group_members(pgid)


def group_gone(pgid):
    return not group_members(pgid)


def terminate_group(pgid, expected, grace_seconds, kill_seconds, *, owned_child=None):
    """Signal only a recognized, separate group. Zombies do not require reaping here."""
    _native()  # Unsupported systems fail closed before using POSIX signalling.
    if type(pgid) is not int or pgid <= 1 or pgid == os.getpgrp():
        raise ProcessControlError("process_group_refused")
    for window in (grace_seconds, kill_seconds):
        if isinstance(window, bool) or not isinstance(window, (int, float)) or not math.isfinite(window) or window < 0:
            raise ValueError("invalid termination window")
    started = time.monotonic()
    result = {"signals": [], "group_gone": False, "elapsed_seconds": 0.0}
    members = group_members(pgid)
    recorded = [expected] if isinstance(expected, dict) else list(expected or [])
    if members and not recognized(members, recorded) and not _owns_child_group(owned_child, pgid):
        raise ProcessControlError("process_group_refused")
    for sig, window in ((signal.SIGTERM, grace_seconds), (signal.SIGKILL, kill_seconds)):
        if not members:
            break
        try:
            os.killpg(pgid, sig)
            result["signals"].append(int(sig))
        except ProcessLookupError:
            members = group_members(pgid)
            if members:
                raise ProcessControlError("process_group_not_gone", result) from None
            break
        except PermissionError:
            # macOS returns EPERM for a zombie-only group; inspection decides.
            members = group_members(pgid)
            if members:
                raise ProcessControlError("process_group_not_gone", result) from None
            break
        deadline = time.monotonic() + window
        while True:
            members = group_members(pgid)
            if not members or time.monotonic() >= deadline:
                break
            time.sleep(min(0.02, max(0, deadline - time.monotonic())))
    result.update(group_gone=not members, elapsed_seconds=time.monotonic() - started)
    if members:
        raise ProcessControlError("process_group_not_gone", result)
    return result
