# Native process control

`scripts/process_control.py` uses Python 3.11's standard library. It never starts
an inspection subprocess. macOS uses `libproc` through `ctypes`; Linux reads a
caller-selectable `/proc` root. Linux has been exercised against fixture trees on
macOS, **not on a live Linux system in this lane**.

`identity(pid)` returns null for a missing process or non-executing zombie, otherwise
a JSON object. `platform`, `pid`, `pgid` and every field of `start` participate in equality:

- macOS: `{"platform":"darwin","pid":123,"pgid":123,"start":{"seconds":1234567890,"microseconds":123456}}`
- Linux: `{"platform":"linux","pid":123,"pgid":123,"start":{"boot_id":"4ead5678-1234-4567-8123-abcdefabcdef","ticks":12345}}`

`same_process(pid, recorded_identity)` compares the full current identity. Null
identities and legacy text start stamps never match. The microsecond start stamp
or boot ID plus start ticks distinguishes process generations without parsing a
locale-sensitive command's output. `group_members(pgid)` returns live identities
sorted by PID; `group_gone(pgid)` means that list is empty. Zombies cannot execute
and do not count, whether or not their parent has reaped them. Linux state `Z`
counts as dead only with `num_threads <= 1`; a zombie leader with other threads
still counts as live.

`terminate_group(pgid, expected, grace_seconds, kill_seconds, owned_child=None)`
takes an identity or a list of previously observed identities. It refuses IDs at most 1, the
caller's own group, and a live group with no matching expected member, with
`process_group_refused`. A matching direct-child handle, still waitable by this
parent and unreaped, also authorises its group; an arbitrary or reaped handle
does not. An already empty group succeeds without a signal. It
sends TERM, inspects until the grace deadline, then sends KILL if necessary and
inspects until the second deadline. The return object has integer `signals`,
boolean `group_gone`, and monotonic `elapsed_seconds`. At the final deadline,
remaining live members raise `process_group_not_gone` with this result as detail.
ESRCH or EPERM means gone only when the group listing confirms there are no live
members. Either error with listed live members raises stable `process_group_not_gone`.
Permission failures never escape as raw exceptions. Poll waits are at
most 20 ms. Deadlines bound retries; an OS call or process descheduling can itself
consume time beyond a deadline.

macOS initialization verifies the real `proc_pidinfo(PROC_PIDTBSDINFO)` return
size and the caller's PID, parent and process group against `os`. Every subsequent
info call checks its size, PID and stamp fields. The ABI is never used before
that self-check. Group enumeration uses `proc_listpgrppids`' PID count (not bytes),
independently of `proc_pidinfo` detail access. Initialization also verifies that
the caller's group listing includes the caller, checking the integer PID layout.
Full buffers retry up to 262144 slots; exceeding that bound fails closed.
Unsupported platforms, absent libraries, an invalid ABI or unreadable/malformed
inspection data raise `process_inspection_unavailable`.

`LinuxBackend(proc_root)` reads the boot ID once at initialization. Each `stat`
read is capped at 64 KiB and splits at the last `)`, preserving command names with
spaces and parentheses. Relative to the remaining fields, state is index 0,
process group index 2, thread count index 17, and start ticks index 19 (kernel
fields 3, 5, 20 and 22). Group listing scans `/proc/*/stat` field 5 before reading
identity details. Denied detail access cannot remove a listed member. If even
the membership field is unreadable, inspection fails closed, never reporting an
empty group.
Command names may contain arbitrary bytes; decoding preserves them without
interpreting them. Kernel threads with group zero do not poison other group
queries. Missing processes are absent; malformed membership entries fail inspection
rather than making a group appear gone.

## Decision record

The operating system is the authority on group membership, not the supervisor's
permission to inspect details (owner items 1, 5 and 9). macOS uses
`proc_listpgrppids`; Linux uses `/proc/*/stat` field 5. A detail `EPERM`/`EACCES`
produces a live marker with `inspectable: false`, `start: null`, and the listed
PID/group (group null for an isolated identity read). It never matches a recorded
identity, including an identical marker. `group_gone` remains false while such a
member is listed. A recognised member or an unreaped child handle permits
`killpg` for the whole group despite any unreadable members. A denied signal with
remaining members becomes `process_group_not_gone`; a remaining inspection
permission failure becomes `process_inspection_unavailable` at the session boundary
and the CLI prints JSON with nonzero exit.

The permission stand-in test denies the native detail read for a member of a
real group while leaving the OS group listing intact. It proves the marker,
nonempty membership and whole-group cleanup. Linux fixtures independently deny
identity reads while membership remains readable. The host regression starts
setuid `/usr/bin/top -l 0` with unread output pipes, asserts it is listed with
unreadable details, then kills and confirms the group empty. Only an execution
refusal with `CODEX_SANDBOX` set permits a printed skip; it was refused in this
sandbox. Credential-changing host evidence therefore still needs the owner's
host run; live Linux evidence is outside this lane.

Owner item 5 also requires retaining the leader's PID until group cleanup.
`child_exit` uses `waitid(P_PID, WEXITED | WNOWAIT)`, adding `WNOHANG` for polling.
On macOS Python omits `os.waitid`, so libc `waitid` uses the SDK `siginfo_t` layout
and validates the returned child PID, SIGCHLD and exit-status code on every exit.
The waiter observes but does not reap. After group cleanup the caller reaps.
Without a still-waitable child, only recognised recorded members authorise
termination. A reaped leader cannot authorise adopting unrecognised members.

Owner item 6 fixes the Linux multithreaded zombie rule described above; its
fixture with state `Z` and three threads must remain live.

`tests/test_m10_process_control.py` exercises identities and stale stamps, owned
children and grandchildren, zombies before/after reaping, cooperative termination,
escalation, already-empty groups, all three refusals, signal races, final failure,
the real macOS size self-check, missing libraries, unsupported platforms and Linux
fixture parsing/failures. Process tests wait for readiness conditions with a
60-second deadline and independent 180-second child alarms. Cleanup reaps direct
children and asserts every owned group and PID has no executing member.
