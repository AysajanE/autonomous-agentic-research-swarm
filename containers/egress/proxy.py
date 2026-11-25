#!/usr/bin/env python3
"""CONNECT-only, exact-host allowlist proxy. No host configuration is loaded."""
from __future__ import annotations

import argparse
import ipaddress
import json
import re
import select
import socket
import socketserver
import sys
import threading
import time

SELECT_INTERVAL = 60


def hostname(value: str) -> str:
    """Accept ASCII DNS names, never literals, wildcards, credentials or URLs."""
    value = value.lower()
    if len(value) > 253 or re.fullmatch(r"[0-9.]+", value) or not re.fullmatch(
        r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+", value
    ):
        raise ValueError("invalid_hostname")
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return value
    raise ValueError("ip_literal")


def resolve_public(host: str, port: int) -> list[tuple]:
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    # A provider name must not turn the proxy into a route to host/private services.
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError("non_public_upstream")
    return addresses


def client_hello_name(record):
    """Read one complete TLS plaintext record, accepting only one ClientHello."""
    def invalid():
        raise ValueError("not_tls")

    if len(record) < 9 or record[0] != 22 or record[1:3] not in (b"\x03\x01", b"\x03\x02", b"\x03\x03"):
        invalid()
    size = int.from_bytes(record[3:5], "big")
    if not 4 <= size <= 16384 or len(record) != size + 5 or record[5] != 1 or int.from_bytes(record[6:9], "big") != size - 4:
        invalid()
    data, offset = record[9:], 0

    def take(size):
        nonlocal offset
        if offset + size > len(data):
            invalid()
        value = data[offset:offset + size]
        offset += size
        return value

    def vector(width):
        return take(int.from_bytes(take(width), "big"))

    if take(2) not in (b"\x03\x01", b"\x03\x02", b"\x03\x03"):
        invalid()
    take(32)  # random
    if len(vector(1)) > 32:
        invalid()
    ciphers = vector(2)
    if not ciphers or len(ciphers) % 2 or vector(1) != b"\x00":
        invalid()
    extensions = vector(2)
    if offset != len(data):
        invalid()
    data, offset = extensions, 0
    seen, name = set(), None
    while offset < len(data):
        kind = int.from_bytes(take(2), "big")
        value = vector(2)
        if kind in seen:
            invalid()
        seen.add(kind)
        # RFC 9849 ECH and the documented ESNI/ECH draft codepoints.
        if kind in (0xFE0D, 0xFFCE, 0xFF02, 0xFE08, 0xFE09, 0xFE0A, 0xFE0B, 0xFE0C):
            raise ValueError("encrypted_hello_refused")
        if kind == 0:
            # Exactly one DNS host_name, with both nested lengths exact.
            if len(value) < 6 or int.from_bytes(value[:2], "big") != len(value) - 2 or value[2] != 0 or int.from_bytes(value[3:5], "big") != len(value) - 5:
                invalid()
            try:
                name = hostname(value[5:].decode("ascii"))
            except (ValueError, UnicodeError):
                invalid()
    if name is None:
        invalid()
    return name


def first_record(connection):
    def read(size):
        data = bytearray()
        while len(data) < size:
            chunk = connection.recv(size - len(data))
            if not chunk:
                raise ValueError("not_tls")
            data.extend(chunk)
        return bytes(data)
    try:
        header = read(5)
        size = int.from_bytes(header[3:5], "big")
        if header[0] != 22 or not 4 <= size <= 16384:
            raise ValueError("not_tls")
        return header + read(size)
    except OSError:
        raise ValueError("not_tls") from None


class Proxy(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, allowlist, *, resolver=resolve_public, log=None):
        self.allowlist = frozenset(hostname(h) for h in allowlist)
        if not self.allowlist:
            raise ValueError("empty_allowlist")
        self.resolver = resolver
        self.log = log if log is not None else sys.stdout
        self.log_lock = threading.Lock()
        super().__init__(address, Handler)

    def decision(self, host, port, allowed, reason):
        with self.log_lock:
            self.log.write(json.dumps({"time": time.time(), "host": host, "port": port,
                                       "allowed": allowed, "reason": reason}) + "\n")
            self.log.flush()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(10)
        host, port, upstream = None, None, None
        logged = False
        try:
            header = bytearray()
            while b"\r\n\r\n" not in header:
                chunk = self.request.recv(1)
                if not chunk or len(header) >= 16384:
                    raise ValueError("invalid_request")
                header.extend(chunk)
            line = bytes(header).split(b"\r\n", 1)[0].decode("ascii")
            parts = line.split(" ")
            if len(parts) != 3 or parts[0] != "CONNECT" or parts[2] != "HTTP/1.1":
                raise ValueError("connect_required")
            authority = parts[1].split(":")
            if len(authority) != 2:
                raise ValueError("invalid_target")
            host = hostname(authority[0])
            if authority[1] != "443":
                raise ValueError("port_not_allowed")
            port = 443
            if host not in self.server.allowlist:
                raise ValueError("not_allowlisted")
            for family, kind, protocol, _, address in self.server.resolver(host, port):
                candidate = socket.socket(family, kind, protocol)
                candidate.settimeout(10)
                try:
                    candidate.connect(address)
                    upstream = candidate
                    break
                except OSError:
                    candidate.close()
            if upstream is None:
                raise ValueError("upstream_unreachable")
            address = upstream.getpeername()[0]
            self.request.sendall(("HTTP/1.1 200 Connection Established\r\nX-Confinement-Upstream: " + address + "\r\n\r\n").encode("ascii"))
            hello = first_record(self.request)
            if client_hello_name(hello) != host:
                raise ValueError("sni_mismatch")
            self.server.decision(host, port, True, "connected")
            logged = True
            upstream.sendall(hello)
            upstream.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self.request.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            upstream.settimeout(30)
            self.request.settimeout(30)
            while True:
                readable, _, _ = select.select([self.request, upstream], [], [], SELECT_INTERVAL)
                if not readable:
                    continue
                for source in readable:
                    data = source.recv(65536)
                    if not data:
                        return
                    (upstream if source is self.request else self.request).sendall(data)
        except (OSError, ValueError, UnicodeError) as error:
            if not logged:
                # Fixed reasons only: malformed request bytes may contain credentials.
                reasons = {"not_allowlisted", "invalid_request", "connect_required", "invalid_target",
                           "invalid_hostname", "ip_literal", "port_not_allowed", "non_public_upstream",
                           "upstream_unreachable", "sni_mismatch", "not_tls", "encrypted_hello_refused"}
                reason = str(error) if isinstance(error, ValueError) and str(error) in reasons else "transport_error"
                self.server.decision(host, port, False, reason)
                try:
                    self.request.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                except OSError:
                    pass
        finally:
            if upstream is not None:
                upstream.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow", action="append", required=True)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    try:
        with Proxy(("0.0.0.0", args.port), args.allow) as server:
            server.serve_forever()
    except (ValueError, OSError):
        print('{"error":"proxy_start_failed"}', file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
