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
            self.server.decision(host, port, True, "connected")
            logged = True
            address = upstream.getpeername()[0]
            self.request.sendall(("HTTP/1.1 200 Connection Established\r\nX-Confinement-Upstream: " + address + "\r\n\r\n").encode("ascii"))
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
                           "upstream_unreachable"}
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
