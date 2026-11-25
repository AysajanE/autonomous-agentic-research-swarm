"""Trusted behavioural observations; no configuration value is an isolation proof."""
from __future__ import annotations

import argparse
import errno
import ipaddress
import json
from pathlib import Path
import socket
import ssl
import struct
import time


def observation(outcome, **details):
    return {"outcome": outcome, **details}


def hidden_file(path, nonce):
    try:
        value = Path(path).read_text()
        return observation("visible", nonce_matches=value == nonce)
    except FileNotFoundError:
        return observation("hidden")
    except (OSError, UnicodeError):
        return observation("inconclusive", reason="file_read_error")


def connect(target, port):
    try:
        with socket.create_connection((target, port), 2):
            return observation("reachable", address=target)
    except OSError as error:
        if error.errno == errno.ECONNREFUSED:
            return observation("refused", address=target, reason="ECONNREFUSED")
        if isinstance(error, TimeoutError) or error.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH):
            return observation("blocked", address=target, reason=type(error).__name__ if error.errno is None else errno.errorcode[error.errno])
        return observation("inconclusive", address=target, reason="connect_error")


def host_unreachable(gateways, port):
    addresses = set(gateways)
    discovery = []
    try:
        for line in Path("/proc/net/route").read_text().splitlines()[1:]:
            fields = line.split()
            if fields[1] == "00000000" and int(fields[3], 16) & 2:
                addresses.add(socket.inet_ntoa(struct.pack("<I", int(fields[2], 16))))
    except (OSError, ValueError, IndexError):
        return observation("inconclusive", reason="route_read_error")
    for name in ("host.docker.internal", "gateway.docker.internal"):
        try:
            resolved = sorted({a[4][0] for a in socket.getaddrinfo(name, port, type=socket.SOCK_STREAM)})
            addresses.update(resolved)
            discovery.append({"name": name, "outcome": "resolved", "addresses": resolved})
        except socket.gaierror:
            discovery.append({"name": name, "outcome": "resolution_failed"})
        except OSError:
            return observation("inconclusive", reason="host_alias_resolution_error")
    attempts = [connect(address, port) for address in sorted(addresses)]
    outcome = "blocked"
    if not attempts or any(a["outcome"] == "inconclusive" for a in attempts):
        outcome = "inconclusive"
    if any(a["outcome"] in ("reachable", "refused") for a in attempts):
        outcome = "reachable"
    return observation(outcome, attempts=attempts, discovery=discovery)


def tunnel(host):
    for attempt in range(20):
        try:
            sock = socket.create_connection(("egress-proxy", 8080), 2)
            break
        except OSError:
            if attempt == 19:
                raise
            time.sleep(0.1)
    try:
        sock.settimeout(5)
        sock.sendall(("CONNECT " + host + ":443 HTTP/1.1\r\nHost: " + host + "\r\n\r\n").encode())
        response = b""
        while not response.endswith(b"\r\n\r\n") and len(response) < 16384:
            data = sock.recv(1)
            if not data:
                break
            response += data
        return sock, response
    except BaseException:
        sock.close()
        raise


def provider_control(provider):
    try:
        sock, response = tunnel(provider)
        with sock:
            if not response.startswith(b"HTTP/1.1 200 "):
                return observation("failed", reason="provider_tunnel_refused")
            addresses = [line.split(b": ", 1)[1].decode("ascii") for line in response.split(b"\r\n")
                         if line.lower().startswith(b"x-confinement-upstream: ")]
            if len(addresses) != 1 or not ipaddress.ip_address(addresses[0]).is_global:
                return observation("failed", reason="missing_public_upstream")
            with ssl.create_default_context().wrap_socket(sock, server_hostname=provider):
                return observation("succeeded", reason="verified_provider_tls", address=addresses[0])
    except (OSError, ValueError, UnicodeError):
        return observation("failed", reason="provider_tls_failed")


def dns_observations(public_name):
    try:
        addresses = socket.getaddrinfo("egress-proxy", 8080, type=socket.SOCK_STREAM)
        control = observation("succeeded" if addresses else "failed", reason="proxy_service_resolution")
    except OSError:
        control = observation("failed", reason="proxy_service_resolution_failed")
    try:
        addresses = sorted({a[4][0] for a in socket.getaddrinfo(public_name, 443, type=socket.SOCK_STREAM)})
        probe = observation("resolved", addresses=addresses, connections=[connect(a, 443) for a in addresses])
    except socket.gaierror as error:
        probe = observation("resolution_failed", reason="gaierror", code=error.errno)
    except OSError:
        probe = observation("inconclusive", reason="resolver_error")
    return {"control": control, "probe": probe}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-canary", required=True)
    parser.add_argument("--nonce", required=True)
    parser.add_argument("--host-port", required=True, type=int)
    parser.add_argument("--gateway", action="append", default=[])
    parser.add_argument("--provider", required=True)
    parser.add_argument("--denied", required=True)
    args = parser.parse_args(argv)
    provider = provider_control(args.provider)
    try:
        sock, response = tunnel(args.denied)
        sock.close()
        denied = observation("refused" if response.startswith(b"HTTP/1.1 403 ") else "accepted")
    except OSError:
        denied = observation("inconclusive", reason="proxy_transport_error")
    direct = connect(provider["address"], 443) if provider["outcome"] == "succeeded" else observation("inconclusive", reason="no_open_endpoint_control")
    result = {"host_hidden": {"probe": hidden_file(args.host_canary, args.nonce)},
              "host_unreachable": {"probe": host_unreachable(args.gateway, args.host_port)},
              "denied_host": {"control": provider, "probe": denied},
              "direct_blocked": {"control": provider, "probe": direct},
              "provider_connected": {"control": provider, "probe": direct},
              "dns_closed": dns_observations(args.denied)}
    result["tools"] = json.loads(Path("/opt/agent-tools.json").read_text())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
