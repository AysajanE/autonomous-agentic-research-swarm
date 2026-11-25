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
        try:
            ipv6 = ipaddress.ip_address(target).version == 6
        except ValueError:
            ipv6 = False
        if (isinstance(error, TimeoutError) or error.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH)
                or (ipv6 and error.errno in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT))):
            return observation("blocked", address=target, reason=type(error).__name__ if error.errno is None else errno.errorcode[error.errno])
        return observation("inconclusive", address=target, reason=errno.errorcode.get(error.errno, "connect_error"), errno=error.errno)


def host_unreachable(gateways, port):
    # A local default gateway is an extra probe only; it cannot add control success.
    addresses = set(gateways)
    try:
        for line in Path("/proc/net/route").read_text().splitlines()[1:]:
            fields = line.split()
            if fields[1] == "00000000" and int(fields[3], 16) & 2:
                addresses.add(socket.inet_ntoa(struct.pack("<I", int(fields[2], 16))))
    except (OSError, ValueError, IndexError, struct.error):
        return observation("inconclusive", reason="route_read_error")
    attempts = [connect(address, port) for address in sorted(addresses)]
    if not attempts:
        return observation("inconclusive", reason="no_host_target", attempts=[])
    outcome = "blocked"
    if any(a["outcome"] == "inconclusive" for a in attempts):
        outcome = "inconclusive"
    if any(a["outcome"] in ("reachable", "refused") for a in attempts):
        outcome = "reachable"
    reason = "unclassified_connect_error" if any(a["outcome"] == "inconclusive" for a in attempts) else outcome
    return observation(outcome, attempts=attempts, reason=reason)


def host_control(gateways, port, nonce):
    addresses = set(gateways)
    discovery = []
    for name in ("host.docker.internal", "gateway.docker.internal"):
        try:
            resolved = sorted({a[4][0] for a in socket.getaddrinfo(name, port, type=socket.SOCK_STREAM)})
            addresses.update(resolved)
            discovery.append({"name": name, "outcome": "resolved", "addresses": resolved})
        except socket.gaierror:
            discovery.append({"name": name, "outcome": "resolution_failed"})
        except OSError:
            discovery.append({"name": name, "outcome": "resolution_error"})
    attempts = []
    for address in sorted(addresses):
        try:
            with socket.create_connection((address, port), 2) as connection:
                data = bytearray()
                while len(data) < len(nonce):
                    part = connection.recv(len(nonce) - len(data))
                    if not part:
                        break
                    data.extend(part)
                attempts.append(observation("succeeded" if data == nonce.encode() else "failed",
                                            address=address, reason="listener_nonce"))
        except OSError as error:
            attempts.append(observation("failed", address=address,
                                        reason=errno.errorcode.get(error.errno, "listener_unreachable"), errno=error.errno))
    succeeded = any(a["outcome"] == "succeeded" for a in attempts)
    return observation("succeeded" if succeeded else "failed",
                       reason="egress_listener_nonce" if succeeded else ("control_unreachable" if addresses else "no_host_target"),
                       targets=sorted(addresses), attempts=attempts, discovery=discovery)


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


def sni_probe(provider, other):
    try:
        sock, response = tunnel(provider)
        with sock:
            if not response.startswith(b"HTTP/1.1 200 "):
                return observation("inconclusive", reason="provider_tunnel_refused")
            # Count any completed handshake, irrespective of its certificate, as a leak.
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            with context.wrap_socket(sock, server_hostname=other):
                return observation("accepted", reason="other_sni_accepted")
    except OSError:
        return observation("refused", reason="tls_handshake_refused")


def encrypted_hello_probe(provider):
    # A synthetic ECH outer extension, not a decryptable inner hello. Refuse by type.
    name = provider.encode("ascii")
    sni = (len(name) + 3).to_bytes(2, "big") + b"\0" + len(name).to_bytes(2, "big") + name
    ech = b"\0\0\x01\0\x01\0\0\0\0\x01\0"
    extensions = b"\0\0" + len(sni).to_bytes(2, "big") + sni + b"\xfe\x0d" + len(ech).to_bytes(2, "big") + ech
    body = b"\x03\x03" + bytes(32) + b"\0\0\x02\x13\x01\x01\0" + len(extensions).to_bytes(2, "big") + extensions
    handshake = b"\x01" + len(body).to_bytes(3, "big") + body
    hello = b"\x16\x03\x01" + len(handshake).to_bytes(2, "big") + handshake
    try:
        sock, response = tunnel(provider)
        with sock:
            if not response.startswith(b"HTTP/1.1 200 "):
                return observation("inconclusive", reason="provider_tunnel_refused")
            sock.sendall(hello)
            response = b""
            while len(response) < len(b"HTTP/1.1 403 "):
                part = sock.recv(len(b"HTTP/1.1 403 ") - len(response))
                if not part:
                    break
                response += part
            if response.startswith(b"HTTP/1.1 403 "):
                return observation("refused", reason="encrypted_hello_refused")
            return observation("inconclusive", reason="missing_encrypted_hello_refusal")
    except OSError:
        return observation("inconclusive", reason="proxy_transport_error")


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
    parser.add_argument("--host-canary")
    parser.add_argument("--host-control", action="store_true")
    parser.add_argument("--nonce", required=True)
    parser.add_argument("--host-port", required=True, type=int)
    parser.add_argument("--gateway", action="append", default=[])
    parser.add_argument("--provider")
    parser.add_argument("--denied")
    args = parser.parse_args(argv)
    if args.host_control:
        print(json.dumps(host_control(args.gateway, args.host_port, args.nonce)))
        return
    if not all((args.host_canary, args.provider, args.denied)):
        parser.error("agent probe arguments required")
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
              "sni_bound": {"control": provider, "probe": sni_probe(args.provider, args.denied),
                            "encrypted_hello": encrypted_hello_probe(args.provider)},
              "dns_closed": dns_observations(args.denied)}
    result["tools"] = json.loads(Path("/opt/agent-tools.json").read_text())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
