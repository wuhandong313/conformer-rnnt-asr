"""Local dashboard and optional, client-certificate protected read-only relay."""

import argparse
import http.client
import ipaddress
import json
import os
import selectors
import signal
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BYTES = 1024 * 1024


class Feed:
    """Share one JSON-lines reader across tabs. Let it go idle after the last viewer."""

    def __init__(self, command):
        self.command = command
        self.lock = threading.Lock()
        self.reader = None
        self.latest = None
        self.received = self.requested = 0.0

    def read(self):
        with self.lock:
            now = self.requested = time.monotonic()
            if self.reader is None or not self.reader.is_alive():
                self.reader = threading.Thread(target=self.follow, daemon=True)
                self.reader.start()
            return dict(snapshot=self.latest, age=round(now - self.received, 1) if self.latest else None)

    def follow(self):
        while time.monotonic() - self.requested < 100:
            try:
                with subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, start_new_session=True) as proc:
                    try:
                        with selectors.DefaultSelector() as selector:
                            selector.register(proc.stdout, selectors.EVENT_READ)
                            while time.monotonic() - self.requested < 100 and selector.select(timeout=45):
                                line = proc.stdout.readline(MAX_BYTES + 1)
                                if not line or len(line) > MAX_BYTES:
                                    break
                                snapshot = json.loads(line)
                                if not isinstance(snapshot, dict) or not isinstance(snapshot.get("runs"), list):
                                    break
                                with self.lock:
                                    self.latest, self.received = snapshot, time.monotonic()
                    finally:
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGTERM)
                            try:
                                proc.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            time.sleep(5)


def tls_context(directory, server):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(str(directory / "identity.crt"), str(directory / "identity.key"))
    context.load_verify_locations(cafile=str(directory / "peer.crt"))
    context.verify_mode = ssl.CERT_REQUIRED
    return context


class RemoteFeed:
    def __init__(self, host, port, identity):
        self.host, self.port = host, port
        self.context = tls_context(identity, False)

    def read(self):
        connection = http.client.HTTPSConnection(self.host, self.port, context=self.context, timeout=7)
        try:
            connection.request("GET", "/api/status")
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError("Upstream unavailable")
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("Invalid response size")
            return json.loads(data)
        finally:
            connection.close()


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address, feed, peer=None, tls=None):
        self.feed, self.peer, self.tls = feed, peer, tls
        super().__init__(address, Handler)

    def get_request(self):
        stream, addr = super().get_request()
        stream.settimeout(10)
        try:
            if self.tls:
                if addr[0] != self.peer:
                    raise ConnectionRefusedError()
                stream = self.tls.wrap_socket(stream, server_side=True)
            return stream, addr
        except OSError:
            stream.close()
            raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_content(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.server.tls:
            port = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self.send_error(403)
            if self.path == "/":
                page = Path(__file__).with_name("index.html").read_bytes()
                return self.send_content(page, "text/html")
        if self.path != "/api/status":
            return self.send_error(404)
        try:
            data = self.server.feed.read()
            self.send_content(json.dumps(data, allow_nan=False).encode(), "application/json")
        except (OSError, ValueError, http.client.HTTPException):
            self.send_content(b'{"error":"unavailable"}', "application/json", 503)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--upstream", type=ipaddress.IPv4Address)
    parser.add_argument("--upstream-port", type=int, default=48876)
    parser.add_argument("--publish", type=ipaddress.IPv4Address)
    parser.add_argument("--peer", type=ipaddress.IPv4Address)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if bool(args.upstream) == bool(command):
        parser.error("Choose one upstream or a fixed collector command after --")
    if (args.upstream or args.publish) and not args.identity:
        parser.error("Network mode requires both endpoint certificates")
    if args.publish and (not command or not args.peer or not args.publish.is_private or args.publish.is_unspecified):
        parser.error("Publishing requires a private bind address, a client IP and a fixed command")
    if args.upstream:
        feed = RemoteFeed(str(args.upstream), args.upstream_port, args.identity)
    else:
        feed = Feed(command)
    tls = tls_context(args.identity, True) if args.publish else None
    address = (str(args.publish) if tls else "127.0.0.1", args.port)
    with DashboardServer(address, feed, str(args.peer), tls) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
