"""Host-side relay from a development container's socket to `atr serve`, retrying upstream rate limits.

The container's ATR client transport sends one non-streaming request per connection (Content-Length body) and waits
for the whole response. This relay forwards each request to atr serve; when the upstream answers 429 for a transient
rate limit (organisation-wide tokens or requests per minute), AI Hub's 1011 (no available upstream account), a
rate limit reported inside an otherwise empty 200 stream, or a gateway's 502/503/504 page, it waits and sends the same
request again, with backoff,
for at most RETRY_BUDGET seconds, instead of handing the 429 to the agent's client (whose own retries do not reach the
upstream through this chain). Any other answer, including quota exhaustion, is returned unchanged. Retries are logged.

Usage: python -m arena.atr_relay SOCKET PORT LOG
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import sys
import threading
import time

RETRY_BUDGET = 900.0
# "credit balance is too low": the model gateway's bound upstream account ran dry; ATR rotates the affinity id and
# answers 429, and a later request lands on another account (an opus attempt exited on it, 2026-11-17).
# AI Hub 1010 (HTTP 429, PlatformRateLimitReached) uses the same type for RPM/TPM regardless of message language.
TRANSIENT = (b'rate_limit_exceeded', b'Rate limit reached', b'rate limit', b'credit balance is too low',
             b'PlatformRateLimitReached')
# AI Hub 1011 (HTTP 500, PlatformNoAvailableAccount): no upstream account was free for the model at that moment; the
# gateway's retry policy marks it retryable (list_retry_policies; glm-5.4 failed most requests this way, 2026-11-28).
NO_ACCOUNT = b'PlatformNoAvailableAccount'
# zhipu's Responses passthrough on AI Hub reports its account rate limit inside a 200 stream: a lone response.failed
# with no output and code rate_limit_exceeded (glm-5.4 single attempts of 2026-11-30, up to 53% of the requests);
# such an answer carries nothing for the agent, so it is retried like a 429
FAILED_STREAM = b'event: response.failed'
IN_STREAM = (b'"code":"rate_limit_exceeded"', b'"code":"1011"', NO_ACCOUNT)
# a gateway's own error page (nginx 502 / 504 in front of the model service, glm-5.4 iterative 2026-11-30)
GATEWAY = (502, 503, 504)
# a new-api gateway with no upstream channel free for the model at that moment (the apihy channel's 503 JSON,
# "No available channel for model glm-5.4 under group ...", glm-5.4 iterative 2026-12-02): retryable like AI Hub's 1011
NO_CHANNEL = b'No available channel for model'
HOP = {'connection', 'keep-alive', 'transfer-encoding', 'content-length', 'proxy-connection', 'te', 'trailer', 'upgrade'}


def transient(status: int, body: bytes) -> bool:
    if status >= 400 and NO_ACCOUNT in body:
        return True
    if (status == 200 and body.startswith(FAILED_STREAM) and b'"output":[]' in body and len(body) < 16384
            and any(m in body for m in IN_STREAM)):
        return True
    if status in GATEWAY and (body.lstrip()[:5].lower() == b'<html' or NO_CHANNEL in body):
        return True
    if status != 429 or b'insufficient_quota' in body:
        return False
    if any(m in body for m in TRANSIENT):
        return True
    # DeepSeek's concurrent-request ceiling can drop while a request is in flight. Only retry that specific
    # condition, not every rate_limit_error (a permanent balance/account error must reach the client).
    if b'rate_limit_error' not in body:
        return False
    try:
        payload = json.loads(body)
    except ValueError:
        return False
    error = payload.get('error') if isinstance(payload, dict) else None
    return (isinstance(error, dict) and error.get('type') == 'rate_limit_error'
            and 'exceeds your concurrency limit' in str(error.get('message', '')).lower())


def suggested_wait(body: bytes) -> float:
    match = re.search(rb'try again in ([0-9.]+)\s*(ms|s)', body)
    if not match:
        return 1.0
    value = float(match.group(1))
    return value / 1000 if match.group(2) == b'ms' else value


def read_request(stream) -> tuple[str, str, list[tuple[str, str]], bytes] | None:
    line = stream.readline(65537)
    if not line:
        return None
    method, path, _ = line.decode('latin-1').rstrip('\r\n').split(' ', 2)
    headers = []
    while True:
        raw = stream.readline(65537)
        if raw in (b'\r\n', b'\n', b''):
            break
        name, _, value = raw.decode('latin-1').partition(':')
        headers.append((name.strip(), value.strip()))
    length = int(next((v for n, v in headers if n.lower() == 'content-length'), '0'))
    return method, path, headers, stream.read(length) if length else b''


def forward(port: int, method: str, path: str, headers, body: bytes, log, sleep=time.sleep) -> tuple[int, str, list, bytes]:
    started, attempt = time.monotonic(), 0
    while True:
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=None)
        connection.request(method, path, body=body, headers={n: v for n, v in headers if n.lower() not in HOP | {'host'}})
        response = connection.getresponse()
        data = response.read()
        result = (response.status, response.reason, response.getheaders(), data)
        connection.close()
        if not transient(response.status, data):
            return result
        attempt += 1
        wait = min(30.0, max(1.0, suggested_wait(data)) * 2 ** min(attempt - 1, 5))
        if time.monotonic() - started + wait > RETRY_BUDGET:
            log({'event': 'rate_limit_gave_up', 'attempts': attempt, 'waited_s': round(time.monotonic() - started, 1)})
            return result
        log({'event': 'rate_limit_retry', 'attempt': attempt, 'wait_s': wait, 'status': response.status})
        sleep(wait)


def serve(sock: socket.socket, port: int, log) -> None:
    try:
        stream = sock.makefile('rb')
        request = read_request(stream)
        if request is None:
            return
        status, reason, headers, data = forward(port, *request, log)
        head = [f'HTTP/1.1 {status} {reason}'] + [f'{n}: {v}' for n, v in headers if n.lower() not in HOP]
        head += [f'Content-Length: {len(data)}', 'Connection: close']
        sock.sendall(('\r\n'.join(head) + '\r\n\r\n').encode('latin-1') + data)
    except (OSError, ValueError, http.client.HTTPException) as error:
        log({'event': 'relay_error', 'error': f'{type(error).__name__}: {error}'})
    finally:
        sock.close()


def main() -> None:
    path, port, log_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    lock = threading.Lock()

    def log(event: dict) -> None:
        with lock, open(log_path, 'a') as stream:
            stream.write(json.dumps({'time': time.time(), **event}) + '\n')

    server = socket.socket(socket.AF_UNIX)
    server.bind(path)
    os.chmod(path, 0o666)
    server.listen(64)
    while True:
        client, _ = server.accept()
        threading.Thread(target=serve, args=(client, port, log), daemon=True).start()


if __name__ == '__main__':
    main()
