import http.server
import threading

from arena import atr_relay

RATE = (b'{"error":{"message":"Rate limit reached for gpt-6.1-sol on tokens per min (TPM). Please try again in 19ms.",'
        b'"type":"tokens","code":"rate_limit_exceeded"}}')


def upstream(answers):
    calls = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.rfile.read(int(self.headers['Content-Length'])))
            status, body = answers[min(len(calls), len(answers)) - 1]
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, calls


def test_transient_rate_limit_is_retried_until_success():
    server, calls = upstream([(429, RATE), (429, RATE), (200, b'{"ok": true}')])
    events, waits = [], []
    status, _, _, body = atr_relay.forward(server.server_address[1], 'POST', '/v1/responses', [('Content-Length', '2')],
                                           b'{}', events.append, sleep=waits.append)
    assert (status, body) == (200, b'{"ok": true}')
    assert len(calls) == 3 and [e['event'] for e in events] == ['rate_limit_retry'] * 2 and waits == [1.0, 2.0]
    server.shutdown()


def test_quota_and_other_errors_are_returned_unchanged():
    quota = b'{"error":{"code":"insufficient_quota","message":"rate limit"}}'
    balance = b'{"error":{"type":"rate_limit_error","message":"Insufficient balance"}}'
    for answer in ((429, quota), (429, balance), (429, b'not json: rate_limit_error'), (500, b'{"error":"boom"}')):
        server, calls = upstream([answer])
        status, _, _, body = atr_relay.forward(server.server_address[1], 'POST', '/v1/responses', [], b'{}', lambda e: None,
                                               sleep=lambda s: None)
        assert (status, body) == answer and len(calls) == 1
        server.shutdown()


def test_platform_and_provider_concurrency_limits_share_the_bounded_retry():
    platform = b'{"error":{"type":"PlatformRateLimitReached","code":"1010"}}'
    provider = (b'{"error":{"message":"Too many requests. Your current concurrency is 17, which exceeds your '
                b'concurrency limit of 9 based on your remaining balance.","type":"rate_limit_error"}}')
    server, calls = upstream([(429, platform), (429, provider), (200, b'ok')])
    events, waits = [], []
    try:
        status, _, _, body = atr_relay.forward(server.server_address[1], 'POST', '/v1/responses', [], b'{}',
                                               events.append, sleep=waits.append)
        assert (status, body) == (200, b'ok')
        assert calls == [b'{}'] * 3 and waits == [1, 2]
        assert [e['status'] for e in events] == [429, 429]
    finally:
        server.shutdown()


def test_suggested_wait_parses_ms_and_seconds():
    assert atr_relay.suggested_wait(b'Please try again in 19ms.') == 0.019
    assert atr_relay.suggested_wait(b'Please try again in 2.5s.') == 2.5
    assert atr_relay.suggested_wait(b'no hint') == 1.0


ZHIPU_LIMIT = ('event: response.failed\ndata: {"response":{"created_at":0,"error":{"code":"rate_limit_exceeded","message":'
               '"\u60a8\u7684\u8d26\u6237\u5df2\u8fbe\u5230\u901f\u7387\u9650\u5236"},"id":"resp_1","output":[],"status":"failed"},'
               '"type":"response.failed"}\n\nevent: error\ndata: {"code":"rate_limit_exceeded","type":"error"}\n\n').encode()


def test_rate_limit_inside_an_empty_200_stream_is_retried():
    server, calls = upstream([(200, ZHIPU_LIMIT), (200, b'event: response.completed\ndata: {}\n\n')])
    events = []
    status, _, _, body = atr_relay.forward(server.server_address[1], 'POST', '/api/v1/responses', [], b'{}', events.append,
                                           sleep=lambda s: None)
    assert status == 200 and body.startswith(b'event: response.completed') and len(calls) == 2
    assert [e['event'] for e in events] == ['rate_limit_retry']
    server.shutdown()


def test_answers_that_only_mention_rate_limits_are_not_retried():
    text = (b'event: response.output_text.delta\ndata: {"delta":"handle \\"code\\":\\"rate_limit_exceeded\\""}\n\n'
            b'event: response.completed\ndata: {"response":{"output":[{"type":"message"}]}}\n\n')
    failed_with_output = ZHIPU_LIMIT.replace(b'"output":[]', b'"output":[{"type":"message"}]')
    for answer in ((200, text), (200, failed_with_output)):
        server, calls = upstream([answer])
        status, _, _, body = atr_relay.forward(server.server_address[1], 'POST', '/api/v1/responses', [], b'{}',
                                               lambda e: None, sleep=lambda s: None)
        assert (status, body) == answer and len(calls) == 1
        server.shutdown()


def test_gateway_error_pages_are_retried():
    page = b'<html>\r\n<head><title>504 Gateway Time-out</title></head></html>'
    server, calls = upstream([(504, page), (502, page.replace(b'504 Gateway Time-out', b'502 Bad Gateway')), (200, b'{"ok": true}')])
    status, _, _, body = atr_relay.forward(server.server_address[1], 'POST', '/api/v1/responses', [], b'{}', lambda e: None,
                                           sleep=lambda s: None)
    assert (status, body) == (200, b'{"ok": true}') and len(calls) == 3
    server.shutdown()


def test_no_available_channel_is_retried():
    busy = (b'{"error":{"message":"No available channel for model glm-5.4 under group  (distributor)","type":'
            b'"new_api_error","param":"","code":"model_not_found"}}')
    server, calls = upstream([(503, busy), (200, b'{"ok": true}')])
    status, _, _, body = atr_relay.forward(server.server_address[1], 'POST', '/v1/messages', [], b'{}', lambda e: None,
                                           sleep=lambda s: None)
    assert (status, body) == (200, b'{"ok": true}') and len(calls) == 2
    server.shutdown()
