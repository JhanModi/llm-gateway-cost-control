"""Happy-path behaviour of the gateway, against fake provider a."""

from __future__ import annotations

import socket
import uuid
from urllib.parse import urlparse

from helpers import assert_gateway_headers, chat_body


def test_valid_request_returns_openai_shape_and_headers(client):
    resp = client.post("/v1/chat/completions", json=chat_body("What is 2+2?"))

    assert resp.status_code == 200, resp.text
    assert_gateway_headers(resp, provider="a")
    assert resp.headers["x-gateway-attempts"] == "a:200"

    data = resp.json()
    assert data["object"] == "chat.completion"
    assert isinstance(data["id"], str) and data["id"]
    assert isinstance(data["created"], int)
    assert data["model"] == "model-a"

    choice = data["choices"][0]
    assert choice["index"] == 0
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["role"] == "assistant"
    assert "What is 2+2?" in choice["message"]["content"]

    usage = data["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_reply_is_deterministic(client):
    a = client.post("/v1/chat/completions", json=chat_body("same input")).json()
    b = client.post("/v1/chat/completions", json=chat_body("same input")).json()
    assert a["choices"] == b["choices"]
    assert a["usage"] == b["usage"]


def test_forwards_provider_model_and_key(client, fake_a):
    resp = client.post("/v1/chat/completions", json=chat_body(temperature=0.2))
    assert resp.status_code == 200, resp.text

    forwarded = fake_a.last_request()
    assert forwarded["body"]["model"] == "model-a"  # client's model is overridden
    assert forwarded["body"]["temperature"] == 0.2
    assert forwarded["headers"]["authorization"] == "Bearer key-a"


def test_provider_without_key_sends_no_auth_header(client, fake_a, fake_b):
    fake_a.configure(fail_status=503)
    resp = client.post("/v1/chat/completions", json=chat_body())
    assert resp.headers["x-gateway-provider"] == "b"
    assert "authorization" not in fake_b.last_request()["headers"]


def test_allowlisted_params_are_forwarded_unchanged(client, fake_a):
    params = {
        "top_p": 0.9,
        "stop": ["\n\n", "END"],
        "seed": 42,
        "presence_penalty": 0.5,
        "frequency_penalty": -0.5,
        "user": "user-123",
    }
    resp = client.post("/v1/chat/completions", json=chat_body(**params))
    assert resp.status_code == 200, resp.text

    body = fake_a.last_request()["body"]
    for name, value in params.items():
        assert body[name] == value, name


def test_unknown_params_are_not_forwarded_and_are_logged(client, gateway, fake_a):
    rid = f"ignored-{uuid.uuid4()}"
    resp = client.post(
        "/v1/chat/completions",
        json=chat_body(logit_bias={"50256": -100}, mystery_flag=True),
        headers={"x-request-id": rid},
    )
    assert resp.status_code == 200, resp.text

    body = fake_a.last_request()["body"]
    assert "logit_bias" not in body
    assert "mystery_flag" not in body
    assert gateway.request_log(rid)["ignored_params"] == ["logit_bias", "mystery_flag"]


def test_log_line_has_required_fields(client, gateway):
    rid = f"log-{uuid.uuid4()}"
    resp = client.post("/v1/chat/completions", json=chat_body(), headers={"x-request-id": rid})
    assert resp.status_code == 200

    line = gateway.request_log(rid)
    usage = resp.json()["usage"]
    assert line["level"] == "info"
    assert line["provider"] == "a"
    assert line["requested_model"] == "fast"
    assert line["tier"] == "fast"
    assert line["route_reason"] == "explicit"
    assert isinstance(line["est_prompt_tokens"], int)
    assert line["upstream_model"] == "model-a"
    assert line["status"] == 200
    assert isinstance(line["latency_ms"], int)
    assert line["prompt_tokens"] == usage["prompt_tokens"]
    assert line["completion_tokens"] == usage["completion_tokens"]
    assert [(a["provider"], a["status"]) for a in line["attempts"]] == [("a", "200")]
    assert isinstance(line["attempts"][0]["latency_ms"], int)


def test_developer_role_is_accepted(client, fake_a):
    body = {
        "model": "fast",
        "messages": [
            {"role": "developer", "content": "Be terse."},
            {"role": "user", "content": "hi"},
        ],
    }
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200, resp.text
    forwarded = fake_a.last_request()["body"]["messages"]
    assert forwarded[0] == {"role": "developer", "content": "Be terse."}


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert_gateway_headers(resp, provider="none")
    assert "x-gateway-attempts" not in resp.headers


def test_health_providers_lists_providers_in_order(client):
    resp = client.get("/health/providers")
    assert resp.status_code == 200
    rows = resp.json()["providers"]
    assert [r["name"] for r in rows] == ["a", "b"]
    for r in rows:
        assert r["enabled"] is True
        assert r["state"] == "closed"
        assert set(r) >= {"model", "consecutive_failures", "retry_in_s", "reason"}


# ---------------------------------------------------------------------------
# x-request-id
# ---------------------------------------------------------------------------


def test_valid_incoming_request_id_is_echoed(client):
    rid = "my-trace_ID.123"
    resp = client.post("/v1/chat/completions", json=chat_body(), headers={"x-request-id": rid})
    assert resp.headers["x-request-id"] == rid


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except ValueError:
        return False


def test_generated_request_id_is_uuid(client):
    resp = client.post("/v1/chat/completions", json=chat_body())
    assert _is_uuid(resp.headers["x-request-id"])


def test_malicious_request_ids_are_replaced(client):
    bad_values = [
        "a" * 500,                      # too long
        "a" * 129,                      # one over the limit
        "abc%0d%0aX-Injected: yes",     # encoded CRLF + header injection attempt
        "abc\\r\\nX-Injected: yes",     # escaped CRLF
        "<script>alert(1)</script>",
        "has space",
    ]
    for bad in bad_values:
        resp = client.get("/health", headers={"x-request-id": bad})
        rid = resp.headers["x-request-id"]
        assert rid != bad
        assert _is_uuid(rid), rid
        assert "x-injected" not in resp.headers

    # Exactly 128 allowed characters is still accepted.
    ok = "a" * 128
    assert client.get("/health", headers={"x-request-id": ok}).headers["x-request-id"] == ok


def test_raw_newline_in_request_id_never_reaches_response(gateway):
    """A literal CR/LF can't be sent by httpx, so use a raw socket.

    The HTTP layer either rejects the request outright or the gateway replaces
    the id; in no case may an injected header appear in the response.
    """
    u = urlparse(gateway.url)
    payload = (
        "GET /health HTTP/1.1\r\n"
        f"Host: {u.hostname}:{u.port}\r\n"
        "x-request-id: abc\nX-Injected: yes\r\n"
        "Connection: close\r\n\r\n"
    ).encode()
    with socket.create_connection((u.hostname, u.port), timeout=5) as s:
        s.sendall(payload)
        chunks = []
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    raw = b"".join(chunks).decode("latin-1")
    head = raw.split("\r\n\r\n", 1)[0].lower()
    assert "x-injected" not in head
    assert "x-request-id: abc\n" not in head
