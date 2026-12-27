import httpx
import pytest

from sigx import extract as E

GOOD = ('{"evidence":[{"source":1,"quote":"q"}],"answerable":true,"action":"raise",'
        '"numbers":[4.0],"names":[],"answer":"a"}')


def reply(status, content=GOOD, **headers):
    return httpx.Response(status, headers=headers, json={"choices": [{"message": {"content": content}}]})


@pytest.fixture
def server(monkeypatch, tmp_path):
    queue, sent, slept = [], [], []
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(E, "CACHE", tmp_path)
    monkeypatch.setattr(E.time, "sleep", slept.append)
    monkeypatch.setattr(E.httpx, "post", lambda url, **kw: (sent.append((url, kw)), queue.pop(0))[1])
    return queue, sent, slept


def test_every_object_in_the_strict_schema_is_closed_and_fully_required():
    def walk(node):
        if isinstance(node, dict):
            assert "$ref" not in node
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(E.strict_schema())


def test_waits_out_a_short_rate_limit_then_caches(server):
    queue, sent, slept = server
    queue += [reply(429, **{"retry-after": "3"}), reply(200)]
    ex, _ = E.extract("q", [], "groq/m")
    assert ex.numbers == [4.0] and slept == [4.0]
    assert sent[0][0] == E.GROQ and sent[0][1]["json"]["model"] == "m"
    E.extract("q", [], "groq/m")  # served from cache: the queue is empty
    assert len(sent) == 2


def test_retries_after_a_dropped_connection(server, monkeypatch):
    queue, _, slept = server
    queue += [httpx.ReadError("reset"), reply(200)]

    def post(url, **kw):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    monkeypatch.setattr(E.httpx, "post", post)
    assert E.extract("q", [], "groq/m")[0].action == "raise" and slept == [10]


def test_stops_when_the_daily_quota_is_gone(server):
    server[0].append(reply(429, **{"retry-after": "3600"}))
    with pytest.raises(E.QuotaExhausted):
        E.extract("q", [], "groq/m")


def test_key_is_never_written_to_the_cache(server, tmp_path):
    server[0].append(reply(200))
    E.extract("q", [], "groq/m")
    assert all("gsk_" not in p.read_text() for p in tmp_path.rglob("*.json"))
