"""Requests really go out in the format NVIDIA's API expects (checked against a local server)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from openai import OpenAI

from src.adaptive import AdaptiveRetrieval
from src.llm import DEFAULT_MODEL
from src.summarizer import HierarchicalSummarizer


@pytest.fixture
def api():
    seen, reply = [], {"content": "YES"}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body))
            out = json.dumps({
                "id": "1", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": reply["content"]}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = OpenAI(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}/v1")
    yield client, seen, reply
    server.shutdown()


def test_request_format(api):
    client, seen, _ = api
    assert AdaptiveRetrieval(client=client).should_retrieve("How does BM25 work?") is True
    path, auth, body = seen[0]
    assert path == "/v1/chat/completions"
    assert auth == "Bearer test"
    assert body["model"] == DEFAULT_MODEL
    assert body["max_tokens"] == 10
    assert body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_empty_reply_is_an_error(api):
    client, _, reply = api
    reply["content"] = None
    with pytest.raises(RuntimeError, match="empty reply"):
        HierarchicalSummarizer(client=client).summarize_single("text")
