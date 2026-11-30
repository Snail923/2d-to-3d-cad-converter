"""Vision adapters against a local stub server speaking the LM Studio / OpenAI and Ollama protocols."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from layer3.config import Layer3Config
from layer3.vision import (LMStudioClient, MockVisionClient, NullClient, OllamaClient, OpenAICompatibleClient,
                           VisionUnavailable, create_client)

SCHEMA = {"type": "object", "required": ["color"], "properties": {"color": {"type": "string"}}}


class Stub:
    def __init__(self):
        self.requests = []
        self.answers = []            # queued chat answers (text)
        self.lm_models = [{"id": "qwen2.5-vl-7b", "type": "vlm", "state": "loaded", "max_context_length": 32768},
                          {"id": "text-only", "type": "llm", "state": "loaded"},
                          {"id": "nomic-embed", "type": "embeddings"}]
        self.refuse_schema = False
        self.has_v0 = True
        self.ollama_caps = ["completion", "vision"]
        self.completion = None       # a full message dict to return instead of an answer text


def make_server(stub: Stub):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            stub.requests.append(("GET", self.path, None, dict(self.headers)))
            if self.path == "/api/v0/models":
                return self._send(200, {"data": stub.lm_models}) if stub.has_v0 else self._send(404, {"error": "nf"})
            if self.path == "/v1/models":
                return self._send(200, {"data": [{"id": m["id"]} for m in stub.lm_models]})
            if self.path == "/api/version":
                return self._send(200, {"version": "0.6.2"})
            if self.path == "/api/tags":
                return self._send(200, {"models": [{"name": "llama3:8b"}, {"name": "qwen2.5vl:7b"}]})
            self._send(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            stub.requests.append(("POST", self.path, body, dict(self.headers)))
            if self.path == "/v1/chat/completions":
                if stub.refuse_schema and body.get("response_format", {}).get("type") == "json_schema":
                    return self._send(400, {"error": "response_format json_schema not supported"})
                if stub.completion is not None:
                    return self._send(200, stub.completion)
                txt = stub.answers.pop(0) if stub.answers else '{"color": "red"}'
                return self._send(200, {"choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                                        "usage": {"prompt_tokens": 321, "completion_tokens": 7}})
            if self.path == "/api/show":
                caps = stub.ollama_caps if "vl" in body["model"] else ["completion"]
                return self._send(200, {"capabilities": caps, "model_info": {"qwen2.context_length": 32768}})
            if self.path == "/api/chat":
                txt = stub.answers.pop(0) if stub.answers else '{"color": "red"}'
                return self._send(200, {"message": {"role": "assistant", "content": txt}, "done": True})
            self._send(404, {})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture()
def stub():
    s = Stub()
    srv = make_server(s)
    s.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield s
    srv.shutdown()


def cfg(url, **kw):
    return {"base_url": url, "timeout_s": 5, "max_retries": 2, "retry_backoff_s": 0, **kw}


IMG = Image.new("RGB", (64, 48), "white")


def test_lmstudio_detects_the_loaded_vision_model(stub):
    c = LMStudioClient(cfg(stub.url))
    caps = c.check_capabilities()
    assert caps.reachable and caps.usable and caps.model == "qwen2.5-vl-7b" and caps.vision is True
    assert caps.context_window == 32768 and "nomic-embed" not in caps.available_models
    r = c.analyze_structured([IMG], "colour?", SCHEMA, system="sys")
    assert r.valid and r.data == {"color": "red"}
    body = stub.requests[-1][2]
    assert body["response_format"]["type"] == "json_schema" and body["messages"][0]["role"] == "system"
    part = body["messages"][1]["content"][1]
    assert part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/png;base64,")


def test_lmstudio_refuses_a_text_only_model(stub):
    c = LMStudioClient(cfg(stub.url, model="text-only"))
    caps = c.check_capabilities()
    assert caps.vision is False and not caps.usable
    with pytest.raises(VisionUnavailable):
        c.analyze_structured([IMG], "x", SCHEMA)


def test_openai_compatible_falls_back_when_json_schema_is_refused(stub):
    stub.refuse_schema = True
    stub.has_v0 = False
    c = LMStudioClient(cfg(stub.url))                       # no /api/v0 -> OpenAI-compatible model list
    caps = c.check_capabilities()
    assert caps.vision is None and caps.usable
    r = c.analyze_structured([IMG], "colour?", SCHEMA)
    assert r.valid and any("refused" in e for e in r.errors)
    assert c.check_capabilities().structured_output == "json_object"
    assert stub.requests[-1][2]["response_format"]["type"] == "json_object"


def test_invalid_json_is_retried_with_the_error(stub):
    stub.answers = ["I think it is red.", '{"colour": "red"}', '```json\n{"color": "red"}\n```']
    c = OpenAICompatibleClient(cfg(stub.url, model="qwen2.5-vl-7b"))
    r = c.analyze_structured([IMG], "colour?", SCHEMA)
    assert r.valid and r.attempts == 3 and len(r.errors) == 2
    last = stub.requests[-1][2]["messages"]
    assert last[-1]["role"] == "user" and "validation" in last[-1]["content"]


def test_retries_are_bounded(stub):
    stub.answers = ["nope"] * 5
    r = OpenAICompatibleClient(cfg(stub.url, model="qwen2.5-vl-7b", max_retries=1)).analyze_structured([IMG], "x", SCHEMA)
    assert not r.valid and r.attempts == 2


def test_semantic_check_triggers_a_retry(stub):
    stub.answers = ['{"color": "purple"}', '{"color": "red"}']
    c = OpenAICompatibleClient(cfg(stub.url, model="qwen2.5-vl-7b"))
    r = c.analyze_structured([IMG], "x", SCHEMA, extra_check=lambda d: [] if d["color"] == "red" else ["wrong colour"])
    assert r.valid and r.attempts == 2


def test_api_key_is_sent_as_bearer(stub):
    c = OpenAICompatibleClient(cfg(stub.url, model="qwen2.5-vl-7b", api_key="k-123"))
    c.analyze_images([IMG], "describe")
    assert stub.requests[-1][3].get("Authorization") == "Bearer k-123"


def test_ollama_capabilities_and_chat(stub):
    c = OllamaClient(cfg(stub.url, context_window=8192))
    caps = c.check_capabilities()
    assert caps.model == "qwen2.5vl:7b" and caps.vision is True and caps.structured_output == "json_schema"
    r = c.analyze_structured([IMG], "colour?", SCHEMA)
    assert r.valid
    body = stub.requests[-1][2]
    assert body["format"] == SCHEMA and body["options"]["num_ctx"] == 8192 and body["messages"][0]["images"]


def test_ollama_model_without_vision(stub):
    caps = OllamaClient(cfg(stub.url, model="llama3:8b")).check_capabilities()
    assert caps.vision is False and not caps.usable


def test_vision_probe(stub):
    caps = LMStudioClient(cfg(stub.url, probe_vision=True)).check_capabilities()
    assert caps.vision_probe_passed is True
    stub.answers = ['{"color": "blue"}'] * 3
    caps = LMStudioClient(cfg(stub.url, probe_vision=True)).check_capabilities()
    assert caps.vision_probe_passed is False and not caps.usable


def test_unreachable_endpoint_is_reported_not_raised():
    c = LMStudioClient(cfg("http://127.0.0.1:9", timeout_s=2))
    caps = c.check_capabilities()
    assert not caps.reachable and caps.errors and not caps.usable
    with pytest.raises(VisionUnavailable):
        c.analyze_structured([IMG], "x", SCHEMA)


def test_factory_and_null_provider():
    assert isinstance(create_client(Layer3Config({"model": {"provider": "none"}}, use_env=False)), NullClient)
    assert isinstance(create_client(Layer3Config({"model": {"provider": "ollama"}}, use_env=False)), OllamaClient)
    assert create_client(Layer3Config({"model": {"provider": "ollama"}}, use_env=False)).base_url.endswith(":11434")
    assert not NullClient({}).check_capabilities().usable
    with pytest.raises(ValueError):
        create_client(Layer3Config({"model": {"provider": "cloud"}}, use_env=False))


def test_mock_client_records_requests():
    m = MockVisionClient(responder=lambda req: {"color": "red"} if req["n_images"] == 2 else {"x": 1})
    r = m.analyze_structured([IMG, IMG], "TASK: door\nQ", SCHEMA)
    assert r.valid and m.requests[0]["task"] == "door"
    assert not MockVisionClient(reachable=False).check_capabilities().usable


def test_cut_off_thinking_answer_is_explained_and_not_retried(stub):
    stub.completion = {"choices": [{"message": {"content": "", "reasoning_content": "Let me look at the square... " * 80},
                                    "finish_reason": "length"}], "usage": {"prompt_tokens": 900, "completion_tokens": 700}}
    c = OpenAICompatibleClient(cfg(stub.url, model="qwen2.5-vl-7b"))
    r = c.analyze_structured([IMG], "colour?", SCHEMA, max_tokens=700)
    assert not r.valid and r.attempts == 1                      # same limit, same cut-off: not asked again
    assert "cut off at the 700-token limit" in r.errors[0] and "hidden thinking" in r.errors[0]
    assert r.usage["output_tokens"] == 700 and r.usage["thinking_chars"] > 1000


def test_empty_answer_is_explained(stub):
    stub.completion = {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}
    r = OpenAICompatibleClient(cfg(stub.url, model="qwen2.5-vl-7b", max_retries=0)).analyze_structured([IMG], "x", SCHEMA)
    assert "empty answer" in r.errors[0]


def test_lmstudio_lists_vision_models_and_probe_details(stub):
    caps = LMStudioClient(cfg(stub.url, model="text-only", probe_vision=True)).check_capabilities()
    assert caps.vision_models == ["qwen2.5-vl-7b"] and caps.vision is False and caps.probe is None   # no probe on a text model
    caps = LMStudioClient(cfg(stub.url, probe_vision=True)).check_capabilities()
    assert caps.probe["passed"] and caps.probe["json_ok"] and caps.probe["usage"]["prompt_tokens"] == 321
    assert caps.probe["seconds"] >= 0 and caps.probe["raw"]
