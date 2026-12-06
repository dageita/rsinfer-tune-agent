import json
import os
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from rsinfer_tune.common import TuneError
from rsinfer_tune.config import LLM
from rsinfer_tune.planner import Planner


class LLMConfigTest(unittest.TestCase):
    def parse(self, url, **kwargs):
        return LLM.parse({"provider": "openai_compatible", "model": "mock", "base_url": url, **kwargs})

    def test_non_loopback_http_requires_a_boolean_opt_in(self):
        url = "http://10.20.30.40:8080/v1"
        for kwargs in ({}, {"allow_insecure_http": False}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(TuneError, r"llm\.allow_insecure_http=true"):
                self.parse(url, **kwargs)
        for value in ("true", 1, None):
            with self.subTest(value=value), self.assertRaisesRegex(TuneError, "must be true or false"):
                self.parse(url, allow_insecure_http=value)
        cfg = self.parse(url + "/", allow_insecure_http=True)
        self.assertEqual(cfg.base_url, url)
        self.assertTrue(cfg.allow_insecure_http)

    def test_https_and_loopback_http_remain_allowed_by_default(self):
        for url in ("https://gateway.example.invalid/v1", "http://localhost:8080/v1",
                    "http://127.0.0.1:8080/v1", "http://[::1]:8080/v1"):
            with self.subTest(url=url):
                self.assertEqual(self.parse(url).base_url, url)

    def test_http_opt_in_does_not_bypass_other_url_checks(self):
        for url in ("ftp://gateway.example.invalid/v1", "http:///v1", "http://gateway:70000/v1",
                    "http://user:pass@gateway/v1", "http://gateway/v1?token=fake", "http://gateway/v1?",
                    "http://gateway/v1#note", "http://gateway/v1#", "http://gateway/v1\x01"):
            with self.subTest(url=url), self.assertRaisesRegex(TuneError, r"llm\.base_url"):
                self.parse(url, allow_insecure_http=True)


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        calls = self.calls

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, dict(self.headers), body))
                answer = '{"order":["b"]}'
                if body["model"] == "wrong":
                    answer = '{"order":["unregistered"]}'
                if body["model"] == "probe":
                    answer = '{"ready":true}'
                if self.path == "/v1/messages":
                    out = {"stop_reason": "end_turn", "content": [{"type": "text", "text": answer}]}
                else:
                    out = {"choices": [{"finish_reason": "stop", "message": {"content": answer}}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(out).encode())

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                                       daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.addCleanup(self.close)

    def close(self):
        self.server.shutdown()
        self.thread.join(1)
        self.server.server_close()

    def test_chat_completions_compatibility_and_call_budget(self):
        with mock.patch.dict(os.environ, {"TUNE_TEST_KEY": "fake-secret"}):
            planner = Planner(LLM.parse({"provider": "openai_compatible", "base_url": self.url,
                                         "model": "mock", "key_env": "TUNE_TEST_KEY", "max_calls": 1,
                                         "token_field": "max_completion_tokens"}))
            self.assertEqual(planner.rank(["a", "b"], {}), ["b", "a"])
        path, headers, data = self.calls[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer fake-secret")
        self.assertEqual(data["max_completion_tokens"], 6000)
        self.assertNotIn("tools", data)
        with self.assertRaisesRegex(TuneError, "budget"):
            planner.rank(["a", "b"], {})

    def test_messages_has_expected_headers(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fake-secret"}):
            planner = Planner(LLM.parse({"provider": "anthropic", "base_url": self.url, "model": "mock"}))
            self.assertEqual(planner.rank(["a", "b"], {}), ["b", "a"])
        path, headers, data = self.calls[0]
        self.assertEqual(path, "/v1/messages")
        self.assertEqual({k.lower(): v for k, v in headers.items()}["anthropic-version"], "2023-06-01")
        self.assertEqual({k.lower(): v for k, v in headers.items()}["x-api-key"], "fake-secret")
        self.assertIn("system", data)

    def test_non_loopback_http_probe_uses_provider_paths_and_auth(self):
        gateway = "model-gateway.example.invalid"
        authority = f"{gateway}:{self.server.server_port}"
        getaddrinfo = socket.getaddrinfo

        # Give the mock server a non-loopback name without querying DNS or
        # sending test credentials over anything other than loopback.
        def resolve(host, *args, **kwargs):
            self.assertEqual(host, gateway)
            return getaddrinfo("127.0.0.1", *args, **kwargs)

        with mock.patch("socket.getaddrinfo", side_effect=resolve), \
                mock.patch("urllib.request.getproxies", return_value={}), \
                mock.patch.dict(os.environ, {"TUNE_TEST_KEY": "fake-secret"}):
            for provider, endpoint, header, auth in (
                ("openai_compatible", "/v1/chat/completions", "authorization", "Bearer fake-secret"),
                ("anthropic", "/v1/messages", "x-api-key", "fake-secret"),
            ):
                with self.subTest(provider=provider):
                    cfg = LLM.parse({"provider": provider, "base_url": f"http://{authority}/v1",
                                     "allow_insecure_http": True, "model": "probe", "key_env": "TUNE_TEST_KEY"})
                    self.assertTrue(Planner(cfg).probe()["ready"])
                    path, raw_headers, _ = self.calls[-1]
                    headers = {k.lower(): v for k, v in raw_headers.items()}
                    self.assertEqual(path, endpoint)
                    self.assertEqual(headers["host"], authority)
                    self.assertEqual(headers[header], auth)

    def test_only_curated_ids_are_allowed(self):
        with self.assertRaisesRegex(TuneError, "unknown"):
            Planner(LLM.parse({"provider": "openai_compatible", "base_url": self.url,
                               "model": "wrong", "key_env": ""})).rank(["a", "b"], {})

    def test_model_probe_strict_json_and_minimal_payload(self):
        cfg = {"provider": "openai_compatible", "base_url": self.url, "model": "probe",
               "key_env": "", "required": True}
        self.assertTrue(Planner(LLM.parse(cfg)).probe()["ready"])
        _, _, payload = self.calls[0]
        self.assertEqual(json.loads(payload["messages"][-1]["content"]), {"purpose": "rsinfer-tune-model-check"})
        self.assertLessEqual(payload["max_tokens"], 512)
        with self.assertRaises(TuneError):
            Planner(LLM.parse({**cfg, "model": "wrong"})).probe()
        with self.assertRaisesRegex(TuneError, "need an API provider"):
            LLM.parse({"provider": "off", "required": True})


if __name__ == "__main__":
    unittest.main()
