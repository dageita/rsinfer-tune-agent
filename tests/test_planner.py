import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from rsinfer_tune.common import TuneError
from rsinfer_tune.config import LLM
from rsinfer_tune.planner import Planner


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
