from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path

from sglang.srt.layers.stub import KERNEL, SPEED

ap = ArgumentParser()
for flag in ("host", "port", "model-path", "tp-size", "max-running-requests",
             "chunked-prefill-size", "cuda-graph-max-bs"):
    ap.add_argument("--" + flag)
args = ap.parse_args()

knob = float(int(args.max_running_requests == "16") * 0.1)
bad_tail = args.chunked_prefill_size == "512"
second = args.cuda_graph_max_bs == "32"
first = args.chunked_prefill_size == "4096"


class Handler(BaseHTTPRequestHandler):
    def result(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/stats":
            self.result({"speed": 1 + SPEED + knob + 0.1 * first + 0.1 * second,
                         "tail": 1.2 if bad_tail else 1.025 ** (int(first) + int(second))})
        else:
            self.result({})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        if self.path == "/generate":
            self.result({"output_ids": [23] * body["sampling_params"]["max_new_tokens"]})
            return
        if self.path == "/stop_profile" and os.environ.get("FAKE_TRACE"):
            Path(os.environ["FAKE_TRACE"]).write_text(json.dumps({"kernel_name": KERNEL}))
        self.result({})


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(args.port)), Handler).serve_forever()
