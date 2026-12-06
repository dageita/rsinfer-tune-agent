from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from rsinfer_tune.common import TuneError, strict_json, write_json
from rsinfer_tune.config import Config, METRICS, Policy, Workload
from rsinfer_tune.evaluators import rsinfer_http
from rsinfer_tune.measure import compare_serving
from rsinfer_tune.planner import config_rank, scenario_feedback
from rsinfer_tune.scenario_corpus import build_corpora, sharegpt_prompts
from rsinfer_tune.scenarios import QWEN35_9B, SCRIPT_CONCURRENCIES, matrix, prepare, verify_corpus
from rsinfer_tune.runner import digest

ROOT = Path(__file__).resolve().parents[1]


class CharacterCodec:
    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(ids=([0] if add_special_tokens else []) + [ord(c) for c in text])

    def decode(self, ids, *, skip_special_tokens):
        return "".join(map(chr, ids))


def source_rows(n):
    return [{"conversations": [{"from": "human", "value": f"{i:05} Fixed source prompt"},
                               {"from": "gpt", "value": "Answer"}]} for i in range(n)]


class ScenarioContract(unittest.TestCase):
    def test_script_matrix_is_based_on_execution_not_help_text(self):
        suite = matrix(10, SCRIPT_CONCURRENCIES)
        self.assertEqual(SCRIPT_CONCURRENCIES, (1, 10, 20, 30, 40, 50, 60, 70, 80,
                                                90, 100, 110, 120, 130, 140, 150, 200))
        self.assertEqual((len(suite["search"]), len(suite["holdout"])), (3, 102))
        self.assertEqual({(w["input_len"], w["output_len"]) for w in suite["holdout"]},
                         {(128, 256), (128, 1024), (512, 512), (1024, 256), (2048, 512), (4096, 1024)})
        self.assertTrue(all(w["requests"] == 10 * w["concurrency"] and w["rate"] == 20
                            and w["exact_input_len"] for rows in suite.values() for w in rows))
        with self.assertRaisesRegex(TuneError, "from the script"):
            matrix(10, (9,))

    def test_corpora_are_exact_deterministic_and_disjoint(self):
        raw = source_rows(40)
        raw += [raw[0], {"conversations": [{"from": "gpt", "value": "wrong role"}, {"from": "human", "value": "reply"}]}]
        self.assertEqual(len(sharegpt_prompts(raw)), 40)
        spec = {f"prompts/{phase}.json": {"phase": phase, "input_len": 11, "count": 7}
                for phase in ("search", "holdout")}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            codec = CharacterCodec()
            a = build_corpora(raw, spec, codec, {0}, root)
            self.assertEqual(a, build_corpora(raw, spec, codec, {0}, root))
            search, final = (json.loads((root / p).read_bytes()) for p in spec)
            self.assertFalse(set(search) & set(final))
            self.assertTrue(all(len(codec.encode(s, add_special_tokens=True).ids) == 11 for s in search + final))
            with self.assertRaisesRegex(TuneError, "fewer than"):
                build_corpora(raw[:3], spec, codec, {0}, root)

    def test_prepare_binds_corpus_and_model_independent_of_config_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model"
            model.mkdir()
            write_json(model / "config.json", {"model_type": "qwen3_5", "text_config": QWEN35_9B})
            write_json(model / "tokenizer.json", {})
            dataset = root / "data.json"
            write_json(dataset, source_rows(100))
            raw = strict_json((ROOT / "configs/rsinfer-qwen35-9b-l20.example.json").read_bytes())
            raw.update(python=sys.executable, model_path="model", output_dir="runs", tasks=[])
            tmpl = root / "source.json"
            write_json(tmpl, raw)
            versions = {"transformers": "fixture", "tokenizers": "fixture"}

            def fake_run(argv, **kwargs):
                stage = Path(argv[-1])
                manifest = stage / "scenario_manifest.json"
                row = json.loads(manifest.read_text())
                row["corpora"] = build_corpora(source_rows(100), row["corpora"], CharacterCodec(), {0}, stage)
                row["tokenizer_versions"] = versions
                write_json(manifest, row)

            out = root / "bundle"
            with mock.patch("rsinfer_tune.scenarios.run", side_effect=fake_run) as call:
                result = prepare(tmpl, dataset, out, 1, (1,))
            self.assertEqual(call.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual((result["search_cases"], result["holdout_cases"]), (3, 6))
            cfg = Config.load(out / "campaign.json")
            self.assertEqual(cfg.model_path, model.resolve())
            self.assertEqual(cfg.output_dir, root.resolve() / "runs")
            self.assertEqual(cfg.policy.primary, "text-generation-c1")
            sig = {"model_config_sha256": digest(model / "config.json"),
                   "files": {str(w.prompts): {"sha256": digest(w.prompts)} for w in (*cfg.workloads, *cfg.final_workloads)},
                   "versions": {"packages": versions}}
            self.assertEqual(verify_corpus(cfg, sig)["dataset_sha256"], digest(dataset))
            with self.assertRaisesRegex(TuneError, "output directory already exists"):
                prepare(tmpl, dataset, out, 1, (1,))
            sig["files"][str(cfg.final_workloads[0].prompts)]["sha256"] = "corrupt"
            with self.assertRaisesRegex(TuneError, "differs from the prepared manifest"):
                verify_corpus(cfg, sig)

    def test_exact_input_checks_each_stream_not_just_total(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompts.json"
            write_json(path, ["one", "two"])
            args = SimpleNamespace(url="http://127.0.0.1:30000", model="x", identity="test", tokens=4,
                                   timeout=2, requests=2, concurrency=1, rate=float("inf"), warmup=0,
                                   seed=42, prompts=path, tail_prompts=False, require_input_tokens=3)
            with mock.patch.object(rsinfer_http, "streamed_completion", side_effect=[
                {"input": 2, "output": 4, "ttft": 1, "tpot": 1, "e2e": 4},
                {"input": 4, "output": 4, "ttft": 1, "tpot": 1, "e2e": 4},
            ]):
                with self.assertRaisesRegex(RuntimeError, "expected 3"):
                    rsinfer_http.bench(args)

    def test_holdout_never_participates_in_search_but_can_veto_final(self):
        work = lambda case: Workload.parse({"id": case, "requests": 10, "concurrency": 1, "output_len": 2}, ROOT, "rsinfer")
        cfg = SimpleNamespace(workloads=(work("search"),), final_workloads=(work("held"),),
                              policy=Policy.parse({"primary": "search"}, ["search"]))
        a = {**{k: 100 for k in METRICS}, "completed": 10, "total_input_tokens": 1000, "total_output_tokens": 20}
        b = {**a, "output_throughput": 110, "p99_tpot_ms": 99}
        a_leg, b_leg = {"search": a}, {"search": b}
        self.assertTrue(compare_serving([[a_leg, b_leg]], cfg, protocol="AB")["passed"])
        a_leg["held"], b_leg["held"] = a, {**a, "p99_ttft_ms": 125}
        result = compare_serving([[a_leg, b_leg, a_leg]], cfg, protocol="ABA", final=True)
        self.assertFalse(result["passed"])
        self.assertTrue(any(v.startswith("held/p99_ttft_ms:") for v in result["violations"]))
        self.assertEqual([r["case"] for r in scenario_feedback(result, cfg)], ["search"])

    def test_scenario_feedback_distinguishes_latency_regression(self):
        w = Workload.parse({"id": "prefill", "role": "prefill", "requests": 20, "concurrency": 2,
                            "output_len": 8}, ROOT, "rsinfer")
        cfg = SimpleNamespace(workloads=(w,), policy=Policy.parse({}, [w.id]))
        a = {**{k: 100 for k in METRICS}, "completed": 20, "total_input_tokens": 1000, "total_output_tokens": 160}
        b = {**a, "output_throughput": 104, "p99_ttft_ms": 140}
        result = compare_serving([[{"prefill": a}, {"prefill": b}]], cfg, protocol="AB")
        feedback = scenario_feedback(result, cfg)
        self.assertEqual(feedback[0]["signal"], "ttft_or_queue")
        options = {"graph": {"plan.graph_buckets": [1, 2]}, "prefill": {"sched.token_budget": 1024}}
        self.assertEqual(config_rank(options, {}, cfg, feedback)[0], "prefill")


if __name__ == "__main__":
    unittest.main()
