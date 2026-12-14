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
from rsinfer_tune.scenarios import QWEN35_9B, SCRIPT_CONCURRENCIES, matrix, prepare, verify_corpus, verify_workload_plan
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
        self.assertEqual((len(suite["search"]), len(suite["double_check"])), (3, 102))
        self.assertEqual({(w["input_len"], w["output_len"]) for w in suite["double_check"]},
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
                for phase in ("search", "double_check")}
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
            raw["scenario_matrix"] = {"scenarios": ["qa", "text-generation"],
                                      "concurrencies": [1, 2], "requests": [10, 12]}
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
                result = prepare(tmpl, dataset, out, None, None)
            self.assertEqual(call.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual((result["search_cases"], result["double_check_cases"]), (4, 4))
            cfg = Config.load(out / "campaign.json")
            self.assertEqual(cfg.model_path, model.resolve())
            self.assertEqual(cfg.output_dir, root.resolve() / "runs")
            self.assertEqual(cfg.policy.primary, "text-generation-c1")
            verify_workload_plan(cfg)
            edited = json.loads((out / "campaign.json").read_text())
            self.assertEqual(edited["scenario_matrix"], raw["scenario_matrix"])
            self.assertFalse({"workloads", "double_check_workloads", "final_workloads"} & edited.keys())
            manifest = json.loads((out / "scenario_manifest.json").read_text())
            self.assertEqual(set(manifest["benchmark"]), {"search", "double_check"})
            edited["scenario_matrix"]["requests"][0] += 1
            edited_cfg = Config.parse(edited, base_dir=out)
            with self.assertRaisesRegex(TuneError, "differs from the prepared plan.*prepare-scenarios"):
                verify_workload_plan(edited_cfg)
            sig = {"model_config_sha256": digest(model / "config.json"),
                   "files": {str(w.prompts): {"sha256": digest(w.prompts)} for w in (*cfg.workloads, *cfg.double_check_workloads)},
                   "versions": {"packages": versions}}
            self.assertEqual(verify_corpus(cfg, sig)["dataset_sha256"], digest(dataset))
            with self.assertRaisesRegex(TuneError, "output directory already exists"):
                prepare(tmpl, dataset, out, None, None)
            sig["files"][str(cfg.double_check_workloads[0].prompts)]["sha256"] = "corrupt"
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


class CustomScenarioMatrixTest(unittest.TestCase):
    def test_profile_review_selects_only_unprofiled_cases_and_resumes_without_repeating(self):
        from rsinfer_tune.workflow import Campaign

        campaign = Campaign.__new__(Campaign)
        workloads = tuple(Workload.parse({"id": f"qa-c{c}", "requests": 80, "concurrency": c, "output_len": 8},
                                         ROOT, "rsinfer") for c in (6, 40, 80))
        campaign.cfg = SimpleNamespace(tasks=("task",), workloads=workloads,
                                       profile=SimpleNamespace(enabled=True), llm=SimpleNamespace(phase_guidance=True),
                                       policy=SimpleNamespace(objective="output_throughput"))
        campaign.current = SimpleNamespace(name="original")
        campaign.state = {"profiles": {"qa-c6": {}}}
        campaign.save = mock.Mock()
        campaign.phase_guidance = mock.Mock(return_value={"workloads": ["qa-c40"], "reason": "Compare batches"})
        campaign.collect = mock.Mock(return_value={"qa-c40": {}})
        with mock.patch("rsinfer_tune.workflow.compact_profiles", return_value={}), \
             mock.patch("rsinfer_tune.workflow.operator_weights", return_value=[]):
            campaign.supplementary_profiles()
            campaign.supplementary_profiles()
        self.assertEqual(set(campaign.phase_guidance.call_args.args[2]), {"qa-c40", "qa-c80"})
        campaign.collect.assert_called_once_with(campaign.current, "supplemental-original", ["qa-c40"])
        self.assertIn("qa-c40", campaign.profiles)

    def test_generated_config_continues_after_seeds_and_rejects_duplicate(self):
        from rsinfer_tune.workflow import Campaign

        with tempfile.TemporaryDirectory() as temp:
            c = Campaign.__new__(Campaign)
            c.root = Path(temp)
            base = {"sched.max_batch": 16}
            c.cfg = SimpleNamespace(
                rsinfer=SimpleNamespace(max_rows=32), llm=SimpleNamespace(phase_guidance=True),
                gpu_product="L20", flags=base, sweeps={"batch_8": {"sched.max_batch": 8}},
                policy=SimpleNamespace(config_trials=10, max_trials=20, patience=5, adaptive_config=True,
                                       objective="output_throughput"))
            c.runner = SimpleNamespace(effective_flags=lambda flags: flags)
            c.current = SimpleNamespace(flags=base, rev=SimpleNamespace(commit="base"))
            c.state = {"pending": None, "profiles": {}, "stale": 1, "records": [
                {"kind": "config", "trial": "t001-config", "action": {"id": "batch_8"},
                 "status": "rejected", "commit": "base", "flags": {"sched.max_batch": 8}}]}
            c.event = mock.Mock()
            c.save = mock.Mock()
            c.describe = mock.Mock(return_value={})
            c.planner = mock.Mock(available=True)
            c.planner.propose_config.side_effect = [
                {"hypothesis": "Repeat", "flags": {"sched.max_batch": 8}},
                {"hypothesis": "Moderate batching", "flags": {"sched.max_batch": 12}},
            ]
            trial = c.config_trial()
            self.assertIs(c.config_trial(), trial)
            self.assertEqual(trial["action"]["flags"], {"sched.max_batch": 12})
            self.assertEqual(trial["action"]["proposal_origin"], "external_model")
            self.assertEqual(c.planner.propose_config.call_count, 2)

    def test_kernel_direction_selects_an_eligible_route_and_carries_a_hypothesis(self):
        from rsinfer_tune.workflow import Campaign

        c = Campaign.__new__(Campaign)
        c.cfg = SimpleNamespace(
            tasks=(SimpleNamespace(id="gdn", max_attempts=2, manual_actions=(), focus="State I/O"),),
            llm=SimpleNamespace(phase_guidance=True, allow_patches=True, max_calls=10),
            gpu_product="L20", policy=SimpleNamespace(max_trials=20, patience=5, objective="output_throughput"))
        c.current = SimpleNamespace()
        c.state = {"pending": None, "profiles": {}, "stale": 0, "attempted": {}, "stopped": [], "records": []}
        c.save = mock.Mock()
        c.event = mock.Mock()
        c.describe = mock.Mock(return_value={})
        c.planner = mock.Mock(available=True, calls=0)
        c.planner.guide.return_value = {"routes": ["gdn/qa-c40/0"], "reason": "Test state traffic"}
        routes = [{"task": "gdn", "case": case, "device": "0"} for case in ("qa-c6", "qa-c40")]
        with mock.patch("rsinfer_tune.workflow.shortlist", return_value=routes):
            trial = c.kernel_trial()
        self.assertEqual(trial["action"]["route"]["case"], "qa-c40")
        self.assertEqual(trial["action"]["direction"], "Test state traffic")
        self.assertEqual(c.planner.guide.call_args.args[2]["gdn/qa-c40/0"]["task_focus"], "State I/O")

    def test_unconfigured_observed_kernel_maps_to_a_tracked_worker_unit(self):
        from rsinfer_tune.discovery import observed_routes
        from rsinfer_tune.source import git

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            folder = root / "engine/kernels/demo"
            folder.mkdir(parents=True)
            (folder / "unit.toml").write_text('[unit]\nid="kernels.demo"\nkind="logic"\nprocess=["worker"]\n')
            (folder / "ops.py").write_text("def hot_kernel():\n    pass\n")
            (folder / "untracked.py").write_text("def external_kernel():\n    pass\n")
            git(root, "init", "-q")
            git(root, "add", "engine/kernels/demo/unit.toml", "engine/kernels/demo/ops.py")
            rev = SimpleNamespace(path=root, commit="anchor")
            cfg = SimpleNamespace(tasks=(), gpu_count=1, profile=SimpleNamespace(min_calls=8, min_share_pct=2))
            top = [{"name": f"void {name}(int)", "calls": 100, "share_pct": 0.5}
                   for name in ("hot_kernel", "external_kernel")]
            profiles = {"qa-c40": {"representative_device": "0", "devices": {"0": {"top": top}}}}
            routes = observed_routes(rev, profiles, cfg, [], lambda: None)
            route, = routes.values()
            self.assertEqual(route["unit"], "kernels.demo")
            self.assertEqual(route["symbol"], "hot_kernel")
            self.assertEqual(route["files"], ["engine/kernels/demo/ops.py"])
            tried = [{"kind": "kernel", "parent_commit": rev.commit,
                      "action": {"discovered": True, "route": route}}]
            retry, = observed_routes(rev, profiles, cfg, tried, lambda: None).values()
            self.assertEqual(retry["attempt"], 2)
            retry, = observed_routes(rev, profiles, cfg, tried * 3, lambda: None).values()
            self.assertEqual(retry["attempt"], 4)
            stopped = [{**tried[0], "reason": "planner stopped route: no viable optimization"}]
            self.assertEqual(observed_routes(rev, profiles, cfg, stopped, lambda: None), {})

    def test_goal_does_not_stop_for_patience_but_honors_max_trials(self):
        from rsinfer_tune.workflow import Campaign

        c = Campaign.__new__(Campaign)
        c.state = {"records": [{}], "stale": 3}
        c.cfg = SimpleNamespace(policy=SimpleNamespace(max_trials=2, patience=3, optimization_goal="Raise throughput"))
        self.assertFalse(c.cutoff())
        c.state["records"].append({})
        self.assertTrue(c.cutoff())

    def test_guided_bench_plan_is_shared_by_ab_and_reused_after_resume(self):
        from rsinfer_tune.workflow import Campaign

        workloads = tuple(Workload.parse({"id": f"qa-c{c}", "requests": 80,
                                           "concurrency": c, "output_len": 8}, ROOT, "rsinfer")
                          for c in (6, 40, 80))
        with tempfile.TemporaryDirectory() as d:
            c = Campaign.__new__(Campaign)
            c.root = Path(d)
            c.state = {"profiles": {}, "records": [], "probes": ["same"]}
            c.cfg = SimpleNamespace(workloads=workloads, double_check_workloads=(), double_check_primary=None,
                                    llm=SimpleNamespace(phase_guidance=True), engine="rsinfer", gpu_product="L20",
                                    policy=Policy.parse({"primary": "qa-c6"}, [w.id for w in workloads]))
            c.event = mock.Mock()
            c.phase_guidance = mock.Mock(side_effect=[
                {"workloads": ["qa-c40"], "reason": "Stress scheduling"},
                {"workloads": ["qa-c6"], "reason": "Check startup with the primary case"},
            ])
            a, b = SimpleNamespace(name="original", flags={}), SimpleNamespace(name="candidate", flags={})
            def serving(variant, out, **kwargs):
                row = {**{k: 100 for k in METRICS}, "completed": 80,
                       "total_input_tokens": 80 * workloads[0].input_len, "total_output_tokens": 640}
                row["output_throughput"] += 10 if variant == b else 0
                return {case: row for case in kwargs["workload_ids"]}, ["same"]
            c.runner = SimpleNamespace(serving_leg=mock.Mock(side_effect=serving))
            result = c.validation(a, b, c.root / "ab", "AB", 1)
            self.assertTrue(result["passed"])
            self.assertEqual(list(result["workloads"]), ["qa-c6", "qa-c40"])
            self.assertEqual([call.kwargs["workload_ids"] for call in c.runner.serving_leg.call_args_list],
                             [["qa-c6", "qa-c40"]] * 2)
            self.assertEqual(c.bench_plan(c.root / "ab", a, b)["workloads"], ["qa-c6", "qa-c40"])
            self.assertEqual(c.phase_guidance.call_count, 2)
            with self.assertRaisesRegex(TuneError, "selected workload plan"):
                compare_serving([[{}, {}]], c.cfg, protocol="AB", workload_ids=["qa-c40"])

    def test_unusable_model_route_does_not_count_as_a_candidate(self):
        from rsinfer_tune.workflow import Campaign, ProposalUnavailable, Variant

        with tempfile.TemporaryDirectory() as temp:
            c = Campaign.__new__(Campaign)
            c.root = Path(temp)
            c.current = Variant(SimpleNamespace(id="base", commit="base"), {}, "original")
            c.cfg = SimpleNamespace(tasks=(SimpleNamespace(id="gdn"),), policy=SimpleNamespace(max_trials=10))
            c.sources = mock.Mock()
            c.event = mock.Mock()
            c.save = mock.Mock()
            c.substep = mock.Mock(side_effect=ProposalUnavailable("invalid target"))
            route = {"task": "gdn", "case": "qa-c40", "device": "0"}
            pending = {"trial": "t001-kernel", "kind": "kernel", "parent": c.describe(c.current),
                       "action": {"route": route}, "steps": {}}
            c.state = {"records": [], "pending": pending, "attempted": {"gdn": 1}}
            c.run_trial(pending)
            self.assertEqual(c.trials, 0)
            self.assertIsNone(c.state["pending"])
            self.assertEqual(c.state["attempted"]["gdn"], 0)
            self.assertIn("gdn/qa-c40/0", c.state["unusable_routes"]["original"])

    def test_empty_direction_searches_a_distinct_hypothesis_after_material_failure(self):
        from rsinfer_tune.workflow import Campaign, Variant

        with tempfile.TemporaryDirectory() as temp:
            c = Campaign.__new__(Campaign)
            c.root = Path(temp)
            c.current = Variant(SimpleNamespace(id="base", commit="base"), {}, "original")
            task = SimpleNamespace(id="gemm", max_attempts=3, manual_actions=(), focus="Real GEMM dispatch")
            workloads = tuple(Workload.parse({"id": f"qa-c{k}", "requests": 80,
                                               "concurrency": k, "output_len": 8}, ROOT, "rsinfer")
                              for k in (40, 80))
            c.cfg = SimpleNamespace(
                tasks=(task,), engine="rsinfer", gpu_product="L20", workloads=workloads,
                double_check_primary="check-qa-c40", profile=SimpleNamespace(min_headroom_pct=0.5),
                llm=SimpleNamespace(phase_guidance=True, allow_patches=True, max_calls=100),
                policy=SimpleNamespace(primary="qa-c40", objective="output_throughput", min_gain_pct=2,
                                       optimization_goal="Raise GEMM throughput"))
            write_json(c.root / "kernel/comparison.json", {"gain_pct": -0.74, "shapes": {"bias": {"worst_pair_pct": -9.42}}})
            profile = {"representative_device": "0", "devices": {"0": {"top": []}}}
            c.state = {"profiles": {"qa-c40": profile, "check-qa-c40": profile}, "stopped": [], "attempted": {"gemm": 1},
                       "records": [{"trial": "t001-kernel", "kind": "kernel", "action": {"direction": "torch.mm"},
                                    "status": "rejected", "kernel_evidence": "kernel"}]}
            c.sources = mock.Mock()
            c.control = mock.Mock()
            c.event = mock.Mock()
            c.save = mock.Mock()
            c.collect = mock.Mock(return_value={"qa-c80": {}})
            c.planner = mock.Mock(available=True, calls=5)
            c.planner.guide.return_value = {"routes": [], "reason": "Previous implementation failed"}
            c.planner.search_kernel.side_effect = [
                {"kind": "profile", "id": "qa-c80", "reason": "Compare shape pressure"},
                {"kind": "hypothesis", "id": "gemm/qa-c40/0", "reason": "Use split-K Triton only on the hot shape"},
            ]
            rows = [{"task": "gemm", "case": case, "device": "0", "headroom_proxy_pct": 18}
                    for case in ("qa-c40", "check-qa-c40")]
            with mock.patch("rsinfer_tune.workflow.operator_weights", return_value=rows), \
                 mock.patch("rsinfer_tune.workflow.compact_profiles", return_value={}), \
                 mock.patch("rsinfer_tune.workflow.observed_routes", return_value={}):
                candidate = c.objective_kernel_trial()
            self.assertEqual(candidate["trial"], "t002-kernel")
            self.assertEqual(candidate["action"]["attempt"], 2)
            self.assertIn("split-K", candidate["action"]["direction"])
            c.collect.assert_called_once_with(c.current, "objective-review-original-1", ["qa-c80"])
            self.assertEqual(c.planner.search_kernel.call_args.args[2]["recent"][0]
                             ["measured_kernel_comparison"]["shapes"]["bias"]["worst_pair_pct"], -9.42)

    def test_gpu_marker_task_rejects_python_wrapper_before_measurement(self):
        from rsinfer_tune.workflow import Campaign

        c = Campaign.__new__(Campaign)
        task = SimpleNamespace(id="gemm", files=("engine/kernels/reference/ops.py",), gpu_marker_required=True)
        c.cfg = SimpleNamespace(tasks=(task,))
        c.current = SimpleNamespace(engagements=(), rev=SimpleNamespace(commit="base"))
        c.state = {"actions_seen": []}
        raw = {"kind": "patch", "hypothesis": "Change the launch", "trace_marker": "tune_probe",
               "edits": [{"path": task.files[0], "old": "def linear(x): pass",
                          "new": "def linear_tune_probe(x): return torch.mm(x, x)"}]}
        with self.assertRaisesRegex(TuneError, "Triton GPU entrypoint"):
            c.validated_proposal(raw, {"action": {}}, task)
        raw["edits"][0]["new"] = "@triton.jit\ndef linear_tune_probe(x):\n    pass"
        self.assertEqual(c.validated_proposal(raw, {"action": {}}, task)["kind"], "patch")

    def test_paired_routes_reject_search_only_and_low_headroom_operators(self):
        from rsinfer_tune.profile import paired_routes

        rows = [{"task": task, "case": case, "headroom_proxy_pct": score}
                for task, case, score in (("gemm", "qa-c40", 14), ("gemm", "check-qa-c40", 11),
                                          ("conv", "qa-c40", 16), ("norm", "qa-c40", 3),
                                          ("norm", "check-qa-c40", 0.8))]
        found, = paired_routes(rows, "qa-c40", "check-qa-c40", 2)
        self.assertEqual(found["task"], "gemm")
        self.assertEqual(found["paired_headroom_pct"], 11)

    def test_clean_profile_cache_rematches_full_trace_and_separates_modes_and_flags(self):
        from rsinfer_tune.workflow import Campaign

        with tempfile.TemporaryDirectory() as d:
            c = Campaign.__new__(Campaign)
            c.root = Path(d)
            c.cfg = SimpleNamespace(profile=SimpleNamespace(objective_routing=True), gpu_count=1,
                                    workload=lambda name: SimpleNamespace(id=name))
            c.event = mock.Mock()
            c.runner = SimpleNamespace(guarded=lambda label, path, fn: (fn(path), path))
            def capture(variant, w, patterns, out, **kwargs):
                trace = {"devices": {"0": {"kernel_ns": 100,
                                           "kernel_totals": [["dominant", 99, 90], ["marker", 3, 10]],
                                           "top": [{"name": "dominant"}], "matches": {}}}}
                write_json(out / "trace.json", trace)
                return trace
            c.capture_profile = mock.Mock(side_effect=capture)
            v = SimpleNamespace(name="original", rev=SimpleNamespace(commit="same"), flags={"x": 1})
            c.profile_sample(v, "qa-c40", {}, c.root / "first", "original")
            trace, path = c.profile_sample(v, "qa-c40", {"m": "marker"}, c.root / "second", "same")
            self.assertEqual(path, c.root / "first")
            self.assertEqual(trace["devices"]["0"]["matches"]["m"]["calls"], 3)
            self.assertEqual(c.capture_profile.call_count, 1)
            c.profile_sample(v, "qa-c40", {}, c.root / "diag", "diagnostic", diagnostic=True)
            v.flags = {"x": 2}
            c.profile_sample(v, "qa-c40", {}, c.root / "different", "changed")
            self.assertEqual(c.capture_profile.call_count, 3)

    def test_history_publishes_each_conclusion_and_only_excludes_exact_measured_negative_configs(self):
        from rsinfer_tune.experiment_history import publish, relevant

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run-fixture"
            knowledge = root / "knowledge"
            write_json(run / "run_meta.json", {"engine": "rsinfer", "source_commit": "base"})
            write_json(run / "input_config.json", {"engine": "rsinfer", "gpu_product": "L20", "model_path": "/models/test"})
            state = {"knowledge": {"scope": "exact"}, "records": []}
            row = {"trial": "t001-config", "status": "rejected", "kind": "config", "parent_commit": "base",
                   "parent_flags": {"x": 1}, "flags": {"x": 2}, "failure_stage": "serving_ab",
                   "action": {"id": "x2"}, "gain_pct": -1.0, "violations": ["throughput fell"]}
            state["records"].append(row)
            publish(knowledge, run, state=state, status={"state": "running"})
            self.assertIn("t001-config", (run / "experience.md").read_text())
            state["records"].append({**row, "trial": "t002-config", "reason": "Connection refused", "flags": {"x": 3}})
            publish(knowledge, run, state=state, status={"state": "running"})
            self.assertIn("t002-config", (run / "experience.md").read_text())
            found, rejected = relevant(knowledge, "L20", "rsinfer", "test", "exact")
            self.assertEqual([item["trial"] for item in found], ["t001-config"])
            self.assertEqual([item["flags"] for item in rejected], [{"x": 2}])
            related, rejected = relevant(knowledge, "L20", "rsinfer", "test", "different")
            self.assertEqual(related[0]["comparison_scope"], "related")
            self.assertEqual(rejected, [])

    def test_shared_settings_and_phase_selection(self):
        from rsinfer_tune.config import cases
        from rsinfer_tune.scenarios import configured_matrix

        spec = {"scenarios": ["qa", "text-generation"], "concurrencies": [3, 9, 12], "requests": [13, 19]}
        plan, primaries = configured_matrix(spec, ROOT)
        self.assertEqual(primaries, {"search": "text-generation-c3",
                                     "double_check": "check-text-generation-c3"})
        for phase, count in zip(("search", "double_check"), spec["requests"]):
            values = [(r["concurrency"], r["requests"]) for r in plan[phase]]
            self.assertEqual(values, [(c, count) for c in (3, 9, 12) for _ in range(2)])
        with self.assertRaisesRegex(TuneError, "duplicate scenario_matrix concurrency"):
            configured_matrix({**spec, "concurrencies": [3, 3, 9]}, ROOT)
        with self.assertRaisesRegex(TuneError, "largest concurrency"):
            configured_matrix({**spec, "requests": [11, 19]}, ROOT)
        with self.assertRaisesRegex(TuneError, "search_requests, double_check_requests"):
            configured_matrix({**spec, "requests": [13, 19, 41]}, ROOT)
        search, double = (tuple(Workload.parse(row, ROOT, "rsinfer") for row in plan[key])
                          for key in ("search", "double_check"))
        cfg = SimpleNamespace(workloads=search, double_check_workloads=double,
                              double_check_primary=primaries["double_check"],
                              policy=Policy.parse({"primary": primaries["search"]}, [w.id for w in search]))
        self.assertEqual(cases(cfg), search)
        self.assertEqual(cases(cfg, short=True), double)
        self.assertEqual(cases(cfg, final=True), double)
        a = {w.id: {**{k: 100 for k in METRICS}, "completed": w.requests,
                    "total_input_tokens": w.requests * w.input_len,
                    "total_output_tokens": w.requests * w.output_len} for w in double}
        b = {key: {**row, "output_throughput": 110} for key, row in a.items()}
        result = compare_serving([[a, b, a]], cfg, short=True, protocol="ABA")
        self.assertTrue(result["passed"])
        self.assertEqual(result["primary_workload"], "check-text-generation-c3")
        result = compare_serving([[a, b, a]], cfg, final=True, protocol="ABA")
        self.assertTrue(result["passed"])
        self.assertEqual(list(result["workloads"]), [w.id for w in double])
        self.assertEqual(result["primary_workload"], "check-text-generation-c3")


if __name__ == "__main__":
    unittest.main()
