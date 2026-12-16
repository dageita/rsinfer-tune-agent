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
            raw["policy"].pop("primary", None)
            raw["profile"].pop("workloads", None)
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

    def test_trial_budget_accepts_large_integers_and_keeps_defaults(self):
        from rsinfer_tune.config import Policy
        for budget in (1000, 1000000):
            policy = Policy.parse({"max_trials": budget}, ["qa"])
            self.assertEqual(policy.max_trials, budget)
            self.assertEqual(policy.patience, budget)
            self.assertEqual(policy.config_trials, 4)
        self.assertEqual(Policy.parse({}, ["qa"]).max_trials, 8)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(TuneError):
                Policy.parse({"max_trials": invalid}, ["qa"])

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
            a = SimpleNamespace(name="original", flags={}, rev=SimpleNamespace(commit="base"))
            b = SimpleNamespace(name="candidate", flags={}, rev=SimpleNamespace(commit="candidate"))
            c.original = a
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
            first, second = c.runner.serving_leg.call_args_list
            self.assertEqual(first.kwargs["reuse_search_from"], [c.root / "baseline"])
            self.assertEqual(second.kwargs["reuse_search_from"], ())
            c.state["records"] = [{"artifact": "trials/t001-kernel", "status": "promoted",
                                   "parent_commit": a.rev.commit, "parent_flags": a.flags,
                                   "commit": b.rev.commit, "flags": b.flags}]
            self.assertEqual(c.search_control_sources(b), [c.root / "trials/t001-kernel/ab/block-01/b1"])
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

    def test_unmeasured_model_stop_preserves_route_and_refreshes_after_paired_capture(self):
        from rsinfer_tune.workflow import Campaign, Variant

        with tempfile.TemporaryDirectory() as temp:
            c = Campaign.__new__(Campaign)
            c.root = Path(temp)
            c.current = Variant(SimpleNamespace(id="base", commit="base"), {}, "original")
            task = SimpleNamespace(id="gemm", max_attempts=3, manual_actions=(), focus="GEMM")
            other_task = SimpleNamespace(id="prefill", max_attempts=3, manual_actions=(), focus="Prefill hotspot")
            workloads = {
                name: Workload.parse({"id": name, "requests": 80, "concurrency": int(name.rsplit("c", 1)[1]),
                                      "output_len": 8, "role": "prefill" if "document" in name else "decode"},
                                     ROOT, "rsinfer")
                for name in ("qa-c40", "qa-c6", "check-qa-c40", "check-qa-c6", "document-c40", "check-document-c40")
            }
            c.cfg = SimpleNamespace(
                tasks=(task, other_task), engine="rsinfer", gpu_product="L20",
                workloads=tuple(workloads[k] for k in ("qa-c40", "qa-c6", "document-c40")),
                double_check_workloads=tuple(workloads[k] for k in ("check-qa-c40", "check-qa-c6", "check-document-c40")),
                double_check_primary="check-qa-c40",
                profile=SimpleNamespace(objective_routing=True, min_headroom_pct=0.5),
                llm=SimpleNamespace(phase_guidance=True, allow_patches=True, max_calls=100),
                policy=SimpleNamespace(primary="qa-c40", objective="output_throughput", min_gain_pct=2,
                                       max_trials=100, optimization_goal="Raise GEMM throughput"))
            profile = {"representative_device": "0", "devices": {"0": {"top": []}}}
            c.state = {"profiles": {k: profile for k in ("qa-c40", "check-qa-c40")},
                       "stopped": [], "attempted": {"gemm": 1}, "records": []}
            c.sources, c.control, c.event, c.save = (mock.Mock() for _ in range(4))
            route = {"task": "gemm", "case": "qa-c40", "device": "0"}
            pending = {"trial": "t001-kernel", "kind": "kernel", "parent": c.describe(c.current),
                       "action": {"route": route, "direction": "Replace the CUTLASS symbol",
                                  "proposal_origin": "external_model"}, "steps": {}}
            c.state["pending"] = pending
            c.proposal = mock.Mock(return_value={"kind": "stop", "hypothesis": "The library symbol is external"})
            c.run_trial(pending)
            self.assertEqual(c.state["stopped"], [])
            self.assertEqual(c.state["attempted"]["gemm"], 0)
            self.assertEqual(c.trials, 0)
            self.assertIsNone(c.state["pending"])

            c.collect = mock.Mock(return_value={k: profile for k in ("qa-c6", "check-qa-c6")})
            c.planner = mock.Mock(available=True, calls=5)
            c.planner.search_kernel.side_effect = [
                {"kind": "stop", "reason": "No alternate launch inferred from C40"},
                {"kind": "hypothesis", "id": "gemm/qa-c6/0", "reason": "Specialize the observed small-M shapes"},
            ]

            def weights(profiles, *_):
                return [{"task": "prefill" if "document" in case else "gemm", "case": case,
                         "device": "0", "headroom_proxy_pct": 18} for case in profiles]

            with mock.patch("rsinfer_tune.workflow.operator_weights", side_effect=weights), \
                 mock.patch("rsinfer_tune.workflow.compact_profiles", return_value={}), \
                 mock.patch("rsinfer_tune.workflow.observed_routes", return_value={}):
                candidate = c.objective_kernel_trial()
            first, second = c.planner.search_kernel.call_args_list
            self.assertIn("gemm/qa-c40/0", first.args[0])
            self.assertFalse(first.args[2]["untested_declines"]["gemm/qa-c40/0"][0]["performance_measured"])
            self.assertIn("gemm/qa-c6/0", second.args[0])
            c.collect.assert_called_once_with(c.current, "objective-review-original-1", ["qa-c6", "check-qa-c6"])
            self.assertEqual(candidate["trial"], "t001-kernel")
            self.assertEqual(candidate["action"]["route"]["acceptance_case"], "check-qa-c6")
            self.assertEqual(c.cfg.policy.primary, "qa-c40")

            # Reproduce a second stop after the first alternate concurrency has been profiled.
            c.state["pending"] = None
            declines = c.state["kernel_declines"]["original"]["gemm/qa-c40/0"]
            declines.append({"direction": "Fuse another module", "reason": "Outside the scope", "performance_measured": False})
            c.collect.reset_mock()
            c.collect.return_value = {k: profile for k in ("document-c40", "check-document-c40")}
            c.planner.guide.return_value = {"routes": [], "reason": "No mechanism at the primary workload"}
            c.planner.search_kernel.side_effect = [
                {"kind": "stop", "reason": "The GEMM task is exhausted"},
                {"kind": "stop", "reason": "Still no GEMM mechanism"},
            ]
            with mock.patch("rsinfer_tune.workflow.operator_weights", side_effect=weights), \
                 mock.patch("rsinfer_tune.workflow.compact_profiles", return_value={}), \
                 mock.patch("rsinfer_tune.workflow.observed_routes", return_value={}):
                candidate = c.objective_kernel_trial()
            c.collect.assert_called_once_with(c.current, "objective-review-original-2", ["document-c40", "check-document-c40"])
            self.assertEqual(candidate["action"]["route"]["task"], "prefill")
            self.assertEqual(c.trials, 0)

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

    def test_exhausted_operator_continues_to_trial_budget_and_rotates_on_decline(self):
        from rsinfer_tune.workflow import Campaign, Variant
        from rsinfer_tune.exploration import LEADS

        with tempfile.TemporaryDirectory() as temp:
            c = Campaign.__new__(Campaign)
            c.root = Path(temp)
            c.current = Variant(SimpleNamespace(id="base", commit="base"), {}, "original")
            c.cfg = SimpleNamespace(
                tasks=(), engine="rsinfer", double_check_primary="check-qa",
                profile=SimpleNamespace(min_headroom_pct=0.5, objective_routing=True),
                llm=SimpleNamespace(edit_scope="repository", phase_guidance=True, allow_patches=True, max_calls=1000),
                policy=SimpleNamespace(primary="qa", objective="output_throughput", min_gain_pct=2,
                                       optimization_goal="Raise throughput", max_trials=100))
            profile = {"representative_device": "0", "devices": {"0": {"top": []}}}
            c.state = {"profiles": {"qa": profile, "check-qa": profile}, "pending": None, "knowledge": {},
                       "records": [{"kind": "kernel", "action": {}} for _ in range(3)]}
            c.sources, c.event, c.save = mock.Mock(), mock.Mock(), mock.Mock()
            c.sources.repository_files.return_value = ["engine/" + paths[1] for paths in LEADS.values()]
            c.planner = mock.Mock(available=True, calls=11)
            c.planner.guide.return_value = {"routes": [], "reason": "nothing"}
            c.objective_route_choices = mock.Mock(return_value=({}, {"gemm": 3}))
            c.explore_objective_routes = mock.Mock(return_value=None)
            c.proposal = mock.Mock(return_value={"kind": "stop", "hypothesis": "no useful patch"})
            with mock.patch("rsinfer_tune.workflow.compact_profiles", return_value={}):
                first = c.kernel_trial()
                self.assertIs(c.kernel_trial(), first)
                c.run_trial(first)
                self.assertEqual(c.trials, 3)
                for i in range(4, 101):
                    p = c.kernel_trial()
                    self.assertEqual(p["trial"], f"t{i:03d}-kernel")
                    self.assertEqual(p["action"]["route"]["acceptance_case"], "check-qa")
                    c.state["records"].append(p)
                    c.state["pending"] = None
                self.assertIsNone(c.kernel_trial())
                history = c.state["serving_exploration"]["original"]
                self.assertIn("skipped", history[0])
                self.assertEqual({row["lead"] for row in history[:len(LEADS)]}, set(LEADS))
                c.explore_objective_routes.assert_called_once()

    def test_repository_patch_uses_both_serving_stages_for_a_cross_unit_change(self):
        from rsinfer_tune.workflow import Campaign, Variant

        with tempfile.TemporaryDirectory() as temp:
            c = Campaign.__new__(Campaign)
            c.root = Path(temp)
            c.original = c.current = Variant(SimpleNamespace(id="base", commit="base"), {}, "original")
            task = SimpleNamespace(id="gemm", files=("engine/kernels/reference/ops.py",),
                                   unit="kernels.reference", gpu_marker_required=False)
            c.cfg = SimpleNamespace(tasks=(task,), llm=SimpleNamespace(edit_scope="repository"),
                                    policy=SimpleNamespace(primary="qa", objective="output_throughput",
                                                           max_trials=10, blocks=1),
                                    profile=SimpleNamespace(objective_routing=True, reprofile_each_round=False))
            c.runner = SimpleNamespace(live_enabled=False)
            c.sources, c.event, c.save, c.restore_records, c.publish_experience = (mock.Mock() for _ in range(5))
            c.sources.attempt.return_value = SimpleNamespace(id="candidate", commit="candidate")
            c.sources.patch.return_value = "cross-unit change"
            c.kernel_gate, c.engagement = mock.Mock(), mock.Mock()
            route = {"task": "gemm", "case": "qa", "device": "0", "acceptance_case": "check-qa"}
            pending = {"trial": "t001-kernel", "kind": "kernel", "parent": c.describe(c.current),
                       "action": {"route": route}, "steps": {}}
            c.state = {"records": [], "pending": pending, "attempted": {"gemm": 1}, "stale": 0}
            c.proposal = mock.Mock(return_value={
                "kind": "patch", "hypothesis": "Fuse across the projection caller", "trace_marker": "tune_fused1",
                "edits": [{"path": "engine/models/qwen38/unit.py", "old": "previous", "new": "fused"}],
            })
            outcome = {"artifact": "trials/evidence", "passed": True, "violations": [],
                       "workloads": {"qa": {"output_throughput": {"gain_pct": 3}}}}
            c.validation = mock.Mock(return_value=outcome)
            with mock.patch("rsinfer_tune.workflow.scenario_feedback", return_value=[]):
                c.run_trial(pending)
            c.kernel_gate.assert_not_called()
            c.engagement.assert_not_called()
            self.assertEqual([call.kwargs.get("short", False) for call in c.validation.call_args_list], [False, True])
            row, = c.state["records"]
            self.assertEqual(row["kernel_validation"], "serving_ab_and_parity")
            self.assertEqual(row["edited_files"], ["engine/models/qwen38/unit.py"])
            self.assertEqual(row["status"], "promoted")

    def test_linear_proposal_rejects_wrong_layout_and_invalid_triton_launch(self):
        from rsinfer_tune.source import validate_python_edit

        name = "engine/kernels/reference/ops.py"
        layout = """def project(weight, cache):
    wt = cache
    if wt is None:
        wt = weight.t().contiguous()
    N = wt.shape[0]
    return N
"""
        with self.assertRaisesRegex(TuneError, "axis 1"):
            validate_python_edit("", layout, name)
        validate_python_edit("", layout.replace("wt.shape[0]", "wt.shape[1]"), name)
        with self.assertRaisesRegex(TuneError, "PYTHONPATH"):
            validate_python_edit("", "from engine.kernels.reference import ops", name)
        launch = "def gemm(): pass\ngemm[(1,)]()"
        with self.assertRaisesRegex(TuneError, "plain function"):
            validate_python_edit("", launch, name)
        validate_python_edit("", "import triton\n@triton.jit\n" + launch, name)

    def test_model_repairs_an_incomplete_patch_without_consuming_a_trial(self):
        from copy import deepcopy
        from rsinfer_tune.source import Sources
        from rsinfer_tune.workflow import Campaign

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "kernel.py"
            source = "def linear(x): return x"
            path.write_text(source)
            task = SimpleNamespace(id="gemm", files=("kernel.py",), manual_actions=(), ncu_command=(),
                                   unit=None, shapes={}, focus="", gpu_marker_required=False)
            c = Campaign.__new__(Campaign)
            c.root = root
            c.cfg = SimpleNamespace(gpu_product="L20", engine="rsinfer", tasks=(task,),
                                    policy=SimpleNamespace(objective="output_throughput", optimization_goal=""))
            c.current = SimpleNamespace(flags={}, engagements=(), rev=SimpleNamespace(path=root, commit="base"))
            c.state = {"actions_seen": [], "knowledge": {}, "profiles": {}, "records": []}
            c.runner = SimpleNamespace(specs={})
            c.sources = Sources.__new__(Sources)
            c.sources.snippets = mock.Mock(return_value={})
            c.sources._file = mock.Mock(return_value=path)
            c.event = mock.Mock()
            contexts = []

            def suggest(ctx, **kwargs):
                contexts.append(deepcopy(ctx))
                marker = ctx["required_trace_marker"]
                helper = f"linear_impl_{marker}"
                call = f"def linear(x):\n    return {helper}(x) if _HAS_TRITON else x"
                edits = [{"path": path.name, "old": source, "new": call}]
                if len(contexts) == 2:
                    edits.append({"path": path.name, "old": call, "new":
                                  f"_HAS_TRITON = True\n\ndef {helper}(x): return x\n\n{call}"})
                return {"kind": "patch", "trace_marker": marker, "hypothesis": "Use a small-M tile", "edits": edits}

            c.planner = SimpleNamespace(available=True, suggest=suggest)
            pending = {"trial": "t003-kernel", "action": {"attempt": 1, "route": {}}}
            with mock.patch("rsinfer_tune.workflow.compact_profiles", return_value={}):
                action = c.proposal(pending, task, root)
            self.assertEqual(c.trials, 0)
            self.assertEqual(len(action["edits"]), 2)
            self.assertIn("_HAS_TRITON", contexts[1]["repair_error"])
            self.assertIn("linear_impl_", contexts[1]["repair_error"])
            self.assertEqual(path.read_text(), source)
            c.event.assert_called_once()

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

    def test_serving_patch_contracts_and_legacy_startup_feedback(self):
        from rsinfer_tune.experiment_history import prior_startup_failure
        from rsinfer_tune.source import validate_python_edit

        model = "engine/models/qwen38/unit.py"
        bad = "def load(self, i):\n    v = self._views[i]\n    return v['weight']"
        with self.assertRaisesRegex(TuneError, "Views"):
            validate_python_edit("", bad, model)
        validate_python_edit("", bad.replace("v[", "v.buffers()["), model)
        paged = "engine/layers/attn/paged.py"
        bad = "def prepare(m, lengths, rows):\n    total = sum(lengths)\n    m._layout_key = total"
        with self.assertRaisesRegex(TuneError, "KV layout"):
            validate_python_edit("", bad, paged)
        validate_python_edit("", bad.replace("sum(lengths)", "tuple(rows), tuple(lengths)"), paged)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "trials/t002-kernel/ab/block-01/b1/qa/rsinfer-run/control/control.json"
            write_json(path, {"result": {"diagnostics": [{"severity": "error", "code": "supervisor.unit_failed",
                        "reason": "TypeError: Views at /tmp/snapshots/abc/engine/models/qwen38/unit.py:198"}]}})
            row = {"reason": f"RSInfer failed to commit a loopback startup: {path}"}
            self.assertIn("TypeError: Views at engine/models/qwen38/unit.py:198", prior_startup_failure(root, row))

    def test_runtime_repair_is_bounded_and_survives_resume(self):
        from rsinfer_tune.workflow import Campaign, Variant

        c = Campaign.__new__(Campaign)
        c.current = Variant(SimpleNamespace(id="base", commit="base"), {}, "original")
        c.cfg = SimpleNamespace(engine="rsinfer", tasks=(), llm=SimpleNamespace(allow_patches=True),
                                policy=SimpleNamespace(max_trials=3, optimization_goal="throughput"),
                                profile=SimpleNamespace(objective_routing=True))
        c.root, c.planner, c.event, c.save = Path("."), mock.Mock(available=True), mock.Mock(), mock.Mock()
        c.objective_kernel_trial = mock.Mock(return_value=None)
        row = {"trial": "t001-kernel", "kind": "kernel", "status": "rejected", "parent": "original",
               "action": {"proposal_origin": "external_model", "discovered": True,
                          "route": {"task": "serving-projection", "serving_lead": "projection", "attempt": 1}},
               "reason": "kernel gate: latency regression"}
        c.state = {"records": [row], "pending": None, "serving_exploration": {"original": []}}
        self.assertIsNone(c.kernel_trial())
        row["reason"] = "RSInfer startup aborted: TypeError: Views"
        repair = c.kernel_trial()
        self.assertEqual(repair["action"]["repair_of"], "t001-kernel")
        self.assertIn("TypeError: Views", repair["action"]["direction"])
        self.assertIs(c.kernel_trial(), repair)
        c.state["pending"] = None
        self.assertIsNone(c.kernel_trial())
        c.state["records"].append({**row, "action": repair["action"], "repair_offered": False})
        self.assertIsNone(c.kernel_trial())

    def test_projection_direction_uses_actual_edit(self):
        from rsinfer_tune.exploration import serving_mechanism

        code = 'packed = torch.cat([w["in_proj_qkvz.weight"], w["in_proj_ba.weight"]])'
        self.assertEqual(serving_mechanism([{"old": "pass", "new": code}])[0], "projection")
        self.assertEqual(serving_mechanism([{"old": code, "new": code + "\npass"}]), (None, None))

    def test_exhausted_leads_cool_down_then_reenter(self):
        from rsinfer_tune.exploration import frontier, LEADS
        files = ["engine/" + paths[1] for paths in LEADS.values()]
        rejected = [{"lead": name, "skipped": "no evidence"} for name in LEADS] * 2
        self.assertEqual(set(frontier(files, rejected)), {"open"})
        self.assertIn("mlp", frontier(files, rejected + [{"lead": "open"}] * 24))

    def test_serving_patch_rejects_broken_tensor_helpers(self):
        from rsinfer_tune.source import validate_python_edit
        path = "engine/layers/attn/paged.py"
        helper = 'def fill() -> torch.Tensor:\n    """fill"""'
        with self.assertRaisesRegex(TuneError, "returns None"):
            validate_python_edit("", helper, path)
        validate_python_edit("import torch", "import torch\n" + helper + "\n    return torch.zeros(1)", path)
        with self.assertRaisesRegex(TuneError, "empty placeholder"):
            validate_python_edit("import torch", "import torch\nx = torch.frombuffer(bytearray(0))", path)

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
