"""Run the pinned AKA SDK in a separate interpreter under the runner's GPU lease."""
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

PIN = "e6e2926d5251c7b815597af165d6396c42e4001c"
SDK = Path(__file__).resolve().parents[1] / "local-bench" / ("aka-" + PIN) / "src"
OPS = Path("kernels/reference/ops.py")


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2))
    temp.replace(path)


def main():
    sys.path.insert(0, str(SDK))
    import aka

    if sys.argv[1] == "export":
        directory, receipt, candidate = map(Path, sys.argv[2:5])
        evidence = json.loads(receipt.read_text())
        job = aka.job(evidence["task_id"], root=directory / "tasks")
        published = job.service.submit_candidate(job.id, evidence["id"])
        dest = directory / "export"
        if not dest.exists():
            job.export(published["candidate_id"], dest)
        if (dest / "source" / OPS).read_bytes() != (candidate / "engine" / OPS).read_bytes():
            raise RuntimeError("AKA export differs from the measured RSInfer patch")
        write(directory / "publication.json", published)
        return

    directory, base, candidate, out = map(Path, sys.argv[1:5])
    role = sys.argv[5]
    directory.mkdir(parents=True, exist_ok=True)
    root = directory / "tasks"
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        for name, source in (("baseline", base), ("seed", candidate)):
            target = stage / name / OPS
            target.parent.mkdir(parents=True)
            shutil.copyfile(source / "engine" / OPS, target)
        contract = stage / "contract"
        contract.mkdir()
        for name in ("aka_linear.py", "rsinfer_bf16_linear.py"):
            shutil.copyfile(Path(__file__).parent / "evaluators" / name, contract / name)
        write(contract / "contract.json", {"adapter": "command", "config": {
            "command": [sys.executable, "-I", "{contract}/aka_linear.py", "{candidate}"],
            "instructions": "BF16 linear on CUDA, FP32 oracle, bias, eager and graph replay, seeds 41 and 109.",
            "delivery": {"entry": str(OPS) + ":linear"}}})
        workload = {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "weights": json.loads(os.environ["TUNE_SHAPES"]),
                    "shapes": json.loads(Path(os.environ["TUNE_SHAPE_SPEC"]).read_text())}
        job = aka.submit(contract=contract, baseline=stage / "baseline", seed=stage / "seed",
                         workload=workload, execution={"backend": "local", "timeout_s": int(sys.argv[6])},
                         objective={"metrics": [{"name": "latency_us", "direction": "minimize", "unit": "us"}]},
                         agent={}, root=root, key="rsinfer-linear-v1", start=False)
    job = aka.job(job.id, root=root)
    metadata = {"task_id": job.id, "contract_id": job.results()["contract_id"], "sdk": PIN}
    write(directory / "job.json", metadata)
    result = job.service.measure(job.id, role=role)
    write(out / "aka.json", {**metadata, **result})
    assessment = result.get("assessment") or {}
    if assessment.get("verdict") != "pass" or not assessment.get("complete"):
        payload = (result.get("receipt") or {}).get("payload") or {}
        diagnostic = payload.get("stderr") or payload.get("stdout") or assessment.get("reason")
        raise RuntimeError(f"AKA {role} {result.get('id')} failed: {str(diagnostic)[-2400:]}")
    times = assessment["details"]["latency_us"]
    write(out / "kernel.json", {"revision": os.environ["TUNE_REVISION"], "shapes": {
        key: {"correct": True, "latency_us": value} for key, value in times.items()}})


if __name__ == "__main__":
    main()
