"""Judge a `deepep-td-k26-k28-002` bundle (owner list 79 item 3c, #2597).

Every output of every rank and every repeat must equal, bit for bit, the pure-Python model of
runner.py: the reference model for the two positive tests, the control's own model for the three
controls. The CPU tests check that each control model differs from the reference model on the
outputs it targets. DL-03 platform records are required first.
Usage: python3 -B judge.py <bundle> --request-commit <40-hex sha> [--format markdown]
"""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from gpurun.platform_facts import require_platform  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402

_spec = importlib.util.spec_from_file_location("deepep_td_k26_k28_002_runner", HERE / "runner.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def encode(dtype, values):
    """Tensor bytes of model values; None is the output's sentinel (a cell the kernels leave unwritten)."""
    blank = tensorfile.sentinel_bytes(dtype)
    if dtype == "int32":
        return b"".join(blank if v is None else struct.pack("<i", v) for v in values)
    return b"".join(blank if v is None else gen_inputs.encode_float(dtype, v) for v in values)


def expected(test, control):
    """Per rank, {output name: bytes} of the model with `control` applied."""
    x, mask = runner.decode_inputs(test)
    dtypes = {spec["name"]: spec["dtype"] for spec in test["outputs"]}
    return [{name: encode(dtypes[name], values) for name, values in rank_out.items()}
            for rank_out in runner.model(test["launch"], x, mask, control)]


def load_json(path):
    if not path.is_file():
        raise ValueError(f"missing {path.name}")
    return json.loads(path.read_text())


def judge_test(bundle, test, status):
    if status != "ok":
        return False, f"status {status}"
    folder = Path(bundle) / test["id"]
    meta = load_json(folder / "meta.json")
    runs = meta.get("runs")
    if meta.get("status") != "ok" or not isinstance(runs, list) or len(runs) != test["repeats"]:
        return False, "short or failed repeats"
    want = expected(test, test["launch"]["control"])
    bad = 0
    for rep, record in enumerate(runs):
        if record.get("status") != "ok" or record.get("rank_status") != ["ok"] * test["ranks"]:
            return False, f"repeat {rep} failed"
        for rank in range(test["ranks"]):
            for spec in test["outputs"]:
                key = f"rank{rank}/{spec['name']}"
                digest = record.get("outputs", {}).get(key)
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    return False, f"repeat {rep}: no digest for {key}"
                tensor = tensorfile.read(folder / "out" / key / f"{digest}.tensor", digest)
                if (tensor.dtype, list(tensor.shape)) != (spec["dtype"], spec["shape"]):
                    return False, f"repeat {rep}: wrong dtype or shape for {key}"
                bad += tensor.data != want[rank][spec["name"]]
    return bad == 0, f"{bad} mismatching output tensors"


def judge(bundle, request_commit):
    if not re.fullmatch(r"[0-9a-f]{40}", request_commit):
        raise ValueError("request_commit must be a 40-hex sha")
    batch = json.loads((HERE / "batch.json").read_text())
    if batch != runner.build_batch():
        raise ValueError("batch.json drift against runner.build_batch()")
    manifest = load_json(Path(bundle) / "manifest.json")
    if (manifest.get("batch_id"), manifest.get("mode")) != (runner.BATCH_ID, "dist"):
        raise ValueError("bundle is not this dist batch")
    if manifest.get("request_commit") != request_commit:
        raise ValueError("bundle was run at another commit")
    require_platform(batch, bundle)
    rows = []
    for test in batch["tests"]:
        ok, detail = judge_test(bundle, test, manifest.get("tests", {}).get(test["id"]))
        rows.append(dict(test=test["id"], control=test["launch"]["control"], ok=ok, detail=detail))
    return dict(batch_id=runner.BATCH_ID, request_commit=request_commit,
                passed=all(r["ok"] for r in rows), rows=rows)


def markdown(result):
    lines = [f"## `{result['batch_id']}` at `{result['request_commit'][:9]}`: "
             f"{'PASS' if result['passed'] else 'FAIL'}", "",
             "| Test | Control | Detail | Result |", "| --- | --- | --- | --- |"]
    for r in result["rows"]:
        lines.append(f"| `{r['test']}` | {r['control'] or 'none'} | {r['detail']} | {'ok' if r['ok'] else 'FAIL'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--request-commit", required=True)
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args()
    result = judge(args.bundle, args.request_commit)
    print(markdown(result) if args.format == "markdown" else json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 1)
