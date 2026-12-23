"""Judge one source pair from #2586 or #2673. Both bundles must come from the same main commit."""
import argparse
import json
import math
from pathlib import Path
import re

from paired_gpu import B, BATCHES, D, DEPTH, ITERS, LOG, M, N, PAIRS, S, SOFT, TAU, request
from paired_gpu import GK, GN, SB, V36
from gpurun import env, run
from gpurun.platform_facts import require_platform
from interp import gen_inputs, tensorfile
from interp.compare import compare, decode


def rows(values, stride):
    return [values[i:i + stride] for i in range(0, len(values), stride)]


def weights(logits, cols):
    z = rows([x / TAU for x in logits], cols)
    v = [0.] * cols
    for _ in range(ITERS):
        u = [-math.log(sum(math.exp(x + y) for x, y in zip(row, v))) for row in z]
        v = [-math.log(sum(math.exp(x + y) for x, y in zip(col, u))) for col in zip(*z)]
    return [[math.exp(x + a + b) for x, b in zip(row, v)] for row, a in zip(z, u)]


def product(w, x):
    return [sum(a * b for a, b in zip(row, col)) for row in w for col in zip(*rows(x, D))]


def formula(family, matrix, x, *params, wrong=False):
    """Independent CPU formulas for the requested inputs, including the wrong-base control."""
    if family == V36:
        if params:
            rhs, = params
            cols = list(zip(*rows(rhs, GN)))
            return [math.fsum(a * b for a, b in zip(row, col, strict=True))
                    for row in rows(x, GK) for col in cols]
        # The scale itself is BF16, not the real constant used in the proof.
        scale = decode(tensorfile.Tensor("bf16", (1,), gen_inputs.encode_float("bf16", math.log2(math.e))))[0][0]
        result = []
        for row in rows(x, SB):
            e = [1. if wrong else 2 ** ((a - max(row)) * scale) for a in row]
            total = math.fsum(e)
            result.extend(a / total for a in e)
        return result
    if family == LOG:
        return [0.] * len(x) if wrong else x
    if family == SOFT:
        result = []
        for row in rows(x, B):
            e = [1. if wrong else math.exp(a - max(row)) for a in row]
            result.extend(a / sum(e) for a in e)
        return result
    y, z = params
    if not matrix:
        scale = lambda t: 1. if wrong else math.exp(t / TAU)
        if family == DEPTH:
            return [a + scale(z[0]) * b for a, b in zip(x, y)]
        return [scale(t) * a for a in x for t in (y[0], z[0])]
    if family == DEPTH:
        w = weights(z, S)
        mix = [v for sample in rows(y, N * D) for v in product(list(zip(*w)), sample)]
        return [a + b for a, b in zip(x, mix)]
    r, w = weights(y, S), list(zip(*weights(z, N)))
    return [v for sample in rows(x, S * D) for v in product(r, sample) + product(w, sample)]


def reference(test, wrong=False):
    xs = [decode(gen_inputs.generate(s["dtype"], s["shape"], s["gen"]))[0] for s in test["inputs"]]
    args = test["launch"]
    values = formula(args["family"], args["op"].startswith("matrix"), *xs, wrong=wrong)
    out, = test["outputs"]
    data = b"".join(gen_inputs.encode_float(out["dtype"], x) for x in values)
    return tensorfile.Tensor(out["dtype"], out["shape"], data)


def read_bundle(batch, raw, commit):
    if run.load_batch(BATCHES / batch["batch_id"]) != batch:
        raise ValueError("batch or source drift")
    manifest = json.loads((raw / "manifest.json").read_text())
    machine = json.loads((raw / "env.json").read_text())
    if (not re.fullmatch("[0-9a-f]{40}", commit) or manifest["request_commit"] != commit
            or any(manifest[k] != batch[k] for k in ("batch_id", "mode", "protocol"))
            or set(manifest["tests"]) != {t["id"] for t in batch["tests"]}
            or manifest["limits_exceeded"] or manifest["env_mismatch"]
            or env.mismatches(batch["requires"], machine)
            or machine["gpus"][0]["sm"] != 90):
        raise ValueError("incomplete or mismatched request, limits, or environment")
    require_platform(batch, raw)
    results = {}
    for test in batch["tests"]:
        key = test["id"]
        folder = raw / key
        meta = json.loads((folder / "meta.json").read_text())
        if meta["compile_options"] != test["launch"]["compile_options"]:
            raise ValueError(f"{key}: compile options drift")
        if manifest["tests"][key] != "ok":
            results[key] = manifest["tests"][key]
            continue
        expected = {i["name"]: dict(sha256=i["sha256"], expected_sha256=i["sha256"], match=True)
                    for i in test["inputs"]}
        if meta["inputs"] != expected or meta["repeats"] != 1:
            raise ValueError(f"{key}: bad inputs or repeat count")
        tensor = tensorfile.read(folder / "out/y.tensor")
        out, = test["outputs"]
        if (meta["outputs"] != {"out/y.tensor": tensor.sha256()}
                or tensor.dtype != out["dtype"] or list(tensor.shape) != out["shape"]):
            raise ValueError(f"{key}: wrong output pin, dtype or dimensions")
        results[key] = tensor
    return results


def judge(family, tilelang, triton, commit):
    left, right = (request(family, lang) for lang in ("tilelang", "triton"))
    a, b = read_bundle(left, tilelang, commit), read_bundle(right, triton, commit)
    report = {}
    for test, other in zip(left["tests"], right["tests"], strict=True):
        key = test["id"]
        if key != other["id"] or test["inputs"] != other["inputs"] or test["outputs"] != other["outputs"]:
            raise ValueError("front-end pair drift")
        if isinstance(a[key], str) or isinstance(b[key], str):
            report[key] = dict(passed=False, status="inconclusive",
                               tilelang=a[key] if isinstance(a[key], str) else "ok",
                               triton=b[key] if isinstance(b[key], str) else "ok")
            continue
        negative = test["launch"]["control"]
        ref = reference(test)
        sentinel = test["outputs"][0]["sentinel"]
        pair = compare(a[key], b[key], sentinel)
        tile = compare(a[key], reference(test, wrong=True) if negative else ref, sentinel)
        tri = compare(b[key], ref, sentinel)
        ok = tile["passed"] and tri["passed"] and (pair["gate"] > 0 if negative else pair["passed"])
        report[key] = dict(passed=ok, expected_disagreement=negative, pair=pair, tilelang=tile, triton=tri)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=PAIRS)
    parser.add_argument("tilelang", type=Path)
    parser.add_argument("triton", type=Path)
    parser.add_argument("commit")
    parser.add_argument("--sharing", required=True, help="Foreign processes and pair sharing from GPU receipts")
    args = parser.parse_args()
    result = judge(args.family, args.tilelang, args.triton, args.commit)
    print(json.dumps(dict(family=args.family, commit=args.commit, sharing=args.sharing, tests=result), indent=2))
    raise SystemExit(0 if all(row["passed"] for row in result.values()) else 1)
