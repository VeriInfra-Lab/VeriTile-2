# VectorAdd on sm_90

[Issue #137](https://github.com/VeriInfra-Lab/VeriTile-2/issues/137) · [GPU run #1532](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1532) · [Batch](../batches/seq-smoke-001/batch.json)

All three VectorAdd outputs agree exactly with the GPU Torch reference, including
the unwritten trailing sentinel. With block size 256, the cases write 1 of 2,
256 of 257 and 257 of 258 FP32 elements respectively. They exercise a short
block, a full block and a second block with one live lane. All strict FP32
counts are zero. This batch covers only VectorAdd.

## Development-side verdict

The [exchange protocol](../../../documents/GpuExchangeProtocol.md) requires
equal write masks and matching NaN and signed infinity positions. Finite
values must satisfy `abs(gpu − ref) ≤ 0.01 + 0.01 × abs(ref)`. The FP32
diagnostic uses `0.00001 + 0.0001 × abs(ref)`. A dash marks an inapplicable
check. The comparison used the bundled Torch tensors.

| Family | Bit-identical | Within-tolerance | Failed |
| --- | ---: | ---: | ---: |
| `triton` | 3 | 0 | 0 |
| Total | 3 | 0 | 0 |

| Test | Output | GPU status | Against | Footprint | Exact | NaN / Inf | Gate 1e-2 | Strict fp32 | Max abs | Max rel | Max ULP | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| triton/vector_add/n1 | out | ok | torch | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 | pass |
| triton/vector_add/n256 | out | ok | torch | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 | pass |
| triton/vector_add/n257 | out | ok | torch | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 | pass |

## Provenance and integrity

- The [request revision](https://github.com/VeriInfra-Lab/VeriTile-2/commit/2264c19549d464dbb4383681efa42de34ae97034)
  ran on 2026-12-12 with one NVIDIA H800 PCIe (sm_90), CUDA 12.6,
  driver 565.57.01, Torch 2.9.1+cu126 and Triton 3.5.1.
- The [environment check](https://github.com/VeriInfra-Lab/VeriTile-2/tree/9882a59ea97fb7df618c924c34674cfea3c3011d/results/env-check-triton-001)
  passed. Its manifest SHA-256 is `90fce52a71d6a68924c8101116f285637c589d57645f4401b32c5f9166602641`.
  The smoke bundle's own environment also passed the request pins.
- The [result bundle](https://github.com/VeriInfra-Lab/VeriTile-2/tree/de2601016590ab37c00e3f74ddab163aa5067d8b/results/seq-smoke-001)
  has manifest SHA-256 `bc83c2481c8401d286109113e7a865ad4825ad56d0ad20ef10c8537341ffc1ac`.
  The protocol, request commit, batch ID, mode, DONE marker, limits and all
  3 statuses were checked. Per-case hashes live in `meta.json`.
  All 6 regenerated inputs matched both request and recorded hashes.
  All 6 output and reference files matched their recorded hashes, shapes and dtypes.
- Three negative controls per bundle were rejected before scoring. They changed
  the GPU to sm_80, broke the environment version pin or supplied a nonempty
  manifest mismatch list. The environment check is a separate step before
  `interp.report.build`, which does not enforce the pins itself.

## Replay both batches

Both bundles predate DL-03 and lack platform evidence. Replay both with the tools
at their shared request commit `2264c19549d464dbb4383681efa42de34ae97034`.

From a checkout of the request revision with the published `gpu-results`
history available, run the following with Python 3.11 from the repository root.
It reads committed result files into temporary directories, regenerates inputs
and prints the per-output comparisons. Use Python with assertions enabled.

```sh
PYTHONPATH=scripts python3 - <<'PY'
import json
import subprocess
import tempfile
from pathlib import Path
from gpurun.env import mismatches
from interp import gen_inputs, report, tensorfile

request = "2264c19549d464dbb4383681efa42de34ae97034"
for name, rev in [
    ("seq-smoke-001", "de2601016590ab37c00e3f74ddab163aa5067d8b"),
    ("tilelang-gemm-smoke-002", "c3cd53be92e4f1fedac9012dcaf2cab0e55c639a"),
]:
    src = Path("experiments/interp_gpu/batches") / name
    batch = json.loads((src / "batch.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tree = f"{rev}:results/{name}"
        paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", tree], text=True)
        for path in paths.splitlines():
            if path.endswith((".json", ".tensor")) or path == "DONE":
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(subprocess.check_output(["git", "show", f"{tree}/{path}"]))
        env = json.loads((root / "env.json").read_bytes())
        manifest = json.loads((root / "manifest.json").read_bytes())
        assert manifest["request_commit"] == request and manifest["batch_id"] == name
        assert manifest["mode"] == "compare" and manifest["protocol"] == 1
        assert not manifest["limits_exceeded"] and not manifest["env_mismatch"]
        assert not mismatches(batch["requires"], env)
        assert manifest["tests"] == {t["id"]: "ok" for t in batch["tests"]}
        for test in batch["tests"]:
            case = root / test["id"]
            meta = json.loads((case / "meta.json").read_bytes())
            assert meta["status"] == "ok"
            for spec in test["inputs"]:
                value = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"])
                got = meta["inputs"][spec["name"]]
                assert got["match"] and got["sha256"] == got["expected_sha256"] == spec["sha256"] == value.sha256()
            for out in test["outputs"]:
                for role in ("out", "ref"):
                    file = role + "/" + out["name"] + ".tensor"
                    value = tensorfile.read(case / file, meta["outputs"][file])
                    assert value.dtype == out["dtype"] and list(value.shape) == out["shape"]
        verdict = report.build(src, root, {})
        print(report.render(verdict))
        assert verdict["passed"] and len(verdict["rows"]) == len(batch["tests"])
PY
```
