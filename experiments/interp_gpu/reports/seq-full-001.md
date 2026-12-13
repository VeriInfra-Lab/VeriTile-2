# Sequential GPU comparison, reference preparation

[Issue #138](https://github.com/VeriInfra-Lab/VeriTile-2/issues/138) · [Request draft](../batches/seq-full-001/batch.json) · [Task list](../specs/ASSIGNMENT.tsv)

**Hold the GPU announcement.** The interpreter matrix is complete for the registered
specs at `c6bc4b60c`. There are no GPU results or mismatch verdicts yet. Only
[SoftmaxStable](../specs/examples/SoftmaxStable.json) has an existing matching
[launch wrapper](../../../bench/examples/SoftmaxStable/launch.py) in the draft.
The other 224 specs (672 cases) need bindings before the full request can run.
The VectorAdd smoke run used its own kernel and cannot be reused as a verdict here.

## Coverage

Every registered spec ran with three distinct input tuples. The counts include
secondary kernels and all 27 C2 schedules. A separate baseline replay matched
all 230 original fixture cases byte for byte. None of these checks uses a GPU.

| Family | Primary tasks | Specs | Interpreter runs | Output tensors |
| --- | ---: | ---: | ---: | ---: |
| A1 | 24/26 | 28 | 84 | 96 |
| A2 | 37/40 | 38 | 114 | 186 |
| B1 | 18/42 | 22 | 66 | 66 |
| B2 | 18/21 | 20 | 60 | 78 |
| C1 | 23/28 | 34 | 102 | 180 |
| C2 | 26/26 | 53 | 159 | 303 |
| examples | — | 30 | 90 | 114 |
| Total | 146/183 | 225 | 675 | 1,023 |

A primary spec has the assigned task's filename. Of the 37 missing primaries,
`matmul_dequant_int4`, `matmul_dequantize` and `rms_rbe_matmul` have secondary
coverage only. The remaining 34 have no registered launch. The linked notes
explain each omission. A missing primary carries no empirical verdict.

| Family notes | Missing primary |
| --- | --- |
| [A1](../specs/A1/UNSUPPORTED.md) | `mul_exponent_compensator`, `multinomial_sampling` |
| [A2](../specs/A2/UNSUPPORTED.md) | `llama_ff_triton`, `rmsnorm_triton`, `triton_argmax` |
| [B1](../specs/B1/UNSUPPORTED.md) | `dequantize_rowwise`, `f8_conversion_utils`, `int8_dequant_matmul`, `int8_matmul_kernel`, `int8_matmul_quantization`, `int8_quantization`, `int_scaled_matmul`, `matmul_dequant_int4`, `matmul_dequantize`, `matmul_dequantize_int4`, `matmul_leakyrelu`, `matmul_leakyrelu_fp8`, `matmul_persistent_triton`, `matmul_triton_autotune`, `quant_transpose_kernel`, `quantize_copy_kv`, `quantize_global`, `quantize_kv_copy`, `quantize_kv_transform`, `rms_matmul_rbe`, `rms_rbe_matmul`, `rowwise_quantization_triton`, `triton_linear_activation`, `triton_matmul` |
| [B2](../specs/B2/UNSUPPORTED.md) | `chunk_cumsum_kernel`, `chunked_cumsum_fwd`, `reversed_cumsum_scalar` |
| [C1](../specs/C1/UNSUPPORTED.md) | `attention_forward_triton`, `attention_kernel`, `attention_kernel_aligned`, `attention_llama`, `attn_fwd_causal` |

## Input and launch limits

The launch shape and specialization come from each spec. The input names below
refer to the first fixture's ports. Floating inputs and the three integer data
ports in the replay use the standard generator. All other integer and Boolean
inputs retain the fixture bytes, including offsets and indices. The special
stream uses the first seed at or above the base seed selecting a special first
element. The boundary stream is independent at the registered size. A divisible
size still has no tail coverage. The input-free `uniform_sampling` varies its
Philox seed (42, 43, 44). The replay records the flags and hashes of every case.

A GPU adapter must preserve the original launch sequence, in-place initialization,
physical strides, sentinel gaps and index bounds. The following cases need explicit handling.

- [FusedLayerNorm](../../../bench/examples/FusedLayerNorm/FusedLayerNorm.py) writes
  offsets 0–3 and 5–8 at row stride 5. Its compact 2 × 4 result cannot serve
  as the physical output allocation. Check padding before packing the rows.
- [index_select_cat](../specs/B2/index_select_cat.json) needs indices in 0–3.
  An unconstrained normal int64 input of shape `[3]` at seed 1 gives
  `[-61, 43, -68]`. Protocol v1 regenerates inputs, so a fixture file name
  alone cannot transport these ports.
- [isfinite_kernel](../specs/A1/isfinite_kernel.json) has a Boolean output.
  A wider shadow is needed to distinguish an unwritten element from false.
- Multi-stage kernels such as `spinning_lock_reduction` must execute both
  phases on one stream with the same locks. Matching parameter names alone
  does not establish a launch binding.

## Replay

Build `lake build veritile-run` at the request revision. From the repository
root with the A1 runner's Python dependencies installed, run the following
with a fresh directory. It writes `references.json` and one directory for
each spec and input stream. The expected line is
`675 1023 2ef432b16df415344b2c7e0d41fda21f26068120a4230c90c20ce07bc5eebc4b`.

```sh
python3 - seq-full-refs <<'PY'
import hashlib, json, runpy, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.interp import gen_inputs as gen, tensorfile as tf

specs = Path("experiments/interp_gpu/specs")
root = Path(sys.argv[1])
encode = runpy.run_path(str(specs / "A1/run.py"))["encode_cli_setting"]
integer_data = {("fp4_to_bf16", "x_ptr"), ("cache_transform_triton", "Cache"),
                ("nested_loops_processing", "in_ptr")}

def make_input(kernel, key, name, desc, kind):
    x = tf.read(desc["file"])
    assert (x.dtype, list(x.shape)) == (desc["dtype"], desc["shape"])
    if x.dtype not in gen.FLOATS and (kernel, name) not in integer_data:
        return x, {"file": desc["file"]}
    seed = int.from_bytes(hashlib.sha256(f"{key}/{name}".encode()).digest()[:4], "big")
    if kind == "special":
        while True:
            draws = gen.stream(seed, kind, x.dtype, x.shape)
            if next(draws) % 4 == 0:
                break
            seed += 1
    rule = {"class": kind, "seed": seed}
    return gen.generate(x.dtype, x.shape, rule), {"gen": rule}

def reference(job):
    path, kind = job
    spec = json.loads(path.read_text())
    key = path.relative_to(specs).with_suffix("").as_posix()
    kernel = spec["kernel"]["name"]
    case = f"{key}/{kind}"
    work = root / case
    work.mkdir(parents=True)
    args = ["--carrier", spec["launch"]["carrier"], "--grid", ",".join(map(str, spec["grid"]))]
    if kernel not in ("VectorAdd", "OnlineSoftmax"):
        for name, value in spec["constexpr"].items():
            args += ["--constexpr", name + "=" + encode(kernel, name, value)]
    inputs, files = [], []
    ports = spec["input_classes"][0]["inputs"]
    for arg in spec["arguments"]:
        if "value" in arg:
            name, value = arg["parameter"], arg["value"]
            if (kernel, name) == ("uniform_sampling", "philox_seed"):
                value += gen.CLASSES.index(kind)
            args += ["--scalar", name + "=" + encode(kernel, name, value)]
        elif arg["buffer"] in ports:
            name = arg["buffer"]
            x, rule = make_input(kernel, key, name, ports[name], kind)
            inputs.append(dict(name=name, dtype=x.dtype, shape=x.shape, sha256=x.sha256(), **rule))
            files.append(work / (name + ".tensor"))
            tf.write(files[-1], x)
    outputs = spec["output_buffers"]
    out = work / "out"
    out.mkdir()
    dest = out if len(outputs) > 1 else out / (outputs[0]["name"] + ".tensor")
    subprocess.run([".lake/build/bin/veritile-run", *args, kernel, *files, dest], check=True)
    hashes = {}
    for desc in outputs:
        name = desc["name"]
        y = tf.read(out / (name + ".tensor"))
        assert (y.dtype, list(y.shape)) == (desc["dtype"], desc["shape"])
        hashes[name] = y.sha256()
    return dict(id=case, flags=args, inputs=inputs, outputs=outputs, hashes=hashes)

jobs = [(p, c) for p in sorted(specs.glob("*/**/*.json")) for c in gen.CLASSES]
with ThreadPoolExecutor(5) as pool:
    rows = list(pool.map(reference, jobs))
assert len({r["id"] for r in rows}) == 675
for i in range(0, len(rows), 3):
    assert len({(tuple(r["flags"]), tuple(x["sha256"] for x in r["inputs"]))
                for r in rows[i:i+3]}) == 3
data = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
(root / "references.json").write_bytes(data)
print(len(rows), sum(len(r["hashes"]) for r in rows), hashlib.sha256(data).hexdigest())
PY
```

## Mismatch review

After a [protocol v1](../../../documents/GpuExchangeProtocol.md) result arrives,
verify the request commit, environment, test IDs, input hashes and raw output
digests first. Keep skipped tests, compilation failures, timeouts, missing
outputs and input mismatches separate from numeric disagreements. Compare
against the interpreter with `scripts/interp/report.py` using the mapping
`{test_id: {output_name: tensor}}` from the replay's `<id>/out/` files.
Check write masks, exact integers and NaN or signed infinity positions first.
For finite floats the gate is `0.01 + 0.01 × abs(reference)` and the FP32
diagnostic is `0.00001 + 0.0001 × abs(reference)`.

For each mismatch record the test ID, output, first differing index, bit patterns,
error maxima and classification. Check the binding and layout for a spec error,
then check the interpreter's operation coverage for a gap. Attribute a difference
to unspecified order only with an allowed reordering that reproduces it.
Use tolerance only with a precision explanation. Keep any unexplained discrepancy
as a suspected semantic difference for review.

To judge the bound cases, check out the exact announced request commit,
replay the command above, and put the raw result directory from the announced
`gpu-results` commit at `results/seq-full-001`. Run with assertions enabled.
Incomplete bundles or inconsistent metadata invalidate the comparison.

```sh
PYTHONPATH=scripts python3 - seq-full-refs results/seq-full-001 <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
from gpurun import env, run
from interp import gen_inputs, report, tensorfile

if not __debug__:
    raise RuntimeError("Enable assertions before judging")
src = Path("experiments/interp_gpu/batches/seq-full-001")
batch = run.load_batch(src)
root, raw = map(Path, sys.argv[1:])
manifest = json.loads((raw / "manifest.json").read_bytes())
assert manifest["request_commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert manifest["protocol"] == 1 and manifest["mode"] == "compare"
assert not manifest["limits_exceeded"] and not manifest["env_mismatch"]
assert not env.mismatches(batch["requires"], json.loads((raw / "env.json").read_bytes()))
assert set(manifest["tests"]) == {t["id"] for t in batch["tests"]}
assert len(manifest["tests"]) == len(batch["tests"])
data = (root / "references.json").read_bytes()
assert hashlib.sha256(data).hexdigest() == "2ef432b16df415344b2c7e0d41fda21f26068120a4230c90c20ce07bc5eebc4b"
refs = {r["id"]: r for r in json.loads(data)}
outputs = {}
for test in batch["tests"]:
    key = test["id"]
    case = raw / key
    ref = refs[key]
    for field in ("inputs", "outputs"):
        assert test[field] == ref[field]
    meta = json.loads((case / "meta.json").read_bytes())
    assert meta["status"] == manifest["tests"][key]
    if meta["status"] != "ok":
        continue
    for desc in test["inputs"]:
        got = meta["inputs"][desc["name"]]
        value = gen_inputs.generate(desc["dtype"], desc["shape"], desc["gen"])
        assert got["match"] and got["expected_sha256"] == got["sha256"] == desc["sha256"] == value.sha256()
    assert set(meta["outputs"]) == {"out/" + k + ".tensor" for k in ref["hashes"]}
    outputs[key] = {}
    for name, digest in ref["hashes"].items():
        file = "out/" + name + ".tensor"
        tensorfile.read(case / file, meta["outputs"][file])
        outputs[key][name] = tensorfile.read(root / key / file, digest)
verdict = report.build(src, raw, outputs)
print(report.render(verdict))
assert verdict["passed"] and len(verdict["rows"]) == sum(len(t["outputs"]) for t in batch["tests"])
PY
```
