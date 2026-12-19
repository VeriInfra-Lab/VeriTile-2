"""Protocol 1 GPU batch generator and TileLang launch harness for #98 (`tilelang-gemm-sm90-001`).

Covers all five A5.4 (#98) sm_90 GEMM and fragment-copy combinations plus
`supportConservative` baseline controls against `torch` references on one H800
(`sm_90`) in the pinned `tilelang` environment (`35850c06875bcc84751417982bf7b4d662bafdbc`):

1. `sr` (shared A x fragment B) GEMM: `fp16->fp32`, `fp16->fp16`, `bf16->fp32`
2. `rr` (fragment A x fragment B) GEMM: `fp16->fp32`, `fp16->fp16`, `bf16->fp32`
3. `rs +/- transpose_A` (fragment A x shared B): both `transpose_A=False` controls
   and `transpose_A=True` probes across `fp16->fp32`, `fp16->fp16`, `bf16->fp32`
4. `ss` (shared A x shared B): `fp16->fp32` baseline control, `fp16->fp16`,
   `bf16->fp32`, and transpose combinations (`nt`, `tn`, `tt`)
5. `fragment-to-fragment copy` (`T.copy(frag_src, frag_dst)`): same-layout
   `fp32->fp32` and `fp16->fp16`, dtype-cast `fp32->fp16` (FlashAttention
   `T.copy(acc_s, acc_s_cast)` pattern), intra-thread register remap, and
   cross-thread thread-map mismatch.

This module performs no top-level `tilelang` or `torch` imports so CPU-only
unit tests and manifest generators run with stdlib Python 3 alone.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
BATCH_ID = "tilelang-gemm-sm90-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"

GEMM_M = 64
GEMM_N = 128
GEMM_K = 32
FRAG_COPY_SHAPE = (64, 32)
THREADS = 128

SEED_A = 41
SEED_B = 43
SEED_X = 47

TILELANG_DTYPES = {
    "fp16": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
}

SENTINELS = {
    "fp16": "0x7ead",
    "bf16": "0x7fcd",
    "fp32": "0x7fc0dead",
}

COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


def _gemm_case(
    case_id,
    group,
    placement,
    transpose_a,
    transpose_b,
    in_dtype,
    accum_dtype,
    conservative_admits,
    prediction,
):
    return {
        "id": case_id,
        "kind": "gemm",
        "group": group,
        "placement": placement,
        "transpose_a": transpose_a,
        "transpose_b": transpose_b,
        "in_dtype": in_dtype,
        "accum_dtype": accum_dtype,
        "conservative_admits": conservative_admits,
        "prediction": prediction,
    }


def _copy_case(
    case_id,
    layout_mode,
    src_dtype,
    dst_dtype,
    copy_admits_logical,
    prediction,
):
    return {
        "id": case_id,
        "kind": "fragment_copy",
        "group": "fragment_copy",
        "layout_mode": layout_mode,
        "src_dtype": src_dtype,
        "dst_dtype": dst_dtype,
        "conservative_admits": copy_admits_logical,
        "prediction": prediction,
    }


# Ordered, immutable specification of all 24 cases in the #98 sm_90 batch.
CASE_SPECS = (
    # Group 0: Known-good baseline control admitted by `supportConservative`
    _gemm_case(
        "ss-nn-fp16-fp32",
        "baseline_control",
        "ss",
        False,
        False,
        "fp16",
        "fp32",
        True,
        "ok_match",
    ),
    # Group 1: `sr` (shared A x fragment B) — rejected by `supportConservative`
    _gemm_case(
        "sr-nn-fp16-fp32",
        "sr",
        "sr",
        False,
        False,
        "fp16",
        "fp32",
        False,
        "ok_or_compile_rejected",
    ),
    _gemm_case(
        "sr-nn-fp16-fp16",
        "sr",
        "sr",
        False,
        False,
        "fp16",
        "fp16",
        False,
        "ok_or_compile_rejected",
    ),
    _gemm_case(
        "sr-nn-bf16-fp32",
        "sr",
        "sr",
        False,
        False,
        "bf16",
        "fp32",
        False,
        "ok_or_compile_rejected",
    ),
    # Group 2: `rr` (fragment A x fragment B) — rejected by `supportConservative`
    _gemm_case(
        "rr-nn-fp16-fp32",
        "rr",
        "rr",
        False,
        False,
        "fp16",
        "fp32",
        False,
        "ok_or_compile_rejected",
    ),
    _gemm_case(
        "rr-nn-fp16-fp16",
        "rr",
        "rr",
        False,
        False,
        "fp16",
        "fp16",
        False,
        "ok_or_compile_rejected",
    ),
    _gemm_case(
        "rr-nn-bf16-fp32",
        "rr",
        "rr",
        False,
        False,
        "bf16",
        "fp32",
        False,
        "ok_or_compile_rejected",
    ),
    # Group 3: `rs +/- transpose_A` — `nn` admitted by `supportConservative`, `tn` rejected
    _gemm_case(
        "rs-nn-fp16-fp32",
        "rs_control",
        "rs",
        False,
        False,
        "fp16",
        "fp32",
        True,
        "ok_match",
    ),
    _gemm_case(
        "rs-tn-fp16-fp32",
        "rs_trans_a",
        "rs",
        True,
        False,
        "fp16",
        "fp32",
        False,
        "ok_or_compile_rejected",
    ),
    _gemm_case(
        "rs-nn-fp16-fp16",
        "rs_control",
        "rs",
        False,
        False,
        "fp16",
        "fp16",
        True,
        "ok_match",
    ),
    _gemm_case(
        "rs-tn-fp16-fp16",
        "rs_trans_a",
        "rs",
        True,
        False,
        "fp16",
        "fp16",
        False,
        "ok_or_compile_rejected",
    ),
    _gemm_case(
        "rs-nn-bf16-fp32",
        "rs_control",
        "rs",
        False,
        False,
        "bf16",
        "fp32",
        True,
        "ok_match",
    ),
    _gemm_case(
        "rs-tn-bf16-fp32",
        "rs_trans_a",
        "rs",
        True,
        False,
        "bf16",
        "fp32",
        False,
        "ok_or_compile_rejected",
    ),
    # Group 4: `ss` dtype and transpose combinations (all admitted by `supportConservative`)
    _gemm_case(
        "ss-nn-fp16-fp16",
        "ss_variants",
        "ss",
        False,
        False,
        "fp16",
        "fp16",
        True,
        "ok_match",
    ),
    _gemm_case(
        "ss-nn-bf16-fp32",
        "ss_variants",
        "ss",
        False,
        False,
        "bf16",
        "fp32",
        True,
        "ok_match",
    ),
    _gemm_case(
        "ss-nt-fp16-fp32",
        "ss_variants",
        "ss",
        False,
        True,
        "fp16",
        "fp32",
        True,
        "ok_match",
    ),
    _gemm_case(
        "ss-tn-fp16-fp32",
        "ss_variants",
        "ss",
        True,
        False,
        "fp16",
        "fp32",
        True,
        "ok_match",
    ),
    _gemm_case(
        "ss-tt-fp16-fp16",
        "ss_variants",
        "ss",
        True,
        True,
        "fp16",
        "fp16",
        True,
        "ok_match",
    ),
    _gemm_case(
        "ss-nt-bf16-fp32",
        "ss_variants",
        "ss",
        False,
        True,
        "bf16",
        "fp32",
        True,
        "ok_match",
    ),
    # Group 5: `fragment-to-fragment copy` (`T.copy(frag_src, frag_dst)`)
    _copy_case(
        "frag-copy-same-fp32-fp32",
        "same",
        "fp32",
        "fp32",
        True,
        "ok_match",
    ),
    _copy_case(
        "frag-copy-same-fp16-fp16",
        "same",
        "fp16",
        "fp16",
        True,
        "ok_match",
    ),
    _copy_case(
        "frag-copy-cast-fp32-fp16",
        "same",
        "fp32",
        "fp16",
        True,
        "ok_match",
    ),
    _copy_case(
        "frag-copy-remap-reg-fp16",
        "remap_reg",
        "fp16",
        "fp16",
        False,
        "ok_or_compile_rejected",
    ),
    _copy_case(
        "frag-copy-remap-thread-fp16",
        "remap_thread",
        "fp16",
        "fp16",
        False,
        "compile_rejected_or_ok",
    ),
)

CASE_BY_ID = {spec["id"]: spec for spec in CASE_SPECS}


def _expected_launch(spec):
    if spec["kind"] == "gemm":
        return {
            "case_id": spec["id"],
            "placement": spec["placement"],
            "transpose_a": spec["transpose_a"],
            "transpose_b": spec["transpose_b"],
            "dtype": TILELANG_DTYPES[spec["in_dtype"]],
            "accum": TILELANG_DTYPES[spec["accum_dtype"]],
        }
    return {
        "case_id": spec["id"],
        "layout_mode": spec["layout_mode"],
        "src_dtype": TILELANG_DTYPES[spec["src_dtype"]],
        "dst_dtype": TILELANG_DTYPES[spec["dst_dtype"]],
    }


def _gen_input_spec(name, dtype, shape, seed, cache=None):
    gen = {"class": "normal", "seed": seed}
    key = (dtype, tuple(shape), seed)
    if cache is not None and key in cache:
        digest = cache[key]
    else:
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        from interp import gen_inputs

        digest = gen_inputs.generate(dtype, shape, gen).sha256()
        if cache is not None:
            cache[key] = digest
    return {
        "name": name,
        "dtype": dtype,
        "shape": list(shape),
        "gen": gen,
        "sha256": digest,
    }


def build_batch():
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-gemm-sm90-001`."""
    tests = []
    sha_cache = {}
    for spec in CASE_SPECS:
        launch = _expected_launch(spec)
        if spec["kind"] == "gemm":
            shape_a = [GEMM_K, GEMM_M] if spec["transpose_a"] else [GEMM_M, GEMM_K]
            shape_b = [GEMM_N, GEMM_K] if spec["transpose_b"] else [GEMM_K, GEMM_N]
            accum = spec["accum_dtype"]
            tests.append({
                "id": spec["id"],
                "frontend": "tilelang",
                "entry": f"{ENTRY_PREFIX}::run_gemm",
                "launch": launch,
                "inputs": [
                    _gen_input_spec("a", spec["in_dtype"], shape_a, SEED_A, sha_cache),
                    _gen_input_spec("b", spec["in_dtype"], shape_b, SEED_B, sha_cache),
                ],
                "outputs": [{
                    "name": "out",
                    "dtype": accum,
                    "shape": [GEMM_M, GEMM_N],
                    "sentinel": SENTINELS[accum],
                }],
                "reference": {
                    "kind": "torch",
                    "entry": f"{ENTRY_PREFIX}::gemm_reference",
                },
                "repeats": 1,
            })
        else:
            shape = list(FRAG_COPY_SHAPE)
            dst_dtype = spec["dst_dtype"]
            tests.append({
                "id": spec["id"],
                "frontend": "tilelang",
                "entry": f"{ENTRY_PREFIX}::run_fragment_copy",
                "launch": launch,
                "inputs": [
                    _gen_input_spec("x", spec["src_dtype"], shape, SEED_X, sha_cache),
                ],
                "outputs": [{
                    "name": "out",
                    "dtype": dst_dtype,
                    "shape": shape,
                    "sentinel": SENTINELS[dst_dtype],
                }],
                "reference": {
                    "kind": "torch",
                    "entry": f"{ENTRY_PREFIX}::fragment_copy_reference",
                },
                "repeats": 1,
            })

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "compare",
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "env": "tilelang",
        },
        "timeout_s": 300,
        "notes": [
            "A5.4 (#98) sm_90 GEMM and fragment-to-fragment copy probe on one H800 with TileLang 35850c0.",
            "Each test runs in its own isolated gpurun child process; non-conservative placements (sr, rr, rs with transpose_A) and remapped fragment copies may fail compilation (compile_error) and must not stop the batch.",
            "frag-copy-remap-reg-fp16 keeps the thread map 8*(i%16)+j%8 and transposes local register indices; frag-copy-remap-thread-fp16 shifts the thread map by +1 mod 128 to probe cross-thread ownership changes.",
        ],
        "tests": tests,
    }


def _load_tilelang():
    import tilelang
    from gpurun.run import import_installed_module

    return tilelang, import_installed_module("tilelang.language")


# ---- Explicit `@T.prim_func` factories (zero parse-time branch ambiguity) ----

def build_gemm_ss(T, m, n, k, dtype, accum, transpose_a, transpose_b):
    shape_a = (k, m) if transpose_a else (m, k)
    shape_b = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        a: T.Tensor(shape_a, dtype),
        b: T.Tensor(shape_b, dtype),
        out: T.Tensor((m, n), accum),
    ):
        with T.Kernel(1, threads=THREADS):
            a_tile = T.alloc_shared(shape_a, dtype)
            b_tile = T.alloc_shared(shape_b, dtype)
            c_tile = T.alloc_fragment((m, n), accum)
            T.copy(a, a_tile)
            T.copy(b, b_tile)
            T.clear(c_tile)
            T.gemm(a_tile, b_tile, c_tile, transpose_A=transpose_a, transpose_B=transpose_b)
            T.copy(c_tile, out)

    return kernel


def build_gemm_rs(T, m, n, k, dtype, accum, transpose_a, transpose_b):
    shape_a = (k, m) if transpose_a else (m, k)
    shape_b = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        a: T.Tensor(shape_a, dtype),
        b: T.Tensor(shape_b, dtype),
        out: T.Tensor((m, n), accum),
    ):
        with T.Kernel(1, threads=THREADS):
            a_tile = T.alloc_fragment(shape_a, dtype)
            b_tile = T.alloc_shared(shape_b, dtype)
            c_tile = T.alloc_fragment((m, n), accum)
            T.copy(a, a_tile)
            T.copy(b, b_tile)
            T.clear(c_tile)
            T.gemm(a_tile, b_tile, c_tile, transpose_A=transpose_a, transpose_B=transpose_b)
            T.copy(c_tile, out)

    return kernel


def build_gemm_sr(T, m, n, k, dtype, accum, transpose_a, transpose_b):
    shape_a = (k, m) if transpose_a else (m, k)
    shape_b = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        a: T.Tensor(shape_a, dtype),
        b: T.Tensor(shape_b, dtype),
        out: T.Tensor((m, n), accum),
    ):
        with T.Kernel(1, threads=THREADS):
            a_tile = T.alloc_shared(shape_a, dtype)
            b_tile = T.alloc_fragment(shape_b, dtype)
            c_tile = T.alloc_fragment((m, n), accum)
            T.copy(a, a_tile)
            T.copy(b, b_tile)
            T.clear(c_tile)
            T.gemm(a_tile, b_tile, c_tile, transpose_A=transpose_a, transpose_B=transpose_b)
            T.copy(c_tile, out)

    return kernel


def build_gemm_rr(T, m, n, k, dtype, accum, transpose_a, transpose_b):
    shape_a = (k, m) if transpose_a else (m, k)
    shape_b = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        a: T.Tensor(shape_a, dtype),
        b: T.Tensor(shape_b, dtype),
        out: T.Tensor((m, n), accum),
    ):
        with T.Kernel(1, threads=THREADS):
            a_tile = T.alloc_fragment(shape_a, dtype)
            b_tile = T.alloc_fragment(shape_b, dtype)
            c_tile = T.alloc_fragment((m, n), accum)
            T.copy(a, a_tile)
            T.copy(b, b_tile)
            T.clear(c_tile)
            T.gemm(a_tile, b_tile, c_tile, transpose_A=transpose_a, transpose_B=transpose_b)
            T.copy(c_tile, out)

    return kernel


GEMM_BUILDERS = {
    "ss": build_gemm_ss,
    "rs": build_gemm_rs,
    "sr": build_gemm_sr,
    "rr": build_gemm_rr,
}


def build_frag_copy_same(T, shape, src_dtype, dst_dtype):
    @T.prim_func
    def kernel(
        x: T.Tensor(shape, src_dtype),
        out: T.Tensor(shape, dst_dtype),
    ):
        with T.Kernel(1, threads=THREADS):
            src = T.alloc_fragment(shape, src_dtype)
            dst = T.alloc_fragment(shape, dst_dtype)
            T.copy(x, src)
            T.copy(src, dst)
            T.copy(dst, out)

    return kernel


def build_frag_copy_remap_reg(T, shape, dtype):
    @T.prim_func
    def kernel(
        x: T.Tensor(shape, dtype),
        out: T.Tensor(shape, dtype),
    ):
        with T.Kernel(1, threads=THREADS):
            src = T.alloc_fragment(shape, dtype)
            dst = T.alloc_fragment(shape, dtype)
            T.annotate_layout({
                src: T.Fragment(
                    shape,
                    forward_fn=lambda i, j: (8 * (i % 16) + j % 8, 4 * (i // 16) + j // 8),
                ),
                dst: T.Fragment(
                    shape,
                    forward_fn=lambda i, j: (8 * (i % 16) + j % 8, 4 * (j // 8) + i // 16),
                ),
            })
            T.copy(x, src)
            T.copy(src, dst)
            T.copy(dst, out)

    return kernel


def build_frag_copy_remap_thread(T, shape, dtype):
    @T.prim_func
    def kernel(
        x: T.Tensor(shape, dtype),
        out: T.Tensor(shape, dtype),
    ):
        with T.Kernel(1, threads=THREADS):
            src = T.alloc_fragment(shape, dtype)
            dst = T.alloc_fragment(shape, dtype)
            T.annotate_layout({
                src: T.Fragment(
                    shape,
                    forward_fn=lambda i, j: (8 * (i % 16) + j % 8, 4 * (i // 16) + j // 8),
                ),
                dst: T.Fragment(
                    shape,
                    forward_fn=lambda i, j: (
                        (8 * (i % 16) + j % 8 + 1) % THREADS,
                        4 * (i // 16) + j // 8,
                    ),
                ),
            })
            T.copy(x, src)
            T.copy(src, dst)
            T.copy(dst, out)

    return kernel


def _validate_launch(launch, expected_kind):
    case_id = launch.get("case_id")
    if case_id not in CASE_BY_ID:
        raise ValueError(f"unknown case_id {case_id!r}")
    spec = CASE_BY_ID[case_id]
    if spec["kind"] != expected_kind:
        raise ValueError(f"case {case_id!r} has kind {spec['kind']!r}, expected {expected_kind!r}")
    if launch != _expected_launch(spec):
        raise ValueError(f"launch parameters drift for case {case_id!r}")
    return spec


# ---- gpurun entry points ----

def run_gemm(inputs, outputs, launch):
    """Compile and execute one TileLang GEMM case; tag compile/lowering failures."""
    spec = _validate_launch(launch, "gemm")
    m, n = outputs["out"].shape
    transpose_a = launch["transpose_a"]
    transpose_b = launch["transpose_b"]
    k = inputs["b"].shape[1] if transpose_b else inputs["b"].shape[0]
    expected_a = (k, m) if transpose_a else (m, k)
    expected_b = (n, k) if transpose_b else (k, n)
    if tuple(inputs["a"].shape) != expected_a or tuple(inputs["b"].shape) != expected_b:
        raise ValueError("input tensor shape mismatch for GEMM launch")

    tilelang, T = _load_tilelang()
    builder = GEMM_BUILDERS[launch["placement"]]
    try:
        prim_func = builder(
            T,
            m,
            n,
            k,
            launch["dtype"],
            launch["accum"],
            transpose_a,
            transpose_b,
        )
        compiled = tilelang.compile(prim_func)
    except Exception as exc:
        raise TileLangCompileError(f"TileLang compile/lowering failed for {spec['id']}") from exc
    compiled(inputs["a"], inputs["b"], outputs["out"])


def gemm_reference(inputs, outputs, launch):
    """FP32 Torch matmul reference converted to the declared output dtype."""
    _validate_launch(launch, "gemm")
    a = inputs["a"].T if launch["transpose_a"] else inputs["a"]
    b = inputs["b"].T if launch["transpose_b"] else inputs["b"]
    outputs["out"].copy_(a.float() @ b.float())


def run_fragment_copy(inputs, outputs, launch):
    """Compile and execute one TileLang fragment-to-fragment copy case; tag compile failures."""
    spec = _validate_launch(launch, "fragment_copy")
    shape = tuple(inputs["x"].shape)
    if tuple(outputs["out"].shape) != shape:
        raise ValueError("fragment-copy input/output shape mismatch")
    layout_mode = launch["layout_mode"]
    if layout_mode != "same" and shape != FRAG_COPY_SHAPE:
        raise ValueError(f"remapped fragment copy requires shape {FRAG_COPY_SHAPE}, got {shape}")

    tilelang, T = _load_tilelang()
    try:
        if layout_mode == "same":
            prim_func = build_frag_copy_same(T, shape, launch["src_dtype"], launch["dst_dtype"])
        elif layout_mode == "remap_reg":
            if launch["src_dtype"] != launch["dst_dtype"]:
                raise ValueError("remap_reg requires matching source and destination dtypes")
            prim_func = build_frag_copy_remap_reg(T, shape, launch["src_dtype"])
        elif layout_mode == "remap_thread":
            if launch["src_dtype"] != launch["dst_dtype"]:
                raise ValueError("remap_thread requires matching source and destination dtypes")
            prim_func = build_frag_copy_remap_thread(T, shape, launch["src_dtype"])
        else:
            raise ValueError(f"unknown layout_mode {layout_mode!r}")
        compiled = tilelang.compile(prim_func)
    except Exception as exc:
        raise TileLangCompileError(f"TileLang compile/lowering failed for {spec['id']}") from exc
    compiled(inputs["x"], outputs["out"])


def fragment_copy_reference(inputs, outputs, launch):
    """Torch copy/cast reference for fragment-to-fragment copy."""
    _validate_launch(launch, "fragment_copy")
    outputs["out"].copy_(inputs["x"])


def main():
    parser = argparse.ArgumentParser(description="Generate or verify batch.json for tilelang-gemm-sm90-001.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if batch.json differs.")
    args = parser.parse_args()
    batch = build_batch()
    rendered = json.dumps(batch, indent=2) + "\n"
    target = HERE / "batch.json"
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != rendered:
            print(f"{target.name} is out of date; re-run runner.py", file=sys.stderr)
            return 1
        return 0
    target.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
