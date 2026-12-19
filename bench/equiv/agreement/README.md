# V3 GPU agreement

[Ticket #260](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260) shares
the [pair manifest](../speedup/manifest.json) and [request plan](../speedup/README.md)
with [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258). All three pairs
(V3.1 in [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168), and V3.7/V3.8
in [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) have judged GPU
agreement and recorded interpreter reference verdicts across all 9 cases
(`agree` on 9/9 cases via [`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py)
and unmodified [`v3_judge.py`](../../../experiments/interp_gpu/batches/v3_judge.py) `--references`;
[#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)), plus judged paired timing
medians (V3.1 in [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169), V3.7 in
[#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173), V3.8 in
[#2174](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2174)).
**No pair has a released speedup ratio** (ratios remain withheld pending review of the
`#2234` reference producer and `#258` owner sign-off).

| Pair and Lean equivalence | Request ID | Planned agreement outputs | GPU agreement | Interpreter reference | Paired timing |
| --- | --- | --- | --- | --- | --- |
| V3.1 [four_pass_equiv_fused](../softmax_fusion/Equiv.lean#L352) | `v3-agree-001`, `v3-timing-001` | 3 cases × 1 rank × 1 repeat | `agree` (3/3 cases; [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168), [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | `agree` (3/3 cases: 0 gate, 0 strict FP32, 0 NaN/Inf; exact FP16 exp round trip via [`v3_references.py`](../../../scripts/equiv/v3_references.py), [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | `0.06314` / `0.03022 ms` (10/51, p25–p75 `0.06239–0.06431` / `0.02986–0.03062 ms`, ratio **withheld**; [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169)) |
| V3.7 [ag_gemm_overlap_equiv_seq](../ag_gemm_overlap/Equiv.lean#L91) | `v3-dist-001` | 3 cases × 2 ranks × 5 repeats | `agree` (3/3 cases; [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199), [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | `agree` (3/3 cases × 2 ranks: 0 gate, 0 NaN/Inf, max 8 FP16 ULP; Binary64 dot + FP16 store via [`v3_references.py`](../../../scripts/equiv/v3_references.py), [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | not timed (protocol v1, #1640; protocol-2 medians `0.15305` / `0.12114 ms` in #2173, ratio withheld) |
| V3.8 [gemm_rs_overlap_equiv](../gemm_rs_overlap/Equiv.lean#L1556) | `v3-dist-001` | 3 cases × 4 ranks × 5 repeats | `agree` (3/3 cases; [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199), [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | `agree` (3/3 cases × 4 ranks: bit-identical `0 ULP` on normal/boundary, exact NaN match on special; `bf16_storage` K19 + ring + `128×256` tile replication via [`v3_references.py`](../../../scripts/equiv/v3_references.py), [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | not timed (protocol v1, #1640; protocol-2 medians `0.30702` / `0.30809 ms` in #2174, ratio withheld) |

**Judged `v3-agree-001` ([#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168#issuecomment-7842181792)) and `v3-timing-001` ([#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169)) record (2026-12-18):**
both requests pin `923c13ba945be16bcc1a0c530fdefc73c4581c27` on 1× NVIDIA H800
PCIe (`sm_90`), driver `565.57.01`, CUDA `12.6`, torch `2.9.1+cu126`, Triton
`3.5.1`, Python `3.11.17` (`env.json` SHA-256 `4b6b804f…`, `gpurun check-platform`
and unmodified `v3_judge.py` exit `0`). Agreement (`gpu-results`
`9cf1c9501f8f43f3bfec1df85ae19857aae70a2f`, manifest SHA-256
`fead21aff6f69ab1cded675c14185266836310eeb62f98780c21eff8baa3f2d2`): all 3 tests
(`V3.1/normal`, `V3.1/rows129`, `V3.1/special`) are `observed_consistent` /
`pair match only` (byte-identical `yReg`, 0 sentinel cells, no interpreter
reference). Timing (`gpu-results` `a41336dc54b7ea176761d50adf0f4cc186f7ae83`,
manifest SHA-256 `b21a7151b307b59cc17606df5f88e0e81b1101a10b077725d73bef415523c4a9`):
`V3.1/normal` (10 warm-ups, 51 samples) has medians **`0.06314 ms`** original
(p25–p75 `0.06239–0.06431 ms`) and **`0.03022 ms`** candidate (p25–p75
`0.02986–0.03062 ms`), ratio **withheld** (no approved interpreter reference;
`#258` owner sign-off pending).

**Judged `v3-dist-001` record ([#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199#issuecomment-7853017190), 2026-12-18):**
request commit `44cd149d0aacf2b1053fabd9c46d0a9d755ae8f0`, `gpu-results` commit
`7872ac3f4076f21be3517626432493498cecf61b` (`results/v3-dist-001/`, 57 files,
`DONE` present), manifest SHA-256
`aae23b8ee5a208209e5465967ddbaa67352e3aab51b2ba17312019c2b41f203c`. All 6 cases
(`V3.7/normal`, `V3.7/boundary`, `V3.7/special` at 2 ranks; `V3.8/normal`,
`V3.8/boundary`, `V3.8/special` at 4 ranks; 5 fresh repeats each on 4× NVIDIA
H800 PCIe `sm_90`, `triton-dist` `7908e4ea9`, NVSHMEM `3.6.5`, Triton `3.7.1`,
torch `2.8.0+cu126`, CUDA `12.6`, driver `565.57.01`) are **`pair match only`**
(GPU original equals candidate on every rank, byte-identical across all 5
repeats; unmodified `v3_judge.py --dist` and `gpurun check-platform` exit `0`).
Because both GPU bundles were originally judged without references (`#2168`, `#2199`),
those initial records were `pair match only`. Follow-up ticket
[#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234) supplies the deterministic
reference producer [`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py)
and evaluates the unmodified `v3-agree-001` (`9cf1c9501f8f43f3bfec1df85ae19857aae70a2f`)
and `v3-dist-001` (`7872ac3f4076f21be3517626432493498cecf61b`) bundles through unmodified
`v3_judge.py --references` and `interp.compare_pair --references`. All 9 cases reach
**`agree`**; speedup ratios stay **withheld** pending review and `#258` owner sign-off.
Timing medians come from [#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173)
and [#2174](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2174) ([#1640](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1640)).

## Interpreter reference verdicts (`#2234`)

[`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py) is a
deterministic, pure-Python standard-library reference producer mirroring VeriTile's
kernel and carrier semantics (no compiled Lean `lake` binary is invoked). It validates
the pinned request manifests, regenerates every input tensor via
[`scripts/interp/gen_inputs.py`](../../../scripts/interp/gen_inputs.py) (verifying every
SHA-256 against the request and GPU `meta.json`), and writes the 21 physical-layout
`.tensor` reference files consumed by unmodified
[`v3_judge.py`](../../../experiments/interp_gpu/batches/v3_judge.py) `--references` and
[`interp.compare_pair`](../../../scripts/interp/compare_pair.py) `--references`:

- **V3.1 (`softmax_fusion`, 3 tensors):** mirrors
  [`Kernels.lean`](../softmax_fusion/Kernels.lean) (`fourPassStagedAlg` / `fusedAlg`)
  with `exp_roundtrip = "fp16"` — per-row FP32 NaN-propagating maximum `m`, FP32
  shifted exponential `round_fp32(exp(round_fp32(x - m)))`, exact IEEE-754
  round-to-nearest-even FP16 cast and widening back to FP32, ascending lane-order FP32
  sum `s`, and FP32 division `e32 / s`. Omitting the FP16 round trip fails the strict
  FP32 column (`2` cells in `normal`, `3` cells in `rows129`).
- **V3.7 (`ag_gemm_overlap`, 6 tensors):** mirrors
  [`Equiv.lean`](../ag_gemm_overlap/Equiv.lean) (`allGatherGemm`) and repaired T07
  `kernel_consumer_gemm_persistent` — concatenates `A[0]` and `A[1]` along rows into
  `AG` (`[2*rows, 64]`), computes `C[r] = AG @ B[r].T` (`[2*rows, 128]`) with ascending
  `k = 0..63` IEEE binary64 accumulation (matching `VeriTile.Interp.Binary64.algebra.dot`
  and [`dist-tutorials-002/judge.py`](../../../experiments/interp_gpu/batches/dist-tutorials-002/judge.py)),
  and rounds once to IEEE-754 FP16 (round-to-nearest-even) at output store.
- **V3.8 (`gemm_rs_overlap`, 12 tensors):** mirrors
  [`Equiv.lean`](../gemm_rs_overlap/Equiv.lean) (`gemm_rs_overlap_equiv`), repaired T08
  K19 (`08-overlapping-gemm-reduce-scatter-fixed.py`), and the 4-rank ring consumer
  ([`t08.py`](../../../experiments/interp_gpu/batches/v3-dist-001/t08.py) `_ring` +
  `add_continuous_kernel`) — computes per-rank logical `[4, 2]` GEMM in ascending
  `k = 0..K-1` binary64 order and serializes K19 outputs at the `bf16` storage boundary
  (`bf16_storage`, as in [`tutorials-repaired-001-interp.md`](../../../experiments/interp_gpu/reports/tutorials-repaired-001-interp.md);
  identical to FP32 and `BLOCK_K=64`-chunked FP32 on all 3 cases), reduces each rank
  `s`'s segment in exact ring arrival order `(s+3)%4 -> (s+2)%4 -> (s+1)%4 -> s` with
  `bf16` storage rounding at each `add_continuous` hop, and replicates each `(1, 2)`
  logical output across its `128×256` tile into `[128, 512]`.

Because GPU `original` and `candidate` are byte-identical on every case, rank, and
repeat (`distinct = 1`), `original/reference` and `candidate/reference` produce
identical error statistics on all 9 cases:

| Case | Dtype & shape (per rank) | Ranks × Repeats | Verdict (`v3_judge.py`) | `orig/cand` | `orig/ref` & `cand/ref` `max_abs` / `max_rel` / `max_ulp` | Gate (`1e-2`) / Strict FP32 (`1e-5,1e-4`) / NaN-Inf | Repeat consistency | Notes & special-value check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `V3.1/normal` | `fp32[256, 256]` | 1 × 1 | **`agree`** | bit-identical | `3.369e-06` / `6.208e-04` / `7,234` | `0` / `0` / `0` | `1/1` (`distinct=1`) | 65,536 finite; 2 rows (`22, 32`) sit on an exact FP16 halfway tie broken differently by CUDA `libdevice.exp` vs libm `math.exp` (1 FP16 ULP), still 0 strict FP32 failures |
| `V3.1/rows129` | `fp32[129, 256]` | 1 × 1 | **`agree`** | bit-identical | `7.451e-09` / `1.637e-07` / `2` | `0` / `0` / `0` | `1/1` (`distinct=1`) | 33,024 finite; within 2 FP32 ULP |
| `V3.1/special` | `fp32[256, 256]` | 1 × 1 | **`agree`** | bit-identical | `0` / `0` / `0` | `0` / `0` / `0` | `1/1` (`distinct=1`) | All 256 input rows contain both `qNaN` and `+inf`; all 65,536 outputs are `NaN` on GPU (`0x7fffffff`) and reference (`0x7fc00000`) |
| `V3.7/normal` | `fp16[256, 128]` | 2 × 5 | **`agree`** | bit-identical | `1.562e-02` / `2.581e-03` / `4` | `0` / `n/a` / `0` | `5/5` (`distinct=1`) | r0: `max_abs=0.015625`, `max_rel=9.52e-4`, `1 ULP`; r1: `max_abs=0.0078125`, `max_rel=2.58e-3`, `4 ULP` (Tensor Core dot reduction order) |
| `V3.7/boundary` | `fp16[258, 128]` | 2 × 5 | **`agree`** | bit-identical | `1.562e-02` / `1.159e-02` / `8` | `0` / `n/a` / `0` | `5/5` (`distinct=1`) | r0: `max_abs=0.015625`, `max_rel=1.02e-3`, `2 ULP`; r1: `max_abs=0.0078125`, `max_rel=1.16e-2`, `8 ULP` (straddling rows `129`; `0` gate violations) |
| `V3.7/special` | `fp16[256, 128]` | 2 × 5 | **`agree`** | bit-identical | `0` / `0` / `0` | `0` / `n/a` / `0` | `5/5` (`distinct=1`) | Exact NaN, `+inf`, `-inf`, and finite match on both ranks: r0 `32,632 NaN / 60 +inf / 76 -inf / 0 finite`; r1 `32,691 NaN / 41 +inf / 35 -inf / 1 finite` (`(134,53) = -24560.0`, `0xf5ff`, `0 ULP`); GPU NaN payload `0x7fff` vs IEEE `0x7e00` |
| `V3.8/normal` | `bf16[128, 512]` | 4 × 5 | **`agree`** | bit-identical | `0` / `0` / `0` (**bit-identical**) | `0` / `n/a` / `0` | `5/5` (`distinct=1`) | Exact SHA-256 match on all 4 ranks (`e1f5f80d4bb9`, `11620101aa78`, `fa9b8780605e`, `0642d5dec556`); exact `128×256` tile replication |
| `V3.8/boundary` | `bf16[128, 512]` | 4 × 5 | **`agree`** | bit-identical | `0` / `0` / `0` (**bit-identical**) | `0` / `n/a` / `0` | `5/5` (`distinct=1`) | `K=72` (2 K-tiles, 8-element tail); exact SHA-256 match on all 4 ranks (`71511f5edc0f`, `dd22d4e21746`, `b925a60ad886`, `25365d181672`); exact `128×256` tile replication |
| `V3.8/special` | `bf16[128, 512]` | 4 × 5 | **`agree`** | bit-identical | `0` / `0` / `0` | `0` / `n/a` / `0` | `5/5` (`distinct=1`) | All 65,536 outputs per rank are `NaN` on GPU (`0x7fff`) and reference (`0x7fc0`); exact `128×256` tile replication |

**Classification summary:** zero semantic, tolerance, environment, or flaky mismatches
across all 9 cases (93 GPU output pairs, 279 pair/reference comparisons, 0 sentinel
cells, 0 NaN/Inf position or sign discrepancies, 0 gate failures, 0 strict FP32
failures). On the three `special` cases, `bit_identical` is `false` solely because
H800 hardware emits canonical NaN payloads `0x7fffffff` (`fp32`) and `0x7fff`
(`fp16`/`bf16`), whereas the reference encoder emits IEEE quiet NaN payloads
`0x7fc00000`, `0x7e00`, and `0x7fc0`; `compare.py` matches NaN positions and infinity
signs exactly (`nan_inf = 0`). On `V3.8/normal`, omitting intermediate `bf16_storage`
rounding (continuous Binary64 accumulation across K19 and the ring) fails rank 1
(`32,768` gate cells, `max_abs = 0.0459`, `max_ulp = 94`), reproducing the same
Page I (`#1677` / `#1678`) K19→consumer BF16 boundary recorded in
[`tutorials-repaired-001-interp.md`](../../../experiments/interp_gpu/reports/tutorials-repaired-001-interp.md).

V3.1 uses `rows129` as its second full-row count. Partial tiles are out of
scope for this unmasked kernel. Both V3.7 sides run the repaired T07 GEMM.
The sequential side waits for all peers first. The V3.8 fixture expands
each cell of a 4×2 logical input grid to a 128×256 tile. A mismatch in the
GPU mapping goes back to #258. A separate four-GPU allocation is required.

## Development-side checks

1. Preserve the returned commit unchanged. Verify the merged request commit,
   batch ID, `DONE`, environment, rank mapping, all input and output hashes,
   shapes, dtypes and statuses. A failed or absent side, rank or repeat stays
   incomplete. Check that each expected output element was written. Matching
   sentinel-only tensors can agree with each other without writing anything.
2. First compare the two GPU sides. Record a pair match as **pair agreement,
   no interpreter reference**. A mismatch is a finding and blocks the pair's
   speedup use until explained. The independent reference producer for all
   three pairs is [`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py)
   ([#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)): V3.1 performs the
   exact FP16 exponential round trip, and V3.7 and V3.8 emit per-rank physical shapes
   including the `128×256` tile replication for V3.8.

   For three-way agreement, require interpreter outputs for every case and rank.
   Compare candidate
   against original and each against that independent reference, as specified
   by [protocol §7](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only).
   For a version-1 `agree` bundle use
   `PYTHONPATH=scripts python3 -m interp.compare_pair REQUEST BUNDLE --references DIRECTORY`.
   The [comparator](../../../scripts/interp/compare_pair.py#L34) rejects
   `dist` bundles. The [combined judge](../../../experiments/interp_gpu/batches/v3_judge.py) joins both sides by
   case, repeat and rank. It reads and hash-checks every output occurrence
   and verifies the distributed hash counts. Within each case it performs
   the numerical comparisons once per distinct triple of original,
   candidate and reference bytes. The full plan has 93 output pairs
   and at most 279 numerical comparisons with references.
3. Check write footprints and NaN/Inf positions exactly, including infinity
   sign. Apply the [numeric gate](../../../scripts/interp/compare.py) of
   absolute error at most `0.01 + 0.01 * abs(reference)`. Record the separate
   FP32 strict column at `0.00001 + 0.0001 * abs(reference)`. Retain the
   max absolute, relative and ULP errors and the first failing rank, repeat
   and cell. Report differences between repeats.
4. Classify mismatches as semantics, tolerance, environment or flaky, with
   the raw evidence and the failing comparison. Distinguish exceptional
   floating-point inputs from a counterexample in the Lean domain. The
   special cases include values outside real arithmetic and still require
   a comparison. Record any in-domain contradiction as a finding on #260.
   Hold the affected pair out of speedup claims until explained and reviewed.
   The coordinator judges the result. The owner reviews classifications.

## Reproduce the table

From the repository root, render the unrun table with
`PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_judge.py`.
After the coordinator returns the three unmodified GPU bundles, use the
merged request revision to judge the pairs.

```sh
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_judge.py \
  --request-commit "$MERGED_SHA" \
  --agree "$AGREEMENT" --timing "$TIMING" --dist "$DISTRIBUTED"
```

The judge prints `pair match only` for a match in this mode. Withhold every
ratio until the references are reviewed and the owner signs off on `#258`.
To reproduce all 21 reference tensors and the 9-case `agree` verdicts against
the unmodified `v3-agree-001` (`9cf1c9501f8f43f3bfec1df85ae19857aae70a2f`) and
`v3-dist-001` (`7872ac3f4076f21be3517626432493498cecf61b`) bundles:

```sh
PYTHONPATH=scripts python3 -B scripts/equiv/v3_references.py \
  --out "$REFERENCES" \
  --agree "$AGREEMENT" \
  --agree-request-commit 923c13ba945be16bcc1a0c530fdefc73c4581c27 \
  --dist "$DISTRIBUTED" \
  --dist-request-commit 44cd149d0aacf2b1053fabd9c46d0a9d755ae8f0

PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_judge.py \
  --references "$REFERENCES" \
  --agree "$AGREEMENT" \
  --agree-request-commit 923c13ba945be16bcc1a0c530fdefc73c4581c27 \
  --dist "$DISTRIBUTED" \
  --dist-request-commit 44cd149d0aacf2b1053fabd9c46d0a9d755ae8f0

PYTHONPATH=scripts python3 -B -m interp.compare_pair \
  experiments/interp_gpu/batches/v3-agree-001 "$AGREEMENT" \
  --references "$REFERENCES"
```

Check each reference against the expected physical output layout.
A comparison of only the two GPU sides cannot establish agreement with
the interpreter. Even with all 9 cases at `agree`, speedup ratios remain
withheld pending review and `#258` owner sign-off (do not pass timing
bundles to `v3_judge.py` for ratio release; use
[`scripts/equiv/make_speedup_table.py`](../../../scripts/equiv/make_speedup_table.py)
which always withholds ratios). Protocol v1 does not supply paired timing
for V3.7 or V3.8.
[#1640](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1640) tracks the extension.
