# DeepEP `T.sync_warp()` in the generated CUDA (`deepep-syncwarp-001`)

Owner list 84 item 4 (a), [#2597](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2597), request
[#2963](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2963). The warp-barrier reading of `T.sync_warp()` on
[#2916](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2916) is one barrier event on the per-warp A5 (c) counter,
joined by all 32 lanes of the warp. It assumes three things about the generated code of K25, K26 and K28:

1. every `T.sync_warp()` site (K25 `DD:317`, `DD:339`; K26 `DD:587`, `DD:608`; K28 `DC:180`, `DC:289`, `DC:348`) is
   printed as the operand-free `__syncwarp()`, which is the full mask;
2. there is one call per source site;
3. the block is whole warps, and no lane-dependent condition decides whether a lane reaches a call.

The method is the one of `deepep-namedbar-id-001` ([#2919](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2919)):
the batch compiles the kernels with the pinned TileScale `9ba8a605` JIT and exports the generated CUDA. It launches
no kernel. The result goes into the #2916 warp-barrier sign package.

## Sources read

TileScale `9ba8a605` (pinned by SHA-256 in [modules.json](modules.json)):

- `T.sync_warp()` is `tir.call_intrin("handle", tir.op.Op.get("tl.sync_warp"))` (`tilelang/language/builtin.py:1082`).
- `tl.sync_warp` takes no input (`src/op/builtin.cc:389`, `set_num_inputs(0)`).
- `codegen_cuda.cc:2752`–`2753` prints it as `__syncwarp()`, with no mask argument. CUDA defines the default mask
  of `__syncwarp` as `0xffffffff`.

The only other `__syncwarp` in the CUDA templates at this pin is in `ibgda_device.cuh` (`:420`, `:425`), which K25,
K26 and K28 do not call. A call there would appear outside the kernel body and make the test `unrecognized`.

## Tests

One H800 (`sm_90`), `env: tilescale-deepep`, `mode: compare`, shared occupancy, untimed, 1 GiB free memory per GPU.
Twelve tests, the kernels and geometries of `deepep-namedbar-id-001`: K25 (`dispatch_kernel`), K26
(`cached_dispatch_kernel`) and K28 (`combine_kernel`), each at `r2`, `r4`, `r8` and `r8_h7168`, with `num_sms = 20`
and the chunk sizes of `deepep_utils.py:14`, `:46`–`48` and `:76`–`78`. The kernels launch 768 threads.

Outputs: `cuda_source` (`uint8[262144]`, the text of `kernel.get_kernel_source()`, zero-padded) and `meta`
(`int32[8]`: source length, kernel row, `num_ranks`, `hidden`, `num_topk`, `num_experts`, `num_tokens`, 1). The
harness checks the SHA-256 of the repository copies of `dispatch.py` and `combine.py`, the same files in the
TileScale checkout, `deepep_utils.py`, the four TileScale modules of #2902 and the two TileScale sources above.

## Judge

[judge.py](judge.py) lists every `__syncwarp` call of the kernel body with its argument text, its line and the CTAs
(`blockIdx.x` < 20) it can run in, and maps the calls in order to the source sites. It reads the block size from
`__launch_bounds__`. It reuses the C statement splitter and evaluator of `deepep-namedbar-id-001/judge.py`, pinned
by SHA-256.

Each call carries its control conditions: the enclosing `if` / `else if` / `else` conditions, the conditions of the
enclosing `while` / `for` loops, and the conditions of the `break` / `continue` statements in those loops. Each
condition is classified:

| Class | Meaning |
| --- | --- |
| `lane-dependent` | calls `tl_shuffle_elect`, or names a lane id, `threadIdx.x % 32` or `& 31` (in its text or, transitively, in a write of a local it reads), or takes two values in one warp when evaluated over every lane of every warp of every CTA where the call can run |
| `warp-uniform` | one value per warp under that evaluation, or (the rule) it reads, transitively, `threadIdx.x` only as a whole parenthesized warp index `(T >> k)`, `k >= 5`, or `(T / m)`, `32 | m`, memory only through `const` pointer arguments of the kernel, no non-`const` pointer argument, no shared or local array, no local with several writes, a write under a guard or in a loop header, a bare-argument pass to a call (such as the output of `tl::ld`) or its address taken, and no call other than `min` / `max` |
| `not evaluated` | anything else; it is also a `not-evaluated` finding, so it is read by hand and never hidden behind an empty findings list |

The transitive reading takes every write of a local and ignores the control around the writes, so it does not see
a local made lane-dependent only by a lane-dependent `if` around its write. A `return` or `goto` in the kernel body
makes the test `unrecognized`, because an exited lane is not modelled.

| Test class | Meaning |
| --- | --- |
| `reported` | kernel found, every `__syncwarp` token in the kernel body a whole call statement, block size read |
| `unrecognized` | kernel not found, conditional preprocessor directive, a `__syncwarp` or `bar.warp.sync` token outside the kernel body or not a call statement, no `__launch_bounds__`, or a `return` / `goto` in the kernel body; read the source by hand |
| `compile-failed` | status `compile_error` |
| `unavailable` | any other non-`ok` status |

**PASS** (exit 0): every test is `reported`, so the calls are reported. The top-level `findings` list is the
result, whether it is empty or not: `masked` (a call with an argument), `count_mismatch` (calls and source sites
differ in number), `partial_warp` (`__launch_bounds__` not equal to the launch's 768 threads or not a multiple of
32), every `lane-dependent` condition and every `not-evaluated` condition. Exit 1 when a test is not `reported`, 2 on a malformed bundle.

## Prediction

Every test is `reported` with an empty `findings` list: K25 2, K26 2 and K28 3 operand-free calls, mapped to their
sites, `__launch_bounds__(768, 1)` (24 whole warps), and no lane-dependent condition.

This was already seen offline, not on this batch. The `cuda_source` tensors of the #2919 bundle
(`gpu-results` `5480b87a5c228ef37ffca645f1f6ffce2b8794d5`, all twelve tests) were decoded and read as data with this
judge. All twelve were `reported` with no finding. The control conditions found there were:

- the sender / receiver split `blockIdx.x % 2`, which is evaluated as uniform;
- K28's warp-0 split `threadIdx.x < 32` (`DC:289`, `DC:348` run in its `else`), which is evaluated as uniform;

No kernel body has a `return` or `goto`, and no condition is `lane-dependent`. The rule is kept conservative, so
the token-loop conditions are `not-evaluated` findings (their locals have several writes) and are read by hand:

| Test | Call | Condition | Hand read |
| --- | --- | --- | --- |
| K25 (all four) | `DD:339` | break `!(token_idx < token_end_idx)` | `token_idx` starts at `token_start_idx = min(((num_tokens + 9) / 10) * (blockIdx.x >> 1), num_tokens)` and grows by 1; `token_end_idx` is a `min` of the same terms. No `threadIdx.x`, no memory: warp-uniform |
| K26 (all four) | `DD:608` | the same break | the same form: warp-uniform |
| K28 (all four) | `DC:180` | break `!(token_idx < rank_offset + channel_offset + num_channel_tokens)` | the locals load the `const` arguments `rank_prefix_matrix` / `channel_prefix_matrix` at indices in `((threadIdx.x >> 5) + (blockIdx.x >> 1)) & 7`, `blockIdx.x` and `rank`, written unconditionally or under warp-uniform guards; `token_idx` grows by `num_round_tokens` of the same terms: warp-uniform |
| K28 (all four) | `DC:289` | loop bound of `_tmp_1` | `num_recv_tokens`, `blockIdx.x >> 1` and `threadIdx.x >> 5` only; `_tmp_1` is the loop counter: warp-uniform |

The second hand read (#2965 review 8089276591 and delta review 8089417705) agrees on the K28 rows. The judge flags
all twelve mutations of the two reviews: `m1` (`lane-dependent`), `m2` and `mA`–`mI` (`not-evaluated`; for `m2` the
mutated bound is the `DC:289` row above, which then no longer reads by hand as warp-uniform) and `m3`
(`unrecognized`).

This batch is an independent rerun on the request commit. The prediction is not an observation of this batch.

## Commands

```sh
PYTHONPATH=scripts python -m gpurun run experiments/interp_gpu/batches/deepep-syncwarp-001 --out <work>/results/deepep-syncwarp-001
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/deepep-syncwarp-001 <bundle>
python3 -B experiments/interp_gpu/batches/deepep-syncwarp-001/judge.py <bundle> --request-commit <40-hex>
python3 -B experiments/interp_gpu/batches/deepep-syncwarp-001/judge.py --source <file.cu> --kernel 25
python3 -B experiments/interp_gpu/batches/deepep-syncwarp-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-syncwarp-001 -p 'test_*.py'
```

This is evidence for the named geometries and the pinned compiler only. No ledger or limits row changes until the
result is judged.
