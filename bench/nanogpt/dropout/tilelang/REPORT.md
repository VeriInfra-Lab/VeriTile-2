# NanoGPT Dropout with `p > 0`: TileLang (`#225`, K-N.28)

## Fallback Reason (Input-Mask Tensor)

Issue `#225` explicitly authorizes passing the dropout mask as an input tensor
when TileLang's RNG stream cannot be matched directly to Triton's `tl.rand`:

1. **Divergent RNG streams at pinned TileLang `35850c06`:**
   `tilelang/cuda/language/random.py` exposes
   `T.rng_init(seed, seq, off, generator="curandStatePhilox4_32_10_t")`,
   `T.rng_rand()`, and `T.rng_rand_float(bit, dist)`. That cuRAND Philox stream
   differs from Triton's `tl.rand(seed, offsets)`, so the Triton and TileLang
   keep masks are not equal for the same seed; each frontend's native dropout
   is specified relative to its own stream, and the cross-frontend statement is
   equivalence **given the same mask**.
2. **Admitted `VeriTile/TileLang/DSL` subset check:**
   Inspecting `VeriTile/TileLang/DSL/`:
   - `VeriTile/TileLang/DSL/Exports.lean` (lines 567–569) lists `"rng_init"`,
     `"rng_rand"`, and `"rng_rand_float"` in `exportedNames` (generated from
     the pinned public facade).
   - `VeriTile/TileLang/DSL/Accepted.lean` (`callAllowed`, `tileSignature?`,
     `syncSignature?`) does **not** admit `T.rng_init`, `T.rng_rand`, or
     `T.rng_rand_float`.
   - `VeriTile/TileLang/DSL/Expr.lean` (`Expr.eval`, `Expr.step`) does **not**
     model `T.rng_init`, `T.rng_rand`, or `T.rng_rand_float`.

Accordingly, [`kernels.py`](kernels.py) implements the input-mask-tensor
fallback (`Mask: T.Tensor([N], T.float32)` where `Mask[i] > 0.0` keeps lane `i`,
with `1.0`/`0.0` encoding a boolean mask, and `Cfg: T.Tensor([1], T.float32)`
holding `p`) with `TL_ENABLE_FAST_MATH: False` and zero new axioms or trust
assumptions.

## Kernels & Files

| File | Role |
| --- | --- |
| [`kernels.py`](kernels.py) | `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})` device kernels `dropout_forward`, `dropout_backward`, `dropout_backward_shifted` (negative control reading `Mask[i + 1]`), plus host wrappers `dropout_forward_host` / `dropout_backward_host`. |
| [`Kernels.lean`](Kernels.lean) | Verbatim `tilelang { ... }` quotations (`forwardKernel`, `backwardKernel`, `backwardShiftedKernel`), parametric `Program.bind` (`*_bind`), parametric `Program.accepted` (`*_accepted`), and `TL_ENABLE_FAST_MATH = false` (`*_fastMath`). |
| [`Correct.lean`](Correct.lean) | Per-CTA, whole-grid (`Nodup` covering CTA schedule + frame preservation), Philox-mask specialization, `Triton ≡ TileLang` cross-frontend equivalence, and shifted-mask / inverted-mask negative controls (`#axiomsClean`, `#print_trust_assumptions: none`). |
| [`Check.lean`](Check.lean) | Executable front-end bounds `#guard`s and closed zero-binder concrete positive and negative witnesses at `seed = 2`, `p = 1/2`, `n = 3` (reusing `Triton.Check.seed2_keep0..3`, zero `native_decide`, zero region-name hypotheses). |
| [`check_correspondence.py`](check_correspondence.py) | Python AST correspondence + 7 mutation negative controls (`--self-test`) and Lean elaborated `Program` typed round trip + `N = 37` (`M = 38` for shifted) bound-structure check (`--typed`, hand-written expectation; no exported TIR). |
| [`test_kernels.py`](test_kernels.py) | Pure-Python stdlib unit tests verifying forward, backward, shifted/inverted negative controls, derivative agreement, and agreement with Triton's Philox4x32-10 reference across seeds and `p` values. |

## Theorem Inventory

All theorems in [`Correct.lean`](Correct.lean) and [`Check.lean`](Check.lean)
pass `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and
`#print_trust_assumptions: none`, with zero region-name hypotheses (discharged
in-kernel via `VeriTile.TileLang.DSL.atomicName_toString_ne`):

- **Syntax, binding, admission, fast-math ([`Kernels.lean`](Kernels.lean)):**
  `forwardKernel_bind`, `backwardKernel_bind`, `backwardShiftedKernel_bind`,
  `forwardBound_accepted`, `backwardBound_accepted`,
  `backwardShiftedBound_accepted`, `forwardBound_fastMath`,
  `backwardBound_fastMath`, `backwardShiftedBound_fastMath`.
- **Per-CTA real-semantics execution ([`Correct.lean`](Correct.lean)):**
  `forward_eval_real`, `forward_eval`, `backward_eval_real`, `backward_eval`,
  `backwardShifted_eval` (arbitrary `RoundingModel R`, arbitrary `n ≤ 2^31`,
  `n + 1 ≤ 2^31` and `n + 1 ≤ m` for shifted).
- **Whole-grid schedule-independent execution & frame preservation ([`Correct.lean`](Correct.lean)):**
  `forward_grid_schedule`, `forward_grid`, `backward_grid_schedule`,
  `backward_grid`, `backwardShifted_grid_schedule`, `backwardShifted_grid`,
  plus `maskDropoutCell_hasDerivAt`, `maskDropoutCell_eq_deriv`,
  `maskDropoutCell_same_support`.
- **Specialization to Triton's Philox4x32-10 mask (`Spec.lean`):**
  `forward_grid_philox_spec`, `backward_grid_philox_spec` (matching
  `Spec.forward`, `Spec.backward`, and `Spec.backwardCell_eq_deriv`).
- **Cross-frontend equivalence (`Triton ≡ TileLang` given the same mask):**
  `triton_tilelang_forward_equiv` / `triton_tilelang_backward_equiv` (arbitrary
  `RoundingModel R`), `triton_tilelang_forward_equiv_exact` /
  `triton_tilelang_backward_equiv_exact` (exact `.of .fp32` cell-value equality
  under `RoundingModel.triv`), and `triton_tilelang_forward_equiv_cdiv` /
  `triton_tilelang_backward_equiv_cdiv` (host `cdiv(n, B)` × `List.finRange n`).
- **Negative controls ([`Correct.lean`](Correct.lean)):**
  - `backwardShifted_breaks_triton_tilelang_equiv`: reading `Mask[i + 1]`
    strictly disagrees with `Spec.backward` and breaks `Triton ≡ TileLang`
    whenever `keepMask p seed i ≠ keepMask p seed (i + 1)` and `dy[i] ≠ 0`
    (`p < 1`).
  - `invertedMask_breaks_triton_tilelang_equiv`: supplying `!keepMask p seed i`
    strictly disagrees with `Spec.forward` and breaks `Triton ≡ TileLang`
    whenever `x[i] ≠ 0` and `p < 1`.
- **Closed zero-binder witnesses ([`Check.lean`](Check.lean)):**
  `witness_forward_grid_p_half`, `witness_backward_grid_p_half`,
  `witness_triton_tilelang_forward_equiv_seed2`,
  `witness_triton_tilelang_backward_equiv_seed2`,
  `witness_backward_shifted_negative_seed2`,
  `witness_inverted_mask_negative_seed2`.

## Explicit Non-Claims and Limits

1. **No PyTorch RNG equality:** Does NOT claim equality with PyTorch's
   `torch.nn.Dropout` random stream or cuRAND's `T.rng_init` stream.
2. **No probabilistic claim:** Makes NO probabilistic, distributional, or
   statistical claim (no expectation, variance, independence, or uniformity
   claim).
3. **Real-arithmetic boundary:** Exact real arithmetic inside CTAs with
   abstract store rounding (`Expr.storeCell R`); exact cell-for-cell
   `Triton ≡ TileLang` equality holds under `RoundingModel.triv`. No IEEE-754
   floating-point rounding claim.
4. **Host wrappers & TIR:** Host wrappers (`dropout_forward_host`,
   `dropout_backward_host`) are not verified in Lean; `check_correspondence.py --typed`
   checks against a hand-written expected structure dictionary rather than
   exported TVM TIR (`tvm` and `tilelang` are not installed on the CPU host).
5. **No GPU run; UNSIGNED:** No GPU execution was performed, and none of the
   theorems in this directory are signed rows in the frozen tables.
