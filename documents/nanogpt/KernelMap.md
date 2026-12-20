# nanoGPT kernel map and reuse audit

K-N.1 ([#198](https://github.com/VeriInfra-Lab/VeriTile-2/issues/198)) of the K-N epic ([#326](https://github.com/VeriInfra-Lab/VeriTile-2/issues/326)). For each part of Karpathy's nanoGPT, this map gives the PyTorch call and its documented meaning, the kernels needed, and the state of each item that the plan says can be reused. Each row names the K-N tickets that consume it.

Marks: **(E)** evidence read in a cited source or produced by a recorded command; **(I)** inference from that evidence; **(D)** decided on a ticket. Nothing marked (I) has been checked by a proof or a run.

## Pins and sources

| Source | Pin | Use |
| --- | --- | --- |
| nanoGPT | `karpathy/nanoGPT` [`3adf61e154c3`](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) | `model.py` and `train.py` fix the parts (map #1) |
| VeriTile, state named by the ticket | fork [`84e769e4c1de`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c) | status of each reusable item |
| VeriTile, state built here | fork `main` at `32a3cfc9fda9` | build and axiom evidence (below) |
| VeriTileBench | [`39f6669cd2d7`](https://github.com/VeriInfra-Lab/VeriTileBench/tree/39f6669cd2d714c31940256a326b8b0373f5bb7f) (map #1) | current home of `bench/pretrain_kernels` |
| TileLang | [`35850c06875b`](https://github.com/tile-ai/tilelang/tree/35850c06875bcc84751417982bf7b4d662bafdbc) | `examples/gemm`, `examples/flash_attention` |
| Triton-distributed | [`7908e4ea9010`](https://github.com/ByteDance-Seed/Triton-distributed/tree/7908e4ea9010bb2238f9f05b28c904fd4b71c60a) | DDP allreduce |
| TileScale | [`71e71457d40e`](https://github.com/tile-ai/tilescale/tree/71e71457d40ed6e6a2dad297936bfdbff21d104b) | DDP allreduce |
| Triton | `v3.5.1`, commit [`0add68262ab0`](https://github.com/triton-lang/triton/tree/0add68262ab0a2e33b84524346cb27cbb2787356) | front-end documentation |
| PyTorch documentation | 2.8, read 2026-11-30 at `https://docs.pytorch.org/docs/2.8/` | documented meaning of each call |

**The PyTorch version is chosen here, not pinned.** The map pins no PyTorch version, and nanoGPT pins none either. 2.8 is the version the GPU side reported ([GpuInterNodeRuns.md](../GpuInterNodeRuns.md)). If a different version is wanted, the semantics column must be re-read. Where the 2.8 documentation is silent, the row cites PyTorch source at tag `v2.8.0` (commit `ba56102387ef`), and that citation is evidence of the implementation, not of documented semantics.

nanoGPT uses PyTorch operators only. It has no Triton or TileLang kernel (A0.2 census, [MinimalSyntax.md](../census/MinimalSyntax.md)). Under map #1, a kernel's meaning comes from its front end. The meaning of the *target*, the hand-written spec, comes from the documented PyTorch operator. A PyTorch implementation is not a definition.

## Status vocabulary

The ticket asks whether each item is "proof-complete at `84e769e` or draft". The items fall into four classes:

- **Proven.** The headline is a `specification` or theorem with a proof. `#print axioms` shows only `propext`, `Classical.choice` and `Quot.sound`. The module builds.
- **Proven modulo a registered axiom.** As above, but `#print axioms` also lists an axiom from `scripts/artifact-axiom-whitelist.txt`.
- **Draft (statement only).** The task defines `correctnessProblem : Prop` and the FP problem as definitions, with no proof. `task.json` records `proof_status: UNSOLVED` and `backend_binding_status: PENDING`. That a draft compiles says only that the statement elaborates.
- **Source only.** An external kernel file at a pinned commit, with no Lean transcription in this repository.

### Build evidence

- **(E) Lean items, built on fork `main` `32a3cfc9fda9`, 2026-11-30.** The command was `lake build bench.examples.FusedLayerNorm.RealCorrect bench.examples.FusedLayerNorm.FPEquiv VeriTile.Examples.FlashAttention1 VeriTile.Examples.FlashAttention2 VeriTile.Math.GeluTaylor20Cert VeriTile.Examples.ApproxGeLU bench.examples.VectorAdd.RealCorrect`. It ended with `Build completed successfully (3616 jobs)` and exit 0. One `lake env lean` file then ran `#print axioms` on each theorem cited below; the results are in the audit tables.
- **(E) No source change since the pin.** `git diff --quiet 84e769e HEAD` over `bench/examples/FusedLayerNorm`, `VeriTile/Examples/FlashAttention1{,.lean}`, `VeriTile/Math` and `VeriTile/Examples/ApproxGeLU{,.lean}` reports no change. VectorAdd differs from the pin: commit `e4deb736d` edits comments in `Kernels.lean` and adds three provenance lines to `VectorAdd.py`.
- **(I) The pin itself was not rebuilt.** Its dependencies (the DSL and Mathlib) changed between the pin and `main`, so the build above shows only that the unchanged sources build today. Hosted checks on `84e769e` include failures (`build`, `Lean artifact checks`). Hosted results are advisory (map #1), and they were not investigated.
- **(E) Pretrain drafts.** `bench/pretrain_kernels` is not in fork `main`: upstream `3a0d0761` moved it to VeriTileBench. All 96 files of the twelve tasks audited here, at the fork pin `84e769e`, have the same SHA-256 as the entries recorded in VeriTileBench [`bench/pretrain_kernels/validation.json`](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/pretrain_kernels/validation.json) at `39f6669`. That record states `compilation: PASS`, `independence: PASS`, `joint_import: PASS`, `proof_status: UNSOLVED` and `backend_bindings: PENDING`, under Lean 4.29.0. The record was read, not rerun.

## The kernel map

The eleven parts are those of the plan's original nanoGPT table, which the K-N tickets are split from. `GradScaler` (fp16 only) and `torch.compile` are outside the kernel scope there. `train.py` selects bf16 where the GPU supports it ([train.py L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L73)), and then the scaler is disabled ([L196](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L196)).

Configuration that the specs must cover **(E)**:
- `GPTConfig` defaults `bias=True` ([model.py L116](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L116)), but `train.py` sets `bias = False` ([L56](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L56)). Both values must be covered.
- The `train.py` defaults are `n_embd = 768`, `n_head = 12`, `block_size = 1024` and `dropout = 0.0` ([L50-L55](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L50-L55)). The head size is therefore 64.

### 1. Token and position embedding

- **nanoGPT:**
  - `wte = nn.Embedding(vocab_size, n_embd)` and `wpe = nn.Embedding(block_size, n_embd)` ([model.py L127-L128](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L127-L128)).
  - `x = drop(wte(idx) + wpe(pos))` ([L179](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L179)).
  - Weight tying: `wte.weight = lm_head.weight` ([L138](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L138)).
- **Documented meaning (E):** `nn.Embedding` is "A simple lookup table that stores embeddings of a fixed dictionary and size" ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Embedding.html)). `padding_idx` and `sparse` are not used by nanoGPT.
- **Kernels needed:**
  - Forward: gather the two rows and add them.
  - Backward: scatter-add of the output gradient into `wte` rows (repeated token ids collide, so it is atomic), and a sum over the batch into `wpe`.
  - **(I)** Because of the tying, the gradient of `wte` is the sum of the embedding contribution and the `lm_head` weight gradient (part 3).
- **Reuse:** none. **(I)** The FA-1 atomic-dQ grid theorems (part 4) give a pattern for atomic accumulation over every block schedule. The Triton coverage matrix models `tl.atomic_add` with a real grid-merge sum theorem ([TritonSubset.md](../TritonSubset.md), "Atomics").
- **Tickets:** K-N.2 [#199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/199) (Triton), K-N.3 [#200](https://github.com/VeriInfra-Lab/VeriTile-2/issues/200) (TileLang).

### 2. LayerNorm

- **nanoGPT:** `F.layer_norm(input, weight.shape, weight, bias, 1e-5)`, where `bias` is `None` when `bias=False` ([model.py L18-L27](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L18-L27)).
- **Documented meaning (E)** ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.LayerNorm.html)):
  - $y = \frac{x - E[x]}{\sqrt{Var[x] + \epsilon}} \cdot \gamma + \beta$ over the last dimension.
  - "The variance is calculated via the biased estimator".
- **Kernels needed:** a forward with optional β, and a backward for x, γ and (when present) β.
- **Reuse:** FusedLayerNorm, a forward only; see the audit. **Proven (E)** for one program instance (one row).
- **Gaps (I):**
  - **The row length is not a power of two.** Both FusedLayerNorm kernels use `tl.arange(0, N)` with the row length `N`. The Triton documentation requires `end` to be "a power of two greater than `start`" ([core.py L1640-L1650 at v3.5.1](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/core.py#L1640-L1650)), so `N = 768` is outside that documented domain. The Lean theorem does not restrict `N`. K-N.4 needs a masked variant with a power-of-two block of at least `N`, or a stated restriction on `n_embd`.
  - **β is an input of the reused kernel.** The kernel always loads β, so `bias=False` is the instance β = 0 at the spec level, which still needs a zero tensor to be passed.
  - **The theorem covers one row.** The whole-grid statement over all rows still has to be composed.
- **Tickets:** K-N.4 [#201](https://github.com/VeriInfra-Lab/VeriTile-2/issues/201) (Triton backward and optional bias), K-N.5 [#202](https://github.com/VeriInfra-Lab/VeriTile-2/issues/202) (TileLang; no example is selected at the TileLang pin, see the census).

### 3. Linear

- **nanoGPT:**
  - `c_attn`, `c_proj` (attention), `c_fc`, `c_proj` (MLP), with `bias=config.bias` ([model.py L35-L37](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L35-L37), [L82-L84](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L82-L84)).
  - `lm_head`, with `bias=False` ([L133](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L133)).
- **Documented meaning (E):** `nn.Linear` applies $y = xA^T + b$ ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Linear.html)).
- **Kernels needed:** a forward GEMM with optional bias; dX = dY·W, dW = dYᵀ·X, and db = the sum of dY over the batch.
- **Reuse:**
  - `local_triton_matmul` and the four `local_deepgemm_linear_*` tasks: **draft** (audit).
  - TileLang `examples/gemm/example_gemm.py` `matmul`: **source only**. It computes `C = A @ B` with `B` stored `(K, N)`, in fp16, with no bias ([L6-L26](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm/example_gemm.py#L6-L26)).
- **Gaps (I):** No Triton Linear proof exists to adopt. K-N.6's "adopt existing kernels" premise does not hold at either pin; see the findings. The TileLang GEMM needs either a transposed `B` or a layout argument for `x @ Wᵀ`.
- **Tickets:**
  - K-N.6 [#203](https://github.com/VeriInfra-Lab/VeriTile-2/issues/203): Triton.
  - K-N.7 [#204](https://github.com/VeriInfra-Lab/VeriTile-2/issues/204) and K-N.8 [#205](https://github.com/VeriInfra-Lab/VeriTile-2/issues/205): TileLang.

### 4. Causal self-attention

- **nanoGPT:**
  - The flash path calls `scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=…, is_causal=True)`, with q, k and v laid out `(B, nh, T, hs)` ([model.py L56-L64](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L56-L64)).
  - The manual path is `softmax(masked_fill(q·kᵀ/√hs))·v`, used only when SDPA is absent ([L66-L70](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L66-L70)).
- **Documented meaning (E)** ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)):
  - "If set to true, the attention masking is a lower triangular matrix when the mask is a square matrix".
  - The reference code builds `torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)` and uses `scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None`.
- **Kernels needed:** a flash-style forward and a backward for q, k and v.
- **Reuse:**
  - The FA-1 stack: **proven (E)**. The forward is causal, over 4D `[B, H, S, D]` views, and holds per program instance. The backward is causal, grid-launched, with atomic dQ and ordinary dK and dV stores. Its concrete-kernel grid theorems are vacuous for nonzero atomic contributions, and its generic ones have no instance for kernels whose atomics change the cell ([#790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/790)).
  - TileLang `example_mha_fwd_bhsd.py` and `example_mha_bwd_bhsd.py`: **source only**.
- **Fit (I):**
  - FA-1's `attentionRealCausal` keeps key `j` for query `i` exactly when `j ≤ i`, with an arbitrary `scale` ([Common/Spec.lean](../../VeriTile/Examples/FlashAttention1/Common/Spec.lean)). That is SDPA's `tril(diagonal=0)` on a square mask, at `scale = 1/√hs`.
  - nanoGPT training always has `L = S = T`.
- **Gaps (I):**
  - The headline forward needs `Bk * numKVBlocks = S_k` and observes one `(b, h, q-block)` program. The `boundaryD` forward needs only `S_k ≤ Bk * numKVBlocks` and `D ≤ Bd` (E).
  - The generic grid backward theorems take the per-block atomic contributions as hypotheses. The concrete-kernel theorems do not discharge them either (E):
    - `fa1BackwardAtomicDQCausalKernel_gridLaunched_backward_correct` still takes the summed dQ contribution as the hypothesis `hAtomicContrib`.
    - The `…_of_owner_tail` theorems take each owner's trace contribution as the hypothesis `hTraceBlock`.
  - All of these theorems rest on `GridLaunchedAtomic` with no ordinary write to the dQ cells. Once a program's atomic changes a dQ cell, those two hypotheses contradict each other ([#790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/790)).
    - The concrete-kernel theorems (`fa1BackwardAtomicDQCausalKernel_gridLaunched_backward_correct` and the `…_of_owner_tail` theorems) are therefore vacuous for nonzero atomic contributions. Evidence: (E) for row 30 and for row 159 at any size, in [`GridAtomicVacuity.lean`](../../tests/lean/GridAtomicVacuity.lean); (I) for the other concrete rows.
    - The generic theorems (`gridLaunchedAtomic_*`, generic in the kernel) have no instance for kernels whose atomics change the cell, which covers every FA-1 kernel. They are not vacuous in general: a kernel that stores the old value back after its atomic satisfies their hypotheses with a nonzero sum.
    - These original grid statements retain their caveats. For causal rows 157/159, [the separate event-level theorem](../../bench/nanogpt/attention/triton/Backward/Events.lean) computes the per-program events and quantifies over every permutation, and the [nonzero client](../../bench/nanogpt/attention/triton/Backward/CausalNonzero.lean) checks the causal gradient and the ordinary dK/dV owner. Additional event-level restatements cover non-causal rows 144/158 and generic rows 145, 147 and 156 ([NonCausalEvents.lean](../../bench/nanogpt/attention/triton/Backward/NonCausalEvents.lean), [NonCausalNonzero.lean](../../bench/nanogpt/attention/triton/Backward/NonCausalNonzero.lean)), concrete arbitrary-mask row 146 with full concrete dK/dV owner readback, a non-trivial partial-mask nonzero instance, and mask-dropping negative check ([MaskedEvents.lean](../../bench/nanogpt/attention/triton/Backward/MaskedEvents.lean)), FA-2 aliases 91–93, 100–101 and partition rows 95/97–99 restated as `rfl`-aliases of the FA-1 two-block kernels ([FA2Events.lean](../../bench/nanogpt/attention/triton/Backward/FA2Events.lean)), generic score-variant rows 122–126 ([ScoreVariantEvents.lean](../../bench/nanogpt/attention/triton/Backward/ScoreVariantEvents.lean)) alongside repository-authored (no upstream source) concrete Triton backward kernels for all five score-variant rows 122–126 with full concrete dK/dV owner readback, byte-for-byte peer preservation, five nonzero instances, and six negative checks ([ScoreVariantConcreteEvents.lean](../../bench/nanogpt/attention/triton/Backward/ScoreVariantConcreteEvents.lean)), F2 boundary generic rows 148/150/152/154 and concrete register-level rows 149/151/153/155 with satisfying instances ([BoundaryEvents.lean](../../bench/nanogpt/attention/triton/Backward/BoundaryEvents.lean)) plus input-level symbolic prefix execution lemmas (36/40/40/44 statements from physical inputs, no `sPre` assumption), input-level event theorems for rows 149/151/153/155, nonzero instances (including `Bd = 2 > D = 1` padded columns), and boundary/causal/D-tail negative controls ([BoundaryInputEvents.lean](../../bench/nanogpt/attention/triton/Backward/BoundaryInputEvents.lean)), and split-K row 30 plus concrete kernel-level row 31 (`rmwXchgKernel` with computed RMW events, nonzero instance, and order/drop negative checks) alongside the row-31 algebraic core ([GridAtomicEvents.lean](../../tests/lean/GridAtomicEvents.lean)). For an arbitrary generic kernel `k`, the generic-kernel theorems (rows 122–126, 147, 148, 150, 152, 154) take `dK`/`dV` readback and peer preservation as per-program hypotheses; [GenericConcreteBridge.lean](../../bench/nanogpt/attention/triton/Backward/GenericConcreteBridge.lean) instantiates all ten generic theorems with their matching concrete kernels (rows 122–126 from `ScoreVariantConcreteEvents`, row 147 from `MaskedEvents`, and rows 148/150/152/154 from `BoundaryInputEvents`), discharging `hBlock`, `hDKBlock`, `hDVBlock`, and `hPreserve` from the concrete owner-readback theorems, with ten nonzero concrete client instances in [BackwardGenericConcreteBridge.lean](../../tests/lean/BackwardGenericConcreteBridge.lean). #207 connects the nanoGPT source kernel `causal_backward` to the causal kernel and its event-level theorem ([RealCorrect.lean](../../bench/nanogpt/attention/triton/Backward/RealCorrect.lean)).
  - `dropout_p > 0` is outside every FA-1 theorem; this is the same gap as part 6.
- **Settled here: the TileLang source (the census left the choice to this ticket).** nanoGPT transposes q, k and v to `(B, nh, T, hs)` before attention ([model.py L57-L59](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L57-L59)), so the `bhsd` files are the right layout and the `bshd` and `gqa` files are not.
  - **K-N.11 takes `example_mha_fwd_bhsd.py` `flashattn`.** Its causal mask is aligned at `past_len = seq_kv - seq_q` ([L30-L71](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_fwd_bhsd.py#L30-L71)), which is the square `tril` when `seq_q = seq_kv`.
  - **K-N.12 takes the four kernels of `example_mha_bwd_bhsd.py`.** That file's own `flashattn_fwd` writes the `lse` that its backward consumes ([L15-L90](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_bwd_bhsd.py#L15-L90)), so K-N.12 also covers that forward, or relates it to K-N.11's.
  - Both examples are fp16, while nanoGPT trains in bf16.
- **Tickets:**
  - K-N.9 [#206](https://github.com/VeriInfra-Lab/VeriTile-2/issues/206) and K-N.10 [#207](https://github.com/VeriInfra-Lab/VeriTile-2/issues/207): Triton.
  - K-N.11 [#208](https://github.com/VeriInfra-Lab/VeriTile-2/issues/208) and K-N.12 [#209](https://github.com/VeriInfra-Lab/VeriTile-2/issues/209): TileLang.

### 5. GELU

- **nanoGPT:** `nn.GELU()` with no argument ([model.py L83](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L83)).
- **Documented meaning (E):** "GELU(x)=x∗Φ(x)". `approximate` has "Default: 'none'"; the tanh form applies only with `approximate='tanh'` ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.GELU.html)). nanoGPT therefore uses the exact erf form.
- **Kernels needed:** an element-wise forward, and a backward `dy · (Φ(x) + x·φ(x))`.
- **Reuse:** `GeluTaylor20Cert`, **proven modulo a registered axiom (E)**, and `exactGeLUScalarForCert` as a reusable real definition.
- **Gaps (I):**
  - **The certificate is about the wrong function.** It bounds the tanh approximation minus the exact GELU on `[83/100, 19/5]`. It says nothing about an exact-erf kernel, so it is not a correctness proof for nanoGPT's GELU. K-N.13 already says the certificate is referenced, not extended.
  - **Usable now:** `tl.erf` and `libdevice.erf` are in the Triton coverage matrix ([TritonSubset.md](../TritonSubset.md), "Unary math").
  - **Ready-made negative example:** `ApproxGeLU`'s kernel is the tanh form, which the exact spec must reject.
- **Tickets:** K-N.13 [#210](https://github.com/VeriInfra-Lab/VeriTile-2/issues/210), K-N.14 [#211](https://github.com/VeriInfra-Lab/VeriTile-2/issues/211).

### 6. Residual add and dropout

- **nanoGPT:**
  - Residuals: `x = x + attn(ln_1(x))` and `x = x + mlp(ln_2(x))` ([model.py L104-L105](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L104-L105)).
  - `nn.Dropout(config.dropout)` at four sites, with `dropout = 0.0` in `train.py`.
- **Documented meaning (E)** ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Dropout.html)):
  - In training, dropout "randomly zeroes some of the elements of the input tensor with probability p" from Bernoulli samples and scales the output by 1/(1-p).
  - "during evaluation the module simply computes an identity function".
  - **(I)** At p = 0, the scale is 1 and no element is zeroed.
- **Kernels needed:** an element-wise add. Dropout with p > 0 needs a mask from an RNG.
- **Reuse:**
  - `VectorAdd`: **proven (E)**.
  - The deterministic `tl.rand` value semantics in the coverage matrix: "Profiled `tl.rand` is modeled; complete dropout source/IO/FP proofs and state/probabilistic semantics remain separate obligations" ([TritonSubset.md](../TritonSubset.md)).
- **Gap (I):** a dropout spec can be stated only relative to the generated mask, as K-N.16 already requires. Equality with PyTorch's random stream is not claimable.
- **Tickets:**
  - K-N.15 [#212](https://github.com/VeriInfra-Lab/VeriTile-2/issues/212): residual add, and dropout at p = 0.
  - K-N.16 [#213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/213) and K-N.28 [#225](https://github.com/VeriInfra-Lab/VeriTile-2/issues/225): dropout with p > 0, optional.

### 7. Cross-entropy

- **nanoGPT:** `F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)`, with the default reduction ([model.py L187](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L187)).
- **Documented meaning (E)** ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html)):
  - $l_n = -w_{y_n} \log\frac{\exp(x_{n,y_n})}{\sum_c \exp(x_{n,c})} \cdot 1\{y_n \ne \text{ignore\_index}\}$.
  - The reduction is `'mean'` by default, dividing by $\sum_n w_{y_n} 1\{y_n \ne \text{ignore\_index}\}$; with no `weight`, that is the count of non-ignored targets.
- **Kernels needed:**
  - Forward: row log-sum-exp, a gather of the target logit, and a masked mean.
  - Backward: `(softmax − onehot) / count` on non-ignored rows, and 0 on ignored rows.
- **Reuse:** `local_cross_entropy_{fwd,dx,ignore_fwd,ignore_dx}`, **draft** (audit).
- **Gaps (I):**
  - The `ignore` drafts derive the ignored rows from an fp32 parameter `≥ 1/8` and use the index `-100`, not `-1`.
  - The drafts give per-token losses of shape `[128, 2]` with no mean.
  - The shapes are fixed (vocabulary 1024).
- **Tickets:** K-N.17 [#214](https://github.com/VeriInfra-Lab/VeriTile-2/issues/214) (Triton), K-N.18 [#215](https://github.com/VeriInfra-Lab/VeriTile-2/issues/215) (TileLang).

### 8. AdamW with parameter groups

- **nanoGPT:**
  - Two groups: tensors with `dim() >= 2` get `weight_decay`, and the others get 0.
  - `torch.optim.AdamW(optim_groups, lr, betas, fused=True)` on CUDA ([model.py L263-L287](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L263-L287)).
  - `weight_decay = 1e-1`, `beta1 = 0.9`, `beta2 = 0.95` ([train.py L60-L62](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L60-L62)).
  - The learning rate changes per step ([L258-L260](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L258-L260)).
- **Documented meaning (E)** ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html)), the algorithm box:
  - θ ← θ − γλθ;
  - m ← β₁m + (1−β₁)g;
  - v ← β₂v + (1−β₂)g²;
  - m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ);
  - θ ← θ − γ m̂/(√v̂ + ε), with the default ε = 1e-8.
  - `fused` selects the implementation and not the algorithm.
- **Kernels needed:** a per-element update of θ, m and v at step t, with λ per group and γ, t as runtime scalars.
- **Reuse:** `local_adamw_multi_{foreach,triton}_vs_loop`, **draft** (audit).
- **Gaps (I):**
  - The drafts are the first step only, with the moment buffers literally 0.
  - The constants are baked in: β₁ = 0.9, β₂ = 0.999, ε = 1e-8, a bias-corrected step factor of about `1e-2` and a decay factor of `99999/100000`. **(I)** These fit γ = 1e-3 and λ = 1e-2, the PyTorch defaults.
  - There is one group, and the shape is fixed at 32 × 512.
  - None of t, γ, λ or β₂ = 0.95 is a parameter.
- **Tickets:** K-N.19 [#216](https://github.com/VeriInfra-Lab/VeriTile-2/issues/216) (Triton), K-N.20 [#217](https://github.com/VeriInfra-Lab/VeriTile-2/issues/217) (TileLang).

### 9. Gradient clipping

- **nanoGPT:** `torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)` with [`grad_clip = 1.0` at L63](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L63) ([call at train.py L307-L309](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L307-L309)).
- **Documented meaning (E)** ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.utils.clip_grad_norm_.html)):
  - "The norm is computed over the norms of the individual gradients of all parameters, as if the norms of the individual gradients were concatenated into a single vector". The norm type defaults to 2, and "Gradients are modified in-place".
  - [`clip_grads_with_norm_`](https://docs.pytorch.org/docs/2.8/generated/torch.nn.utils.clip_grads_with_norm_.html) documents `grad = grad * max_norm / (total_norm + 1e-6)`.
  - **(E, source, not documentation)** v2.8.0 clamps that coefficient at 1.0 ([clip_grad.py L155-L159](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/nn/utils/clip_grad.py#L155-L159)).
  - **(I)** [#218](https://github.com/VeriInfra-Lab/VeriTile-2/issues/218) requires the norm-below-threshold case to leave gradients unchanged. This rules out amplifying a small gradient and calls for an upper clamp at 1. In the interval `(max_norm − 1e-6, max_norm)`, the implementation still shrinks the gradient slightly because the denominator includes epsilon. The spec must distinguish this boundary case.
- **Kernels needed:** a per-tensor sum of squares, a global reduction to the total norm, the coefficient, and an element-wise scale.
- **Reuse:** `local_grad_norm_foreach_vs_loop`, **draft** (audit).
- **Gaps (I):** the draft stacks 32 per-tensor 2-norms of a fixed 32 × 512 input. It has no total norm, no coefficient and no scaling.
- **Tickets:** K-N.21 [#218](https://github.com/VeriInfra-Lab/VeriTile-2/issues/218) (Triton), K-N.22 [#219](https://github.com/VeriInfra-Lab/VeriTile-2/issues/219) (TileLang).

### 10. DDP gradient allreduce

- **nanoGPT:**
  - `DDP(model, device_ids=[ddp_local_rank])` ([train.py L212](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212)).
  - Synchronization happens only on the last micro-step, through `require_backward_grad_sync` ([L298](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L298)).
- **Documented meaning (E)** ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)):
  - "The module performs an all-reduce step on gradients".
  - "the gradients between different nodes are averaged".
  - `no_sync()` disables synchronization, and the gradients are synchronized later.
  - `require_backward_grad_sync` is not documented; nanoGPT's comment says it is what `no_sync` toggles.
  - **(I) The spec target is the mean over ranks.**
- **Kernels needed:** an allreduce (sum), followed by division by the world size.
- **Reuse, source only:**
  - Triton-distributed [`python/triton_dist/kernels/nvidia/allreduce.py`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py), seven kernels.
  - TileScale [`examples/distributed/allreduce/example_multimem_allreduce.py`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/allreduce/example_multimem_allreduce.py), three kernels. The census lists both files.
- **Route (D):** under user decision w ([#54 comment](https://github.com/VeriInfra-Lab/VeriTile-2/issues/54#issuecomment-7241041587), 2026-11-28), route B (per-cell proofs, not through C3) covers all K-line proofs. The dependencies of #220 on #54 and #343 were removed (general C3 part 2 / #54 is **refuted by counterexample** for launches that read RMW return values in [#2335](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2335), landed in [#2367](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2367); see [TargetLedger.md](../TargetLedger.md#rules)). The K-line re-plan ([#664 comment](https://github.com/VeriInfra-Lab/VeriTile-2/issues/664#issuecomment-7233725164)) lists #198–#219 and #221–#227 as "Not route B": they are single-GPU, or TileLang and consistency work.
- **Tickets:** K-N.23 [#220](https://github.com/VeriInfra-Lab/VeriTile-2/issues/220) (route B), K-N.24 [#221](https://github.com/VeriInfra-Lab/VeriTile-2/issues/221).

### 11. Generation (optional)

- **nanoGPT:** `generate` ([model.py L306-L330](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L306-L330)) runs these steps:
  - `logits[:, -1, :] / temperature`;
  - `torch.topk`, then setting logits below the k-th value to `-inf`;
  - `F.softmax`;
  - `torch.multinomial(probs, num_samples=1)`.
- **Documented meaning (E):**
  - `topk` "Returns the k largest elements", and "the indices of tied elements are not guaranteed to be stable" ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.topk.html)).
  - `multinomial` samples indices from the row distributions, and "The rows of input do not need to sum to one" ([docs](https://docs.pytorch.org/docs/2.8/generated/torch.multinomial.html)).
- **Kernels needed:** a scale, a top-k threshold mask, a row softmax, and sampling.
- **Reuse:** none.
  - **(I)** The filter uses `<` against the k-th value, so tied logits survive, and the spec must allow more than k survivors.
  - **(I)** Sampled indices are not comparable with PyTorch's; this is the subject of K-N.30.
- **Tickets:**
  - K-N.27 [#224](https://github.com/VeriInfra-Lab/VeriTile-2/issues/224): temperature and top-k filter.
  - K-N.29 [#226](https://github.com/VeriInfra-Lab/VeriTile-2/issues/226): multinomial sampling.
  - K-N.30 [#227](https://github.com/VeriInfra-Lab/VeriTile-2/issues/227): comparison rule for sampled indices.

The consistency tickets K-N.25 [#222](https://github.com/VeriInfra-Lab/VeriTile-2/issues/222) and K-N.26 [#223](https://github.com/VeriInfra-Lab/VeriTile-2/issues/223) relate the Triton and TileLang kernels of parts 1–9 and have no reusable item of their own.

## Reuse audit

The repository’s [stable softmax](../../bench/examples/SoftmaxStable/Proofs/LegacyRealEquiv.lean) and [reciprocal softmax](../../bench/examples/SoftmaxReciprocal/Proofs/LegacyRealEquiv.lean) prove equality of the tagged bf16 output cells of their two implementations for positive tile sizes and every rounding model. Each theorem compares two implementations. Establishing that either implements mathematical softmax requires a separate specification proof. The attention mask, score computation and end-to-end nanoGPT attention remain separate obligations.

### Lean items in this repository (proven; build evidence above)

| Item | Headline at `84e769e` | Kernel-manifest row at the pin | `#print axioms` on `main` (E) | Fit to nanoGPT (I) |
| --- | --- | --- | --- | --- |
| `bench/examples/FusedLayerNorm` | [`two_pass_layernorm_correct`, `fused_layernorm_correct`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/bench/examples/FusedLayerNorm/RealCorrect.lean#L19-L59); [`layernorm_equiv`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/bench/examples/FusedLayerNorm/FPEquiv.lean#L29) | `two_pass_layernorm_correct`, `fused_layernorm_correct`, `layernorm_fp_equiv`: `proven`, "per-program; symbolic row length and stride" | the three standard axioms | Forward only. β is required. `tl.arange(0, N)` needs a power-of-two `N`, and 768 is not one. One row. |
| FA-1 stack, `VeriTile/Examples/FlashAttention1/` | [`fa1_forward_correct_4D_causal_views`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/VeriTile/Examples/FlashAttention1/Core.lean#L696); [`fa1_causal_boundaryD_refines_naive_reference_views`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/VeriTile/Examples/FlashAttention1/NaiveRefinement.lean#L140); [`gridLaunchedAtomic_causalBoundaryD_backward_correct`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/VeriTile/Examples/FlashAttention1/Backward.lean#L6093) (event-level replacement: `generic_causalBoundaryD_backward_all_schedules` in [BoundaryEvents.lean](../../bench/nanogpt/attention/triton/Backward/BoundaryEvents.lean), instantiated on the concrete kernel with discharged `dK`/`dV` owner readback in `row154_causalBoundaryD_generic_bridge` of [GenericConcreteBridge.lean](../../bench/nanogpt/attention/triton/Backward/GenericConcreteBridge.lean)); [`fa1BackwardAtomicDQCausalKernel_gridLaunched_backward_correct`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/VeriTile/Examples/FlashAttention1/Backward.lean#L6693) (event-level replacement: `causal_correct` in [Events.lean](../../bench/nanogpt/attention/triton/Backward/Events.lean)) | `fa1_forward_4d_causal`, `fa1_causal_boundaryd_naive_refine`, `fa1_backward_causal_atomic_full_grid` and siblings: `proven` | the three standard axioms, for each of the four | The causal mask `j ≤ i` and the free `scale` match SDPA with `is_causal=True` and `L = S`. Lean only, with no Python source. No dropout. The backward theorems carry a [#790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/790) caveat: `fa1BackwardAtomicDQCausalKernel_gridLaunched_backward_correct` (concrete) is vacuous for nonzero atomic contributions, and `gridLaunchedAtomic_causalBoundaryD_backward_correct` (generic in the kernel) has no instance for kernels whose atomics change the cell; event-level replacements and concrete generic-bridge instantiations live under `bench/nanogpt/attention/triton/Backward/` (tracked on [#1286](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1286)). |
| `GeluTaylor20Cert`, `VeriTile/Math/` | [`geluError_mid_taylor20_cert_standalone`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/VeriTile/Math/GeluTaylor20Cert.lean#L69) | no separate manifest row; the `approx_gelu` row uses this certificate: `proven`, "polynomial approximation surface" | standard axioms plus [`geluError_mid_taylor20_approx`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/VeriTile/Math/GeluTaylor20Cert.lean#L59), which is whitelisted | A tanh-versus-erf error bound on [0.83, 3.8], not an exact-GELU kernel proof. Reusable: `exactGeLUScalarForCert`, and `ApproxGeLU` as a negative example. |
| `bench/examples/VectorAdd` | [`add_kernel_correctness`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/bench/examples/VectorAdd/RealCorrect.lean#L25) | `vector_add_aligned`: `proven` | the three standard axioms | Residual add; the masked form is `FlatVectorAdd`. |

### Pretrain tasks (draft; statement only)

At the fork pin each task is under `bench/pretrain_kernels/tasks/<id>/` ([README](https://github.com/VeriInfra-Lab/VeriTile-2/blob/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/README.md): "No case is currently claimed as a proved equivalence"). The same bytes are at [VeriTileBench `39f6669`](https://github.com/VeriInfra-Lab/VeriTileBench/tree/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/pretrain_kernels/tasks). Every task's `task.json` reads `proof_status: UNSOLVED`, `backend_binding_status: PENDING`, `conversion_status: LEAN_DRAFT` and `source_organization_status: PROVISIONAL_LOWERING`. `Kernels.lean` holds two explicit arithmetic lowerings of a PyTorch graph, written in the Triton DSL ("Connection to each selected native backend remains a separate unsolved goal"). There is no Triton source file to adopt. Build status: compilation `PASS` in VeriTileBench's `validation.json`, recorded and not rerun (see the build evidence).

| Task | Shape at the pin (`task.json`) | What `correctnessProblem` states (E) | Gap to nanoGPT (I) |
| --- | --- | --- | --- |
| [`local_triton_matmul`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_triton_matmul) | x 65×257, W 65×257, b 65, in bf16 | `Σ x·(W/50) + b/50`, with the init scale baked in | Fixed shape; the scale constant; no backward |
| [`local_deepgemm_linear_fwd`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_deepgemm_linear_fwd) | x 2×128×2048, W 2048×2048 | `x·(W/50)ᵀ` | Fixed shape and scale |
| [`local_deepgemm_linear_fwd_bias`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_deepgemm_linear_fwd_bias) | as above, plus b 2048 | `x·(W/50)ᵀ + b/50` | Fixed shape and scale |
| [`local_deepgemm_linear_dx`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_deepgemm_linear_dx) | dY 2×128×2048, W | dX | Fixed shape |
| [`local_deepgemm_linear_wgrad`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_deepgemm_linear_wgrad) | two 2×128×2048 inputs | dW = Σ dYᵀ·X over 256 rows | Fixed shape; there is no db task |
| [`local_cross_entropy_fwd`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_cross_entropy_fwd) | logits 128×2×1024, int targets | per-token loss | No mean; fixed vocabulary |
| [`local_cross_entropy_dx`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_cross_entropy_dx) | as above, plus upstream gradient | dlogits | As above |
| [`local_cross_entropy_ignore_fwd`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_cross_entropy_ignore_fwd) | adds an fp32 selector | the loss is 0 where the selector is `< 1/8`; ignored targets are set to `-100` | Not `ignore_index=-1` on the targets; no mean |
| [`local_cross_entropy_ignore_dx`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_cross_entropy_ignore_dx) | as above | dlogits with the ignored rows | As above |
| [`local_adamw_multi_foreach_vs_loop`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_adamw_multi_foreach_vs_loop) | θ 32×512 fp32, g bf16 | the first AdamW step from zero moments, with constants baked in | One group; β₂ = 0.999; no t, γ or λ parameters |
| [`local_adamw_multi_triton_vs_loop`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_adamw_multi_triton_vs_loop) | as above | as above | As above |
| [`local_grad_norm_foreach_vs_loop`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/84e769e4c1de259841925d867b5b3bec916eb77c/bench/pretrain_kernels/tasks/local_grad_norm_foreach_vs_loop) | 32×512 bf16, output 32 in fp64 | the 32 per-tensor 2-norms | No total norm, coefficient or scaling |

### External sources (source only; no proof in this repository)

| Item | File at its pin | Part |
| --- | --- | --- |
| TileLang GEMM | [`examples/gemm/example_gemm.py`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm/example_gemm.py) | 3 |
| TileLang flash attention | [`example_mha_fwd_bhsd.py`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_fwd_bhsd.py), [`example_mha_bwd_bhsd.py`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_bwd_bhsd.py) | 4 |
| Triton-distributed allreduce | [`python/triton_dist/kernels/nvidia/allreduce.py`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py) | 10 |
| TileScale allreduce | [`examples/distributed/allreduce/example_multimem_allreduce.py`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/allreduce/example_multimem_allreduce.py) | 10 |

## Findings for the downstream tickets

1. **No Triton kernel proof exists to adopt for Linear, cross-entropy, AdamW or gradient clipping (E).** Every `local_*` task the plan names is a statement-only draft over fixed shapes and baked-in constants. K-N.6 (#203) and K-N.17 (#214) are titled "adopt existing kernels". K-N.19 (#216) says "adopt and add parameter groups". K-N.21 (#218) names `local_grad_norm_*` reuse in the deliverable. **(I)** For these four, a draft can serve as a shape-specific cross-check of a new spec. The kernels and their proofs are new work, and the sizes of those tickets were set on the opposite assumption.
2. **The FusedLayerNorm forward does not apply to `n_embd = 768` as written (I),** because of the power-of-two `tl.arange` rule (part 2).
3. **`GeluTaylor20Cert` is not a GELU kernel proof (E),** and it depends on the whitelisted axiom `geluError_mid_taylor20_approx`.
4. **The only proven, directly reusable stacks are FA-1 for attention and VectorAdd for the residual (E).**
5. **Two semantic choices are owed by the spec tickets (I):** the epsilon boundary of the clamp in clipping (K-N.21), and tie handling in top-k (K-N.27).
6. **Census sources (E).** The [census](../census/MinimalSyntax.md) records the audited benchmark drafts and the BHSD forward and backward TileLang files selected by K-N.1.
