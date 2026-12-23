-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/minference/example_vertical_slash_sparse_attn.py:74-317; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/linear_attention/example_linear_attn_fwd.py:12-82; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/linear_attention/example_linear_attn_bwd.py:12-120; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc benchmark/compile_speed/kernel_zoo.py:134-153
-- Licence: MIT
-- Changes: transcribed to Lean; pinned texts kept as source strings where the TileLang parser refuses them, with controls that change only the named constructs
import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import bench.nanogpt.attention.tilelang.Forward.Correspondence
import bench.nanogpt.attention.tilelang.Backward.Check

/-! UNSIGNED (#2687, matched batch 4). Eight supplemental TileLang cells.

* Dense MHA forward, `examples/flash_attention/example_mha_fwd_bhsd.py` (`attention_fwd_triton3`,
  `attention_llama`, `flash_attn`). The front end admits the pinned quotation
  (`Forward.flashattnProgram_accepted`). `mhaFwd_structural` states the structural result over
  that quotation: the causal whole-grid run succeeds, every logical `Output` cell holds an fp16
  value, and every other global cell is untouched. `mhaFwd_premises` witnesses every premise.
* MHA backward, `examples/flash_attention/example_mha_bwd_bhsd.py` (`triton_attention`). The same
  structural result for the three-stage backward pipeline over its three admitted quotations
  (`mhaBwd_structural`, witnessed by `mhaBwd_premises`). The forward entry of that file (census
  root 1, admitted in `tests/lean/TileLangPinnedRoots.lean`) has no structural result here.
* The vertical/slash sparse attention, linear attention and SwiGLU entries are refused. Each is a
  pinned source string with the exact diagnostic, then derived texts that change one named
  construct at a time, down to an admitted control. `scripts/test_tilelang_counterparts4.py`
  compares each pinned text with the AST of the verified upstream blob, and each derived text
  with its base after the listed replacements.

Structural only; FP value waits for upstream. The two structural theorems are weakenings of
existing real-semantics theorems; no floating-point value is claimed. A control is not upstream
source and carries no claim about the kernel; it only locates the refusal. No GPU, numerical or
cross-language claim, and no Triton counterpart is asserted to be equivalent. -/

namespace VeriTile.Bench.TileLangCounterparts.Batch4
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops

/-! ### Dense MHA forward (attention_fwd_triton3, attention_llama, flash_attn) -/

section Forward
open VeriTile.Bench.NanoGPT.Attention VeriTile.Bench.NanoGPT.Attention.TileLang.Forward

/-- Structural result of the admitted `example_mha_fwd_bhsd.py` quotation, causal branch, whole
grid under any duplicate-free covering CTA schedule: the run succeeds, writes an fp16 value to
every logical `Output` cell, and leaves every global cell outside `Output` unchanged. -/
theorem mhaFwd_structural (cfg : Config) (q k v : Tensor cfg.B cfg.H cfg.T cfg.D)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks)) (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks, p ∈ sched)
    (σ₀ : DistState) (hin : InputsLoaded cfg σ₀ q k v) :
    ∃ σFinal, evalFlashAttnProgramGrid flashattnProgram cfg true sched σ₀ = some σFinal ∧
      (∀ (bz : Fin cfg.B) (by_ : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D), ∃ x : ℝ,
        σFinal.cell (cfg.qGlobalAddr "Output" bz by_ s.val d.val) = floatCell .fp16 (some x)) ∧
      (∀ (p : Addr) (r : Rank), p.space = .global r → p.region ≠ ⟨"Output"⟩ →
        σFinal.cell p = σ₀.cell p) := by
  obtain ⟨σFinal, hrun, hout, hframe⟩ :=
    flashattnProgram_causal_forward_grid_correct cfg q k v sched hnd hcov σ₀ hin
  exact ⟨σFinal, hrun, fun bz by_ s d => ⟨_, hout bz by_ s d⟩, hframe⟩

/-- All global cells hold the fp16 value `0`. -/
noncomputable def zeroState : DistState :=
  { DistState.single default with cell := fun _ => floatCell .fp16 (some 0) }

/-- The witness for every premise of `mhaFwd_structural`: two query tiles of two rows on the
reversed schedule of `Forward.Check`, zero inputs loaded in `zeroState`. -/
theorem mhaFwd_premises :
    Check.reversedSched4.Nodup ∧
    (∀ p : Fin Check.cfg4.B × Fin Check.cfg4.H × Fin Check.cfg4.qBlocks, p ∈ Check.reversedSched4) ∧
    InputsLoaded Check.cfg4 zeroState (fun _ => 0) (fun _ => 0) (fun _ => 0) := by
  refine ⟨by decide, ?_, ⟨?_, ?_, ?_⟩⟩
  · rintro ⟨bz, by_, bx⟩
    fin_cases bz; fin_cases by_; fin_cases bx <;> decide
  all_goals exact fun _ _ _ _ _ => ⟨0, rfl, fun _ => rfl⟩

theorem mhaFwd_instance :
    ∃ σFinal, evalFlashAttnProgramGrid flashattnProgram Check.cfg4 true Check.reversedSched4 zeroState =
      some σFinal :=
  let ⟨hnd, hcov, hin⟩ := mhaFwd_premises
  (mhaFwd_structural _ _ _ _ _ hnd hcov _ hin).imp fun _ h => h.1

#axiomsClean mhaFwd_structural
#axiomsClean mhaFwd_premises
#axiomsClean mhaFwd_instance

end Forward

/-! ### MHA backward (triton_attention) -/

section Backward
open VeriTile.Triton (TileIndex FloatDType)
open VeriTile.Bench.NanoGPT.Attention VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
open VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check (pipeCfg64 zeroTensor64 mkPipeState64 sentinelAddr)

/-- Structural result of the three admitted backward quotations of `example_mha_bwd_bhsd.py`
(preprocess, backward, postprocess), causal branch: each compiles, the pipeline run succeeds with
only fp32 atomic-add emissions, every `dQ_out`, `dK` and `dV` cell holds an fp16 value, and every
other global cell outside the scratch `Delta` and `dQ` buffers is unchanged. -/
theorem mhaBwd_structural (cfg : PipelineConfig)
    (q k v dO : Tensor cfg.bwd.B cfg.bwd.H cfg.bwd.T cfg.bwd.D)
    (prepSched : List (Fin cfg.prep.B × Fin cfg.prep.H × Fin cfg.prep.seqBlocks))
    (bwdSched : List (Fin cfg.bwd.B × Fin cfg.bwd.H × Fin cfg.bwd.kvBlocks))
    (postSched : List (Fin cfg.post.B × Fin cfg.post.H × Fin cfg.post.seqBlocks))
    (hPrepNd : prepSched.Nodup) (hPrepCov : ∀ p, p ∈ prepSched)
    (hBwdNd : bwdSched.Nodup) (hBwdCov : ∀ p, p ∈ bwdSched)
    (hPostNd : postSched.Nodup) (hPostCov : ∀ p, p ∈ postSched)
    (σ : DistState)
    (hQ : Tensor4DLoaded "Q" .fp16 σ q)
    (hK : Tensor4DLoaded "K" .fp16 σ k)
    (hV : Tensor4DLoaded "V" .fp16 σ v)
    (hO : Tensor4DLoaded "O" .fp16 σ (sdpa q k v))
    (hDO : Tensor4DLoaded "dO" .fp16 σ dO)
    (hLSE : Tensor3DLoaded "lse" .fp32 σ (lseBase2 (causalLseNat q k)))
    (hDQZero : ∀ (b : Fin cfg.bwd.B) (h : Fin cfg.bwd.H) (s : Fin cfg.bwd.T) (d : Fin cfg.bwd.D),
      σ.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0)) :
    ∃ pPrep pBwd pPost σFinal es,
      compileFlashAttnBwdPrep flashattnBwdPreprocessProgram = .ok pPrep ∧
      compileFlashAttnBwd flashattnBwdProgram = .ok pBwd ∧
      compileFlashAttnBwdPost flashattnBwdPostprocessProgram = .ok pPost ∧
      execCompiledPipeline pPrep pBwd pPost cfg true prepSched bwdSched postSched σ = some (σFinal, es) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ (b : Fin cfg.bwd.B) (h : Fin cfg.bwd.H) (s : Fin cfg.bwd.T) (d : Fin cfg.bwd.D),
        (∃ x : ℝ, σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dQ_out" b.val h.val s.val d.val) =
          floatCell .fp16 (some x)) ∧
        (∃ x : ℝ, σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some x)) ∧
        (∃ x : ℝ, σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some x))) ∧
      (∀ p : Addr, p.space = .global 0 →
        p.region ≠ ⟨"Delta"⟩ → p.region ≠ ⟨"dQ"⟩ → p.region ≠ ⟨"dK"⟩ →
        p.region ≠ ⟨"dV"⟩ → p.region ≠ ⟨"dQ_out"⟩ →
        σFinal.cell p = σ.cell p) := by
  obtain ⟨pPrep, pBwd, pPost, σFinal, es, hcp, hcb, hcpo, hrun, hfp32, hvals, hfr⟩ :=
    compiled_pipeline_causal_backward_correct cfg q k v dO prepSched bwdSched postSched
      hPrepNd hPrepCov hBwdNd hBwdCov hPostNd hPostCov σ hQ hK hV hO hDO hLSE hDQZero
  refine ⟨pPrep, pBwd, pPost, σFinal, es, hcp, hcb, hcpo, hrun, hfp32, fun b h s d => ?_, hfr⟩
  obtain ⟨h1, h2, h3⟩ := hvals b h s d
  exact ⟨⟨_, h1⟩, ⟨_, h2⟩, ⟨_, h3⟩⟩

private theorem sdpa_zero64 : sdpa zeroTensor64 zeroTensor64 zeroTensor64 = zeroTensor64 := by
  funext ⟨b, h, s, d, u⟩
  unfold sdpa masked
  simp only [zeroTensor64, mul_zero, Finset.sum_const_zero, zero_div]

private def prepSched64 : List (Fin pipeCfg64.prep.B × Fin pipeCfg64.prep.H × Fin pipeCfg64.prep.seqBlocks) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩),
   (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩)]

private def bwdSched64 : List (Fin pipeCfg64.bwd.B × Fin pipeCfg64.bwd.H × Fin pipeCfg64.bwd.kvBlocks) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩),
   (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩)]

private def postSched64 : List (Fin pipeCfg64.post.B × Fin pipeCfg64.post.H × Fin pipeCfg64.post.seqBlocks) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩)]

private theorem prepSched64_nd : prepSched64.Nodup := by decide
private theorem bwdSched64_nd : bwdSched64.Nodup := by decide
private theorem postSched64_nd : postSched64.Nodup := by decide

private theorem prepSched64_cov : ∀ p, p ∈ prepSched64 := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 2 at hk
  have : b = 0 := by omega
  have : h = 0 := by omega
  subst_vars
  have : k = 0 ∨ k = 1 := by omega
  rcases this with rfl | rfl <;> simp [prepSched64]

private theorem bwdSched64_cov : ∀ p, p ∈ bwdSched64 := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 2 at hk
  have : b = 0 := by omega
  have : h = 0 := by omega
  subst_vars
  have : k = 0 ∨ k = 1 := by omega
  rcases this with rfl | rfl <;> simp [bwdSched64]

private theorem postSched64_cov : ∀ p, p ∈ postSched64 := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 1 at hk
  have : b = 0 := by omega
  have : h = 0 := by omega
  have : k = 0 := by omega
  subst_vars; simp [postSched64]

/-- The witness for every premise of `mhaBwd_structural`, on the upstream block sizes of
`Backward.Check` (`T = D = 64`) with zero tensors. The proofs follow that module's closed witness. -/
theorem mhaBwd_premises :
    prepSched64.Nodup ∧ (∀ p, p ∈ prepSched64) ∧ bwdSched64.Nodup ∧ (∀ p, p ∈ bwdSched64) ∧
    postSched64.Nodup ∧ (∀ p, p ∈ postSched64) ∧
    Tensor4DLoaded "Q" .fp16 mkPipeState64 zeroTensor64 ∧
    Tensor4DLoaded "K" .fp16 mkPipeState64 zeroTensor64 ∧
    Tensor4DLoaded "V" .fp16 mkPipeState64 zeroTensor64 ∧
    Tensor4DLoaded "O" .fp16 mkPipeState64 (sdpa zeroTensor64 zeroTensor64 zeroTensor64) ∧
    Tensor4DLoaded "dO" .fp16 mkPipeState64 zeroTensor64 ∧
    Tensor3DLoaded "lse" .fp32 mkPipeState64 (lseBase2 (causalLseNat zeroTensor64 zeroTensor64)) ∧
    (∀ (b : Fin pipeCfg64.bwd.B) (h : Fin pipeCfg64.bwd.H) (s : Fin pipeCfg64.bwd.T) (d : Fin pipeCfg64.bwd.D),
      mkPipeState64.cell (global4DAddr pipeCfg64.bwd.H pipeCfg64.bwd.T pipeCfg64.bwd.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0)) := by
  have hPipeCell : ∀ (nm : String) (b : Fin 1) (h : Fin 1) (s : Fin 64) (d : Fin 64),
      nm ≠ "sentinel" → nm ≠ "lse" →
      nm ∈ (["Q", "K", "V", "O", "dO"] : List String) →
      mkPipeState64.cell (global4DAddr 1 64 64 nm b.val h.val s.val d.val) = floatCell .fp16 (some 0) := by
    intro nm b h s d hns hnl hin
    unfold mkPipeState64
    dsimp only
    rw [if_neg (by intro heq; exact hns (congrArg (fun a => a.region.name) heq))]
    rw [dif_neg (by intro h1; exact hnl (congrArg (fun r => r.name) h1.2.1))]
    rw [if_pos (by
      refine ⟨rfl, ?_⟩
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hin
      rcases hin with rfl | rfl | rfl | rfl | rfl <;> simp [global4DAddr])]
  have hQ : Tensor4DLoaded "Q" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "Q" b h s d (by decide) (by decide) (by decide)
  have hK : Tensor4DLoaded "K" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "K" b h s d (by decide) (by decide) (by decide)
  have hV : Tensor4DLoaded "V" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "V" b h s d (by decide) (by decide) (by decide)
  have hO : Tensor4DLoaded "O" .fp16 mkPipeState64 (sdpa zeroTensor64 zeroTensor64 zeroTensor64) := by
    rw [sdpa_zero64]
    exact fun b h s d => hPipeCell "O" b h s d (by decide) (by decide) (by decide)
  have hDO : Tensor4DLoaded "dO" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "dO" b h s d (by decide) (by decide) (by decide)
  have hLSE : Tensor3DLoaded "lse" .fp32 mkPipeState64
      (lseBase2 (causalLseNat zeroTensor64 zeroTensor64)) := fun b h s => by
    have hb : b = ⟨0, by decide⟩ := Fin.ext (by omega)
    have hh : h = ⟨0, by decide⟩ := Fin.ext (by omega)
    subst hb; subst hh
    unfold mkPipeState64
    dsimp only
    rw [if_neg (by intro heq; have := congrArg (fun a => a.region.name) heq; simp [global3DAddr, sentinelAddr] at this)]
    have hcond : (global3DAddr 1 64 "lse" 0 0 s.val).space = .global 0 ∧
        (global3DAddr 1 64 "lse" 0 0 s.val).region = ⟨"lse"⟩ ∧
        (global3DAddr 1 64 "lse" 0 0 s.val).offset < 64 := by
      refine ⟨rfl, rfl, ?_⟩
      simp [global3DAddr, s.isLt]
    rw [dif_pos hcond]
    have hsEq : (⟨(global3DAddr 1 64 "lse" 0 0 s.val).offset, hcond.2.2⟩ : Fin 64) = s :=
      Fin.ext (by simp [global3DAddr])
    rw [hsEq]
  have hDQZ : ∀ (b : Fin 1) (h : Fin 1) (s : Fin 64) (d : Fin 64),
      mkPipeState64.cell (global4DAddr 1 64 64 "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0) := by
    intro b h s d
    unfold mkPipeState64
    dsimp only
    rw [if_neg (by intro heq; have := congrArg (fun a => a.region.name) heq; simp [global4DAddr, sentinelAddr] at this)]
    rw [dif_neg (by intro h1; have := congrArg (fun r => r.name) h1.2.1; simp [global4DAddr] at this)]
    rw [if_neg (by intro h1; rcases h1.2 with h2 | h2 | h2 | h2 | h2 <;> (have := congrArg (fun r => r.name) h2; simp [global4DAddr] at this))]
  exact ⟨prepSched64_nd, prepSched64_cov, bwdSched64_nd, bwdSched64_cov, postSched64_nd, postSched64_cov,
    hQ, hK, hV, hO, hDO, hLSE, hDQZ⟩

theorem mhaBwd_instance :
    ∃ pPrep pBwd pPost σFinal es,
      execCompiledPipeline pPrep pBwd pPost pipeCfg64 true prepSched64 bwdSched64 postSched64 mkPipeState64 =
        some (σFinal, es) := by
  obtain ⟨h1, h2, h3, h4, h5, h6, hQ, hK, hV, hO, hDO, hLSE, hDQZ⟩ := mhaBwd_premises
  obtain ⟨pPrep, pBwd, pPost, σFinal, es, -, -, -, hrun, -⟩ :=
    mhaBwd_structural pipeCfg64 _ _ _ _ _ _ _ h1 h2 h3 h4 h5 h6 _ hQ hK hV hO hDO hLSE hDQZ
  exact ⟨pPrep, pBwd, pPost, σFinal, es, hrun⟩

#axiomsClean mhaBwd_structural
#axiomsClean mhaBwd_premises
#axiomsClean mhaBwd_instance

end Backward

/-! ### Refusals -/

set_option maxHeartbeats 16000000
set_option maxRecDepth 16384

/-- The parser's diagnostic for a quoted source, or `none` when it parses. -/
def parseError (env : Environment) (src : String) : Option String :=
  match Parser.runParserCategory env `term src with
  | .ok _ => none
  | .error e => some e

/-- Fail unless the parser refuses `src` with exactly `expected`. -/
def expectRefusal (src expected : String) : Elab.Command.CommandElabM Unit := do
  let got := parseError (← getEnv) src
  unless got == some expected do throwError "expected the refusal {expected}, got {got}"

/-! ### Vertical/slash sparse attention (mixed_sparse_attention)
`examples/minference/example_vertical_slash_sparse_attn.py:74-317`, the TileLang entry of that
file (its Triton kernels are out of scope here). The parser refuses, in order: the tuple binding of
two `tilelang.next_power_of_2` calls; the `kernel_func` factory nested in the outer one; the typed
`@T.macro` parameters; the `prefer_async` and `annotations` keywords of `T.Parallel`; and the
`&` and `>>` in the barrier parities. With those five constructs changed the text parses, and
admission refuses it. The admission cause is not isolated, so no admitted control is given. -/

def vsPinned : String := r#"tilelang {
  @tilelang.jit(out_idx=[3]) def _tl_vs_sparse_flashattn(batch, heads, seq_len, dim, vertical_size, slash_size): {
    block_M = 64;
    block_N = 64;
    num_stages = 2;
    threads = 128;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    seq_blocks = (seq_len + block_M - 1) // block_M;
    count_shape = [batch, heads, seq_blocks];
    offset_shape = count_shape + [slash_size];
    index_shape = count_shape + [vertical_size];
    vertical_size_round, slash_size_round = (tilelang.next_power_of_2(vertical_size), tilelang.next_power_of_2(slash_size));
    dtype = T.float16;
    accum_dtype = T.float32;
    int_dtype = T.int32;
    def kernel_func(block_M, block_N, num_stages, threads): {
      @T.macro def Prefetch(K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, column_index: T.SharedBuffer([vertical_size_round], int_dtype), column_count: T.int32, k: T.int32, bz: T.int32, by: T.int32): {
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          K_shared[stage, i, j] = T.if_then_else(k + i < column_count, K[bz, by, column_index[k + i], j], 0)
        };
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          V_shared[stage, i, j] = T.if_then_else(k + i < column_count, V[bz, by, column_index[k + i], j], 0)
        };
        T.ptx_commit_group()
      };
      @T.macro def Compute(acc_s: T.FragmentBuffer([block_M, block_N], accum_dtype), acc_s_cast: T.FragmentBuffer([block_M, block_N], dtype), acc_o: T.FragmentBuffer([block_M, dim], accum_dtype), scores_max: T.FragmentBuffer([block_M], accum_dtype), scores_max_prev: T.FragmentBuffer([block_M], accum_dtype), k: T.int32, column_count: T.int32, Q_shared: T.SharedBuffer([block_M, dim], dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, scores_scale: T.FragmentBuffer([block_M], accum_dtype), scores_sum: T.FragmentBuffer([block_M], accum_dtype), logsum: T.FragmentBuffer([block_M], accum_dtype), count: T.int32): {
        T.ptx_wait_group(count);
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.if_then_else(k + j < column_count, 0, -T.infinity(acc_s.dtype))
        };
        T.gemm(Q_shared, K_shared[stage, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
        T.copy(scores_max, scores_max_prev);
        T.reduce_max(acc_s, scores_max, dim=1, clear=False);
        for i in T.Parallel(block_M): {
          scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        };
        for i in T.Parallel(block_M): {
          scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] = acc_o[i, j] * scores_scale[i]
        };
        T.copy(acc_s, acc_s_cast);
        T.gemm(acc_s_cast, V_shared[stage, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
        T.reduce_sum(acc_s, scores_sum, dim=1);
        for i in T.Parallel(block_M): {
          logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        }
      };
      @T.prim_func def vs_sparse_flashattn_ws(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), Output: T.Tensor(shape, dtype), BlockCount: T.Tensor(count_shape, int_dtype), BlockOffset: T.Tensor(offset_shape, int_dtype), ColumnCount: T.Tensor(count_shape, int_dtype), ColumnIndex: T.Tensor(index_shape, int_dtype)): {
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=256) as (bc, by, bz): {
          bx = T.ceildiv(seq_len, block_M) - 1 - bc;
          Q_shared = T.alloc_shared([block_M, dim], dtype);
          K_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          V_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          O_shared = T.alloc_shared([block_M, dim], dtype);
          acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
          acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
          acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
          scores_max = T.alloc_fragment([block_M], accum_dtype);
          scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
          scores_scale = T.alloc_fragment([block_M], accum_dtype);
          scores_sum = T.alloc_fragment([block_M], accum_dtype);
          logsum = T.alloc_fragment([block_M], accum_dtype);
          block_count = T.alloc_var(dtype=int_dtype);
          block_offset = T.alloc_shared([slash_size_round], int_dtype, scope="shared");
          column_count = T.alloc_var(dtype=int_dtype);
          column_index = T.alloc_shared([vertical_size_round], int_dtype, scope="shared");
          mbars = T.alloc_barrier([128] * 9);
          block_count = BlockCount[bz, by, bx];
          column_count = ColumnCount[bz, by, bx];
          for vi in T.Parallel(slash_size_round): {
            if vi < slash_size: {
              block_offset[vi] = BlockOffset[bz, by, bx, vi]
            }
          };
          for vi in T.Parallel(vertical_size_round): {
            if vi < vertical_size: {
              column_index[vi] = ColumnIndex[bz, by, bx, vi]
            }
          };
          tid = T.get_thread_binding();
          if tid >= 128: {
            T.annotate_producer_reg_dealloc();
            T.tma_copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared, barrier=mbars[8]);
            T.mbarrier_arrive(mbarrier=mbars[8]);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 4], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(K[bz, by, k:k + block_N, :], K_shared[bi % 2, :, :], barrier=mbars[bi % 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2]);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 6], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(V[bz, by, k:k + block_N, :], V_shared[bi % 2, :, :], barrier=mbars[bi % 2 + 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 2])
            }
          } else: {
            T.annotate_consumer_reg_alloc();
            T.fill(acc_o, 0);
            T.fill(logsum, 0);
            T.fill(scores_max, -T.infinity(accum_dtype));
            T.mbarrier_wait_parity(mbarrier=mbars[8], parity=0);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.if_then_else(bx * block_M + i >= k + j, 0, -T.infinity(acc_s.dtype))
              };
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2], parity=(bi & 3) >> 1);
              T.gemm(Q_shared, K_shared[bi % 2, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 4]);
              T.copy(scores_max, scores_max_prev);
              T.reduce_max(acc_s, scores_max, dim=1, clear=False);
              for i in T.Parallel(block_M): {
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
              };
              for i in T.Parallel(block_M): {
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, dim): {
                acc_o[i, j] = acc_o[i, j] * scores_scale[i]
              };
              T.copy(acc_s, acc_s_cast);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 2], parity=(bi & 3) >> 1);
              T.gemm(acc_s_cast, V_shared[bi % 2, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 6]);
              T.reduce_sum(acc_s, scores_sum, dim=1);
              for i in T.Parallel(block_M): {
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
              }
            };
            if column_count != 0: {
              Prefetch(K, V, K_shared, V_shared, 0, column_index, column_count, 0, bz, by);
              for bi in T.serial(T.ceildiv(column_count, block_N) - 1): {
                k = bi * block_N;
                Prefetch(K, V, K_shared, V_shared, (bi + 1) % num_stages, column_index, column_count, k + block_N, bz, by);
                Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, bi % num_stages, scores_scale, scores_sum, logsum, 1)
              };
              last_stage = (T.ceildiv(column_count, block_N) - 1) % num_stages;
              Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, T.ceildiv(column_count, block_N) * block_N - block_N, column_count, Q_shared, K_shared, V_shared, last_stage, scores_scale, scores_sum, logsum, 0)
            };
            for i, j in T.Parallel(block_M, dim): {
              acc_o[i, j] /= logsum[i]
            };
            T.copy(acc_o, O_shared);
            T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
          }
        }
      };
      return vs_sparse_flashattn_ws
    };
    return kernel_func(block_M, block_N, num_stages, threads)
  }
}"#

run_cmd expectRefusal vsPinned "<input>:13:83: expected ','"

def vsConst : String := r#"tilelang {
  @tilelang.jit(out_idx=[3]) def _tl_vs_sparse_flashattn(batch, heads, seq_len, dim, vertical_size, slash_size): {
    block_M = 64;
    block_N = 64;
    num_stages = 2;
    threads = 128;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    seq_blocks = (seq_len + block_M - 1) // block_M;
    count_shape = [batch, heads, seq_blocks];
    offset_shape = count_shape + [slash_size];
    index_shape = count_shape + [vertical_size];
    vertical_size_round, slash_size_round = T.const("vertical_size_round, slash_size_round");
    dtype = T.float16;
    accum_dtype = T.float32;
    int_dtype = T.int32;
    def kernel_func(block_M, block_N, num_stages, threads): {
      @T.macro def Prefetch(K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, column_index: T.SharedBuffer([vertical_size_round], int_dtype), column_count: T.int32, k: T.int32, bz: T.int32, by: T.int32): {
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          K_shared[stage, i, j] = T.if_then_else(k + i < column_count, K[bz, by, column_index[k + i], j], 0)
        };
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          V_shared[stage, i, j] = T.if_then_else(k + i < column_count, V[bz, by, column_index[k + i], j], 0)
        };
        T.ptx_commit_group()
      };
      @T.macro def Compute(acc_s: T.FragmentBuffer([block_M, block_N], accum_dtype), acc_s_cast: T.FragmentBuffer([block_M, block_N], dtype), acc_o: T.FragmentBuffer([block_M, dim], accum_dtype), scores_max: T.FragmentBuffer([block_M], accum_dtype), scores_max_prev: T.FragmentBuffer([block_M], accum_dtype), k: T.int32, column_count: T.int32, Q_shared: T.SharedBuffer([block_M, dim], dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, scores_scale: T.FragmentBuffer([block_M], accum_dtype), scores_sum: T.FragmentBuffer([block_M], accum_dtype), logsum: T.FragmentBuffer([block_M], accum_dtype), count: T.int32): {
        T.ptx_wait_group(count);
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.if_then_else(k + j < column_count, 0, -T.infinity(acc_s.dtype))
        };
        T.gemm(Q_shared, K_shared[stage, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
        T.copy(scores_max, scores_max_prev);
        T.reduce_max(acc_s, scores_max, dim=1, clear=False);
        for i in T.Parallel(block_M): {
          scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        };
        for i in T.Parallel(block_M): {
          scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] = acc_o[i, j] * scores_scale[i]
        };
        T.copy(acc_s, acc_s_cast);
        T.gemm(acc_s_cast, V_shared[stage, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
        T.reduce_sum(acc_s, scores_sum, dim=1);
        for i in T.Parallel(block_M): {
          logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        }
      };
      @T.prim_func def vs_sparse_flashattn_ws(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), Output: T.Tensor(shape, dtype), BlockCount: T.Tensor(count_shape, int_dtype), BlockOffset: T.Tensor(offset_shape, int_dtype), ColumnCount: T.Tensor(count_shape, int_dtype), ColumnIndex: T.Tensor(index_shape, int_dtype)): {
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=256) as (bc, by, bz): {
          bx = T.ceildiv(seq_len, block_M) - 1 - bc;
          Q_shared = T.alloc_shared([block_M, dim], dtype);
          K_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          V_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          O_shared = T.alloc_shared([block_M, dim], dtype);
          acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
          acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
          acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
          scores_max = T.alloc_fragment([block_M], accum_dtype);
          scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
          scores_scale = T.alloc_fragment([block_M], accum_dtype);
          scores_sum = T.alloc_fragment([block_M], accum_dtype);
          logsum = T.alloc_fragment([block_M], accum_dtype);
          block_count = T.alloc_var(dtype=int_dtype);
          block_offset = T.alloc_shared([slash_size_round], int_dtype, scope="shared");
          column_count = T.alloc_var(dtype=int_dtype);
          column_index = T.alloc_shared([vertical_size_round], int_dtype, scope="shared");
          mbars = T.alloc_barrier([128] * 9);
          block_count = BlockCount[bz, by, bx];
          column_count = ColumnCount[bz, by, bx];
          for vi in T.Parallel(slash_size_round): {
            if vi < slash_size: {
              block_offset[vi] = BlockOffset[bz, by, bx, vi]
            }
          };
          for vi in T.Parallel(vertical_size_round): {
            if vi < vertical_size: {
              column_index[vi] = ColumnIndex[bz, by, bx, vi]
            }
          };
          tid = T.get_thread_binding();
          if tid >= 128: {
            T.annotate_producer_reg_dealloc();
            T.tma_copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared, barrier=mbars[8]);
            T.mbarrier_arrive(mbarrier=mbars[8]);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 4], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(K[bz, by, k:k + block_N, :], K_shared[bi % 2, :, :], barrier=mbars[bi % 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2]);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 6], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(V[bz, by, k:k + block_N, :], V_shared[bi % 2, :, :], barrier=mbars[bi % 2 + 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 2])
            }
          } else: {
            T.annotate_consumer_reg_alloc();
            T.fill(acc_o, 0);
            T.fill(logsum, 0);
            T.fill(scores_max, -T.infinity(accum_dtype));
            T.mbarrier_wait_parity(mbarrier=mbars[8], parity=0);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.if_then_else(bx * block_M + i >= k + j, 0, -T.infinity(acc_s.dtype))
              };
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2], parity=(bi & 3) >> 1);
              T.gemm(Q_shared, K_shared[bi % 2, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 4]);
              T.copy(scores_max, scores_max_prev);
              T.reduce_max(acc_s, scores_max, dim=1, clear=False);
              for i in T.Parallel(block_M): {
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
              };
              for i in T.Parallel(block_M): {
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, dim): {
                acc_o[i, j] = acc_o[i, j] * scores_scale[i]
              };
              T.copy(acc_s, acc_s_cast);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 2], parity=(bi & 3) >> 1);
              T.gemm(acc_s_cast, V_shared[bi % 2, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 6]);
              T.reduce_sum(acc_s, scores_sum, dim=1);
              for i in T.Parallel(block_M): {
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
              }
            };
            if column_count != 0: {
              Prefetch(K, V, K_shared, V_shared, 0, column_index, column_count, 0, bz, by);
              for bi in T.serial(T.ceildiv(column_count, block_N) - 1): {
                k = bi * block_N;
                Prefetch(K, V, K_shared, V_shared, (bi + 1) % num_stages, column_index, column_count, k + block_N, bz, by);
                Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, bi % num_stages, scores_scale, scores_sum, logsum, 1)
              };
              last_stage = (T.ceildiv(column_count, block_N) - 1) % num_stages;
              Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, T.ceildiv(column_count, block_N) * block_N - block_N, column_count, Q_shared, K_shared, V_shared, last_stage, scores_scale, scores_sum, logsum, 0)
            };
            for i, j in T.Parallel(block_M, dim): {
              acc_o[i, j] /= logsum[i]
            };
            T.copy(acc_o, O_shared);
            T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
          }
        }
      };
      return vs_sparse_flashattn_ws
    };
    return kernel_func(block_M, block_N, num_stages, threads)
  }
}"#

run_cmd expectRefusal vsConst "<input>:17:8: expected an unqualified TileLang source identifier; expected '('"

def vsFlat : String := r#"tilelang {
  @tilelang.jit(out_idx=[3]) def _tl_vs_sparse_flashattn(batch, heads, seq_len, dim, vertical_size, slash_size): {
    block_M = 64;
    block_N = 64;
    num_stages = 2;
    threads = 128;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    seq_blocks = (seq_len + block_M - 1) // block_M;
    count_shape = [batch, heads, seq_blocks];
    offset_shape = count_shape + [slash_size];
    index_shape = count_shape + [vertical_size];
    vertical_size_round, slash_size_round = T.const("vertical_size_round, slash_size_round");
    dtype = T.float16;
    accum_dtype = T.float32;
    int_dtype = T.int32;
      @T.macro def Prefetch(K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, column_index: T.SharedBuffer([vertical_size_round], int_dtype), column_count: T.int32, k: T.int32, bz: T.int32, by: T.int32): {
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          K_shared[stage, i, j] = T.if_then_else(k + i < column_count, K[bz, by, column_index[k + i], j], 0)
        };
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          V_shared[stage, i, j] = T.if_then_else(k + i < column_count, V[bz, by, column_index[k + i], j], 0)
        };
        T.ptx_commit_group()
      };
      @T.macro def Compute(acc_s: T.FragmentBuffer([block_M, block_N], accum_dtype), acc_s_cast: T.FragmentBuffer([block_M, block_N], dtype), acc_o: T.FragmentBuffer([block_M, dim], accum_dtype), scores_max: T.FragmentBuffer([block_M], accum_dtype), scores_max_prev: T.FragmentBuffer([block_M], accum_dtype), k: T.int32, column_count: T.int32, Q_shared: T.SharedBuffer([block_M, dim], dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, scores_scale: T.FragmentBuffer([block_M], accum_dtype), scores_sum: T.FragmentBuffer([block_M], accum_dtype), logsum: T.FragmentBuffer([block_M], accum_dtype), count: T.int32): {
        T.ptx_wait_group(count);
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.if_then_else(k + j < column_count, 0, -T.infinity(acc_s.dtype))
        };
        T.gemm(Q_shared, K_shared[stage, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
        T.copy(scores_max, scores_max_prev);
        T.reduce_max(acc_s, scores_max, dim=1, clear=False);
        for i in T.Parallel(block_M): {
          scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        };
        for i in T.Parallel(block_M): {
          scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] = acc_o[i, j] * scores_scale[i]
        };
        T.copy(acc_s, acc_s_cast);
        T.gemm(acc_s_cast, V_shared[stage, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
        T.reduce_sum(acc_s, scores_sum, dim=1);
        for i in T.Parallel(block_M): {
          logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        }
      };
      @T.prim_func def vs_sparse_flashattn_ws(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), Output: T.Tensor(shape, dtype), BlockCount: T.Tensor(count_shape, int_dtype), BlockOffset: T.Tensor(offset_shape, int_dtype), ColumnCount: T.Tensor(count_shape, int_dtype), ColumnIndex: T.Tensor(index_shape, int_dtype)): {
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=256) as (bc, by, bz): {
          bx = T.ceildiv(seq_len, block_M) - 1 - bc;
          Q_shared = T.alloc_shared([block_M, dim], dtype);
          K_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          V_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          O_shared = T.alloc_shared([block_M, dim], dtype);
          acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
          acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
          acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
          scores_max = T.alloc_fragment([block_M], accum_dtype);
          scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
          scores_scale = T.alloc_fragment([block_M], accum_dtype);
          scores_sum = T.alloc_fragment([block_M], accum_dtype);
          logsum = T.alloc_fragment([block_M], accum_dtype);
          block_count = T.alloc_var(dtype=int_dtype);
          block_offset = T.alloc_shared([slash_size_round], int_dtype, scope="shared");
          column_count = T.alloc_var(dtype=int_dtype);
          column_index = T.alloc_shared([vertical_size_round], int_dtype, scope="shared");
          mbars = T.alloc_barrier([128] * 9);
          block_count = BlockCount[bz, by, bx];
          column_count = ColumnCount[bz, by, bx];
          for vi in T.Parallel(slash_size_round): {
            if vi < slash_size: {
              block_offset[vi] = BlockOffset[bz, by, bx, vi]
            }
          };
          for vi in T.Parallel(vertical_size_round): {
            if vi < vertical_size: {
              column_index[vi] = ColumnIndex[bz, by, bx, vi]
            }
          };
          tid = T.get_thread_binding();
          if tid >= 128: {
            T.annotate_producer_reg_dealloc();
            T.tma_copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared, barrier=mbars[8]);
            T.mbarrier_arrive(mbarrier=mbars[8]);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 4], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(K[bz, by, k:k + block_N, :], K_shared[bi % 2, :, :], barrier=mbars[bi % 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2]);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 6], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(V[bz, by, k:k + block_N, :], V_shared[bi % 2, :, :], barrier=mbars[bi % 2 + 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 2])
            }
          } else: {
            T.annotate_consumer_reg_alloc();
            T.fill(acc_o, 0);
            T.fill(logsum, 0);
            T.fill(scores_max, -T.infinity(accum_dtype));
            T.mbarrier_wait_parity(mbarrier=mbars[8], parity=0);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.if_then_else(bx * block_M + i >= k + j, 0, -T.infinity(acc_s.dtype))
              };
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2], parity=(bi & 3) >> 1);
              T.gemm(Q_shared, K_shared[bi % 2, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 4]);
              T.copy(scores_max, scores_max_prev);
              T.reduce_max(acc_s, scores_max, dim=1, clear=False);
              for i in T.Parallel(block_M): {
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
              };
              for i in T.Parallel(block_M): {
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, dim): {
                acc_o[i, j] = acc_o[i, j] * scores_scale[i]
              };
              T.copy(acc_s, acc_s_cast);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 2], parity=(bi & 3) >> 1);
              T.gemm(acc_s_cast, V_shared[bi % 2, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 6]);
              T.reduce_sum(acc_s, scores_sum, dim=1);
              for i in T.Parallel(block_M): {
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
              }
            };
            if column_count != 0: {
              Prefetch(K, V, K_shared, V_shared, 0, column_index, column_count, 0, bz, by);
              for bi in T.serial(T.ceildiv(column_count, block_N) - 1): {
                k = bi * block_N;
                Prefetch(K, V, K_shared, V_shared, (bi + 1) % num_stages, column_index, column_count, k + block_N, bz, by);
                Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, bi % num_stages, scores_scale, scores_sum, logsum, 1)
              };
              last_stage = (T.ceildiv(column_count, block_N) - 1) % num_stages;
              Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, T.ceildiv(column_count, block_N) * block_N - block_N, column_count, Q_shared, K_shared, V_shared, last_stage, scores_scale, scores_sum, logsum, 0)
            };
            for i, j in T.Parallel(block_M, dim): {
              acc_o[i, j] /= logsum[i]
            };
            T.copy(acc_o, O_shared);
            T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
          }
        }
      };
    return vs_sparse_flashattn_ws
  }
}"#

run_cmd expectRefusal vsFlat "<input>:17:29: expected ')'"

def vsMacroNames : String := r#"tilelang {
  @tilelang.jit(out_idx=[3]) def _tl_vs_sparse_flashattn(batch, heads, seq_len, dim, vertical_size, slash_size): {
    block_M = 64;
    block_N = 64;
    num_stages = 2;
    threads = 128;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    seq_blocks = (seq_len + block_M - 1) // block_M;
    count_shape = [batch, heads, seq_blocks];
    offset_shape = count_shape + [slash_size];
    index_shape = count_shape + [vertical_size];
    vertical_size_round, slash_size_round = T.const("vertical_size_round, slash_size_round");
    dtype = T.float16;
    accum_dtype = T.float32;
    int_dtype = T.int32;
      @T.macro def Prefetch(K, V, K_shared, V_shared, stage, column_index, column_count, k, bz, by): {
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          K_shared[stage, i, j] = T.if_then_else(k + i < column_count, K[bz, by, column_index[k + i], j], 0)
        };
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          V_shared[stage, i, j] = T.if_then_else(k + i < column_count, V[bz, by, column_index[k + i], j], 0)
        };
        T.ptx_commit_group()
      };
      @T.macro def Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, stage, scores_scale, scores_sum, logsum, count): {
        T.ptx_wait_group(count);
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.if_then_else(k + j < column_count, 0, -T.infinity(acc_s.dtype))
        };
        T.gemm(Q_shared, K_shared[stage, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
        T.copy(scores_max, scores_max_prev);
        T.reduce_max(acc_s, scores_max, dim=1, clear=False);
        for i in T.Parallel(block_M): {
          scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        };
        for i in T.Parallel(block_M): {
          scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] = acc_o[i, j] * scores_scale[i]
        };
        T.copy(acc_s, acc_s_cast);
        T.gemm(acc_s_cast, V_shared[stage, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
        T.reduce_sum(acc_s, scores_sum, dim=1);
        for i in T.Parallel(block_M): {
          logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        }
      };
      @T.prim_func def vs_sparse_flashattn_ws(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), Output: T.Tensor(shape, dtype), BlockCount: T.Tensor(count_shape, int_dtype), BlockOffset: T.Tensor(offset_shape, int_dtype), ColumnCount: T.Tensor(count_shape, int_dtype), ColumnIndex: T.Tensor(index_shape, int_dtype)): {
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=256) as (bc, by, bz): {
          bx = T.ceildiv(seq_len, block_M) - 1 - bc;
          Q_shared = T.alloc_shared([block_M, dim], dtype);
          K_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          V_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          O_shared = T.alloc_shared([block_M, dim], dtype);
          acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
          acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
          acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
          scores_max = T.alloc_fragment([block_M], accum_dtype);
          scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
          scores_scale = T.alloc_fragment([block_M], accum_dtype);
          scores_sum = T.alloc_fragment([block_M], accum_dtype);
          logsum = T.alloc_fragment([block_M], accum_dtype);
          block_count = T.alloc_var(dtype=int_dtype);
          block_offset = T.alloc_shared([slash_size_round], int_dtype, scope="shared");
          column_count = T.alloc_var(dtype=int_dtype);
          column_index = T.alloc_shared([vertical_size_round], int_dtype, scope="shared");
          mbars = T.alloc_barrier([128] * 9);
          block_count = BlockCount[bz, by, bx];
          column_count = ColumnCount[bz, by, bx];
          for vi in T.Parallel(slash_size_round): {
            if vi < slash_size: {
              block_offset[vi] = BlockOffset[bz, by, bx, vi]
            }
          };
          for vi in T.Parallel(vertical_size_round): {
            if vi < vertical_size: {
              column_index[vi] = ColumnIndex[bz, by, bx, vi]
            }
          };
          tid = T.get_thread_binding();
          if tid >= 128: {
            T.annotate_producer_reg_dealloc();
            T.tma_copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared, barrier=mbars[8]);
            T.mbarrier_arrive(mbarrier=mbars[8]);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 4], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(K[bz, by, k:k + block_N, :], K_shared[bi % 2, :, :], barrier=mbars[bi % 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2]);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 6], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(V[bz, by, k:k + block_N, :], V_shared[bi % 2, :, :], barrier=mbars[bi % 2 + 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 2])
            }
          } else: {
            T.annotate_consumer_reg_alloc();
            T.fill(acc_o, 0);
            T.fill(logsum, 0);
            T.fill(scores_max, -T.infinity(accum_dtype));
            T.mbarrier_wait_parity(mbarrier=mbars[8], parity=0);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.if_then_else(bx * block_M + i >= k + j, 0, -T.infinity(acc_s.dtype))
              };
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2], parity=(bi & 3) >> 1);
              T.gemm(Q_shared, K_shared[bi % 2, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 4]);
              T.copy(scores_max, scores_max_prev);
              T.reduce_max(acc_s, scores_max, dim=1, clear=False);
              for i in T.Parallel(block_M): {
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
              };
              for i in T.Parallel(block_M): {
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, dim): {
                acc_o[i, j] = acc_o[i, j] * scores_scale[i]
              };
              T.copy(acc_s, acc_s_cast);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 2], parity=(bi & 3) >> 1);
              T.gemm(acc_s_cast, V_shared[bi % 2, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 6]);
              T.reduce_sum(acc_s, scores_sum, dim=1);
              for i in T.Parallel(block_M): {
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
              }
            };
            if column_count != 0: {
              Prefetch(K, V, K_shared, V_shared, 0, column_index, column_count, 0, bz, by);
              for bi in T.serial(T.ceildiv(column_count, block_N) - 1): {
                k = bi * block_N;
                Prefetch(K, V, K_shared, V_shared, (bi + 1) % num_stages, column_index, column_count, k + block_N, bz, by);
                Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, bi % num_stages, scores_scale, scores_sum, logsum, 1)
              };
              last_stage = (T.ceildiv(column_count, block_N) - 1) % num_stages;
              Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, T.ceildiv(column_count, block_N) * block_N - block_N, column_count, Q_shared, K_shared, V_shared, last_stage, scores_scale, scores_sum, logsum, 0)
            };
            for i, j in T.Parallel(block_M, dim): {
              acc_o[i, j] /= logsum[i]
            };
            T.copy(acc_o, O_shared);
            T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
          }
        }
      };
    return vs_sparse_flashattn_ws
  }
}"#

run_cmd expectRefusal vsMacroNames "<input>:18:77: expected token"

def vsNoAsync : String := r#"tilelang {
  @tilelang.jit(out_idx=[3]) def _tl_vs_sparse_flashattn(batch, heads, seq_len, dim, vertical_size, slash_size): {
    block_M = 64;
    block_N = 64;
    num_stages = 2;
    threads = 128;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    seq_blocks = (seq_len + block_M - 1) // block_M;
    count_shape = [batch, heads, seq_blocks];
    offset_shape = count_shape + [slash_size];
    index_shape = count_shape + [vertical_size];
    vertical_size_round, slash_size_round = T.const("vertical_size_round, slash_size_round");
    dtype = T.float16;
    accum_dtype = T.float32;
    int_dtype = T.int32;
      @T.macro def Prefetch(K, V, K_shared, V_shared, stage, column_index, column_count, k, bz, by): {
        for i, j in T.Parallel(block_N, dim): {
          K_shared[stage, i, j] = T.if_then_else(k + i < column_count, K[bz, by, column_index[k + i], j], 0)
        };
        for i, j in T.Parallel(block_N, dim): {
          V_shared[stage, i, j] = T.if_then_else(k + i < column_count, V[bz, by, column_index[k + i], j], 0)
        };
        T.ptx_commit_group()
      };
      @T.macro def Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, stage, scores_scale, scores_sum, logsum, count): {
        T.ptx_wait_group(count);
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.if_then_else(k + j < column_count, 0, -T.infinity(acc_s.dtype))
        };
        T.gemm(Q_shared, K_shared[stage, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
        T.copy(scores_max, scores_max_prev);
        T.reduce_max(acc_s, scores_max, dim=1, clear=False);
        for i in T.Parallel(block_M): {
          scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        };
        for i in T.Parallel(block_M): {
          scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] = acc_o[i, j] * scores_scale[i]
        };
        T.copy(acc_s, acc_s_cast);
        T.gemm(acc_s_cast, V_shared[stage, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
        T.reduce_sum(acc_s, scores_sum, dim=1);
        for i in T.Parallel(block_M): {
          logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        }
      };
      @T.prim_func def vs_sparse_flashattn_ws(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), Output: T.Tensor(shape, dtype), BlockCount: T.Tensor(count_shape, int_dtype), BlockOffset: T.Tensor(offset_shape, int_dtype), ColumnCount: T.Tensor(count_shape, int_dtype), ColumnIndex: T.Tensor(index_shape, int_dtype)): {
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=256) as (bc, by, bz): {
          bx = T.ceildiv(seq_len, block_M) - 1 - bc;
          Q_shared = T.alloc_shared([block_M, dim], dtype);
          K_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          V_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          O_shared = T.alloc_shared([block_M, dim], dtype);
          acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
          acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
          acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
          scores_max = T.alloc_fragment([block_M], accum_dtype);
          scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
          scores_scale = T.alloc_fragment([block_M], accum_dtype);
          scores_sum = T.alloc_fragment([block_M], accum_dtype);
          logsum = T.alloc_fragment([block_M], accum_dtype);
          block_count = T.alloc_var(dtype=int_dtype);
          block_offset = T.alloc_shared([slash_size_round], int_dtype, scope="shared");
          column_count = T.alloc_var(dtype=int_dtype);
          column_index = T.alloc_shared([vertical_size_round], int_dtype, scope="shared");
          mbars = T.alloc_barrier([128] * 9);
          block_count = BlockCount[bz, by, bx];
          column_count = ColumnCount[bz, by, bx];
          for vi in T.Parallel(slash_size_round): {
            if vi < slash_size: {
              block_offset[vi] = BlockOffset[bz, by, bx, vi]
            }
          };
          for vi in T.Parallel(vertical_size_round): {
            if vi < vertical_size: {
              column_index[vi] = ColumnIndex[bz, by, bx, vi]
            }
          };
          tid = T.get_thread_binding();
          if tid >= 128: {
            T.annotate_producer_reg_dealloc();
            T.tma_copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared, barrier=mbars[8]);
            T.mbarrier_arrive(mbarrier=mbars[8]);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 4], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(K[bz, by, k:k + block_N, :], K_shared[bi % 2, :, :], barrier=mbars[bi % 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2]);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 6], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(V[bz, by, k:k + block_N, :], V_shared[bi % 2, :, :], barrier=mbars[bi % 2 + 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 2])
            }
          } else: {
            T.annotate_consumer_reg_alloc();
            T.fill(acc_o, 0);
            T.fill(logsum, 0);
            T.fill(scores_max, -T.infinity(accum_dtype));
            T.mbarrier_wait_parity(mbarrier=mbars[8], parity=0);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.if_then_else(bx * block_M + i >= k + j, 0, -T.infinity(acc_s.dtype))
              };
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2], parity=(bi & 3) >> 1);
              T.gemm(Q_shared, K_shared[bi % 2, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 4]);
              T.copy(scores_max, scores_max_prev);
              T.reduce_max(acc_s, scores_max, dim=1, clear=False);
              for i in T.Parallel(block_M): {
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
              };
              for i in T.Parallel(block_M): {
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, dim): {
                acc_o[i, j] = acc_o[i, j] * scores_scale[i]
              };
              T.copy(acc_s, acc_s_cast);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 2], parity=(bi & 3) >> 1);
              T.gemm(acc_s_cast, V_shared[bi % 2, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 6]);
              T.reduce_sum(acc_s, scores_sum, dim=1);
              for i in T.Parallel(block_M): {
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
              }
            };
            if column_count != 0: {
              Prefetch(K, V, K_shared, V_shared, 0, column_index, column_count, 0, bz, by);
              for bi in T.serial(T.ceildiv(column_count, block_N) - 1): {
                k = bi * block_N;
                Prefetch(K, V, K_shared, V_shared, (bi + 1) % num_stages, column_index, column_count, k + block_N, bz, by);
                Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, bi % num_stages, scores_scale, scores_sum, logsum, 1)
              };
              last_stage = (T.ceildiv(column_count, block_N) - 1) % num_stages;
              Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, T.ceildiv(column_count, block_N) * block_N - block_N, column_count, Q_shared, K_shared, V_shared, last_stage, scores_scale, scores_sum, logsum, 0)
            };
            for i, j in T.Parallel(block_M, dim): {
              acc_o[i, j] /= logsum[i]
            };
            T.copy(acc_o, O_shared);
            T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
          }
        }
      };
    return vs_sparse_flashattn_ws
  }
}"#

run_cmd expectRefusal vsNoAsync "<input>:92:76: expected ')' or ','"

def vsParsed : Program := tilelang {
  @tilelang.jit(out_idx=[3]) def _tl_vs_sparse_flashattn(batch, heads, seq_len, dim, vertical_size, slash_size): {
    block_M = 64;
    block_N = 64;
    num_stages = 2;
    threads = 128;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    seq_blocks = (seq_len + block_M - 1) // block_M;
    count_shape = [batch, heads, seq_blocks];
    offset_shape = count_shape + [slash_size];
    index_shape = count_shape + [vertical_size];
    vertical_size_round, slash_size_round = T.const("vertical_size_round, slash_size_round");
    dtype = T.float16;
    accum_dtype = T.float32;
    int_dtype = T.int32;
      @T.macro def Prefetch(K, V, K_shared, V_shared, stage, column_index, column_count, k, bz, by): {
        for i, j in T.Parallel(block_N, dim): {
          K_shared[stage, i, j] = T.if_then_else(k + i < column_count, K[bz, by, column_index[k + i], j], 0)
        };
        for i, j in T.Parallel(block_N, dim): {
          V_shared[stage, i, j] = T.if_then_else(k + i < column_count, V[bz, by, column_index[k + i], j], 0)
        };
        T.ptx_commit_group()
      };
      @T.macro def Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, stage, scores_scale, scores_sum, logsum, count): {
        T.ptx_wait_group(count);
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.if_then_else(k + j < column_count, 0, -T.infinity(acc_s.dtype))
        };
        T.gemm(Q_shared, K_shared[stage, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
        T.copy(scores_max, scores_max_prev);
        T.reduce_max(acc_s, scores_max, dim=1, clear=False);
        for i in T.Parallel(block_M): {
          scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        };
        for i in T.Parallel(block_M): {
          scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] = acc_o[i, j] * scores_scale[i]
        };
        T.copy(acc_s, acc_s_cast);
        T.gemm(acc_s_cast, V_shared[stage, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
        T.reduce_sum(acc_s, scores_sum, dim=1);
        for i in T.Parallel(block_M): {
          logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        }
      };
      @T.prim_func def vs_sparse_flashattn_ws(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), Output: T.Tensor(shape, dtype), BlockCount: T.Tensor(count_shape, int_dtype), BlockOffset: T.Tensor(offset_shape, int_dtype), ColumnCount: T.Tensor(count_shape, int_dtype), ColumnIndex: T.Tensor(index_shape, int_dtype)): {
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=256) as (bc, by, bz): {
          bx = T.ceildiv(seq_len, block_M) - 1 - bc;
          Q_shared = T.alloc_shared([block_M, dim], dtype);
          K_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          V_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          O_shared = T.alloc_shared([block_M, dim], dtype);
          acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
          acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
          acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
          scores_max = T.alloc_fragment([block_M], accum_dtype);
          scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
          scores_scale = T.alloc_fragment([block_M], accum_dtype);
          scores_sum = T.alloc_fragment([block_M], accum_dtype);
          logsum = T.alloc_fragment([block_M], accum_dtype);
          block_count = T.alloc_var(dtype=int_dtype);
          block_offset = T.alloc_shared([slash_size_round], int_dtype, scope="shared");
          column_count = T.alloc_var(dtype=int_dtype);
          column_index = T.alloc_shared([vertical_size_round], int_dtype, scope="shared");
          mbars = T.alloc_barrier([128] * 9);
          block_count = BlockCount[bz, by, bx];
          column_count = ColumnCount[bz, by, bx];
          for vi in T.Parallel(slash_size_round): {
            if vi < slash_size: {
              block_offset[vi] = BlockOffset[bz, by, bx, vi]
            }
          };
          for vi in T.Parallel(vertical_size_round): {
            if vi < vertical_size: {
              column_index[vi] = ColumnIndex[bz, by, bx, vi]
            }
          };
          tid = T.get_thread_binding();
          if tid >= 128: {
            T.annotate_producer_reg_dealloc();
            T.tma_copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared, barrier=mbars[8]);
            T.mbarrier_arrive(mbarrier=mbars[8]);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 4], parity=(bi % 4) // 2 ^ 1);
              T.tma_copy(K[bz, by, k:k + block_N, :], K_shared[bi % 2, :, :], barrier=mbars[bi % 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2]);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 6], parity=(bi % 4) // 2 ^ 1);
              T.tma_copy(V[bz, by, k:k + block_N, :], V_shared[bi % 2, :, :], barrier=mbars[bi % 2 + 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 2])
            }
          } else: {
            T.annotate_consumer_reg_alloc();
            T.fill(acc_o, 0);
            T.fill(logsum, 0);
            T.fill(scores_max, -T.infinity(accum_dtype));
            T.mbarrier_wait_parity(mbarrier=mbars[8], parity=0);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.if_then_else(bx * block_M + i >= k + j, 0, -T.infinity(acc_s.dtype))
              };
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2], parity=(bi % 4) // 2);
              T.gemm(Q_shared, K_shared[bi % 2, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 4]);
              T.copy(scores_max, scores_max_prev);
              T.reduce_max(acc_s, scores_max, dim=1, clear=False);
              for i in T.Parallel(block_M): {
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
              };
              for i in T.Parallel(block_M): {
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, dim): {
                acc_o[i, j] = acc_o[i, j] * scores_scale[i]
              };
              T.copy(acc_s, acc_s_cast);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 2], parity=(bi % 4) // 2);
              T.gemm(acc_s_cast, V_shared[bi % 2, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 6]);
              T.reduce_sum(acc_s, scores_sum, dim=1);
              for i in T.Parallel(block_M): {
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
              }
            };
            if column_count != 0: {
              Prefetch(K, V, K_shared, V_shared, 0, column_index, column_count, 0, bz, by);
              for bi in T.serial(T.ceildiv(column_count, block_N) - 1): {
                k = bi * block_N;
                Prefetch(K, V, K_shared, V_shared, (bi + 1) % num_stages, column_index, column_count, k + block_N, bz, by);
                Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, bi % num_stages, scores_scale, scores_sum, logsum, 1)
              };
              last_stage = (T.ceildiv(column_count, block_N) - 1) % num_stages;
              Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, T.ceildiv(column_count, block_N) * block_N - block_N, column_count, Q_shared, K_shared, V_shared, last_stage, scores_scale, scores_sum, logsum, 0)
            };
            for i, j in T.Parallel(block_M, dim): {
              acc_o[i, j] /= logsum[i]
            };
            T.copy(acc_o, O_shared);
            T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
          }
        }
      };
    return vs_sparse_flashattn_ws
  }
}

theorem vsParsed_refused : vsParsed.accepted = false := by decide +kernel
#axiomsClean vsParsed_refused

/-! ### Chunked linear attention, forward (chunk_linear_attn)
`examples/linear_attention/example_linear_attn_fwd.py:12-82`. The parser refuses, in order: the `T.dtype` and `float`
parameter annotations; the `None` default (and its `is None` test); the `-> torch.Tensor` return
annotation; the chained assignment `BK = BV = 64`; the `tilelang.cdiv` calls; and the `and` of the
static assert, which is TileScale-only. The control changes only these six constructs and is
admitted. -/

def linFwdPinned : String := r#"tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype: T.dtype=T.float16, scale: float=None) -> torch.Tensor: {
    if scale is None: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}"#

run_cmd expectRefusal linFwdPinned "<input>:2:156: expected 'T.Tensor'"

def linFwdNoAnnot : String := r#"tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=None) -> torch.Tensor: {
    if scale is None: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}"#

run_cmd expectRefusal linFwdNoAnnot "<input>:2:176: unsupported TileLang value or attribute; expected '('"

def linFwdNoNone : String := r#"tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0) -> torch.Tensor: {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}"#

run_cmd expectRefusal linFwdNoNone "<input>:2:175: expected ':'"

def linFwdNoReturn : String := r#"tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}"#

run_cmd expectRefusal linFwdNoReturn "<input>:8:12: expected ';' or '}'"

def linFwdSplit : String := r#"tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = 64;
    BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}"#

run_cmd expectRefusal linFwdSplit "<input>:11:27: expected 'lambda'"

def linFwdCeildiv : String := r#"tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = 64;
    BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = T.ceildiv(DK, BK);
    NV = T.ceildiv(DV, BV);
    NT = T.ceildiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}"#

run_cmd expectRefusal linFwdCeildiv "<input>:51:0: TileScale control operators require tilescale mode"

def linFwdControl : Program := tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = 64;
    BV = 64;
    assert S % chunk_size == 0;
    assert DK % BK == 0;
    assert DV % BV == 0;
    NK = T.ceildiv(DK, BK);
    NV = T.ceildiv(DV, BV);
    NT = T.ceildiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}

theorem linFwdControl_accepted : linFwdControl.accepted = true := by decide +kernel
#axiomsClean linFwdControl_accepted

/-! ### Chunked linear attention, backward (chunk_linear_attn)
`examples/linear_attention/example_linear_attn_bwd.py:12-120`. The parser refuses, in order: the `T.dtype` and `float`
parameter annotations; the `None` default (and its `is None` test); the `-> torch.Tensor` return
annotation; the chained assignment `BK = BV = 64`; the `tilelang.cdiv` calls; and the `and` of the
static assert, which is TileScale-only. The control changes only these six constructs and is
admitted. -/

def linBwdPinned : String := r#"tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype: T.dtype=T.float16, scale: float=None) -> torch.Tensor: {
    if scale is None: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}"#

run_cmd expectRefusal linBwdPinned "<input>:2:143: expected 'T.Tensor'"

def linBwdNoAnnot : String := r#"tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=None) -> torch.Tensor: {
    if scale is None: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}"#

run_cmd expectRefusal linBwdNoAnnot "<input>:2:163: unsupported TileLang value or attribute; expected '('"

def linBwdNoNone : String := r#"tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0) -> torch.Tensor: {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}"#

run_cmd expectRefusal linBwdNoNone "<input>:2:162: expected ':'"

def linBwdNoReturn : String := r#"tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}"#

run_cmd expectRefusal linBwdNoReturn "<input>:8:12: expected ';' or '}'"

def linBwdSplit : String := r#"tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = 64;
    BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}"#

run_cmd expectRefusal linBwdSplit "<input>:11:27: expected 'lambda'"

def linBwdCeildiv : String := r#"tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = 64;
    BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = T.ceildiv(DK, BK);
    NV = T.ceildiv(DV, BV);
    NT = T.ceildiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}"#

run_cmd expectRefusal linBwdCeildiv "<input>:86:0: TileScale control operators require tilescale mode"

def linBwdControl : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype=T.float16, scale=0): {
    if scale == 0: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = 64;
    BV = 64;
    assert S % chunk_size == 0;
    assert DK % BK == 0;
    assert DV % BV == 0;
    NK = T.ceildiv(DK, BK);
    NV = T.ceildiv(DV, BV);
    NT = T.ceildiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}

theorem linBwdControl_accepted : linBwdControl.accepted = true := by decide +kernel
#axiomsClean linBwdControl_accepted

/-! ### Fused SwiGLU forward (swiglu_fwd, swiglu_triton)
`benchmark/compile_speed/kernel_zoo.py:134-153` (`silu_gate`). The parser refuses the docstring,
then the two `.astype` method calls. The front end's own `T.cast` spelling of the same two
conversions parses, and admission refuses it. Without the two conversions the body is admitted. -/

def siluPinned : String := r#"tilelang {
  def silu_gate(M, N, block_M, block_N, dtype="float16"): {
    """Fused SwiGLU activation: out = silu(gate) * up. FFN elementwise epilogue.""";
    @T.prim_func def main(Gate: T.Tensor((M, N), dtype), Up: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        g = T.alloc_fragment((block_M, block_N), dtype);
        u = T.alloc_fragment((block_M, block_N), dtype);
        T.copy(Gate[by * block_M, bx * block_N], g);
        T.copy(Up[by * block_M, bx * block_N], u);
        for i, j in T.Parallel(block_M, block_N): {
          x = g[i, j].astype("float32");
          g[i, j] = (x * (1.0 / (1.0 + T.exp2(-x * 1.44269504)))).astype(dtype) * u[i, j]
        };
        T.copy(g, Out[by * block_M, bx * block_N])
      }
    };
    return main
  }
}"#

run_cmd expectRefusal siluPinned "<input>:3:4: expected '@T.prim_func'"

def siluNoDoc : String := r#"tilelang {
  def silu_gate(M, N, block_M, block_N, dtype="float16"): {
    @T.prim_func def main(Gate: T.Tensor((M, N), dtype), Up: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        g = T.alloc_fragment((block_M, block_N), dtype);
        u = T.alloc_fragment((block_M, block_N), dtype);
        T.copy(Gate[by * block_M, bx * block_N], g);
        T.copy(Up[by * block_M, bx * block_N], u);
        for i, j in T.Parallel(block_M, block_N): {
          x = g[i, j].astype("float32");
          g[i, j] = (x * (1.0 / (1.0 + T.exp2(-x * 1.44269504)))).astype(dtype) * u[i, j]
        };
        T.copy(g, Out[by * block_M, bx * block_N])
      }
    };
    return main
  }
}"#

run_cmd expectRefusal siluNoDoc "<input>:10:21: expected '}'"

def siluCast : Program := tilelang {
  def silu_gate(M, N, block_M, block_N, dtype="float16"): {
    @T.prim_func def main(Gate: T.Tensor((M, N), dtype), Up: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        g = T.alloc_fragment((block_M, block_N), dtype);
        u = T.alloc_fragment((block_M, block_N), dtype);
        T.copy(Gate[by * block_M, bx * block_N], g);
        T.copy(Up[by * block_M, bx * block_N], u);
        for i, j in T.Parallel(block_M, block_N): {
          x = T.cast(g[i, j], "float32");
          g[i, j] = T.cast(x * (1.0 / (1.0 + T.exp2(-x * 1.44269504))), dtype) * u[i, j]
        };
        T.copy(g, Out[by * block_M, bx * block_N])
      }
    };
    return main
  }
}

theorem siluCast_refused : siluCast.accepted = false := by decide +kernel
#axiomsClean siluCast_refused

def siluControl : Program := tilelang {
  def silu_gate(M, N, block_M, block_N, dtype="float16"): {
    @T.prim_func def main(Gate: T.Tensor((M, N), dtype), Up: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        g = T.alloc_fragment((block_M, block_N), dtype);
        u = T.alloc_fragment((block_M, block_N), dtype);
        T.copy(Gate[by * block_M, bx * block_N], g);
        T.copy(Up[by * block_M, bx * block_N], u);
        for i, j in T.Parallel(block_M, block_N): {
          x = g[i, j];
          g[i, j] = (x * (1.0 / (1.0 + T.exp2(-x * 1.44269504)))) * u[i, j]
        };
        T.copy(g, Out[by * block_M, bx * block_N])
      }
    };
    return main
  }
}

theorem siluControl_accepted : siluControl.accepted = true := by decide +kernel
#axiomsClean siluControl_accepted

end VeriTile.Bench.TileLangCounterparts.Batch4
