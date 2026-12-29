import bench.tilelang.deepep_v1.GeneratedK23Sim

/-! # #2597 K23 round 92E: `hb74` on the committed run, the DL-158 premise, and the `DD:91` values

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new, and every name
starts with `k23S2`, `K23S2` or `genK23S2`.

**§1. `genK23I2_hb74` on the committed run.** `genK23S2_first74` finds, from a patched `74` return
of thread `tx`, the first patched `74` arrival of a thread `s < N` (no earlier arrival on
`c114 r 0`) and an earlier occurrence of that thread (its patched `73` load), as the proof of
`genK23I2_fold74` does. On round 91E's `N = 2` run (`genK23Sm_run74`) this gives every premise of
`genK23I2_hb74` together at `r = 0`, `t = 1`, `tx = 2` (`genK23S2_hb74_sat`), and the edge fires
(`genK23S2_hb74_fires`). `_hb87` and `_hb107` are not shown here: they need a run in which every
CTA 0 thread of rank 0 makes its `DD:87` arrival, and the threads `tx < 2` then run their
`DD:73`–`DD:86` segment on the column values.

**§2. The DL-158 value equation (`K23S2Shfl`)**, the named premise the coordinator's tier-A decision
gives `hch`, with its limits-row draft. `hch` itself is not proved here (see the hand-back).

**§3–§5. Steps (a) and (b) of `hout`.**
- (a) `k23S2_seg91_val`: the values the `DD:91`–`DD:97` segment leaves (the copy share and the four
  clear shares, everything else unchanged).
- (b), segment part: `genK23S2_seg75E` is `genK23_seg75_val` with exact cells (the truncation-only
  `Inv73` is not enough for the post), and `genK23S2_seg75_diag` puts the exact sums
  `∑ s' ≤ j, n s' d` in the diagonal column under `K23SmCountRange`.
- (b), run part 1: `genK23S2_diag_pre`: from thread `(d, 0, d)`'s `DD:70` return to its rewrite, the
  diagonal column holds the int32 cells of the counts.
Not done: the run invariant that the diagonal column keeps the exact sums from the rewrite to the
copy (no later `DD:66` store fires, no other segment writes it), steps (c)–(e), and the twin of
`k23Wrap_implementsAll_mapped`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The premises of `genK23I2_hb74` from a patched `74` return -/

/-- CANDIDATE. **The first patched `74` arrival of a thread `s < N`.** In every run from the int32
range, given `K23LinkB`, if thread `tx` of CTA 0 of rank `r` has a patched `74` return at `jr`, then
thread `s < N` of that CTA has an arrival at a position `ia` with no earlier arrival on `c114 r 0`,
and an occurrence `i < ia` (its patched `73` load). These are the premises `hia`, `hk`, `hi` and
`hii` of `genK23I2_hb74`. As in the proof of `genK23I2_fold74`. -/
theorem genK23S2_first74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r s tx : Nat} (hr : r < N) (hs : s < N) (h128 : N ≤ 128) {jr : Nat}
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)) :
    ∃ ia i, (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∧
      Trace.arrivals (k23I2T f.history ia) (genAgent r 0 s) (c114 r 0) = 0 ∧
      (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 s) ∧ i < ia := by
  have hs128 : s < 128 := by omega
  have hown := genK23I2_phase0 plan env σ₀ hN hS hP hNE hR run hlink r
  have hlinkRS := genK23_cta0_link5 plan env σ₀ hS hP hr hs128 hNE
    (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r s hr hs128) run
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [show SyncCut.half ⟨r, [0]⟩ 128 1 = SyncCut.half ⟨r, [0]⟩ 128 (2 * 0 + 1) from rfl,
      k23I2_halfOdd] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23I2_order0 plan env σ₀ hN hS hP hNE hro hR run hlink hr (k := 0) trB s hs128
  have hex : ∃ a : Nat, (f.history[a]? >>= Occurrence.event?) =
      some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) := by
    obtain ⟨y, hy, hyc⟩ := List.countP_pos_iff.1 (show 0 < _ from ord)
    simp only [decide_eq_true_eq] at hyc
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hyc.2
    obtain ⟨t', -, rfl⟩ := hown y (k23I2T_sub _ _ y hy) b hb hbc
    obtain ⟨-, -, rfl⟩ := genAgent_inj hyc.1
    obtain ⟨a, -, ha⟩ := k23I2_pos_of_mem hy
    exact ⟨a, ha⟩
  obtain ⟨m, hm, hmin⟩ : ∃ m : Nat, (f.history[m]? >>= Occurrence.event?) =
      some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∧ ∀ n < m,
        (f.history[n]? >>= Occurrence.event?) ≠ some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) :=
    ⟨Nat.find hex, Nat.find_spec hex, fun n hn => Nat.find_min hex hn⟩
  have hnot : (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∉ k23I2T f.history m := fun h => by
    obtain ⟨a, ha, he⟩ := k23I2_pos_of_mem h; exact hmin a ha he
  have hk0 : Trace.arrivals (k23I2T f.history m) (genAgent r 0 s) (c114 r 0) = 0 := by
    unfold Trace.arrivals
    rw [List.countP_eq_zero]
    intro y hy hyc
    simp only [decide_eq_true_eq] at hyc
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hyc.2
    obtain ⟨t', -, rfl⟩ := hown y (k23I2T_sub _ _ y hy) b hb hbc
    obtain ⟨-, -, rfl⟩ := genAgent_inj hyc.1
    exact hnot hy
  have hsplit := k23I2_own5_split74 (E := E) (r := r) hs
  have hA : k23Own N r s (k23Mid N E r s) ++ [(genAgent r 0 s, ld72Ev r s)] <+:
      ownOf (genAgent r 0 s) (k23I2T f.history m) := by
    have hl : ownOf (genAgent r 0 s) (k23I2T f.history (m + 1)) <+: k23Own5 N E r s :=
      ((k23I2T_full _ _).filter _).trans hlinkRS
    rw [hsplit] at hl
    have hxA : (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∉
        k23Own N r s (k23Mid N E r s) ++ [(genAgent r 0 s, ld72Ev r s)] := by
      simp [k23Own, k23Mid, hs, st68Tr, SyncCut.half, BlocksCut.half, BlocksCut.wordRelease, ld72Ev,
        BlocksCut.counter, SyncCut.phaseObject, BlocksCut.arrivalMode]
    have h1 := k23I_prefix_ge hl (by rw [k23I2_own_snoc hm]; simp) hxA
    rw [k23I2_own_snoc hm, List.prefix_concat_iff] at h1
    rcases h1 with h1 | h1
    · exact absurd (h1 ▸ List.mem_concat_self ..) hxA
    · exact h1
  have hld : (genAgent r 0 s, ld72Ev r s) ∈ k23I2T f.history m :=
    (List.mem_filter.1 (hA.subset (by simp))).1
  obtain ⟨j', hj'm, hj'⟩ := k23I2_pos_of_mem hld
  obtain ⟨o, ho, -, hp⟩ := genK23_prog_of_event plan env σ₀ run (by intro t' e; cases e) hj'
  exact ⟨m, j', hm, hk0, by rw [ho]; exact hp, hj'm⟩

/-- CANDIDATE. **`genK23I2_hb74` is not vacuous.** For every base environment whose regions are all
symmetric, there is a run of the `N = 2` launch on `k23Mem2`, from `sigNat (itrBool oneMem)`, that
satisfies together every premise of `genK23I2_hb74` at rank `r = 0`, thread `t = 1` (the arriving
thread) and thread `tx = 2` (the returning thread): `K23LinkB` of its trace, the first patched `74`
arrival of thread `(0, 0, 1)` at `ia` (no earlier arrival), an occurrence `i < ia` of it, the
patched `74` return of thread `(0, 0, 2)` at `jr`, and an occurrence `j > jr` of it. -/
theorem genK23S2_hb74_sat (e : Dist.Launch Unit) (hsym : K23Symm e) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f ∧
      K23LinkB 2 f.trace ∧
      ∃ ia jr i j : Nat,
        (f.history[ia]? >>= Occurrence.event?) = some (genAgent 0 0 1, SyncCut.half ⟨0, [0]⟩ 128 0) ∧
        Trace.arrivals (k23I2T f.history ia) (genAgent 0 0 1) (c114 0 0) = 0 ∧
        (f.history[jr]? >>= Occurrence.event?) = some (genAgent 0 0 2, SyncCut.half ⟨0, [0]⟩ 128 1) ∧
        (f.history[i]? >>= Occurrence.program?) = some (genAgent 0 0 1) ∧ i < ia ∧
        (f.history[j]? >>= Occurrence.program?) = some (genAgent 0 0 2) ∧ jr < j := by
  obtain ⟨sched, f, run, hC0, -, jr, j, hjj, hjr, hj⟩ := genK23Sm_run74 e hsym
  have hl := k23Sm_linkB hC0 2
  obtain ⟨ia, i, hia, hk, hi, hii⟩ := genK23S2_first74 k23N2Plan (k23N2Env e) k23Mem2 k23N2_hN k23N2_sizes
    (k23Plan_sat 2 1 1) (le_refl 2) (k23N2_roster_sat e k23Mem2) k23N2_sigOneRange run hl
    (r := 0) (s := 1) (tx := 2) (by norm_num) (by norm_num) (by norm_num) hjr
  exact ⟨sched, f, run, hl, ia, jr, i, j, hia, hk, hjr, hi, hii, hj, hjj⟩

/-- CANDIDATE. **`genK23I2_hb74` applied on that run**: the occurrence `i` of thread `(0, 0, 1)` before
its patched `74` arrival happens before (`HB`, at every cell) the occurrence `j` of thread
`(0, 0, 2)` after its patched `74` return. -/
theorem genK23S2_hb74_fires (e : Dist.Launch Unit) (hsym : K23Symm e) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f ∧
      ∃ i j : Nat, (f.history[i]? >>= Occurrence.program?) = some (genAgent 0 0 1) ∧
        (f.history[j]? >>= Occurrence.program?) = some (genAgent 0 0 2) ∧
        ∀ p, HB (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1) f.history p i j := by
  obtain ⟨sched, f, run, hl, ia, jr, i, j, hia, hk, hjr, hi, hii, hj, hjj⟩ := genK23S2_hb74_sat e hsym
  exact ⟨sched, f, run, i, j, hi, hj, fun p => genK23I2_hb74 k23N2Plan (k23N2Env e) k23Mem2 k23N2_hN
    k23N2_sizes (k23Plan_sat 2 1 1) (le_refl 2) (k23N2_roster_sat e k23Mem2) k23N2_sigOneRange run hl
    (r := 0) (t := 1) (tx := 2) (by norm_num) (by norm_num) (by norm_num) hia hk hjr hi hii hj hjj p⟩

/-! ## 2. The DL-158 value equation (named premise for `hch`) -/

/-- **Named premise `K23S2Shfl N C T σ` (channel count at `DD:111`; superseded by `K23Q2Sum`).** At the
initial memory `σ`, for every rank `s < N`, destination `d < N` and channel `c < C`, the exchange
cell `#warp_exchange[0, c / 4]` of the elected lane `32 * (c % 4)` of CTA `(s, d + 1)` reads as the
int32 of the channel's count `k23IChCount N C T σ s d c` (the number of tokens `t` of the channel's
`DD:104`–`DD:106` range with `is_token_in_rank[t, d]` true on rank `s`). It is the statement of
round 90H's `K23QShfl` and assumes two things: DL-172's `WarpShuffle.SumUniform` at the `DD:111`
`warp_reduce_sum` site (from DL-158's `Faithful`), AND that the lanes' `DD:104`–`DD:110` loop counts
sum to the channel count. The generated `DD:113` store writes the double int32 truncation of that
cell (`s111_s113`), and no K23 step writes the cell. The final K23 statement
(`GeneratedK23Final.lean`) does not take this premise: it takes round 91H's `K23Q2Sum`
(`SumUniform` alone), which proves the lane sum.

Limits-row draft (corrected as in round 91H; not entered, the owner decides):
| row | kind | statement | why | where |
|---|---|---|---|---|
| K23 `DD:111` channel count | named premise (declared) | `K23S2Shfl N C T σI` (= `K23QShfl`): every `DD:111` exchange cell read by the `DD:113` store holds the channel's count of `is_token_in_rank` over its token range. This is DL-172 `SumUniform` at `DD:111` plus an unproved assumption: the 32 lanes' `DD:104`–`DD:110` counts sum to the channel count | the shuffle reduction is not simulated (DL-158/DL-172), and the lane-loop sum is not proved here; round 91H proves the sum and needs `SumUniform` alone (`K23Q2Sum`, the premise the final statement takes) | `GeneratedK23Sim2.lean` §2; not used by the final K23 statement |
-/
def K23S2Shfl (N C T : Nat) (σ : DistState) : Prop :=
  ∀ s d c, s < N → d < N → c < C →
    (σ.cell (exA s (d + 1) (32 * (c % 4)) (c / 4))).readAs .int = some ((k23IChCount N C T σ s d c : Nat) : Int)

/-- The premise gives the `DD:113` stored values: with the value equation, the double int32
truncation of the exchange cell is the int32 of the channel count, once the count is below `2^31`.
-/
theorem k23S2_shfl_store {N C T : Nat} {σ : DistState} (h : K23S2Shfl N C T σ) {s d c : Nat}
    (hs : s < N) (hd : d < N) (hc : c < C) (hT : k23IChCount N C T σ s d c < 2^31) :
    ∃ z, (σ.cell (exA s (d + 1) (32 * (c % 4)) (c / 4))).readAs .int = some z ∧
      nw (nw z) = ((k23IChCount N C T σ s d c : Nat) : Int) := by
  refine ⟨_, h s d c hs hd hc, ?_⟩
  rw [nw_nw]
  exact nw_of (by omega) (by omega)

/-! ## 3. Step (a): the values of the `DD:91`–`DD:97` segment -/

/-- Cell `[i, j]` of `rank_prefix_matrix` on rank `r` (row-major). -/
def k23S2Rpm (N r i j : Nat) : Addr := ⟨.global r, ⟨"rank_prefix_matrix"⟩, i * N + j⟩

/-- The thread of CTA 0 that copies cell `[i, j]` in the F10c share of `DD:91` (with `K23Plan`: thread
range `[0, 128)`, the planned vector width). -/
def k23S2Own (plan : Ops.FillPlan) (N r i j : Nat) : Nat :=
  Ops.fillOwner (plan (view r "rank_prefix_matrix" [N, N])).2.2 128 (i * N + j)

/-- The cells thread `tx` clears in `DD:94`–`DD:97`. -/
def K23S2Clr (plan : Ops.FillPlan) (N C r tx : Nat) (p : Addr) : Prop :=
  ∃ reg ∈ k23ICtrlRegs, p ∈ Ops.fillShare (view r reg [C, N]) 0 128 (plan (view r reg [C, N])).2.2 tx

/-- Thread `tx`'s share of the `T.clear` of the `[C, N]` buffer `s` on rank `r` (`DD:94`–`DD:97`). -/
noncomputable def k23S2ClrK (plan : Ops.FillPlan) (N C r tx : Nat) (s : String) : Ops.Contract :=
  Ops.threadFillContract (genAgent r 0 tx) (view r s [C, N]) k23IZero 0 128 (plan (view r s [C, N])).2.2

theorem k23S2_view_addrAt2 (r : Nat) (n : String) (R K i j : Nat) (dt : VeriTile.Triton.TileDType) :
    (view r n [R, K] dt).addrAt [i, j] = ⟨.global r, ⟨n⟩, i * K + j⟩ := by
  simp [view, Expr.Region.addrAt, Expr.offsetOf, Expr.denseAxes]

theorem k23S2_view_ext2 (r : Nat) (n : String) (R K : Nat) (dt : VeriTile.Triton.TileDType) :
    (view r n [R, K] dt).extents = [R, K] := by
  simp [view, Expr.Region.extents, Expr.denseAxes]

theorem k23S2_fill_cell {agent : Agent} {buffer : Expr.Region} {value : VeriTile.Triton.MemCell}
    {lo n v : Nat} {σ : DistState} (hpre : (Ops.threadFillContract agent buffer value lo n v).pre σ) (p : Addr) :
    ((Ops.threadFillContract agent buffer value lo n v).effect σ).cell p =
      if p ∈ Ops.fillShare buffer lo n v ((Ops.agentThread? agent).getD 0) then value else σ.cell p :=
  Ops.threadFillContract_read ((Ops.Contract.run_eq_some_iff _).2 ⟨hpre, rfl⟩) p

theorem k23S2_fillShare_region {r : Nat} {reg : String} {C N lo n v t : Nat} {p : Addr}
    (h : p ∈ Ops.fillShare (view r reg [C, N]) lo n v t) : p.region = ⟨reg⟩ := by
  obtain ⟨o, -, -, rfl⟩ := Ops.mem_fillShare.1 h
  rfl

theorem k23S2_fillShare_name {r : Nat} {reg : String} {C N lo n v t : Nat} {p : Addr}
    (h : p ∈ Ops.fillShare (view r reg [C, N]) lo n v t) : p.region.name = reg := by
  rw [k23S2_fillShare_region h]

/-- CANDIDATE. **Step (a): the `DD:91`–`DD:97` segment, with values.** From a frame with the
bindings `Names91`, under `K23Plan`, the F10c share of `T.copy(per_rank_buffer, rank_prefix_matrix)`
and the F10 shares of the four `T.clear`s run, and the memory they leave is:
- at each cell `[i, j]` of `rank_prefix_matrix` that thread `tx` owns, the cell `[i, j]` of
  `per_rank_buffer` at the start (the A5.2 `copyCell` of two int buffers is the identity);
- at each cell of its four clear shares, the int32 zero;
- at every other cell, the start value. -/
theorem k23S2_seg91_val {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame}
    (hL : Names91 N C r tx F.names) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128) :
    ∃ m, (stmtsFx (genArgs N E C T r 0 tx).worker (copy91 :: k23Clears) (genLib plan N E C T r 0 tx)).run F =
      .ok {F with memory := m} ∧
      (∀ i j, i < N → j < N → k23S2Own plan N r i j = tx →
        m.cell (k23S2Rpm N r i j) = F.memory.cell (prbAddr N r j i)) ∧
      (∀ p, K23S2Clr plan N C r tx p → m.cell p = k23IZero) ∧
      (∀ p, (∀ i j, i < N → j < N → k23S2Own plan N r i j = tx → p ≠ k23S2Rpm N r i j) →
        ¬ K23S2Clr plan N C r tx p → m.cell p = F.memory.cell p) := by
  have hp := hP r hr
  have hag : (Ops.agentThread? (genAgent r 0 tx)).getD 0 = tx := by simp [Ops.agentThread?, genAgent]
  obtain ⟨h0, h128⟩ := hp _ (by simp [k23Dsts] : view r "rank_prefix_matrix" [N, N] ∈ k23Dsts N C r)
  -- the copy
  have e1 : (stmtFx (genArgs N E C T r 0 tx).worker copy91 (genLib plan N E C T r 0 tx)).run F =
      .ok {F with memory := (Ops.threadCopyContract (genArgs N E C T r 0 tx).worker.rounding (genAgent r 0 tx)
        (view r "per_rank_buffer" [N, N]) (view r "rank_prefix_matrix" [N, N]) 0 128
        (plan (view r "rank_prefix_matrix" [N, N])).2.2).effect F.memory} := by
    show (contractFor _ F copy91 _ (genLib plan N E C T r 0 tx) >>= fun k => applyContract F k _) = _
    rw [copy91_contract hL.prb hL.rpm, ok_bind', h0, h128]
    exact apply_ok ⟨copy91_admits, rfl, by simp [Ops.agentThread?, genAgent, htx]⟩
  set k1 := Ops.threadCopyContract (genArgs N E C T r 0 tx).worker.rounding (genAgent r 0 tx)
    (view r "per_rank_buffer" [N, N]) (view r "rank_prefix_matrix" [N, N]) 0 128
    (plan (view r "rank_prefix_matrix" [N, N])).2.2 with hk1
  have hrun1 : k1.run F.memory = some (k1.effect F.memory) :=
    (Ops.Contract.run_eq_some_iff _).2 ⟨⟨copy91_admits, rfl, by simp [Ops.agentThread?, genAgent, htx]⟩, rfl⟩
  have hext : (view r "per_rank_buffer" [N, N]).extents = (view r "rank_prefix_matrix" [N, N]).extents := by
    rw [k23S2_view_ext2, k23S2_view_ext2]
  have hcopy : ∀ i j, i < N → j < N → k23S2Own plan N r i j = tx →
      (k1.effect F.memory).cell (k23S2Rpm N r i j) = F.memory.cell (prbAddr N r j i) := by
    intro i j hi hj ho
    have hb : Expr.inBounds [i, j] (view r "rank_prefix_matrix" [N, N]).extents = Bool.true := by
      rw [k23S2_view_ext2]; simp [Expr.inBounds, hi, hj]
    have := Ops.threadCopyContract_read_at hrun1 hext hb (by
      rw [hag, k23S2_view_ext2, Ops.flatIndex_two]; simpa [k23S2Own] using ho)
    rw [k23S2_view_addrAt2, k23S2_view_addrAt2] at this
    rw [show k23S2Rpm N r i j = ⟨.global r, ⟨"rank_prefix_matrix"⟩, i * N + j⟩ from rfl, this]
    simp [Ops.copyCell, Ops.floatDType?, view, prbAddr]
  have hcopyF : ∀ p, (∀ i j, i < N → j < N → k23S2Own plan N r i j = tx → p ≠ k23S2Rpm N r i j) →
      (k1.effect F.memory).cell p = F.memory.cell p := by
    intro p hp'
    refine Ops.threadCopyContract_frame hrun1 (fun idx hb ho he => ?_)
    rw [k23S2_view_ext2] at hb ho
    match idx, hb, ho, he with
    | [i, j], hb, ho, he =>
      simp only [Expr.inBounds, Bool.and_eq_true, decide_eq_true_eq] at hb
      rw [hag, Ops.flatIndex_two] at ho
      exact hp' i j hb.1 hb.2.1 (by simpa [k23S2Own] using ho) (by rw [← he, k23S2_view_addrAt2]; rfl)
    | [], hb, _, _ => simp [Expr.inBounds] at hb
    | [_], hb, _, _ => simp [Expr.inBounds] at hb
    | _ :: _ :: _ :: _, hb, _, _ => simp [Expr.inBounds] at hb
  -- the clears
  have eC : ∀ (n : Name) (s : String) (m : DistState), F.names.lookup n = some (.region (view r s [C, N])) →
      view r s [C, N] ∈ k23Dsts N C r →
      (stmtFx (genArgs N E C T r 0 tx).worker (clearCall n) (genLib plan N E C T r 0 tx)).run {F with memory := m} =
        .ok {F with memory := (k23S2ClrK plan N C r tx s).effect m} ∧ ∀ σ, (k23S2ClrK plan N C r tx s).pre σ := by
    intro n s m hG hD
    obtain ⟨g0, g128⟩ := hp _ hD
    have hpre : ∀ σ, (k23S2ClrK plan N C r tx s).pre σ := fun _ =>
      ⟨⟨rfl, rfl, (ViewName.visible_iff_accessible _ _).2 trivial⟩, rfl, by simp [Ops.agentThread?, genAgent, htx]⟩
    refine ⟨?_, hpre⟩
    show (contractFor _ {F with memory := m} (clearCall n) _ (genLib plan N E C T r 0 tx) >>=
      fun k => applyContract {F with memory := m} k _) = _
    rw [clear_contract (F := {F with memory := m}) hG, ok_bind', g0, g128]
    exact apply_ok (hpre _)
  obtain ⟨e2, p2⟩ := eC `channel_start_offset "channel_start_offset" (k1.effect F.memory) hL.cso (by simp [k23Dsts])
  obtain ⟨e3, p3⟩ := eC `channel_end_offset "channel_end_offset"
    ((k23S2ClrK plan N C r tx "channel_start_offset").effect (k1.effect F.memory)) hL.ceo (by simp [k23Dsts])
  obtain ⟨e4, p4⟩ := eC `channel_head_idx "channel_head_idx"
    ((k23S2ClrK plan N C r tx "channel_end_offset").effect
      ((k23S2ClrK plan N C r tx "channel_start_offset").effect (k1.effect F.memory))) hL.chi (by simp [k23Dsts])
  obtain ⟨e5, p5⟩ := eC `channel_tail_idx "channel_tail_idx"
    ((k23S2ClrK plan N C r tx "channel_head_idx").effect ((k23S2ClrK plan N C r tx "channel_end_offset").effect
      ((k23S2ClrK plan N C r tx "channel_start_offset").effect (k1.effect F.memory)))) hL.cti (by simp [k23Dsts])
  refine ⟨_, by rw [seq_ok e1, k23Clears, seq_ok e2, seq_ok e3, seq_ok e4, seq_ok e5]; rfl, ?_, ?_, ?_⟩
  · intro i j hi hj ho
    simp only [k23S2ClrK] at p2 p3 p4 p5 ⊢
    simp only [k23S2_fill_cell (p5 _), k23S2_fill_cell (p4 _), k23S2_fill_cell (p3 _), k23S2_fill_cell (p2 _)]
    have hn : ∀ (s : String), s ∈ k23ICtrlRegs → ∀ v t, k23S2Rpm N r i j ∉ Ops.fillShare (view r s [C, N]) 0 128 v t :=
      fun s hs v t h => by
        have h1 := k23S2_fillShare_name h
        simp only [k23S2Rpm] at h1
        subst h1; simp [k23ICtrlRegs] at hs
    rw [if_neg (hn _ (by simp [k23ICtrlRegs]) _ _), if_neg (hn _ (by simp [k23ICtrlRegs]) _ _),
      if_neg (hn _ (by simp [k23ICtrlRegs]) _ _), if_neg (hn _ (by simp [k23ICtrlRegs]) _ _)]
    exact hcopy i j hi hj ho
  · rintro p ⟨reg, hreg, hp'⟩
    simp only [k23S2ClrK] at p2 p3 p4 p5 ⊢
    simp only [k23S2_fill_cell (p5 _), k23S2_fill_cell (p4 _), k23S2_fill_cell (p3 _), k23S2_fill_cell (p2 _), hag]
    have hrg := k23S2_fillShare_region hp'
    simp only [k23ICtrlRegs, List.mem_cons, List.not_mem_nil, or_false] at hreg
    rcases hreg with rfl | rfl | rfl | rfl
    · have n3 : p ∉ Ops.fillShare (view r "channel_end_offset" [C, N]) 0 128 (plan (view r "channel_end_offset" [C, N])).2.2 tx :=
        fun h => by have h1 := k23S2_fillShare_name h; rw [hrg] at h1; simp at h1
      have n4 : p ∉ Ops.fillShare (view r "channel_head_idx" [C, N]) 0 128 (plan (view r "channel_head_idx" [C, N])).2.2 tx :=
        fun h => by have h1 := k23S2_fillShare_name h; rw [hrg] at h1; simp at h1
      have n5 : p ∉ Ops.fillShare (view r "channel_tail_idx" [C, N]) 0 128 (plan (view r "channel_tail_idx" [C, N])).2.2 tx :=
        fun h => by have h1 := k23S2_fillShare_name h; rw [hrg] at h1; simp at h1
      rw [if_neg n5, if_neg n4, if_neg n3, if_pos hp']
    · have n4 : p ∉ Ops.fillShare (view r "channel_head_idx" [C, N]) 0 128 (plan (view r "channel_head_idx" [C, N])).2.2 tx :=
        fun h => by have h1 := k23S2_fillShare_name h; rw [hrg] at h1; simp at h1
      have n5 : p ∉ Ops.fillShare (view r "channel_tail_idx" [C, N]) 0 128 (plan (view r "channel_tail_idx" [C, N])).2.2 tx :=
        fun h => by have h1 := k23S2_fillShare_name h; rw [hrg] at h1; simp at h1
      rw [if_neg n5, if_neg n4, if_pos hp']
    · have n5 : p ∉ Ops.fillShare (view r "channel_tail_idx" [C, N]) 0 128 (plan (view r "channel_tail_idx" [C, N])).2.2 tx :=
        fun h => by have h1 := k23S2_fillShare_name h; rw [hrg] at h1; simp at h1
      rw [if_neg n5, if_pos hp']
    · rw [if_pos hp']
  · intro p hp' hc
    simp only [k23S2ClrK] at p2 p3 p4 p5 ⊢
    simp only [k23S2_fill_cell (p5 _), k23S2_fill_cell (p4 _), k23S2_fill_cell (p3 _), k23S2_fill_cell (p2 _), hag]
    have nn : ∀ s ∈ k23ICtrlRegs, p ∉ Ops.fillShare (view r s [C, N]) 0 128 (plan (view r s [C, N])).2.2 tx :=
      fun s hs h => hc ⟨s, hs, h⟩
    rw [if_neg (nn _ (by simp [k23ICtrlRegs])), if_neg (nn _ (by simp [k23ICtrlRegs])),
      if_neg (nn _ (by simp [k23ICtrlRegs])), if_neg (nn _ (by simp [k23ICtrlRegs]))]
    exact hcopyF p hp'

/-! ## 4. Step (b), the segment part: the exact values of the `DD:73`–`DD:86` segment

`genK23_seg75_val` gives the column after the segment only up to the int32 truncation of each
cell (`Inv73`). The CTA 0 post needs the cells themselves, so this section redoes the fold with
exact cells: a column whose cells are the int32 cells of `z` (each in int32, with int32 partial
sums) ends with the int32 cells of the inclusive partial sums of `z`. -/

theorem k23S2_fold73E {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat} {z : Nat → Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < N) (hN : N < 2^31)
    (hz : ∀ j < N, F.memory.cell (prbAddr N r tx j) = .of .int (z j))
    (hz32 : ∀ j < N, nw (z j) = z j) (hs : ∀ k ≤ N, In32 (psum z k)) :
    ∀ n, n + 1 ≤ N → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx body73 lib)).run acc) F = .ok {F with memory := m} ∧
      (∀ j < N, m.cell (prbAddr N r tx j) = .of .int (if j ≤ n then psum z (j + 1) else z j)) ∧
      ∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → m.cell p = F.memory.cell p
  | 0, _ => ⟨F.memory, rfl, fun j hj => by
      rw [hz j hj]
      by_cases h : j = 0
      · subst h; simp [psum]
      · rw [if_neg (by omega)], fun _ _ => rfl⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hinv, hkeep⟩ := k23S2_fold73E hpb ht htx hN hz hz32 hs n (by omega)
    have ea := hinv (n + 1) (by omega)
    have eb := hinv n (by omega)
    rw [if_neg (by omega)] at ea
    rw [if_pos (le_refl _)] at eb
    have ha : (m.cell (prbAddr N r tx (n + 1))).readAs .int = some (z (n + 1)) := by rw [ea]; simp
    have hb : (m.cell (prbAddr N r tx n)).readAs .int = some (psum z (n + 1)) := by rw [eb]; simp
    have hb32 : nw (psum z (n + 1)) = psum z (n + 1) := nw_of (hs (n + 1) (by omega)).1 (hs (n + 1) (by omega)).2
    have hsum : nw (z (n + 1)) + nw (psum z (n + 1)) = psum z (n + 2) := by
      rw [hz32 _ (by omega), hb32]; simp only [psum]; ring
    obtain ⟨h0, h1⟩ := hs (n + 2) hn
    rw [← hsum] at h0 h1
    refine ⟨m.putCell (prbAddr N r tx (n + 1)) (VeriTile.Triton.MemCell.of .int (nw (z (n + 1)) + nw (psum z (n + 1)))),
      ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iter73_step hpb ht htx (by omega) hN ha hb h0 h1]
      rfl
    · intro j hj
      by_cases e : j = n + 1
      · subst e
        rw [DistState.cell_putCell, if_pos (le_refl _), hsum]
      · rw [DistState.cell_putCell_ne _ (prbAddr_ne (by omega) e), hinv j hj]
        by_cases hj' : j ≤ n
        · rw [if_pos hj', if_pos (by omega)]
        · rw [if_neg hj', if_neg (by omega)]
    · intro p hp
      rw [DistState.cell_putCell_ne _ (fun e => hp (by rw [e]; rfl)), hkeep p hp]

theorem k23S2_prefix73E {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat} {z : Nat → Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (hmc : F.names.lookup `moe_recv_counter_mapped = some (.region (view r "moe_recv_counter_mapped" [1])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hrk : F.names.lookup `rank = some (.integer (r : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31) (htx : tx < N)
    (hz : ∀ j < N, F.memory.cell (prbAddr N r tx j) = .of .int (z j))
    (hz32 : ∀ j < N, nw (z j) = z j) (hs : ∀ k ≤ N, In32 (psum z k)) :
    ∃ m, (stmtFx ctx prefix73 lib).run F = .ok {F with memory := m} ∧
      (∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → p.region ≠ ⟨"moe_recv_counter_mapped"⟩ →
        m.cell p = F.memory.cell p) ∧ ∀ j < N, m.cell (prbAddr N r tx j) = .of .int (psum z (j + 1)) := by
  rw [prefix73_eq, branch_run (eval_lt_ii ht hn)]
  rw [if_pos (by simpa using htx)]
  obtain ⟨m, hm, hinv, hkeep⟩ := k23S2_fold73E (ctx := ctx) (lib := lib) hpb ht htx hN hz hz32 hs (N - 1) (by omega)
  have hinv' : ∀ j < N, m.cell (prbAddr N r tx j) = .of .int (psum z (j + 1)) := fun j hj => by
    rw [hinv j hj, if_pos (by omega)]
  have hl : (stmtFx ctx loop73 lib).run F = .ok {F with memory := m} := by
    show loopPlan F l73 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx body73 lib)) plan).run F) = _
    rw [loopPlan73 hn hi, ok_bind', Fx.iter_run]
    exact hm
  have hrun : (stmtsFx ctx [loop73, eq73] lib).run F = (stmtsFx ctx [eq73] lib).run {F with memory := m} := by
    show (stmtFx ctx loop73 lib).run F >>= (stmtsFx ctx [eq73] lib).run = _
    rw [hl, ok_bind']
  rw [hrun, stmts_single, eq73, branch_run (eval_eq_ii (f := {F with memory := m}) ht hrk)]
  by_cases e : tx = r
  · subst e
    rw [if_pos (by simp)]
    have hv : (m.cell (prbAddr N tx tx (N - 1))).readAs .int = some (psum z (N - 1 + 1)) := by
      rw [hinv' _ (by omega)]; simp
    have hN1 : ({F with memory := m} : Expr.Frame).names.lookup `num_ranks =
        some (.integer ((N - 1 + 1 : Nat) : Int)) := by
      rw [Nat.sub_add_cancel (by omega)]; exact hn
    have e1 := eval_idx2 (g := {F with memory := m}) (R := N) (C := N) (i := N - 1) (j := tx) (z := psum z (N - 1 + 1))
      hpb rfl rfl rfl (eval_sub1 hN1 (by omega)) (eval_ident hrk) (by omega) htx (by simpa [view, prbAddr] using hv)
    have e2 := assign_idx1 (g := {F with memory := m}) (L := 1) (i := 0) (x := nw (psum z (N - 1 + 1))) hmc rfl rfl rfl
      (eval_int (n := 0) (by norm_num)) (by norm_num)
    rw [stmts_single, show stmtFx ctx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
      (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) lib =
      stepFx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
      (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) from rfl]
    rw [stepFx_run', Expr.step, e1, ok_bind', e2]
    have hpm : ∀ a b j, (prbAddr N a b j).region ≠ ⟨"moe_recv_counter_mapped"⟩ := fun a b j => by simp [prbAddr]
    refine ⟨_, rfl, fun p h1 h2 => by
      rw [DistState.cell_putCell_ne _ (fun e => h2 (by rw [e]; rfl)), hkeep p h1], fun j hj => ?_⟩
    rw [DistState.cell_putCell_ne _ (fun e => hpm _ _ j (by rw [e]; rfl))]
    exact hinv' j hj
  · rw [if_neg (by simpa using e)]
    exact ⟨m, rfl, fun p h1 _ => hkeep p h1, hinv'⟩

/-- CANDIDATE. **The exact values of the `DD:73`–`DD:86` segment** (`genK23_seg75_val` with cells):
from the cursor after the patched `74` return (`K23ArrHyp`), at a memory satisfying `K23SumsInt`
whose column `tx < N` holds the int32 cells of `z` (each in int32, with int32 partial sums), a
successful segment leaves in cell `j` of the column the int32 cell of the inclusive partial sum
`psum z (j + 1)`. -/
theorem genK23S2_seg75E (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31)
    {p : Cursor} (h : K23ArrHyp N E A r tx p) {z : Nat → Int} {σ σ' : DistState}
    (hz : ∀ j < N, σ.cell (prbAddr N r tx j) = .of .int (z j))
    (hz32 : ∀ j < N, nw (z j) = z j) (hs : ∀ k ≤ N, In32 (psum z k)) (hS : K23SumsInt N E A r tx σ)
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run σ = some σ') :
    ∀ j < N, σ'.cell (prbAddr N r tx j) = .of .int (psum z (j + 1)) := by
  obtain ⟨htodo, hsig, hpend, -, hL, hi, -⟩ := h
  have hcode : p.code = [prefix73, expert80] := by
    simp only [Cursor.code, htodo, hsig, drop6_eq]; rfl
  have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).1] at hrun
  obtain ⟨m1, h1, hk1, hinv⟩ := k23S2_prefix73E (ctx := (genArgs N E C T r 0 tx).worker)
    (lib := genLib plan N E C T r 0 tx) (F := p.frame σ) (z := z)
    hL.prb hL.mrc hL.tx hL.nr hL.rk hi hN hlt hz hz32 hs
  obtain ⟨m2, h2, hk2⟩ := expert80_runF (lib := genLib plan N E C T r 0 tx) (F := {p.frame σ with memory := m1})
    (C := C) (T := T) hL.peb hL.mrec hL.tx hL.nr hL.nle hL.ea hi hN (fun h => by
      obtain ⟨w, hw, rest⟩ := hS.2 h
      exact ⟨w, fun j hj => by rw [show ({p.frame σ with memory := m1} : Expr.Frame).memory = m1 from rfl,
        hk1 _ (by simp [pebAddr]) (by simp [pebAddr])]; exact hw j hj, rest⟩)
  have hm : (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] (genLib plan N E C T r 0 tx)).run
      (p.frame σ) = .ok (add80 N E C T r tx {p.frame σ with memory := m1} m2) := by
    show (stmtFx _ prefix73 _).run _ >>= (fun g => (stmtFx _ expert80 _).run g >>= Fx.ok.run) = _
    rw [h1, ok_bind', h2]; rfl
  have e := seg_flat hcode (by rw [hsig]; rfl) hpend hm hrun
  have em : (add80 N E C T r tx {p.frame σ with memory := m1} m2).memory = m2 := by unfold add80; split <;> rfl
  rw [em] at e; subst e
  intro j hj
  rw [hk2 _ (by simp [prbAddr]) (by simp [prbAddr, sumAddr, sumRegion])]
  exact hinv j hj

/-- CANDIDATE. **The diagonal column after the segment, under the count range.** For the diagonal
column `d` of rank `d`, whose cells hold the int32 cells of the counts `n j d` (the `DD:66` stored
values under `K23IInput`), the segment of thread `(d, 0, d)` leaves in cell `j` the int32 cell of
the exact sum `∑ s' ≤ j, n s' d`, by `K23SmCountRange`. This is the arithmetic end of step (b). -/
theorem genK23S2_seg75_diag (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T d : Nat} (hd : d < N) (hd128 : d < 128) (hN : N < 2^31) {n : Nat → Nat → Nat}
    (hcr : K23SmCountRange N n) {p : Cursor} (h : K23ArrHyp N E A d d p) {σ σ' : DistState}
    (hz : ∀ j < N, σ.cell (prbAddr N d d j) = .of .int ((n j d : Nat) : Int)) (hS : K23SumsInt N E A d d σ)
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent d 0 d)).segment (.ok p)).run σ = some σ') :
    ∀ j < N, σ'.cell (prbAddr N d d j) = .of .int (((∑ s' ∈ Finset.range (j + 1), n s' d : Nat)) : Int) := by
  have hps := k23Sm_psum_nw hcr hd
  have hz32 : ∀ j < N, nw ((n j d : Nat) : Int) = ((n j d : Nat) : Int) := fun j hj => by
    have h1 : n j d ≤ ∑ s ∈ Finset.range N, n s d :=
      Finset.single_le_sum (f := fun s => n s d) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hj)
    have := hcr d hd
    exact nw_of (by omega) (by omega)
  have hpe : ∀ k ≤ N, psum (fun j => ((n j d : Nat) : Int)) k = ((∑ j ∈ Finset.range k, n j d : Nat) : Int) :=
    fun k _ => k23Sm_psum_cast (fun j => n j d) k
  have hs : ∀ k ≤ N, In32 (psum (fun j => ((n j d : Nat) : Int)) k) := fun k hk => by
    rw [hpe k hk]; exact (hps k hk).2
  intro j hj
  rw [genK23S2_seg75E plan env σ₀ hd hd128 hd hN h hz hz32 hs hS hrun j hj, hpe (j + 1) (by omega)]

/-! ## 5. Step (b), the run part: the diagonal column before the segment -/

/-- The stored value of a diagonal column cell is the int32 cell of the count, under `K23IInput` and
the count range. -/
theorem k23S2_sv_diag {N E : Nat} {n : Nat → Nat → Nat} {σ : DistState} (hin : K23IInput N n σ)
    (hcr : K23SmCountRange N n) {d j : Nat} (hd : d < N) (hj : j < N) :
    k23SV N E σ (prbAddr N d d j) = .of .int ((n j d : Nat) : Int) := by
  have h1 : n j d ≤ ∑ s ∈ Finset.range N, n s d :=
    Finset.single_le_sum (f := fun s => n s d) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hj)
  have h2 := hcr d hd
  have hsrc : k23SrcAddr N E (prbAddr N d d j) = Layout.numTokensPerRankAddr j d := by
    simp [k23SrcAddr, prbAddr, Layout.numTokensPerRankAddr, (k23I_divmod (a := j) hd).1]
  rw [k23SV, hsrc, hin j d hj hd]
  simp only [VeriTile.Triton.MemCell.readAs_of_same, Option.getD_some]
  rw [nw_of (by omega) (by omega)]

/-- CANDIDATE. **Step (b), part 1: the diagonal column holds the counts until its rewrite.** In every
run from an int32-range memory holding the counts `n` (`K23IInput`, under the count range), at a
configuration where thread `(d, 0, d)` has made its `DD:70` return and has not yet run its own
`DD:73`–`DD:86` segment (`K23Pre87`), cell `j` of the diagonal column `d` of rank `d` is the int32
cell of `n j d`: every rank's `DD:66` store to it is in the trace before that return
(`genK23_order70F`), and the stored-value frame `genK23_stF` keeps it. -/
theorem genK23S2_diag_pre (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {n : Nat → Nat → Nat} (hin : K23IInput N n σ) (hcr : K23SmCountRange N n)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {d : Nat} (hd : d < N) (hd128 : d < 128) (hret : k23IRet1 N d d ∈ c.trace)
    (hpre : K23Pre87 N E d d c.trace (c.pc (genAgent d 0 d))) :
    ∀ j < N, c.mem.cell (prbAddr N d d j) = .of .int ((n j d : Nat) : Int) := by
  intro j hj
  have hF := genK23_stF plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) _ _ run
  obtain ⟨pre, post, tr⟩ := List.append_of_mem hret
  have hmid := genK23_order70F plan env σ₀ hN hS hP hNE hro hR run hd tr j d hj hd128
    (genAgent j 0 d, .access .store (prbAddr N d d j) .plain) (by rw [k23Mid, if_pos hd]; exact List.mem_cons_self ..)
  have hst : ∃ b m, (b, Event.access .store (prbAddr N d d j) m) ∈ c.trace :=
    ⟨_, _, by rw [tr]; exact List.mem_append_left _ hmid⟩
  rw [hF d d _ hd hd128 (.inl ⟨hd, j, hj, rfl⟩) hst hpre, k23S2_sv_diag hin hcr hd hj]

/-! ## Axioms -/

#axiomsClean genK23S2_first74
#axiomsClean genK23S2_hb74_sat
#axiomsClean genK23S2_hb74_fires
#axiomsClean k23S2_shfl_store
#axiomsClean k23S2_view_addrAt2
#axiomsClean k23S2_view_ext2
#axiomsClean k23S2_fill_cell
#axiomsClean k23S2_fillShare_region
#axiomsClean k23S2_fillShare_name
#axiomsClean k23S2_seg91_val
#axiomsClean k23S2_fold73E
#axiomsClean k23S2_prefix73E
#axiomsClean genK23S2_seg75E
#axiomsClean genK23S2_seg75_diag
#axiomsClean k23S2_sv_diag
#axiomsClean genK23S2_diag_pre
#print axioms genK23S2_hb74_fires
#print axioms genK23S2_diag_pre
#print axioms genK23S2_seg75_diag
#print axioms k23S2_seg91_val

end VeriTile.Bench.DeepEP.GeneratedK23
