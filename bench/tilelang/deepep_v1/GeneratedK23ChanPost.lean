import bench.tilelang.deepep_v1.GeneratedK23Join

/-! # #2597 K23, round 90H: `hch`, the channel-prefix half of `k23Wrap_implementsAll_mapped`

UNSIGNED, CANDIDATE, NO CLAIM. Every theorem here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. Every new name starts with `genK23Q` or
`K23Q`. A new module on `-90M`; the `bench.tilelang.deepep_v1.+` glob picks it up.

**The result.** `genK23Q_chanOut` proves `K23IChanOut` (the named premise `hch` of
`k23Wrap_implementsAll_mapped`): every complete run of the generated launch ends with
`channel_prefix_matrix[d, c]` on rank `s` holding the int32 of the inclusive count of
`is_token_in_rank[t, d]` over the channels `≤ c` at the initial memory (`K23IChanPost`).
`genK23Q_implementsAll_mapped` is the twin of `k23Wrap_implementsAll_mapped` without `hch`.

**Premises.**
- `K23QShfl` (named): the statement of round 92E's `K23S2Shfl` (`-89E`, `7cbece446`), copied
  under a new name. At the initial memory each exchange cell the `DD:113` store reads holds the
  int32 of the channel's count. It is more than DL-158/DL-172: it is DL-172's `SumUniform` at
  `DD:111` together with an unproved assumption, that the 32 lanes' `DD:104`–`DD:110` counts sum
  to the channel count. Round 91H (`GeneratedK23ChanPost2.lean`) proves that sum from the code
  and states the twin `genK23Q2_chanOut` with `SumUniform` alone.
- Range: every int32 side condition of the `DD:113` store and of the `DD:116` additions follows
  from `K23Sizes` (`T < 2^31`): the counts of channels `0 … c` total at most the start token of
  channel `c + 1`, which is at most `T` (`genK23Q_prefix_le_T`). The one range condition kept is
  `hTC : T + C + 32 < 2^31`, the premise of 89B's `genK23_startB_val`/`genK23_vis_x` (the channel
  loop's `DD:103`–`DD:113` int32 arithmetic); `K23Sizes` bounds `T` and `C` only one at a time.
- Existing premises of the 89A/89B lemmas, unchanged: `K23Plan`, `N ≤ E`, `K23Roster`, `K23Range`,
  `hb` (the `is_token_in_rank` cells hold booleans, the dtype of the input tensor), and
  `hσ : σ₀.numRanks = N` (89A's `genK23_start_ok`, so that every thread starts).
- `K23LinkB` is not a premise: 90M's `genK23J_linkB`.

**The proof.**
- §2: the count bound from the token ranges (`k23TokenEnd c = k23TokenStart (c + 1)`).
- §3: the exact `DD:116` fold (`genK23Q_foldT`): 89's `foldT` keeps only `nw` of the cells;
  this one keeps the cells, under `nw (z j) = z j`, and so the tail segment
  (`genK23Q_tailB_seg0`) leaves `.of .int (psum z (j + 1))`.
- §4: at a run state where thread 0 of CTA `(r, bx)` is ready at `qB115`, row `bx - 1` holds the
  counts (`genK23_vis_x` with `K23QShfl`), every column leader has run a segment
  (`genK23Q_leaders`, from `genK23_order114`), and the tail leaves the prefix sums
  (`genK23Q_tail`).
- §5: the run invariant `K23QDone` (`genK23Q_done_step`): once thread 0 has finished, every
  leader has run and row `bx - 1` holds the prefix sums. A cell of the row changes only in a leader's
  first segment or in thread 0's tail (`genK23_step_cpm`); thread 0 finishes only from `qB115`
  (`genK23_stageInv`, `genK23Q_startB_noFin`, `genK23_syncB114_return`, `genK23_finishB`).
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The channel-count premise (named) -/

/-- **Named premise `K23QShfl N C T σ` (channel count at `DD:111`; for the owner).** The statement of
round 92E's `K23S2Shfl`, copied. At the initial memory `σ`, for every rank `s < N`, destination
`d < N` and channel `c < C`, the exchange cell `#warp_exchange[0, c / 4]` of the elected lane
`32 * (c % 4)` of CTA `(s, d + 1)` reads as the int32 of `k23IChCount N C T σ s d c`, the number of
tokens `t` of the channel's `DD:104`–`DD:106` range with `is_token_in_rank[t, d]` true on rank `s`.
It assumes two things: DL-172's `WarpShuffle.SumUniform` at the `DD:111` `warp_reduce_sum` site
(from DL-158's `Faithful`: the exchange cell holds the warp sum of the 32 lanes' operands
`cnt[0]`), AND that the lanes' `DD:104`–`DD:110` loop counts sum to the channel count. The second
is not proved here; round 91H's `genK23Q2_lane_sum` and `genK23Q2_lane_run` prove it from the code,
and `genK23Q2_shfl` derives this premise from `SumUniform` alone (`GeneratedK23ChanPost2.lean`).

Limits-row draft (corrected in round 91H; not entered, the owner decides):
| row | kind | statement | why | where |
|---|---|---|---|---|
| K23 `DD:111` channel count | named premise (declared) | `K23QShfl N C T σI`: every `DD:111` exchange cell read by the `DD:113` store holds the channel's count of `is_token_in_rank` over its token range. This is DL-172 `SumUniform` at `DD:111` plus an unproved assumption: the 32 lanes' `DD:104`–`DD:110` counts sum to the channel count | the shuffle reduction is not simulated (DL-158/DL-172), and the lane-loop sum is not proved here; round 91H proves the sum and needs `SumUniform` alone | `GeneratedK23ChanPost.lean` §1; `hsh` of `genK23Q_chanOut` |
-/
def K23QShfl (N C T : Nat) (σ : DistState) : Prop :=
  ∀ s d c, s < N → d < N → c < C →
    (σ.cell (exA s (d + 1) (32 * (c % 4)) (c / 4))).readAs .int = some ((k23IChCount N C T σ s d c : Nat) : Int)

/-! ## 2. The range from `K23Sizes` -/

theorem genK23Q_end_eq (C T c : Nat) :
    MemoryRoutedK23K25.k23TokenEnd C T c = MemoryRoutedK23K25.k23TokenStart C T (c + 1) := by
  unfold MemoryRoutedK23K25.k23TokenEnd MemoryRoutedK23K25.k23TokenStart
  rw [Nat.mul_succ]
  generalize MemoryRoutedK23K25.k23TokensPerChannel C T = P
  generalize P * c = x
  omega

theorem genK23Q_start_mono (C T c : Nat) :
    MemoryRoutedK23K25.k23TokenStart C T c ≤ MemoryRoutedK23K25.k23TokenStart C T (c + 1) := by
  unfold MemoryRoutedK23K25.k23TokenStart
  have h : MemoryRoutedK23K25.k23TokensPerChannel C T * c ≤ MemoryRoutedK23K25.k23TokensPerChannel C T * (c + 1) :=
    Nat.mul_le_mul_left _ (Nat.le_succ c)
  omega

theorem genK23Q_count_le (N C T : Nat) (σ : DistState) (s d c : Nat) :
    k23IChCount N C T σ s d c ≤
      MemoryRoutedK23K25.k23TokenEnd C T c - MemoryRoutedK23K25.k23TokenStart C T c := by
  unfold k23IChCount
  calc _ ≤ ∑ _t ∈ Finset.Ico (MemoryRoutedK23K25.k23TokenStart C T c) (MemoryRoutedK23K25.k23TokenEnd C T c), 1 :=
        Finset.sum_le_sum fun t _ => by split <;> omega
    _ = _ := by simp

/-- The counts of channels `0 … k - 1` total at most the start token of channel `k`. -/
theorem genK23Q_prefix_le (N C T : Nat) (σ : DistState) (s d : Nat) :
    ∀ k, ∑ c' ∈ Finset.range k, k23IChCount N C T σ s d c' ≤ MemoryRoutedK23K25.k23TokenStart C T k
  | 0 => by simp
  | k + 1 => by
    rw [Finset.sum_range_succ]
    have h1 := genK23Q_prefix_le N C T σ s d k
    have h2 := genK23Q_count_le N C T σ s d k
    rw [genK23Q_end_eq] at h2
    have h3 := genK23Q_start_mono C T k
    omega

/-- CANDIDATE (round 90H). **The range of the channel prefix**: every inclusive channel prefix
`k23IChPrefix … c` is at most `T`, so below `2^31` under `K23Sizes`. -/
theorem genK23Q_prefix_le_T (N C T : Nat) (σ : DistState) (s d c : Nat) :
    k23IChPrefix N C T σ s d c ≤ T :=
  (genK23Q_prefix_le N C T σ s d (c + 1)).trans (Nat.min_le_right _ _)

theorem genK23Q_count_le_T (N C T : Nat) (σ : DistState) (s d c : Nat) :
    k23IChCount N C T σ s d c ≤ T := by
  have h := genK23Q_prefix_le_T N C T σ s d c
  unfold k23IChPrefix at h
  rw [Finset.sum_range_succ] at h
  omega

theorem genK23Q_psum_cast (v : Nat → Nat) : ∀ k, psum (fun j => ((v j : Nat) : Int)) k = ((∑ j ∈ Finset.range k, v j : Nat) : Int)
  | 0 => by simp [psum]
  | k + 1 => by
    rw [psum, genK23Q_psum_cast v k, Finset.sum_range_succ]
    push_cast; ring

/-! ## 3. The exact `DD:116` fold and the tail segment with exact cells -/

/-- The exact `DD:116` loop invariant after `k` iterations. -/
def K23QInvT (C r d : Nat) (z : Nat → Int) (m : DistState) (k : Nat) : Prop :=
  ∀ j < C, m.cell (cpmA C r d j) = VeriTile.Triton.MemCell.of .int (if j ≤ k then psum z (j + 1) else z j)

/-- Round 90H. `foldT` with exact cells: the row starts as `.of .int (z j)` with `nw (z j) = z j`. -/
theorem genK23Q_foldT {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N C r d : Nat} {z : Nat → Int}
    (hcp : F.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : F.names.lookup `dst_rank = some (.integer (d : Int)))
    (hdN : d < N) (hC : C < 2^31)
    (hz : ∀ j < C, F.memory.cell (cpmA C r d j) = VeriTile.Triton.MemCell.of .int (z j))
    (hz32 : ∀ j < C, nw (z j) = z j)
    (hs : ∀ k ≤ C, In32 (psum z k)) :
    ∀ n, n + 1 ≤ C → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx bodyT lib)).run acc) F = .ok {F with memory := m} ∧
      K23QInvT C r d z m n ∧ ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = F.memory.cell p
  | 0, _ => ⟨F.memory, rfl, fun j hj => by
      by_cases h : j = 0
      · subst h; rw [if_pos le_rfl, hz 0 hj]; simp [psum]
      · rw [if_neg (by omega)]; exact hz j hj, fun _ _ => rfl⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hinv, hkeep⟩ := genK23Q_foldT hcp hd hdN hC hz hz32 hs n (by omega)
    have ea := hinv (n + 1) (by omega)
    have eb := hinv n (by omega)
    rw [if_neg (by omega)] at ea
    rw [if_pos (le_refl _)] at eb
    have hsn := hs (n + 1) (by omega)
    have hsum : nw (z (n + 1)) + nw (psum z (n + 1)) = psum z (n + 2) := by
      rw [hz32 _ (by omega), nw_of hsn.1 hsn.2]; simp only [psum]; ring
    obtain ⟨h0, h1⟩ := hs (n + 2) hn
    rw [← hsum] at h0 h1
    refine ⟨m.putCell (cpmA C r d (n + 1)) (VeriTile.Triton.MemCell.of .int (nw (z (n + 1)) + nw (psum z (n + 1)))),
      ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iterT_step hcp hd hdN (by omega) hC (by rw [ea]; simp) (by rw [eb]; simp) h0 h1]
      rfl
    · intro j hj
      by_cases e : j = n + 1
      · subst e
        rw [DistState.cell_putCell, if_pos (le_refl _), hsum]
      · rw [DistState.cell_putCell_ne _ (cpmA_ne e), hinv j hj]
        by_cases hj' : j ≤ n
        · rw [if_pos hj', if_pos (by omega)]
        · rw [if_neg hj', if_neg (by omega)]
    · intro p hp
      rw [DistState.cell_putCell_ne _ (fun e => hp (by rw [e]; rfl)), hkeep p hp]

/-- Round 90H. `tailB_run0` with exact cells. -/
theorem genK23Q_tailB_run0 {ctx : Worker} {lib : Ops.Library} {f : Expr.Frame} {N C r d tx' : Nat}
    (hcp : f.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : f.names.lookup `dst_rank = some (.integer (d : Int)))
    (hk : f.names.lookup `num_channels = some (.integer (C : Int)))
    (ht : f.names.lookup `tx = some (.integer 0))
    (hi : f.fixed.contains `i = Bool.false) (hdN : d < N) (hC : C < 2^31) {z : Nat → Int}
    (hz : ∀ j < C, f.memory.cell (cpmA C r d j) = VeriTile.Triton.MemCell.of .int (z j))
    (hz32 : ∀ j < C, nw (z j) = z j) (hs : ∀ k ≤ C, In32 (psum z k)) :
    ∃ m, (stmtsFx ctx ((bxRestW tx').drop 3) lib).run f = .ok {f with memory := m} ∧
      (∀ j < C, m.cell (cpmA C r d j) = VeriTile.Triton.MemCell.of .int (psum z (j + 1))) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = f.memory.cell p := by
  rw [tailB_eq, stmts_single, branch_run (eval_tx0_true ht), if_pos rfl, stmts_single]
  by_cases hC0 : C = 0
  · subst hC0
    refine ⟨f.memory, ?_, fun j hj => absurd hj (by omega), fun _ _ => rfl⟩
    show loopPlan f lT >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan).run f) = _
    rw [loopPlanT hk hi, ok_bind', Fx.iter_run]
    rfl
  · obtain ⟨m, hm, hinv, hkeep⟩ := genK23Q_foldT (ctx := ctx) (lib := lib) hcp hd hdN hC hz hz32 hs (C - 1) (by omega)
    refine ⟨m, ?_, fun j hj => ?_, hkeep⟩
    · show loopPlan f lT >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan).run f) = _
      rw [loopPlanT hk hi, ok_bind', Fx.iter_run]
      exact hm
    · rw [hinv j hj, if_pos (by omega)]

/-- Round 90H. `genK23_tailB_walk0` with exact cells. -/
theorem genK23Q_tailB_walk0 {N E C A T r bx : Nat} {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} (hbx : bx < N + 1) (h1 : 1 ≤ bx) (hC : C < 2^31) (σ : DistState) {z : Nat → Int}
    (hz : ∀ j < C, σ.cell (cpmA C r (bx - 1) j) = VeriTile.Triton.MemCell.of .int (z j))
    (hz32 : ∀ j < C, nw (z j) = z j) (hs : ∀ k ≤ C, In32 (psum z k)) :
    ∃ m, (Nested.walk ctx layout (qB115 N E C A T r bx 0) lib).run ((qB115 N E C A T r bx 0).frame σ) =
        .ok ({(qB115 N E C A T r bx 0).frame σ with memory := m}, []) ∧
      (∀ j < C, m.cell (cpmA C r (bx - 1) j) = VeriTile.Triton.MemCell.of .int (psum z (j + 1))) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = σ.cell p := by
  obtain ⟨m, hrun, hval, hkeep⟩ := genK23Q_tailB_run0 (ctx := ctx) (lib := lib) (f := (qB115 N E C A T r bx 0).frame σ)
    (N := N) (tx' := 0) rfl rfl rfl rfl rfl (by omega) hC hz hz32 hs
  refine ⟨m, ?_, hval, hkeep⟩
  have hn : Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx 0).signals) (qB115 N E C A T r bx 0).code =
      Bool.false := rfl
  unfold Nested.walk
  rw [if_neg (by rw [hn]; decide)]
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
  simp only [bind, Except.bind]
  simp only [show (qB115 N E C A T r bx 0).pending = none from rfl]
  rw [show (qB115 N E C A T r bx 0).code = (bxRestW 0).drop 3 from rfl, hrun]
  rfl

/-- CANDIDATE (round 90H). **The `tx = 0` tail segment with exact cells**: if row `bx - 1` holds
`.of .int (z j)` with every `z j` and every partial sum of the `z j` in int32, the `qB115` segment
of thread 0 runs and leaves `.of .int (z 0 + ⋯ + z j)` in each cell `j`, and changes no other region. -/
theorem genK23Q_tailB_seg0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hC : C < 2^31) (σ : DistState)
    {z : Nat → Int} (hz : ∀ j < C, σ.cell (cpmA C r (bx - 1) j) = VeriTile.Triton.MemCell.of .int (z j))
    (hz32 : ∀ j < C, nw (z j) = z j) (hs : ∀ k ≤ C, In32 (psum z k)) :
    ∃ m, (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx 0)).segment
        (.ok (qB115 N E C A T r bx 0))).run σ = some m ∧
      (∀ j < C, m.cell (cpmA C r (bx - 1) j) = VeriTile.Triton.MemCell.of .int (psum z (j + 1))) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = σ.cell p := by
  obtain ⟨m, hw, hval, hkeep⟩ := genK23Q_tailB_walk0 (E := E) (A := A) (T := T)
    (ctx := (genArgs N E C T r bx 0).worker) (layout := (genArgs N E C T r bx 0).signalRegion)
    (lib := genLib plan N E C T r bx 0) hbx h1 hC σ hz hz32 hs
  refine ⟨m, ?_, hval, hkeep⟩
  rw [genK23_program plan env σ₀ hr hbx (by norm_num),
    (program_eq_hides _ _ _ (rfl : hidesL (qB115 N E C A T r bx 0).signals Bool.false
      (qB115 N E C A T r bx 0).todo = Bool.false)).1]
  show ((Nested.walk _ _ (qB115 N E C A T r bx 0) _).fx.run ((qB115 N E C A T r bx 0).frame σ)).toOption.map
    (·.memory) = _
  have e : (Nested.walk (genArgs N E C T r bx 0).worker (genArgs N E C T r bx 0).signalRegion
      (qB115 N E C A T r bx 0) (genLib plan N E C T r bx 0)).fx.run ((qB115 N E C A T r bx 0).frame σ) =
      Prod.fst <$> (Nested.walk (genArgs N E C T r bx 0).worker (genArgs N E C T r bx 0).signalRegion
      (qB115 N E C A T r bx 0) (genLib plan N E C T r bx 0)).run ((qB115 N E C A T r bx 0).frame σ) := rfl
  rw [e, hw]
  rfl

/-! ## 4. At thread 0's tail: the row, the leaders, the tail value -/

/-- CANDIDATE (round 90H). **Every column leader has run a segment when thread 0 is at its tail**:
in every run from the int32 range, when thread 0 of CTA `(r, bx)`, `bx ≥ 1`, is ready at `qB115`,
the leader `32 · (c % 4)` of each column has a segment in the history (thread 0 is past its
`DD:114` return, and `genK23_order114` puts the leader's arrival before it). The argument of
`genK23_vis_x`, with `K23LinkB` from 90M's `genK23J_linkB`. -/
theorem genK23Q_leaders (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (h0 : f.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0)))) (c : Nat) :
    0 < segN (genAgent r bx (32 * (c % 4))) f.history := by
  have hlink := genK23J_linkB plan env σ₀ hS run
  have htx : 32 * (c % 4) < 128 := by omega
  have hnc : noColStore (Statement.subsL (qB115 N E C A T r bx 0).code) = Bool.true := by
    rw [show (qB115 N E C A T r bx 0).code = (bxRestW 0).drop 3 from rfl]
    decide +kernel
  obtain ⟨jr, hjri, hjr⟩ : RetBefore (genAgent r bx 0) r bx f.history f.history.length := by
    rcases (genK23_stageInv plan env σ₀ hN hS hr h1 hbx (by norm_num) run).pc _ h0 with
      ⟨pc, e, hs0, -⟩ | (e | e) | (e | ⟨-, hret⟩)
    · cases e
      exact absurd hs0 (genK23_start_ne_code plan env σ₀ hN hr hbx (by norm_num) hnc)
    · cases e
    · cases e
    · cases e
    · exact hret
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half1_eq] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB (32 * (c % 4)) htx
  obtain ⟨ia, -, hia⟩ := mem_take_filterMap ord
  obtain ⟨oa, hoa, hea, hpa⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half0_eq] at e; cases e) hia
  have hio : isIssOf (genAgent r bx (32 * (c % 4))) oa = Bool.true := by
    cases oa with
    | segment => simp [Occurrence.event?] at hea
    | delivered => simp [Occurrence.program?] at hpa
    | issued b x => simp only [Occurrence.program?, Option.some.injEq] at hpa; simp [isIssOf, hpa]
  have h1' := (Run.altInv run (genAgent r bx (32 * (c % 4)))).iss ia oa hoa hio
  have hm : segN (genAgent r bx (32 * (c % 4))) (f.history.take ia) ≤ segN (genAgent r bx (32 * (c % 4))) f.history :=
    (List.take_prefix _ _).sublist.countP_le
  omega

/-- CANDIDATE (round 90H). **The tail of thread 0 under `K23QShfl`**: in every run from the int32 range,
when thread 0 of CTA `(r, bx)`, `bx ≥ 1`, is ready at `qB115`, its tail segment runs at the current
memory and leaves in each cell `channel_prefix_matrix[bx - 1, c]`, `c < C`, the int32 of the
inclusive channel prefix `k23IChPrefix … r (bx - 1) c` at the initial memory `σ`, and changes no
other region. Premises: `K23QShfl` (DL-172 plus the lane-sum assumption) and `hb` at `σ`, `hTC`, and the run premises of
`genK23_vis_x`; the int32 conditions of the fold come from `K23Sizes` (`genK23Q_prefix_le_T`). -/
theorem genK23Q_tail (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σ : DistState} (hR : K23Range N E A B σ) (hsh : K23QShfl N C T σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (h0 : f.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0)))) :
    ∃ m, (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx 0)).segment
        (.ok (qB115 N E C A T r bx 0))).run f.mem = some m ∧
      (∀ c < C, m.cell (cpmA C r (bx - 1) c) =
        VeriTile.Triton.MemCell.of .int ((k23IChPrefix N C T σ r (bx - 1) c : Nat) : Int)) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = f.mem.cell p := by
  obtain ⟨d, rfl⟩ : ∃ d, bx = d + 1 := ⟨bx - 1, by omega⟩
  have hd : d < N := by omega
  have hT := hS.2.2.2.2.2
  have hx : ∀ c' < C, ∃ z, (σ.cell (exA r (d + 1) (32 * (c' % 4)) (c' / 4))).readAs .int = some z :=
    fun c' hc' => ⟨_, hsh r d c' hr hd hc'⟩
  let z : Nat → Int := fun j => ((k23IChCount N C T σ r d j : Nat) : Int)
  have hz32 : ∀ j, nw (z j) = z j := fun j => by
    have := genK23Q_count_le_T N C T σ r d j
    show nw ((k23IChCount N C T σ r d j : Nat) : Int) = ((k23IChCount N C T σ r d j : Nat) : Int)
    exact nw_of (by omega) (by omega)
  have hz : ∀ j < C, f.mem.cell (cpmA C r (d + 1 - 1) j) = VeriTile.Triton.MemCell.of .int (z j) := fun j hj => by
    obtain ⟨w, hw, hcell⟩ := genK23_vis_x plan env σ₀ hN hS hP hNE hro hTC hR run
      (genK23J_linkB plan env σ₀ hS run) hr h1 hbx hj hb hx h0
    rw [hsh r d j hr hd hj, Option.some.injEq] at hw
    rw [hcell, ← hw, nw_nw, hz32]
  have hs : ∀ k ≤ C, In32 (psum z k) := fun k hk => by
    rw [genK23Q_psum_cast]
    rcases k with _ | k
    · simp [In32]
    · have := genK23Q_prefix_le_T N C T σ r d k
      unfold k23IChPrefix at this
      show In32 ((∑ j ∈ Finset.range (k + 1), k23IChCount N C T σ r d j : Nat) : Int)
      exact ⟨by omega, by omega⟩
  obtain ⟨m, hm, hval, hkeep⟩ := genK23Q_tailB_seg0 plan env σ₀ hr h1 hbx hS.2.2.2.1 f.mem hz
    (fun j _ => hz32 j) hs
  refine ⟨m, hm, fun c hc => ?_, hkeep⟩
  rw [hval c hc, genK23Q_psum_cast]
  rfl

/-! ## 5. The run invariant and `hch` -/

/-- Round 90H. **A start segment that runs does not finish**: the next step of a CTA `bx ≥ 1` start
is `.finish` only when the walk fails (`genK23_startB_next_any`), and then the segment does not
run. -/
theorem genK23Q_startB_noFin (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {pc : Except String Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc) {m m' : DistState}
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).run m = some m') :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next pc m ≠ .finish := by
  rw [genK23_program plan env σ₀ hr hbx htx] at hrun
  rcases pc with e | p
  · cases hrun
  have hw := genK23_startB_walk plan env σ₀ hN hS hr h1 hbx htx hs m
  cases hl : (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) (genLib plan N E C T r bx tx)).run
      (dstFrameB N E C A T r bx tx m none) with
  | error e =>
    exfalso
    change ((Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).fx.run (p.frame m)).toOption.map (·.memory) = some m' at hrun
    simp only [Walk.fx] at hrun
    rw [hw, hl] at hrun
    cases hrun
  | ok g' =>
    intro hfin
    obtain ⟨m'', rfl⟩ := chanLoopW_shape hl
    rw [hl, ok_bind'] at hw
    have hnext : ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok p) m =
        .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
          (fun _ => .ok (qB114 N E C A T r bx tx)) := by
      obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
      have hn : SyncCut.threadsOf (dstFrameB N E C A T r bx tx m none).names = .ok 128 := rfl
      have hk : SyncCut.phaseOf (dstFrameB N E C A T r bx tx m none).names = .ok 0 := rfl
      have hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
          (Nested.resume (Cursor.start (wFrame r bx tx fr)
            (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [])
            (sync :: (bxRestW tx).drop 3 ++ ([] ++ [])))
          {dstFrameB N E C A T r bx tx m none with memory := m''} =
          .ok (.emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
            (fun _ => .ok (qB114 N E C A T r bx tx))) := by
        rw [Unroll.cutIn_resume _ _ _ _ (fun s ss h => by cases h; rfl)]
        show (Cursor.start {dstFrameB N E C A T r bx tx m none with memory := m''} ((bxRestW tx).drop 3 ++ ([] ++ []))
          []).resolveCut sync (genArgs N E C T r bx tx).worker.agent (genArgs N E C T r bx tx).signalRegion = _
        rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
          Cursor.resolveBlockBarrier_thread (threads := 128) (k := 0) hn hk]
        rfl
      rw [genK23_program plan env σ₀ hr hbx htx]
      show ((Unroll.walk _ _ _ _).run _ >>= fun fr => Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD
        .finish = _
      rw [hw]
      simp only [Walk.leaf, Unroll.check, hc]
      exact (congrArg (fun x => (Except.toOption x).getD Next.finish) hc).trans rfl
    rw [hnext] at hfin
    cases hfin

/-- Round 90H. **The run invariant of CTA `(r, bx)`**: once thread 0 has finished, every column
leader has run a segment, and row `bx - 1` of `channel_prefix_matrix` holds the int32 of the
inclusive channel prefixes at the initial memory `σ`. -/
def K23QDone (N C T : Nat) (σ : DistState) (r bx : Nat) (u : Config (Except String Cursor)) : Prop :=
  u.pc (genAgent r bx 0) = none →
    (∀ c, 0 < segN (genAgent r bx (32 * (c % 4))) u.history) ∧
    ∀ c < C, u.mem.cell (cpmA C r (bx - 1) c) =
      VeriTile.Triton.MemCell.of .int ((k23IChPrefix N C T σ r (bx - 1) c : Nat) : Int)

/-- CANDIDATE (round 90H). **One step keeps `K23QDone`.** If thread 0 had finished, the step is not
thread 0's, the leaders keep their segments, and the row does not change (`genK23_step_cpm`: only a
leader's first segment or thread 0's tail changes it). If the step finishes thread 0, it is
thread 0's `qB115` segment (`genK23_stageInv`; a start that runs does not finish,
`genK23Q_startB_noFin`; `qB114` goes on to the return), and `genK23Q_tail` and `genK23Q_leaders`
give the row and the leaders. -/
theorem genK23Q_done_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σ : DistState} (hR : K23Range N E A B σ) (hsh : K23QShfl N C T σ)
    {xs : Schedule} {u v : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs u)
    (st : step (genK23Launch plan env σ₀ N E C A T) u ch v)
    {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hU : K23QDone N C T σ r bx u) : K23QDone N C T σ r bx v := by
  obtain ⟨X, hX⟩ := step_hist st
  have hmono : ∀ a, segN a u.history ≤ segN a v.history := fun a => by rw [hX]; exact segN_le_append _ _ _
  intro hv
  by_cases hu : u.pc (genAgent r bx 0) = none
  · obtain ⟨hpos, hcell⟩ := hU hu
    refine ⟨fun c => lt_of_lt_of_le (hpos c) (hmono _), fun c hc => ?_⟩
    by_cases hne : v.mem.cell (cpmA C r (bx - 1) c) = u.mem.cell (cpmA C r (bx - 1) c)
    · rw [hne]; exact hcell c hc
    · obtain ⟨tx, -, rfl, ⟨pc, -, -, hz, he', hw⟩ | ⟨rfl, hT⟩⟩ :=
        genK23_step_cpm plan env σ₀ hN hS r0 st h1 hbx hc hne
      · obtain rfl := leader_eq he' hw
        have := hpos c
        omega
      · rw [hu] at hT; cases hT
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      by_cases ea : a = genAgent r bx 0
      · subst ea code
        simp only [Function.update_self] at hv
        rcases (genK23_stageInv plan env σ₀ hN hS hr h1 hbx (by norm_num) r0).pc _ atPC with
          ⟨pc0, e0, hs0, -⟩ | (e0 | e0) | (e0 | ⟨e0, -⟩)
        · injection e0 with e0
          subst e0
          rcases genK23_startB_next_any plan env σ₀ hN hS hr h1 hbx (by norm_num) hs0 u.mem with hf | hf
          · exact absurd hf (genK23Q_startB_noFin plan env σ₀ hN hS hr h1 hbx (by norm_num) hs0 success)
          · rw [hf] at hv; simp [Next.cursor] at hv
        · cases e0
        · cases e0
          rw [genK23_syncB114_return plan env σ₀ hr hbx (by norm_num) u.mem] at hv
          simp [Next.cursor] at hv
        · cases e0
        · cases e0
          obtain ⟨m, hm, hval, -⟩ := genK23Q_tail plan env σ₀ hN hS hP hNE hro hTC hR hsh r0 hr h1 hbx hb atPC
          obtain rfl : mem = m := Option.some.inj (success.symm.trans hm)
          exact ⟨fun c => lt_of_lt_of_le (genK23Q_leaders plan env σ₀ hN hS hP hNE hro hR r0 hr h1 hbx atPC c)
            (hmono _), hval⟩
      · simp only [Function.update_of_ne (Ne.symm ea)] at hv
        exact absurd hv hu
    | @fire a h tl k final values atPC owned events =>
      by_cases ea : a = genAgent r bx 0
      · subst ea
        simp at hv
      · simp only [Function.update_of_ne (Ne.symm ea)] at hv
        exact absurd hv hu
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
      simp at outstanding

/-- CANDIDATE (round 90H). **`K23QDone` holds in every run**: at the start thread 0 is at its start
cursor (89A's `genK23_start_ok`), so the invariant holds vacuously, and `genK23Q_done_step` keeps it. -/
theorem genK23Q_done (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σ : DistState} (hR : K23Range N E A B σ) (hsh : K23QShfl N C T σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b) :
    K23QDone N C T σ r bx f := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23QDone N C T σ r bx s → K23QDone N C T σ r bx f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      intro xs r0 h
      exact ih (xs ++ [_]) (k23Run_snoc r0 st)
        (genK23Q_done_step plan env σ₀ hN hS hP hNE hro hTC hR hsh r0 st hr h1 hbx hb h)
  obtain ⟨p, hst⟩ := genK23_start_ok plan env σ₀ hS hσ hr hbx (tx := 0) (by norm_num)
  exact H run [] (.nil _) (fun hn => by simp [Launch.initial, hst] at hn)

/-- CANDIDATE (round 90H). **`hch` (`K23IChanOut`) under `K23QShfl`**: every complete run of the generated
launch from `σ` ends in a memory meeting the generated G1 post `K23IChanPost`. Premises: the channel
count premise `K23QShfl` (DL-172 `SumUniform` plus the lane-sum assumption, see §1), the `is_token_in_rank` boolean cells `hb`, the size premises
`K23Sizes` and `hTC`, the launch state `hσ`, and `K23Plan`, `N ≤ E`, `K23Roster`, `K23Range`. -/
theorem genK23Q_chanOut (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σI : DistState} (hR : K23Range N E A B σI) (hsh : K23QShfl N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b) :
    K23IChanOut plan env σ₀ N E C A T σI := by
  intro sched f run hc s d c hs hd hcC
  have h := (genK23Q_done plan env σ₀ hS hσ hP hNE hro hTC hR hsh run (bx := d + 1) hs (by omega) (by omega)
    (hb s d hs hd) (hc.1 _)).2 c hcC
  simpa using h

/-- CANDIDATE (round 90H). **`k23Wrap_implementsAll_mapped` without `hch`**: the output premise `hch`
is discharged by `genK23Q_chanOut`. The other premises are those of `k23Wrap_implementsAll_mapped`
(`hros`, `hd`, `hf`, `hin`, `hout` stay open), with the premises of `genK23Q_chanOut`. -/
theorem genK23Q_implementsAll_mapped (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState} (hg : K23GridRank env N)
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    (hd : DRF (genK23Launch plan env σ₀ N E C A T) σI)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f)
    (hin : K23IInput N (k23ICount R) σI)
    (hout : K23ICta0Out plan env σ₀ N E C A T (k23ICount R) σI)
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    (hR : K23Range N E A B σI) (hsh : K23QShfl N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) :=
  k23Wrap_implementsAll_mapped plan env σ₀ R hC hg hros hd hf hin hout
    (genK23Q_chanOut plan env σ₀ hS hσ hP hNE hro hTC hR hsh hb)

/-! ## Axioms -/

#axiomsClean genK23Q_end_eq
#axiomsClean genK23Q_start_mono
#axiomsClean genK23Q_count_le
#axiomsClean genK23Q_prefix_le
#axiomsClean genK23Q_prefix_le_T
#axiomsClean genK23Q_count_le_T
#axiomsClean genK23Q_psum_cast
#axiomsClean genK23Q_foldT
#axiomsClean genK23Q_tailB_run0
#axiomsClean genK23Q_tailB_walk0
#axiomsClean genK23Q_tailB_seg0
#axiomsClean genK23Q_leaders
#axiomsClean genK23Q_tail
#axiomsClean genK23Q_startB_noFin
#axiomsClean genK23Q_done_step
#axiomsClean genK23Q_done
#axiomsClean genK23Q_chanOut
#axiomsClean genK23Q_implementsAll_mapped
#print axioms genK23Q_chanOut
#print axioms genK23Q_implementsAll_mapped

end VeriTile.Bench.DeepEP.GeneratedK23
