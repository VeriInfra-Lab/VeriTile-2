import bench.tilelang.deepep_v1.GeneratedK23Closed
import bench.tilelang.deepep_v1.GeneratedK23ChanB

/-! # #2597 K23, round 88: the `N = 2` witnesses on a boolean `is_token_in_rank`, and the `DD:114` leaf

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new.

**Witness memories.** The `N = 2` instances of rounds 31–33 and 86–87 start from `zeroMem` or
`oneMem`, whose `is_token_in_rank` cells are int, not bool (`zeroMem_itr_not_bool`,
`oneMem_itr_not_bool`), so on them every CTA `bx ≥ 1` thread with `T > 0` errors at the `DD:110`
read. The `_itr` twins below state the same conclusions from `itrBool zeroMem` and `itrBool oneMem`,
which keep every other cell and satisfy both input premises `hb` and `hx` of the `bx ≥ 1` walk
(`itrBool_hb`, `itrBool_zeroMem_hx`, `itrBool_oneMem_hx`). Their originals are unchanged.

**The `DD:114` leaf.** `genK23_startB_next`: the leaf check of the `bx ≥ 1` start walk passes,
and the thread's next event is the `T.sync_threads()` arrival `SyncCut.half ⟨r, [bx]⟩ 128 0`, with
continuation `qB114`. `genK23_syncB114_return`: from `qB114` the next event is the return
`SyncCut.half ⟨r, [bx]⟩ 128 1`, with continuation `qB115`, before the `DD:115`–`DD:117` tail.
`genK23_finishB`: from `qB115` the thread's next step is `.finish`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Witness memories -/

theorem itr_ne_col {a : Addr} (h : a.region ∈ k23ColRegions) : a.region ≠ ⟨"is_token_in_rank"⟩ := by
  intro he; rw [he] at h; simp [k23ColRegions] at h

theorem itr_ne_nt {a : Addr} (h : ¬ NotNT a) : a.region ≠ ⟨"is_token_in_rank"⟩ := by
  intro he; exact h (.inr (by rw [he]; simp [k23NT]))

/-- Round 88. `itrBool zeroMem` satisfies the exchange premise `hx`. -/
theorem itrBool_zeroMem_hx (r bx tx : Nat) :
    ∀ k, ∃ z, ((itrBool zeroMem).cell (exA r bx tx k)).readAs .int = some z :=
  fun k => ⟨0, by rw [itrBool_ne _ (by simp [exA])]; simp [zeroMem]⟩

/-- Round 88. The stored value of a global cell is the same at `itrBool σ` and at `σ`: its
`num_tokens_*` source cell is not an `is_token_in_rank` cell. -/
theorem k23SV_itrBool (N E : Nat) (σ : DistState) {q : Addr} {t : Nat} (hq : q.space = .global t) :
    k23SV N E (itrBool σ) q = k23SV N E σ q := by
  simp only [k23SV, k23SrcAddr, hq]
  split <;> rw [itrBool_ne _ (by simp)]

/-- CANDIDATE (round 88). **The int32 range holds of `itrBool oneMem` at `N = 2`** with `B = 1`. -/
theorem k23N2_itrOneRange : K23Range 2 2 1 1 (itrBool oneMem) := by
  have hc : ∀ p, p.region ≠ ⟨"is_token_in_rank"⟩ → ((itrBool oneMem).cell p).readAs .int = some (1 : Int) :=
    fun p hp => by rw [itrBool_ne _ hp]; simp [oneMem]
  have h1 : nw 1 = 1 := by decide
  exact ⟨fun _ _ q _ _ hq => ⟨1, hc q (itr_ne_col (k23Col_region hq)), by rw [h1]; norm_num, by rw [h1]; norm_num⟩,
    fun q hq => ⟨1, hc q (itr_ne_nt hq), by rw [h1]; norm_num, by rw [h1]; norm_num⟩, by norm_num, by norm_num⟩

/-- CANDIDATE (round 88). **The int32 range holds of `itrBool zeroMem` at `N = 2`** with `B = 0`. -/
theorem k23N2_itrZeroRange : K23Range 2 2 1 0 (itrBool zeroMem) := by
  have hc : ∀ p, p.region ≠ ⟨"is_token_in_rank"⟩ → ((itrBool zeroMem).cell p).readAs .int = some (0 : Int) :=
    fun p hp => by rw [itrBool_ne _ hp]; simp [zeroMem]
  have h0 : nw 0 = 0 := by decide
  exact ⟨fun _ _ q _ _ hq => ⟨0, hc q (itr_ne_col (k23Col_region hq)), by rw [h0]; norm_num, by rw [h0]; norm_num⟩,
    fun q hq => ⟨0, hc q (itr_ne_nt hq), by rw [h0]; norm_num, by rw [h0]; norm_num⟩, by norm_num, by norm_num⟩

/-- Round 88. `K23NTZ` and `K23ColZ 2 2` hold of `itrBool zeroMem`. -/
theorem k23N2_itrZeroIn : K23NTZ (itrBool zeroMem) ∧ K23ColZ 2 2 (itrBool zeroMem) :=
  ⟨fun q hq => by rw [itrBool_ne _ (itr_ne_nt hq)]; rfl,
   fun _ _ q _ _ hq => ⟨0, by rw [itrBool_ne _ (itr_ne_col (k23Col_region hq))]; simp [zeroMem], by decide⟩⟩

theorem k23N2_hN : (2 : Nat) < int32Limit := by norm_num [int32Limit]

theorem k23N2_sizes : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]

/-! ## The `_itr` twins of the `N = 2` instances -/

/-- CANDIDATE (round 88). **`genK23_N2_runInv_closed` on `itrBool zeroMem`** (twin; the original,
on `zeroMem`, is unchanged). -/
theorem genK23_N2_runInv_itr (e : Dist.Launch Unit) (σ₀ : DistState) :
    (∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool zeroMem)) sched c → K23G4 2 2 1 r tx c.mem) ∧
    (∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (itrBool zeroMem)) ∧
    (∀ r tx, K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (itrBool zeroMem)) :=
  ⟨genK23_hG_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) k23N2_itrZeroRange,
   fun _ _ hr htx => genK23_segCol_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num)
     k23N2_itrZeroRange hr htx,
   genK23_grpColR_zero_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) (by norm_num)
     k23N2_itrZeroIn.1 k23N2_itrZeroIn.2⟩

/-- CANDIDATE (round 88). **`genK23_cta0_rosters_N2D_closed` on `itrBool zeroMem`** (twin). -/
theorem genK23_cta0_rosters_N2D_itr (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool zeroMem)) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) k23N2_itrZeroRange run

/-- CANDIDATE (round 88). **`genK23_hSeg_N2_closed` on `itrBool zeroMem`** (twin). -/
theorem genK23_hSeg_N2_itr (e : Dist.Launch Unit) (σ₀ : DistState) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool zeroMem)) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 2 2 r tx → K23SegPre 2 2 1 r tx y c.mem :=
  genK23_hSeg_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) k23N2_itrZeroRange

/-- CANDIDATE (round 88). **`genK23_h107_N2_closed` on `itrBool zeroMem`** (twin). -/
theorem genK23_h107_N2_itr (e : Dist.Launch Unit) (σ₀ : DistState) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool zeroMem)) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 2 2 r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 2 2 r tx →
      K23SumsInt 2 2 1 r tx c.mem :=
  genK23_h107_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) k23N2_itrZeroRange

/-- CANDIDATE (round 88). **`genK23_N2_runInvOne_closed` on `itrBool oneMem`** (twin; the original,
on `oneMem`, is unchanged). -/
theorem genK23_N2_runInvOne_itr (e : Dist.Launch Unit) (σ₀ : DistState) :
    (∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched c → K23G4 2 2 1 r tx c.mem) ∧
    (∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (itrBool oneMem)) ∧
    (∀ r tx, K23GrpColR 2 2 r tx (k23SV 2 2 (itrBool oneMem)) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (itrBool oneMem)) ∧
    (∀ sched (f : Config (Except String Cursor)), Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f →
      RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1)) :=
  ⟨genK23_hG_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) k23N2_itrOneRange,
   fun _ _ hr htx => genK23_segCol_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num)
     k23N2_itrOneRange hr htx,
   genK23_grpColR_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) k23N2_itrOneRange,
   fun _ _ run => genK23_cta0_rosters_range_closed _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num)
     (k23N2_roster_sat e σ₀) k23N2_itrOneRange run⟩

/-- CANDIDATE (round 88). **`genK23_order70_postStore_N2_closedF` on `itrBool oneMem`** (twin): the
post-store frame at the `N = 2` witness, no premise left; the stored values are the int32 `1`. -/
theorem genK23_order70_postStore_N2_itr (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post)
    {r' tx' : Nat} (hr' : r' < 2) (htx' : tx' < 128)
    (hpre : K23Pre87 2 2 r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < 2 / 2 → ∀ j < 2, f.mem.cell (pebAddr 2 2 r' tx' j) = .of .int (1 : Int)) ∧
    (tx' = r' → ∀ j < 2, f.mem.cell (prbAddr 2 r' tx' j) = .of .int (1 : Int)) := by
  obtain ⟨h1, h2⟩ := genK23_order70_postStore_closedF _ _ σ₀ k23N2_hN k23N2_sizes
    (k23Plan_sat 2 1 1) (by norm_num) (k23N2_roster_sat e σ₀) k23N2_itrOneRange run hr tr hr' htx' hpre
  exact ⟨fun hlt j hj => (h1 hlt (by omega) j hj).trans
      ((k23SV_itrBool 2 2 oneMem (t := r') rfl).trans (k23N2_oneRange.2 _)),
    fun ht j hj => (h2 ht j hj).trans ((k23SV_itrBool 2 2 oneMem (t := r') rfl).trans (k23N2_oneRange.2 _))⟩

/-! ## The `DD:114` leaf of a CTA `bx ≥ 1` thread -/

/-- Round 88. The cursor after the `DD:114` arrival of thread `tx` of CTA `bx`: the barrier phase
is `1`, and `DD:114` stays at the head for its return. Its names are those of `dstFrameB`, which do
not depend on the memory. -/
def qB114 (N E C A T r bx tx : Nat) : Cursor :=
  (Cursor.start (dstFrameB N E C A T r bx tx (.single default) none) ((bxRestW tx).drop 3) []).barrierNext sync 0

/-- Round 88. The cursor after the `DD:114` return, before the `DD:115`–`DD:117` tail. -/
def qB115 (N E C A T r bx tx : Nat) : Cursor :=
  (⟨(qB114 N E C A T r bx tx).names, (qB114 N E C A T r bx tx).fixed, (qB114 N E C A T r bx tx).floats,
    (bxRestW tx).drop 3, [], none, none⟩ : Cursor).barrierNext sync 1

/-- CANDIDATE (round 88). **The `DD:114` leaf check passes, and the next event is the arrival**:
under the premises of `genK23_startB_walkChan`, a CTA `bx ≥ 1` thread's first step runs to the
`DD:114` leaf, the leaf's cut resolves, and its next event is the `T.sync_threads()` arrival
`SyncCut.half ⟨r, [bx]⟩ 128 0`, with continuation `qB114`. -/
theorem genK23_startB_next (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σ : DistState}
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok p) σ =
      .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (qB114 N E C A T r bx tx)) := by
  obtain ⟨m', hw⟩ := genK23_startB_walkChan plan env σ₀ hN hS hTC hr h1 hbx htx hs hb hx
  obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
  have hn : SyncCut.threadsOf (dstFrameB N E C A T r bx tx σ none).names = .ok 128 := rfl
  have hk : SyncCut.phaseOf (dstFrameB N E C A T r bx tx σ none).names = .ok 0 := rfl
  have hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (Nested.resume (Cursor.start (wFrame r bx tx fr)
        (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [])
        (sync :: (bxRestW tx).drop 3 ++ ([] ++ [])))
      {dstFrameB N E C A T r bx tx σ none with memory := m'} =
      .ok (.emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (qB114 N E C A T r bx tx))) := by
    rw [Unroll.cutIn_resume _ _ _ _ (fun s ss h => by cases h; rfl)]
    show (Cursor.start {dstFrameB N E C A T r bx tx σ none with memory := m'} ((bxRestW tx).drop 3 ++ ([] ++ []))
      []).resolveCut sync (genArgs N E C T r bx tx).worker.agent (genArgs N E C T r bx tx).signalRegion = _
    rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
      Cursor.resolveBlockBarrier_thread (threads := 128) (k := 0) hn hk]
    rfl
  rw [genK23_program plan env σ₀ hr hbx htx]
  show ((Unroll.walk _ _ _ _).run _ >>= fun fr => Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD .finish = _
  rw [hw]
  simp only [Walk.leaf, Unroll.check, hc]
  exact (congrArg (fun x => (Except.toOption x).getD Next.finish) hc).trans rfl

/-- CANDIDATE (round 88). **The `DD:114` return**: from `qB114` the next event is the wait
`SyncCut.half ⟨r, [bx]⟩ 128 1`, with continuation `qB115`, before the `DD:115`–`DD:117` tail. -/
theorem genK23_syncB114_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok (qB114 N E C A T r bx tx)) σ =
      .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1, .noValue⟩ []
        (fun _ => .ok (qB115 N E C A T r bx tx)) := by
  rw [genK23_program plan env σ₀ hr hbx htx,
    (program_eq_hides _ _ _ (rfl : hidesL (qB114 N E C A T r bx tx).signals Bool.false
      (qB114 N E C A T r bx tx).todo = Bool.false)).2 σ,
    next_at_site (rest := (bxRestW tx).drop 3) σ
      (rfl : (qB114 N E C A T r bx tx).todo = sync :: (bxRestW tx).drop 3) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread (threads := 128) (k := 1) ?hn ?hk]
  · rfl
  · rfl
  · rfl

/-- CANDIDATE (round 88). **After the `DD:114` return the thread's next step is `.finish`**: the
`DD:115`–`DD:117` tail has no site. This is the program's next step only; whether the tail's
local segment runs without error is not stated here. -/
theorem genK23_finishB (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok (qB115 N E C A T r bx tx)) σ =
      .finish := by
  rw [genK23_program plan env σ₀ hr hbx htx,
    (program_eq_hides _ _ _ (rfl : hidesL (qB115 N E C A T r bx tx).signals Bool.false
      (qB115 N E C A T r bx tx).todo = Bool.false)).2 σ]
  show ((Nested.walk _ _ (qB115 N E C A T r bx tx) _).run _ >>= fun fr =>
    (Nested.resume (qB115 N E C A T r bx tx) fr.2).cutAfter _ _ fr.1).toOption.getD .finish = .finish
  unfold Nested.walk
  rw [if_neg (by
    rw [show Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx tx).signals) (qB115 N E C A T r bx tx).code =
      Bool.false from rfl]
    decide)]
  simp only [Nested.flat]
  cases (Cursor.checkedEffect _ _ _ _).run _ <;> rfl

open private binary from VeriTile.TileLang.DSL.Expr in
/-- Round 88. The `DD:115` guard `tx == 0` is false for a thread with `tx ≠ 0`. -/
theorem eval_tx0_false {f : Expr.Frame} {tx : Nat} (htx : tx ≠ 0)
    (h : f.names.lookup `tx = some (.integer tx)) :
    Expr.eval f (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.false) := by
  have e : Expr.eval f (.binary .eq (.ident `tx) (.integer 0)) =
      binary f.floats .eq (.integer (tx : Int)) (.integer 0) := by
    simp [Expr.eval, h]
  have e2 : ∀ (fl : Option Expr.Floats) (a : Int),
      binary fl .eq (.integer a) (.integer 0) = .ok (.boolean (a == 0)) := fun _ _ => rfl
  rw [e, e2]
  have : ((tx : Int) == 0) = Bool.false := by simpa using htx
  rw [this]

/-- CANDIDATE (round 88). **The `DD:115`–`DD:117` tail runs for `tx ≠ 0`**: the guard `tx == 0` is
false, so the tail leaves the frame unchanged. -/
theorem tailB_run_ne {ctx : Worker} {lib : Ops.Library} {f : Expr.Frame} {tx tx' : Nat} (htx : tx ≠ 0)
    (h : f.names.lookup `tx = some (.integer tx)) :
    (stmtsFx ctx ((bxRestW tx').drop 3) lib).run f = .ok f := by
  obtain ⟨y, hy⟩ : ∃ y, (bxRestW tx').drop 3 = [.branch (.binary .eq (.ident `tx) (.integer 0)) y []] := ⟨_, rfl⟩
  rw [hy, stmts_single, branch_run (eval_tx0_false htx h)]
  rfl

/-- CANDIDATE (round 88). **The walk from `qB115` for `tx ≠ 0`**: the local tail runs without error
and the walk ends with nothing left. -/
theorem genK23_tailB_walk_ne {N E C A T r bx tx : Nat} {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} (htx : tx ≠ 0) (σ : DistState) :
    (Nested.walk ctx layout (qB115 N E C A T r bx tx) lib).run ((qB115 N E C A T r bx tx).frame σ) =
      .ok ((qB115 N E C A T r bx tx).frame σ, []) := by
  have hrun := tailB_run_ne (ctx := ctx) (lib := lib) (f := (qB115 N E C A T r bx tx).frame σ) (tx' := tx) htx rfl
  have hn : Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx tx).signals) (qB115 N E C A T r bx tx).code =
      Bool.false := rfl
  unfold Nested.walk
  rw [if_neg (by rw [hn]; decide)]
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
  simp only [bind, Except.bind]
  simp only [show (qB115 N E C A T r bx tx).pending = none from rfl]
  rw [show (qB115 N E C A T r bx tx).code = (bxRestW tx).drop 3 from rfl, hrun]
  rfl

/-- Round 88. The own events of a CTA `bx ≥ 1` thread: the two `DD:114` halves. -/
def k23SegB (r bx tx : Nat) : Trace :=
  [(genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0), (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1)]

/-- CANDIDATE (round 88). **The uniform walk of a CTA `bx ≥ 1` thread to `.finish`**: from its start,
at every memory satisfying the two input premises `hb` and `hx` of `genK23_startB_walkChan` at its
first step, the thread emits `k23SegB r bx tx` and then finishes. Because it ends in `.finish`, it
walks `k23SegB r bx tx ++ z` for every `z`. -/
theorem genK23_uwalkB (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx)
      (fun σ => (∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b) ∧
        ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
      (.ok p) (k23SegB r bx tx ++ z) := by
  simp only [k23SegB, List.cons_append, List.nil_append]
  have e1 := fun (σ : DistState) (hσ : (∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b) ∧
      ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) =>
    genK23_startB_next plan env σ₀ hN hS hTC hr h1 hbx htx hs hσ.1 hσ.2
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, e1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (e1 σ hσ)
  have e2 := fun σ' => genK23_syncB114_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx htx σ'
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, e2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => ?_)
  cases hn.symm.trans (e2 σ')
  exact .stop fun σ'' _ => genK23_finishB plan env σ₀ hr hbx htx σ''

/-! ## Round 88 (review note on round 87): `hb` and `hx` on the launch's initial memory -/

/-- CANDIDATE (round 88). **`genK23_uwalkB` with `hb` and `hx` on the initial memory `σI`**: the two
input conditions are stated on `σI`, and the walk's memory condition is only that the thread's
`is_token_in_rank` column `bx - 1` and its exchange cells still hold their `σI` contents. That
frame condition is the remaining obligation (no K23 statement writes these cells; a run-level
frame lemma for them, like `genK23_nt_frameS` for `num_tokens_*`, is not proved). -/
theorem genK23_uwalkB_init (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σI : DistState}
    (hb : ∀ j < T, ∃ b, (σI.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx)
      (fun σ => (∀ j < T, σ.cell (itrAddr N r j (bx - 1)) = σI.cell (itrAddr N r j (bx - 1))) ∧
        ∀ k, σ.cell (exA r bx tx k) = σI.cell (exA r bx tx k))
      (.ok p) (k23SegB r bx tx ++ z) := by
  simp only [k23SegB, List.cons_append, List.nil_append]
  have e1 := fun (σ : DistState) (hσ : (∀ j < T, σ.cell (itrAddr N r j (bx - 1)) = σI.cell (itrAddr N r j (bx - 1))) ∧
      ∀ k, σ.cell (exA r bx tx k) = σI.cell (exA r bx tx k)) =>
    genK23_startB_next plan env σ₀ hN hS hTC hr h1 hbx htx hs (σ := σ)
      (fun j hj => by rw [hσ.1 j hj]; exact hb j hj) (fun k => by rw [hσ.2 k]; exact hx k)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, e1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (e1 σ hσ)
  have e2 := fun σ' => genK23_syncB114_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx htx σ'
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, e2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => ?_)
  cases hn.symm.trans (e2 σ')
  exact .stop fun σ'' _ => genK23_finishB plan env σ₀ hr hbx htx σ''

/-- CANDIDATE (round 88). **`genK23_uwalkB_init` at the `N = 2` witness**, with `σI = itrBool oneMem`:
no input premise left; the start premise `hs` stays. -/
theorem genK23_uwalkB_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {r bx tx : Nat} (hr : r < 2)
    (h1 : 1 ≤ bx) (hbx : bx < 2 + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).start (genAgent r bx tx) = some (.ok p)) (z : Trace) :
    UWalk (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (genAgent r bx tx)
      (fun σ => (∀ j < 1, σ.cell (itrAddr 2 r j (bx - 1)) = (itrBool oneMem).cell (itrAddr 2 r j (bx - 1))) ∧
        ∀ k, σ.cell (exA r bx tx k) = (itrBool oneMem).cell (exA r bx tx k))
      (.ok p) (k23SegB r bx tx ++ z) :=
  genK23_uwalkB_init _ _ σ₀ k23N2_hN k23N2_sizes (by norm_num) hr h1 hbx htx hs
    (itrBool_hb _ _ _ _ _) (itrBool_oneMem_hx _ _ _) z

/-- CANDIDATE (round 88, review note on round 87). **The stored values at `itrBool oneMem`**: every
global cell's stored value is the int32 `1`, as at `oneMem`. -/
theorem k23N2_itrOneSV {q : Addr} {t : Nat} (hq : q.space = .global t) :
    k23SV 2 2 (itrBool oneMem) q = .of .int (1 : Int) :=
  (k23SV_itrBool 2 2 oneMem hq).trans (k23N2_oneRange.2 q)

/-! ## The `N = 2` instances of the `bx ≥ 1` walk, on `itrBool oneMem` -/

/-- CANDIDATE (round 88). **`genK23_startB_walkChan` at the `N = 2` witness from `itrBool oneMem`**:
no state premise left; the start premise `hs` stays (the start is the launch's). -/
theorem genK23_startB_walkChan_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {r bx tx : Nat} (hr : r < 2)
    (h1 : 1 ≤ bx) (hbx : bx < 2 + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).start (genAgent r bx tx) = some (.ok p)) :
    ∃ m', (Unroll.walk (genArgs 2 2 1 1 r bx tx).worker (genArgs 2 2 1 1 r bx tx).signalRegion p
      (genLib k23N2Plan 2 2 1 1 r bx tx)).run (p.frame (itrBool oneMem)) =
      (Walk.leaf (Unroll.check (genArgs 2 2 1 1 r bx tx).worker (genArgs 2 2 1 1 r bx tx).signalRegion p
          (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))) (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))).run
        {dstFrameB 2 2 1 1 1 r bx tx (itrBool oneMem) none with memory := m'} :=
  genK23_startB_walkChan _ _ σ₀ k23N2_hN k23N2_sizes (by norm_num) hr h1 hbx htx hs
    (itrBool_hb _ _ _ _ _) (itrBool_oneMem_hx _ _ _)

/-- CANDIDATE (round 88). **`genK23_startB_next` at the `N = 2` witness from `itrBool oneMem`**. -/
theorem genK23_startB_next_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {r bx tx : Nat} (hr : r < 2)
    (h1 : 1 ≤ bx) (hbx : bx < 2 + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).start (genAgent r bx tx) = some (.ok p)) :
    ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).program (genAgent r bx tx)).next (.ok p) (itrBool oneMem) =
      .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (qB114 2 2 1 1 1 r bx tx)) :=
  genK23_startB_next _ _ σ₀ k23N2_hN k23N2_sizes (by norm_num) hr h1 hbx htx hs
    (itrBool_hb _ _ _ _ _) (itrBool_oneMem_hx _ _ _)

#axiomsClean itr_ne_col
#axiomsClean itr_ne_nt
#axiomsClean itrBool_zeroMem_hx
#axiomsClean k23SV_itrBool
#axiomsClean k23N2_itrOneRange
#axiomsClean k23N2_itrZeroRange
#axiomsClean k23N2_itrZeroIn
#axiomsClean genK23_N2_runInv_itr
#axiomsClean genK23_cta0_rosters_N2D_itr
#axiomsClean genK23_hSeg_N2_itr
#axiomsClean genK23_h107_N2_itr
#axiomsClean genK23_N2_runInvOne_itr
#axiomsClean genK23_order70_postStore_N2_itr
#axiomsClean genK23_startB_next
#axiomsClean genK23_syncB114_return
#axiomsClean genK23_finishB
#axiomsClean genK23_uwalkB
#axiomsClean eval_tx0_false
#axiomsClean tailB_run_ne
#axiomsClean genK23_tailB_walk_ne
#axiomsClean genK23_uwalkB_init
#axiomsClean genK23_uwalkB_N2
#axiomsClean k23N2_itrOneSV
#axiomsClean genK23_startB_walkChan_N2
#axiomsClean genK23_startB_next_N2
#print axioms genK23_N2_runInvOne_itr
#print axioms genK23_order70_postStore_N2_itr
#print axioms genK23_startB_next
#print axioms genK23_syncB114_return
#print axioms genK23_finishB
#print axioms genK23_uwalkB
#print axioms genK23_uwalkB_init

end VeriTile.Bench.DeepEP.GeneratedK23
