import bench.tilelang.deepep_v1.GeneratedK23Sim2
import bench.tilelang.deepep_v1.GeneratedK23TailDrf9

/-! # #2597 K23 round 93E: the pinned walk, the step-(b) run invariant and step (d) of `hout`

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new, and every name
starts with `k23S3`, `K23S3` or `genK23S3`. It imports round 92E (`GeneratedK23Sim2`) and round 98B
(`GeneratedK23TailDrf9`, merged from the 89B branch).

**§1–§2. The pinned walk.** `K23PosQ` and `K23PhQ` say what a reachable cursor may be, as a
disjunction, so neither says which cursor a thread is at. `genK23S3_walk` is a copy of the `tx < N`
branch of `genK23_uwalk5Ph` with the clause `K23S3PinF`: at walked rest `|DD:87 …| + 1` the cursor
is the one after the patched `74` return (`K23ArrHyp`), at rest `|DD:99 …| + 1` the one after the
`DD:87` return (`K23P87`), and a cursor that finishes is below the latter, the `DD:72` load error,
or the start. From the own trace: `genK23S3_arrAt` (`|k23Own3|` entries, ready, gives `K23ArrHyp`)
and `genK23S3_p87At` (`|k23Own4|` entries gives `K23P87`).

**§3–§4. Step (b).** `genK23S3_ex`: in every run from the int32 range holding the counts `n`, once
thread `(d, 0, d)` has left `K23Pre87`, the diagonal column `d` of rank `d` holds the exact sums
`∑ s' ≤ j, n s' d`. The hard case of 92E (a thread leaving `K23Pre87` with no column write) is the
segment at `|k23Own3|` own entries, which runs at `K23ArrHyp` by the pin, so
`genK23S2_seg75_diag` applies whether or not it writes. No group writes the column later: the only
`per_rank_buffer` store of a CTA 0 thread is its `DD:66` store (`k23S3_own5_prb`), already in the
trace (`genK23_order70F`), and a prefix of `k23Own5` holds one (`k23S3_prb_le1`).

**§5.** `k23S3_shfl_store`: `k23S2_shfl_store` with `hT` derived from `K23Sizes` (a channel count is
at most `T`).

**§6. Step (d).** `genK23S3_none`/`genK23S3_complete`: a finished CTA 0 thread `tx < N` has more
than `|k23Own4|` own entries (it ran its `DD:91`–`DD:97` segment), or it finished at an error start
(no own entries) or at the `DD:72` load error (`|k23Own3| - 2` entries). The two early finishes are
not excluded here; see the hand-back.

Not done: step (c) (the frame after the copy) and the post itself.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The pinned walk

`K23PosQ` and `K23PhQ` say what a reachable cursor may be, as a disjunction; neither says which
cursor sits at a given depth of the walk. The pin does: at walked rest length `|DD:87 …| + 1` the
cursor is the one after the patched `74` return (`K23ArrHyp`), and at rest length `|DD:99 …| + 1`
it is the one after the `DD:87` return (`K23P87`). -/

/-- The pin of the walk at the two phase cursors. -/
def K23S3Pin (N E C A r tx : Nat) (w : Trace) (pc : Except String Cursor) : Prop :=
  (w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 → ∃ p, pc = .ok p ∧ K23ArrHyp N E A r tx p) ∧
  (w.length = (k23Seg99 N r tx).length + 1 → ∃ q, pc = .ok q ∧ K23P87 N C r tx q)

theorem k23S3_pinV {N E C A r tx : Nat} {w : Trace} {pc : Except String Cursor}
    (h : (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 < w.length) : K23S3Pin N E C A r tx w pc :=
  ⟨fun e => absurd e (by omega), fun e => absurd e (by simp only [List.length_append] at h; omega)⟩

theorem k23S3_pinM {N E C A r tx : Nat} {w : Trace} {pc : Except String Cursor}
    (h1 : w.length ≠ (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1) (h2 : w.length ≠ (k23Seg99 N r tx).length + 1) :
    K23S3Pin N E C A r tx w pc :=
  ⟨fun e => absurd e h1, fun e => absurd e h2⟩

theorem k23S3_pinS {N E C A r tx : Nat} {w : Trace} {pc : Except String Cursor}
    (h : w.length < (k23Seg99 N r tx).length + 1) : K23S3Pin N E C A r tx w pc :=
  ⟨fun e => absurd e (by simp only [List.length_append] at e; omega), fun e => absurd e (by omega)⟩

/-- The finish clause: a cursor of the walk that finishes under `G` is below the cursor after the
`DD:87` return, the `DD:72` load error (rest `|DD:87 …| + 3`), or an error cursor. -/
def K23S3Fin (l : Dist.Launch (Except String Cursor)) (G : DistState → Prop) (N E r tx : Nat) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  ∀ σ, G σ → (l.program (genAgent r 0 tx)).next pc σ = .finish →
    w.length < (k23Seg99 N r tx).length + 1 ∨ w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 3 ∨
      (k23Own5 N E r tx).length + 1 ≤ w.length

/-- The pin with the finish clause. -/
def K23S3PinF (l : Dist.Launch (Except String Cursor)) (G : DistState → Prop) (N E C A r tx : Nat) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  K23S3Pin N E C A r tx w pc ∧ K23S3Fin l G N E r tx w pc

/-- A step of the walk gets the finish clause from its emitted group. -/
theorem k23S3_cons {l : Dist.Launch (Except String Cursor)} {G : DistState → Prop} {N E C A r tx : Nat}
    {pc : Except String Cursor} {y : Agent × Event} {tr : Trace} (hq : K23S3Pin N E C A r tx (y :: tr) pc)
    (hni : ∀ t, y.2 ≠ .initiate t)
    (h : ∀ σ, G σ → ∃ e k, (l.program (genAgent r 0 tx)).next pc σ = .emitGroup e [] k ∧ e.actor = genAgent r 0 tx ∧
      (e.actor, e.event) = y)
    (tail : ∀ σ e k vs, G σ → (l.program (genAgent r 0 tx)).next pc σ = .emitGroup e [] k →
      UWalkQ l (genAgent r 0 tx) G (K23S3PinF l G N E C A r tx) (k vs) tr) :
    UWalkQ l (genAgent r 0 tx) G (K23S3PinF l G N E C A r tx) pc (y :: tr) :=
  .cons ⟨hq, fun σ hG hn => by obtain ⟨e, k, he, -⟩ := h σ hG; rw [he] at hn; cases hn⟩ hni h tail

theorem k23S3_pinFS {l : Dist.Launch (Except String Cursor)} {G : DistState → Prop} {N E C A r tx : Nat}
    {w : Trace} {pc : Except String Cursor}
    (h : w.length < (k23Seg99 N r tx).length + 1) : K23S3PinF l G N E C A r tx w pc :=
  ⟨k23S3_pinS h, fun _ _ _ => .inl h⟩

/-- A walk keeps its structure under any cursor clause that holds at every rest no longer than the
walked trace. -/
theorem k23S3_wle {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q Q' : Trace → P → Prop}
    {pc : P} {tr : Trace} (w : UWalkQ l a G Q pc tr)
    (h : ∀ w' pc', w'.length ≤ tr.length → Q' w' pc') : UWalkQ l a G Q' pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | @cons pc y tr _ hni hh _ ih =>
    exact .cons (h _ _ le_rfl) hni hh (fun σ e k vs hG hn =>
      ih σ e k vs hG hn (fun w' pc' hl => h w' pc' (by simp only [List.length_cons]; omega)))
  | stop _ hf => exact .stop (h _ _ le_rfl) hf

/-- A walk with the clause at its head and below it. -/
theorem k23S3_whead {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q Q' : Trace → P → Prop}
    {pc : P} {tr : Trace} (w : UWalkQ l a G Q pc tr) (hq : Q' tr pc)
    (h : ∀ w' pc', w'.length < tr.length → Q' w' pc') : UWalkQ l a G Q' pc tr := by
  cases w with
  | nil pc => exact .nil pc
  | cons _ hni hh tail =>
    exact .cons hq hni hh (fun σ e k vs hG hn =>
      k23S3_wle (tail σ e k vs hG hn) (fun w' pc' hl => h w' pc' (by simp only [List.length_cons]; omega)))
  | stop _ hf => exact .stop hq hf

theorem genK23S3_uwalk_iters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (htl : (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 < tl.length)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine k23S3_cons (k23S3_pinV (by simp only [List.map_cons, List.cons_append, List.length_cons,
      List.length_append, List.length_map, List.append_eq] at htl ⊢; omega)) (fun _ h => by cases h) (fun σ₁ hG => ?_)
      (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23S3_uwalk_iters plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 htl hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

macro "k23pv" : tactic => `(tactic| (apply k23S3_pinV; simp only [List.cons_append, List.length_cons,
  List.length_append, List.length_map, List.length_tail, List.length_range, List.nil_append, List.append_eq,
  List.length_singleton, List.length_nil] at *; omega))

theorem genK23S3_uwalk_lt_tl (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (htl : (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 < tl.length)
    (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine k23S3_cons (by k23pv) (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine k23S3_cons (by k23pv) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  have htl' : (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 <
      ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl).length := by
    simp only [List.length_cons]; omega
  refine genK23S3_uwalk_iters plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 htl' (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23S3_uwalk87 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  have hl2 : (k23Seg87 r tx).length = 2 := rfl
  refine k23S3_cons ⟨fun _ => ⟨p, rfl, htodo, hsig, hpend, hterm, hL, hi, hph⟩, fun e => absurd e (by
      simp only [List.length_append, hl2, List.append_eq, List.length_cons, List.singleton_append,
        List.cons_append] at htl ⊢; omega)⟩
    (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact k23S3_cons (k23S3_pinM (by simp only [k23Seg87, List.cons_append, List.nil_append, List.length_cons,
      List.length_append, List.append_eq, List.length_nil] at htl ⊢; omega) (by
      simp only [k23Seg87, List.cons_append, List.nil_append, List.length_cons, List.append_eq,
        List.length_append, List.length_nil] at htl ⊢; omega))
    (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

/-- The walk from the cursor after the `DD:87` return, pinned at its head (`K23P87`). -/
theorem genK23S3_uwalk99 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx) (.ok q)
      (k23Seg99 N r tx ++ [z0]) := by
  have hfin : ∀ σ, ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok q) σ ≠ .finish := by
    intro σ hn
    by_cases hlt : tx < N
    · rw [genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL] at hn; cases hn
    · rw [genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL] at hn
      cases hn
  exact k23S3_whead (genK23_uwalk99Ph (E := E) (A := A) (T := T) plan env σ₀ hr htx hP (G := G) q htodo hsig hpend hterm hL hsph
      [z0] rfl)
    ⟨⟨fun e => absurd e (by
        have h2 : (k23Seg87 r tx).length = 2 := rfl
        simp only [List.length_append, List.length_singleton, List.append_eq, h2]; omega),
      fun _ => ⟨q, rfl, htodo, hsig, hpend, hterm, hL, hsph⟩⟩, fun σ _ hn => absurd hn (hfin σ)⟩
    (fun w pc h => k23S3_pinFS (by simp only [List.length_append, List.length_singleton] at h; omega))

theorem genK23S3_uwalk71_lt5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine k23S3_cons (by k23pv) (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop ⟨by k23pv, fun _ _ _ => .inr (.inl (by simp only [List.length_append, List.length_cons,
      List.length_singleton, List.nil_append, List.cons_append, List.append_eq, List.length_nil]; omega))⟩
      fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine k23S3_cons (by k23pv) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact k23S3_cons (by k23pv) (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23S3_uwalk87 plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23S3_uwalk99 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl z0) (by simp))

/-- CANDIDATE. **The pinned walk** of a CTA 0 thread `tx < N`: every start walks `k23Own5 ++ [z0]`
under `K23G4`, and the cursor at walked rest `|DD:87 …| + 1` is the cursor after the patched `74`
return, the cursor at rest `|DD:99 …| + 1` the cursor after the `DD:87` return. -/
theorem genK23S3_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hlt : tx < N) (hNE : N ≤ E) (z0 : Agent × Event) :
    ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
        (K23S3PinF (genK23Launch plan env σ₀ N E C A T) (K23G4 N E A r tx) N E C A r tx) pc (k23Own5 N E r tx ++ [z0]) := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  have hN : N < 2^31 := by have := hS.2.1; omega
  have hL : (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 <
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))).length := by
    simp only [k23Sync3, if_pos hlt, List.length_append, List.length_cons, List.length_singleton,
      List.length_nil]; omega
  intro pc hs
  cases pc with
  | error e => exact .stop ⟨k23S3_pinV (by
      simp only [k23Own5, k23Own4, k23Own3, k23Sync3, if_pos hlt, List.length_append, List.length_cons,
        List.length_singleton, List.length_nil]; omega), fun _ _ _ => .inr (.inr (by simp))⟩ fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
    exact genK23S3_uwalk_lt_tl plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _ hL
      (fun σ σ' σ₂ σ₃ σ₄ x => genK23S3_uwalk71_lt5 plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)

/-! ## 2. The pin at a configuration -/

section Pin
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- The walk link of the pinned walk along every run from the int32 range. -/
theorem genK23S3_link {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    LinkInvQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23S3PinF (genK23Launch plan env σ₀ N E C A T) (K23G4 N E A r tx) N E C A r tx)
      (k23Own5 N E r tx ++ [(genAgent r 0 tx, k23Arr r)]) c :=
  Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T) (genK23S3_walk plan env σ₀ hS hP hr htx hlt hNE _)
    (genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r tx hr htx) run

/-- The link at a configuration: the own trace is a strict prefix `done` of the walked trace, and the
agent is ready on a walk of the rest, waiting on its head, or done. -/
theorem genK23S3_split {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    ∃ done y rest, k23Own5 N E r tx ++ [(genAgent r 0 tx, k23Arr r)] = done ++ y :: rest ∧
      ownOf (genAgent r 0 tx) c.trace = done ∧
      ((∃ pc, c.pc (genAgent r 0 tx) = some (.ready pc) ∧
          UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23S3PinF (genK23Launch plan env σ₀ N E C A T) (K23G4 N E A r tx) N E C A r tx)
            pc (y :: rest)) ∨
       (∃ h k, c.pc (genAgent r 0 tx) = some (.waiting h [] k) ∧ h.actor = genAgent r 0 tx ∧
          (h.actor, h.event) = y) ∨ c.pc (genAgent r 0 tx) = none) := by
  have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r tx hr htx
  obtain ⟨-, -, main⟩ := genK23S3_link plan env σ₀ hN hS hP hNE hR run hr htx hlt
  have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr htx hNE hG run
  rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
  · have := (hpre.trans h5).length_le
    simp at this
  refine ⟨done, y, rest, e1, e2, ?_⟩
  rcases hcase with ⟨pc, h1, w⟩ | ⟨h, k, h1, h2, h3, -⟩ | h1
  · exact .inl ⟨pc, h1, w⟩
  · exact .inr (.inl ⟨h, k, h1, h2, h3⟩)
  · exact .inr (.inr h1)

/-- CANDIDATE. **The cursor after the patched `74` return, from the own trace.** In every run from
the int32 range, a ready CTA 0 thread `tx < N` with `|k23Own3|` own entries is at a cursor with
`K23ArrHyp`. -/
theorem genK23S3_arrAt {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) {pc : Except String Cursor}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hl : (ownOf (genAgent r 0 tx) c.trace).length = (k23Own3 N E r tx).length) :
    ∃ p, pc = .ok p ∧ K23ArrHyp N E A r tx p := by
  obtain ⟨done, y, rest, e1, e2, hcase⟩ := genK23S3_split plan env σ₀ hN hS hP hNE hR run hr htx hlt
  rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [hpc] at h1 <;> cases h1
  have hlen := congrArg List.length e1
  rw [e2] at hl
  refine w.head.1.1 ?_
  have h2 : (k23Seg87 r tx).length = 2 := rfl
  simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_singleton, List.length_nil, h2] at hlen hl ⊢
  omega

/-- CANDIDATE. **The cursor after the `DD:87` return, from the own trace.** In every run from the
int32 range, a ready CTA 0 thread `tx < N` with `|k23Own4|` own entries is at a cursor with
`K23P87`. -/
theorem genK23S3_p87At {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) {pc : Except String Cursor}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hl : (ownOf (genAgent r 0 tx) c.trace).length = (k23Own4 N E r tx).length) :
    ∃ q, pc = .ok q ∧ K23P87 N C r tx q := by
  obtain ⟨done, y, rest, e1, e2, hcase⟩ := genK23S3_split plan env σ₀ hN hS hP hNE hR run hr htx hlt
  rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [hpc] at h1 <;> cases h1
  have hlen := congrArg List.length e1
  rw [e2] at hl
  refine w.head.1.2 ?_
  simp only [k23Own5, List.length_append, List.length_cons, List.length_singleton, List.length_nil] at hlen hl ⊢
  omega

end Pin

/-! ## 3. The `per_rank_buffer` stores of a CTA 0 thread -/

/-- A store into `per_rank_buffer`. -/
def k23S3PrbSt (y : Agent × Event) : Bool :=
  match y.2 with
  | .access .store q _ => decide (q.region = ⟨"per_rank_buffer"⟩)
  | _ => Bool.false

/-- The only `per_rank_buffer` store of a CTA 0 thread is its `DD:66` store. -/
theorem k23S3_own5_prb (N E r t : Nat) :
    (k23Own5 N E r t).filter k23S3PrbSt =
      if t < N then [(genAgent r 0 t, .access .store ⟨.global t, ⟨"per_rank_buffer"⟩, r * N + t⟩ .plain)] else [] := by
  rw [k23I_own5_eq]
  unfold k23Mid k23Sync3 k23Seg87 k23Seg99 k23IArr k23IRet1
  by_cases h : t < N <;>
  simp [h, k23S3PrbSt, List.filter_append, List.filter_map, st68Tr, BlocksCut.half, SyncCut.half,
    BlocksCut.wordRelease, ld72Ev, Function.comp_def]

/-- A prefix of `k23Own5` holds at most one `per_rank_buffer` store. -/
theorem k23S3_prb_le1 {N E r t : Nat} {X : Trace} (h : X <+: k23Own5 N E r t) :
    (X.filter k23S3PrbSt).length ≤ 1 := by
  refine (h.sublist.filter k23S3PrbSt).length_le.trans ?_
  rw [k23S3_own5_prb]
  split_ifs <;> simp

/-- A `per_rank_buffer` store in `k23Own5 N E r t` to the diagonal cell `j` of `d` is the `DD:66`
store of thread `d` on rank `j`. -/
theorem k23S3_prb_who {N E r t d j : Nat} {m : Dist.Mode} (hd : d < N)
    (h : (genAgent r 0 t, Event.access .store (prbAddr N d d j) m) ∈ k23Own5 N E r t) :
    r = j ∧ t = d ∧ m = .plain := by
  have hf : (genAgent r 0 t, Event.access .store (prbAddr N d d j) m) ∈ (k23Own5 N E r t).filter k23S3PrbSt :=
    List.mem_filter.2 ⟨h, by simp [k23S3PrbSt, prbAddr]⟩
  rw [k23S3_own5_prb] at hf
  split_ifs at hf with ht
  · simp only [List.mem_singleton, Prod.mk.injEq, Event.access.injEq, prbAddr, Addr.mk.injEq] at hf
    obtain ⟨-, -, ⟨hs, -, ho⟩, hm⟩ := hf
    have htd : t = d := by cases hs; rfl
    subst htd
    refine ⟨?_, rfl, hm⟩
    have : j * N = r * N := by omega
    exact (Nat.eq_of_mul_eq_mul_right (by omega) this).symm
  · simp at hf

/-! ## 4. Step (b): the diagonal column keeps the exact sums from its rewrite on -/

/-- **The step-(b) invariant**: once thread `(d, 0, d)` has run its own `DD:73`–`DD:86` segment
(`¬ K23Pre87`), cell `j` of the diagonal column `d` of rank `d` holds the int32 of
`∑ s' ≤ j, n s' d`. -/
def K23S3Ex (N E : Nat) (n : Nat → Nat → Nat) (c : Config (Except String Cursor)) : Prop :=
  ∀ d, d < N → d < 128 → ¬ K23Pre87 N E d d c.trace (c.pc (genAgent d 0 d)) →
    ∀ j < N, c.mem.cell (prbAddr N d d j) = .of .int (((∑ s' ∈ Finset.range (j + 1), n s' d : Nat)) : Int)

section Ex
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- The `DD:70` return of a CTA 0 thread with at least `|k23Own3|` own entries is in the trace. -/
theorem genK23S3_ret {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hl : (k23Own3 N E r tx).length ≤ (ownOf (genAgent r 0 tx) c.trace).length) : k23IRet1 N r tx ∈ c.trace := by
  have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r tx hr htx
  have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr htx hNE hG run
  have hp : k23Own3 N E r tx <+: ownOf (genAgent r 0 tx) c.trace :=
    List.prefix_of_prefix_length_le (k23Own3_prefix5 N E r tx) h5 hl
  have hm : k23IRet1 N r tx ∈ k23Own3 N E r tx := by simp [k23Own3, k23Own, k23IRet1]
  exact List.mem_of_mem_filter (hp.subset hm)

theorem k23S3_trace_seg {s : Config (Except String Cursor)} (m : DistState) (o : Occurrence) (ho : o.event? = none) :
    Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := by
  simp [Machine.trace, List.filterMap_append, ho]

/-- CANDIDATE. **One step of the step-(b) invariant.** A segment of thread `(d, 0, d)` with
`|k23Own3|` own entries runs at the cursor after the patched `74` return (the pinned walk,
`genK23S3_arrAt`), on a column holding the counts (`genK23S2_diag_pre`), and leaves the exact sums
(`genK23S2_seg75_diag`), whether it writes a column cell or not. Any other segment writes no cell of
the column (`genK23_segCol_range`) and keeps `K23Pre87`. A group fire keeps `K23Pre87` (at
`|k23Own3|` own entries the thread waits only at the `DD:87` arrival), and no group writes a cell of
the column once the thread has left `K23Pre87`: the only such store is the `DD:66` store of thread
`d` on rank `j`, it is in the trace before the `DD:70` return of thread `d` (`genK23_order70F`), and
a prefix of `k23Own5` holds one `per_rank_buffer` store (`k23S3_prb_le1`). -/
theorem genK23S3_ex_step {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {n : Nat → Nat → Nat} (hin : K23IInput N n σ)
    (hcr : K23SmCountRange N n)
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hX : K23S3Ex N E n s) : K23S3Ex N E n t := by
  have hN' : N < 2^31 := by have := hS.2.1; omega
  have hrest := genK23_restCol plan env σ₀ (E := E) (C := C) (A := A) (T := T) hN
  have hrestG := genK23_restColG plan env σ₀ (E := E) (C := C) (A := A) (T := T) hN
  have hR' := run_reach r0
  have r1 := k23Run_snoc r0 st
  intro d hd hd128 hnp j hj
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    by_cases ha : a = genAgent d 0 d ∧ (ownOf (genAgent d 0 d) s.trace).length = (k23Own3 N E d d).length
    · obtain ⟨rfl, hl⟩ := ha
      obtain ⟨p, rfl, harr⟩ := genK23S3_arrAt plan env σ₀ hN hS hP hNE hR r0 hd hd128 hd atPC hl
      have hpre : K23Pre87 N E d d s.trace (s.pc (genAgent d 0 d)) :=
        .inr ⟨hl, fun h t k e => by rw [atPC] at e; cases e⟩
      have hz := genK23S2_diag_pre plan env σ₀ hN hS hP hNE hro hR hin hcr r0 hd hd128
        (genK23S3_ret plan env σ₀ hN hS hP hNE hR r0 hd hd128 hl.ge) hpre
      have hG := genK23_hG_range plan env σ₀ hS hP hNE hR hrest hrestG d d hd hd128 _ _ r0
      exact genK23S2_seg75_diag plan env σ₀ hd hd128 hN' hcr harr hz hG.2 success j hj
    · have hw : prbAddr N d d j ∉ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem :=
        fun hw => by
          obtain ⟨ea, hl, -⟩ := genK23_segCol_range plan env σ₀ hS hP hNE hR hrest hrestG hd hd128 _ _ r0 a pc atPC _
            hw (.inl ⟨hd, j, hj, rfl⟩)
          subst ea; exact ha ⟨rfl, hl⟩
      change mem.cell _ = _
      rw [(genK23_footReach_all plan env σ₀ N E C A T _ _ (hR'.1 _ _ atPC)).frame _ _ success _ hw]
      refine hX d hd hd128 (fun hp => hnp ?_) j hj
      change K23Pre87 N E d d (Machine.trace ⟨mem, _, s.pending⟩) _
      rw [k23S3_trace_seg _ _ rfl]
      by_cases ea : a = genAgent d 0 d
      · subst ea
        rcases hp with h1 | ⟨h1, -⟩
        · exact .inl h1
        · exact absurd ⟨rfl, h1⟩ ha
      · rcases hp with h1 | ⟨h1, h2⟩
        · exact .inl h1
        · refine .inr ⟨h1, fun h t' k e => h2 h t' k ?_⟩
          simp only [Function.update_of_ne (Ne.symm ea)] at e; exact e
  | @fire b h tl k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    obtain ⟨pc0, hs⟩ := pcReach_started (hR'.1 _ _ atPC)
    obtain ⟨r', bx, t', hr', hbx, ht', rfl⟩ := genK23_start_some hs
    have hact : ∀ x ∈ h :: tl, x.actor = genAgent r' bx t' := fun x hx => by
      have := owned x hx; simpa [Agent.within, genAgent] using this
    have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hnp_s : ¬ K23Pre87 N E d d s.trace (s.pc (genAgent d 0 d)) := fun hp => hnp (by
      change K23Pre87 N E d d (Machine.trace final) _
      rw [htr]
      unfold K23Pre87 at hp ⊢
      rw [ownOf_append]
      by_cases ea : genAgent r' bx t' = genAgent d 0 d
      · obtain ⟨e1', e2', e3'⟩ := genAgent_inj ea
        subst r' bx t'
        obtain ⟨done, y, rest, e1, e2, hcase⟩ := genK23S3_split plan env σ₀ hN hS hP hNE hR r0 hd hd128 hd
        rcases hcase with ⟨pc', h1, -⟩ | ⟨h', k', h1, h2, h3⟩ | h1 <;> rw [atPC] at h1 <;> cases h1
        have hnew : ownOf (genAgent d 0 d) ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, h2, ← h3]
        rw [hnew, e2]
        rw [e2] at hp
        rcases hp with hl | ⟨hl, hwt⟩
        · by_cases heq : done.length + 1 = (k23Own3 N E d d).length
          · refine .inr ⟨by simp only [List.length_append, List.length_singleton]; exact heq, fun h t k e => ?_⟩
            simp only [Function.update_self] at e; cases e
          · exact .inl (by simp only [List.length_append, List.length_singleton]; omega)
        · exfalso
          have e3 : k23Own5 N E d d ++ [(genAgent d 0 d, k23Arr d)] =
              k23Own3 N E d d ++ ((genAgent d 0 d, k23Arr d) :: ((genAgent d 0 d, SyncCut.half ⟨d, [0]⟩ 128 3) ::
                (k23Seg99 N d d ++ [(genAgent d 0 d, k23Arr d)]))) := by
            simp [k23Own5, k23Own4, k23Seg87]
          rw [e3] at e1
          have := (List.append_inj e1 hl.symm).2
          simp only [List.cons.injEq] at this
          exact hwt h [] k atPC (by rw [← this.1] at h3; exact (Prod.mk.inj h3).2)
      · have hnew : ownOf (genAgent d 0 d) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, ea]
        rw [hnew, List.append_nil]
        rcases hp with h1 | ⟨h1, h2⟩
        · exact .inl h1
        · refine .inr ⟨h1, fun h' t'' k' e => h2 h' t'' k' ?_⟩
          simp only [Function.update_of_ne (Ne.symm ea)] at e; exact e)
    by_cases hw : ∃ x ∈ h :: tl, prbAddr N d d j ∈ x.event.writeCells
    · exfalso
      obtain ⟨x, hx, hxw⟩ := hw
      have hc : K23Col N E d d (prbAddr N d d j) := .inl ⟨hd, j, hj, rfl⟩
      by_cases hb : bx = 0
      swap
      · exact k23Col_not_notCol hc (hrestG r' bx t' h tl k (by omega) (hR'.1 _ _ atPC) x hx _ hxw)
      subst hb
      have hJ := genK23_runInvV plan env σ₀ hS hP hNE (k23MixV_of_range hR) (fun _ _ hr _ => k23NTIn_of_range hR hr)
        hrest hrestG _ _ r0
      obtain ⟨-, m, hxe⟩ := hJ.2.2 r' t' h tl k hr' ht' atPC x hx _ hxw (k23Col_not_notCol hc)
      have hG' := genK23_hG_range plan env σ₀ hS hP hNE hR hrest hrestG r' t' hr' ht'
      have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr' ht' hNE hG' r1
      have hy : (genAgent r' 0 t', Event.access .store (prbAddr N d d j) m) ∈
          ownOf (genAgent r' 0 t') ((h :: tl).map fun x => (x.actor, x.event)) :=
        List.mem_filter.2 ⟨List.mem_map.2 ⟨x, hx, by rw [hact x hx, hxe]⟩, by simp⟩
      change ownOf _ (Machine.trace final) <+: _ at h5
      rw [htr, ownOf_append] at h5
      obtain ⟨e1', e2', e3'⟩ := k23S3_prb_who hd (h5.subset (List.mem_append_right _ hy))
      subst r' t' e3'
      have hl3 : (k23Own3 N E d d).length ≤ (ownOf (genAgent d 0 d) s.trace).length := by
        by_contra hlt
        exact hnp_s (.inl (by omega))
      have hret := genK23S3_ret plan env σ₀ hN hS hP hNE hR r0 hd hd128 hl3
      obtain ⟨pre, post, tr⟩ := List.append_of_mem hret
      have hmid := genK23_order70F plan env σ₀ hN hS hP hNE hro hR r0 hd tr j d hj hd128
        (genAgent j 0 d, .access .store (prbAddr N d d j) .plain) (by rw [k23Mid, if_pos hd]; exact List.mem_cons_self ..)
      have hys : (genAgent j 0 d, Event.access .store (prbAddr N d d j) .plain) ∈ ownOf (genAgent j 0 d) s.trace :=
        List.mem_filter.2 ⟨by rw [tr]; exact List.mem_append_left _ hmid, by simp⟩
      have h1 := k23S3_prb_le1 h5
      rw [List.filter_append, List.length_append] at h1
      have c1 : 0 < (List.filter k23S3PrbSt (ownOf (genAgent j 0 d) s.trace)).length :=
        List.length_pos_of_mem (List.mem_filter.2 ⟨hys, by simp [k23S3PrbSt, prbAddr]⟩)
      have c2 : 0 < (List.filter k23S3PrbSt (ownOf (genAgent j 0 d) ((h :: tl).map fun x => (x.actor, x.event)))).length :=
        List.length_pos_of_mem (List.mem_filter.2 ⟨hy, by simp [k23S3PrbSt, prbAddr]⟩)
      omega
    · push Not at hw
      change final.mem.cell _ = _
      rw [events.cell_frame hw]
      exact hX d hd hd128 hnp_s j hj
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE. **Step (b): the run invariant.** In every run from an int32-range memory holding the
counts `n` (`K23IInput`, under the count range), once thread `(d, 0, d)` has left `K23Pre87`, the
diagonal column `d` of rank `d` holds the exact sums `∑ s' ≤ j, n s' d`. -/
theorem genK23S3_ex {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {n : Nat → Nat → Nat} (hin : K23IInput N n σ)
    (hcr : K23SmCountRange N n) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23S3Ex N E n c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23S3Ex N E n s → K23S3Ex N E n f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st)
        (genK23S3_ex_step plan env σ₀ hN hS hP hNE hro hR hin hcr r0 st h0)
  intro sched c run
  refine H run [] (.nil _) ?_
  intro d hd _ hnp
  exact absurd (.inl (by simp [Launch.initial, Machine.trace, ownOf, k23Own3, k23Own])) hnp

end Ex

/-! ## 5. The side condition of `k23S2_shfl_store` -/

/-- A channel's count is at most the number of tokens, so it is below `2^31` under `K23Sizes`. -/
theorem k23S3_chCount_le (N C T : Nat) (σ : DistState) (s d c : Nat) : k23IChCount N C T σ s d c ≤ T := by
  unfold k23IChCount
  calc _ ≤ ∑ _t ∈ Finset.Ico (MemoryRoutedK23K25.k23TokenStart C T c) (MemoryRoutedK23K25.k23TokenEnd C T c), 1 :=
        Finset.sum_le_sum fun _ _ => by split <;> omega
    _ = MemoryRoutedK23K25.k23TokenEnd C T c - MemoryRoutedK23K25.k23TokenStart C T c := by simp
    _ ≤ T := by unfold MemoryRoutedK23K25.k23TokenEnd; omega

/-- CANDIDATE. **`k23S2_shfl_store` with its side condition `hT` derived** from `K23Sizes`. -/
theorem k23S3_shfl_store {N E C A T : Nat} (hS : K23Sizes N E C A T) {σ : DistState} (h : K23S2Shfl N C T σ)
    {s d c : Nat} (hs : s < N) (hd : d < N) (hc : c < C) :
    ∃ z, (σ.cell (exA s (d + 1) (32 * (c % 4)) (c / 4))).readAs .int = some z ∧
      nw (nw z) = ((k23IChCount N C T σ s d c : Nat) : Int) :=
  k23S2_shfl_store h hs hd hc (lt_of_le_of_lt (k23S3_chCount_le N C T σ s d c) hS.2.2.2.2.2)

/-! ## 6. Step (d): a finished CTA 0 thread ran its `DD:91` segment, or finished early -/

section Done
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

theorem k23S3_cursor_none {P : Type} {n : Next P} (h : n.cursor = none) : n = .finish := by
  cases n <;> simp_all [Next.cursor]

/-- CANDIDATE. **Where a CTA 0 thread `tx < N` can finish.** In every run from the int32 range, a
CTA 0 thread `tx < N` with no program state has no own entries (its start is an error cursor),
finished at the `DD:72` load error (`|k23Own3| - 2` own entries: the `DD:70` return and the `DD:72`
load), or has more than `|k23Own4|` own entries, so it ran the segment of the cursor after the
`DD:87` return (`genK23S3_p87At`), the `DD:91`–`DD:97` segment. -/
theorem genK23S3_none {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      c.pc (genAgent r 0 tx) = none →
      (ownOf (genAgent r 0 tx) c.trace).length = 0 ∨
      (ownOf (genAgent r 0 tx) c.trace).length + 2 = (k23Own3 N E r tx).length ∨
      (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length := by
  let I : Config (Except String Cursor) → Prop := fun c => c.pc (genAgent r 0 tx) = none →
      (ownOf (genAgent r 0 tx) c.trace).length = 0 ∨
      (ownOf (genAgent r 0 tx) c.trace).length + 2 = (k23Own3 N E r tx).length ∨
      (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length
  have hstep : ∀ {xs s t ch}, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      step (genK23Launch plan env σ₀ N E C A T) s ch t → I s → I t := by
    intro xs s t ch r0 st hI hnone
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      rw [k23S3_trace_seg (s := s) mem (Occurrence.segment _ _ _) rfl]
      by_cases ea : a = genAgent r 0 tx
      · subst ea
        have hfin := k23S3_cursor_none (by simpa using hnone)
        obtain ⟨done, y, rest, e1, e2, hcase⟩ := genK23S3_split plan env σ₀ hN hS hP hNE hR r0 hr htx hlt
        rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [atPC] at h1 <;> cases h1
        have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN)
          r tx hr htx _ _ r0
        cases w with
        | cons hq hni hh tail =>
          obtain ⟨e, k, he, -⟩ := hh s.mem hG; rw [he] at hfin; cases hfin
        | stop hq hf =>
          have hlen := congrArg List.length e1
          rw [e2]
          have h2 : (k23Seg87 r tx).length = 2 := rfl
          simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_singleton,
            List.length_nil, h2] at hlen hq ⊢
          rcases hq.2 s.mem hG hfin with h1 | h1 | h1 <;>
            simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_singleton,
              List.length_nil, h2] at h1 <;> omega
      · exact hI (by simpa [Function.update_of_ne (Ne.symm ea)] using hnone)
    | @fire b h tl k final values atPC owned events =>
      by_cases ea : b = genAgent r 0 tx
      · subst ea; simp at hnone
      · obtain ⟨hh, -⟩ := FireGroup.k23Shape events
        obtain ⟨cc, g, t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _
          (by obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach r0).1 _ _ atPC); rw [hs]; rfl)
        have hact : ∀ x ∈ h :: tl, x.actor = .thread cc g t'' := fun x hx => by
          have := owned x hx; simpa [Agent.within] using this
        have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
          rw [Machine.trace, hh, List.filterMap_append]
          simp [Machine.trace, Occurrence.event?, List.filterMap_map]
        have hnew : ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, ea]
        change (ownOf _ (Machine.trace final)).length = 0 ∨ _
        rw [htr, ownOf_append, hnew, List.append_nil]
        exact hI (by simpa [Function.update_of_ne (Ne.symm ea)] using hnone)
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      I s → I f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih => exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (hstep r0 st h0)
  intro sched c run
  exact H run [] (.nil _) (fun _ => .inl (by simp [Launch.initial, Machine.trace, ownOf]))

/-- CANDIDATE. **Step (d) for a complete run**: every CTA 0 thread `tx < N` ran its `DD:91`–`DD:97`
segment (more than `|k23Own4|` own entries), or finished early at an error start or at the `DD:72`
load error. The two early finishes are not excluded here (see the hand-back). -/
theorem genK23S3_complete {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hc : Complete f) {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    (ownOf (genAgent r 0 tx) f.trace).length = 0 ∨
    (ownOf (genAgent r 0 tx) f.trace).length + 2 = (k23Own3 N E r tx).length ∨
    (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) f.trace).length :=
  genK23S3_none plan env σ₀ hN hS hP hNE hR hr htx hlt _ _ run (hc.1 _)

end Done

/-! ## Axioms -/

#axiomsClean k23S3_pinV
#axiomsClean k23S3_pinM
#axiomsClean k23S3_pinS
#axiomsClean k23S3_cons
#axiomsClean k23S3_pinFS
#axiomsClean k23S3_wle
#axiomsClean k23S3_whead
#axiomsClean genK23S3_uwalk_iters
#axiomsClean genK23S3_uwalk_lt_tl
#axiomsClean genK23S3_uwalk87
#axiomsClean genK23S3_uwalk99
#axiomsClean genK23S3_uwalk71_lt5
#axiomsClean genK23S3_walk
#axiomsClean genK23S3_link
#axiomsClean genK23S3_split
#axiomsClean genK23S3_arrAt
#axiomsClean genK23S3_p87At
#axiomsClean k23S3_own5_prb
#axiomsClean k23S3_prb_le1
#axiomsClean k23S3_prb_who
#axiomsClean genK23S3_ret
#axiomsClean k23S3_trace_seg
#axiomsClean genK23S3_ex_step
#axiomsClean genK23S3_ex
#axiomsClean k23S3_chCount_le
#axiomsClean k23S3_shfl_store
#axiomsClean k23S3_cursor_none
#axiomsClean genK23S3_none
#axiomsClean genK23S3_complete
#print axioms genK23S3_ex
#print axioms genK23S3_walk
#print axioms genK23S3_none
#print axioms k23S3_shfl_store

end VeriTile.Bench.DeepEP.GeneratedK23
