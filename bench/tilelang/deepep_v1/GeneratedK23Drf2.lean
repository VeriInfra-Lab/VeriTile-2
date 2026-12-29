import bench.tilelang.deepep_v1.GeneratedK23TailDrf9
import bench.tilelang.deepep_v1.GeneratedK23Drf

/-! # #2597 K23, round 91G: whole-history race freedom of the generated K23 launch

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. It imports 89B's round 98
(`GeneratedK23TailDrf9`) and round 90G (`GeneratedK23Drf`).

**The result.** `genK23DR2_drf`: the generated K23 launch is `DRF` from every initial memory in the
int32 range (the shape of K22's `k22_generated_drf_closed`), under the launch sizes, the fill plan,
the input range, the named barrier rosters `K23Roster` and the named configuration premise
`K23RanksLe128` (`N ≤ 128`). `K23Ph0` is not a premise, and neither are round 96's
`K23PlainFoot`/`K23Foot1` or round 98's `K23OwnOK`: the phase obligation the DRF uses, `K23Ph0R`, is
proved (`genK23_ph0R`). `genK23DR2_drf_witness` meets every premise at two ranks.

**Part 1, the strong walk.** `k23PlainB2 sig l`: every statement of `l`, at every depth, is plain
(`k23PlainS`) and is a site of `sig` or has its own names in `k23S1` (stores) and `k23N2` (loads),
where `k23N2` is `k23N1` without `per_expert_buffer` and `barrier_signal`. `genK23_walkPh2` is a
copy of round 96's `genK23_walkPh` with `k23PlainB2 p.signals p.code` in place of `k23PlainB p.code`:
every check is evaluated on the concrete code of the walk (`rfl`), so this is a property of the
generated code at every cursor the walk reaches, not a premise.

**Part 2, the footprints without `barrier_signal`.**
- `genK23_plainFoot2`: a strong-plain cursor touches local cells and loads of
  `num_tokens_per_rank`/`num_tokens_per_expert` only (98B's prefix-only walk footprints with the
  alias invariant `genK23_start_SH2` for `k23N2`).
- `genK23_foot1T`: the `DD:73`–`DD:86` segment touches no `barrier_signal` cell (copies of 97B's
  `DD:73`–`DD:86` lemmas with `k23Rd1T`, where `per_expert_buffer` replaces `k23RO`).
- `genK23_foot2T`: the `DD:91`–`DD:97` segment touches no `barrier_signal` cell.

**Part 3, (i) and (ii).** `genK23_cfg2` (a copy of `genK23_ph0CR` on the strong walk) gives, at a
ready CTA 0 thread, the clause of `K23Ph0CR` and the order clause `K23Ord`. `genK23_ord` moves it to
the run's history: every access of a CTA 0 segment of thread `t` of rank `r` at position `n` is
local, or (i) not to `barrier_signal`, and (ii) to `per_rank_buffer`/`per_expert_buffer` only if
the thread's patched `74` return (half 1) is at a position below `n`. Phase-2 segments get half 1
from their own trace `k23Own4 = k23Own3 ++ k23Seg87`: the patched `74` return comes before the
`DD:87` return.

**Part 4, the event pairs.** `genK23DR2_segEv`: a CTA 0 segment and an event touching one cell are
ordered from the event to the segment, by (i), (ii), `K23Ph0R` (the cell is on the segment's rank)
and 89E's acquire fold `genK23J_fold74` (premise `N ≤ 128`). `genK23DR2_noRace` puts it together
with `genK23_noRace_allR` (segment pairs), 90G's `genK23DR_noRace_ev` (event pairs) and
`genK23DR_noRace_bEv` (CTA `bx ≥ 1` segments).
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Part 1: plain code that loads through neither `per_expert_buffer` nor `barrier_signal` -/

/-- Round 91G. The names of `k23S1` (`#eval`), as a literal list. -/
def k23S1L : List Name := [Name.mkSimple "#st_value", `tx, Name.mkSimple "#st_value_1", `barrier_acq, `sum]

/-- Round 91G. **The names of `k23N1` other than `per_expert_buffer` and `barrier_signal`**: the
store names `k23S1` and the two input buffers `num_tokens_per_rank`, `num_tokens_per_expert`. -/
def k23N2 : List Name := k23S1L ++ [`num_tokens_per_rank, `num_tokens_per_expert]

theorem k23S1L_sub : ∀ n ∈ k23S1L, n ∈ k23S1 := by decide +kernel

theorem k23S1_sub2 : k23S1 ⊆ k23N2 := by
  have h : ∀ n ∈ k23S1, n ∈ k23N2 := by decide +kernel
  exact fun n hn => h n hn

/-- Round 91G. A statement's own names: stores through `k23S1`, loads through `k23N2`. -/
def k23OwnB (t : Statement) : Bool := (ownS98 t).all (k23S1L.contains ·) && (ownR98 t).all (k23N2.contains ·)

/-- Round 91G. `k23PlainS`, and the statement is a site of `sig` or its own names are `k23OwnB`. -/
def k23PlainS2 (sig : List Name) (t : Statement) : Bool := k23PlainS t && (k23OwnB t || Cursor.site sig t)

/-- Round 91G. **Plain code in the strong sense**: every statement of `l`, at every depth, is
`k23PlainS2 sig`. -/
def k23PlainB2 (sig : List Name) (l : List Statement) : Bool := (Statement.subsL l).all (k23PlainS2 sig)

theorem k23PlainB2_plain {sig : List Name} {l : List Statement} (h : k23PlainB2 sig l = Bool.true) :
    k23PlainB l = Bool.true := by
  unfold k23PlainB2 at h
  unfold k23PlainB
  rw [List.all_eq_true] at h ⊢
  intro t ht
  have := h t ht
  simp only [k23PlainS2, Bool.and_eq_true] at this
  exact this.1

theorem k23PlainB2_own {sig : List Name} {l : List Statement} (h : k23PlainB2 sig l = Bool.true) :
    ∀ t ∈ Statement.subsL l, Cursor.site sig t = Bool.false → OwnOK98 k23S1 k23N2 t := by
  intro t ht hs
  have := List.all_eq_true.1 h t ht
  simp only [k23PlainS2, k23OwnB, hs, Bool.or_false, Bool.and_eq_true, List.all_eq_true,
    List.contains_iff_mem] at this
  obtain ⟨-, h1, h2⟩ := this
  exact ⟨fun x hx => k23S1L_sub x (by simpa using h1 x hx), fun x hx => by simpa using h2 x hx⟩

theorem units_plain2 (sig : List Name) (B : List Statement) (hB : k23PlainB2 sig B = Bool.true) :
    ∀ vs : List Nat, k23PlainB2 sig (Unroll.units `i B vs) = Bool.true
  | [] => rfl
  | v :: vs => by
    have e : Statement.subsL (Unroll.units `i B (v :: vs)) =
        (Unroll.unit `i v B :: Statement.subsL B) ++ Statement.subsL (Unroll.units `i B vs) := rfl
    have ih := units_plain2 sig B hB vs
    unfold k23PlainB2 at hB ih ⊢
    rw [e, List.all_append, List.all_cons, hB, ih]; rfl

theorem rb68_plain2 (w : Int) : k23PlainB2 [] [rb68 w] = Bool.true := by
  unfold rb68; split <;> rfl

theorem cIt_plain2 (F : Expr.Frame) (v : Nat) (Rb : List Statement) (vs : List Nat) (R : List Statement)
    (hRb : k23PlainB2 [] Rb = Bool.true)
    (hR : k23PlainB2 [] (R.takeWhile fun s => !Cursor.site [] s) = Bool.true) :
    k23PlainB2 [] (cIt F v Rb vs R).code = Bool.true := by
  have hX : k23PlainB2 [] (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) = Bool.true := by
    have e : Statement.subsL (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) =
        (Unroll.unit `i v Rb :: Statement.subsL Rb) ++ Statement.subsL (Unroll.units `i body68 vs) := rfl
    have h2 := units_plain2 [] body68 rfl vs
    unfold k23PlainB2 at hRb h2 ⊢
    rw [e, List.all_append, List.all_cons, hRb, h2]; rfl
  apply List.all_eq_true.2
  intro t ht
  rcases tw_append_mem (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) R ht with h | h
  · exact List.all_eq_true.1 hX t h
  · exact List.all_eq_true.1 hR t h

theorem k72_plain2 (q : Cursor) (i : Int) (h : k23PlainB2 q.signals q.code = Bool.true) :
    k23PlainB2 q.signals ({q with todo := asg73 (MemCut.literal i) :: q.todo} : Cursor).code = Bool.true := by
  unfold Cursor.code
  rw [tw_cons _ (site_asg73_lit _ _)]
  have ha : k23PlainS2 q.signals (asg73 (MemCut.literal i)) = Bool.true := by
    unfold MemCut.literal; split <;> rfl
  have e : ∀ L : List Statement, Statement.subsL (asg73 (MemCut.literal i) :: L) =
      asg73 (MemCut.literal i) :: Statement.subsL L := fun L => by
    unfold MemCut.literal; split <;> rfl
  unfold k23PlainB2 at h ⊢
  rw [e, List.all_cons, ha, Bool.true_and]
  exact h

/-- Round 91G. **The phase clause with strong plain code**: `K23PhQ` with `k23PlainB2 p.signals`
in place of `k23PlainB`. -/
def K23PhQ2 (l : Dist.Launch (Except String Cursor)) (N E C A r tx : Nat) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  PCReach l (genAgent r 0 tx) (.ready pc) →
    (∃ e, pc = .error e) ∨ l.start (genAgent r 0 tx) = some pc ∨
    (∃ p, pc = .ok p ∧ k23PlainB2 p.signals p.code = Bool.true) ∨
    (w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 ∧ ∃ p, pc = .ok p ∧ K23ArrHyp N E A r tx p) ∨
    (w.length = (k23Seg99 N r tx).length + 1 ∧ ∃ q, pc = .ok q ∧ K23P87 N C r tx q)

theorem k23PhQ2_error {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} (e : String) (w : Trace) :
    K23PhQ2 l N E C A r tx w (.error e) := fun _ => .inl ⟨e, rfl⟩

theorem k23PhQ2_start {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {pc : Except String Cursor}
    (hs : l.start (genAgent r 0 tx) = some pc) (w : Trace) : K23PhQ2 l N E C A r tx w pc :=
  fun _ => .inr (.inl hs)

theorem k23PhQ2_code {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {p : Cursor}
    (h : k23PlainB2 p.signals p.code = Bool.true) (w : Trace) : K23PhQ2 l N E C A r tx w (.ok p) :=
  fun _ => .inr (.inr (.inl ⟨p, rfl, h⟩))

theorem k23PhQ2_arr {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {w : Trace} {p : Cursor}
    (hl : w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1) (h : K23ArrHyp N E A r tx p) :
    K23PhQ2 l N E C A r tx w (.ok p) :=
  fun _ => .inr (.inr (.inr (.inl ⟨hl, p, rfl, h⟩)))

theorem k23PhQ2_p87 {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {w : Trace} {q : Cursor}
    (hl : w.length = (k23Seg99 N r tx).length + 1) (h : K23P87 N C r tx q) :
    K23PhQ2 l N E C A r tx w (.ok q) :=
  fun _ => k23_or5 ⟨hl, q, rfl, h⟩

set_option hygiene false in
/-- Round 91G. The strong phase clause at a cursor of the walks (`k23q` with plain code). -/
macro "k23ph2" : tactic => `(tactic| first
  | exact k23PhQ2_error _ _
  | exact k23PhQ2_code rfl _
  | exact k23PhQ2_code (cIt_plain2 _ _ _ _ _ (rb68_plain2 _) ‹_›) _
  | exact k23PhQ2_code (cIt_plain2 _ _ _ _ _ rfl ‹_›) _
  | exact k23PhQ2_code (cIt_plain2 _ _ _ _ _ (rb68_plain2 _) rfl) _
  | exact k23PhQ2_code (k72_plain2 _ _ rfl) _
  | exact k23PhQ2_code (by unfold Cursor.code; rw [‹Cursor.todo _ = _›, ‹Cursor.signals _ = _›]; rfl) _
  | exact k23PhQ2_start ‹_› _)

/-! ## The walk with the phase clause (a copy of `genK23_uwalk5Q`) -/

theorem genK23_uwalk_itersPh2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : k23PlainB2 [] (R.takeWhile fun s => !Cursor.site [] s) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (by k23ph2) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersPh2 plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlPh2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok p)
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
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (by k23ph2) (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (by k23ph2) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersPh2 plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_gePh2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk99Ph2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) (hz : z.length = 1) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons (k23PhQ2_p87 (by simp [k23Seg99, hlt, hz]) ⟨htodo, hsig, hpend, hterm, hL, hsph⟩) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons (by k23ph2) (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact .stop (by k23ph2) fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact .stop (by k23ph2) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons (k23PhQ2_p87 (by simp [k23Seg99, hlt, hz]) ⟨htodo, hsig, hpend, hterm, hL, hsph⟩) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons (by k23ph2) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact .stop (by k23ph2) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

theorem genK23_uwalk87Ph2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (k23PhQ2_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩) (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5Ph2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (by k23ph2) (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop (by k23ph2) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (by k23ph2) (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87Ph2 plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99Ph2 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0] rfl))

theorem genK23_uwalk5Ph2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop (by k23ph2) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlPh2 plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5Ph2 plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_gePh2 plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87Ph2 plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99Ph2 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0] rfl))



/-- CANDIDATE (round 96). **The walk with the phase clause**: every start of CTA 0 thread `tx`
walks `k23Own5 ++ [z0]` under `K23G4`, with `K23PhQ2` at every program state it reaches. -/
theorem genK23_walkPh2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) :
    ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
        (K23PhQ2 (genK23Launch plan env σ₀ N E C A T) N E C A r tx) pc (k23Own5 N E r tx ++ [z0]) := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  exact fun pc hs => genK23_uwalk5Ph2 plan env σ₀ hS hP hr htx hNE pc hs z0



/-! ## Part 2: the footprints without `barrier_signal`

### The alias invariant for `k23N2` -/

/-- Round 91G. The two input buffers a strong-plain CTA 0 segment may load. -/
def k23RO2 : List VeriTile.Triton.RegionName := [⟨"num_tokens_per_rank"⟩, ⟨"num_tokens_per_expert"⟩]

/-- Round 91G. A local cell of thread `tx` of CTA `(r, bx)`, or a cell of a `k23RO2` buffer of rank `r`. -/
def k23QB (r bx tx : Nat) (p : Addr) : Prop := LocT r bx tx p ∨ (p.space = .global r ∧ p.region ∈ k23RO2)

theorem k23QB_closed (r bx tx : Nat) : BaseClosed (k23QB r bx tx) := by
  rintro p q hs hr (h | ⟨h1, h2⟩)
  · exact .inl (by unfold LocT at h ⊢; rw [hs]; exact h)
  · exact .inr ⟨hs.trans h1, hr ▸ h2⟩

theorem allocQ_QB (N E C T r bx tx : Nat) : AllocQ98 (genArgs N E C T r bx tx).worker (k23QB r bx tx) :=
  fun a ha _ => .inl (genK23_alloc_locT N E C T r bx tx a ha 0)

theorem wbQ_QB (N E C T r bx tx : Nat) : WbQ98 (genArgs N E C T r bx tx).worker (k23QB r bx tx) :=
  fun g t h p hp => .inl (wbQ_locT98 N E C T r bx tx g t h p hp)

/-- Round 91G. **The start frame binds the names of `k23N2` only to `k23RO2` buffers of rank `r`**
(a copy of `genK23_start_SH98`). -/
theorem genK23_start_SH2 {N E C T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    StoreHome k23N2 (k23QB r bx tx) (wFrame r bx tx fr).names := by
  have key : ∀ n reg, (n, Expr.Scalar.region reg) ∈ (wFrame r bx tx fr).names →
      (n ∉ k23N2) ∨ (reg.base.space = .global r ∧ reg.base.region ∈ k23RO2) := by
    intro n reg hm
    rcases List.mem_append.1 hm with hm | hm
    · simp only [wxs, WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
        List.not_mem_nil, or_false] at hm
      rcases hm with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> exact .inl (by decide +kernel)
    · unfold ScaleArgs.toExecFrame at h
      split at h
      · cases h
      split at h
      · cases h
      cases h
      rcases List.mem_append.1 hm with hm | hm
      · have := (List.of_mem_zip hm).2
        simp at this
      · simp only [genArgs, tensors, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
          List.not_mem_nil, or_false] at hm
        rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
            ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
            ⟨rfl, rfl⟩
        all_goals first
          | exact .inl (by decide +kernel)
          | exact .inr ⟨by simp [view], by simp [view, k23RO2]⟩
  intro n reg hm hn
  rcases key n reg hm with h1 | h2
  · exact absurd hn h1
  · exact .inr h2

/-! ### Strong-plain cursors -/

/-- CANDIDATE (round 91G). **A reachable CTA 0 cursor with strong plain code touches only local
cells of its thread and loads of `num_tokens_per_rank`/`num_tokens_per_expert` of its rank**, at
every memory. A copy of `genK23_plainFoot98` with the load names `k23N2` (from `k23PlainB2_own`, no
named premise) and the alias invariant `genK23_start_SH2`. -/
theorem genK23_plainFoot2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} {p : Cursor} (hr : r < N) (htx : tx < 128)
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ready (.ok p)))
    (hpl : k23PlainB2 p.signals p.code = Bool.true) (m : DistState) {q : Addr} {k : AccessKind}
    {md : Dist.Mode} (hacc : (segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p) m).access q k md) :
    LocT r 0 tx q ∨ (q.space = .global r ∧ k = .load ∧ q.region ∈ k23RO2) := by
  have hA := genK23_reachSH98 plan env σ₀ hN hr (by omega : 0 < N + 1) htx (allocQ_QB N E C T r 0 tx)
    (fun p hp => by
      obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (by omega) htx hp
      exact genK23_start_SH2 hf) hreach p rfl
  have hB := (genK23_reach_SH98 plan env σ₀ hN hr (by omega : 0 < N + 1) htx hreach).2 p rfl
  have hG := k23PlainB2_own hpl
  rcases segOcc_access hacc with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · rw [genK23_program plan env σ₀ hr (by omega) htx] at h
    have hW := walk_rdRG (k23QB_closed r 0 tx) k23S1_sub2
      (stmtFx_rdRA (k23QB_closed r 0 tx) _ (allocQ_QB N E C T r 0 tx)
        (threadLibraryAt_contractsStore (k23QB_closed r 0 tx) _ (genArgs N E C T r 0 tx).worker.mode (genArgs N E C T r 0 tx).worker.support (genArgs N E C T r 0 tx).worker.rounding plan)
        (threadLibraryAt_contractsRd (k23QB_closed r 0 tx) _ (genArgs N E C T r 0 tx).worker.mode (genArgs N E C T r 0 tx).worker.support (genArgs N E C T r 0 tx).worker.rounding plan))
      (writeback_rdRA (wbQ_QB N E C T r 0 tx)) (genArgs N E C T r 0 tx).signalRegion p hG
    rcases hW.reads { p.frame (.single default) with memory := m } hA q h with hl | ⟨hs, hreg⟩
    · exact .inl hl
    · exact .inr ⟨hs, rfl, hreg⟩
  · rw [genK23_program plan env σ₀ hr (by omega) htx] at h
    have hW := walk_storesG (NR := k23N2)
      (stmtFx_storesA (locT_closed r 0 tx) _ (allocQ_locT98 N E C T r 0 tx)
        (threadLibraryAt_contractsStore (locT_closed r 0 tx) _ (genArgs N E C T r 0 tx).worker.mode (genArgs N E C T r 0 tx).worker.support (genArgs N E C T r 0 tx).worker.rounding plan))
      (writeback_storesA (wbQ_locT98 N E C T r 0 tx)) (genArgs N E C T r 0 tx).signalRegion p hG
    exact .inl (hW.writes { p.frame (.single default) with memory := m } hB q h)

/-! ### `DD:73`–`DD:86` loads without `k23RO` (copies of round 97's lemmas) -/

/-- Round 91G. The loads of `DD:73`–`DD:86`: the thread's local cells, `per_expert_buffer` of rank
`r`, or column `tx` of `per_rank_buffer`. `k23Rd1` with `per_expert_buffer` in place of `k23RO`. -/
def k23Rd1T (N r tx : Nat) (p : Addr) : Prop :=
  LocT r 0 tx p ∨ (p.space = .global r ∧ (p.region = ⟨"per_expert_buffer"⟩ ∨ (tx < N ∧ ∃ j < N, p = prbAddr N r tx j)))

section SegT
variable {N E C A T r tx : Nat}

theorem loop73_inT {ctx : Worker} {lib : Ops.Library} (htx : tx < N) (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1T N r tx)
      (k23Wr1 N r tx) (stmtFx ctx loop73 lib) := by
  refine FxIn.loop (l := l73) (body := body73) rfl (fun f m h => h) ?_ ?_
  · intro f _ p ⟨v, hv, hp⟩
    simp [loopValues, l73] at hv
    rcases hv with rfl | rfl | rfl <;> simp [Expr.evalReads] at hp
  · intro f plan hf hpl x hx m
    rw [loopPlan73_eq hf.nr hpl] at hx
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hx
    have hj' := List.mem_range.1 hj
    have hpb : (⟨m, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))] ++ f.names, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
        `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])) := lk rfl hf.prb
    have ht : (⟨m, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))] ++ f.names, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
        `tx = some (.integer (tx : Int)) := lk rfl hf.tx
    have key : ∀ p, (p = prbAddr N r tx j ∨ p = prbAddr N r tx (j + 1)) → ∃ j' < N, p = prbAddr N r tx j' := by
      rintro p (rfl | rfl)
      · exact ⟨j, by omega, rfl⟩
      · exact ⟨j + 1, by omega, rfl⟩
    constructor
    · intro p hp
      obtain ⟨j', hj', rfl⟩ := key p (upd73_acc hpb ht lk_head htx (by omega) hN (.inl (stmts1_acc.1 hp)))
      exact .inr ⟨rfl, .inr ⟨htx, j', hj', rfl⟩⟩
    · intro p hp
      obtain ⟨j', hj', rfl⟩ := key p (upd73_acc hpb ht lk_head htx (by omega) hN (.inr (stmts1_acc.2 hp)))
      exact .inr ⟨rfl, .inl ⟨htx, j', hj', rfl⟩⟩

theorem eq73_inT {ctx : Worker} {lib : Ops.Library} (htx : tx < N) (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1T N r tx)
      (k23Wr1 N r tx) (stmtFx ctx eq73 lib) := by
  refine FxIn.branch (((tx : Nat) : Int) == ((r : Nat) : Int)) (fun f hf => eval_eq_ii hf.tx hf.rk)
    (fun f _ p hp => by simp [Expr.evalReads] at hp) (fun hb => ?_)
    (fun _ => by rw [stmtsFx_nil97]; exact FxIn.ok fun f h => h)
  have e : tx = r := by simpa using hb
  subst e
  rw [stmtsFx_cons97, stmtsFx_nil97]
  refine FxIn.seq ⟨keeps_seg97 s73 (by decide +kernel), fun f hf p hp => ?_, fun f hf p hp => ?_⟩
    (FxIn.ok fun f h => h)
  · have hN1 : f.names.lookup `num_ranks = some (.integer ((N - 1 + 1 : Nat) : Int)) := by
      rw [Nat.sub_add_cancel (by omega)]; exact hf.nr
    have c := indexCell_idx2e (g := f) (R := N) (C := N) (i := N - 1) (j := tx) hf.prb rfl
      (eval_sub1 hN1 (by omega)) (eval_ident hf.rk) (by omega) htx
    change p ∈ Expr.stepReads f s73 at hp
    simp only [s73, Expr.stepReads, Expr.evalReads, Expr.indexReads, c,
      Set.mem_union, Set.mem_empty_iff_false, Set.mem_singleton_iff, false_or, or_false] at hp
    subst hp
    exact .inr ⟨rfl, .inr ⟨htx, N - 1, by omega, by simp [view, prbAddr]⟩⟩
  · change p ∈ Expr.stepWrites f s73 at hp
    obtain ⟨h1, h2⟩ := indexCell_space hf.mrc hp
    exact .inr ⟨h1, .inr (.inl ⟨h2, rfl⟩)⟩

theorem prefix73_inT {ctx : Worker} {lib : Ops.Library} (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1T N r tx)
      (k23Wr1 N r tx) (stmtFx ctx prefix73 lib) := by
  rw [prefix73_eq]
  refine FxIn.branch (decide (tx < N)) (fun f hf => eval_lt_ii hf.tx hf.nr)
    (fun f _ p hp => by simp [Expr.evalReads] at hp) (fun hb => ?_)
    (fun _ => by rw [stmtsFx_nil97]; exact FxIn.ok fun f h => h)
  have htx : tx < N := by simpa using hb
  rw [stmtsFx_cons97, stmtsFx_cons97, stmtsFx_nil97]
  exact FxIn.seq (loop73_inT htx hN) (FxIn.seq (eq73_inT htx hN) (FxIn.ok fun f h => h))

theorem expert80_inT {lib : Ops.Library} :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1T N r tx)
      (k23Wr1 N r tx) (stmtFx (genArgs N E C T r 0 tx).worker expert80 lib) := by
  rw [expert80_eq]
  refine FxIn.branch (decide (tx < E / N)) (fun f hf => eval_lt_ii hf.tx hf.nle)
    (fun f _ p hp => by simp [Expr.evalReads] at hp) (fun hb => ?_)
    (fun _ => by rw [stmtsFx_nil97]; exact FxIn.ok fun f h => h)
  have htx : tx < E / N := by simpa using hb
  rw [stmtsFx_cons97, stmtsFx_cons97, stmtsFx_cons97, stmtsFx_cons97, stmtsFx_cons97, stmtsFx_nil97]
  have hA : FxIn (fun f => SegNames N E A r tx f.names) (K23SumF N E C A T r tx) (k23Rd1T N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker sumAlloc lib) := by
    refine ⟨fun f g hf h => ?_, fun f _ p hp => ?_, fun f _ p hp => ?_⟩
    · rw [sum_run] at h
      cases h
      exact ⟨segNames_from97 (ns := [`sum]) ⟨[(`sum, .region (sumRegion N E C T r tx))], rfl, by simp⟩ hf
        (by decide +kernel), lk_head⟩
    · exact (show p ∈ (∅ : Set Addr) from hp).elim
    · exact (show p ∈ (∅ : Set Addr) from hp).elim
  have hZ : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1T N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker sumZero lib) := by
    refine ⟨keeps_sum97 sumZero (by decide +kernel) (by decide +kernel), fun f _ p hp => ?_, fun f hf p hp => ?_⟩
    · change p ∈ Expr.stepReads f sumZero at hp
      simp [sumZero, Expr.stepReads, Expr.evalReads, Expr.indexReads] at hp
    · change p ∈ Expr.stepWrites f sumZero at hp
      exact .inl (sum_locT hf.2 hp)
  have hL : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1T N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker loop80 lib) := by
    refine FxIn.loop (l := l80) (body := [upd80]) rfl (fun f m h => h) ?_ ?_
    · intro f _ p ⟨v, hv, hp⟩
      simp [loopValues, l80] at hv
      rcases hv with rfl | rfl | rfl <;> simp [Expr.evalReads] at hp
    · intro f plan hf hpl x hx m
      rw [loopPlan80_eq hf.1.nr hpl] at hx
      obtain ⟨j, -, rfl⟩ := List.mem_map.1 hx
      have hs : (⟨m, [(`i, Expr.Scalar.integer (j : Int))] ++ f.names, [(`i, Expr.Scalar.integer (j : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
          `sum = some (.region (sumRegion N E C T r tx)) := lk rfl hf.2
      have hpe : (⟨m, [(`i, Expr.Scalar.integer (j : Int))] ++ f.names, [(`i, Expr.Scalar.integer (j : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
          `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])) := lk rfl hf.1.peb
      constructor
      · intro p hp
        have hp := stmts1_acc.1 hp
        change p ∈ Expr.stepReads _ upd80 at hp
        simp only [upd80, Expr.stepReads, Expr.evalReads, Expr.indexReads,
          Set.mem_union, Set.mem_empty_iff_false, false_or, or_false] at hp
        rcases hp with hp | hp
        · obtain ⟨h1, h2⟩ := indexCell_space hpe hp
          exact .inr ⟨h1, .inl (by rw [h2]; simp [view])⟩
        · exact .inl (sum_locT hs hp)
      · intro p hp
        have hp := stmts1_acc.2 hp
        change p ∈ Expr.stepWrites _ upd80 at hp
        exact .inl (sum_locT hs hp)
  have hC : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1T N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib) := by
    refine ⟨keeps_sum97 sumCeil (by decide +kernel) (by decide +kernel), fun f hf p hp => ?_, fun f hf p hp => ?_⟩
    · change p ∈ Expr.stepReads f sumCeil at hp
      simp only [sumCeil, Expr.stepReads, Expr.evalReads, Expr.indexReads, Expr.argReads,
        Set.mem_union, Set.mem_empty_iff_false, false_or, or_false] at hp
      exact .inl (sum_locT hf.2 hp)
    · change p ∈ Expr.stepWrites f sumCeil at hp
      exact .inl (sum_locT hf.2 hp)
  have hM : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1T N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker moeW lib) := by
    refine ⟨keeps_sum97 moeW (by decide +kernel) (by decide +kernel), fun f hf p hp => ?_, fun f hf p hp => ?_⟩
    · change p ∈ Expr.stepReads f moeW at hp
      simp only [moeW, Expr.stepReads, Expr.evalReads, Expr.indexReads,
        Set.mem_union, Set.mem_empty_iff_false, false_or, or_false] at hp
      exact .inl (sum_locT hf.2 hp)
    · change p ∈ Expr.stepWrites f moeW at hp
      have c := indexCell_idx1e (g := f) (L := E / N) (i := tx) hf.1.mrec rfl (eval_ident hf.1.tx) htx
      simp only [moeW, Expr.stepWrites, c, Set.mem_singleton_iff] at hp
      subst hp
      exact .inr ⟨rfl, .inr (.inr ⟨rfl, by simp [view]⟩)⟩
  exact FxIn.seq hA (FxIn.seq hZ (FxIn.seq hL (FxIn.seq hC (FxIn.seq hM (FxIn.ok fun f h => h.1)))))

/-- Round 97. **`DD:73`–`DD:86` at the cell level**, at every frame with `SegNames`. -/
theorem seg73_inT {lib : Ops.Library} (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1T N r tx)
      (k23Wr1 N r tx) (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] lib) := by
  rw [stmtsFx_cons97, stmtsFx_cons97, stmtsFx_nil97]
  exact FxIn.seq (prefix73_inT hN) (FxIn.seq expert80_inT (FxIn.ok fun f h => h))

end SegT

theorem k23_ne_bs {p : Addr} (h : p.region ∉ k23RO) : p.region ≠ ⟨"barrier_signal"⟩ :=
  fun e => h (by rw [e]; simp [k23RO])

/-- CANDIDATE (round 91G). **The `DD:73`–`DD:86` segment touches no `barrier_signal` cell**: loads by
`seg73_inT`, stores by `genK23_foot1` (a phase-1 store is outside `k23RO`, `k23PhFoot_w_notRO`). -/
theorem genK23_foot1T (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} {p : Cursor} (hr : r < N) (htx : tx < 128)
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ready (.ok p)))
    (hA : K23ArrHyp N E A r tx p) (m : DistState) {q : Addr} {k : AccessKind} {md : Dist.Mode}
    (hacc : (segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p) m).access q k md) :
    LocT r 0 tx q ∨ q.region ≠ ⟨"barrier_signal"⟩ := by
  rcases segOcc_access hacc with ⟨rfl, h⟩ | ⟨rfl, -⟩
  · obtain ⟨htodo, hsig, hpend, -, hL, -, -⟩ := hA
    have hcode : p.code = [prefix73, expert80] := by unfold Cursor.code; rw [htodo, hsig]; rfl
    have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
    have hn : Macro.anyNestedList (Cursor.site p.signals) [prefix73, expert80] = Bool.false := by rw [hsig]; rfl
    have hF := seg73_inT (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx)
      (lib := genLib plan N E C T r 0 tx) hN
    rw [genK23_program plan env σ₀ hr (by omega) htx, (program_eq_hides _ _ _ hh).1] at h
    rcases hF.reads (p.frame m) hL q ((seg_flat_acc hcode hn hpend m).1 h) with h | ⟨-, h | ⟨-, j, -, rfl⟩⟩
    · exact .inl h
    · exact .inr (by rw [h]; decide)
    · exact .inr (by simp [prbAddr])
  · rcases genK23_foot1 plan env σ₀ hN r tx p hr htx hreach hA m q .store md hacc with h | h
    · exact .inl h
    · exact .inr (k23_ne_bs (k23PhFoot_w_notRO h rfl))

/-- CANDIDATE (round 91G). **The `DD:91`–`DD:97` segment touches no `barrier_signal` cell**: the
`T.copy` loads `per_rank_buffer`, the `T.clear`s load nothing (the read half of `genK23_foot2`);
stores by `genK23_foot2`. -/
theorem genK23_foot2T (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hP : K23Plan plan N C) {r tx : Nat} {q : Cursor} (hr : r < N) (htx : tx < 128)
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ready (.ok q)))
    (h87 : K23P87 N C r tx q) (m : DistState) {p : Addr} {k : AccessKind} {md : Dist.Mode}
    (hacc : (segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok q) m).access p k md) :
    LocT r 0 tx p ∨ p.region ≠ ⟨"barrier_signal"⟩ := by
  rcases segOcc_access hacc with ⟨rfl, h⟩ | ⟨rfl, -⟩
  · obtain ⟨htodo, hsig, hpend, -, hL, -⟩ := h87
    have hcode : q.code = copy91 :: k23Clears := by unfold Cursor.code; rw [htodo, hsig]; rfl
    have hh : hidesL q.signals Bool.false q.todo = Bool.false := by rw [htodo, hsig]; rfl
    have hn : Macro.anyNestedList (Cursor.site q.signals) (copy91 :: k23Clears) = Bool.false := by rw [hsig]; rfl
    have hinv : ∀ s ∈ copy91 :: k23Clears, ∃ c args, s = Statement.invoke c args := by
      intro s hs; simp only [k23Clears, clearCall, copy91, List.mem_cons, List.not_mem_nil, or_false] at hs
      rcases hs with rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, _, rfl⟩
    have hp := hP r hr
    rw [genK23_program plan env σ₀ hr (by omega) htx, (program_eq_hides _ _ _ hh).1] at h
    obtain ⟨s, hs, G, hG, h⟩ := (invokes_acc _ hinv _ p).1 ((seg_flat_acc hcode hn hpend m).1 h)
    have hL' : Names91 N C r tx G.names := by rw [hG]; exact hL
    simp only [k23Clears, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl
    · change p ∈ (match contractFor _ G copy91 _ _ with | .ok k => k.reads G.memory | .error _ => ∅) at h
      rw [copy91_contract hL'.prb hL'.rpm] at h
      obtain ⟨j, -, rfl⟩ := h
      exact .inr (by rw [view_addrAt_region]; decide)
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.cso (hp _ (by simp [k23Dsts]))).1 h).elim
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.ceo (hp _ (by simp [k23Dsts]))).1 h).elim
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.chi (hp _ (by simp [k23Dsts]))).1 h).elim
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.cti (hp _ (by simp [k23Dsts]))).1 h).elim
  · rcases genK23_foot2 plan env σ₀ hP r tx q hr htx hreach h87 m p .store md hacc with h | h
    · exact .inl h
    · exact .inr (k23_ne_bs (k23PhFoot_w_notRO h rfl))

/-! ## Part 3: the phase link with the strong clause -/

section Link
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- Round 91G. **The order clause of a CTA 0 access**: a local cell, or not `barrier_signal`, and
either neither `per_rank_buffer` nor `per_expert_buffer`, or after the thread's patched `74`
return (half 1) at a position below `n`. -/
def K23Ord (r t n : Nat) (h : History) (p : Addr) : Prop :=
  LocT r 0 t p ∨ (p.region ≠ ⟨"barrier_signal"⟩ ∧
    ((p.region ≠ ⟨"per_rank_buffer"⟩ ∧ p.region ≠ ⟨"per_expert_buffer"⟩) ∨
      ∃ jr < n, (h[jr]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 1)))

/-- CANDIDATE (round 91G). **Both clauses at a configuration**: in every run from the int32 range,
every access of the segment of a ready CTA 0 thread satisfies the clause of `K23Ph0CR` and the
order clause `K23Ord` at the configuration's history. A copy of `genK23_ph0CR` on the strong walk
`genK23_walkPh2`; the three footprints are `genK23_plainFoot2`, `genK23_foot1`/`genK23_foot1T` and
`genK23_foot2`/`genK23_foot2T`, all proved. The return of half 1 is in the own trace `k23Own3`
(cursor after the patched `74` return) or `k23Own4 = k23Own3 ++ k23Seg87` (cursor after the `DD:87`
return): the own order puts the patched `74` return before the `DD:87` return. -/
theorem genK23_cfg2 {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {s : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    {r t : Nat} {pc : Except String Cursor} (hr : r < N) (ht : t < 128)
    (hpc : s.pc (genAgent r 0 t) = some (.ready pc)) {p : Addr} {k : AccessKind} {md : Dist.Mode}
    (hacc : (segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 t) pc s.mem).access p k md) :
    (LocT r 0 t p ∨ K23RO0 r p k ∨
      ((0 < Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) → ∃ jr < s.history.length,
          (s.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 t,
            SyncCut.half ⟨r, [0]⟩ 128 (2 * Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) - 1))) ∧
        K23PhFoot plan N C r (Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0)) t p k)) ∧
    K23Ord r t s.history.length s.history p := by
  have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r t hr ht
  have hreach := (run_reach run).1 _ _ hpc
  obtain ⟨-, -, main⟩ := Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T)
    (genK23_walkPh2 plan env σ₀ hS hP hr ht hNE (genAgent r 0 t, k23Arr r)) hG run
  have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr ht hNE hG run
  rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
  · have := (hpre.trans h5).length_le
    simp at this
  rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k', h1, -⟩ | h1 <;> rw [hpc] at h1 <;> cases h1
  have hA : ∀ X, done = X → Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) =
      Trace.arrivals X (genAgent r 0 t) (c114 r 0) := fun X hX => by rw [← k23_arrivals_own, e2, hX]
  have hmem : ∀ x ∈ done, ∃ jr < s.history.length, (s.history[jr]? >>= Occurrence.event?) = some x :=
    fun x hx => k23_trace_idx (by rw [← e2] at hx; exact List.mem_of_mem_filter hx)
  have hlen := congrArg List.length e1
  rcases w.head hreach with ⟨e, rfl⟩ | hst | ⟨p', rfl, hp'⟩ | ⟨hl, p', rfl, harr⟩ | ⟨hl, q, rfl, h87⟩
  · rcases k23Foot_error plan env σ₀ hr ht e (fun _ _ => False) s.mem p k md hacc with h | h
    · exact ⟨.inl h, .inl h⟩
    · exact h.elim
  · rcases k23Foot_start plan env σ₀ hN hS hr ht hst (fun _ _ => False) s.mem p k md hacc with h | h
    · exact ⟨.inl h, .inl h⟩
    · exact h.elim
  · rcases genK23_plainFoot2 plan env σ₀ hN hr ht hreach hp' s.mem hacc with h | ⟨hs, hk, hreg⟩
    · exact ⟨.inl h, .inl h⟩
    · simp only [k23RO2, List.mem_cons, List.not_mem_nil, or_false] at hreg
      refine ⟨.inr (.inl ⟨hs, hk, ?_⟩), .inr ⟨?_, .inl ⟨?_, ?_⟩⟩⟩ <;>
        rcases hreg with h | h <;> rw [h] <;> decide
  · have e3 : k23Own5 N E r t ++ [(genAgent r 0 t, k23Arr r)] =
        k23Own3 N E r t ++ (k23Seg87 r t ++ k23Seg99 N r t ++ [(genAgent r 0 t, k23Arr r)]) := by
      simp [k23Own5, k23Own4]
    rw [e3] at e1
    have hd : done = k23Own3 N E r t :=
      (List.append_inj e1 (by
        have := congrArg List.length e1
        simp only [List.length_append, List.length_cons, List.length_nil] at this hl ⊢; omega)).1.symm
    have ha := hA _ hd
    rw [k23Own3_arr] at ha
    have h1m : ∃ jr < s.history.length, (s.history[jr]? >>= Occurrence.event?) =
        some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 1) :=
      hmem _ (by rw [hd]; simp [k23Own3, k23Sync3])
    refine ⟨?_, ?_⟩
    · rcases genK23_foot1 plan env σ₀ hN r t p' hr ht hreach harr s.mem p k md hacc with h | h
      · exact .inl h
      · exact .inr (.inr ⟨fun _ => by rw [ha]; exact h1m, by rw [ha]; exact h⟩)
    · rcases genK23_foot1T plan env σ₀ hN hr ht hreach harr s.mem hacc with h | h
      · exact .inl h
      · exact .inr ⟨h, .inr h1m⟩
  · have e3 : k23Own5 N E r t ++ [(genAgent r 0 t, k23Arr r)] =
        k23Own4 N E r t ++ (k23Seg99 N r t ++ [(genAgent r 0 t, k23Arr r)]) := by
      simp [k23Own5]
    rw [e3] at e1
    have hd : done = k23Own4 N E r t :=
      (List.append_inj e1 (by
        have := congrArg List.length e1
        simp only [List.length_append, List.length_cons, List.length_nil] at this hl ⊢; omega)).1.symm
    have ha := hA _ hd
    rw [k23Own4_arr] at ha
    have h1m : ∃ jr < s.history.length, (s.history[jr]? >>= Occurrence.event?) =
        some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 1) :=
      hmem _ (by rw [hd]; simp [k23Own4, k23Own3, k23Sync3])
    refine ⟨?_, ?_⟩
    · rcases genK23_foot2 plan env σ₀ hP r t q hr ht hreach h87 s.mem p k md hacc with h | h
      · exact .inl h
      · exact .inr (.inr ⟨fun _ => by rw [ha]; exact hmem _ (by rw [hd]; simp [k23Own4, k23Seg87]),
          by rw [ha]; exact h⟩)
    · rcases genK23_foot2T plan env σ₀ hP hr ht hreach h87 s.mem hacc with h | h
      · exact .inl h
      · exact .inr ⟨h, .inr h1m⟩

/-- CANDIDATE (round 91G). **`K23Ph0R` holds in every run from the int32 range**, with no named
premise: `genK23_cfg2`'s first clause is `K23Ph0CR` (`k23Ph0R_of_C`). This discharges round 96's
`K23PlainFoot`/`K23Foot1` route and round 98's `K23OwnOK` for the purpose of the DRF. -/
theorem genK23_ph0R {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    K23Ph0R plan N C f :=
  k23Ph0R_of_C (fun _ _ rs _ _ _ hr ht hpc _ _ _ hacc => (genK23_cfg2 plan env σ₀ hN hS hP hNE hR rs hr ht hpc hacc).1) run

/-- CANDIDATE (round 91G). **(i) and (ii) on the run**: every access of a CTA 0 segment of thread
`t` of rank `r` at position `n` satisfies `K23Ord r t n`. That is, (i) it touches no
`barrier_signal` cell, and (ii) a `per_rank_buffer` or `per_expert_buffer` cell only after the
thread's patched `74` return (half 1), at a position below `n`. Proved from the code, with no
named premise. -/
theorem genK23_ord {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r t n : Nat} {o : Occurrence} (hr : r < N) (ht : t < 128) (ho : f.history[n]? = some o)
    (hs : isSegOf (genAgent r 0 t) o = Bool.true) {p : Addr} {k : AccessKind} {md : Dist.Mode}
    (hacc : o.access p k md) : K23Ord r t n f.history p := by
  obtain ⟨cs', s, pc, rs, hh, hpc, rfl⟩ := k23_run_seg run n o (genAgent r 0 t) (by simp [Launch.initial]) ho hs
  rcases (genK23_cfg2 plan env σ₀ hN hS hP hNE hR rs hr ht hpc hacc).2 with h | ⟨hb, h | ⟨jr, hjr, e⟩⟩
  · exact .inl h
  · exact .inr ⟨hb, .inl h⟩
  · have hjr' : jr < n := by rw [hh] at hjr; simp at hjr; omega
    refine .inr ⟨hb, .inr ⟨jr, hjr', ?_⟩⟩
    rw [hh, List.getElem?_take_of_lt hjr'] at e
    exact e

end Link



/-! ## Part 4: the event pairs, the premise `N ≤ 128` and the whole-history DRF -/

/-- **Named configuration premise `K23RanksLe128`** (round 91G). The number of ranks is at most the
`128` threads of CTA 0 (`DD:30`, `threads = 128`): the patched `73` acquire of rank `s` is made by
CTA 0 thread `s` (89E's acquire fold `genK23J_fold74`, premise `h128`). `K23Sizes` does not give it.

Limits-row draft (K23, configuration): "K23 DRF holds for `num_ranks ≤ 128`. The source's host side
allows at most 8 ranks (`buffer.py:57` at the pinned `9ba8a605`, recorded in `DeepEPInventory.md`
and `REPORT.md` (i)), so every supported configuration meets it. For `num_ranks > 128`, ranks
`s ≥ 128` have no CTA 0 thread `s` to make the patched `73` acquire load of `barrier_signal[s]`;
whether the acquire fold then fails is a candidate gap, not confirmed, and outside the source's
supported range." -/
def K23RanksLe128 (N : Nat) : Prop := N ≤ 128

/-- Round 91G. **A plain store of an event of `k23Own5` is the event `.access .store p .plain`.** -/
theorem k23DR2_own5_store {N E r t : Nat} {y : Agent × Event} (hy : y ∈ k23Own5 N E r t) {p : Addr}
    (hk : (AccessKind.store, p, Dist.Mode.plain) ∈ y.2.accesses) : y.2 = .access .store p .plain := by
  suffices H : ∀ y ∈ k23Own5 N E r t, ∀ p, (AccessKind.store, p, Dist.Mode.plain) ∈ y.2.accesses →
      y.2 = .access .store p .plain from H y hy p hk
  rw [k23I_own5_eq]
  unfold k23Mid k23Sync3 k23Seg87 k23Seg99 k23IArr k23IRet1
  by_cases h : t < N <;>
  simp only [h, ↓reduceIte, List.forall_mem_append, List.forall_mem_cons, List.forall_mem_map,
    List.mem_range, List.forall_mem_nil, k23DR_bcHalf_acc, k23DR_scHalf_acc, List.not_mem_nil,
    IsEmpty.forall_iff, implies_true, and_true, true_and] <;>
  and_intros <;>
  first
    | (intro p hk
       simp [ld72Ev, Event.accesses] at hk
       done)
    | (intro p hk
       rw [k23I2_rel_word] at hk
       simp [Event.accesses, Bump.accesses] at hk
       )
    | (intro p hk
       simp [Event.accesses] at hk
       subst hk
       rfl)
    | (intro v hv p hk
       simp [st68Tr, Event.accesses] at hk
       subst hk
       rfl)

/-- CANDIDATE (round 91G). **A plain store of an event occurrence is the event `.access .store p
.plain` of a CTA 0 thread `(r, t)`, and `K23DRAcc` holds of it** (as `genK23DR_evAcc`). -/
theorem genK23DR2_evStore (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {n : Nat} {o : Occurrence} (hn : f.history[n]? = some o)
    (hseg : ∀ a rd wr, o ≠ .segment a rd wr) {p : Addr} (hacc : o.access p .store .plain) :
    ∃ r t, r < N ∧ t < 128 ∧
      (f.history[n]? >>= Occurrence.event?) = some (genAgent r 0 t, .access .store p .plain) ∧
      K23DRAcc N E r t .store p .plain := by
  have ho := List.mem_of_getElem? hn
  cases o with
  | segment a rd wr => exact absurd rfl (hseg a rd wr)
  | delivered a t v => exact absurd rfl (genK23_noDelivered plan env σ₀ hN run _ ho a t v)
  | issued a e =>
    have hy : (e.actor, e.event) ∈ f.trace := List.mem_filterMap.2 ⟨_, ho, rfl⟩
    obtain ⟨r', bx', t', hr', hbx', ht', hy1⟩ := genK23_trace_agent plan env σ₀ hN run _ hy
    have hyo : (e.actor, e.event) ∈ ownOf (genAgent r' bx' t') f.trace :=
      List.mem_filter.2 ⟨hy, decide_eq_true hy1⟩
    have hacc' : (AccessKind.store, p, Dist.Mode.plain) ∈ e.event.accesses := hacc
    rcases Nat.eq_zero_or_pos bx' with h0 | hpos
    · subst h0
      have hl := genK23_cta0_link5 plan env σ₀ hS hP hr' ht' hNE
        (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r' t' hr' ht') run
      have ha : e.actor = genAgent r' 0 t' := hy1
      refine ⟨r', t', hr', ht', ?_, k23DR_own5_acc (hl.subset hyo) hacc'⟩
      rw [hn]
      show some (e.actor, e.event) = _
      rw [ha, show e.event = _ from k23DR2_own5_store (hl.subset hyo) hacc']
    · exfalso
      rcases mem_k23SegB ((hlink r' bx' t' hr' hpos hbx' ht').subset hyo) with e' | e' <;>
      · simp only [Prod.mk.injEq] at e'
        rw [e'.2, k23DR_scHalf_acc] at hacc'
        simp at hacc'

section Top
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 91G). **A CTA 0 segment and an event occurrence that touch one cell are
ordered from the event to the segment**, in every run from the int32 range, under `K23Roster` and
`K23RanksLe128`. By `genK23_ord`, the cell is no `barrier_signal` cell and, being an event's cell
(`genK23DR_evAcc`), it is a `DD:66`/`DD:68` plain store cell of the rank `r` of the segment
(`K23Ph0R`), whose thread `t` has returned from the patched `74` before the segment; 89E's acquire
fold `genK23J_fold74` orders the store before the segment. -/
theorem genK23DR2_segEv {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (h128 : K23RanksLe128 N) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {ns ne r t : Nat} {os oe : Occurrence} {p : Addr} {ks ke : AccessKind} {ms me : Dist.Mode}
    (hr : r < N) (ht : t < 128) (hns : f.history[ns]? = some os) (hs : isSegOf (genAgent r 0 t) os = Bool.true)
    (hne : f.history[ne]? = some oe) (hes : ∀ a rd wr, oe ≠ .segment a rd wr)
    (hsa : os.access p ks ms) (hea : oe.access p ke me) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p ne ns := by
  have hlink := genK23J_linkB plan env σ₀ hS run
  have hph := genK23_ph0R plan env σ₀ hN hS hP hNE hR run
  obtain ⟨r0, t0, -, -, -, -, A⟩ :=
    genK23DR_evAcc plan env σ₀ hN hS hP hNE hR run hlink (List.mem_of_getElem? hne) hes hea
  have hglob : ∃ d, p.space = .global d := by
    rcases A with ⟨-, hd, -⟩ | ⟨-, -, -, rfl | ⟨v, -, rfl⟩⟩
    · exact hd
    · exact ⟨_, rfl⟩
    · exact ⟨_, rfl⟩
  obtain ⟨d, hd⟩ := hglob
  have hnl : ¬ LocT r 0 t p := fun h => by unfold LocT at h; rw [hd] at h; cases h
  rcases genK23_ord plan env σ₀ hN hS hP hNE hR run hr ht hns hs hsa with hl | ⟨hbs, hreg | ⟨jr, hjr, hret⟩⟩
  · exact (hnl hl).elim
  · exfalso
    rcases A with ⟨hb', -⟩ | ⟨-, -, -, rfl | ⟨v, -, rfl⟩⟩
    · exact hbs hb'
    · exact hreg.1 rfl
    · exact hreg.2 rfl
  · rcases A with ⟨hb', -⟩ | ⟨rfl, rfl, -, -⟩
    · exact (hbs hb').elim
    obtain ⟨r'', t'', hr'', -, hev, A'⟩ := genK23DR2_evStore plan env σ₀ hN hS hP hNE hR run hlink hne hes hea
    have hrk : p.space = .global r := by
      rcases hph r t ns os hr ht hns hs p ks ms hsa with h | ⟨h, -⟩ | ⟨-, h, -⟩
      · exact (hnl h).elim
      · exact h
      · exact h
    have htr : t'' = r := by
      rcases A' with ⟨hb', -⟩ | ⟨-, -, -, rfl | ⟨v, -, rfl⟩⟩
      · exact (hbs hb').elim
      · simpa using hrk
      · simpa using hrk
    subst htr
    exact genK23J_fold74 plan env σ₀ hN hS hP hNE hro hR run h128 hr'' hr ht hev hret
      (by rw [hns]; exact seg_program hs) hjr p

/-- CANDIDATE (round 91G). **No `DataRace` in any run** of the generated K23 launch from the int32
range, under `K23Roster` and `K23RanksLe128`: two segments by `genK23_noRace_allR` (with
`K23Ph0R` proved, `genK23_ph0R`); two events by `genK23_noRace_ev`; a CTA `bx ≥ 1` segment and an
event by `genK23DR_noRace_bEv`; a CTA 0 segment and an event by `genK23DR2_segEv` (`HB.lt` when the
segment comes first). -/
theorem genK23DR2_noRace {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (h128 : K23RanksLe128 N) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ¬ DataRace (genK23Launch plan env σ₀ N E C A T) f.history := by
  have hlink := genK23J_linkB plan env σ₀ hS run
  have hph := genK23_ph0R plan env σ₀ hN hS hP hNE hR run
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, ha, hb, hw, hat, hhb⟩
  by_cases hxs : ∃ a rd wr, x = .segment a rd wr <;> by_cases hys : ∃ a rd wr, y = .segment a rd wr
  · obtain ⟨a, rd, wr, rfl⟩ := hxs
    obtain ⟨b, rd', wr', rfl⟩ := hys
    obtain ⟨r, bx, t, hr, hbx, ht, rfl⟩ := genK23_seg_agent plan env σ₀ run hx
    obtain ⟨r', bx', t', hr', hbx', ht', rfl⟩ := genK23_seg_agent plan env σ₀ run hy
    exact genK23_noRace_allR plan env σ₀ hN hS hP hNE hro hR run hlink hph hr hbx ht hr' hbx' ht' hij
      hx (by simp [isSegOf]) hy (by simp [isSegOf]) ⟨_, _, p, k, k', m, m', hx, hy, ha, hb, hw, hat, hhb⟩
  · obtain ⟨a, rd, wr, rfl⟩ := hxs
    have hys' : ∀ a rd wr, y ≠ .segment a rd wr := fun a rd wr e => hys ⟨a, rd, wr, e⟩
    obtain ⟨r, bx, t, hr, hbx, ht, rfl⟩ := genK23_seg_agent plan env σ₀ run hx
    have hs : isSegOf (genAgent r bx t) (.segment (genAgent r bx t) rd wr) = Bool.true := by
      simp [isSegOf]
    rcases Nat.eq_zero_or_pos bx with rfl | hpos
    · have := (genK23DR2_segEv plan env σ₀ hN hS hP hNE hro h128 hR run hr ht hx hs hy hys' ha hb).lt
      omega
    · exact genK23DR_noRace_bEv plan env σ₀ hN hS hP hNE hR run hlink hr hpos hbx ht hx hs hy hys' ha hb
  · obtain ⟨b, rd, wr, rfl⟩ := hys
    have hxs' : ∀ a rd wr, x ≠ .segment a rd wr := fun a rd wr e => hxs ⟨a, rd, wr, e⟩
    obtain ⟨r, bx, t, hr, hbx, ht, rfl⟩ := genK23_seg_agent plan env σ₀ run hy
    have hs : isSegOf (genAgent r bx t) (.segment (genAgent r bx t) rd wr) = Bool.true := by
      simp [isSegOf]
    rcases Nat.eq_zero_or_pos bx with rfl | hpos
    · exact hhb (genK23DR2_segEv plan env σ₀ hN hS hP hNE hro h128 hR run hr ht hy hs hx hxs' hb ha)
    · exact genK23DR_noRace_bEv plan env σ₀ hN hS hP hNE hR run hlink hr hpos hbx ht hy hs hx hxs' hb ha
  · exact genK23DR_noRace_ev plan env σ₀ hN hS hP hNE hR run hlink hij hx hy
      (fun a rd wr e => hxs ⟨a, rd, wr, e⟩) (fun a rd wr e => hys ⟨a, rd, wr, e⟩)
      ⟨p, k, k', m, m', ha, hb, hw, hat, hhb⟩

/-- CANDIDATE (round 91G). **K23's whole-history DRF**, in the shape of K22's
`k22_generated_drf_closed`: the generated K23 launch is `DRF` from every initial memory in the
int32 range. Premises: the launch sizes `hN`, `hS`, `hNE`, the fill plan `hP`, the input range
`hR`, the named barrier rosters `hro : K23Roster` and the named configuration premise
`h128 : K23RanksLe128 N`. `K23Ph0` (and round 96's `K23PlainFoot`/`K23Foot1`, round 98's
`K23OwnOK`) is not a premise: its use here, `K23Ph0R`, is proved (`genK23_ph0R`). -/
theorem genK23DR2_drf {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (h128 : K23RanksLe128 N) {σ : DistState} (hR : K23Range N E A B σ) :
    DRF (genK23Launch plan env σ₀ N E C A T) σ :=
  fun _ _ run => genK23DR2_noRace plan env σ₀ hN hS hP hNE hro h128 hR run

end Top

/-- CANDIDATE (round 91G). **Witness of `genK23DR2_drf`**: at two ranks (`N = E = 2`,
`C = A = T = 1`, `B = 1`), the fill plan `k23N2Plan`, the environment `k23N2Env e` (its rosters,
`k23N2_roster_sat`) and the initial memory `oneMem` (every cell the int32 `1`,
`k23N2_oneRange`), every premise of `genK23DR2_drf` holds, and so does its conclusion. -/
theorem genK23DR2_drf_witness (e : Dist.Launch Unit) (σ₀ : DistState) :
    (2 : Nat) < int32Limit ∧ K23Sizes 2 2 1 1 1 ∧ K23Plan k23N2Plan 2 1 ∧ (2 : Nat) ≤ 2 ∧
      K23Roster 2 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧ K23RanksLe128 2 ∧
      K23Range 2 2 1 1 oneMem ∧ DRF (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) oneMem :=
  have h1 : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  have h2 : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]
  have h3 : K23RanksLe128 2 := by norm_num [K23RanksLe128]
  ⟨h1, h2, k23Plan_sat 2 1 1, le_refl _, k23N2_roster_sat e σ₀, h3, k23N2_oneRange.1,
    genK23DR2_drf k23N2Plan (k23N2Env e) σ₀ h1 h2 (k23Plan_sat 2 1 1) (le_refl _) (k23N2_roster_sat e σ₀)
      h3 k23N2_oneRange.1⟩

/-! ## Axiom checks -/

#axiomsClean k23S1L_sub
#axiomsClean k23S1_sub2
#axiomsClean k23PlainB2_plain
#axiomsClean k23PlainB2_own
#axiomsClean units_plain2
#axiomsClean rb68_plain2
#axiomsClean cIt_plain2
#axiomsClean k72_plain2
#axiomsClean k23PhQ2_error
#axiomsClean k23PhQ2_start
#axiomsClean k23PhQ2_code
#axiomsClean k23PhQ2_arr
#axiomsClean k23PhQ2_p87
#axiomsClean genK23_uwalk_itersPh2
#axiomsClean genK23_uwalk_lt_tlPh2
#axiomsClean genK23_uwalk_gePh2
#axiomsClean genK23_uwalk99Ph2
#axiomsClean genK23_uwalk87Ph2
#axiomsClean genK23_uwalk71_lt5Ph2
#axiomsClean genK23_uwalk5Ph2
#axiomsClean genK23_walkPh2
#axiomsClean k23QB_closed
#axiomsClean allocQ_QB
#axiomsClean wbQ_QB
#axiomsClean genK23_start_SH2
#axiomsClean genK23_plainFoot2
#axiomsClean loop73_inT
#axiomsClean eq73_inT
#axiomsClean prefix73_inT
#axiomsClean expert80_inT
#axiomsClean seg73_inT
#axiomsClean k23_ne_bs
#axiomsClean genK23_foot1T
#axiomsClean genK23_foot2T
#axiomsClean genK23_cfg2
#axiomsClean genK23_ph0R
#axiomsClean genK23_ord
#axiomsClean k23DR2_own5_store
#axiomsClean genK23DR2_evStore
#axiomsClean genK23DR2_segEv
#axiomsClean genK23DR2_noRace
#axiomsClean genK23DR2_drf
#axiomsClean genK23DR2_drf_witness
#print axioms genK23DR2_drf
#print axioms genK23DR2_drf_witness

end VeriTile.Bench.DeepEP.GeneratedK23
