import bench.tilelang.deepep_v1.GeneratedK23TailDrf6

/-! # #2597 K23, round 96 B: the cursor-to-phase link of CTA 0

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. It imports round 95 B
(`GeneratedK23TailDrf6`).

**The walk with the phase clause.** `genK23_uwalk5Ph` (via `genK23_walkPh`) is a copy of
`genK23_uwalk5Q` with the clause `K23PhQ` in place of `K23PosQ`: every reachable program state of
CTA 0 thread `tx` is an error state, its start, a cursor with plain code (`k23PlainB`: no own
access to a buffer of `k23ShN` and no `T.copy`/`T.clear`), the cursor after the patched `74`
return (`K23ArrHyp`, rest `DD:87` onwards), or the cursor after the `DD:87` return (`K23P87`,
rest `DD:99` onwards).

**The phase.** At those two cursors the own trace is `k23Own3` (one `T.sync_threads` arrival,
`k23Own3_arr`, with its return) and `k23Own4` (two arrivals, `k23Own4_arr`, with the second
return). `genK23_ph0CR` proves `K23Ph0CR` (the configuration form of `K23Ph0` with the `k23RO`
loads phase-free) from three cursor-level footprints:
- `K23PlainFoot` (named, not proved): plain-code cursors touch local cells and `k23RO` loads;
- `K23Foot1` (named, not proved): the `DD:73`–`DD:86` segment touches local cells and phase-1 cells;
- `K23Foot2`: the `DD:91`–`DD:97` segment touches local cells and phase-2 cells; **proved**
  (`genK23_foot2`, from the `T.copy` and `T.clear` contracts).

**DRF.** `genK23_noRace_cta0R`, `genK23_noRace_allR` (under `K23Ph0R`), `genK23_noRace_allF`,
`genK23_noRace_segAllF` (under the three footprints) and `genK23_noRace_allG`,
`genK23_noRace_segAllG` (under `K23PlainFoot` and `K23Foot1`; `K23Foot2` discharged), each with
the seven premises of `genK23_noRace_segR`.

**Locality.** `genK23_alloc_locT`: every cell of a `k23Allocs` region (`T.alloc_var`/
`T.alloc_local`, which `stmtFx` binds through `allocFx`) is `LocT r bx tx`. That frames bind no
other non-global region is part of `K23PlainFoot`/`K23Foot1`.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The plain code of a cursor -/

/-- Round 96. The buffers two CTA 0 threads of one rank both touch with a write in some phase. -/
def k23ShN : List Name :=
  [`per_rank_buffer, `moe_recv_counter_mapped, `moe_recv_expert_counter_mapped, `rank_prefix_matrix,
   `channel_start_offset, `channel_end_offset, `channel_head_idx, `channel_tail_idx]

/-- Round 96. No name of `ns` is in `k23ShN`. -/
def k23ShOk (ns : List Name) : Bool := ns.all fun n => !k23ShN.contains n

/-- Round 96. A statement's own (not nested) accesses name no buffer of `k23ShN`, and it is no
`T.copy` or `T.clear` call. -/
def k23PlainS : Statement → Bool
  | .assign dst x => k23ShOk (dst.storeName ++ rdNP dst ++ rdNV x)
  | .update dst _ x => k23ShOk (dst.storeName ++ rdNU dst ++ rdNV x)
  | .invoke c _ => c != `T.copy && c != `T.clear
  | .branch c _ _ => k23ShOk (rdNV c)
  | _ => Bool.true

/-- Round 96. **Plain code**: every statement of `l`, at every depth, is `k23PlainS`. -/
def k23PlainB (l : List Statement) : Bool := (Statement.subsL l).all k23PlainS

theorem units_plain (B : List Statement) (hB : k23PlainB B = Bool.true) :
    ∀ vs : List Nat, k23PlainB (Unroll.units `i B vs) = Bool.true
  | [] => rfl
  | v :: vs => by
    have e : Statement.subsL (Unroll.units `i B (v :: vs)) =
        (Unroll.unit `i v B :: Statement.subsL B) ++ Statement.subsL (Unroll.units `i B vs) := rfl
    have ih := units_plain B hB vs
    unfold k23PlainB at hB ih ⊢
    rw [e, List.all_append, List.all_cons, hB, ih]; rfl

theorem rb68_plain (w : Int) : k23PlainB [rb68 w] = Bool.true := by
  unfold rb68; split <;> rfl

/-- Round 96. The code of a `DD:68` loop cursor is plain if the rest `R` is before its first site. -/
theorem cIt_plain (F : Expr.Frame) (v : Nat) (Rb : List Statement) (vs : List Nat) (R : List Statement)
    (hRb : k23PlainB Rb = Bool.true) (hR : k23PlainB (R.takeWhile fun s => !Cursor.site [] s) = Bool.true) :
    k23PlainB (cIt F v Rb vs R).code = Bool.true := by
  have hX : k23PlainB (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) = Bool.true := by
    have e : Statement.subsL (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) =
        (Unroll.unit `i v Rb :: Statement.subsL Rb) ++ Statement.subsL (Unroll.units `i body68 vs) := rfl
    have h2 := units_plain body68 rfl vs
    unfold k23PlainB at hRb h2 ⊢
    rw [e, List.all_append, List.all_cons, hRb, h2]; rfl
  apply List.all_eq_true.2
  intro t ht
  rcases tw_append_mem (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) R ht with h | h
  · exact List.all_eq_true.1 hX t h
  · exact List.all_eq_true.1 hR t h

/-- Round 96. The cursor after a `T.ld` acquire returned `i`: `asg73` then the code of `q`. -/
theorem k72_plain (q : Cursor) (i : Int) (h : k23PlainB q.code = Bool.true) :
    k23PlainB ({q with todo := asg73 (MemCut.literal i) :: q.todo} : Cursor).code = Bool.true := by
  unfold Cursor.code
  rw [tw_cons _ (site_asg73_lit _ _)]
  have ha : k23PlainS (asg73 (MemCut.literal i)) = Bool.true := by
    unfold MemCut.literal; split <;> rfl
  have e : ∀ L : List Statement, Statement.subsL (asg73 (MemCut.literal i) :: L) =
      asg73 (MemCut.literal i) :: Statement.subsL L := fun L => by
    unfold MemCut.literal; split <;> rfl
  unfold k23PlainB at h ⊢
  rw [e, List.all_cons, ha, Bool.true_and]
  exact h

/-! ## The clause: plain code, or the two cursors with shared cells, at their positions -/

/-- Round 96. The cursor after the `DD:87` return, before `DD:91` (`genK23_uwalk99`'s hypotheses). -/
def K23P87 (N C r tx : Nat) (q : Cursor) : Prop :=
  q.todo = rest87 ∧ q.signals = [] ∧ q.pending = none ∧ q.terminal = none ∧ Names91 N C r tx q.names ∧
    q.names.lookup SyncCut.phaseName = some (.integer 4)

/-- Round 96. **The phase clause of a CTA 0 cursor** with walked rest `w`: a reachable program
state is an error state, the start, a cursor with plain code, the cursor after the patched `74`
return (`K23ArrHyp`) with the rest `DD:87` onwards, or the cursor after the `DD:87` return
(`K23P87`) with the rest `DD:99` onwards. -/
def K23PhQ (l : Dist.Launch (Except String Cursor)) (N E C A r tx : Nat) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  PCReach l (genAgent r 0 tx) (.ready pc) →
    (∃ e, pc = .error e) ∨ l.start (genAgent r 0 tx) = some pc ∨
    (∃ p, pc = .ok p ∧ k23PlainB p.code = Bool.true) ∨
    (w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 ∧ ∃ p, pc = .ok p ∧ K23ArrHyp N E A r tx p) ∨
    (w.length = (k23Seg99 N r tx).length + 1 ∧ ∃ q, pc = .ok q ∧ K23P87 N C r tx q)

/-- Round 96. The last disjunct of five (no `.inr` chain). -/
theorem k23_or5 {a b c d e : Prop} (h : e) : a ∨ b ∨ c ∨ d ∨ e := by simp [h]

/-- Round 96. The fifth disjunct of six (no `.inr` chain). -/
theorem k23_or56 {a b c d e f : Prop} (h : e) : a ∨ b ∨ c ∨ d ∨ e ∨ f := by simp [h]

/-- Round 96. The last disjunct of six (no `.inr` chain). -/
theorem k23_or6 {a b c d e f : Prop} (h : f) : a ∨ b ∨ c ∨ d ∨ e ∨ f := by simp [h]

theorem k23PhQ_error {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} (e : String) (w : Trace) :
    K23PhQ l N E C A r tx w (.error e) := fun _ => .inl ⟨e, rfl⟩

theorem k23PhQ_start {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {pc : Except String Cursor}
    (hs : l.start (genAgent r 0 tx) = some pc) (w : Trace) : K23PhQ l N E C A r tx w pc :=
  fun _ => .inr (.inl hs)

theorem k23PhQ_code {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {p : Cursor}
    (h : k23PlainB p.code = Bool.true) (w : Trace) : K23PhQ l N E C A r tx w (.ok p) :=
  fun _ => .inr (.inr (.inl ⟨p, rfl, h⟩))

theorem k23PhQ_arr {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {w : Trace} {p : Cursor}
    (hl : w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1) (h : K23ArrHyp N E A r tx p) :
    K23PhQ l N E C A r tx w (.ok p) :=
  fun _ => .inr (.inr (.inr (.inl ⟨hl, p, rfl, h⟩)))

theorem k23PhQ_p87 {l : Dist.Launch (Except String Cursor)} {N E C A r tx : Nat} {w : Trace} {q : Cursor}
    (hl : w.length = (k23Seg99 N r tx).length + 1) (h : K23P87 N C r tx q) :
    K23PhQ l N E C A r tx w (.ok q) :=
  fun _ => k23_or5 ⟨hl, q, rfl, h⟩

set_option hygiene false in
/-- Round 96. The phase clause at a cursor of the walks (`k23q` with plain code). -/
macro "k23ph" : tactic => `(tactic| first
  | exact k23PhQ_error _ _
  | exact k23PhQ_code rfl _
  | exact k23PhQ_code (cIt_plain _ _ _ _ _ (rb68_plain _) ‹_›) _
  | exact k23PhQ_code (cIt_plain _ _ _ _ _ rfl ‹_›) _
  | exact k23PhQ_code (cIt_plain _ _ _ _ _ (rb68_plain _) rfl) _
  | exact k23PhQ_code (k72_plain _ _ rfl) _
  | exact k23PhQ_code (by unfold Cursor.code; rw [‹Cursor.todo _ = _›, ‹Cursor.signals _ = _›]; rfl) _
  | exact k23PhQ_start ‹_› _)

/-! ## The walk with the phase clause (a copy of `genK23_uwalk5Q`) -/

theorem genK23_uwalk_itersPh (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : k23PlainB (R.takeWhile fun s => !Cursor.site [] s) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (by k23ph) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersPh plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlPh (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok p)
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
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (by k23ph) (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (by k23ph) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersPh plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_gePh (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk99Ph (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) (hz : z.length = 1) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons (k23PhQ_p87 (by simp [k23Seg99, hlt, hz]) ⟨htodo, hsig, hpend, hterm, hL, hsph⟩) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons (by k23ph) (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact .stop (by k23ph) fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact .stop (by k23ph) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons (k23PhQ_p87 (by simp [k23Seg99, hlt, hz]) ⟨htodo, hsig, hpend, hterm, hL, hsph⟩) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons (by k23ph) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact .stop (by k23ph) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

theorem genK23_uwalk87Ph (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (k23PhQ_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩) (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5Ph (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (by k23ph) (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop (by k23ph) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (by k23ph) (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87Ph plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99Ph plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0] rfl))

theorem genK23_uwalk5Ph (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop (by k23ph) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlPh plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5Ph plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_gePh plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87Ph plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99Ph plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0] rfl))



/-- CANDIDATE (round 96). **The walk with the phase clause**: every start of CTA 0 thread `tx`
walks `k23Own5 ++ [z0]` under `K23G4`, with `K23PhQ` at every program state it reaches. -/
theorem genK23_walkPh (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) :
    ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
        (K23PhQ (genK23Launch plan env σ₀ N E C A T) N E C A r tx) pc (k23Own5 N E r tx ++ [z0]) := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  exact fun pc hs => genK23_uwalk5Ph plan env σ₀ hS hP hr htx hNE pc hs z0

/-! ## The cursor-level footprints -/

/-- Round 96. A load of a `k23RO` buffer of rank `r`. -/
def K23RO0 (r : Nat) (p : Addr) (k : AccessKind) : Prop := p.space = .global r ∧ k = .load ∧ p.region ∈ k23RO

/-- Round 96. Every access of the segment of `pc`, at every memory, is to a local cell of thread
`tx` of CTA `(r, 0)` or satisfies `F`. -/
def K23FootAt (l : Dist.Launch (Except String Cursor)) (r tx : Nat) (pc : Except String Cursor)
    (F : Addr → AccessKind → Prop) : Prop :=
  ∀ m p k md, (segOcc l (genAgent r 0 tx) pc m).access p k md → LocT r 0 tx p ∨ F p k

/-- **Named premise `K23PlainFoot`** (round 96; not proved here). A reachable CTA 0 cursor with plain
code (`k23PlainB`), other than the start, touches only local cells of its thread and loads of the
`k23RO` buffers of its rank. -/
def K23PlainFoot (N : Nat) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r tx p, r < N → tx < 128 → PCReach l (genAgent r 0 tx) (.ready (.ok p)) →
    l.start (genAgent r 0 tx) ≠ some (.ok p) → k23PlainB p.code = Bool.true → K23FootAt l r tx (.ok p) (K23RO0 r)

/-- **Named premise `K23Foot1`** (round 96; not proved here). The segment of the cursor after the
patched `74` return (`DD:73`–`DD:86`) touches only local cells and the phase-1 footprint. -/
def K23Foot1 (plan : Ops.FillPlan) (N E C A : Nat) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r tx p, r < N → tx < 128 → PCReach l (genAgent r 0 tx) (.ready (.ok p)) → K23ArrHyp N E A r tx p →
    K23FootAt l r tx (.ok p) (K23PhFoot plan N C r 1 tx)

/-- **Named premise `K23Foot2`** (round 96). The segment of the cursor after the `DD:87` return
(`DD:91`–`DD:97`) touches only local cells and the phase-2 footprint. -/
def K23Foot2 (plan : Ops.FillPlan) (N C : Nat) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r tx q, r < N → tx < 128 → PCReach l (genAgent r 0 tx) (.ready (.ok q)) → K23P87 N C r tx q →
    K23FootAt l r tx (.ok q) (K23PhFoot plan N C r 2 tx)

theorem segOcc_access {P : Type} {l : Launch P} {a : Agent} {pc : P} {m : DistState} {p : Addr}
    {k : AccessKind} {md : Dist.Mode} (h : (segOcc l a pc m).access p k md) :
    (k = .load ∧ p ∈ ((l.program a).segment pc).reads m) ∨ (k = .store ∧ p ∈ ((l.program a).segment pc).writes m) := by
  unfold segOcc at h
  cases k <;> cases md <;> simp only [Occurrence.access] at h
  · exact .inl ⟨rfl, h⟩
  · exact .inr ⟨rfl, h⟩

theorem k23Foot_error (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (e : String) (F : Addr → AccessKind → Prop) :
    K23FootAt (genK23Launch plan env σ₀ N E C A T) r tx (.error e) F := by
  intro m p k md h
  rcases segOcc_access h with ⟨-, h⟩ | ⟨-, h⟩ <;>
  · rw [genK23_program plan env σ₀ hr (by omega) htx] at h
    simp [Unroll.program] at h

theorem k23Foot_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r tx : Nat} (hr : r < N)
    (htx : tx < 128) {pc : Except String Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (F : Addr → AccessKind → Prop) :
    K23FootAt (genK23Launch plan env σ₀ N E C A T) r tx pc F := by
  intro m p k md h
  rcases segOcc_access h with ⟨-, h⟩ | ⟨-, h⟩
  · exact (genK23_start0_reads plan env σ₀ hN hS hr htx hs m p h).elim
  · exact .inl (genK23_start0_writes plan env σ₀ hN hS hr htx hs m p h)

/-! ## The phase at the two cursors -/

theorem k23Mid_arr0 (N E r tx : Nat) : Trace.arrivals (k23Mid N E r tx) (genAgent r 0 tx) (c114 r 0) = 0 := by
  unfold Trace.arrivals
  rw [List.countP_eq_zero]
  intro y hy
  have hq := (quiet_of_count (k23Mid_quiet N E r tx y hy)).1
  simp only [decide_eq_true_eq, not_and]
  intro _ hb
  obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.1 hb
  exact hq b hb' (by rw [hbc]; simp [SyncCut.phaseObject, Counter.IsBarrier])

/-- Round 96. Through the patched `74` return a CTA 0 thread has one `T.sync_threads` arrival. -/
theorem k23Own3_arr (N E r tx : Nat) : Trace.arrivals (k23Own3 N E r tx) (genAgent r 0 tx) (c114 r 0) = 1 := by
  have hm := k23Mid_arr0 N E r tx
  unfold Trace.arrivals at hm ⊢
  rw [k23Own3, k23Own, List.countP_append, List.countP_append, List.countP_append, hm]
  unfold k23Sync3
  split <;> simp [BlocksCut.half, SyncCut.half, Event.bump?, ld72Ev, BlocksCut.counter, SyncCut.phaseObject]

/-- Round 96. Through the `DD:87` return a CTA 0 thread has two `T.sync_threads` arrivals. -/
theorem k23Own4_arr (N E r tx : Nat) : Trace.arrivals (k23Own4 N E r tx) (genAgent r 0 tx) (c114 r 0) = 2 := by
  have h3 := k23Own3_arr N E r tx
  unfold Trace.arrivals at h3 ⊢
  rw [k23Own4, List.countP_append, h3]
  simp [k23Seg87, SyncCut.half, Event.bump?, SyncCut.phaseObject]

theorem k23_trace_idx {P : Type} {s : Config P} {x : Agent × Event} (h : x ∈ s.trace) :
    ∃ jr < s.history.length, (s.history[jr]? >>= Occurrence.event?) = some x := by
  have h' : x ∈ s.history.filterMap Occurrence.event? := h
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.1 h'
  obtain ⟨jr, hjr, e⟩ := List.getElem_of_mem ho
  exact ⟨jr, hjr, by rw [List.getElem?_eq_getElem hjr, e]; exact he⟩

/-! ## The obligation with phase-free loads of `k23RO` -/

/-- Round 96. **`K23Ph0` with phase-free `k23RO` loads** (on the run `f`): an access of a CTA 0
segment is local, a load of a `k23RO` buffer of its rank (at any phase), or as in `K23Ph0`. -/
def K23Ph0R (plan : Ops.FillPlan) (N C : Nat) (f : Config (Except String Cursor)) : Prop :=
  ∀ r t n o, r < N → t < 128 → f.history[n]? = some o → isSegOf (genAgent r 0 t) o = Bool.true →
    ∀ p k md, o.access p k md → LocT r 0 t p ∨ K23RO0 r p k ∨
      ((0 < k23A0 f.history r t n → ∃ jr < n, (f.history[jr]? >>= Occurrence.event?) =
          some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 (2 * k23A0 f.history r t n - 1))) ∧
        K23PhFoot plan N C r (k23A0 f.history r t n) t p k)

/-- Round 96. `K23Ph0R` at the configuration form (`K23Ph0C` with phase-free `k23RO` loads). -/
def K23Ph0CR (plan : Ops.FillPlan) (N C : Nat) (l : Launch (Except String Cursor)) (σ : DistState) : Prop :=
  ∀ sched s, Run l (l.initial σ) sched s → ∀ r t pc, r < N → t < 128 → s.pc (genAgent r 0 t) = some (.ready pc) →
    ∀ p k md, (segOcc l (genAgent r 0 t) pc s.mem).access p k md → LocT r 0 t p ∨ K23RO0 r p k ∨
      ((0 < Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) → ∃ jr < s.history.length,
          (s.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 t,
            SyncCut.half ⟨r, [0]⟩ 128 (2 * Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) - 1))) ∧
        K23PhFoot plan N C r (Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0)) t p k)

/-- CANDIDATE (round 96). `K23Ph0R` from its configuration form (`k23Ph0_of_C`). -/
theorem k23Ph0R_of_C {plan : Ops.FillPlan} {N C : Nat} {l : Launch (Except String Cursor)} {σ : DistState}
    (hC : K23Ph0CR plan N C l σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run l (l.initial σ) sched f) : K23Ph0R plan N C f := by
  intro r t n o hr ht ho hs p k md hacc
  obtain ⟨cs', s, pc, rs, hh, hpc, rfl⟩ := k23_run_seg run n o (genAgent r 0 t) (by simp [Launch.initial]) ho hs
  have hA : k23A0 f.history r t n = Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) := by
    simp only [k23A0, k23I2T, Machine.trace, hh]
  rcases hC _ s rs r t pc hr ht hpc p k md hacc with hl | hro | ⟨hret, hf⟩
  · exact .inl hl
  · exact .inr (.inl hro)
  · refine .inr (.inr ⟨fun h0 => ?_, hA ▸ hf⟩)
    rw [hA] at h0 ⊢
    obtain ⟨jr, hjr, e⟩ := hret h0
    refine ⟨jr, by rw [hh] at hjr; simp at hjr; omega, ?_⟩
    rw [hh, List.getElem?_take_of_lt (by rw [hh] at hjr; simp at hjr; omega)] at e
    exact e

/-! ## The configuration form from the walk -/

section Reduce
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 96). **`K23Ph0CR` from the three cursor-level footprints**, in every run from the
int32 range: the walk with the phase clause (`genK23_walkPh`, `Run.k23_linkQ`) puts a ready CTA 0
thread at an error state, its start, plain code, the cursor after the patched `74` return with own
trace `k23Own3` (one arrival, its return included), or the cursor after the `DD:87` return with own
trace `k23Own4` (two arrivals, the second return included). `K23G4` along the run is
`genK23_hG_range` with `genK23_restCol`, `genK23_restColG`. -/
theorem genK23_ph0CR {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    (hpl : K23PlainFoot N (genK23Launch plan env σ₀ N E C A T))
    (hf1 : K23Foot1 plan N E C A (genK23Launch plan env σ₀ N E C A T))
    (hf2 : K23Foot2 plan N C (genK23Launch plan env σ₀ N E C A T)) :
    K23Ph0CR plan N C (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched s run r t pc hr ht hpc p k md hacc
  have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r t hr ht
  have hreach := (run_reach run).1 _ _ hpc
  obtain ⟨-, -, main⟩ := Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T)
    (genK23_walkPh plan env σ₀ hS hP hr ht hNE (genAgent r 0 t, k23Arr r)) hG run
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
    · exact .inl h
    · exact h.elim
  · rcases k23Foot_start plan env σ₀ hN hS hr ht hst (fun _ _ => False) s.mem p k md hacc with h | h
    · exact .inl h
    · exact h.elim
  · by_cases hst : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 t) = some (.ok p')
    · rcases k23Foot_start plan env σ₀ hN hS hr ht hst (fun _ _ => False) s.mem p k md hacc with h | h
      · exact .inl h
      · exact h.elim
    · rcases hpl r t p' hr ht hreach hst hp' s.mem p k md hacc with h | h
      · exact .inl h
      · exact .inr (.inl h)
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
    rcases hf1 r t p' hr ht hreach harr s.mem p k md hacc with h | h
    · exact .inl h
    · refine .inr (.inr ⟨fun _ => ?_, by rw [ha]; exact h⟩)
      rw [ha]
      exact hmem _ (by rw [hd]; simp [k23Own3, k23Sync3])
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
    rcases hf2 r t q hr ht hreach h87 s.mem p k md hacc with h | h
    · exact .inl h
    · refine .inr (.inr ⟨fun _ => ?_, by rw [ha]; exact h⟩)
      rw [ha]
      exact hmem _ (by rw [hd]; simp [k23Own4, k23Seg87])

end Reduce

/-! ## DRF under `K23Ph0R` -/

theorem k23PhFoot_w_notRO {plan : Ops.FillPlan} {N C r ph t : Nat} {p : Addr} {k : AccessKind}
    (h : K23PhFoot plan N C r ph t p k) (hw : k.writes = Bool.true) : p.region ∉ k23RO := by
  obtain ⟨-, h⟩ := h
  rcases h with ⟨rfl, -⟩ | ⟨-, -, j, -, rfl⟩ | ⟨-, h, -⟩ | ⟨-, h, -⟩ | ⟨-, rfl, -⟩ | ⟨-, h⟩
  · simp [AccessKind.writes] at hw
  · simp [prbAddr, k23RO]
  · rw [h]; decide
  · rw [h]; decide
  · simp [AccessKind.writes] at hw
  · exact k23Sh2_notRO h

section DRF
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 96). `genK23_noRace_cta0` under `K23Ph0R`: a `k23RO` load meets no write of a
local cell, another `k23RO` load, or a `K23PhFoot` write (`k23PhFoot_w_notRO`). -/
theorem genK23_noRace_cta0R {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (hph : K23Ph0R plan N C f) {r t t' : Nat} (hr : r < N) (ht : t < 128)
    (ht' : t' < 128) (htt : t ≠ t') {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r 0 t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r 0 t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  rintro ⟨x, y, p, k, k', m, m', hx, hy, ha, hb, hw, -, hhb⟩
  rw [hoi, Option.some.injEq] at hx
  rw [hoj, Option.some.injEq] at hy
  subst hx hy
  rcases hph r t i oi hr ht hoi hsi p k m ha with hl | hq | ⟨hri, hfi⟩ <;>
  rcases hph r t' j oj hr ht' hoj hsj p k' m' hb with hl' | hq' | ⟨hrj, hfj⟩
  · unfold LocT at hl hl'
    rw [hl] at hl'
    simp only [Space.local.injEq] at hl'
    exact htt hl'.2
  · have h1 := hq'.1; unfold LocT at hl; rw [hl] at h1; cases h1
  · have h1 := hfj.1; unfold LocT at hl; rw [hl] at h1; cases h1
  · have h1 := hq.1; unfold LocT at hl'; rw [hl'] at h1; cases h1
  · rw [hq.2.1, hq'.2.1] at hw; simp [AccessKind.writes] at hw
  · rw [hq.2.1] at hw
    exact k23PhFoot_w_notRO hfj (by simpa [AccessKind.writes] using hw) hq.2.2
  · have h1 := hfi.1; unfold LocT at hl'; rw [hl'] at h1; cases h1
  · rw [hq'.2.1] at hw
    exact k23PhFoot_w_notRO hfi (by simpa [AccessKind.writes] using hw) hq'.2.2
  · have hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 t') := by
      rw [hoj]; simp [seg_program hsj]
    rcases Nat.lt_trichotomy (k23A0 f.history r t i) (k23A0 f.history r t' j) with hlt | heq | hgt
    · obtain ⟨jr, hjr, hret⟩ := hrj (by omega)
      exact hhb (genK23_ph_hb plan env σ₀ hN hS hP hNE hro hR run hlink hr ht ht' hoi hsi hj hlt hjr hret p)
    · rw [← heq] at hfj
      exact k23PhFoot_disj htt hfi hfj hw
    · obtain ⟨jr, hjr, hret⟩ := hri (by omega)
      have := genK23_ph_ge plan env σ₀ hN hS hP hNE hro hR run hlink hr ht' (by omega) hret
        (show jr ≤ j by omega)
      omega

/-- CANDIDATE (round 96). `genK23_noRace_all` under `K23Ph0R`. -/
theorem genK23_noRace_allR {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (hph : K23Ph0R plan N C f) {r bx t r' bx' t' : Nat} (hr : r < N)
    (hbx : bx < N + 1) (ht : t < 128) (hr' : r' < N) (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  by_cases hcase : bx = 0 ∧ bx' = 0 ∧ r = r' ∧ t ≠ t'
  · obtain ⟨rfl, rfl, rfl, htt⟩ := hcase
    exact genK23_noRace_cta0R plan env σ₀ hN hS hP hNE hro hR run hlink hph hr ht ht' htt hij hoi hsi hoj hsj
  · exact genK23_noRace_segR plan env σ₀ hN hS hP hNE hro hR run hlink hr hbx ht hr' hbx' ht' hcase hij
      hoi hsi hoj hsj

/-- CANDIDATE (round 96). **DRF of every segment pair, with the phase obligation reduced to three
cursor-level footprints**: `genK23_noRace_all` with `hph : K23Ph0` replaced by `K23PlainFoot`,
`K23Foot1`, `K23Foot2` (`genK23_ph0CR`, `k23Ph0R_of_C`, `genK23_noRace_allR`). -/
theorem genK23_noRace_allF {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hpl : K23PlainFoot N (genK23Launch plan env σ₀ N E C A T))
    (hf1 : K23Foot1 plan N E C A (genK23Launch plan env σ₀ N E C A T))
    (hf2 : K23Foot2 plan N C (genK23Launch plan env σ₀ N E C A T)) {r bx t r' bx' t' : Nat} (hr : r < N)
    (hbx : bx < N + 1) (ht : t < 128) (hr' : r' < N) (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_allR plan env σ₀ hN hS hP hNE hro hR run hlink
    (k23Ph0R_of_C (genK23_ph0CR plan env σ₀ hN hS hP hNE hR hpl hf1 hf2) run) hr hbx ht hr' hbx' ht' hij
    hoi hsi hoj hsj

/-- CANDIDATE (round 96). `genK23_noRace_segAll` with `K23Ph0` replaced by the three cursor-level
footprints. -/
theorem genK23_noRace_segAllF {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hpl : K23PlainFoot N (genK23Launch plan env σ₀ N E C A T))
    (hf1 : K23Foot1 plan N E C A (genK23Launch plan env σ₀ N E C A T))
    (hf2 : K23Foot2 plan N C (genK23Launch plan env σ₀ N E C A T)) {i j : Nat} {a b : Agent}
    {rd wr rd' wr' : Set Addr} (hij : i < j)
    (hoi : f.history[i]? = some (.segment a rd wr)) (hoj : f.history[j]? = some (.segment b rd' wr')) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  obtain ⟨r, bx, t, hr, hbx, ht, rfl⟩ := genK23_seg_agent plan env σ₀ run hoi
  obtain ⟨r', bx', t', hr', hbx', ht', rfl⟩ := genK23_seg_agent plan env σ₀ run hoj
  exact genK23_noRace_allF plan env σ₀ hN hS hP hNE hro hR run hlink hpl hf1 hf2 hr hbx ht hr' hbx' ht' hij
    hoi (by simp [isSegOf]) hoj (by simp [isSegOf])

end DRF

/-! ## `K23Foot2` proved: the phase-2 segment `DD:91`–`DD:97` -/

/-- Round 96. **The footprint of a flat cursor's segment** is that of its code, at the cursor's
frame with the memory. -/
theorem seg_flat_acc {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {code : List Statement}
    (hcode : p.code = code) (hn : Macro.anyNestedList (Cursor.site p.signals) code = Bool.false)
    (hp : p.pending = none) (m : DistState) {q : Addr} :
    (q ∈ ((Nested.program ctx layout lib).segment (.ok p)).reads m → q ∈ (stmtsFx ctx code lib).reads (p.frame m)) ∧
    (q ∈ ((Nested.program ctx layout lib).segment (.ok p)).writes m → q ∈ (stmtsFx ctx code lib).writes (p.frame m)) := by
  have hloc : p.localPrefix = .ok code := by
    unfold Cursor.localPrefix; rw [hcode, hn]; rfl
  have hw : Nested.walk ctx layout p lib = Nested.flat ctx layout p lib := by
    unfold Nested.walk; rw [if_neg (by rw [hcode, hn]; decide)]
  constructor
  · intro h
    change q ∈ (Nested.walk ctx layout p lib).fx.reads (p.frame m) at h
    rw [hw] at h
    change q ∈ (p.checkedEffect ctx layout lib).reads (p.frame m) at h
    unfold Cursor.checkedEffect Cursor.effect at h
    rw [hloc, hp] at h
    simp only [Fx.seq, Fx.cond, Set.mem_union] at h
    rcases h with (h | h) | h
    · simp [LocalWord.writeback, Fx.ok] at h
    · exact h
    · revert h; split <;> (try split) <;> simp [Fx.ok]
  · intro h
    change q ∈ (Nested.walk ctx layout p lib).fx.writes (p.frame m) at h
    rw [hw] at h
    change q ∈ (p.checkedEffect ctx layout lib).writes (p.frame m) at h
    unfold Cursor.checkedEffect Cursor.effect at h
    rw [hloc, hp] at h
    simp only [Fx.seq, Fx.cond, Set.mem_union] at h
    rcases h with (h | h) | h
    · simp [LocalWord.writeback, Fx.ok] at h
    · exact h
    · revert h; split <;> (try split) <;> simp [Fx.ok]

theorem invoke_names {ctx : Worker} {lib : Ops.Library} {c : Name} {args : List Argument}
    {G G' : Expr.Frame} (h : (stmtFx ctx (.invoke c args) lib).run G = .ok G') : G'.names = G.names := by
  simp only [stmtFx, invokeFx, applyContract] at h
  obtain ⟨k, -, h⟩ := bind_ok90 h
  split at h <;> cases h
  rfl

/-- Round 96. A cell of a list of tile calls is a cell of one of the calls, at a frame with the
same bindings. -/
theorem invokes_acc {ctx : Worker} {lib : Ops.Library} :
    ∀ (L : List Statement), (∀ s ∈ L, ∃ c args, s = .invoke c args) → ∀ (F : Expr.Frame) (q : Addr),
      (q ∈ (stmtsFx ctx L lib).reads F → ∃ s ∈ L, ∃ G : Expr.Frame, G.names = F.names ∧ q ∈ (stmtFx ctx s lib).reads G) ∧
      (q ∈ (stmtsFx ctx L lib).writes F → ∃ s ∈ L, ∃ G : Expr.Frame, G.names = F.names ∧ q ∈ (stmtFx ctx s lib).writes G)
  | [], _, F, q => by simp [stmtsFx, Fx.ok]
  | s :: ss, hL, F, q => by
    obtain ⟨c, args, rfl⟩ := hL s (List.mem_cons_self ..)
    have ih := invokes_acc (ctx := ctx) (lib := lib) ss (fun t ht => hL t (List.mem_cons_of_mem _ ht))
    simp only [stmtsFx, Fx.seq, Set.mem_union]
    constructor
    · rintro (h | h)
      · exact ⟨_, List.mem_cons_self .., F, rfl, h⟩
      · revert h
        cases hs : (stmtFx ctx (.invoke c args) lib).run F with
        | error e => simp
        | ok g =>
          intro h
          obtain ⟨t, ht, G, hG, h⟩ := (ih g q).1 h
          exact ⟨t, List.mem_cons_of_mem _ ht, G, hG.trans (invoke_names hs), h⟩
    · rintro (h | h)
      · exact ⟨_, List.mem_cons_self .., F, rfl, h⟩
      · revert h
        cases hs : (stmtFx ctx (.invoke c args) lib).run F with
        | error e => simp
        | ok g =>
          intro h
          obtain ⟨t, ht, G, hG, h⟩ := (ih g q).2 h
          exact ⟨t, List.mem_cons_of_mem _ ht, G, hG.trans (invoke_names hs), h⟩

theorem view_addrAt_space (r : Nat) (s : String) (sh : List Nat) (o : List Nat) :
    ((view r s sh).addrAt o).space = .global r := by
  simp [Expr.Region.addrAt, view]

theorem clear_acc {plan : Ops.FillPlan} {N E C T r tx : Nat} {G : Expr.Frame} {p : Addr} {n : Name} {s : String}
    (hs : s ∈ k23ChanNames) (h1 : G.names.lookup n = some (.region (view r s [C, N])))
    (hcp : (plan (view r s [C, N])).1 = 0 ∧ (plan (view r s [C, N])).2.1 = 128) :
    p ∉ (stmtFx (genArgs N E C T r 0 tx).worker (clearCall n) (genLib plan N E C T r 0 tx)).reads G ∧
    (p ∈ (stmtFx (genArgs N E C T r 0 tx).worker (clearCall n) (genLib plan N E C T r 0 tx)).writes G →
      p.space = .global r ∧ K23Sh2 plan N C r tx p) := by
  have ht : (Ops.agentThread? (genAgent r 0 tx)).getD 0 = tx := by simp [Ops.agentThread?, genAgent]
  constructor
  · intro h
    change p ∈ (match contractFor _ G (clearCall n) _ _ with | .ok k => k.reads G.memory | .error _ => ∅) at h
    rw [clear_contract h1] at h
    exact h
  · intro h
    change p ∈ (match contractFor _ G (clearCall n) _ _ with | .ok k => k.writes G.memory | .error _ => ∅) at h
    rw [clear_contract h1] at h
    change p ∈ Ops.fillShare _ _ _ _ _ at h
    rw [ht, hcp.1, hcp.2] at h
    refine ⟨?_, .inl ⟨s, hs, h⟩⟩
    obtain ⟨o, -, -, rfl⟩ := Ops.mem_fillShare.1 h
    exact view_addrAt_space _ _ _ _

/-- CANDIDATE (round 96). **`K23Foot2` holds**: the segment of the cursor after the `DD:87` return
is `T.copy(per_rank_buffer, rank_prefix_matrix)` and the four `T.clear`s; it loads cells of
`per_rank_buffer` and writes thread `tx`'s plan shares (`K23Sh2`), all on rank `r`. -/
theorem genK23_foot2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hP : K23Plan plan N C) : K23Foot2 plan N C (genK23Launch plan env σ₀ N E C A T) := by
  intro r tx q hr htx _ h87 m p k md hacc
  obtain ⟨htodo, hsig, hpend, -, hL, -⟩ := h87
  have hcode : q.code = copy91 :: k23Clears := by unfold Cursor.code; rw [htodo, hsig]; rfl
  have hh : hidesL q.signals Bool.false q.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hn : Macro.anyNestedList (Cursor.site q.signals) (copy91 :: k23Clears) = Bool.false := by rw [hsig]; rfl
  have hinv : ∀ s ∈ copy91 :: k23Clears, ∃ c args, s = Statement.invoke c args := by
    intro s hs; simp only [k23Clears, clearCall, copy91, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, _, rfl⟩
  have hp := hP r hr
  have hcp := hp (view r "rank_prefix_matrix" [N, N]) (by simp [k23Dsts])
  have ht : (Ops.agentThread? (genAgent r 0 tx)).getD 0 = tx := by simp [Ops.agentThread?, genAgent]
  rcases segOcc_access hacc with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · rw [genK23_program plan env σ₀ hr (by omega) htx, (program_eq_hides _ _ _ hh).1] at h
    obtain ⟨s, hs, G, hG, h⟩ := (invokes_acc _ hinv _ p).1 ((seg_flat_acc hcode hn hpend m).1 h)
    have hL' : Names91 N C r tx G.names := by rw [hG]; exact hL
    simp only [k23Clears, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl
    · change p ∈ (match contractFor _ G copy91 _ _ with | .ok k => k.reads G.memory | .error _ => ∅) at h
      rw [copy91_contract hL'.prb hL'.rpm] at h
      obtain ⟨j, -, rfl⟩ := h
      exact .inr ⟨view_addrAt_space _ _ _ _, k23_or56 ⟨rfl, rfl, view_addrAt_region _ _ _ _⟩⟩
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.cso (hp _ (by simp [k23Dsts]))).1 h).elim
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.ceo (hp _ (by simp [k23Dsts]))).1 h).elim
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.chi (hp _ (by simp [k23Dsts]))).1 h).elim
    · exact ((clear_acc (by simp [k23ChanNames]) hL'.cti (hp _ (by simp [k23Dsts]))).1 h).elim
  · rw [genK23_program plan env σ₀ hr (by omega) htx, (program_eq_hides _ _ _ hh).1] at h
    obtain ⟨s, hs, G, hG, h⟩ := (invokes_acc _ hinv _ p).2 ((seg_flat_acc hcode hn hpend m).2 h)
    have hL' : Names91 N C r tx G.names := by rw [hG]; exact hL
    simp only [k23Clears, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl
    · change p ∈ (match contractFor _ G copy91 _ _ with | .ok k => k.writes G.memory | .error _ => ∅) at h
      rw [copy91_contract hL'.prb hL'.rpm] at h
      change p ∈ (Ops.copyShare _ _ _ _ _).map _ at h
      rw [ht, hcp.1, hcp.2] at h
      refine .inr ⟨?_, k23_or6 ⟨rfl, .inr h⟩⟩
      obtain ⟨j, -, rfl⟩ := List.mem_map.1 h
      exact view_addrAt_space _ _ _ _
    · obtain ⟨h1, h2⟩ := (clear_acc (by simp [k23ChanNames]) hL'.cso (hp _ (by simp [k23Dsts]))).2 h
      exact .inr ⟨h1, k23_or6 ⟨rfl, h2⟩⟩
    · obtain ⟨h1, h2⟩ := (clear_acc (by simp [k23ChanNames]) hL'.ceo (hp _ (by simp [k23Dsts]))).2 h
      exact .inr ⟨h1, k23_or6 ⟨rfl, h2⟩⟩
    · obtain ⟨h1, h2⟩ := (clear_acc (by simp [k23ChanNames]) hL'.chi (hp _ (by simp [k23Dsts]))).2 h
      exact .inr ⟨h1, k23_or6 ⟨rfl, h2⟩⟩
    · obtain ⟨h1, h2⟩ := (clear_acc (by simp [k23ChanNames]) hL'.cti (hp _ (by simp [k23Dsts]))).2 h
      exact .inr ⟨h1, k23_or6 ⟨rfl, h2⟩⟩

/-! ## The twins with `K23Foot2` discharged, and the locality of the allocations -/

/-- CANDIDATE (round 96). **The allocations of a K23 thread are thread-local**: every cell of a
`T.alloc_var`/`T.alloc_local` region of thread `tx` of CTA `(r, bx)` (`k23Allocs`: `barrier_acq`,
`sum`, `cnt`) is in its local space, `LocT r bx tx`. `stmtFx` binds such a statement to `allocFx`
with this allocation. -/
theorem genK23_alloc_locT (N E C T r bx tx : Nat) :
    ∀ a ∈ (genArgs N E C T r bx tx).worker.allocs, ∀ o : Nat,
      LocT r bx tx (a.addr (genArgs N E C T r bx tx).worker.cta ((genArgs N E C T r bx tx).worker.tid.getD 0) o) := by
  intro a ha o
  have e : (genArgs N E C T r bx tx).worker.allocs = k23Allocs := rfl
  rw [e] at ha
  simp only [k23Allocs, List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl <;> rfl

section Twins
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 96). **DRF of every segment pair under the two remaining cursor-level
footprints** `K23PlainFoot` and `K23Foot1`: `genK23_noRace_allF` with `K23Foot2` proved
(`genK23_foot2`). The seven other premises are those of `genK23_noRace_segR`. -/
theorem genK23_noRace_allG {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hpl : K23PlainFoot N (genK23Launch plan env σ₀ N E C A T))
    (hf1 : K23Foot1 plan N E C A (genK23Launch plan env σ₀ N E C A T)) {r bx t r' bx' t' : Nat} (hr : r < N)
    (hbx : bx < N + 1) (ht : t < 128) (hr' : r' < N) (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_allF plan env σ₀ hN hS hP hNE hro hR run hlink hpl hf1 (genK23_foot2 plan env σ₀ hP)
    hr hbx ht hr' hbx' ht' hij hoi hsi hoj hsj

/-- CANDIDATE (round 96). `genK23_noRace_segAllF` with `K23Foot2` proved. -/
theorem genK23_noRace_segAllG {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hpl : K23PlainFoot N (genK23Launch plan env σ₀ N E C A T))
    (hf1 : K23Foot1 plan N E C A (genK23Launch plan env σ₀ N E C A T)) {i j : Nat} {a b : Agent}
    {rd wr rd' wr' : Set Addr} (hij : i < j)
    (hoi : f.history[i]? = some (.segment a rd wr)) (hoj : f.history[j]? = some (.segment b rd' wr')) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_segAllF plan env σ₀ hN hS hP hNE hro hR run hlink hpl hf1 (genK23_foot2 plan env σ₀ hP) hij hoi hoj

end Twins

#axiomsClean units_plain
#axiomsClean cIt_plain
#axiomsClean k72_plain
#axiomsClean genK23_uwalk_itersPh
#axiomsClean genK23_uwalk_lt_tlPh
#axiomsClean genK23_uwalk_gePh
#axiomsClean genK23_uwalk99Ph
#axiomsClean genK23_uwalk87Ph
#axiomsClean genK23_uwalk71_lt5Ph
#axiomsClean genK23_uwalk5Ph
#axiomsClean genK23_walkPh
#axiomsClean segOcc_access
#axiomsClean k23Foot_error
#axiomsClean k23Foot_start
#axiomsClean k23Mid_arr0
#axiomsClean k23Own3_arr
#axiomsClean k23Own4_arr
#axiomsClean k23_trace_idx
#axiomsClean k23Ph0R_of_C
#axiomsClean genK23_ph0CR
#axiomsClean k23PhFoot_w_notRO
#axiomsClean genK23_noRace_cta0R
#axiomsClean genK23_noRace_allR
#axiomsClean genK23_noRace_allF
#axiomsClean genK23_noRace_segAllF
#axiomsClean seg_flat_acc
#axiomsClean invokes_acc
#axiomsClean clear_acc
#axiomsClean genK23_foot2
#axiomsClean genK23_alloc_locT
#axiomsClean genK23_noRace_allG
#axiomsClean genK23_noRace_segAllG
#print axioms genK23_noRace_allG
#print axioms genK23_noRace_allF
#print axioms genK23_ph0CR

end VeriTile.Bench.DeepEP.GeneratedK23
