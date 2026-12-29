import bench.tilelang.deepep_v1.GeneratedK23Sim3
import bench.tilelang.deepep_v1.GeneratedK23Drf2

/-! # #2597 K23 round 94E: the pin for every CTA 0 thread, the frame after the copy, and the CTA 0 post

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new, and every name
starts with `k23S4`, `K23S4` or `genK23S4`. It imports round 93E (`GeneratedK23Sim3`) and round 91G
(`GeneratedK23Drf2`, merged from the 89G branch).

**§1. The pin for `tx ≥ N`.** Round 93E pinned the walk of the threads `tx < N`. `genK23S4_walk`
pins it for every thread `tx < 128`: the `tx ≥ N` branch is a copy of 91G's `genK23_uwalk_gePh2`
with the clause `K23S3PinF`, continued by 93E's `genK23S3_uwalk87`/`genK23S3_uwalk99`.
`genK23S4_p87At`: a ready CTA 0 thread with `|k23Own4|` own entries is at a `K23P87` cursor, for
every `tx < 128`.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The pinned walk for `tx ≥ N` -/

/-- The `tx ≥ N` prefix of the walk (`DD:61`–`DD:74`), pinned: a copy of `genK23_uwalk_gePh2`. -/
theorem genK23S4_uwalk_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N)
    (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (htl : (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 ≤ tl.length)
    (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (K23S3PinF (genK23Launch plan env σ₀ N E C A T) G N E C A r tx) (.ok p) (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine k23S3_cons (by k23pv) (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine k23S3_cons (by k23pv) (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact k23S3_cons (by k23pv) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- CANDIDATE. **The pinned walk for every CTA 0 thread** `tx < 128`: round 93E's
`genK23S3_walk` for `tx < N`, and the copy of the `tx ≥ N` branch of `genK23_uwalk5Ph2` with
`K23S3PinF` otherwise. -/
theorem genK23S4_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) :
    ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
        (K23S3PinF (genK23Launch plan env σ₀ N E C A T) (K23G4 N E A r tx) N E C A r tx) pc
        (k23Own5 N E r tx ++ [z0]) := by
  by_cases hlt : tx < N
  · exact genK23S3_walk plan env σ₀ hS hP hr htx hlt hNE z0
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  have hN : N < 2^31 := by have := hS.2.1; omega
  have hge : N ≤ tx := by omega
  intro pc hs
  cases pc with
  | error e => exact .stop ⟨k23S3_pinV (by
      simp only [k23Own5, k23Own4, k23Own3_ge hge, k23Own2, k23Sync, k23Mid, if_neg hlt, List.length_append,
        List.length_cons, List.length_singleton, List.length_nil]; omega),
      fun _ _ _ => .inr (.inr (by simp))⟩ fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    simp only [k23Own5, k23Own4, k23Own3_ge hge, List.append_assoc]
    exact genK23S4_uwalk_ge plan env σ₀ hS hr htx hge hs _ (by simp) (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
      genK23S3_uwalk87 plan env σ₀ hr htx hN (fun _ h => h.2)
        (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
        (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
        (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
        (genK23S3_uwalk99 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
          (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl z0) (by simp))

section Pin
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- The link at a configuration, for every CTA 0 thread (as `genK23S3_split`). -/
theorem genK23S4_split {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    ∃ done y rest, k23Own5 N E r tx ++ [(genAgent r 0 tx, k23Arr r)] = done ++ y :: rest ∧
      ownOf (genAgent r 0 tx) c.trace = done ∧
      ((∃ pc, c.pc (genAgent r 0 tx) = some (.ready pc) ∧
          UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
            (K23S3PinF (genK23Launch plan env σ₀ N E C A T) (K23G4 N E A r tx) N E C A r tx) pc (y :: rest)) ∨
       (∃ h k, c.pc (genAgent r 0 tx) = some (.waiting h [] k) ∧ h.actor = genAgent r 0 tx ∧
          (h.actor, h.event) = y) ∨ c.pc (genAgent r 0 tx) = none) := by
  have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r tx hr htx
  obtain ⟨-, -, main⟩ := Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T)
    (genK23S4_walk plan env σ₀ hS hP hr htx hNE (genAgent r 0 tx, k23Arr r)) hG run
  have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr htx hNE hG run
  rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
  · have := (hpre.trans h5).length_le
    simp at this
  refine ⟨done, y, rest, e1, e2, ?_⟩
  rcases hcase with ⟨pc, h1, w⟩ | ⟨h, k, h1, h2, h3, -⟩ | h1
  · exact .inl ⟨pc, h1, w⟩
  · exact .inr (.inl ⟨h, k, h1, h2, h3⟩)
  · exact .inr (.inr h1)

/-- CANDIDATE. **The cursor after the `DD:87` return, from the own trace, for every CTA 0 thread**:
in every run from the int32 range, a ready CTA 0 thread `tx < 128` with `|k23Own4|` own entries is
at a `K23P87` cursor (round 93E's `genK23S3_p87At` without `tx < N`). -/
theorem genK23S4_p87At {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {pc : Except String Cursor}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hl : (ownOf (genAgent r 0 tx) c.trace).length = (k23Own4 N E r tx).length) :
    ∃ q, pc = .ok q ∧ K23P87 N C r tx q := by
  obtain ⟨done, y, rest, e1, e2, hcase⟩ := genK23S4_split plan env σ₀ hN hS hP hNE hR run hr htx
  rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [hpc] at h1 <;> cases h1
  have hlen := congrArg List.length e1
  rw [e2] at hl
  refine w.head.1.2 ?_
  simp only [k23Own5, List.length_append, List.length_cons, List.length_singleton, List.length_nil] at hlen hl ⊢
  omega

end Pin

end VeriTile.Bench.DeepEP.GeneratedK23
