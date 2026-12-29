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

**§2–§3. The write footprint on the post cells.** `K23S4Tgt r`: the `rank_prefix_matrix` and
channel-control cells of rank `r`. `genK23S4_wr`: a CTA 0 segment writes such a cell only in its
thread's phase-2 share (`K23Sh2`), at `|k23Own4|` own entries (91G's case split of `genK23_cfg2` on
91G's walk `genK23_walkPh2`). `k23S4_sh2_rpm`: a `rank_prefix_matrix` cell of `t`'s share is one `t`
copies (`k23S2Own`).

**§4. Step (c), the frame after the copy.** `genK23S4_inv`: in every run from the int32 range
holding the counts `n`, under `K23Roster` and `K23RanksLe128`, a CTA 0 thread that has run its
`DD:91` segment (`K23S4Done`) has its post cells (`K23S4Val`): the exact sums `∑ s' ≤ i, n s' r` in
the `rank_prefix_matrix` cells `[i, r]` it copies and zero in the control cells it clears. Its own
segment writes them (`k23S2_seg91_val`, the column read holding the sums by `genK23S3_ex`, thread
`r` past `K23Pre87` by the CTA 0 barrier, `genK23S4_pre87`); later CTA 0 segments write only their
own disjoint shares, CTA `bx ≥ 1` segments only local and `channel_prefix_matrix` cells
(`genK23_seg_footI`), and events only `barrier_signal`, `per_rank_buffer`, `per_expert_buffer`
(`genK23DR_evAcc`). `genK23S4_post_vals`: in a complete run in which every CTA 0 thread has at
least `|k23Own4|` own entries, the second and third conjuncts of `K23ICta0Post` hold.

**§5. Step (d), the error start.** `genK23S4_start`/`genK23S4_complete`: for a launch state with
`N` ranks (`σ₀.numRanks = N`, which `toExecFrame` checks; 89A's `genK23_start_ok`), no CTA 0
thread finishes with no own event, so a finished thread `tx < N` ran its `DD:91` segment or stopped
at the `DD:72` load error.

Not done: the `DD:72` load error, the `tx ≥ N` threads in a complete run, the `numRanks` conjunct
of the post, and the twin of `k23Wrap_implementsAll_mapped` (see the hand-back).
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

/-! ## 2. The write footprint of a segment on the cells of the CTA 0 post -/

/-- The cells of the CTA 0 post on rank `r`: `rank_prefix_matrix` and the four channel control
buffers of rank `r`. -/
def K23S4Tgt (r : Nat) (p : Addr) : Prop :=
  p.space = .global r ∧ (p.region = ⟨"rank_prefix_matrix"⟩ ∨ ∃ s ∈ k23ChanNames, p.region = ⟨s⟩)

theorem k23S4_ph1 {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr} (h : K23PhFoot plan N C r 1 t p .store) :
    ∀ r', ¬ K23S4Tgt r' p := by
  rintro r' ⟨-, hg⟩
  obtain ⟨-, h⟩ := h
  rcases h with ⟨h, -⟩ | ⟨-, -, j, -, rfl⟩ | ⟨-, h, -⟩ | ⟨-, h, -⟩ | ⟨h, -⟩ | ⟨h, -⟩
  · cases h
  · rcases hg with h | ⟨s, hs, h⟩ <;> simp_all [prbAddr, k23ChanNames] <;> subst_vars <;> simp_all
  · rcases hg with h' | ⟨s, hs, h'⟩ <;> rw [h] at h' <;> simp_all [k23ChanNames] <;> subst_vars <;> simp_all
  · rcases hg with h' | ⟨s, hs, h'⟩ <;> rw [h] at h' <;> simp_all [k23ChanNames] <;> subst_vars <;> simp_all
  · cases h
  · cases h

theorem k23S4_ph2 {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr} (h : K23PhFoot plan N C r 2 t p .store) :
    K23Sh2 plan N C r t p := by
  obtain ⟨-, h⟩ := h
  rcases h with ⟨h, -⟩ | ⟨h, -⟩ | ⟨h, -⟩ | ⟨h, -⟩ | ⟨-, h, -⟩ | ⟨-, h⟩
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · exact h

theorem k23S4_loc {r t : Nat} {p : Addr} (h : LocT r 0 t p) : ∀ r', ¬ K23S4Tgt r' p := fun r' hT => by
  unfold LocT at h; rw [hT.1] at h; cases h

section Wr
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE. **The cells of the CTA 0 post that a CTA 0 segment writes.** In every run from the
int32 range, a cell of `rank_prefix_matrix` or of a channel control buffer written by the segment of a
ready CTA 0 thread `t` is in `t`'s plan share (`K23Sh2`), and the thread is at `|k23Own4|` own
entries (the `DD:91`–`DD:97` segment). The case split of 91G's `genK23_cfg2`, on 91G's walk
`genK23_walkPh2`: error and start cursors and plain code write local cells only, the `DD:73`–`DD:86`
segment writes phase-1 cells (`genK23_foot1`), the `DD:91` segment its share (`genK23_foot2`). -/
theorem genK23S4_wr {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {s : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    {r t : Nat} {pc : Except String Cursor} (hr : r < N) (ht : t < 128)
    (hpc : s.pc (genAgent r 0 t) = some (.ready pc)) {p : Addr}
    (hw : p ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 t)).segment pc).writes s.mem) :
    (∀ r', ¬ K23S4Tgt r' p) ∨
      ((ownOf (genAgent r 0 t) s.trace).length = (k23Own4 N E r t).length ∧ K23Sh2 plan N C r t p) := by
  have hacc : (segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 t) pc s.mem).access p .store .plain := hw
  have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r t hr ht
  have hreach := (run_reach run).1 _ _ hpc
  obtain ⟨-, -, main⟩ := Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T)
    (genK23_walkPh2 plan env σ₀ hS hP hr ht hNE (genAgent r 0 t, k23Arr r)) hG run
  have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr ht hNE hG run
  rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
  · have := (hpre.trans h5).length_le
    simp at this
  rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k', h1, -⟩ | h1 <;> rw [hpc] at h1 <;> cases h1
  rcases w.head hreach with ⟨e, rfl⟩ | hst | ⟨p', rfl, hp'⟩ | ⟨hl, p', rfl, harr⟩ | ⟨hl, q, rfl, h87⟩
  · rcases k23Foot_error plan env σ₀ hr ht e (fun _ _ => False) s.mem p .store .plain hacc with h | h
    · exact .inl (k23S4_loc h)
    · exact h.elim
  · rcases k23Foot_start plan env σ₀ hN hS hr ht hst (fun _ _ => False) s.mem p .store .plain hacc with h | h
    · exact .inl (k23S4_loc h)
    · exact h.elim
  · rcases genK23_plainFoot2 plan env σ₀ hN hr ht hreach hp' s.mem hacc with h | ⟨-, hk, -⟩
    · exact .inl (k23S4_loc h)
    · cases hk
  · rcases genK23_foot1 plan env σ₀ hN r t p' hr ht hreach harr s.mem p .store .plain hacc with h | h
    · exact .inl (k23S4_loc h)
    · exact .inl (k23S4_ph1 h)
  · have e3 : k23Own5 N E r t ++ [(genAgent r 0 t, k23Arr r)] =
        k23Own4 N E r t ++ (k23Seg99 N r t ++ [(genAgent r 0 t, k23Arr r)]) := by
      simp [k23Own5]
    rw [e3] at e1
    have hd : done = k23Own4 N E r t :=
      (List.append_inj e1 (by
        have := congrArg List.length e1
        simp only [List.length_append, List.length_cons, List.length_nil] at this hl ⊢; omega)).1.symm
    rcases genK23_foot2 plan env σ₀ hP r t q hr ht hreach h87 s.mem p .store .plain hacc with h | h
    · exact .inl (k23S4_loc h)
    · exact .inr ⟨by rw [e2, hd], k23S4_ph2 h⟩

end Wr

/-! ## 3. The shares of the cells of the post -/

/-- A `rank_prefix_matrix` cell in thread `t`'s phase-2 share is a cell `t` copies (`k23S2Own`). -/
theorem k23S4_sh2_rpm {plan : Ops.FillPlan} {N C r t i j : Nat} (hj : j < N)
    (h : K23Sh2 plan N C r t (k23S2Rpm N r i j)) : k23S2Own plan N r i j = t := by
  rcases h with ⟨s, hs, hp⟩ | hp
  · have h1 := k23S2_fillShare_name hp
    simp only [k23S2Rpm] at h1
    subst h1; simp [k23ChanNames] at hs
  · obtain ⟨j', hj', e⟩ := List.mem_map.1 hp
    obtain ⟨hidx, ho⟩ := Ops.mem_copyShare.1 hj'
    have hb := Expr.mem_indices.1 hidx
    have hb2 := Expr.inBounds_expand hb
    rw [← Ops.flatIndex_expand hb] at ho
    rw [k23S2_view_ext2] at ho e hb2
    generalize Expr.expand [N, N] j' = idx at ho e hb2
    rcases idx with _ | ⟨a, _ | ⟨b, _ | ⟨_, _⟩⟩⟩ <;> simp [Expr.inBounds] at hb2
    rw [k23S2_view_addrAt2] at e
    simp only [k23S2Rpm, Addr.mk.injEq, true_and] at e
    rw [Ops.flatIndex_two] at ho
    have hbj : b = j := by
      have h1 : (a * N + b) % N = b := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb2.2]
      have h2 : (i * N + j) % N = j := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
      rw [← h1, ← h2, e]
    subst hbj
    have hai : a * N = i * N := by omega
    rw [show a * N + b = i * N + b by rw [hai]] at ho
    simpa [k23S2Own] using ho

/-- A cell thread `t` clears is in its phase-2 share. -/
theorem k23S4_clr_sh2 {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr} (h : K23S2Clr plan N C r t p) :
    K23Sh2 plan N C r t p := by
  obtain ⟨reg, hreg, hp⟩ := h
  exact .inl ⟨reg, by simpa [k23ICtrlRegs, k23ChanNames] using hreg, hp⟩

theorem k23S4_sh2_space {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr} (h : K23Sh2 plan N C r t p) :
    p.space = .global r := by
  rcases h with ⟨s, -, hp⟩ | hp
  · obtain ⟨o, -, -, rfl⟩ := Ops.mem_fillShare.1 hp
    simp [Expr.Region.addrAt, view]
  · obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
    simp [Expr.Region.addrAt, view]

theorem k23S4_clr_tgt {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr} (h : K23S2Clr plan N C r t p) :
    K23S4Tgt r p := by
  refine ⟨k23S4_sh2_space (k23S4_clr_sh2 h), .inr ?_⟩
  obtain ⟨reg, hreg, hp⟩ := h
  exact ⟨reg, by simpa [k23ICtrlRegs, k23ChanNames] using hreg, k23S2_fillShare_region hp⟩

theorem k23S4_rpm_tgt (N r i j : Nat) : K23S4Tgt r (k23S2Rpm N r i j) := ⟨rfl, .inl rfl⟩

/-! ## 4. Step (c): the run invariant of the post cells -/

/-- Thread `(r, 0, t)` has run its `DD:91`–`DD:97` segment: more than `|k23Own4|` own entries, or
`|k23Own4|` and not ready (the segment step leaves the thread waiting or done). -/
def K23S4Done (N E r t : Nat) (c : Config (Except String Cursor)) : Prop :=
  (k23Own4 N E r t).length < (ownOf (genAgent r 0 t) c.trace).length ∨
  ((ownOf (genAgent r 0 t) c.trace).length = (k23Own4 N E r t).length ∧
    ∀ pc, c.pc (genAgent r 0 t) ≠ some (.ready pc))

/-- The values of the post cells of thread `t` of CTA 0 of rank `r`: each cell `[i, r]` of
`rank_prefix_matrix` that `t` copies holds the int32 of `∑ s' ≤ i, n s' r`, and each cell it
clears holds the int32 zero. -/
def K23S4Val (plan : Ops.FillPlan) (N C r t : Nat) (n : Nat → Nat → Nat) (m : DistState) : Prop :=
  (∀ i, i < N → k23S2Own plan N r i r = t →
    m.cell (k23S2Rpm N r i r) = .of .int (((∑ s' ∈ Finset.range (i + 1), n s' r : Nat)) : Int)) ∧
  (∀ p, K23S2Clr plan N C r t p → m.cell p = k23IZero)

/-- The run invariant: every CTA 0 thread that has run its `DD:91` segment has its post cells. -/
def K23S4Inv (plan : Ops.FillPlan) (N E C : Nat) (n : Nat → Nat → Nat) (c : Config (Except String Cursor)) : Prop :=
  ∀ r t, r < N → t < 128 → K23S4Done N E r t c → K23S4Val plan N C r t n c.mem

section Inv
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- The post cells of `t` on rank `r` are cells of `K23S4Tgt r` in `t`'s phase-2 share only. -/
theorem k23S4_val_cells {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr}
    (hp : (∃ i, i < N ∧ k23S2Own plan N r i r = t ∧ p = k23S2Rpm N r i r) ∨ K23S2Clr plan N C r t p) (hr : r < N) :
    K23S4Tgt r p ∧ ∀ t', K23Sh2 plan N C r t' p → t' = t := by
  rcases hp with ⟨i, -, ho, rfl⟩ | hc
  · exact ⟨k23S4_rpm_tgt N r i r, fun t' h => (k23S4_sh2_rpm hr h).symm.trans ho⟩
  · refine ⟨k23S4_clr_tgt hc, fun t' h => ?_⟩
    by_contra hne
    exact k23Sh2_disj hne h (k23S4_clr_sh2 hc)

/-- CANDIDATE. **Thread `r` of CTA 0 of rank `r` has left `K23Pre87` once a thread of that CTA is
past its `DD:87` return**: by the round-2 order of the CTA 0 barrier (`genK23I2_order0`, `k = 1`,
with `K23LinkB` from `genK23J_linkB`), thread `r` has two arrivals, so it is past `k23Own3`. -/
theorem genK23S4_pre87 {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {s : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hr128 : r < 128)
    (hl : (k23Own4 N E r tx).length ≤ (ownOf (genAgent r 0 tx) s.trace).length) :
    ¬ K23Pre87 N E r r s.trace (s.pc (genAgent r 0 r)) := by
  have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r tx hr htx
  have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr htx hNE hG run
  have hk4 : k23Own4 N E r tx <+: k23Own5 N E r tx := ⟨k23Seg99 N r tx, rfl⟩
  have hp4 : k23Own4 N E r tx <+: ownOf (genAgent r 0 tx) s.trace := List.prefix_of_prefix_length_le hk4 h5 hl
  have hmem : (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * 1 + 1)) ∈ s.trace :=
    List.mem_of_mem_filter (hp4.subset (by simp [k23Own4, k23Seg87]))
  obtain ⟨pre, post, tr⟩ := List.append_of_mem hmem
  have h2 := genK23I2_order0 plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hr tr r hr128
  have h2' : 2 ≤ Trace.arrivals (ownOf (genAgent r 0 r) s.trace) (genAgent r 0 r) (c114 r 0) := by
    rw [k23_arrivals_own, tr]; unfold Trace.arrivals at h2 ⊢; rw [List.countP_append]; omega
  intro hpre
  have hle : (ownOf (genAgent r 0 r) s.trace).length ≤ (k23Own3 N E r r).length := by
    rcases hpre with h | ⟨h, -⟩ <;> omega
  have hGr := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) r r hr hr128
  have h5r := genK23_cta0_link5 plan env σ₀ hS hP hr hr128 hNE hGr run
  have hk3 : k23Own3 N E r r <+: k23Own5 N E r r := ⟨k23Seg87 r r ++ k23Seg99 N r r, by simp [k23Own5, k23Own4]⟩
  have hp3 := List.prefix_of_prefix_length_le h5r hk3 hle
  have hc := hp3.sublist.countP_le (p := fun x => decide (x.1 = genAgent r 0 r ∧ x.2.bump?.map Bump.counter = some (c114 r 0)))
  have h3 := k23Own3_arr N E r r
  unfold Trace.arrivals at h2' h3
  omega

/-- A segment step keeps the post cells of every thread that has run its `DD:91` segment, unless
the step is that thread's own `DD:91` segment. The write footprints: `genK23S4_wr` (CTA 0) and
`genK23_seg_footI` (CTAs `bx ≥ 1`). -/
theorem genK23S4_seg_keep {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {xs : Schedule} {s : Config (Except String Cursor)}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    {xs' : Schedule} {t : Config (Except String Cursor)}
    (r1 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs' t)
    {a : Agent} {pc : Except String Cursor} {mem : DistState} (atPC : s.pc a = some (.ready pc))
    (hh : t.history = s.history ++ [segOcc (genK23Launch plan env σ₀ N E C A T) a pc s.mem])
    (success : (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).run s.mem = some mem)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hD : K23S4Done N E r tx s) {p : Addr}
    (hp : (∃ i, i < N ∧ k23S2Own plan N r i r = tx ∧ p = k23S2Rpm N r i r) ∨ K23S2Clr plan N C r tx p) :
    mem.cell p = s.mem.cell p := by
  obtain ⟨hT, hown⟩ := k23S4_val_cells hp hr
  have hR' := run_reach r0
  refine (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR'.1 _ _ atPC)).frame _ _ success _ (fun hw => ?_)
  obtain ⟨pc0, hs⟩ := pcReach_started (hR'.1 _ _ atPC)
  obtain ⟨r', bx, t', hr', hbx, ht', rfl⟩ := genK23_start_some hs
  rcases Nat.eq_zero_or_pos bx with h0 | hpos
  · subst h0
    rcases genK23S4_wr plan env σ₀ hN hS hP hNE hR r0 hr' ht' atPC hw with h | ⟨hl, hsh⟩
    · exact h r hT
    · have e1 : r' = r := by
        have := (k23S4_sh2_space hsh).symm.trans hT.1
        simpa using this
      subst e1
      have e2 := hown t' hsh
      subst e2
      rcases hD with h | ⟨-, h⟩
      · omega
      · exact h pc atPC
  · have hn : t.history[s.history.length]? = some (segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r' bx t') pc s.mem) := by
      rw [hh]; simp
    have hf := (genK23_seg_footI plan env σ₀ hN hS r1 hr' hpos hbx ht' hn (by simp [isSegOf, segOcc]) (k := .store) (md := .plain) hw).1 rfl
    have hloc : ∀ {b u : Nat}, LocT r' b u p → False := fun h => by unfold LocT at h; rw [hT.1] at h; cases h
    have hcpm : ∀ {d c : Nat}, p = cpmA C r' d c → False := fun e => by
      rcases hT.2 with h | ⟨s', hs', h⟩ <;> rw [e] at h <;> simp [cpmA] at h
      subst h; simp [k23ChanNames] at hs'
    rcases hf with (h | ⟨-, c, -, -, e⟩) | ⟨-, j, -, e⟩
    · exact hloc h
    · exact hcpm e
    · exact hcpm e

theorem k23S4_tgt_ne {r : Nat} {p : Addr} (hT : K23S4Tgt r p) {g : String}
    (h1 : g ≠ "rank_prefix_matrix") (h2 : g ∉ k23ChanNames) : p.region ≠ ⟨g⟩ := fun e => by
  rcases hT.2 with h | ⟨s', hs', h⟩ <;> rw [e] at h <;> injection h with h
  · exact h1 h
  · exact h2 (h ▸ hs')

/-- A group of the run writes no post cell: every event writes `barrier_signal`, `per_rank_buffer`
or `per_expert_buffer` (90G's `genK23DR_evAcc`, with `K23LinkB` from `genK23J_linkB`). -/
theorem genK23S4_fire_keep {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {xs : Schedule} {t : Config (Except String Cursor)}
    (r1 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs t)
    {b : Agent} {es : List Emission} {sm : Machine}
    (hh : t.history = sm.history ++ es.map (.issued b)) {r : Nat} {p : Addr} (hT : K23S4Tgt r p) :
    ∀ x ∈ es, p ∉ x.event.writeCells := by
  intro x hx hw
  obtain ⟨k', m', hk⟩ := k23_writeCells_acc hw
  have ho : Occurrence.issued b x ∈ t.history := by
    rw [hh]; exact List.mem_append_right _ (List.mem_map.2 ⟨x, hx, rfl⟩)
  obtain ⟨r', t', -, -, -, -, Ay⟩ := genK23DR_evAcc plan env σ₀ hN hS hP hNE hR r1 (genK23J_linkB plan env σ₀ hS r1) ho
    (fun _ _ _ e => by cases e) (p := p) (k := k') (m := m') hk
  rcases Ay with ⟨hreg, -, -⟩ | ⟨-, -, -, e | ⟨v, -, e⟩⟩
  · exact k23S4_tgt_ne hT (by decide) (by simp [k23ChanNames]) hreg
  · exact k23S4_tgt_ne hT (g := "per_rank_buffer") (by decide) (by simp [k23ChanNames]) (by rw [e])
  · exact k23S4_tgt_ne hT (g := "per_expert_buffer") (by decide) (by simp [k23ChanNames]) (by rw [e])

/-- CANDIDATE. **Step (c), one step.** The invariant `K23S4Inv` is kept by every step of a run
from the int32 range holding the counts `n`. A thread's own `DD:91` segment (at `|k23Own4|` own
entries, at a `K23P87` cursor by `genK23S4_p87At`) writes its post cells with their values: the copy
reads the diagonal column `r` of rank `r`, which holds the exact sums (`genK23S3_ex`), since thread
`r` has left `K23Pre87` (`genK23S4_pre87`, which needs `r < 128`, so `K23RanksLe128`); the clears
write zero (`k23S2_seg91_val`). No later step writes them (`genK23S4_seg_keep`,
`genK23S4_fire_keep`). -/
theorem genK23S4_inv_step {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (h128 : K23RanksLe128 N) {σ : DistState} (hR : K23Range N E A B σ) {n : Nat → Nat → Nat}
    (hin : K23IInput N n σ) (hcr : K23SmCountRange N n)
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hI : K23S4Inv plan N E C n s) : K23S4Inv plan N E C n t := by
  have r1 := k23Run_snoc r0 st
  intro r tx hr htx hD
  have hr128 : r < 128 := by unfold K23RanksLe128 at h128; omega
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have e0 : Machine.trace ⟨mem, s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩ =
        s.trace := k23S3_trace_seg _ _ rfl
    have hDt : (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) s.trace).length ∨
        ((ownOf (genAgent r 0 tx) s.trace).length = (k23Own4 N E r tx).length ∧
          ∀ pc', Function.update s.pc a (((genK23Launch plan env σ₀ N E C A T).program a).next pc s.mem).cursor
            (genAgent r 0 tx) ≠ some (.ready pc')) := by
      unfold K23S4Done at hD; rw [← e0]; exact hD
    rw [code] at success
    change K23S4Val plan N C r tx n mem
    by_cases hDs : K23S4Done N E r tx s
    · obtain ⟨h1, h2⟩ := hI r tx hr htx hDs
      have hk := fun p hp => genK23S4_seg_keep plan env σ₀ hN hS hP hNE hR r0 r1 atPC (by rw [code]; rfl) success hr htx hDs
        (p := p) hp
      exact ⟨fun i hi ho => (hk _ (.inl ⟨i, hi, ho, rfl⟩)).trans (h1 i hi ho), fun p hp => (hk p (.inr hp)).trans (h2 p hp)⟩
    by_cases ea : a = genAgent r 0 tx
    swap
    · exfalso; apply hDs
      rcases hDt with h | ⟨h, h'⟩
      · exact .inl h
      · exact .inr ⟨h, fun pc' => by simpa [Function.update_of_ne (Ne.symm ea)] using h' pc'⟩
    subst ea
    have hl : (ownOf (genAgent r 0 tx) s.trace).length = (k23Own4 N E r tx).length := by
      rcases hDt with h | ⟨h, -⟩
      · exact absurd (.inl h) hDs
      · exact h
    obtain ⟨q, rfl, h87⟩ := genK23S4_p87At plan env σ₀ hN hS hP hNE hR r0 hr htx atPC hl
    obtain ⟨htodo, hsig, hpend, -, hL, -⟩ := h87
    have hcode : q.code = copy91 :: k23Clears := by unfold Cursor.code; rw [htodo, hsig]; rfl
    have hh' : hidesL q.signals Bool.false q.todo = Bool.false := by rw [htodo, hsig]; rfl
    rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh').1] at success
    obtain ⟨m, hm, hcp, hclr, -⟩ := k23S2_seg91_val (E := E) (T := T) (F := q.frame s.mem) hL hP hr htx
    have e := seg_flat hcode (by rw [hsig]; rfl) hpend hm success
    have hnp := genK23S4_pre87 plan env σ₀ hN hS hP hNE hro hR r0 hr htx hr128 hl.ge
    have hX := genK23S3_ex plan env σ₀ hN hS hP hNE hro hR hin hcr _ _ r0
    refine ⟨fun i hi ho => ?_, fun p hp => ?_⟩
    · rw [e]
      exact (hcp i r hi hr ho).trans (hX r hr hr128 hnp i hi)
    · rw [e]
      exact hclr p hp
  | @fire b h tl k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    change K23S4Val plan N C r tx n final.mem
    have hDs : K23S4Done N E r tx s := by
      have hD' : (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) (Machine.trace final)).length ∨
          ((ownOf (genAgent r 0 tx) (Machine.trace final)).length = (k23Own4 N E r tx).length ∧
            ∀ pc', Function.update s.pc b (some (.ready (k values))) (genAgent r 0 tx) ≠ some (.ready pc')) := hD
      rw [htr, ownOf_append] at hD'
      by_cases eb : b = genAgent r 0 tx
      · subst eb
        obtain ⟨done, y, rest, -, e2, hcase⟩ := genK23S4_split plan env σ₀ hN hS hP hNE hR r0 hr htx
        rcases hcase with ⟨pc', h1, -⟩ | ⟨h', k', h1, h2, h3⟩ | h1 <;> rw [atPC] at h1 <;> cases h1
        have hnew : ownOf (genAgent r 0 tx) ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, h2, ← h3]
        rw [hnew, e2] at hD'
        rcases hD' with h4 | ⟨-, h4⟩
        · simp only [List.length_append, List.length_singleton] at h4
          unfold K23S4Done; rw [e2]
          rcases Nat.lt_or_ge (k23Own4 N E r tx).length done.length with h5 | h5
          · exact .inl h5
          · exact .inr ⟨by omega, fun pc' e => by rw [atPC] at e; cases e⟩
        · exact absurd (by simp : Function.update s.pc (genAgent r 0 tx) (some (.ready (k values))) (genAgent r 0 tx) =
            some (.ready (k values))) (h4 _)
      · have hnew : ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          have := owned x hx
          obtain ⟨cc, g, t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _
            (by obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach r0).1 _ _ atPC); rw [hs]; rfl)
          have hax : x.actor = .thread cc g t'' := by simpa [Agent.within] using this
          simp [hax]
          intro e; exact eb e
        rw [hnew, List.append_nil] at hD'
        rcases hD' with h4 | ⟨h4, h5⟩
        · exact .inl h4
        · exact .inr ⟨h4, fun pc' => by simpa [Function.update_of_ne (Ne.symm eb)] using h5 pc'⟩
    obtain ⟨h1, h2⟩ := hI r tx hr htx hDs
    have hk : ∀ p, K23S4Tgt r p → final.mem.cell p = s.mem.cell p := fun p hT =>
      events.cell_frame (genK23S4_fire_keep plan env σ₀ hN hS hP hNE hR r1 hh hT)
    exact ⟨fun i hi ho => (hk _ (k23S4_rpm_tgt N r i r)).trans (h1 i hi ho),
      fun p hp => (hk p (k23S4_clr_tgt hp)).trans (h2 p hp)⟩
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE. **Step (c): the run invariant.** In every run from the int32 range holding the
counts `n`, under `K23Roster` and `K23RanksLe128`, every CTA 0 thread that has run its `DD:91`
segment has its post cells: the exact prefix sums in the `rank_prefix_matrix` cells `[i, r]` it
copies, and zero in the channel control cells it clears. -/
theorem genK23S4_inv {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (h128 : K23RanksLe128 N) {σ : DistState} (hR : K23Range N E A B σ) {n : Nat → Nat → Nat}
    (hin : K23IInput N n σ) (hcr : K23SmCountRange N n) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23S4Inv plan N E C n c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23S4Inv plan N E C n s → K23S4Inv plan N E C n f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st)
        (genK23S4_inv_step plan env σ₀ hN hS hP hNE hro h128 hR hin hcr r0 st h0)
  intro sched c run
  refine H run [] (.nil _) ?_
  intro r t _ _ hD
  exfalso
  rcases hD with h | ⟨h, -⟩ <;> simp [Launch.initial, Machine.trace, ownOf, k23Own4, k23Own3, k23Own] at h

theorem k23S4_own_lt (plan : Ops.FillPlan) (N r i j : Nat) : k23S2Own plan N r i j < 128 := by
  unfold k23S2Own Ops.fillOwner; exact Nat.mod_lt _ (by norm_num)

/-- CANDIDATE. **The value conjuncts of the CTA 0 post, once every CTA 0 thread ran its `DD:91`
segment.** In every complete run from the int32 range holding the counts `n`, under `K23Roster`
and `K23RanksLe128`, if every CTA 0 thread has at least `|k23Own4|` own entries (it is past its
`DD:87` return; in a complete run it is then past its `DD:91` segment), then `rank_prefix_matrix[s, d]`
on rank `d` holds the int32 of `∑ s' ≤ s, n s' d` and every channel control word `[c, s]` holds the
int32 zero: the second and third conjuncts of `K23ICta0Post`. -/
theorem genK23S4_post_vals {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (h128 : K23RanksLe128 N) {σ : DistState} (hR : K23Range N E A B σ) {n : Nat → Nat → Nat}
    (hin : K23IInput N n σ) (hcr : K23SmCountRange N n) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hc : Complete f)
    (hdone : ∀ r t, r < N → t < 128 → (k23Own4 N E r t).length ≤ (ownOf (genAgent r 0 t) f.trace).length) :
    (∀ s d, s < N → d < N → f.mem.cell (MemoryRoutedK23K25.rowMajorRankPrefixAddr N s d) =
      .of .int (((∑ s' ∈ Finset.range (s + 1), n s' d : Nat)) : Int)) ∧
    (∀ reg ∈ k23ICtrlRegs, ∀ c s d, c < C → s < N → d < N → f.mem.cell (k23ICtrlG N reg d c s) = k23IZero) := by
  have hI := genK23S4_inv plan env σ₀ hN hS hP hNE hro h128 hR hin hcr _ _ run
  have hD : ∀ r t, r < N → t < 128 → K23S4Done N E r t f := fun r t hr ht => by
    rcases Nat.lt_or_eq_of_le (hdone r t hr ht) with h | h
    · exact .inl h
    · exact .inr ⟨h.symm, fun pc e => by rw [hc.1] at e; cases e⟩
  refine ⟨fun s d hs hd => ?_, fun reg hreg c s d hc' hs hd => ?_⟩
  · have ht := k23S4_own_lt plan N d s d
    exact (hI d _ hd ht (hD d _ hd ht)).1 s hs rfl
  · have hidx : [c, s] ∈ Expr.indices (view d reg [C, N]).extents := by
      rw [k23S2_view_ext2]; exact Expr.mem_indices.2 (by simp [Expr.inBounds, hc', hs])
    have hsh : k23ICtrlG N reg d c s ∈ Ops.fillShare (view d reg [C, N]) 0 128 (plan (view d reg [C, N])).2.2
        (0 + Ops.fillOwner (plan (view d reg [C, N])).2.2 128 (Ops.flatIndex (view d reg [C, N]).extents [c, s])) :=
      Ops.mem_fillShare.2 ⟨[c, s], hidx, rfl, by rw [k23S2_view_addrAt2]; rfl⟩
    have ht : 0 + Ops.fillOwner (plan (view d reg [C, N])).2.2 128 (Ops.flatIndex (view d reg [C, N]).extents [c, s]) < 128 := by
      unfold Ops.fillOwner; have := Nat.mod_lt (Ops.flatIndex (view d reg [C, N]).extents [c, s] / (plan (view d reg [C, N])).2.2) (show 0 < 128 by norm_num); omega
    exact (hI d _ hd ht (hD d _ hd ht)).2 _ ⟨reg, hreg, hsh⟩

/-! ## 5. Step (d): no error start when the launch state has `N` ranks -/

/-- Before its first own event a CTA 0 thread is ready at its `.ok` start cursor or waiting. -/
def K23S4Start (l : Dist.Launch (Except String Cursor)) (a : Agent) (c : Config (Except String Cursor)) : Prop :=
  ownOf a c.trace = [] → (∃ p, l.start a = some (.ok p) ∧ c.pc a = some (.ready (.ok p))) ∨
    ∃ h tl k, c.pc a = some (.waiting h tl k)

/-- CANDIDATE. **Step (d), the error start.** For a launch state `σ₀` with `N` ranks (the condition
`toExecFrame` checks, round 89A's `genK23_start_ok`), in every run from the int32 range a CTA 0
thread with no own event is ready at its `.ok` start or waiting: its start cursor emits the `DD:61`
arrival (`genK23_cta0_chain`), so it cannot finish with no own event. -/
theorem genK23S4_start {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hσ : σ₀.numRanks = N) {σ : DistState} (hR : K23Range N E A B σ) {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23S4Start (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) c := by
  obtain ⟨p0, hs0⟩ := genK23_start_ok plan env σ₀ (A := A) hS hσ hr (by omega : 0 < N + 1) htx
  have hstep : ∀ {xs s t ch}, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      step (genK23Launch plan env σ₀ N E C A T) s ch t →
      K23S4Start (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) s →
      K23S4Start (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) t := by
    intro xs s t ch r0 st hI hnil
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      have e0 : Machine.trace ⟨mem, s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩ =
          s.trace := k23S3_trace_seg _ _ rfl
      have hnil' : ownOf (genAgent r 0 tx) s.trace = [] := by rw [← e0]; exact hnil
      by_cases ea : a = genAgent r 0 tx
      · subst ea
        rcases hI hnil' with ⟨p, hs, hp⟩ | ⟨h, tl, k, hp⟩ <;> rw [atPC] at hp <;> cases hp
        refine .inr ?_
        have hc := (genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs s.mem s.mem s.mem).1
        refine ⟨⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩, [],
          fun _ => .ok (q61 (factFrame N E C A T r tx s.mem none)), ?_⟩
        show Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _
        rw [Function.update_self, hc]
        rfl
      · rcases hI hnil' with ⟨p, hs, hp⟩ | ⟨h, tl, k, hp⟩
        · exact .inl ⟨p, hs, by simpa [Function.update_of_ne (Ne.symm ea)] using hp⟩
        · exact .inr ⟨h, tl, k, by simpa [Function.update_of_ne (Ne.symm ea)] using hp⟩
    | @fire b h tl k final values atPC owned events =>
      obtain ⟨hh, -⟩ := FireGroup.k23Shape events
      have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
        rw [Machine.trace, hh, List.filterMap_append]
        simp [Machine.trace, Occurrence.event?, List.filterMap_map]
      have hnil' : ownOf (genAgent r 0 tx) (s.trace ++ (h :: tl).map (fun x => (x.actor, x.event))) = [] := by
        rw [← htr]; exact hnil
      rw [ownOf_append, List.append_eq_nil_iff] at hnil'
      by_cases eb : b = genAgent r 0 tx
      · subst eb
        exfalso
        have hw := owned h (List.mem_cons_self ..)
        have : (h.actor, h.event) ∈ ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) :=
          List.mem_filter.2 ⟨List.mem_cons_self .., by simpa [genAgent, Agent.within] using hw⟩
        rw [hnil'.2] at this; cases this
      · rcases hI hnil'.1 with ⟨p, hs, hp⟩ | ⟨h', tl', k', hp⟩
        · exact .inl ⟨p, hs, by simpa [Function.update_of_ne (Ne.symm eb)] using hp⟩
        · exact .inr ⟨h', tl', k', by simpa [Function.update_of_ne (Ne.symm eb)] using hp⟩
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23S4Start (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) s →
      K23S4Start (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih => exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (hstep r0 st h0)
  intro sched c run
  exact H run [] (.nil _) (fun _ => .inl ⟨p0, hs0, by simp [Launch.initial, hs0]⟩)

/-- CANDIDATE. **Step (d) for a complete run, with the error start excluded**: for a launch state
with `N` ranks, every CTA 0 thread `tx < N` of a complete run from the int32 range ran its
`DD:91`–`DD:97` segment (more than `|k23Own4|` own entries) or finished at the `DD:72` load error
(round 93E's `genK23S3_complete` without its first case). -/
theorem genK23S4_complete {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hσ : σ₀.numRanks = N) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hc : Complete f) {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    (ownOf (genAgent r 0 tx) f.trace).length + 2 = (k23Own3 N E r tx).length ∨
    (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) f.trace).length := by
  rcases genK23S3_complete plan env σ₀ hN hS hP hNE hR run hc hr htx hlt with h | h | h
  · exfalso
    rcases genK23S4_start plan env σ₀ hN hS hσ hR hr htx _ _ run (List.length_eq_zero_iff.1 h) with
      ⟨p, -, hp⟩ | ⟨h', tl, k, hp⟩ <;> rw [hc.1] at hp <;> cases hp
  · exact .inl h
  · exact .inr h

end Inv

/-! ## Axioms -/

#axiomsClean genK23S4_uwalk_ge
#axiomsClean genK23S4_walk
#axiomsClean genK23S4_split
#axiomsClean genK23S4_p87At
#axiomsClean k23S4_ph1
#axiomsClean k23S4_ph2
#axiomsClean k23S4_loc
#axiomsClean genK23S4_wr
#axiomsClean k23S4_sh2_rpm
#axiomsClean k23S4_clr_sh2
#axiomsClean k23S4_sh2_space
#axiomsClean k23S4_clr_tgt
#axiomsClean k23S4_rpm_tgt
#axiomsClean k23S4_val_cells
#axiomsClean genK23S4_pre87
#axiomsClean genK23S4_seg_keep
#axiomsClean k23S4_tgt_ne
#axiomsClean genK23S4_fire_keep
#axiomsClean genK23S4_inv_step
#axiomsClean genK23S4_inv
#axiomsClean k23S4_own_lt
#axiomsClean genK23S4_post_vals
#axiomsClean genK23S4_start
#axiomsClean genK23S4_complete
#print axioms genK23S4_inv
#print axioms genK23S4_post_vals
#print axioms genK23S4_complete
#print axioms genK23S4_p87At

end VeriTile.Bench.DeepEP.GeneratedK23
