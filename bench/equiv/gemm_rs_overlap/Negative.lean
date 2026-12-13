import bench.equiv.gemm_rs_overlap.Equiv

/-!
# Negative Control: Overlapped T08 GEMM+RS Without Ready Wait (`#256`)

This module constructs `noWaitLaunch`, the exact 36-actor overlapped T08
GEMM+RS ring launch (`RingHandoff.launch`) with the consumer's `waitInEmit`
ready-wait on `inFlagAddr` removed.

We prove:
1. `noWait_sound_launch`: `noWaitLaunch` is a well-formed `SoundLaunch`.
2. `noWait_race`: a concrete 4-step prefix exhibits a `DataRace` on
   `inAddr 0 (segOf 0 0) false` between the unguarded stage-0 ring transfer
   delivery and the local GEMM producer's plain store.
3. `noWait_not_drf_not_safe`: `¬ DRF` and `¬ Safe` for `noWaitLaunch`.
4. `noWait_stale_complete`: from any initial state holding stale pre-GEMM
   values `stale` in `inAddr` and `RingK21Env init`, there exists a complete
   schedule of `noWaitLaunch` whose outputs equal
   `(ringOrder r).eval (fun p => stale p r q)` instead of the newly produced `vals`.
5. `noWait_not_equiv`: whenever the stale and produced reductions differ at
   some `(r, q)`, `noWaitLaunch` is neither `DRF`, nor `Safe`, nor `DistEquiv`
   to `seqLaunch` or `RingHandoff.launch`, AND exhibits an actual complete run
   whose observed outputs strictly disagree with every complete run of both
   `seqLaunch` and `RingHandoff.launch`.
-/

namespace VeriTile.Bench.Equiv.GemmRsOverlap

open VeriTile.Dist
open VeriTile.Triton
open VeriTile.Bench.T08
open VeriTile.Bench.T08.RingHandoff
open VeriTile.Equiv

noncomputable section

/-! ## Overlapped T08 launch without ready wait (`noWaitLaunch`) -/

/-- Program counters for the no-ready-wait overlapped T08 launch.
Identical to `RingHandoff.PC` except that `ringWaitIn` is removed. -/
inductive NoWaitPC where
  | prodStore
  | prodSet
  | prodStop
  | ringPut0
  | ringWaitRed (k : Fin 3)
  | ringK21 (k : Fin 3)
  deriving DecidableEq

/-- Producer continuation after the `acq_rel` counter RMW (identical to `RingHandoff`). -/
def noWaitProdAfterRmw : List (Option MemCell) → NoWaitPC
  | [some (.of .nat 1)] => .prodSet
  | _ => .prodStop

/-- Producer program for `noWaitLaunch` (identical K19 store + RMW + flag set). -/
def noWaitProdProg (vals : Fin 4 → Fin 4 → Bool → ℝ) (r s : Fin 4) (q : Bool) :
    AgentProgram NoWaitPC where
  segment
    | .prodStore => prodStoreSeg r s q (vals r s q)
    | _ => idleSeg (prod r s q)
  next
    | .prodStore, _ => .emitGroup (prodRmwEmit r s q) [] noWaitProdAfterRmw
    | .prodSet, _ => .emitGroup (prodSetEmit r s q) [] (fun _ => .prodStop)
    | _, _ => .finish

/-- Ring consumer program for `noWaitLaunch`: exact same NBI puts, ring flag
waits, and K21 reductions as `RingHandoff.ringProg`, but WITHOUT `waitInEmit`. -/
def noWaitRingProg (r : Fin 4) : AgentProgram NoWaitPC where
  segment
    | .ringK21 k => ringK21Seg r k
    | _ => idleSeg (ring r)
  next
    | .ringPut0, _ =>
      .emitGroup (putEmit r ⟨0, by decide⟩) [] (fun _ => .ringWaitRed ⟨0, by decide⟩)
    | .ringWaitRed k, _ =>
      .emitGroup (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringK21 k)
    | .ringK21 k, _ =>
      match k.val with
      | 0 => .emitGroup (putEmit r ⟨1, by decide⟩) [] (fun _ => .ringWaitRed ⟨1, by decide⟩)
      | 1 => .emitGroup (putEmit r ⟨2, by decide⟩) [] (fun _ => .ringWaitRed ⟨2, by decide⟩)
      | _ => .finish
    | _, _ => .finish

/-- Idle program for any agent outside the 36 active CTAs. -/
def noWaitUnusedProg (a : Agent) : AgentProgram NoWaitPC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- 36-actor overlapped T08 launch with the producer-to-consumer ready wait removed. -/
def noWaitLaunch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch NoWaitPC where
  program a :=
    match prodLookup a with
    | some (r, s, q) => noWaitProdProg vals r s q
    | none =>
      match ringLookup a with
      | some r => noWaitRingProg r
      | none => noWaitUnusedProg a
  start a :=
    match prodLookup a with
    | some _ => some .prodStore
    | none =>
      match ringLookup a with
      | some _ => some .ringPut0
      | none => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

private theorem noWaitLaunch_prog_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r s : Fin 4) (q : Bool) :
    (noWaitLaunch w vals).program (prod r s q) = noWaitProdProg vals r s q := by
  simp [noWaitLaunch, prodLookup_prod]

private theorem noWaitLaunch_prog_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r : Fin 4) :
    (noWaitLaunch w vals).program (ring r) = noWaitRingProg r := by
  simp [noWaitLaunch, prodLookup_ring, ringLookup_ring]

private theorem noWaitLaunch_start_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (r s : Fin 4) (q : Bool) :
    ((noWaitLaunch w vals).initial init).pc (prod r s q) = some (.ready .prodStore) := by
  simp [Launch.initial, noWaitLaunch, prodLookup_prod]

private theorem noWaitLaunch_start_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (r : Fin 4) :
    ((noWaitLaunch w vals).initial init).pc (ring r) = some (.ready .ringPut0) := by
  simp [Launch.initial, noWaitLaunch, prodLookup_ring, ringLookup_ring]

private theorem noWaitLaunch_start_other (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (a : Agent)
    (hP : ∀ r s q, a ≠ prod r s q) (hR : ∀ r, a ≠ ring r) :
    ((noWaitLaunch w vals).initial init).pc a = none := by
  have hp : prodLookup a = none := by
    cases h : prodLookup a with
    | none => rfl
    | some u => exact (hP u.1 u.2.1 u.2.2 (prodLookup_eq_some h)).elim
  have hr : ringLookup a = none := by
    cases h : ringLookup a with
    | none => rfl
    | some r => exact (hR r (ringLookup_eq_some h)).elim
  simp [Launch.initial, noWaitLaunch, hp, hr]

private theorem noWait_history_owner_eq_program {w vals s sched f}
    (run : Run (noWaitLaunch w vals) ((noWaitLaunch w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go {c1 c2 cs} (h : (∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a))
      (r : Run (noWaitLaunch w vals) c1 cs c2) :
      (∀ occ ∈ c2.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c2.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
    induction r with
    | nil => exact h
    | cons st _ ih =>
      apply ih
      cases st with
      | @segment a0 pc0 seg0 mem0 atPC code owner _ _ =>
        refine ⟨fun occ hm a hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases List.mem_append.mp hm with hm | hm
          · exact h.1 occ hm a hp
          · rw [List.mem_singleton.mp hm] at hp ⊢
            simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; rfl
        · by_cases ha : a' = a0
          · subst ha
            simp only [Function.update_self, noWaitLaunch] at hpc
            cases hp1 : prodLookup a' with
            | some t =>
              rw [hp1] at hpc
              have hEq := prodLookup_eq_some hp1; subst hEq
              cases pc0 <;> simp [noWaitProdProg, Next.cursor] at hpc
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
            | none =>
              rw [hp1] at hpc
              cases hr1 : ringLookup a' with
              | some r =>
                rw [hr1] at hpc
                have hEq := ringLookup_eq_some hr1; subst hEq
                cases pc0 with
                | ringPut0 =>
                  simp [noWaitRingProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringWaitRed k1 =>
                  simp [noWaitRingProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringK21 k1 =>
                  fin_cases k1 <;> simp [noWaitRingProg, Next.cursor] at hpc
                  · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                  · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | _ => simp [noWaitRingProg, Next.cursor] at hpc
              | none => rw [hr1] at hpc; simp [noWaitUnusedProg, Next.cursor] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | @fire a0 e0 es0 k0 _ _ atPC _ events =>
        have hself := h.2 a0 e0 es0 k0 atPC
        have hfg : ∀ {a0 m0 es0 m1 vs1}, (∀ x ∈ es0, x.actor = a0) →
            FireGroup (noWaitLaunch w vals) a0 m0 es0 m1 vs1 →
            ∀ occ ∈ m1.history, occ ∈ m0.history ∨ (∀ a', occ.program? = some a' → occ.owner = a') := by
          intro a0 m0 es0 m1 vs1 hown fg
          induction fg with
          | nil => intro occ hm; exact Or.inl hm
          | cons _ _ _ _ rest ihf =>
            intro occ hm
            rcases ihf (fun x hx => hown x (List.mem_cons_of_mem _ hx)) occ hm with hmid | hnew
            · rcases List.mem_append.mp hmid with hprev | hsing
              · exact Or.inl hprev
              · rw [List.mem_singleton.mp hsing]
                exact Or.inr (fun a' hp => by
                  simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
                  exact hown _ List.mem_cons_self)
            · exact Or.inr hnew
        refine ⟨fun occ hm a' hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases hfg hself events occ hm with hprev | hnew
          · exact h.1 occ hprev a' hp
          · exact hnew a' hp
        · by_cases ha : a' = a0
          · subst ha; simp [Function.update_self] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | deliver _ _ _ _ _ _ _ =>
        refine ⟨fun occ hm a' hp => ?_, h.2⟩
        rcases List.mem_append.mp hm with hprev | hsing
        · exact h.1 occ hprev a' hp
        · rw [List.mem_singleton.mp hsing] at hp; simp [Occurrence.program?] at hp
  exact go ⟨fun _ hm => by simp [Launch.initial] at hm, fun a e es k hpc => by
    simp only [Launch.initial, Option.map_eq_some_iff] at hpc
    obtain ⟨_, _, hEq⟩ := hpc; cases hEq⟩ run

/-- `noWaitLaunch` is a well-formed, sound launch (`SoundLaunch`). -/
theorem noWait_sound_launch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    SoundLaunch (noWaitLaunch w vals) := by
  have hwithin : ∀ a : Agent, a.within a := fun a => by
    cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
  refine {
    localNext := fun a pc _ _ _ _ => by
      simp only [noWaitLaunch]
      cases prodLookup a with
      | some _ => cases pc <;> rfl
      | none =>
        cases ringLookup a with
        | some _ => cases pc <;> rfl
        | none => rfl
    footprints := fun a pc => by
      simp only [noWaitLaunch]
      cases hp : prodLookup a with
      | some t =>
        rcases t with ⟨r, s, q⟩
        cases pc with
        | prodStore => exact prodStoreSeg_footprintSound r s q (vals r s q)
        | _ => exact idleSeg_footprintSound (prod r s q)
      | none =>
        cases hr : ringLookup a with
        | some r =>
          cases pc with
          | ringK21 k => exact K21.segment_footprintSound (ringCta r) _ _ _ 2
          | _ => exact idleSeg_footprintSound (ring r)
        | none => exact idleSeg_footprintSound a
    pidLength := fun a c hstart hcta => by
      simp only [noWaitLaunch] at hstart ⊢
      cases hp : prodLookup a with
      | some t =>
        have hEq := prodLookup_eq_some hp; subst hEq
        simp only [prod, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
      | none =>
        rw [hp] at hstart
        cases hr : ringLookup a with
        | some r =>
          have hEq := ringLookup_eq_some hr; subst hEq
          simp only [ring, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
        | none => rw [hr] at hstart; cases hstart
    groups := fun a pc _ h t k hnext => by
      simp only [noWaitLaunch] at hnext
      cases hp : prodLookup a with
      | some u =>
        rw [hp] at hnext
        have hEq := prodLookup_eq_some hp; subst hEq
        cases pc <;> simp [noWaitProdProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact hwithin _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact hwithin _⟩
      | none =>
        rw [hp] at hnext
        cases hr : ringLookup a with
        | some r =>
          rw [hr] at hnext
          have hEq := ringLookup_eq_some hr; subst hEq
          cases pc <;> simp [noWaitRingProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact hwithin _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact hwithin _⟩
          · split at hnext <;> cases hnext
            · exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact hwithin _⟩
            · exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact hwithin _⟩
        | none => rw [hr] at hnext; cases pc <;> simp [noWaitUnusedProg] at hnext
    nestedPath := fun _ _ _ run x hx y hy a hpx hpy => by
      have hown := (noWait_history_owner_eq_program run).1
      rw [hown x hx a hpx, hown y hy a hpy]; exact Or.inl (hwithin a)
    uniqueThreadPath := fun _ _ _ run x hx y hy c g t hox hoy a b hpx hpy => by
      have hown := (noWait_history_owner_eq_program run).1
      have h1 := hown x hx a hpx; have h2 := hown y hy b hpy
      rw [hox] at h1; rw [hoy] at h2; exact h1.symm.trans h2
    rosters := fun s sched f run =>
      Launch.BarrierFree.rosters (l := noWaitLaunch w vals) (by
        intro e ⟨a, pc, st, h, t, k, hnext, hmem⟩
        simp only [noWaitLaunch] at hnext
        cases hp : prodLookup a with
        | some u =>
          rw [hp] at hnext
          cases pc <;> simp [noWaitProdProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp [prodRmwEmit] at hmem; subst hmem
            simp [Event.bump?, Counter.IsBarrier, noWaitLaunch]
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp [prodSetEmit] at hmem; subst hmem
            simp [Event.bump?, Counter.IsBarrier, noWaitLaunch]
        | none =>
          rw [hp] at hnext
          cases hr : ringLookup a with
          | some r =>
            rw [hr] at hnext
            cases pc <;> simp [noWaitRingProg] at hnext
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp [putEmit] at hmem; subst hmem
              simp [Event.bump?, Counter.IsBarrier, noWaitLaunch, ringTransfer]
              rintro _ _ rfl hb; cases hb; simp
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp [waitRedEmit] at hmem; subst hmem
              simp [Event.bump?, Counter.IsBarrier, noWaitLaunch]
            · split at hnext <;> cases hnext
              · simp [putEmit] at hmem; subst hmem
                simp [Event.bump?, Counter.IsBarrier, noWaitLaunch, ringTransfer]
                rintro _ _ rfl hb; cases hb; simp
              · simp [putEmit] at hmem; subst hmem
                simp [Event.bump?, Counter.IsBarrier, noWaitLaunch, ringTransfer]
                rintro _ _ rfl hb; cases hb; simp
          | none => rw [hr] at hnext; cases pc <;> simp [noWaitUnusedProg] at hnext)
        s sched f run
  }

/-! ## Concrete data race (`DataRace`, `¬ DRF`, `¬ Safe`) -/

private theorem accessibleAt_local_nw (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem accessibleAt_symm_nw (a : Agent) (p : Addr) (hsp : ∃ r, p.space = .global r)
    (hsym : isSymm p.region = Bool.true) : AccessibleAt isSymm a p := by
  obtain ⟨r, hr⟩ := hsp
  exact ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inr hsym⟩

private theorem actor_within_self_nw (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem ringTransfer_complete_accesses_nw {r : Fin 4} {h : Fin 3} {ak p m}
    (hm : (ak, p, m) ∈ (Event.complete (ringTransfer r h)).accesses) :
    (ak = .store ∧ m = .plain ∧ ∃ q : Bool, p = redAddr (toRank r) (segOf r ⟨h.val, by omega⟩) q) ∨
    (ak = .load ∧ m = .plain ∧ ∃ q : Bool,
      (h.val = 0 ∧ p = inAddr r (segOf r ⟨h.val, by omega⟩) q) ∨
      (h.val ≠ 0 ∧ p = redAddr r (segOf r ⟨h.val, by omega⟩) q)) ∨
    (ak = .store ∧ p = redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩) ∧ m = .shmem .release) := by
  simp only [Event.accesses, ringTransfer, ↓reduceIte, Option.map_some, Option.getD_some,
    Bump.accesses, SignalOp.kind, List.mem_append, List.mem_map, List.mem_singleton, Prod.mk.injEq] at hm
  rcases hm with (⟨a, ha, rfl, rfl, rfl⟩ | ⟨a, ha, rfl, rfl, rfl⟩) | h1
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · exact Or.inl ⟨rfl, rfl, Bool.false, rfl⟩
    · exact Or.inl ⟨rfl, rfl, Bool.true, rfl⟩
  · by_cases hz : h.val = 0
    · rw [if_pos hz] at ha; simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.false, Or.inl ⟨hz, rfl⟩⟩)
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.true, Or.inl ⟨hz, rfl⟩⟩)
    · rw [if_neg hz] at ha; simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.false, Or.inr ⟨hz, rfl⟩⟩)
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.true, Or.inr ⟨hz, rfl⟩⟩)
  · exact Or.inr (Or.inr h1)

private theorem ringTransfer_accessible (r : Fin 4) (h : Fin 3) :
    (Event.complete (ringTransfer r h)).AccessibleBy isSymm (ring r) := by
  intro ak p m hm
  rcases ringTransfer_complete_accesses_nw hm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, ⟨_, rfl⟩ | ⟨_, rfl⟩⟩ | ⟨_, rfl, _⟩
  · exact accessibleAt_symm_nw _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _)
  · exact accessibleAt_local_nw _ _ rfl
  · exact accessibleAt_local_nw _ _ rfl
  · exact accessibleAt_symm_nw _ _ ⟨_, rfl⟩ (redFlagAddr_symm _ _)

/-- No `DirectHB` edge can terminate at a `.segment` occurrence that is the very first
occurrence of its owner in `h`. -/
private theorem no_hb_into_first_segment {P : Type} {l : Launch P} {h : History} {p : Addr}
    {j : Nat} {a : Agent} {rd wr : Set Addr}
    (hj : h[j]? = some (.segment a rd wr))
    (hfirst : ∀ i, i < j → (h[i]? >>= Occurrence.program?) ≠ some a) :
    ∀ i, ¬ HB l h p i j := by
  have hnoDirect : ∀ k, ¬ DirectHB l h p k j := by
    intro k ⟨x, y, hx, hy, hlt, hdisj⟩
    rw [hj] at hy; cases hy
    rcases hdisj with ⟨a', hpx, hpy⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨_, _, _, _, _, hEy, _⟩ |
      hcnt | hm6 | hq
    · simp only [Occurrence.program?, Option.some.injEq] at hpy; subst hpy
      exact hfirst k hlt (by rw [hx]; exact hpx)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
      rw [hj] at hdst; simp [Occurrence.event?] at hdst
    · cases hdel
    · simp [Occurrence.event?] at hEy
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hcnt
      rw [hj] at hdst; simp [Occurrence.event?] at hdst
    · obtain ⟨_, _, _, _, hdst, _⟩ := hm6.target
      rw [hj] at hdst; simp [Occurrence.event?] at hdst
    · obtain ⟨_, _, _, _, hdst, _⟩ := hq.target
      rw [hj] at hdst; simp [Occurrence.event?] at hdst
  intro i hb
  cases hb with
  | single e => exact hnoDirect i e
  | tail _ e => exact hnoDirect _ e

/-- Removing the ready wait from T08 introduces an immediate 4-step data race on
`inAddr 0 (segOf 0 0) false` between `ring 0`'s unguarded stage-0 transfer delivery
and `prod 0 (segOf 0 0) false`'s plain GEMM tile store. -/
theorem noWait_race (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState) :
    ∃ sched final,
      Run (noWaitLaunch w vals) ((noWaitLaunch w vals).initial init) sched final ∧
      DataRace (noWaitLaunch w vals) final.history := by
  let l := noWaitLaunch w vals
  let r0 : Fin 4 := ⟨0, by decide⟩
  let s0 : Fin 4 := segOf r0 ⟨0, by decide⟩
  let c0 := l.initial init
  -- Step 0: ring 0 runs idleSeg at `.ringPut0`
  let c1 : Config NoWaitPC := { c0 with
    history := [.segment (ring r0) ∅ ∅]
    pc := Function.update c0.pc (ring r0) (some (.waiting (putEmit r0 ⟨0, by decide⟩) [] (fun _ => .ringWaitRed ⟨0, by decide⟩))) }
  have st1 : step l c0 (.agent (ring r0)) c1 := by
    have hpc0 : c0.pc (ring r0) = some (.ready .ringPut0) := noWaitLaunch_start_ring w vals init r0
    have hst : step l c0 (.agent (ring r0)) _ :=
      step.segment (l := l) (seg := idleSeg (ring r0)) hpc0 (by rw [noWaitLaunch_prog_ring]; rfl) rfl
        (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [c1, c0, l, Launch.initial, idleSeg, noWaitLaunch_prog_ring, noWaitRingProg, Next.cursor] using hst
  -- Step 1: ring 0 fires `putEmit r0 0` (initiating stage-0 NBI transfer without waiting on `inFlagAddr`)
  let o0 : Outstanding := ⟨ring r0, ringTransfer r0 ⟨0, by decide⟩, 1, none⟩
  let c2 : Config NoWaitPC := { c1 with
    history := c1.history ++ [.issued (ring r0) (putEmit r0 ⟨0, by decide⟩)]
    pending := [o0]
    pc := Function.update c1.pc (ring r0) (some (.ready (.ringWaitRed ⟨0, by decide⟩))) }
  have st2 : step l c1 (.agent (ring r0)) c2 := by
    have hpc1 : c1.pc (ring r0) = some (.waiting (putEmit r0 ⟨0, by decide⟩) [] (fun _ => .ringWaitRed ⟨0, by decide⟩)) := by
      simp [c1]
    have hst : step l c1 (.agent (ring r0)) _ :=
      step.fire (l := l) hpc1
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_nw _)
        (.cons (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
          (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
          (by simp [PendingFence, putEmit])
          (Fire.initiate (ring r0) (ringTransfer r0 ⟨0, by decide⟩) (by simp [ringTransfer])) (.nil _))
    simpa [c2, o0, c1, c0, Launch.initial] using hst
  -- Step 2: deliver `o0` (reads `inAddr r0 s0 false` in plain mode!)
  let b0 : Bump := ⟨.word (redFlagAddr (toRank r0) s0), .set, 1, .shmem .release⟩
  let m3 : DistState :=
    w.put (w.put (w.put init (redAddr (toRank r0) s0 Bool.false) (init.cell (inAddr r0 s0 Bool.false)))
      (redAddr (toRank r0) s0 Bool.true) (init.cell (inAddr r0 s0 Bool.true)))
      (redFlagAddr (toRank r0) s0) (.of .nat 1)
  let c3 : Config NoWaitPC := { c2 with
    mem := m3
    history := c2.history ++ [.delivered o0.owner o0.transfer o0.start]
    pending := [] }
  have st3 : step l c2 (.delivery o0.start) c3 :=
    step.deliver (pre := []) (post := []) (o := o0) (b := b0) (old := 0) rfl rfl
      (fun h => by cases h) (fun _ hp => by cases hp)
      (fun p hp => by
        simp only [b0, Counter.word.injEq] at hp; subst hp
        simp only [o0, ringTransfer, List.mem_cons, List.not_mem_nil, or_false]
        rintro (h1 | h1) <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)
      (ringTransfer_accessible r0 ⟨0, by decide⟩) (fun _ _ _ _ _ hp => by cases hp)
  -- Step 3: `prod r0 s0 false` executes its K19 store to `inAddr r0 s0 false` (plain write!)
  obtain ⟨m4, hr4, hrd4, hwr4, _, _, _⟩ := prodStoreSeg_run r0 s0 Bool.false (vals r0 s0 Bool.false) m3
  let c4 : Config NoWaitPC := { c3 with
    mem := m4
    history := c3.history ++ [.segment (prod r0 s0 Bool.false) ∅ {inAddr r0 s0 Bool.false}]
    pc := Function.update c3.pc (prod r0 s0 Bool.false) (some (.waiting (prodRmwEmit r0 s0 Bool.false) [] noWaitProdAfterRmw)) }
  have st4 : step l c3 (.agent (prod r0 s0 Bool.false)) c4 := by
    have hpc3 : c3.pc (prod r0 s0 Bool.false) = some (.ready .prodStore) := by
      simp only [c3, c2, c1, Function.update_of_ne (prod_ne_ring r0 s0 r0 Bool.false)]
      exact noWaitLaunch_start_prod w vals init r0 s0 Bool.false
    have hst : step l c3 (.agent (prod r0 s0 Bool.false)) _ :=
      step.segment (l := l) (seg := prodStoreSeg r0 s0 Bool.false (vals r0 s0 Bool.false)) hpc3
        (by rw [noWaitLaunch_prog_prod]; rfl) rfl
        (fun p hp => by
          change p ∈ (prodStoreSeg r0 s0 Bool.false (vals r0 s0 Bool.false)).reads m3 ∪
            (prodStoreSeg r0 s0 Bool.false (vals r0 s0 Bool.false)).writes m3 at hp
          rw [hrd4, hwr4, Set.empty_union] at hp; cases hp
          exact ⟨accessibleAt_local_nw _ _ rfl, fun ⟨t, hpos, _⟩ => by
            simp only [c3, c2, c1, o0, Machine.trace, Transfer.pending, List.filterMap_append,
              List.filterMap_cons, List.filterMap_nil, Occurrence.event?, putEmit, List.append_nil,
              List.cons_append, List.nil_append, List.countP_cons, List.countP_nil] at hpos
            by_cases ht : ringTransfer r0 ⟨0, by decide⟩ = t <;> simp [ht] at hpos⟩)
        hr4
    simpa [c4, c3, l, hrd4, hwr4, noWaitLaunch_prog_prod, noWaitProdProg, Next.cursor] using hst
  -- Exhibit the data race between index 2 (transfer delivery read) and index 3 (producer store)!
  refine ⟨[.agent (ring r0), .agent (ring r0), .delivery 1, .agent (prod r0 s0 Bool.false)], c4,
    .cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _)))), ?_⟩
  refine ⟨2, 3, .delivered (ring r0) (ringTransfer r0 ⟨0, by decide⟩) 1,
    .segment (prod r0 s0 Bool.false) ∅ {inAddr r0 s0 Bool.false},
    inAddr r0 s0 Bool.false, .load, .store, .plain, .plain, by decide, ?_, ?_, ?_, ?_,
    Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  · simp [c4, c3, c2, c1, o0]
  · simp [c4, c3, c2, c1]
  · simp [Occurrence.access, Event.accesses, ringTransfer, s0]
  · simp [Occurrence.access]
  · refine no_hb_into_first_segment (j := 3) (a := prod r0 s0 Bool.false)
      (rd := ∅) (wr := {inAddr r0 s0 Bool.false})
      (by simp [c4, c3, c2, c1]) (fun i hi => ?_) 2
    have hiCases : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases hiCases with rfl | rfl | rfl
    · simp [c4, c3, c2, c1, Occurrence.program?]; exact (prod_ne_ring r0 s0 r0 Bool.false).symm
    · simp [c4, c3, c2, c1, Occurrence.program?, putEmit]; exact (prod_ne_ring r0 s0 r0 Bool.false).symm
    · simp [c4, c3, c2, c1, o0, Occurrence.program?]

/-- Removing the ready wait destroys both `DRF` and `Safe`. -/
theorem noWait_not_drf_not_safe (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState) :
    ¬ DRF (noWaitLaunch w vals) init ∧ ¬ Safe (noWaitLaunch w vals) init := by
  have hnotDrf : ¬ DRF (noWaitLaunch w vals) init := by
    intro hdrf
    obtain ⟨sched, final, hrun, hrace⟩ := noWait_race w vals init
    exact hdrf sched final hrun hrace
  exact ⟨hnotDrf, fun hsafe => hnotDrf hsafe.2.1⟩

/-! ## Complete stale-read execution of `noWaitLaunch` -/

private theorem run_append_nw {w vals} {c1 c2 c3 : Config NoWaitPC} {s1 s2 : Schedule}
    (r1 : Run (noWaitLaunch w vals) c1 s1 c2) (r2 : Run (noWaitLaunch w vals) c2 s2 c3) :
    Run (noWaitLaunch w vals) c1 (s1 ++ s2) c3 := by
  induction r1 with
  | nil => exact r2
  | cons stp _ ih => exact .cons stp (ih r2)

/-- Track `InFlight c.trace p` via a clean invariant: `c.trace` has zero pending
transfers (`tr.pending c.trace = 0` for every transfer `tr`). -/
private def TraceBalanced (t : Trace) : Prop :=
  ∀ tr : Transfer, tr.pending t = 0

private theorem not_inFlight_of_balanced {P : Type} {c : Config P} (hb : TraceBalanced c.trace) (p : Addr) :
    ¬ InFlight c.trace p := fun ⟨tr, hpos, _⟩ => by rw [hb tr] at hpos; omega

private theorem traceBalanced_initial {P : Type} (l : Launch P) (init : DistState) :
    TraceBalanced (l.initial init).trace := fun _ => by
  simp [Launch.initial, Machine.trace, Transfer.pending]

private theorem traceBalanced_append_nonTransfer {t : Trace} (hb : TraceBalanced t)
    (e : Agent × Event) (hni : ∀ tr, e.2 ≠ .initiate tr) (hnc : ∀ tr, e.2 ≠ .complete tr) :
    TraceBalanced (t ++ [e]) := by
  intro tr
  simp only [Transfer.pending, List.countP_append, List.countP_cons, List.countP_nil]
  have h1 : decide (e.2 = .initiate tr) = Bool.false := decide_eq_false (hni tr)
  have h2 : decide (e.2 = .complete tr) = Bool.false := decide_eq_false (hnc tr)
  rw [h1, h2]
  have h0 := hb tr
  simp only [Transfer.pending] at h0
  omega

private theorem traceBalanced_append_init_deliv {t : Trace} (hb : TraceBalanced t)
    (a : Agent) (tr0 : Transfer) :
    TraceBalanced (t ++ [(a, .initiate tr0), (a, .complete tr0)]) := by
  intro tr
  simp only [Transfer.pending, List.countP_append, List.countP_cons, List.countP_nil]
  have h0 := hb tr
  simp only [Transfer.pending] at h0
  by_cases heq : tr0 = tr
  · subst heq; simp; omega
  · simp [heq]; omega

/-- Fire `putEmit r h` (from `.waiting (putEmit r h) [] (fun _ => .ringWaitRed h)`) AND
immediately deliver it, keeping `pending = []` and `TraceBalanced`. -/
private theorem nw_fire_put_and_deliver_one {w vals} {c : Config NoWaitPC}
    (r : Fin 4) (h : Fin 3)
    (hpc : c.pc (ring r) = some (.waiting (putEmit r h) [] (fun _ => .ringWaitRed ⟨h.val, h.isLt⟩)))
    (hpend : c.pending = [])
    (hbal : TraceBalanced c.trace) :
    let src0 := if h.val = 0 then inAddr r (segOf r ⟨h.val, by omega⟩) Bool.false
                else redAddr r (segOf r ⟨h.val, by omega⟩) Bool.false
    let src1 := if h.val = 0 then inAddr r (segOf r ⟨h.val, by omega⟩) Bool.true
                else redAddr r (segOf r ⟨h.val, by omega⟩) Bool.true
    let mem' := w.put (w.put (w.put c.mem
      (redAddr (toRank r) (segOf r ⟨h.val, by omega⟩) Bool.false) (c.mem.cell src0))
      (redAddr (toRank r) (segOf r ⟨h.val, by omega⟩) Bool.true) (c.mem.cell src1))
      (redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩)) (.of .nat 1)
    ∃ sched c',
      Run (noWaitLaunch w vals) c sched c' ∧
      c'.mem = mem' ∧
      c'.pending = [] ∧
      TraceBalanced c'.trace ∧
      c'.pc = Function.update c.pc (ring r) (some (.ready (.ringWaitRed ⟨h.val, h.isLt⟩))) := by
  let l := noWaitLaunch w vals
  let s := segOf r ⟨h.val, by omega⟩
  -- Step 1: fire `putEmit r h`
  let o : Outstanding := ⟨ring r, ringTransfer r h, c.history.length, none⟩
  let c1 : Config NoWaitPC := { c with
    history := c.history ++ [.issued (ring r) (putEmit r h)]
    pending := [o]
    pc := Function.update c.pc (ring r) (some (.ready (.ringWaitRed ⟨h.val, h.isLt⟩))) }
  have st1 : step l c (.agent (ring r)) c1 := by
    have hst : step l c (.agent (ring r)) _ :=
      step.fire (l := l) hpc
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_nw _)
        (.cons (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
          (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
          (by simp [PendingFence, putEmit])
          (Fire.initiate (ring r) (ringTransfer r h) (by fin_cases h <;> simp [ringTransfer])) (.nil _))
    simpa [c1, o, hpend] using hst
  -- Step 2: deliver `o`
  let b : Bump := ⟨.word (redFlagAddr (toRank r) s), .set, 1, .shmem .release⟩
  let src0 := if h.val = 0 then inAddr r s Bool.false else redAddr r s Bool.false
  let src1 := if h.val = 0 then inAddr r s Bool.true else redAddr r s Bool.true
  let mem' := w.put (w.put (w.put c.mem (redAddr (toRank r) s Bool.false) (c.mem.cell src0))
      (redAddr (toRank r) s Bool.true) (c.mem.cell src1)) (redFlagAddr (toRank r) s) (.of .nat 1)
  let c2 : Config NoWaitPC := { c1 with
    mem := mem'
    history := c1.history ++ [.delivered o.owner o.transfer o.start]
    pending := [] }
  have hmemEq : (let data := o.values.getD (o.transfer.src.map c1.mem.cell)
      let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c1.mem
      w.put copied (redFlagAddr (toRank r) s) (.of .nat 1)) = mem' := by
    dsimp only [o, c1, ringTransfer, mem', src0, src1, s]
    by_cases hz : h.val = 0 <;> simp [hz]
  have st2 : step l c1 (.delivery o.start) c2 := by
    have hst : step l c1 (.delivery o.start)
        { c1 with
          mem := (let data := o.values.getD (o.transfer.src.map c1.mem.cell)
                  let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c1.mem
                  w.put copied (redFlagAddr (toRank r) s) (.of .nat 1))
          history := c1.history ++ [.delivered o.owner o.transfer o.start]
          pending := [] } :=
      step.deliver (l := l) (pre := []) (post := []) (o := o) (b := b) (old := 0) rfl rfl
        (fun h1 => by cases h1) (fun _ hp => by cases hp)
        (fun p hp => by
          simp only [b, Counter.word.injEq] at hp; subst hp
          simp only [o, ringTransfer, List.mem_cons, List.not_mem_nil, or_false]
          rintro (h1 | h1) <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)
        (ringTransfer_accessible r h) (fun _ _ _ _ _ hp => by cases hp)
    rw [hmemEq] at hst
    exact hst
  have hbal2 : TraceBalanced c2.trace := by
    have htr : c2.trace = c.trace ++ [(ring r, .initiate (ringTransfer r h)), (ring r, .complete (ringTransfer r h))] := by
      simp [c2, c1, o, Machine.trace, List.filterMap_append, Occurrence.event?, putEmit]
    rw [htr]
    exact traceBalanced_append_init_deliv hbal (ring r) (ringTransfer r h)
  exact ⟨[.agent (ring r), .delivery o.start], c2, .cons st1 (.cons st2 (.nil _)), rfl, rfl, hbal2, rfl⟩

/-- Advance all 4 `ring r` from `.ready .ringPut0` to `.waiting (putEmit r 0) [] ...`. -/
private theorem nw_idle_put0_all {w vals} {c : Config NoWaitPC}
    (hpcR : ∀ r, c.pc (ring r) = some (.ready .ringPut0))
    (hpend : c.pending = []) (hbal : TraceBalanced c.trace) :
    ∃ sched c',
      Run (noWaitLaunch w vals) c sched c' ∧
      c'.mem = c.mem ∧ c'.pending = [] ∧ TraceBalanced c'.trace ∧
      (∀ r, c'.pc (ring r) = some (.waiting (putEmit r ⟨0, by decide⟩) [] (fun _ => .ringWaitRed ⟨0, by decide⟩))) ∧
      (∀ a, (∀ r, a ≠ ring r) → c'.pc a = c.pc a) := by
  let l := noWaitLaunch w vals
  have stepOne : ∀ (r : Fin 4) (c0 : Config NoWaitPC),
      c0.pc (ring r) = some (.ready .ringPut0) → c0.pending = [] → TraceBalanced c0.trace →
      ∃ s c1, Run l c0 s c1 ∧ c1.mem = c0.mem ∧ c1.pending = [] ∧ TraceBalanced c1.trace ∧
        c1.pc = Function.update c0.pc (ring r) (some (.waiting (putEmit r ⟨0, by decide⟩) [] (fun _ => .ringWaitRed ⟨0, by decide⟩))) := by
    intro r c0 hpc hpe hba
    let c1 : Config NoWaitPC := { c0 with
      history := c0.history ++ [.segment (ring r) ∅ ∅]
      pc := Function.update c0.pc (ring r) (some (.waiting (putEmit r ⟨0, by decide⟩) [] (fun _ => .ringWaitRed ⟨0, by decide⟩))) }
    have st1 : step l c0 (.agent (ring r)) c1 := by
      have hst : step l c0 (.agent (ring r)) _ :=
        step.segment (l := l) (seg := idleSeg (ring r)) hpc (by rw [noWaitLaunch_prog_ring]; rfl) rfl
          (fun _ hp => by simp [idleSeg] at hp) rfl
      simpa [c1, l, idleSeg, noWaitLaunch_prog_ring, noWaitRingProg, Next.cursor] using hst
    have hba1 : TraceBalanced c1.trace := by
      have htr : c1.trace = c0.trace := by simp [c1, Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr]; exact hba
    exact ⟨[.agent (ring r)], c1, .cons st1 (.nil _), rfl, hpe, hba1, rfl⟩
  obtain ⟨s0, c0, r0, hm0, hp0, hb0, hpc0⟩ := stepOne ⟨0, by decide⟩ c (hpcR _) hpend hbal
  obtain ⟨s1, c1, r1, hm1, hp1, hb1, hpc1⟩ := stepOne ⟨1, by decide⟩ c0 (by rw [hpc0, Function.update_of_ne (by decide)]; exact hpcR _) hp0 hb0
  obtain ⟨s2, c2, r2, hm2, hp2, hb2, hpc2⟩ := stepOne ⟨2, by decide⟩ c1 (by rw [hpc1, Function.update_of_ne (by decide), hpc0, Function.update_of_ne (by decide)]; exact hpcR _) hp1 hb1
  obtain ⟨s3, c3, r3, hm3, hp3, hb3, hpc3⟩ := stepOne ⟨3, by decide⟩ c2 (by rw [hpc2, Function.update_of_ne (by decide), hpc1, Function.update_of_ne (by decide), hpc0, Function.update_of_ne (by decide)]; exact hpcR _) hp2 hb2
  refine ⟨s0 ++ s1 ++ s2 ++ s3, c3, run_append_nw (run_append_nw (run_append_nw r0 r1) r2) r3,
    hm3.trans (hm2.trans (hm1.trans hm0)), hp3, hb3, fun r => ?_, fun a ha => ?_⟩
  · fin_cases r
    · rw [hpc3, Function.update_of_ne (by decide), hpc2, Function.update_of_ne (by decide), hpc1, Function.update_of_ne (by decide), hpc0]; simp
    · rw [hpc3, Function.update_of_ne (by decide), hpc2, Function.update_of_ne (by decide), hpc1]; simp
    · rw [hpc3, Function.update_of_ne (by decide), hpc2]; simp
    · rw [hpc3]; simp
  · rw [hpc3, Function.update_of_ne (ha _), hpc2, Function.update_of_ne (ha _),
        hpc1, Function.update_of_ne (ha _), hpc0, Function.update_of_ne (ha _)]

/-- Named cursor after `ringK21Seg r k` finishes in `noWaitRingProg r`. -/
private def nextCurAfterK21 (r : Fin 4) (k : Fin 3) : Option (Cursor NoWaitPC) :=
  match k with
  | ⟨0, _⟩ => some (.waiting (putEmit r ⟨1, by decide⟩) [] (fun _ => .ringWaitRed ⟨1, by decide⟩))
  | ⟨1, _⟩ => some (.waiting (putEmit r ⟨2, by decide⟩) [] (fun _ => .ringWaitRed ⟨2, by decide⟩))
  | ⟨2, _⟩ => none

/-- Execute one rank's `waitRed k` and `k21 k` step (`idleSeg`, fire `waitRedEmit`,
then run `ringK21Seg r k`), preserving `pending = []` and `TraceBalanced`. -/
private theorem nw_wait_and_k21_one {w vals} {c : Config NoWaitPC}
    (r : Fin 4) (k : Fin 3) (in0 in1 red0 red1 : ℝ)
    (hpc : c.pc (ring r) = some (.ready (.ringWaitRed k)))
    (hpend : c.pending = [])
    (hbal : TraceBalanced c.trace)
    (hEnv : RingK21Env c.mem)
    (hFlag : c.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 1)
    (hIn0 : c.mem.cell (inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = .of .bf16 (some in0))
    (hIn1 : c.mem.cell (inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = .of .bf16 (some in1))
    (hRed0 : c.mem.cell (redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = .of .bf16 (some red0))
    (hRed1 : c.mem.cell (redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = .of .bf16 (some red1)) :
    let s := segOf r ⟨k.val + 1, by omega⟩
    ∃ sched c',
      Run (noWaitLaunch w vals) c sched c' ∧
      c'.pending = [] ∧
      TraceBalanced c'.trace ∧
      RingK21Env c'.mem ∧
      c'.pc = Function.update c.pc (ring r) (nextCurAfterK21 r k) ∧
      (if k.val = 2 then
        c'.mem.cell (outAddr r Bool.false) = .of .bf16 (some (in0 + red0)) ∧
        c'.mem.cell (outAddr r Bool.true) = .of .bf16 (some (in1 + red1)) ∧
        ∀ p, p ≠ outAddr r Bool.false → p ≠ outAddr r Bool.true → c'.mem.cell p = c.mem.cell p
      else
        c'.mem.cell (redAddr r s Bool.false) = .of .bf16 (some (in0 + red0)) ∧
        c'.mem.cell (redAddr r s Bool.true) = .of .bf16 (some (in1 + red1)) ∧
        ∀ p, p ≠ redAddr r s Bool.false → p ≠ redAddr r s Bool.true → c'.mem.cell p = c.mem.cell p) := by
  let l := noWaitLaunch w vals
  let s := segOf r ⟨k.val + 1, by omega⟩
  -- Step 1: idleSeg at `.ringWaitRed k`
  let c1 : Config NoWaitPC := { c with
    history := c.history ++ [.segment (ring r) ∅ ∅]
    pc := Function.update c.pc (ring r) (some (.waiting (waitRedEmit r s) [] (fun _ => .ringK21 k))) }
  have st1 : step l c (.agent (ring r)) c1 := by
    have hst : step l c (.agent (ring r)) _ :=
      step.segment (l := l) (seg := idleSeg (ring r)) hpc (by rw [noWaitLaunch_prog_ring]; rfl) rfl
        (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [c1, l, s, idleSeg, noWaitLaunch_prog_ring, noWaitRingProg, Next.cursor] using hst
  have hbal1 : TraceBalanced c1.trace := by
    have htr : c1.trace = c.trace := by simp [c1, Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr]; exact hbal
  -- Step 2: fire `waitRedEmit r s`
  let c2 : Config NoWaitPC := { c1 with
    history := c1.history ++ [.issued (ring r) (waitRedEmit r s)]
    pc := Function.update c1.pc (ring r) (some (.ready (.ringK21 k))) }
  have st2 : step l c1 (.agent (ring r)) c2 := by
    have hpc1 : c1.pc (ring r) = some (.waiting (waitRedEmit r s) [] (fun _ => .ringK21 k)) := by simp [c1]
    have hst : step l c1 (.agent (ring r)) _ :=
      step.fire (l := l) hpc1
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_nw _)
        (.cons (fun _ _ _ hm => by simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_nw _ _ rfl)
          (fun _ _ _ _ => not_inFlight_of_balanced hbal1 _)
          (by simp [PendingFence, waitRedEmit])
          (Fire.wait (ring r) (.word (redFlagAddr r s)) .eq 1 (.shmem .acquire) 1
            (by simp [c1, Machine.count?, s, hFlag]) (by simp [Cmp.holds])) (.nil _))
    simpa [c2] using hst
  have hbal2 : TraceBalanced c2.trace := by
    have htr : c2.trace = c1.trace ++ [(ring r, (waitRedEmit r s).event)] := by
      simp [c2, Machine.trace, List.filterMap_append, Occurrence.event?, waitRedEmit]
    rw [htr]
    exact traceBalanced_append_nonTransfer hbal1 _ (fun _ h => by simp [waitRedEmit] at h)
      (fun _ h => by simp [waitRedEmit] at h)
  -- Step 3: run `ringK21Seg r k`
  let outR := if k.val = 2 then outReg else redReg s
  have hOutAddr : ∀ i, ViewName.address (Agent.cta (ringCta r)) outR i =
      { space := .global (ringCta r).rank, region := outR, offset := i } := by
    dsimp only [outR]; split_ifs
    · exact viewAddr_outReg r
    · exact viewAddr_redReg r s
  obtain ⟨σ3, hrun, hreads, hwrites, hval0, hval1, hframe, hlocal⟩ :=
    K21.k21_run_two (ringCta r) (inReg s) (redReg s) outR
      (viewAddr_inReg r s) (viewAddr_redReg r s) hOutAddr c.mem
      in0 in1 red0 red1 (hEnv.pidZero r) (hEnv.numPidOne r) (hEnv.nTwo r)
      hIn0 hIn1 hRed0 hRed1
  let c3 : Config NoWaitPC := { c2 with
    mem := σ3
    history := c2.history ++ [.segment (ring r) ((ringK21Seg r k).reads c.mem) ((ringK21Seg r k).writes c.mem)]
    pc := Function.update c2.pc (ring r) (nextCurAfterK21 r k) }
  have hpc2 : c2.pc (ring r) = some (.ready (.ringK21 k)) := by simp [c2]
  have hnextEq : ((noWaitRingProg r).next (.ringK21 k) c.mem).cursor = nextCurAfterK21 r k := by
    match k with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl
    | ⟨2, _⟩ => rfl
  have st3 : step l c2 (.agent (ring r)) c3 := by
    have hst : step l c2 (.agent (ring r)) _ :=
      step.segment (l := l) (seg := ringK21Seg r k) hpc2 (by rw [noWaitLaunch_prog_ring]; rfl) rfl
        (fun p hp => by
          change p ∈ (K21.segment (ringCta r) (inReg s) (redReg s) outR 2).reads c.mem ∪
            (K21.segment (ringCta r) (inReg s) (redReg s) outR 2).writes c.mem at hp
          rw [hreads, hwrites] at hp
          simp only [Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
          refine ⟨?_, not_inFlight_of_balanced hbal2 p⟩
          rcases hp with (rfl | rfl | rfl | rfl) | (rfl | rfl) <;> exact accessibleAt_local_nw _ _ rfl)
        hrun
    simpa [c3, c2, c1, l, noWaitLaunch_prog_ring, hnextEq] using hst
  have hbal3 : TraceBalanced c3.trace := by
    have htr : c3.trace = c2.trace := by simp [c3, Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr]; exact hbal2
  have hpc3 : c3.pc = Function.update c.pc (ring r) (nextCurAfterK21 r k) := by
    funext a
    by_cases ha : a = ring r
    · subst ha; simp [c3, c2, c1]
    · simp [c3, c2, c1, Function.update_of_ne ha]
  have hEnv3 : RingK21Env σ3 := by
    refine ⟨fun r' => ?_, fun r' => ?_, fun r' => ?_⟩
    · by_cases hr' : r' = r
      · subst hr'; exact hlocal.1
      · have hsl := congrArg (fun v => v.pids 0) (hlocal.2.2.2 (ring r') (fun h => hr' (ring_inj h)))
        dsimp only at hsl; rw [← hsl]; exact hEnv.pidZero r'
    · by_cases hr' : r' = r
      · subst hr'; exact hlocal.2.1
      · have hsl := congrArg (fun v => v.numPids 0) (hlocal.2.2.2 (ring r') (fun h => hr' (ring_inj h)))
        dsimp only at hsl; rw [← hsl]; exact hEnv.numPidOne r'
    · by_cases hr' : r' = r
      · subst hr'; exact hlocal.2.2.1
      · have hsl := congrArg (fun v => v.regs .int [] "N") (hlocal.2.2.2 (ring r') (fun h => hr' (ring_inj h)))
        dsimp only at hsl; rw [← hsl]; exact hEnv.nTwo r'
  refine ⟨[.agent (ring r), .agent (ring r), .agent (ring r)], c3,
    .cons st1 (.cons st2 (.cons st3 (.nil _))), by simp [c3, c2, c1, hpend], hbal3, hEnv3, hpc3, ?_⟩
  by_cases hk2 : k.val = 2
  · rw [if_pos hk2]
    have hout : outR = outReg := by simp [outR, hk2]
    refine ⟨?_, ?_, fun p hp0 hp1 => ?_⟩
    · simpa [outAddr, hout] using hval0
    · simpa [outAddr, hout] using hval1
    · exact hframe p (by simpa [outAddr, hout] using hp0) (by simpa [outAddr, hout] using hp1)
  · rw [if_neg hk2]
    have hout : outR = redReg s := by simp [outR, hk2]
    refine ⟨?_, ?_, fun p hp0 hp1 => ?_⟩
    · simpa [redAddr, hout] using hval0
    · simpa [redAddr, hout] using hval1
    · exact hframe p (by simpa [redAddr, hout] using hp0) (by simpa [redAddr, hout] using hp1)

/-- Retire a single producer `prod r s q` from `.prodStore` to `none`, keeping
`pending = []`, `TraceBalanced`, and EVERY `outAddr r' q'` cell unchanged! -/
private theorem nw_retire_prod_one {w vals} {c : Config NoWaitPC}
    (r s : Fin 4) (q : Bool)
    (hpc : c.pc (prod r s q) = some (.ready .prodStore))
    (hpend : c.pending = [])
    (hbal : TraceBalanced c.trace) :
    ∃ sched c',
      Run (noWaitLaunch w vals) c sched c' ∧
      c'.pending = [] ∧
      TraceBalanced c'.trace ∧
      c'.pc = Function.update c.pc (prod r s q) none ∧
      (∀ r' q', c'.mem.cell (outAddr r' q') = c.mem.cell (outAddr r' q')) := by
  let l := noWaitLaunch w vals
  -- Step 1: prodStoreSeg
  obtain ⟨m1, hr1, hrd1, hwr1, _, hfr1, _⟩ := prodStoreSeg_run r s q (vals r s q) c.mem
  let c1 : Config NoWaitPC := { c with
    mem := m1
    history := c.history ++ [.segment (prod r s q) ∅ {inAddr r s q}]
    pc := Function.update c.pc (prod r s q) (some (.waiting (prodRmwEmit r s q) [] noWaitProdAfterRmw)) }
  have st1 : step l c (.agent (prod r s q)) c1 := by
    have hst : step l c (.agent (prod r s q)) _ :=
      step.segment (l := l) (seg := prodStoreSeg r s q (vals r s q)) hpc
        (by rw [noWaitLaunch_prog_prod]; rfl) rfl
        (fun p hp => by
          rw [hrd1, hwr1, Set.empty_union] at hp; cases hp
          exact ⟨accessibleAt_local_nw _ _ rfl, not_inFlight_of_balanced hbal _⟩)
        hr1
    simpa [c1, l, hrd1, hwr1, noWaitLaunch_prog_prod, noWaitProdProg, Next.cursor] using hst
  have hbal1 : TraceBalanced c1.trace := by
    have htr : c1.trace = c.trace := by simp [c1, Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr]; exact hbal
  -- Step 2: RMW `cntAddr r s`
  let vOld := m1.cell (cntAddr r s)
  let m2 := w.put m1 (cntAddr r s) (addOne vOld)
  let next2 := noWaitProdAfterRmw [some vOld]
  let c2 : Config NoWaitPC := { c1 with
    mem := m2
    history := c1.history ++ [.issued (prod r s q) (prodRmwEmit r s q)]
    pc := Function.update c1.pc (prod r s q) (some (.ready next2)) }
  have st2 : step l c1 (.agent (prod r s q)) c2 := by
    have hpc1 : c1.pc (prod r s q) = some (.waiting (prodRmwEmit r s q) [] noWaitProdAfterRmw) := by simp [c1]
    have hst : step l c1 (.agent (prod r s q)) _ :=
      step.fire (l := l) hpc1
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_nw _)
        (.cons (fun _ _ _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_nw _ _ rfl)
          (fun _ _ _ _ => not_inFlight_of_balanced hbal1 _)
          (by simp [PendingFence, prodRmwEmit])
          (Fire.update (prod r s q) (cntAddr r s) (.atomic .gpu .acqRel) addOne) (.nil _))
    simpa [c2, c1, m2, vOld, next2, l, noWaitLaunch] using hst
  have hbal2 : TraceBalanced c2.trace := by
    have htr : c2.trace = c1.trace ++ [(prod r s q, (prodRmwEmit r s q).event)] := by
      simp [c2, Machine.trace, List.filterMap_append, Occurrence.event?, prodRmwEmit]
    rw [htr]
    exact traceBalanced_append_nonTransfer hbal1 _ (fun _ h => by simp [prodRmwEmit] at h)
      (fun _ h => by simp [prodRmwEmit] at h)
  have hout2 : ∀ r' q', m2.cell (outAddr r' q') = c.mem.cell (outAddr r' q') := by
    intro r' q'
    dsimp only [m2]
    rw [w.read_other _ _ _ _ (outAddr_ne_cntAddr r' r s q'),
        hfr1 _ (fun h => inAddr_ne_outAddr r s r' q q' h.symm)]
  -- Helper: finish from `.prodStop`
  have finishStop : ∀ (cS : Config NoWaitPC),
      cS.pc = Function.update c.pc (prod r s q) (some (.ready .prodStop)) →
      cS.pending = [] → TraceBalanced cS.trace →
      (∀ r' q', cS.mem.cell (outAddr r' q') = c.mem.cell (outAddr r' q')) →
      ∃ sched c', Run l cS sched c' ∧ c'.pending = [] ∧ TraceBalanced c'.trace ∧
        c'.pc = Function.update c.pc (prod r s q) none ∧
        (∀ r' q', c'.mem.cell (outAddr r' q') = c.mem.cell (outAddr r' q')) := by
    intro cS hpcS hpendS hbalS houtS
    let cF : Config NoWaitPC := { cS with
      history := cS.history ++ [.segment (prod r s q) ∅ ∅]
      pc := Function.update cS.pc (prod r s q) none }
    have stF : step l cS (.agent (prod r s q)) cF := by
      have hpcS' : cS.pc (prod r s q) = some (.ready .prodStop) := by rw [hpcS]; simp
      have hst : step l cS (.agent (prod r s q)) _ :=
        step.segment (l := l) (seg := idleSeg (prod r s q)) hpcS'
          (by rw [noWaitLaunch_prog_prod]; rfl) rfl (fun _ hp => by simp [idleSeg] at hp) rfl
      simpa [cF, l, idleSeg, noWaitLaunch_prog_prod, noWaitProdProg, Next.cursor] using hst
    have hbalF : TraceBalanced cF.trace := by
      have htr : cF.trace = cS.trace := by simp [cF, Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr]; exact hbalS
    have hpcF : cF.pc = Function.update c.pc (prod r s q) none := by
      funext a; by_cases ha : a = prod r s q
      · subst ha; simp [cF]
      · simp [cF, hpcS, Function.update_of_ne ha]
    exact ⟨[.agent (prod r s q)], cF, .cons stF (.nil _), hpendS, hbalF, hpcF, houtS⟩
  have hpc2Eq : c2.pc = Function.update c.pc (prod r s q) (some (.ready next2)) := by
    funext a; by_cases ha : a = prod r s q
    · subst ha; simp [c2, c1]
    · simp [c2, c1, Function.update_of_ne ha]
  have hbr : next2 = .prodSet ∨ next2 = .prodStop := by
    dsimp only [next2]; unfold noWaitProdAfterRmw; split <;> simp
  rcases hbr with hSet | hStop
  · -- Winner branch: `.prodSet` -> `prodSetEmit` -> `.prodStop` -> `none`
    rw [hSet] at hpc2Eq
    let c3 : Config NoWaitPC := { c2 with
      history := c2.history ++ [.segment (prod r s q) ∅ ∅]
      pc := Function.update c2.pc (prod r s q) (some (.waiting (prodSetEmit r s q) [] (fun _ => .prodStop))) }
    have st3 : step l c2 (.agent (prod r s q)) c3 := by
      have hpc2' : c2.pc (prod r s q) = some (.ready .prodSet) := by rw [hpc2Eq]; simp
      have hst : step l c2 (.agent (prod r s q)) _ :=
        step.segment (l := l) (seg := idleSeg (prod r s q)) hpc2'
          (by rw [noWaitLaunch_prog_prod]; rfl) rfl (fun _ hp => by simp [idleSeg] at hp) rfl
      simpa [c3, l, idleSeg, noWaitLaunch_prog_prod, noWaitProdProg, Next.cursor] using hst
    have hbal3 : TraceBalanced c3.trace := by
      have htr : c3.trace = c2.trace := by simp [c3, Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr]; exact hbal2
    let m4 := w.put m2 (inFlagAddr r s) (.of .nat 1)
    let c4 : Config NoWaitPC := { c3 with
      mem := m4
      history := c3.history ++ [.issued (prod r s q) (prodSetEmit r s q)]
      pc := Function.update c3.pc (prod r s q) (some (.ready .prodStop)) }
    have st4 : step l c3 (.agent (prod r s q)) c4 := by
      have hpc3 : c3.pc (prod r s q) = some (.waiting (prodSetEmit r s q) [] (fun _ => .prodStop)) := by simp [c3]
      have hst : step l c3 (.agent (prod r s q)) _ :=
        step.fire (l := l) hpc3
          (fun x hx => by simp at hx; subst hx; exact actor_within_self_nw _)
          (.cons (fun _ _ _ hm => by simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_nw _ _ rfl)
            (fun _ _ _ _ => not_inFlight_of_balanced hbal3 _)
            (by simp [PendingFence, prodSetEmit])
            (Fire.bump (prod r s q) ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩ 0 (fun h => by cases h)) (.nil _))
      simpa [c4, c3, c2, m4, l, noWaitLaunch] using hst
    have hbal4 : TraceBalanced c4.trace := by
      have htr : c4.trace = c3.trace ++ [(prod r s q, (prodSetEmit r s q).event)] := by
        simp [c4, Machine.trace, List.filterMap_append, Occurrence.event?, prodSetEmit]
      rw [htr]
      exact traceBalanced_append_nonTransfer hbal3 _ (fun _ h => by simp [prodSetEmit] at h)
        (fun _ h => by simp [prodSetEmit] at h)
    have hpc4 : c4.pc = Function.update c.pc (prod r s q) (some (.ready .prodStop)) := by
      funext a; by_cases ha : a = prod r s q
      · subst ha; simp [c4, c3, c2, c1]
      · simp [c4, c3, c2, c1, Function.update_of_ne ha]
    have hout4 : ∀ r' q', c4.mem.cell (outAddr r' q') = c.mem.cell (outAddr r' q') := by
      intro r' q'
      change m4.cell (outAddr r' q') = _
      dsimp only [m4]
      rw [w.read_other _ _ _ _ (outAddr_ne_inFlagAddr r' r s q'), hout2]
    obtain ⟨sF, cF, rF, hpendF, hbalF, hpcF, houtF⟩ := finishStop c4 hpc4 (by simp [c4, c3, c2, c1, hpend]) hbal4 hout4
    exact ⟨[.agent (prod r s q), .agent (prod r s q), .agent (prod r s q), .agent (prod r s q)] ++ sF, cF,
      .cons st1 (.cons st2 (.cons st3 (.cons st4 rF))), hpendF, hbalF, hpcF, houtF⟩
  · -- Non-winner branch: `.prodStop` -> `none`
    rw [hStop] at hpc2Eq
    obtain ⟨sF, cF, rF, hpendF, hbalF, hpcF, houtF⟩ := finishStop c2 hpc2Eq (by simp [c2, c1, hpend]) hbal2 hout2
    exact ⟨[.agent (prod r s q), .agent (prod r s q)] ++ sF, cF,
      .cons st1 (.cons st2 rF), hpendF, hbalF, hpcF, houtF⟩

/-- Helper: execute `nw_fire_put_and_deliver_one` across all 4 ranks for stage `h`. -/
private theorem nw_put_and_deliver_all {w vals} {c : Config NoWaitPC}
    (stale : Fin 4 → Fin 4 → Bool → ℝ) (h : Fin 3)
    (hpcR : ∀ r, c.pc (ring r) = some (.waiting (putEmit r h) [] (fun _ => .ringWaitRed ⟨h.val, h.isLt⟩)))
    (hpend : c.pending = [])
    (hbal : TraceBalanced c.trace)
    (hEnv : RingK21Env c.mem)
    (hIn : ∀ r s q, c.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q)))
    (hRed : h.val ≠ 0 → ∀ r q,
      c.mem.cell (redAddr r (segOf r ⟨h.val, by omega⟩) q) =
        .of .bf16 (some (partialSum stale (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ q))) :
    ∃ sched c',
      Run (noWaitLaunch w vals) c sched c' ∧
      c'.pending = [] ∧
      TraceBalanced c'.trace ∧
      RingK21Env c'.mem ∧
      (∀ r, c'.pc (ring r) = some (.ready (.ringWaitRed ⟨h.val, h.isLt⟩))) ∧
      (∀ a, (∀ r, a ≠ ring r) → c'.pc a = c.pc a) ∧
      (∀ r s q, c'.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q))) ∧
      (∀ r, c'.mem.cell (redFlagAddr r (segOf r ⟨h.val + 1, by omega⟩)) = .of .nat 1) ∧
      (∀ r q, c'.mem.cell (redAddr r (segOf r ⟨h.val + 1, by omega⟩) q) =
        .of .bf16 (some (partialSum stale (segOf r ⟨h.val + 1, by omega⟩) ⟨h.val, by omega⟩ q))) := by
  have hEnvPut : ∀ (m : DistState) (p : Addr) (v : MemCell),
      RingK21Env m → RingK21Env (w.put m p v) := by
    intro m p v he
    refine ⟨fun r => ?_, fun r => ?_, fun r => ?_⟩
    · rw [← congrArg (fun x => x.pids 0) (w.local_frame m p v (ring r))]; exact he.pidZero r
    · rw [← congrArg (fun x => x.numPids 0) (w.local_frame m p v (ring r))]; exact he.numPidOne r
    · rw [← congrArg (fun x => x.regs .int [] "N") (w.local_frame m p v (ring r))]; exact he.nTwo r
  have hrank0 : ∀ r0 : Fin 4, rankOf (segOf r0 ⟨0, by decide⟩) ⟨0, by decide⟩ = r0 := fun r0 => by
    fin_cases r0 <;> decide
  have hsegNeAll : ∀ (r0 r' : Fin 4), r' = toRank r0 → segOf r' ⟨h.val, by omega⟩ ≠ segOf r0 ⟨h.val, by omega⟩ := by
    intro r0 r' hr' hEq; subst hr'
    fin_cases r0 <;> fin_cases h <;> simp [toRank, segOf] at hEq
  have hdisjTo : ∀ r1 r2 : Fin 4, toRank r1 = toRank r2 → r1 = r2 := fun r1 r2 heq => by
    rw [← fromRank_toRank r1, ← fromRank_toRank r2, heq]
  have hgo : ∀ (rem : Nat) (k : Nat), k + rem = 4 → ∀ (c0 : Config NoWaitPC),
      (∀ r : Fin 4, r.val < k → c0.pc (ring r) = some (.ready (.ringWaitRed ⟨h.val, h.isLt⟩))) →
      (∀ r : Fin 4, k ≤ r.val → c0.pc (ring r) = some (.waiting (putEmit r h) [] (fun _ => .ringWaitRed ⟨h.val, h.isLt⟩))) →
      (∀ a, (∀ r, a ≠ ring r) → c0.pc a = c.pc a) →
      c0.pending = [] → TraceBalanced c0.trace → RingK21Env c0.mem →
      (∀ r s q, c0.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q))) →
      (h.val ≠ 0 → ∀ r : Fin 4, k ≤ r.val → ∀ q,
        c0.mem.cell (redAddr r (segOf r ⟨h.val, by omega⟩) q) =
          .of .bf16 (some (partialSum stale (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ q))) →
      (∀ r : Fin 4, r.val < k →
        c0.mem.cell (redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩)) = .of .nat 1 ∧
        ∀ q, c0.mem.cell (redAddr (toRank r) (segOf r ⟨h.val, by omega⟩) q) =
          .of .bf16 (some (partialSum stale (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ q))) →
      ∃ sched c',
        Run (noWaitLaunch w vals) c0 sched c' ∧ c'.pending = [] ∧ TraceBalanced c'.trace ∧ RingK21Env c'.mem ∧
        (∀ r, c'.pc (ring r) = some (.ready (.ringWaitRed ⟨h.val, h.isLt⟩))) ∧
        (∀ a, (∀ r, a ≠ ring r) → c'.pc a = c.pc a) ∧
        (∀ r s q, c'.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q))) ∧
        (∀ r, c'.mem.cell (redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩)) = .of .nat 1 ∧
          ∀ q, c'.mem.cell (redAddr (toRank r) (segOf r ⟨h.val, by omega⟩) q) =
            .of .bf16 (some (partialSum stale (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ q))) := by
    intro rem
    induction rem with
    | zero =>
      intro k hsum c0 hlt _ hoth hpend0 hbal0 hEnv0 hIn0 _ hdone
      exact ⟨[], c0, .nil _, hpend0, hbal0, hEnv0, fun r => hlt r (by omega), hoth, hIn0, fun r => hdone r (by omega)⟩
    | succ rem ih =>
      intro k hsum c0 hlt hge hoth hpend0 hbal0 hEnv0 hIn0 hRed0 hdone
      let rk : Fin 4 := ⟨k, by omega⟩
      obtain ⟨s1, c1, r1, hmem1, hpend1, hbal1, hpc1⟩ :=
        nw_fire_put_and_deliver_one rk h (hge rk (le_refl _)) hpend0 hbal0
      have hEnv1 : RingK21Env c1.mem := by
        rw [hmem1]; exact hEnvPut _ _ _ (hEnvPut _ _ _ (hEnvPut _ _ _ hEnv0))
      have hsrcVal : ∀ q : Bool,
          c0.mem.cell (if h.val = 0 then inAddr rk (segOf rk ⟨h.val, by omega⟩) q
                       else redAddr rk (segOf rk ⟨h.val, by omega⟩) q) =
            .of .bf16 (some (partialSum stale (segOf rk ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ q)) := by
        intro q
        by_cases hz : h.val = 0
        · rw [if_pos hz, hIn0]
          have hp0 : partialSum stale (segOf rk ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ q =
              stale rk (segOf rk ⟨h.val, by omega⟩) q := by
            have hfin : (⟨h.val, by omega⟩ : Fin 4) = ⟨0, by decide⟩ := Fin.ext hz
            simp only [hfin, hz, partialSum, hrank0]
          rw [hp0]
        · rw [if_neg hz]; exact hRed0 hz rk (le_refl _) q
      obtain ⟨s2, c2, r2, hpend2, hbal2, hEnv2, hpcR2, hoth2, hIn2, hdone2⟩ :=
        ih (k + 1) (by omega) c1
          (fun r hr => by
            by_cases heq : r = rk
            · subst heq; rw [hpc1]; simp
            · have hneV : r.val ≠ k := fun h1 => heq (Fin.ext h1)
              rw [hpc1, Function.update_of_ne (fun h1 => heq (ring_inj h1))]; exact hlt r (by omega))
          (fun r hr => by
            have hne : r ≠ rk := fun h1 => by have := congrArg Fin.val h1; dsimp [rk] at this; omega
            rw [hpc1, Function.update_of_ne (fun h1 => hne (ring_inj h1))]; exact hge r (by omega))
          (fun a ha => by rw [hpc1, Function.update_of_ne (ha rk)]; exact hoth a ha)
          hpend1 hbal1 hEnv1
          (fun r' s' q' => by
            rw [hmem1, w.read_other _ _ _ _ (inAddr_ne_redFlagAddr _ _ _ _ _),
                w.read_other _ _ _ _ (inAddr_ne_redAddr _ _ _ _ _ _),
                w.read_other _ _ _ _ (inAddr_ne_redAddr _ _ _ _ _ _)]; exact hIn0 r' s' q')
          (fun hz r' hr' q' => by
            have hne : r' ≠ toRank rk ∨ segOf r' ⟨h.val, by omega⟩ ≠ segOf rk ⟨h.val, by omega⟩ := by
              by_cases htr : r' = toRank rk
              · exact Or.inr (hsegNeAll rk r' htr)
              · exact Or.inl htr
            have hneAddr : ∀ q0, redAddr r' (segOf r' ⟨h.val, by omega⟩) q' ≠
                redAddr (toRank rk) (segOf rk ⟨h.val, by omega⟩) q0 := fun q0 heq => by
              obtain ⟨h1, h2, _⟩ := redAddr_inj heq
              rcases hne with hne | hne
              · exact hne h1
              · exact hne h2
            rw [hmem1, w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
                w.read_other _ _ _ _ (hneAddr Bool.true),
                w.read_other _ _ _ _ (hneAddr Bool.false)]
            exact hRed0 hz r' (by omega) q')
          (fun r' hr' => by
            by_cases heq : r' = rk
            · subst heq
              refine ⟨by rw [hmem1, w.read_same], fun q => ?_⟩
              rw [hmem1, w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _)]
              cases q
              · rw [w.read_other _ _ _ _ (fun h1 => by cases (redAddr_inj h1).2.2), w.read_same]
                exact hsrcVal Bool.false
              · rw [w.read_same]; exact hsrcVal Bool.true
            · have hneV : r'.val ≠ k := fun h1 => heq (Fin.ext h1)
              have hneTo : toRank r' ≠ toRank rk := fun h1 => heq (hdisjTo r' rk h1)
              refine ⟨?_, fun q => ?_⟩
              · rw [hmem1, w.read_other _ _ _ _ (fun h1 => hneTo (redFlagAddr_inj h1).1),
                    w.read_other _ _ _ _ (fun h1 => redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm),
                    w.read_other _ _ _ _ (fun h1 => redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)]
                exact (hdone r' (by omega)).1
              · rw [hmem1, w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
                    w.read_other _ _ _ _ (fun h1 => hneTo (redAddr_inj h1).1),
                    w.read_other _ _ _ _ (fun h1 => hneTo (redAddr_inj h1).1)]
                exact (hdone r' (by omega)).2 q)
      exact ⟨s1 ++ s2, c2, run_append_nw r1 r2, hpend2, hbal2, hEnv2, hpcR2, hoth2, hIn2, hdone2⟩
  obtain ⟨sched, c', hrun, hpend', hbal', hEnv', hpcR', hoth', hIn', hdone'⟩ :=
    hgo 4 0 rfl c (fun _ hr => by omega) (fun r _ => hpcR r) (fun _ _ => rfl)
      hpend hbal hEnv hIn (fun hz r _ q => hRed hz r q) (fun _ hr => by omega)
  refine ⟨sched, c', hrun, hpend', hbal', hEnv', hpcR', hoth', hIn', fun r => ?_, fun r q => ?_⟩
  · have hd := (hdone' (fromRank r)).1
    rw [toRank_fromRank, segOf_fromRank] at hd; exact hd
  · have hd := (hdone' (fromRank r)).2 q
    rw [toRank_fromRank, segOf_fromRank] at hd; exact hd

/-- Helper: execute `nw_wait_and_k21_one` across all 4 ranks for stage `k`. -/
private theorem nw_wait_and_k21_all {w vals} {c : Config NoWaitPC}
    (stale : Fin 4 → Fin 4 → Bool → ℝ) (k : Fin 3)
    (hpcR : ∀ r, c.pc (ring r) = some (.ready (.ringWaitRed k)))
    (hpend : c.pending = [])
    (hbal : TraceBalanced c.trace)
    (hEnv : RingK21Env c.mem)
    (hIn : ∀ r s q, c.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q)))
    (hFlag : ∀ r, c.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 1)
    (hRed : ∀ r q, c.mem.cell (redAddr r (segOf r ⟨k.val + 1, by omega⟩) q) =
      .of .bf16 (some (partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val, by omega⟩ q))) :
    ∃ sched c',
      Run (noWaitLaunch w vals) c sched c' ∧
      c'.pending = [] ∧
      TraceBalanced c'.trace ∧
      RingK21Env c'.mem ∧
      (∀ r, c'.pc (ring r) = nextCurAfterK21 r k) ∧
      (∀ a, (∀ r, a ≠ ring r) → c'.pc a = c.pc a) ∧
      (∀ r s q, c'.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q))) ∧
      (if k.val = 2 then
        ∀ r q, c'.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => stale p r q)))
      else
        ∀ r q, c'.mem.cell (redAddr r (segOf r ⟨k.val + 1, by omega⟩) q) =
          .of .bf16 (some (partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ q))) := by
  have hsumStep : ∀ (r : Fin 4) (q : Bool),
      stale r (segOf r ⟨k.val + 1, by omega⟩) q +
        partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val, by omega⟩ q =
      partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ q := by
    intro r q
    have hrank : rankOf (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ = r := by
      fin_cases r <;> fin_cases k <;> decide
    have hst := partialSum_step stale (segOf r ⟨k.val + 1, by omega⟩) k q
    rw [hrank] at hst; exact hst
  have hsumFinal : k.val = 2 → ∀ (r : Fin 4) (q : Bool),
      partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ q =
      (ringOrder r).eval (fun p => stale p r q) := by
    intro hk2 r q
    have hkEq : k = ⟨2, by decide⟩ := Fin.ext hk2
    subst hkEq
    rw [segOf_three]
    exact partialSum_three_eq_ringOrder stale r q
  have hgo : ∀ (rem : Nat) (m : Nat), m + rem = 4 → ∀ (c0 : Config NoWaitPC),
      (∀ r : Fin 4, r.val < m → c0.pc (ring r) = nextCurAfterK21 r k) →
      (∀ r : Fin 4, m ≤ r.val → c0.pc (ring r) = some (.ready (.ringWaitRed k))) →
      (∀ a, (∀ r, a ≠ ring r) → c0.pc a = c.pc a) →
      c0.pending = [] → TraceBalanced c0.trace → RingK21Env c0.mem →
      (∀ r s q, c0.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q))) →
      (∀ r : Fin 4, m ≤ r.val → c0.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 1) →
      (∀ r : Fin 4, m ≤ r.val → ∀ q, c0.mem.cell (redAddr r (segOf r ⟨k.val + 1, by omega⟩) q) =
        .of .bf16 (some (partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val, by omega⟩ q))) →
      (∀ r : Fin 4, r.val < m → ∀ q,
        if k.val = 2 then
          c0.mem.cell (outAddr r q) = .of .bf16 (some (partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ q))
        else
          c0.mem.cell (redAddr r (segOf r ⟨k.val + 1, by omega⟩) q) =
            .of .bf16 (some (partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ q))) →
      ∃ sched c',
        Run (noWaitLaunch w vals) c0 sched c' ∧ c'.pending = [] ∧ TraceBalanced c'.trace ∧ RingK21Env c'.mem ∧
        (∀ r, c'.pc (ring r) = nextCurAfterK21 r k) ∧
        (∀ a, (∀ r, a ≠ ring r) → c'.pc a = c.pc a) ∧
        (∀ r s q, c'.mem.cell (inAddr r s q) = .of .bf16 (some (stale r s q))) ∧
        (∀ r q,
          if k.val = 2 then
            c'.mem.cell (outAddr r q) = .of .bf16 (some (partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ q))
          else
            c'.mem.cell (redAddr r (segOf r ⟨k.val + 1, by omega⟩) q) =
              .of .bf16 (some (partialSum stale (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val + 1, by omega⟩ q))) := by
    intro rem
    induction rem with
    | zero =>
      intro m hsum c0 hlt _ hoth hpend0 hbal0 hEnv0 hIn0 _ _ hdone
      exact ⟨[], c0, .nil _, hpend0, hbal0, hEnv0, fun r => hlt r (by omega), hoth, hIn0, fun r => hdone r (by omega)⟩
    | succ rem ih =>
      intro m hsum c0 hlt hge hoth hpend0 hbal0 hEnv0 hIn0 hFl0 hRd0 hdone
      let rm : Fin 4 := ⟨m, by omega⟩
      obtain ⟨s1, c1, r1, hpend1, hbal1, hEnv1, hpc1, hout1⟩ :=
        nw_wait_and_k21_one rm k
          (stale rm (segOf rm ⟨k.val + 1, by omega⟩) Bool.false)
          (stale rm (segOf rm ⟨k.val + 1, by omega⟩) Bool.true)
          (partialSum stale (segOf rm ⟨k.val + 1, by omega⟩) ⟨k.val, by omega⟩ Bool.false)
          (partialSum stale (segOf rm ⟨k.val + 1, by omega⟩) ⟨k.val, by omega⟩ Bool.true)
          (hge rm (le_refl _)) hpend0 hbal0 hEnv0
          (hFl0 rm (le_refl _)) (hIn0 rm _ Bool.false) (hIn0 rm _ Bool.true)
          (hRd0 rm (le_refl _) Bool.false) (hRd0 rm (le_refl _) Bool.true)
      have hcellEq : ∀ p, (if k.val = 2 then p ≠ outAddr rm Bool.false ∧ p ≠ outAddr rm Bool.true
                           else p ≠ redAddr rm (segOf rm ⟨k.val + 1, by omega⟩) Bool.false ∧
                                p ≠ redAddr rm (segOf rm ⟨k.val + 1, by omega⟩) Bool.true) →
          c1.mem.cell p = c0.mem.cell p := by
        intro p hp
        by_cases hk2 : k.val = 2
        · rw [if_pos hk2] at hout1 hp; exact hout1.2.2 p hp.1 hp.2
        · rw [if_neg hk2] at hout1 hp; exact hout1.2.2 p hp.1 hp.2
      obtain ⟨s2, c2, r2, hpend2, hbal2, hEnv2, hpcR2, hoth2, hIn2, hdone2⟩ :=
        ih (m + 1) (by omega) c1
          (fun r hr => by
            by_cases heq : r = rm
            · subst heq; rw [hpc1]; simp only [Function.update_self]
            · have hneV : r.val ≠ m := fun h1 => heq (Fin.ext h1)
              rw [hpc1, Function.update_of_ne (fun h1 => heq (ring_inj h1))]; exact hlt r (by omega))
          (fun r hr => by
            have hne : r ≠ rm := fun h1 => by have := congrArg Fin.val h1; dsimp [rm] at this; omega
            rw [hpc1, Function.update_of_ne (fun h1 => hne (ring_inj h1))]; exact hge r (by omega))
          (fun a ha => by rw [hpc1, Function.update_of_ne (ha rm)]; exact hoth a ha)
          hpend1 hbal1 hEnv1
          (fun r' s' q' => by
            rw [hcellEq _ (by split_ifs
                              · exact ⟨inAddr_ne_outAddr _ _ _ _ _, inAddr_ne_outAddr _ _ _ _ _⟩
                              · exact ⟨inAddr_ne_redAddr _ _ _ _ _ _, inAddr_ne_redAddr _ _ _ _ _ _⟩)]
            exact hIn0 r' s' q')
          (fun r' hr' => by
            rw [hcellEq _ (by split_ifs
                              · exact ⟨fun h => outAddr_ne_redFlagAddr _ _ _ _ h.symm, fun h => outAddr_ne_redFlagAddr _ _ _ _ h.symm⟩
                              · exact ⟨fun h => redAddr_ne_redFlagAddr _ _ _ _ _ h.symm, fun h => redAddr_ne_redFlagAddr _ _ _ _ _ h.symm⟩)]
            exact hFl0 r' (by omega))
          (fun r' hr' q' => by
            have hne : r' ≠ rm := fun h1 => by have := congrArg Fin.val h1; dsimp [rm] at this; omega
            rw [hcellEq _ (by split_ifs
                              · exact ⟨redAddr_ne_outAddr _ _ _ _ _, redAddr_ne_outAddr _ _ _ _ _⟩
                              · exact ⟨fun h => hne (redAddr_inj h).1, fun h => hne (redAddr_inj h).1⟩)]
            exact hRd0 r' (by omega) q')
          (fun r' hr' q' => by
            by_cases heq : r' = rm
            · subst heq
              by_cases hk2 : k.val = 2
              · rw [if_pos hk2] at hout1 ⊢
                cases q'
                · rw [hout1.1, hsumStep]
                · rw [hout1.2.1, hsumStep]
              · rw [if_neg hk2] at hout1 ⊢
                cases q'
                · rw [hout1.1, hsumStep]
                · rw [hout1.2.1, hsumStep]
            · have hneV : r'.val ≠ m := fun h1 => heq (Fin.ext h1)
              by_cases hk2 : k.val = 2
              · rw [if_pos hk2]
                rw [hcellEq _ (by rw [if_pos hk2]; exact ⟨fun h => heq (outAddr_inj h).1, fun h => heq (outAddr_inj h).1⟩)]
                simpa [hk2] using hdone r' (by omega) q'
              · rw [if_neg hk2]
                rw [hcellEq _ (by rw [if_neg hk2]; exact ⟨fun h => heq (redAddr_inj h).1, fun h => heq (redAddr_inj h).1⟩)]
                simpa [hk2] using hdone r' (by omega) q')
      exact ⟨s1 ++ s2, c2, run_append_nw r1 r2, hpend2, hbal2, hEnv2, hpcR2, hoth2, hIn2, hdone2⟩
  obtain ⟨sched, c', hrun, hpend', hbal', hEnv', hpcR', hoth', hIn', hdone'⟩ :=
    hgo 4 0 rfl c (fun _ hr => by omega) (fun r _ => hpcR r) (fun _ _ => rfl)
      hpend hbal hEnv hIn (fun r _ => hFlag r) (fun r _ q => hRed r q) (fun _ hr => by omega)
  refine ⟨sched, c', hrun, hpend', hbal', hEnv', fun r => hpcR' r, hoth', hIn', ?_⟩
  by_cases hk2 : k.val = 2
  · rw [if_pos hk2]; intro r q; rw [← hsumFinal hk2 r q]; simpa [hk2] using hdone' r q
  · rw [if_neg hk2]; intro r q; simpa [hk2] using hdone' r q

/-- Retire all 32 producers from `.prodStore` to `none` while preserving all `outAddr` cells. -/
private theorem nw_retire_all_prods {w vals} {c : Config NoWaitPC}
    (hpcP : ∀ r s q, c.pc (prod r s q) = some (.ready .prodStore))
    (hpcR : ∀ r, c.pc (ring r) = none)
    (hpcO : ∀ a, (∀ r s q, a ≠ prod r s q) → (∀ r, a ≠ ring r) → c.pc a = none)
    (hpend : c.pending = [])
    (hbal : TraceBalanced c.trace) :
    ∃ sched c',
      Run (noWaitLaunch w vals) c sched c' ∧
      Complete c' ∧
      (∀ r q, c'.mem.cell (outAddr r q) = c.mem.cell (outAddr r q)) := by
  let allProds : List (Fin 4 × Fin 4 × Bool) :=
    (List.finRange 4).flatMap fun r => (List.finRange 4).flatMap fun s => [(r, s, Bool.false), (r, s, Bool.true)]
  have hgo : ∀ (ps : List (Fin 4 × Fin 4 × Bool)) (c0 : Config NoWaitPC),
      (∀ u, u ∈ ps → c0.pc (prod u.1 u.2.1 u.2.2) = some (.ready .prodStore)) →
      (∀ u, u ∉ ps → c0.pc (prod u.1 u.2.1 u.2.2) = none) →
      (∀ r, c0.pc (ring r) = none) →
      (∀ a, (∀ r s q, a ≠ prod r s q) → (∀ r, a ≠ ring r) → c0.pc a = none) →
      c0.pending = [] → TraceBalanced c0.trace →
      (∀ r q, c0.mem.cell (outAddr r q) = c.mem.cell (outAddr r q)) →
      ∃ sched c', Run (noWaitLaunch w vals) c0 sched c' ∧ Complete c' ∧
        (∀ r q, c'.mem.cell (outAddr r q) = c.mem.cell (outAddr r q)) := by
    intro ps
    induction ps with
    | nil =>
      intro c0 _ hdoneP hR hO hpend0 _ hout0
      refine ⟨[], c0, .nil _, ⟨fun a => ?_, fun _ ho => by rw [hpend0] at ho; cases ho⟩, hout0⟩
      cases hp : prodLookup a with
      | some u => rw [prodLookup_eq_some hp]; exact hdoneP u (by simp)
      | none =>
        cases hr : ringLookup a with
        | some r => rw [ringLookup_eq_some hr]; exact hR r
        | none =>
          exact hO a (fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp)
            (fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr)
    | cons u rest ih =>
      intro c0 hrem hdoneP hR hO hpend0 hbal0 hout0
      by_cases hmem : u ∈ rest
      · exact ih c0 (fun v hv => hrem v (List.mem_cons_of_mem u hv))
          (fun v hv => hdoneP v (fun h => by
            rcases List.mem_cons.mp h with heq | h1
            · subst heq; exact hv hmem
            · exact hv h1))
          hR hO hpend0 hbal0 hout0
      · obtain ⟨s1, c1, r1, hpend1, hbal1, hpc1, hout1⟩ :=
          nw_retire_prod_one (w := w) (vals := vals) u.1 u.2.1 u.2.2 (hrem u List.mem_cons_self) hpend0 hbal0
        obtain ⟨s2, c2, r2, hcomp2, hout2⟩ := ih c1
          (fun v hv => by
            have hne : prod v.1 v.2.1 v.2.2 ≠ prod u.1 u.2.1 u.2.2 := fun h => by
              obtain ⟨h1, h2, h3⟩ := prod_inj h
              have : v = u := Prod.ext h1 (Prod.ext h2 h3)
              subst this; exact hmem hv
            rw [hpc1, Function.update_of_ne hne]; exact hrem v (List.mem_cons_of_mem u hv))
          (fun v hv => by
            by_cases heq : v = u
            · subst heq; rw [hpc1]; simp
            · have hne : prod v.1 v.2.1 v.2.2 ≠ prod u.1 u.2.1 u.2.2 := fun h => by
                obtain ⟨h1, h2, h3⟩ := prod_inj h; exact heq (Prod.ext h1 (Prod.ext h2 h3))
              rw [hpc1, Function.update_of_ne hne]; exact hdoneP v (by simp [heq, hv]))
          (fun r => by rw [hpc1, Function.update_of_ne (prod_ne_ring _ _ _ _).symm]; exact hR r)
          (fun a hP hR' => by rw [hpc1, Function.update_of_ne (hP _ _ _)]; exact hO a hP hR')
          hpend1 hbal1 (fun r q => (hout1 r q).trans (hout0 r q))
        exact ⟨s1 ++ s2, c2, run_append_nw r1 r2, hcomp2, hout2⟩
  exact hgo allProds c (fun u _ => hpcP u.1 u.2.1 u.2.2)
    (fun ⟨r, s, q⟩ hnot => by
      exfalso; apply hnot
      simp only [allProds, List.mem_flatMap, List.mem_finRange, List.mem_cons, List.not_mem_nil, or_false]
      exact ⟨r, trivial, s, trivial, by cases q <;> simp⟩)
    hpcR hpcO hpend hbal (fun _ _ => rfl)

/-- Complete stale-read execution of `noWaitLaunch`: when the initial `inAddr`
buffer holds pre-GEMM stale values `stale`, there is a complete schedule of
`noWaitLaunch` where all 4 ring consumers complete the entire reduce-scatter
BEFORE any producer writes `inAddr`, producing `(ringOrder r).eval (fun p => stale p r q)`
in every `outAddr r q`. -/
theorem noWait_stale_complete (w : CellWrites) (vals stale : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (hEnv : RingK21Env init)
    (hStale : ∀ r s q, init.cell (inAddr r s q) = .of .bf16 (some (stale r s q))) :
    ∃ sched final,
      Run (noWaitLaunch w vals) ((noWaitLaunch w vals).initial init) sched final ∧
      Complete final ∧
      ∀ (r : Fin 4) (q : Bool),
        final.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => stale p r q))) := by
  let c0 := (noWaitLaunch w vals).initial init
  -- Stage 0: idlePut0, then put & deliver 0, then waitRed 0 & k21 0
  obtain ⟨si0, ci0, ri0, hmi0, hpi0, hbi0, hpci0, hoi0⟩ :=
    nw_idle_put0_all (w := w) (vals := vals) (c := c0) (fun r => noWaitLaunch_start_ring w vals init r) rfl (traceBalanced_initial _ _)
  obtain ⟨sp0, cp0, rp0, hpp0, hbp0, hep0, hpcp0, hop0, hinp0, hfl0, hrd0⟩ :=
    nw_put_and_deliver_all stale ⟨0, by decide⟩ hpci0 hpi0 hbi0 (by rw [hmi0]; exact hEnv)
      (by rw [hmi0]; exact hStale) (fun hz => (hz rfl).elim)
  obtain ⟨sk0, ck0, rk0, hpk0, hbk0, hek0, hpck0, hok0, hink0, hrd1⟩ :=
    nw_wait_and_k21_all stale ⟨0, by decide⟩ hpcp0 hpp0 hbp0 hep0 hinp0 hfl0 hrd0
  -- Stage 1: put & deliver 1, then waitRed 1 & k21 1
  obtain ⟨sp1, cp1, rp1, hpp1, hbp1, hep1, hpcp1, hop1, hinp1, hfl1, hrd1'⟩ :=
    nw_put_and_deliver_all stale ⟨1, by decide⟩ hpck0 hpk0 hbk0 hek0 hink0
      (fun _ r q => by simpa using hrd1 r q)
  obtain ⟨sk1, ck1, rk1, hpk1, hbk1, hek1, hpck1, hok1, hink1, hrd2⟩ :=
    nw_wait_and_k21_all stale ⟨1, by decide⟩ hpcp1 hpp1 hbp1 hep1 hinp1 hfl1 hrd1'
  -- Stage 2: put & deliver 2, then waitRed 2 & k21 2 (writes stale outputs to `outAddr`!)
  obtain ⟨sp2, cp2, rp2, hpp2, hbp2, hep2, hpcp2, hop2, hinp2, hfl2, hrd2'⟩ :=
    nw_put_and_deliver_all stale ⟨2, by decide⟩ hpck1 hpk1 hbk1 hek1 hink1
      (fun _ r q => by simpa using hrd2 r q)
  obtain ⟨sk2, ck2, rk2, hpk2, hbk2, _, hpck2, hok2, _, hout2⟩ :=
    nw_wait_and_k21_all stale ⟨2, by decide⟩ hpcp2 hpp2 hbp2 hep2 hinp2 hfl2 hrd2'
  -- Stage 3: retire all 32 producers (preserving `outAddr`!)
  have hpcNonRing : ∀ a, (∀ r, a ≠ ring r) → ck2.pc a = c0.pc a := fun a ha =>
    (hok2 a ha).trans ((hop2 a ha).trans ((hok1 a ha).trans ((hop1 a ha).trans
      ((hok0 a ha).trans ((hop0 a ha).trans (hoi0 a ha))))))
  obtain ⟨sP, cF, rP, hcomp, houtF⟩ :=
    nw_retire_all_prods
      (fun r s q => by rw [hpcNonRing _ (fun r' => prod_ne_ring r s r' q)]; exact noWaitLaunch_start_prod w vals init r s q)
      hpck2
      (fun a hP hR => by rw [hpcNonRing a hR]; exact noWaitLaunch_start_other w vals init a hP hR)
      hpk2 hbk2
  refine ⟨si0 ++ sp0 ++ sk0 ++ sp1 ++ sk1 ++ sp2 ++ sk2 ++ sP, cF,
    run_append_nw (run_append_nw (run_append_nw (run_append_nw (run_append_nw
      (run_append_nw (run_append_nw ri0 rp0) rk0) rp1) rk1) rp2) rk2) rP,
    hcomp, fun r q => (houtF r q).trans (by simpa using hout2 r q)⟩

/-! ## Headline negative equivalence theorem (`noWait_not_equiv`) -/

/-- Headline negative control for `#256`: removing the ready wait from the
overlapped T08 GEMM+RS kernel breaks `DRF`, `Safe`, and `DistEquiv` (by actual
output disagreement!), exhibiting a complete execution whose observed outputs
strictly disagree with every complete execution of BOTH `seqLaunch` and
`RingHandoff.launch`. -/
theorem noWait_not_equiv (w : CellWrites) (vals stale : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (hStale : ∀ r s q, init.cell (inAddr r s q) = .of .bf16 (some (stale r s q)))
    (hDiff : ∃ (r : Fin 4) (q : Bool),
      (ringOrder r).eval (fun p => stale p r q) ≠ (ringOrder r).eval (fun p => vals p r q)) :
    ¬ DRF (noWaitLaunch w vals) init ∧
    ¬ Safe (noWaitLaunch w vals) init ∧
    ¬ DistEquiv (noWaitLaunch w vals) (seqLaunch w vals) init observeOutputs ∧
    ¬ DistEquiv (noWaitLaunch w vals) (RingHandoff.launch w vals) init observeOutputs ∧
    (∃ sched₁ f₁,
      Run (noWaitLaunch w vals) ((noWaitLaunch w vals).initial init) sched₁ f₁ ∧ Complete f₁ ∧
      (∀ sched₂ f₂,
        Run (seqLaunch w vals) ((seqLaunch w vals).initial init) sched₂ f₂ → Complete f₂ →
        observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell) ∧
      (∀ sched₂ f₂,
        Run (RingHandoff.launch w vals) ((RingHandoff.launch w vals).initial init) sched₂ f₂ → Complete f₂ →
        observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell)) := by
  obtain ⟨hNotDrf, hNotSafe⟩ := noWait_not_drf_not_safe w vals init
  obtain ⟨rDiff, qDiff, hNe⟩ := hDiff
  obtain ⟨sched₁, f₁, hrun₁, hcomp₁, hout₁⟩ := noWait_stale_complete w vals stale init hEnv hStale
  have hNeSeq : ∀ sched₂ f₂,
      Run (seqLaunch w vals) ((seqLaunch w vals).initial init) sched₂ f₂ → Complete f₂ →
      observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell := by
    intro sched₂ f₂ hrun₂ hcomp₂ hObsEq
    have hcell := congrFun (congrFun hObsEq rDiff) qDiff
    simp only [observeOutputs] at hcell
    rw [hout₁ rDiff qDiff, (seq_post hClr hEnv hrun₂ hcomp₂).1 rDiff qDiff] at hcell
    have hval := Option.some.inj (Option.some.inj (congrArg (·.readAs .bf16) hcell))
    exact hNe hval
  have hNeOvl : ∀ sched₂ f₂,
      Run (RingHandoff.launch w vals) ((RingHandoff.launch w vals).initial init) sched₂ f₂ → Complete f₂ →
      observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell := by
    intro sched₂ f₂ hrun₂ hcomp₂ hObsEq
    have hcell := congrFun (congrFun hObsEq rDiff) qDiff
    simp only [observeOutputs] at hcell
    rw [hout₁ rDiff qDiff, (ring_post hClr hEnv hrun₂ hcomp₂).1 rDiff qDiff] at hcell
    have hval := Option.some.inj (Option.some.inj (congrArg (·.readAs .bf16) hcell))
    exact hNe hval
  refine ⟨hNotDrf, hNotSafe, ?_, ?_, sched₁, f₁, hrun₁, hcomp₁, hNeSeq, hNeOvl⟩
  · intro hEq
    have hOut1 : CompleteOutput (noWaitLaunch w vals) init observeOutputs (observeOutputs f₁.mem.cell) :=
      ⟨sched₁, f₁, hrun₁, hcomp₁, rfl⟩
    obtain ⟨sched₂, f₂, hrun₂, hcomp₂, hObsEq⟩ := (hEq (observeOutputs f₁.mem.cell)).mp hOut1
    exact hNeSeq sched₂ f₂ hrun₂ hcomp₂ hObsEq.symm
  · intro hEq
    have hOut1 : CompleteOutput (noWaitLaunch w vals) init observeOutputs (observeOutputs f₁.mem.cell) :=
      ⟨sched₁, f₁, hrun₁, hcomp₁, rfl⟩
    obtain ⟨sched₂, f₂, hrun₂, hcomp₂, hObsEq⟩ := (hEq (observeOutputs f₁.mem.cell)).mp hOut1
    exact hNeOvl sched₂ f₂ hrun₂ hcomp₂ hObsEq.symm

#axiomsClean noWait_sound_launch
#axiomsClean noWait_race
#axiomsClean noWait_not_drf_not_safe
#axiomsClean noWait_stale_complete
#axiomsClean noWait_not_equiv

#print_trust_assumptions noWait_sound_launch
#print_trust_assumptions noWait_race
#print_trust_assumptions noWait_not_drf_not_safe
#print_trust_assumptions noWait_stale_complete
#print_trust_assumptions noWait_not_equiv

end
end VeriTile.Bench.Equiv.GemmRsOverlap
