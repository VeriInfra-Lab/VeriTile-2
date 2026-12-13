import bench.dist.tutorials.T08.Proofs.RingHandoff
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-!
# Non-Overlapped Multi-Rank T08 GEMM-then-Reduce-Scatter Launch (`#256`, V3.8)

Defines `seqLaunch w vals : Launch SeqPC` on the exact signed Tutorial 08
single-node `N = 4` geometry (`32` repaired K19 producer CTAs `prod r s q` +
`4` ring consumer CTAs `ring r`, `12` NBI ring transfers `ringTransfer r h`,
verbatim S3 `K21.segment`, identical `ClearedRingFlags` / `RingK21Env` initial
state).

Whereas the overlapped T08 launch (`RingHandoff.launch w vals`) interleaves
per-chunk `waitInEmit` with ring transfers and K21 reductions (`eager`), the
non-overlapped launch `seqLaunch w vals` waits on **all four** local GEMM chunk
ready flags `inFlagAddr r (segOf r 0..3)` before initiating `put 0` or running
any K21 reduction (`delayed`: local GEMM completes before reduce-scatter starts
on each rank).

This module proves:
- `seq_sound_launch`: `SoundLaunch (seqLaunch w vals)` (zero trust assumptions)
- `seq_sim_overlapped`: every reachable configuration of `seqLaunch w vals`
  simulates to a reachable configuration of `RingHandoff.launch w vals` with
  identical physical memory (`cSeq.mem = cOvl.mem`), matching pending transfers,
  and an exact history correspondence preserving happens-before on all
  non-early-wait occurrences
- `seq_non_overlap`: on every reachable prefix of `seqLaunch w vals` where any
  local GEMM chunk on rank `r` has counter `< 2`, `ring r` has initiated zero
  ring transfers and executed zero K21 segments
-/

namespace VeriTile.Bench.Equiv.GemmRsOverlap

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff

noncomputable section

/-! ## Non-overlapped program counters and launch definition -/

/-- Program counter for the non-overlapped 36-actor T08 launch (`GEMM` then `RS`).
Each `ring r` waits on all four local GEMM chunk ready flags `seqWaitIn 0..3`
before issuing `seqPut0` or any K21 stage. -/
inductive SeqPC where
  | prodStore
  | prodSet
  | prodStop
  | seqWaitIn (k : Fin 4)
  | seqPut0
  | seqWaitRed (k : Fin 3)
  | seqRunK21 (k : Fin 3)
  deriving DecidableEq

/-- Producer continuation after the `acq_rel` counter RMW (identical to `RingHandoff.prodAfterRmw`). -/
def seqProdAfterRmw (vals : List (Option MemCell)) : SeqPC :=
  match vals with
  | [some (.of .nat 1)] => .prodSet
  | _ => .prodStop

/-- Program for producer CTA `prod r s q` (identical memory/event behavior to `RingHandoff.prodProg`). -/
def seqProdProg (vals : Fin 4 → Fin 4 → Bool → ℝ) (r s : Fin 4) (q : Bool) : AgentProgram SeqPC where
  segment
    | .prodStore => prodStoreSeg r s q (vals r s q)
    | _ => idleSeg (prod r s q)
  next
    | .prodStore, _ => .emitGroup (prodRmwEmit r s q) [] seqProdAfterRmw
    | .prodSet, _ => .emitGroup (prodSetEmit r s q) [] (fun _ => .prodStop)
    | _, _ => .finish

/-- Program for non-overlapped ring consumer CTA `ring r`:
first awaits all 4 local GEMM chunks (`seqWaitIn 0..3`), then runs the 4-stage
ring reduce-scatter (`seqPut0`, `seqWaitRed 0..2`, `seqRunK21 0..2`). -/
def seqRingProg (r : Fin 4) : AgentProgram SeqPC where
  segment
    | .seqRunK21 k => ringK21Seg r k
    | _ => idleSeg (ring r)
  next
    | .seqWaitIn k, _ =>
        let s := segOf r k
        .emitGroup (waitInEmit r s) [] (fun _ =>
          match k.val with
          | 0 => .seqWaitIn ⟨1, by decide⟩
          | 1 => .seqWaitIn ⟨2, by decide⟩
          | 2 => .seqWaitIn ⟨3, by decide⟩
          | _ => .seqPut0)
    | .seqPut0, _ =>
        .emitGroup (putEmit r ⟨0, by decide⟩) [] (fun _ => .seqWaitRed ⟨0, by decide⟩)
    | .seqWaitRed k, _ =>
        let s := segOf r ⟨k.val + 1, by omega⟩
        .emitGroup (waitRedEmit r s) [] (fun _ => .seqRunK21 k)
    | .seqRunK21 k, _ =>
        match k.val with
        | 0 => .emitGroup (putEmit r ⟨1, by decide⟩) [] (fun _ => .seqWaitRed ⟨1, by decide⟩)
        | 1 => .emitGroup (putEmit r ⟨2, by decide⟩) [] (fun _ => .seqWaitRed ⟨2, by decide⟩)
        | _ => .finish
    | _, _ => .finish

/-- Idle program for any agent outside the 36 active CTAs. -/
def seqUnusedProg (a : Agent) : AgentProgram SeqPC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Non-overlapped 36-actor `Dist.Launch` (`GEMM` then `reduce-scatter`) on the
exact signed T08 single-node `N = 4` geometry. -/
def seqLaunch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch SeqPC where
  program a :=
    match prodLookup a with
    | some (r, s, q) => seqProdProg vals r s q
    | none =>
      match ringLookup a with
      | some r => seqRingProg r
      | none => seqUnusedProg a
  start a :=
    match prodLookup a with
    | some _ => some .prodStore
    | none =>
      match ringLookup a with
      | some _ => some (.seqWaitIn ⟨0, by decide⟩)
      | none => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem seqLaunch_start_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r s : Fin 4) (q : Bool) :
    (seqLaunch w vals).start (prod r s q) = some .prodStore := by
  simp [seqLaunch, prodLookup_prod]

theorem seqLaunch_start_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (r : Fin 4) :
    (seqLaunch w vals).start (ring r) = some (.seqWaitIn ⟨0, by decide⟩) := by
  simp [seqLaunch, prodLookup_ring, ringLookup_ring]

theorem seqLaunch_start_other (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (a : Agent)
    (hP : ∀ r s q, a ≠ prod r s q) (hR : ∀ r, a ≠ ring r) :
    (seqLaunch w vals).start a = none := by
  simp only [seqLaunch]
  cases hp : prodLookup a with
  | some t => exact (hP t.1 t.2.1 t.2.2 (prodLookup_eq_some hp)).elim
  | none =>
    cases hr : ringLookup a with
    | some r => exact (hR r (ringLookup_eq_some hr)).elim
    | none => rfl

theorem seqLaunch_prog_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r s : Fin 4) (q : Bool) :
    (seqLaunch w vals).program (prod r s q) = seqProdProg vals r s q := by
  simp [seqLaunch, prodLookup_prod]

theorem seqLaunch_prog_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (r : Fin 4) :
    (seqLaunch w vals).program (ring r) = seqRingProg r := by
  simp only [seqLaunch, prodLookup_ring, ringLookup_ring]

/-! ## `SoundLaunch` for `seqLaunch` -/

private theorem seq_history_owner_eq_program {w vals s sched f}
    (run : Run (seqLaunch w vals) ((seqLaunch w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go {c1 c2 cs} (h : (∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a))
      (r : Run (seqLaunch w vals) c1 cs c2) :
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
            simp only [Function.update_self] at hpc
            simp only [seqLaunch] at hpc
            cases hp1 : prodLookup a' with
            | some t =>
              rw [hp1] at hpc
              have hEq := prodLookup_eq_some hp1; subst hEq
              cases pc0 <;> simp [seqProdProg, Next.cursor] at hpc
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
            | none =>
              rw [hp1] at hpc
              cases hr1 : ringLookup a' with
              | some r =>
                rw [hr1] at hpc
                have hEq := ringLookup_eq_some hr1; subst hEq
                cases pc0 with
                | seqWaitIn k1 =>
                  simp [seqRingProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | seqPut0 =>
                  simp [seqRingProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | seqWaitRed k1 =>
                  simp [seqRingProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | seqRunK21 k1 =>
                  fin_cases k1 <;> simp [seqRingProg, Next.cursor] at hpc
                  · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                  · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | _ => simp [seqRingProg, Next.cursor] at hpc
              | none => rw [hr1] at hpc; simp [seqUnusedProg, Next.cursor] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | @fire a0 e0 es0 k0 _ _ atPC _ events =>
        have hself := h.2 a0 e0 es0 k0 atPC
        have hfg : ∀ {a0 m0 es0 m1 vs1}, (∀ x ∈ es0, x.actor = a0) →
            FireGroup (seqLaunch w vals) a0 m0 es0 m1 vs1 →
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

private theorem agent_within_self' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- `SoundLaunch` for the 36-actor non-overlapped T08 launch (zero trust assumptions). -/
theorem seq_sound_launch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    SoundLaunch (seqLaunch w vals) := by
  refine {
    localNext := fun a pc _ _ _ _ => by
      simp only [seqLaunch]
      cases prodLookup a with
      | some _ => cases pc <;> rfl
      | none =>
        cases ringLookup a with
        | some _ => cases pc <;> rfl
        | none => rfl
    footprints := fun a pc => by
      simp only [seqLaunch]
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
          | seqRunK21 k => exact K21.segment_footprintSound (ringCta r) _ _ _ 2
          | _ => exact idleSeg_footprintSound (ring r)
        | none => exact idleSeg_footprintSound a
    pidLength := fun a c hstart hcta => by
      simp only [seqLaunch] at hstart ⊢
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
      simp only [seqLaunch] at hnext
      cases hp : prodLookup a with
      | some u =>
        rw [hp] at hnext
        have hEq := prodLookup_eq_some hp; subst hEq
        cases pc <;> simp [seqProdProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self' _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self' _⟩
      | none =>
        rw [hp] at hnext
        cases hr : ringLookup a with
        | some r =>
          rw [hr] at hnext
          have hEq := ringLookup_eq_some hr; subst hEq
          cases pc <;> simp [seqRingProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self' _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self' _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self' _⟩
          · split at hnext <;> cases hnext
            · exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self' _⟩
            · exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self' _⟩
        | none => rw [hr] at hnext; cases pc <;> simp [seqUnusedProg] at hnext
    nestedPath := fun _ _ _ run x hx y hy a hpx hpy => by
      have hown := (seq_history_owner_eq_program run).1
      rw [hown x hx a hpx, hown y hy a hpy]; exact Or.inl (agent_within_self' a)
    uniqueThreadPath := fun _ _ _ run x hx y hy c g t hox hoy a b hpx hpy => by
      have hown := (seq_history_owner_eq_program run).1
      have h1 := hown x hx a hpx; have h2 := hown y hy b hpy
      rw [hox] at h1; rw [hoy] at h2; exact h1.symm.trans h2
    rosters := fun s sched f run =>
      Launch.BarrierFree.rosters (l := seqLaunch w vals) (by
        intro e ⟨a, pc, st, h, t, k, hnext, hmem⟩
        simp only [seqLaunch] at hnext
        cases hp : prodLookup a with
        | some u =>
          rw [hp] at hnext
          cases pc <;> simp [seqProdProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
            refine ⟨?_, ?_, ?_⟩ <;> simp [prodRmwEmit, Event.bump?, Counter.IsBarrier]
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
            refine ⟨?_, ?_, ?_⟩ <;> simp [prodSetEmit, Event.bump?, Counter.IsBarrier]
        | none =>
          rw [hp] at hnext
          cases hr : ringLookup a with
          | some r =>
            rw [hr] at hnext
            cases pc <;> simp [seqRingProg] at hnext
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [waitInEmit, Event.bump?],
                by rintro c _ _ _ h1 hbar; simp only [waitInEmit, Event.wait.injEq] at h1
                   obtain ⟨rfl, _, _, _⟩ := h1; exact hbar.elim,
                by simp [waitInEmit]⟩
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [putEmit, Event.bump?],
                by simp [putEmit],
                by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                   subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                   simp [Counter.IsBarrier]⟩
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [waitRedEmit, Event.bump?],
                by rintro c _ _ _ h1 hbar; simp only [waitRedEmit, Event.wait.injEq] at h1
                   obtain ⟨rfl, _, _, _⟩ := h1; exact hbar.elim,
                by simp [waitRedEmit]⟩
            · split at hnext
              · cases hnext; simp at hmem; subst hmem
                refine ⟨by simp [putEmit, Event.bump?], by simp [putEmit],
                  by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                     subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                     simp [Counter.IsBarrier]⟩
              · cases hnext; simp at hmem; subst hmem
                refine ⟨by simp [putEmit, Event.bump?], by simp [putEmit],
                  by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                     subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                     simp [Counter.IsBarrier]⟩
              · cases hnext
          | none => rw [hr] at hnext; cases pc <;> simp [seqUnusedProg] at hnext) s sched f run
  }

/-! ## Phase maps and history remapping -/

/-- Expected `Config.pc` of producer `prod r s q` in `seqLaunch` at phase `p : Fin 6`. -/
def seqProdPC (r s : Fin 4) (q : Bool) (p : Fin 6) : Option (Cursor SeqPC) :=
  match p.val with
  | 0 => some (.ready .prodStore)
  | 1 => some (.waiting (prodRmwEmit r s q) [] seqProdAfterRmw)
  | 2 => some (.ready .prodSet)
  | 3 => some (.waiting (prodSetEmit r s q) [] (fun _ => .prodStop))
  | 4 => some (.ready .prodStop)
  | _ => none

/-- Expected `Config.pc` of ring consumer `ring r` in `seqLaunch` at phase `p : Fin 22`. -/
def seqRingPC (r : Fin 4) (p : Fin 22) : Option (Cursor SeqPC) :=
  match p.val with
  | 0  => some (.ready (.seqWaitIn ⟨0, by decide⟩))
  | 1  => some (.waiting (waitInEmit r (segOf r ⟨0, by decide⟩)) [] (fun _ => .seqWaitIn ⟨1, by decide⟩))
  | 2  => some (.ready (.seqWaitIn ⟨1, by decide⟩))
  | 3  => some (.waiting (waitInEmit r (segOf r ⟨1, by decide⟩)) [] (fun _ => .seqWaitIn ⟨2, by decide⟩))
  | 4  => some (.ready (.seqWaitIn ⟨2, by decide⟩))
  | 5  => some (.waiting (waitInEmit r (segOf r ⟨2, by decide⟩)) [] (fun _ => .seqWaitIn ⟨3, by decide⟩))
  | 6  => some (.ready (.seqWaitIn ⟨3, by decide⟩))
  | 7  => some (.waiting (waitInEmit r (segOf r ⟨3, by decide⟩)) [] (fun _ => .seqPut0))
  | 8  => some (.ready .seqPut0)
  | 9  => some (.waiting (putEmit r ⟨0, by decide⟩) [] (fun _ => .seqWaitRed ⟨0, by decide⟩))
  | 10 => some (.ready (.seqWaitRed ⟨0, by decide⟩))
  | 11 => some (.waiting (waitRedEmit r (segOf r ⟨1, by decide⟩)) [] (fun _ => .seqRunK21 ⟨0, by decide⟩))
  | 12 => some (.ready (.seqRunK21 ⟨0, by decide⟩))
  | 13 => some (.waiting (putEmit r ⟨1, by decide⟩) [] (fun _ => .seqWaitRed ⟨1, by decide⟩))
  | 14 => some (.ready (.seqWaitRed ⟨1, by decide⟩))
  | 15 => some (.waiting (waitRedEmit r (segOf r ⟨2, by decide⟩)) [] (fun _ => .seqRunK21 ⟨1, by decide⟩))
  | 16 => some (.ready (.seqRunK21 ⟨1, by decide⟩))
  | 17 => some (.waiting (putEmit r ⟨2, by decide⟩) [] (fun _ => .seqWaitRed ⟨2, by decide⟩))
  | 18 => some (.ready (.seqWaitRed ⟨2, by decide⟩))
  | 19 => some (.waiting (waitRedEmit r (segOf r ⟨3, by decide⟩)) [] (fun _ => .seqRunK21 ⟨2, by decide⟩))
  | 20 => some (.ready (.seqRunK21 ⟨2, by decide⟩))
  | _  => none

/-- Deterministic phase correspondence mapping `seqLaunch`'s ring phase (`0..21`)
to the simulated `RingHandoff.launch` ring phase (`0..21`). Phases `2..8` pause
`cOvl` at phase `2` (`ringPut0`) while `seqLaunch` awaits `inFlag` for stages
`1, 2, 3`; those waits are replayed in `cOvl` upon entering `seqWaitRed 0, 1, 2`. -/
def ovlPhOfSeq (p : Fin 22) : Fin 22 :=
  match p.val with
  | 0  => ⟨0, by decide⟩
  | 1  => ⟨1, by decide⟩
  | 2  => ⟨2, by decide⟩
  | 3  => ⟨2, by decide⟩
  | 4  => ⟨2, by decide⟩
  | 5  => ⟨2, by decide⟩
  | 6  => ⟨2, by decide⟩
  | 7  => ⟨2, by decide⟩
  | 8  => ⟨2, by decide⟩
  | 9  => ⟨3, by decide⟩
  | 10 => ⟨4, by decide⟩
  | 11 => ⟨7, by decide⟩
  | 12 => ⟨8, by decide⟩
  | 13 => ⟨9, by decide⟩
  | 14 => ⟨10, by decide⟩
  | 15 => ⟨13, by decide⟩
  | 16 => ⟨14, by decide⟩
  | 17 => ⟨15, by decide⟩
  | 18 => ⟨16, by decide⟩
  | 19 => ⟨19, by decide⟩
  | 20 => ⟨20, by decide⟩
  | _  => ⟨21, by decide⟩

/-- Remap a delivery occurrence's initiation index along `idxMap`. -/
def remapOcc (f : Nat → Nat) : Occurrence → Occurrence
  | .segment a r w => .segment a r w
  | .issued a e => .issued a e
  | .delivered a t sIdx => .delivered a t (f sIdx)

theorem remapOcc_program (f : Nat → Nat) (occ : Occurrence) :
    (remapOcc f occ).program? = occ.program? := by
  cases occ <;> rfl

theorem remapOcc_event (f : Nat → Nat) (occ : Occurrence) :
    (remapOcc f occ).event? = occ.event? := by
  cases occ <;> rfl

theorem remapOcc_owner (f : Nat → Nat) (occ : Occurrence) :
    (remapOcc f occ).owner = occ.owner := by
  cases occ <;> rfl

theorem remapOcc_access (f : Nat → Nat) (occ : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) :
    (remapOcc f occ).access p k m ↔ occ.access p k m := by
  cases occ <;> rfl

/-! ## Forward simulation from `seqLaunch` to `RingHandoff.launch` -/

/-- Data carried by a forward simulation witness connecting `seqLaunch` to `RingHandoff.launch`. -/
structure SimWitness where
  schedOvl : Schedule
  cOvl : Config PC
  st : InvState
  seqPh : Fin 4 → Fin 22
  idxMap : Nat → Nat
  earlyTag : Nat → Bool
  earlyIdle : Fin 4 → Fin 3 → Nat
  earlyWait : Fin 4 → Fin 3 → Nat

/-- Propositional simulation invariant relating `cSeq` (of `seqLaunch w vals`) to
`sw.cOvl` (of `RingHandoff.launch w vals`). -/
structure SimAt (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (cSeq : Config SeqPC) (sw : SimWitness) : Prop where
  runOvl : Run (RingHandoff.launch w vals) ((RingHandoff.launch w vals).initial init) sw.schedOvl sw.cOvl
  invOvl : InvAt w vals init sw.st sw.cOvl
  memEq : cSeq.mem = sw.cOvl.mem
  pcProd : ∀ r s q, cSeq.pc (prod r s q) = seqProdPC r s q (sw.st.stP r s q)
  pcRing : ∀ r, cSeq.pc (ring r) = seqRingPC r (sw.seqPh r)
  pcOther : ∀ a, (∀ r s q, a ≠ prod r s q) → (∀ r, a ≠ ring r) → cSeq.pc a = none
  phMatch : ∀ r, sw.st.stR r = ovlPhOfSeq (sw.seqPh r)
  earlyPub : ∀ (r : Fin 4) (k : Fin 3), 2 * (k.val + 1) + 2 ≤ (sw.seqPh r).val →
    pubDone sw.st r (segOf r ⟨k.val + 1, by omega⟩)
  earlyIdleHist : ∀ (r : Fin 4) (k : Fin 3), 2 * (k.val + 1) + 1 ≤ (sw.seqPh r).val →
    sw.earlyIdle r k < cSeq.history.length ∧
    cSeq.history[sw.earlyIdle r k]? = some (.segment (ring r) ∅ ∅)
  earlyWaitHist : ∀ (r : Fin 4) (k : Fin 3), 2 * (k.val + 1) + 2 ≤ (sw.seqPh r).val →
    sw.earlyWait r k < cSeq.history.length ∧
    cSeq.history[sw.earlyWait r k]? = some (.issued (ring r) (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)))
  earlyWaitAfterPub : ∀ (r : Fin 4) (k : Fin 3), 2 * (k.val + 1) + 2 ≤ (sw.seqPh r).val →
    ∀ (q : Bool) (i' : Nat), i' < sw.cOvl.history.length →
      sw.cOvl.history[i']? = some (.issued (prod r (segOf r ⟨k.val + 1, by omega⟩) q)
        (prodSetEmit r (segOf r ⟨k.val + 1, by omega⟩) q)) →
      sw.idxMap i' < sw.earlyWait r k
  earlyNotMapped : ∀ (r : Fin 4) (k : Fin 3), (sw.seqPh r).val < 11 + 4 * k.val →
    ∀ i' < sw.cOvl.history.length,
      (2 * (k.val + 1) + 1 ≤ (sw.seqPh r).val → sw.idxMap i' ≠ sw.earlyIdle r k) ∧
      (2 * (k.val + 1) + 2 ≤ (sw.seqPh r).val → sw.idxMap i' ≠ sw.earlyWait r k)
  earlyIdleNeWait : ∀ (r : Fin 4) (k : Fin 3), 2 * (k.val + 1) + 2 ≤ (sw.seqPh r).val →
    sw.earlyIdle r k < sw.earlyWait r k
  earlyIdleDisj : ∀ (r1 r2 : Fin 4) (k1 k2 : Fin 3), (r1, k1) ≠ (r2, k2) →
    2 * (k1.val + 1) + 1 ≤ (sw.seqPh r1).val →
    2 * (k2.val + 1) + 1 ≤ (sw.seqPh r2).val →
    sw.earlyIdle r1 k1 ≠ sw.earlyIdle r2 k2
  pendingEq : cSeq.pending = sw.cOvl.pending.map (fun o => { o with start := sw.idxMap o.start })
  mapBound : ∀ i' < sw.cOvl.history.length, sw.idxMap i' < cSeq.history.length
  mapInj : ∀ i' j', i' < sw.cOvl.history.length → j' < sw.cOvl.history.length →
    sw.idxMap i' = sw.idxMap j' → i' = j'
  mapOcc : ∀ i' < sw.cOvl.history.length, ∀ occ',
    sw.cOvl.history[i']? = some occ' → cSeq.history[sw.idxMap i']? = some (remapOcc sw.idxMap occ')
  mapMonoNonEarly : ∀ i' j', i' < j' → j' < sw.cOvl.history.length →
    sw.earlyTag j' = Bool.false → sw.idxMap i' < sw.idxMap j'
  earlyKind : ∀ i' < sw.cOvl.history.length, sw.earlyTag i' = Bool.true →
    ∃ r : Fin 4,
      sw.cOvl.history[i']? = some (.segment (ring r) ∅ ∅) ∨
      ∃ k : Fin 3, sw.cOvl.history[i']? = some (.issued (ring r) (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)))
  pubBeforeWait : ∀ i' j' r s q, i' < sw.cOvl.history.length → j' < sw.cOvl.history.length →
    sw.cOvl.history[i']? = some (.issued (prod r s q) (prodSetEmit r s q)) →
    sw.cOvl.history[j']? = some (.issued (ring r) (waitInEmit r s)) →
    sw.idxMap i' < sw.idxMap j'
  seqHistAllowed : ∀ (j : Nat) (occ : Occurrence), cSeq.history[j]? = some occ → AllowedOcc occ
  seqHistSurj : ∀ (j : Nat) (occ : Occurrence), cSeq.history[j]? = some occ →
    (∃ i', i' < sw.cOvl.history.length ∧ sw.earlyTag i' = Bool.false ∧ sw.idxMap i' = j) ∨
    (∃ r : Fin 4, occ = .segment (ring r) ∅ ∅ ∨
      ∃ k : Fin 3, occ = .issued (ring r) (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)))
  traceXferEq : ∀ t : Transfer,
    cSeq.trace.countP (fun x => decide (x.2 = .initiate t)) =
      sw.cOvl.trace.countP (fun x => decide (x.2 = .initiate t)) ∧
    cSeq.trace.countP (fun x => decide (x.2 = .complete t)) =
      sw.cOvl.trace.countP (fun x => decide (x.2 = .complete t))

theorem SimAt.inFlight_iff {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw) (p : Addr) :
    InFlight cSeq.trace p ↔ InFlight sw.cOvl.trace p := by
  constructor
  · rintro ⟨t, hpos, hp⟩
    refine ⟨t, ?_, hp⟩
    unfold Transfer.pending at hpos ⊢
    rw [(sim.traceXferEq t).1, (sim.traceXferEq t).2] at hpos
    exact hpos
  · rintro ⟨t, hpos, hp⟩
    refine ⟨t, ?_, hp⟩
    unfold Transfer.pending at hpos ⊢
    rw [← (sim.traceXferEq t).1, ← (sim.traceXferEq t).2] at hpos
    exact hpos

/-! ## Private helper lemmas for `SimAt` step preservation -/

private theorem run_append' {P} {l : Launch P} {c1 c2 c3 : Config P} {s1 s2 : Schedule}
    (r1 : Run l c1 s1 c2) (r2 : Run l c2 s2 c3) : Run l c1 (s1 ++ s2) c3 := by
  induction r1 with
  | nil => exact r2
  | cons stp _ ih => exact .cons stp (ih r2)

private theorem trace_countP_append_occ (h : History) (occ : Occurrence) (p : Agent × Event → Bool) :
    ((h ++ [occ]).filterMap Occurrence.event?).countP p =
      (h.filterMap Occurrence.event?).countP p +
      match occ.event? with
      | some ae => if p ae then 1 else 0
      | none => 0 := by
  rw [List.filterMap_append, List.countP_append]
  cases hEv : occ.event? with
  | none => simp [hEv]
  | some ae => simp [hEv]

private theorem fireGroup_singleton_inv {P} {l : Launch P} {a : Agent} {m1 m2 : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m1 [e] m2 vs) :
    e.event.AccessibleBy l.symm e.actor ∧
    (∀ k p mode, (k, p, mode) ∈ e.event.accesses → ¬ InFlight m1.trace p) ∧
    ¬ PendingFence m1 e ∧
    ∃ mem' pend' v, Fire l m1 e mem' pend' v ∧
      m2 = ⟨mem', m1.history ++ [.issued a e], pend'⟩ ∧ vs = [v] := by
  cases fg with
  | cons hacc hfree hord hfire rest =>
    cases rest
    exact ⟨hacc, hfree, hord, _, _, _, hfire, rfl, rfl⟩

private theorem prodPC_inj' {r s : Fin 4} {q : Bool} {a b : Fin 6}
    (h : prodPC r s q a = prodPC r s q b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | simp [prodPC, prodRmwEmit, prodSetEmit] at h

private theorem ringPC_inj' {r : Fin 4} {a b : Fin 22} (h : ringPC r a = ringPC r b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | (simp [ringPC, waitInEmit, waitRedEmit, putEmit] at h;
       try (have hfn := congrFun h.2 []; simp at hfn))

private theorem accessibleAt_local' (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem fireGroup_history_prefix' {P} {l : Launch P} {a : Agent} {m1 m2 : Machine}
    {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m1 es m2 vs) :
    ∃ extra, m2.history = m1.history ++ extra := by
  induction fg with
  | nil => exact ⟨[], by simp⟩
  | cons _ _ _ _ _ ih =>
    obtain ⟨ex, hEq⟩ := ih
    exact ⟨_ :: ex, by simpa [List.append_assoc] using hEq⟩

private theorem orRight3 {A B C D : Prop} (h : D) : A ∨ B ∨ C ∨ D :=
  Or.inr (Or.inr (Or.inr h))

private theorem allowed_remapOcc {f : Nat → Nat} {occ : Occurrence} (h : AllowedOcc occ) :
    AllowedOcc (remapOcc f occ) := by
  rcases h with ⟨r, s, q, rfl⟩ | ⟨r, s, q, rfl⟩ | ⟨r, s, q, rfl⟩ | ⟨r, s, q, rfl⟩ |
    ⟨r, rfl⟩ | ⟨r, k, rfl⟩ | ⟨r, k, rfl⟩ | ⟨r, k, rfl⟩ | ⟨r, h', rfl⟩ | ⟨r, h', sI, rfl⟩
  · exact Or.inl ⟨r, s, q, rfl⟩
  · exact Or.inr (Or.inl ⟨r, s, q, rfl⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨r, s, q, rfl⟩))
  · exact orRight3 (Or.inl ⟨r, s, q, rfl⟩)
  · exact orRight3 (Or.inr (Or.inl ⟨r, rfl⟩))
  · exact orRight3 (Or.inr (Or.inr (Or.inl ⟨r, k, rfl⟩)))
  · exact orRight3 (orRight3 (Or.inl ⟨r, k, rfl⟩))
  · exact orRight3 (orRight3 (Or.inr (Or.inl ⟨r, k, rfl⟩)))
  · exact orRight3 (orRight3 (Or.inr (Or.inr (Or.inl ⟨r, h', rfl⟩))))
  · exact orRight3 (orRight3 (orRight3 ⟨r, h', f sI, rfl⟩))

private theorem allowed_waitIn' (r : Fin 4) (k : Fin 4) :
    AllowedOcc (.issued (ring r) (waitInEmit r (segOf r k))) :=
  orRight3 (orRight3 (Or.inl ⟨r, k, rfl⟩))

private theorem list_map_split {α β : Type} (f : α → β) :
    ∀ {pre post : List β} {o : β} {xs : List α},
      pre ++ o :: post = xs.map f →
      ∃ pre' o' post', xs = pre' ++ o' :: post' ∧ pre = pre'.map f ∧ o = f o' ∧ post = post'.map f
  | [], post, o, xs, h => by
    cases xs with
    | nil => simp at h
    | cons x rest =>
      simp only [List.nil_append, List.map_cons, List.cons.injEq] at h
      exact ⟨[], x, rest, rfl, rfl, h.1, h.2⟩
  | b :: pre, post, o, xs, h => by
    cases xs with
    | nil => simp at h
    | cons x rest =>
      simp only [List.cons_append, List.map_cons, List.cons.injEq] at h
      obtain ⟨pre', o', post', hxs, hpre, ho, hpost⟩ := list_map_split f h.2
      exact ⟨x :: pre', o', post', by rw [hxs]; rfl, by rw [h.1, hpre]; rfl, ho, hpost⟩

private theorem waitIn_in_ovl_implies_pubDone {w vals init sched c st}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (RingHandoff.launch w vals) ((RingHandoff.launch w vals).initial init) sched c)
    (inv : InvAt w vals init st c) {r s : Fin 4} {j : Nat}
    (hj : c.history[j]? = some (.issued (ring r) (waitInEmit r s))) :
    pubDone st r s := by
  have hgo : ∀ {c1 c2 cs} (r1 : Run (RingHandoff.launch w vals) c1 cs c2) {st1 st2},
      InvAt w vals init st1 c1 → InvAt w vals init st2 c2 →
      (∀ (idx : Nat), c1.history[idx]? = some (Occurrence.issued (ring r) (waitInEmit r s)) → pubDone st1 r s) →
      ∀ (idx : Nat), c2.history[idx]? = some (Occurrence.issued (ring r) (waitInEmit r s)) → pubDone st2 r s := by
    intro c1 c2 cs r1
    induction r1 with
    | nil =>
      intro st1 st2 inv1 inv2 hprev idx hidx
      obtain ⟨q, j', hj', _⟩ := inv1.histPubSet r s (hprev idx hidx)
      obtain ⟨hw, h4⟩ := inv2.uniqPubSet j' r s q hj'
      exact ⟨q, hw, h4⟩
    | @cons c1 cMid c2 ch cs stp rest ih =>
      intro st1 st2 inv1 inv2 hprev
      obtain ⟨stMid, invMid⟩ := inv_step inv1 stp
      apply ih invMid inv2
      intro idx hidx
      have hpubMono : pubDone st1 r s → pubDone stMid r s := by
        intro hp
        obtain ⟨q, j', hj', _⟩ := inv1.histPubSet r s hp
        have hpref : ∃ extra, cMid.history = c1.history ++ extra := by
          cases stp with
          | segment _ _ _ _ _ => exact ⟨_, rfl⟩
          | fire _ _ fg => exact fireGroup_history_prefix' fg
          | deliver _ _ _ _ _ _ _ => exact ⟨_, rfl⟩
        obtain ⟨extra, hEq⟩ := hpref
        have hjMid : cMid.history[j']? = some (.issued (prod r s q) (prodSetEmit r s q)) := by
          rw [hEq, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj').1]; exact hj'
        obtain ⟨hw, h4⟩ := invMid.uniqPubSet j' r s q hjMid
        exact ⟨q, hw, h4⟩
      cases stp with
      | segment _ _ _ _ _ =>
        by_cases hlt : idx < c1.history.length
        · rw [List.getElem?_append_left hlt] at hidx; exact hpubMono (hprev idx hidx)
        · have heq : idx = c1.history.length := by
            have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
          subst heq; simp at hidx
      | deliver _ _ _ _ _ _ _ =>
        by_cases hlt : idx < c1.history.length
        · rw [List.getElem?_append_left hlt] at hidx; exact hpubMono (hprev idx hidx)
        · have heq : idx = c1.history.length := by
            have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
          subst heq; simp at hidx
      | @fire a0 e0 t0 k0 mFin vs0 atPC _ fg =>
        have ht0 : t0 = [] := by
          cases hp0 : prodLookup a0 with
          | some u =>
            have ha0 := prodLookup_eq_some hp0; subst ha0
            have h1 := inv1.pcProd u.1 u.2.1 u.2.2; rw [atPC] at h1
            generalize hp' : st1.stP u.1 u.2.1 u.2.2 = p' at h1
            fin_cases p' <;> simp [prodPC] at h1
            all_goals exact h1.2.1
          | none =>
            cases hr0 : ringLookup a0 with
            | some r0 =>
              have ha0 := ringLookup_eq_some hr0; subst ha0
              have h1 := inv1.pcRing r0; rw [atPC] at h1
              generalize hp' : st1.stR r0 = p' at h1
              fin_cases p' <;> simp [ringPC] at h1
              all_goals exact h1.2.1
            | none =>
              have hP : ∀ r' s' q', a0 ≠ prod r' s' q' := fun r' s' q' h => by subst h; rw [prodLookup_prod] at hp0; cases hp0
              have hR : ∀ r', a0 ≠ ring r' := fun r' h => by subst h; rw [ringLookup_ring] at hr0; cases hr0
              rw [inv1.pcOther a0 hP hR] at atPC; cases atPC
        subst ht0
        obtain ⟨_, _, _, _, _, _, hfire, rfl, _⟩ := fireGroup_singleton_inv fg
        by_cases hlt : idx < c1.history.length
        · rw [List.getElem?_append_left hlt] at hidx; exact hpubMono (hprev idx hidx)
        · have heq : idx = c1.history.length := by
            have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
          subst heq; simp at hidx
          obtain ⟨rfl, rfl⟩ := hidx
          cases hfire with
          | wait _ _ _ _ _ old hread henabled =>
            have hfl := inv1.inFlagCell r s
            rw [Machine.count?, hfl] at hread
            change some (inFlagVal st1 r s) = some old at hread
            cases Option.some.inj hread
            exact hpubMono (inFlagVal_eq_one_iff.mp henabled)
  exact hgo run (init_inv w vals init hClr hEnv) inv (fun idx h => by simp [Launch.initial] at h) j hj

/-- Initial configuration of `seqLaunch` satisfies `SimAt`. -/
theorem sim_initial {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    ∃ sw, SimAt w vals init ((seqLaunch w vals).initial init) sw := by
  let cOvl0 := (RingHandoff.launch w vals).initial init
  let sw0 : SimWitness := {
    schedOvl := []
    cOvl := cOvl0
    st := initInvState
    seqPh := fun _ => ⟨0, by decide⟩
    idxMap := id
    earlyTag := fun _ => Bool.false
    earlyIdle := fun _ _ => 0
    earlyWait := fun _ _ => 0
  }
  refine ⟨sw0, {
    runOvl := .nil _
    invOvl := init_inv w vals init hClr hEnv
    memEq := rfl
    pcProd := fun r s q => by simp [Launch.initial, seqLaunch_start_prod, sw0, initInvState, seqProdPC]
    pcRing := fun r => by simp [Launch.initial, seqLaunch_start_ring, sw0, seqRingPC]
    pcOther := fun a hP hR => by simp [Launch.initial, seqLaunch_start_other w vals a hP hR]
    phMatch := fun _ => rfl
    earlyPub := fun _ k h => by simp [sw0] at h
    earlyIdleHist := fun _ k h => by simp [sw0] at h
    earlyWaitHist := fun _ k h => by simp [sw0] at h
    earlyWaitAfterPub := fun _ k h => by simp [sw0] at h
    earlyNotMapped := fun _ _ _ i' hi' => by simp [sw0, cOvl0, Launch.initial] at hi'
    earlyIdleNeWait := fun _ k h => by simp [sw0] at h
    earlyIdleDisj := fun _ _ k1 _ _ h => by simp [sw0] at h
    pendingEq := rfl
    mapBound := fun i' hi' => by simp [sw0, cOvl0, Launch.initial] at hi'
    mapInj := fun i' _ hi' => by simp [sw0, cOvl0, Launch.initial] at hi'
    mapOcc := fun i' hi' => by simp [sw0, cOvl0, Launch.initial] at hi'
    mapMonoNonEarly := fun _ j' _ hj' => by simp [sw0, cOvl0, Launch.initial] at hj'
    earlyKind := fun i' hi' => by simp [sw0, cOvl0, Launch.initial] at hi'
    pubBeforeWait := fun i' _ _ _ _ hi' => by simp [sw0, cOvl0, Launch.initial] at hi'
    seqHistAllowed := fun j occ hj => by simp [Launch.initial] at hj
    seqHistSurj := fun j occ hj => by simp [Launch.initial] at hj
    traceXferEq := fun _ => ⟨rfl, rfl⟩
  }⟩

/-- Single-step helper: extend `SimAt` by one synchronous 1-to-1 step (`cSeq` and `cOvl`
each append one matching non-early occurrence, `mem` stays equal, `pending` stays mapped). -/
private theorem sim_extend_one {w vals init cSeq1 cSeq2 sw}
    (sim : SimAt w vals init cSeq1 sw)
    {chOvl : Choice} {cOvl2 : Config PC} {st2 : InvState} {occOvl occSeq : Occurrence}
    (hstepOvl : step (RingHandoff.launch w vals) sw.cOvl chOvl cOvl2)
    (inv2 : InvAt w vals init st2 cOvl2)
    (hhistOvl : cOvl2.history = sw.cOvl.history ++ [occOvl])
    (hhistSeq : cSeq2.history = cSeq1.history ++ [occSeq])
    (hoccRemap : occSeq = remapOcc sw.idxMap occOvl)
    (hmemEq : cSeq2.mem = cOvl2.mem)
    (hpendingEq : cSeq2.pending = cOvl2.pending.map (fun o => { o with start := Function.update sw.idxMap sw.cOvl.history.length cSeq1.history.length o.start }))
    (hseqPh : Fin 4 → Fin 22)
    (hpcProd : ∀ r s q, cSeq2.pc (prod r s q) = seqProdPC r s q (st2.stP r s q))
    (hpcRing : ∀ r, cSeq2.pc (ring r) = seqRingPC r (hseqPh r))
    (hpcOther : ∀ a, (∀ r s q, a ≠ prod r s q) → (∀ r, a ≠ ring r) → cSeq2.pc a = none)
    (hphMatch : ∀ r, st2.stR r = ovlPhOfSeq (hseqPh r))
    (hseqPhMono : ∀ r, (sw.seqPh r).val ≤ (hseqPh r).val)
    (hseqPhNotJump : ∀ r (k : Fin 3),
      (2 * (k.val + 1) + 1 ≤ (hseqPh r).val → 2 * (k.val + 1) + 1 ≤ (sw.seqPh r).val) ∧
      (2 * (k.val + 1) + 2 ≤ (hseqPh r).val → 2 * (k.val + 1) + 2 ≤ (sw.seqPh r).val))
    (hnotPubOnEarly : ∀ (r : Fin 4) (k : Fin 3) (q : Bool),
      2 * (k.val + 1) + 2 ≤ (sw.seqPh r).val →
      occOvl ≠ .issued (prod r (segOf r ⟨k.val + 1, by omega⟩) q)
        (prodSetEmit r (segOf r ⟨k.val + 1, by omega⟩) q))
    (hnotWaitOnNew : ∀ r s q,
      occOvl = .issued (prod r s q) (prodSetEmit r s q) →
      ∀ j' < sw.cOvl.history.length,
        sw.cOvl.history[j']? ≠ some (.issued (ring r) (waitInEmit r s))) :
    ∃ sw', SimAt w vals init cSeq2 sw' := by
  let N := sw.cOvl.history.length
  let M := cSeq1.history.length
  let f' := Function.update sw.idxMap N M
  let tag' := Function.update sw.earlyTag N Bool.false
  have hpubMono : ∀ r s, pubDone sw.st r s → pubDone st2 r s := by
    intro r s hp
    obtain ⟨q, j, hj, _⟩ := sim.invOvl.histPubSet r s hp
    have hj2 : cOvl2.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) := by
      rw [hhistOvl, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
    obtain ⟨hw, h4⟩ := inv2.uniqPubSet j r s q hj2
    exact ⟨q, hw, h4⟩
  have hlenOvl : cOvl2.history.length = N + 1 := by rw [hhistOvl]; simp [N]
  have hlenSeq : cSeq2.history.length = M + 1 := by rw [hhistSeq]; simp [M]
  have hremapOld : ∀ occ, (∀ a t sI, occ = .delivered a t sI → sI < N) →
      remapOcc f' occ = remapOcc sw.idxMap occ := by
    intro occ hlt
    cases occ with
    | segment _ _ _ => rfl
    | issued _ _ => rfl
    | delivered a t sI =>
      have hs : sI < N := hlt a t sI rfl
      simp [remapOcc, f', Function.update_of_ne (Nat.ne_of_lt hs)]
  have hdelivLt : ∀ j' a t sI, j' < N + 1 → cOvl2.history[j']? = some (.delivered a t sI) → sI < N := by
    intro j' a t sI hj' hget
    have hall := inv2.histAllowed j' _ hget
    rcases hall with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ |
      ⟨_, _, _, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨r', h', sI', h⟩
    all_goals try cases h
    have hdel := inv2.uniqDeliv j' sI r' h' hget
    obtain ⟨hinitGet, _, _⟩ := inv2.histXferInit r' h' sI (Or.inr ⟨j', hdel⟩)
    have hlt := (List.getElem?_eq_some_iff.mp hinitGet).1
    rw [hlenOvl] at hlt
    by_contra hge
    have heq : sI = N := by omega
    subst heq
    rw [hhistOvl, List.getElem?_append_right (le_refl _)] at hinitGet
    simp [N] at hinitGet
    by_cases hjN : j' = N
    · subst hjN
      rw [hhistOvl, List.getElem?_append_right (le_refl _)] at hget
      simp [N] at hget
      rw [hinitGet] at hget; cases hget
    · have hjlt : j' < N := by omega
      rw [hhistOvl, List.getElem?_append_left hjlt] at hget
      have hdel0 := sim.invOvl.uniqDeliv j' N r' h' hget
      obtain ⟨hinit0, _, _⟩ := sim.invOvl.histXferInit r' h' N (Or.inr ⟨j', hdel0⟩)
      exact Nat.lt_irrefl N (List.getElem?_eq_some_iff.mp hinit0).1
  let sw' : SimWitness := {
    schedOvl := sw.schedOvl ++ [chOvl]
    cOvl := cOvl2
    st := st2
    seqPh := hseqPh
    idxMap := f'
    earlyTag := tag'
    earlyIdle := sw.earlyIdle
    earlyWait := sw.earlyWait
  }
  refine ⟨sw', {
    runOvl := run_append' sim.runOvl (.cons hstepOvl (.nil _))
    invOvl := inv2
    memEq := hmemEq
    pcProd := hpcProd
    pcRing := hpcRing
    pcOther := hpcOther
    phMatch := hphMatch
    earlyPub := fun r k hk => hpubMono _ _ (sim.earlyPub r k ((hseqPhNotJump r k).2 hk))
    earlyIdleHist := fun r k hk => by
      dsimp only [sw'] at hk ⊢
      obtain ⟨hlt, hget⟩ := sim.earlyIdleHist r k ((hseqPhNotJump r k).1 hk)
      exact ⟨by rw [hlenSeq]; dsimp only [M]; omega, by rw [hhistSeq, List.getElem?_append_left hlt]; exact hget⟩
    earlyWaitHist := fun r k hk => by
      dsimp only [sw'] at hk ⊢
      obtain ⟨hlt, hget⟩ := sim.earlyWaitHist r k ((hseqPhNotJump r k).2 hk)
      exact ⟨by rw [hlenSeq]; dsimp only [M]; omega, by rw [hhistSeq, List.getElem?_append_left hlt]; exact hget⟩
    earlyWaitAfterPub := fun r k hk q i' hi' hget => by
      have hk1 := (hseqPhNotJump r k).2 hk
      dsimp only [sw'] at hi' hget ⊢
      rw [hlenOvl] at hi'
      by_cases hiN : i' = N
      · subst hiN
        rw [hhistOvl, List.getElem?_append_right (le_refl _)] at hget
        simp [N] at hget
        exact (hnotPubOnEarly r k q hk1 hget).elim
      · have hilt : i' < N := by omega
        rw [hhistOvl, List.getElem?_append_left hilt] at hget
        simp only [f', Function.update_of_ne (Nat.ne_of_lt hilt)]
        exact sim.earlyWaitAfterPub r k hk1 q i' hilt hget
    earlyNotMapped := fun r k hk i' hi' => by
      dsimp only [sw'] at hk hi' ⊢
      have hk1 : (sw.seqPh r).val < 11 + 4 * k.val := Nat.lt_of_le_of_lt (hseqPhMono r) hk
      rw [hlenOvl] at hi'
      by_cases hiN : i' = N
      · subst hiN
        simp only [f', Function.update_self]
        exact ⟨fun h1 => Nat.ne_of_gt (sim.earlyIdleHist r k ((hseqPhNotJump r k).1 h1)).1,
               fun h2 => Nat.ne_of_gt (sim.earlyWaitHist r k ((hseqPhNotJump r k).2 h2)).1⟩
      · have hilt : i' < N := by omega
        simp only [f', Function.update_of_ne (Nat.ne_of_lt hilt)]
        exact ⟨fun h1 => (sim.earlyNotMapped r k hk1 i' hilt).1 ((hseqPhNotJump r k).1 h1),
               fun h2 => (sim.earlyNotMapped r k hk1 i' hilt).2 ((hseqPhNotJump r k).2 h2)⟩
    earlyIdleNeWait := fun r k hk => sim.earlyIdleNeWait r k ((hseqPhNotJump r k).2 hk)
    earlyIdleDisj := fun r1 r2 k1 k2 hne h1 h2 =>
      sim.earlyIdleDisj r1 r2 k1 k2 hne ((hseqPhNotJump r1 k1).1 h1) ((hseqPhNotJump r2 k2).1 h2)
    pendingEq := hpendingEq
    mapBound := fun i' hi' => by
      dsimp only [sw'] at hi' ⊢
      rw [hlenOvl] at hi'; rw [hlenSeq]
      by_cases hiN : i' = N
      · subst hiN; simp [f']
      · have hilt : i' < N := by omega
        simp only [f', Function.update_of_ne (Nat.ne_of_lt hilt)]
        exact Nat.lt_trans (sim.mapBound i' hilt) (Nat.lt_succ_self M)
    mapInj := fun i' j' hi' hj' heq => by
      dsimp only [sw'] at hi' hj' heq
      rw [hlenOvl] at hi' hj'
      by_cases hiN : i' = N <;> by_cases hjN : j' = N
      · rw [hiN, hjN]
      · subst hiN
        have hjlt : j' < N := by omega
        simp only [f', Function.update_self, Function.update_of_ne (Nat.ne_of_lt hjlt)] at heq
        exact absurd heq (Nat.ne_of_gt (sim.mapBound j' hjlt))
      · subst hjN
        have hilt : i' < N := by omega
        simp only [f', Function.update_self, Function.update_of_ne (Nat.ne_of_lt hilt)] at heq
        exact absurd heq (Nat.ne_of_lt (sim.mapBound i' hilt))
      · have hilt : i' < N := by omega
        have hjlt : j' < N := by omega
        simp only [f', Function.update_of_ne (Nat.ne_of_lt hilt),
          Function.update_of_ne (Nat.ne_of_lt hjlt)] at heq
        exact sim.mapInj i' j' hilt hjlt heq
    mapOcc := fun i' hi' occ' hget => by
      dsimp only [sw'] at hi' hget ⊢
      rw [hlenOvl] at hi'
      by_cases hiN : i' = N
      · subst hiN
        rw [hhistOvl, List.getElem?_append_right (le_refl _)] at hget
        simp [N] at hget; subst hget
        simp only [f', Function.update_self]
        rw [hhistSeq, List.getElem?_append_right (le_refl _)]
        simp only [M, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq, hoccRemap]
        exact (hremapOld occOvl (fun a t sI heq => hdelivLt N a t sI (by omega)
          (by rw [hhistOvl, List.getElem?_append_right (le_refl _)]; simp [N, heq]))).symm
      · have hilt : i' < N := by omega
        have hget0 : sw.cOvl.history[i']? = some occ' := by
          rw [hhistOvl, List.getElem?_append_left hilt] at hget; exact hget
        simp only [f', Function.update_of_ne (Nat.ne_of_lt hilt)]
        rw [hhistSeq, List.getElem?_append_left (sim.mapBound i' hilt)]
        rw [sim.mapOcc i' hilt occ' hget0, hremapOld occ' (fun a t sI heq =>
          hdelivLt i' a t sI (by omega) (by rw [heq] at hget; exact hget))]
    mapMonoNonEarly := fun i' j' hlt hj' htag => by
      dsimp only [sw'] at hj' htag ⊢
      rw [hlenOvl] at hj'
      by_cases hjN : j' = N
      · subst hjN
        have hilt : i' < N := by omega
        simp only [f', Function.update_self, Function.update_of_ne (Nat.ne_of_lt hilt)]
        exact sim.mapBound i' hilt
      · have hjlt : j' < N := by omega
        have hilt : i' < N := by omega
        simp only [tag', Function.update_of_ne (Nat.ne_of_lt hjlt)] at htag
        simp only [f', Function.update_of_ne (Nat.ne_of_lt hilt),
          Function.update_of_ne (Nat.ne_of_lt hjlt)]
        exact sim.mapMonoNonEarly i' j' hlt hjlt htag
    earlyKind := fun i' hi' htag => by
      dsimp only [sw'] at hi' htag ⊢
      rw [hlenOvl] at hi'
      by_cases hiN : i' = N
      · subst hiN; simp [tag'] at htag
      · have hilt : i' < N := by omega
        simp only [tag', Function.update_of_ne (Nat.ne_of_lt hilt)] at htag
        obtain ⟨r, hr⟩ := sim.earlyKind i' hilt htag
        refine ⟨r, ?_⟩
        rcases hr with hseg | ⟨k, hwait⟩
        · exact Or.inl (by rw [hhistOvl, List.getElem?_append_left hilt]; exact hseg)
        · exact Or.inr ⟨k, by rw [hhistOvl, List.getElem?_append_left hilt]; exact hwait⟩
    pubBeforeWait := fun i' j' r s q hi' hj' hpub hwait => by
      dsimp only [sw'] at hi' hj' hpub hwait ⊢
      rw [hlenOvl] at hi' hj'
      by_cases hiN : i' = N <;> by_cases hjN : j' = N
      · subst hiN; subst hjN; rw [hpub] at hwait
        simp only [Option.some.injEq, Occurrence.issued.injEq] at hwait
        exact (prod_ne_ring r s r q hwait.1).elim
      · subst hiN
        have hjlt : j' < N := by omega
        rw [hhistOvl, List.getElem?_append_right (le_refl _)] at hpub
        simp [N] at hpub
        rw [hhistOvl, List.getElem?_append_left hjlt] at hwait
        exact (hnotWaitOnNew r s q hpub j' hjlt hwait).elim
      · subst hjN
        have hilt : i' < N := by omega
        simp only [f', Function.update_self, Function.update_of_ne (Nat.ne_of_lt hilt)]
        exact sim.mapBound i' hilt
      · have hilt : i' < N := by omega
        have hjlt : j' < N := by omega
        rw [hhistOvl, List.getElem?_append_left hilt] at hpub
        rw [hhistOvl, List.getElem?_append_left hjlt] at hwait
        simp only [f', Function.update_of_ne (Nat.ne_of_lt hilt),
          Function.update_of_ne (Nat.ne_of_lt hjlt)]
        exact sim.pubBeforeWait i' j' r s q hilt hjlt hpub hwait
    seqHistAllowed := fun j occ hj => by
      by_cases hjlt : j < M
      · rw [hhistSeq, List.getElem?_append_left hjlt] at hj
        exact sim.seqHistAllowed j occ hj
      · have hjM : j = M := by
          have hlt := (List.getElem?_eq_some_iff.mp hj).1
          rw [hlenSeq] at hlt; omega
        subst hjM
        rw [hhistSeq, List.getElem?_append_right (le_refl _)] at hj
        simp [M] at hj; subst hj
        have hallOvl := inv2.histAllowed N occOvl
          (by rw [hhistOvl, List.getElem?_append_right (le_refl _)]; simp [N])
        rw [hoccRemap]
        exact allowed_remapOcc hallOvl
    seqHistSurj := fun j occ hj => by
      dsimp only [sw']
      by_cases hjlt : j < M
      · rw [hhistSeq, List.getElem?_append_left hjlt] at hj
        rcases sim.seqHistSurj j occ hj with ⟨i', hilt, htag, hmap⟩ | hEarly
        · left
          refine ⟨i', by rw [hlenOvl]; omega, ?_, ?_⟩
          · change Function.update sw.earlyTag N Bool.false i' = Bool.false
            rw [Function.update_of_ne (Nat.ne_of_lt hilt)]; exact htag
          · change Function.update sw.idxMap N M i' = j
            rw [Function.update_of_ne (Nat.ne_of_lt hilt)]; exact hmap
        · exact Or.inr hEarly
      · have hjM : j = M := by
          have hlt := (List.getElem?_eq_some_iff.mp hj).1
          rw [hlenSeq] at hlt; omega
        subst hjM
        left
        refine ⟨N, by rw [hlenOvl]; omega, by simp [tag'], by simp [f']⟩
    traceXferEq := fun t => by
      dsimp only [sw']
      have hEvEq : occSeq.event? = occOvl.event? := by rw [hoccRemap, remapOcc_event]
      have h1 := sim.traceXferEq t
      dsimp only [Machine.trace] at h1
      constructor
      · change ((cSeq2.history).filterMap Occurrence.event?).countP _ =
          ((cOvl2.history).filterMap Occurrence.event?).countP _
        rw [hhistSeq, hhistOvl, trace_countP_append_occ, trace_countP_append_occ, hEvEq, h1.1]
      · change ((cSeq2.history).filterMap Occurrence.event?).countP _ =
          ((cOvl2.history).filterMap Occurrence.event?).countP _
        rw [hhistSeq, hhistOvl, trace_countP_append_occ, trace_countP_append_occ, hEvEq, h1.2]
  }⟩

/-- Helper to update `pendingEq` when `cOvl.pending` is unchanged and `idxMap` is updated at `N`. -/
private theorem pending_map_update_fresh {w vals init cSeq sw}
    (sim : SimAt w vals init cSeq sw) (M : Nat) :
    cSeq.pending = sw.cOvl.pending.map
      (fun o => { o with start := Function.update sw.idxMap sw.cOvl.history.length M o.start }) := by
  rw [sim.pendingEq]
  apply List.map_congr_left; intro o ho
  obtain ⟨r', h', sI, hinf, rfl⟩ := (sim.invOvl.pendingMem o).mp ho
  obtain ⟨hinitGet, _, _⟩ := sim.invOvl.histXferInit r' h' sI (Or.inl hinf)
  simp [Function.update_of_ne (Nat.ne_of_lt (List.getElem?_eq_some_iff.mp hinitGet).1)]

/-- Single-step preservation of `SimAt` under any `step (seqLaunch w vals) cSeq1 ch cSeq2`. -/
theorem sim_step {w vals init cSeq1 ch cSeq2 sw}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (sim : SimAt w vals init cSeq1 sw)
    (stp : step (seqLaunch w vals) cSeq1 ch cSeq2) :
    ∃ sw', SimAt w vals init cSeq2 sw' := by
  cases stp with
  | @segment a pc seg mem atPC code owner access success =>
    cases hp : prodLookup a with
    | some u =>
      rcases u with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      have hpcP := sim.pcProd r s q; rw [atPC] at hpcP
      have hpcOvl := sim.invOvl.pcProd r s q
      generalize hstP : sw.st.stP r s q = p0 at hpcP hpcOvl
      -- Unified producer segment handler for phases 0, 2, 4
      have hProdSegStep : ∀ (pcOvl : PC) (nextPh : Fin 6),
          sw.cOvl.pc (prod r s q) = some (.ready pcOvl) →
          ((RingHandoff.launch w vals).program (prod r s q)).segment pcOvl = seg →
          (((seqLaunch w vals).program (prod r s q)).next pc cSeq1.mem).cursor = seqProdPC r s q nextPh →
          (((RingHandoff.launch w vals).program (prod r s q)).next pcOvl sw.cOvl.mem).cursor = prodPC r s q nextPh →
          ∃ sw', SimAt w vals init
            { cSeq1 with
              mem := mem
              history := cSeq1.history ++ [.segment (prod r s q) (seg.reads cSeq1.mem) (seg.writes cSeq1.mem)]
              pc := Function.update cSeq1.pc (prod r s q) (((seqLaunch w vals).program (prod r s q)).next pc cSeq1.mem).cursor } sw' := by
        intro pcOvl nextPh hpcOvl' hsegOvl hnextSeq hnextOvl
        have hstepOvl : step (RingHandoff.launch w vals) sw.cOvl (.agent (prod r s q))
            { sw.cOvl with
              mem := mem
              history := sw.cOvl.history ++ [.segment (prod r s q) (seg.reads sw.cOvl.mem) (seg.writes sw.cOvl.mem)]
              pc := Function.update sw.cOvl.pc (prod r s q) (((RingHandoff.launch w vals).program (prod r s q)).next pcOvl sw.cOvl.mem).cursor } := by
          apply step.segment hpcOvl' hsegOvl.symm owner
          · intro p hpMem
            rw [← sim.memEq] at hpMem
            have ⟨hacc, hnf⟩ := access p hpMem
            exact ⟨hacc, fun h => hnf ((sim.inFlight_iff p).mpr h)⟩
          · rw [← sim.memEq]; exact success
        obtain ⟨st2, inv2⟩ := inv_step sim.invOvl hstepOvl
        have hstPOther : ∀ r' s' q', (r', s', q') ≠ (r, s, q) → st2.stP r' s' q' = sw.st.stP r' s' q' := by
          intro r' s' q' hne
          have hneA : prod r' s' q' ≠ prod r s q := fun h => by
            obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; exact hne rfl
          have h1 := inv2.pcProd r' s' q'; have h2 := sim.invOvl.pcProd r' s' q'
          simp [Function.update_of_ne hneA] at h1; exact prodPC_inj' (h1.symm.trans h2)
        have hstPSelf : st2.stP r s q = nextPh := by
          have h1 := inv2.pcProd r s q
          simp only [Function.update_self, hnextOvl] at h1
          exact prodPC_inj' h1.symm
        have hstREq : ∀ r', st2.stR r' = sw.st.stR r' := by
          intro r'
          have h1 := inv2.pcRing r'; have h2 := sim.invOvl.pcRing r'
          simp [Function.update_of_ne (prod_ne_ring r s r' q).symm] at h1
          exact ringPC_inj' (h1.symm.trans h2)
        refine sim_extend_one sim hstepOvl inv2 rfl rfl (by simp [sim.memEq, remapOcc]) rfl
          (pending_map_update_fresh sim cSeq1.history.length) sw.seqPh ?_ ?_ ?_ ?_
          (fun _ => le_refl _) (fun _ _ => ⟨id, id⟩)
          (fun _ _ _ _ h => by cases h) (fun _ _ _ h => by cases h)
        · intro r' s' q'
          by_cases heq : (r', s', q') = (r, s, q)
          · obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj heq
            simp [Function.update_self, hnextSeq, hstPSelf]
          · have hneA : prod r' s' q' ≠ prod r s q := fun h => by
              obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; exact heq rfl
            simp [Function.update_of_ne hneA, sim.pcProd r' s' q', hstPOther r' s' q' heq]
        · intro r'
          have hne : ring r' ≠ prod r s q := (prod_ne_ring r s r' q).symm
          simp [Function.update_of_ne hne, sim.pcRing r']
        · intro a' hP hR; simp [Function.update_of_ne (hP r s q), sim.pcOther a' hP hR]
        · intro r'; rw [hstREq r', sim.phMatch r']
      fin_cases p0 <;> dsimp at hstP <;> simp [seqProdPC] at hpcP
      · subst hpcP
        exact hProdSegStep .prodStore ⟨1, by decide⟩ hpcOvl
          (by rw [code, seqLaunch_prog_prod, launch_prog_prod]; rfl)
          (by simp [seqLaunch_prog_prod, seqProdProg, Next.cursor, seqProdPC])
          (by simp [launch_prog_prod, prodProg, Next.cursor, prodPC])
      · subst hpcP
        exact hProdSegStep .prodSet ⟨3, by decide⟩ hpcOvl
          (by rw [code, seqLaunch_prog_prod, launch_prog_prod]; rfl)
          (by simp [seqLaunch_prog_prod, seqProdProg, Next.cursor, seqProdPC])
          (by simp [launch_prog_prod, prodProg, Next.cursor, prodPC])
      · subst hpcP
        exact hProdSegStep .prodStop ⟨5, by decide⟩ hpcOvl
          (by rw [code, seqLaunch_prog_prod, launch_prog_prod]; rfl)
          (by simp [seqLaunch_prog_prod, seqProdProg, Next.cursor, seqProdPC])
          (by simp [launch_prog_prod, prodProg, Next.cursor, prodPC])
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        have hpcR := sim.pcRing r; rw [atPC] at hpcR
        have hpcOvl := sim.invOvl.pcRing r; rw [sim.phMatch r] at hpcOvl
        generalize hph : sw.seqPh r = p0 at hpcR hpcOvl
        -- Early idleSeg phases 2, 4, 6 (0 steps in `cOvl`)
        have hEarlyIdleStep : ∀ (k : Fin 3) (hval : p0.val = 2 * (k.val + 1))
            (hpcEq : pc = .seqWaitIn ⟨k.val + 1, by omega⟩), ∃ sw', SimAt w vals init
              { cSeq1 with
                mem := mem
                history := cSeq1.history ++ [.segment (ring r) (seg.reads cSeq1.mem) (seg.writes cSeq1.mem)]
                pc := Function.update cSeq1.pc (ring r) (((seqLaunch w vals).program (ring r)).next pc cSeq1.mem).cursor } sw' := by
          intro k hval hpcEq; subst hpcEq
          have hsegEq : seg = idleSeg (ring r) := by rw [code, seqLaunch_prog_ring]; rfl
          have hmemId : mem = cSeq1.mem := by rw [hsegEq] at success; exact (Option.some.inj success).symm
          have hreads : seg.reads cSeq1.mem = ∅ := by rw [hsegEq]; rfl
          have hwrites : seg.writes cSeq1.mem = ∅ := by rw [hsegEq]; rfl
          let M := cSeq1.history.length
          let seqPh' := Function.update sw.seqPh r ⟨p0.val + 1, by omega⟩
          let earlyIdle' := fun r' k' => if r' = r ∧ k' = k then M else sw.earlyIdle r' k'
          let sw' : SimWitness := { sw with seqPh := seqPh', earlyIdle := earlyIdle' }
          refine ⟨sw', {
            runOvl := sim.runOvl
            invOvl := sim.invOvl
            memEq := hmemId.trans sim.memEq
            pcProd := fun r' s' q' => by
              simp [Function.update_of_ne (prod_ne_ring r' s' r q'), sim.pcProd r' s' q', sw']
            pcRing := fun r' => by
              dsimp only [sw']
              by_cases hr' : r' = r
              · subst hr'
                simp only [Function.update_self, seqPh', seqLaunch_prog_ring]
                fin_cases k <;> simp [hval, seqRingProg, Next.cursor, seqRingPC]
              · simp [Function.update_of_ne (fun h => hr' (ring_inj h)),
                  Function.update_of_ne hr', seqPh', sim.pcRing r']
            pcOther := fun a' hP hR => by
              simp [Function.update_of_ne (hR r), sim.pcOther a' hP hR]
            phMatch := fun r' => by
              dsimp only [sw']
              by_cases hr' : r' = r
              · subst r'; rw [sim.phMatch r, hph]
                simp only [seqPh', Function.update_self]
                fin_cases k <;> fin_cases p0 <;> simp at hval ⊢ <;> rfl
              · simp [seqPh', Function.update_of_ne hr', sim.phMatch r']
            earlyPub := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              by_cases hr' : r' = r
              · subst r'; simp only [seqPh', Function.update_self] at hk'
                exact sim.earlyPub r k' (by rw [hph]; omega)
              · simp only [seqPh', Function.update_of_ne hr'] at hk'
                exact sim.earlyPub r' k' hk'
            earlyIdleHist := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              by_cases hmatch : r' = r ∧ k' = k
              · obtain ⟨rfl, rfl⟩ := hmatch
                simp only [earlyIdle', and_self, ↓reduceIte, hreads, hwrites]
                exact ⟨by simp [M], by simp [M]⟩
              · simp only [earlyIdle', hmatch, ↓reduceIte]
                have hk1 : 2 * (k'.val + 1) + 1 ≤ (sw.seqPh r').val := by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [seqPh', Function.update_self] at hk'
                    have hkne : k'.val ≠ k.val := fun h => hmatch ⟨rfl, Fin.ext h⟩
                    rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
                obtain ⟨hlt, hget⟩ := sim.earlyIdleHist r' k' hk1
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
            earlyWaitHist := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              obtain ⟨hlt, hget⟩ := sim.earlyWaitHist r' k' hk1
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
            earlyWaitAfterPub := fun r' k' hk' q i' hi' hget => by
              dsimp only [sw'] at hk' hi' hget ⊢
              have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              exact sim.earlyWaitAfterPub r' k' hk1 q i' hi' hget
            earlyNotMapped := fun r' k' hk' i' hi' => by
              dsimp only [sw'] at hk' hi' ⊢
              have hkLt : (sw.seqPh r').val < 11 + 4 * k'.val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              constructor
              · intro h1
                by_cases hmatch : r' = r ∧ k' = k
                · obtain ⟨rfl, rfl⟩ := hmatch
                  simp only [earlyIdle', and_self, ↓reduceIte]
                  exact Nat.ne_of_lt (sim.mapBound i' hi')
                · simp only [earlyIdle', hmatch, ↓reduceIte]
                  have h1' : 2 * (k'.val + 1) + 1 ≤ (sw.seqPh r').val := by
                    by_cases hr' : r' = r
                    · subst hr'; simp only [seqPh', Function.update_self] at h1
                      have hkne : k'.val ≠ k.val := fun h => hmatch ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr'] at h1; exact h1
                  exact (sim.earlyNotMapped r' k' hkLt i' hi').1 h1'
              · intro h2
                have h2' : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [seqPh', Function.update_self] at h2; rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr'] at h2; exact h2
                exact (sim.earlyNotMapped r' k' hkLt i' hi').2 h2'
            earlyIdleNeWait := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              have hne : ¬ (r' = r ∧ k' = k) := by
                rintro ⟨rfl, rfl⟩; rw [hph] at hk1; omega
              simp only [earlyIdle', hne, ↓reduceIte]
              exact sim.earlyIdleNeWait r' k' hk1
            earlyIdleDisj := fun r1 r2 k1 k2 hne h1 h2 => by
              dsimp only [sw'] at h1 h2 ⊢
              by_cases hm1 : r1 = r ∧ k1 = k
              · have hm2 : ¬ (r2 = r ∧ k2 = k) := by
                  rintro ⟨rfl, rfl⟩; exact hne (Prod.ext hm1.1 hm1.2)
                simp only [earlyIdle', hm1, hm2, ↓reduceIte]
                have h2' : 2 * (k2.val + 1) + 1 ≤ (sw.seqPh r2).val := by
                  by_cases hr2 : r2 = r
                  · subst hr2; simp only [seqPh', Function.update_self] at h2
                    have hkne : k2.val ≠ k.val := fun h => hm2 ⟨rfl, Fin.ext h⟩
                    rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr2] at h2; exact h2
                exact Nat.ne_of_gt (sim.earlyIdleHist r2 k2 h2').1
              · by_cases hm2 : r2 = r ∧ k2 = k
                · simp only [earlyIdle', hm1, hm2, ↓reduceIte]
                  have h1' : 2 * (k1.val + 1) + 1 ≤ (sw.seqPh r1).val := by
                    by_cases hr1 : r1 = r
                    · subst hr1; simp only [seqPh', Function.update_self] at h1
                      have hkne : k1.val ≠ k.val := fun h => hm1 ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr1] at h1; exact h1
                  exact Nat.ne_of_lt (sim.earlyIdleHist r1 k1 h1').1
                · simp only [earlyIdle', hm1, hm2, ↓reduceIte]
                  have h1' : 2 * (k1.val + 1) + 1 ≤ (sw.seqPh r1).val := by
                    by_cases hr1 : r1 = r
                    · subst hr1; simp only [seqPh', Function.update_self] at h1
                      have hkne : k1.val ≠ k.val := fun h => hm1 ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr1] at h1; exact h1
                  have h2' : 2 * (k2.val + 1) + 1 ≤ (sw.seqPh r2).val := by
                    by_cases hr2 : r2 = r
                    · subst hr2; simp only [seqPh', Function.update_self] at h2
                      have hkne : k2.val ≠ k.val := fun h => hm2 ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr2] at h2; exact h2
                  exact sim.earlyIdleDisj r1 r2 k1 k2 hne h1' h2'
            pendingEq := sim.pendingEq
            mapBound := fun i' hi' => by dsimp only [sw'] at hi' ⊢; simp; have := sim.mapBound i' hi'; omega
            mapInj := sim.mapInj
            mapOcc := fun i' hi' occ' hget => by
              rw [List.getElem?_append_left (sim.mapBound i' hi')]
              exact sim.mapOcc i' hi' occ' hget
            mapMonoNonEarly := sim.mapMonoNonEarly
            earlyKind := sim.earlyKind
            pubBeforeWait := sim.pubBeforeWait
            seqHistAllowed := fun j occ hj => by
              by_cases hjlt : j < M
              · rw [List.getElem?_append_left hjlt] at hj; exact sim.seqHistAllowed j occ hj
              · have hjM : j = M := by
                  have hlt := (List.getElem?_eq_some_iff.mp hj).1
                  simp only [List.length_append, List.length_singleton] at hlt
                  dsimp only [M] at hjlt ⊢; omega
                subst hjM; simp [M, hreads, hwrites] at hj; subst hj
                exact allowed_ringIdle r
            seqHistSurj := fun j occ hj => by
              by_cases hjlt : j < M
              · rw [List.getElem?_append_left hjlt] at hj; exact sim.seqHistSurj j occ hj
              · have hjM : j = M := by
                  have hlt := (List.getElem?_eq_some_iff.mp hj).1
                  simp only [List.length_append, List.length_singleton] at hlt
                  dsimp only [M] at hjlt ⊢; omega
                subst hjM; simp [M, hreads, hwrites] at hj; subst hj
                exact Or.inr ⟨r, Or.inl rfl⟩
            traceXferEq := fun t => by
              have h1 := sim.traceXferEq t; dsimp only [Machine.trace] at h1
              constructor
              · change ((cSeq1.history ++ [_]).filterMap Occurrence.event?).countP _ = _
                rw [trace_countP_append_occ]; simpa [Occurrence.event?] using h1.1
              · change ((cSeq1.history ++ [_]).filterMap Occurrence.event?).countP _ = _
                rw [trace_countP_append_occ]; simpa [Occurrence.event?] using h1.2
          }⟩
        -- 1-to-1 ring segment steps (phases 0, 8, 12, 16, 20)
        have hOneToOneRingSeg : ∀ (pcOvl : PC) (nextSeqPh : Fin 22) (nextOvlPh : Fin 22),
            cSeq1.pc (ring r) = some (.ready pc) →
            sw.cOvl.pc (ring r) = some (.ready pcOvl) →
            ((RingHandoff.launch w vals).program (ring r)).segment pcOvl = seg →
            (((seqLaunch w vals).program (ring r)).next pc cSeq1.mem).cursor = seqRingPC r nextSeqPh →
            (((RingHandoff.launch w vals).program (ring r)).next pcOvl sw.cOvl.mem).cursor = ringPC r nextOvlPh →
            ovlPhOfSeq nextSeqPh = nextOvlPh →
            p0.val ≤ nextSeqPh.val →
            (∀ k : Fin 3,
              (2 * (k.val + 1) + 1 ≤ nextSeqPh.val → 2 * (k.val + 1) + 1 ≤ p0.val) ∧
              (2 * (k.val + 1) + 2 ≤ nextSeqPh.val → 2 * (k.val + 1) + 2 ≤ p0.val)) →
            ∃ sw', SimAt w vals init
              { cSeq1 with
                mem := mem
                history := cSeq1.history ++ [.segment (ring r) (seg.reads cSeq1.mem) (seg.writes cSeq1.mem)]
                pc := Function.update cSeq1.pc (ring r) (((seqLaunch w vals).program (ring r)).next pc cSeq1.mem).cursor } sw' := by
          intro pcOvl nextSeqPh nextOvlPh _ hpcOvl' hsegOvl hnextSeq hnextOvl hphEq hle hnoj
          have hstepOvl : step (RingHandoff.launch w vals) sw.cOvl (.agent (ring r))
              { sw.cOvl with
                mem := mem
                history := sw.cOvl.history ++ [.segment (ring r) (seg.reads sw.cOvl.mem) (seg.writes sw.cOvl.mem)]
                pc := Function.update sw.cOvl.pc (ring r) (((RingHandoff.launch w vals).program (ring r)).next pcOvl sw.cOvl.mem).cursor } := by
            apply step.segment hpcOvl' hsegOvl.symm owner
            · intro p hpMem
              rw [← sim.memEq] at hpMem
              have ⟨hacc, hnf⟩ := access p hpMem
              exact ⟨hacc, fun h => hnf ((sim.inFlight_iff p).mpr h)⟩
            · rw [← sim.memEq]; exact success
          obtain ⟨st2, inv2⟩ := inv_step sim.invOvl hstepOvl
          have hstPEq : ∀ r' s' q', st2.stP r' s' q' = sw.st.stP r' s' q' := by
            intro r' s' q'
            have h1 := inv2.pcProd r' s' q'; have h2 := sim.invOvl.pcProd r' s' q'
            simp [Function.update_of_ne (prod_ne_ring r' s' r q')] at h1
            exact prodPC_inj' (h1.symm.trans h2)
          have hstROther : ∀ r', r' ≠ r → st2.stR r' = sw.st.stR r' := by
            intro r' hne
            have h1 := inv2.pcRing r'; have h2 := sim.invOvl.pcRing r'
            simp [Function.update_of_ne (fun h => hne (ring_inj h))] at h1
            exact ringPC_inj' (h1.symm.trans h2)
          have hstRSelf : st2.stR r = nextOvlPh := by
            have h1 := inv2.pcRing r; simp only [Function.update_self, hnextOvl] at h1
            exact ringPC_inj' h1.symm
          let seqPh' := Function.update sw.seqPh r nextSeqPh
          refine sim_extend_one sim hstepOvl inv2 rfl rfl (by simp [sim.memEq, remapOcc]) rfl
            (pending_map_update_fresh sim cSeq1.history.length) seqPh' ?_ ?_ ?_ ?_
            (fun r' => by
              by_cases hr' : r' = r
              · subst hr'; dsimp only [seqPh']; rw [Function.update_self, hph]; exact hle
              · dsimp only [seqPh']; rw [Function.update_of_ne hr'])
            (fun r' k => by
              by_cases hr' : r' = r
              · subst hr'; dsimp only [seqPh']; rw [Function.update_self, hph]; exact hnoj k
              · dsimp only [seqPh']; rw [Function.update_of_ne hr']; exact ⟨id, id⟩)
            (fun _ _ _ _ h => by cases h) (fun _ _ _ h => by cases h)
          · intro r' s' q'
            simp [Function.update_of_ne (prod_ne_ring r' s' r q'), sim.pcProd r' s' q', hstPEq r' s' q']
          · intro r'
            by_cases hr' : r' = r
            · subst hr'; simp [seqPh', Function.update_self, hnextSeq]
            · simp [seqPh', Function.update_of_ne hr', Function.update_of_ne (fun h => hr' (ring_inj h)), sim.pcRing r']
          · intro a' hP hR; simp [Function.update_of_ne (hR r), sim.pcOther a' hP hR]
          · intro r'
            by_cases hr' : r' = r
            · subst hr'; simp [seqPh', hstRSelf, hphEq]
            · simp [seqPh', Function.update_of_ne hr', hstROther r' hr', sim.phMatch r']
        -- Replay-waitIn + waitRed idleSeg phases 10, 14, 18 (3 steps in `cOvl`)
        have hReplayWaitStep : ∀ (k : Fin 3) (hval : p0.val = 10 + 4 * k.val)
            (hpcEq : pc = .seqWaitRed k), ∃ sw', SimAt w vals init
              { cSeq1 with
                mem := mem
                history := cSeq1.history ++ [.segment (ring r) (seg.reads cSeq1.mem) (seg.writes cSeq1.mem)]
                pc := Function.update cSeq1.pc (ring r) (((seqLaunch w vals).program (ring r)).next pc cSeq1.mem).cursor } sw' := by
          intro k hval hpcEq; subst hpcEq
          have hsegEq : seg = idleSeg (ring r) := by rw [code, seqLaunch_prog_ring]; rfl
          have hmemId : mem = cSeq1.mem := by rw [hsegEq] at success; exact (Option.some.inj success).symm
          have hreads : seg.reads cSeq1.mem = ∅ := by rw [hsegEq]; rfl
          have hwrites : seg.writes cSeq1.mem = ∅ := by rw [hsegEq]; rfl
          have hkPub : pubDone sw.st r (segOf r ⟨k.val + 1, by omega⟩) :=
            sim.earlyPub r k (by rw [hph]; omega)
          have hflag1 : sw.cOvl.mem.cell (inFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 1 := by
            rw [sim.invOvl.inFlagCell, inFlagVal_eq_one_iff.mpr hkPub]
          have hpcOvlReady : sw.cOvl.pc (ring r) = some (.ready (.ringWaitIn ⟨k.val + 1, by omega⟩)) := by
            fin_cases k <;> fin_cases p0 <;> simp [ovlPhOfSeq, ringPC] at hval hpcOvl ⊢ <;> exact hpcOvl
          -- Step O1 in cOvl: idleSeg at `.ringWaitIn (k+1)`
          let cOvl1 : Config PC := { sw.cOvl with
            history := sw.cOvl.history ++ [.segment (ring r) ∅ ∅]
            pc := Function.update sw.cOvl.pc (ring r)
              (some (.waiting (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringWaitRed k))) }
          have hstp1 : step (RingHandoff.launch w vals) sw.cOvl (.agent (ring r)) cOvl1 := by
            have hnext1 : (((RingHandoff.launch w vals).program (ring r)).next
                (.ringWaitIn ⟨k.val + 1, by omega⟩) sw.cOvl.mem).cursor =
                some (.waiting (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringWaitRed k)) := by
              fin_cases k <;> simp [launch_prog_ring, ringProg, Next.cursor]
            dsimp only [cOvl1]
            rw [← hnext1]
            exact step.segment (seg := idleSeg (ring r)) hpcOvlReady (by rw [launch_prog_ring]; rfl) rfl
              (fun _ hp => by simp [idleSeg] at hp) rfl
          obtain ⟨st1, inv1⟩ := inv_step sim.invOvl hstp1
          -- Step O2 in cOvl: fire `waitInEmit r (segOf r (k+1))`
          let cOvl2 : Config PC := { cOvl1 with
            history := cOvl1.history ++ [.issued (ring r) (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩))]
            pc := Function.update cOvl1.pc (ring r) (some (.ready (.ringWaitRed k))) }
          have hnotInF1 : ¬ InFlight cOvl1.trace (inFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) :=
            not_inFlight_of_xfer inv1 (fun _ _ _ _ hm => by
              simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with h1 | h1 <;> exact redAddr_ne_inFlagAddr _ _ _ _ _ h1.symm)
          have hstp2 : step (RingHandoff.launch w vals) cOvl1 (.agent (ring r)) cOvl2 := by
            have hpc1 : cOvl1.pc (ring r) =
                some (.waiting (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringWaitRed k)) := by
              simp [cOvl1]
            exact step.fire hpc1
              (fun x hx => by simp at hx; subst hx; exact agent_within_self' _)
              (.cons
                (fun _ _ _ hm => by
                  simp [waitInEmit, Event.accesses] at hm
                  obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local' _ _ rfl)
                (fun _ _ _ hm => by
                  simp [waitInEmit, Event.accesses] at hm
                  obtain ⟨_, rfl, _⟩ := hm; exact hnotInF1)
                (by simp [PendingFence, waitInEmit])
                (Fire.wait (ring r) (.word (inFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) .eq 1
                  (.atomic .gpu .acquire) 1 (by simp [cOvl1, Machine.count?, hflag1]) (by simp [Cmp.holds]))
                (.nil _))
          obtain ⟨st2, inv2⟩ := inv_step inv1 hstp2
          -- Step O3 in cOvl: idleSeg at `.ringWaitRed k`
          let cOvl3 : Config PC := { cOvl2 with
            history := cOvl2.history ++ [.segment (ring r) ∅ ∅]
            pc := Function.update cOvl2.pc (ring r)
              (some (.waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringRunK21 k))) }
          have hstp3 : step (RingHandoff.launch w vals) cOvl2 (.agent (ring r)) cOvl3 := by
            have hnext3 : (((RingHandoff.launch w vals).program (ring r)).next
                (.ringWaitRed k) cOvl2.mem).cursor =
                some (.waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringRunK21 k)) := by
              simp [launch_prog_ring, ringProg, Next.cursor]
            dsimp only [cOvl3]
            rw [← hnext3]
            exact step.segment (seg := idleSeg (ring r)) (by simp [cOvl2]) (by rw [launch_prog_ring]; rfl) rfl
              (fun _ hp => by simp [idleSeg] at hp) rfl
          obtain ⟨st3, inv3⟩ := inv_step inv2 hstp3
          have hstPEq : ∀ r' s' q', st3.stP r' s' q' = sw.st.stP r' s' q' := by
            intro r' s' q'
            have h1 := inv3.pcProd r' s' q'; have h2 := sim.invOvl.pcProd r' s' q'
            simp [cOvl3, cOvl2, cOvl1, Function.update_of_ne (prod_ne_ring r' s' r q')] at h1
            exact prodPC_inj' (h1.symm.trans h2)
          have hstROther : ∀ r', r' ≠ r → st3.stR r' = sw.st.stR r' := by
            intro r' hne
            have h1 := inv3.pcRing r'; have h2 := sim.invOvl.pcRing r'
            simp [cOvl3, cOvl2, cOvl1, Function.update_of_ne (fun h => hne (ring_inj h))] at h1
            exact ringPC_inj' (h1.symm.trans h2)
          have hstRSelf : st3.stR r = ovlPhOfSeq ⟨p0.val + 1, by omega⟩ := by
            have h1 := inv3.pcRing r; simp only [cOvl3, Function.update_self] at h1
            have hgoal : ringPC r (ovlPhOfSeq ⟨p0.val + 1, by omega⟩) =
                some (.waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringRunK21 k)) := by
              fin_cases k <;> fin_cases p0 <;> simp at hval ⊢ <;> rfl
            exact ringPC_inj' (h1.symm.trans hgoal.symm)
          have hpubMono3 : ∀ r' s', pubDone sw.st r' s' → pubDone st3 r' s' := by
            intro r' s' hp
            obtain ⟨q', j, hj, _⟩ := sim.invOvl.histPubSet r' s' hp
            have hj3 : cOvl3.history[j]? = some (.issued (prod r' s' q') (prodSetEmit r' s' q')) := by
              have hlt := (List.getElem?_eq_some_iff.mp hj).1
              simp only [cOvl3, cOvl2, cOvl1, List.append_assoc]
              rw [List.getElem?_append_left hlt]; exact hj
            obtain ⟨hw, h4⟩ := inv3.uniqPubSet j r' s' q' hj3
            exact ⟨q', hw, h4⟩
          let N := sw.cOvl.history.length
          let M := cSeq1.history.length
          let eI := sw.earlyIdle r k
          let eW := sw.earlyWait r k
          have heIH := sim.earlyIdleHist r k (by rw [hph]; omega)
          have heWH := sim.earlyWaitHist r k (by rw [hph]; omega)
          have heIltW : eI < eW := sim.earlyIdleNeWait r k (by rw [hph]; omega)
          have heNotMap := sim.earlyNotMapped r k (by rw [hph]; omega)
          let f' : Nat → Nat :=
            Function.update (Function.update (Function.update sw.idxMap N eI) (N + 1) eW) (N + 2) M
          let tag' : Nat → Bool :=
            Function.update (Function.update (Function.update sw.earlyTag N Bool.true) (N + 1) Bool.true) (N + 2) Bool.false
          let seqPh' := Function.update sw.seqPh r ⟨p0.val + 1, by omega⟩
          have hcOvl3Hist : cOvl3.history = sw.cOvl.history ++
              [.segment (ring r) ∅ ∅, .issued (ring r) (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)), .segment (ring r) ∅ ∅] := by
            simp [cOvl3, cOvl2, cOvl1, List.append_assoc]
          have hlen3 : cOvl3.history.length = N + 3 := by rw [hcOvl3Hist]; simp [N]
          have hremapOld : ∀ i' < N, ∀ occ', sw.cOvl.history[i']? = some occ' →
              remapOcc f' occ' = remapOcc sw.idxMap occ' := by
            intro i' hi' occ' hget
            cases occ' with
            | segment _ _ _ => rfl
            | issued _ _ => rfl
            | delivered a' t' sI' =>
              have hall := sim.invOvl.histAllowed i' _ hget
              rcases hall with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ |
                ⟨_, _, _, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨r', h', _, h⟩
              all_goals try cases h
              have hdel := sim.invOvl.uniqDeliv i' sI' r' h' hget
              obtain ⟨hinitGet, _, _⟩ := sim.invOvl.histXferInit r' h' sI' (Or.inr ⟨i', hdel⟩)
              have hsLt : sI' < N := (List.getElem?_eq_some_iff.mp hinitGet).1
              simp [remapOcc, f', Function.update_of_ne (show sI' ≠ N + 2 by omega),
                Function.update_of_ne (show sI' ≠ N + 1 by omega),
                Function.update_of_ne (show sI' ≠ N by omega)]
          have hfLt : ∀ i' < N, f' i' = sw.idxMap i' := fun i' hi' => by
            simp [f', Function.update_of_ne (show i' ≠ N + 2 by omega),
              Function.update_of_ne (show i' ≠ N + 1 by omega),
              Function.update_of_ne (show i' ≠ N by omega)]
          have htagLt : ∀ i' < N, tag' i' = sw.earlyTag i' := fun i' hi' => by
            simp [tag', Function.update_of_ne (show i' ≠ N + 2 by omega),
              Function.update_of_ne (show i' ≠ N + 1 by omega),
              Function.update_of_ne (show i' ≠ N by omega)]
          have hfN : f' N = eI := by
            simp [f', Function.update_of_ne (show N ≠ N + 2 by omega),
              Function.update_of_ne (show N ≠ N + 1 by omega)]
          have hfN1 : f' (N + 1) = eW := by
            simp [f', Function.update_of_ne (show N + 1 ≠ N + 2 by omega)]
          have hfN2 : f' (N + 2) = M := by simp [f']
          have htagN : tag' N = Bool.true := by
            simp [tag', Function.update_of_ne (show N ≠ N + 2 by omega),
              Function.update_of_ne (show N ≠ N + 1 by omega)]
          have htagN1 : tag' (N + 1) = Bool.true := by
            simp [tag', Function.update_of_ne (show N + 1 ≠ N + 2 by omega)]
          have htagN2 : tag' (N + 2) = Bool.false := by simp [tag']
          let sw' : SimWitness := {
            schedOvl := sw.schedOvl ++ [.agent (ring r), .agent (ring r), .agent (ring r)]
            cOvl := cOvl3
            st := st3
            seqPh := seqPh'
            idxMap := f'
            earlyTag := tag'
            earlyIdle := sw.earlyIdle
            earlyWait := sw.earlyWait
          }
          refine ⟨sw', {
            runOvl := run_append' sim.runOvl (.cons hstp1 (.cons hstp2 (.cons hstp3 (.nil _))))
            invOvl := inv3
            memEq := hmemId.trans sim.memEq
            pcProd := fun r' s' q' => by
              simp [Function.update_of_ne (prod_ne_ring r' s' r q'), sim.pcProd r' s' q', hstPEq r' s' q', sw']
            pcRing := fun r' => by
              dsimp only [sw']
              by_cases hr' : r' = r
              · subst hr'
                simp only [Function.update_self, seqPh', seqLaunch_prog_ring]
                fin_cases k <;> fin_cases p0 <;> simp at hval ⊢ <;> rfl
              · simp [Function.update_of_ne (fun h => hr' (ring_inj h)),
                  Function.update_of_ne hr', seqPh', sim.pcRing r']
            pcOther := fun a' hP hR => by
              simp [Function.update_of_ne (hR r), sim.pcOther a' hP hR]
            phMatch := fun r' => by
              dsimp only [sw']
              by_cases hr' : r' = r
              · subst hr'; simp [seqPh', hstRSelf]
              · simp [seqPh', Function.update_of_ne hr', hstROther r' hr', sim.phMatch r']
            earlyPub := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              exact hpubMono3 _ _ (sim.earlyPub r' k' hk1)
            earlyIdleHist := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              have hk1 : 2 * (k'.val + 1) + 1 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              obtain ⟨hlt, hget⟩ := sim.earlyIdleHist r' k' hk1
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
            earlyWaitHist := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              obtain ⟨hlt, hget⟩ := sim.earlyWaitHist r' k' hk1
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
            earlyWaitAfterPub := fun r' k' hk' q i' hi' hget => by
              dsimp only [sw'] at hk' hi' hget ⊢
              have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              rw [hlen3] at hi'
              have hilt : i' < N := by
                by_contra hge
                rw [hcOvl3Hist, List.getElem?_append_right (Nat.le_of_not_lt hge)] at hget
                have hd : i' - N = 0 ∨ i' - N = 1 ∨ i' - N = 2 := by omega
                rcases hd with h0 | h1 | h2
                · rw [h0] at hget; simp at hget
                · rw [h1] at hget; simp at hget; exact prod_ne_ring _ _ _ _ hget.1.symm
                · rw [h2] at hget; simp at hget
              rw [hcOvl3Hist, List.getElem?_append_left hilt] at hget
              rw [hfLt i' hilt]
              exact sim.earlyWaitAfterPub r' k' hk1 q i' hilt hget
            earlyNotMapped := fun r' k' hk' i' hi' => by
              dsimp only [sw'] at hk' hi' ⊢
              have hkLt : (sw.seqPh r').val < 11 + 4 * k'.val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              have hneRK : (r', k') ≠ (r, k) := by
                intro hEq; obtain ⟨rfl, rfl⟩ := Prod.mk.inj hEq
                simp only [seqPh', Function.update_self] at hk'; omega
              rw [hlen3] at hi'
              constructor
              · intro h1
                have h1' : 2 * (k'.val + 1) + 1 ≤ (sw.seqPh r').val := by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [seqPh', Function.update_self] at h1; rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr'] at h1; exact h1
                by_cases h0 : i' < N
                · rw [hfLt i' h0]; exact (sim.earlyNotMapped r' k' hkLt i' h0).1 h1'
                · have hd : i' = N ∨ i' = N + 1 ∨ i' = N + 2 := by omega
                  rcases hd with rfl | rfl | rfl
                  · rw [hfN]; exact (sim.earlyIdleDisj r' r k' k hneRK h1' (by rw [hph]; omega)).symm
                  · rw [hfN1]; intro hEq
                    obtain ⟨_, hget'⟩ := sim.earlyIdleHist r' k' h1'
                    rw [← hEq, heWH.2] at hget'; cases hget'
                  · rw [hfN2]; exact Nat.ne_of_gt (sim.earlyIdleHist r' k' h1').1
              · intro h2
                have h2' : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [seqPh', Function.update_self] at h2; rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr'] at h2; exact h2
                by_cases h0 : i' < N
                · rw [hfLt i' h0]; exact (sim.earlyNotMapped r' k' hkLt i' h0).2 h2'
                · have hd : i' = N ∨ i' = N + 1 ∨ i' = N + 2 := by omega
                  rcases hd with rfl | rfl | rfl
                  · rw [hfN]; intro hEq
                    obtain ⟨_, hget'⟩ := sim.earlyWaitHist r' k' h2'
                    rw [← hEq, heIH.2] at hget'; cases hget'
                  · rw [hfN1]; intro hEq
                    obtain ⟨_, hget'⟩ := sim.earlyWaitHist r' k' h2'
                    rw [← hEq, heWH.2] at hget'
                    simp only [Option.some.injEq, Occurrence.issued.injEq] at hget'
                    have hrEq : r = r' := ring_inj hget'.1
                    subst hrEq
                    simp only [waitInEmit, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hget'
                    have hsEq := (inFlagAddr_inj hget'.2.2.1.1).2
                    have hkEq := congrArg (stageOf r) hsEq
                    rw [stageOf_segOf, stageOf_segOf] at hkEq
                    have hkVal : k.val = k'.val := by
                      have hv := congrArg Fin.val hkEq; simp at hv; omega
                    exact hneRK (Prod.ext rfl (Fin.ext hkVal.symm))
                  · rw [hfN2]; exact Nat.ne_of_gt (sim.earlyWaitHist r' k' h2').1
            earlyIdleNeWait := fun r' k' hk' => by
              dsimp only [sw'] at hk' ⊢
              have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                by_cases hr' : r' = r
                · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
              exact sim.earlyIdleNeWait r' k' hk1
            earlyIdleDisj := fun r1 r2 k1 k2 hne h1 h2 => by
              dsimp only [sw'] at h1 h2 ⊢
              have h1' : 2 * (k1.val + 1) + 1 ≤ (sw.seqPh r1).val := by
                by_cases hr1 : r1 = r
                · subst hr1; simp only [seqPh', Function.update_self] at h1; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr1] at h1; exact h1
              have h2' : 2 * (k2.val + 1) + 1 ≤ (sw.seqPh r2).val := by
                by_cases hr2 : r2 = r
                · subst hr2; simp only [seqPh', Function.update_self] at h2; rw [hph]; omega
                · simp only [seqPh', Function.update_of_ne hr2] at h2; exact h2
              exact sim.earlyIdleDisj r1 r2 k1 k2 hne h1' h2'
            pendingEq := by
              change cSeq1.pending = sw.cOvl.pending.map (fun o => { o with start := f' o.start })
              rw [sim.pendingEq]
              apply List.map_congr_left; intro o ho
              obtain ⟨r', h', sI, hinf, rfl⟩ := (sim.invOvl.pendingMem o).mp ho
              obtain ⟨hinitGet, _, _⟩ := sim.invOvl.histXferInit r' h' sI (Or.inl hinf)
              rw [hfLt sI (List.getElem?_eq_some_iff.mp hinitGet).1]
            mapBound := fun i' hi' => by
              dsimp only [sw'] at hi' ⊢
              rw [hlen3] at hi'
              by_cases h0 : i' < N
              · rw [hfLt i' h0]; have := sim.mapBound i' h0; simp; omega
              · have hd : i' = N ∨ i' = N + 1 ∨ i' = N + 2 := by omega
                rcases hd with rfl | rfl | rfl
                · rw [hfN]; simp; omega
                · rw [hfN1]; simp; omega
                · rw [hfN2]; simp [M]
            mapInj := fun i' j' hi' hj' heq => by
              dsimp only [sw'] at hi' hj' heq
              rw [hlen3] at hi' hj'
              have hcase : ∀ a' b', a' < N + 3 → b' < N + 3 → a' < b' → f' a' ≠ f' b' := by
                intro a' b' ha' hb' hlt heq'
                by_cases hbN : b' < N
                · have haN : a' < N := by omega
                  rw [hfLt a' haN, hfLt b' hbN] at heq'
                  exact Nat.ne_of_lt hlt (sim.mapInj a' b' haN hbN heq')
                · have hbd : b' = N ∨ b' = N + 1 ∨ b' = N + 2 := by omega
                  rcases hbd with rfl | rfl | rfl
                  · have haN : a' < N := by omega
                    rw [hfLt a' haN, hfN] at heq'
                    exact (heNotMap a' haN).1 (by rw [hph]; omega) heq'
                  · by_cases haN : a' < N
                    · rw [hfLt a' haN, hfN1] at heq'
                      exact (heNotMap a' haN).2 (by rw [hph]; omega) heq'
                    · have haEq : a' = N := by omega
                      subst haEq; rw [hfN, hfN1] at heq'; omega
                  · rw [hfN2] at heq'
                    by_cases haN : a' < N
                    · rw [hfLt a' haN] at heq'; exact Nat.ne_of_lt (sim.mapBound a' haN) heq'
                    · have had : a' = N ∨ a' = N + 1 := by omega
                      rcases had with rfl | rfl
                      · rw [hfN] at heq'; exact Nat.ne_of_lt heIH.1 heq'
                      · rw [hfN1] at heq'; exact Nat.ne_of_lt heWH.1 heq'
              by_contra hne
              rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
              · exact hcase i' j' hi' hj' hlt heq
              · exact hcase j' i' hj' hi' hgt heq.symm
            mapOcc := fun i' hi' occ' hget => by
              dsimp only [sw'] at hi' hget ⊢
              rw [hlen3] at hi'
              by_cases h0 : i' < N
              · rw [hcOvl3Hist, List.getElem?_append_left h0] at hget
                rw [hfLt i' h0, List.getElem?_append_left (sim.mapBound i' h0),
                  sim.mapOcc i' h0 occ' hget, hremapOld i' h0 occ' hget]
              · have hd : i' = N ∨ i' = N + 1 ∨ i' = N + 2 := by omega
                rcases hd with rfl | rfl | rfl
                · rw [hcOvl3Hist, List.getElem?_append_right (le_refl _)] at hget
                  simp [N] at hget; subst hget
                  rw [hfN, List.getElem?_append_left heIH.1]; exact heIH.2
                · rw [hcOvl3Hist, List.getElem?_append_right (by omega)] at hget
                  simp [N] at hget; subst hget
                  rw [hfN1, List.getElem?_append_left heWH.1]; exact heWH.2
                · rw [hcOvl3Hist, List.getElem?_append_right (by omega)] at hget
                  simp [N] at hget; subst hget
                  rw [hfN2, List.getElem?_append_right (le_refl _)]
                  simp [M, hreads, hwrites, remapOcc]
            mapMonoNonEarly := fun i' j' hlt hj' htag => by
              dsimp only [sw'] at hj' htag ⊢
              rw [hlen3] at hj'
              by_cases hjN : j' < N
              · have hiN : i' < N := by omega
                rw [htagLt j' hjN] at htag
                rw [hfLt i' hiN, hfLt j' hjN]
                exact sim.mapMonoNonEarly i' j' hlt hjN htag
              · have hjd : j' = N ∨ j' = N + 1 ∨ j' = N + 2 := by omega
                rcases hjd with rfl | rfl | rfl
                · rw [htagN] at htag; cases htag
                · rw [htagN1] at htag; cases htag
                · rw [hfN2]
                  by_cases hiN : i' < N
                  · rw [hfLt i' hiN]; exact sim.mapBound i' hiN
                  · have hid : i' = N ∨ i' = N + 1 := by omega
                    rcases hid with rfl | rfl
                    · rw [hfN]; exact heIH.1
                    · rw [hfN1]; exact heWH.1
            earlyKind := fun i' hi' htag => by
              dsimp only [sw'] at hi' htag ⊢
              rw [hlen3] at hi'
              by_cases h0 : i' < N
              · rw [htagLt i' h0] at htag
                obtain ⟨r', hr'⟩ := sim.earlyKind i' h0 htag
                refine ⟨r', ?_⟩
                rcases hr' with hseg | ⟨k', hw⟩
                · exact Or.inl (by rw [hcOvl3Hist, List.getElem?_append_left h0]; exact hseg)
                · exact Or.inr ⟨k', by rw [hcOvl3Hist, List.getElem?_append_left h0]; exact hw⟩
              · have hd : i' = N ∨ i' = N + 1 ∨ i' = N + 2 := by omega
                rcases hd with rfl | rfl | rfl
                · refine ⟨r, Or.inl ?_⟩
                  rw [hcOvl3Hist, List.getElem?_append_right (le_refl _)]; simp [N]
                · refine ⟨r, Or.inr ⟨k, ?_⟩⟩
                  rw [hcOvl3Hist, List.getElem?_append_right (by omega)]; simp [N]
                · rw [htagN2] at htag; cases htag
            pubBeforeWait := fun i' j' r' s' q' hi' hj' hpub hwait => by
              dsimp only [sw'] at hi' hj' hpub hwait ⊢
              rw [hlen3] at hi' hj'
              have hiN : i' < N := by
                by_contra hge
                rw [hcOvl3Hist, List.getElem?_append_right (Nat.le_of_not_lt hge)] at hpub
                have hd : i' - N = 0 ∨ i' - N = 1 ∨ i' - N = 2 := by omega
                rcases hd with h0 | h1 | h2
                · rw [h0] at hpub; simp at hpub
                · rw [h1] at hpub; simp at hpub; exact prod_ne_ring _ _ _ _ hpub.1.symm
                · rw [h2] at hpub; simp at hpub
              rw [hcOvl3Hist, List.getElem?_append_left hiN] at hpub
              rw [hfLt i' hiN]
              by_cases hjN : j' < N
              · rw [hcOvl3Hist, List.getElem?_append_left hjN] at hwait
                rw [hfLt j' hjN]
                exact sim.pubBeforeWait i' j' r' s' q' hiN hjN hpub hwait
              · have hjd : j' = N ∨ j' = N + 1 ∨ j' = N + 2 := by omega
                rcases hjd with rfl | rfl | rfl
                · rw [hcOvl3Hist, List.getElem?_append_right (le_refl _)] at hwait; simp [N] at hwait
                · rw [hcOvl3Hist, List.getElem?_append_right (by omega)] at hwait; simp [N] at hwait
                  obtain ⟨hrEq, hEvEq⟩ := hwait
                  have hrEq' : r = r' := ring_inj hrEq
                  subst hrEq'
                  have hsEq : segOf r ⟨k.val + 1, by omega⟩ = s' := by
                    simp [waitInEmit] at hEvEq; exact (inFlagAddr_inj hEvEq).2
                  subst hsEq
                  rw [hfN1]
                  exact sim.earlyWaitAfterPub r k (by rw [hph]; omega) q' i' hiN hpub
                · rw [hcOvl3Hist, List.getElem?_append_right (by omega)] at hwait; simp [N] at hwait
            seqHistAllowed := fun j occ hj => by
              by_cases hjlt : j < M
              · rw [List.getElem?_append_left hjlt] at hj; exact sim.seqHistAllowed j occ hj
              · have hjM : j = M := by
                  have hlt := (List.getElem?_eq_some_iff.mp hj).1; simp at hlt; dsimp only [M]; omega
                subst hjM; simp [M, hreads, hwrites] at hj; subst hj
                exact allowed_ringIdle r
            seqHistSurj := fun j occ hj => by
              dsimp only [sw']
              by_cases hjlt : j < M
              · rw [List.getElem?_append_left hjlt] at hj
                rcases sim.seqHistSurj j occ hj with ⟨i', hilt, htag, hmap⟩ | hEarly
                · exact Or.inl ⟨i', by rw [hlen3]; omega, by rw [htagLt i' hilt]; exact htag,
                    by rw [hfLt i' hilt]; exact hmap⟩
                · exact Or.inr hEarly
              · have hjM : j = M := by
                  have hlt := (List.getElem?_eq_some_iff.mp hj).1; simp at hlt; dsimp only [M]; omega
                subst hjM
                exact Or.inl ⟨N + 2, by rw [hlen3]; omega, htagN2, hfN2⟩
            traceXferEq := fun t => by
              dsimp only [sw']
              have h1 := sim.traceXferEq t; dsimp only [Machine.trace] at h1
              constructor
              · change ((cSeq1.history ++ [_]).filterMap Occurrence.event?).countP _ =
                  ((cOvl3.history).filterMap Occurrence.event?).countP _
                dsimp only [cOvl3, cOvl2, cOvl1]
                rw [trace_countP_append_occ, trace_countP_append_occ, trace_countP_append_occ, trace_countP_append_occ]
                simp only [Occurrence.event?, waitInEmit, reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte,
                  Nat.add_zero]
                exact h1.1
              · change ((cSeq1.history ++ [_]).filterMap Occurrence.event?).countP _ =
                  ((cOvl3.history).filterMap Occurrence.event?).countP _
                dsimp only [cOvl3, cOvl2, cOvl1]
                rw [trace_countP_append_occ, trace_countP_append_occ, trace_countP_append_occ, trace_countP_append_occ]
                simp only [Occurrence.event?, waitInEmit, reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte,
                  Nat.add_zero]
                exact h1.2
          }⟩
        fin_cases p0 <;> dsimp at hph <;> simp [seqRingPC] at hpcR
        · subst hpcR
          exact hOneToOneRingSeg (.ringWaitIn ⟨0, by decide⟩) ⟨1, by decide⟩ ⟨1, by decide⟩ atPC hpcOvl
            (by rw [code, seqLaunch_prog_ring, launch_prog_ring]; rfl)
            (by simp [seqLaunch_prog_ring, seqRingProg, Next.cursor, seqRingPC])
            (by simp [launch_prog_ring, ringProg, Next.cursor, ringPC])
            rfl (by decide) (fun k => by fin_cases k <;> decide)
        · exact hEarlyIdleStep ⟨0, by decide⟩ rfl hpcR
        · exact hEarlyIdleStep ⟨1, by decide⟩ rfl hpcR
        · exact hEarlyIdleStep ⟨2, by decide⟩ rfl hpcR
        · subst hpcR
          exact hOneToOneRingSeg .ringPut0 ⟨9, by decide⟩ ⟨3, by decide⟩ atPC hpcOvl
            (by rw [code, seqLaunch_prog_ring, launch_prog_ring]; rfl)
            (by simp [seqLaunch_prog_ring, seqRingProg, Next.cursor, seqRingPC])
            (by simp [launch_prog_ring, ringProg, Next.cursor, ringPC])
            rfl (by decide) (fun k => by fin_cases k <;> decide)
        · exact hReplayWaitStep ⟨0, by decide⟩ rfl hpcR
        · subst hpcR
          exact hOneToOneRingSeg (.ringRunK21 ⟨0, by decide⟩) ⟨13, by decide⟩ ⟨9, by decide⟩ atPC hpcOvl
            (by rw [code, seqLaunch_prog_ring, launch_prog_ring]; rfl)
            (by simp [seqLaunch_prog_ring, seqRingProg, Next.cursor, seqRingPC])
            (by simp [launch_prog_ring, ringProg, Next.cursor, ringPC])
            rfl (by decide) (fun k => by fin_cases k <;> decide)
        · exact hReplayWaitStep ⟨1, by decide⟩ rfl hpcR
        · subst hpcR
          exact hOneToOneRingSeg (.ringRunK21 ⟨1, by decide⟩) ⟨17, by decide⟩ ⟨15, by decide⟩ atPC hpcOvl
            (by rw [code, seqLaunch_prog_ring, launch_prog_ring]; rfl)
            (by simp [seqLaunch_prog_ring, seqRingProg, Next.cursor, seqRingPC])
            (by simp [launch_prog_ring, ringProg, Next.cursor, ringPC])
            rfl (by decide) (fun k => by fin_cases k <;> decide)
        · exact hReplayWaitStep ⟨2, by decide⟩ rfl hpcR
        · subst hpcR
          exact hOneToOneRingSeg (.ringRunK21 ⟨2, by decide⟩) ⟨21, by decide⟩ ⟨21, by decide⟩ atPC hpcOvl
            (by rw [code, seqLaunch_prog_ring, launch_prog_ring]; rfl)
            (by simp [seqLaunch_prog_ring, seqRingProg, Next.cursor, seqRingPC])
            (by simp [launch_prog_ring, ringProg, Next.cursor, ringPC])
            rfl (by decide) (fun k => by fin_cases k <;> decide)
      | none =>
        have hP : ∀ r s q, a ≠ prod r s q := fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp
        have hR : ∀ r, a ≠ ring r := fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr
        rw [sim.pcOther a hP hR] at atPC; cases atPC
  | @fire a h t kCont finalM values atPC owned events =>
    cases hp : prodLookup a with
    | some u =>
      rcases u with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      have hpcP := sim.pcProd r s q; rw [atPC] at hpcP
      have hpcOvl := sim.invOvl.pcProd r s q
      generalize hstP : sw.st.stP r s q = p0 at hpcP hpcOvl
      fin_cases p0 <;> dsimp at hstP <;> simp [seqProdPC] at hpcP
      · -- Phase 1: `prodRmwEmit`
        obtain ⟨rfl, rfl, rfl⟩ := hpcP
        obtain ⟨hacc, hfree, _, mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases hfire with
        | update _ _ _ _ =>
          have hstepOvl : step (RingHandoff.launch w vals) sw.cOvl (.agent (prod r s q))
              { mem := w.put sw.cOvl.mem (cntAddr r s) (addOne (sw.cOvl.mem.cell (cntAddr r s)))
                history := sw.cOvl.history ++ [.issued (prod r s q) (prodRmwEmit r s q)]
                pending := sw.cOvl.pending
                pc := Function.update sw.cOvl.pc (prod r s q)
                  (some (.ready (prodAfterRmw [some (sw.cOvl.mem.cell (cntAddr r s))]))) } := by
            apply step.fire hpcOvl owned
            exact .cons hacc (fun k' p' m' hm' h => hfree k' p' m' hm' ((sim.inFlight_iff p').mpr h))
              (by simp [PendingFence, prodRmwEmit])
              (Fire.update (prod r s q) (cntAddr r s) (.atomic .gpu .acqRel) addOne) (.nil _)
          obtain ⟨st2, inv2⟩ := inv_step sim.invOvl hstepOvl
          have hstPOther : ∀ r' s' q', (r', s', q') ≠ (r, s, q) → st2.stP r' s' q' = sw.st.stP r' s' q' := by
            intro r' s' q' hne
            have hneA : prod r' s' q' ≠ prod r s q := fun h => by
              obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; exact hne rfl
            have h1 := inv2.pcProd r' s' q'; have h2 := sim.invOvl.pcProd r' s' q'
            simp [Function.update_of_ne hneA] at h1; exact prodPC_inj' (h1.symm.trans h2)
          have hstREq : ∀ r', st2.stR r' = sw.st.stR r' := by
            intro r'
            have h1 := inv2.pcRing r'; have h2 := sim.invOvl.pcRing r'
            simp [Function.update_of_ne (prod_ne_ring r s r' q).symm] at h1; exact ringPC_inj' (h1.symm.trans h2)
          have hbranch : seqProdPC r s q (st2.stP r s q) =
              some (.ready (seqProdAfterRmw [some (cSeq1.mem.cell (cntAddr r s))])) := by
            have h1 := inv2.pcProd r s q; simp only [Function.update_self] at h1
            rw [sim.memEq]; rw [sim.invOvl.cntCell r s] at h1 ⊢
            by_cases hc1 : cntCount sw.st r s = 1
            · rw [hc1] at h1 ⊢
              have h2 : st2.stP r s q = ⟨2, by decide⟩ := prodPC_inj' (by simpa [prodAfterRmw, prodPC] using h1.symm)
              rw [h2]; rfl
            · have hmatch : prodAfterRmw [some (.of .nat (cntCount sw.st r s))] = .prodStop ∧
                  seqProdAfterRmw [some (.of .nat (cntCount sw.st r s))] = .prodStop := by
                cases hcc : cntCount sw.st r s with
                | zero => exact ⟨rfl, rfl⟩
                | succ m =>
                  cases m with
                  | zero => exact (hc1 hcc).elim
                  | succ m' => exact ⟨rfl, rfl⟩
              rw [hmatch.1] at h1; rw [hmatch.2]
              have h4 : st2.stP r s q = ⟨4, by decide⟩ := prodPC_inj' h1.symm
              rw [h4]; rfl
          refine sim_extend_one sim hstepOvl inv2 rfl rfl rfl (by rw [sim.memEq]; rfl)
            (pending_map_update_fresh sim cSeq1.history.length) sw.seqPh ?_ ?_ ?_ ?_
            (fun _ => le_refl _) (fun _ _ => ⟨id, id⟩)
            (fun _ _ _ _ h => by have h2 := (Occurrence.issued.inj h).2; simp [prodRmwEmit, prodSetEmit] at h2)
            (fun _ _ _ h => by have h2 := (Occurrence.issued.inj h).2; simp [prodRmwEmit, prodSetEmit] at h2)
          · intro r' s' q'
            by_cases heq : (r', s', q') = (r, s, q)
            · obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj heq
              simp [Function.update_self, hbranch]
            · have hneA : prod r' s' q' ≠ prod r s q := fun h => by
                obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; exact heq rfl
              simp [Function.update_of_ne hneA, sim.pcProd r' s' q', hstPOther r' s' q' heq]
          · intro r'
            have hne : ring r' ≠ prod r s q := (prod_ne_ring r s r' q).symm
            simp [Function.update_of_ne hne, sim.pcRing r']
          · intro a' hP hR; simp [Function.update_of_ne (hP r s q), sim.pcOther a' hP hR]
          · intro r'; rw [hstREq r', sim.phMatch r']
      · -- Phase 3: `prodSetEmit`
        obtain ⟨rfl, rfl, rfl⟩ := hpcP
        obtain ⟨hacc, hfree, _, mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hnotPub : ¬ pubDone sw.st r s := by
          rintro ⟨qw, hw, h4⟩
          have hws := sim.invOvl.winnerSome r s qw hw
          cases q <;> cases qw
          · rw [hstP] at h4; omega
          · have hws2 := hws.2.2; simp only [Bool.not_true] at hws2; rw [hstP] at hws2; omega
          · have hws2 := hws.2.2; simp only [Bool.not_false] at hws2; rw [hstP] at hws2; omega
          · rw [hstP] at h4; omega
        cases hfire with
        | bump _ _ old hread =>
          have hstepOvl : step (RingHandoff.launch w vals) sw.cOvl (.agent (prod r s q))
              { mem := w.put sw.cOvl.mem (inFlagAddr r s) (.of .nat 1)
                history := sw.cOvl.history ++ [.issued (prod r s q) (prodSetEmit r s q)]
                pending := sw.cOvl.pending
                pc := Function.update sw.cOvl.pc (prod r s q) (some (.ready .prodStop)) } := by
            apply step.fire hpcOvl owned
            exact .cons hacc (fun k' p' m' hm' h => hfree k' p' m' hm' ((sim.inFlight_iff p').mpr h))
              (by simp [PendingFence, prodSetEmit])
              (Fire.bump (prod r s q) ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩ old
                (fun h => by cases h)) (.nil _)
          obtain ⟨st2, inv2⟩ := inv_step sim.invOvl hstepOvl
          have hstPOther : ∀ r' s' q', (r', s', q') ≠ (r, s, q) → st2.stP r' s' q' = sw.st.stP r' s' q' := by
            intro r' s' q' hne
            have hneA : prod r' s' q' ≠ prod r s q := fun h => by
              obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; exact hne rfl
            have h1 := inv2.pcProd r' s' q'; have h2 := sim.invOvl.pcProd r' s' q'
            simp [Function.update_of_ne hneA] at h1; exact prodPC_inj' (h1.symm.trans h2)
          have hstPSelf : st2.stP r s q = ⟨4, by decide⟩ := by
            have h1 := inv2.pcProd r s q; simp only [Function.update_self] at h1
            exact prodPC_inj' h1.symm
          have hstREq : ∀ r', st2.stR r' = sw.st.stR r' := by
            intro r'
            have h1 := inv2.pcRing r'; have h2 := sim.invOvl.pcRing r'
            simp [Function.update_of_ne (prod_ne_ring r s r' q).symm] at h1; exact ringPC_inj' (h1.symm.trans h2)
          refine sim_extend_one sim hstepOvl inv2 rfl rfl rfl (by rw [sim.memEq]; rfl)
            (pending_map_update_fresh sim cSeq1.history.length) sw.seqPh ?_ ?_ ?_ ?_
            (fun _ => le_refl _) (fun _ _ => ⟨id, id⟩) ?_ ?_
          · intro r' s' q'
            by_cases heq : (r', s', q') = (r, s, q)
            · obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj heq
              simp [Function.update_self, hstPSelf, seqProdPC]
            · have hneA : prod r' s' q' ≠ prod r s q := fun h => by
                obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; exact heq rfl
              simp [Function.update_of_ne hneA, sim.pcProd r' s' q', hstPOther r' s' q' heq]
          · intro r'
            have hne : ring r' ≠ prod r s q := (prod_ne_ring r s r' q).symm
            simp [Function.update_of_ne hne, sim.pcRing r']
          · intro a' hP hR; simp [Function.update_of_ne (hP r s q), sim.pcOther a' hP hR]
          · intro r'; rw [hstREq r', sim.phMatch r']
          · intro r' k' q' hk' hEq
            simp only [Occurrence.issued.injEq] at hEq
            obtain ⟨rfl, rfl, rfl⟩ := prod_inj hEq.1
            exact hnotPub (sim.earlyPub r k' hk')
          · intro r' s' q' hEq j' hj' hwait
            simp only [Occurrence.issued.injEq] at hEq
            obtain ⟨rfl, rfl, rfl⟩ := prod_inj hEq.1
            exact hnotPub (waitIn_in_ovl_implies_pubDone hClr hEnv sim.runOvl sim.invOvl hwait)
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        have hpcR := sim.pcRing r; rw [atPC] at hpcR
        have hpcOvl := sim.invOvl.pcRing r; rw [sim.phMatch r] at hpcOvl
        generalize hph : sw.seqPh r = p0 at hpcR hpcOvl
        -- Early `waitInEmit` fire (phases 3, 5, 7: 0 steps in `cOvl`)
        have hEarlyWaitFire : ∀ (k : Fin 3) (hval : p0.val = 2 * (k.val + 1) + 1)
            (hEqH : h = waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)) (hEqT : t = []),
            ∃ sw', SimAt w vals init { finalM with pc := Function.update cSeq1.pc (ring r) (some (.ready (kCont values))) } sw' := by
          intro k hval hEqH hEqT; subst hEqH; subst hEqT
          obtain ⟨_, _, _, mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
          cases hfire with
          | wait _ _ _ _ _ old hread henabled =>
            have hflag : sw.cOvl.mem.cell (inFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 1 := by
              have hfl := sim.invOvl.inFlagCell r (segOf r ⟨k.val + 1, by omega⟩)
              rw [Machine.count?, sim.memEq, hfl] at hread
              change some (inFlagVal sw.st r (segOf r ⟨k.val + 1, by omega⟩)) = some old at hread
              cases Option.some.inj hread
              have hold1 : inFlagVal sw.st r (segOf r ⟨k.val + 1, by omega⟩) = 1 := henabled
              rw [hfl, hold1]
            have hpubK : pubDone sw.st r (segOf r ⟨k.val + 1, by omega⟩) := by
              have hfl := sim.invOvl.inFlagCell r (segOf r ⟨k.val + 1, by omega⟩)
              rw [hflag] at hfl
              have hvalEq : some (1 : Nat) = some (inFlagVal sw.st r (segOf r ⟨k.val + 1, by omega⟩)) :=
                congrArg (·.readAs .nat) hfl
              exact inFlagVal_eq_one_iff.mp (Option.some.inj hvalEq).symm
            let M := cSeq1.history.length
            let seqPh' := Function.update sw.seqPh r ⟨p0.val + 1, by omega⟩
            let earlyWait' := fun r' k' => if r' = r ∧ k' = k then M else sw.earlyWait r' k'
            have hpcNext : some (.ready (kCont [some (.of .nat old)])) = seqRingPC r ⟨p0.val + 1, by omega⟩ := by
              fin_cases k <;> fin_cases p0 <;> simp [seqRingPC] at hval hpcR ⊢ <;>
                obtain ⟨_, _, rfl⟩ := hpcR <;> rfl
            let sw' : SimWitness := { sw with seqPh := seqPh', earlyWait := earlyWait' }
            refine ⟨sw', {
              runOvl := sim.runOvl
              invOvl := sim.invOvl
              memEq := sim.memEq
              pcProd := fun r' s' q' => by
                simp [Function.update_of_ne (prod_ne_ring r' s' r q'), sim.pcProd r' s' q', sw']
              pcRing := fun r' => by
                dsimp only [sw']
                by_cases hr' : r' = r
                · subst hr'; simp only [Function.update_self, seqPh']
                  exact hpcNext
                · simp [Function.update_of_ne (fun h => hr' (ring_inj h)),
                    Function.update_of_ne hr', seqPh', sim.pcRing r']
              pcOther := fun a' hP hR => by
                simp [Function.update_of_ne (hR r), sim.pcOther a' hP hR]
              phMatch := fun r' => by
                dsimp only [sw']
                by_cases hr' : r' = r
                · subst r'; rw [sim.phMatch r, hph]
                  simp only [seqPh', Function.update_self]
                  fin_cases k <;> fin_cases p0 <;> simp at hval ⊢ <;> rfl
                · simp [seqPh', Function.update_of_ne hr', sim.phMatch r']
              earlyPub := fun r' k' hk' => by
                dsimp only [sw'] at hk' ⊢
                by_cases hmatch : r' = r ∧ k' = k
                · obtain ⟨rfl, rfl⟩ := hmatch; exact hpubK
                · have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                    by_cases hr' : r' = r
                    · subst hr'; simp only [seqPh', Function.update_self] at hk'
                      have hkne : k'.val ≠ k.val := fun h => hmatch ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
                  exact sim.earlyPub r' k' hk1
              earlyIdleHist := fun r' k' hk' => by
                dsimp only [sw'] at hk' ⊢
                have hk1 : 2 * (k'.val + 1) + 1 ≤ (sw.seqPh r').val := by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
                obtain ⟨hlt, hget⟩ := sim.earlyIdleHist r' k' hk1
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
              earlyWaitHist := fun r' k' hk' => by
                dsimp only [sw'] at hk' ⊢
                by_cases hmatch : r' = r ∧ k' = k
                · obtain ⟨rfl, rfl⟩ := hmatch
                  simp only [earlyWait', and_self, ↓reduceIte]
                  exact ⟨by simp [M], by simp [M]⟩
                · simp only [earlyWait', hmatch, ↓reduceIte]
                  have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                    by_cases hr' : r' = r
                    · subst hr'; simp only [seqPh', Function.update_self] at hk'
                      have hkne : k'.val ≠ k.val := fun h => hmatch ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
                  obtain ⟨hlt, hget⟩ := sim.earlyWaitHist r' k' hk1
                  exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
              earlyWaitAfterPub := fun r' k' hk' q' i' hi' hget => by
                dsimp only [sw'] at hk' hi' hget ⊢
                by_cases hmatch : r' = r ∧ k' = k
                · obtain ⟨rfl, rfl⟩ := hmatch
                  simp only [earlyWait', and_self, ↓reduceIte]
                  exact sim.mapBound i' hi'
                · simp only [earlyWait', hmatch, ↓reduceIte]
                  have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                    by_cases hr' : r' = r
                    · subst hr'; simp only [seqPh', Function.update_self] at hk'
                      have hkne : k'.val ≠ k.val := fun h => hmatch ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
                  exact sim.earlyWaitAfterPub r' k' hk1 q' i' hi' hget
              earlyNotMapped := fun r' k' hk' i' hi' => by
                dsimp only [sw'] at hk' hi' ⊢
                have hkLt : (sw.seqPh r').val < 11 + 4 * k'.val := by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [seqPh', Function.update_self] at hk'; rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
                constructor
                · intro h1
                  have h1' : 2 * (k'.val + 1) + 1 ≤ (sw.seqPh r').val := by
                    by_cases hr' : r' = r
                    · subst hr'; simp only [seqPh', Function.update_self] at h1; rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr'] at h1; exact h1
                  exact (sim.earlyNotMapped r' k' hkLt i' hi').1 h1'
                · intro h2
                  by_cases hmatch : r' = r ∧ k' = k
                  · obtain ⟨rfl, rfl⟩ := hmatch
                    simp only [earlyWait', and_self, ↓reduceIte]
                    exact Nat.ne_of_lt (sim.mapBound i' hi')
                  · simp only [earlyWait', hmatch, ↓reduceIte]
                    have h2' : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                      by_cases hr' : r' = r
                      · subst hr'; simp only [seqPh', Function.update_self] at h2
                        have hkne : k'.val ≠ k.val := fun h => hmatch ⟨rfl, Fin.ext h⟩
                        rw [hph]; omega
                      · simp only [seqPh', Function.update_of_ne hr'] at h2; exact h2
                    exact (sim.earlyNotMapped r' k' hkLt i' hi').2 h2'
              earlyIdleNeWait := fun r' k' hk' => by
                dsimp only [sw'] at hk' ⊢
                by_cases hmatch : r' = r ∧ k' = k
                · rcases hmatch with ⟨rfl, rfl⟩
                  simp only [earlyWait', and_self, ↓reduceIte]
                  exact (sim.earlyIdleHist r' k' (by rw [hph]; omega)).1
                · simp only [earlyWait', hmatch, ↓reduceIte]
                  have hk1 : 2 * (k'.val + 1) + 2 ≤ (sw.seqPh r').val := by
                    by_cases hr' : r' = r
                    · subst hr'; simp only [seqPh', Function.update_self] at hk'
                      have hkne : k'.val ≠ k.val := fun h => hmatch ⟨rfl, Fin.ext h⟩
                      rw [hph]; omega
                    · simp only [seqPh', Function.update_of_ne hr'] at hk'; exact hk'
                  exact sim.earlyIdleNeWait r' k' hk1
              earlyIdleDisj := fun r1 r2 k1 k2 hne h1 h2 => by
                dsimp only [sw'] at h1 h2 ⊢
                have h1' : 2 * (k1.val + 1) + 1 ≤ (sw.seqPh r1).val := by
                  by_cases hr1 : r1 = r
                  · subst hr1; simp only [seqPh', Function.update_self] at h1; rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr1] at h1; exact h1
                have h2' : 2 * (k2.val + 1) + 1 ≤ (sw.seqPh r2).val := by
                  by_cases hr2 : r2 = r
                  · subst hr2; simp only [seqPh', Function.update_self] at h2; rw [hph]; omega
                  · simp only [seqPh', Function.update_of_ne hr2] at h2; exact h2
                exact sim.earlyIdleDisj r1 r2 k1 k2 hne h1' h2'
              pendingEq := sim.pendingEq
              mapBound := fun i' hi' => by dsimp only [sw'] at hi' ⊢; simp; have := sim.mapBound i' hi'; omega
              mapInj := sim.mapInj
              mapOcc := fun i' hi' occ' hget => by
                rw [List.getElem?_append_left (sim.mapBound i' hi')]
                exact sim.mapOcc i' hi' occ' hget
              mapMonoNonEarly := sim.mapMonoNonEarly
              earlyKind := sim.earlyKind
              pubBeforeWait := sim.pubBeforeWait
              seqHistAllowed := fun j occ hj => by
                by_cases hjlt : j < M
                · rw [List.getElem?_append_left hjlt] at hj; exact sim.seqHistAllowed j occ hj
                · have hjM : j = M := by
                    have hlt := (List.getElem?_eq_some_iff.mp hj).1
                    simp only [List.length_append, List.length_singleton] at hlt
                    dsimp only [M] at hjlt ⊢; omega
                  subst hjM; simp [M] at hj; subst hj
                  exact allowed_waitIn' r ⟨k.val + 1, by omega⟩
              seqHistSurj := fun j occ hj => by
                by_cases hjlt : j < M
                · rw [List.getElem?_append_left hjlt] at hj; exact sim.seqHistSurj j occ hj
                · have hjM : j = M := by
                    have hlt := (List.getElem?_eq_some_iff.mp hj).1
                    simp only [List.length_append, List.length_singleton] at hlt
                    dsimp only [M] at hjlt ⊢; omega
                  subst hjM; simp [M] at hj; subst hj
                  exact Or.inr ⟨r, Or.inr ⟨k, rfl⟩⟩
              traceXferEq := fun t' => by
                have h1 := sim.traceXferEq t'; dsimp only [Machine.trace] at h1
                constructor
                · change ((cSeq1.history ++ [_]).filterMap Occurrence.event?).countP _ = _
                  rw [trace_countP_append_occ]; simpa [Occurrence.event?, waitInEmit] using h1.1
                · change ((cSeq1.history ++ [_]).filterMap Occurrence.event?).countP _ = _
                  rw [trace_countP_append_occ]; simpa [Occurrence.event?, waitInEmit] using h1.2
            }⟩
        -- 1-to-1 ring wait fire (`waitIn 0`, `waitRed 0/1/2`)
        have hOneToOneRingWait : ∀ (pWait : Addr) (mWait : Mode) (kOvl : List (Option MemCell) → PC)
            (nextSeqPh : Fin 22) (nextOvlPh : Fin 22),
            h = ⟨ring r, .wait (.word pWait) .eq 1 mWait, .noValue⟩ → t = [] →
            sw.cOvl.pc (ring r) = some (.waiting h [] kOvl) →
            (∀ vs, some (.ready (kCont vs)) = seqRingPC r nextSeqPh) →
            (∀ vs, some (.ready (kOvl vs)) = ringPC r nextOvlPh) →
            ovlPhOfSeq nextSeqPh = nextOvlPh →
            p0.val ≤ nextSeqPh.val →
            (∀ k : Fin 3,
              (2 * (k.val + 1) + 1 ≤ nextSeqPh.val → 2 * (k.val + 1) + 1 ≤ p0.val) ∧
              (2 * (k.val + 1) + 2 ≤ nextSeqPh.val → 2 * (k.val + 1) + 2 ≤ p0.val)) →
            ∃ sw', SimAt w vals init
              { finalM with pc := Function.update cSeq1.pc (ring r) (some (.ready (kCont values))) } sw' := by
          intro pWait mWait kOvl nextSeqPh nextOvlPh hhEq htNil hpcOvl' hkSeq hkOvl hphEq hle hnoj
          subst hhEq; subst htNil
          obtain ⟨hacc, hfree, _, mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
          cases hfire with
          | wait _ _ _ _ _ old hread henabled =>
            have hstepOvl : step (RingHandoff.launch w vals) sw.cOvl (.agent (ring r))
                { mem := sw.cOvl.mem
                  history := sw.cOvl.history ++ [.issued (ring r) ⟨ring r, .wait (.word pWait) .eq 1 mWait, .noValue⟩]
                  pending := sw.cOvl.pending
                  pc := Function.update sw.cOvl.pc (ring r) (some (.ready (kOvl [some (.of .nat old)]))) } := by
              apply step.fire hpcOvl' owned
              exact .cons hacc (fun k' p' m' hm' h' => hfree k' p' m' hm' ((sim.inFlight_iff p').mpr h'))
                (by simp [PendingFence])
                (Fire.wait (ring r) (.word pWait) .eq 1 mWait old
                  (by rw [Machine.count?, ← sim.memEq]; exact hread) henabled) (.nil _)
            obtain ⟨st2, inv2⟩ := inv_step sim.invOvl hstepOvl
            have hstPEq : ∀ r' s' q', st2.stP r' s' q' = sw.st.stP r' s' q' := fun r' s' q' => by
              have h1 := inv2.pcProd r' s' q'; have h2 := sim.invOvl.pcProd r' s' q'
              simp [Function.update_of_ne (prod_ne_ring r' s' r q')] at h1; exact prodPC_inj' (h1.symm.trans h2)
            have hstROther : ∀ r', r' ≠ r → st2.stR r' = sw.st.stR r' := fun r' hne => by
              have h1 := inv2.pcRing r'; have h2 := sim.invOvl.pcRing r'
              simp [Function.update_of_ne (fun h => hne (ring_inj h))] at h1; exact ringPC_inj' (h1.symm.trans h2)
            have hstRSelf : st2.stR r = nextOvlPh := by
              have h1 := inv2.pcRing r; simp only [Function.update_self, hkOvl] at h1; exact ringPC_inj' h1.symm
            let seqPh' := Function.update sw.seqPh r nextSeqPh
            refine sim_extend_one sim hstepOvl inv2 rfl rfl rfl sim.memEq
              (pending_map_update_fresh sim cSeq1.history.length) seqPh' ?_ ?_ ?_ ?_
              (fun r' => by
                by_cases hr' : r' = r
                · subst hr'; dsimp only [seqPh']; rw [Function.update_self, hph]; exact hle
                · dsimp only [seqPh']; rw [Function.update_of_ne hr'])
              (fun r' k => by
                by_cases hr' : r' = r
                · subst hr'; dsimp only [seqPh']; rw [Function.update_self, hph]; exact hnoj k
                · dsimp only [seqPh']; rw [Function.update_of_ne hr']; exact ⟨id, id⟩)
              (fun r' k' q' _ hEq => by simp only [Occurrence.issued.injEq] at hEq; exact prod_ne_ring _ _ _ _ hEq.1.symm)
              (fun r' s' q' hEq => by simp only [Occurrence.issued.injEq] at hEq; exact (prod_ne_ring _ _ _ _ hEq.1.symm).elim)
            · intro r' s' q'; simp [Function.update_of_ne (prod_ne_ring r' s' r q'), sim.pcProd r' s' q', hstPEq r' s' q']
            · intro r'
              by_cases hr' : r' = r
              · subst hr'; simp [seqPh', Function.update_self, hkSeq]
              · simp [seqPh', Function.update_of_ne hr', Function.update_of_ne (fun h => hr' (ring_inj h)), sim.pcRing r']
            · intro a' hP hR; simp [Function.update_of_ne (hR r), sim.pcOther a' hP hR]
            · intro r'
              by_cases hr' : r' = r
              · subst hr'; simp [seqPh', hstRSelf, hphEq]
              · simp [seqPh', Function.update_of_ne hr', hstROther r' hr', sim.phMatch r']
        -- 1-to-1 ring put fire (`put 0/1/2`)
        have hOneToOneRingPut : ∀ (hIdx : Fin 3) (kOvl : List (Option MemCell) → PC)
            (nextSeqPh : Fin 22) (nextOvlPh : Fin 22),
            h = putEmit r hIdx → t = [] →
            sw.cOvl.pc (ring r) = some (.waiting (putEmit r hIdx) [] kOvl) →
            (∀ vs, some (.ready (kCont vs)) = seqRingPC r nextSeqPh) →
            (∀ vs, some (.ready (kOvl vs)) = ringPC r nextOvlPh) →
            ovlPhOfSeq nextSeqPh = nextOvlPh →
            p0.val ≤ nextSeqPh.val →
            (∀ k : Fin 3,
              (2 * (k.val + 1) + 1 ≤ nextSeqPh.val → 2 * (k.val + 1) + 1 ≤ p0.val) ∧
              (2 * (k.val + 1) + 2 ≤ nextSeqPh.val → 2 * (k.val + 1) + 2 ≤ p0.val)) →
            ∃ sw', SimAt w vals init
              { finalM with pc := Function.update cSeq1.pc (ring r) (some (.ready (kCont values))) } sw' := by
          intro hIdx kOvl nextSeqPh nextOvlPh hhEq htNil hpcOvl' hkSeq hkOvl hphEq hle hnoj
          subst hhEq; subst htNil
          obtain ⟨hacc, hfree, _, mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
          cases hfire with
          | initiate _ _ hlen =>
            have hstepOvl : step (RingHandoff.launch w vals) sw.cOvl (.agent (ring r))
                { mem := sw.cOvl.mem
                  history := sw.cOvl.history ++ [.issued (ring r) (putEmit r hIdx)]
                  pending := ⟨ring r, ringTransfer r hIdx, sw.cOvl.history.length,
                    if (ringTransfer r hIdx).nbi then none else some ((ringTransfer r hIdx).src.map sw.cOvl.mem.cell)⟩ :: sw.cOvl.pending
                  pc := Function.update sw.cOvl.pc (ring r) (some (.ready (kOvl [none]))) } := by
              apply step.fire hpcOvl' owned
              exact .cons hacc (fun k' p' m' hm' h' => hfree k' p' m' hm' ((sim.inFlight_iff p').mpr h'))
                (by simp [PendingFence, putEmit])
                (Fire.initiate (ring r) (ringTransfer r hIdx) hlen) (.nil _)
            obtain ⟨st2, inv2⟩ := inv_step sim.invOvl hstepOvl
            have hstPEq : ∀ r' s' q', st2.stP r' s' q' = sw.st.stP r' s' q' := fun r' s' q' => by
              have h1 := inv2.pcProd r' s' q'; have h2 := sim.invOvl.pcProd r' s' q'
              simp [Function.update_of_ne (prod_ne_ring r' s' r q')] at h1; exact prodPC_inj' (h1.symm.trans h2)
            have hstROther : ∀ r', r' ≠ r → st2.stR r' = sw.st.stR r' := fun r' hne => by
              have h1 := inv2.pcRing r'; have h2 := sim.invOvl.pcRing r'
              simp [Function.update_of_ne (fun h => hne (ring_inj h))] at h1; exact ringPC_inj' (h1.symm.trans h2)
            have hstRSelf : st2.stR r = nextOvlPh := by
              have h1 := inv2.pcRing r; simp only [Function.update_self, hkOvl] at h1; exact ringPC_inj' h1.symm
            let seqPh' := Function.update sw.seqPh r nextSeqPh
            refine sim_extend_one sim hstepOvl inv2 rfl rfl rfl sim.memEq ?_ seqPh' ?_ ?_ ?_ ?_
              (fun r' => by
                by_cases hr' : r' = r
                · subst hr'; dsimp only [seqPh']; rw [Function.update_self, hph]; exact hle
                · dsimp only [seqPh']; rw [Function.update_of_ne hr'])
              (fun r' k => by
                by_cases hr' : r' = r
                · subst hr'; dsimp only [seqPh']; rw [Function.update_self, hph]; exact hnoj k
                · dsimp only [seqPh']; rw [Function.update_of_ne hr']; exact ⟨id, id⟩)
              (fun r' k' q' _ hEq => by simp only [Occurrence.issued.injEq] at hEq; exact prod_ne_ring _ _ _ _ hEq.1.symm)
              (fun r' s' q' hEq => by simp only [Occurrence.issued.injEq] at hEq; exact (prod_ne_ring _ _ _ _ hEq.1.symm).elim)
            · simp only [List.map_cons, Function.update_self, sim.memEq]
              congr 1
              exact pending_map_update_fresh sim cSeq1.history.length
            · intro r' s' q'; simp [Function.update_of_ne (prod_ne_ring r' s' r q'), sim.pcProd r' s' q', hstPEq r' s' q']
            · intro r'
              by_cases hr' : r' = r
              · subst hr'; simp [seqPh', Function.update_self, hkSeq]
              · simp [seqPh', Function.update_of_ne hr', Function.update_of_ne (fun h => hr' (ring_inj h)), sim.pcRing r']
            · intro a' hP hR; simp [Function.update_of_ne (hR r), sim.pcOther a' hP hR]
            · intro r'
              by_cases hr' : r' = r
              · subst hr'; simp [seqPh', hstRSelf, hphEq]
              · simp [seqPh', Function.update_of_ne hr', hstROther r' hr', sim.phMatch r']
        fin_cases p0 <;> dsimp at hph <;> simp [seqRingPC] at hpcR
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hOneToOneRingWait (inFlagAddr r (segOf r ⟨0, by decide⟩)) (.atomic .gpu .acquire)
            (fun _ => .ringPut0) ⟨2, by decide⟩ ⟨2, by decide⟩ rfl rfl hpcOvl
            (fun _ => rfl) (fun _ => rfl) rfl (by decide) (fun k => by fin_cases k <;> decide)
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hEarlyWaitFire ⟨0, by decide⟩ rfl rfl rfl
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hEarlyWaitFire ⟨1, by decide⟩ rfl rfl rfl
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hEarlyWaitFire ⟨2, by decide⟩ rfl rfl rfl
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hOneToOneRingPut ⟨0, by decide⟩ (fun _ => .ringWaitIn ⟨1, by decide⟩)
            ⟨10, by decide⟩ ⟨4, by decide⟩ rfl rfl hpcOvl
            (fun _ => rfl) (fun _ => rfl) rfl (by decide) (fun k => by fin_cases k <;> decide)
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hOneToOneRingWait (redFlagAddr r (segOf r ⟨1, by decide⟩)) (.shmem .acquire)
            (fun _ => .ringRunK21 ⟨0, by decide⟩) ⟨12, by decide⟩ ⟨8, by decide⟩ rfl rfl hpcOvl
            (fun _ => rfl) (fun _ => rfl) rfl (by decide) (fun k => by fin_cases k <;> decide)
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hOneToOneRingPut ⟨1, by decide⟩ (fun _ => .ringWaitIn ⟨2, by decide⟩)
            ⟨14, by decide⟩ ⟨10, by decide⟩ rfl rfl hpcOvl
            (fun _ => rfl) (fun _ => rfl) rfl (by decide) (fun k => by fin_cases k <;> decide)
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hOneToOneRingWait (redFlagAddr r (segOf r ⟨2, by decide⟩)) (.shmem .acquire)
            (fun _ => .ringRunK21 ⟨1, by decide⟩) ⟨16, by decide⟩ ⟨14, by decide⟩ rfl rfl hpcOvl
            (fun _ => rfl) (fun _ => rfl) rfl (by decide) (fun k => by fin_cases k <;> decide)
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hOneToOneRingPut ⟨2, by decide⟩ (fun _ => .ringWaitIn ⟨3, by decide⟩)
            ⟨18, by decide⟩ ⟨16, by decide⟩ rfl rfl hpcOvl
            (fun _ => rfl) (fun _ => rfl) rfl (by decide) (fun k => by fin_cases k <;> decide)
        · obtain ⟨rfl, rfl, rfl⟩ := hpcR
          exact hOneToOneRingWait (redFlagAddr r (segOf r ⟨3, by decide⟩)) (.shmem .acquire)
            (fun _ => .ringRunK21 ⟨2, by decide⟩) ⟨20, by decide⟩ ⟨20, by decide⟩ rfl rfl hpcOvl
            (fun _ => rfl) (fun _ => rfl) rfl (by decide) (fun k => by fin_cases k <;> decide)
      | none =>
        have hP : ∀ r s q, a ≠ prod r s q := fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp
        have hR : ∀ r, a ≠ ring r := fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr
        rw [sim.pcOther a hP hR] at atPC; cases atPC
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hmap := sim.pendingEq
    rw [outstanding] at hmap
    obtain ⟨pre', o', post', hpendOvl, hpreEq, hoEq, hpostEq⟩ := list_map_split _ hmap
    have hoMem : o' ∈ sw.cOvl.pending := by rw [hpendOvl]; simp
    obtain ⟨r', h', sI', hinf', ho'Eq⟩ := (sim.invOvl.pendingMem o').mp hoMem
    have hnbi : o'.transfer.nbi = Bool.true := by rw [ho'Eq]; rfl
    have hbound' : o'.transfer.completion = some b := by rw [hoEq] at bound; exact bound
    have hcounter' : b.op = .add → sw.cOvl.count? (RingHandoff.launch w vals).initialCount b.counter = some old := by
      intro hop
      rw [ho'Eq] at hbound'
      simp only [ringTransfer, Option.some.injEq] at hbound'
      rw [← hbound'] at hop; cases hop
    have hordered' : ∀ prior ∈ pre' ++ post', ¬ FencedBefore sw.cOvl.toMachine prior o' := by
      intro _ _ hfb; unfold FencedBefore at hfb; rw [hnbi] at hfb; exact Bool.noConfusion hfb.2.1
    have hdisj' : ∀ p, b.counter = .word p → p ∉ o'.transfer.dst := by
      rw [hoEq] at disjointSignal; exact disjointSignal
    have hacc' : (Event.complete o'.transfer).AccessibleBy isSymm o'.owner := by
      rw [hoEq] at access; exact access
    have hfree' : ∀ k p m, (k, p, m) ∈ (Event.complete o'.transfer).accesses →
        ∀ other ∈ pre' ++ post', p ∉ other.transfer.dst := by
      intro k p m hm other hoth
      have hoth' : { other with start := sw.idxMap other.start } ∈ pre ++ post := by
        rw [hpreEq, hpostEq, ← List.map_append]; exact List.mem_map_of_mem hoth
      rw [hoEq] at free
      exact free k p m hm { other with start := sw.idxMap other.start } hoth'
    let memOvl : DistState :=
      let data := o'.values.getD (o'.transfer.src.map sw.cOvl.mem.cell)
      let copied := (o'.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) sw.cOvl.mem
      match b.counter with
      | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
      | _ => copied
    have hstepOvl : step (RingHandoff.launch w vals) sw.cOvl (.delivery o'.start)
        { sw.cOvl with
          mem := memOvl
          pending := pre' ++ post'
          history := sw.cOvl.history ++ [.delivered o'.owner o'.transfer o'.start] } :=
      step.deliver hpendOvl hbound' hcounter' hordered' hdisj' hacc' hfree'
    obtain ⟨st2, inv2⟩ := inv_step sim.invOvl hstepOvl
    have hstPEq : ∀ r'' s'' q'', st2.stP r'' s'' q'' = sw.st.stP r'' s'' q'' := fun r'' s'' q'' =>
      prodPC_inj' ((inv2.pcProd r'' s'' q'').symm.trans (sim.invOvl.pcProd r'' s'' q''))
    have hstREq : ∀ r'', st2.stR r'' = sw.st.stR r'' := fun r'' =>
      ringPC_inj' ((inv2.pcRing r'').symm.trans (sim.invOvl.pcRing r''))
    have hmemEq' :
        (let data := o.values.getD (o.transfer.src.map cSeq1.mem.cell)
         let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) cSeq1.mem
         match b.counter with
         | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
         | _ => copied) = memOvl := by
      dsimp only [memOvl]; rw [hoEq, sim.memEq]
    refine sim_extend_one sim hstepOvl inv2 rfl rfl (by rw [hoEq]; rfl) hmemEq' ?_ sw.seqPh ?_ ?_ ?_ ?_
      (fun _ => le_refl _) (fun _ _ => ⟨id, id⟩)
      (fun _ _ _ _ h => by cases h) (fun _ _ _ h => by cases h)
    · rw [hpreEq, hpostEq, ← List.map_append]
      apply List.map_congr_left; intro x hx
      have hxMem : x ∈ sw.cOvl.pending := by
        rw [hpendOvl]
        rcases List.mem_append.mp hx with h1 | h2
        · simp [h1]
        · simp [h2]
      obtain ⟨r'', h'', sI'', hinf'', rfl⟩ := (sim.invOvl.pendingMem x).mp hxMem
      obtain ⟨hinitGet, _, _⟩ := sim.invOvl.histXferInit r'' h'' sI'' (Or.inl hinf'')
      simp [Function.update_of_ne (Nat.ne_of_lt (List.getElem?_eq_some_iff.mp hinitGet).1)]
    · intro r'' s'' q''; rw [hstPEq r'' s'' q'']; exact sim.pcProd r'' s'' q''
    · intro r''; exact sim.pcRing r''
    · exact sim.pcOther
    · intro r''; rw [hstREq r'', sim.phMatch r'']

/-- Every reachable configuration of `seqLaunch w vals` from cleared flags and
valid K21 environment simulates to a reachable configuration of `RingHandoff.launch w vals`. -/
theorem seq_sim_overlapped {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (seqLaunch w vals) ((seqLaunch w vals).initial init) sched final) :
    ∃ sw, SimAt w vals init final sw := by
  have go : ∀ {c1 c2 cs}, Run (seqLaunch w vals) c1 cs c2 →
      ∀ {sw1}, SimAt w vals init c1 sw1 → ∃ sw2, SimAt w vals init c2 sw2 := by
    intro c1 c2 cs r
    induction r with
    | nil => intro sw1 sim; exact ⟨sw1, sim⟩
    | cons stp _ ih =>
      intro sw1 sim
      obtain ⟨swMid, simMid⟩ := sim_step hClr hEnv sim stp
      exact ih simMid
  obtain ⟨sw0, sim0⟩ := sim_initial (w := w) (vals := vals) hClr hEnv
  exact go run sim0

/-- Non-overlap separation property of `seqLaunch`: while ANY local GEMM chunk `s`
on rank `r` has counter `< 2`, `ring r` has initiated zero ring transfers and
executed zero K21 segments (local GEMM completes before reduce-scatter starts on `r`). -/
theorem seq_non_overlap {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (seqLaunch w vals) ((seqLaunch w vals).initial init) sched final)
    (r s : Fin 4) {n : Nat}
    (hcnt : (final.mem.cell (cntAddr r s)).readAs .nat = some n) (hlt : n < 2) :
    (∀ (h : Fin 3) (x : Occurrence), x ∈ final.history →
      x.event? ≠ some (ring r, .initiate (ringTransfer r h))) ∧
    (∀ (k : Fin 3) (j : Nat),
      let sk := segOf r ⟨k.val + 1, by omega⟩
      final.history[j]? ≠
        some (.segment (ring r)
          {inAddr r sk Bool.false, inAddr r sk Bool.true, redAddr r sk Bool.false, redAddr r sk Bool.true}
          (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
           else {redAddr r sk Bool.false, redAddr r sk Bool.true}))) := by
  obtain ⟨sw, sim⟩ := seq_sim_overlapped hClr hEnv run
  have hcntEq := sim.invOvl.cntCell r s
  rw [sim.memEq, hcntEq] at hcnt
  change some (cntCount sw.st r s) = some n at hcnt
  cases Option.some.inj hcnt
  have hnotPub : ¬ pubDone sw.st r s := by
    rintro ⟨q, hw, _⟩
    have hws := sim.invOvl.winnerSome r s q hw
    have h2 : cntCount sw.st r s = 2 := by
      cases q <;> simp only [cntCount, Bool.not_false, Bool.not_true] at hws ⊢ <;> split_ifs <;> omega
    omega
  have hseqLt8 : (sw.seqPh r).val < 8 := by
    by_contra hge
    have hge8 : 8 ≤ (sw.seqPh r).val := Nat.le_of_not_lt hge
    have hseg : segOf r (stageOf r s) = s := segOf_stageOf r s
    generalize hhk : stageOf r s = hk at hseg
    fin_cases hk
    · have hge2 : 2 ≤ (sw.st.stR r).val := by
        rw [sim.phMatch r]
        generalize hp : sw.seqPh r = p at hge8 ⊢
        fin_cases p <;> simp [ovlPhOfSeq] at hge8 ⊢
      have hp0 := sim.invOvl.ringWaitIn r ⟨0, by decide⟩ (by simp [waitInDonePh]; exact hge2)
      rw [hseg] at hp0; exact hnotPub hp0
    · have hp1 := sim.earlyPub r ⟨0, by decide⟩ (by omega)
      rw [hseg] at hp1; exact hnotPub hp1
    · have hp2 := sim.earlyPub r ⟨1, by decide⟩ (by omega)
      rw [hseg] at hp2; exact hnotPub hp2
    · have hp3 := sim.earlyPub r ⟨2, by decide⟩ (by omega)
      rw [hseg] at hp3; exact hnotPub hp3
  have hovlLe2 : (sw.st.stR r).val ≤ 2 := by
    rw [sim.phMatch r]
    generalize hp : sw.seqPh r = p at hseqLt8 ⊢
    fin_cases p <;> simp [ovlPhOfSeq] at hseqLt8 ⊢
  constructor
  · intro h x hx hEv
    obtain ⟨j, hjLt, rfl⟩ := List.mem_iff_getElem.mp hx
    have hj : final.history[j]? = some final.history[j] := List.getElem?_eq_getElem hjLt
    rcases sim.seqHistSurj j final.history[j] hj with ⟨i', hi', _, hmap⟩ | ⟨r', hseg | ⟨k', hw⟩⟩
    · have hi'Some : sw.cOvl.history[i']? = some sw.cOvl.history[i'] := List.getElem?_eq_getElem hi'
      have hoccEq := sim.mapOcc i' hi' sw.cOvl.history[i'] hi'Some
      rw [hmap, hj] at hoccEq
      have hEvOvl : sw.cOvl.history[i'].event? = some (ring r, .initiate (ringTransfer r h)) := by
        rw [← remapOcc_event sw.idxMap, ← Option.some.inj hoccEq]; exact hEv
      rcases sim.invOvl.histAllowed i' _ hi'Some with
        ⟨_, _, _, h0⟩ | ⟨_, _, _, h0⟩ | ⟨_, _, _, h0⟩ | ⟨_, _, _, h0⟩ | ⟨_, h0⟩ |
        ⟨_, _, h0⟩ | ⟨_, _, h0⟩ | ⟨_, _, h0⟩ | ⟨r2, h2, h0⟩ | ⟨_, _, _, h0⟩
      all_goals rw [h0] at hEvOvl; simp [Occurrence.event?, prodRmwEmit, prodSetEmit, waitInEmit, waitRedEmit, putEmit] at hEvOvl
      obtain ⟨hrEq, htrEq⟩ := hEvOvl
      have hrEq' : r2 = r := ring_inj hrEq; subst hrEq'
      have hdst := congrArg Transfer.dst htrEq
      simp only [ringTransfer, List.cons.injEq] at hdst
      obtain ⟨_, hsEq, _⟩ := redAddr_inj hdst.1
      have hstEq := congrArg (stageOf r2) hsEq
      rw [stageOf_segOf, stageOf_segOf] at hstEq
      have hhEq : h2 = h := Fin.ext (by simpa using congrArg Fin.val hstEq)
      subst hhEq
      rw [h0] at hi'Some
      have hnotSt : sw.st.xfer r2 h2 = .notStarted :=
        (sim.invOvl.xferNotStarted r2 h2).mp (by fin_cases h2 <;> simp [putDonePh] <;> omega)
      rcases sim.invOvl.uniqInit i' r2 h2 hi'Some with hinf | ⟨_, hdel⟩
      · rw [hnotSt] at hinf; cases hinf
      · rw [hnotSt] at hdel; cases hdel
    · rw [hseg] at hEv; simp [Occurrence.event?] at hEv
    · rw [hw] at hEv; simp [Occurrence.event?, waitInEmit] at hEv
  · intro k j sk hj
    rcases sim.seqHistSurj j _ hj with ⟨i', hi', _, hmap⟩ | ⟨r', hseg | ⟨k', hw⟩⟩
    · have hi'Some : sw.cOvl.history[i']? = some sw.cOvl.history[i'] := List.getElem?_eq_getElem hi'
      have hoccEq := sim.mapOcc i' hi' sw.cOvl.history[i'] hi'Some
      rw [hmap, hj] at hoccEq
      have hrem := Option.some.inj hoccEq
      cases hco : sw.cOvl.history[i'] with
      | segment a0 r0 w0 =>
        rw [hco] at hrem; simp only [remapOcc] at hrem
        rw [← hrem] at hco; rw [hco] at hi'Some
        have hk21 := sim.invOvl.uniqK21 i' r k hi'Some
        fin_cases k <;> simp [k21DonePh] at hk21 <;> omega
      | issued _ _ => rw [hco] at hrem; cases hrem
      | delivered _ _ _ => rw [hco] at hrem; cases hrem
    · simp only [Occurrence.segment.injEq] at hseg
      have hmem : inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false ∈ (∅ : Set Addr) := by
        rw [← hseg.2.1]; exact Or.inl rfl
      exact hmem
    · cases hw

#axiomsClean seq_sound_launch
#axiomsClean seq_sim_overlapped
#axiomsClean seq_non_overlap
#print_trust_assumptions seq_sound_launch
#print_trust_assumptions seq_sim_overlapped
#print_trust_assumptions seq_non_overlap

end
end VeriTile.Bench.Equiv.GemmRsOverlap
