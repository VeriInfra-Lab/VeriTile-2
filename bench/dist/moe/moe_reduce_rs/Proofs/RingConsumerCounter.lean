-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,723-726
-- Licence: MIT
-- Changes: counter invariants for both producer counters (`counter[r]`) and 2-CTA ring counters (`rs_counter[r, seg]`), excluding all `stuck` stages
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerFoot

/-! Step 2 of the D4 ring consumer (#187, Option A2): counter invariants (`CInv`) for the
2-CTA/rank D4 ring consumer launch (`RingConsumerSound.launch`).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- Producer counters `counterAddr r` (`moe_reduce_rs.py:243–246, 324–327`): while any
  producer of rank `r` has not yet fired its counter RMW, `counterAddr r` holds `.of .nat n`
  where `n ∈ {0, 1}` is the number that have, and no producer of rank `r` is in its
  last-arriver (`rmw true` / `ready`) stages.
- Ring counters `rsCounterAddr r (peerOf r)` (round 0) and `rsCounterAddr r r` (round 1,
  repaired `CounterRepair.ring` at `moe_reduce_rs.py:723–726`): `rs_counter` is never reset
  in-kernel, so each slot always holds `.of .nat n` where `n ∈ {0, 1, 2}` is the number of
  rank-`r` consumer CTAs that have fired that round's RMW.
- `cinv_run` and `guard_reachable_all`: from `hstart`, `CounterZero`, and `RsCounterZero`,
  every RMW reads `0` or `1`, no agent ever reaches `.prod .stuck` or `.ring .stuck`, and
  every ready agent satisfies its stage invariant `Inv`. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerCounter
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile.Bench.MoeReduceRS.RingConsumerGuards
open VeriTile.Bench.MoeReduceRS.RingConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
  (writeAddr rmw_fire rmwView rmwEvent RmwView)
open private bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### Compiled RMW groups (producer + ring round 0 & round 1) -/

def rsRmwEvent (r seg : Nat) : Event :=
  .access .update (rsCounterAddr r seg) (.atomic .sys .acqRel)

theorem prod_rmw_group (keep : Bool) (r j : Fin 2) : ∃ f : MemCell → MemCell,
    grpOf keep (.prod r j) (.prod .start) = some (⟨prodAgent r j, rmwEvent r, .update f⟩, []) ∧
      f (.of .nat 0) = .of .nat 1 ∧ f (.of .nat 1) = .of .nat 2 := by
  obtain ⟨f, hf, h0, h1⟩ := A2AConsumerCounter.rmw_group keep r j
  exact ⟨f, hf, h0, h1⟩

private theorem ring_rmw0_view (r pid : Fin 2) :
    rmwView (ringGroup r pid .r0ComputePub) =
      some (ringAgent r pid, rsRmwEvent r (peerOf r), [], .of .nat 1, .of .nat 2) := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

private theorem ring_rmw1_view (r pid : Fin 2) :
    rmwView (ringGroup r pid .r1ComputePub) =
      some (ringAgent r pid, rsRmwEvent r r, [], .of .nat 1, .of .nat 2) := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem ring_rmw0_group (keep : Bool) (r pid : Fin 2) : ∃ f : MemCell → MemCell,
    grpOf keep (.ring r pid) (.ring .r0ComputePub) =
      some (⟨ringAgent r pid, rsRmwEvent r (peerOf r), .update f⟩, []) ∧
      f (.of .nat 0) = .of .nat 1 ∧ f (.of .nat 1) = .of .nat 2 := by
  have h := ring_rmw0_view r pid
  show ∃ f, ringGroup r pid .r0ComputePub = _ ∧ _
  rcases hg : ringGroup r pid .r0ComputePub with _ | ⟨⟨a, e, d⟩, t⟩
  · rw [hg] at h; cases h
  · rw [hg] at h
    cases d with
    | update f =>
      simp only [rmwView, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl, h0, h1⟩ := h
      exact ⟨f, rfl, h0, h1⟩
    | _ => simp [rmwView, MemCell.of] at h

theorem ring_rmw1_group (keep : Bool) (r pid : Fin 2) : ∃ f : MemCell → MemCell,
    grpOf keep (.ring r pid) (.ring .r1ComputePub) =
      some (⟨ringAgent r pid, rsRmwEvent r r, .update f⟩, []) ∧
      f (.of .nat 0) = .of .nat 1 ∧ f (.of .nat 1) = .of .nat 2 := by
  have h := ring_rmw1_view r pid
  show ∃ f, ringGroup r pid .r1ComputePub = _ ∧ _
  rcases hg : ringGroup r pid .r1ComputePub with _ | ⟨⟨a, e, d⟩, t⟩
  · rw [hg] at h; cases h
  · rw [hg] at h
    cases d with
    | update f =>
      simp only [rmwView, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl, h0, h1⟩ := h
      exact ⟨f, rfl, h0, h1⟩
    | _ => simp [rmwView, MemCell.of] at h

/-! ### Generic preservation of non-written cells across `FireGroup` -/

theorem fire_cell_ne {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option MemCell} (fire : Fire l s x mem pend v)
    {q : Addr} (hq : writeAddr x.event ≠ some q) : mem.cell q = s.mem.cell q := by
  cases fire with
  | load => rfl
  | store a p m v =>
    exact l.cells.read_other _ _ _ _ fun e => hq (by rw [e]; rfl)
  | update a p m f =>
    exact l.cells.read_other _ _ _ _ fun e => hq (by rw [e]; rfl)
  | fence => rfl
  | wait => rfl
  | bump a b old _ =>
    unfold bumpMem
    split
    · rename_i p hp
      exact l.cells.read_other _ _ _ _ fun e => hq (by simp [writeAddr, hp, e])
    · rfl
  | discardAdd a p n m old _ =>
    exact l.cells.read_other _ _ _ _ fun e => hq (by rw [e]; rfl)
  | initiate => rfl

theorem fireGroup_cell_ne {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {xs : List Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m xs final vs) {q : Addr}
    (hq : ∀ x ∈ xs, writeAddr x.event ≠ some q) : final.mem.cell q = m.mem.cell q := by
  induction g with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    rw [ih (fun x hx => hq x (List.mem_cons_of_mem _ hx))]
    exact fire_cell_ne fire (hq _ (by simp))

/-- Exact `writeAddr` of every group emitted in `RingConsumerSound.launch`. -/
theorem grp_writeAddr_cases {keep : Bool} {x : Who} {p : PC} {h : Emission} {t : List Emission}
    (hg : grpOf keep x p = some (h, t)) {e : Emission} (he : e ∈ h :: t) {q : Addr}
    (hw : writeAddr e.event = some q) :
    (∃ r j : Fin 2, x = .prod r j ∧ p = .prod .start ∧ q = counterAddr r) ∨
    (∃ r j : Fin 2, x = .prod r j ∧ p = .prod (.rmw Bool.true) ∧ q = readyAddr r) ∨
    (∃ r pid : Fin 2, x = .ring r pid ∧ p = .ring .r0ComputePub ∧ q = rsCounterAddr r (peerOf r)) ∨
    (∃ r pid : Fin 2, x = .ring r pid ∧ p = .ring (.r0Branch Bool.true) ∧ q = symmSignalAddr (peerOf r) (peerOf r)) ∨
    (∃ r pid : Fin 2, x = .ring r pid ∧ p = .ring .r1ComputePub ∧ q = rsCounterAddr r r) ∨
    (∃ r pid : Fin 2, x = .ring r pid ∧ p = .ring (.r1Branch Bool.true) ∧ q = symmSignalAddr (peerOf r) r) := by
  cases x with
  | prod r j =>
    cases p with
    | ring _ => cases hg
    | prod s =>
      have G := prod_groups keep r j
      cases s with
      | start =>
        obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
        rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        simp only [List.mem_singleton] at he; subst he
        simp [writeAddr, rmwEvent] at hw; subst hw
        exact .inl ⟨r, j, rfl, rfl, rfl⟩
      | rmw last =>
        cases last
        · change prodGroup keep r j (.rmw Bool.false) = _ at hg; rw [G.2.2.1] at hg; cases hg
        · change prodGroup keep r j (.rmw Bool.true) = _ at hg
          have hG := G.2.1; rw [hg] at hG
          simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hG
          obtain ⟨-, hev, rfl⟩ := hG
          simp only [List.mem_singleton] at he; subst he
          rw [hev] at hw; simp [writeAddr] at hw; subst hw
          exact .inr (.inl ⟨r, j, rfl, rfl, rfl⟩)
      | ready => change prodGroup keep r j .ready = _ at hg; rw [G.2.2.2.1] at hg; cases hg
      | stuck => change prodGroup keep r j .stuck = _ at hg; rw [G.2.2.2.2] at hg; cases hg
  | ring r pid =>
    cases p with
    | prod _ => cases hg
    | ring s =>
      cases s with
      | ready =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he; cases hw
      | r0ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
        rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        simp only [List.mem_singleton] at he; subst he
        simp [writeAddr, rsRmwEvent] at hw; subst hw
        exact .inr (.inr (.inl ⟨r, pid, rfl, rfl, rfl⟩))
      | r0Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he; cases hw
      | r0Branch last =>
        cases last
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
          obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he; cases hw
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
          obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
          simp [writeAddr] at hw; subst hw
          exact .inr (.inr (.inr (.inl ⟨r, pid, rfl, rfl, rfl⟩)))
      | r1Wait =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he; cases hw
      | r1PhaseArr =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he; cases hw
      | r1PhaseWait =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he; cases hw
      | r1ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep r pid
        rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        simp only [List.mem_singleton] at he; subst he
        simp [writeAddr, rsRmwEvent] at hw; subst hw
        exact .inr (.inr (Or.inr <| by exact .inr (.inl ⟨r, pid, rfl, rfl, rfl⟩)))
      | r1Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he; cases hw
      | r1Branch last =>
        cases last
        · cases hg
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
          obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
          simp [writeAddr] at hw; subst hw
          exact .inr (.inr (.inr (.inr (.inr ⟨r, pid, rfl, rfl, rfl⟩))))
      | done => cases hg
      | stuck => cases hg

/-! ### Pending predicates and counter counts -/

/-- Whether a producer cursor has not yet fired its counter RMW. -/
def PendPC (keep : Bool) (r j : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.prod .start)) => True
  | some (.waiting h t k) =>
      grpOf keep (.prod r j) (.prod .start) = some (h, t) ∧ k = (stagesOf keep (.prod r j)).cont (.prod .start)
  | _ => False

def PendP (keep : Bool) (s : Config PC) (r j : Fin 2) : Prop :=
  PendPC keep r j (s.pc (prodAgent r j))

/-- Whether a producer cursor is NOT in a last-arriver (`rmw true` or `ready`) state. -/
def NotLastPC (keep : Bool) (r j : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.prod (.rmw Bool.true))) => False
  | some (.ready (.prod .ready)) => False
  | some (.waiting h t k) =>
      ¬ (grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t) ∧
         k = (stagesOf keep (.prod r j)).cont (.prod (.rmw Bool.true)))
  | _ => True

def NotLastP (keep : Bool) (s : Config PC) (r j : Fin 2) : Prop :=
  NotLastPC keep r j (s.pc (prodAgent r j))

/-- Whether an `RPC` stage is before or at round 0's `rs_counter` RMW. -/
def isPreR0 : RPC → Bool
  | .ready | .r0ComputePub => Bool.true
  | _ => Bool.false

/-- Whether an `RPC` stage is before or at round 1's `rs_counter` RMW. -/
def isPreR1 : RPC → Bool
  | .ready | .r0ComputePub | .r0Fence | .r0Branch _ | .r1Wait | .r1PhaseArr | .r1PhaseWait | .r1ComputePub => Bool.true
  | _ => Bool.false

/-- Whether a ring CTA `(r, pid)` has not yet fired its round-0 `rs_counter` RMW. -/
def PendR0C (r pid : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring s)) => isPreR0 s = Bool.true
  | some (.waiting h t k) =>
      ∃ s, isPreR0 s = Bool.true ∧ ringGroup r pid s = some (h, t) ∧ k = (stagesOf Bool.false (.ring r pid)).cont (.ring s)
  | _ => False

def PendR0 (s : Config PC) (r pid : Fin 2) : Prop :=
  PendR0C r pid (s.pc (ringAgent r pid))

/-- Whether a ring CTA `(r, pid)` has not yet fired its round-1 `rs_counter` RMW. -/
def PendR1C (r pid : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring s)) => isPreR1 s = Bool.true
  | some (.waiting h t k) =>
      ∃ s, isPreR1 s = Bool.true ∧ ringGroup r pid s = some (h, t) ∧ k = (stagesOf Bool.false (.ring r pid)).cont (.ring s)
  | _ => False

def PendR1 (s : Config PC) (r pid : Fin 2) : Prop :=
  PendR1C r pid (s.pc (ringAgent r pid))

open Classical in
def countP (keep : Bool) (s : Config PC) (r : Fin 2) : Nat :=
  (if PendP keep s r 0 then 0 else 1) + (if PendP keep s r 1 then 0 else 1)

open Classical in
def countR0 (s : Config PC) (r : Fin 2) : Nat :=
  (if PendR0 s r 0 then 0 else 1) + (if PendR0 s r 1 then 0 else 1)

open Classical in
def countR1 (s : Config PC) (r : Fin 2) : Nat :=
  (if PendR1 s r 0 then 0 else 1) + (if PendR1 s r 1 then 0 else 1)

private theorem ringCont_eq (keep : Bool) (r pid : Fin 2) (p : PC) :
    (stagesOf keep (.ring r pid)).cont p = (stagesOf Bool.false (.ring r pid)).cont p := rfl

private theorem fin2_other (i : Fin 2) : ∀ j : Fin 2, j ≠ i → (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) := by
  intro j h; fin_cases i <;> fin_cases j <;> simp_all

private theorem count_inc_of_flip {P Q : Fin 2 → Prop} [DecidablePred P] [DecidablePred Q] {i : Fin 2}
    (hPi : P i) (hQi : ¬ Q i) (hoth : ∀ j : Fin 2, j ≠ i → (P j ↔ Q j)) :
    ((if Q 0 then 0 else 1) + (if Q 1 then 0 else 1)) =
      ((if P 0 then 0 else 1) + (if P 1 then 0 else 1)) + 1 ∧
    ((if P 0 then 0 else 1) + (if P 1 then 0 else 1)) < 2 := by
  fin_cases i
  · change P 0 at hPi; change ¬ Q 0 at hQi
    have h1 := hoth 1 (by decide)
    by_cases hP1 : P 1
    · have hQ1 : Q 1 := h1.mp hP1
      rw [if_pos hPi, if_neg hQi, if_pos hP1, if_pos hQ1]; omega
    · have hQ1 : ¬ Q 1 := fun h => hP1 (h1.mpr h)
      rw [if_pos hPi, if_neg hQi, if_neg hP1, if_neg hQ1]; omega
  · change P 1 at hPi; change ¬ Q 1 at hQi
    have h0 := hoth 0 (by decide)
    by_cases hP0 : P 0
    · have hQ0 : Q 0 := h0.mp hP0
      rw [if_pos hPi, if_neg hQi, if_pos hP0, if_pos hQ0]; omega
    · have hQ0 : ¬ Q 0 := fun h => hP0 (h0.mpr h)
      rw [if_pos hPi, if_neg hQi, if_neg hP0, if_neg hQ0]; omega

private theorem count_eq_of_iff {P Q : Fin 2 → Prop} [DecidablePred P] [DecidablePred Q]
    (h : ∀ j : Fin 2, P j ↔ Q j) :
    ((if Q 0 then 0 else 1) + (if Q 1 then 0 else 1)) =
      ((if P 0 then 0 else 1) + (if P 1 then 0 else 1)) := by
  have h0 := h 0; have h1 := h 1
  by_cases a : P 0 <;> by_cases b : P 1
  · rw [if_pos a, if_pos b, if_pos (h0.mp a), if_pos (h1.mp b)]
  · rw [if_pos a, if_neg b, if_pos (h0.mp a), if_neg (mt h1.mpr b)]
  · rw [if_neg a, if_pos b, if_neg (mt h0.mpr a), if_pos (h1.mp b)]
  · rw [if_neg a, if_neg b, if_neg (mt h0.mpr a), if_neg (mt h1.mpr b)]

/-- Distinctness of `ringGroup` across distinct `isPreR0` / `isPreR1` stages (by `actor` & `event`). -/
private theorem ringGroup_r0_ne_other (r pid : Fin 2) {s : RPC} {h : Emission} {t : List Emission}
    (hs1 : ringGroup r pid .r0ComputePub = some (h, t)) (hs2 : ringGroup r pid s = some (h, t)) :
    s = .r0ComputePub := by
  obtain ⟨f, hf, -, -⟩ := ring_rmw0_group Bool.false r pid
  change ringGroup r pid .r0ComputePub = _ at hf
  rw [hf] at hs1; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hs1)
  cases s with
  | r0ComputePub => rfl
  | r1ComputePub =>
    obtain ⟨f', hf', -, -⟩ := ring_rmw1_group Bool.false r pid
    change ringGroup r pid .r1ComputePub = _ at hf'
    rw [hf'] at hs2
    have hev := congrArg (fun x => x.1.event) (Option.some.inj hs2)
    simp only [rsRmwEvent, Event.access.injEq, rsCounterAddr, Addr.mk.injEq] at hev
    fin_cases r <;> simp [peerOf] at hev
  | ready | r0Fence | r0Branch _ | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | r1Branch _ | done | stuck =>
    try (rename_i last; cases last)
    all_goals simp [ringGroup, rsRmwEvent] at hs2

private theorem ringGroup_r1_ne_other (r pid : Fin 2) {s : RPC} {h : Emission} {t : List Emission}
    (hs1 : ringGroup r pid .r1ComputePub = some (h, t)) (hs2 : ringGroup r pid s = some (h, t)) :
    s = .r1ComputePub := by
  obtain ⟨f, hf, -, -⟩ := ring_rmw1_group Bool.false r pid
  change ringGroup r pid .r1ComputePub = _ at hf
  rw [hf] at hs1; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hs1)
  cases s with
  | r1ComputePub => rfl
  | r0ComputePub =>
    obtain ⟨f', hf', -, -⟩ := ring_rmw0_group Bool.false r pid
    change ringGroup r pid .r0ComputePub = _ at hf'
    rw [hf'] at hs2
    have hev := congrArg (fun x => x.1.event) (Option.some.inj hs2)
    simp only [rsRmwEvent, Event.access.injEq, rsCounterAddr, Addr.mk.injEq] at hev
    fin_cases r <;> simp [peerOf] at hev
  | ready | r0Fence | r0Branch _ | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | r1Branch _ | done | stuck =>
    try (rename_i last; cases last)
    all_goals simp [ringGroup, rsRmwEvent] at hs2

private theorem ringGroup_eq_stage (r pid : Fin 2) {s s' : RPC} {h : Emission} {t : List Emission}
    (hs1 : ringGroup r pid s = some (h, t)) (hs2 : ringGroup r pid s' = some (h, t))
    (hpre : isPreR0 s = Bool.true) (hpre' : isPreR0 s' = Bool.false) : False := by
  cases s <;> simp [isPreR0] at hpre
  · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1
    obtain ⟨rfl, rfl⟩ := hs1
    cases s' <;> simp [isPreR0] at hpre'
    all_goals (try rename_i last; cases last)
    all_goals try (simp [ringGroup] at hs2; done)
    obtain ⟨f', hf', -, -⟩ := ring_rmw1_group Bool.false r pid
    change ringGroup r pid .r1ComputePub = _ at hf'
    rw [hf'] at hs2; simp [rsRmwEvent] at hs2
  · have := ringGroup_r0_ne_other r pid hs1 hs2
    subst this; simp [isPreR0] at hpre'

private theorem ringGroup_eq_stage1 (r pid : Fin 2) {s s' : RPC} {h : Emission} {t : List Emission}
    (hs1 : ringGroup r pid s = some (h, t)) (hs2 : ringGroup r pid s' = some (h, t))
    (hk : (stagesOf Bool.false (.ring r pid)).cont (.ring s) = (stagesOf Bool.false (.ring r pid)).cont (.ring s'))
    (hpre : isPreR1 s = Bool.true) (hpre' : isPreR1 s' = Bool.false) : False := by
  cases s' <;> simp [isPreR1] at hpre'
  · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs2
    obtain ⟨rfl, rfl⟩ := hs2
    cases s <;> simp [isPreR1] at hpre
    all_goals (try rename_i last2; cases last2)
    all_goals try (simp [ringGroup] at hs1; done)
    · obtain ⟨f', hf', -, -⟩ := ring_rmw0_group Bool.false r pid
      change ringGroup r pid .r0ComputePub = _ at hf'; rw [hf'] at hs1; simp [rsRmwEvent] at hs1
    · have hc := congrFun hk []
      simp [stagesOf, ringPC, localStages, ringCont] at hc
    · obtain ⟨f', hf', -, -⟩ := ring_rmw1_group Bool.false r pid
      change ringGroup r pid .r1ComputePub = _ at hf'; rw [hf'] at hs1; simp [rsRmwEvent] at hs1
  · rename_i last; cases last
    · cases hs2
    · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs2
      obtain ⟨rfl, rfl⟩ := hs2
      cases s <;> simp [isPreR1] at hpre
      all_goals (try rename_i last2; cases last2)
      all_goals try (simp [ringGroup] at hs1; done)
      · obtain ⟨f', hf', -, -⟩ := ring_rmw0_group Bool.false r pid
        change ringGroup r pid .r0ComputePub = _ at hf'; rw [hf'] at hs1; simp [rsRmwEvent] at hs1
      · simp [ringGroup] at hs1; fin_cases r <;> simp [peerOf] at hs1
      · obtain ⟨f', hf', -, -⟩ := ring_rmw1_group Bool.false r pid
        change ringGroup r pid .r1ComputePub = _ at hf'; rw [hf'] at hs1; simp [rsRmwEvent] at hs1
  · cases hs2
  · cases hs2

private theorem prodGroup_start_ne_rmwTrue (keep : Bool) (r j : Fin 2) {h : Emission} {t : List Emission}
    (h1 : grpOf keep (.prod r j) (.prod .start) = some (h, t))
    (h2 : grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t)) : False := by
  obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
  rw [hf] at h1; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h1)
  have hG := (prod_groups keep r j).2.1
  change prodGroup keep r j (.rmw Bool.true) = _ at h2
  rw [h2] at hG
  simp [rmwEvent] at hG

private theorem prodGroup_eq_stage (keep : Bool) (r j : Fin 2) {s s' : PPC} {h : Emission} {t : List Emission}
    (h1 : grpOf keep (.prod r j) (.prod s) = some (h, t))
    (h2 : grpOf keep (.prod r j) (.prod s') = some (h, t)) : s = s' := by
  have G := prod_groups keep r j
  cases s <;> cases s' <;> (try rename_i b1; cases b1) <;> (try rename_i b2; cases b2)
  all_goals try rfl
  all_goals try (change prodGroup keep r j _ = _ at h1; rw [G.2.2.1] at h1; cases h1)
  all_goals try (change prodGroup keep r j _ = _ at h1; rw [G.2.2.2.1] at h1; cases h1)
  all_goals try (change prodGroup keep r j _ = _ at h1; rw [G.2.2.2.2] at h1; cases h1)
  all_goals try (change prodGroup keep r j _ = _ at h2; rw [G.2.2.1] at h2; cases h2)
  all_goals try (change prodGroup keep r j _ = _ at h2; rw [G.2.2.2.1] at h2; cases h2)
  all_goals try (change prodGroup keep r j _ = _ at h2; rw [G.2.2.2.2] at h2; cases h2)
  · exact (prodGroup_start_ne_rmwTrue keep r j h1 h2).elim
  · exact (prodGroup_start_ne_rmwTrue keep r j h2 h1).elim

/-! ### The combined counter invariant `CInv` -/

structure CInv (keep : Bool) (s : Config PC) : Prop where
  prodCnt : ∀ r : Fin 2, (∃ j : Fin 2, PendP keep s r j) →
    s.mem.cell (counterAddr r) = .of .nat (countP keep s r)
  prodNoLast : ∀ r j : Fin 2, (∃ j' : Fin 2, PendP keep s r j') → NotLastP keep s r j
  rsCnt0 : ∀ r : Fin 2, s.mem.cell (rsCounterAddr r (peerOf r)) = .of .nat (countR0 s r)
  rsCnt1 : ∀ r : Fin 2, s.mem.cell (rsCounterAddr r r) = .of .nat (countR1 s r)
  noStuck : ∀ x : Who, ∀ p, s.pc x.agent = some (.ready p) → ¬ IsStuck p

open Classical in
theorem cinv_init (keep : Bool) (w : CellWrites) (init : DistState)
    (hz : CounterZero init) (hrs : RsCounterZero init) :
    CInv keep ((launch keep w).initial init) where
  prodCnt r _ := by
    have hp : ∀ j : Fin 2, PendP keep ((launch keep w).initial init) r j := fun j => by
      simp only [PendP, Launch.initial, launch, show prodAgent r j = (Who.prod r j).agent from rfl,
        who?_agent, Option.map_some, startOf, PendPC]
    have hc : countP keep ((launch keep w).initial init) r = 0 := by
      unfold countP; rw [if_pos (hp 0), if_pos (hp 1)]
    rw [hc]; exact hz r
  prodNoLast r j _ := by
    simp only [NotLastP, Launch.initial, launch, show prodAgent r j = (Who.prod r j).agent from rfl,
      who?_agent, Option.map_some, startOf, NotLastPC]
  rsCnt0 r := by
    have hp : ∀ pid : Fin 2, PendR0 ((launch keep w).initial init) r pid := fun pid => by
      simp only [PendR0, Launch.initial, launch, show ringAgent r pid = (Who.ring r pid).agent from rfl,
        who?_agent, Option.map_some, startOf, PendR0C, isPreR0]
    have hc : countR0 ((launch keep w).initial init) r = 0 := by
      unfold countR0; rw [if_pos (hp 0), if_pos (hp 1)]
    rw [hc]
    have hr' : peerOf r < 2 := by fin_cases r <;> decide
    exact hrs r ⟨peerOf r, hr'⟩
  rsCnt1 r := by
    have hp : ∀ pid : Fin 2, PendR1 ((launch keep w).initial init) r pid := fun pid => by
      simp only [PendR1, Launch.initial, launch, show ringAgent r pid = (Who.ring r pid).agent from rfl,
        who?_agent, Option.map_some, startOf, PendR1C, isPreR1]
    have hc : countR1 ((launch keep w).initial init) r = 0 := by
      unfold countR1; rw [if_pos (hp 0), if_pos (hp 1)]
    rw [hc]; exact hrs r r
  noStuck x p hp := by
    simp only [Launch.initial, launch, who?_agent, Option.map_some, Option.some.injEq,
      VeriTile.Dist.Cursor.ready.injEq] at hp
    subst hp; cases x <;> simp [startOf, IsStuck]

private theorem peerOf_ne_self (r : Fin 2) : peerOf r ≠ r.val := by
  fin_cases r <;> decide

private theorem counterAddr_ne_other (r r' : Fin 2) (h : r ≠ r') : counterAddr r ≠ counterAddr r' := by
  intro e; apply h; exact Fin.ext (by simp [counterAddr] at e; exact e)

private theorem rsCounterAddr_inj {r1 s1 r2 s2 : Nat} (e : rsCounterAddr r1 s1 = rsCounterAddr r2 s2) :
    r1 = r2 ∧ s1 = s2 := by
  simp [rsCounterAddr] at e; exact e

open Classical in
private theorem cinv_step_seg {keep : Bool} {s u : Config PC} {x : Who} {p : PC}
    (hg : GInv keep s) (hc : CInv keep s)
    (atPC : s.pc x.agent = some (.ready p))
    (success : ((stagesOf keep x).program.segment p).run s.mem = some u.mem)
    (hpc : u.pc = Function.update s.pc x.agent (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor) :
    CInv keep u := by
  have hx := hg x; rw [atPC] at hx
  have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p atPC)
  have hPendP : ∀ r j, PendP keep u r j ↔ PendP keep s r j := by
    intro r j
    unfold PendP; rw [hpc]
    by_cases he : prodAgent r j = x.agent
    · have hx' : x = .prod r j := Who.agent_inj he.symm
      subst hx'
      rw [show (Who.prod r j).agent = prodAgent r j from rfl, Function.update_self]
      rw [show (Who.prod r j).agent = prodAgent r j from rfl] at atPC
      rw [atPC]
      cases p with
      | ring _ => exact hI.elim
      | prod ps =>
        cases ps with
        | start =>
          obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
          simp [PendPC, hf, fixedNext, Next.cursor]
        | rmw last =>
          cases last
          · simp [PendPC, grpOf, (prod_groups keep r j).2.2.1, fixedNext, Next.cursor]
          · cases hgp : grpOf keep (.prod r j) (.prod (.rmw Bool.true)) with
            | none => simp [PendPC, fixedNext, Next.cursor]
            | some ht =>
              simp only [fixedNext, Next.cursor, PendPC]
              exact ⟨fun h => (prodGroup_start_ne_rmwTrue keep r j h.1 hgp).elim, False.elim⟩
        | ready => simp [PendPC, grpOf, (prod_groups keep r j).2.2.2.1, fixedNext, Next.cursor]
        | stuck => exact hI.elim
    · rw [Function.update_of_ne he]
  have hPendR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := by
    intro r pid
    unfold PendR0; rw [hpc]
    by_cases he : ringAgent r pid = x.agent
    · have hx' : x = .ring r pid := Who.agent_inj he.symm
      subst hx'
      rw [show (Who.ring r pid).agent = ringAgent r pid from rfl, Function.update_self]
      rw [show (Who.ring r pid).agent = ringAgent r pid from rfl] at atPC
      rw [atPC]
      cases p with
      | prod _ => exact hI.elim
      | ring rs =>
        cases hgp : ringGroup r pid rs with
        | none =>
          have hnr : isPreR0 rs = Bool.false := by
            cases rs <;> (try rename_i last; cases last) <;> try rfl
            · simp [ringGroup] at hgp
            · obtain ⟨f, hf, -, -⟩ := ring_rmw0_group Bool.false r pid
              change ringGroup r pid .r0ComputePub = _ at hf; rw [hf] at hgp; cases hgp
          simp [PendR0C, grpOf, hgp, fixedNext, Next.cursor, hnr]
        | some ht =>
          simp only [grpOf, hgp, fixedNext, Next.cursor, PendR0C]
          constructor
          · rintro ⟨s', hs', hg', -⟩
            cases hpre : isPreR0 rs
            · exact (ringGroup_eq_stage r pid hg' hgp hs' hpre).elim
            · rfl
          · intro hpre
            exact ⟨rs, hpre, hgp, ringCont_eq keep r pid (.ring rs)⟩
    · rw [Function.update_of_ne he]
  have hPendR1 : ∀ r pid, PendR1 u r pid ↔ PendR1 s r pid := by
    intro r pid
    unfold PendR1; rw [hpc]
    by_cases he : ringAgent r pid = x.agent
    · have hx' : x = .ring r pid := Who.agent_inj he.symm
      subst hx'
      rw [show (Who.ring r pid).agent = ringAgent r pid from rfl, Function.update_self]
      rw [show (Who.ring r pid).agent = ringAgent r pid from rfl] at atPC
      rw [atPC]
      cases p with
      | prod _ => exact hI.elim
      | ring rs =>
        cases hgp : ringGroup r pid rs with
        | none =>
          have hnr : isPreR1 rs = Bool.false := by
            cases rs <;> (try rename_i last; cases last) <;> try rfl
            · simp [ringGroup] at hgp
            · obtain ⟨f, hf, -, -⟩ := ring_rmw0_group Bool.false r pid
              change ringGroup r pid .r0ComputePub = _ at hf; rw [hf] at hgp; cases hgp
            · simp [ringGroup] at hgp
            · simp [ringGroup] at hgp
            · simp [ringGroup] at hgp
            · simp [ringGroup] at hgp
            · simp [ringGroup] at hgp
            · simp [ringGroup] at hgp
            · obtain ⟨f, hf, -, -⟩ := ring_rmw1_group Bool.false r pid
              change ringGroup r pid .r1ComputePub = _ at hf; rw [hf] at hgp; cases hgp
          simp [PendR1C, grpOf, hgp, fixedNext, Next.cursor, hnr]
        | some ht =>
          simp only [grpOf, hgp, fixedNext, Next.cursor, PendR1C]
          constructor
          · rintro ⟨s', hs', hg', hk'⟩
            cases hpre : isPreR1 rs
            · exact (ringGroup_eq_stage1 r pid hg' hgp (hk'.symm.trans (ringCont_eq keep r pid (.ring rs))) hs' hpre).elim
            · rfl
          · intro hpre
            exact ⟨rs, hpre, hgp, ringCont_eq keep r pid (.ring rs)⟩
    · rw [Function.update_of_ne he]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro r ⟨j', hj'⟩
    have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP r j').mp hj'⟩
    have hne : footW x p (counterAddr r) = Bool.false := by
      refine footW_counter_ne r.isLt fun j hx hp => ?_
      subst hx; subst hp
      have hnl := hc.prodNoLast r j hps
      rw [NotLastP, show prodAgent r j = (Who.prod r j).agent from rfl, atPC] at hnl
      exact hnl
    rw [seg_keep hI success hne, hc.prodCnt r hps]
    congr 1; exact count_eq_of_iff (hPendP r)
  · intro r j ⟨j', hj'⟩
    have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP r j').mp hj'⟩
    have hnl := hc.prodNoLast r j hps
    unfold NotLastP; rw [hpc]
    by_cases he : prodAgent r j = x.agent
    · have hx' : x = .prod r j := Who.agent_inj he.symm
      subst hx'
      rw [show (Who.prod r j).agent = prodAgent r j from rfl, Function.update_self]
      rw [NotLastP, show prodAgent r j = (Who.prod r j).agent from rfl, atPC] at hnl
      cases p with
      | ring _ => exact hI.elim
      | prod ps =>
        cases ps with
        | start =>
          obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
          simp only [hf, fixedNext, Next.cursor, NotLastPC]
          rintro ⟨h1, -⟩; exact prodGroup_start_ne_rmwTrue keep r j hf h1
        | rmw last =>
          cases last
          · simp [NotLastPC, grpOf, (prod_groups keep r j).2.2.1, fixedNext, Next.cursor]
          · exact hnl.elim
        | ready => exact hnl.elim
        | stuck => exact hI.elim
    · rw [Function.update_of_ne he]; exact hnl
  · intro r
    rw [seg_keep hI success (footW_rsCounter x p r (peerOf r)), hc.rsCnt0 r]
    congr 1; exact count_eq_of_iff (hPendR0 r)
  · intro r
    rw [seg_keep hI success (footW_rsCounter x p r r), hc.rsCnt1 r]
    congr 1; exact count_eq_of_iff (hPendR1 r)
  · intro y q hq
    rw [hpc] at hq
    by_cases he : y.agent = x.agent
    · rw [he, Function.update_self] at hq
      cases hgp : grpOf keep x p <;> simp [hgp, fixedNext, Next.cursor] at hq
    · rw [Function.update_of_ne he] at hq
      exact hc.noStuck y q hq

open Classical in
private theorem cinv_step_fire {keep : Bool} {w : CellWrites} {s u : Config PC} {x : Who} {p : PC}
    {h : Emission} {t : List Emission} {final : Machine} {vs : List (Option MemCell)}
    (hc : CInv keep s)
    (atPC : s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p)))
    (hgp : grpOf keep x p = some (h, t))
    (events : FireGroup (launch keep w) x.agent s.toMachine (h :: t) final vs)
    (hmem : u.mem = final.mem)
    (hpc : u.pc = Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs)))) :
    CInv keep u := by
  cases x with
  | prod rx jx =>
    cases p with
    | ring _ => cases hgp
    | prod ps =>
      have G := prod_groups keep rx jx
      cases ps with
      | start =>
        obtain ⟨f, hf, hf0, hf1⟩ := prod_rmw_group keep rx jx
        rw [hf] at hgp; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hgp)
        obtain ⟨hvs, hwr, hoth⟩ := rmw_fire events
        change vs = [some (s.mem.cell (counterAddr rx))] at hvs
        change final.mem.cell (counterAddr rx) = f (s.mem.cell (counterAddr rx)) at hwr
        change ∀ q, q ≠ counterAddr rx → final.mem.cell q = s.mem.cell q at hoth
        have hPendX : PendP keep s rx jx := by
          rw [PendP, show prodAgent rx jx = (Who.prod rx jx).agent from rfl, atPC]
          exact ⟨hf, rfl⟩
        have hcnt : s.mem.cell (counterAddr rx) = .of .nat (countP keep s rx) :=
          hc.prodCnt rx ⟨jx, hPendX⟩
        have hPendP_oth : ∀ r j, (r, j) ≠ (rx, jx) → (PendP keep u r j ↔ PendP keep s r j) := by
          intro r j hne
          have hneA : prodAgent r j ≠ (Who.prod rx jx).agent := fun e =>
            hne (by have := Who.agent_inj (w := .prod r j) (w' := .prod rx jx) e; cases this; rfl)
          rw [PendP, hpc, Function.update_of_ne hneA]; rfl
        have hNotPendX : ¬ PendP keep u rx jx := by
          rw [PendP, hpc, show prodAgent rx jx = (Who.prod rx jx).agent from rfl, Function.update_self]
          simp only [stagesOf, prodPC, localStages, PendPC]
          by_cases h0 : vs = [some (lastVal Bool.false)]
          · simp [prodCont, h0]
          · by_cases h1 : vs = [some (lastVal Bool.true)]
            · simp [prodCont, h1, lastVal_ne]
            · simp [prodCont, h0, h1]
        have hflip := count_inc_of_flip (P := PendP keep s rx) (Q := PendP keep u rx) hPendX hNotPendX
          (fun j hj => (hPendP_oth rx j (fun e => hj (Prod.mk.inj e).2)).symm)
        have hlt2 : countP keep s rx < 2 := hflip.2
        have hval : countP keep s rx = 0 ∨ countP keep s rx = 1 := by omega
        have hnext_ok : (stagesOf keep (.prod rx jx)).cont (.prod .start) vs =
            .prod (.rmw (decide (countP keep s rx = 1))) := by
          rw [hvs, hcnt]
          rcases hval with h0 | h1
          · rw [h0]; simp [stagesOf, prodPC, localStages, prodCont, lastVal]
          · rw [h1]; simp [stagesOf, prodPC, localStages, prodCont, lastVal]
            intro h; exact lastVal_ne h
        have hPendR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
          have hne : ringAgent r pid ≠ (Who.prod rx jx).agent := by simp [Who.agent, ringAgent, prodAgent]
          rw [PendR0, hpc, Function.update_of_ne hne]; rfl
        have hPendR1 : ∀ r pid, PendR1 u r pid ↔ PendR1 s r pid := fun r pid => by
          have hne : ringAgent r pid ≠ (Who.prod rx jx).agent := by simp [Who.agent, ringAgent, prodAgent]
          rw [PendR1, hpc, Function.update_of_ne hne]; rfl
        refine ⟨?_, ?_, ?_, ?_, ?_⟩
        · intro r ⟨j', hj'⟩
          rw [hmem]
          by_cases hr : r = rx
          · subst hr
            rw [hwr, hcnt, show countP keep u r = countP keep s r + 1 from hflip.1]
            rcases hval with h0 | h1
            · rw [h0]; exact hf0
            · rw [h1]; exact hf1
          · have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP_oth r j' (fun e => hr (Prod.mk.inj e).1)).mp hj'⟩
            rw [hoth _ (counterAddr_ne_other r rx hr), hc.prodCnt r hps]
            congr 1; exact count_eq_of_iff (fun j => hPendP_oth r j (fun e => hr (Prod.mk.inj e).1))
        · intro r j ⟨j', hj'⟩
          by_cases he : (r, j) = (rx, jx)
          · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
            have hne : j' ≠ j := fun e => hNotPendX (e ▸ hj')
            have hPj' : PendP keep s r j' := (hPendP_oth r j' (fun e => hne (Prod.mk.inj e).2)).mp hj'
            have hcnt0 : countP keep s r = 0 := by
              unfold countP
              fin_cases j <;> fin_cases j'
              · exact (hne rfl).elim
              · change PendP keep s r 0 at hPendX; change PendP keep s r 1 at hPj'
                rw [if_pos hPendX, if_pos hPj']
              · change PendP keep s r 1 at hPendX; change PendP keep s r 0 at hPj'
                rw [if_pos hPj', if_pos hPendX]
              · exact (hne rfl).elim
            rw [NotLastP, hpc, show prodAgent r j = (Who.prod r j).agent from rfl, Function.update_self, hnext_ok, hcnt0]
            simp [NotLastPC]
          · have hneA : prodAgent r j ≠ (Who.prod rx jx).agent := fun e =>
              he (by have := Who.agent_inj (w := .prod r j) (w' := .prod rx jx) e; cases this; rfl)
            have hps : ∃ j'', PendP keep s r j'' := by
              by_cases hr : r = rx
              · subst hr; exact ⟨jx, hPendX⟩
              · exact ⟨j', (hPendP_oth r j' (fun e => hr (Prod.mk.inj e).1)).mp hj'⟩
            rw [NotLastP, hpc, Function.update_of_ne hneA]
            exact hc.prodNoLast r j hps
        · intro r
          rw [hmem, hoth _ (by simp [rsCounterAddr, counterAddr]), hc.rsCnt0 r]
          congr 1; exact count_eq_of_iff (hPendR0 r)
        · intro r
          rw [hmem, hoth _ (by simp [rsCounterAddr, counterAddr]), hc.rsCnt1 r]
          congr 1; exact count_eq_of_iff (hPendR1 r)
        · intro y q hq
          rw [hpc] at hq
          by_cases he : y.agent = (Who.prod rx jx).agent
          · rw [he, Function.update_self, hnext_ok] at hq
            cases hq; simp [IsStuck]
          · rw [Function.update_of_ne he] at hq; exact hc.noStuck y q hq
      | rmw last =>
        cases last
        · change prodGroup keep rx jx (.rmw Bool.false) = _ at hgp; rw [G.2.2.1] at hgp; cases hgp
        · have hcell_c : ∀ r : Fin 2, final.mem.cell (counterAddr r) = s.mem.cell (counterAddr r) := fun r =>
            fireGroup_cell_ne events fun e he hw => by
              rcases grp_writeAddr_cases hgp he hw with ⟨_, _, _, h1, _⟩ | ⟨_, _, _, _, h2⟩ |
                ⟨_, _, h3, _, _⟩ | ⟨_, _, h4, _, _⟩ | ⟨_, _, h5, _, _⟩ | ⟨_, _, h6, _, _⟩
              · cases h1
              · simp [readyAddr, counterAddr] at h2
              · cases h3
              · cases h4
              · cases h5
              · cases h6
          have hcell_rs : ∀ r seg : Nat, final.mem.cell (rsCounterAddr r seg) = s.mem.cell (rsCounterAddr r seg) := fun r seg =>
            fireGroup_cell_ne events fun e he hw => by
              rcases grp_writeAddr_cases hgp he hw with ⟨_, _, _, h1, _⟩ | ⟨_, _, _, _, h2⟩ |
                ⟨_, _, h3, _, _⟩ | ⟨_, _, h4, _, _⟩ | ⟨_, _, h5, _, _⟩ | ⟨_, _, h6, _, _⟩
              · cases h1
              · simp [readyAddr, rsCounterAddr] at h2
              · cases h3
              · cases h4
              · cases h5
              · cases h6
          have hPendP : ∀ r j, PendP keep u r j ↔ PendP keep s r j := fun r j => by
            rw [PendP, hpc]
            by_cases he : prodAgent r j = (Who.prod rx jx).agent
            · have hx' : Who.prod r j = .prod rx jx := Who.agent_inj he
              cases hx'
              rw [show prodAgent rx jx = (Who.prod rx jx).agent from rfl, Function.update_self]
              rw [PendP, show prodAgent rx jx = (Who.prod rx jx).agent from rfl, atPC]
              simp only [PendPC, stagesOf, prodPC, localStages, prodCont]
              exact ⟨False.elim, fun h => prodGroup_start_ne_rmwTrue keep rx jx h.1 hgp⟩
            · rw [Function.update_of_ne he]; rfl
          have hPendR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
            have hne : ringAgent r pid ≠ (Who.prod rx jx).agent := by simp [Who.agent, ringAgent, prodAgent]
            rw [PendR0, hpc, Function.update_of_ne hne]; rfl
          have hPendR1 : ∀ r pid, PendR1 u r pid ↔ PendR1 s r pid := fun r pid => by
            have hne : ringAgent r pid ≠ (Who.prod rx jx).agent := by simp [Who.agent, ringAgent, prodAgent]
            rw [PendR1, hpc, Function.update_of_ne hne]; rfl
          refine ⟨?_, ?_, ?_, ?_, ?_⟩
          · intro r ⟨j', hj'⟩
            have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP r j').mp hj'⟩
            rw [hmem, hcell_c r, hc.prodCnt r hps]
            congr 1; exact count_eq_of_iff (hPendP r)
          · intro r j ⟨j', hj'⟩
            have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP r j').mp hj'⟩
            have hnl := hc.prodNoLast r j hps
            rw [NotLastP, hpc]
            by_cases he : prodAgent r j = (Who.prod rx jx).agent
            · have hx' : Who.prod r j = .prod rx jx := Who.agent_inj he
              cases hx'
              rw [NotLastP, show prodAgent rx jx = (Who.prod rx jx).agent from rfl, atPC] at hnl
              exact (hnl ⟨hgp, rfl⟩).elim
            · rw [Function.update_of_ne he]; exact hnl
          · intro r
            rw [hmem, hcell_rs r (peerOf r), hc.rsCnt0 r]
            congr 1; exact count_eq_of_iff (hPendR0 r)
          · intro r
            rw [hmem, hcell_rs r r, hc.rsCnt1 r]
            congr 1; exact count_eq_of_iff (hPendR1 r)
          · intro y q hq
            rw [hpc] at hq
            by_cases he : y.agent = (Who.prod rx jx).agent
            · rw [he, Function.update_self] at hq
              simp [stagesOf, prodPC, localStages, prodCont] at hq
              subst hq; simp [IsStuck]
            · rw [Function.update_of_ne he] at hq; exact hc.noStuck y q hq
      | ready => change prodGroup keep rx jx .ready = _ at hgp; rw [G.2.2.2.1] at hgp; cases hgp
      | stuck => change prodGroup keep rx jx .stuck = _ at hgp; rw [G.2.2.2.2] at hgp; cases hgp
  | ring rx pidx =>
    cases p with
    | prod _ => cases hgp
    | ring rs =>
      have hPendP : ∀ r j, PendP keep u r j ↔ PendP keep s r j := fun r j => by
        have hne : prodAgent r j ≠ (Who.ring rx pidx).agent := by simp [Who.agent, prodAgent, ringAgent]
        rw [PendP, hpc, Function.update_of_ne hne]; rfl
      have hNotLastP : ∀ r j, NotLastP keep u r j ↔ NotLastP keep s r j := fun r j => by
        have hne : prodAgent r j ≠ (Who.ring rx pidx).agent := by simp [Who.agent, prodAgent, ringAgent]
        rw [NotLastP, hpc, Function.update_of_ne hne]; rfl
      by_cases hr0 : rs = .r0ComputePub
      · subst hr0
        obtain ⟨f, hf, hf0, hf1⟩ := ring_rmw0_group keep rx pidx
        rw [hf] at hgp; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hgp)
        obtain ⟨hvs, hwr, hoth⟩ := rmw_fire events
        have hPendX : PendR0 s rx pidx := by
          rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
          exact ⟨.r0ComputePub, rfl, hf, rfl⟩
        have hcnt : s.mem.cell (rsCounterAddr rx (peerOf rx)) = .of .nat (countR0 s rx) := hc.rsCnt0 rx
        have hPendR0_oth : ∀ r pid, (r, pid) ≠ (rx, pidx) → (PendR0 u r pid ↔ PendR0 s r pid) := by
          intro r pid hne
          have hneA : ringAgent r pid ≠ (Who.ring rx pidx).agent := fun e =>
            hne (by have := Who.agent_inj (w := .ring r pid) (w' := .ring rx pidx) e; cases this; rfl)
          rw [PendR0, hpc, Function.update_of_ne hneA]; rfl
        have hNotPendX : ¬ PendR0 u rx pidx := by
          rw [PendR0, hpc, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self]
          simp only [stagesOf, ringPC, localStages, PendR0C]
          by_cases h0 : vs = [some (lastVal Bool.false)]
          · simp [ringCont, h0, isPreR0]
          · by_cases h1 : vs = [some (lastVal Bool.true)]
            · simp [ringCont, h1, lastVal_ne, isPreR0]
            · simp [ringCont, h0, h1, isPreR0]
        have hflip := count_inc_of_flip (P := PendR0 s rx) (Q := PendR0 u rx) hPendX hNotPendX
          (fun pid hpid => (hPendR0_oth rx pid (fun e => hpid (Prod.mk.inj e).2)).symm)
        have hlt2 : countR0 s rx < 2 := hflip.2
        have hval : countR0 s rx = 0 ∨ countR0 s rx = 1 := by omega
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r0ComputePub) vs =
            .ring (if countR0 s rx = 1 then .r0Fence else .r0Branch Bool.false) := by
          rw [hvs, hcnt]
          rcases hval with h0 | h1
          · rw [h0]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
          · rw [h1]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
            intro h; exact lastVal_ne h
        have hPendR1 : ∀ r pid, PendR1 u r pid ↔ PendR1 s r pid := fun r pid => by
          rw [PendR1, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · have hx' : Who.ring r pid = .ring rx pidx := Who.agent_inj he
            cases hx'
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            rw [PendR1, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            have hpre_next : isPreR1 (if countR0 s rx = 1 then .r0Fence else .r0Branch Bool.false) = Bool.true := by
              split <;> rfl
            simp only [PendR1C, hpre_next, true_iff]
            exact ⟨.r0ComputePub, rfl, hf, rfl⟩
          · rw [Function.update_of_ne he]; rfl
        refine ⟨?_, ?_, ?_, ?_, ?_⟩
        · intro r ⟨j', hj'⟩
          have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP r j').mp hj'⟩
          rw [hmem, hoth _ (by simp [counterAddr, rsCounterAddr]), hc.prodCnt r hps]
          congr 1; exact count_eq_of_iff (hPendP r)
        · intro r j ⟨j', hj'⟩
          exact (hNotLastP r j).mpr (hc.prodNoLast r j ⟨j', (hPendP r j').mp hj'⟩)
        · intro r
          rw [hmem]
          by_cases hr : r = rx
          · subst hr
            rw [hwr, hcnt, show countR0 u r = countR0 s r + 1 from hflip.1]
            rcases hval with h0 | h1
            · rw [h0]; exact hf0
            · rw [h1]; exact hf1
          · rw [hoth _ (fun e => hr (Fin.ext (rsCounterAddr_inj e).1)), hc.rsCnt0 r]
            congr 1; exact count_eq_of_iff (fun pid => hPendR0_oth r pid (fun e => hr (Prod.mk.inj e).1))
        · intro r
          have hne : rsCounterAddr r r ≠ rsCounterAddr rx (peerOf rx) := by
            intro e; obtain ⟨e1, e2⟩ := rsCounterAddr_inj e
            have : r = rx := Fin.ext e1; subst this
            exact (peerOf_ne_self r) e2.symm
          rw [hmem, hoth _ hne, hc.rsCnt1 r]
          congr 1; exact count_eq_of_iff (hPendR1 r)
        · intro y q hq
          rw [hpc] at hq
          by_cases he : y.agent = (Who.ring rx pidx).agent
          · rw [he, Function.update_self, hnext_ok] at hq
            cases hq; split <;> simp [IsStuck]
          · rw [Function.update_of_ne he] at hq; exact hc.noStuck y q hq
      · by_cases hr1 : rs = .r1ComputePub
        · subst hr1
          obtain ⟨f, hf, hf0, hf1⟩ := ring_rmw1_group keep rx pidx
          rw [hf] at hgp; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hgp)
          obtain ⟨hvs, hwr, hoth⟩ := rmw_fire events
          have hPendX : PendR1 s rx pidx := by
            rw [PendR1, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            exact ⟨.r1ComputePub, rfl, hf, rfl⟩
          have hcnt : s.mem.cell (rsCounterAddr rx rx) = .of .nat (countR1 s rx) := hc.rsCnt1 rx
          have hPendR1_oth : ∀ r pid, (r, pid) ≠ (rx, pidx) → (PendR1 u r pid ↔ PendR1 s r pid) := by
            intro r pid hne
            have hneA : ringAgent r pid ≠ (Who.ring rx pidx).agent := fun e =>
              hne (by have := Who.agent_inj (w := .ring r pid) (w' := .ring rx pidx) e; cases this; rfl)
            rw [PendR1, hpc, Function.update_of_ne hneA]; rfl
          have hNotPendX : ¬ PendR1 u rx pidx := by
            rw [PendR1, hpc, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self]
            simp only [stagesOf, ringPC, localStages, PendR1C]
            by_cases h0 : vs = [some (lastVal Bool.false)]
            · simp [ringCont, h0, isPreR1]
            · by_cases h1 : vs = [some (lastVal Bool.true)]
              · simp [ringCont, h1, lastVal_ne, isPreR1]
              · simp [ringCont, h0, h1, isPreR1]
          have hflip := count_inc_of_flip (P := PendR1 s rx) (Q := PendR1 u rx) hPendX hNotPendX
            (fun pid hpid => (hPendR1_oth rx pid (fun e => hpid (Prod.mk.inj e).2)).symm)
          have hlt2 : countR1 s rx < 2 := hflip.2
          have hval : countR1 s rx = 0 ∨ countR1 s rx = 1 := by omega
          have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r1ComputePub) vs =
              .ring (if countR1 s rx = 1 then .r1Fence else .r1Branch Bool.false) := by
            rw [hvs, hcnt]
            rcases hval with h0 | h1
            · rw [h0]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
            · rw [h1]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
              intro h; exact lastVal_ne h
          have hPendR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
            rw [PendR0, hpc]
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · have hx' : Who.ring r pid = .ring rx pidx := Who.agent_inj he
              cases hx'
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
              rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
              have hpre_next : isPreR0 (if countR1 s rx = 1 then .r1Fence else .r1Branch Bool.false) = Bool.false := by
                split <;> rfl
              simp only [PendR0C, hpre_next, Bool.false_eq_true, false_iff]
              rintro ⟨s', hs', hg', -⟩
              exact ringGroup_eq_stage rx pidx (s' := .r1ComputePub) hg' hf hs' rfl
            · rw [Function.update_of_ne he]; rfl
          refine ⟨?_, ?_, ?_, ?_, ?_⟩
          · intro r ⟨j', hj'⟩
            have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP r j').mp hj'⟩
            rw [hmem, hoth _ (by simp [counterAddr, rsCounterAddr]), hc.prodCnt r hps]
            congr 1; exact count_eq_of_iff (hPendP r)
          · intro r j ⟨j', hj'⟩
            exact (hNotLastP r j).mpr (hc.prodNoLast r j ⟨j', (hPendP r j').mp hj'⟩)
          · intro r
            have hne : rsCounterAddr r (peerOf r) ≠ rsCounterAddr rx rx := by
              intro e; obtain ⟨e1, e2⟩ := rsCounterAddr_inj e
              have : r = rx := Fin.ext e1; subst this
              exact (peerOf_ne_self r) e2
            rw [hmem, hoth _ hne, hc.rsCnt0 r]
            congr 1; exact count_eq_of_iff (hPendR0 r)
          · intro r
            rw [hmem]
            by_cases hr : r = rx
            · subst hr
              rw [hwr, hcnt, show countR1 u r = countR1 s r + 1 from hflip.1]
              rcases hval with h0 | h1
              · rw [h0]; exact hf0
              · rw [h1]; exact hf1
            · rw [hoth _ (fun e => hr (Fin.ext (rsCounterAddr_inj e).1)), hc.rsCnt1 r]
              congr 1; exact count_eq_of_iff (fun pid => hPendR1_oth r pid (fun e => hr (Prod.mk.inj e).1))
          · intro y q hq
            rw [hpc] at hq
            by_cases he : y.agent = (Who.ring rx pidx).agent
            · rw [he, Function.update_self, hnext_ok] at hq
              cases hq; split <;> simp [IsStuck]
            · rw [Function.update_of_ne he] at hq; exact hc.noStuck y q hq
        · -- All other ring groups (`rs ≠ .r0ComputePub`, `rs ≠ .r1ComputePub`)
          have hcell_c : ∀ r : Fin 2, final.mem.cell (counterAddr r) = s.mem.cell (counterAddr r) := fun r =>
            fireGroup_cell_ne events fun e he hw => by
              rcases grp_writeAddr_cases hgp he hw with ⟨_, _, h1, _, _⟩ | ⟨_, _, h2, _, _⟩ |
                ⟨_, _, _, h3, _⟩ | ⟨_, _, _, _, h4⟩ | ⟨_, _, _, h5, _⟩ | ⟨_, _, _, _, h6⟩
              · cases h1
              · cases h2
              · exact hr0 (PC.ring.inj h3)
              · simp [symmSignalAddr, counterAddr] at h4
              · exact hr1 (PC.ring.inj h5)
              · simp [symmSignalAddr, counterAddr] at h6
          have hcell_rs : ∀ r seg : Nat, final.mem.cell (rsCounterAddr r seg) = s.mem.cell (rsCounterAddr r seg) := fun r seg =>
            fireGroup_cell_ne events fun e he hw => by
              rcases grp_writeAddr_cases hgp he hw with ⟨_, _, h1, _, _⟩ | ⟨_, _, h2, _, _⟩ |
                ⟨_, _, _, h3, _⟩ | ⟨_, _, _, _, h4⟩ | ⟨_, _, _, h5, _⟩ | ⟨_, _, _, _, h6⟩
              · cases h1
              · cases h2
              · exact hr0 (PC.ring.inj h3)
              · simp [symmSignalAddr, rsCounterAddr] at h4
              · exact hr1 (PC.ring.inj h5)
              · simp [symmSignalAddr, rsCounterAddr] at h6
          have hPendR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
            rw [PendR0, hpc]
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · have hx' : Who.ring r pid = .ring rx pidx := Who.agent_inj he
              cases hx'
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self]
              rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
              simp only [PendR0C, stagesOf, ringPC, localStages]
              cases rs <;> (try rename_i last; cases last)
              · simp only [ringCont, isPreR0, true_iff]; exact ⟨.ready, rfl, hgp, rfl⟩
              · exact (hr0 rfl).elim
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r0Fence) hg' hgp hs' rfl
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r0Branch Bool.false) hg' hgp hs' rfl
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r0Branch Bool.true) hg' hgp hs' rfl
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r1Wait) hg' hgp hs' rfl
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r1PhaseArr) hg' hgp hs' rfl
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r1PhaseWait) hg' hgp hs' rfl
              · exact (hr1 rfl).elim
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r1Fence) hg' hgp hs' rfl
              · cases hgp
              · simp only [ringCont, isPreR0, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', -⟩
                exact ringGroup_eq_stage rx pidx (s' := .r1Branch Bool.true) hg' hgp hs' rfl
              · cases hgp
              · cases hgp
            · rw [Function.update_of_ne he]; rfl
          have hPendR1 : ∀ r pid, PendR1 u r pid ↔ PendR1 s r pid := fun r pid => by
            rw [PendR1, hpc]
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · have hx' : Who.ring r pid = .ring rx pidx := Who.agent_inj he
              cases hx'
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self]
              rw [PendR1, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
              simp only [PendR1C, stagesOf, ringPC, localStages]
              cases rs <;> (try rename_i last; cases last)
              · simp only [ringCont, isPreR1, true_iff]; exact ⟨.ready, rfl, hgp, rfl⟩
              · exact (hr0 rfl).elim
              · simp only [ringCont, isPreR1, true_iff]; exact ⟨.r0Fence, rfl, hgp, rfl⟩
              · simp only [ringCont, isPreR1, true_iff]; exact ⟨.r0Branch Bool.false, rfl, hgp, rfl⟩
              · simp only [ringCont, isPreR1, true_iff]; exact ⟨.r0Branch Bool.true, rfl, hgp, rfl⟩
              · simp only [ringCont, isPreR1, true_iff]; exact ⟨.r1Wait, rfl, hgp, rfl⟩
              · simp only [ringCont, isPreR1, true_iff]; exact ⟨.r1PhaseArr, rfl, hgp, rfl⟩
              · simp only [ringCont, isPreR1, true_iff]; exact ⟨.r1PhaseWait, rfl, hgp, rfl⟩
              · exact (hr1 rfl).elim
              · simp only [ringCont, isPreR1, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', hk'⟩
                exact ringGroup_eq_stage1 rx pidx (s' := .r1Fence) hg' hgp hk'.symm hs' rfl
              · cases hgp
              · simp only [ringCont, isPreR1, Bool.false_eq_true, false_iff]; rintro ⟨s', hs', hg', hk'⟩
                exact ringGroup_eq_stage1 rx pidx (s' := .r1Branch Bool.true) hg' hgp hk'.symm hs' rfl
              · cases hgp
              · cases hgp
            · rw [Function.update_of_ne he]; rfl
          refine ⟨?_, ?_, ?_, ?_, ?_⟩
          · intro r ⟨j', hj'⟩
            have hps : ∃ j', PendP keep s r j' := ⟨j', (hPendP r j').mp hj'⟩
            rw [hmem, hcell_c r, hc.prodCnt r hps]
            congr 1; exact count_eq_of_iff (hPendP r)
          · intro r j ⟨j', hj'⟩
            exact (hNotLastP r j).mpr (hc.prodNoLast r j ⟨j', (hPendP r j').mp hj'⟩)
          · intro r
            rw [hmem, hcell_rs r (peerOf r), hc.rsCnt0 r]
            congr 1; exact count_eq_of_iff (hPendR0 r)
          · intro r
            rw [hmem, hcell_rs r r, hc.rsCnt1 r]
            congr 1; exact count_eq_of_iff (hPendR1 r)
          · intro y q hq
            rw [hpc] at hq
            by_cases he : y.agent = (Who.ring rx pidx).agent
            · rw [he, Function.update_self] at hq
              cases rs <;> (try rename_i last; cases last) <;> try cases hgp
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · exact (hr0 rfl).elim
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · exact (hr1 rfl).elim
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
              · simp [stagesOf, ringPC, localStages, ringCont] at hq; subst hq; simp [IsStuck]
            · rw [Function.update_of_ne he] at hq; exact hc.noStuck y q hq

theorem cinv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hu : UInv keep w s) (hg : GInv keep s) (hc : CInv keep s)
    (st : step (launch keep w) s ch u) : CInv keep u := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hg x; rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p atPC)
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have hgd : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem hgd
    rw [launch_program] at success
    exact cinv_step_seg hg hc atPC success (by dsimp only; rw [hnx])
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur := harr x; rw [atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    exact cinv_step_fire hc atPC hgp events rfl rfl
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

theorem cinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) :
    UInv keep w f ∧ GInv keep f ∧ CInv keep f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f →
      UInv keep w s → GInv keep s → CInv keep s → UInv keep w f ∧ GInv keep f ∧ CInv keep f := by
    intro s sched f run
    induction run with
    | nil => exact fun hu hg hc => ⟨hu, hg, hc⟩
    | cons st _ ih =>
      exact fun hu hg hc => ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart) (cinv_init keep w init hz hrs)

/-- Every ready agent on every reachable configuration satisfies its stage invariant `Inv`. -/
theorem guard_reachable_all {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (x : Who) {p : PC}
    (hp : f.pc x.agent = some (.ready p)) : Inv keep x p (f.mem.view x.agent) := by
  obtain ⟨-, hg, hc⟩ := cinv_run hstart hz hrs run
  have hx := hg x; rw [hp] at hx
  exact hx.resolve_right (hc.noStuck x p hp)

#axiomsClean ring_rmw0_group
#axiomsClean ring_rmw1_group
#axiomsClean cinv_step
#axiomsClean cinv_run
#axiomsClean guard_reachable_all
#print_trust_assumptions cinv_run
#print_trust_assumptions guard_reachable_all

end
end VeriTile.Bench.MoeReduceRS.RingConsumerCounter
