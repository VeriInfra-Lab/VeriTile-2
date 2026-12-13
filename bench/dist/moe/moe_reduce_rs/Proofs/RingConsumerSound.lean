-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727,922-924
-- Licence: MIT
-- Changes: launch both ranks' 2-CTA ring consumers and repaired producers under `.ownRank`, and prove `SoundLaunch` (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerLaunch

/-! Step 1 of the D4 ring consumer (#187, Option A2): combined launch of all 4 repaired
producer CTAs (`2` per rank, reusing `A2AConsumerProducer` for both `keep = false`
ordinary and `keep = true` persistent variants) and all 4 ring consumer CTAs (`2` per
rank, `npid = 2`, `pid ∈ {0, 1}`), under `reach := .ownRank`, and its unconditional
`SoundLaunch` (`launch_sound`).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- **2-CTA scale-down:** the pinned host launches 6 cooperative ring consumer CTAs per
  rank with `num_warps=32` (`moe_reduce_rs.py:764, 782–783`). This launch uses 2 consumer
  CTAs per rank (`npid = 2`, `pid ∈ {0, 1}`) on 2 ranks, 1 token/rank, `TOPK = 2`, `N = 1`,
  `N_CHUNKS = 1`, so `value == npid - 1` (`value == 1`) genuinely exercises the repaired
  `sys` `acq_rel` counter RMW (`CounterRepair.ring`, pin `723–726`).
- **Barrier rosters:** `ringReceive`'s `__syncthreads()` (`moe_reduce_rs.py:688`) emits
  `.phase ⟨r, [pid]⟩ 0` for each ring consumer CTA `(r, pid)`, with single-member roster
  `[ringAgent r pid]`. `UInv` fixes each agent's barrier arrivals by its stage (`arrOf`).
- **Named start premises and host install lemmas:** `CounterZero`, `ReadyZero`,
  `SymmSignalZero`, `RsCounterZero`, and `WordsZero` name the host-initialized words
  cleared in `run_moe_reduce_rs` (`moe_reduce_rs.py:922–924`, `945` moved before `920` in
  `moe_reduce_rs_fixed.py`), with `*_install` lemmas installing host `.of .int 0` through
  the exact `SignalRegion.Reading`s (`.int32` and `.nvshmem true`).
- **Ring fence & NVSHMEM visibility caveat:** `moe_reduce_rs_fixed.py` inserts
  `libshmem_device.fence()` inside `if value == npid - 1:` directly before `signal_op`,
  lowering under default A14 as its own `(.fence (.shmem .release), [])` event group
  (`r0Fence` / `r1Fence`). In VeriTile's signed model the fence adds no edge and no write
  (cross-rank payload visibility still uses the signed `.shmem .release` / `.shmem .acquire`
  `Mode.Pairs` reading of `signal_op` / `signal_wait_until` under `.ownRank`, which
  NVSHMEM 3.6.5 does not document — neither for `signal_op` nor as an acquire on
  `signal_wait_until`, E-NV10/E-NV27/E-NV3/E-NV8/E-NV28; no "remove the fence, must fail"
  control exists); write-side coverage across CTAs rests on the owner-signed named assumption A21
  `d4_ring_signal_fence_cumulative`, and reader-side visibility after `signal_wait_until`
  on the owner-signed named assumption A22 `d4_ring_signal_wait_acquire` (signed
  2026-12-13, owner list 13).

Scope: Step 1 (`SoundLaunch`, start premises / install lemmas, and concrete non-vacuous
execution witness). DRF, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`
against `Reference.output`, and negative controls follow in Step 2. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
noncomputable section

/-! ### Agents, stages, and the combined launch -/

/-- Stages of every program in the ring consumer launch. -/
inductive PC
  | ring (s : RPC)
  | prod (s : PPC)

/-- The 8 launched agents: 2 ring consumer CTAs per rank (`npid = 2`) and the elected
threads of the 2 repaired producer CTAs per rank. -/
inductive Who
  | ring (r pid : Fin 2)
  | prod (r j : Fin 2)
  deriving DecidableEq

def Who.agent : Who → Agent
  | .ring r pid => ringAgent r pid
  | .prod r j => prodAgent r j

def who? : Agent → Option Who
  | .cta ⟨r, [pid]⟩ => if h : r < 2 ∧ pid < 2 then some (.ring ⟨r, h.1⟩ ⟨pid, h.2⟩) else none
  | .thread ⟨r, [j + 1]⟩ 0 0 => if h : r < 2 ∧ j < 2 then some (.prod ⟨r, h.1⟩ ⟨j, h.2⟩) else none
  | _ => none

theorem who?_agent (w : Who) : who? w.agent = some w := by
  rcases w with ⟨⟨r, hr⟩, ⟨pid, hpid⟩⟩ | ⟨⟨r, hr⟩, ⟨j, hj⟩⟩
  · simp [who?, Who.agent, ringAgent, hr, hpid]
  · simp [who?, Who.agent, prodAgent, hr, hj]

theorem eq_of_who? {a : Agent} {w : Who} (h : who? a = some w) : a = w.agent := by
  unfold who? at h
  split at h <;> (try split at h) <;> cases h <;> rfl

theorem Who.agent_inj {w w' : Who} (h : w.agent = w'.agent) : w = w' := by
  have := who?_agent w
  rw [h, who?_agent] at this
  exact (Option.some.inj this).symm

/-- Producer stage program embedded on `PC.prod`. -/
def prodPC (keep : Bool) (r j : Fin 2) : Stages PC :=
  localStages (prodArgs r j)
    (fun p => match p with | .prod s => prodCursor keep r j s | _ => { work := [] })
    (fun p b => match p with | .prod s => prodGuard keep r j s b | _ => False)
    (fun p vs => match p with | .prod s => .prod (prodCont s vs) | _ => p)

/-- Ring consumer stage program embedded on `PC.ring`. -/
def ringPC (r pid : Fin 2) : Stages PC :=
  localStages (ringArgs r pid)
    (fun p => match p with | .ring s => ringCursor r pid s | _ => { work := [] })
    (fun p b => match p with | .ring s => ringGuard r pid s b | _ => False)
    (fun p vs => match p with | .ring s => .ring (ringCont s vs) | _ => p)

/-- Stage program of each launched agent (`keep = false` ordinary producer, `true` persistent). -/
def stagesOf (keep : Bool) : Who → Stages PC
  | .ring r pid => ringPC r pid
  | .prod r j => prodPC keep r j

def grpOf (keep : Bool) : Who → PC → Option (Emission × List Emission)
  | .ring r pid => fun p => match p with | .ring s => ringGroup r pid s | _ => none
  | .prod r j => fun p => match p with | .prod s => prodGroup keep r j s | _ => none

def startOf : Who → PC
  | .ring _ _ => .ring .ready
  | .prod _ _ => .prod .start

theorem stagesOf_good (keep : Bool) (w : Who) : (stagesOf keep w).Good (grpOf keep w) := by
  cases w with
  | ring r pid =>
    refine localStages_good (c := ⟨r, [pid]⟩) rfl (ringArgs_byteRange r pid) (fun p => ?_)
      (fun p b g => ?_) (fun p b g => ?_) (fun p b g => ?_)
    · cases p with
      | ring s => exact ringGuard_memFree r pid s
      | prod _ => exact fun _ _ g => g
    all_goals cases p with
      | ring s => first
        | exact (ring_facts r pid s b g).1
        | exact (ring_facts r pid s b g).2.1
        | exact (ring_facts r pid s b g).2.2
      | prod _ => exact g.elim
  | prod r j =>
    refine localStages_good (c := ⟨r, [j + 1]⟩) rfl (prodArgs_byteRange r j) (fun p => ?_)
      (fun p b g => ?_) (fun p b g => ?_) (fun p b g => ?_)
    · cases p with
      | prod s => exact prodGuard_memFree keep r j s
      | ring _ => exact fun _ _ g => g
    all_goals cases p with
      | prod s => first
        | exact (prod_facts keep r j s b g).1
        | exact (prod_facts keep r j s b g).2.1
        | exact (prod_facts keep r j s b g).2.2
      | ring _ => exact g.elim

def idle (a : Agent) : AgentProgram PC where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Barrier rosters: `ringReceive`'s `__syncthreads()` (`moe_reduce_rs.py:688`) uses
`.phase ⟨r, [pid]⟩ 0` for each ring consumer CTA `(r, pid)`, with `[ringAgent r pid]` as
its sole whole-CTA member. -/
def roster : Counter → Option (List Agent)
  | .phase ⟨r, [pid]⟩ 0 => if r < 2 ∧ pid < 2 then some [ringAgent r pid] else none
  | _ => none

/-- Combined ring consumer launch: 4 repaired producer CTAs (`2` per rank) and 4 ring
consumer CTAs (`2` per rank, `npid = 2`) under `reach := .ownRank`. -/
def launch (keep : Bool) (w : CellWrites) : Launch PC where
  program a := match who? a with
    | some x => (stagesOf keep x).program
    | none => idle a
  start a := (who? a).map startOf
  symm := (ringArgs 0 0).symmetric
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster := roster
  cells := w

theorem launch_program (keep : Bool) (w : CellWrites) (x : Who) :
    (launch keep w).program x.agent = (stagesOf keep x).program := by
  show (match who? x.agent with | some x => (stagesOf keep x).program | none => idle x.agent) = _
  rw [who?_agent]

theorem launch_initialCount (keep : Bool) (w : CellWrites) {c : Counter} (hc : c.IsBarrier) :
    (launch keep w).initialCount c = 0 := by
  cases c <;> rfl

/-! ### Barrier arrivals by stage -/

def afterPhaseArr : RPC → Bool
  | .r1PhaseWait | .r1ComputePub | .r1Fence | .r1Branch _ | .done => Bool.true
  | _ => Bool.false

def ringArr (r pid : Nat) (s : RPC) (c : Counter) : Nat :=
  if c = .phase ⟨r, [pid]⟩ 0 ∧ afterPhaseArr s = Bool.true then 1 else 0

/-- Arrivals of agent `w` on barrier counter `c` before its stage `p` runs. -/
def arrOf : Who → PC → Counter → Nat
  | .ring r pid, .ring s => ringArr r pid s
  | _, _ => fun _ => 0

def EventOk (a : Agent) (arr : Counter → Nat) (e : Event) : Prop :=
  ∀ c, c.IsBarrier →
    (∀ b, e.bump? = some b → b.counter = c →
      ∃ members m, roster c = some members ∧ members.Nodup ∧ a ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧ arr c = 0) ∧
    (∀ cmp n m members, e = .wait c cmp n m → roster c = some members →
      a ∈ members ∧ cmp = .ge ∧ 0 < arr c ∧ n = arr c * members.length)

private theorem eventOk_plain {a : Agent} {arr : Counter → Nat} {e : Event}
    (hb : ∀ b, e.bump? = some b → ¬ b.counter.IsBarrier)
    (hw : ∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier) : EventOk a arr e := by
  intro c hc
  refine ⟨fun b hb' hbc => (hb b hb' (hbc ▸ hc)).elim, fun cmp n m _ he _ => (hw c cmp n m he hc).elim⟩

private theorem eventOk_arrive {a : Agent} {arr : Counter → Nat} {c : Counter} {m : Mode} {members : List Agent}
    (hr : roster c = some members) (hnd : members.Nodup) (hmem : a ∈ members) (h0 : arr c = 0) :
    EventOk a arr (.bump ⟨c, .add, 1, m⟩) := by
  intro c' _
  refine ⟨fun b hb hbc => ?_, fun _ _ _ _ he _ => by cases he⟩
  simp only [Event.bump?, Option.some.injEq] at hb
  subst hb; subst hbc
  exact ⟨members, m, hr, hnd, hmem, rfl, h0⟩

private theorem eventOk_waitB {a : Agent} {arr : Counter → Nat} {c : Counter} {n : Nat} {m : Mode}
    {members : List Agent} (hr : roster c = some members) (hmem : a ∈ members) (hpos : 0 < arr c)
    (hn : n = arr c * members.length) : EventOk a arr (.wait c .ge n m) := by
  intro c' _
  refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp n' m' members' he hr' => ?_⟩
  cases he; rw [hr] at hr'; cases hr'
  exact ⟨hmem, rfl, hpos, hn⟩

/-- One emitted group of agent `a`, with its barrier arrivals `arr` before and `arr'` after
(unless `pNext = .ring .stuck`, which has guard `False` and never runs again). -/
structure GroupOk (a : Agent) (arr arr' : Counter → Nat) (pNext : PC)
    (h : Emission) (tl : List Emission) : Prop where
  actor : ∀ e ∈ h :: tl, e.actor = a
  noInit : ∀ e ∈ h :: tl, ∀ tr, e.event ≠ .initiate tr
  cas : CASGroup h tl
  ok : ∀ e ∈ h :: tl, EventOk a arr e.event
  shape : tl = [] ∨ ∀ e ∈ h :: tl, ∀ c, c.IsBarrier → e.event.bump?.map Bump.counter ≠ some c
  step : pNext = .ring .stuck ∨ ∀ c, c.IsBarrier →
    arr' c = arr c + (h :: tl).countP (fun e => decide (e.event.bump?.map Bump.counter = some c))

private theorem GroupOk.single {a : Agent} {arr arr' : Counter → Nat} {pNext : PC}
    {e : Event} {v : AccessValue}
    (ok : EventOk a arr e) (ni : ∀ tr, e ≠ .initiate tr)
    (step : pNext = .ring .stuck ∨ ∀ c, c.IsBarrier →
      arr' c = arr c + if e.bump?.map Bump.counter = some c then 1 else 0) :
    GroupOk a arr arr' pNext ⟨a, e, v⟩ [] where
  actor := by simp
  noInit := by simpa using ni
  cas := .inl rfl
  ok := by simpa using ok
  shape := .inl rfl
  step := step.imp id fun hs c hc => by rw [hs c hc]; simp [List.countP_cons]

private theorem groupOk_access {a : Agent} {arr arr' : Counter → Nat} {pNext : PC}
    {h : Emission} {tl : List Emission} {k : AccessKind} {p : Addr} {m : Mode}
    (hh : (some (h, tl)).map (fun x : Emission × List Emission => (x.1.actor, x.1.event, x.2)) =
      some (a, Event.access k p m, []))
    (harr : pNext = .ring .stuck ∨ ∀ c, c.IsBarrier → arr' c = arr c) :
    GroupOk a arr arr' pNext h tl := by
  simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at hh
  obtain ⟨ha, he, rfl⟩ := hh
  obtain ⟨a', e', v'⟩ := h
  simp only at ha he; subst ha; subst he
  exact GroupOk.single (eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he))
    (by intro tr h; cases h) (harr.imp id fun hs c hc => by rw [hs c hc]; simp [Event.bump?])

private theorem ring_groupOk (r pid : Fin 2) (s : RPC) {h : Emission} {tl : List Emission}
    (hg : ringGroup r pid s = some (h, tl)) (vs : List (Option MemCell)) :
    GroupOk (ringAgent r pid) (ringArr r pid s) (ringArr r pid (ringCont s vs))
      (.ring (ringCont s vs)) h tl := by
  cases s with
  | ready =>
    simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    exact GroupOk.single (eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he; exact id))
      (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
  | r0ComputePub =>
    have hrmw := (rmw_groups_event r pid).1
    rw [hg] at hrmw
    refine groupOk_access hrmw ?_
    by_cases h0 : vs = [some (lastVal Bool.false)]
    · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, h0]
    · by_cases h1 : vs = [some (lastVal Bool.true)]
      · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, if_neg h0, if_pos h1]
      · exact .inl (by simp [ringCont, h0, h1])
  | r0Fence =>
    simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    exact GroupOk.single (eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he))
      (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
  | r0Branch last =>
    cases last
    · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
      obtain ⟨rfl, rfl⟩ := hg
      exact GroupOk.single (eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he; exact id))
        (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
    · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
      obtain ⟨rfl, rfl⟩ := hg
      refine GroupOk.single (eventOk_plain (by intro b hb; simp only [Event.bump?, Option.some.injEq] at hb; subst hb; exact id)
        (by intro c cmp n m he; cases he)) (by simp) (.inr fun c hc => ?_)
      have hne : Counter.word ⟨.global (peerOf r), "symm_signal", peerOf r⟩ ≠ c :=
        fun e => (e ▸ hc : (Counter.word _).IsBarrier)
      simp [ringArr, afterPhaseArr, ringCont, Event.bump?, hne]
  | r1Wait =>
    simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    exact GroupOk.single (eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he; exact id))
      (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
  | r1PhaseArr =>
    simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    refine GroupOk.single (eventOk_arrive (members := [ringAgent r pid])
      (by fin_cases r <;> fin_cases pid <;> rfl) (by simp) (by simp) (by simp [ringArr, afterPhaseArr]))
      (by simp) (.inr fun c _ => ?_)
    by_cases hc' : c = .phase ⟨r, [pid]⟩ 0
    · subst hc'; simp [ringArr, afterPhaseArr, ringCont, Event.bump?]
    · simp [ringArr, afterPhaseArr, ringCont, Event.bump?, hc', Ne.symm hc']
  | r1PhaseWait =>
    simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    exact GroupOk.single (eventOk_waitB (members := [ringAgent r pid])
      (by fin_cases r <;> fin_cases pid <;> rfl) (by simp)
      (by simp [ringArr, afterPhaseArr]) (by simp [ringArr, afterPhaseArr]))
      (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
  | r1ComputePub =>
    have hrmw := (rmw_groups_event r pid).2
    rw [hg] at hrmw
    refine groupOk_access hrmw ?_
    by_cases h0 : vs = [some (lastVal Bool.false)]
    · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, h0]
    · by_cases h1 : vs = [some (lastVal Bool.true)]
      · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, if_neg h0, if_pos h1]
      · exact .inl (by simp [ringCont, h0, h1])
  | r1Fence =>
    simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    exact GroupOk.single (eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he))
      (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
  | r1Branch last =>
    cases last
    · simp [ringGroup] at hg
    · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
      obtain ⟨rfl, rfl⟩ := hg
      refine GroupOk.single (eventOk_plain (by intro b hb; simp only [Event.bump?, Option.some.injEq] at hb; subst hb; exact id)
        (by intro c cmp n m he; cases he)) (by simp) (.inr fun c hc => ?_)
      have hne : Counter.word ⟨.global (peerOf r), "symm_signal", r⟩ ≠ c :=
        fun e => (e ▸ hc : (Counter.word _).IsBarrier)
      simp [ringArr, afterPhaseArr, ringCont, Event.bump?, hne]
  | done => simp [ringGroup] at hg
  | stuck => simp [ringGroup] at hg

theorem groupOf_ok (keep : Bool) (w : Who) (p : PC) {h : Emission} {tl : List Emission}
    (hg : grpOf keep w p = some (h, tl)) (vs : List (Option MemCell)) :
    GroupOk w.agent (arrOf w p) (arrOf w ((stagesOf keep w).cont p vs)) ((stagesOf keep w).cont p vs) h tl := by
  cases w with
  | ring r pid =>
    cases p with
    | ring s => exact ring_groupOk r pid s hg vs
    | prod _ => cases hg
  | prod r j =>
    cases p with
    | prod s =>
      have hg' : prodGroup keep r j s = some (h, tl) := hg
      have G := prod_groups keep r j
      cases s with
      | start => rw [hg'] at G; exact groupOk_access G.1 (.inr fun _ _ => rfl)
      | rmw last =>
        cases last
        · rw [hg'] at G; cases G.2.2.1
        · rw [hg'] at G; exact groupOk_access G.2.1 (.inr fun _ _ => rfl)
      | ready => rw [hg'] at G; cases G.2.2.2.1
      | stuck => rw [hg'] at G; cases G.2.2.2.2
    | ring _ => cases hg

/-! ### The run invariant `UInv` and `SoundLaunch` -/

private theorem within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem fireGroup_eq {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {es : List Emission} {vs : List (Option MemCell)} (fg : FireGroup l a m es final vs) :
    (∀ e ∈ es, ∀ tr, e.event ≠ .initiate tr) →
      final.history = m.history ++ es.map (Occurrence.issued a) ∧ final.pending = m.pending := by
  induction fg with
  | nil => intro _; simp
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    intro ni
    obtain ⟨h1, h2⟩ := ih (fun e he => ni e (List.mem_cons_of_mem _ he))
    have hp : pending = s.pending := by
      cases fire with
      | initiate _ t _ => exact absurd rfl (ni _ (List.mem_cons_self ..) t)
      | _ => rfl
    exact ⟨by rw [h1]; simp, by rw [h2, hp]⟩

private theorem trace_issued (h : List Occurrence) (a : Agent) (es : List Emission) :
    (h ++ es.map (Occurrence.issued a)).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ es.map (fun e => (e.actor, e.event)) := by
  induction es generalizing h with
  | nil => simp
  | cons e es ih =>
    rw [show h ++ (e :: es).map (Occurrence.issued a) = (h ++ [Occurrence.issued a e]) ++ es.map (Occurrence.issued a) by simp, ih]
    simp [Occurrence.event?]

private theorem arrivals_group (tr : Trace) (a who : Agent) (c : Counter) (es : List Emission)
    (hact : ∀ e ∈ es, e.actor = a) :
    Trace.arrivals (tr ++ es.map (fun e => (e.actor, e.event))) who c =
      Trace.arrivals tr who c +
        if who = a then es.countP (fun e => decide (e.event.bump?.map Bump.counter = some c)) else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_map]
  congr 1
  split
  · subst_vars; apply List.countP_congr; intro e he; simp [hact e he]
  · rw [List.countP_eq_zero]; intro e he
    simp only [Function.comp, decide_eq_true_eq, not_and]
    intro h; exact absurd (h.symm.trans (hact e he)) (by assumption)

private theorem rosterDiscipline_append_one {P : Type} {l : Launch P} {tr : Trace} {e : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, e.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          e.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr e.1 c = 0 ∨
            ∃ m', (e.1, .wait c .ge (Trace.arrivals tr e.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, e.2 = .wait c cmp n m → l.roster c = some members →
        e.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr e.1 c ∧
          n = Trace.arrivals tr e.1 c * members.length) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post with
  | nil =>
    have hpre : tr = pre := List.append_inj_left' heq (by simp)
    have hsuf : [e] = [x] := List.append_inj_right' heq (by simp)
    have hxe : e = x := List.cons.inj hsuf |>.1
    subst hpre; subst hxe; exact hnew c hc
  | cons y ys =>
    have hpre : pre ++ x :: (y :: ys).dropLast = tr := by
      have hdl := congrArg List.dropLast heq
      simp only [List.dropLast_append_of_ne_nil (by simp : [e] ≠ []), List.dropLast_singleton,
        List.append_nil, List.dropLast_append_of_ne_nil (by simp : x :: y :: ys ≠ []),
        List.dropLast_cons_of_ne_nil (by simp : y :: ys ≠ [])] at hdl
      exact hdl.symm
    exact hprev pre x (y :: ys).dropLast hpre.symm c hc

private theorem roster_event {keep : Bool} {w : CellWrites} {tr : Trace} {a : Agent}
    {arr : Counter → Nat} {ev : Event}
    (hprev : RosterDiscipline (launch keep w) tr)
    (harr : ∀ c, c.IsBarrier → Trace.arrivals tr a c = arr c)
    (hok : EventOk a arr ev) : RosterDiscipline (launch keep w) (tr ++ [(a, ev)]) := by
  apply rosterDiscipline_append_one hprev
  intro c hc
  constructor
  · intro b hb hbc
    obtain ⟨members, m, hr, hnd, hmem, hbeq, h0⟩ := (hok c hc).1 b hb hbc
    exact ⟨members, m, hr, hnd, launch_initialCount keep w hc, hmem, hbeq, .inl (by rw [harr c hc, h0])⟩
  · intro cmp n m members he hr
    obtain ⟨hmem, hcmp, hpos, hn⟩ := (hok c hc).2 cmp n m members he hr
    exact ⟨hmem, hcmp, by rw [harr c hc]; exact hpos, by rw [harr c hc]; exact hn⟩

private theorem roster_group {keep : Bool} {w : CellWrites} {a : Agent} {arr : Counter → Nat} :
    ∀ (es : List Emission) (tr : Trace), RosterDiscipline (launch keep w) tr →
      (∀ c, c.IsBarrier → Trace.arrivals tr a c = arr c) →
      (∀ e ∈ es, e.actor = a) → (∀ e ∈ es, EventOk a arr e.event) →
      (es.length ≤ 1 ∨ ∀ e ∈ es, ∀ c, c.IsBarrier → e.event.bump?.map Bump.counter ≠ some c) →
      RosterDiscipline (launch keep w) (tr ++ es.map (fun e => (e.actor, e.event)))
  | [], tr, hprev, _, _, _, _ => by simpa using hprev
  | e :: rest, tr, hprev, harr, hact, hok, hshape => by
    have h1 : RosterDiscipline (launch keep w) (tr ++ [(e.actor, e.event)]) := by
      rw [hact e (List.mem_cons_self ..)]
      exact roster_event hprev harr (hok e (List.mem_cons_self ..))
    rw [show tr ++ (e :: rest).map (fun e => (e.actor, e.event)) =
      (tr ++ [(e.actor, e.event)]) ++ rest.map (fun e => (e.actor, e.event)) by simp]
    cases rest with
    | nil => simpa using h1
    | cons e' rest' =>
      have hnb : ∀ x ∈ e :: e' :: rest', ∀ c, c.IsBarrier → x.event.bump?.map Bump.counter ≠ some c := by
        rcases hshape with h | h
        · simp at h
        · exact h
      refine roster_group (e' :: rest') _ h1 ?_ (fun x hx => hact x (List.mem_cons_of_mem _ hx))
        (fun x hx => hok x (List.mem_cons_of_mem _ hx)) (.inr fun x hx => hnb x (List.mem_cons_of_mem _ hx))
      intro c hc
      have := arrivals_group tr e.actor a c [e] (by simp)
      simp only [List.map_cons, List.map_nil] at this
      have hz := hnb e (List.mem_cons_self ..) c hc
      rw [this, harr c hc]
      simp only [List.countP_cons, List.countP_nil, hz, decide_false, Bool.false_eq_true, if_false,
        Nat.add_zero, ite_self]

private theorem trace_segment (s : Config PC) (mem : DistState) (a : Agent) (r w : Set Addr)
    (pc : Agent → Option (Cursor PC)) :
    ({ s with mem := mem, history := s.history ++ [.segment a r w], pc := pc } : Config PC).trace = s.trace := by
  simp [Machine.trace, Occurrence.event?]

private theorem trace_fire (final : Machine) (pc : Agent → Option (Cursor PC)) :
    ({ final with pc := pc } : Config PC).trace = final.trace := rfl

/-- Run invariant for `launch_sound`: every occurrence is owned by its own agent, only
launched agents run, no transfer is pending, `RosterDiscipline` holds, and each non-`stuck`
agent's barrier arrivals match `arrOf`. -/
def UInv (keep : Bool) (w : CellWrites) (s : Config PC) : Prop :=
  (∀ x ∈ s.history, ∃ a, x.program? = some a ∧ x.owner = a) ∧
  (∀ a, s.pc a ≠ none → ∃ x : Who, a = x.agent) ∧
  s.pending = [] ∧
  RosterDiscipline (launch keep w) s.trace ∧
  ∀ x : Who, match s.pc x.agent with
    | none => True
    | some (.ready p) => p = .ring .stuck ∨ ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c
    | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c

theorem arrOf_start (x : Who) (c : Counter) : arrOf x (startOf x) c = 0 := by
  cases x <;> simp [arrOf, startOf, ringArr, afterPhaseArr]

theorem uinv_init (keep : Bool) (w : CellWrites) (init : DistState) :
    UInv keep w ((launch keep w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, rfl, ?_, fun x => ?_⟩
  · simp only [Launch.initial, launch, ne_eq, Option.map_eq_none_iff] at ha
    cases h : who? a with
    | none => simp [h] at ha
    | some x => exact ⟨x, eq_of_who? h⟩
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h
  · simp only [Launch.initial, launch, who?_agent, Option.map_some]
    exact .inr fun c _ => by simp [Trace.arrivals, Machine.trace, arrOf_start]

theorem uinv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hi : UInv keep w s) (st : step (launch keep w) s ch u) : UInv keep w u := by
  obtain ⟨hhist, hdom, hpend, hrost, harr⟩ := hi
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hE := stagesOf_good keep x
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      by_contra g
      rw [launch_program, (Stages.Exact.not_guard g).1] at success
      cases success
    have hp_ne : p ≠ .ring .stuck := by
      rintro rfl
      cases x with
      | ring r pid => exact g
      | prod r j => exact g
    have hnx : ((launch keep w).program x.agent).next p s.mem = fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact hE.next p s.mem g
    have hcur : ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this
      exact this.resolve_left hp_ne
    refine ⟨?_, ?_, hpend, ?_, ?_⟩
    · intro y hy
      simp only [List.mem_append, List.mem_singleton] at hy
      rcases hy with hy | rfl
      · exact hhist y hy
      · exact ⟨x.agent, rfl, rfl⟩
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · dsimp only at hb; rw [Function.update_of_ne hba] at hb; exact hdom b hb
    · rw [trace_segment]; exact hrost
    · intro y
      rw [trace_segment]
      by_cases hyx : y = x
      · subst hyx
        dsimp only; rw [Function.update_self, hnx]
        cases hg : grpOf keep y p with
        | none => simp [fixedNext, Next.cursor]
        | some ht =>
          obtain ⟨h, t⟩ := ht
          simp only [fixedNext, Next.cursor]
          exact ⟨p, hg, rfl, hcur⟩
      · dsimp only; rw [Function.update_of_ne (fun h => hyx (Who.agent_inj h))]
        exact harr y
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur : ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    obtain ⟨p, hg, rfl, hcnt⟩ := hcur
    have gok := groupOf_ok keep x p hg vs
    obtain ⟨hh, hp⟩ := fireGroup_eq events gok.noInit
    have htr : final.trace = s.trace ++ (h :: t).map (fun e => (e.actor, e.event)) := by
      simp only [Machine.trace, hh]; exact trace_issued _ _ _
    refine ⟨?_, ?_, hp.trans hpend, ?_, ?_⟩
    · intro y hy
      change y ∈ final.history at hy
      rw [hh] at hy
      simp only [List.mem_append, List.mem_map] at hy
      rcases hy with hy | ⟨e, he, rfl⟩
      · exact hhist y hy
      · exact ⟨x.agent, rfl, gok.actor e he⟩
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · change Function.update s.pc x.agent _ b ≠ none at hb
        rw [Function.update_of_ne hba] at hb; exact hdom b hb
    · rw [trace_fire, htr]
      refine roster_group (h :: t) s.trace hrost hcnt gok.actor gok.ok ?_
      rcases gok.shape with h0 | h0
      · subst h0; exact .inl (by simp)
      · exact .inr h0
    · intro y
      rw [trace_fire, htr]
      by_cases hyx : y = x
      · subst hyx
        dsimp only; rw [Function.update_self]
        exact gok.step.imp id fun hs c hc => by
          rw [arrivals_group _ _ _ _ _ gok.actor, if_pos rfl, hcnt c hc, hs c hc]
      · have hne : y.agent ≠ x.agent := fun h => hyx (Who.agent_inj h)
        dsimp only; rw [Function.update_of_ne hne]
        have hy := harr y
        revert hy
        rcases s.pc y.agent with _ | _ | ⟨h', t', k'⟩
        · simp
        · intro hy
          exact hy.imp id fun hs c hc => by
            rw [arrivals_group _ _ _ _ _ gok.actor, if_neg hne, Nat.add_zero]; exact hs c hc
        · rintro ⟨p', hg', hk', hy⟩
          refine ⟨p', hg', hk', fun c hc => ?_⟩
          rw [arrivals_group _ _ _ _ _ gok.actor, if_neg hne, Nat.add_zero]; exact hy c hc
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

theorem uinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : UInv keep w f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → UInv keep w f := by
    intro s sched f run
    induction run with
    | nil => exact id
    | cons st _ ih => exact fun hs => ih (uinv_step hs st)
  exact key _ _ _ run (uinv_init keep w init)

private theorem launch_program_cases (keep : Bool) (w : CellWrites) (a : Agent) :
    (∃ x, who? a = some x ∧ (launch keep w).program a = (stagesOf keep x).program) ∨
      (launch keep w).program a = idle a := by
  cases h : who? a with
  | none => exact .inr (by show (match who? a with | some x => _ | none => idle a) = _; rw [h])
  | some x => exact .inl ⟨x, rfl, by rw [eq_of_who? h, launch_program]⟩

/-- **`SoundLaunch` for the 2-CTA/rank D4 ring consumer launch (`reach := .ownRank`).**
Holds unconditionally from any initial state for both producer variants (`keep = false`
ordinary and `keep = true` persistent). -/
theorem launch_sound (keep : Bool) (w : CellWrites) : SoundLaunch (launch keep w) where
  localNext a := by
    rcases launch_program_cases keep w a with ⟨x, _, hp⟩ | hp <;> rw [hp]
    · exact (stagesOf_good keep x).nextLocal
    · intro _ _ _ _ _; rfl
  footprints a pc := by
    rcases launch_program_cases keep w a with ⟨x, _, hp⟩ | hp <;> rw [hp]
    · exact (stagesOf_good keep x).footprints pc
    · exact emptySegment_footprintSound a
  pidLength a c hs hc := by
    have : (who? a).isSome := by simpa [launch] using hs
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp this
    rw [eq_of_who? hx] at hc
    cases x <;> (simp only [Who.agent, ringAgent, prodAgent, Agent.cta?, Option.some.injEq] at hc; subst hc; rfl)
  groups a pc σ h t k hn := by
    rcases launch_program_cases keep w a with ⟨x, hx, hp⟩ | hp <;> rw [hp] at hn
    · obtain ⟨hg, _⟩ := (stagesOf_good keep x).next_emit hn
      have gok := groupOf_ok keep x pc hg []
      refine ⟨gok.cas, fun e he => ?_⟩
      rw [gok.actor e he, eq_of_who? hx]
      exact within_refl _
    · cases hn
  nestedPath s sched f run x hx y hy a hxa hya := by
    obtain ⟨b, hb, hob⟩ := (uinv_run run).1 x hx
    obtain ⟨b', hb', hob'⟩ := (uinv_run run).1 y hy
    rw [hxa] at hb; rw [hya] at hb'
    cases hb; cases hb'
    rw [hob, hob']
    exact .inl (within_refl _)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hxa hyb := by
    obtain ⟨a', ha', hoa⟩ := (uinv_run run).1 x hx
    obtain ⟨b', hb', hob⟩ := (uinv_run run).1 y hy
    rw [hxa] at ha'; rw [hyb] at hb'
    cases ha'; cases hb'
    rw [← hoa, ← hob, hox, hoy]
  rosters s sched f run := (uinv_run run).2.2.2.1

/-! ### Named start premises and host install lemmas (`moe_reduce_rs.py:922–924, 945`) -/

def counterAddr (r : Nat) : Addr := ⟨.global r, "counter", 0⟩
def readyAddr (r : Nat) : Addr := ⟨.global r, "ready", 0⟩
def symmSignalAddr (r seg : Nat) : Addr := ⟨.global r, "symm_signal", seg⟩
def rsCounterAddr (r seg : Nat) : Addr := ⟨.global r, "rs_counter", seg⟩

/-- **Named premise `CounterZero`:** both producer counters hold `.of .nat 0` at launch. -/
def CounterZero (init : DistState) : Prop := ∀ r : Fin 2, init.cell (counterAddr r) = .of .nat 0

/-- **Named premise `ReadyZero`:** both `gemm_done_signal` words read as natural 0 at launch. -/
def ReadyZero (init : DistState) : Prop := ∀ r : Fin 2, (init.cell (readyAddr r)).readAs .nat = some 0

/-- **Named premise `SymmSignalZero`:** all four symmetric ring signal words (`symm_barrier`
cleared at `moe_reduce_rs.py:922`) read as natural 0 at launch. -/
def SymmSignalZero (init : DistState) : Prop :=
  ∀ r seg : Fin 2, (init.cell (symmSignalAddr r seg)).readAs .nat = some 0

/-- **Named premise `RsCounterZero`:** all four `rs_counter` words (cleared at
`moe_reduce_rs.py:924`) hold `.of .nat 0` at launch. -/
def RsCounterZero (init : DistState) : Prop :=
  ∀ r seg : Fin 2, init.cell (rsCounterAddr r seg) = .of .nat 0

/-- **Named premise `WordsZero`:** both `SymmSignalZero` and `RsCounterZero` hold at launch. -/
def WordsZero (init : DistState) : Prop := SymmSignalZero init ∧ RsCounterZero init

/-- Installed state for the four `symm_signal` words. -/
def symmSignalInstalled (s : DistState) : DistState :=
  (((s.putCell (symmSignalAddr 0 0) (.of .nat 0)).putCell (symmSignalAddr 0 1) (.of .nat 0)).putCell
    (symmSignalAddr 1 0) (.of .nat 0)).putCell (symmSignalAddr 1 1) (.of .nat 0)

/-- Installed state for the four `rs_counter` words. -/
def rsCounterInstalled (s : DistState) : DistState :=
  (((s.putCell (rsCounterAddr 0 0) (.of .nat 0)).putCell (rsCounterAddr 0 1) (.of .nat 0)).putCell
    (rsCounterAddr 1 0) (.of .nat 0)).putCell (rsCounterAddr 1 1) (.of .nat 0)

/-- Installing the host's signed zero `.of .int 0` on all four `symm_signal` words through
the ring consumer's `.nvshmem true` reading (`ringArgs.signalRegion`) gives
`symmSignalInstalled s`, which satisfies `SymmSignalZero`. -/
theorem symmSignalZero_install (s : DistState)
    (h : ∀ r seg : Fin 2, s.cell (symmSignalAddr r seg) = .of .int 0) :
    [symmSignalAddr 0 0, symmSignalAddr 0 1, symmSignalAddr 1 0, symmSignalAddr 1 1].foldlM
        ((Frontend.SignalRegion.Reading.nvshmem Bool.true).install "symm_signal") s =
      .ok (symmSignalInstalled s) ∧
    SymmSignalZero (symmSignalInstalled s) := by
  have inst : ∀ (t : DistState) (a : Addr), t.cell a = .of .int 0 →
      (Frontend.SignalRegion.Reading.nvshmem Bool.true).install "symm_signal" t a =
        .ok (t.putCell a (.of .nat 0)) := by
    intro t a ht; unfold Frontend.SignalRegion.Reading.install; rw [ht]; rfl
  have c0 : s.cell (symmSignalAddr 0 0) = .of .int 0 := h 0 0
  have c1 : (s.putCell (symmSignalAddr 0 0) (.of .nat 0)).cell (symmSignalAddr 0 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [symmSignalAddr])]; exact h 0 1
  have c2 : ((s.putCell (symmSignalAddr 0 0) (.of .nat 0)).putCell (symmSignalAddr 0 1) (.of .nat 0)).cell
      (symmSignalAddr 1 0) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [symmSignalAddr]),
      DistState.cell_putCell_ne _ (by simp [symmSignalAddr])]
    exact h 1 0
  have c3 : (((s.putCell (symmSignalAddr 0 0) (.of .nat 0)).putCell (symmSignalAddr 0 1) (.of .nat 0)).putCell
      (symmSignalAddr 1 0) (.of .nat 0)).cell (symmSignalAddr 1 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [symmSignalAddr]),
      DistState.cell_putCell_ne _ (by simp [symmSignalAddr]),
      DistState.cell_putCell_ne _ (by simp [symmSignalAddr])]
    exact h 1 1
  refine ⟨?_, fun r seg => ?_⟩
  · have ok_bind : ∀ (a : DistState) (f : DistState → Except String DistState), (Except.ok a >>= f) = f a :=
      fun _ _ => rfl
    simp only [List.foldlM_cons, List.foldlM_nil, inst _ _ c0, ok_bind, inst _ _ c1, inst _ _ c2, inst _ _ c3]
    rfl
  · fin_cases r <;> fin_cases seg <;> simp [symmSignalInstalled, DistState.cell_putCell_ne, symmSignalAddr]

/-- Installing the host's signed zero `.of .int 0` on all four `rs_counter` words through
the ring consumer's `.int32` reading (`ringArgs.signalRegion`) gives `rsCounterInstalled s`,
which satisfies `RsCounterZero`. -/
theorem rsCounterZero_install (s : DistState)
    (h : ∀ r seg : Fin 2, s.cell (rsCounterAddr r seg) = .of .int 0) :
    [rsCounterAddr 0 0, rsCounterAddr 0 1, rsCounterAddr 1 0, rsCounterAddr 1 1].foldlM
        (Frontend.SignalRegion.Reading.int32.install "rs_counter") s =
      .ok (rsCounterInstalled s) ∧
    RsCounterZero (rsCounterInstalled s) := by
  have inst : ∀ (t : DistState) (a : Addr), t.cell a = .of .int 0 →
      Frontend.SignalRegion.Reading.int32.install "rs_counter" t a =
        .ok (t.putCell a (.of .nat 0)) := by
    intro t a ht; unfold Frontend.SignalRegion.Reading.install; rw [ht]; rfl
  have c0 : s.cell (rsCounterAddr 0 0) = .of .int 0 := h 0 0
  have c1 : (s.putCell (rsCounterAddr 0 0) (.of .nat 0)).cell (rsCounterAddr 0 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [rsCounterAddr])]; exact h 0 1
  have c2 : ((s.putCell (rsCounterAddr 0 0) (.of .nat 0)).putCell (rsCounterAddr 0 1) (.of .nat 0)).cell
      (rsCounterAddr 1 0) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [rsCounterAddr]),
      DistState.cell_putCell_ne _ (by simp [rsCounterAddr])]
    exact h 1 0
  have c3 : (((s.putCell (rsCounterAddr 0 0) (.of .nat 0)).putCell (rsCounterAddr 0 1) (.of .nat 0)).putCell
      (rsCounterAddr 1 0) (.of .nat 0)).cell (rsCounterAddr 1 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [rsCounterAddr]),
      DistState.cell_putCell_ne _ (by simp [rsCounterAddr]),
      DistState.cell_putCell_ne _ (by simp [rsCounterAddr])]
    exact h 1 1
  refine ⟨?_, fun r seg => ?_⟩
  · have ok_bind : ∀ (a : DistState) (f : DistState → Except String DistState), (Except.ok a >>= f) = f a :=
      fun _ _ => rfl
    simp only [List.foldlM_cons, List.foldlM_nil, inst _ _ c0, ok_bind, inst _ _ c1, inst _ _ c2, inst _ _ c3]
    rfl
  · fin_cases r <;> fin_cases seg <;> simp [rsCounterInstalled, DistState.cell_putCell_ne, rsCounterAddr]

/-! ### Non-vacuous concrete execution witness -/

/-- Concrete rank-0 / rank-1 non-zero FP16 input memory:
rank 0 has rows `[2, 3]` (token 0) and `[5, 7]` (token 1), with peer-written `symm[0] = 24`;
rank 1 has rows `[11, 13]` (token 0) and `[17, 19]` (token 1), with peer-written `symm[1] = 12`. -/
def witnessMem0 : RegionName → Nat → MemCell := symFp16Mem 2 3 5 7 24 0
def witnessMem1 : RegionName → Nat → MemCell := symFp16Mem 11 13 17 19 0 12

/-- Non-vacuous execution witness covering all 8 launched agents (`reach = .ownRank`) and
every ring consumer stage on concrete non-zero memory:
1. All 4 ring consumer CTAs (`pid ∈ {0, 1}` on ranks `0, 1`) and all 4 producers start in `launch`.
2. `ringReady` emits the GPU-acquire `EQ 1` wait on `ready[r]`.
3. `reduceTopkNoBiasBody` (`r0ComputePub`) stores `5 + 7 = 12` to rank 1's `symm[1]` (rank 0, `pid = 0`)
   and `11 + 13 = 24` to rank 0's `symm[0]` (rank 1, `pid = 0`), while `pid = 1` leaves memory untouched.
4. `CounterRepair.ring` (`r0Fence`, `r0Branch`) skips `if value == npid - 1:` on `old = 0`
   (non-last, entering `ringReceive`) and emits `.fence (.shmem .release)` (`r0Fence`)
   followed by `.shmem .release` `signal_op` to peer's `symm_signal` (`r0Branch true`) on
   `old = 1` (last arriver).
5. `ringReceive` (`r1Wait`, `r1PhaseArr`, `r1PhaseWait`) emits `.shmem .acquire` `EQ 1` wait on
   `symm_signal[r]` followed by `__syncthreads()` arrival and wait on `.phase ⟨r, [pid]⟩ 0`.
6. `reduceTopkBiasBody` (`r1ComputePub`) adds local top-k sum + peer-written `symm[r]` bias:
   `(2 + 3) + 24 = 29` on rank 0 `output[0]` and `(17 + 19) + 12 = 48` on rank 1 `output[0]`
   (`pid = 0`), while `pid = 1` leaves memory untouched.
7. Round 1 `CounterRepair.ring` (`r1Fence`, `r1Branch`) finishes on `old = 0` and emits
   `.fence (.shmem .release)` followed by `signal_op` on `old = 1`. -/
theorem concrete_ring_witness (keep : Bool) (w : CellWrites) :
    (launch keep w).reach = .ownRank ∧
    (∀ r pid : Fin 2, (launch keep w).start (ringAgent r pid) = some (.ring .ready)) ∧
    (∀ r j : Fin 2, (launch keep w).start (prodAgent r j) = some (.prod .start)) ∧
    (r0PostState 0 0 { (default : BlockState) with mem := witnessMem0 }).mem (peerSymmView 0 0) 1 =
      .of .fp16 (5 + 7) ∧
    (r0PostState 1 0 { (default : BlockState) with mem := witnessMem1 }).mem (peerSymmView 1 0) 0 =
      .of .fp16 (11 + 13) ∧
    (r0PostState 0 1 { (default : BlockState) with mem := witnessMem0 }).mem = witnessMem0 ∧
    (r1PostState 0 0 { (default : BlockState) with mem := witnessMem0 }).mem "output" 0 =
      .of .fp16 ((2 + 3) + 24) ∧
    (r1PostState 1 0 { (default : BlockState) with mem := witnessMem1 }).mem "output" 0 =
      .of .fp16 ((17 + 19) + 12) ∧
    (r1PostState 1 1 { (default : BlockState) with mem := witnessMem1 }).mem = witnessMem1 ∧
    ringGroup 0 0 .ready =
      some (⟨ringAgent 0 0, .wait (.word ⟨.global 0, "ready", 0⟩) .eq 1 (.atomic .gpu .acquire), .noValue⟩, []) ∧
    ringGroup 0 1 .r0Fence =
      some (⟨ringAgent 0 1, .fence (.shmem .release), .noValue⟩, []) ∧
    ringGroup 0 1 (.r0Branch Bool.true) =
      some (⟨ringAgent 0 1, .bump ⟨.word ⟨.global 1, "symm_signal", 1⟩, .set, 1, .shmem .release⟩, .noValue⟩, []) ∧
    ringGroup 0 0 (.r0Branch Bool.false) =
      some (⟨ringAgent 0 0, .wait (.word ⟨.global 0, "symm_signal", 0⟩) .eq 1 (.shmem .acquire), .noValue⟩, []) ∧
    ringGroup 1 0 .r1Wait =
      some (⟨ringAgent 1 0, .wait (.word ⟨.global 1, "symm_signal", 1⟩) .eq 1 (.shmem .acquire), .noValue⟩, []) ∧
    ringGroup 1 0 .r1PhaseArr =
      some (⟨ringAgent 1 0, .bump ⟨.phase ⟨1, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩, []) ∧
    ringGroup 1 0 .r1PhaseWait =
      some (⟨ringAgent 1 0, .wait (.phase ⟨1, [0]⟩ 0) .ge 1 (.atomic .cta .acquire), .noValue⟩, []) ∧
    ringGroup 0 0 (.r1Branch Bool.false) = none ∧
    ringGroup 0 1 .r1Fence =
      some (⟨ringAgent 0 1, .fence (.shmem .release), .noValue⟩, []) ∧
    ringGroup 0 1 (.r1Branch Bool.true) =
      some (⟨ringAgent 0 1, .bump ⟨.word ⟨.global 1, "symm_signal", 0⟩, .set, 1, .shmem .release⟩, .noValue⟩, []) := by
  refine ⟨rfl, fun r pid => by fin_cases r <;> fin_cases pid <;> rfl,
    fun r j => by fin_cases r <;> fin_cases j <;> rfl,
    (r0_store_eq 2 3 5 7 24 0).1, (r0_store_eq 11 13 17 19 0 12).2,
    (pid1_mem_unchanged 0 _).1,
    (r1_store_eq 2 3 5 7 24 0).1, (r1_store_eq 11 13 17 19 0 12).2,
    (pid1_mem_unchanged 1 _).2,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

#axiomsClean stagesOf_good
#axiomsClean groupOf_ok
#axiomsClean launch_sound
#axiomsClean symmSignalZero_install
#axiomsClean rsCounterZero_install
#axiomsClean concrete_ring_witness
#print_trust_assumptions launch_sound
#print_trust_assumptions symmSignalZero_install
#print_trust_assumptions rsCounterZero_install
#print_trust_assumptions concrete_ring_witness

end
end VeriTile.Bench.MoeReduceRS.RingConsumerSound
