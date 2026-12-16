import bench.dist.tutorials.T06.Proofs.FullHostDRF

/-! Negative counterexamples directly on the single-scheduler full T06 host
transcription `FullHost.launch`, each removing a single synchronization
mechanism while leaving all other roles, segments, and instructions unchanged:

1. `eraseK11Acquire`: removes ONLY the single K11 round-0 acquire wait
   (`wait (flag 0 1 0) == 1`) on `k11Lane 1 0 0` (retaining its reset `set 0`).
   Exhibits a concrete reachable `DataRace` on `scatter[1, 1, 0]` for both
   `tma = false` and `tma = true` and any `Inputs`, refuting `DRF` and
   `ImplementsAll`, while intact `FullHost.launch` excludes it.

2. `eraseWorldBarrier`: removes ONLY T06:398 (`nvshmem_barrier_all_on_stream`,
   skipping `waitFor 0..3`, `arrive`, `waitAll` on `proxy r`).
   Exhibits a single `Complete` execution on the full host transcription that:
   - contains a concrete `DataRace` on `p2p[3, 0]` (`dstOf 1`) for any `Inputs`,
     and
   - on concrete inputs `[1, 2, 3, 4]` (for both `tma = false` and `tma = true`),
     completes with wrong final S7 output `7 ≠ 10` at `FinalFour.output 3`,
     refuting `ImplementsAll` on completed runs while intact `FullHost.launch`
     proves exact signed S7 `10`. -/

namespace VeriTile.Bench.T06.FullHostNegative
open VeriTile.Dist VeriTile.Triton VeriTile.Interp
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06.LocalReduction
open VeriTile.Bench.T06.WorldBarrier hiding launch
open VeriTile.Bench.T06.FullHost
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private wordFrom from bench.dist.tutorials.T06.Proofs.FinalFour

/-! ## 1. Common zero-initialized BF16 ambient buffer and run helpers -/

def bf16Zero : Word := FP.round .bf16 .ieeeValue 0

def bf16ZeroAmbient : DistState :=
  { numRanks := 4, cell := fun _ => bf16Payload bf16Zero, context := (DistState.single default).context }

def sampleInputs : Inputs := fun q _ => FP.round .bf16 .ieeeValue (q.val + 1 : Rat)

def sampleValues : Fin 4 → Fin 4 → Rat := fun q _ => (q.val + 1 : Rat)

private theorem append_run {l : Launch Nat} {a b c : Config Nat} {xs ys : Schedule}
    (r1 : Run l a xs b) (r2 : Run l b ys c) : Run l a (xs ++ ys) c := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem not_inFlight_of_no_init {h : History}
    (hno : ∀ o ∈ h, ∀ tr, o.event? ≠ some (o.owner, .initiate tr)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨tr, hpend, _⟩
  unfold Transfer.pending at hpend
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨o, ho, hox⟩ := List.mem_filterMap.mp hx
    have h1 := hno o ho tr
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hox
    | issued a em =>
      simp [Occurrence.event?] at hox; subst hox
      simp only [decide_eq_true_eq]; intro hEq
      exact h1 (by simp [Occurrence.event?, Occurrence.owner, hEq])
    | delivered a tr' st =>
      simp [Occurrence.event?] at hox; subst hox; simp
  omega

private theorem not_pendingFence_of_empty {s : Machine} (hp : s.pending = []) (em : Emission) :
    ¬ PendingFence s em := by
  simp [PendingFence, hp]

private theorem not_pendingFence_of_no_shmem {s : Machine} {em : Emission}
    (hno : ∀ o ∈ s.history, ∀ caller mo, o.event? ≠ some (caller, .fence (.shmem mo)))
    (hnr : ∀ n mo, em.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem mo⟩) :
    ¬ PendingFence s em := by
  have hno' : ∀ (i : Nat) (mo : MemOrder),
      (s.history[i]?.bind Occurrence.event? = some (em.actor, .fence (.shmem mo))) = False := by
    intro i mo; refine eq_false fun h => ?_
    obtain ⟨o, ho, hev⟩ := Option.bind_eq_some_iff.mp h
    exact hno o (List.mem_of_getElem? ho) _ _ hev
  have hnr' : ∀ (n : Nat) (mo : MemOrder),
      (em.event = .bump ⟨.rendezvous n, .add, 1, .shmem mo⟩) = False :=
    fun n mo => eq_false (hnr n mo)
  simp [PendingFence, hno', hnr']

private theorem agent_within_self' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem accessibleAt_own' {symm : RegionName → Bool} {a : Agent} {p : Addr}
    {r : Rank} (hp : p.space = .global r) (ha : a.rankOf = r) :
    AccessibleAt symm a p :=
  ⟨by simp [Accessible, hp], by rw [hp]; exact Or.inl ha.symm⟩

private theorem accessibleAt_symm' {symm : RegionName → Bool} {a : Agent} {p : Addr}
    {r : Rank} (hp : p.space = .global r) (hs : symm p.region = Bool.true) :
    AccessibleAt symm a p :=
  ⟨by simp [Accessible, hp], by rw [hp]; exact Or.inr hs⟩

private theorem step_idle_emit {l : Launch Nat} {s : Config Nat} {a : Agent} {pc next : Nat}
    {h : Emission} {t : List Emission}
    (atPC : s.pc a = some (.ready pc))
    (hseg : (l.program a).segment pc = idleSeg a)
    (hnext : (l.program a).next pc s.mem = .emitGroup h t (fun _ => next)) :
    step l s (.agent a) { s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a (some (.waiting h t (fun _ => next))) } := by
  have st := step.segment (l := l) (s := s) (a := a) (pc := pc) (seg := idleSeg a) (mem := s.mem)
    atPC hseg.symm rfl (by simp [idleSeg]) rfl
  simpa [idleSeg, hnext, Next.cursor] using st

private theorem step_idle_finish {l : Launch Nat} {s : Config Nat} {a : Agent} {pc : Nat}
    (atPC : s.pc a = some (.ready pc))
    (hseg : (l.program a).segment pc = idleSeg a)
    (hnext : (l.program a).next pc s.mem = .finish) :
    step l s (.agent a) { s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a none } := by
  have st := step.segment (l := l) (s := s) (a := a) (pc := pc) (seg := idleSeg a) (mem := s.mem)
    atPC hseg.symm rfl (by simp [idleSeg]) rfl
  simpa [idleSeg, hnext, Next.cursor] using st

private theorem step_fire_single {l : Launch Nat} {s : Config Nat} {a : Agent} {em : Emission}
    {k : List (Option MemCell) → Nat} {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting em [] k))
    (hact : em.actor = a)
    (hacc : em.event.AccessibleBy l.symm em.actor)
    (hfree : ∀ kind p m, (kind, p, m) ∈ em.event.accesses → ¬ InFlight s.trace p)
    (hord : ¬ PendingFence s.toMachine em)
    (hf : Fire l s.toMachine em mem' pend' v) :
    step l s (.agent a) {
      mem := mem'
      history := s.history ++ [.issued a em]
      pending := pend'
      pc := Function.update s.pc a (some (.ready (k [v]))) } :=
  step.fire (l := l) (s := s) (a := a) (h := em) (t := []) (k := k)
    (final := ⟨mem', s.history ++ [.issued a em], pend'⟩) (values := [v])
    atPC (by intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_self' a)
    (.cons hacc hfree hord hf (.nil _))

private theorem step_fire_pair {l : Launch Nat} {s : Config Nat} {a : Agent} {em₁ em₂ : Emission}
    {k : List (Option MemCell) → Nat} {mem1 mem2 : DistState} {pend1 pend2 : List Outstanding} {v1 v2 : Option MemCell}
    (atPC : s.pc a = some (.waiting em₁ [em₂] k))
    (hact₁ : em₁.actor = a) (hact₂ : em₂.actor = a)
    (hacc₁ : em₁.event.AccessibleBy l.symm em₁.actor)
    (hfree₁ : ∀ kind p m, (kind, p, m) ∈ em₁.event.accesses → ¬ InFlight s.trace p)
    (hord₁ : ¬ PendingFence s.toMachine em₁)
    (hf₁ : Fire l s.toMachine em₁ mem1 pend1 v1)
    (hacc₂ : em₂.event.AccessibleBy l.symm em₂.actor)
    (hfree₂ : ∀ kind p m, (kind, p, m) ∈ em₂.event.accesses →
      ¬ InFlight (Machine.trace ⟨mem1, s.history ++ [.issued a em₁], pend1⟩) p)
    (hord₂ : ¬ PendingFence ⟨mem1, s.history ++ [.issued a em₁], pend1⟩ em₂)
    (hf₂ : Fire l ⟨mem1, s.history ++ [.issued a em₁], pend1⟩ em₂ mem2 pend2 v2) :
    step l s (.agent a) {
      mem := mem2
      history := (s.history ++ [.issued a em₁]) ++ [.issued a em₂]
      pending := pend2
      pc := Function.update s.pc a (some (.ready (k [v1, v2]))) } :=
  step.fire (l := l) (s := s) (a := a) (h := em₁) (t := [em₂]) (k := k)
    (final := ⟨mem2, (s.history ++ [.issued a em₁]) ++ [.issued a em₂], pend2⟩) (values := [v1, v2])
    atPC
    (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> [rw [hact₁]; rw [hact₂]] <;> exact agent_within_self' a)
    (.cons hacc₁ hfree₁ hord₁ hf₁ (.cons hacc₂ hfree₂ hord₂ hf₂ (.nil _)))

private theorem counter_value_append_zero (init : Counter → Nat) (tr1 tr2 : Trace) (c : Counter)
    (hno : ∀ x ∈ tr2, ∀ b, x.2.bump? = some b → b.counter ≠ c) :
    Counter.value init (tr1 ++ tr2) c = Counter.value init tr1 c := by
  unfold Counter.value
  rw [List.foldl_append]
  have go : ∀ (xs : Trace) (n : Nat), (∀ x ∈ xs, ∀ b, x.2.bump? = some b → b.counter ≠ c) →
      xs.foldl (fun k x => match x.2.bump? with
        | some b => if b.counter = c then b.op.apply k b.amount else k
        | none => k) n = n := by
    intro xs; induction xs with
    | nil => intro n _; rfl
    | cons y ys ih =>
      intro n h
      simp only [List.foldl_cons]
      cases hb : y.2.bump? with
      | none => exact ih n (fun z hz => h z (List.mem_cons_of_mem _ hz))
      | some b =>
        have hne := h y (List.mem_cons_self ..) b hb
        simp [hne, ih n (fun z hz => h z (List.mem_cons_of_mem _ hz))]
  exact go tr2 _ hno

private theorem no_hb_into_fresh_segment {l : Launch Nat} {h : History} {p : Addr}
    {i j : Nat} {a : Agent} {rd wr : Set Addr}
    (hj : h[j]? = some (.segment a rd wr))
    (hfresh : ∀ (u : Nat) (x : Occurrence), u < j → h[u]? = some x → x.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hhb
  cases hhb with
  | single hdirect | tail _ hdirect =>
    obtain ⟨x, y, hx, hy, lt, hcase⟩ := hdirect
    have hyEq : y = .segment a rd wr := Option.some.inj (hy.symm.trans hj)
    subst hyEq
    rcases hcase with ⟨a', hpx, hpy⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨_, _, _, _, _, hyev, _⟩ | hcnt | hbar | hquiet
    · have haEq : a = a' := Option.some.inj hpy; subst haEq
      exact hfresh _ x lt hx hpx
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyev, _⟩ := hround
      rw [hy] at hyev; simp [Occurrence.event?] at hyev
    · cases hdel
    · simp [Occurrence.event?] at hyev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hyev, _⟩ := hcnt
      rw [hy] at hyev; simp [Occurrence.event?] at hyev
    · obtain ⟨_, _, _, _, _, _, _, _, _, hround⟩ := hbar
      obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyev, _⟩ := hround
      rw [hy] at hyev; simp [Occurrence.event?] at hyev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyev, _⟩ := hquiet
      rw [hy] at hyev; simp [Occurrence.event?] at hyev

/-! ## 2. Counterexample 1: Removing ONE K11 round-0 acquire wait on full host transcription -/

/-- Exact full T06 host transcription `FullHost.launch` with ONLY the single
K11 round-0 acquire wait (`wait (flag 0 1 0) == 1`) removed from `k11Lane 1 0 0`
(retaining its reset `set 0`). All other 1023 K11 lanes, host scatter copies,
local reductions, K12 puts, world barrier proxies, and final readers are
unchanged. -/
def eraseK11Acquire (tma : Bool) (w : CellWrites) : Launch Nat :=
  let base := launch tma w
  { base with
    program := fun a =>
      if a = k11Lane 1 0 0 then
        ⟨(base.program a).segment,
         fun pc m =>
           if pc = 2 then .emitGroup (k11RecvSetEm 0 1 0 0) [] (fun _ => 3)
           else (base.program a).next pc m⟩
      else base.program a }

private theorem eraseK11_agree_lane {tma w} (t : Fin 128) (hne : t ≠ 0) :
    (eraseK11Acquire tma w).program (k11Lane 1 0 t) = (launch Bool.false w).program (k11Lane 1 0 t) := by
  have hneA : k11Lane 1 0 t ≠ k11Lane 1 0 0 := fun h => hne (Fin.ext (Agent.thread.inj h).2.2)
  have hro : roleOf (k11Lane 1 0 t) = some (.k11 1 0 t) := roleOf_agentOf (.k11 1 0 t)
  simp only [eraseK11Acquire, if_neg hneA, launch, hro]
  congr 1

private theorem eraseK11_agree_lane0_pc {tma w} {pc : Nat} (hpc : pc ≠ 2) :
    ((eraseK11Acquire tma w).program (k11Lane 1 0 0)).segment pc =
      ((launch Bool.false w).program (k11Lane 1 0 0)).segment pc ∧
    ∀ m, ((eraseK11Acquire tma w).program (k11Lane 1 0 0)).next pc m =
      ((launch Bool.false w).program (k11Lane 1 0 0)).next pc m := by
  have hro : roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) := roleOf_agentOf (.k11 1 0 0)
  simp only [eraseK11Acquire, ite_true, launch, hro]
  exact ⟨by simp [roleSeg], fun _ => by simp [hpc]⟩

/-- Concrete reachable data race on `scatter[1, 1, 0]` in `eraseK11Acquire`:
with only the single K11 round-0 acquire wait removed on `k11Lane 1 0 0`,
Rank 1 executes scatter 0, completes its entire 128-thread K11 round-0 barrier
without waiting for Rank 0, and executes `localReduceSeg 1 0` (reading stale
`scatter[1, 1, 0]`) BEFORE `mainHost 0` runs `scatterRoundSeg 0 0` (writing
`scatter[1, 1, 0]`). Holds for both `tma = false` and `tma = true` and any
inputs `x`. -/
theorem eraseK11Acquire_race (tma : Bool) (x : Inputs) (w : CellWrites) :
    ∃ sched f, Run (eraseK11Acquire tma w) ((eraseK11Acquire tma w).initial (setup x bf16ZeroAmbient)) sched f ∧
      DataRace (eraseK11Acquire tma w) f.history := by
  let L := eraseK11Acquire tma w
  let s0 := L.initial (setup x bf16ZeroAmbient)
  have hinit0 : ∀ a, s0.pc a = if (roleOf a).isSome then some (.ready 0) else none := by
    intro a; simp [s0, L, eraseK11Acquire, Launch.initial, launch]
  -- 1. mainHost 1: scatterRoundSeg 1 0 + relEm k11Start 1 0
  have hmain1_pc : s0.pc (mainHost 1) = some (.ready 0) := by
    rw [hinit0]; simp [show roleOf (mainHost 1) = some (.main 1) from roleOf_agentOf (.main 1)]
  have hmain1_ne : mainHost 1 ≠ k11Lane 1 0 0 := by decide
  have hmain1_seg : (L.program (mainHost 1)).segment 0 = scatterRoundSeg 1 0 := by
    simp [L, eraseK11Acquire, hmain1_ne, launch, show roleOf (mainHost 1) = some (.main 1) from roleOf_agentOf (.main 1), roleSeg]
  have hmain1_next : (L.program (mainHost 1)).next 0 s0.mem =
      .emitGroup (relEm (mainHost 1) (k11Start 1 0)) [] (fun _ => 1) := by
    simp [L, eraseK11Acquire, hmain1_ne, launch, show roleOf (mainHost 1) = some (.main 1) from roleOf_agentOf (.main 1), roleGroups]
  let m1 := SerialCopy.copy 0 1 1 (SerialCopy.copy 0 1 0 s0.mem)
  have hst_m1_seg : step L s0 (.agent (mainHost 1)) { s0 with
      mem := m1
      history := [Occurrence.segment (mainHost 1) (scatterReads 1 0) (scatterWrites 1 0)]
      pc := Function.update s0.pc (mainHost 1) (some (.waiting (relEm (mainHost 1) (k11Start 1 0)) [] (fun _ => 1))) } := by
    have hrun : (scatterRoundSeg 1 0).run s0.mem = some m1 := rfl
    have st := step.segment (l := L) (s := s0) (a := mainHost 1) (pc := 0)
      (seg := scatterRoundSeg 1 0) (mem := m1) hmain1_pc hmain1_seg.symm rfl
      (by intro p hp; simp [scatterRoundSeg, scatterReads, scatterWrites, node, localRank, rankAt, target] at hp
          rcases hp with rfl | rfl | rfl | rfl
          · exact ⟨accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]), by simp [s0, Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩
          · exact ⟨accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]), by simp [s0, Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩
          · exact ⟨accessibleAt_own' rfl rfl, by simp [s0, Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩
          · exact ⟨accessibleAt_own' rfl rfl, by simp [s0, Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩)
      hrun
    simpa [s0, Launch.initial, hmain1_next, Next.cursor, scatterRoundSeg] using st
  set s1 : Config Nat := { s0 with
    mem := m1
    history := [Occurrence.segment (mainHost 1) (scatterReads 1 0) (scatterWrites 1 0)]
    pc := Function.update s0.pc (mainHost 1) (some (.waiting (relEm (mainHost 1) (k11Start 1 0)) [] (fun _ => 1))) }
  have hk11Start0 : (m1.cell (k11Start 1 0)).readAs .nat = some 0 := by
    have hne1 : k11Start 1 0 ≠ SerialCopy.scatter 1 1 1 := by decide
    have hne2 : k11Start 1 0 ≠ SerialCopy.scatter 0 1 1 := by decide
    change ((SerialCopy.copy 0 1 1 (SerialCopy.copy 0 1 0 (setup x bf16ZeroAmbient))).cell (k11Start 1 0)).readAs .nat = some 0
    simp [SerialCopy.copy, node, localRank, rankAt, target, DistState.cell_putCell_ne _ hne1, DistState.cell_putCell_ne _ hne2, setup_k11Start]
  have hst_m1_rel : step L s1 (.agent (mainHost 1)) {
      mem := w.put m1 (k11Start 1 0) (.of .nat 1)
      history := s1.history ++ [.issued (mainHost 1) (relEm (mainHost 1) (k11Start 1 0))]
      pending := []
      pc := Function.update s1.pc (mainHost 1) (some (.ready 1)) } := by
    have hf := Fire.bump (l := L) (s := s1.toMachine) (mainHost 1)
      ⟨.word (k11Start 1 0), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => hk11Start0)
    have hf' : Fire L s1.toMachine (relEm (mainHost 1) (k11Start 1 0))
        (w.put m1 (k11Start 1 0) (.of .nat 1)) [] (some (.of .nat 0)) := by
      simpa [bumpMem, L, eraseK11Acquire, launch, SignalOp.apply, s1, s0, Launch.initial] using hf
    exact step_fire_single (l := L) (s := s1) (a := mainHost 1) (by dsimp [s1]; rw [Function.update_self]) rfl
      (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
      (fun _ _ _ _ => not_inFlight_of_no_init (by intro o ho; simp [s1] at ho; subst ho; simp [Occurrence.event?]) _)
      (not_pendingFence_of_empty rfl _) hf'
  set s2 : Config Nat := {
    mem := w.put m1 (k11Start 1 0) (.of .nat 1)
    history := s1.history ++ [.issued (mainHost 1) (relEm (mainHost 1) (k11Start 1 0))]
    pending := []
    pc := Function.update s1.pc (mainHost 1) (some (.ready 1)) }
  -- 2. All 128 lanes of k11 1 0 run pc = 0 (acq k11Start 1 0)
  have hprog_pc0 : ∀ t : Fin 128,
      ((L.program (k11Lane 1 0 t)).segment 0 = ((launch Bool.false w).program (k11Lane 1 0 t)).segment 0) ∧
      ∀ m, (L.program (k11Lane 1 0 t)).next 0 m = ((launch Bool.false w).program (k11Lane 1 0 t)).next 0 m := by
    intro t; by_cases h0 : t = 0
    · subst h0; exact eraseK11_agree_lane0_pc (by decide)
    · rw [eraseK11_agree_lane t h0]; exact ⟨rfl, fun _ => rfl⟩
  have hrun_start : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s2 cs s' ∧ s'.mem = s2.mem ∧ s'.pending = [] ∧
        (∀ t : Fin 128, t.val < k → s'.pc (k11Lane 1 0 t) = some (.ready 1)) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane 1 0 t) → s'.pc a = s2.pc a) ∧
        (∀ o ∈ s'.history, o.program? ≠ some (mainHost 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr)) := by
    intro k hk; induction k with
    | zero =>
      refine ⟨[], s2, .nil s2, rfl, rfl, fun _ h => by omega, fun _ _ => rfl, ?_⟩
      intro o ho; simp [s2, s1] at ho; rcases ho with rfl | rfl
      · exact ⟨by decide, fun _ => by simp [Occurrence.event?]⟩
      · exact ⟨by decide, fun _ => by simp [Occurrence.event?, relEm]⟩
    | succ m ih =>
      obtain ⟨cs1, stA, runA, hmA, hpA, hpcIn, hpcOut, hhistA⟩ := ih (by omega)
      let tm : Fin 128 := ⟨m, by omega⟩
      have hat : stA.pc (k11Lane 1 0 tm) = some (.ready 0) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp only [tm] at h1; omega)]
        have hne : k11Lane 1 0 tm ≠ mainHost 1 := by intro h; cases h
        simp [s2, s1, Function.update_of_ne hne, hinit0, show roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) from roleOf_agentOf (.k11 1 0 tm)]
      have hseg : (L.program (k11Lane 1 0 tm)).segment 0 = idleSeg (k11Lane 1 0 tm) := by
        rw [(hprog_pc0 tm).1]; simp [launch, show roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) from roleOf_agentOf (.k11 1 0 tm), roleSeg, agentOf]
      have hnext : (L.program (k11Lane 1 0 tm)).next 0 stA.mem =
          .emitGroup (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1) [] (fun _ => 1) := by
        rw [(hprog_pc0 tm).2]
        have hg : (roleGroups (.k11 1 0 tm))[0]? = some (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [hu]
        simp [launch, show roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) from roleOf_agentOf (.k11 1 0 tm), hg]
      have st1 := step_idle_emit hat hseg hnext
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane 1 0 tm) (some (.waiting (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1) [] (fun _ => 1))) }
      have hnoInitB : ∀ o ∈ stB.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
        intro o ho; rcases List.mem_append.mp ho with h1 | h2
        · exact (hhistA o h1).2
        · simp at h2; subst h2; intro _; simp [Occurrence.event?]
      have hfire : Fire L stB.toMachine (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1) stB.mem stB.pending (some (.of .nat 1)) :=
        .wait _ _ _ _ _ 1 (by change (stA.mem.cell (k11Start 1 0)).readAs .nat = some 1; rw [hmA]; simp [s2, w.read_same]) (Nat.le_refl 1)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane 1 0 tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
        (fun _ _ _ _ => not_inFlight_of_no_init hnoInitB _)
        (not_pendingFence_of_empty (show stB.pending = [] from hpA) _) hfire
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane 1 0 tm) (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1)]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane 1 0 tm) (some (.ready 1)) }
      refine ⟨cs1 ++ [.agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm)], stC,
        append_run runA (.cons st1 (.cons st2 (.nil _))), hmA, hpA, ?_, ?_, ?_⟩
      · intro t ht
        by_cases eq : t.val = m
        · have : t = tm := Fin.ext eq; subst this; simp [stC, stB, Function.update_self]
        · have hne : k11Lane 1 0 t ≠ k11Lane 1 0 tm := fun h => eq (Agent.thread.inj h).2.2
          simp only [stC, stB, Function.update_of_ne hne]; exact hpcIn t (by omega)
      · intro a hne
        have hneM := hne tm (by dsimp [tm]; omega)
        simp only [stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega))
      · intro o ho
        rcases List.mem_append.mp ho with h1 | h2
        · rcases List.mem_append.mp h1 with h11 | h12
          · exact hhistA o h11
          · simp at h12; subst h12; exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?]⟩
        · simp at h2; subst h2; exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, acqEm]⟩
  obtain ⟨cs_st, s3, run_st, hm3, hp3, hpc3In, hpc3Out, hhist3⟩ := hrun_start 128 (Nat.le_refl 128)
  -- 3. Active lanes t = 0 and t = 1 run pc = 1 (k11Send) and pc = 2 (mutated k11Recv on t=0, intact on t=1)
  have hflag01_0 : (s3.mem.cell (NativeWorld.flag 0 0 1)).readAs .nat = some 0 := by
    rw [hm3]
    change ((w.put m1 (k11Start 1 0) (.of .nat 1)).cell (NativeWorld.flag 0 0 1)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ (by decide : NativeWorld.flag 0 0 1 ≠ k11Start 1 0)]
    change ((SerialCopy.copy 0 1 1 (SerialCopy.copy 0 1 0 (setup x bf16ZeroAmbient))).cell (NativeWorld.flag 0 0 1)).readAs .nat = some 0
    simp [SerialCopy.copy, node, localRank, rankAt, target, DistState.cell_putCell_ne _ (by decide : NativeWorld.flag 0 0 1 ≠ SerialCopy.scatter 1 1 1),
      DistState.cell_putCell_ne _ (by decide : NativeWorld.flag 0 0 1 ≠ SerialCopy.scatter 0 1 1)]
    exact setup_flags x bf16ZeroAmbient 0 0 1
  have hflag11_0 : (s3.mem.cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0 := by
    rw [hm3]
    change ((w.put m1 (k11Start 1 0) (.of .nat 1)).cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ (by decide : NativeWorld.flag 0 1 1 ≠ k11Start 1 0)]
    change ((SerialCopy.copy 0 1 1 (SerialCopy.copy 0 1 0 (setup x bf16ZeroAmbient))).cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0
    simp [SerialCopy.copy, node, localRank, rankAt, target, DistState.cell_putCell_ne _ (by decide : NativeWorld.flag 0 1 1 ≠ SerialCopy.scatter 1 1 1),
      DistState.cell_putCell_ne _ (by decide : NativeWorld.flag 0 1 1 ≠ SerialCopy.scatter 0 1 1)]
    exact setup_flags x bf16ZeroAmbient 0 1 1
  -- Lane 0 pc = 1: k11Send 1 0 0 (sets flag 0 0 1 := 1)
  have h0_seg1 : (L.program (k11Lane 1 0 0)).segment 1 = idleSeg (k11Lane 1 0 0) := by
    rw [(eraseK11_agree_lane0_pc (by decide)).1]; simp [launch, show roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) from roleOf_agentOf (.k11 1 0 0), roleSeg, agentOf]
  have h0_next1 : (L.program (k11Lane 1 0 0)).next 1 s3.mem =
      .emitGroup (k11Send 1 0 0).1 [k11SendSetEm 0 0 1 0] (fun _ => 2) := by
    rw [(eraseK11_agree_lane0_pc (by decide)).2]
    have hg : (roleGroups (.k11 1 0 0))[1]? = some ((k11Send 1 0 0).1, [k11SendSetEm 0 0 1 0]) := by
      unfold roleGroups k11BodyGroups; simp [k11Send, k11SendSetEm, node, localRank, rankAt]
    simp [launch, show roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) from roleOf_agentOf (.k11 1 0 0), hg]
  have st_0s1 := step_idle_emit (hpc3In 0 (by decide)) h0_seg1 h0_next1
  set s3a : Config Nat := { s3 with
    history := s3.history ++ [.segment (k11Lane 1 0 0) ∅ ∅]
    pc := Function.update s3.pc (k11Lane 1 0 0) (some (.waiting (k11Send 1 0 0).1 [k11SendSetEm 0 0 1 0] (fun _ => 2))) }
  have hnoI_3a : ∀ o ∈ s3a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact (hhist3 o h1).2
    · simp at h2; subst h2; intro _; simp [Occurrence.event?]
  have hnoI_3a' : ∀ o ∈ s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_3a o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, k11Send]
  have hf_0s1 : Fire L s3a.toMachine (k11Send 1 0 0).1 s3a.mem s3a.pending (some (.of .nat 0)) :=
    .wait _ _ _ _ _ 0 hflag01_0 rfl
  have hf_0s2 : Fire L ⟨s3a.mem, s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], s3a.pending⟩
      (k11SendSetEm 0 0 1 0) (w.put s3.mem (NativeWorld.flag 0 0 1) (.of .nat 1)) s3a.pending none := by
    have hf := Fire.bump (l := L) (s := ⟨s3a.mem, s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], s3a.pending⟩)
      (k11Lane 1 0 0) ⟨.word (NativeWorld.flag 0 0 1), .set, 1, .atomic .sys .release⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, SignalOp.apply, s3a, k11SendSetEm, rankAt] using hf
  have st_0s2 := step_fire_pair (l := L) (s := s3a) (a := k11Lane 1 0 0) (by dsimp [s3a]; rw [Function.update_self]) rfl rfl
    (fun _ _ _ hm => by simp [k11Send, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]))
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_3a _)
    (not_pendingFence_of_empty (show s3a.pending = [] from hp3) _) hf_0s1
    (fun _ _ _ hm => by simp [k11SendSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]))
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_3a' _)
    (not_pendingFence_of_empty (s := ⟨s3a.mem, s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], s3a.pending⟩) hp3 _) hf_0s2
  set s4 : Config Nat := {
    mem := w.put s3.mem (NativeWorld.flag 0 0 1) (.of .nat 1)
    history := (s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1]) ++ [.issued (k11Lane 1 0 0) (k11SendSetEm 0 0 1 0)]
    pending := s3a.pending
    pc := Function.update s3a.pc (k11Lane 1 0 0) (some (.ready 2)) }
  -- Lane 0 pc = 2 (MUTATED!): skips wait (flag 0 1 0) == 1, fires singleton k11RecvSetEm 0 1 0 0 (sets flag 0 1 0 := 0)
  have h0_seg2 : (L.program (k11Lane 1 0 0)).segment 2 = idleSeg (k11Lane 1 0 0) := by
    simp [L, eraseK11Acquire, launch, show roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) from roleOf_agentOf (.k11 1 0 0), roleSeg, agentOf]
  have h0_next2 : (L.program (k11Lane 1 0 0)).next 2 s4.mem =
      .emitGroup (k11RecvSetEm 0 1 0 0) [] (fun _ => 3) := by
    simp [L, eraseK11Acquire]
  have st_0r1 := step_idle_emit (s := s4) (by simp [s4, Function.update_self]) h0_seg2 h0_next2
  set s4a : Config Nat := { s4 with
    history := s4.history ++ [.segment (k11Lane 1 0 0) ∅ ∅]
    pc := Function.update s4.pc (k11Lane 1 0 0) (some (.waiting (k11RecvSetEm 0 1 0 0) [] (fun _ => 3))) }
  have hnoI_4a : ∀ o ∈ s4a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho
    simp only [s4a, s4, List.mem_append, List.mem_singleton] at ho
    rcases ho with (h1 | rfl) | rfl
    · exact hnoI_3a' o (List.mem_append.mpr (h1.imp id List.mem_singleton.mpr))
    · intro _; simp [Occurrence.event?, k11SendSetEm]
    · intro _; simp [Occurrence.event?]
  have hf_0r : Fire L s4a.toMachine (k11RecvSetEm 0 1 0 0) (w.put s4.mem (NativeWorld.flag 0 1 0) (.of .nat 0)) s4a.pending none := by
    have hf := Fire.bump (l := L) (s := s4a.toMachine) (k11Lane 1 0 0)
      ⟨.word (NativeWorld.flag 0 1 0), .set, 0, .atomic .sys .relaxed⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, SignalOp.apply, s4a, k11RecvSetEm, rankAt] using hf
  have st_0r2 := step_fire_single (l := L) (s := s4a) (a := k11Lane 1 0 0) (by dsimp [s4a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]))
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_4a _)
    (not_pendingFence_of_empty (show s4a.pending = [] from hp3) _) hf_0r
  set s5 : Config Nat := {
    mem := w.put s4.mem (NativeWorld.flag 0 1 0) (.of .nat 0)
    history := s4a.history ++ [.issued (k11Lane 1 0 0) (k11RecvSetEm 0 1 0 0)]
    pending := s4a.pending
    pc := Function.update s4a.pc (k11Lane 1 0 0) (some (.ready 3)) }
  -- Lane 1 pc = 1 (k11Send 1 0 1: sets flag 0 1 1 := 1) and pc = 2 (k11Recv 1 0 1: waits flag 0 1 1 == 1, resets := 0)
  have h1_pc : s5.pc (k11Lane 1 0 1) = some (.ready 1) := by
    have hne : k11Lane 1 0 1 ≠ k11Lane 1 0 0 := by decide
    simp only [s5, s4a, s4, s3a, Function.update_of_ne hne]; exact hpc3In 1 (by decide)
  have h1_seg1 : (L.program (k11Lane 1 0 1)).segment 1 = idleSeg (k11Lane 1 0 1) := by
    rw [eraseK11_agree_lane 1 (by decide)]; simp [launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), roleSeg, agentOf]
  have h1_next1 : (L.program (k11Lane 1 0 1)).next 1 s5.mem =
      .emitGroup (k11Send 1 0 1).1 [k11SendSetEm 0 1 1 0] (fun _ => 2) := by
    rw [eraseK11_agree_lane 1 (by decide)]
    have hg : (roleGroups (.k11 1 0 1))[1]? = some ((k11Send 1 0 1).1, [k11SendSetEm 0 1 1 0]) := by
      unfold roleGroups k11BodyGroups; simp [k11Send, k11SendSetEm, node, localRank, rankAt]
    simp [launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), hg]
  have st_1s1 := step_idle_emit h1_pc h1_seg1 h1_next1
  set s5a : Config Nat := { s5 with
    history := s5.history ++ [.segment (k11Lane 1 0 1) ∅ ∅]
    pc := Function.update s5.pc (k11Lane 1 0 1) (some (.waiting (k11Send 1 0 1).1 [k11SendSetEm 0 1 1 0] (fun _ => 2))) }
  have hnoI_5a : ∀ o ∈ s5a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; simp only [s5a, s5, List.mem_append, List.mem_singleton] at ho
    rcases ho with (h1 | rfl) | rfl
    · exact hnoI_4a o h1
    · intro _; simp [Occurrence.event?, k11RecvSetEm]
    · intro _; simp [Occurrence.event?]
  have hnoI_5a' : ∀ o ∈ s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_5a o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, k11Send]
  have hflag11_5 : (s5a.mem.cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0 := by
    change ((w.put (w.put s3.mem (NativeWorld.flag 0 0 1) (.of .nat 1)) (NativeWorld.flag 0 1 0) (.of .nat 0)).cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide)]; exact hflag11_0
  have hf_1s1 : Fire L s5a.toMachine (k11Send 1 0 1).1 s5a.mem s5a.pending (some (.of .nat 0)) :=
    .wait _ _ _ _ _ 0 hflag11_5 rfl
  have hf_1s2 : Fire L ⟨s5a.mem, s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], s5a.pending⟩
      (k11SendSetEm 0 1 1 0) (w.put s5.mem (NativeWorld.flag 0 1 1) (.of .nat 1)) s5a.pending none := by
    have hf := Fire.bump (l := L) (s := ⟨s5a.mem, s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], s5a.pending⟩)
      (k11Lane 1 0 1) ⟨.word (NativeWorld.flag 0 1 1), .set, 1, .atomic .sys .release⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, SignalOp.apply, s5a, k11SendSetEm, rankAt] using hf
  have st_1s2 := step_fire_pair (l := L) (s := s5a) (a := k11Lane 1 0 1) (by dsimp [s5a]; rw [Function.update_self]) rfl rfl
    (fun _ _ _ hm => by simp [k11Send, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]))
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_5a _)
    (not_pendingFence_of_empty (show s5a.pending = [] from hp3) _) hf_1s1
    (fun _ _ _ hm => by simp [k11SendSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]))
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_5a' _)
    (not_pendingFence_of_empty (s := ⟨s5a.mem, s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], s5a.pending⟩) hp3 _) hf_1s2
  set s6 : Config Nat := {
    mem := w.put s5.mem (NativeWorld.flag 0 1 1) (.of .nat 1)
    history := (s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1]) ++ [.issued (k11Lane 1 0 1) (k11SendSetEm 0 1 1 0)]
    pending := s5a.pending
    pc := Function.update s5a.pc (k11Lane 1 0 1) (some (.ready 2)) }
  have h1_seg2 : (L.program (k11Lane 1 0 1)).segment 2 = idleSeg (k11Lane 1 0 1) := by
    rw [eraseK11_agree_lane 1 (by decide)]; simp [launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), roleSeg, agentOf]
  have h1_next2 : (L.program (k11Lane 1 0 1)).next 2 s6.mem =
      .emitGroup (k11RecvWaitEm 0 1 1 0) [k11RecvSetEm 0 1 1 0] (fun _ => 3) := by
    rw [eraseK11_agree_lane 1 (by decide)]
    have hg : (roleGroups (.k11 1 0 1))[2]? = some (k11RecvWaitEm 0 1 1 0, [k11RecvSetEm 0 1 1 0]) := by
      unfold roleGroups k11BodyGroups; simp [k11Recv, k11RecvWaitEm, k11RecvSetEm, node, localRank, rankAt]
    simp [launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), hg]
  have st_1r1 := step_idle_emit (s := s6) (by simp [s6, Function.update_self]) h1_seg2 h1_next2
  set s6a : Config Nat := { s6 with
    history := s6.history ++ [.segment (k11Lane 1 0 1) ∅ ∅]
    pc := Function.update s6.pc (k11Lane 1 0 1) (some (.waiting (k11RecvWaitEm 0 1 1 0) [k11RecvSetEm 0 1 1 0] (fun _ => 3))) }
  have hnoI_6a : ∀ o ∈ s6a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; simp only [s6a, s6, List.mem_append, List.mem_singleton] at ho
    rcases ho with (h1 | rfl) | rfl
    · exact hnoI_5a' o (List.mem_append.mpr (h1.imp id List.mem_singleton.mpr))
    · intro _; simp [Occurrence.event?, k11SendSetEm]
    · intro _; simp [Occurrence.event?]
  have hnoI_6a' : ∀ o ∈ s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_6a o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, k11RecvWaitEm]
  have hf_1r1 : Fire L s6a.toMachine (k11RecvWaitEm 0 1 1 0) s6a.mem s6a.pending (some (.of .nat 1)) :=
    .wait _ _ _ _ _ 1 (by change ((w.put s5.mem (NativeWorld.flag 0 1 1) (.of .nat 1)).cell (NativeWorld.flag 0 1 1)).readAs .nat = some 1; rw [w.read_same]; rfl) rfl
  have hf_1r2 : Fire L ⟨s6a.mem, s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], s6a.pending⟩
      (k11RecvSetEm 0 1 1 0) (w.put s6.mem (NativeWorld.flag 0 1 1) (.of .nat 0)) s6a.pending none := by
    have hf := Fire.bump (l := L) (s := ⟨s6a.mem, s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], s6a.pending⟩)
      (k11Lane 1 0 1) ⟨.word (NativeWorld.flag 0 1 1), .set, 0, .atomic .sys .relaxed⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, SignalOp.apply, s6a, k11RecvSetEm, rankAt] using hf
  have st_1r2 := step_fire_pair (l := L) (s := s6a) (a := k11Lane 1 0 1) (by dsimp [s6a]; rw [Function.update_self]) rfl rfl
    (fun _ _ _ hm => by simp [k11RecvWaitEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]))
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_6a _)
    (not_pendingFence_of_empty (show s6a.pending = [] from hp3) _) hf_1r1
    (fun _ _ _ hm => by simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]))
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_6a' _)
    (not_pendingFence_of_empty (s := ⟨s6a.mem, s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], s6a.pending⟩) hp3 _) hf_1r2
  set s7 : Config Nat := {
    mem := w.put s6.mem (NativeWorld.flag 0 1 1) (.of .nat 0)
    history := (s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)]) ++ [.issued (k11Lane 1 0 1) (k11RecvSetEm 0 1 1 0)]
    pending := s6a.pending
    pc := Function.update s6a.pc (k11Lane 1 0 1) (some (.ready 3)) }
  have hnoI_7 : ∀ o ∈ s7.history, o.program? ≠ some (mainHost 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho
    simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, List.mem_append, List.mem_singleton] at ho
    rcases ho with ((((((((((h1 | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl
    · exact hhist3 o h1
    all_goals exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, k11Send, k11SendSetEm, k11RecvWaitEm, k11RecvSetEm]⟩
  -- 4. All 128 lanes of k11 1 0 run k11Arrive -> k11Wait -> relEm k11Done 1 0
  have hrun_arr : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s7 cs s' ∧ s'.mem = s7.mem ∧ s'.pending = [] ∧
        (∀ t : Fin 128, t.val < k → s'.pc (k11Lane 1 0 t) = some (.ready (if t.val < 2 then 4 else 2))) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane 1 0 t) → s'.pc a = s7.pc a) ∧
        k ≤ Counter.value L.initialCount s'.trace (.phase (k11Cta 1 0) 0) ∧
        (∀ o ∈ s'.history, o.program? ≠ some (mainHost 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr)) := by
    intro k; induction k with
    | zero => intro _; refine ⟨[], s7, .nil s7, rfl, hp3, fun _ h => by omega, fun _ _ => rfl, Nat.zero_le _, hnoI_7⟩
    | succ m ih =>
      intro hk
      obtain ⟨cs1, stA, runA, hmA, hpA, hpcIn, hpcOut, hcntA, hhistA⟩ := ih (by omega)
      let tm : Fin 128 := ⟨m, by omega⟩
      let pc0 : Nat := if tm.val < 2 then 3 else 1
      have hpc0_ne2 : pc0 ≠ 2 := by dsimp only [pc0]; split_ifs <;> decide
      have hat : stA.pc (k11Lane 1 0 tm) = some (.ready pc0) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp only [tm] at h1; omega)]
        by_cases hm0 : m = 0
        · have htm : tm = 0 := Fin.ext hm0
          have hne : k11Lane 1 0 0 ≠ k11Lane 1 0 1 := by decide
          rw [htm]; simp [s7, s6a, s6, s5a, s5, Function.update_of_ne hne, pc0, htm]
        · by_cases hm1 : m = 1
          · have htm : tm = 1 := Fin.ext hm1
            rw [htm]; simp [s7, Function.update_self, pc0, htm]
          · have hne0 : k11Lane 1 0 tm ≠ k11Lane 1 0 0 := fun h => hm0 (Agent.thread.inj h).2.2
            have hne1 : k11Lane 1 0 tm ≠ k11Lane 1 0 1 := fun h => hm1 (Agent.thread.inj h).2.2
            have hu : ¬ tm.val < 2 := by dsimp [tm]; omega
            simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, Function.update_of_ne hne1, Function.update_of_ne hne0, pc0, hu, if_false]
            exact hpc3In tm tm.isLt
      have hro : roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) := roleOf_agentOf (.k11 1 0 tm)
      have hro0 : roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) := roleOf_agentOf (.k11 1 0 0)
      have hseg : (L.program (k11Lane 1 0 tm)).segment pc0 = idleSeg (k11Lane 1 0 tm) := by
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc hpc0_ne2).1]; simp [launch, hro0, roleSeg, agentOf]
        · rw [eraseK11_agree_lane tm h0]; simp [launch, hro, roleSeg, agentOf]
      have hnext : (L.program (k11Lane 1 0 tm)).next pc0 stA.mem = .emitGroup (k11Arrive 1 0 tm).1 [] (fun _ => pc0 + 1) := by
        have hg : (roleGroups (.k11 1 0 tm))[pc0]? = some ((k11Arrive 1 0 tm).1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pc0, hu, k11Arrive]
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc hpc0_ne2).2]; rw [h0] at hg; simp [launch, hro0, hg]
        · rw [eraseK11_agree_lane tm h0]; simp [launch, hro, hg]
      have st1 := step_idle_emit hat hseg hnext
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane 1 0 tm) (some (.waiting (k11Arrive 1 0 tm).1 [] (fun _ => pc0 + 1))) }
      have hfire : Fire L stB.toMachine (k11Arrive 1 0 tm).1 stB.mem stB.pending none :=
        .bump _ _ (Counter.value L.initialCount stB.trace (.phase (k11Cta 1 0) 0)) (fun _ => rfl)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane 1 0 tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [k11Arrive, Event.accesses, Bump.accesses] at hm)
        (fun _ _ _ hm => by simp [k11Arrive, Event.accesses, Bump.accesses] at hm)
        (not_pendingFence_of_empty (show stB.pending = [] from hpA) _) hfire
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane 1 0 tm) (k11Arrive 1 0 tm).1]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane 1 0 tm) (some (.ready (pc0 + 1))) }
      have hcntC : m + 1 ≤ Counter.value L.initialCount stC.trace (.phase (k11Cta 1 0) 0) := by
        have htr : stC.trace = stA.trace ++ [(k11Lane 1 0 tm, (k11Arrive 1 0 tm).1.event)] := by
          simp [stC, stB, Machine.trace, Occurrence.event?, List.filterMap_append, k11Arrive]
        rw [htr, counter_value_snoc]; simp [k11Arrive, Event.bump?, SignalOp.apply]; omega
      refine ⟨cs1 ++ [.agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm)], stC,
        append_run runA (.cons st1 (.cons st2 (.nil _))), hmA, hpA, ?_, ?_, hcntC, ?_⟩
      · intro t ht
        by_cases eq : t.val = m
        · have : t = tm := Fin.ext eq; subst this; simp [stC, stB, Function.update_self, pc0]; split_ifs <;> rfl
        · have hne : k11Lane 1 0 t ≠ k11Lane 1 0 tm := fun h => eq (Agent.thread.inj h).2.2
          simp only [stC, stB, Function.update_of_ne hne]; exact hpcIn t (by omega)
      · intro a hne
        have hneM := hne tm (by dsimp [tm]; omega)
        simp only [stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega))
      · intro o ho
        simp only [stC, stB, List.mem_append, List.mem_singleton] at ho
        rcases ho with (h1 | rfl) | rfl
        · exact hhistA o h1
        · exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?]⟩
        · exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, k11Arrive]⟩
  obtain ⟨cs_arr, s8, run_arr, hm8, hp8, hpc8In, hpc8Out, hphase8, hhist8⟩ := hrun_arr 128 (Nat.le_refl 128)
  have hdone8_0 : (s8.mem.cell (k11Done 1 0)).readAs .nat = some 0 := by
    rw [hm8]
    simp [s7, s6, s5, s4, hm3, s2, w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ NativeWorld.flag 0 1 1),
      w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ NativeWorld.flag 0 1 0),
      w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ NativeWorld.flag 0 0 1),
      w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ k11Start 1 0),
      m1, SerialCopy.copy, node, localRank, rankAt, target, DistState.cell_putCell_ne _ (by decide : k11Done 1 0 ≠ SerialCopy.scatter 1 1 1),
      DistState.cell_putCell_ne _ (by decide : k11Done 1 0 ≠ SerialCopy.scatter 0 1 1),
      s0, Launch.initial, setup_k11Done]
  have hrun_done : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s8 cs s' ∧ s'.pending = [] ∧
        (s'.mem.cell (k11Done 1 0)).readAs .nat = some k ∧
        (∀ p, p ≠ k11Done 1 0 → s'.mem.cell p = s8.mem.cell p) ∧
        128 ≤ Counter.value L.initialCount s'.trace (.phase (k11Cta 1 0) 0) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane 1 0 t) → s'.pc a = s8.pc a) ∧
        (∀ o ∈ s'.history, o.program? ≠ some (mainHost 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr)) := by
    intro k; induction k with
    | zero => intro _; refine ⟨[], s8, .nil s8, hp8, hdone8_0, fun _ _ => rfl, hphase8, fun _ _ => rfl, hhist8⟩
    | succ m ih =>
      intro hk
      obtain ⟨cs1, stA, runA, hpA, hdoneA, hframeA, hphaseA, hpcOut, hhistA⟩ := ih (Nat.le_of_succ_le hk)
      let tm : Fin 128 := ⟨m, Nat.lt_of_succ_le hk⟩
      let pcW : Nat := if tm.val < 2 then 4 else 2
      have hat : stA.pc (k11Lane 1 0 tm) = some (.ready pcW) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp only [tm] at h1; omega)]
        exact hpc8In tm tm.isLt
      have hro : roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) := roleOf_agentOf (.k11 1 0 tm)
      have hro0 : roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) := roleOf_agentOf (.k11 1 0 0)
      have hsegW : (L.program (k11Lane 1 0 tm)).segment pcW = idleSeg (k11Lane 1 0 tm) := by
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (by dsimp [pcW]; rw [h0]; decide)).1]; simp [launch, hro0, roleSeg, agentOf]
        · rw [eraseK11_agree_lane tm h0]; simp [launch, hro, roleSeg, agentOf]
      have hnextW : (L.program (k11Lane 1 0 tm)).next pcW stA.mem = .emitGroup (k11Wait 1 0 tm).1 [] (fun _ => pcW + 1) := by
        have hg : (roleGroups (.k11 1 0 tm))[pcW]? = some ((k11Wait 1 0 tm).1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pcW, hu, k11Wait]
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (by dsimp [pcW]; rw [h0]; decide)).2]; rw [h0] at hg; simp [launch, hro0, hg]
        · rw [eraseK11_agree_lane tm h0]; simp [launch, hro, hg]
      have st1 := step_idle_emit hat hsegW hnextW
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane 1 0 tm) (some (.waiting (k11Wait 1 0 tm).1 [] (fun _ => pcW + 1))) }
      have hphaseB : Counter.value L.initialCount stB.trace (.phase (k11Cta 1 0) 0) =
          Counter.value L.initialCount stA.trace (.phase (k11Cta 1 0) 0) := by
        simp [stB, Machine.trace, Occurrence.event?]
      have hfireW : Fire L stB.toMachine (k11Wait 1 0 tm).1 stB.mem stB.pending none :=
        .wait _ _ _ _ _ (Counter.value L.initialCount stB.trace (.phase (k11Cta 1 0) 0)) rfl (by rw [hphaseB]; exact hphaseA)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane 1 0 tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [k11Wait, Event.accesses] at hm)
        (fun _ _ _ hm => by simp [k11Wait, Event.accesses] at hm)
        (not_pendingFence_of_empty (show stB.pending = [] from hpA) _) hfireW
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane 1 0 tm) (k11Wait 1 0 tm).1]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane 1 0 tm) (some (.ready (pcW + 1))) }
      have hsegD : (L.program (k11Lane 1 0 tm)).segment (pcW + 1) = idleSeg (k11Lane 1 0 tm) := by
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (by dsimp [pcW]; rw [h0]; decide)).1]; simp [launch, hro0, roleSeg, agentOf]
        · rw [eraseK11_agree_lane tm h0]; simp [launch, hro, roleSeg, agentOf]
      have hnextD : (L.program (k11Lane 1 0 tm)).next (pcW + 1) stC.mem =
          .emitGroup (relEm (k11Lane 1 0 tm) (k11Done 1 0)) [] (fun _ => pcW + 2) := by
        have hg : (roleGroups (.k11 1 0 tm))[pcW + 1]? = some (relEm (k11Lane 1 0 tm) (k11Done 1 0), []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pcW, hu]
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (by dsimp [pcW]; rw [h0]; decide)).2]; rw [h0] at hg; simp [launch, hro0, hg]
        · rw [eraseK11_agree_lane tm h0]; simp [launch, hro, hg]
      have st3 := step_idle_emit (s := stC) (by simp [stC, Function.update_self]) hsegD hnextD
      set stD : Config Nat := { stC with
        history := stC.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stC.pc (k11Lane 1 0 tm) (some (.waiting (relEm (k11Lane 1 0 tm) (k11Done 1 0)) [] (fun _ => pcW + 2))) }
      have hnoID : ∀ o ∈ stD.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
        intro o ho; simp only [stD, stC, stB, List.mem_append, List.mem_singleton] at ho
        rcases ho with ((h1 | rfl) | rfl) | rfl
        · exact (hhistA o h1).2
        · intro _; simp [Occurrence.event?]
        · intro _; simp [Occurrence.event?, k11Wait]
        · intro _; simp [Occurrence.event?]
      have hfire4 : Fire L stD.toMachine (relEm (k11Lane 1 0 tm) (k11Done 1 0))
          (w.put stA.mem (k11Done 1 0) (.of .nat (m + 1))) stD.pending (some (.of .nat m)) := by
        have hf := Fire.bump (l := L) (s := stD.toMachine) (k11Lane 1 0 tm)
          ⟨.word (k11Done 1 0), .add, 1, .atomic .gpu .release⟩ m (fun _ => hdoneA)
        simpa [bumpMem, L, eraseK11Acquire, launch, SignalOp.apply, stD, stC, stB] using hf
      have st4 := step_fire_single (l := L) (s := stD) (a := k11Lane 1 0 tm) (by dsimp [stD]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
        (fun _ _ _ _ => not_inFlight_of_no_init hnoID _)
        (not_pendingFence_of_empty (show stD.pending = [] from hpA) _) hfire4
      set stE : Config Nat := {
        mem := w.put stA.mem (k11Done 1 0) (.of .nat (m + 1))
        history := stD.history ++ [.issued (k11Lane 1 0 tm) (relEm (k11Lane 1 0 tm) (k11Done 1 0))]
        pending := stD.pending
        pc := Function.update stD.pc (k11Lane 1 0 tm) (some (.ready (pcW + 2))) }
      have hphaseE : Counter.value L.initialCount stE.trace (.phase (k11Cta 1 0) 0) =
          Counter.value L.initialCount stA.trace (.phase (k11Cta 1 0) 0) := by
        have htr : stE.trace = stA.trace ++ [(k11Lane 1 0 tm, (k11Wait 1 0 tm).1.event),
            (k11Lane 1 0 tm, (relEm (k11Lane 1 0 tm) (k11Done 1 0)).event)] := by
          simp [stE, stD, stC, stB, Machine.trace, Occurrence.event?, List.filterMap_append, k11Wait, relEm]
        rw [htr]; apply counter_value_append_zero
        intro z hz b hb hbc; simp at hz; rcases hz with rfl | rfl
        · simp [k11Wait, Event.bump?] at hb
        · simp [relEm, Event.bump?] at hb; subst hb; cases hbc
      refine ⟨cs1 ++ [.agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm)],
        stE, append_run runA (.cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _))))),
        hpA, by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl,
        fun p hp => by change (w.put _ _ _).cell p = _; rw [w.read_other _ _ _ _ hp]; exact hframeA p hp,
        by rw [hphaseE]; exact hphaseA,
        fun a hne => by
          have hneM := hne tm (by dsimp [tm]; omega)
          simp only [stE, stD, stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega)),
        ?_⟩
      intro o ho; simp only [stE, stD, stC, stB, List.mem_append, List.mem_singleton] at ho
      rcases ho with (((h1 | rfl) | rfl) | rfl) | rfl
      · exact hhistA o h1
      all_goals exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, k11Wait, relEm]⟩
  obtain ⟨cs_done, s9, run_done, hp9, hdone9, hframe9, _, hpc9Out, hhist9⟩ := hrun_done 128 (Nat.le_refl 128)
  -- 5. reduceStream 1 runs pc = 0 (acqEm k11Done 1 0 128) and pc = 1 (localReduceSeg tma 1 0 reading scatter[1, 1, 0]!)
  have hred1_pc : s9.pc (reduceStream 1) = some (.ready 0) := by
    rw [hpc9Out _ (fun _ _ h => by cases h), hpc8Out _ (fun _ _ h => by cases h)]
    have h1 : reduceStream 1 ≠ k11Lane 1 0 1 := by decide
    have h2 : reduceStream 1 ≠ k11Lane 1 0 0 := by decide
    have h3 : reduceStream 1 ≠ mainHost 1 := by decide
    simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, Function.update_of_ne h1, Function.update_of_ne h2]
    rw [hpc3Out _ (fun _ _ h => by cases h)]
    simp [s2, s1, Function.update_of_ne h3, hinit0, show roleOf (reduceStream 1) = some (.reduce 1) from roleOf_agentOf (.reduce 1)]
  have hred1_ne : reduceStream 1 ≠ k11Lane 1 0 0 := by decide
  have hred1_ro : roleOf (reduceStream 1) = some (.reduce 1) := roleOf_agentOf (.reduce 1)
  have st_r0 := step_idle_emit (l := L) (h := acqEm (reduceStream 1) (k11Done 1 0) 128) (t := []) (next := 1) hred1_pc
    (by simp [L, eraseK11Acquire, hred1_ne, launch, hred1_ro, roleSeg, agentOf])
    (by simp [L, eraseK11Acquire, hred1_ne, launch, hred1_ro, roleGroups])
  set s10 : Config Nat := { s9 with
    history := s9.history ++ [.segment (reduceStream 1) ∅ ∅]
    pc := Function.update s9.pc (reduceStream 1) (some (.waiting (acqEm (reduceStream 1) (k11Done 1 0) 128) [] (fun _ => 1))) }
  have hnoI_10 : ∀ o ∈ s10.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact (hhist9 o h1).2
    · simp at h2; subst h2; intro _; simp [Occurrence.event?]
  have hfire_r1 : Fire L s10.toMachine (acqEm (reduceStream 1) (k11Done 1 0) 128) s10.mem s10.pending (some (.of .nat 128)) :=
    .wait _ _ _ _ _ 128 hdone9 (Nat.le_refl 128)
  have st_r1 := step_fire_single (l := L) (s := s10) (a := reduceStream 1) (by dsimp [s10]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_10 _)
    (not_pendingFence_of_empty (show s10.pending = [] from hp9) _) hfire_r1
  set s11 : Config Nat := {
    mem := s10.mem
    history := s10.history ++ [.issued (reduceStream 1) (acqEm (reduceStream 1) (k11Done 1 0) 128)]
    pending := s10.pending
    pc := Function.update s10.pc (reduceStream 1) (some (.ready 1)) }
  have hnoI_11 : ∀ o ∈ s11.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_10 o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, acqEm]
  have hsc10 : s11.mem.cell (SerialCopy.scatter 1 1 0) = bf16Payload bf16Zero := by
    change s9.mem.cell (SerialCopy.scatter 1 1 0) = _
    rw [hframe9 _ (by decide), hm8]
    dsimp only [s7, s6, s5, s4]
    rw [w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 0 ≠ NativeWorld.flag 0 1 1),
      w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 0 ≠ NativeWorld.flag 0 1 1),
      w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 0 ≠ NativeWorld.flag 0 1 0),
      w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 0 ≠ NativeWorld.flag 0 0 1),
      hm3]
    dsimp only [s2]
    rw [w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 0 ≠ k11Start 1 0)]
    dsimp only [m1]
    simp [SerialCopy.copy, node, localRank, rankAt, target, DistState.putCell,
      s0, Launch.initial, setup, SerialCopy.scatter, bf16ZeroAmbient]
  have hsc11 : s11.mem.cell (SerialCopy.scatter 1 1 1) = bf16Payload (x 1 3) := by
    change s9.mem.cell (SerialCopy.scatter 1 1 1) = _
    rw [hframe9 _ (by decide), hm8]
    dsimp only [s7, s6, s5, s4]
    rw [w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 1 ≠ NativeWorld.flag 0 1 1),
      w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 1 ≠ NativeWorld.flag 0 1 1),
      w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 1 ≠ NativeWorld.flag 0 1 0),
      w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 1 ≠ NativeWorld.flag 0 0 1),
      hm3]
    dsimp only [s2]
    rw [w.read_other _ _ _ _ (by decide : SerialCopy.scatter 1 1 1 ≠ k11Start 1 0)]
    dsimp only [m1]
    simp [SerialCopy.copy, node, localRank, rankAt, target, DistState.putCell,
      s0, Launch.initial, Function.update_of_ne (by decide : SerialCopy.input 1 3 ≠ SerialCopy.scatter 0 1 1), setup_input]
  let wBad := addWords [bf16Zero, x 1 3]
  have hred_run : (localReduceSeg tma 1 0).run s11.mem = some (s11.mem.putCell (partialSlot 1 1) (bf16Payload wBad)) := by
    change Option.map (fun v => s11.mem.putCell (partialSlot 1 1) (bf16Payload v))
      (localWordFrom tma 1 0 (s11.mem.cell (SerialCopy.scatter 1 1 0)) (s11.mem.cell (SerialCopy.scatter 1 1 1))) = _
    rw [hsc10, hsc11, localWordFrom_bf16 tma 1 0 bf16Zero (x 1 3)]
    rfl
  have st_r2 := step.segment (l := L) (s := s11) (a := reduceStream 1) (pc := 1)
    (seg := localReduceSeg tma 1 0) (mem := s11.mem.putCell (partialSlot 1 1) (bf16Payload wBad))
    (by simp [s11, Function.update_self])
    (by simp [L, eraseK11Acquire, hred1_ne, launch, hred1_ro, roleSeg]) rfl
    (by intro p hp; simp [localReduceSeg, localReduceReads, localReduceWrites, target] at hp
        rcases hp with rfl | rfl | rfl
        · exact ⟨accessibleAt_own' rfl rfl, not_inFlight_of_no_init hnoI_11 _⟩
        · exact ⟨accessibleAt_own' rfl rfl, not_inFlight_of_no_init hnoI_11 _⟩
        · exact ⟨accessibleAt_own' rfl rfl, not_inFlight_of_no_init hnoI_11 _⟩)
    hred_run
  set s12 : Config Nat := { s11 with
    mem := s11.mem.putCell (partialSlot 1 1) (bf16Payload wBad)
    history := s11.history ++ [.segment (reduceStream 1) (localReduceReads 1 0) (localReduceWrites 1 0)]
    pc := Function.update s11.pc (reduceStream 1) (((L.program (reduceStream 1)).next 1 s11.mem).cursor) }
  -- 6. mainHost 0 runs scatterRoundSeg 0 0 (writes scatter[1, 1, 0], racing with s12's localReduceSeg 1 0!)
  have hm0_pc : s12.pc (mainHost 0) = some (.ready 0) := by
    have hneA : mainHost 0 ≠ reduceStream 1 := by decide
    have hneB : mainHost 0 ≠ k11Lane 1 0 1 := by decide
    have hneC : mainHost 0 ≠ k11Lane 1 0 0 := by decide
    have hneD : mainHost 0 ≠ mainHost 1 := by decide
    simp only [s12, s11, s10, Function.update_of_ne hneA]
    rw [hpc9Out _ (fun _ _ h => by cases h), hpc8Out _ (fun _ _ h => by cases h)]
    simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, Function.update_of_ne hneB, Function.update_of_ne hneC]
    rw [hpc3Out _ (fun _ _ h => by cases h)]
    simp [s2, s1, Function.update_of_ne hneD, hinit0, show roleOf (mainHost 0) = some (.main 0) from roleOf_agentOf (.main 0)]
  have hnoI_12 : ∀ o ∈ s12.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_11 o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?]
  have hm0_ne : mainHost 0 ≠ k11Lane 1 0 0 := by decide
  have hm0_ro : roleOf (mainHost 0) = some (.main 0) := roleOf_agentOf (.main 0)
  let mFinal := SerialCopy.copy 0 0 1 (SerialCopy.copy 0 0 0 s12.mem)
  have st_m0 := step.segment (l := L) (s := s12) (a := mainHost 0) (pc := 0)
    (seg := scatterRoundSeg 0 0) (mem := mFinal) hm0_pc
    (by simp [L, eraseK11Acquire, hm0_ne, launch, hm0_ro, roleSeg]) rfl
    (by intro p hp; simp [scatterRoundSeg, scatterReads, scatterWrites, node, localRank, rankAt, target] at hp
        rcases hp with rfl | rfl | rfl | rfl
        · exact ⟨accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]), not_inFlight_of_no_init hnoI_12 _⟩
        · exact ⟨accessibleAt_symm' rfl (by simp [L, eraseK11Acquire, launch]), not_inFlight_of_no_init hnoI_12 _⟩
        · exact ⟨accessibleAt_own' rfl rfl, not_inFlight_of_no_init hnoI_12 _⟩
        · exact ⟨accessibleAt_own' rfl rfl, not_inFlight_of_no_init hnoI_12 _⟩)
    rfl
  set sFinal : Config Nat := { s12 with
    mem := mFinal
    history := s12.history ++ [.segment (mainHost 0) (scatterReads 0 0) (scatterWrites 0 0)]
    pc := Function.update s12.pc (mainHost 0) (((L.program (mainHost 0)).next 0 s12.mem).cursor) }
  have hrun_full : Run L s0 _ sFinal :=
    .cons hst_m1_seg (.cons hst_m1_rel
      (append_run run_st (.cons st_0s1 (.cons st_0s2 (.cons st_0r1 (.cons st_0r2
        (.cons st_1s1 (.cons st_1s2 (.cons st_1r1 (.cons st_1r2
          (append_run run_arr (append_run run_done
            (.cons st_r0 (.cons st_r1 (.cons st_r2 (.cons st_m0 (.nil _)))))))))))))))))
  refine ⟨_, sFinal, hrun_full, ?_⟩
  -- 7. DataRace on scatter[1, 1, 0] between reduceStream 1 (at s11.history.length) and mainHost 0 (at s12.history.length)
  let i_red := s11.history.length
  let i_main := s12.history.length
  have hlt : i_red < i_main := by simp [i_red, i_main, s12]
  have hi_red : sFinal.history[i_red]? = some (.segment (reduceStream 1) (localReduceReads 1 0) (localReduceWrites 1 0)) := by
    simp [sFinal, s12, i_red]
  have hi_main : sFinal.history[i_main]? = some (.segment (mainHost 0) (scatterReads 0 0) (scatterWrites 0 0)) := by
    simp [sFinal, i_main]
  have hfresh : ∀ (u : Nat) (o : Occurrence), u < i_main → sFinal.history[u]? = some o → o.program? ≠ some (mainHost 0) := by
    intro u o hu ho
    have ho12 : o ∈ s12.history := by
      have h1 : sFinal.history[u]? = s12.history[u]? := List.getElem?_append_left hu
      rw [h1] at ho; exact List.mem_of_getElem? ho
    simp only [s12, s11, s10, List.mem_append, List.mem_singleton] at ho12
    rcases ho12 with ((h1 | rfl) | rfl) | rfl
    · exact (hhist9 o h1).1
    all_goals decide
  refine ⟨i_red, i_main,
    .segment (reduceStream 1) (localReduceReads 1 0) (localReduceWrites 1 0),
    .segment (mainHost 0) (scatterReads 0 0) (scatterWrites 0 0),
    SerialCopy.scatter 1 1 0, .load, .store, .plain, .plain,
    hlt, hi_red, hi_main, Or.inl rfl, Or.inr rfl, Or.inr rfl,
    fun h => h, no_hb_into_fresh_segment hi_main hfresh⟩

/-- Signed (K-T06.2, #160). Deleting only one K11 acquire wait refutes `DRF` on the full host launch. -/
theorem eraseK11Acquire_not_drf (tma : Bool) (x : Inputs) (w : CellWrites) :
    ¬ DRF (eraseK11Acquire tma w) (setup x bf16ZeroAmbient) := by
  intro hdrf
  obtain ⟨sched, f, run, race⟩ := eraseK11Acquire_race tma x w
  exact hdrf sched f run race

theorem eraseK11Acquire_not_implementsAll (tma : Bool) (x : Inputs) (w : CellWrites)
    (spec : Config Nat → Prop) :
    ¬ ImplementsAll (eraseK11Acquire tma w) (setup x bf16ZeroAmbient) spec :=
  fun h => eraseK11Acquire_not_drf tma x w h.1.2.1

theorem intact_excludes_k11_race (tma : Bool) (x : Inputs) (w : CellWrites) :
    DRF (launch tma w) (setup x bf16ZeroAmbient) :=
  full_drf tma x w bf16ZeroAmbient

/-! ## 3. Counterexample 2: Removing T06:398 world barrier on full host transcription -/

/-- Exact full T06 host transcription `FullHost.launch` with ONLY T06:398
(`nvshmem_barrier_all_on_stream`) removed on each `proxy r`: `proxy r` skips
`waitFor 0..3`, `arrive`, and `waitAll`, advancing directly from `acq redDone r`
to `FourStream.release r`. All host scatter copies, all 1024 K11 lanes across
both rounds, all local reductions, all K12 puts, local copies, and all four
final K13/K14 readers are byte-for-byte identical to `FullHost.launch`. -/
def eraseWorldBarrier (tma : Bool) (w : CellWrites) : Launch Nat :=
  let base := launch tma w
  { base with
    program := fun a =>
      match roleOf a with
      | some (.proxy r) =>
          ⟨fun _ => idleSeg (WorldBarrier.proxy r),
           fun pc _ => match pc with
             | 0 => .emitGroup (acqEm (WorldBarrier.proxy r) (redDone r) 1) [] (fun _ => 1)
             | 1 => .emitGroup (FourStream.release r) [] (fun _ => 2)
             | _ => .finish⟩
      | _ => base.program a }

/-- Every event emitted in `eraseWorldBarrier` has node-local synchronization:
no `.shmem` acquire (`waitFor` or `waitAll`) and no `.rendezvous` arrival exist,
and every `.atomic .sys` access is on a node-local K11 flag. -/
private def WBOccOk (o : Occurrence) : Prop :=
  match o with
  | .segment _ _ _ => True
  | .delivered a tr _ => ∃ q : Fin 4, a = WorldBarrier.issuer q ∧ tr = transfer q
  | .issued a em =>
      em.actor = a ∧
      (∀ c mo, em.event.acquireOf? = some (c, .shmem mo) → False) ∧
      (∀ b, em.event.bump? = some b → ∀ id, b.counter ≠ .rendezvous id) ∧
      (∀ c mo, em.event.releaseOf? = some (c, .atomic .sys mo) →
        ∃ (n dst src : Fin 2), c = .word (NativeWorld.flag n dst src) ∧ a.rankOf / 2 = n.val) ∧
      (∀ c mo, em.event.acquireOf? = some (c, .atomic .sys mo) →
        ∃ (n dst src : Fin 2), c = .word (NativeWorld.flag n dst src) ∧ a.rankOf / 2 = n.val) ∧
      (∀ c cmp n' mo, em.event = .wait c cmp n' (.shmem mo) → False) ∧
      (∀ c cmp n' mo, em.event = .wait c cmp n' (.atomic .sys mo) →
        ∃ (n dst src : Fin 2), c = .word (NativeWorld.flag n dst src) ∧ a.rankOf / 2 = n.val) ∧
      (∀ b mo, em.event.bump? = some b → b.mode = .atomic .sys mo →
        ∃ (n dst src : Fin 2), b.counter = .word (NativeWorld.flag n dst src) ∧ a.rankOf / 2 = n.val)

private theorem flag_node_eq {n₁ dst₁ src₁ n₂ dst₂ src₂ : Fin 2}
    (h : NativeWorld.flag n₁ dst₁ src₁ = NativeWorld.flag n₂ dst₂ src₂) : n₁.val = n₂.val := by
  have hsp : 2 * n₁.val + dst₁.val = 2 * n₂.val + dst₂.val := Space.global.inj (congrArg Addr.space h)
  omega

private theorem wb_occOk_of_emKind {a : Agent} {em : Emission}
    (hk : EmKind a em)
    (hnotW : ∀ r q, em ≠ ⟨WorldBarrier.proxy r, waitFor q, .noValue⟩)
    (hnotA : ∀ r, em ≠ ⟨WorldBarrier.proxy r, WorldBarrier.arrive, .noValue⟩)
    (hnotWA : ∀ r, em ≠ ⟨WorldBarrier.proxy r, waitAll, .noValue⟩) :
    WBOccOk (.issued a em) := by
  cases hk with
  | markerRel _ _ _ _ _ he =>
    subst he; refine ⟨rfl,
      fun _ _ h => (by simp [relEm, Event.acquireOf?] at h),
      fun b hb _ h => (by simp [relEm, Event.bump?] at hb; subst hb; cases h),
      fun _ _ h => (by simp [relEm, Event.releaseOf?] at h),
      fun _ _ h => (by simp [relEm, Event.acquireOf?] at h),
      fun _ _ _ _ h => (by simp [relEm] at h),
      fun _ _ _ _ h => (by simp [relEm] at h),
      fun b _ hb hm => (by simp [relEm, Event.bump?] at hb; subst hb; cases hm)⟩
  | markerAcq _ _ _ _ _ _ he =>
    subst he; refine ⟨rfl,
      fun _ _ h => (by simp [acqEm, Event.acquireOf?] at h),
      fun b hb => (by simp [acqEm, Event.bump?] at hb),
      fun _ _ h => (by simp [acqEm, Event.releaseOf?] at h),
      fun _ _ h => (by simp [acqEm, Event.acquireOf?] at h),
      fun _ _ _ _ h => (by simp [acqEm] at h),
      fun _ _ _ _ h => (by simp [acqEm] at h),
      fun b _ hb => (by simp [acqEm, Event.bump?] at hb)⟩
  | k11SendWait n dst src e ha he =>
    subst ha he; refine ⟨by simp [k11Send],
      fun _ _ h => (by simp [k11Send, Event.acquireOf?] at h),
      fun b hb => (by simp [k11Send, Event.bump?] at hb),
      fun _ _ h => (by simp [k11Send, Event.releaseOf?] at h),
      fun c _ h => (by
        simp [k11Send, Event.acquireOf?] at h; obtain ⟨rfl, _⟩ := h
        exact ⟨n, dst, src, by simp [node_rankAt, localRank_rankAt], by fin_cases n <;> fin_cases src <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩),
      fun _ _ _ _ h => (by simp [k11Send] at h),
      fun c _ _ _ h => (by
        simp [k11Send] at h; obtain ⟨rfl, _, _, _⟩ := h
        exact ⟨n, dst, src, by simp [node_rankAt, localRank_rankAt], by fin_cases n <;> fin_cases src <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩),
      fun b _ hb => (by simp [k11Send, Event.bump?] at hb)⟩
  | k11SendSet n dst src e ha he =>
    subst ha he; refine ⟨rfl,
      fun _ _ h => (by simp [k11SendSetEm, Event.acquireOf?] at h),
      fun b hb _ h => (by simp [k11SendSetEm, Event.bump?] at hb; subst hb; cases h),
      fun c _ h => (by
        simp [k11SendSetEm, Event.releaseOf?] at h; obtain ⟨rfl, _⟩ := h
        exact ⟨n, dst, src, rfl, by fin_cases n <;> fin_cases src <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩),
      fun _ _ h => (by simp [k11SendSetEm, Event.acquireOf?] at h),
      fun _ _ _ _ h => (by simp [k11SendSetEm] at h),
      fun _ _ _ _ h => (by simp [k11SendSetEm] at h),
      fun b _ hb _ => (by
        simp [k11SendSetEm, Event.bump?] at hb; subst hb
        exact ⟨n, dst, src, rfl, by fin_cases n <;> fin_cases src <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩)⟩
  | k11RecvWait n dst src e ha he =>
    subst ha he; refine ⟨rfl,
      fun _ _ h => (by simp [k11RecvWaitEm, Event.acquireOf?] at h),
      fun b hb => (by simp [k11RecvWaitEm, Event.bump?] at hb),
      fun _ _ h => (by simp [k11RecvWaitEm, Event.releaseOf?] at h),
      fun c _ h => (by
        simp [k11RecvWaitEm, Event.acquireOf?] at h; obtain ⟨rfl, _⟩ := h
        exact ⟨n, dst, src, rfl, by fin_cases n <;> fin_cases dst <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩),
      fun _ _ _ _ h => (by simp [k11RecvWaitEm] at h),
      fun c _ _ _ h => (by
        simp [k11RecvWaitEm] at h; obtain ⟨rfl, _, _, _⟩ := h
        exact ⟨n, dst, src, rfl, by fin_cases n <;> fin_cases dst <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩),
      fun b _ hb => (by simp [k11RecvWaitEm, Event.bump?] at hb)⟩
  | k11RecvSet n dst src e ha he =>
    subst ha he; refine ⟨rfl,
      fun _ _ h => (by simp [k11RecvSetEm, Event.acquireOf?] at h),
      fun b hb _ h => (by simp [k11RecvSetEm, Event.bump?] at hb; subst hb; cases h),
      fun c _ h => (by
        simp [k11RecvSetEm, Event.releaseOf?] at h; obtain ⟨rfl, _⟩ := h
        exact ⟨n, dst, src, rfl, by fin_cases n <;> fin_cases dst <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩),
      fun _ _ h => (by simp [k11RecvSetEm, Event.acquireOf?] at h),
      fun _ _ _ _ h => (by simp [k11RecvSetEm] at h),
      fun _ _ _ _ h => (by simp [k11RecvSetEm] at h),
      fun b _ hb _ => (by
        simp [k11RecvSetEm, Event.bump?] at hb; subst hb
        exact ⟨n, dst, src, rfl, by fin_cases n <;> fin_cases dst <;> simp [k11Lane, k11Cta, Agent.rankOf, rankAt]⟩)⟩
  | phaseArrive _ _ _ ha he =>
    subst ha he; refine ⟨rfl,
      fun _ _ h => (by simp [k11Arrive, Event.acquireOf?] at h),
      fun b hb _ h => (by simp [k11Arrive, Event.bump?] at hb; subst hb; cases h),
      fun _ _ h => (by simp [k11Arrive, Event.releaseOf?] at h),
      fun _ _ h => (by simp [k11Arrive, Event.acquireOf?] at h),
      fun _ _ _ _ h => (by simp [k11Arrive] at h),
      fun _ _ _ _ h => (by simp [k11Arrive] at h),
      fun b _ hb hm => (by simp [k11Arrive, Event.bump?] at hb; subst hb; cases hm)⟩
  | phaseWait _ _ _ ha he =>
    subst ha he; refine ⟨rfl,
      fun _ _ h => (by simp [k11Wait, Event.acquireOf?] at h),
      fun b hb => (by simp [k11Wait, Event.bump?] at hb),
      fun _ _ h => (by simp [k11Wait, Event.releaseOf?] at h),
      fun _ _ h => (by simp [k11Wait, Event.acquireOf?] at h),
      fun _ _ _ _ h => (by simp [k11Wait] at h),
      fun _ _ _ _ h => (by simp [k11Wait] at h),
      fun b _ hb => (by simp [k11Wait, Event.bump?] at hb)⟩
  | fenceGpu _ ha he =>
    subst ha he; refine ⟨rfl,
      fun _ _ h => (by simp [Event.acquireOf?] at h),
      fun b hb => (by simp [Event.bump?] at hb),
      fun _ _ h => (by simp [Event.releaseOf?] at h),
      fun _ _ h => (by simp [Event.acquireOf?] at h),
      fun _ _ _ _ h => (by cases h),
      fun _ _ _ _ h => (by cases h),
      fun b _ hb => (by simp [Event.bump?] at hb)⟩
  | k12Init r ha he =>
    subst ha he; refine ⟨rfl,
      fun _ _ h => (by simp [Event.acquireOf?] at h),
      fun b hb => (by simp [Event.bump?] at hb),
      fun _ _ h => (by simp [Event.releaseOf?] at h),
      fun _ _ h => (by simp [Event.acquireOf?] at h),
      fun _ _ _ _ h => (by cases h),
      fun _ _ _ _ h => (by cases h),
      fun b _ hb => (by simp [Event.bump?] at hb)⟩
  | waitDel r q _ he => exact absurd he (hnotW r q)
  | worldArrive r _ he => exact absurd he (hnotA r)
  | worldWait r _ he => exact absurd he (hnotWA r)

/-- In `eraseWorldBarrier`, every `DirectHB` edge preserves the physical node
`owner.rankOf / 2`. Consequently, NO `HB` edge can ever cross between Node 1
and Node 0. -/
private theorem eraseWorldBarrier_hb_same_node {tma w} {h : History} {p : Addr} {i j : Nat}
    (hok : ∀ o ∈ h, WBOccOk o)
    (hhb : HB (eraseWorldBarrier tma w) h p i j) :
    ∀ x y, h[i]? = some x → h[j]? = some y → x.owner.rankOf / 2 = y.owner.rankOf / 2 := by
  have hcta_rank : ∀ {a b : Agent}, Scope.covers .cta a b → a.rankOf = b.rankOf := by
    intro a b h
    cases a <;> cases b <;> simp [Scope.covers, Agent.cta?, Agent.rankOf] at h ⊢
    all_goals exact congrArg Cta.rank h
  have hdir : ∀ {u v : Nat} {x y : Occurrence},
      DirectHB (eraseWorldBarrier tma w) h p u v → h[u]? = some x → h[v]? = some y →
      x.owner.rankOf / 2 = y.owner.rankOf / 2 := by
    intro u v x y hd hu hv
    obtain ⟨x', y', hx', hy', _, hcase⟩ := hd
    have ex : x = x' := Option.some.inj (hu.symm.trans hx')
    have ey : y = y' := Option.some.inj (hv.symm.trans hy')
    subst ex ey
    have hokx := hok x (List.mem_of_getElem? hu)
    have hoky := hok y (List.mem_of_getElem? hv)
    rcases hcase with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hix, hdy⟩ | ⟨ax, ay, c, m, hex, hey, hrel, _, hsync⟩ | hcnt | hbar | hquiet
    · -- Program order
      have hox : x.owner.rankOf = a.rankOf := by
        cases x with
        | segment _ _ _ => simp [Occurrence.program?, Occurrence.owner] at hpx ⊢; rw [hpx]
        | issued b em => simp [Occurrence.program?] at hpx; subst hpx; simp [Occurrence.owner, hokx.1]
        | delivered _ _ _ => simp [Occurrence.program?] at hpx
      have hoy : y.owner.rankOf = a.rankOf := by
        cases y with
        | segment _ _ _ => simp [Occurrence.program?, Occurrence.owner] at hpy ⊢; rw [hpy]
        | issued b em => simp [Occurrence.program?] at hpy; subst hpy; simp [Occurrence.owner, hoky.1]
        | delivered _ _ _ => simp [Occurrence.program?] at hpy
      rw [hox, hoy]
    · -- RoundEdge: only `.phase` exists (same rank!)
      obtain ⟨c, a, b, m, m', members, _, hbar, hros, _, haM, hbM, _, _, _, hxev, hyev, _⟩ := hround
      cases c with
      | word _ => exact False.elim hbar
      | delivered _ => exact False.elim hbar
      | rendezvous id =>
        rw [hu] at hxev; simp at hxev
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hxev
        | delivered _ _ _ => simp [Occurrence.event?] at hxev
        | issued _ em =>
          simp [Occurrence.event?] at hxev
          exact absurd rfl (hokx.2.2.1 ⟨.rendezvous id, .add, 1, m⟩ (by simp [hxev.2, Event.bump?]) id)
      | phase cta idx =>
        rw [hu] at hxev; rw [hv] at hyev; simp at hxev hyev
        have hax : x.owner = a := by
          cases x with
          | segment _ _ _ => simp [Occurrence.event?] at hxev
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hxev ⊢; exact hxev.1
          | delivered _ _ _ => simp [Occurrence.event?] at hxev
        have hby : y.owner = b := by
          cases y with
          | segment _ _ _ => simp [Occurrence.event?] at hyev
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hyev ⊢; exact hyev.1
          | delivered _ _ _ => simp [Occurrence.event?] at hyev
        cases idx with
        | succ _ => simp [eraseWorldBarrier, launch, fullRoster] at hros
        | zero =>
          simp only [eraseWorldBarrier, launch, fullRoster] at hros
          split_ifs at hros with hr
          · cases hpid : cta.pid with
            | nil => simp [hpid] at hros
            | cons p0 ps =>
              cases ps with
              | nil =>
                rcases p0 with _ | _ | _ | p0 <;> simp [hpid] at hros
                · subst hros; rw [List.mem_map] at haM hbM
                  obtain ⟨_, _, rfl⟩ := haM; obtain ⟨_, _, rfl⟩ := hbM; rw [hax, hby]; rfl
                · subst hros; rw [List.mem_map] at haM hbM
                  obtain ⟨_, _, rfl⟩ := haM; obtain ⟨_, _, rfl⟩ := hbM; rw [hax, hby]; rfl
              | cons _ _ => simp [hpid] at hros
    · -- initiate -> delivered
      subst hdy
      have hox : x.owner = a := by
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hix
        | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hix ⊢; exact hix.1
        | delivered _ _ _ => simp [Occurrence.event?] at hix
      rw [hox]; rfl
    · -- SyncEdge + ReadsFrom
      obtain ⟨c', m₁, m₂, hr1, ha2, hpairs⟩ := hsync
      have hox : x.owner = ax.1 := by
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hex
        | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hex ⊢; rw [← hex]
        | delivered _ _ _ => simp [Occurrence.event?, Occurrence.owner] at hex ⊢; rw [← hex]
      have hoy : y.owner = ay.1 := by
        cases y with
        | segment _ _ _ => simp [Occurrence.event?] at hey
        | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hey ⊢; rw [← hey]
        | delivered _ _ _ => simp [Occurrence.event?, Occurrence.owner] at hey ⊢; rw [← hey]
      cases m₁ with
      | plain => cases m₂ <;> exact False.elim hpairs
      | shmem mo₁ =>
        cases m₂ with
        | plain | atomic _ _ => exact False.elim hpairs
        | shmem mo₂ =>
          cases y with
          | segment _ _ _ => simp [Occurrence.event?] at hey
          | delivered _ _ _ => simp [Occurrence.event?] at hey; rw [← hey] at ha2; simp [Event.acquireOf?] at ha2
          | issued _ em => simp [Occurrence.event?] at hey; rw [← hey] at ha2; exact False.elim (hoky.2.1 c' mo₂ ha2)
      | atomic sc₁ mo₁ =>
        cases m₂ with
        | plain | shmem _ => exact False.elim hpairs
        | atomic sc₂ mo₂ =>
          rcases hpairs with ⟨_, _, hcov1, hcov2⟩
          cases sc₁ with
          | cta => rw [hox, hoy, hcta_rank hcov1]
          | gpu => rw [hox, hoy, hcov1]
          | sys =>
            cases sc₂ with
            | cta => rw [hox, hoy, hcta_rank hcov2]
            | gpu => rw [hox, hoy, hcov2]
            | sys =>
              have hn1 : ∃ n dst src, c' = .word (NativeWorld.flag n dst src) ∧ x.owner.rankOf / 2 = n.val := by
                cases x with
                | segment _ _ _ => simp [Occurrence.event?] at hex
                | delivered _ tr _ =>
                  obtain ⟨q, _, rfl⟩ := hokx; simp [Occurrence.event?] at hex; rw [← hex] at hr1
                  simp [Event.releaseOf?, transfer_completion] at hr1
                | issued a em =>
                  simp [Occurrence.event?] at hex; rw [← hex] at hr1
                  obtain ⟨n, dst, src, hc, hr⟩ := hokx.2.2.2.1 c' mo₁ hr1
                  exact ⟨n, dst, src, hc, by simp [Occurrence.owner, hokx.1, hr]⟩
              have hn2 : ∃ n dst src, c' = .word (NativeWorld.flag n dst src) ∧ y.owner.rankOf / 2 = n.val := by
                cases y with
                | segment _ _ _ => simp [Occurrence.event?] at hey
                | delivered _ _ _ => simp [Occurrence.event?] at hey; rw [← hey] at ha2; simp [Event.acquireOf?] at ha2
                | issued b em =>
                  simp [Occurrence.event?] at hey; rw [← hey] at ha2
                  obtain ⟨n, dst, src, hc, hr⟩ := hoky.2.2.2.2.1 c' mo₂ ha2
                  exact ⟨n, dst, src, hc, by simp [Occurrence.owner, hoky.1, hr]⟩
              obtain ⟨n₁, d₁, s₁, hc1, hr1'⟩ := hn1
              obtain ⟨n₂, d₂, s₂, hc2, hr2'⟩ := hn2
              rw [hr1', hr2']; exact flag_node_eq (Counter.word.inj (hc1.symm.trans hc2))
    · -- CountingEdge
      obtain ⟨a, ev, b, c, amt, m₁, cmp, n', m₂, _, hsrc, hbump, hdst, _, _, _, hpairs⟩ := hcnt
      rw [hu] at hsrc; rw [hv] at hdst; simp at hsrc hdst
      have hox : x.owner = a := by
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hsrc
        | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hsrc ⊢; exact hsrc.1
        | delivered _ _ _ => simp [Occurrence.event?, Occurrence.owner] at hsrc ⊢; exact hsrc.1
      have hoy : y.owner = b := by
        cases y with
        | segment _ _ _ => simp [Occurrence.event?] at hdst
        | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hdst ⊢; exact hdst.1
        | delivered _ _ _ => simp [Occurrence.event?] at hdst
      cases m₁ with
      | plain => cases m₂ <;> exact False.elim hpairs
      | shmem mo₁ =>
        cases m₂ with
        | plain | atomic _ _ => exact False.elim hpairs
        | shmem mo₂ =>
          cases y with
          | segment _ _ _ => simp [Occurrence.event?] at hdst
          | delivered _ _ _ => simp [Occurrence.event?] at hdst
          | issued _ em => simp [Occurrence.event?] at hdst; exact False.elim (hoky.2.2.2.2.2.1 c cmp n' mo₂ hdst.2)
      | atomic sc₁ mo₁ =>
        cases m₂ with
        | plain | shmem _ => exact False.elim hpairs
        | atomic sc₂ mo₂ =>
          rcases hpairs with ⟨_, _, hcov1, hcov2⟩
          cases sc₁ with
          | cta => rw [hox, hoy, hcta_rank hcov1]
          | gpu => rw [hox, hoy, hcov1]
          | sys =>
            cases sc₂ with
            | cta => rw [hox, hoy, hcta_rank hcov2]
            | gpu => rw [hox, hoy, hcov2]
            | sys =>
              have hn1 : ∃ n dst src, c = .word (NativeWorld.flag n dst src) ∧ x.owner.rankOf / 2 = n.val := by
                cases x with
                | segment _ _ _ => simp [Occurrence.event?] at hsrc
                | delivered _ tr _ =>
                  obtain ⟨q, _, rfl⟩ := hokx; simp [Occurrence.event?] at hsrc
                  rw [← hsrc.2] at hbump; simp [Event.bump?, transfer_completion] at hbump
                | issued a' em =>
                  simp [Occurrence.event?] at hsrc; rw [← hsrc.2] at hbump
                  obtain ⟨n, dst, src, hc, hr⟩ := hokx.2.2.2.2.2.2.2 ⟨c, .add, amt, .atomic .sys mo₁⟩ mo₁ hbump rfl
                  exact ⟨n, dst, src, hc, by simp [Occurrence.owner, hokx.1, hr]⟩
              have hn2 : ∃ n dst src, c = .word (NativeWorld.flag n dst src) ∧ y.owner.rankOf / 2 = n.val := by
                cases y with
                | segment _ _ _ => simp [Occurrence.event?] at hdst
                | delivered _ _ _ => simp [Occurrence.event?] at hdst
                | issued b' em =>
                  simp [Occurrence.event?] at hdst
                  obtain ⟨n, dst, src, hc, hr⟩ := hoky.2.2.2.2.2.2.1 c cmp n' mo₂ hdst.2
                  exact ⟨n, dst, src, hc, by simp [Occurrence.owner, hoky.1, hr]⟩
              obtain ⟨n₁, d₁, s₁, hc1, hr1'⟩ := hn1
              obtain ⟨n₂, d₂, s₂, hc2, hr2'⟩ := hn2
              rw [hr1', hr2']; exact flag_node_eq (Counter.word.inj (hc1.symm.trans hc2))
    · -- BarrierCompletionEdge: no `.rendezvous` arrival exists in `eraseWorldBarrier`
      obtain ⟨a, t, s, r, n, mo, _, _, hrev, _⟩ := hbar
      obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hrev
      have hokr := hok occ (List.mem_of_getElem? hocc)
      cases occ with
      | segment _ _ _ => simp [Occurrence.event?] at hev
      | delivered _ tr _ => simp [Occurrence.event?] at hev
      | issued _ em =>
        simp [Occurrence.event?] at hev
        exact absurd rfl (hokr.2.2.1 ⟨.rendezvous n, .add, 1, .shmem mo⟩ (by simp [hev.2, Event.bump?]) n)
    · -- QuietCompletionEdge: no `.shmem` wait exists in `eraseWorldBarrier`
      obtain ⟨a, t, s, q, r, b, o, e, hdu, _, _, hcnt_q, _, _, _, _, _, _, _⟩ := hquiet
      obtain ⟨a', ev', b', c', amt', m₁, cmp', n', m₂, _, hsrc', hbump', hdst', _, _, _, hpairs'⟩ := hcnt_q
      rw [hdu] at hsrc'; simp [Occurrence.event?] at hsrc'
      have hxEq : x = .delivered a t s := Option.some.inj (hu.symm.trans hdu)
      subst hxEq
      obtain ⟨q', _, rfl⟩ := hokx
      rw [← hsrc'.2] at hbump'
      simp [Event.bump?, transfer_completion] at hbump'
      obtain ⟨_, _, hm₁⟩ := hbump'
      subst hm₁
      cases m₂ with
      | plain | atomic _ _ => exact False.elim hpairs'
      | shmem mo₂ =>
        obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hdst'
        have hokq := hok occ (List.mem_of_getElem? hocc)
        cases occ with
        | segment _ _ _ => simp [Occurrence.event?] at hev
        | delivered _ _ _ => simp [Occurrence.event?] at hev
        | issued _ em =>
          simp [Occurrence.event?] at hev
          exact False.elim (hokq.2.2.2.2.2.1 c' cmp' n' mo₂ hev.2)
  induction hhb with
  | single d => exact fun x y hx hy => hdir d hx hy
  | tail _ d ih =>
    intro x z hx hz
    have ⟨y, _, hy, _, _, _⟩ := d
    exact (ih x y hx hy).trans (hdir d hy hz)

/-- Lightweight invariant threaded through the explicit `Complete` counterexample
schedule on `eraseWorldBarrier tma w`: tracks node-local `WBOccOk`, absence of
`.shmem` fences, exact pending-transfer bound for `InFlight`, and `Nodup` of
pending transfers for `step.deliver`. -/
private structure WBInv (s : Config Nat) : Prop where
  ok : ∀ o ∈ s.history, WBOccOk o
  noShmem : ∀ o ∈ s.history, ∀ caller mo, o.event? ≠ some (caller, .fence (.shmem mo))
  bound : ∀ tr, Transfer.pending tr s.trace ≤ s.pending.countP (fun o => decide (o.transfer = tr))
  onlyQ : ∀ o ∈ s.pending, ∃ q : Fin 4, o.transfer = transfer q
  nodup : (s.pending.map Outstanding.transfer).Nodup

private theorem wbInv_init (tma : Bool) (w : CellWrites) (init : DistState) :
    WBInv ((eraseWorldBarrier tma w).initial init) :=
  ⟨fun _ h => by simp [Launch.initial] at h,
   fun _ h => by simp [Launch.initial] at h,
   fun _ => by simp [Launch.initial, Machine.trace, Transfer.pending],
   fun _ h => by simp [Launch.initial] at h,
   by simp [Launch.initial]⟩

private theorem wbInv_not_pendingFence {s : Config Nat} (h : WBInv s) (em : Emission)
    (hnr : ∀ n mo, em.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem mo⟩ := by
      intro _ _; simp [acqEm, relEm, k11Arrive, k11Wait, k11Send, k11SendSetEm, k11RecvWaitEm,
        k11RecvSetEm, FourStream.release, FourStream.acquire, FourStream.book,
        CurrentStreamOrder.Bookkeeping.release, CurrentStreamOrder.Bookkeeping.acquire]) :
    ¬ PendingFence s.toMachine em :=
  not_pendingFence_of_no_shmem h.noShmem hnr

private theorem wbInv_not_inFlight {s : Config Nat} (h : WBInv s) {p : Addr}
    (hnp : ∀ o ∈ s.pending, p ∉ o.transfer.dst) : ¬ InFlight s.trace p := by
  rintro ⟨tr, hpos, hp⟩
  have hle := h.bound tr
  have hc : 0 < s.pending.countP (fun o => decide (o.transfer = tr)) := Nat.lt_of_lt_of_le hpos hle
  obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hc
  rw [decide_eq_true_eq] at heq
  exact hnp o ho (heq ▸ hp)

private theorem wbInv_not_inFlight_nonDst {s : Config Nat} (h : WBInv s) {p : Addr}
    (hnd : ∀ q : Fin 4, p ≠ dstOf q) : ¬ InFlight s.trace p :=
  wbInv_not_inFlight h fun o ho hp => by
    obtain ⟨q, hq⟩ := h.onlyQ o ho
    rw [hq, transfer_dst] at hp; simp at hp
    exact hnd q hp

private theorem wbInv_segment {s : Config Nat} (h : WBInv s) {mem' : DistState} {pc'}
    (a : Agent) (reads writes : Set Addr) :
    WBInv { mem := mem', history := s.history ++ [.segment a reads writes], pending := s.pending, pc := pc' } where
  ok o ho := by
    rcases List.mem_append.mp ho with h1 | h2
    · exact h.ok o h1
    · simp at h2; subst h2; trivial
  noShmem o ho := by
    rcases List.mem_append.mp ho with h1 | h2
    · exact h.noShmem o h1
    · simp at h2; subst h2; intro _ _; simp [Occurrence.event?]
  bound tr := by
    have htr : ({ mem := mem', history := s.history ++ [.segment a reads writes], pending := s.pending, pc := pc' } : Config Nat).trace = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    rw [htr]; exact h.bound tr
  onlyQ := h.onlyQ
  nodup := h.nodup

private theorem wbOccOk_relEm (a : Agent) (p : Addr) : WBOccOk (.issued a (relEm a p)) :=
  ⟨rfl, fun _ _ h => (by simp [relEm, Event.acquireOf?] at h),
   fun b hb _ h => (by simp [relEm, Event.bump?] at hb; subst hb; cases h),
   fun _ _ h => (by simp [relEm, Event.releaseOf?] at h),
   fun _ _ h => (by simp [relEm, Event.acquireOf?] at h),
   fun _ _ _ _ h => (by simp [relEm] at h),
   fun _ _ _ _ h => (by simp [relEm] at h),
   fun b _ hb hm => (by simp [relEm, Event.bump?] at hb; subst hb; cases hm)⟩

private theorem wbOccOk_acqEm (a : Agent) (p : Addr) (n : Nat) : WBOccOk (.issued a (acqEm a p n)) :=
  ⟨rfl, fun _ _ h => (by simp [acqEm, Event.acquireOf?] at h),
   fun b hb => (by simp [acqEm, Event.bump?] at hb),
   fun _ _ h => (by simp [acqEm, Event.releaseOf?] at h),
   fun _ _ h => (by simp [acqEm, Event.acquireOf?] at h),
   fun _ _ _ _ h => (by simp [acqEm] at h),
   fun _ _ _ _ h => (by simp [acqEm] at h),
   fun b _ hb => (by simp [acqEm, Event.bump?] at hb)⟩

private theorem wbInv_issued {s : Config Nat} (h : WBInv s) {mem' : DistState} {pc'}
    {a : Agent} {em : Emission} (hok : WBOccOk (.issued a em))
    (hnoI : ∀ tr, em.event ≠ .initiate tr)
    (hnoS : ∀ mo, em.event ≠ .fence (.shmem mo)) :
    WBInv { mem := mem', history := s.history ++ [.issued a em], pending := s.pending, pc := pc' } where
  ok o ho := by
    rcases List.mem_append.mp ho with h1 | h2
    · exact h.ok o h1
    · simp at h2; subst h2; exact hok
  noShmem o ho := by
    rcases List.mem_append.mp ho with h1 | h2
    · exact h.noShmem o h1
    · simp at h2; subst h2; intro caller mo hev
      simp [Occurrence.event?] at hev; exact hnoS mo hev.2
  bound tr := by
    let s' : Config Nat := { mem := mem', history := s.history ++ [.issued a em], pending := s.pending, pc := pc' }
    have htr : s'.trace = s.trace ++ [(em.actor, em.event)] := by
      simp [s', Machine.trace, Occurrence.event?, List.filterMap_append]
    change Transfer.pending tr s'.trace ≤ s'.pending.countP (fun o => decide (o.transfer = tr))
    rw [htr]; unfold Transfer.pending
    have h1 : (s.trace ++ [(em.actor, em.event)]).countP (fun x => decide (x.2 = .initiate tr)) =
        s.trace.countP (fun x => decide (x.2 = .initiate tr)) := by
      rw [List.countP_append]; simp [hnoI tr]
    have h2 : (s.trace ++ [(em.actor, em.event)]).countP (fun x => decide (x.2 = .complete tr)) ≥
        s.trace.countP (fun x => decide (x.2 = .complete tr)) := by
      rw [List.countP_append]; omega
    have hb := h.bound tr; unfold Transfer.pending at hb; dsimp [s']; omega
  onlyQ := h.onlyQ
  nodup := h.nodup

private theorem wbInv_initiate {s : Config Nat} (h : WBInv s) {mem' : DistState} {pc'}
    {q : Fin 4} {o : Outstanding} (hoT : o.transfer = transfer q)
    (hfresh : transfer q ∉ s.pending.map Outstanding.transfer) :
    WBInv { mem := mem', history := s.history ++ [.issued (WorldBarrier.issuer q) ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩],
            pending := o :: s.pending, pc := pc' } where
  ok oc hoc := by
    rcases List.mem_append.mp hoc with h1 | h2
    · exact h.ok oc h1
    · simp at h2; subst h2
      exact wb_occOk_of_emKind (.k12Init q rfl rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h)
  noShmem oc hoc := by
    rcases List.mem_append.mp hoc with h1 | h2
    · exact h.noShmem oc h1
    · simp at h2; subst h2; intro _ _; simp [Occurrence.event?]
  bound tr := by
    let s' : Config Nat := ⟨⟨mem', s.history ++ [.issued (WorldBarrier.issuer q) ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩], o :: s.pending⟩, pc'⟩
    have htr : s'.trace = s.trace ++ [(WorldBarrier.issuer q, .initiate (transfer q))] := by
      simp [s', Machine.trace, Occurrence.event?, List.filterMap_append]
    change Transfer.pending tr s'.trace ≤ s'.pending.countP (fun o => decide (o.transfer = tr))
    rw [htr]; unfold Transfer.pending
    dsimp [s']
    rw [List.countP_append, List.countP_append, List.countP_cons]
    have hb := h.bound tr; unfold Transfer.pending at hb
    by_cases hEq : transfer q = tr
    · subst hEq; simp [hoT]; omega
    · simp [hEq, hoT]; omega
  onlyQ x hx := by
    rcases List.mem_cons.mp hx with rfl | hx'
    · exact ⟨q, hoT⟩
    · exact h.onlyQ x hx'
  nodup := by
    rw [List.map_cons, List.nodup_cons, hoT]
    exact ⟨hfresh, h.nodup⟩

private theorem wbInv_deliver {s : Config Nat} (h : WBInv s) {mem' : DistState} {pc'}
    {q : Fin 4} {o : Outstanding} {rest : List Outstanding}
    (hp : s.pending = o :: rest) (hoT : o.transfer = transfer q) :
    WBInv { mem := mem', history := s.history ++ [.delivered (WorldBarrier.issuer q) (transfer q) o.start],
            pending := rest, pc := pc' } where
  ok oc hoc := by
    rcases List.mem_append.mp hoc with h1 | h2
    · exact h.ok oc h1
    · simp at h2; subst h2; exact ⟨q, rfl, rfl⟩
  noShmem oc hoc := by
    rcases List.mem_append.mp hoc with h1 | h2
    · exact h.noShmem oc h1
    · simp at h2; subst h2; intro _ _; simp [Occurrence.event?]
  bound tr := by
    let s' : Config Nat := ⟨⟨mem', s.history ++ [.delivered (WorldBarrier.issuer q) (transfer q) o.start], rest⟩, pc'⟩
    have htr : s'.trace = s.trace ++ [(WorldBarrier.issuer q, .complete (transfer q))] := by
      simp [s', Machine.trace, Occurrence.event?, List.filterMap_append]
    change Transfer.pending tr s'.trace ≤ s'.pending.countP (fun o => decide (o.transfer = tr))
    rw [htr]; unfold Transfer.pending
    dsimp [s']
    rw [List.countP_append, List.countP_append]
    have hb := h.bound tr; unfold Transfer.pending at hb
    rw [hp, List.countP_cons] at hb
    by_cases hEq : transfer q = tr
    · subst hEq; simp [hoT] at hb ⊢; omega
    · simp [hEq, hoT] at hb ⊢; omega
  onlyQ x hx := h.onlyQ x (by rw [hp]; exact List.mem_cons_of_mem _ hx)
  nodup := by
    have hnd := h.nodup
    rw [hp, List.map_cons, List.nodup_cons] at hnd
    exact hnd.2

private theorem wb_nonDst_addr_ne : ∀ (q : Fin 4),
    (∀ r c, SerialCopy.input r c ≠ dstOf q) ∧
    (∀ r c src, SerialCopy.scatter r c src ≠ dstOf q) ∧
    (∀ r c, partialSlot r c ≠ dstOf q) ∧
    (∀ r, ownSlot r ≠ dstOf q) ∧
    (∀ r, FinalFour.output r ≠ dstOf q) ∧
    (∀ r e, k11Start r e ≠ dstOf q) ∧
    (∀ r e, k11Done r e ≠ dstOf q) ∧
    (∀ n dst src, NativeWorld.flag n dst src ≠ dstOf q) ∧
    (∀ r, k12Start r ≠ dstOf q) ∧
    (∀ r, k12Issued r ≠ dstOf q) ∧
    (∀ r, redDone r ≠ dstOf q) ∧
    (∀ r, FourStream.marker r ≠ dstOf q) := by
  intro q; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r c; fin_cases q <;> fin_cases r <;> fin_cases c <;> decide
  · intro r c src; fin_cases q <;> fin_cases r <;> fin_cases c <;> fin_cases src <;> decide
  · intro r c; fin_cases q <;> fin_cases r <;> fin_cases c <;> decide
  · intro r; fin_cases q <;> fin_cases r <;> decide
  · intro r; fin_cases q <;> fin_cases r <;> decide
  · intro r e; fin_cases q <;> fin_cases r <;> fin_cases e <;> decide
  · intro r e; fin_cases q <;> fin_cases r <;> fin_cases e <;> decide
  · intro n dst src; fin_cases q <;> fin_cases n <;> fin_cases dst <;> fin_cases src <;> decide
  · intro r; fin_cases q <;> fin_cases r <;> decide
  · intro r; fin_cases q <;> fin_cases r <;> decide
  · intro r; fin_cases q <;> fin_cases r <;> decide
  · intro r; fin_cases q <;> fin_cases r <;> decide

private theorem wb_prog_eq_nonProxy {tma w} {a : Agent} {rl : Role}
    (hro : roleOf a = some rl) (hnp : ∀ r, rl ≠ .proxy r) :
    (eraseWorldBarrier tma w).program a = (launch tma w).program a := by
  cases rl with
  | proxy r => exact absurd rfl (hnp r)
  | main _ | k11 _ _ _ | reduce _ | issuer _ =>
    simp [eraseWorldBarrier, hro]

local macro "addr_ne" : tactic => `(tactic| (
  intro hEq
  solve
  | (have hreg := congrArg Addr.region hEq
     simp [SerialCopy.input, SerialCopy.scatter, NativeWorld.flag, NativeSite.word, k11Start, k11Done,
       partialSlot, ownSlot, k12Start, k12Issued, redDone, FourStream.marker, FinalFour.output, FinalFour.slot, dstOf] at hreg)
  | (have hoff := congrArg Addr.offset hEq
     simp [SerialCopy.input, SerialCopy.scatter, NativeWorld.flag, NativeSite.word, k11Start, k11Done,
       partialSlot, ownSlot, k12Start, k12Issued, redDone, FourStream.marker, FinalFour.output, FinalFour.slot, dstOf, node] at hoff <;> omega)
  | (have hsp := congrArg Addr.space hEq
     simp [SerialCopy.input, SerialCopy.scatter, NativeWorld.flag, NativeSite.word, NativeSite.rank, k11Start, k11Done,
       partialSlot, ownSlot, k12Start, k12Issued, redDone, FourStream.marker, FinalFour.output, FinalFour.slot, dstOf, rankAt, Rank] at hsp <;> omega)))

/-- Helper: run a single `k11` CTA's `acq k11Start` across all 128 lanes in `eraseWorldBarrier`. -/
private theorem wb_run_k11_start (tma : Bool) (w : CellWrites) (r : Fin 4) (e : Fin 2)
    (s : Config Nat) (hinv : WBInv s)
    (hpc : ∀ t : Fin 128, s.pc (k11Lane r e t) = some (.ready 0))
    (hstart : (s.mem.cell (k11Start r e)).readAs .nat = some 1) :
    ∃ cs s', Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.mem = s.mem ∧ s'.pending = s.pending ∧ (∃ extra, s'.history = s.history ++ extra) ∧
      (∀ t : Fin 128, s'.pc (k11Lane r e t) = some (.ready 1)) ∧
      (∀ a, (∀ t : Fin 128, a ≠ k11Lane r e t) → s'.pc a = s.pc a) := by
  let L := eraseWorldBarrier tma w
  have go : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s cs s' ∧ WBInv s' ∧ s'.mem = s.mem ∧ s'.pending = s.pending ∧
        (∃ extra, s'.history = s.history ++ extra) ∧
        (∀ t : Fin 128, t.val < k → s'.pc (k11Lane r e t) = some (.ready 1)) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane r e t) → s'.pc a = s.pc a) := by
    intro k; induction k with
    | zero => intro _; exact ⟨[], s, .nil s, hinv, rfl, rfl, ⟨[], by simp⟩, fun _ h => by omega, fun _ _ => rfl⟩
    | succ m ih =>
      intro hk
      obtain ⟨cs1, stA, runA, invA, hmA, hpA, ⟨exA, hhA⟩, hpcIn, hpcOut⟩ := ih (Nat.le_of_succ_le hk)
      let tm : Fin 128 := ⟨m, Nat.lt_of_succ_le hk⟩
      have hro : roleOf (k11Lane r e tm) = some (.k11 r e tm) := roleOf_agentOf (.k11 r e tm)
      have hat : stA.pc (k11Lane r e tm) = some (.ready 0) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp [tm] at h1; omega)]
        exact hpc tm
      have hseg : (L.program (k11Lane r e tm)).segment 0 = idleSeg (k11Lane r e tm) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
      have hnext : (L.program (k11Lane r e tm)).next 0 stA.mem = .emitGroup (acqEm (k11Lane r e tm) (k11Start r e) 1) [] (fun _ => 1) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
        have hg : (roleGroups (.k11 r e tm))[0]? = some (acqEm (k11Lane r e tm) (k11Start r e) 1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [hu]
        simp [launch, hro, hg]
      have st1 := step_idle_emit hat hseg hnext
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane r e tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane r e tm) (some (.waiting (acqEm (k11Lane r e tm) (k11Start r e) 1) [] (fun _ => 1))) }
      have invB : WBInv stB := wbInv_segment invA _ ∅ ∅
      have hfire : Fire L stB.toMachine (acqEm (k11Lane r e tm) (k11Start r e) 1) stB.mem stB.pending (some (.of .nat 1)) :=
        .wait _ _ _ _ _ 1 (by change (stA.mem.cell _).readAs .nat = some 1; rw [hmA]; exact hstart) (Nat.le_refl 1)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane r e tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
        (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invB (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.1 r e))
        (wbInv_not_pendingFence invB _) hfire
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane r e tm) (acqEm (k11Lane r e tm) (k11Start r e) 1)]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane r e tm) (some (.ready 1)) }
      have invC : WBInv stC := wbInv_issued invB (wbOccOk_acqEm _ _ _)
        (fun _ h => by simp [acqEm] at h) (fun _ h => by simp [acqEm] at h)
      refine ⟨cs1 ++ [.agent (k11Lane r e tm), .agent (k11Lane r e tm)], stC,
        append_run runA (.cons st1 (.cons st2 (.nil _))), invC, hmA, hpA,
        ⟨exA ++ [.segment (k11Lane r e tm) ∅ ∅, .issued (k11Lane r e tm) (acqEm (k11Lane r e tm) (k11Start r e) 1)], by simp [stC, stB, hhA, List.append_assoc]⟩,
        ?_, ?_⟩
      · intro t ht
        by_cases eq : t.val = m
        · have : t = tm := Fin.ext eq; subst this; simp [stC, stB]
        · have hne : k11Lane r e t ≠ k11Lane r e tm := fun h => eq (Agent.thread.inj h).2.2
          simp only [stC, stB, Function.update_of_ne hne]; exact hpcIn t (by omega)
      · intro a hne
        have hneM := hne tm (by dsimp [tm]; omega)
        simp only [stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega))
  obtain ⟨cs, s', run, inv', hm, hp, hex, hpcIn, hpcOut⟩ := go 128 (Nat.le_refl 128)
  exact ⟨cs, s', run, inv', hm, hp, hex, fun t => hpcIn t t.isLt, fun a hne => hpcOut a (fun t _ => hne t)⟩

/-- Helper: run a single `k11` CTA's `k11Arrive` -> `k11Wait` -> `rel k11Done` -> `finish`
across all 128 lanes in `eraseWorldBarrier`. -/
private theorem wb_run_k11_finish (tma : Bool) (w : CellWrites) (r : Fin 4) (e : Fin 2)
    (s : Config Nat) (hinv : WBInv s)
    (hpc : ∀ t : Fin 128, s.pc (k11Lane r e t) = some (.ready (if t.val < 2 then 3 else 1)))
    (hdone0 : (s.mem.cell (k11Done r e)).readAs .nat = some 0) :
    ∃ cs s', Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.pending = s.pending ∧ (∃ extra, s'.history = s.history ++ extra) ∧
      (s'.mem.cell (k11Done r e)).readAs .nat = some 128 ∧
      (∀ p, p ≠ k11Done r e → s'.mem.cell p = s.mem.cell p) ∧
      (∀ t : Fin 128, s'.pc (k11Lane r e t) = none) ∧
      (∀ a, (∀ t : Fin 128, a ≠ k11Lane r e t) → s'.pc a = s.pc a) := by
  let L := eraseWorldBarrier tma w
  have goArr : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s cs s' ∧ WBInv s' ∧ s'.mem = s.mem ∧ s'.pending = s.pending ∧
        (∃ extra, s'.history = s.history ++ extra) ∧
        k ≤ Counter.value L.initialCount s'.trace (.phase (k11Cta r e) 0) ∧
        (∀ t : Fin 128, t.val < k → s'.pc (k11Lane r e t) = some (.ready (if t.val < 2 then 4 else 2))) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane r e t) → s'.pc a = s.pc a) := by
    intro k; induction k with
    | zero => intro _; exact ⟨[], s, .nil s, hinv, rfl, rfl, ⟨[], by simp⟩, Nat.zero_le _, fun _ h => by omega, fun _ _ => rfl⟩
    | succ m ih =>
      intro hk
      obtain ⟨cs1, stA, runA, invA, hmA, hpA, ⟨exA, hhA⟩, hcntA, hpcIn, hpcOut⟩ := ih (Nat.le_of_succ_le hk)
      let tm : Fin 128 := ⟨m, Nat.lt_of_succ_le hk⟩
      let pc0 : Nat := if tm.val < 2 then 3 else 1
      have hro : roleOf (k11Lane r e tm) = some (.k11 r e tm) := roleOf_agentOf (.k11 r e tm)
      have hat : stA.pc (k11Lane r e tm) = some (.ready pc0) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp [tm] at h1; omega)]
        exact hpc tm
      have hseg : (L.program (k11Lane r e tm)).segment pc0 = idleSeg (k11Lane r e tm) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
      have hnext : (L.program (k11Lane r e tm)).next pc0 stA.mem = .emitGroup (k11Arrive r e tm).1 [] (fun _ => pc0 + 1) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
        have hg : (roleGroups (.k11 r e tm))[pc0]? = some ((k11Arrive r e tm).1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pc0, hu, k11Arrive]
        simp [launch, hro, hg]
      have st1 := step_idle_emit hat hseg hnext
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane r e tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane r e tm) (some (.waiting (k11Arrive r e tm).1 [] (fun _ => pc0 + 1))) }
      have invB : WBInv stB := wbInv_segment invA _ ∅ ∅
      have hfire : Fire L stB.toMachine (k11Arrive r e tm).1 stB.mem stB.pending none :=
        .bump _ _ (Counter.value L.initialCount stB.trace (.phase (k11Cta r e) 0)) (fun _ => rfl)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane r e tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [k11Arrive, Event.accesses, Bump.accesses] at hm)
        (fun _ _ _ hm => by simp [k11Arrive, Event.accesses, Bump.accesses] at hm)
        (wbInv_not_pendingFence invB _) hfire
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane r e tm) (k11Arrive r e tm).1]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane r e tm) (some (.ready (pc0 + 1))) }
      have invC : WBInv stC := wbInv_issued invB
        (wb_occOk_of_emKind (.phaseArrive r e tm rfl rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h))
        (fun _ h => by simp [k11Arrive] at h) (fun _ h => by simp [k11Arrive] at h)
      have hcntC : m + 1 ≤ Counter.value L.initialCount stC.trace (.phase (k11Cta r e) 0) := by
        have htr : stC.trace = stA.trace ++ [(k11Lane r e tm, (k11Arrive r e tm).1.event)] := by
          simp [stC, stB, Machine.trace, Occurrence.event?, List.filterMap_append, k11Arrive]
        rw [htr, counter_value_snoc]; simp [k11Arrive, Event.bump?, SignalOp.apply]; omega
      refine ⟨cs1 ++ [.agent (k11Lane r e tm), .agent (k11Lane r e tm)], stC,
        append_run runA (.cons st1 (.cons st2 (.nil _))), invC, hmA, hpA,
        ⟨exA ++ [.segment (k11Lane r e tm) ∅ ∅, .issued (k11Lane r e tm) (k11Arrive r e tm).1], by simp [stC, stB, hhA, List.append_assoc]⟩,
        hcntC, ?_, ?_⟩
      · intro t ht
        by_cases eq : t.val = m
        · have : t = tm := Fin.ext eq; subst this; simp [stC, stB, pc0]; split_ifs <;> rfl
        · have hne : k11Lane r e t ≠ k11Lane r e tm := fun h => eq (Agent.thread.inj h).2.2
          simp only [stC, stB, Function.update_of_ne hne]; exact hpcIn t (by omega)
      · intro a hne
        have hneM := hne tm (by dsimp [tm]; omega)
        simp only [stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega))
  obtain ⟨csA, sA, runA, invA, hmA, hpA, ⟨exA, hhA⟩, hphaseA, hpcAIn, hpcAOut⟩ := goArr 128 (Nat.le_refl 128)
  have goDone : ∀ k, k ≤ 128 →
      ∃ cs s', Run L sA cs s' ∧ WBInv s' ∧ s'.pending = sA.pending ∧
        (∃ extra, s'.history = sA.history ++ extra) ∧
        (s'.mem.cell (k11Done r e)).readAs .nat = some k ∧
        (∀ p, p ≠ k11Done r e → s'.mem.cell p = sA.mem.cell p) ∧
        128 ≤ Counter.value L.initialCount s'.trace (.phase (k11Cta r e) 0) ∧
        (∀ t : Fin 128, t.val < k → s'.pc (k11Lane r e t) = none) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane r e t) → s'.pc a = sA.pc a) := by
    intro k; induction k with
    | zero => intro _; exact ⟨[], sA, .nil sA, invA, rfl, ⟨[], by simp⟩, hmA ▸ hdone0, fun _ _ => rfl, hphaseA, fun _ h => absurd h (Nat.not_lt_zero _), fun _ _ => rfl⟩
    | succ m ih =>
      intro hk
      obtain ⟨cs1, stA, run1, inv1, hp1, ⟨ex1, hh1⟩, hdone1, hfr1, hph1, hpcIn, hpcOut⟩ := ih (Nat.le_of_succ_le hk)
      let tm : Fin 128 := ⟨m, Nat.lt_of_succ_le hk⟩
      let pcW : Nat := if tm.val < 2 then 4 else 2
      have hro : roleOf (k11Lane r e tm) = some (.k11 r e tm) := roleOf_agentOf (.k11 r e tm)
      have hat : stA.pc (k11Lane r e tm) = some (.ready pcW) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp [tm] at h1; omega)]
        exact hpcAIn tm tm.isLt
      have hsegW : (L.program (k11Lane r e tm)).segment pcW = idleSeg (k11Lane r e tm) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
      have hnextW : (L.program (k11Lane r e tm)).next pcW stA.mem = .emitGroup (k11Wait r e tm).1 [] (fun _ => pcW + 1) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
        have hg : (roleGroups (.k11 r e tm))[pcW]? = some ((k11Wait r e tm).1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pcW, hu, k11Wait]
        simp [launch, hro, hg]
      have st1 := step_idle_emit hat hsegW hnextW
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane r e tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane r e tm) (some (.waiting (k11Wait r e tm).1 [] (fun _ => pcW + 1))) }
      have invB : WBInv stB := wbInv_segment inv1 _ ∅ ∅
      have hphB : Counter.value L.initialCount stB.trace (.phase (k11Cta r e) 0) =
          Counter.value L.initialCount stA.trace (.phase (k11Cta r e) 0) := by
        simp [stB, Machine.trace, Occurrence.event?]
      have hfireW : Fire L stB.toMachine (k11Wait r e tm).1 stB.mem stB.pending none :=
        .wait _ _ _ _ _ (Counter.value L.initialCount stB.trace (.phase (k11Cta r e) 0)) rfl (by rw [hphB]; exact hph1)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane r e tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [k11Wait, Event.accesses] at hm)
        (fun _ _ _ hm => by simp [k11Wait, Event.accesses] at hm)
        (wbInv_not_pendingFence invB _) hfireW
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane r e tm) (k11Wait r e tm).1]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane r e tm) (some (.ready (pcW + 1))) }
      have invC : WBInv stC := wbInv_issued invB
        (wb_occOk_of_emKind (.phaseWait r e tm rfl rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h))
        (fun _ h => by simp [k11Wait] at h) (fun _ h => by simp [k11Wait] at h)
      have hsegD : (L.program (k11Lane r e tm)).segment (pcW + 1) = idleSeg (k11Lane r e tm) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
      have hnextD : (L.program (k11Lane r e tm)).next (pcW + 1) stC.mem = .emitGroup (relEm (k11Lane r e tm) (k11Done r e)) [] (fun _ => pcW + 2) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
        have hg : (roleGroups (.k11 r e tm))[pcW + 1]? = some (relEm (k11Lane r e tm) (k11Done r e), []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pcW, hu]
        simp [launch, hro, hg]
      have st3 := step_idle_emit (s := stC) (by simp [stC]) hsegD hnextD
      set stD : Config Nat := { stC with
        history := stC.history ++ [.segment (k11Lane r e tm) ∅ ∅]
        pc := Function.update stC.pc (k11Lane r e tm) (some (.waiting (relEm (k11Lane r e tm) (k11Done r e)) [] (fun _ => pcW + 2))) }
      have invD : WBInv stD := wbInv_segment invC _ ∅ ∅
      have hfire4 : Fire L stD.toMachine (relEm (k11Lane r e tm) (k11Done r e))
          (w.put stA.mem (k11Done r e) (.of .nat (m + 1))) stD.pending (some (.of .nat m)) := by
        have hf := Fire.bump (l := L) (s := stD.toMachine) (k11Lane r e tm)
          ⟨.word (k11Done r e), .add, 1, .atomic .gpu .release⟩ m (fun _ => hdone1)
        simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, stD, stC, stB] using hf
      have st4 := step_fire_single (l := L) (s := stD) (a := k11Lane r e tm) (by dsimp [stD]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
        (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invD (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.1 r e))
        (wbInv_not_pendingFence invD _) hfire4
      set stE : Config Nat := {
        mem := w.put stA.mem (k11Done r e) (.of .nat (m + 1))
        history := stD.history ++ [.issued (k11Lane r e tm) (relEm (k11Lane r e tm) (k11Done r e))]
        pending := stD.pending
        pc := Function.update stD.pc (k11Lane r e tm) (some (.ready (pcW + 2))) }
      have invE : WBInv stE := wbInv_issued invD (wbOccOk_relEm _ _)
        (fun _ h => by simp [relEm] at h) (fun _ h => by simp [relEm] at h)
      have hsegF : (L.program (k11Lane r e tm)).segment (pcW + 2) = idleSeg (k11Lane r e tm) := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
      have hnextF : (L.program (k11Lane r e tm)).next (pcW + 2) stE.mem = .finish := by
        rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
        have hg : (roleGroups (.k11 r e tm))[pcW + 2]? = none := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pcW, hu]
        simp [launch, hro, hg]
      have st5 := step_idle_finish (s := stE) (by simp [stE]) hsegF hnextF
      set stF : Config Nat := { stE with
        history := stE.history ++ [.segment (k11Lane r e tm) ∅ ∅]
        pc := Function.update stE.pc (k11Lane r e tm) none }
      have invF : WBInv stF := wbInv_segment invE _ ∅ ∅
      have hphF : Counter.value L.initialCount stF.trace (.phase (k11Cta r e) 0) =
          Counter.value L.initialCount stA.trace (.phase (k11Cta r e) 0) := by
        have htr : stF.trace = stA.trace ++ [(k11Lane r e tm, (k11Wait r e tm).1.event),
            (k11Lane r e tm, (relEm (k11Lane r e tm) (k11Done r e)).event)] := by
          simp [stF, stE, stD, stC, stB, Machine.trace, Occurrence.event?, List.filterMap_append, k11Wait, relEm]
        rw [htr]; apply counter_value_append_zero
        intro z hz b hb hbc; simp at hz; rcases hz with rfl | rfl
        · simp [k11Wait, Event.bump?] at hb
        · simp [relEm, Event.bump?] at hb; subst hb; cases hbc
      refine ⟨cs1 ++ [.agent (k11Lane r e tm), .agent (k11Lane r e tm), .agent (k11Lane r e tm), .agent (k11Lane r e tm), .agent (k11Lane r e tm)],
        stF, append_run run1 (.cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.nil _)))))),
        invF, hp1, ⟨ex1 ++ [.segment (k11Lane r e tm) ∅ ∅, .issued (k11Lane r e tm) (k11Wait r e tm).1,
          .segment (k11Lane r e tm) ∅ ∅, .issued (k11Lane r e tm) (relEm (k11Lane r e tm) (k11Done r e)),
          .segment (k11Lane r e tm) ∅ ∅], by simp [stF, stE, stD, stC, stB, hh1, List.append_assoc]⟩,
        by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl,
        fun p hp => by change (w.put _ _ _).cell p = _; rw [w.read_other _ _ _ _ hp]; exact hfr1 p hp,
        by rw [hphF]; exact hph1, ?_, ?_⟩
      · intro t ht
        by_cases eq : t.val = m
        · have : t = tm := Fin.ext eq; subst this; simp [stF]
        · have hne : k11Lane r e t ≠ k11Lane r e tm := fun h => eq (Agent.thread.inj h).2.2
          simp only [stF, stE, stD, stC, stB, Function.update_of_ne hne]; exact hpcIn t (by omega)
      · intro a hne
        have hneM := hne tm (by dsimp [tm]; omega)
        simp only [stF, stE, stD, stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega))
  obtain ⟨csD, sD, runD, invD, hpD, ⟨exD, hhD⟩, hdoneD, hfrD, _, hpcDIn, hpcDOut⟩ := goDone 128 (Nat.le_refl 128)
  refine ⟨csA ++ csD, sD, append_run runA runD, invD, hpD.trans hpA, ⟨exA ++ exD, by rw [hhD, hhA, List.append_assoc]⟩,
    hdoneD, fun p hp => (hfrD p hp).trans (congrArg (fun m => m.cell p) hmA),
    fun t => hpcDIn t t.isLt, fun a hne => (hpcDOut a (fun t _ => hne t)).trans (hpcAOut a (fun t _ => hne t))⟩

/-- Runner 1: run one complete node-local scatter + 256-lane native K11 round `(n, e)`
in `eraseWorldBarrier tma w`, leaving all 4 node flags reset to `0`, all 256 K11 lanes
finished (`none`), both `mainHost`s advanced by 2 pcs, and both ranks' scatter cells
populated with the exact host inputs. -/
private theorem wb_run_node_round (tma : Bool) (x : Inputs) (w : CellWrites) (n e : Fin 2)
    (s : Config Nat) (hinv : WBInv s)
    (hmain : ∀ d : Fin 2, s.pc (mainHost (rankAt n d)) = some (.ready (if e = 0 then 0 else 2)))
    (hk11 : ∀ (d : Fin 2) (t : Fin 128), s.pc (k11Lane (rankAt n d) e t) = some (.ready 0))
    (hin : ∀ (d : Fin 2) (k : Fin 4), s.mem.cell (SerialCopy.input (rankAt n d) k) = bf16Payload (x (rankAt n d) k))
    (hflags : ∀ dst src : Fin 2, (s.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 0)
    (hstart0 : ∀ d : Fin 2, (s.mem.cell (k11Start (rankAt n d) e)).readAs .nat = some 0)
    (hdone0 : ∀ d : Fin 2, (s.mem.cell (k11Done (rankAt n d) e)).readAs .nat = some 0) :
    ∃ cs s', Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.pending = s.pending ∧ (∃ extra, s'.history = s.history ++ extra) ∧
      (∀ d : Fin 2, s'.pc (mainHost (rankAt n d)) = some (.ready (if e = 0 then 2 else 4))) ∧
      (∀ (d : Fin 2) (t : Fin 128), s'.pc (k11Lane (rankAt n d) e t) = none) ∧
      (∀ a, (∀ d : Fin 2, a ≠ mainHost (rankAt n d)) →
            (∀ (d : Fin 2) (t : Fin 128), a ≠ k11Lane (rankAt n d) e t) → s'.pc a = s.pc a) ∧
      (∀ d src : Fin 2, s'.mem.cell (SerialCopy.scatter (rankAt n d) (target (rankAt n d) e) src) =
          bf16Payload (x (rankAt n src) (rankAt (target (rankAt n d) e) d))) ∧
      (∀ dst src : Fin 2, (s'.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 0) ∧
      (∀ d : Fin 2, (s'.mem.cell (k11Done (rankAt n d) e)).readAs .nat = some 128) ∧
      (∀ p, (∀ d src : Fin 2, p ≠ SerialCopy.scatter (rankAt n d) (target (rankAt n d) e) src) →
            (∀ dst src : Fin 2, p ≠ NativeWorld.flag n dst src) →
            (∀ d : Fin 2, p ≠ k11Start (rankAt n d) e) →
            (∀ d : Fin 2, p ≠ k11Done (rankAt n d) e) →
            s'.mem.cell p = s.mem.cell p) := by
  let L := eraseWorldBarrier tma w
  let r0 := rankAt n 0
  let r1 := rankAt n 1
  let pcS : Nat := if e = 0 then 0 else 2
  -- Helper: run mainHost r scatter + relEm k11Start
  have stepMainStart : ∀ (d : Fin 2) (st : Config Nat), WBInv st →
      st.pc (mainHost (rankAt n d)) = some (.ready pcS) →
      (st.mem.cell (k11Start (rankAt n d) e)).readAs .nat = some 0 →
      (∀ k : Fin 4, st.mem.cell (SerialCopy.input (rankAt n d) k) = bf16Payload (x (rankAt n d) k)) →
      ∃ cs1 st1, Run L st cs1 st1 ∧ WBInv st1 ∧ st1.pending = st.pending ∧
        (∃ ex, st1.history = st.history ++ ex) ∧
        st1.pc = Function.update st.pc (mainHost (rankAt n d)) (some (.ready (pcS + 1))) ∧
        (st1.mem.cell (k11Start (rankAt n d) e)).readAs .nat = some 1 ∧
        (∀ dst : Fin 2, st1.mem.cell (SerialCopy.scatter (rankAt n dst) (target (rankAt n d) e) d) =
            bf16Payload (x (rankAt n d) (rankAt (target (rankAt n d) e) dst))) ∧
        (∀ p, p ≠ k11Start (rankAt n d) e →
              (∀ dst : Fin 2, p ≠ SerialCopy.scatter (rankAt n dst) (target (rankAt n d) e) d) →
              st1.mem.cell p = st.mem.cell p) := by
    intro d st invSt hpcSt hksSt hinSt
    let r := rankAt n d
    have hro : roleOf (mainHost r) = some (.main r) := roleOf_agentOf (.main r)
    have hseg : (L.program (mainHost r)).segment pcS = scatterRoundSeg r e := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
      fin_cases e <;> simp [launch, hro, pcS, roleSeg]
    have hnext : (L.program (mainHost r)).next pcS st.mem = .emitGroup (relEm (mainHost r) (k11Start r e)) [] (fun _ => pcS + 1) := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
      fin_cases e <;> simp [launch, hro, pcS, roleGroups]
    let mA := SerialCopy.copy e r 1 (SerialCopy.copy e r 0 st.mem)
    have hst1 : step L st (.agent (mainHost r)) { st with
        mem := mA
        history := st.history ++ [.segment (mainHost r) (scatterReads r e) (scatterWrites r e)]
        pc := Function.update st.pc (mainHost r) (some (.waiting (relEm (mainHost r) (k11Start r e)) [] (fun _ => pcS + 1))) } := by
      have st' := step.segment (l := L) (s := st) (a := mainHost r) (pc := pcS) (seg := scatterRoundSeg r e) (mem := mA)
        hpcSt hseg.symm rfl
        (by intro p hp; simp [scatterRoundSeg, scatterReads, scatterWrites] at hp
            rcases hp with rfl | rfl | rfl | rfl
            · exact ⟨accessibleAt_symm' rfl (by simp [L, eraseWorldBarrier, launch]), wbInv_not_inFlight_nonDst invSt (fun q => (wb_nonDst_addr_ne q).2.1 _ _ _)⟩
            · exact ⟨accessibleAt_symm' rfl (by simp [L, eraseWorldBarrier, launch]), wbInv_not_inFlight_nonDst invSt (fun q => (wb_nonDst_addr_ne q).2.1 _ _ _)⟩
            · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst invSt (fun q => (wb_nonDst_addr_ne q).1 _ _)⟩
            · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst invSt (fun q => (wb_nonDst_addr_ne q).1 _ _)⟩)
        rfl
      simpa [hnext, Next.cursor, scatterRoundSeg] using st'
    set stA : Config Nat := { st with
      mem := mA
      history := st.history ++ [.segment (mainHost r) (scatterReads r e) (scatterWrites r e)]
      pc := Function.update st.pc (mainHost r) (some (.waiting (relEm (mainHost r) (k11Start r e)) [] (fun _ => pcS + 1))) }
    have invA : WBInv stA := wbInv_segment invSt _ _ _
    have hksA : (mA.cell (k11Start r e)).readAs .nat = some 0 := by
      have hne1 : k11Start r e ≠ SerialCopy.scatter (rankAt (node r) ⟨((localRank r).val + (1 : Fin 2).val + 1) % 2, by omega⟩) (target r e) (localRank r) := by addr_ne
      have hne2 : k11Start r e ≠ SerialCopy.scatter (rankAt (node r) ⟨((localRank r).val + (0 : Fin 2).val + 1) % 2, by omega⟩) (target r e) (localRank r) := by addr_ne
      change ((SerialCopy.copy e r 1 (SerialCopy.copy e r 0 st.mem)).cell (k11Start r e)).readAs .nat = some 0
      simp only [SerialCopy.copy, DistState.putCell, Function.update_of_ne hne1, Function.update_of_ne hne2]
      exact hksSt
    have hfire : Fire L stA.toMachine (relEm (mainHost r) (k11Start r e))
        (w.put mA (k11Start r e) (.of .nat 1)) stA.pending (some (.of .nat 0)) := by
      have hf := Fire.bump (l := L) (s := stA.toMachine) (mainHost r)
        ⟨.word (k11Start r e), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => hksA)
      simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, stA] using hf
    have hst2 := step_fire_single (l := L) (s := stA) (a := mainHost r) (by dsimp [stA]; rw [Function.update_self]) rfl
      (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
      (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invA (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.1 r e))
      (wbInv_not_pendingFence invA _) hfire
    set stB : Config Nat := {
      mem := w.put mA (k11Start r e) (.of .nat 1)
      history := stA.history ++ [.issued (mainHost r) (relEm (mainHost r) (k11Start r e))]
      pending := stA.pending
      pc := Function.update stA.pc (mainHost r) (some (.ready (pcS + 1))) }
    have invB : WBInv stB := wbInv_issued invA (wbOccOk_relEm _ _)
      (fun _ h => by simp [relEm] at h) (fun _ h => by simp [relEm] at h)
    refine ⟨[.agent (mainHost r), .agent (mainHost r)], stB, .cons hst1 (.cons hst2 (.nil _)), invB, rfl,
      ⟨[.segment (mainHost r) (scatterReads r e) (scatterWrites r e), .issued (mainHost r) (relEm (mainHost r) (k11Start r e))],
        by simp [stB, stA, List.append_assoc]⟩,
      by funext a; by_cases h : a = mainHost r <;> simp [stB, stA, h, r],
      by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl, ?_, ?_⟩
    · intro dst
      have hneK : SerialCopy.scatter (rankAt n dst) (target r e) d ≠ k11Start r e := by addr_ne
      change (w.put mA (k11Start r e) (.of .nat 1)).cell _ = _
      rw [w.read_other _ _ _ _ hneK]
      have hnr : node r = n := node_rankAt n d
      have hlr : localRank r = d := localRank_rankAt n d
      fin_cases d <;> fin_cases dst
      · -- d = 0, dst = 0: copy 1 writes dst 0, copy 0 wrote dst 1
        have hneIn : SerialCopy.input r (rankAt (target r e) 0) ≠ SerialCopy.scatter (rankAt n 1) (target r e) 0 := by addr_ne
        simpa [mA, SerialCopy.copy, hnr, hlr, DistState.putCell, Function.update_of_ne hneIn] using hinSt (rankAt (target r e) 0)
      · -- d = 0, dst = 1: copy 1 writes dst 0 ≠ dst 1, copy 0 writes dst 1
        have hneSc : SerialCopy.scatter (rankAt n 1) (target r e) 0 ≠ SerialCopy.scatter (rankAt n 0) (target r e) 0 := by addr_ne
        simpa [mA, SerialCopy.copy, hnr, hlr, DistState.putCell, Function.update_of_ne hneSc] using hinSt (rankAt (target r e) 1)
      · -- d = 1, dst = 0: copy 1 writes dst 1 ≠ dst 0, copy 0 writes dst 0
        have hneSc : SerialCopy.scatter (rankAt n 0) (target r e) 1 ≠ SerialCopy.scatter (rankAt n 1) (target r e) 1 := by addr_ne
        simpa [mA, SerialCopy.copy, hnr, hlr, DistState.putCell, Function.update_of_ne hneSc] using hinSt (rankAt (target r e) 0)
      · -- d = 1, dst = 1: copy 1 writes dst 1, copy 0 wrote dst 0
        have hneIn : SerialCopy.input r (rankAt (target r e) 1) ≠ SerialCopy.scatter (rankAt n 0) (target r e) 1 := by addr_ne
        simpa [mA, SerialCopy.copy, hnr, hlr, DistState.putCell, Function.update_of_ne hneIn] using hinSt (rankAt (target r e) 1)
    · intro p hpK hpSc
      change (w.put mA (k11Start r e) (.of .nat 1)).cell p = _
      rw [w.read_other _ _ _ _ hpK]
      have hnr : node r = n := node_rankAt n d
      have hlr : localRank r = d := localRank_rankAt n d
      simp only [mA, SerialCopy.copy, hnr, hlr]
      fin_cases d
      · exact (DistState.cell_putCell_ne _ (hpSc 0) _).trans (DistState.cell_putCell_ne _ (hpSc 1) _)
      · exact (DistState.cell_putCell_ne _ (hpSc 1) _).trans (DistState.cell_putCell_ne _ (hpSc 0) _)
  -- Helper: run k11Send on lane (rankAt n src, e, dst)
  have stepK11Send : ∀ (src dst : Fin 2) (lane : Fin 128) (hlane : lane.val = dst.val) (st : Config Nat), WBInv st →
      st.pc (k11Lane (rankAt n src) e lane) = some (.ready 1) →
      (st.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 0 →
      ∃ cs1 st1, Run L st cs1 st1 ∧ WBInv st1 ∧ st1.pending = st.pending ∧
        (∃ ex, st1.history = st.history ++ ex) ∧
        st1.pc = Function.update st.pc (k11Lane (rankAt n src) e lane) (some (.ready 2)) ∧
        (st1.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 1 ∧
        (∀ p, p ≠ NativeWorld.flag n dst src → st1.mem.cell p = st.mem.cell p) := by
    intro src dst lane hlane st invSt hpcSt hflSt
    let r := rankAt n src
    have hlane_eq : lane = ⟨dst.val, by omega⟩ := Fin.ext hlane
    have hro : roleOf (k11Lane r e lane) = some (.k11 r e lane) := roleOf_agentOf (.k11 r e lane)
    have hseg : (L.program (k11Lane r e lane)).segment 1 = idleSeg (k11Lane r e lane) := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
    have hnext : (L.program (k11Lane r e lane)).next 1 st.mem =
        .emitGroup (k11Send r e dst).1 [k11SendSetEm n dst src e] (fun _ => 2) := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
      have hg : (roleGroups (.k11 r e lane))[1]? = some ((k11Send r e dst).1, [k11SendSetEm n dst src e]) := by
        rw [hlane_eq]; unfold roleGroups k11BodyGroups
        have hlt : dst.val < 2 := dst.isLt
        have hnr : node r = n := node_rankAt n src
        have hlr : localRank r = src := localRank_rankAt n src
        simp [hlt, k11Send, k11SendSetEm, hnr, hlr, r]
      simp [launch, hro, hg]
    have st1 := step_idle_emit hpcSt hseg hnext
    set stA : Config Nat := { st with
      history := st.history ++ [.segment (k11Lane r e lane) ∅ ∅]
      pc := Function.update st.pc (k11Lane r e lane) (some (.waiting (k11Send r e dst).1 [k11SendSetEm n dst src e] (fun _ => 2))) }
    have invA : WBInv stA := wbInv_segment invSt _ ∅ ∅
    have hnr : node r = n := node_rankAt n src
    have hlr : localRank r = src := localRank_rankAt n src
    have hf1 : Fire L stA.toMachine (k11Send r e dst).1 stA.mem stA.pending (some (.of .nat 0)) := by
      change Fire L stA.toMachine ⟨k11Lane r e ⟨dst.val, by omega⟩, .wait (.word (NativeWorld.flag (node r) dst (localRank r))) .eq 0 (.atomic .sys .relaxed), .noValue⟩ _ _ _
      rw [hnr, hlr]; exact .wait _ _ _ _ _ 0 hflSt rfl
    set stM1 : Machine := ⟨stA.mem, stA.history ++ [.issued (k11Lane r e lane) (k11Send r e dst).1], stA.pending⟩
    have invM1 : WBInv ⟨stM1, stA.pc⟩ := wbInv_issued invA
      (wb_occOk_of_emKind (.k11SendWait n dst src e (by rw [hlane_eq]) rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h))
      (fun _ h => by simp [k11Send] at h) (fun _ h => by simp [k11Send] at h)
    have hf2 : Fire L stM1 (k11SendSetEm n dst src e) (w.put st.mem (NativeWorld.flag n dst src) (.of .nat 1)) stA.pending none := by
      have hf := Fire.bump (l := L) (s := stM1) (k11Lane r e ⟨dst.val, by omega⟩)
        ⟨.word (NativeWorld.flag n dst src), .set, 1, .atomic .sys .release⟩ 0 (fun h => by cases h)
      simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, stM1, stA, k11SendSetEm, r] using hf
    have st2 := step_fire_pair (l := L) (s := stA) (a := k11Lane r e lane) (by dsimp [stA]; rw [Function.update_self]) (by simp [k11Send, hlane_eq]) (by simp [k11SendSetEm, r, hlane_eq])
      (fun _ _ _ hm => by simp [k11Send, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseWorldBarrier, launch]))
      (fun _ _ _ hm => by simp [k11Send, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invA (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.1 _ _ _))
      (wbInv_not_pendingFence invA _) hf1
      (fun _ _ _ hm => by simp [k11SendSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseWorldBarrier, launch]))
      (fun _ _ _ hm => by simp [k11SendSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invM1 (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.1 _ _ _))
      (wbInv_not_pendingFence invM1 _) hf2
    set stB : Config Nat := {
      mem := w.put st.mem (NativeWorld.flag n dst src) (.of .nat 1)
      history := (stA.history ++ [.issued (k11Lane r e lane) (k11Send r e dst).1]) ++ [.issued (k11Lane r e lane) (k11SendSetEm n dst src e)]
      pending := stA.pending
      pc := Function.update stA.pc (k11Lane r e lane) (some (.ready 2)) }
    have invB : WBInv stB := wbInv_issued invM1
      (wb_occOk_of_emKind (.k11SendSet n dst src e (by rw [hlane_eq]) rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h))
      (fun _ h => by simp [k11SendSetEm] at h) (fun _ h => by simp [k11SendSetEm] at h)
    exact ⟨[.agent (k11Lane r e lane), .agent (k11Lane r e lane)], stB, .cons st1 (.cons st2 (.nil _)), invB, rfl,
      ⟨[.segment (k11Lane r e lane) ∅ ∅, .issued (k11Lane r e lane) (k11Send r e dst).1, .issued (k11Lane r e lane) (k11SendSetEm n dst src e)],
        by simp [stB, stA, List.append_assoc]⟩,
      by funext a; by_cases h : a = k11Lane r e lane <;> simp [stB, stA, h, r],
      by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl,
      fun p hp => by change (w.put _ _ _).cell p = _; exact w.read_other _ _ _ _ hp⟩
  -- Helper: run k11Recv on lane (rankAt n dst, e, src)
  have stepK11Recv : ∀ (dst src : Fin 2) (lane : Fin 128) (hlane : lane.val = src.val) (st : Config Nat), WBInv st →
      st.pc (k11Lane (rankAt n dst) e lane) = some (.ready 2) →
      (st.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 1 →
      ∃ cs1 st1, Run L st cs1 st1 ∧ WBInv st1 ∧ st1.pending = st.pending ∧
        (∃ ex, st1.history = st.history ++ ex) ∧
        st1.pc = Function.update st.pc (k11Lane (rankAt n dst) e lane) (some (.ready 3)) ∧
        (st1.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 0 ∧
        (∀ p, p ≠ NativeWorld.flag n dst src → st1.mem.cell p = st.mem.cell p) := by
    intro dst src lane hlane st invSt hpcSt hflSt
    let r := rankAt n dst
    have hlane_eq : lane = ⟨src.val, by omega⟩ := Fin.ext hlane
    have hro : roleOf (k11Lane r e lane) = some (.k11 r e lane) := roleOf_agentOf (.k11 r e lane)
    have hseg : (L.program (k11Lane r e lane)).segment 2 = idleSeg (k11Lane r e lane) := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
    have hnext : (L.program (k11Lane r e lane)).next 2 st.mem =
        .emitGroup (k11RecvWaitEm n dst src e) [k11RecvSetEm n dst src e] (fun _ => 3) := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
      have hg : (roleGroups (.k11 r e lane))[2]? = some (k11RecvWaitEm n dst src e, [k11RecvSetEm n dst src e]) := by
        rw [hlane_eq]; unfold roleGroups k11BodyGroups
        have hlt : src.val < 2 := src.isLt
        have hnr : node r = n := node_rankAt n dst
        have hlr : localRank r = dst := localRank_rankAt n dst
        simp [hlt, k11Recv, k11RecvWaitEm, k11RecvSetEm, hnr, hlr, r]
      simp [launch, hro, hg]
    have st1 := step_idle_emit hpcSt hseg hnext
    set stA : Config Nat := { st with
      history := st.history ++ [.segment (k11Lane r e lane) ∅ ∅]
      pc := Function.update st.pc (k11Lane r e lane) (some (.waiting (k11RecvWaitEm n dst src e) [k11RecvSetEm n dst src e] (fun _ => 3))) }
    have invA : WBInv stA := wbInv_segment invSt _ ∅ ∅
    have hf1 : Fire L stA.toMachine (k11RecvWaitEm n dst src e) stA.mem stA.pending (some (.of .nat 1)) :=
      .wait _ _ _ _ _ 1 hflSt rfl
    set stM1 : Machine := ⟨stA.mem, stA.history ++ [.issued (k11Lane r e lane) (k11RecvWaitEm n dst src e)], stA.pending⟩
    have invM1 : WBInv ⟨stM1, stA.pc⟩ := wbInv_issued invA
      (wb_occOk_of_emKind (.k11RecvWait n dst src e (by rw [hlane_eq]) rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h))
      (fun _ h => by simp [k11RecvWaitEm] at h) (fun _ h => by simp [k11RecvWaitEm] at h)
    have hf2 : Fire L stM1 (k11RecvSetEm n dst src e) (w.put st.mem (NativeWorld.flag n dst src) (.of .nat 0)) stA.pending none := by
      have hf := Fire.bump (l := L) (s := stM1) (k11Lane r e ⟨src.val, by omega⟩)
        ⟨.word (NativeWorld.flag n dst src), .set, 0, .atomic .sys .relaxed⟩ 0 (fun h => by cases h)
      simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, stM1, stA, k11RecvSetEm, r] using hf
    have st2 := step_fire_pair (l := L) (s := stA) (a := k11Lane r e lane) (by dsimp [stA]; rw [Function.update_self]) (by simp [k11RecvWaitEm, r, hlane_eq]) (by simp [k11RecvSetEm, r, hlane_eq])
      (fun _ _ _ hm => by simp [k11RecvWaitEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseWorldBarrier, launch]))
      (fun _ _ _ hm => by simp [k11RecvWaitEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invA (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.1 _ _ _))
      (wbInv_not_pendingFence invA _) hf1
      (fun _ _ _ hm => by simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl (by simp [L, eraseWorldBarrier, launch]))
      (fun _ _ _ hm => by simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invM1 (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.1 _ _ _))
      (wbInv_not_pendingFence invM1 _) hf2
    set stB : Config Nat := {
      mem := w.put st.mem (NativeWorld.flag n dst src) (.of .nat 0)
      history := (stA.history ++ [.issued (k11Lane r e lane) (k11RecvWaitEm n dst src e)]) ++ [.issued (k11Lane r e lane) (k11RecvSetEm n dst src e)]
      pending := stA.pending
      pc := Function.update stA.pc (k11Lane r e lane) (some (.ready 3)) }
    have invB : WBInv stB := wbInv_issued invM1
      (wb_occOk_of_emKind (.k11RecvSet n dst src e (by rw [hlane_eq]) rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h))
      (fun _ h => by simp [k11RecvSetEm] at h) (fun _ h => by simp [k11RecvSetEm] at h)
    exact ⟨[.agent (k11Lane r e lane), .agent (k11Lane r e lane)], stB, .cons st1 (.cons st2 (.nil _)), invB, rfl,
      ⟨[.segment (k11Lane r e lane) ∅ ∅, .issued (k11Lane r e lane) (k11RecvWaitEm n dst src e), .issued (k11Lane r e lane) (k11RecvSetEm n dst src e)],
        by simp [stB, stA, List.append_assoc]⟩,
      by funext a; by_cases h : a = k11Lane r e lane <;> simp [stB, stA, h, r],
      by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl,
      fun p hp => by change (w.put _ _ _).cell p = _; exact w.read_other _ _ _ _ hp⟩
  -- Helper: run mainHost (rankAt n d) acq k11Done (pcS + 1 -> pcS + 2)
  have stepMainDone : ∀ (d : Fin 2) (st : Config Nat), WBInv st →
      st.pc (mainHost (rankAt n d)) = some (.ready (pcS + 1)) →
      (st.mem.cell (k11Done (rankAt n d) e)).readAs .nat = some 128 →
      ∃ cs1 st1, Run L st cs1 st1 ∧ WBInv st1 ∧ st1.mem = st.mem ∧ st1.pending = st.pending ∧
        (∃ ex, st1.history = st.history ++ ex) ∧
        st1.pc = Function.update st.pc (mainHost (rankAt n d)) (some (.ready (pcS + 2))) := by
    intro d st invSt hpcSt hdnSt
    let r := rankAt n d
    have hro : roleOf (mainHost r) = some (.main r) := roleOf_agentOf (.main r)
    have hseg : (L.program (mainHost r)).segment (pcS + 1) = idleSeg (mainHost r) := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
      fin_cases e <;> simp [launch, hro, pcS, roleSeg, agentOf]
    have hnext : (L.program (mainHost r)).next (pcS + 1) st.mem =
        .emitGroup (acqEm (mainHost r) (k11Done r e) 128) [] (fun _ => pcS + 2) := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]
      fin_cases e <;> simp [launch, hro, pcS, roleGroups]
    have st1 := step_idle_emit hpcSt hseg hnext
    set stA : Config Nat := { st with
      history := st.history ++ [.segment (mainHost r) ∅ ∅]
      pc := Function.update st.pc (mainHost r) (some (.waiting (acqEm (mainHost r) (k11Done r e) 128) [] (fun _ => pcS + 2))) }
    have invA : WBInv stA := wbInv_segment invSt _ ∅ ∅
    have hf : Fire L stA.toMachine (acqEm (mainHost r) (k11Done r e) 128) stA.mem stA.pending (some (.of .nat 128)) :=
      .wait _ _ _ _ _ 128 hdnSt (Nat.le_refl 128)
    have st2 := step_fire_single (l := L) (s := stA) (a := mainHost r) (by dsimp [stA]; rw [Function.update_self]) rfl
      (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
      (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst invA (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.1 r e))
      (wbInv_not_pendingFence invA _) hf
    set stB : Config Nat := {
      mem := stA.mem
      history := stA.history ++ [.issued (mainHost r) (acqEm (mainHost r) (k11Done r e) 128)]
      pending := stA.pending
      pc := Function.update stA.pc (mainHost r) (some (.ready (pcS + 2))) }
    have invB : WBInv stB := wbInv_issued invA (wbOccOk_acqEm _ _ _)
      (fun _ h => by simp [acqEm] at h) (fun _ h => by simp [acqEm] at h)
    exact ⟨[.agent (mainHost r), .agent (mainHost r)], stB, .cons st1 (.cons st2 (.nil _)), invB, rfl, rfl,
      ⟨[.segment (mainHost r) ∅ ∅, .issued (mainHost r) (acqEm (mainHost r) (k11Done r e) 128)],
        by simp [stB, stA, List.append_assoc]⟩,
      by funext a; by_cases h : a = mainHost r <;> simp [stB, stA, h, r]⟩
  -- Execute the round sequentially:
  -- 1. mainHost r0 & r1 scatter + rel k11Start
  obtain ⟨c1, s1, r1_, inv1, hp1, ⟨ex1, hh1⟩, hpc1, hks0_1, hsc0_1, hfr1⟩ :=
    stepMainStart 0 s hinv (hmain 0) (hstart0 0) (hin 0)
  have hmain_ne : mainHost r1 ≠ mainHost r0 := by fin_cases n <;> decide
  have hks1_ne : k11Start r1 e ≠ k11Start r0 e := by fin_cases n <;> fin_cases e <;> decide
  have hks1_sc : ∀ dst : Fin 2, k11Start r1 e ≠ SerialCopy.scatter (rankAt n dst) (target r0 e) 0 := by
    intro dst; fin_cases n <;> fin_cases e <;> fin_cases dst <;> decide
  obtain ⟨c2, s2, r2_, inv2, hp2, ⟨ex2, hh2⟩, hpc2, hks1_2, hsc1_2, hfr2⟩ :=
    stepMainStart 1 s1 inv1
      (by rw [hpc1, Function.update_of_ne hmain_ne]; exact hmain 1)
      (by rw [hfr1 _ hks1_ne hks1_sc]; exact hstart0 1)
      (fun k => by
        rw [hfr1 _ (by fin_cases n <;> fin_cases e <;> fin_cases k <;> decide)
          (fun dst => by fin_cases n <;> fin_cases e <;> fin_cases k <;> fin_cases dst <;> decide)]
        exact hin 1 k)
  -- 2. k11 start on r0 and r1
  have hks0_2 : (s2.mem.cell (k11Start r0 e)).readAs .nat = some 1 := by
    rw [hfr2 _ hks1_ne.symm (fun dst => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> decide)]
    exact hks0_1
  obtain ⟨c3, s3, r3_, inv3, hm3, hp3, ⟨ex3, hh3⟩, hpc3In, hpc3Out⟩ :=
    wb_run_k11_start tma w r0 e s2 inv2
      (fun t => by rw [hpc2, Function.update_of_ne (by intro h; cases h), hpc1, Function.update_of_ne (by intro h; cases h)]; exact hk11 0 t)
      hks0_2
  obtain ⟨c4, s4, r4_, inv4, hm4, hp4, ⟨ex4, hh4⟩, hpc4In, hpc4Out⟩ :=
    wb_run_k11_start tma w r1 e s3 inv3
      (fun t => by
        rw [hpc3Out _ (fun t' h => by have := (Agent.thread.inj h).1; fin_cases n <;> simp [r0, r1, k11Cta, rankAt] at this)]
        rw [hpc2, Function.update_of_ne (by intro h; cases h), hpc1, Function.update_of_ne (by intro h; cases h)]; exact hk11 1 t)
      (hm3 ▸ hks1_2)
  have hfl_s4 : ∀ dst src : Fin 2, (s4.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 0 := by
    intro dst src; rw [hm4, hm3]
    rw [hfr2 _ (by fin_cases n <;> fin_cases e <;> fin_cases dst <;> fin_cases src <;> decide)
      (fun d' => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> fin_cases src <;> fin_cases d' <;> decide)]
    rw [hfr1 _ (by fin_cases n <;> fin_cases e <;> fin_cases dst <;> fin_cases src <;> decide)
      (fun d' => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> fin_cases src <;> fin_cases d' <;> decide)]
    exact hflags dst src
  -- 3. Active send on (0,0), (0,1), (1,0), (1,1)
  have hlane_ne : ∀ (d1 d2 : Fin 2) (t1 t2 : Fin 128), (d1 ≠ d2 ∨ t1 ≠ t2) →
      k11Lane (rankAt n d1) e t1 ≠ k11Lane (rankAt n d2) e t2 := by
    intro d1 d2 t1 t2 hne hEq
    have h1 := (Agent.thread.inj hEq).1
    have h2 := (Agent.thread.inj hEq).2.2
    rcases hne with hd | ht
    · apply hd; fin_cases n <;> fin_cases d1 <;> fin_cases d2 <;> simp [k11Cta, rankAt] at h1 ⊢
    · exact ht (Fin.ext h2)
  have hpc4_r0 : ∀ t : Fin 128, s4.pc (k11Lane r0 e t) = some (.ready 1) := fun t => by
    rw [hpc4Out _ (fun t' => hlane_ne 0 1 t t' (Or.inl (by decide)))]; exact hpc3In t
  obtain ⟨c5a, s5a, r5a, inv5a, hp5a, ⟨ex5a, hh5a⟩, hpc5a, hfl00_1, hfr5a⟩ :=
    stepK11Send 0 0 0 rfl s4 inv4 (hpc4_r0 0) (hfl_s4 0 0)
  obtain ⟨c5b, s5b, r5b, inv5b, hp5b, ⟨ex5b, hh5b⟩, hpc5b, hfl10_1, hfr5b⟩ :=
    stepK11Send 0 1 1 rfl s5a inv5a (by rw [hpc5a, Function.update_of_ne (hlane_ne 0 0 1 0 (Or.inr (by decide)))]; exact hpc4_r0 1)
      (by rw [hfr5a _ (by fin_cases n <;> decide)]; exact hfl_s4 1 0)
  obtain ⟨c5c, s5c, r5c, inv5c, hp5c, ⟨ex5c, hh5c⟩, hpc5c, hfl01_1, hfr5c⟩ :=
    stepK11Send 1 0 0 rfl s5b inv5b
      (by rw [hpc5b, Function.update_of_ne (hlane_ne 1 0 0 1 (Or.inl (by decide))), hpc5a, Function.update_of_ne (hlane_ne 1 0 0 0 (Or.inl (by decide)))]; exact hpc4In 0)
      (by rw [hfr5b _ (by fin_cases n <;> decide), hfr5a _ (by fin_cases n <;> decide)]; exact hfl_s4 0 1)
  obtain ⟨c5d, s5d, r5d, inv5d, hp5d, ⟨ex5d, hh5d⟩, hpc5d, hfl11_1, hfr5d⟩ :=
    stepK11Send 1 1 1 rfl s5c inv5c
      (by rw [hpc5c, Function.update_of_ne (hlane_ne 1 1 1 0 (Or.inr (by decide))), hpc5b, Function.update_of_ne (hlane_ne 1 0 1 1 (Or.inl (by decide))), hpc5a, Function.update_of_ne (hlane_ne 1 0 1 0 (Or.inl (by decide)))]; exact hpc4In 1)
      (by rw [hfr5c _ (by fin_cases n <;> decide), hfr5b _ (by fin_cases n <;> decide), hfr5a _ (by fin_cases n <;> decide)]; exact hfl_s4 1 1)
  -- 4. Active recv on (0,0), (0,1), (1,0), (1,1) — resets all 4 flags to 0!
  obtain ⟨c6a, s6a, r6a, inv6a, hp6a, ⟨ex6a, hh6a⟩, hpc6a, hfl00_0, hfr6a⟩ :=
    stepK11Recv 0 0 0 rfl s5d inv5d
      (by rw [hpc5d, Function.update_of_ne (hlane_ne 0 1 0 1 (Or.inl (by decide))), hpc5c, Function.update_of_ne (hlane_ne 0 1 0 0 (Or.inl (by decide))), hpc5b, Function.update_of_ne (hlane_ne 0 0 0 1 (Or.inr (by decide))), hpc5a, Function.update_self])
      (by rw [hfr5d _ (by fin_cases n <;> decide), hfr5c _ (by fin_cases n <;> decide), hfr5b _ (by fin_cases n <;> decide)]; exact hfl00_1)
  obtain ⟨c6b, s6b, r6b, inv6b, hp6b, ⟨ex6b, hh6b⟩, hpc6b, hfl01_0, hfr6b⟩ :=
    stepK11Recv 0 1 1 rfl s6a inv6a
      (by rw [hpc6a, Function.update_of_ne (hlane_ne 0 0 1 0 (Or.inr (by decide))), hpc5d, Function.update_of_ne (hlane_ne 0 1 1 1 (Or.inl (by decide))), hpc5c, Function.update_of_ne (hlane_ne 0 1 1 0 (Or.inl (by decide))), hpc5b, Function.update_self])
      (by rw [hfr6a _ (by fin_cases n <;> decide), hfr5d _ (by fin_cases n <;> decide)]; exact hfl01_1)
  obtain ⟨c6c, s6c, r6c, inv6c, hp6c, ⟨ex6c, hh6c⟩, hpc6c, hfl10_0, hfr6c⟩ :=
    stepK11Recv 1 0 0 rfl s6b inv6b
      (by rw [hpc6b, Function.update_of_ne (hlane_ne 1 0 0 1 (Or.inl (by decide))), hpc6a, Function.update_of_ne (hlane_ne 1 0 0 0 (Or.inl (by decide))), hpc5d, Function.update_of_ne (hlane_ne 1 1 0 1 (Or.inr (by decide))), hpc5c, Function.update_self])
      (by rw [hfr6b _ (by fin_cases n <;> decide), hfr6a _ (by fin_cases n <;> decide), hfr5d _ (by fin_cases n <;> decide), hfr5c _ (by fin_cases n <;> decide)]; exact hfl10_1)
  obtain ⟨c6d, s6d, r6d, inv6d, hp6d, ⟨ex6d, hh6d⟩, hpc6d, hfl11_0, hfr6d⟩ :=
    stepK11Recv 1 1 1 rfl s6c inv6c
      (by rw [hpc6c, Function.update_of_ne (hlane_ne 1 1 1 0 (Or.inr (by decide))), hpc6b, Function.update_of_ne (hlane_ne 1 0 1 1 (Or.inl (by decide))), hpc6a, Function.update_of_ne (hlane_ne 1 0 1 0 (Or.inl (by decide))), hpc5d, Function.update_self])
      (by rw [hfr6c _ (by fin_cases n <;> decide), hfr6b _ (by fin_cases n <;> decide), hfr6a _ (by fin_cases n <;> decide)]; exact hfl11_1)
  -- Frame lemma for s6d.mem vs s2.mem outside node n's flags
  have hfr6d_s2 : ∀ p, (∀ dst src : Fin 2, p ≠ NativeWorld.flag n dst src) → s6d.mem.cell p = s2.mem.cell p := by
    intro p hnf
    rw [hfr6d _ (hnf 1 1), hfr6c _ (hnf 1 0), hfr6b _ (hnf 0 1), hfr6a _ (hnf 0 0),
        hfr5d _ (hnf 1 1), hfr5c _ (hnf 0 1), hfr5b _ (hnf 1 0), hfr5a _ (hnf 0 0), hm4, hm3]
  -- 5. Finish all 128 lanes of k11 r0 e and k11 r1 e
  obtain ⟨c7, s7, r7_, inv7, hp7, ⟨ex7, hh7⟩, hdn0_7, hfr7, hpc7In, hpc7Out⟩ :=
    wb_run_k11_finish tma w r0 e s6d inv6d
      (fun t => by
        by_cases h0 : t = 0
        · subst h0; rw [hpc6d, Function.update_of_ne (hlane_ne 0 1 0 1 (Or.inl (by decide))), hpc6c, Function.update_of_ne (hlane_ne 0 1 0 0 (Or.inl (by decide))), hpc6b, Function.update_of_ne (hlane_ne 0 0 0 1 (Or.inr (by decide))), hpc6a, Function.update_self]; rfl
        · by_cases h1 : t = 1
          · subst h1; rw [hpc6d, Function.update_of_ne (hlane_ne 0 1 1 1 (Or.inl (by decide))), hpc6c, Function.update_of_ne (hlane_ne 0 1 1 0 (Or.inl (by decide))), hpc6b, Function.update_self]; rfl
          · have hge : ¬ t.val < 2 := by omega
            simp only [hge, if_false]
            rw [hpc6d, Function.update_of_ne (hlane_ne 0 1 t 1 (Or.inl (by decide))), hpc6c, Function.update_of_ne (hlane_ne 0 1 t 0 (Or.inl (by decide))),
                hpc6b, Function.update_of_ne (hlane_ne 0 0 t 1 (Or.inr h1)), hpc6a, Function.update_of_ne (hlane_ne 0 0 t 0 (Or.inr h0)),
                hpc5d, Function.update_of_ne (hlane_ne 0 1 t 1 (Or.inl (by decide))), hpc5c, Function.update_of_ne (hlane_ne 0 1 t 0 (Or.inl (by decide))),
                hpc5b, Function.update_of_ne (hlane_ne 0 0 t 1 (Or.inr h1)), hpc5a, Function.update_of_ne (hlane_ne 0 0 t 0 (Or.inr h0))]
            exact hpc4_r0 t)
      (by rw [hfr6d_s2 _ (fun dst src => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> fin_cases src <;> decide),
              hfr2 _ (by fin_cases n <;> fin_cases e <;> decide) (fun dst => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> decide),
              hfr1 _ (by fin_cases n <;> fin_cases e <;> decide) (fun dst => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> decide)]
          exact hdone0 0)
  obtain ⟨c8, s8, r8_, inv8, hp8, ⟨ex8, hh8⟩, hdn1_8, hfr8, hpc8In, hpc8Out⟩ :=
    wb_run_k11_finish tma w r1 e s7 inv7
      (fun t => by
        rw [hpc7Out _ (fun t' => hlane_ne 1 0 t t' (Or.inl (by decide)))]
        by_cases h0 : t = 0
        · subst h0; rw [hpc6d, Function.update_of_ne (hlane_ne 1 1 0 1 (Or.inr (by decide))), hpc6c, Function.update_self]; rfl
        · by_cases h1 : t = 1
          · subst h1; rw [hpc6d, Function.update_self]; rfl
          · have hge : ¬ t.val < 2 := by omega
            simp only [hge, if_false]
            rw [hpc6d, Function.update_of_ne (hlane_ne 1 1 t 1 (Or.inr h1)), hpc6c, Function.update_of_ne (hlane_ne 1 1 t 0 (Or.inr h0)),
                hpc6b, Function.update_of_ne (hlane_ne 1 0 t 1 (Or.inl (by decide))), hpc6a, Function.update_of_ne (hlane_ne 1 0 t 0 (Or.inl (by decide))),
                hpc5d, Function.update_of_ne (hlane_ne 1 1 t 1 (Or.inr h1)), hpc5c, Function.update_of_ne (hlane_ne 1 1 t 0 (Or.inr h0)),
                hpc5b, Function.update_of_ne (hlane_ne 1 0 t 1 (Or.inl (by decide))), hpc5a, Function.update_of_ne (hlane_ne 1 0 t 0 (Or.inl (by decide)))]
            exact hpc4In t)
      (by rw [hfr7 _ (by fin_cases n <;> fin_cases e <;> decide),
              hfr6d_s2 _ (fun dst src => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> fin_cases src <;> decide),
              hfr2 _ (by fin_cases n <;> fin_cases e <;> decide) (fun dst => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> decide),
              hfr1 _ (by fin_cases n <;> fin_cases e <;> decide) (fun dst => by fin_cases n <;> fin_cases e <;> fin_cases dst <;> decide)]
          exact hdone0 1)
  -- 6. mainHost r0 & r1 acq k11Done
  have hpc8_main : ∀ d : Fin 2, s8.pc (mainHost (rankAt n d)) = some (.ready (pcS + 1)) := by
    intro d
    rw [hpc8Out _ (fun _ h => by cases h), hpc7Out _ (fun _ h => by cases h),
        hpc6d, Function.update_of_ne (by intro h; cases h), hpc6c, Function.update_of_ne (by intro h; cases h),
        hpc6b, Function.update_of_ne (by intro h; cases h), hpc6a, Function.update_of_ne (by intro h; cases h),
        hpc5d, Function.update_of_ne (by intro h; cases h), hpc5c, Function.update_of_ne (by intro h; cases h),
        hpc5b, Function.update_of_ne (by intro h; cases h), hpc5a, Function.update_of_ne (by intro h; cases h),
        hpc4Out _ (fun _ h => by cases h), hpc3Out _ (fun _ h => by cases h)]
    fin_cases d
    · change s2.pc (mainHost r0) = _; rw [hpc2, Function.update_of_ne hmain_ne.symm, hpc1, Function.update_self]
    · change s2.pc (mainHost r1) = _; rw [hpc2, Function.update_self]
  have hdn0_8 : (s8.mem.cell (k11Done r0 e)).readAs .nat = some 128 := by
    rw [hfr8 _ (by fin_cases n <;> fin_cases e <;> decide)]; exact hdn0_7
  obtain ⟨c9, s9, r9_, inv9, hm9, hp9, ⟨ex9, hh9⟩, hpc9⟩ := stepMainDone 0 s8 inv8 (hpc8_main 0) hdn0_8
  obtain ⟨c10, s10, r10_, inv10, hm10, hp10, ⟨ex10, hh10⟩, hpc10⟩ :=
    stepMainDone 1 s9 inv9 (by rw [hpc9, Function.update_of_ne hmain_ne]; exact hpc8_main 1) (hm9 ▸ hdn1_8)
  have hrun := append_run r1_ (append_run r2_ (append_run r3_ (append_run r4_
    (append_run r5a (append_run r5b (append_run r5c (append_run r5d
    (append_run r6a (append_run r6b (append_run r6c (append_run r6d
    (append_run r7_ (append_run r8_ (append_run r9_ r10_))))))))))))))
  refine ⟨_, s10, hrun, inv10,
    hp10.trans (hp9.trans (hp8.trans (hp7.trans (hp6d.trans (hp6c.trans (hp6b.trans (hp6a.trans
      (hp5d.trans (hp5c.trans (hp5b.trans (hp5a.trans (hp4.trans (hp3.trans (hp2.trans hp1)))))))))))))),
    ⟨ex1 ++ ex2 ++ ex3 ++ ex4 ++ ex5a ++ ex5b ++ ex5c ++ ex5d ++ ex6a ++ ex6b ++ ex6c ++ ex6d ++ ex7 ++ ex8 ++ ex9 ++ ex10,
      by simp [hh10, hh9, hh8, hh7, hh6d, hh6c, hh6b, hh6a, hh5d, hh5c, hh5b, hh5a, hh4, hh3, hh2, hh1, List.append_assoc]⟩,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro d; fin_cases d
    · change s10.pc (mainHost r0) = _; rw [hpc10, Function.update_of_ne hmain_ne.symm, hpc9, Function.update_self]; fin_cases e <;> rfl
    · change s10.pc (mainHost r1) = _; rw [hpc10, Function.update_self]; fin_cases e <;> rfl
  · intro d t; fin_cases d
    · change s10.pc (k11Lane r0 e t) = _; rw [hpc10, Function.update_of_ne (by intro h; cases h), hpc9, Function.update_of_ne (by intro h; cases h),
          hpc8Out _ (fun t' => hlane_ne 0 1 t t' (Or.inl (by decide)))]; exact hpc7In t
    · change s10.pc (k11Lane r1 e t) = _; rw [hpc10, Function.update_of_ne (by intro h; cases h), hpc9, Function.update_of_ne (by intro h; cases h)]; exact hpc8In t
  · intro a hnm hnk
    rw [hpc10, Function.update_of_ne (hnm 1), hpc9, Function.update_of_ne (hnm 0),
        hpc8Out _ (hnk 1), hpc7Out _ (hnk 0),
        hpc6d, Function.update_of_ne (hnk 1 1), hpc6c, Function.update_of_ne (hnk 1 0),
        hpc6b, Function.update_of_ne (hnk 0 1), hpc6a, Function.update_of_ne (hnk 0 0),
        hpc5d, Function.update_of_ne (hnk 1 1), hpc5c, Function.update_of_ne (hnk 1 0),
        hpc5b, Function.update_of_ne (hnk 0 1), hpc5a, Function.update_of_ne (hnk 0 0),
        hpc4Out _ (hnk 1), hpc3Out _ (hnk 0), hpc2, Function.update_of_ne (hnm 1), hpc1, Function.update_of_ne (hnm 0)]
  · intro d src
    have htar : target (rankAt n d) e = target (rankAt n src) e := by
      simp [target, node_rankAt]
    rw [hm10, hm9, hfr8 _ (by addr_ne), hfr7 _ (by addr_ne), hfr6d_s2 _ (fun _ _ => by addr_ne)]
    fin_cases src
    · rw [htar, hfr2 _ (by addr_ne) (fun dst' => by
        intro hEq; have hoff := congrArg Addr.offset hEq; simp [SerialCopy.scatter] at hoff; omega)]
      exact hsc0_1 d
    · rw [htar]; exact hsc1_2 d
  · intro dst src
    rw [hm10, hm9, hfr8 _ (by addr_ne), hfr7 _ (by addr_ne)]
    fin_cases dst <;> fin_cases src
    · rw [hfr6d _ (by addr_ne), hfr6c _ (by addr_ne), hfr6b _ (by addr_ne)]; exact hfl00_0
    · rw [hfr6d _ (by addr_ne), hfr6c _ (by addr_ne)]; exact hfl01_0
    · rw [hfr6d _ (by addr_ne)]; exact hfl10_0
    · exact hfl11_0
  · intro d; fin_cases d
    · rw [hm10, hm9]; exact hdn0_8
    · rw [hm10, hm9]; exact hdn1_8
  · intro p hsc hfl hks hdn
    have htar0 : ∀ dst : Fin 2, target (rankAt n 0) e = target (rankAt n dst) e := fun dst => by simp [target, node_rankAt]
    have htar1 : ∀ dst : Fin 2, target (rankAt n 1) e = target (rankAt n dst) e := fun dst => by simp [target, node_rankAt]
    rw [hm10, hm9, hfr8 _ (hdn 1), hfr7 _ (hdn 0), hfr6d_s2 _ hfl,
        hfr2 _ (hks 1) (fun dst => by rw [htar1 dst]; exact hsc dst 1),
        hfr1 _ (hks 0) (fun dst => by rw [htar0 dst]; exact hsc dst 0)]

/-- Helper: finish `mainHost r` from `ready 4` to `none` in `eraseWorldBarrier`. -/
private theorem wb_finish_main (tma : Bool) (w : CellWrites) (r : Fin 4)
    (s : Config Nat) (hinv : WBInv s) (hpc : s.pc (mainHost r) = some (.ready 4)) :
    ∃ cs s', Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.mem = s.mem ∧ s'.pending = s.pending ∧ (∃ extra, s'.history = s.history ++ extra) ∧
      s'.pc = Function.update s.pc (mainHost r) none := by
  let L := eraseWorldBarrier tma w
  have hro : roleOf (mainHost r) = some (.main r) := roleOf_agentOf (.main r)
  have hseg : (L.program (mainHost r)).segment 4 = idleSeg (mainHost r) := by
    rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf]
  have hnext : (L.program (mainHost r)).next 4 s.mem = .finish := by
    rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleGroups]
  have st := step_idle_finish hpc hseg hnext
  exact ⟨[.agent (mainHost r)], _, .cons st (.nil _), wbInv_segment hinv _ ∅ ∅, rfl, rfl, ⟨_, rfl⟩, rfl⟩

/-- Runner 2: run `reduceStream r` (all the way to `none`) and `issuer r` (`pc = 0..2`,
issuing `transfer r` with captured payload `expected x r 0` and leaving `issuer r` at `ready 3`). -/
private theorem wb_run_rank_reduce_and_put (tma : Bool) (x : Inputs) (w : CellWrites) (r : Fin 4)
    (s : Config Nat) (hinv : WBInv s)
    (hredPC : s.pc (reduceStream r) = some (.ready 0))
    (hissPC : s.pc (WorldBarrier.issuer r) = some (.ready 0))
    (hfresh : transfer r ∉ s.pending.map Outstanding.transfer)
    (hdn0 : (s.mem.cell (k11Done r 0)).readAs .nat = some 128)
    (hdn1 : (s.mem.cell (k11Done r 1)).readAs .nat = some 128)
    (hk12s : (s.mem.cell (k12Start r)).readAs .nat = some 0)
    (hk12i : (s.mem.cell (k12Issued r)).readAs .nat = some 0)
    (hrd : (s.mem.cell (redDone r)).readAs .nat = some 0)
    (hsc : ∀ (c src : Fin 2), s.mem.cell (SerialCopy.scatter r c src) =
        bf16Payload (x (rankAt (node r) src) (rankAt c (localRank r)))) :
    ∃ (cs : Schedule) (s' : Config Nat) (o : Outstanding), Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.pending = o :: s.pending ∧ o.transfer = transfer r ∧ o.owner = WorldBarrier.issuer r ∧
      o.values = some [bf16Payload (expected x r 0)] ∧
      (∃ extra, s'.history = s.history ++ extra) ∧
      s'.pc = Function.update (Function.update s.pc (reduceStream r) none) (WorldBarrier.issuer r) (some (.ready 3)) ∧
      s'.mem.cell (ownSlot r) = bf16Payload (expected x r 1) ∧
      (s'.mem.cell (redDone r)).readAs .nat = some 1 ∧
      (∀ p, (∀ c : Fin 2, p ≠ partialSlot r c) → p ≠ ownSlot r →
            p ≠ k12Start r → p ≠ k12Issued r → p ≠ redDone r → s'.mem.cell p = s.mem.cell p) := by
  let L := eraseWorldBarrier tma w
  have hroR : roleOf (reduceStream r) = some (.reduce r) := roleOf_agentOf (.reduce r)
  have hroI : roleOf (WorldBarrier.issuer r) = some (.issuer r) := roleOf_agentOf (.issuer r)
  have hneRI : WorldBarrier.issuer r ≠ reduceStream r := by intro h; cases h
  -- reduceStream r pc = 0: acq k11Done r 0
  have st_r0 := step_idle_emit (l := L) (h := acqEm (reduceStream r) (k11Done r 0) 128) (t := []) (next := 1) hredPC
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleGroups])
  set s1a : Config Nat := { s with
    history := s.history ++ [.segment (reduceStream r) ∅ ∅]
    pc := Function.update s.pc (reduceStream r) (some (.waiting (acqEm (reduceStream r) (k11Done r 0) 128) [] (fun _ => 1))) }
  have inv1a : WBInv s1a := wbInv_segment hinv _ ∅ ∅
  have hf_r0 : Fire L s1a.toMachine (acqEm (reduceStream r) (k11Done r 0) 128) s1a.mem s1a.pending (some (.of .nat 128)) :=
    .wait _ _ _ _ _ 128 hdn0 (Nat.le_refl 128)
  have st_r1 := step_fire_single (l := L) (s := s1a) (a := reduceStream r) (by dsimp [s1a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv1a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.1 r 0))
    (wbInv_not_pendingFence inv1a _) hf_r0
  set s1 : Config Nat := {
    mem := s.mem
    history := s1a.history ++ [.issued (reduceStream r) (acqEm (reduceStream r) (k11Done r 0) 128)]
    pending := s.pending
    pc := Function.update s1a.pc (reduceStream r) (some (.ready 1)) }
  have inv1 : WBInv s1 := wbInv_issued inv1a (wbOccOk_acqEm _ _ _)
    (fun _ h => by simp [acqEm] at h) (fun _ h => by simp [acqEm] at h)
  -- reduceStream r pc = 1: localReduceSeg tma r 0 + rel k12Start r
  let m2 := s.mem.putCell (partialSlot r (target r 0)) (bf16Payload (expected x r 0))
  have hrun_lr0 : (localReduceSeg tma r 0).run s1.mem = some m2 := by
    have h0 := hsc (target r 0) 0
    have h1 := hsc (target r 0) 1
    change Option.map (fun v => s.mem.putCell (partialSlot r (target r 0)) (bf16Payload v))
      (localWordFrom tma r 0 (s.mem.cell (SerialCopy.scatter r (target r 0) 0)) (s.mem.cell (SerialCopy.scatter r (target r 0) 1))) = _
    rw [h0, h1, localWordFrom_expected tma x r 0]
    rfl
  have st_r2 : step L s1 (.agent (reduceStream r)) { s1 with
      mem := m2
      history := s1.history ++ [.segment (reduceStream r) (localReduceReads r 0) (localReduceWrites r 0)]
      pc := Function.update s1.pc (reduceStream r) (some (.waiting (relEm (reduceStream r) (k12Start r)) [] (fun _ => 2))) } := by
    have hseg : (L.program (reduceStream r)).segment 1 = localReduceSeg tma r 0 := by
      rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleSeg]
    have hnext : (L.program (reduceStream r)).next 1 s1.mem = .emitGroup (relEm (reduceStream r) (k12Start r)) [] (fun _ => 2) := by
      rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleGroups]
    have st' := step.segment (l := L) (s := s1) (a := reduceStream r) (pc := 1) (seg := localReduceSeg tma r 0) (mem := m2)
      (by simp [s1]) hseg.symm rfl
      (by intro p hp; simp [localReduceSeg, localReduceReads, localReduceWrites] at hp
          rcases hp with rfl | rfl | rfl
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv1 (fun q => (wb_nonDst_addr_ne q).2.2.1 _ _)⟩
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv1 (fun q => (wb_nonDst_addr_ne q).2.1 _ _ _)⟩
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv1 (fun q => (wb_nonDst_addr_ne q).2.1 _ _ _)⟩)
      hrun_lr0
    simpa [hnext, Next.cursor, localReduceSeg] using st'
  set s2a : Config Nat := { s1 with
    mem := m2
    history := s1.history ++ [.segment (reduceStream r) (localReduceReads r 0) (localReduceWrites r 0)]
    pc := Function.update s1.pc (reduceStream r) (some (.waiting (relEm (reduceStream r) (k12Start r)) [] (fun _ => 2))) }
  have inv2a : WBInv s2a := wbInv_segment inv1 _ _ _
  have hk12s_m2 : (m2.cell (k12Start r)).readAs .nat = some 0 := by
    have hne : k12Start r ≠ partialSlot r (target r 0) := by fin_cases r <;> decide
    simpa [m2, DistState.cell_putCell_ne _ hne] using hk12s
  have hf_r2 : Fire L s2a.toMachine (relEm (reduceStream r) (k12Start r)) (w.put m2 (k12Start r) (.of .nat 1)) s2a.pending (some (.of .nat 0)) := by
    have hf := Fire.bump (l := L) (s := s2a.toMachine) (reduceStream r) ⟨.word (k12Start r), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => hk12s_m2)
    simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, s2a] using hf
  have st_r3 := step_fire_single (l := L) (s := s2a) (a := reduceStream r) (by dsimp [s2a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv2a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.1 r))
    (wbInv_not_pendingFence inv2a _) hf_r2
  set s2 : Config Nat := {
    mem := w.put m2 (k12Start r) (.of .nat 1)
    history := s2a.history ++ [.issued (reduceStream r) (relEm (reduceStream r) (k12Start r))]
    pending := s2a.pending
    pc := Function.update s2a.pc (reduceStream r) (some (.ready 2)) }
  have inv2 : WBInv s2 := wbInv_issued inv2a (wbOccOk_relEm _ _)
    (fun _ h => by simp [relEm] at h) (fun _ h => by simp [relEm] at h)
  -- issuer r pc = 0: acq k12Start r
  have hiss2 : s2.pc (WorldBarrier.issuer r) = some (.ready 0) := by
    simp only [s2, s2a, s1, s1a, Function.update_of_ne hneRI]; exact hissPC
  have st_i0 := step_idle_emit (l := L) (h := acqEm (WorldBarrier.issuer r) (k12Start r) 1) (t := []) (next := 1) hiss2
    (by rw [wb_prog_eq_nonProxy hroI (fun _ h => by cases h)]; simp [launch, hroI, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hroI (fun _ h => by cases h)]; simp [launch, hroI, roleGroups])
  set s3a : Config Nat := { s2 with
    history := s2.history ++ [.segment (WorldBarrier.issuer r) ∅ ∅]
    pc := Function.update s2.pc (WorldBarrier.issuer r) (some (.waiting (acqEm (WorldBarrier.issuer r) (k12Start r) 1) [] (fun _ => 1))) }
  have inv3a : WBInv s3a := wbInv_segment inv2 _ ∅ ∅
  have hf_i0 : Fire L s3a.toMachine (acqEm (WorldBarrier.issuer r) (k12Start r) 1) s3a.mem s3a.pending (some (.of .nat 1)) :=
    .wait _ _ _ _ _ 1 (by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl) (Nat.le_refl 1)
  have st_i1 := step_fire_single (l := L) (s := s3a) (a := WorldBarrier.issuer r) (by dsimp [s3a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv3a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.1 r))
    (wbInv_not_pendingFence inv3a _) hf_i0
  set s3 : Config Nat := {
    mem := s2.mem
    history := s3a.history ++ [.issued (WorldBarrier.issuer r) (acqEm (WorldBarrier.issuer r) (k12Start r) 1)]
    pending := s2.pending
    pc := Function.update s3a.pc (WorldBarrier.issuer r) (some (.ready 1)) }
  have inv3 : WBInv s3 := wbInv_issued inv3a (wbOccOk_acqEm _ _ _)
    (fun _ h => by simp [acqEm] at h) (fun _ h => by simp [acqEm] at h)
  -- issuer r pc = 1: initiate (transfer r)
  have st_i2 := step_idle_emit (l := L) (s := s3) (h := ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩) (t := []) (next := 2) (by dsimp [s3]; rw [Function.update_self])
    (by rw [wb_prog_eq_nonProxy hroI (fun _ h => by cases h)]; simp [launch, hroI, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hroI (fun _ h => by cases h)]; simp [launch, hroI, roleGroups])
  set s4a : Config Nat := { s3 with
    history := s3.history ++ [.segment (WorldBarrier.issuer r) ∅ ∅]
    pc := Function.update s3.pc (WorldBarrier.issuer r) (some (.waiting ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩ [] (fun _ => 2))) }
  have inv4a : WBInv s4a := wbInv_segment inv3 _ ∅ ∅
  have hsrc_eq : srcOf r = partialSlot r (target r 0) := by fin_cases r <;> rfl
  have hsrc_val : s4a.mem.cell (srcOf r) = bf16Payload (expected x r 0) := by
    change (w.put m2 (k12Start r) (.of .nat 1)).cell (srcOf r) = _
    rw [hsrc_eq, w.read_other _ _ _ _ (by fin_cases r <;> decide)]
    simp [m2, DistState.putCell]
  let oR : Outstanding := ⟨WorldBarrier.issuer r, transfer r, s4a.history.length, some [bf16Payload (expected x r 0)]⟩
  have hf_i2 : Fire L s4a.toMachine ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩ s4a.mem (oR :: s4a.pending) none := by
    have hf := Fire.initiate (l := L) (s := s4a.toMachine) (WorldBarrier.issuer r) (transfer r) (by simp [transfer_src, transfer_dst])
    simpa [oR, transfer_nbi, transfer_src, hsrc_val] using hf
  have st_i3 := step_fire_single (l := L) (s := s4a) (a := WorldBarrier.issuer r) (by dsimp [s4a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [Event.accesses, transfer_nbi, transfer_src] at hm; obtain ⟨_, rfl, _⟩ := hm; rw [hsrc_eq]; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [Event.accesses, transfer_nbi, transfer_src] at hm; obtain ⟨_, rfl, _⟩ := hm; rw [hsrc_eq]; exact wbInv_not_inFlight_nonDst inv4a (fun q => (wb_nonDst_addr_ne q).2.2.1 _ _))
    (wbInv_not_pendingFence inv4a _) hf_i2
  set s4 : Config Nat := {
    mem := s4a.mem
    history := s4a.history ++ [.issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩]
    pending := oR :: s4a.pending
    pc := Function.update s4a.pc (WorldBarrier.issuer r) (some (.ready 2)) }
  have inv4 : WBInv s4 := wbInv_initiate inv4a rfl hfresh
  -- issuer r pc = 2: rel k12Issued r
  have st_i4 := step_idle_emit (l := L) (s := s4) (a := WorldBarrier.issuer r) (pc := 2) (h := relEm (WorldBarrier.issuer r) (k12Issued r)) (t := []) (next := 3) (by dsimp [s4]; rw [Function.update_self])
    (by rw [wb_prog_eq_nonProxy hroI (fun _ h => by cases h)]; simp [launch, hroI, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hroI (fun _ h => by cases h)]; simp [launch, hroI, roleGroups])
  set s5a : Config Nat := { s4 with
    history := s4.history ++ [.segment (WorldBarrier.issuer r) ∅ ∅]
    pc := Function.update s4.pc (WorldBarrier.issuer r) (some (.waiting (relEm (WorldBarrier.issuer r) (k12Issued r)) [] (fun _ => 3))) }
  have inv5a : WBInv s5a := wbInv_segment inv4 _ ∅ ∅
  have hk12i_4 : (s5a.mem.cell (k12Issued r)).readAs .nat = some 0 := by
    change ((w.put m2 (k12Start r) (.of .nat 1)).cell (k12Issued r)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ (by fin_cases r <;> decide)]
    simpa [m2, DistState.cell_putCell_ne _ (by fin_cases r <;> decide : k12Issued r ≠ partialSlot r (target r 0))] using hk12i
  have hf_i4 : Fire L s5a.toMachine (relEm (WorldBarrier.issuer r) (k12Issued r))
      (w.put s4.mem (k12Issued r) (.of .nat 1)) s5a.pending (some (.of .nat 0)) := by
    have hf := Fire.bump (l := L) (s := s5a.toMachine) (WorldBarrier.issuer r) ⟨.word (k12Issued r), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => hk12i_4)
    simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, s5a] using hf
  have st_i5 := step_fire_single (l := L) (s := s5a) (a := WorldBarrier.issuer r) (by dsimp [s5a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv5a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.1 r))
    (wbInv_not_pendingFence inv5a _) hf_i4
  set s5 : Config Nat := {
    mem := w.put s4.mem (k12Issued r) (.of .nat 1)
    history := s5a.history ++ [.issued (WorldBarrier.issuer r) (relEm (WorldBarrier.issuer r) (k12Issued r))]
    pending := s5a.pending
    pc := Function.update s5a.pc (WorldBarrier.issuer r) (some (.ready 3)) }
  have inv5 : WBInv s5 := wbInv_issued inv5a (wbOccOk_relEm _ _)
    (fun _ h => by simp [relEm] at h) (fun _ h => by simp [relEm] at h)
  -- reduceStream r pc = 2: acq k12Issued r
  have hred5 : s5.pc (reduceStream r) = some (.ready 2) := by
    simp [s5, s5a, s4, s4a, s3, s3a, Function.update_of_ne hneRI.symm, s2]
  have st_r4 := step_idle_emit (l := L) (h := acqEm (reduceStream r) (k12Issued r) 1) (t := []) (next := 3) hred5
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleGroups])
  set s6a : Config Nat := { s5 with
    history := s5.history ++ [.segment (reduceStream r) ∅ ∅]
    pc := Function.update s5.pc (reduceStream r) (some (.waiting (acqEm (reduceStream r) (k12Issued r) 1) [] (fun _ => 3))) }
  have inv6a : WBInv s6a := wbInv_segment inv5 _ ∅ ∅
  have hf_r4 : Fire L s6a.toMachine (acqEm (reduceStream r) (k12Issued r) 1) s6a.mem s6a.pending (some (.of .nat 1)) :=
    .wait _ _ _ _ _ 1 (by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl) (Nat.le_refl 1)
  have st_r5 := step_fire_single (l := L) (s := s6a) (a := reduceStream r) (by dsimp [s6a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv6a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.1 r))
    (wbInv_not_pendingFence inv6a _) hf_r4
  set s6 : Config Nat := {
    mem := s5.mem
    history := s6a.history ++ [.issued (reduceStream r) (acqEm (reduceStream r) (k12Issued r) 1)]
    pending := s5.pending
    pc := Function.update s6a.pc (reduceStream r) (some (.ready 3)) }
  have inv6 : WBInv s6 := wbInv_issued inv6a (wbOccOk_acqEm _ _ _)
    (fun _ h => by simp [acqEm] at h) (fun _ h => by simp [acqEm] at h)
  -- reduceStream r pc = 3: acq k11Done r 1
  have st_r6 := step_idle_emit (l := L) (s := s6) (a := reduceStream r) (pc := 3) (h := acqEm (reduceStream r) (k11Done r 1) 128) (t := []) (next := 4) (by dsimp [s6]; rw [Function.update_self])
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleGroups])
  set s7a : Config Nat := { s6 with
    history := s6.history ++ [.segment (reduceStream r) ∅ ∅]
    pc := Function.update s6.pc (reduceStream r) (some (.waiting (acqEm (reduceStream r) (k11Done r 1) 128) [] (fun _ => 4))) }
  have inv7a : WBInv s7a := wbInv_segment inv6 _ ∅ ∅
  have hdn1_6 : (s7a.mem.cell (k11Done r 1)).readAs .nat = some 128 := by
    change ((w.put (w.put m2 (k12Start r) (.of .nat 1)) (k12Issued r) (.of .nat 1)).cell (k11Done r 1)).readAs .nat = some 128
    rw [w.read_other _ _ _ _ (by fin_cases r <;> decide), w.read_other _ _ _ _ (by fin_cases r <;> decide)]
    simpa [m2, DistState.cell_putCell_ne _ (by fin_cases r <;> decide : k11Done r 1 ≠ partialSlot r (target r 0))] using hdn1
  have hf_r6 : Fire L s7a.toMachine (acqEm (reduceStream r) (k11Done r 1) 128) s7a.mem s7a.pending (some (.of .nat 128)) :=
    .wait _ _ _ _ _ 128 hdn1_6 (Nat.le_refl 128)
  have st_r7 := step_fire_single (l := L) (s := s7a) (a := reduceStream r) (by dsimp [s7a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv7a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.1 r 1))
    (wbInv_not_pendingFence inv7a _) hf_r6
  set s7 : Config Nat := {
    mem := s6.mem
    history := s7a.history ++ [.issued (reduceStream r) (acqEm (reduceStream r) (k11Done r 1) 128)]
    pending := s6.pending
    pc := Function.update s7a.pc (reduceStream r) (some (.ready 4)) }
  have inv7 : WBInv s7 := wbInv_issued inv7a (wbOccOk_acqEm _ _ _)
    (fun _ h => by simp [acqEm] at h) (fun _ h => by simp [acqEm] at h)
  -- reduceStream r pc = 4: localReduceSeg tma r 1 + fence (.atomic .gpu .relaxed)
  have hsc_s7 : ∀ src : Fin 2, s7.mem.cell (SerialCopy.scatter r (target r 1) src) =
      bf16Payload (x (rankAt (node r) src) (rankAt (target r 1) (localRank r))) := by
    intro src
    change (w.put (w.put m2 (k12Start r) (.of .nat 1)) (k12Issued r) (.of .nat 1)).cell _ = _
    rw [w.read_other _ _ _ _ (by fin_cases r <;> fin_cases src <;> decide),
        w.read_other _ _ _ _ (by fin_cases r <;> fin_cases src <;> decide)]
    simpa [m2, DistState.cell_putCell_ne _ (by fin_cases r <;> fin_cases src <;> decide : SerialCopy.scatter r (target r 1) src ≠ partialSlot r (target r 0))] using hsc (target r 1) src
  let m8 := s7.mem.putCell (partialSlot r (target r 1)) (bf16Payload (expected x r 1))
  have hrun_lr1 : (localReduceSeg tma r 1).run s7.mem = some m8 := by
    change Option.map (fun v => s7.mem.putCell (partialSlot r (target r 1)) (bf16Payload v))
      (localWordFrom tma r 1 (s7.mem.cell (SerialCopy.scatter r (target r 1) 0)) (s7.mem.cell (SerialCopy.scatter r (target r 1) 1))) = _
    rw [hsc_s7 0, hsc_s7 1, localWordFrom_expected tma x r 1]
    rfl
  have st_r8 : step L s7 (.agent (reduceStream r)) { s7 with
      mem := m8
      history := s7.history ++ [.segment (reduceStream r) (localReduceReads r 1) (localReduceWrites r 1)]
      pc := Function.update s7.pc (reduceStream r) (some (.waiting ⟨reduceStream r, .fence (.atomic .gpu .relaxed), .noValue⟩ [] (fun _ => 5))) } := by
    have hseg : (L.program (reduceStream r)).segment 4 = localReduceSeg tma r 1 := by
      rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleSeg]
    have hnext : (L.program (reduceStream r)).next 4 s7.mem = .emitGroup ⟨reduceStream r, .fence (.atomic .gpu .relaxed), .noValue⟩ [] (fun _ => 5) := by
      rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleGroups]
    have st' := step.segment (l := L) (s := s7) (a := reduceStream r) (pc := 4) (seg := localReduceSeg tma r 1) (mem := m8)
      (by simp [s7]) hseg.symm rfl
      (by intro p hp; simp [localReduceSeg, localReduceReads, localReduceWrites] at hp
          rcases hp with rfl | rfl | rfl
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv7 (fun q => (wb_nonDst_addr_ne q).2.2.1 _ _)⟩
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv7 (fun q => (wb_nonDst_addr_ne q).2.1 _ _ _)⟩
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv7 (fun q => (wb_nonDst_addr_ne q).2.1 _ _ _)⟩)
      hrun_lr1
    simpa [hnext, Next.cursor, localReduceSeg] using st'
  set s8a : Config Nat := { s7 with
    mem := m8
    history := s7.history ++ [.segment (reduceStream r) (localReduceReads r 1) (localReduceWrites r 1)]
    pc := Function.update s7.pc (reduceStream r) (some (.waiting ⟨reduceStream r, .fence (.atomic .gpu .relaxed), .noValue⟩ [] (fun _ => 5))) }
  have inv8a : WBInv s8a := wbInv_segment inv7 _ _ _
  have st_r9 := step_fire_single (l := L) (s := s8a) (a := reduceStream r) (by dsimp [s8a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [Event.accesses] at hm)
    (fun _ _ _ hm => by simp [Event.accesses] at hm)
    (wbInv_not_pendingFence inv8a _) (Fire.fence (l := L) (s := s8a.toMachine) (reduceStream r) (.atomic .gpu .relaxed))
  set s8 : Config Nat := {
    mem := m8
    history := s8a.history ++ [.issued (reduceStream r) ⟨reduceStream r, .fence (.atomic .gpu .relaxed), .noValue⟩]
    pending := s8a.pending
    pc := Function.update s8a.pc (reduceStream r) (some (.ready 5)) }
  have inv8 : WBInv s8 := wbInv_issued inv8a
    (wb_occOk_of_emKind (.fenceGpu r rfl rfl) (fun _ _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h))
    (fun _ h => by cases h) (fun _ h => by cases h)
  -- reduceStream r pc = 5: localCopySeg r + rel redDone r
  let m9 := m8.putCell (ownSlot r) (bf16Payload (expected x r 1))
  have hrun_lc : (localCopySeg r).run s8.mem = some m9 := by
    have hps : partialSlot r (node r) = partialSlot r (target r 1) := by fin_cases r <;> rfl
    simp [localCopySeg, s8, m9, hps, m8, DistState.putCell]
  have st_r10 : step L s8 (.agent (reduceStream r)) { s8 with
      mem := m9
      history := s8.history ++ [.segment (reduceStream r) {partialSlot r (node r)} {ownSlot r}]
      pc := Function.update s8.pc (reduceStream r) (some (.waiting (relEm (reduceStream r) (redDone r)) [] (fun _ => 6))) } := by
    have hseg : (L.program (reduceStream r)).segment 5 = localCopySeg r := by
      rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleSeg]
    have hnext : (L.program (reduceStream r)).next 5 s8.mem = .emitGroup (relEm (reduceStream r) (redDone r)) [] (fun _ => 6) := by
      rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleGroups]
    have st' := step.segment (l := L) (s := s8) (a := reduceStream r) (pc := 5) (seg := localCopySeg r) (mem := m9)
      (by simp [s8]) hseg.symm rfl
      (by intro p hp; simp [localCopySeg] at hp; rcases hp with rfl | rfl
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv8 (fun q => (wb_nonDst_addr_ne q).2.2.1 _ _)⟩
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv8 (fun q => (wb_nonDst_addr_ne q).2.2.2.1 r)⟩)
      hrun_lc
    simpa [hnext, Next.cursor, localCopySeg] using st'
  set s9a : Config Nat := { s8 with
    mem := m9
    history := s8.history ++ [.segment (reduceStream r) {partialSlot r (node r)} {ownSlot r}]
    pc := Function.update s8.pc (reduceStream r) (some (.waiting (relEm (reduceStream r) (redDone r)) [] (fun _ => 6))) }
  have inv9a : WBInv s9a := wbInv_segment inv8 _ _ _
  have hrd_m9 : (m9.cell (redDone r)).readAs .nat = some 0 := by
    have h1 : redDone r ≠ ownSlot r := by fin_cases r <;> decide
    have h2 : redDone r ≠ partialSlot r (target r 1) := by fin_cases r <;> decide
    have h3 : redDone r ≠ k12Issued r := by fin_cases r <;> decide
    have h4 : redDone r ≠ k12Start r := by fin_cases r <;> decide
    have h5 : redDone r ≠ partialSlot r (target r 0) := by fin_cases r <;> decide
    change ((m8.putCell (ownSlot r) _).cell (redDone r)).readAs .nat = some 0
    rw [DistState.cell_putCell_ne _ h1]; dsimp only [m8]
    rw [DistState.cell_putCell_ne _ h2]
    change ((w.put (w.put m2 (k12Start r) (.of .nat 1)) (k12Issued r) (.of .nat 1)).cell (redDone r)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ h3, w.read_other _ _ _ _ h4]
    simpa [m2, DistState.cell_putCell_ne _ h5] using hrd
  have hf_r10 : Fire L s9a.toMachine (relEm (reduceStream r) (redDone r))
      (w.put m9 (redDone r) (.of .nat 1)) s9a.pending (some (.of .nat 0)) := by
    have hf := Fire.bump (l := L) (s := s9a.toMachine) (reduceStream r) ⟨.word (redDone r), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => hrd_m9)
    simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, s9a] using hf
  have st_r11 := step_fire_single (l := L) (s := s9a) (a := reduceStream r) (by dsimp [s9a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv9a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.1 r))
    (wbInv_not_pendingFence inv9a _) hf_r10
  set s9 : Config Nat := {
    mem := w.put m9 (redDone r) (.of .nat 1)
    history := s9a.history ++ [.issued (reduceStream r) (relEm (reduceStream r) (redDone r))]
    pending := s9a.pending
    pc := Function.update s9a.pc (reduceStream r) (some (.ready 6)) }
  have inv9 : WBInv s9 := wbInv_issued inv9a (wbOccOk_relEm _ _)
    (fun _ h => by simp [relEm] at h) (fun _ h => by simp [relEm] at h)
  -- reduceStream r pc = 6: finish
  have st_r12 := step_idle_finish (l := L) (s := s9) (a := reduceStream r) (pc := 6) (by dsimp [s9]; rw [Function.update_self])
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hroR (fun _ h => by cases h)]; simp [launch, hroR, roleGroups])
  set s10 : Config Nat := { s9 with
    history := s9.history ++ [.segment (reduceStream r) ∅ ∅]
    pc := Function.update s9.pc (reduceStream r) none }
  have inv10 : WBInv s10 := wbInv_segment inv9 _ ∅ ∅
  refine ⟨_, s10, oR,
    .cons st_r0 (.cons st_r1 (.cons st_r2 (.cons st_r3 (.cons st_i0 (.cons st_i1 (.cons st_i2 (.cons st_i3
      (.cons st_i4 (.cons st_i5 (.cons st_r4 (.cons st_r5 (.cons st_r6 (.cons st_r7 (.cons st_r8 (.cons st_r9
        (.cons st_r10 (.cons st_r11 (.cons st_r12 (.nil _))))))))))))))))))),
    inv10, rfl, rfl, rfl, rfl, ⟨_, by simp [s10, s9, s9a, s8, s8a, s7, s7a, s6, s6a, s5, s5a, s4, s4a, s3, s3a, s2, s2a, s1, s1a, List.append_assoc]; rfl⟩,
    ?_, ?_, ?_, ?_⟩
  · funext a
    by_cases hI : a = WorldBarrier.issuer r
    · subst hI; simp [s10, s9, s9a, s8, s8a, s7, s7a, s6, s6a, s5, Function.update_of_ne hneRI]
    · by_cases hR : a = reduceStream r
      · subst hR; simp [s10, Function.update_of_ne hneRI.symm]
      · simp [s10, s9, s9a, s8, s8a, s7, s7a, s6, s6a, s5, s5a, s4, s4a, s3, s3a, s2, s2a, s1, s1a,
              Function.update_of_ne hI, Function.update_of_ne hR]
  · change (w.put m9 (redDone r) (.of .nat 1)).cell (ownSlot r) = _
    rw [w.read_other _ _ _ _ (by fin_cases r <;> decide)]
    simp [m9, DistState.putCell]
  · change ((w.put m9 (redDone r) (.of .nat 1)).cell (redDone r)).readAs .nat = _
    rw [w.read_same]; rfl
  · intro p hps ho hks hki hrd'
    change (w.put m9 (redDone r) (.of .nat 1)).cell p = _
    rw [w.read_other _ _ _ _ hrd']
    simp only [m9, m8, DistState.cell_putCell_ne _ ho, DistState.cell_putCell_ne _ (hps (target r 1))]
    change (w.put (w.put m2 (k12Start r) (.of .nat 1)) (k12Issued r) (.of .nat 1)).cell p = _
    rw [w.read_other _ _ _ _ hki, w.read_other _ _ _ _ hks]
    exact DistState.cell_putCell_ne _ (hps (target r 0)) _

/-- Runner 3: run mutated `proxy r` (`acq redDone r` -> `FourStream.release r` -> `finish`)
in `eraseWorldBarrier tma w` without waiting for any cross-node barrier. -/
private theorem wb_run_proxy (tma : Bool) (w : CellWrites) (r : Fin 4)
    (s : Config Nat) (hinv : WBInv s)
    (hpc : s.pc (WorldBarrier.proxy r) = some (.ready 0))
    (hrd : (s.mem.cell (redDone r)).readAs .nat = some 1)
    (hmk : (s.mem.cell (FourStream.marker r)).readAs .nat = some 0) :
    ∃ cs s', Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.pending = s.pending ∧ (∃ extra, s'.history = s.history ++ extra) ∧
      s'.pc = Function.update s.pc (WorldBarrier.proxy r) none ∧
      (s'.mem.cell (FourStream.marker r)).readAs .nat = some 1 ∧
      (∀ p, p ≠ FourStream.marker r → s'.mem.cell p = s.mem.cell p) := by
  let L := eraseWorldBarrier tma w
  have hro : roleOf (WorldBarrier.proxy r) = some (.proxy r) := roleOf_agentOf (.proxy r)
  have st0 := step_idle_emit (l := L) (h := acqEm (WorldBarrier.proxy r) (redDone r) 1) (t := []) (next := 1) hpc
    (by simp [L, eraseWorldBarrier, hro]) (by simp [L, eraseWorldBarrier, hro])
  set s1a : Config Nat := { s with
    history := s.history ++ [.segment (WorldBarrier.proxy r) ∅ ∅]
    pc := Function.update s.pc (WorldBarrier.proxy r) (some (.waiting (acqEm (WorldBarrier.proxy r) (redDone r) 1) [] (fun _ => 1))) }
  have inv1a : WBInv s1a := wbInv_segment hinv _ ∅ ∅
  have hf0 : Fire L s1a.toMachine (acqEm (WorldBarrier.proxy r) (redDone r) 1) s1a.mem s1a.pending (some (.of .nat 1)) :=
    .wait _ _ _ _ _ 1 hrd (Nat.le_refl 1)
  have st1 := step_fire_single (l := L) (s := s1a) (a := WorldBarrier.proxy r) (by dsimp [s1a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv1a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.1 r))
    (wbInv_not_pendingFence inv1a _) hf0
  set s1 : Config Nat := {
    mem := s.mem
    history := s1a.history ++ [.issued (WorldBarrier.proxy r) (acqEm (WorldBarrier.proxy r) (redDone r) 1)]
    pending := s.pending
    pc := Function.update s1a.pc (WorldBarrier.proxy r) (some (.ready 1)) }
  have inv1 : WBInv s1 := wbInv_issued inv1a (wbOccOk_acqEm _ _ _)
    (fun _ h => by simp [acqEm] at h) (fun _ h => by simp [acqEm] at h)
  have st2 := step_idle_emit (l := L) (s := s1) (h := FourStream.release r) (t := []) (next := 2) (by dsimp [s1]; rw [Function.update_self])
    (by simp [L, eraseWorldBarrier, hro]) (by simp [L, eraseWorldBarrier, hro])
  set s2a : Config Nat := { s1 with
    history := s1.history ++ [.segment (WorldBarrier.proxy r) ∅ ∅]
    pc := Function.update s1.pc (WorldBarrier.proxy r) (some (.waiting (FourStream.release r) [] (fun _ => 2))) }
  have inv2a : WBInv s2a := wbInv_segment inv1 _ ∅ ∅
  have hrel_eq : FourStream.release r = relEm (WorldBarrier.proxy r) (FourStream.marker r) := rfl
  have hf2 : Fire L s2a.toMachine (FourStream.release r) (w.put s.mem (FourStream.marker r) (.of .nat 1)) s2a.pending (some (.of .nat 0)) := by
    rw [hrel_eq]
    have hf := Fire.bump (l := L) (s := s2a.toMachine) (WorldBarrier.proxy r) ⟨.word (FourStream.marker r), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => hmk)
    simpa [bumpMem, L, eraseWorldBarrier, launch, SignalOp.apply, s2a, relEm] using hf
  have st3 := step_fire_single (l := L) (s := s2a) (a := WorldBarrier.proxy r) (by dsimp [s2a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by rw [hrel_eq] at hm; simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by rw [hrel_eq] at hm; simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv2a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.2 r))
    (wbInv_not_pendingFence inv2a _) hf2
  set s2 : Config Nat := {
    mem := w.put s.mem (FourStream.marker r) (.of .nat 1)
    history := s2a.history ++ [.issued (WorldBarrier.proxy r) (FourStream.release r)]
    pending := s2a.pending
    pc := Function.update s2a.pc (WorldBarrier.proxy r) (some (.ready 2)) }
  have inv2 : WBInv s2 := wbInv_issued inv2a
    (hrel_eq ▸ wbOccOk_relEm (WorldBarrier.proxy r) (FourStream.marker r))
    (fun _ h => by rw [hrel_eq] at h; simp [relEm] at h) (fun _ h => by rw [hrel_eq] at h; simp [relEm] at h)
  have st4 := step_idle_finish (l := L) (s := s2) (a := WorldBarrier.proxy r) (pc := 2) (by dsimp [s2]; rw [Function.update_self])
    (by simp [L, eraseWorldBarrier, hro]) (by simp [L, eraseWorldBarrier, hro])
  set s3 : Config Nat := { s2 with
    history := s2.history ++ [.segment (WorldBarrier.proxy r) ∅ ∅]
    pc := Function.update s2.pc (WorldBarrier.proxy r) none }
  exact ⟨_, s3, .cons st0 (.cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _))))), wbInv_segment inv2 _ ∅ ∅, rfl,
    ⟨_, by simp [s3, s2, s2a, s1, s1a, List.append_assoc]; rfl⟩,
    by funext a; by_cases h : a = WorldBarrier.proxy r <;> simp [s3, s2, s2a, s1, s1a, h],
    by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl,
    fun p hp => by change (w.put _ _ _).cell p = _; exact w.read_other _ _ _ _ hp⟩

private theorem readBF16_payload (w : Word) : readBF16 (bf16Payload w) = some w :=
  read_written_word w

/-- Runner 4: run `issuer r` (`FourStream.acquire r` -> `FinalFour.segment tma r` -> `none`)
in `eraseWorldBarrier tma w`, recording `FinalFour.occurrence r` at `s.history.length + 2`. -/
private theorem wb_run_issuer_final (tma : Bool) (w : CellWrites) (r : Fin 4) (w0 w1 : Word)
    (s : Config Nat) (hinv : WBInv s)
    (hpc : s.pc (WorldBarrier.issuer r) = some (.ready 3))
    (hmk : (s.mem.cell (FourStream.marker r)).readAs .nat = some 1)
    (hnp : ∀ o ∈ s.pending, dstOf (peer r) ∉ o.transfer.dst)
    (hsl0 : s.mem.cell (FinalFour.slot r 0) = bf16Payload w0)
    (hsl1 : s.mem.cell (FinalFour.slot r 1) = bf16Payload w1) :
    ∃ cs s', Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.pending = s.pending ∧ (∃ extra, s'.history = s.history ++ extra) ∧
      s'.history[s.history.length + 2]? = some (FinalFour.occurrence r) ∧
      s'.pc = Function.update s.pc (WorldBarrier.issuer r) none ∧
      s'.mem.cell (FinalFour.output r) =
        bf16Payload (addWords ((VeriTile.Tests.T05Pilot.senders (FinalFour.node r)).map (fun k => if k = 0 then w0 else w1))) ∧
      (∀ p, p ≠ FinalFour.output r → s'.mem.cell p = s.mem.cell p) := by
  let L := eraseWorldBarrier tma w
  have hro : roleOf (WorldBarrier.issuer r) = some (.issuer r) := roleOf_agentOf (.issuer r)
  have hacq_eq : FourStream.acquire r = acqEm (WorldBarrier.issuer r) (FourStream.marker r) 1 := rfl
  have st0 := step_idle_emit (l := L) (h := FourStream.acquire r) (t := []) (next := 4) hpc
    (by rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg, agentOf])
    (by rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleGroups])
  set s1a : Config Nat := { s with
    history := s.history ++ [.segment (WorldBarrier.issuer r) ∅ ∅]
    pc := Function.update s.pc (WorldBarrier.issuer r) (some (.waiting (FourStream.acquire r) [] (fun _ => 4))) }
  have inv1a : WBInv s1a := wbInv_segment hinv _ ∅ ∅
  have hf0 : Fire L s1a.toMachine (FourStream.acquire r) s1a.mem s1a.pending (some (.of .nat 1)) :=
    .wait _ _ _ _ _ 1 hmk (Nat.le_refl 1)
  have st1 := step_fire_single (l := L) (s := s1a) (a := WorldBarrier.issuer r) (by dsimp [s1a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by rw [hacq_eq] at hm; simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ hm => by rw [hacq_eq] at hm; simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact wbInv_not_inFlight_nonDst inv1a (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.2 r))
    (wbInv_not_pendingFence inv1a _) hf0
  set s1 : Config Nat := {
    mem := s.mem
    history := s1a.history ++ [.issued (WorldBarrier.issuer r) (FourStream.acquire r)]
    pending := s.pending
    pc := Function.update s1a.pc (WorldBarrier.issuer r) (some (.ready 4)) }
  have inv1 : WBInv s1 := wbInv_issued inv1a
    (hacq_eq ▸ wbOccOk_acqEm (WorldBarrier.issuer r) (FourStream.marker r) 1)
    (fun _ h => by rw [hacq_eq] at h; simp [acqEm] at h) (fun _ h => by rw [hacq_eq] at h; simp [acqEm] at h)
  let words : Fin 2 → Word := fun k => if k = 0 then w0 else w1
  let outW : Word := addWords ((VeriTile.Tests.T05Pilot.senders (FinalFour.node r)).map words)
  have hrun_ff : (FinalFour.segment tma r).run s1.mem = some (s.mem.putCell (FinalFour.output r) (bf16Payload outW)) := by
    have hp : FinalFour.payload tma r s1.mem = some outW := by
      simp only [FinalFour.payload, wordFrom, s1, hsl0, hsl1, readBF16_payload]
      exact SignedOutputs.final_fold tma (FinalFour.node r) words
    simp [FinalFour.segment, hp, s1]
  have hslot_not_inFlight : ∀ k : Fin 2, ¬ InFlight s1.trace (FinalFour.slot r k) := by
    intro k
    by_cases hkn : k = FinalFour.node r
    · subst hkn
      have heq : FinalFour.slot r (FinalFour.node r) = ownSlot r := by fin_cases r <;> rfl
      rw [heq]; exact wbInv_not_inFlight_nonDst inv1 (fun q => (wb_nonDst_addr_ne q).2.2.2.1 r)
    · have heq : FinalFour.slot r k = dstOf (peer r) := by
        fin_cases r <;> fin_cases k <;> first | rfl | exact (hkn rfl).elim
      rw [heq]; exact wbInv_not_inFlight inv1 hnp
  have st2 : step L s1 (.agent (WorldBarrier.issuer r)) { s1 with
      mem := s1.mem.putCell (FinalFour.output r) (bf16Payload outW)
      history := s1.history ++ [FinalFour.occurrence r]
      pc := Function.update s1.pc (WorldBarrier.issuer r) none } := by
    have hseg : (L.program (WorldBarrier.issuer r)).segment 4 = FinalFour.segment tma r := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleSeg]
    have hnext : (L.program (WorldBarrier.issuer r)).next 4 s1.mem = .finish := by
      rw [wb_prog_eq_nonProxy hro (fun _ h => by cases h)]; simp [launch, hro, roleGroups]
    have st' := step.segment (l := L) (s := s1) (a := WorldBarrier.issuer r) (pc := 4) (seg := FinalFour.segment tma r)
      (mem := s1.mem.putCell (FinalFour.output r) (bf16Payload outW))
      (by dsimp [s1]; rw [Function.update_self]) hseg.symm rfl
      (by intro p hp; simp [FinalFour.segment, FinalFour.reads, FinalFour.writes] at hp
          rcases hp with rfl | rfl | rfl
          · exact ⟨accessibleAt_own' rfl rfl, wbInv_not_inFlight_nonDst inv1 (fun q => (wb_nonDst_addr_ne q).2.2.2.2.1 r)⟩
          · exact ⟨accessibleAt_own' rfl rfl, hslot_not_inFlight 0⟩
          · exact ⟨accessibleAt_own' rfl rfl, hslot_not_inFlight 1⟩)
      hrun_ff
    rw [hnext] at st'
    simpa [Next.cursor, FinalFour.segment, FinalFour.occurrence, FinalFour.actor, WorldBarrier.issuer] using st'
  set s2 : Config Nat := { s1 with
    mem := s1.mem.putCell (FinalFour.output r) (bf16Payload outW)
    history := s1.history ++ [FinalFour.occurrence r]
    pc := Function.update s1.pc (WorldBarrier.issuer r) none }
  have hlen : s1.history.length = s.history.length + 2 := by simp [s1, s1a]
  exact ⟨_, s2, .cons st0 (.cons st1 (.cons st2 (.nil _))), wbInv_segment inv1 _ _ _, rfl,
    ⟨[.segment (WorldBarrier.issuer r) ∅ ∅, .issued (WorldBarrier.issuer r) (FourStream.acquire r), FinalFour.occurrence r],
      by simp [s2, s1, s1a, List.append_assoc]⟩,
    by rw [← hlen]; simp [s2],
    by funext a; by_cases h : a = WorldBarrier.issuer r <;> simp [s2, s1, s1a, h],
    by simp [s2, s1, DistState.putCell, outW, words],
    fun p hp => by change (s1.mem.putCell _ _).cell p = s.mem.cell p; exact DistState.cell_putCell_ne _ hp _⟩

/-- Runner 5: deliver the head pending transfer `o` (`transfer q` with captured `val`),
recording `.delivered (issuer q) (transfer q) o.start` at `s.history.length` and
writing `dstOf q := bf16Payload val`. -/
private theorem wb_deliver_head (tma : Bool) (w : CellWrites) (q : Fin 4) (val : Word)
    (s : Config Nat) (hinv : WBInv s) {o : Outstanding} {rest : List Outstanding}
    (hp : s.pending = o :: rest) (hoT : o.transfer = transfer q) (hoA : o.owner = WorldBarrier.issuer q)
    (hoV : o.values = some [bf16Payload val]) :
    ∃ cs s', Run (eraseWorldBarrier tma w) s cs s' ∧ WBInv s' ∧
      s'.pending = rest ∧ s'.pc = s.pc ∧ (∃ extra, s'.history = s.history ++ extra) ∧
      s'.history[s.history.length]? = some (.delivered (WorldBarrier.issuer q) (transfer q) o.start) ∧
      s'.mem.cell (dstOf q) = bf16Payload val ∧
      (∀ p, p ≠ dstOf q → s'.mem.cell p = s.mem.cell p) := by
  let L := eraseWorldBarrier tma w
  let b : Bump := ⟨.delivered (WorldBarrier.issuer q), .add, 1, .shmem .release⟩
  have hst := step.deliver (l := L) (s := s) (pre := []) (post := rest) (o := o) (b := b)
    (old := Counter.value L.initialCount s.trace (.delivered (WorldBarrier.issuer q)))
    hp (hoT ▸ transfer_completion q) (fun _ => rfl)
    (fun prior _ ⟨_, _, ⟨caller, i, mo, _, _, _, _, hfi⟩, _⟩ => by
      obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hfi
      exact hinv.noShmem occ (List.mem_of_getElem? hocc) caller mo hev)
    (fun _ h => by cases h)
    (fun k p m hm => by
      rw [hoT] at hm; simp [Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      fin_cases q <;> exact ⟨by simp [Accessible, dstOf], Or.inr (by simp [L, eraseWorldBarrier, launch, dstOf])⟩)
    (fun k p m hm other hother => by
      rw [hoT] at hm; simp [Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      have hnd := hinv.nodup; rw [hp, List.map_cons, List.nodup_cons] at hnd
      have hneT : other.transfer ≠ o.transfer := fun eq => hnd.1 (List.mem_map.mpr ⟨other, hother, eq⟩)
      obtain ⟨q', hqt⟩ := hinv.onlyQ other (by rw [hp]; exact List.mem_cons_of_mem _ hother)
      rw [hqt, transfer_dst]; simp; intro hEq
      have hqq := dstOf_inj hEq; subst hqq; exact hneT (hqt.trans hoT.symm))
  have hdm : deliverMemory L.cells s.toMachine o b (Counter.value L.initialCount s.trace (.delivered (WorldBarrier.issuer q))) =
      w.put s.mem (dstOf q) (bf16Payload val) := by
    simp [deliverMemory, bumpMem, b, hoV, hoT, transfer_dst, L, eraseWorldBarrier, launch]
  have hst' : step L s (.delivery o.start) {
      mem := w.put s.mem (dstOf q) (bf16Payload val)
      history := s.history ++ [.delivered (WorldBarrier.issuer q) (transfer q) o.start]
      pending := rest
      pc := s.pc } := by
    simpa [hdm, hoA, hoT] using hst
  refine ⟨[.delivery o.start], _, .cons hst' (.nil _), wbInv_deliver hinv hp hoT, rfl, rfl,
    ⟨_, rfl⟩, by simp,
    by change (w.put _ _ _).cell _ = _; rw [w.read_same],
    fun p hp' => by change (w.put _ _ _).cell p = _; exact w.read_other _ _ _ _ hp'⟩

set_option maxHeartbeats 800000 in
/-- Main Counterexample 2 theorem: on `eraseWorldBarrier tma w` (full host transcription
with ONLY T06:398 `nvshmem_barrier_all_on_stream` removed), for BOTH `tma = false` and
`tma = true` and ANY `Inputs x`, there is a SINGLE `Complete` execution `f` that:
1. contains a concrete `DataRace` on `p2p[3, 0]` (`dstOf 1`) between Node 1's final
   reader (`issuer 3`) and Node 0's K12 put delivery (`issuer 1`), and
2. writes the stale value `addWords [bf16Zero, expected x 3 1]` (missing Node 0's
   contribution!) into `FinalFour.output 3`. -/
theorem eraseWorldBarrier_complete_counterexample (tma : Bool) (x : Inputs) (w : CellWrites) :
    ∃ sched f, Run (eraseWorldBarrier tma w) ((eraseWorldBarrier tma w).initial (setup x bf16ZeroAmbient)) sched f ∧
      Complete f ∧
      DataRace (eraseWorldBarrier tma w) f.history ∧
      readBF16 (f.mem.cell (FinalFour.output 3)) = some (addWords [bf16Zero, expected x 3 1]) := by
  let L := eraseWorldBarrier tma w
  let s0 := L.initial (setup x bf16ZeroAmbient)
  have hinv0 : WBInv s0 := wbInv_init tma w (setup x bf16ZeroAmbient)
  have hpc0 : ∀ rl : Role, s0.pc (agentOf rl) = some (.ready 0) := fun rl => by
    simp [s0, L, eraseWorldBarrier, Launch.initial, launch, roleOf_agentOf rl]
  have hpc0_none : ∀ a, roleOf a = none → s0.pc a = none := fun a ha => by
    simp [s0, L, eraseWorldBarrier, Launch.initial, launch, ha]
  -- Phase A: Node 1 runs rounds 0 and 1, finishes mainHost 2 & 3
  obtain ⟨cN1e0, sA1, rA1, invA1, hpA1, ⟨_, _⟩, hpcA1m, hpcA1k, hpcA1o, hscA1, hflA1, hdnA1, hfrA1⟩ :=
    wb_run_node_round tma x w 1 0 s0 hinv0
      (fun d => hpc0 (.main (rankAt 1 d)))
      (fun d t => hpc0 (.k11 (rankAt 1 d) 0 t))
      (fun d k => setup_input x bf16ZeroAmbient (rankAt 1 d) k)
      (fun dst src => setup_flags x bf16ZeroAmbient 1 dst src)
      (fun d => setup_k11Start x bf16ZeroAmbient (rankAt 1 d) 0)
      (fun d => setup_k11Done x bf16ZeroAmbient (rankAt 1 d) 0)
  obtain ⟨cN1e1, sA2, rA2, invA2, hpA2, ⟨_, _⟩, hpcA2m, hpcA2k, hpcA2o, hscA2, hflA2, hdnA2, hfrA2⟩ :=
    wb_run_node_round tma x w 1 1 sA1 invA1
      hpcA1m
      (fun d t => by rw [hpcA1o _ (fun _ h => by cases h) (fun d' t' h => by have := (Agent.thread.inj h).1; fin_cases d <;> fin_cases d' <;> simp [k11Cta, rankAt] at this)]; exact hpc0 (.k11 (rankAt 1 d) 1 t))
      (fun d k => by
        rw [hfrA1 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne)]
        exact setup_input x bf16ZeroAmbient (rankAt 1 d) k)
      hflA1
      (fun d => by
        rw [hfrA1 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne)]
        exact setup_k11Start x bf16ZeroAmbient (rankAt 1 d) 1)
      (fun d => by
        rw [hfrA1 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne)]
        exact setup_k11Done x bf16ZeroAmbient (rankAt 1 d) 1)
  obtain ⟨_, sA3, rA3, invA3, hmA3, hpA3, _, hpcA3⟩ := wb_finish_main tma w 2 sA2 invA2 (hpcA2m 0)
  obtain ⟨_, sA4, rA4, invA4, hmA4, hpA4, _, hpcA4⟩ := wb_finish_main tma w 3 sA3 invA3
    (by rw [hpcA3, Function.update_of_ne (by decide : mainHost 3 ≠ mainHost 2)]; exact hpcA2m 1)
  have hfrA_all : ∀ p,
      (∀ d e src : Fin 2, p ≠ SerialCopy.scatter (rankAt 1 d) (target (rankAt 1 d) e) src) →
      (∀ dst src : Fin 2, p ≠ NativeWorld.flag 1 dst src) →
      (∀ d e : Fin 2, p ≠ k11Start (rankAt 1 d) e) →
      (∀ d e : Fin 2, p ≠ k11Done (rankAt 1 d) e) →
      sA4.mem.cell p = s0.mem.cell p := by
    intro p hsc hfl hks hdn
    rw [hmA4, hmA3, hfrA2 _ (fun d src => hsc d 1 src) hfl (fun d => hks d 1) (fun d => hdn d 1),
        hfrA1 _ (fun d src => hsc d 0 src) hfl (fun d => hks d 0) (fun d => hdn d 0)]
  have hscA4_n1 : ∀ (d c src : Fin 2), sA4.mem.cell (SerialCopy.scatter (rankAt 1 d) c src) =
      bf16Payload (x (rankAt 1 src) (rankAt c d)) := by
    intro d c src; rw [hmA4, hmA3]
    fin_cases c
    · -- c = 0 = target (rankAt 1 d) 0
      rw [hfrA2 _ (fun d' src' => by fin_cases d <;> fin_cases d' <;> fin_cases src <;> fin_cases src' <;> decide)
        (fun dst' src' => by fin_cases d <;> fin_cases src <;> fin_cases dst' <;> fin_cases src' <;> decide)
        (fun d' => by fin_cases d <;> fin_cases d' <;> fin_cases src <;> decide)
        (fun d' => by fin_cases d <;> fin_cases d' <;> fin_cases src <;> decide)]
      simpa [target, node_rankAt] using hscA1 d src
    · -- c = 1 = target (rankAt 1 d) 1
      simpa [target, node_rankAt] using hscA2 d src
  -- Phase B: Rank 3 runs reduce + put, mutated proxy 3, AND final reader BEFORE Node 0 even starts!
  have hpA4_nil : sA4.pending = [] := hpA4.trans (hpA3.trans (hpA2.trans hpA1))
  have hpcA4_other : ∀ rl : Role, (∀ d : Fin 2, rl ≠ .main (rankAt 1 d)) →
      (∀ (d e : Fin 2) (t : Fin 128), rl ≠ .k11 (rankAt 1 d) e t) → sA4.pc (agentOf rl) = some (.ready 0) := by
    intro rl hnm hnk
    have h3 : agentOf rl ≠ mainHost 3 := fun h => hnm 1 (agentOf_injective (show agentOf rl = agentOf (.main (rankAt 1 1)) from h))
    have h2 : agentOf rl ≠ mainHost 2 := fun h => hnm 0 (agentOf_injective (show agentOf rl = agentOf (.main (rankAt 1 0)) from h))
    rw [hpcA4, Function.update_of_ne h3, hpcA3, Function.update_of_ne h2,
        hpcA2o _ (fun d h => hnm d (agentOf_injective (show agentOf rl = agentOf (.main (rankAt 1 d)) from h)))
          (fun d t h => hnk d 1 t (agentOf_injective (show agentOf rl = agentOf (.k11 (rankAt 1 d) 1 t) from h))),
        hpcA1o _ (fun d h => hnm d (agentOf_injective (show agentOf rl = agentOf (.main (rankAt 1 d)) from h)))
          (fun d t h => hnk d 0 t (agentOf_injective (show agentOf rl = agentOf (.k11 (rankAt 1 d) 0 t) from h)))]
    exact hpc0 rl
  obtain ⟨_, sB1, o3, rB1, invB1, hpB1, ho3T, ho3A, ho3V, _, hpcB1, hown3, hrd3, hfrB1⟩ :=
    wb_run_rank_reduce_and_put tma x w 3 sA4 invA4
      (hpcA4_other (.reduce 3) (fun _ h => by cases h) (fun _ _ _ h => by cases h))
      (hpcA4_other (.issuer 3) (fun _ h => by cases h) (fun _ _ _ h => by cases h))
      (by simp [hpA4_nil])
      (by rw [hmA4, hmA3, hfrA2 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne)]; exact hdnA1 1)
      (by rw [hmA4, hmA3]; exact hdnA2 1)
      (by rw [hfrA_all _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne)]; exact setup_k12Start x bf16ZeroAmbient 3)
      (by rw [hfrA_all _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne)]; exact setup_k12Issued x bf16ZeroAmbient 3)
      (by rw [hfrA_all _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne)]; exact setup_redDone x bf16ZeroAmbient 3)
      (fun c src => by simpa [node, localRank, rankAt] using hscA4_n1 1 c src)
  obtain ⟨_, sB2, rB2, invB2, hpB2, _, hpcB2, hmk3, hfrB2⟩ :=
    wb_run_proxy tma w 3 sB1 invB1
      (by rw [hpcB1, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]
          exact hpcA4_other (.proxy 3) (fun _ h => by cases h) (fun _ _ _ h => by cases h))
      hrd3
      (by rw [hfrB1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrA_all _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne)]
          exact setup_marker x bf16ZeroAmbient 3)
  -- Rank 3 final reader reads stale dstOf 1 = bf16Zero and ownSlot 3 = expected x 3 1!
  have hdst1_B2 : sB2.mem.cell (FinalFour.slot 3 0) = bf16Payload bf16Zero := by
    rw [hfrB2 _ (by addr_ne), hfrB1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
        hfrA_all _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne)]
    simp [s0, Launch.initial, setup, FinalFour.slot, bf16ZeroAmbient]
  have hown3_B2 : sB2.mem.cell (FinalFour.slot 3 1) = bf16Payload (expected x 3 1) := by
    rw [hfrB2 _ (by decide)]; exact hown3
  let i_read := sB2.history.length + 2
  obtain ⟨_, sB3, rB3, invB3, hpB3, ⟨_, _⟩, hread_B3, hpcB3, hout3_B3, hfrB3⟩ :=
    wb_run_issuer_final tma w 3 bf16Zero (expected x 3 1) sB2 invB2
      (by rw [hpcB2, Function.update_of_ne (by decide), hpcB1, Function.update_self])
      hmk3
      (fun o ho => by rw [hpB2, hpB1, hpA4_nil] at ho; simp at ho; subst ho; rw [ho3T, transfer_dst]; decide)
      hdst1_B2 hown3_B2
  -- Frame lemma for sB3 vs s0 on all Node 0 cells, Rank 2's cells, and dstOf 0..3
  have hfrB_n0 : ∀ p,
      (∀ d e src : Fin 2, p ≠ SerialCopy.scatter (rankAt 1 d) (target (rankAt 1 d) e) src) →
      (∀ dst src : Fin 2, p ≠ NativeWorld.flag 1 dst src) →
      (∀ d e : Fin 2, p ≠ k11Start (rankAt 1 d) e) →
      (∀ d e : Fin 2, p ≠ k11Done (rankAt 1 d) e) →
      (∀ c : Fin 2, p ≠ partialSlot 3 c) → p ≠ ownSlot 3 → p ≠ k12Start 3 → p ≠ k12Issued 3 →
      p ≠ redDone 3 → p ≠ FourStream.marker 3 → p ≠ FinalFour.output 3 →
      sB3.mem.cell p = s0.mem.cell p := by
    intro p h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11
    rw [hfrB3 _ h11, hfrB2 _ h10, hfrB1 _ h5 h6 h7 h8 h9, hfrA_all _ h1 h2 h3 h4]
  have hpcB3_other : ∀ rl : Role, (∀ d : Fin 2, rl ≠ .main (rankAt 1 d)) →
      (∀ (d e : Fin 2) (t : Fin 128), rl ≠ .k11 (rankAt 1 d) e t) →
      rl ≠ .reduce 3 → rl ≠ .proxy 3 → rl ≠ .issuer 3 → sB3.pc (agentOf rl) = some (.ready 0) := by
    intro rl hnm hnk hnr hnp hni
    rw [hpcB3, Function.update_of_ne (show agentOf rl ≠ WorldBarrier.issuer (3 : Fin 4) from fun h => hni (agentOf_injective h)),
        hpcB2, Function.update_of_ne (show agentOf rl ≠ WorldBarrier.proxy (3 : Fin 4) from fun h => hnp (agentOf_injective h)),
        hpcB1, Function.update_of_ne (show agentOf rl ≠ WorldBarrier.issuer (3 : Fin 4) from fun h => hni (agentOf_injective h)),
        Function.update_of_ne (show agentOf rl ≠ reduceStream 3 from fun h => hnr (agentOf_injective h))]
    exact hpcA4_other rl hnm hnk
  -- Phase C: Node 0 runs rounds 0 and 1, finishes mainHost 0 & 1
  obtain ⟨_, sC1, rC1, invC1, hpC1, ⟨exC1, hhC1⟩, hpcC1m, hpcC1k, hpcC1o, hscC1, hflC1, hdnC1, hfrC1⟩ :=
    wb_run_node_round tma x w 0 0 sB3 invB3
      (fun d => hpcB3_other (.main (rankAt 0 d)) (fun d' h => by fin_cases d <;> fin_cases d' <;> cases h) (fun _ _ _ h => by cases h) (by intro h; cases h) (by intro h; cases h) (by intro h; cases h))
      (fun d t => hpcB3_other (.k11 (rankAt 0 d) 0 t) (fun _ h => by cases h) (fun d' _ _ h => by fin_cases d <;> fin_cases d' <;> cases h) (by intro h; cases h) (by intro h; cases h) (by intro h; cases h))
      (fun d k => by rw [hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact setup_input x bf16ZeroAmbient (rankAt 0 d) k)
      (fun dst src => by rw [hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact setup_flags x bf16ZeroAmbient 0 dst src)
      (fun d => by rw [hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact setup_k11Start x bf16ZeroAmbient (rankAt 0 d) 0)
      (fun d => by rw [hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact setup_k11Done x bf16ZeroAmbient (rankAt 0 d) 0)
  obtain ⟨_, sC2, rC2, invC2, hpC2, ⟨exC2, hhC2⟩, hpcC2m, hpcC2k, hpcC2o, hscC2, hflC2, hdnC2, hfrC2⟩ :=
    wb_run_node_round tma x w 0 1 sC1 invC1 hpcC1m
      (fun d t => by rw [hpcC1o _ (fun _ h => by cases h) (fun d' _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> fin_cases d' <;> simp [k11Cta, rankAt] at this)]; exact hpcB3_other (.k11 (rankAt 0 d) 1 t) (fun _ h => by cases h) (fun d' _ _ h => by fin_cases d <;> fin_cases d' <;> cases h) (by intro h; cases h) (by intro h; cases h) (by intro h; cases h))
      (fun d k => by rw [hfrC1 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne), hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact setup_input x bf16ZeroAmbient (rankAt 0 d) k)
      hflC1
      (fun d => by rw [hfrC1 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne), hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact setup_k11Start x bf16ZeroAmbient (rankAt 0 d) 1)
      (fun d => by rw [hfrC1 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne), hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact setup_k11Done x bf16ZeroAmbient (rankAt 0 d) 1)
  obtain ⟨_, sC3, rC3, invC3, hmC3, hpC3, ⟨exC3, hhC3⟩, hpcC3⟩ := wb_finish_main tma w 0 sC2 invC2 (hpcC2m 0)
  obtain ⟨_, sC4, rC4, invC4, hmC4, hpC4, ⟨exC4, hhC4⟩, hpcC4⟩ := wb_finish_main tma w 1 sC3 invC3
    (by rw [hpcC3, Function.update_of_ne (by decide : mainHost 1 ≠ mainHost 0)]; exact hpcC2m 1)
  have hpC4_eq : sC4.pending = [o3] := by rw [hpC4, hpC3, hpC2, hpC1, hpB3, hpB2, hpB1, hpA4_nil]
  have hfrC_B3 : ∀ p,
      (∀ d e src : Fin 2, p ≠ SerialCopy.scatter (rankAt 0 d) (target (rankAt 0 d) e) src) →
      (∀ dst src : Fin 2, p ≠ NativeWorld.flag 0 dst src) →
      (∀ d e : Fin 2, p ≠ k11Start (rankAt 0 d) e) →
      (∀ d e : Fin 2, p ≠ k11Done (rankAt 0 d) e) →
      sC4.mem.cell p = sB3.mem.cell p := by
    intro p h1 h2 h3 h4
    rw [hmC4, hmC3, hfrC2 _ (fun d src => h1 d 1 src) h2 (fun d => h3 d 1) (fun d => h4 d 1),
        hfrC1 _ (fun d src => h1 d 0 src) h2 (fun d => h3 d 0) (fun d => h4 d 0)]
  have hscC4_n0 : ∀ (d c src : Fin 2), sC4.mem.cell (SerialCopy.scatter (rankAt 0 d) c src) =
      bf16Payload (x (rankAt 0 src) (rankAt c d)) := by
    intro d c src; rw [hmC4, hmC3]
    fin_cases c
    · -- c = 0 = target (rankAt 0 d) 1
      simpa [target, node_rankAt] using hscC2 d src
    · -- c = 1 = target (rankAt 0 d) 0
      rw [hfrC2 _ (fun d' src' => by fin_cases d <;> fin_cases d' <;> fin_cases src <;> fin_cases src' <;> decide)
        (fun dst' src' => by fin_cases d <;> fin_cases src <;> fin_cases dst' <;> fin_cases src' <;> decide)
        (fun d' => by fin_cases d <;> fin_cases d' <;> fin_cases src <;> decide)
        (fun d' => by fin_cases d <;> fin_cases d' <;> fin_cases src <;> decide)]
      simpa [target, node_rankAt] using hscC1 d src
  have hpcC4_other : ∀ r : Fin 4, r ≠ 3 →
      sC4.pc (reduceStream r) = some (.ready 0) ∧
      sC4.pc (WorldBarrier.issuer r) = some (.ready 0) ∧
      sC4.pc (WorldBarrier.proxy r) = some (.ready 0) := by
    intro r hr3
    have go : ∀ rl : Role, (∀ r', rl ≠ .main r') → (∀ r' e t, rl ≠ .k11 r' e t) →
        rl ≠ .reduce 3 → rl ≠ .proxy 3 → rl ≠ .issuer 3 → sC4.pc (agentOf rl) = some (.ready 0) := by
      intro rl hm hk hr hp hi
      rw [hpcC4, Function.update_of_ne (show agentOf rl ≠ mainHost 1 from fun h => hm 1 (agentOf_injective h)),
          hpcC3, Function.update_of_ne (show agentOf rl ≠ mainHost 0 from fun h => hm 0 (agentOf_injective h)),
          hpcC2o _ (fun d h => hm (rankAt 0 d) (agentOf_injective h))
            (fun d t h => hk (rankAt 0 d) 1 t (agentOf_injective h)),
          hpcC1o _ (fun d h => hm (rankAt 0 d) (agentOf_injective h))
            (fun d t h => hk (rankAt 0 d) 0 t (agentOf_injective h))]
      exact hpcB3_other rl (fun d => hm (rankAt 1 d)) (fun d e t => hk (rankAt 1 d) e t) hr hp hi
    refine ⟨go (.reduce r) (fun _ h => by cases h) (fun _ _ _ h => by cases h) (fun h => hr3 (by cases h; rfl)) (by intro h; cases h) (by intro h; cases h),
            go (.issuer r) (fun _ h => by cases h) (fun _ _ _ h => by cases h) (by intro h; cases h) (by intro h; cases h) (fun h => hr3 (by cases h; rfl)),
            go (.proxy r) (fun _ h => by cases h) (fun _ _ _ h => by cases h) (by intro h; cases h) (fun h => hr3 (by cases h; rfl)) (by intro h; cases h)⟩
  -- Phase D: Ranks 0, 1, 2 run reduce + put (pending becomes [o2, o1, o0, o3])
  obtain ⟨_, sD0, o0, rD0, invD0, hpD0, ho0T, ho0A, ho0V, ⟨exD0, hhD0⟩, hpcD0, hown0, hrd0, hfrD0⟩ :=
    wb_run_rank_reduce_and_put tma x w 0 sC4 invC4
      (hpcC4_other 0 (by decide)).1 (hpcC4_other 0 (by decide)).2.1
      (by simp [hpC4_eq, ho3T]; decide)
      (by rw [hmC4, hmC3, hfrC2 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne)]; exact hdnC1 0)
      (by rw [hmC4, hmC3]; exact hdnC2 0)
      (by rw [hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_k12Start x bf16ZeroAmbient 0)
      (by rw [hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_k12Issued x bf16ZeroAmbient 0)
      (by rw [hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_redDone x bf16ZeroAmbient 0)
      (fun c src => by simpa [node, localRank, rankAt] using hscC4_n0 0 c src)
  obtain ⟨_, sD1, o1, rD1, invD1, hpD1, ho1T, ho1A, ho1V, ⟨exD1, hhD1⟩, hpcD1, hown1, hrd1, hfrD1⟩ :=
    wb_run_rank_reduce_and_put tma x w 1 sD0 invD0
      (by rw [hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; exact (hpcC4_other 1 (by decide)).1)
      (by rw [hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; exact (hpcC4_other 1 (by decide)).2.1)
      (by simp [hpD0, hpC4_eq, ho0T, ho3T]; decide)
      (by rw [hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hmC4, hmC3, hfrC2 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne)]; exact hdnC1 1)
      (by rw [hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne), hmC4, hmC3]; exact hdnC2 1)
      (by rw [hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_k12Start x bf16ZeroAmbient 1)
      (by rw [hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_k12Issued x bf16ZeroAmbient 1)
      (by rw [hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_redDone x bf16ZeroAmbient 1)
      (fun c src => by
        rw [hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
        simpa [node, localRank, rankAt] using hscC4_n0 1 c src)
  obtain ⟨_, sD2, o2, rD2, invD2, hpD2, ho2T, ho2A, ho2V, ⟨exD2, hhD2⟩, hpcD2, hown2, hrd2, hfrD2⟩ :=
    wb_run_rank_reduce_and_put tma x w 2 sD1 invD1
      (by rw [hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide), hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; exact (hpcC4_other 2 (by decide)).1)
      (by rw [hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide), hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; exact (hpcC4_other 2 (by decide)).2.1)
      (by simp [hpD1, hpD0, hpC4_eq, ho1T, ho0T, ho3T]; decide)
      (by rw [hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB3 _ (by addr_ne), hfrB2 _ (by addr_ne), hfrB1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hmA4, hmA3, hfrA2 _ (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (fun _ => by addr_ne)]
          exact hdnA1 0)
      (by rw [hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB3 _ (by addr_ne), hfrB2 _ (by addr_ne), hfrB1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hmA4, hmA3]
          exact hdnA2 0)
      (by rw [hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_k12Start x bf16ZeroAmbient 2)
      (by rw [hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_k12Issued x bf16ZeroAmbient 2)
      (by rw [hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_redDone x bf16ZeroAmbient 2)
      (fun c src => by
        rw [hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
            hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
            hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
            hfrB3 _ (by addr_ne), hfrB2 _ (by addr_ne),
            hfrB1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
        simpa [node, localRank, rankAt] using hscA4_n1 0 c src)
  -- Phase E: Deliver all 4 pending transfers [o2, o1, o0, o3] — o1 delivery races with i_read!
  have hpD2_eq : sD2.pending = [o2, o1, o0, o3] := by rw [hpD2, hpD1, hpD0, hpC4_eq]
  obtain ⟨_, sE1, rE1, invE1, hpE1, hpcE1, ⟨exE1, hhE1⟩, _, hdst2, hfrE1⟩ :=
    wb_deliver_head tma w 2 (expected x 2 0) sD2 invD2 hpD2_eq ho2T ho2A ho2V
  let i_deliv := sE1.history.length
  obtain ⟨_, sE2, rE2, invE2, hpE2, hpcE2, ⟨exE2, hhE2⟩, hdel1, hdst1, hfrE2⟩ :=
    wb_deliver_head tma w 1 (expected x 1 0) sE1 invE1 hpE1 ho1T ho1A ho1V
  obtain ⟨_, sE3, rE3, invE3, hpE3, hpcE3, ⟨exE3, hhE3⟩, _, hdst0, hfrE3⟩ :=
    wb_deliver_head tma w 0 (expected x 0 0) sE2 invE2 hpE2 ho0T ho0A ho0V
  obtain ⟨_, sE4, rE4, invE4, hpE4, hpcE4, ⟨exE4, hhE4⟩, _, hdst3, hfrE4⟩ :=
    wb_deliver_head tma w 3 (expected x 3 0) sE3 invE3 hpE3 ho3T ho3A ho3V
  -- Phase F: Run proxies 0, 1, 2 and final readers 0, 1, 2
  have hfrE_D2 : ∀ p, (∀ q : Fin 4, p ≠ dstOf q) → sE4.mem.cell p = sD2.mem.cell p := fun p hnd => by
    rw [hfrE4 _ (hnd 3), hfrE3 _ (hnd 0), hfrE2 _ (hnd 1), hfrE1 _ (hnd 2)]
  obtain ⟨_, sF0, rF0, invF0, hpF0, ⟨exF0, hhF0⟩, hpcF0, hmk0, hfrF0⟩ :=
    wb_run_proxy tma w 0 sE4 invE4
      (by rw [hpcE4, hpcE3, hpcE2, hpcE1, hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; exact (hpcC4_other 0 (by decide)).2.2)
      (by rw [hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.1 0),
              hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact hrd0)
      (by rw [hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.2 0),
              hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_marker x bf16ZeroAmbient 0)
  obtain ⟨_, sF1, rF1, invF1, hpF1, ⟨exF1, hhF1⟩, hpcF1, hmk1, hfrF1⟩ :=
    wb_run_proxy tma w 1 sF0 invF0
      (by rw [hpcF0, Function.update_of_ne (by decide), hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; exact (hpcC4_other 1 (by decide)).2.2)
      (by rw [hfrF0 _ (by addr_ne), hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.1 1),
              hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact hrd1)
      (by rw [hfrF0 _ (by addr_ne), hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.2 1),
              hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_marker x bf16ZeroAmbient 1)
  obtain ⟨_, sF2, rF2, invF2, hpF2, ⟨exF2, hhF2⟩, hpcF2, hmk2, hfrF2⟩ :=
    wb_run_proxy tma w 2 sF1 invF1
      (by rw [hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide), hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; exact (hpcC4_other 2 (by decide)).2.2)
      (by rw [hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne), hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.1 2)]; exact hrd2)
      (by rw [hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne), hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.2.2.2.2.2.2.2.2 2),
              hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
              hfrB_n0 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]
          exact setup_marker x bf16ZeroAmbient 2)
  have hpF2_nil : sF2.pending = [] := hpF2.trans (hpF1.trans (hpF0.trans hpE4))
  obtain ⟨_, sG0, rG0, invG0, hpG0, ⟨exG0, hhG0⟩, _, hpcG0, _, hfrG0⟩ :=
    wb_run_issuer_final tma w 0 (expected x 0 1) (expected x 2 0) sF2 invF2
      (by rw [hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1, hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide), hpcD0, Function.update_self])
      (by rw [hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne)]; exact hmk0)
      (fun _ ho => by rw [hpF2_nil] at ho; cases ho)
      (by change sF2.mem.cell (ownSlot 0) = _
          rw [hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne),
              hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.1 0),
              hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
              hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact hown0)
      (by rw [hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne),
              hfrE4 _ (by addr_ne), hfrE3 _ (by addr_ne), hfrE2 _ (by addr_ne)]; exact hdst2)
  obtain ⟨_, sG1, rG1, invG1, hpG1, ⟨exG1, hhG1⟩, _, hpcG1, _, hfrG1⟩ :=
    wb_run_issuer_final tma w 1 (expected x 1 1) (expected x 3 0) sG0 invG0
      (by rw [hpcG0, Function.update_of_ne (by decide), hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide),
              hpcF0, Function.update_of_ne (by decide), hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide), hpcD1, Function.update_self])
      (by rw [hfrG0 _ (by addr_ne), hfrF2 _ (by addr_ne)]; exact hmk1)
      (fun _ ho => by rw [hpG0, hpF2_nil] at ho; cases ho)
      (by change sG0.mem.cell (ownSlot 1) = _
          rw [hfrG0 _ (by addr_ne), hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne),
              hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.1 1),
              hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne)]; exact hown1)
      (by rw [hfrG0 _ (by addr_ne), hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne)]; exact hdst3)
  obtain ⟨_, sG2, rG2, invG2, hpG2, ⟨exG2, hhG2⟩, _, hpcG2, _, hfrG2⟩ :=
    wb_run_issuer_final tma w 2 (expected x 0 0) (expected x 2 1) sG1 invG1
      (by rw [hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide), hpcF2, Function.update_of_ne (by decide),
              hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide), hpcE4, hpcE3, hpcE2, hpcE1, hpcD2, Function.update_self])
      (by rw [hfrG1 _ (by addr_ne), hfrG0 _ (by addr_ne)]; exact hmk2)
      (fun _ ho => by rw [hpG1, hpG0, hpF2_nil] at ho; cases ho)
      (by rw [hfrG1 _ (by addr_ne), hfrG0 _ (by addr_ne), hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne),
              hfrE4 _ (by addr_ne)]; exact hdst0)
      (by change sG1.mem.cell (ownSlot 2) = _
          rw [hfrG1 _ (by addr_ne), hfrG0 _ (by addr_ne), hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne),
              hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.1 2)]; exact hown2)
  have hrun := append_run rA1 (append_run rA2 (append_run rA3 (append_run rA4
    (append_run rB1 (append_run rB2 (append_run rB3
    (append_run rC1 (append_run rC2 (append_run rC3 (append_run rC4
    (append_run rD0 (append_run rD1 (append_run rD2
    (append_run rE1 (append_run rE2 (append_run rE3 (append_run rE4
    (append_run rF0 (append_run rF1 (append_run rF2
    (append_run rG0 (append_run rG1 rG2))))))))))))))))))))))
  -- Prove Complete sG2
  have hcomp : Complete sG2 := by
    refine ⟨?_, fun _ ho => by rw [hpG2, hpG1, hpG0, hpF2_nil] at ho; cases ho⟩
    intro a
    cases hro : roleOf a with
    | none =>
      have hna : ∀ rl : Role, a ≠ agentOf rl := fun rl h => by rw [h, roleOf_agentOf] at hro; cases hro
      have hnaI : ∀ r : Fin 4, a ≠ WorldBarrier.issuer r := fun r => hna (.issuer r)
      have hnaP : ∀ r : Fin 4, a ≠ WorldBarrier.proxy r := fun r => hna (.proxy r)
      have hnaR : ∀ r : Fin 4, a ≠ reduceStream r := fun r => hna (.reduce r)
      have hnaM : ∀ r : Fin 4, a ≠ mainHost r := fun r => hna (.main r)
      have hnaK : ∀ r e t, a ≠ k11Lane r e t := fun r e t => hna (.k11 r e t)
      rw [hpcG2, Function.update_of_ne (hnaI 2), hpcG1, Function.update_of_ne (hnaI 1), hpcG0, Function.update_of_ne (hnaI 0),
          hpcF2, Function.update_of_ne (hnaP 2), hpcF1, Function.update_of_ne (hnaP 1), hpcF0, Function.update_of_ne (hnaP 0),
          hpcE4, hpcE3, hpcE2, hpcE1,
          hpcD2, Function.update_of_ne (hnaI 2), Function.update_of_ne (hnaR 2),
          hpcD1, Function.update_of_ne (hnaI 1), Function.update_of_ne (hnaR 1),
          hpcD0, Function.update_of_ne (hnaI 0), Function.update_of_ne (hnaR 0),
          hpcC4, Function.update_of_ne (hnaM 1), hpcC3, Function.update_of_ne (hnaM 0),
          hpcC2o _ (fun d => hnaM (rankAt 0 d)) (fun d t => hnaK (rankAt 0 d) 1 t),
          hpcC1o _ (fun d => hnaM (rankAt 0 d)) (fun d t => hnaK (rankAt 0 d) 0 t),
          hpcB3, Function.update_of_ne (hnaI 3), hpcB2, Function.update_of_ne (hnaP 3),
          hpcB1, Function.update_of_ne (hnaI 3), Function.update_of_ne (hnaR 3),
          hpcA4, Function.update_of_ne (hnaM 3), hpcA3, Function.update_of_ne (hnaM 2),
          hpcA2o _ (fun d => hnaM (rankAt 1 d)) (fun d t => hnaK (rankAt 1 d) 1 t),
          hpcA1o _ (fun d => hnaM (rankAt 1 d)) (fun d t => hnaK (rankAt 1 d) 0 t)]
      exact hpc0_none a hro
    | some rl =>
      have ha := agentOf_of_roleOf hro; subst ha
      cases rl with
      | issuer r =>
        fin_cases r
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1]; simp [agentOf]
        · rw [hpcG2]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcC4, Function.update_of_ne (by decide), hpcC3, Function.update_of_ne (by decide),
              hpcC2o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcC1o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h), hpcB3]; simp [agentOf]
      | proxy r =>
        fin_cases r
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcC4, Function.update_of_ne (by decide), hpcC3, Function.update_of_ne (by decide),
              hpcC2o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcC1o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcB3, Function.update_of_ne (by decide), hpcB2]; simp [agentOf]
      | reduce r =>
        fin_cases r
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide)]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide)]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1, hpcD2, Function.update_of_ne (by decide)]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcC4, Function.update_of_ne (by decide), hpcC3, Function.update_of_ne (by decide),
              hpcC2o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcC1o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcB3, Function.update_of_ne (by decide), hpcB2, Function.update_of_ne (by decide),
              hpcB1, Function.update_of_ne (by decide)]; simp [agentOf]
      | main r =>
        fin_cases r
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcC4, Function.update_of_ne (by decide), hpcC3]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcC4]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcC4, Function.update_of_ne (by decide), hpcC3, Function.update_of_ne (by decide),
              hpcC2o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcC1o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcB3, Function.update_of_ne (by decide), hpcB2, Function.update_of_ne (by decide),
              hpcB1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcA4, Function.update_of_ne (by decide), hpcA3]; simp [agentOf]
        · rw [hpcG2, Function.update_of_ne (by decide), hpcG1, Function.update_of_ne (by decide), hpcG0, Function.update_of_ne (by decide),
              hpcF2, Function.update_of_ne (by decide), hpcF1, Function.update_of_ne (by decide), hpcF0, Function.update_of_ne (by decide),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcD0, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcC4, Function.update_of_ne (by decide), hpcC3, Function.update_of_ne (by decide),
              hpcC2o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcC1o _ (fun d => by fin_cases d <;> decide) (fun _ _ h => by cases h),
              hpcB3, Function.update_of_ne (by decide), hpcB2, Function.update_of_ne (by decide),
              hpcB1, Function.update_of_ne (by decide), Function.update_of_ne (by decide),
              hpcA4]; simp [agentOf]
      | k11 r e t =>
        have hstep_k11 : sG2.pc (k11Lane r e t) = sC2.pc (k11Lane r e t) := by
          rw [hpcG2, Function.update_of_ne (by intro h; cases h), hpcG1, Function.update_of_ne (by intro h; cases h), hpcG0, Function.update_of_ne (by intro h; cases h),
              hpcF2, Function.update_of_ne (by intro h; cases h), hpcF1, Function.update_of_ne (by intro h; cases h), hpcF0, Function.update_of_ne (by intro h; cases h),
              hpcE4, hpcE3, hpcE2, hpcE1,
              hpcD2, Function.update_of_ne (by intro h; cases h), Function.update_of_ne (by intro h; cases h),
              hpcD1, Function.update_of_ne (by intro h; cases h), Function.update_of_ne (by intro h; cases h),
              hpcD0, Function.update_of_ne (by intro h; cases h), Function.update_of_ne (by intro h; cases h),
              hpcC4, Function.update_of_ne (by intro h; cases h), hpcC3, Function.update_of_ne (by intro h; cases h)]
        change sG2.pc (k11Lane r e t) = none; rw [hstep_k11]
        fin_cases r <;> fin_cases e
        · rw [hpcC2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this)]; exact hpcC1k 0 t
        · exact hpcC2k 0 t
        · rw [hpcC2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this)]; exact hpcC1k 1 t
        · exact hpcC2k 1 t
        · rw [hpcC2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcC1o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcB3, Function.update_of_ne (by intro h; cases h), hpcB2, Function.update_of_ne (by intro h; cases h),
              hpcB1, Function.update_of_ne (by intro h; cases h), Function.update_of_ne (by intro h; cases h),
              hpcA4, Function.update_of_ne (by intro h; cases h), hpcA3, Function.update_of_ne (by intro h; cases h),
              hpcA2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this)]
          exact hpcA1k 0 t
        · rw [hpcC2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcC1o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcB3, Function.update_of_ne (by intro h; cases h), hpcB2, Function.update_of_ne (by intro h; cases h),
              hpcB1, Function.update_of_ne (by intro h; cases h), Function.update_of_ne (by intro h; cases h),
              hpcA4, Function.update_of_ne (by intro h; cases h), hpcA3, Function.update_of_ne (by intro h; cases h)]
          exact hpcA2k 0 t
        · rw [hpcC2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcC1o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcB3, Function.update_of_ne (by intro h; cases h), hpcB2, Function.update_of_ne (by intro h; cases h),
              hpcB1, Function.update_of_ne (by intro h; cases h), Function.update_of_ne (by intro h; cases h),
              hpcA4, Function.update_of_ne (by intro h; cases h), hpcA3, Function.update_of_ne (by intro h; cases h),
              hpcA2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this)]
          exact hpcA1k 1 t
        · rw [hpcC2o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcC1o _ (fun _ h => by cases h) (fun d _ h => by have := (Agent.thread.inj h).1; fin_cases d <;> simp [k11Cta, rankAt] at this),
              hpcB3, Function.update_of_ne (by intro h; cases h), hpcB2, Function.update_of_ne (by intro h; cases h),
              hpcB1, Function.update_of_ne (by intro h; cases h), Function.update_of_ne (by intro h; cases h),
              hpcA4, Function.update_of_ne (by intro h; cases h), hpcA3, Function.update_of_ne (by intro h; cases h)]
          exact hpcA2k 1 t
  -- Prove history indexing for i_read and i_deliv, and DataRace via eraseWorldBarrier_hb_same_node!
  have hprefix_read : ∃ tail, sE1.history = sB3.history ++ tail :=
    ⟨exC1 ++ exC2 ++ exC3 ++ exC4 ++ exD0 ++ exD1 ++ exD2 ++ exE1,
      by simp [hhE1, hhD2, hhD1, hhD0, hhC4, hhC3, hhC2, hhC1, List.append_assoc]⟩
  have hprefix_end : ∃ tail, sG2.history = sE2.history ++ tail :=
    ⟨exE3 ++ exE4 ++ exF0 ++ exF1 ++ exF2 ++ exG0 ++ exG1 ++ exG2,
      by simp [hhG2, hhG1, hhG0, hhF2, hhF1, hhF0, hhE4, hhE3, List.append_assoc]⟩
  obtain ⟨t1, ht1⟩ := hprefix_read
  obtain ⟨t2, ht2⟩ := hprefix_end
  have hlt_read : i_read < sB3.history.length := by
    by_contra hge
    have hnone := List.getElem?_eq_none (Nat.le_of_not_lt hge)
    rw [hread_B3] at hnone; cases hnone
  have hlt_deliv : i_deliv < sE2.history.length := by
    by_contra hge
    have hnone := List.getElem?_eq_none (Nat.le_of_not_lt hge)
    rw [hdel1] at hnone; cases hnone
  have hi_lt : i_read < i_deliv := by
    have hle : sB3.history.length ≤ sE1.history.length := by rw [ht1, List.length_append]; omega
    exact Nat.lt_of_lt_of_le hlt_read hle
  have hi_read : sG2.history[i_read]? = some (FinalFour.occurrence 3) := by
    have hE1 : sE1.history[i_read]? = some (FinalFour.occurrence 3) := by
      rw [ht1, List.getElem?_append_left hlt_read]; exact hread_B3
    have hE2 : sE2.history[i_read]? = some (FinalFour.occurrence 3) := by
      rw [hhE2, List.getElem?_append_left hi_lt]; exact hE1
    rw [ht2, List.getElem?_append_left (Nat.lt_trans hi_lt hlt_deliv)]; exact hE2
  have hi_deliv : sG2.history[i_deliv]? = some (.delivered (WorldBarrier.issuer 1) (transfer 1) o1.start) := by
    rw [ht2, List.getElem?_append_left hlt_deliv]; exact hdel1
  have hrace : DataRace L sG2.history := by
    refine ⟨i_read, i_deliv,
      FinalFour.occurrence 3, .delivered (WorldBarrier.issuer 1) (transfer 1) o1.start,
      dstOf 1, .load, .store, .plain, .plain, hi_lt, hi_read, hi_deliv,
      ?_, ?_, Or.inr rfl, fun h => h, ?_⟩
    · simp [Occurrence.access, FinalFour.occurrence, FinalFour.reads, FinalFour.slot, dstOf]
    · simp only [Occurrence.access, Event.accesses]
      left
    · intro hhb
      have hsame := eraseWorldBarrier_hb_same_node invG2.ok hhb _ _ hi_read hi_deliv
      simp [Occurrence.owner, FinalFour.occurrence, FinalFour.actor, WorldBarrier.issuer, Agent.rankOf] at hsame
  have hout3_final : readBF16 (sG2.mem.cell (FinalFour.output 3)) = some (addWords [bf16Zero, expected x 3 1]) := by
    rw [hfrG2 _ (by addr_ne), hfrG1 _ (by addr_ne), hfrG0 _ (by addr_ne),
        hfrF2 _ (by addr_ne), hfrF1 _ (by addr_ne), hfrF0 _ (by addr_ne),
        hfrE_D2 _ (fun q => (wb_nonDst_addr_ne q).2.2.2.2.1 3),
        hfrD2 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
        hfrD1 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
        hfrD0 _ (fun _ => by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne) (by addr_ne),
        hfrC_B3 _ (fun _ _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne) (fun _ _ => by addr_ne),
        hout3_B3, readBF16_payload]
    rfl
  exact ⟨_, sG2, hrun, hcomp, hrace, hout3_final⟩

/-- Concrete reachable `DataRace` on `eraseWorldBarrier tma w` for both `tma = false`
and `tma = true` and any inputs `x`. -/
theorem eraseWorldBarrier_race (tma : Bool) (x : Inputs) (w : CellWrites) :
    ∃ sched f, Run (eraseWorldBarrier tma w) ((eraseWorldBarrier tma w).initial (setup x bf16ZeroAmbient)) sched f ∧
      Complete f ∧ DataRace (eraseWorldBarrier tma w) f.history := by
  obtain ⟨sched, f, run, comp, race, _⟩ := eraseWorldBarrier_complete_counterexample tma x w
  exact ⟨sched, f, run, comp, race⟩

private theorem sample_stale_word_val :
    (addWords [bf16Zero, expected sampleInputs 3 1]).toRat? = some (7 : Rat) := by
  decide +kernel

private theorem sample_ref_3 : SignedOutputs.reference sampleValues 3 = (10 : ℝ) := by
  have h1 : ((SignedOutputs.result sampleInputs 3).toRat?).map (fun q : Rat => (q : ℝ)) =
      some (SignedOutputs.reference sampleValues 3) := by
    have eq : FinalFour.node (3 : Fin 4) = ((@finProdFinEquiv 2 2).symm (3 : Fin 4)).1 := rfl
    simp only [SignedOutputs.result, eq]
    apply FinalOutput.hierarchical_s7 (nodes := 2) (locals := 2) (3 : Fin 4) (0 : Fin 1) (0 : Fin 1)
      (SignedOutputs.tensor sampleValues) (fun q => sampleInputs q 3) (fun q => sampleValues q 3)
      (fun q => by fin_cases q <;> decide +kernel) _
      (fun n => by fin_cases n <;> constructor <;> first | trivial | (intro z; cases z <;> decide +kernel))
      (by constructor <;> first | trivial | (intro z; cases z <;> decide +kernel))
    intro q; simp [SignedOutputs.tensor]
  have h2 : (SignedOutputs.result sampleInputs 3).toRat? = some (10 : Rat) := by decide +kernel
  rw [h2] at h1
  simpa using (Option.some.inj h1).symm

/-- Signed (K-T06.2, #160). Concrete end-to-end wrong-output counterexample on `eraseWorldBarrier tma w`
for both `tma = false` and `tma = true`: on concrete inputs `[1, 2, 3, 4]`, there is a
`Complete` run of the full host transcription with only T06:398 removed that computes
`7` at `FinalFour.output 3` instead of the exact signed S7 reference `10` (and also
exhibits a concrete `DataRace` on `p2p[3, 0]`). -/
theorem eraseWorldBarrier_wrong_output (tma : Bool) (w : CellWrites) :
    ∃ sched f, Run (eraseWorldBarrier tma w) ((eraseWorldBarrier tma w).initial (setup sampleInputs bf16ZeroAmbient)) sched f ∧
      Complete f ∧
      DataRace (eraseWorldBarrier tma w) f.history ∧
      SignedOutputs.observation f 3 = some (7 : ℝ) ∧
      SignedOutputs.reference sampleValues 3 = (10 : ℝ) ∧
      SignedOutputs.observation f 3 ≠ some (SignedOutputs.reference sampleValues 3) := by
  obtain ⟨sched, f, run, comp, race, hout⟩ := eraseWorldBarrier_complete_counterexample tma sampleInputs w
  have hobs : SignedOutputs.observation f 3 = some (7 : ℝ) := by
    unfold SignedOutputs.observation
    rw [hout, Option.bind_some, sample_stale_word_val]
    simp
  have hne : SignedOutputs.observation f 3 ≠ some (SignedOutputs.reference sampleValues 3) := by
    rw [hobs, sample_ref_3]; intro h; have h1 : (7 : ℝ) = 10 := Option.some.inj h; norm_num at h1
  exact ⟨sched, f, run, comp, race, hobs, sample_ref_3, hne⟩

theorem eraseWorldBarrier_not_drf (tma : Bool) (x : Inputs) (w : CellWrites) :
    ¬ DRF (eraseWorldBarrier tma w) (setup x bf16ZeroAmbient) := by
  intro hdrf
  obtain ⟨sched, f, run, _, race⟩ := eraseWorldBarrier_race tma x w
  exact hdrf sched f run race

/-- Signed (K-T06.2, #160). Deleting only T06:398 refutes `ImplementsAll` on the full host launch. -/
theorem eraseWorldBarrier_not_implementsAll (tma : Bool) (w : CellWrites) :
    ¬ ImplementsAll (eraseWorldBarrier tma w) (setup sampleInputs bf16ZeroAmbient)
        (fun f => SignedOutputs.observation f 3 = some (SignedOutputs.reference sampleValues 3)) := by
  intro himp
  obtain ⟨sched, f, run, comp, _, _, _, hne⟩ := eraseWorldBarrier_wrong_output tma w
  exact hne (himp.2 sched f run comp)

theorem intact_excludes_world_race (tma : Bool) (x : Inputs) (w : CellWrites) :
    DRF (launch tma w) (setup x bf16ZeroAmbient) :=
  full_drf tma x w bf16ZeroAmbient

#axiomsClean eraseK11Acquire_race
#axiomsClean eraseK11Acquire_not_drf
#axiomsClean eraseK11Acquire_not_implementsAll
#axiomsClean intact_excludes_k11_race
#axiomsClean eraseWorldBarrier_complete_counterexample
#axiomsClean eraseWorldBarrier_race
#axiomsClean eraseWorldBarrier_wrong_output
#axiomsClean eraseWorldBarrier_not_drf
#axiomsClean eraseWorldBarrier_not_implementsAll
#axiomsClean intact_excludes_world_race

#print_trust_assumptions eraseK11Acquire_race
#print_trust_assumptions eraseWorldBarrier_wrong_output

end VeriTile.Bench.T06.FullHostNegative

#stmtSurfaceSubset VeriTile.Bench.T06.FullHostNegative.eraseWorldBarrier_not_implementsAll ⊆
  [VeriTile.Bench.T06.FullHost.setup, VeriTile.Bench.T06.FullHostNegative.bf16ZeroAmbient,
   VeriTile.Bench.T06.FullHostNegative.eraseWorldBarrier,
   VeriTile.Bench.T06.FullHostNegative.sampleInputs,
   VeriTile.Bench.T06.FullHostNegative.sampleValues, VeriTile.Bench.T06.SignedOutputs.observation,
   VeriTile.Bench.T06.SignedOutputs.reference, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.ImplementsAll]

#stmtSurfaceSubset VeriTile.Bench.T06.FullHostNegative.eraseWorldBarrier_wrong_output ⊆
  [VeriTile.Bench.T06.FullHost.setup, VeriTile.Bench.T06.FullHostNegative.bf16ZeroAmbient,
   VeriTile.Bench.T06.FullHostNegative.eraseWorldBarrier,
   VeriTile.Bench.T06.FullHostNegative.sampleInputs,
   VeriTile.Bench.T06.FullHostNegative.sampleValues, VeriTile.Bench.T06.SignedOutputs.observation,
   VeriTile.Bench.T06.SignedOutputs.reference, VeriTile.Dist.CellWrites, VeriTile.Dist.Complete,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DataRace,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T06.FullHostNegative.eraseK11Acquire_not_drf ⊆
  [VeriTile.Bench.T06.FullHost.setup, VeriTile.Bench.T06.FullHostNegative.bf16ZeroAmbient,
   VeriTile.Bench.T06.FullHostNegative.eraseK11Acquire, VeriTile.Bench.T06.LocalReduction.Inputs,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DRF]
