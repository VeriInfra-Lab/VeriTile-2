import VeriTile.Dist.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout
import bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

/-! Negative counterexamples for MoE D1 (`all_to_all_single_2d.py`, `#182`).

Both counterexamples operate on the exact 2-rank geometry `W = 2, M = 1, H = 1, count _ _ = 1`
using the same `Layout` primitives (`putTransfer`, `copyAllSeg`, `stageSendSeg`, `idleSeg`,
`tensor`, `compactLayout`), parameterized over arbitrary `reach : ShmemReach` (so both refute
`DRF` even under `.global`) and arbitrary `w : CellWrites`:

1. **Missing mid-barrier (`NoMid`, omitting `nvshmem_barrier_all_on_stream()` between
   `all_to_all_single_2d_kernel` and `cp_from_recv_buf`):**
   Constructs a complete S4 run where rank 1 executes `cp_from_recv_buf` before rank 0's
   `putmem_nbi_block` (`0 → 1`) is issued/delivered, proving BOTH a concrete `DataRace`
   (`¬ DRF`) on rank 1's `recv_buf[0]` AND a stale read (`output[0] = 0 ≠ 20`) refuting
   signed S7 `AllToAllV`.

2. **Missing trailing barrier on two consecutive calls (`NoTrail`, pinned
   `all_to_all_single_2d.py` Finding 2 at `D1:174-205`):**
   Retains the mid-call `nvshmem_barrier_all_on_stream()` in BOTH Call 1 and Call 2, while
   omitting the trailing barrier between Call 1's `cp_from_recv_buf` and Call 2's
   `send_buf` staging / `all_to_all_single_2d_kernel`. Constructs a complete S4 run where
   faster rank 0 passes Call 1's mid-barrier, copies Call 1's output, stages Call 2's
   `input2` (`40`) into `send_buf`, and delivers Call 2's `putmem_nbi_block` (`0 → 1`)
   into rank 1's `recv_buf[0]` immediately before slower rank 1 executes Call 1's
   `cp_from_recv_buf`, proving BOTH a concrete `DataRace` (`¬ DRF`) on rank 1's
   `recv_buf[0]` AND corrupted Call-1 output (`output1[0] = 40 ≠ 20`) refuting signed S7
   `AllToAllV`.

Zero `CountingEdge`s, zero `sorry`, `#print_trust_assumptions`: `none`. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Negatives
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
  (barCounter arriveEv waitEv participants)
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## Concrete 2-rank geometry and initial state -/

def negParams : Params := ⟨2, 1, 1, fun _ _ => 1⟩

def r0 : Fin 2 := ⟨0, by decide⟩
def r1 : Fin 2 := ⟨1, by decide⟩

abbrev a0 : Agent := rankAgent r0
abbrev a1 : Agent := rankAgent r1

theorem a0_ne_a1 : a0 ≠ a1 := by
  intro h; have := rankAgent_inj h; cases this

theorem a1_ne_a0 : a1 ≠ a0 := a0_ne_a1.symm

theorem negParams_cap : negParams.FitsCapacity := fun _ _ => Nat.le_refl 1

theorem negParams_width : 0 < negParams.H := by decide

/-- Initial 2-rank memory with distinct nonzero BF16 payloads for Call 1 (`send_buf`)
and Call 2 (`input2`), and zeroed `recv_buf` / `output` / `output1` / `output2`:
- Call 1 `send_buf`: rank 0 sends `10` to rank 0, `20` to rank 1;
                     rank 1 sends `50` to rank 0, `60` to rank 1.
- Call 2 `input2`:   rank 0 sends `30` to rank 0, `40` to rank 1;
                     rank 1 sends `70` to rank 0, `80` to rank 1. -/
noncomputable def negInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      | .global 0, { name := "send_buf" }, 0 => .of .bf16 (some 10)
      | .global 0, { name := "send_buf" }, 1 => .of .bf16 (some 20)
      | .global 1, { name := "send_buf" }, 0 => .of .bf16 (some 50)
      | .global 1, { name := "send_buf" }, 1 => .of .bf16 (some 60)
      | .global 0, { name := "input2" }, 0 => .of .bf16 (some 30)
      | .global 0, { name := "input2" }, 1 => .of .bf16 (some 40)
      | .global 1, { name := "input2" }, 0 => .of .bf16 (some 70)
      | .global 1, { name := "input2" }, 1 => .of .bf16 (some 80)
      | _, _, _ => .of .bf16 (some 0) }

private theorem putTransfer_src_eq (s d : Fin 2) :
    (negParams.putTransfer s d).src = [sendAddr s d.val] := by
  fin_cases s <;> fin_cases d <;> rfl

private theorem putTransfer_dst_eq (s d : Fin 2) :
    (negParams.putTransfer s d).dst = [recvAddr d s.val] := by
  fin_cases s <;> fin_cases d <;> rfl

private theorem putTransfer_completion_eq (s d : Fin 2) :
    (negParams.putTransfer s d).completion =
      some ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩ := rfl

private theorem putTransfer_nbi_eq (s d : Fin 2) :
    (negParams.putTransfer s d).nbi = true := rfl

private theorem deliverMemory_negPut (w : CellWrites) (s : Machine) (r d : Fin 2) (st old : Nat) :
    deliverMemory w s ⟨rankAgent r, negParams.putTransfer r d, st, none⟩
      ⟨.delivered (rankAgent r), .add, 1, .shmem .release⟩ old =
    w.put s.mem (recvAddr d r.val) (s.mem.cell (sendAddr r d.val)) := by
  simp only [deliverMemory, putTransfer_src_eq, putTransfer_dst_eq, Option.getD_none,
    List.map_cons, List.map_nil, List.zip_cons_cons, List.zip_nil_left,
    List.foldl_cons, List.foldl_nil, bumpMem]

/-! ## Generic S4 macro-step and non-HB helpers -/

private theorem update_update_self {α β : Type} [DecidableEq α] (f : α → β) (a : α) (x y : β) :
    Function.update (Function.update f a x) a y = Function.update f a y := by
  funext b
  by_cases hb : b = a
  · subst hb; simp [Function.update]
  · simp [Function.update, hb]

private def BalancedTrace (h : History) : Prop :=
  ∀ t : Transfer,
    (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) =
    (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .complete t))

private theorem balancedTrace_nil : BalancedTrace [] := fun _ => rfl

private theorem balancedTrace_append_segment {h : History} (hb : BalancedTrace h)
    (a : Agent) (rs ws : Set Addr) : BalancedTrace (h ++ [.segment a rs ws]) := by
  intro t
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
    List.append_nil]
  exact hb t

private theorem balancedTrace_append_nonTransfer {h : History} (hb : BalancedTrace h)
    (a : Agent) (x : Emission)
    (hni : ∀ t, x.event ≠ .initiate t) (hnc : ∀ t, x.event ≠ .complete t) :
    BalancedTrace (h ++ [.issued a x]) := by
  intro t
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
    List.countP_append, List.countP_cons, List.countP_nil, hni t, hnc t, decide_false,
    Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
  exact hb t

private theorem balancedTrace_append_putPair {h : History} (hb : BalancedTrace h)
    (a : Agent) (t₀ : Transfer) (st : Nat) :
    BalancedTrace (h ++ [.segment a ∅ ∅, .issued a ⟨a, .initiate t₀, .noValue⟩,
      .delivered a t₀ st]) := by
  intro t
  have h0 := hb t
  rw [List.filterMap_append, List.countP_append, List.countP_append, h0]
  simp only [List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
    List.countP_cons, List.countP_nil]
  by_cases ht : t₀ = t
  · subst ht; simp
  · simp [ht]

private theorem not_inFlight_of_balanced {h : History} (hb : BalancedTrace h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have heq : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) =
      (h.filterMap Occurrence.event?).countP (fun x => x.2 = .complete t) := hb t
  rw [heq, Nat.sub_self] at hpos
  omega

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (r1 : Run l s cs₁ t) (r2 : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction r1 with
  | nil _ => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem singleton_within (a : Agent) (e : Event) (d : AccessValue) :
    ∀ x ∈ ([⟨a, e, d⟩] : List Emission), x.actor.within a := by
  intro x hx
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  subst hx
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-! ### Explicit configuration-step helpers (zero metavariables) -/

private abbrev cfgSeg (l : Launch Nat) (s : Config Nat) (r : Fin 2) (pc : Nat)
    (seg : Segment) (m' : DistState) : Config Nat :=
  { mem := m'
    pending := s.pending
    history := s.history ++ [.segment (rankAgent r) (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc (rankAgent r) ((l.program (rankAgent r)).next pc s.mem).cursor }

private abbrev cfgPut (w : CellWrites) (s : Config Nat) (r d : Fin 2) (pcNext : Nat) : Config Nat :=
  { mem := w.put s.mem (recvAddr d r.val) (s.mem.cell (sendAddr r d.val))
    pending := []
    history := s.history ++ [.segment (rankAgent r) ∅ ∅,
      .issued (rankAgent r) ⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩,
      .delivered (rankAgent r) (negParams.putTransfer r d) (s.history.length + 1)]
    pc := Function.update s.pc (rankAgent r) (some (.ready pcNext)) }

private abbrev cfgArrive (s : Config Nat) (r : Fin 2) (pcNext : Nat) : Config Nat :=
  { mem := s.mem
    pending := []
    history := s.history ++ [.segment (rankAgent r) ∅ ∅,
      .issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩]
    pc := Function.update s.pc (rankAgent r) (some (.ready pcNext)) }

private abbrev cfgWait (s : Config Nat) (r : Fin 2) (thresh pcNext : Nat) : Config Nat :=
  { mem := s.mem
    pending := []
    history := s.history ++ [.segment (rankAgent r) ∅ ∅,
      .issued (rankAgent r) ⟨rankAgent r, waitEv thresh, .noValue⟩]
    pc := Function.update s.pc (rankAgent r) (some (.ready pcNext)) }

private abbrev cfgSegPlain (s : Config Nat) (r : Fin 2) (seg : Segment) (m' : DistState)
    (pcNext : Nat) : Config Nat :=
  { mem := m'
    pending := []
    history := s.history ++ [.segment (rankAgent r) (seg.reads s.mem) (seg.writes s.mem),
      .issued (rankAgent r) ⟨rankAgent r, .fence .plain, .noValue⟩]
    pc := Function.update s.pc (rankAgent r) (some (.ready pcNext)) }

/-- Macro-step: run one segment whose `seg.run s.mem = some m'` when `BalancedTrace s.history`. -/
private theorem macro_segment {l : Launch Nat} {s : Config Nat} {r : Fin 2} {pc : Nat}
    {seg : Segment} {m' : DistState}
    (hpc : s.pc (rankAgent r) = some (.ready pc))
    (hseg : seg = (l.program (rankAgent r)).segment pc)
    (hown : seg.agent = rankAgent r)
    (hacc : ∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem, AccessibleAt l.symm (rankAgent r) p)
    (hbal : BalancedTrace s.history)
    (hrun : seg.run s.mem = some m') :
    Run l s [.agent (rankAgent r)] (cfgSeg l s r pc seg m') := by
  refine .cons (step.segment hpc hseg hown ?_ hrun) (.nil _)
  intro p hp
  exact ⟨hacc p hp, not_inFlight_of_balanced hbal p⟩

/-- Macro-step: idle segment + initiate `negParams.putTransfer r d` + immediate delivery. -/
private theorem macro_put_deliver {l : Launch Nat} {s : Config Nat} {r d : Fin 2} {pc pcNext : Nat}
    (hsymm : l.symm = isSymm)
    (hpc : s.pc (rankAgent r) = some (.ready pc))
    (hpend : s.pending = [])
    (hseg : (l.program (rankAgent r)).segment pc = idleSeg (rankAgent r))
    (hnext : (l.program (rankAgent r)).next pc s.mem =
      .emitGroup ⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩ [] (fun _ => pcNext)) :
    Run l s [.agent (rankAgent r), .agent (rankAgent r), .delivery (s.history.length + 1)]
      (cfgPut l.cells s r d pcNext) := by
  let s1 : Config Nat :=
    { mem := s.mem
      pending := []
      history := s.history ++ [.segment (rankAgent r) ∅ ∅]
      pc := Function.update s.pc (rankAgent r)
        (some (.waiting ⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩ [] (fun _ => pcNext))) }
  have hstep1 : step l s (.agent (rankAgent r)) s1 := by
    have h := step.segment (l := l) (s := s) (a := rankAgent r) (pc := pc) (seg := idleSeg (rankAgent r))
      (mem := s.mem) hpc hseg.symm rfl (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [s1, idleSeg, hpend, hnext, Next.cursor] using h
  have haccInit : (Event.initiate (negParams.putTransfer r d)).AccessibleBy l.symm (rankAgent r) := by
    intro k p m hmem; simp [Event.accesses, putTransfer_nbi_eq] at hmem
  have hfreeInit : ∀ k p m, (k, p, m) ∈ (Event.initiate (negParams.putTransfer r d)).accesses →
      ¬ InFlight s1.toMachine.trace p := by
    intro k p m hmem; simp [Event.accesses, putTransfer_nbi_eq] at hmem
  have hnotFence : ¬ PendingFence s1.toMachine ⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩ := by
    rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩) <;> cases hev
  have hfireInit : Fire l s1.toMachine ⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩
      s.mem [⟨rankAgent r, negParams.putTransfer r d, s.history.length + 1, none⟩] none := by
    have h := Fire.initiate (l := l) (s := s1.toMachine) (rankAgent r) (negParams.putTransfer r d)
      (negParams.putTransfer_lengths r d)
    simpa [s1, putTransfer_nbi_eq] using h
  let m2 : Machine :=
    { mem := s.mem
      history := s1.history ++ [.issued (rankAgent r) ⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩]
      pending := [⟨rankAgent r, negParams.putTransfer r d, s.history.length + 1, none⟩] }
  have hfg : FireGroup l (rankAgent r) s1.toMachine
      [⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩] m2 [none] :=
    FireGroup.cons haccInit hfreeInit hnotFence hfireInit (FireGroup.nil m2)
  let s2 : Config Nat :=
    { mem := s.mem
      history := s.history ++ [.segment (rankAgent r) ∅ ∅,
        .issued (rankAgent r) ⟨rankAgent r, .initiate (negParams.putTransfer r d), .noValue⟩]
      pending := [⟨rankAgent r, negParams.putTransfer r d, s.history.length + 1, none⟩]
      pc := Function.update s.pc (rankAgent r) (some (.ready pcNext)) }
  have hstep2 : step l s1 (.agent (rankAgent r)) s2 := by
    have h := step.fire (l := l) (s := s1) (a := rankAgent r) (k := fun _ => pcNext)
      (by simp [s1]) (singleton_within _ _ _) hfg
    simpa [s1, s2, m2, List.append_assoc, update_update_self] using h
  let o : Outstanding := ⟨rankAgent r, negParams.putTransfer r d, s.history.length + 1, none⟩
  let b : Bump := ⟨.delivered (rankAgent r), .add, 1, .shmem .release⟩
  have hcnt : ∃ old, s2.count? l.initialCount (.delivered (rankAgent r)) = some old := ⟨_, rfl⟩
  obtain ⟨old, hold⟩ := hcnt
  have hstep3 : step l s2 (.delivery (s.history.length + 1)) (cfgPut l.cells s r d pcNext) := by
    have h := step.deliver (l := l) (s := s2) (pre := []) (post := []) (o := o) (b := b) (old := old)
      rfl rfl (fun _ => hold) (fun _ h => by cases h) (fun _ h => by cases h)
      (by rw [hsymm]; exact negParams.putTransfer_accessible r d)
      (fun _ _ _ _ _ h => by cases h)
    have hmem : deliverMemory l.cells s2.toMachine o b old =
        l.cells.put s.mem (recvAddr d r.val) (s.mem.cell (sendAddr r d.val)) :=
      deliverMemory_negPut l.cells s2.toMachine r d (s.history.length + 1) old
    simpa [s2, cfgPut, o, b, hmem, List.append_assoc] using h
  exact .cons hstep1 (.cons hstep2 (.cons hstep3 (.nil _)))

/-- Macro-step: idle segment + fire `arriveEv` (when `s.pending = []`). -/
private theorem macro_arrive {l : Launch Nat} {s : Config Nat} {r : Fin 2} {pc pcNext : Nat}
    (hpc : s.pc (rankAgent r) = some (.ready pc))
    (hpend : s.pending = [])
    (hseg : (l.program (rankAgent r)).segment pc = idleSeg (rankAgent r))
    (hnext : (l.program (rankAgent r)).next pc s.mem =
      .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => pcNext)) :
    Run l s [.agent (rankAgent r), .agent (rankAgent r)] (cfgArrive s r pcNext) := by
  let s1 : Config Nat :=
    { mem := s.mem
      pending := []
      history := s.history ++ [.segment (rankAgent r) ∅ ∅]
      pc := Function.update s.pc (rankAgent r)
        (some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => pcNext))) }
  have hstep1 : step l s (.agent (rankAgent r)) s1 := by
    have h := step.segment (l := l) (s := s) (a := rankAgent r) (pc := pc) (seg := idleSeg (rankAgent r))
      (mem := s.mem) hpc hseg.symm rfl (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [s1, idleSeg, hpend, hnext, Next.cursor] using h
  have hacc : arriveEv.AccessibleBy l.symm (rankAgent r) := by
    intro k p m hmem; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at hmem
  have hfree : ∀ k p m, (k, p, m) ∈ arriveEv.accesses → ¬ InFlight s1.toMachine.trace p := by
    intro k p m hmem; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at hmem
  have hnotFence : ¬ PendingFence s1.toMachine ⟨rankAgent r, arriveEv, .noValue⟩ := by
    rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> cases ho
  have hcnt : ∃ old, s1.count? l.initialCount barCounter = some old := ⟨_, rfl⟩
  obtain ⟨old, hold⟩ := hcnt
  have hfire : Fire l s1.toMachine ⟨rankAgent r, arriveEv, .noValue⟩ s.mem [] none := by
    have h := Fire.bump (l := l) (s := s1.toMachine) (rankAgent r)
      ⟨barCounter, .add, 1, .shmem .release⟩ old (fun _ => hold)
    simpa [s1, arriveEv, bumpMem, barCounter] using h
  let m2 : Machine :=
    { mem := s.mem
      history := s1.history ++ [.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩]
      pending := [] }
  have hfg : FireGroup l (rankAgent r) s1.toMachine [⟨rankAgent r, arriveEv, .noValue⟩] m2 [none] :=
    FireGroup.cons hacc hfree hnotFence hfire (FireGroup.nil m2)
  have hstep2 : step l s1 (.agent (rankAgent r)) (cfgArrive s r pcNext) := by
    have h := step.fire (l := l) (s := s1) (a := rankAgent r) (k := fun _ => pcNext)
      (by simp [s1]) (singleton_within _ _ _) hfg
    simpa [s1, m2, cfgArrive, List.append_assoc, update_update_self] using h
  exact .cons hstep1 (.cons hstep2 (.nil _))

/-- Macro-step: idle segment + fire `waitEv thresh`. -/
private theorem macro_wait {l : Launch Nat} {s : Config Nat} {r : Fin 2} {pc pcNext thresh old : Nat}
    (hpc : s.pc (rankAgent r) = some (.ready pc))
    (hpend : s.pending = [])
    (hseg : (l.program (rankAgent r)).segment pc = idleSeg (rankAgent r))
    (hnext : (l.program (rankAgent r)).next pc s.mem =
      .emitGroup ⟨rankAgent r, waitEv thresh, .noValue⟩ [] (fun _ => pcNext))
    (hcnt : (Machine.mk s.mem (s.history ++ [.segment (rankAgent r) ∅ ∅]) []).count? l.initialCount barCounter = some old)
    (hge : thresh ≤ old) :
    Run l s [.agent (rankAgent r), .agent (rankAgent r)] (cfgWait s r thresh pcNext) := by
  let s1 : Config Nat :=
    { mem := s.mem
      pending := []
      history := s.history ++ [.segment (rankAgent r) ∅ ∅]
      pc := Function.update s.pc (rankAgent r)
        (some (.waiting ⟨rankAgent r, waitEv thresh, .noValue⟩ [] (fun _ => pcNext))) }
  have hstep1 : step l s (.agent (rankAgent r)) s1 := by
    have h := step.segment (l := l) (s := s) (a := rankAgent r) (pc := pc) (seg := idleSeg (rankAgent r))
      (mem := s.mem) hpc hseg.symm rfl (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [s1, idleSeg, hpend, hnext, Next.cursor] using h
  have hacc : (waitEv thresh).AccessibleBy l.symm (rankAgent r) := by
    intro k p m hmem; simp [waitEv, Event.accesses, barCounter] at hmem
  have hfree : ∀ k p m, (k, p, m) ∈ (waitEv thresh).accesses → ¬ InFlight s1.toMachine.trace p := by
    intro k p m hmem; simp [waitEv, Event.accesses, barCounter] at hmem
  have hnotFence : ¬ PendingFence s1.toMachine ⟨rankAgent r, waitEv thresh, .noValue⟩ := by
    rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩) <;> cases hev
  have hfire : Fire l s1.toMachine ⟨rankAgent r, waitEv thresh, .noValue⟩ s.mem [] none := by
    have h := Fire.wait (l := l) (s := s1.toMachine) (rankAgent r) barCounter .ge thresh (.shmem .acquire)
      old hcnt hge
    simpa [s1, waitEv, barCounter] using h
  let m2 : Machine :=
    { mem := s.mem
      history := s1.history ++ [.issued (rankAgent r) ⟨rankAgent r, waitEv thresh, .noValue⟩]
      pending := [] }
  have hfg : FireGroup l (rankAgent r) s1.toMachine [⟨rankAgent r, waitEv thresh, .noValue⟩] m2 [none] :=
    FireGroup.cons hacc hfree hnotFence hfire (FireGroup.nil m2)
  have hstep2 : step l s1 (.agent (rankAgent r)) (cfgWait s r thresh pcNext) := by
    have h := step.fire (l := l) (s := s1) (a := rankAgent r) (k := fun _ => pcNext)
      (by simp [s1]) (singleton_within _ _ _) hfg
    simpa [s1, m2, cfgWait, List.append_assoc, update_update_self] using h
  exact .cons hstep1 (.cons hstep2 (.nil _))

/-- No `DirectHB` edge can run from a delivery to a sequential segment (for any launch,
history, cell, or agents): deliveries have `program? = none` and segments have `event? = none`. -/
private theorem no_directHB_delivered_to_segment {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {a0 a1 : Agent} {t : Transfer} {st : Nat} {rs ws : Set Addr}
    (hi : h[i]? = some (.delivered a0 t st))
    (hj : h[j]? = some (.segment a1 rs ws)) :
    ¬ DirectHB l h p i j := by
  rintro ⟨x, y, hx, hy, _, hdisj⟩
  rw [hi] at hx; cases hx
  rw [hj] at hy; cases hy
  rcases hdisj with ⟨_, hprog, _⟩ | hre | ⟨_, _, _, hy'⟩ | ⟨_, _, _, _, _, hy', _⟩ |
    hce | hbe | hqe
  · simp [Occurrence.program?] at hprog
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hre
    simp [hj, Occurrence.event?] at hdst
  · cases hy'
  · simp [Occurrence.event?] at hy'
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hce
    simp [hj, Occurrence.event?] at hdst
  · obtain ⟨_, _, _, _, hdst, _⟩ := hbe.target
    simp [hj, Occurrence.event?] at hdst
  · obtain ⟨_, _, _, _, hdst, _⟩ := hqe.target
    simp [hj, Occurrence.event?] at hdst

/-- Adjacent history positions `i` and `i + 1` are HB-ordered iff directly ordered. -/
private theorem not_hb_adjacent {P : Type} {l : Launch P} {h : History} {p : Addr} {i : Nat}
    (hnd : ¬ DirectHB l h p i (i + 1)) : ¬ HB l h p i (i + 1) := by
  intro hhb
  cases hhb with
  | single hd => exact hnd hd
  | tail h1 h2 =>
    have hlt1 : i < _ := HB.lt h1
    have hlt2 : _ < i + 1 := HB.lt (.single h2)
    omega

/-- In any history containing ONLY segments, self-owned transfer initiations, and transfer
deliveries (no barrier/wait/acquire events), every `HB` edge preserves `Occurrence.owner`. -/
private theorem hb_preserves_owner_no_sync {P : Type} {l : Launch P} {h : History} {p : Addr}
    (honly : ∀ o ∈ h,
      (∃ a rs ws, o = .segment a rs ws) ∨
      (∃ a t, o = .issued a ⟨a, .initiate t, .noValue⟩) ∨
      (∃ a t st, o = .delivered a t st)) :
    ∀ {i j : Nat}, HB l h p i j →
      (h[i]?.map Occurrence.owner) = (h[j]?.map Occurrence.owner) := by
  have hdir : ∀ {i j : Nat}, DirectHB l h p i j →
      (h[i]?.map Occurrence.owner) = (h[j]?.map Occurrence.owner) := by
    intro i j ⟨x, y, hx, hy, _, hdisj⟩
    have hxMem : x ∈ h := List.mem_of_getElem? hx
    have hyMem : y ∈ h := List.mem_of_getElem? hy
    have hnoWaitY : ∀ b c cmp n m, (h[j]? >>= Occurrence.event?) ≠ some (b, .wait c cmp n m) := by
      intro b c cmp n m hEq
      rw [hy] at hEq
      rcases honly y hyMem with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
        simp [Occurrence.event?] at hEq
    have hnoAcqY : ∀ o e c m, (h[j]? >>= Occurrence.event?) = some (o, e) → e.acquireOf? ≠ some (c, m) := by
      intro o e c m hEq hacq
      rw [hy] at hEq
      rcases honly y hyMem with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
      · simp [Occurrence.event?] at hEq
      · simp [Occurrence.event?] at hEq
        obtain ⟨_, rfl⟩ := hEq
        simp [Event.acquireOf?] at hacq
      · simp [Occurrence.event?] at hEq
        obtain ⟨_, rfl⟩ := hEq
        simp [Event.acquireOf?] at hacq
    rcases hdisj with ⟨a, hpx, hpy⟩ | hre | ⟨a, t, hix, rfl⟩ | ⟨a, b, c, m, _, hey, _, _, hsync⟩ |
      hce | hbe | hqe
    · have hox : x.owner = a := by
        rcases honly x hxMem with ⟨a', _, _, rfl⟩ | ⟨a', _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
          simp [Occurrence.program?, Occurrence.owner] at hpx ⊢ <;> exact hpx
      have hoy : y.owner = a := by
        rcases honly y hyMem with ⟨a', _, _, rfl⟩ | ⟨a', _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
          simp [Occurrence.program?, Occurrence.owner] at hpy ⊢ <;> exact hpy
      rw [hx, hy]; simp [hox, hoy]
    · obtain ⟨c, _, b, _, m', _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hre
      exact False.elim (hnoWaitY b c .ge _ m' hdst)
    · have hox : x.owner = a := by
        rcases honly x hxMem with ⟨_, _, _, rfl⟩ | ⟨a', _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
          simp [Occurrence.event?, Occurrence.owner] at hix ⊢
        exact hix.1
      rw [hx, hy]; simp only [Option.map_some, Option.some.injEq]; exact hox
    · obtain ⟨_, _, m', _, hacq, _⟩ := hsync
      have hbind : (h[j]? >>= Occurrence.event?) = some b := by rw [hy]; exact hey
      exact False.elim (hnoAcqY b.1 b.2 _ m' hbind hacq)
    · obtain ⟨_, _, b, c, _, _, cmp, n, m', _, _, _, hdst, _⟩ := hce
      exact False.elim (hnoWaitY b c cmp n m' hdst)
    · obtain ⟨b, c, n, m, hdst, _⟩ := hbe.target
      exact False.elim (hnoWaitY b c .ge n m hdst)
    · obtain ⟨o, e, c, m, hdst, hacq, _⟩ := hqe.target
      exact False.elim (hnoAcqY o e c m hdst hacq)
  intro i j hhb
  induction hhb with
  | single d => exact hdir d
  | tail _ d ih => exact ih.trans (hdir d)

/-! ## Negative 1: Missing mid-barrier (`NoMid`) -/

namespace NoMid

/-- Per-rank program WITHOUT the mid-call `nvshmem_barrier_all_on_stream()`:
- `pc = 0`: initiate `putTransfer r r0`
- `pc = 1`: initiate `putTransfer r r1`
- `pc = 2`: immediately unpack `copyAllSeg r "output"` and finish. -/
noncomputable def rankProgram (r : Fin 2) : AgentProgram Nat where
  segment
    | 2 => negParams.copyAllSeg r "output"
    | _ => idleSeg (rankAgent r)
  next
    | 0, _ => .emitGroup ⟨rankAgent r, .initiate (negParams.putTransfer r r0), .noValue⟩ [] (fun _ => 1)
    | 1, _ => .emitGroup ⟨rankAgent r, .initiate (negParams.putTransfer r r1), .noValue⟩ [] (fun _ => 2)
    | _, _ => .finish

noncomputable def launch (reach : ShmemReach) (w : CellWrites) : Launch Nat where
  program a := match a with
    | .cta ⟨r, [0]⟩ => if hr : r < 2 then rankProgram ⟨r, hr⟩ else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
    | _ => ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
  start a := if a ∈ participants 2 then some 0 else none
  symm := isSymm
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

private theorem program_rank (reach : ShmemReach) (w : CellWrites) (r : Fin 2) :
    (launch reach w).program (rankAgent r) = rankProgram r := by
  fin_cases r <;> rfl

private theorem copyAllSeg_acc (r : Fin 2) (outReg : RegionName) (m : DistState) :
    ∀ p ∈ (negParams.copyAllSeg r outReg).reads m ∪ (negParams.copyAllSeg r outReg).writes m,
      AccessibleAt isSymm (rankAgent r) p := by
  intro p hp
  rcases hp with hr | hw
  · obtain ⟨_, _, _, _, _, rfl⟩ := hr
    exact ⟨trivial, Or.inl rfl⟩
  · obtain ⟨_, _, _, _, _, rfl⟩ := hw
    exact ⟨trivial, Or.inl rfl⟩

/-- Concrete completed schedule where rank 1 executes `cp_from_recv_buf` BEFORE rank 0
issues or delivers `putmem_nbi_block (0 → 1)`:
1. Rank 1 puts `1 → 0` and `1 → 1` (both deliver).
2. Rank 1 immediately runs `copyAllSeg r1 "output"` (reading STALE `0` from `recv_buf[0]`,
   since rank 0 has not written it yet) and finishes.
3. Rank 0 puts `0 → 0` and `0 → 1` (both deliver, with `0 → 1` writing `20` to rank 1's
   `recv_buf[0]` AFTER rank 1's copy!).
4. Rank 0 runs `copyAllSeg r0 "output"` and finishes.

Proves BOTH a `DataRace` on rank 1's `recv_buf[0]` AND wrong S7 `AllToAllV` output (`0 ≠ 20`),
for arbitrary `reach : ShmemReach` (including `.global`) and arbitrary `w : CellWrites`. -/
theorem missing_mid_barrier_witness (reach : ShmemReach) (w : CellWrites) :
    ∃ cs f,
      Run (launch reach w) ((launch reach w).initial negInit) cs f ∧
      Complete f ∧
      DataRace (launch reach w) f.history ∧
      tensor (W := 2) (H := 1) f.mem "output" r1 (0, ⟨0, by decide⟩) = 0 ∧
      ¬ AllToAllV negParams.compactLayout
          (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output") := by
  let l := launch reach w
  have hsymm : l.symm = isSymm := rfl
  let s0 := l.initial negInit
  let sA := cfgPut w s0 r1 r0 1
  let sB := cfgPut w sA r1 r1 2
  let sC := cfgSeg l sB r1 2 (negParams.copyAllSeg r1 "output") (negParams.copyAllState r1 "output" sB.mem)
  let sD := cfgPut w sC r0 r0 1
  let sE := cfgPut w sD r0 r1 2
  let sF := cfgSeg l sE r0 2 (negParams.copyAllSeg r0 "output") (negParams.copyAllState r0 "output" sE.mem)
  have hpc0_1 : s0.pc a1 = some (.ready 0) := by simp [s0, l, launch, Launch.initial, participants, a1, r1]
  have hpc0_0 : s0.pc a0 = some (.ready 0) := by simp [s0, l, launch, Launch.initial, participants, a0, r0]
  have rA : Run l s0 _ sA := macro_put_deliver (l := l) (s := s0) (r := r1) (d := r0) (pc := 0) (pcNext := 1)
    hsymm hpc0_1 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbalA : BalancedTrace sA.history := by
    simpa [sA, cfgPut, s0, Launch.initial] using balancedTrace_append_putPair balancedTrace_nil a1
      (negParams.putTransfer r1 r0) 1
  have rB : Run l sA _ sB := macro_put_deliver (l := l) (s := sA) (r := r1) (d := r1) (pc := 1) (pcNext := 2)
    hsymm (by simp [sA]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbalB : BalancedTrace sB.history := balancedTrace_append_putPair hbalA a1 _ _
  have rC : Run l sB _ sC := macro_segment (l := l) (s := sB) (r := r1) (pc := 2)
    (seg := negParams.copyAllSeg r1 "output") (m' := negParams.copyAllState r1 "output" sB.mem)
    (by simp [sB]) (by rw [program_rank]; rfl) rfl (copyAllSeg_acc r1 "output" sB.mem) hbalB rfl
  have hbalC : BalancedTrace sC.history := balancedTrace_append_segment hbalB a1 _ _
  have hpcC_0 : sC.pc a0 = some (.ready 0) := by
    simp [sC, sB, sA, Function.update_of_ne a0_ne_a1, hpc0_0]
  have rD : Run l sC _ sD := macro_put_deliver (l := l) (s := sC) (r := r0) (d := r0) (pc := 0) (pcNext := 1)
    hsymm hpcC_0 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbalD : BalancedTrace sD.history := balancedTrace_append_putPair hbalC a0 _ _
  have rE : Run l sD _ sE := macro_put_deliver (l := l) (s := sD) (r := r0) (d := r1) (pc := 1) (pcNext := 2)
    hsymm (by simp [sD]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbalE : BalancedTrace sE.history := balancedTrace_append_putPair hbalD a0 _ _
  have rF : Run l sE _ sF := macro_segment (l := l) (s := sE) (r := r0) (pc := 2)
    (seg := negParams.copyAllSeg r0 "output") (m' := negParams.copyAllState r0 "output" sE.mem)
    (by simp [sE]) (by rw [program_rank]; rfl) rfl (copyAllSeg_acc r0 "output" sE.mem) hbalE rfl
  have hrun : Run l s0 _ sF :=
    run_append (run_append (run_append (run_append (run_append rA rB) rC) rD) rE) rF
  -- Complete sF
  have hcomp : Complete sF := by
    refine ⟨fun a => ?_, fun _ h => by cases h⟩
    by_cases ha0 : a = a0
    · subst ha0; simp [sF, l, program_rank, rankProgram, Next.cursor]
    · by_cases ha1 : a = a1
      · subst ha1; simp [sF, sE, sD, sC, Function.update_of_ne a1_ne_a0, l,
          program_rank, rankProgram, Next.cursor]
      · have hnot : a ∉ participants 2 := by
          intro hm; simp [participants] at hm
          rcases hm with h | h <;> [exact ha0 h.symm; exact ha1 h.symm]
        simp [sF, sE, sD, sC, sB, sA, Function.update_of_ne ha0, Function.update_of_ne ha1,
          s0, l, launch, Launch.initial, hnot]
  -- Exact history shape (length 14)
  have hhist : sF.history =
      [.segment a1 ∅ ∅, .issued a1 ⟨a1, .initiate (negParams.putTransfer r1 r0), .noValue⟩,
       .delivered a1 (negParams.putTransfer r1 r0) 1,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .initiate (negParams.putTransfer r1 r1), .noValue⟩,
       .delivered a1 (negParams.putTransfer r1 r1) 4,
       .segment a1 (negParams.copyAllReads r1) (negParams.copyAllWrites r1 "output"),
       .segment a0 ∅ ∅, .issued a0 ⟨a0, .initiate (negParams.putTransfer r0 r0), .noValue⟩,
       .delivered a0 (negParams.putTransfer r0 r0) 8,
       .segment a0 ∅ ∅, .issued a0 ⟨a0, .initiate (negParams.putTransfer r0 r1), .noValue⟩,
       .delivered a0 (negParams.putTransfer r0 r1) 11,
       .segment a0 (negParams.copyAllReads r0) (negParams.copyAllWrites r0 "output")] := by
    simp [sF, sE, sD, sC, sB, sA, s0, Launch.initial, Params.copyAllSeg]
  -- DataRace between index 6 (a1 copyAllSeg reading recvAddr r1 0) and index 12 (a0 delivered put 0→1 writing recvAddr r1 0)
  have hrace : DataRace l sF.history := by
    let p : Addr := recvAddr r1 0
    have h6 : sF.history[6]? = some (.segment a1 (negParams.copyAllReads r1) (negParams.copyAllWrites r1 "output")) := by
      rw [hhist]; rfl
    have h12 : sF.history[12]? = some (.delivered a0 (negParams.putTransfer r0 r1) 11) := by
      rw [hhist]; rfl
    have hacc6 : (Occurrence.segment a1 (negParams.copyAllReads r1) (negParams.copyAllWrites r1 "output")).access p .load .plain :=
      ⟨r0, 0, by decide, 0, by decide, rfl⟩
    have hacc12 : (Occurrence.delivered a0 (negParams.putTransfer r0 r1) 11).access p .store .plain := by
      simp [Occurrence.access, Event.accesses, putTransfer_dst_eq, p, r0]
    have hnoHB : ¬ HB l sF.history p 6 12 := by
      intro hhb
      have honly : ∀ o ∈ sF.history,
          (∃ a rs ws, o = .segment a rs ws) ∨
          (∃ a t, o = .issued a ⟨a, .initiate t, .noValue⟩) ∨
          (∃ a t st, o = .delivered a t st) := by
        rw [hhist]
        intro o ho
        simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
        rcases ho with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · exact Or.inl ⟨_, _, _, rfl⟩
        · exact Or.inr (Or.inl ⟨_, _, rfl⟩)
        · exact Or.inr (Or.inr ⟨_, _, _, rfl⟩)
        · exact Or.inl ⟨_, _, _, rfl⟩
        · exact Or.inr (Or.inl ⟨_, _, rfl⟩)
        · exact Or.inr (Or.inr ⟨_, _, _, rfl⟩)
        · exact Or.inl ⟨_, _, _, rfl⟩
        · exact Or.inl ⟨_, _, _, rfl⟩
        · exact Or.inr (Or.inl ⟨_, _, rfl⟩)
        · exact Or.inr (Or.inr ⟨_, _, _, rfl⟩)
        · exact Or.inl ⟨_, _, _, rfl⟩
        · exact Or.inr (Or.inl ⟨_, _, rfl⟩)
        · exact Or.inr (Or.inr ⟨_, _, _, rfl⟩)
        · exact Or.inl ⟨_, _, _, rfl⟩
      have hown := hb_preserves_owner_no_sync honly hhb
      rw [h6, h12] at hown
      simp [Occurrence.owner] at hown
      exact a1_ne_a0 hown
    refine ⟨6, 12, _, _, p, .load, .store, .plain, .plain, by decide, h6, h12,
      hacc6, hacc12, Or.inr rfl, ?_, hnoHB⟩
    simp [Mode.AtomicFor]
  -- Exact stale output cell: sF.mem.cell (regAddr r1 "output" 0) = .of .bf16 (some 0)
  have hout0 : sF.mem.cell (regAddr r1 "output" 0) = .of .bf16 (some 0) := by
    have hF_frame : sF.mem.cell (regAddr r1 "output" 0) = sE.mem.cell (regAddr r1 "output" 0) :=
      Params.copyAllState_cell_frame negParams negParams_width r0 plainRegion_output sE.mem
        (fun ⟨_, _, _, _, _, heq⟩ => by have := congrArg Addr.space heq; simp [regAddr, r0, r1] at this)
    have hE_frame : sE.mem.cell (regAddr r1 "output" 0) = sD.mem.cell (regAddr r1 "output" 0) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    have hD_frame : sD.mem.cell (regAddr r1 "output" 0) = sC.mem.cell (regAddr r1 "output" 0) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    have hC_hit : sC.mem.cell (regAddr r1 "output" 0) = sB.mem.cell (recvAddr r1 0) := by
      have h := Params.copyAllState_cell_hit negParams negParams_width r1 plainRegion_output sB.mem
        r0 0 (by decide) 0 (by decide)
      simpa [Params.recvOffset, prefixSum, negParams, r0, r1] using h
    have hB_frame : sB.mem.cell (recvAddr r1 0) = sA.mem.cell (recvAddr r1 0) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.offset h; simp [recvAddr, r1] at this)
    have hA_frame : sA.mem.cell (recvAddr r1 0) = negInit.cell (recvAddr r1 0) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.space h; simp [recvAddr, r0, r1] at this)
    rw [hF_frame, hE_frame, hD_frame, hC_hit, hB_frame, hA_frame]
    rfl
  have htens : tensor (W := 2) (H := 1) sF.mem "output" r1 (0, ⟨0, by decide⟩) = 0 := by
    change ((sF.mem.cell (regAddr r1 "output" 0)).readAs .bf16).join.getD 0 = 0
    rw [hout0]; rfl
  have hnotS7 : ¬ AllToAllV negParams.compactLayout
      (tensor (W := 2) (H := 1) negInit "send_buf")
      (tensor (W := 2) (H := 1) sF.mem "output") := by
    intro hS7
    have hspec := hS7 r0 r1 0 (by decide) ⟨0, by decide⟩
    have hsrc : tensor (W := 2) (H := 1) negInit "send_buf" r0 (negParams.compactLayout.sendOffset r0 r1 + 0, ⟨0, by decide⟩) = 20 := by
      change ((negInit.cell (sendAddr r0 1)).readAs .bf16).join.getD 0 = 20
      rfl
    have hdst : tensor (W := 2) (H := 1) sF.mem "output" r1 (negParams.compactLayout.recvOffset r1 r0 + 0, ⟨0, by decide⟩) = 0 := by
      simpa [Params.compactLayout, Params.recvOffset, prefixSum, negParams, r0, r1] using htens
    rw [hsrc, hdst] at hspec
    norm_num at hspec
  exact ⟨_, sF, hrun, hcomp, hrace, htens, hnotS7⟩

/-- Omitting the mid-call barrier refutes `DRF` for every `reach` (including `.global`)
and every `w : CellWrites`. -/
theorem missing_mid_barrier_not_drf (reach : ShmemReach) (w : CellWrites) :
    ¬ DRF (launch reach w) negInit := by
  intro hdrf
  obtain ⟨cs, f, hrun, _, hrace, _⟩ := missing_mid_barrier_witness reach w
  exact hdrf cs f hrun hrace

end NoMid

/-! ## Negative 2: Missing trailing barrier on two consecutive calls (`NoTrail`, Finding 2) -/

namespace NoTrail

/-- Per-rank two-call program WITH both mid-call `nvshmem_barrier_all_on_stream()` barriers
(rounds 1 and 2 on `barCounter`), but WITHOUT the trailing barrier between Call 1's
`cp_from_recv_buf` and Call 2's `send_buf` staging / `all_to_all_single_2d_kernel`
(exact pinned `all_to_all_single_2d.py` Finding 2 at `D1:174-205`):
- `pc = 0, 1`: Call-1 puts `r → 0`, `r → 1`
- `pc = 2, 3`: Call-1 mid-barrier (`arriveEv`, `waitEv 2`)
- `pc = 4`: Call-1 `copyAllSeg r "output1"` (NO trailing barrier!)
- `pc = 5`: Call-2 `stageSendSeg r "input2"` (overwrites `send_buf` from `"input2"`)
- `pc = 6, 7`: Call-2 puts `r → 0`, `r → 1`
- `pc = 8, 9`: Call-2 mid-barrier (`arriveEv`, `waitEv 4`)
- `pc = 10`: Call-2 `copyAllSeg r "output2"` and finish. -/
noncomputable def rankProgram (r : Fin 2) : AgentProgram Nat where
  segment
    | 4 => negParams.copyAllSeg r "output1"
    | 5 => negParams.stageSendSeg r "input2"
    | 10 => negParams.copyAllSeg r "output2"
    | _ => idleSeg (rankAgent r)
  next
    | 0, _ => .emitGroup ⟨rankAgent r, .initiate (negParams.putTransfer r r0), .noValue⟩ [] (fun _ => 1)
    | 1, _ => .emitGroup ⟨rankAgent r, .initiate (negParams.putTransfer r r1), .noValue⟩ [] (fun _ => 2)
    | 2, _ => .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => 3)
    | 3, _ => .emitGroup ⟨rankAgent r, waitEv 2, .noValue⟩ [] (fun _ => 4)
    | 4, _ => .emitGroup ⟨rankAgent r, .fence .plain, .noValue⟩ [] (fun _ => 5)
    | 5, _ => .emitGroup ⟨rankAgent r, .fence .plain, .noValue⟩ [] (fun _ => 6)
    | 6, _ => .emitGroup ⟨rankAgent r, .initiate (negParams.putTransfer r r0), .noValue⟩ [] (fun _ => 7)
    | 7, _ => .emitGroup ⟨rankAgent r, .initiate (negParams.putTransfer r r1), .noValue⟩ [] (fun _ => 8)
    | 8, _ => .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => 9)
    | 9, _ => .emitGroup ⟨rankAgent r, waitEv 4, .noValue⟩ [] (fun _ => 10)
    | _, _ => .finish

noncomputable def launch (reach : ShmemReach) (w : CellWrites) : Launch Nat where
  program a := match a with
    | .cta ⟨r, [0]⟩ => if hr : r < 2 then rankProgram ⟨r, hr⟩ else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
    | _ => ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
  start a := if a ∈ participants 2 then some 0 else none
  symm := isSymm
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = barCounter then some (participants 2) else none
  cells := w

private theorem program_rank (reach : ShmemReach) (w : CellWrites) (r : Fin 2) :
    (launch reach w).program (rankAgent r) = rankProgram r := by
  fin_cases r <;> rfl

private theorem copyAllSeg_acc (r : Fin 2) (outReg : RegionName) (m : DistState) :
    ∀ p ∈ (negParams.copyAllSeg r outReg).reads m ∪ (negParams.copyAllSeg r outReg).writes m,
      AccessibleAt isSymm (rankAgent r) p := by
  intro p hp
  rcases hp with hr | hw
  · obtain ⟨_, _, _, _, _, rfl⟩ := hr
    exact ⟨trivial, Or.inl rfl⟩
  · obtain ⟨_, _, _, _, _, rfl⟩ := hw
    exact ⟨trivial, Or.inl rfl⟩

private theorem stageSendSeg_acc (r : Fin 2) (m : DistState) :
    ∀ p ∈ (negParams.stageSendSeg r "input2").reads m ∪ (negParams.stageSendSeg r "input2").writes m,
      AccessibleAt isSymm (rankAgent r) p := by
  intro p hp
  rcases hp with hr | hw
  · obtain ⟨_, _, rfl⟩ := hr
    exact ⟨trivial, Or.inl rfl⟩
  · obtain ⟨_, _, rfl⟩ := hw
    exact ⟨trivial, Or.inl rfl⟩

/-- Macro-step: execute a segment followed by a local plain fence advancing `pc → pcNext`. -/
private theorem macro_seg_plain {l : Launch Nat} {s : Config Nat} {r : Fin 2} {pc pcNext : Nat}
    {seg : Segment} {m' : DistState}
    (hpc : s.pc (rankAgent r) = some (.ready pc))
    (hpend : s.pending = [])
    (hbal : BalancedTrace s.history)
    (hseg : seg = (l.program (rankAgent r)).segment pc)
    (hown : seg.agent = rankAgent r)
    (hacc : ∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem, AccessibleAt l.symm (rankAgent r) p)
    (hrun : seg.run s.mem = some m')
    (hnext : (l.program (rankAgent r)).next pc s.mem =
      .emitGroup ⟨rankAgent r, .fence .plain, .noValue⟩ [] (fun _ => pcNext)) :
    Run l s [.agent (rankAgent r), .agent (rankAgent r)] (cfgSegPlain s r seg m' pcNext) := by
  let s1 : Config Nat :=
    { mem := m'
      pending := []
      history := s.history ++ [.segment (rankAgent r) (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc (rankAgent r)
        (some (.waiting ⟨rankAgent r, .fence .plain, .noValue⟩ [] (fun _ => pcNext))) }
  have hstep1 : step l s (.agent (rankAgent r)) s1 := by
    have h := step.segment (l := l) (s := s) (a := rankAgent r) (pc := pc) (seg := seg) (mem := m')
      hpc hseg hown (fun p hp => ⟨hacc p hp, not_inFlight_of_balanced hbal p⟩) hrun
    simpa [s1, hpend, hnext, Next.cursor] using h
  have haccF : (Event.fence .plain).AccessibleBy l.symm (rankAgent r) := by
    intro k p m hmem; simp [Event.accesses] at hmem
  have hfreeF : ∀ k p m, (k, p, m) ∈ (Event.fence .plain).accesses → ¬ InFlight s1.toMachine.trace p := by
    intro k p m hmem; simp [Event.accesses] at hmem
  have hnotFence : ¬ PendingFence s1.toMachine ⟨rankAgent r, .fence .plain, .noValue⟩ := by
    rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩) <;> cases hev
  let m2 : Machine :=
    { mem := m'
      history := s1.history ++ [.issued (rankAgent r) ⟨rankAgent r, .fence .plain, .noValue⟩]
      pending := [] }
  have hfg : FireGroup l (rankAgent r) s1.toMachine [⟨rankAgent r, .fence .plain, .noValue⟩] m2 [none] :=
    FireGroup.cons haccF hfreeF hnotFence (Fire.fence (rankAgent r) .plain) (FireGroup.nil m2)
  have hstep2 : step l s1 (.agent (rankAgent r)) (cfgSegPlain s r seg m' pcNext) := by
    have h := step.fire (l := l) (s := s1) (a := rankAgent r) (k := fun _ => pcNext)
      (by simp [s1]) (singleton_within _ _ _) hfg
    simpa [s1, m2, cfgSegPlain, List.append_assoc, update_update_self] using h
  exact .cons hstep1 (.cons hstep2 (.nil _))

private theorem count?_barCounter_append_seg (l : Launch Nat) (m : DistState) (h : History)
    (a : Agent) (rs ws : Set Addr) :
    (Machine.mk m (h ++ [.segment a rs ws]) []).count? l.initialCount barCounter =
    (Machine.mk m h []).count? l.initialCount barCounter := by
  simp [Machine.count?, Machine.trace, barCounter, List.filterMap_append, Occurrence.event?]

private theorem count?_barCounter_eval (l : Launch Nat) (m : DistState) (h : History)
    (hinit : l.initialCount barCounter = 0) :
    (Machine.mk m h []).count? l.initialCount barCounter =
    some ((h.filterMap Occurrence.event?).foldl
      (fun acc ae => match ae.2.bump? with
        | some b => if b.counter = barCounter then b.op.apply acc b.amount else acc
        | none => acc) 0) := by
  unfold Machine.count? Machine.trace Counter.value
  rw [show (barCounter : Counter) = .rendezvous 1 from rfl] at hinit ⊢
  simp only [hinit]
  rfl

set_option maxHeartbeats 800000 in
/-- Concrete completed two-call schedule exposing pinned `all_to_all_single_2d.py` Finding 2:
1. Both ranks issue and deliver all Call-1 puts (`0→0`, `0→1`, `1→0`, `1→1`).
2. Both ranks arrive at and pass Call-1's mid-call barrier (`barCounter ≥ 2`).
3. Faster rank 0 executes Call-1 `copyAllSeg r0 "output1"`, stages Call-2 `input2` into
   rank 0's `send_buf`, and issues + delivers Call-2 puts `0→0` and **`0→1`** (overwriting
   rank 1's `recv_buf[0]` from Call-1's `20` to Call-2's `40`!).
4. Immediately after `delivered a0 putTransfer r0 r1` (at adjacent indices `29` and `30`!),
   slower rank 1 executes Call-1 `copyAllSeg r1 "output1"`, reading Call-2's `40` into
   rank 1's `output1[0]`!
5. Both ranks complete Call 2 cleanly (`stageSendSeg`, puts `1→0`, `1→1`, Call-2 mid-barrier
   `barCounter ≥ 4`, Call-2 `copyAllSeg r "output2"`, finish).

Proves BOTH a `DataRace` on rank 1's `recv_buf[0]` (adjacent indices, `¬ HB` via
`no_directHB_delivered_to_segment`) AND corrupted Call-1 output (`output1[0] = 40 ≠ 20`),
for arbitrary `reach : ShmemReach` (including `.global`) and arbitrary `w : CellWrites`. -/
theorem missing_trailing_barrier_witness (reach : ShmemReach) (w : CellWrites) :
    ∃ cs f,
      Run (launch reach w) ((launch reach w).initial negInit) cs f ∧
      Complete f ∧
      DataRace (launch reach w) f.history ∧
      tensor (W := 2) (H := 1) f.mem "output1" r1 (0, ⟨0, by decide⟩) = 40 ∧
      ¬ AllToAllV negParams.compactLayout
          (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output1") := by
  let l := launch reach w
  have hsymm : l.symm = isSymm := rfl
  have hinitBar : l.initialCount barCounter = 0 := rfl
  let s0 := l.initial negInit
  let s1 := cfgPut w s0 r0 r0 1
  let s2 := cfgPut w s1 r0 r1 2
  let s3 := cfgPut w s2 r1 r0 1
  let s4 := cfgPut w s3 r1 r1 2
  let s5 := cfgArrive s4 r0 3
  let s6 := cfgArrive s5 r1 3
  let s7 := cfgWait s6 r0 2 4
  let s8 := cfgWait s7 r1 2 4
  let s9 := cfgSegPlain s8 r0 (negParams.copyAllSeg r0 "output1") (negParams.copyAllState r0 "output1" s8.mem) 5
  let s10 := cfgSegPlain s9 r0 (negParams.stageSendSeg r0 "input2") (negParams.stageSendState r0 "input2" s9.mem) 6
  let s11 := cfgPut w s10 r0 r0 7
  let s12 := cfgPut w s11 r0 r1 8
  let s13 := cfgSegPlain s12 r1 (negParams.copyAllSeg r1 "output1") (negParams.copyAllState r1 "output1" s12.mem) 5
  let s14 := cfgSegPlain s13 r1 (negParams.stageSendSeg r1 "input2") (negParams.stageSendState r1 "input2" s13.mem) 6
  let s15 := cfgPut w s14 r1 r0 7
  let s16 := cfgPut w s15 r1 r1 8
  let s17 := cfgArrive s16 r0 9
  let s18 := cfgArrive s17 r1 9
  let s19 := cfgWait s18 r0 4 10
  let s20 := cfgWait s19 r1 4 10
  let s21 := cfgSeg l s20 r0 10 (negParams.copyAllSeg r0 "output2") (negParams.copyAllState r0 "output2" s20.mem)
  let s22 := cfgSeg l s21 r1 10 (negParams.copyAllSeg r1 "output2") (negParams.copyAllState r1 "output2" s21.mem)
  have hpc0_0 : s0.pc a0 = some (.ready 0) := by simp [s0, l, launch, Launch.initial, participants, a0, r0]
  have hpc0_1 : s0.pc a1 = some (.ready 0) := by simp [s0, l, launch, Launch.initial, participants, a1, r1]
  -- Call-1 puts: 0→0, 0→1, 1→0, 1→1
  have r1_00 : Run l s0 _ s1 := macro_put_deliver (l := l) (s := s0) (r := r0) (d := r0) (pc := 0) (pcNext := 1)
    hsymm hpc0_0 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal1 : BalancedTrace s1.history := by
    simpa [s1, cfgPut, s0, Launch.initial] using balancedTrace_append_putPair balancedTrace_nil a0
      (negParams.putTransfer r0 r0) 1
  have r1_01 : Run l s1 _ s2 := macro_put_deliver (l := l) (s := s1) (r := r0) (d := r1) (pc := 1) (pcNext := 2)
    hsymm (by simp [s1]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal2 : BalancedTrace s2.history := balancedTrace_append_putPair hbal1 a0 _ _
  have hpc2_1 : s2.pc a1 = some (.ready 0) := by
    simp [s2, s1, Function.update_of_ne a1_ne_a0, hpc0_1]
  have r1_10 : Run l s2 _ s3 := macro_put_deliver (l := l) (s := s2) (r := r1) (d := r0) (pc := 0) (pcNext := 1)
    hsymm hpc2_1 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal3 : BalancedTrace s3.history := balancedTrace_append_putPair hbal2 a1 _ _
  have r1_11 : Run l s3 _ s4 := macro_put_deliver (l := l) (s := s3) (r := r1) (d := r1) (pc := 1) (pcNext := 2)
    hsymm (by simp [s3]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal4 : BalancedTrace s4.history := balancedTrace_append_putPair hbal3 a1 _ _
  -- Call-1 mid-barrier: a0 arrive, a1 arrive, a0 wait 2, a1 wait 2
  have hpc4_0 : s4.pc a0 = some (.ready 2) := by
    simp [s4, s3, s2, Function.update_of_ne a0_ne_a1]
  have rArr0_1 : Run l s4 _ s5 := macro_arrive (l := l) (s := s4) (r := r0) (pc := 2) (pcNext := 3)
    hpc4_0 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal5 : BalancedTrace s5.history := by
    simpa [s5, cfgArrive, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal4 a0 ∅ ∅) a0
        ⟨a0, arriveEv, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have hpc5_1 : s5.pc a1 = some (.ready 2) := by
    simp [s5, s4, Function.update_of_ne a1_ne_a0]
  have rArr1_1 : Run l s5 _ s6 := macro_arrive (l := l) (s := s5) (r := r1) (pc := 2) (pcNext := 3)
    hpc5_1 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal6 : BalancedTrace s6.history := by
    simpa [s6, cfgArrive, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal5 a1 ∅ ∅) a1
        ⟨a1, arriveEv, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have hcnt6 : (Machine.mk s6.mem (s6.history ++ [.segment a0 ∅ ∅]) []).count? l.initialCount barCounter = some 2 := by
    rw [count?_barCounter_append_seg, count?_barCounter_eval l _ _ hinitBar]
    simp [s6, s5, s4, s3, s2, s1, s0, Launch.initial, Occurrence.event?,
      Event.bump?, arriveEv, barCounter, SignalOp.apply, putTransfer_completion_eq]
  have hpc6_0 : s6.pc a0 = some (.ready 3) := by
    simp [s6, s5, Function.update_of_ne a0_ne_a1]
  have rWait0_1 : Run l s6 _ s7 := macro_wait (l := l) (s := s6) (r := r0) (pc := 3) (pcNext := 4) (thresh := 2) (old := 2)
    hpc6_0 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl) hcnt6 (Nat.le_refl 2)
  have hbal7 : BalancedTrace s7.history := by
    simpa [s7, cfgWait, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal6 a0 ∅ ∅) a0
        ⟨a0, waitEv 2, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have hcnt7 : (Machine.mk s7.mem (s7.history ++ [.segment a1 ∅ ∅]) []).count? l.initialCount barCounter = some 2 := by
    rw [count?_barCounter_append_seg, count?_barCounter_eval l _ _ hinitBar]
    simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, Occurrence.event?,
      Event.bump?, arriveEv, waitEv, barCounter, SignalOp.apply, putTransfer_completion_eq]
  have hpc7_1 : s7.pc a1 = some (.ready 3) := by
    simp [s7, s6, Function.update_of_ne a1_ne_a0]
  have rWait1_1 : Run l s7 _ s8 := macro_wait (l := l) (s := s7) (r := r1) (pc := 3) (pcNext := 4) (thresh := 2) (old := 2)
    hpc7_1 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl) hcnt7 (Nat.le_refl 2)
  have hbal8 : BalancedTrace s8.history := by
    simpa [s8, cfgWait, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal7 a1 ∅ ∅) a1
        ⟨a1, waitEv 2, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  -- Faster rank 0 runs Call-1 copy1, Call-2 stageSendSeg, Call-2 puts 0→0 and 0→1!
  have hpc8_0 : s8.pc a0 = some (.ready 4) := by
    simp [s8, s7, Function.update_of_ne a0_ne_a1]
  have rCopy0_1 : Run l s8 _ s9 := macro_seg_plain (l := l) (s := s8) (r := r0) (pc := 4) (pcNext := 5)
    (seg := negParams.copyAllSeg r0 "output1") (m' := negParams.copyAllState r0 "output1" s8.mem)
    hpc8_0 rfl hbal8 (by rw [program_rank]; rfl) rfl (copyAllSeg_acc r0 "output1" s8.mem) rfl
    (by rw [program_rank]; rfl)
  have hbal9 : BalancedTrace s9.history := by
    simpa [s9, cfgSegPlain, List.append_assoc] using
      balancedTrace_append_nonTransfer
        (balancedTrace_append_segment hbal8 a0 ((negParams.copyAllSeg r0 "output1").reads s8.mem)
          ((negParams.copyAllSeg r0 "output1").writes s8.mem))
        a0 ⟨a0, .fence .plain, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have rStage0_2 : Run l s9 _ s10 := macro_seg_plain (l := l) (s := s9) (r := r0) (pc := 5) (pcNext := 6)
    (seg := negParams.stageSendSeg r0 "input2") (m' := negParams.stageSendState r0 "input2" s9.mem)
    (by simp [s9]) rfl hbal9 (by rw [program_rank]; rfl) rfl (stageSendSeg_acc r0 s9.mem) rfl
    (by rw [program_rank]; rfl)
  have hbal10 : BalancedTrace s10.history := by
    simpa [s10, cfgSegPlain, List.append_assoc] using
      balancedTrace_append_nonTransfer
        (balancedTrace_append_segment hbal9 a0 ((negParams.stageSendSeg r0 "input2").reads s9.mem)
          ((negParams.stageSendSeg r0 "input2").writes s9.mem))
        a0 ⟨a0, .fence .plain, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have r2_00 : Run l s10 _ s11 := macro_put_deliver (l := l) (s := s10) (r := r0) (d := r0) (pc := 6) (pcNext := 7)
    hsymm (by simp [s10]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal11 : BalancedTrace s11.history := balancedTrace_append_putPair hbal10 a0 _ _
  -- Rank 0 Call-2 put 0→1 delivers value 40 into rank 1's recv_buf[0]!
  have r2_01 : Run l s11 _ s12 := macro_put_deliver (l := l) (s := s11) (r := r0) (d := r1) (pc := 7) (pcNext := 8)
    hsymm (by simp [s11]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal12 : BalancedTrace s12.history := balancedTrace_append_putPair hbal11 a0 _ _
  -- IMMEDIATELY NEXT (adjacent history index!): slower rank 1 runs Call-1 copyAllSeg r1 "output1"!
  have hpc12_1 : s12.pc a1 = some (.ready 4) := by
    simp [s12, s11, s10, s9, s8, Function.update_of_ne a1_ne_a0]
  have rCopy1_1 : Run l s12 _ s13 := macro_seg_plain (l := l) (s := s12) (r := r1) (pc := 4) (pcNext := 5)
    (seg := negParams.copyAllSeg r1 "output1") (m' := negParams.copyAllState r1 "output1" s12.mem)
    hpc12_1 rfl hbal12 (by rw [program_rank]; rfl) rfl (copyAllSeg_acc r1 "output1" s12.mem) rfl
    (by rw [program_rank]; rfl)
  have hbal13 : BalancedTrace s13.history := by
    simpa [s13, cfgSegPlain, List.append_assoc] using
      balancedTrace_append_nonTransfer
        (balancedTrace_append_segment hbal12 a1 ((negParams.copyAllSeg r1 "output1").reads s12.mem)
          ((negParams.copyAllSeg r1 "output1").writes s12.mem))
        a1 ⟨a1, .fence .plain, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  -- Complete Call 2 cleanly: rank 1 stage, puts 1→0 & 1→1, Call-2 mid-barrier (arrive×2, wait 4×2), copy2×2
  have rStage1_2 : Run l s13 _ s14 := macro_seg_plain (l := l) (s := s13) (r := r1) (pc := 5) (pcNext := 6)
    (seg := negParams.stageSendSeg r1 "input2") (m' := negParams.stageSendState r1 "input2" s13.mem)
    (by simp [s13]) rfl hbal13 (by rw [program_rank]; rfl) rfl (stageSendSeg_acc r1 s13.mem) rfl
    (by rw [program_rank]; rfl)
  have hbal14 : BalancedTrace s14.history := by
    simpa [s14, cfgSegPlain, List.append_assoc] using
      balancedTrace_append_nonTransfer
        (balancedTrace_append_segment hbal13 a1 ((negParams.stageSendSeg r1 "input2").reads s13.mem)
          ((negParams.stageSendSeg r1 "input2").writes s13.mem))
        a1 ⟨a1, .fence .plain, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have r2_10 : Run l s14 _ s15 := macro_put_deliver (l := l) (s := s14) (r := r1) (d := r0) (pc := 6) (pcNext := 7)
    hsymm (by simp [s14]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal15 : BalancedTrace s15.history := balancedTrace_append_putPair hbal14 a1 _ _
  have r2_11 : Run l s15 _ s16 := macro_put_deliver (l := l) (s := s15) (r := r1) (d := r1) (pc := 7) (pcNext := 8)
    hsymm (by simp [s15]) rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal16 : BalancedTrace s16.history := balancedTrace_append_putPair hbal15 a1 _ _
  have hpc16_0 : s16.pc a0 = some (.ready 8) := by
    simp [s16, s15, s14, s13, s12, Function.update_of_ne a0_ne_a1]
  have rArr0_2 : Run l s16 _ s17 := macro_arrive (l := l) (s := s16) (r := r0) (pc := 8) (pcNext := 9)
    hpc16_0 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal17 : BalancedTrace s17.history := by
    simpa [s17, cfgArrive, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal16 a0 ∅ ∅) a0
        ⟨a0, arriveEv, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have hpc17_1 : s17.pc a1 = some (.ready 8) := by
    simp [s17, s16, Function.update_of_ne a1_ne_a0]
  have rArr1_2 : Run l s17 _ s18 := macro_arrive (l := l) (s := s17) (r := r1) (pc := 8) (pcNext := 9)
    hpc17_1 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl)
  have hbal18 : BalancedTrace s18.history := by
    simpa [s18, cfgArrive, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal17 a1 ∅ ∅) a1
        ⟨a1, arriveEv, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have hcnt18 : (Machine.mk s18.mem (s18.history ++ [.segment a0 ∅ ∅]) []).count? l.initialCount barCounter = some 4 := by
    rw [count?_barCounter_append_seg, count?_barCounter_eval l _ _ hinitBar]
    simp [s18, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0,
      Launch.initial, Occurrence.event?, Event.bump?,
      arriveEv, waitEv, barCounter, SignalOp.apply, putTransfer_completion_eq]
  have hpc18_0 : s18.pc a0 = some (.ready 9) := by
    simp [s18, s17, Function.update_of_ne a0_ne_a1]
  have rWait0_2 : Run l s18 _ s19 := macro_wait (l := l) (s := s18) (r := r0) (pc := 9) (pcNext := 10) (thresh := 4) (old := 4)
    hpc18_0 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl) hcnt18 (Nat.le_refl 4)
  have hbal19 : BalancedTrace s19.history := by
    simpa [s19, cfgWait, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal18 a0 ∅ ∅) a0
        ⟨a0, waitEv 4, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have hcnt19 : (Machine.mk s19.mem (s19.history ++ [.segment a1 ∅ ∅]) []).count? l.initialCount barCounter = some 4 := by
    rw [count?_barCounter_append_seg, count?_barCounter_eval l _ _ hinitBar]
    simp [s19, s18, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0,
      Launch.initial, Occurrence.event?, Event.bump?,
      arriveEv, waitEv, barCounter, SignalOp.apply, putTransfer_completion_eq]
  have hpc19_1 : s19.pc a1 = some (.ready 9) := by
    simp [s19, s18, Function.update_of_ne a1_ne_a0]
  have rWait1_2 : Run l s19 _ s20 := macro_wait (l := l) (s := s19) (r := r1) (pc := 9) (pcNext := 10) (thresh := 4) (old := 4)
    hpc19_1 rfl (by rw [program_rank]; rfl) (by rw [program_rank]; rfl) hcnt19 (Nat.le_refl 4)
  have hbal20 : BalancedTrace s20.history := by
    simpa [s20, cfgWait, List.append_assoc] using
      balancedTrace_append_nonTransfer (balancedTrace_append_segment hbal19 a1 ∅ ∅) a1
        ⟨a1, waitEv 4, .noValue⟩ (fun _ h => by cases h) (fun _ h => by cases h)
  have hpc20_0 : s20.pc a0 = some (.ready 10) := by
    simp [s20, s19, Function.update_of_ne a0_ne_a1]
  have rCopy0_2 : Run l s20 _ s21 := macro_segment (l := l) (s := s20) (r := r0) (pc := 10)
    (seg := negParams.copyAllSeg r0 "output2") (m' := negParams.copyAllState r0 "output2" s20.mem)
    hpc20_0 (by rw [program_rank]; rfl) rfl (copyAllSeg_acc r0 "output2" s20.mem) hbal20 rfl
  have hbal21 : BalancedTrace s21.history := balancedTrace_append_segment hbal20 a0 _ _
  have hpc21_1 : s21.pc a1 = some (.ready 10) := by
    simp [s21, s20, Function.update_of_ne a1_ne_a0]
  have rCopy1_2 : Run l s21 _ s22 := macro_segment (l := l) (s := s21) (r := r1) (pc := 10)
    (seg := negParams.copyAllSeg r1 "output2") (m' := negParams.copyAllState r1 "output2" s21.mem)
    hpc21_1 (by rw [program_rank]; rfl) rfl (copyAllSeg_acc r1 "output2" s21.mem) hbal21 rfl
  -- Assemble the full Run
  have hrun : Run l s0 _ s22 :=
    run_append (run_append (run_append (run_append (run_append (run_append (run_append (run_append
      (run_append (run_append (run_append (run_append (run_append (run_append (run_append (run_append
        (run_append (run_append (run_append (run_append (run_append
          r1_00 r1_01) r1_10) r1_11) rArr0_1) rArr1_1) rWait0_1) rWait1_1) rCopy0_1) rStage0_2)
          r2_00) r2_01) rCopy1_1) rStage1_2) r2_10) r2_11) rArr0_2) rArr1_2) rWait0_2) rWait1_2)
          rCopy0_2) rCopy1_2
  -- Complete s22
  have hcomp : Complete s22 := by
    refine ⟨fun a => ?_, fun _ h => by cases h⟩
    by_cases ha1 : a = a1
    · subst ha1; simp [s22, l, program_rank, rankProgram, Next.cursor]
    · by_cases ha0 : a = a0
      · subst ha0; simp [s22, s21, Function.update_of_ne a0_ne_a1, l, program_rank, rankProgram, Next.cursor]
      · have hnot : a ∉ participants 2 := by
          intro hm; simp [participants] at hm
          rcases hm with h | h <;> [exact ha0 h.symm; exact ha1 h.symm]
        simp [s22, s21, s20, s19, s18, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5,
          s4, s3, s2, s1, Function.update_of_ne ha0, Function.update_of_ne ha1,
          s0, l, launch, Launch.initial, hnot]
  -- Adjacent race: s12 ends with `delivered a0 (putTransfer r0 r1) _` at index 29,
  -- and s13 immediately appends `segment a1 (copyAllReads r1) (copyAllWrites r1 "output1")` at index 30!
  have hlen12 : s12.history.length = 30 := by
    simp [s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  have hs12_last : s12.history[29]? = some (.delivered a0 (negParams.putTransfer r0 r1) (s11.history.length + 1)) := by
    have hlen11 : s11.history.length = 27 := by
      simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
    change (s11.history ++ [_, _, .delivered a0 (negParams.putTransfer r0 r1) (s11.history.length + 1)])[29]? = _
    rw [List.getElem?_append_right (by omega)]
    simp [hlen11]
  have hpref12 : ∃ suf, s22.history = s12.history ++
      (.segment a1 (negParams.copyAllReads r1) (negParams.copyAllWrites r1 "output1") :: suf) := by
    refine ⟨?_, ?_⟩; swap
    · simp only [s22, s21, s20, s19, s18, s17, s16, s15, s14, s13,
        List.append_assoc, List.cons_append, List.nil_append, Params.copyAllSeg]
      rfl
  obtain ⟨suf, hs22_split⟩ := hpref12
  have h29 : s22.history[29]? = some (.delivered a0 (negParams.putTransfer r0 r1) (s11.history.length + 1)) := by
    rw [hs22_split, List.getElem?_append_left (by omega)]
    exact hs12_last
  have h30 : s22.history[30]? = some (.segment a1 (negParams.copyAllReads r1) (negParams.copyAllWrites r1 "output1")) := by
    rw [hs22_split, List.getElem?_append_right (by omega), hlen12]
    simp
  -- DataRace at adjacent indices 29 and 30 on p = recvAddr r1 0!
  have hrace : DataRace l s22.history := by
    let p : Addr := recvAddr r1 0
    have hacc29 : (Occurrence.delivered a0 (negParams.putTransfer r0 r1) (s11.history.length + 1)).access p .store .plain := by
      simp [Occurrence.access, Event.accesses, putTransfer_dst_eq, p, r0]
    have hacc30 : (Occurrence.segment a1 (negParams.copyAllReads r1) (negParams.copyAllWrites r1 "output1")).access p .load .plain :=
      ⟨r0, 0, by decide, 0, by decide, rfl⟩
    have hnoHB : ¬ HB l s22.history p 29 30 :=
      not_hb_adjacent (no_directHB_delivered_to_segment h29 h30)
    refine ⟨29, 30, _, _, p, .store, .load, .plain, .plain, by decide, h29, h30,
      hacc29, hacc30, Or.inl rfl, ?_, hnoHB⟩
    simp [Mode.AtomicFor]
  -- Exact corrupted Call-1 output cell: s22.mem.cell (regAddr r1 "output1" 0) = .of .bf16 (some 40)!
  have hout1_0 : s22.mem.cell (regAddr r1 "output1" 0) = .of .bf16 (some 40) := by
    have h22_21 : s22.mem.cell (regAddr r1 "output1" 0) = s21.mem.cell (regAddr r1 "output1" 0) :=
      Params.copyAllState_cell_frame negParams negParams_width r1 plainRegion_output2 s21.mem
        (fun ⟨_, _, _, _, _, h⟩ => by have := congrArg Addr.region h; simp [regAddr] at this)
    have h21_20 : s21.mem.cell (regAddr r1 "output1" 0) = s20.mem.cell (regAddr r1 "output1" 0) :=
      Params.copyAllState_cell_frame negParams negParams_width r0 plainRegion_output2 s20.mem
        (fun ⟨_, _, _, _, _, h⟩ => by have := congrArg Addr.region h; simp [regAddr] at this)
    have h20_16 : s20.mem.cell (regAddr r1 "output1" 0) = s16.mem.cell (regAddr r1 "output1" 0) := rfl
    have h16_15 : s16.mem.cell (regAddr r1 "output1" 0) = s15.mem.cell (regAddr r1 "output1" 0) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    have h15_14 : s15.mem.cell (regAddr r1 "output1" 0) = s14.mem.cell (regAddr r1 "output1" 0) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    have h14_13 : s14.mem.cell (regAddr r1 "output1" 0) = s13.mem.cell (regAddr r1 "output1" 0) :=
      Params.stageSendState_cell_frame negParams r1 "input2" s13.mem
        (fun ⟨_, _, h⟩ => by have := congrArg Addr.region h; simp [regAddr, sendAddr] at this)
    -- At s13: rank 1 copied s12.mem.cell (recvAddr r1 0) into regAddr r1 "output1" 0!
    have h13_hit : s13.mem.cell (regAddr r1 "output1" 0) = s12.mem.cell (recvAddr r1 0) := by
      have h := Params.copyAllState_cell_hit negParams negParams_width r1 plainRegion_output1 s12.mem
        r0 0 (by decide) 0 (by decide)
      simpa [Params.recvOffset, prefixSum, negParams, r0, r1] using h
    -- At s12: rank 0's Call-2 put 0→1 wrote s11.mem.cell (sendAddr r0 1) into recvAddr r1 0!
    have h12_hit : s12.mem.cell (recvAddr r1 0) = s11.mem.cell (sendAddr r0 1) :=
      w.read_same s11.mem (recvAddr r1 0) (s11.mem.cell (sendAddr r0 1))
    -- At s11: put 0→0 only wrote recv_buf, so sendAddr r0 1 = s10.mem.cell (sendAddr r0 1)
    have h11_10 : s11.mem.cell (sendAddr r0 1) = s10.mem.cell (sendAddr r0 1) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [sendAddr, recvAddr] at this)
    -- At s10: rank 0 staged input2[1] into sendAddr r0 1!
    have h10_hit : s10.mem.cell (sendAddr r0 1) = s9.mem.cell (regAddr r0 "input2" 1) :=
      Params.stageSendState_cell_hit negParams r0 plainRegion_input2 s9.mem (by decide)
    -- Steps s0 → s9 never write region "input2"!
    have h9_8 : s9.mem.cell (regAddr r0 "input2" 1) = s8.mem.cell (regAddr r0 "input2" 1) :=
      Params.copyAllState_cell_frame negParams negParams_width r0 plainRegion_output1 s8.mem
        (fun ⟨_, _, _, _, _, h⟩ => by have := congrArg Addr.region h; simp [regAddr] at this)
    have h8_4 : s8.mem.cell (regAddr r0 "input2" 1) = s4.mem.cell (regAddr r0 "input2" 1) := rfl
    have h4_3 : s4.mem.cell (regAddr r0 "input2" 1) = s3.mem.cell (regAddr r0 "input2" 1) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    have h3_2 : s3.mem.cell (regAddr r0 "input2" 1) = s2.mem.cell (regAddr r0 "input2" 1) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    have h2_1 : s2.mem.cell (regAddr r0 "input2" 1) = s1.mem.cell (regAddr r0 "input2" 1) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    have h1_0 : s1.mem.cell (regAddr r0 "input2" 1) = negInit.cell (regAddr r0 "input2" 1) :=
      w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [regAddr, recvAddr] at this)
    rw [h22_21, h21_20, h20_16, h16_15, h15_14, h14_13, h13_hit, h12_hit, h11_10, h10_hit,
      h9_8, h8_4, h4_3, h3_2, h2_1, h1_0]
    rfl
  have htens : tensor (W := 2) (H := 1) s22.mem "output1" r1 (0, ⟨0, by decide⟩) = 40 := by
    change ((s22.mem.cell (regAddr r1 "output1" 0)).readAs .bf16).join.getD 0 = 40
    rw [hout1_0]; rfl
  have hnotS7 : ¬ AllToAllV negParams.compactLayout
      (tensor (W := 2) (H := 1) negInit "send_buf")
      (tensor (W := 2) (H := 1) s22.mem "output1") := by
    intro hS7
    have hspec := hS7 r0 r1 0 (by decide) ⟨0, by decide⟩
    have hsrc : tensor (W := 2) (H := 1) negInit "send_buf" r0 (negParams.compactLayout.sendOffset r0 r1 + 0, ⟨0, by decide⟩) = 20 := by
      change ((negInit.cell (sendAddr r0 1)).readAs .bf16).join.getD 0 = 20
      rfl
    have hdst : tensor (W := 2) (H := 1) s22.mem "output1" r1 (negParams.compactLayout.recvOffset r1 r0 + 0, ⟨0, by decide⟩) = 40 := by
      simpa [Params.compactLayout, Params.recvOffset, prefixSum, negParams, r0, r1] using htens
    rw [hsrc, hdst] at hspec
    norm_num at hspec
  exact ⟨_, s22, hrun, hcomp, hrace, htens, hnotS7⟩

/-- Omitting the trailing barrier between two consecutive calls (pinned `all_to_all_single_2d.py`
Finding 2) refutes `DRF` for every `reach` (including `.global`) and every `w : CellWrites`. -/
theorem missing_trailing_barrier_not_drf (reach : ShmemReach) (w : CellWrites) :
    ¬ DRF (launch reach w) negInit := by
  intro hdrf
  obtain ⟨cs, f, hrun, _, hrace, _⟩ := missing_trailing_barrier_witness reach w
  exact hdrf cs f hrun hrace

end NoTrail

#axiomsClean NoMid.missing_mid_barrier_witness
#axiomsClean NoMid.missing_mid_barrier_not_drf
#axiomsClean NoTrail.missing_trailing_barrier_witness
#axiomsClean NoTrail.missing_trailing_barrier_not_drf
#print_trust_assumptions NoMid.missing_mid_barrier_witness
#print_trust_assumptions NoMid.missing_mid_barrier_not_drf
#print_trust_assumptions NoTrail.missing_trailing_barrier_witness
#print_trust_assumptions NoTrail.missing_trailing_barrier_not_drf

end VeriTile.Bench.MoeAllToAllSingle2D.Negatives
