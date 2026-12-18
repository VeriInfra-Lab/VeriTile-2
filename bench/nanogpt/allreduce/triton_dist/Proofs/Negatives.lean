import bench.nanogpt.allreduce.triton_dist.Proofs.Correct

/-!
# Negative Examples for One-Shot AllReduce (K-N.23, #220)

Complements `Example.shortRing_wrong` in `Contract.lean` with two S4 operational
negative examples showing that the synchronization in the repaired one-shot launch
is genuinely necessary:

1. **Dropped `signal_wait_until` (`noWaitLaunch`):**
   - `noWait_race_and_wrong_output` / `noWait_not_drf`: concrete 2-rank schedule where rank 0
     reduces `symmBufAddr 0 1 0` before rank 1's put delivers, producing a `DataRace`
     and `¬ DRF`.
   - `noWait_not_implementsAll`: the same completing schedule on inputs `(1, 2)` writes
     `1 ≠ 3` to rank 0's output, refuting `OutputSumSpec` and `ImplementsAll`.
2. **Dropped `barrier_all_block` (`noBarAllLaunch`):**
   - `noBarAll_dataRace` / `noBarAll_not_drf`: concrete 2-rank schedule where rank 0's
     plain in-kernel `tl.store(symm_signal_ptr, 0)` races with rank 1's `.shmem .release`
     put completion signal on `symmSigAddr 0 1`.
-/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

noncomputable section

private abbrev stepTarget {P : Type} {l : Launch P} {s t : Config P} {c : Choice} (_ : step l s c t) : Config P := t

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem not_pendingFence_of_pending_nil {s : Machine} {x : Emission} (hp : s.pending = []) :
    ¬ PendingFence s x := by
  rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> rw [hp] at ho <;> cases ho

/-- Minimal 2-rank, 1-CTA, 1-element geometry for negative operational witnesses. -/
def negGeom : Geom :=
  Geom.oneShot1D 2 1 1 1 (by omega) (by omega) (by omega) (by omega)

private def fW0 : Fin negGeom.W := ⟨0, by simp [negGeom, Geom.oneShot1D]⟩
private def fW1 : Fin negGeom.W := ⟨1, by simp [negGeom, Geom.oneShot1D]⟩
private def fC0 : Fin negGeom.numCtas := ⟨0, by simp [negGeom, Geom.oneShot1D]⟩
private def fE0 : Fin negGeom.nElems := ⟨0, by simp [negGeom, Geom.oneShot1D]⟩

/-- Concrete initial state for `negGeom`: rank 0 holds gradient `1`, rank 1 holds gradient `2`,
symmetric buffer starts at `0`. True allreduce sum is `3`. -/
def negInit : DistState :=
  { numRanks := 2
    cell := fun p =>
      if p = inputAddr negGeom fW0 fE0 then MemCell.real 1
      else if p = inputAddr negGeom fW1 fE0 then MemCell.real 2
      else MemCell.real 0
    context := fun _ => plainAgentCtx }

/-! ## Negative 1: Dropping `signal_wait_until` -/

private def r0Agent : Agent := agent negGeom fW0 fC0
private def r1Agent : Agent := agent negGeom fW1 fC0

private def r0PutSelfTr : Transfer := putTransfer negGeom false fW0 fW0
private def r1PutTo0Tr : Transfer := putTransfer negGeom false fW1 fW0

/-- Simplified 2-rank launch omitting `signal_wait_until`:
rank 0 puts its own input to its symmetric buffer and immediately reduces without waiting
for rank 1's put; rank 1 puts its input to rank 0's symmetric buffer (and then finishes). -/
inductive NoWaitPC where
  | r0PutSelf
  | r0Reduce
  | r1PutTo0
  | r1Done
  deriving DecidableEq

private def noWaitProg (a : Agent) : AgentProgram NoWaitPC where
  segment
    | .r0Reduce => reduceSeg negGeom fW0 fC0
    | _ => idleSeg a
  next pc _ :=
    match pc with
    | .r0PutSelf => .emitGroup ⟨r0Agent, .initiate r0PutSelfTr, .noValue⟩ [] (fun _ => .r0Reduce)
    | .r0Reduce => .finish
    | .r1PutTo0 => .emitGroup ⟨r1Agent, .initiate r1PutTo0Tr, .noValue⟩ [] (fun _ => .r1Done)
    | .r1Done => .finish

def noWaitLaunch : Launch NoWaitPC where
  gridRank := fun _ => 1
  symm := isSymm
  reach := .global
  program := noWaitProg
  start a :=
    if a = r0Agent then some .r0PutSelf
    else if a = r1Agent then some .r1PutTo0
    else none
  roster _ := none
  abstractInitial _ := 0
  cells := plainCellWrites

private theorem r0_ne_r1 : r0Agent ≠ r1Agent := by
  intro h; have := (agent_inj h).1; simp [fW0, fW1] at this

private theorem fW0_ne_fW1 : fW0 ≠ fW1 := by
  intro h; have := congrArg Fin.val h; simp [fW0, fW1] at this

/-- Concrete completing run of `noWaitLaunch` from `negInit` that both races on
`symmBufAddr negGeom 0 1 0` AND writes the wrong sum `1 ≠ 3` to `outputAddr negGeom 0 0`. -/
theorem noWait_race_and_wrong_output :
    ∃ sched final,
      Run noWaitLaunch (noWaitLaunch.initial negInit) sched final ∧
      Complete final ∧
      DataRace noWaitLaunch final.history ∧
      final.mem.cell (outputAddr negGeom fW0 fE0) = MemCell.real 1 ∧
      ¬ OutputSumSpec negGeom negInit final := by
  -- Step 1: r0 runs idleSeg at .r0PutSelf -> waiting initiate r0PutSelfTr
  let s0 := noWaitLaunch.initial negInit
  have hpc0_r0 : s0.pc r0Agent = some (.ready .r0PutSelf) := by
    simp [s0, Launch.initial, noWaitLaunch]
  have hstep1_raw : step noWaitLaunch s0 (.agent r0Agent) _ :=
    step.segment (pc := .r0PutSelf) (seg := idleSeg r0Agent) hpc0_r0 rfl rfl
      (by intro p hp; simp [idleSeg] at hp) rfl
  let s1 := stepTarget hstep1_raw
  have hstep1 : step noWaitLaunch s0 (.agent r0Agent) s1 := hstep1_raw
  -- Step 2: r0 fires initiate r0PutSelfTr -> ready .r0Reduce
  have hpc1_r0 : s1.pc r0Agent = some (.waiting ⟨r0Agent, .initiate r0PutSelfTr, .noValue⟩ [] (fun _ => .r0Reduce)) := by
    simp [s1, noWaitLaunch, noWaitProg, Next.cursor]
  have hacc1 : (Event.initiate r0PutSelfTr).AccessibleBy noWaitLaunch.symm r0Agent := by
    intro k p m hmem
    simp [r0PutSelfTr, putTransfer, Event.accesses, negGeom, Geom.oneShot1D] at hmem
    rcases hmem with ⟨e, rfl, rfl, rfl⟩
    simp [AccessibleAt, Accessible, inputAddr, r0Agent, agent, cta, Agent.rankOf, fW0]
  have hfree1 : ∀ k p m, (k, p, m) ∈ (Event.initiate r0PutSelfTr).accesses → ¬ InFlight s1.trace p := by
    intro k p m _ hin
    simp [InFlight, Transfer.pending, s1, s0, Launch.initial, Machine.trace, Occurrence.event?] at hin
  have hord1 : ¬ PendingFence s1.toMachine ⟨r0Agent, .initiate r0PutSelfTr, .noValue⟩ :=
    not_pendingFence_of_pending_nil rfl
  let o0 : Outstanding := ⟨r0Agent, r0PutSelfTr, 1, some (r0PutSelfTr.src.map negInit.cell)⟩
  have hstep2_raw : step noWaitLaunch s1 (.agent r0Agent) _ :=
    step.fire hpc1_r0
      (fun x hx => by simp at hx; subst hx; exact agent_within_self r0Agent)
      (FireGroup.cons hacc1 hfree1 hord1 (Fire.initiate _ _ (by simp [r0PutSelfTr, putTransfer])) (FireGroup.nil _))
  let s2 := stepTarget hstep2_raw
  have hstep2 : step noWaitLaunch s1 (.agent r0Agent) s2 := hstep2_raw
  -- Step 3: deliver o0 (copies input 0 -> symmBuf 0 0 0 = 1, sets symmSig 0 0 = 1)
  have hs2_pend : s2.pending = [] ++ o0 :: [] := by
    simp [s2, s1, s0, Launch.initial, o0, r0PutSelfTr, putTransfer]
  have hstep3_raw : step noWaitLaunch s2 (.delivery o0.start) _ :=
    step.deliver (pre := []) (post := []) (o := o0)
      (b := ⟨.word (symmSigAddr negGeom fW0 fW0), .set, 1, .shmem .release⟩)
      (old := 0) hs2_pend rfl (fun h => by cases h) (by simp)
      (fun p hp hdst => by
        simp only [Counter.word.injEq] at hp; subst hp
        simp [o0, r0PutSelfTr, putTransfer] at hdst
        obtain ⟨e, he⟩ := hdst
        exact symmBufAddr_ne_symmSigAddr fW0 fW0 fW0 fW0 e he)
      (putTransfer_accessibleBy negGeom false fW0 fW0 fC0)
      (by simp)
  let s3 := stepTarget hstep3_raw
  have hstep3 : step noWaitLaunch s2 (.delivery o0.start) s3 := hstep3_raw
  -- Compute s3.mem on symmBuf 0 0 0 (= 1) and symmBuf 0 1 0 (= 0) via deliver_putTransfer_cells
  have hcells3 := deliver_putTransfer_cells negGeom false plainCellWrites s2.toMachine fW0 fW0 o0.start 0 o0.values
    (Or.inl (by simp [o0, r0PutSelfTr, putTransfer, s2, s1, s0, Launch.initial, List.map_map, Function.comp_def]))
  have hs3_buf00 : s3.mem.cell (symmBufAddr negGeom fW0 fW0 fE0) = MemCell.real 1 := by
    have h := hcells3.2.1 fE0
    change s3.mem.cell (symmBufAddr negGeom fW0 fW0 fE0) = s2.mem.cell (inputAddr negGeom fW0 fE0) at h
    rw [h]; simp [s2, s1, s0, Launch.initial, negInit]
  have hs3_buf01 : s3.mem.cell (symmBufAddr negGeom fW0 fW1 fE0) = MemCell.real 0 := by
    have h := hcells3.2.2 (symmBufAddr negGeom fW0 fW1 fE0)
      (symmBufAddr_ne_symmSigAddr _ _ _ _ _)
      (fun e he => fW0_ne_fW1 (symmBufAddr_inj he).2.1.symm)
    change s3.mem.cell (symmBufAddr negGeom fW0 fW1 fE0) = s2.mem.cell (symmBufAddr negGeom fW0 fW1 fE0) at h
    rw [h]
    have hne3 : symmBufAddr negGeom fW0 fW1 fE0 ≠ inputAddr negGeom fW0 fE0 :=
      (inputAddr_ne_symmBufAddr _ _ _ _ _).symm
    have hne4 : symmBufAddr negGeom fW0 fW1 fE0 ≠ inputAddr negGeom fW1 fE0 :=
      (inputAddr_ne_symmBufAddr _ _ _ _ _).symm
    simp [s2, s1, s0, Launch.initial, negInit, hne3, hne4]
  -- Step 4: r0 runs reduceSeg (WITHOUT waiting for rank 1!)
  have hpc3_r0 : s3.pc r0Agent = some (.ready .r0Reduce) := by simp [s3, s2]
  have htr3_eq : s3.trace = [(r0Agent, .initiate r0PutSelfTr), (r0Agent, .complete r0PutSelfTr)] := by
    simp [s3, s2, s1, s0, Launch.initial, o0, Machine.trace, Occurrence.event?]
  have htr3_not_inf : ∀ p, ¬ InFlight s3.trace p := by
    intro p hin
    obtain ⟨t, hpos, _⟩ := hin
    rw [htr3_eq] at hpos
    unfold Transfer.pending at hpos
    by_cases ht : t = r0PutSelfTr
    · subst ht; simp at hpos
    · simp [Ne.symm ht] at hpos
  have hstep4_raw : step noWaitLaunch s3 (.agent r0Agent) _ :=
    step.segment (pc := .r0Reduce) (seg := reduceSeg negGeom fW0 fC0) hpc3_r0 rfl rfl (by
      intro p hp
      refine ⟨?_, htr3_not_inf p⟩
      simp only [reduceSeg, mkGlobalSeg, Set.mem_union, Set.mem_setOf_eq] at hp
      rcases hp with ⟨src, e, _, rfl⟩ | hout
      · simp [AccessibleAt, Accessible, symmBufAddr, r0Agent, agent, cta, Agent.rankOf]
      · obtain ⟨e, _, rfl⟩ := isOwnedOutCell_iff.mp hout
        simp [AccessibleAt, Accessible, outputAddr, r0Agent, agent, cta, Agent.rankOf]) rfl
  let s4 := stepTarget hstep4_raw
  have hstep4 : step noWaitLaunch s3 (.agent r0Agent) s4 := hstep4_raw
  have hs4_out : s4.mem.cell (outputAddr negGeom fW0 fE0) = MemCell.real 1 := by
    have ht : isOwnedOutCell negGeom fW0 fC0 (outputAddr negGeom fW0 fE0) = true :=
      isOwnedOutCell_iff.mpr ⟨fE0, by simp [negGeom, Geom.oneShot1D, fC0, fE0], rfl⟩
    change (if isOwnedOutCell negGeom fW0 fC0 (outputAddr negGeom fW0 fE0) = true then
      if h : (outputAddr negGeom fW0 fE0).offset < negGeom.nElems then
        MemCell.real (ReduceOrder.eval (fun src => cellReal (s3.mem.cell (symmBufAddr negGeom fW0 src ⟨(outputAddr negGeom fW0 fE0).offset, h⟩)))
          (ringOrder negGeom.W fW0))
      else s3.mem.cell (outputAddr negGeom fW0 fE0)
      else s3.mem.cell (outputAddr negGeom fW0 fE0)) = MemCell.real 1
    rw [if_pos ht, dif_pos (by simp [outputAddr, negGeom, Geom.oneShot1D, fE0])]
    congr 1
    have hsum := ring_allReduce_eq_sum
      (fun (src : Fin negGeom.W) (e : Fin negGeom.nElems) => cellReal (s3.mem.cell (symmBufAddr negGeom fW0 src e)))
      fW0 fE0
    have hfe : (⟨(outputAddr negGeom fW0 fE0).offset, by simp [outputAddr, negGeom, Geom.oneShot1D, fE0]⟩ : Fin negGeom.nElems) = fE0 := by
      apply Fin.ext; simp [outputAddr, fE0]
    rw [hfe]
    change allReduce (fun q _ => ringOrder negGeom.W q)
        (fun src e => cellReal (s3.mem.cell (symmBufAddr negGeom fW0 src e))) fW0 fE0 = 1
    rw [hsum]
    have hW2 : (∑ q : Fin negGeom.W, cellReal (s3.mem.cell (symmBufAddr negGeom fW0 q fE0))) =
        cellReal (s3.mem.cell (symmBufAddr negGeom fW0 fW0 fE0)) +
        cellReal (s3.mem.cell (symmBufAddr negGeom fW0 fW1 fE0)) := by
      have huniv : (Finset.univ : Finset (Fin negGeom.W)) = {fW0, fW1} := by
        ext q; simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff]
        have hq : q.val < 2 := q.isLt
        have : q.val = 0 ∨ q.val = 1 := by omega
        rcases this with h0 | h1
        · left; exact Fin.ext h0
        · right; exact Fin.ext h1
      rw [huniv, Finset.sum_pair fW0_ne_fW1]
    rw [hW2, hs3_buf00, hs3_buf01]
    simp [cellReal]
  -- Step 5: r1 runs idleSeg at .r1PutTo0 -> waiting initiate r1PutTo0Tr
  have hpc4_r1 : s4.pc r1Agent = some (.ready .r1PutTo0) := by
    simp [s4, s3, s2, s1, s0, Launch.initial, noWaitLaunch, r0_ne_r1.symm]
  have hstep5_raw : step noWaitLaunch s4 (.agent r1Agent) _ :=
    step.segment (pc := .r1PutTo0) (seg := idleSeg r1Agent) hpc4_r1 rfl rfl
      (by intro p hp; simp [idleSeg] at hp) rfl
  let s5 := stepTarget hstep5_raw
  have hstep5 : step noWaitLaunch s4 (.agent r1Agent) s5 := hstep5_raw
  -- Step 6: r1 fires initiate r1PutTo0Tr -> ready .r1Done
  have hpc5_r1 : s5.pc r1Agent = some (.waiting ⟨r1Agent, .initiate r1PutTo0Tr, .noValue⟩ [] (fun _ => .r1Done)) := by
    simp [s5, noWaitLaunch, noWaitProg, Next.cursor]
  have hacc5 : (Event.initiate r1PutTo0Tr).AccessibleBy noWaitLaunch.symm r1Agent := by
    intro k p m hmem
    simp [r1PutTo0Tr, putTransfer, Event.accesses, negGeom, Geom.oneShot1D] at hmem
    rcases hmem with ⟨e, rfl, rfl, rfl⟩
    simp [AccessibleAt, Accessible, inputAddr, r1Agent, agent, cta, Agent.rankOf, fW1]
  have hfree5 : ∀ k p m, (k, p, m) ∈ (Event.initiate r1PutTo0Tr).accesses → ¬ InFlight s5.trace p := by
    intro k p m _ hin
    have : s5.trace = s3.trace := by simp [s5, s4, Machine.trace, Occurrence.event?]
    rw [this] at hin
    exact htr3_not_inf p hin
  have hord5 : ¬ PendingFence s5.toMachine ⟨r1Agent, .initiate r1PutTo0Tr, .noValue⟩ :=
    not_pendingFence_of_pending_nil rfl
  have hstep6_raw : step noWaitLaunch s5 (.agent r1Agent) _ :=
    step.fire hpc5_r1
      (fun x hx => by simp at hx; subst hx; exact agent_within_self r1Agent)
      (FireGroup.cons hacc5 hfree5 hord5 (Fire.initiate _ _ (by simp [r1PutTo0Tr, putTransfer])) (FireGroup.nil _))
  let s6 := stepTarget hstep6_raw
  have hstep6 : step noWaitLaunch s5 (.agent r1Agent) s6 := hstep6_raw
  -- Step 7: deliver r1PutTo0Tr (writes symmBuf 0 1 0 = 2, racing with s4's reduce!)
  let o1 : Outstanding := ⟨r1Agent, r1PutTo0Tr, s5.history.length, some (r1PutTo0Tr.src.map s5.mem.cell)⟩
  have hs6_pend : s6.pending = [] ++ o1 :: [] := by
    simp [s6, s5, s4, s3, o1, r1PutTo0Tr, putTransfer]
  have hstep7_raw : step noWaitLaunch s6 (.delivery o1.start) _ :=
    step.deliver (pre := []) (post := []) (o := o1)
      (b := ⟨.word (symmSigAddr negGeom fW0 fW1), .set, 1, .shmem .release⟩)
      (old := 0) hs6_pend rfl (fun h => by cases h) (by simp)
      (fun p hp hdst => by
        simp only [Counter.word.injEq] at hp; subst hp
        simp [o1, r1PutTo0Tr, putTransfer] at hdst
        obtain ⟨e, he⟩ := hdst
        exact symmBufAddr_ne_symmSigAddr fW0 fW1 fW0 fW1 e he)
      (putTransfer_accessibleBy negGeom false fW1 fW0 fC0)
      (by simp)
  let s7 := stepTarget hstep7_raw
  have hstep7 : step noWaitLaunch s6 (.delivery o1.start) s7 := hstep7_raw
  -- Step 8: r1 finishes (.r1Done -> none)
  have hpc7_r1 : s7.pc r1Agent = some (.ready .r1Done) := by simp [s7, s6]
  have hstep8_raw : step noWaitLaunch s7 (.agent r1Agent) _ :=
    step.segment (pc := .r1Done) (seg := idleSeg r1Agent) hpc7_r1 rfl rfl
      (by intro p hp; simp [idleSeg] at hp) rfl
  let s8 := stepTarget hstep8_raw
  have hstep8 : step noWaitLaunch s7 (.agent r1Agent) s8 := hstep8_raw
  have hrun : Run noWaitLaunch s0
      [.agent r0Agent, .agent r0Agent, .delivery o0.start, .agent r0Agent,
       .agent r1Agent, .agent r1Agent, .delivery o1.start, .agent r1Agent] s8 :=
    .cons hstep1 (.cons hstep2 (.cons hstep3 (.cons hstep4
      (.cons hstep5 (.cons hstep6 (.cons hstep7 (.cons hstep8 (.nil _))))))))
  have hcomp : Complete s8 := by
    refine ⟨fun a => ?_, by simp [s8, s7]⟩
    by_cases h1 : a = r1Agent
    · subst h1; simp [s8, noWaitLaunch, noWaitProg, Next.cursor]
    · by_cases h0 : a = r0Agent
      · subst h0; simp [s8, s7, s6, s5, s4, h1, noWaitLaunch, noWaitProg, Next.cursor]
      · simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, h1, h0, Launch.initial, noWaitLaunch]
  -- Output cell still holds 1 (s7 only writes symmBuf 0 1 0 and symmSig 0 1)
  have hs8_out : s8.mem.cell (outputAddr negGeom fW0 fE0) = MemCell.real 1 := by
    have hcells7 := deliver_putTransfer_cells negGeom false plainCellWrites s6.toMachine fW1 fW0 o1.start 0 o1.values
      (Or.inl (by simp [o1, r1PutTo0Tr, putTransfer, s6, List.map_map, Function.comp_def]))
    have h := hcells7.2.2 (outputAddr negGeom fW0 fE0)
      (symmSigAddr_ne_outputAddr _ _ _ _).symm
      (fun e => (symmBufAddr_ne_outputAddr _ _ _ _ _).symm)
    change s7.mem.cell (outputAddr negGeom fW0 fE0) = s6.mem.cell (outputAddr negGeom fW0 fE0) at h
    change s7.mem.cell (outputAddr negGeom fW0 fE0) = MemCell.real 1
    rw [h]
    exact hs4_out
  -- DataRace at (3, 6) on symmBufAddr negGeom fW0 fW1 fE0
  have hrace : DataRace noWaitLaunch s8.history := by
    refine ⟨3, 6,
      Occurrence.segment r0Agent (reduceReadSet negGeom fW0 fC0)
        {q | isOwnedOutCell negGeom fW0 fC0 q = true},
      Occurrence.delivered r1Agent r1PutTo0Tr 5,
      symmBufAddr negGeom fW0 fW1 fE0,
      .load, .store, .plain, .plain, by omega, ?_, ?_, ?_, ?_, Or.inr rfl, id, ?_⟩
    · simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, reduceSeg, mkGlobalSeg]
    · simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, o1]
    · simp only [Occurrence.access]
      exact ⟨fW1, fE0, by simp [negGeom, Geom.oneShot1D, fC0, fE0], rfl⟩
    · simp [Occurrence.access, Event.accesses, r1PutTo0Tr, putTransfer]
    · intro hb
      have hfirst : ∀ k, HB noWaitLaunch s8.history (symmBufAddr negGeom fW0 fW1 fE0) 3 k →
          ∃ j, DirectHB noWaitLaunch s8.history (symmBufAddr negGeom fW0 fW1 fE0) 3 j := by
        intro k hk; induction hk with
        | single e => exact ⟨_, e⟩
        | tail _ _ ih => exact ih
      obtain ⟨j, x, y, hx, hy, hlt, hkind⟩ := hfirst 6 hb
      have h3 : s8.history[3]? = some (Occurrence.segment r0Agent (reduceReadSet negGeom fW0 fC0)
          {q | isOwnedOutCell negGeom fW0 fC0 q = true}) := by
        simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, reduceSeg, mkGlobalSeg]
      rw [h3] at hx; cases hx
      rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hcnt | hbar | hq
      · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
        have hlen : s8.history.length = 8 := by simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
        have hjlt : j < 8 := by rw [← hlen]; exact lt_length_of_getElem?_eq_some hy
        have : j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 := by omega
        rcases this with rfl | rfl | rfl | rfl
        · have : s8.history[4]? = some (Occurrence.segment r1Agent ∅ ∅) := by
            simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, idleSeg]
          rw [this] at hy; cases hy; simp [Occurrence.program?] at hpy; exact r0_ne_r1 hpy.symm
        · have : s8.history[5]? = some (Occurrence.issued r1Agent ⟨r1Agent, .initiate r1PutTo0Tr, .noValue⟩) := by
            simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
          rw [this] at hy; cases hy; simp [Occurrence.program?] at hpy; exact r0_ne_r1 hpy.symm
        · have : s8.history[6]? = some (Occurrence.delivered r1Agent r1PutTo0Tr 5) := by
            simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, o1]
          rw [this] at hy; cases hy; simp [Occurrence.program?] at hpy
        · have : s8.history[7]? = some (Occurrence.segment r1Agent ∅ ∅) := by
            simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, idleSeg]
          rw [this] at hy; cases hy; simp [Occurrence.program?] at hpy; exact r0_ne_r1 hpy.symm
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
        rw [h3] at hev; simp [Occurrence.event?] at hev
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?] at hev
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, _⟩ := hcnt
        rw [h3] at hev; simp [Occurrence.event?] at hev
      · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
        rw [h3] at hdel; cases hdel
      · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq
        rw [h3] at hdel; cases hdel
  -- Wrong output refutes OutputSumSpec (1 ≠ 3)
  have hnotSpec : ¬ OutputSumSpec negGeom negInit s8 := by
    intro hspec
    have ⟨_, hsum, _⟩ := hspec fW0 fE0
    rw [hs8_out] at hsum
    have h3sum : (∑ q : Fin negGeom.W, inputTensor negGeom negInit q fE0) = 3 := by
      have huniv : (Finset.univ : Finset (Fin negGeom.W)) = {fW0, fW1} := by
        ext q; simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff]
        have hq : q.val < 2 := q.isLt
        have : q.val = 0 ∨ q.val = 1 := by omega
        rcases this with h0 | h1
        · left; exact Fin.ext h0
        · right; exact Fin.ext h1
      rw [huniv, Finset.sum_pair fW0_ne_fW1]
      have hne : inputAddr negGeom fW1 fE0 ≠ inputAddr negGeom fW0 fE0 :=
        fun h => fW0_ne_fW1 (inputAddr_inj h).1.symm
      simp [inputTensor, negInit, hne, cellReal]
      norm_num
    rw [h3sum] at hsum
    have h13 : (1 : ℝ) = 3 := by
      have := congrArg cellReal hsum
      simp [cellReal] at this
    norm_num at h13
  exact ⟨_, s8, hrun, hcomp, hrace, hs8_out, hnotSpec⟩

theorem noWait_not_drf : ¬ DRF noWaitLaunch negInit := by
  intro hdrf
  obtain ⟨sched, final, run, _, hrace, _, _⟩ := noWait_race_and_wrong_output
  exact hdrf sched final run hrace

theorem noWait_not_implementsAll : ¬ ImplementsAll noWaitLaunch negInit (OutputSumSpec negGeom negInit) := by
  intro himp
  exact noWait_not_drf himp.1.2.1

/-! ## Negative 2: Dropping `barrier_all_block` -/

inductive NoBarAllPC where
  | r0Reset
  | r1PutTo0
  | r1Done
  deriving DecidableEq

private def noBarAllProg (a : Agent) : AgentProgram NoBarAllPC where
  segment
    | .r0Reset => resetSigSeg negGeom fW0
    | _ => idleSeg a
  next pc _ :=
    match pc with
    | .r0Reset => .finish
    | .r1PutTo0 => .emitGroup ⟨r1Agent, .initiate r1PutTo0Tr, .noValue⟩ [] (fun _ => .r1Done)
    | .r1Done => .finish

/-- 2-rank launch omitting `barrier_all_block`: rank 0 runs plain `resetSigSeg` while
rank 1 initiates and delivers `putTransfer` to rank 0 (writing `symmSigAddr 0 1`). -/
def noBarAllLaunch : Launch NoBarAllPC where
  gridRank := fun _ => 1
  symm := isSymm
  reach := .global
  program := noBarAllProg
  start a :=
    if a = r0Agent then some .r0Reset
    else if a = r1Agent then some .r1PutTo0
    else none
  roster _ := none
  abstractInitial _ := 0
  cells := plainCellWrites

theorem noBarAll_dataRace :
    ∃ sched final,
      Run noBarAllLaunch (noBarAllLaunch.initial negInit) sched final ∧
      DataRace noBarAllLaunch final.history := by
  let s0 := noBarAllLaunch.initial negInit
  have hpc0_r0 : s0.pc r0Agent = some (.ready .r0Reset) := by simp [s0, Launch.initial, noBarAllLaunch]
  have hstep1_raw : step noBarAllLaunch s0 (.agent r0Agent) _ :=
    step.segment (pc := .r0Reset) (seg := resetSigSeg negGeom fW0) hpc0_r0 rfl rfl (by
      intro p hp
      simp only [resetSigSeg, mkGlobalSeg, Set.mem_union, Set.mem_empty_iff_false, false_or,
        Set.mem_setOf_eq] at hp
      obtain ⟨src, rfl⟩ := isResetSigCell_iff.mp hp
      exact ⟨by simp [AccessibleAt, Accessible, symmSigAddr, r0Agent, agent, cta, Agent.rankOf],
        by intro hin; simp [InFlight, Transfer.pending, s0, Launch.initial, Machine.trace] at hin⟩) rfl
  let s1 := stepTarget hstep1_raw
  have hstep1 : step noBarAllLaunch s0 (.agent r0Agent) s1 := hstep1_raw
  have hpc1_r1 : s1.pc r1Agent = some (.ready .r1PutTo0) := by
    simp [s1, s0, Launch.initial, noBarAllLaunch, r0_ne_r1.symm]
  have hstep2_raw : step noBarAllLaunch s1 (.agent r1Agent) _ :=
    step.segment (pc := .r1PutTo0) (seg := idleSeg r1Agent) hpc1_r1 rfl rfl
      (by intro p hp; simp [idleSeg] at hp) rfl
  let s2 := stepTarget hstep2_raw
  have hstep2 : step noBarAllLaunch s1 (.agent r1Agent) s2 := hstep2_raw
  have hpc2_r1 : s2.pc r1Agent = some (.waiting ⟨r1Agent, .initiate r1PutTo0Tr, .noValue⟩ [] (fun _ => .r1Done)) := by
    simp [s2, noBarAllLaunch, noBarAllProg, Next.cursor]
  have hstep3_raw : step noBarAllLaunch s2 (.agent r1Agent) _ :=
    step.fire hpc2_r1
      (fun x hx => by simp at hx; subst hx; exact agent_within_self r1Agent)
      (FireGroup.cons
        (fun k p m hmem => by
          simp [r1PutTo0Tr, putTransfer, Event.accesses, negGeom, Geom.oneShot1D] at hmem
          rcases hmem with ⟨e, rfl, rfl, rfl⟩
          simp [AccessibleAt, Accessible, inputAddr, r1Agent, agent, cta, Agent.rankOf, fW1])
        (fun k p m _ hin => by
          simp [InFlight, Transfer.pending, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?] at hin)
        (not_pendingFence_of_pending_nil rfl)
        (Fire.initiate _ _ (by simp [r1PutTo0Tr, putTransfer])) (FireGroup.nil _))
  let s3 := stepTarget hstep3_raw
  have hstep3 : step noBarAllLaunch s2 (.agent r1Agent) s3 := hstep3_raw
  let o1 : Outstanding := ⟨r1Agent, r1PutTo0Tr, s2.history.length, some (r1PutTo0Tr.src.map s2.mem.cell)⟩
  have hs3_pend : s3.pending = [] ++ o1 :: [] := by
    simp [s3, s2, s1, s0, Launch.initial, o1, r1PutTo0Tr, putTransfer]
  have hstep4_raw : step noBarAllLaunch s3 (.delivery o1.start) _ :=
    step.deliver (pre := []) (post := []) (o := o1)
      (b := ⟨.word (symmSigAddr negGeom fW0 fW1), .set, 1, .shmem .release⟩)
      (old := 0) hs3_pend rfl (fun h => by cases h) (by simp)
      (fun p hp hdst => by
        simp only [Counter.word.injEq] at hp; subst hp
        simp [o1, r1PutTo0Tr, putTransfer] at hdst
        obtain ⟨e, he⟩ := hdst
        exact symmBufAddr_ne_symmSigAddr fW0 fW1 fW0 fW1 e he)
      (putTransfer_accessibleBy negGeom false fW1 fW0 fC0)
      (by simp)
  let s4 := stepTarget hstep4_raw
  have hstep4 : step noBarAllLaunch s3 (.delivery o1.start) s4 := hstep4_raw
  refine ⟨[.agent r0Agent, .agent r1Agent, .agent r1Agent, .delivery o1.start], s4,
    .cons hstep1 (.cons hstep2 (.cons hstep3 (.cons hstep4 (.nil _)))), ?_⟩
  refine ⟨0, 3,
    Occurrence.segment r0Agent ∅ {q | isResetSigCell negGeom fW0 q = true},
    Occurrence.delivered r1Agent r1PutTo0Tr 2,
    symmSigAddr negGeom fW0 fW1,
    .store, .store, .plain, .shmem .release, by omega, ?_, ?_, ?_, ?_, Or.inl rfl, id, ?_⟩
  · simp [s4, s3, s2, s1, s0, Launch.initial, resetSigSeg, mkGlobalSeg]
  · simp [s4, s3, s2, s1, s0, Launch.initial, o1]
  · simp only [Occurrence.access]
    exact isResetSigCell_iff.mpr ⟨fW1, rfl⟩
  · simp [Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind, r1PutTo0Tr, putTransfer]
  · intro hb
    have hfirst : ∀ k, HB noBarAllLaunch s4.history (symmSigAddr negGeom fW0 fW1) 0 k →
        ∃ j, DirectHB noBarAllLaunch s4.history (symmSigAddr negGeom fW0 fW1) 0 j := by
      intro k hk; induction hk with
      | single e => exact ⟨_, e⟩
      | tail _ _ ih => exact ih
    obtain ⟨j, x, y, hx, hy, hlt, hkind⟩ := hfirst 3 hb
    have h0 : s4.history[0]? = some (Occurrence.segment r0Agent ∅ {q | isResetSigCell negGeom fW0 q = true}) := by
      simp [s4, s3, s2, s1, s0, Launch.initial, resetSigSeg, mkGlobalSeg]
    rw [h0] at hx; cases hx
    rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hcnt | hbar | hq
    · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
      have hlen : s4.history.length = 4 := by simp [s4, s3, s2, s1, s0, Launch.initial]
      have hjlt : j < 4 := by rw [← hlen]; exact lt_length_of_getElem?_eq_some hy
      have : j = 1 ∨ j = 2 ∨ j = 3 := by omega
      rcases this with rfl | rfl | rfl
      · have : s4.history[1]? = some (Occurrence.segment r1Agent ∅ ∅) := by
          simp [s4, s3, s2, s1, s0, Launch.initial, idleSeg]
        rw [this] at hy; cases hy; simp [Occurrence.program?] at hpy; exact r0_ne_r1 hpy.symm
      · have : s4.history[2]? = some (Occurrence.issued r1Agent ⟨r1Agent, .initiate r1PutTo0Tr, .noValue⟩) := by
          simp [s4, s3, s2, s1, s0, Launch.initial]
        rw [this] at hy; cases hy; simp [Occurrence.program?] at hpy; exact r0_ne_r1 hpy.symm
      · have : s4.history[3]? = some (Occurrence.delivered r1Agent r1PutTo0Tr 2) := by
          simp [s4, s3, s2, s1, s0, Launch.initial, o1]
        rw [this] at hy; cases hy; simp [Occurrence.program?] at hpy
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
      rw [h0] at hev; simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, _⟩ := hcnt
      rw [h0] at hev; simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [h0] at hdel; cases hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq
      rw [h0] at hdel; cases hdel

theorem noBarAll_not_drf : ¬ DRF noBarAllLaunch negInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := noBarAll_dataRace
  exact hdrf sched final run hrace

end
end VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs
