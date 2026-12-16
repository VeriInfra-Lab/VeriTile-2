import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanLanes

/-! Every completed scan run contains both CTA waits of every iteration
for every lane. The last arrival still owes a wait before termination. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding Trace
open OffsetLayout ScanIter ScanExec ScanLanes
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open private ExecInvAt ExecInvAt.init ExecInvAt.step ExecInvAt.laneOk ExecInvAt.struct
  LaneExecInv laneArr optArrivals StructInv StructInv.onlyScanPc StructInv.noPending
  StructInv.laneSync LaneSyncInv prepare_syncWaitHead prepareLocal_of_prepare
  scanLaneProgram_next_emitGroup trace_arrivals_append_single opt_bind_some'
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanLanes

variable {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
  {reach : ShmemReach} {cells : CellWrites} {s u : Config ScanCursor}
  {phase : Nat → Option LanePhase} {ch : Choice} {t i : Nat}

private def BeforeWait (cfg : ScanConfig) (t i : Nat) (s : Config ScanCursor) : Prop :=
  (.thread cfg.cta 0 t, Event.wait cfg.barCounter .ge (i * cfg.threadCount)
    (.atomic .cta .acquire)) ∉ s.trace →
    laneArr cfg s.trace t < i ∨
      (laneArr cfg s.trace t = i ∧ s.pc (.thread cfg.cta 0 t) ≠ none)

private theorem wait_live (fit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (oracleOK : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (inv : ExecInvAt cfg x oracle reach cells s phase) (ht : t < cfg.threadCount)
    {sc : ScanCursor} (here : s.pc (.thread cfg.cta 0 t) = some (.ready sc))
    {tail : List Work} (pending : sc.cursor.work =
      .emit (syncWaitGroup cfg sc.cursor.ctaPhase) :: tail) :
    (((scanLanesLaunch cfg oracle reach cells).program (.thread cfg.cta 0 t)).next sc s.mem).cursor ≠ none := by
  have lane := ExecInvAt.laneOk inv t ht
  cases eq : phase t with
  | none => rw [eq] at lane; rw [lane.2] at here; cases here
  | some p =>
    rw [eq] at lane
    rcases lane.2 with ⟨sc',hpc,own,ok⟩ | ⟨_,_,_,_,_,_,hpc,_,_⟩
    · rw [here] at hpc; cases hpc
      obtain ⟨cut,hprep,_,_⟩ := lane_prepare_cut ht fit oracleOK ok
      have hnext := prepare_syncWaitHead pending hprep
      have hloc := prepareLocal_of_prepare hprep
      let g := syncWaitGroup cfg sc.cursor.ctaPhase
      let rest := { sc.cursor with work := tail, returned := none }
      have emit : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor s.mem =
          .emitGroup (g.head.emission (.thread cfg.cta 0 t))
            (g.tail.map (·.emission (.thread cfg.cta 0 t))) (rest.resume g) := by
        unfold agentProgramLocal
        dsimp only
        rw [hloc]
        simp only [hnext, ScanConfig.laneArgs, opt_bind_some']
        rfl
      dsimp only [scanLanesLaunch]
      rw [scanLaneProgram_next_emitGroup ht own emit]
      simp [Next.cursor]
    · rw [here] at hpc; cases hpc

private theorem wait_step (fit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (oracleOK : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (inv : ExecInvAt cfg x oracle reach cells s phase) (ht : t < cfg.threadCount) (hp : 0 < i)
    (prev : BeforeWait cfg t i s) (mv : step (scanLanesLaunch cfg oracle reach cells) s ch u) :
    BeforeWait cfg t i u := by
  have st := ExecInvAt.struct inv
  cases mv with
  | @segment a sc seg mem atPC _ _ _ _ =>
    unfold BeforeWait
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.append_nil]
    intro missing
    rcases prev missing with lt | ⟨eq,live⟩
    · exact .inl lt
    refine .inr ⟨eq,?_⟩
    by_cases ha : .thread cfg.cta 0 t = a
    · subst ha
      rw [Function.update_self]
      have sync := StructInv.laneSync st t ht
      rw [atPC] at sync
      obtain ⟨_,_,ph,⟨_,zero|waited⟩ | ⟨_,_,pending,_⟩⟩ := sync
      · exact absurd (ph.symm.trans zero) (by change laneArr cfg s.trace t ≠ 0; omega)
      · rw [ph.trans eq] at waited
        exact absurd waited missing
      · exact wait_live fit oracleOK inv ht atPC pending
    · rw [Function.update_of_ne ha]; exact live
  | @fire a hd tl k final vs atPC owned events =>
    obtain ⟨j,hj,rfl⟩ := StructInv.onlyScanPc st a (by simp [atPC])
    have sync := StructInv.laneSync st j hj
    rw [atPC] at sync
    obtain ⟨rfl,actor,forms⟩ := sync
    cases events with
    | cons _ _ _ _ rest =>
      cases rest
      unfold BeforeWait laneArr
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, trace_arrivals_append_single, actor]
      intro missing
      have old := prev (fun h => missing (List.mem_append_left _ h))
      unfold laneArr at old
      split
      · rename_i bump
        obtain ⟨who,add⟩ := bump
        cases who
        have small : Trace.arrivals s.trace (.thread cfg.cta 0 t) cfg.barCounter < i := by
          rcases old with lt | ⟨eq,_⟩
          · exact lt
          rcases forms with ⟨_,_,e,_,_⟩ | ⟨e,zero|waited,_⟩ | ⟨_,_,_,e,_⟩
          · simp [e, Event.bump?] at add
          · exact absurd (eq.symm.trans zero) (by omega)
          · rw [eq] at waited
            exact absurd (List.mem_append_left _ waited) missing
          · simp [e, Event.bump?] at add
        rcases Nat.eq_or_lt_of_le (Nat.succ_le_of_lt small) with eq | lt
        · exact .inr ⟨eq,by simp⟩
        · exact .inl lt
      · simp only [Nat.add_zero]
        rcases old with lt | ⟨eq,live⟩
        · exact .inl lt
        refine .inr ⟨eq,?_⟩
        by_cases same : t = j
        · subst t; simp
        · rw [Function.update_of_ne (by simp [same])]; exact live
  | deliver out => rw [StructInv.noPending st] at out; simp at out

theorem scan_waits {s0 : DistState} {sched : Schedule} {f : Config ScanCursor}
    (hi : ScanInitState cfg x s0)
    (fit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (oracleOK : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (run : Run (scanLanesLaunch cfg oracle reach cells)
      ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f)
    (done : Complete f) (t : Nat) (ht : t < cfg.threadCount) (i : Nat)
    (hp : 0 < i) (hle : i ≤ 2 * cfg.numIters) :
    (.thread cfg.cta 0 t, Event.wait cfg.barCounter .ge (i * cfg.threadCount)
      (.atomic .cta .acquire)) ∈ f.trace := by
  have go : ∀ {a b : Config ScanCursor} {cs}, Run (scanLanesLaunch cfg oracle reach cells) a cs b →
      ∀ ph, ExecInvAt cfg x oracle reach cells a ph → BeforeWait cfg t i a →
      ∃ ph', ExecInvAt cfg x oracle reach cells b ph' ∧ BeforeWait cfg t i b := by
    intro a b cs path
    induction path with
    | nil => exact fun ph inv old => ⟨ph,inv,old⟩
    | cons mv _ ih =>
      intro ph inv old
      obtain ⟨ph',inv',_⟩ := ExecInvAt.step fit oracleOK inv mv
      exact ih ph' inv' (wait_step fit oracleOK inv ht hp old mv)
  obtain ⟨ph,inv,prior⟩ := go run _ (ExecInvAt.init hi) (fun _ => .inl hp)
  by_contra absent
  have lane := ExecInvAt.laneOk inv t ht
  have pc := done.1 (.thread cfg.cta 0 t)
  cases eq : ph t with
  | none =>
    rw [eq] at lane
    have count : laneArr cfg f.trace t = 2 * cfg.numIters := lane.1
    rcases prior absent with lt | ⟨_,live⟩
    · omega
    · exact live pc
  | some p =>
    rw [eq] at lane
    rcases lane.2 with ⟨_,here,_,_⟩ | ⟨_,_,_,_,_,_,here,_,_⟩ <;>
      (rw [pc] at here; cases here)

#axiomsClean scan_waits

end VeriTile.Bench.AllToAllVdev2DOffset.Composed
