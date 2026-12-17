import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedFirstRun
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedPartial

/-! D2 (#1530). Commit a prepared partial-sum store on the signed machine.
The segment installs the returned row element before running the emitted
code. The store updates the indicated physical word and leaves all registers
of the executing lane at their post-segment values. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedCommit
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec AlignedEntry AlignedLoad AlignedFirstRun
open AlignedLaunch (Shuffle cta lane)
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram

def storeAt (t warp : Nat) (incl : Int) : Emission :=
  ⟨lane t, .access .store ⟨.global 0, "psum", warp⟩ (.atomic .gpu .relaxed), .store (.of .int incl)⟩

set_option maxRecDepth 12000

private theorem install (σ : DistState) (t : Nat) (r : RegName) (v : Int) :
    let b := (σ.view (lane t)).setReg r .int [] (Tile.scalar v)
    (σ.setView (lane t) b).view (lane t) = b := by
  change (σ.setSubView (lane t) _).subView (lane t) = _
  rw [DistState.subView_setSubView _ (c := cta) rfl]
  rfl

set_option maxHeartbeats 1200000 in
/-- Two scheduler choices from a successful post-load cut. Empty pending
and clear transfer history are stated separately for the input configuration.
The continuation is exactly the cursor returned by preparation. -/
theorem run_cut {A width t warp : Nat} {sh : Shuffle} {cells : CellWrites}
    {incl v : Int} {s : Config Cursor} {out : Prefix} {next : Cursor}
    (ready : s.pc (lane t) = some (.ready (afterRead v A)))
    (empty : s.pending = []) (clear : ∀ q, ¬ InFlight s.trace q)
    (cut : (afterRead v A).prepare (args cta width (oracle sh) t) (s.mem.view (lane t)) =
      some ⟨out, some (storeSiteGroup (AlignedPartial.storeId Bool.false)
        ⟨.global 0, "psum", warp⟩ incl, next)⟩) :
    ∃ f rs ws,
      Run (launch width sh cells A) s [.agent (lane t), .agent (lane t)] f ∧
      f.history = s.history ++ [.segment (lane t) rs ws, .issued (lane t) (storeAt t warp incl)] ∧
      f.mem.cell ⟨.global 0, "psum", warp⟩ = .of .int incl ∧
      f.pending = [] ∧ f.pc (lane t) = some (.ready next) ∧
      (f.mem.view (lane t)).regs = out.state.regs := by
  let a := args cta width (oracle sh) t
  let l := launch width sh cells A
  let seg := (agentProgramLocal a).segment (afterRead v A)
  let r := siteReg (loadId Bool.false) "_result"
  let entered := (s.mem.view (lane t)).setReg r .int [] (Tile.scalar v)
  let start := s.mem.setView (lane t) entered
  let post := start.setView (lane t) out.state
  let p : Addr := ⟨.global 0, "psum", warp⟩
  let g := storeSiteGroup (AlignedPartial.storeId Bool.false) p incl
  let k := next.resume g
  let h := storeAt t warp incl
  have hprog : l.program (lane t) = agentProgramLocal a := rfl
  have hp : prepareLocal a (afterRead v A) s.mem = some ⟨out, some (g, next)⟩ := cut
  have entry : (afterRead v A).enter (s.mem.view (lane t)) = some entered :=
    ScanIter.cursor_enter_int_scalar (r := r) (v := v) rfl rfl
  have hent : enterDist a (afterRead v A) s.mem = some start := by
    change (do
      let b ← (afterRead v A).enter (s.mem.view (lane t))
      pure (s.mem.setView (lane t) b)) = some start
    rw [entry]
    rfl
  have hr : stepStmts out.code (start.view (lane t)) = some out.state := by
    rw [show start.view (lane t) = entered from install s.mem t r v]
    exact Cursor.prepare_code_runs cut entry
  have hrun : seg.run s.mem = some post := by
    simp [seg, agentProgramLocal, hp, hent, Segment.ofStmts]
    exact ⟨out.state, hr, rfl⟩
  have hn : (l.program (lane t)).next (afterRead v A) s.mem = .emitGroup h [] k := by
    rw [hprog]
    simp [agentProgramLocal, hp]
    exact ⟨rfl, rfl, rfl⟩
  let mid : Config Cursor := { s with
    mem := post
    history := s.history ++ [.segment (lane t) (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc (lane t) (some (.waiting h [] k)) }
  have st : step l s (.agent (lane t)) mid := by
    have st := step.segment (l := l) (s := s) (a := lane t) (pc := afterRead v A) (seg := seg)
      ready (by rw [hprog]) rfl
      (by
        intro q hq
        refine ⟨?_, clear q⟩
        simp only [seg, agentProgramLocal, hp, hent, Set.mem_union, Segment.ofStmts,
          Set.mem_setOf_eq] at hq
        rcases hq with ⟨u, _, rfl⟩ | ⟨u, _, rfl⟩ <;> exact accessibleAt_global_symmAll)
      hrun
    rw [hn] at st
    exact st
  have sameTrace : mid.trace = s.trace := by
    simp [Machine.trace, mid, Occurrence.event?]
  have fired : FireGroup l (lane t) mid.toMachine [h]
      ⟨cells.put post p (.of .int incl), mid.history ++ [.issued (lane t) h], s.pending⟩ [none] := by
    refine .cons ?_ ?_ ?_ (.store _ _ _ _) (.nil _)
    · intro kind q mode hq
      obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.mp hq)
      exact accessibleAt_global_symmAll (a := lane t) (r := "psum") (off := warp)
    · intro _ q _ _
      rw [sameTrace]
      exact clear q
    · simp [PendingFence, mid, empty]
  have fire := step.fire (s := mid) (k := k) (by simp [mid])
    (by intro x hx; obtain rfl := List.mem_singleton.mp hx; rfl) fired
  refine ⟨_, seg.reads s.mem, seg.writes s.mem, .cons st (.cons fire (.nil _)), ?_,
    cells.read_same _ _ _, empty, ?_, ?_⟩
  · exact List.append_assoc _ _ _
  · simp only [Function.update_self]
    rfl
  · have reg := congrArg BlockState.regs (cells.local_frame post p (.of .int incl) (lane t))
    change ((cells.put post p (.of .int incl)).view (lane t)).regs = _
    rw [← reg]
    change ((start.setSubView (lane t) out.state).subView (lane t)).regs = _
    rw [DistState.subView_setSubView _ (c := cta) rfl]

#axiomsClean install
/--
info: Trust assumptions used by install:
  none
-/
#guard_msgs in
#print_trust_assumptions install

#axiomsClean run_cut
/--
info: Trust assumptions used by run_cut:
  none
-/
#guard_msgs in
#print_trust_assumptions run_cut

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedCommit
