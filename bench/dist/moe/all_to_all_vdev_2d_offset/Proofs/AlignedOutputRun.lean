import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOutputStore

/-! D2 (#1530). Execute one output lane from the second barrier's
released cursor to retirement. An active lane commits a scalar local
offset. Only later rows need to load the previous aligned sum. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExec AlignedEntry
open AlignedLaunch (cta lane)
open AlignedFire (Clean)
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private cells from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSegment

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

variable {A : Nat} {x : Input} {cw : CellWrites} {s : Config Cursor} {t : Nat}
  {width : Nat} {w i : Fin 32} {v : Int} {pc : Cursor} {out : Prefix}

/-- Run the last segment of the masked or post-store path. The lack of
a next site makes the actual agent program retire this lane. -/
private theorem output_halt (clean : Clean (kernel A x cw) s 2048)
    (ready : s.pc (lane t) = some (.ready pc)) (ret : pc.returned = none)
    (enter : pc.enter (s.mem.view (lane t)) = some (s.mem.view (lane t)))
    (cut : pc.prepare (args cta 2 (AlignedOracle.oracle Bool.false x A) t)
      (s.mem.view (lane t)) = some ⟨out, none⟩)
    (mem : out.state.mem = (s.mem.view (lane t)).mem) :
    ∃ f, Run (kernel A x cw) s [.agent (lane t)] f ∧ Clean (kernel A x cw) f 2048 ∧
      f.pc (lane t) = none ∧ f.mem.cell = s.mem.cell := by
  let a := args cta 2 (AlignedOracle.oracle Bool.false x A) t
  let l := kernel A x cw
  let seg := (agentProgramLocal a).segment pc
  let post := s.mem.setView (lane t) out.state
  have hp : prepareLocal a pc s.mem = some ⟨out, none⟩ := cut
  have start : enterDist a pc s.mem = some s.mem := by simp [enterDist, ret]
  have code := Cursor.prepare_code_runs cut enter
  have run : seg.run s.mem = some post := by
    simp [seg, agentProgramLocal, hp, start, Segment.ofStmts]
    exact ⟨out.state, code, rfl⟩
  have action : (l.program (lane t)).next pc s.mem = .finish := by
    change (agentProgramLocal a).next pc s.mem = _
    simp [agentProgramLocal, hp]
  have access : ∀ q, q ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt l.symm (lane t) q ∧ ¬ InFlight s.trace q := by
    intro q hq
    refine ⟨?_, clean.2.1 q⟩
    simp only [seg, agentProgramLocal, hp, start, Set.mem_union, Segment.ofStmts,
      Set.mem_setOf_eq] at hq
    rcases hq with ⟨u, _, rfl⟩ | ⟨u, _, rfl⟩ <;>
      exact accessibleAt_global_symmAll (a := lane t) (r := u.1) (off := u.2)
  have move := step.segment (l := l) (s := s) (a := lane t) (pc := pc) (seg := seg)
    ready rfl rfl access run
  rw [action] at move
  refine ⟨_, .cons move (.nil _), ?_, ?_, cells rfl mem⟩
  · simpa [Clean, Machine.trace, Occurrence.event?] using clean
  · simp only [Function.update_self]
    rfl

/-- Issue the address and value computed by the cursor, fire the actual
store, and retire. The cell equalities use both CellWrites readback laws. -/
private theorem output_commit (clean : Clean (kernel A x cw) s 2048)
    (ready : s.pc (lane (tid w i)) = some (.ready pc))
    (ret : pc.returned = none ∨ ∃ (r : RegName) (u : Int),
      pc.returned = some (⟨r, .int, []⟩, [(0, .of .int u)]))
    (cut : pc.prepare (args cta 2 (AlignedOracle.oracle Bool.false x A) (tid w i))
      (s.mem.view (lane (tid w i))) = some ⟨out, some
        (storeSiteGroup outputStoreId (outputAddr width w i) v, outputNext A (tid w i))⟩)
    (mem : out.state.mem = (s.mem.view (lane (tid w i))).mem) :
    ∃ f, Run (kernel A x cw) s
        [.agent (lane (tid w i)), .agent (lane (tid w i)), .agent (lane (tid w i))] f ∧
      Clean (kernel A x cw) f 2048 ∧ f.pc (lane (tid w i)) = none ∧
      f.mem.cell (outputAddr width w i) = .of .int v ∧
      ∀ q, q ≠ outputAddr width w i → f.mem.cell q = s.mem.cell q := by
  let l := kernel A x cw
  let t := tid w i
  let q := outputAddr width w i
  obtain ⟨m, rs, ws, issue, hist, pend, wait, same, _, _⟩ := AlignedSegment.issue
    (l := l) rfl (fun _ => rfl) ready clean.2.1 ret rfl cut mem
  have eq : m.trace = s.trace := by simp [Machine.trace, hist, Occurrence.event?]
  let e := (storeSiteGroup outputStoreId q v).head.emission (lane t)
  have access : e.event.AccessibleBy l.symm e.actor := by
    intro kind p mode h
    obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.mp h)
    exact accessibleAt_global_symmAll (a := lane t) (r := "loc") (off := w.val * width + i.val)
  have fired : Fire l m.toMachine e (cw.put m.mem q (.of .int v)) m.pending none :=
    .store (lane t) q (.atomic .gpu .relaxed) (.of .int v)
  obtain ⟨g, fire, hist', empty, atPC, post, _⟩ :=
    AlignedFire.one wait rfl (pend.trans clean.1) (eq.symm ▸ clean.2.1) access fired
  have parked : g.pc (lane t) = some (.ready (outputNext A t)) := atPC
  have good : Clean l g 2048 := by
    apply AlignedFire.advance (t := t) (rs := rs) (ws := ws) (e := e) clean _ empty .access
    rw [hist', hist, List.append_assoc]
    rfl
  have ht : t < 1024 := by unfold t tid; omega
  obtain ⟨f, finish, done, stopped, frame⟩ :=
    output_halt good parked rfl rfl (output_finish (A := A) _ ht _) rfl
  refine ⟨f, .cons issue (.cons fire finish), done, stopped, ?_, ?_⟩
  · rw [frame, post, cw.read_same]
  · intro p ne
    rw [frame, post, cw.read_other _ _ _ _ ne, same]

open private bumpMem from VeriTile.Dist.Exec

private theorem group_regs {l : Launch Cursor} {a : Agent} {m n : Machine}
    {es : List Emission} {vs : List (Option MemCell)}
    (run : FireGroup l a m es n vs) (b : Agent) :
    (n.mem.view b).regs = (m.mem.view b).regs := by
  have frame (s : DistState) (p : Addr) (v : MemCell) :
      ((l.cells.put s p v).view b).regs = (s.view b).regs :=
    (congrArg BlockState.regs (l.cells.local_frame _ _ _ _)).symm
  induction run with
  | nil => rfl
  | cons _ _ _ fired _ ih =>
    refine ih.trans ?_
    cases fired <;> first | rfl | exact frame _ _ _ | skip
    unfold bumpMem
    split <;> first | rfl | exact frame _ _ _

private theorem segment_regs {m n : DistState} (a : Agent) (ne : a ≠ lane t)
    (run : ((kernel A x cw).program (lane t) |>.segment pc).run m = some n) :
    (n.view a).regs = (m.view a).regs := by
  let arg := args cta 2 (AlignedOracle.oracle Bool.false x A) t
  change ((agentProgramLocal arg).segment pc).run m = some n at run
  simp only [agentProgramLocal, Segment.ofStmts] at run
  obtain ⟨cut, _, more⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨start, enter, post⟩ := Option.bind_eq_some_iff.mp more
  obtain ⟨result, _, rfl⟩ := Option.map_eq_some_iff.mp post
  have same : start.context a = m.context a := by
    unfold enterDist at enter
    split at enter
    · cases enter
      rfl
    · obtain ⟨_, _, tail⟩ := Option.bind_eq_some_iff.mp enter
      obtain ⟨entered, _, eq⟩ := Option.bind_eq_some_iff.mp tail
      have same : m.setView (lane t) entered = start := Option.some.inj eq
      rw [← same]
      exact DistState.context_setSubView_ne m ne entered
  have keep : ∀ b, (start.setView (lane t) b).context a = m.context a :=
    fun b => (DistState.context_setSubView_ne start ne b).trans same
  cases a <;> first | rfl | exact congrArg (fun c => c.regs) (keep _)

/-- A schedule that only advances one lane of this launch preserves
all other agents' cursors and visible registers, including other CTAs. -/
theorem output_frame {cs : Schedule} {f : Config Cursor} (run : Run (kernel A x cw) s cs f)
    (only : ∀ c ∈ cs, c = .agent (lane t)) (a : Agent) (ne : a ≠ lane t) :
    f.pc a = s.pc a ∧ (f.mem.view a).regs = (s.mem.view a).regs := by
  induction run with
  | nil => exact ⟨rfl, rfl⟩
  | cons move _ ih =>
    obtain ⟨cur, regs⟩ := ih (fun c h => only c (List.mem_cons_of_mem _ h))
    obtain rfl := only _ List.mem_cons_self
    refine ⟨cur.trans ?_, regs.trans ?_⟩
    · cases move <;> exact Function.update_of_ne ne _ _
    · cases move with
      | segment _ code _ _ run =>
        rw [code] at run
        exact segment_regs a ne run
      | fire _ _ group => exact group_regs group a

/-- An inactive lane needs just its terminal segment. The store takes
two choices, and a preceding load takes another two for a later row. -/
def outputChoices (width : Nat) (w i : Fin 32) : Schedule :=
  List.replicate (if i.val < width then (if w.val = 0 then 3 else 5) else 1)
    (.agent (lane (tid w i)))

/-- From a released lane, run to termination. A masked lane preserves
all cells. Warp zero writes its local prefix directly. Other active
warps first fire the load from the previous row's partial-sum slot. -/
theorem output_run_all (clean : Clean (kernel A x cw) s 2048)
    (pc : s.pc (lane (tid w i)) = some (.ready (released2 A (tid w i))))
    (regs : OutputRegs width w i v (s.mem.view (lane (tid w i)))) (add : Int)
    (previous : 0 < w.val → s.mem.cell (previousSlot w) = .of .int add) :
    ∃ f, Run (kernel A x cw) s (outputChoices width w i) f ∧ Clean (kernel A x cw) f 2048 ∧
      f.pc (lane (tid w i)) = none ∧ (∀ a, a ≠ lane (tid w i) → f.pc a = s.pc a ∧ (f.mem.view a).regs = (s.mem.view a).regs) ∧
      (∀ q, q ≠ outputAddr width w i → f.mem.cell q = s.mem.cell q) ∧
      (i.val < width → f.mem.cell (outputAddr width w i) =
        .of .int (if w.val = 0 then v else v + add)) ∧
      (width ≤ i.val → f.mem.cell = s.mem.cell) := by
  have only : ∀ c ∈ outputChoices width w i, c = .agent (lane (tid w i)) := by
    intro c hc
    exact (List.mem_replicate.mp hc).2
  let o := AlignedOracle.oracle Bool.false x A
  by_cases active : i.val < width
  · by_cases zero : w.val = 0
    · have eq : w = 0 := Fin.ext zero
      subst w
      obtain ⟨out, cut, mem⟩ := output_store_zero (A := A) o regs active
      obtain ⟨f, run, good, stop, value, frame⟩ :=
        output_commit clean pc (.inl rfl) cut mem
      have mov : Run (kernel A x cw) s (outputChoices width 0 i) f := by
        simp only [outputChoices, if_pos active, if_pos zero]
        exact run
      exact ⟨f, mov, good, stop, output_frame mov only, frame, fun _ => value,
        fun h => (active.not_ge h).elim⟩
    · have pos : 0 < w.val := by omega
      obtain ⟨out, cut, mem, kept⟩ := output_load (A := A) o regs pos active
      obtain ⟨mid, read, safe, next, view, _, same⟩ :=
        load_cell (region := "psum") (off := w.val - 1) (id := outputId)
          (next := outputResume A (tid w i)) clean pc rfl (previous pos) cut mem
      have live : OutputRegs width w i v (mid.mem.view (lane (tid w i))) := view.symm ▸ kept
      have loaded : mid.pc (lane (tid w i)) = some (.ready (outputLoaded A w i add)) := next
      obtain ⟨result, write, keep⟩ := output_store (A := A) o live add
      obtain ⟨f, run, good, stop, value, frame⟩ :=
        output_commit safe loaded (.inr ⟨ScanBridge.siteReg outputId "_result", add, rfl⟩)
          write keep
      have mov : Run (kernel A x cw) s (outputChoices width w i) f := by
        simp only [outputChoices, if_pos active, if_neg zero]
        exact append read run
      refine ⟨f, mov, good, stop, output_frame mov only, ?_, ?_,
        fun h => (active.not_ge h).elim⟩
      · intro q ne
        rw [frame q ne, same]
      · intro _
        rw [if_neg zero]
        exact value
  · obtain ⟨out, cut, mem, _⟩ := output_masked (A := A) o regs (not_lt.mp active)
    obtain ⟨f, run, good, stop, frame⟩ := output_halt clean pc rfl rfl cut mem
    have mov : Run (kernel A x cw) s (outputChoices width w i) f := by
      simp only [outputChoices, if_neg active]
      exact run
    exact ⟨f, mov, good, stop, output_frame mov only, fun q _ => congrFun frame q,
      fun h => (active h).elim, fun _ => frame⟩

/-- Lane-indexed form for composing a sweep over the 1024 lanes. -/
theorem output_run (clean : Clean (kernel A x cw) s 2048)
    (pc : s.pc (lane (tid w i)) = some (.ready (released2 A (tid w i))))
    (regs : OutputRegs width w i v (s.mem.view (lane (tid w i)))) (add : Int)
    (previous : 0 < w.val → s.mem.cell (previousSlot w) = .of .int add) :
    ∃ cs f, Run (kernel A x cw) s cs f ∧ Clean (kernel A x cw) f 2048 ∧
      f.pc (lane (tid w i)) = none ∧ Others (tid w i) s f ∧
      (∀ q, q ≠ outputAddr width w i → f.mem.cell q = s.mem.cell q) ∧
      (i.val < width → f.mem.cell (outputAddr width w i) =
        .of .int (if w.val = 0 then v else v + add)) ∧
      (width ≤ i.val → f.mem.cell = s.mem.cell) := by
  obtain ⟨f, run, safe, stop, others, frame, value, masked⟩ :=
    output_run_all clean pc regs add previous
  exact ⟨_, f, run, safe, stop, fun j ne => others _ (show lane j ≠ lane (tid w i) by
    simp [lane, ne]), frame, value, masked⟩

#axiomsClean output_halt
/--
info: Trust assumptions used by output_halt:
  none
-/
#guard_msgs in
#print_trust_assumptions output_halt

#axiomsClean output_commit
/--
info: Trust assumptions used by output_commit:
  none
-/
#guard_msgs in
#print_trust_assumptions output_commit

#axiomsClean group_regs
/--
info: Trust assumptions used by group_regs:
  none
-/
#guard_msgs in
#print_trust_assumptions group_regs

#axiomsClean segment_regs
/--
info: Trust assumptions used by segment_regs:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_regs

#axiomsClean output_frame
/--
info: Trust assumptions used by output_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions output_frame

#axiomsClean output_run_all
/--
info: Trust assumptions used by output_run_all:
  none
-/
#guard_msgs in
#print_trust_assumptions output_run_all

#axiomsClean output_run
/--
info: Trust assumptions used by output_run:
  none
-/
#guard_msgs in
#print_trust_assumptions output_run

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
