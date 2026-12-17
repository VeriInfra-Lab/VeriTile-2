import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

/-! D2 (#1530). The phase-one shuffle block preserves memory on a
successful visit. This fact needs neither an oracle value specification
nor a hypothesis about how many of the guarded stages execute. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedShuffleMem
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge
open AlignedExec (Storage)
open AlignedLoad (rowRest)
open private visitNodes visitNode visitSite lowerSite lowerExtra lowerWarpPremise
  Prefix.run stepPrefixCode Advance Advance.more Advance.cut writeCode intOrNatResult
  from VeriTile.Dist.Frontend.TritonDist.Segments

variable {args : LaunchArgs} {ev out : Prefix} {pc last : Cursor} {st : Storage}

private theorem code_mem {ss : List Stmt} (free : ss.all storeFree = Bool.true)
    (run : Prefix.run ev ss = some out) : out.state.mem = ev.state.mem := by
  unfold Prefix.run at run
  obtain ⟨_, _, run⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨s, step, final⟩ := Option.bind_eq_some_iff.mp run
  cases final
  rw [stepPrefixCode_eq] at step
  exact storeFree_stepStmts_mem ss _ s free step

private def Safe (ns : List Node) : Prop :=
  ∀ {args ev pc out last}, visitNodes args ns ev pc = some (Advance.more out last) →
    out.state.mem = ev.state.mem

private theorem empty : Safe [] := by
  intro args ev pc out last run
  rw [visitNodes] at run
  cases run
  rfl

private theorem cons {node : Node} {ns : List Node}
    (head : ∀ {args ev pc out last}, visitNode args node ev pc = some (Advance.more out last) →
      out.state.mem = ev.state.mem)
    (tail : Safe ns) : Safe (node :: ns) := by
  intro args ev pc out last run
  rw [visitNodes] at run
  obtain ⟨step, first, rest⟩ := Option.bind_eq_some_iff.mp run
  cases step with
  | cut => cases rest
  | more p k => exact (tail (args := args) (ev := p) (pc := k) rest).trans (head first)

private theorem code {ss : List Stmt} {ns : List Node}
    (free : ss.all storeFree = Bool.true) (tail : Safe ns) : Safe (.code ss :: ns) := by
  refine cons ?_ tail
  intro args ev pc out last run
  rw [visitNode] at run
  obtain ⟨p, first, rest⟩ := Option.bind_eq_some_iff.mp run
  cases rest
  exact code_mem free first

private theorem branch {cond : RegName} {ns yes : List Node}
    (arm : Safe yes) (tail : Safe ns) : Safe (.branch cond yes [] :: ns) := by
  refine cons ?_ tail
  intro args ev pc out last run
  rw [visitNode] at run
  obtain ⟨v, _, onward⟩ := Option.bind_eq_some_iff.mp run
  split at onward
  · exact arm onward
  · exact empty onward

private theorem lower_shuffle {id : Nat} {s : BlockState} {ws : List Work}
    (run : lowerSite args pc s (mkShflUpSite id st) = some (last, ws)) :
    ∃ value, ws = [writeCode (.assign .int [] (siteReg id "_result") (.constInt value))] := by
  simp only [lowerSite, lowerExtra, mkShflUpSite, LanguageExtra.Call.lower] at run
  obtain ⟨_, _, run⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨act, check, run⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨_, _, check⟩ := Option.bind_eq_some_iff.mp check
  obtain ⟨_, _, check⟩ := Option.bind_eq_some_iff.mp check
  obtain ⟨_, _, check⟩ := Option.bind_eq_some_iff.mp check
  cases check
  simp only [lowerWarpPremise] at run
  obtain ⟨o, _, run⟩ := Option.bind_eq_some_iff.mp run
  cases ha : args.agent with
  | thread c g t =>
    cases g with
    | zero =>
      simp only [ha] at run
      obtain ⟨_, _, fin⟩ := Option.bind_eq_some_iff.mp run
      cases fin
      exact ⟨_, rfl⟩
    | succ => simp [ha] at run
  | _ => simp [ha] at run

private theorem shuffle {id : Nat} {ns : List Node} (tail : Safe ns) :
    Safe (.site (mkShflUpSite id st) :: ns) := by
  refine cons ?_ tail
  intro args ev pc out last run
  rw [visitNode] at run
  obtain ⟨⟨k, ws⟩, ls, more⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨v, rfl⟩ := lower_shuffle ls
  simp only [writeCode, visitSite] at more
  obtain ⟨p, step, lastStep⟩ := Option.bind_eq_some_iff.mp more
  cases lastStep
  exact code_mem (by simp [storeFree]) step

private theorem arm_safe (st : Storage) (v lane len ctr res : RegName) (cond : String)
    (ids : List Nat) : Safe (warpPrefixArmNodes st v lane len ctr res cond ids) := by
  induction ids generalizing cond with
  | nil => exact empty
  | cons id rest ih =>
    simp only [warpPrefixArmNodes]
    cases rest with
    | nil => exact code (by simp [storeFree]) (shuffle (code (by simp [storeFree]) empty))
    | cons next more => exact code (by simp [storeFree]) (shuffle (code (by simp [storeFree]) (branch (ih _) empty)))

/-- The exact pair of nodes before the row suffix, including all nested
shuffle guards. The premise records a normal return from this block. -/
theorem preserved {b : Bool} {loc psum : RegionName} {A : Nat}
    (run : visitNodes args ((rowRest b loc psum A st).take 2) ev pc =
      some (Advance.more out last)) : out.state.mem = ev.state.mem := by
  have safe : Safe ((rowRest b loc psum A st).take 2) := by
    refine code ?_ (branch ?_ empty)
    · simp [storeFree]
    · apply arm_safe
  exact safe run

#axiomsClean code_mem
/--
info: Trust assumptions used by code_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions code_mem

#axiomsClean empty
/--
info: Trust assumptions used by empty:
  none
-/
#guard_msgs in
#print_trust_assumptions empty

#axiomsClean cons
/--
info: Trust assumptions used by cons:
  none
-/
#guard_msgs in
#print_trust_assumptions cons

#axiomsClean code
/--
info: Trust assumptions used by code:
  none
-/
#guard_msgs in
#print_trust_assumptions code

#axiomsClean branch
/--
info: Trust assumptions used by branch:
  none
-/
#guard_msgs in
#print_trust_assumptions branch

#axiomsClean lower_shuffle
/--
info: Trust assumptions used by lower_shuffle:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_shuffle

#axiomsClean shuffle
/--
info: Trust assumptions used by shuffle:
  none
-/
#guard_msgs in
#print_trust_assumptions shuffle

#axiomsClean arm_safe
/--
info: Trust assumptions used by arm_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions arm_safe

#axiomsClean preserved
/--
info: Trust assumptions used by preserved:
  none
-/
#guard_msgs in
#print_trust_assumptions preserved

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedShuffleMem
