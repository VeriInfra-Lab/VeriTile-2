import bench.dist.moe.all_to_all_vdev_2d_offset.Kernels

/-! Decision c1: a branch-structured trial on the exact V1 root. The checker
looks at the role-selected CTA IR, joins both arms of each branch, and
reduces only the static kind of one ordinary node at a time. No whole-root
reflexive reduction, native computation, hardware semantics, or new axiom.
The source audit independently checks the precise two loops, offsets, and
cooperative flag. This is not the #184 execution or correctness proof. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset

open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist

set_option maxRecDepth 24000
set_option maxHeartbeats 60000000
set_option pp.maxSteps 3000

mutual
private def hasStore : Stmt → Bool
  | .store .. => Bool.true
  | .forLoop _ _ body | .forRange _ _ _ _ body | .forRangeDyn _ _ _ _ body
  | .forRangeInt _ _ _ _ body | .ifThen _ body => hasStores body
  | .ifThenElse _ a b => hasStores a || hasStores b
  | _ => Bool.false

private def hasStores : List Stmt → Bool
  | [] => Bool.false
  | s :: ss => hasStore s || hasStores ss
end

private def isGet : Node → Bool
  | .site s => match s.call with
    | .shmem (.copy (.get Bool.true) ..) => Bool.true
    | _ => Bool.false
  | _ => Bool.false

mutual
private def hasGet : Node → Bool
  | .loop _ _ body => hasGets body
  | .branch _ yes no => hasGets yes || hasGets no
  | node => isGet node

private def hasGets : List Node → Bool
  | [] => Bool.false
  | node :: rest => hasGet node || hasGets rest
end

private def allowedGetLoopNode : Node → Bool
  | .code stmts => !hasStores stmts
  | n => isGet n

private def codePhase : Stmt → List String
  | .forLoop _ _ body | .forRange _ _ _ _ body | .forRangeDyn _ _ _ _ body
  | .forRangeInt _ _ _ _ body =>
    if hasStores body then ["writeback-loop"] else ["other-loop"]
  | .assign .. => []
  | _ => ["unexpected-statement"]

private def phase : Node → List String
  | .loop _ _ body =>
    if hasGets body then
      if (body.filter isGet).length == 1 && body.all allowedGetLoopNode then ["get-loop"]
      else ["mixed-get-loop"]
    else ["other-loop"]
  | .site s => match s.call with
    | .shmem (.copy (.get Bool.true) ..) => ["unexpected-get"]
    | .gridBarrier _ => ["grid"]
    | _ => ["other-site"]
  | .code stmts => stmts.flatMap codePhase
  | _ => ["other-node"]


/- The checked source adapter can place the common continuation separately
   in both arms of a launch-determined branch. Check both actual IR arms,
   not an imagined flat list of top-level CTA nodes. -/
inductive PhaseState where
  | before | fetched | rendezvous | written | bad
  deriving DecidableEq

private def advance (s : PhaseState) (tag : String) : PhaseState :=
  match s with
  | .before =>
    if tag == "get-loop" then .fetched
    else if tag == "mixed-get-loop" || tag == "unexpected-get" then .bad else .before
  | .fetched => if tag == "grid" then .rendezvous else .bad
  | .rendezvous => if tag == "writeback-loop" then .written else .bad
  | .written | .bad => .bad

private def isBranch : Node → Bool
  | .branch .. => Bool.true
  | _ => Bool.false

mutual
private def evalNode (s : PhaseState) : Node → Option PhaseState
  | .branch _ yes no => do
      let y ← evalNodes s yes
      let n ← evalNodes s no
      if y = n then some y else none
  | node => some ((phase node).foldl advance s)

private def evalNodes (s : PhaseState) : List Node → Option PhaseState
  | [] => some s
  | node :: rest => do
      let next ← evalNode s node
      evalNodes next rest
end

private theorem nodes_nil (s : PhaseState) : evalNodes s [] = some s := rfl

private theorem nodes_cons {s m t : PhaseState} {node : Node} {rest : List Node}
    (hn : evalNode s node = some m) (hr : evalNodes m rest = some t) :
    evalNodes s (node :: rest) = some t := by
  simp [evalNodes, hn, hr]

private theorem node_branch {s t : PhaseState} {condition : RegName} {yes no : List Node}
    (hy : evalNodes s yes = some t) (hn : evalNodes s no = some t) :
    evalNode s (.branch condition yes no) = some t := by
  simp [evalNode, hy, hn]

private theorem node_plain {s t : PhaseState} {node : Node}
    (nonbranch : isBranch node = Bool.false)
    (h : (phase node).foldl advance s = t) : evalNode s node = some t := by
  cases node <;> simp_all [isBranch, evalNode]


/- All syntactic paths, choosing either arm of each front-end branch.
Loops are inspected at their static site, not unrolled or assumed to run. -/
mutual
private def nodeTraces : Node → List (List String)
  | .branch _ yes no => nodesTraces yes ++ nodesTraces no
  | node => [phase node]

private def nodesTraces : List Node → List (List String)
  | [] => [[]]
  | node :: rest =>
      (nodeTraces node).flatMap fun front =>
        (nodesTraces rest).map fun back => front ++ back
end

mutual
private theorem node_trace_exists (node : Node) : ∃ trace, trace ∈ nodeTraces node := by
  cases node
  case branch _ yes no =>
    obtain ⟨trace, ht⟩ := nodes_trace_exists yes
    exact ⟨trace, by simp only [nodeTraces, List.mem_append]; exact Or.inl ht⟩
  all_goals
    exact ⟨_, by simp only [nodeTraces, List.mem_singleton]; rfl⟩
termination_by structural node

private theorem nodes_trace_exists (nodes : List Node) : ∃ trace, trace ∈ nodesTraces nodes := by
  cases nodes with
  | nil => exact ⟨[], by simp [nodesTraces]⟩
  | cons node rest =>
    obtain ⟨front, hf⟩ := node_trace_exists node
    obtain ⟨back, hb⟩ := nodes_trace_exists rest
    exact ⟨front ++ back, by
      simp only [nodesTraces, List.mem_flatMap, List.mem_map]
      exact ⟨front,hf,back,hb,rfl⟩⟩
termination_by structural nodes
end

private theorem nodes_cons_inv {s t : PhaseState} {node : Node} {rest : List Node}
    (h : evalNodes s (node :: rest) = some t) :
    ∃ m, evalNode s node = some m ∧ evalNodes m rest = some t := by
  cases he : evalNode s node with
  | none => simp [evalNodes, he] at h
  | some m =>
    exact ⟨m, rfl, by simpa [evalNodes, he] using h⟩

private theorem node_branch_inv {s t : PhaseState} {condition : RegName} {yes no : List Node}
    (h : evalNode s (.branch condition yes no) = some t) :
    evalNodes s yes = some t ∧ evalNodes s no = some t := by
  cases hy : evalNodes s yes with
  | none => simp [evalNode, hy] at h
  | some y =>
    cases hn : evalNodes s no with
    | none => simp [evalNode, hy, hn] at h
    | some n =>
      by_cases hEq : y = n
      · subst n
        simp [evalNode, hy, hn] at h
        subst t
        simp
      · simp [evalNode, hy, hn, hEq] at h

mutual
private theorem node_traces_sound (node : Node) (s t : PhaseState)
    (h : evalNode s node = some t) (trace : List String)
    (ht : trace ∈ nodeTraces node) : trace.foldl advance s = t := by
  cases node
  case branch cond yes no =>
    obtain ⟨hy,hn⟩ := node_branch_inv h
    simp only [nodeTraces, List.mem_append] at ht
    rcases ht with ht | ht
    · exact nodes_traces_sound yes s t hy trace ht
    · exact nodes_traces_sound no s t hn trace ht
  all_goals
    simp only [nodeTraces, List.mem_singleton] at ht
    subst trace
    simpa [evalNode] using h
termination_by structural node

private theorem nodes_traces_sound (nodes : List Node) (s t : PhaseState)
    (h : evalNodes s nodes = some t) (trace : List String)
    (ht : trace ∈ nodesTraces nodes) : trace.foldl advance s = t := by
  cases nodes with
  | nil =>
    simp only [nodesTraces, List.mem_singleton] at ht
    subst trace
    simpa [evalNodes] using h
  | cons node rest =>
    obtain ⟨m,hm,hr⟩ := nodes_cons_inv h
    simp only [nodesTraces, List.mem_flatMap, List.mem_map] at ht
    obtain ⟨front,hfront,back,hback,rfl⟩ := ht
    rw [List.foldl_append, node_traces_sound node s m hm front hfront,
      nodes_traces_sound rest m t hr back hback]
termination_by structural nodes
end

private theorem bad_fold (tags : List String) : tags.foldl advance .bad = .bad := by
  induction tags with
  | nil => rfl
  | cons tag tags ih => simpa [List.foldl, advance] using ih

private theorem written_only_nil (tags : List String)
    (h : tags.foldl advance .written = .written) : tags = [] := by
  cases tags with
  | nil => rfl
  | cons tag rest => simp [List.foldl, advance, bad_fold] at h

private theorem rendezvous_suffix (tags : List String)
    (h : tags.foldl advance .rendezvous = .written) : tags = ["writeback-loop"] := by
  cases tags with
  | nil => simp at h
  | cons tag rest =>
    by_cases he : tag = "writeback-loop"
    · subst tag
      have hh : rest.foldl advance .written = .written := by simpa [List.foldl, advance] using h
      rw [written_only_nil rest hh]
    · simp [List.foldl, advance, he, bad_fold] at h

private theorem fetched_suffix (tags : List String)
    (h : tags.foldl advance .fetched = .written) : tags = ["grid", "writeback-loop"] := by
  cases tags with
  | nil => simp at h
  | cons tag rest =>
    by_cases he : tag = "grid"
    · subst tag
      have hh : rest.foldl advance .rendezvous = .written := by simpa [List.foldl, advance] using h
      rw [rendezvous_suffix rest hh]
    · simp [List.foldl, advance, he, bad_fold] at h

private theorem written_suffix (tags : List String)
    (h : tags.foldl advance .before = .written) :
    tags.dropWhile (· != "get-loop") = ["get-loop", "grid", "writeback-loop"] := by
  induction tags with
  | nil => simp at h
  | cons tag rest ih =>
    by_cases hg : tag = "get-loop"
    · subst tag
      have hf : rest.foldl advance .fetched = .written := by simpa [List.foldl, advance] using h
      simp [List.dropWhile, fetched_suffix rest hf]
    · by_cases hm : tag = "mixed-get-loop"
      · simp [List.foldl, advance, hm, bad_fold] at h
      · by_cases hu : tag = "unexpected-get"
        · simp [List.foldl, advance, hu, bad_fold] at h
        · have hr : rest.foldl advance .before = .written := by
            simpa [List.foldl, advance, hg, hm, hu] using h
          have hne : (tag != "get-loop") = Bool.true := bne_iff_ne.mpr hg
          simpa [List.dropWhile, hne] using ih hr

/-- Select the actual CTA branch after the role-selector site. -/
private def ctaNodes? (body : Body) : Option (List Node) :=
  match body.nodes with
  | [.site selector, .branch _ _ cta] =>
    match selector.call with
    | .selectRole _ => some cta
    | _ => none
  | _ => none

def cwPhaseState (launch_cooperative_grid : Bool) (body : Body) : Option PhaseState :=
  if launch_cooperative_grid then (ctaNodes? body).bind (evalNodes .before) else none

/-- A syntactic CTA path of the compiled Body. The trace records the
projected static phase kinds, not executed memory events. -/
def CtaPathTrace (body : Body) (trace : List String) : Prop :=
  ∃ nodes, ctaNodes? body = some nodes ∧ trace ∈ nodesTraces nodes

theorem cwPhaseState_all_paths (launch_cooperative_grid : Bool) (body : Body)
    (hcoop : launch_cooperative_grid = Bool.true)
    (h : cwPhaseState launch_cooperative_grid body = some .written)
    (trace : List String) (htrace : CtaPathTrace body trace) :
    trace.dropWhile (· != "get-loop") = ["get-loop", "grid", "writeback-loop"] := by
  obtain ⟨nodes,hn,ht⟩ := htrace
  have he : evalNodes .before nodes = some .written := by
    simpa [cwPhaseState, hcoop, hn] using h
  exact written_suffix trace (nodes_traces_sound nodes .before .written he trace ht)

theorem cwPhaseState_has_path (launch_cooperative_grid : Bool) (body : Body)
    (hcoop : launch_cooperative_grid = Bool.true)
    (h : cwPhaseState launch_cooperative_grid body = some .written) :
    ∃ trace, CtaPathTrace body trace := by
  cases hn : ctaNodes? body with
  | none => simp [cwPhaseState, hcoop, hn] at h
  | some nodes =>
    obtain ⟨trace, ht⟩ := nodes_trace_exists nodes
    exact ⟨trace, nodes, hn, ht⟩

syntax "solve_phase_paths" : tactic
macro_rules
  | `(tactic| solve_phase_paths) =>
    `(tactic| first
      | apply nodes_nil
      | apply nodes_cons
        · first
          | apply node_branch <;> solve_phase_paths
          | apply node_plain (t := PhaseState.before) <;> rfl
          | apply node_plain (t := PhaseState.fetched) <;> rfl
          | apply node_plain (t := PhaseState.rendezvous) <;> rfl
          | apply node_plain (t := PhaseState.written) <;> rfl
          | apply node_plain (t := PhaseState.bad) <;> rfl
        · solve_phase_paths)


/-- A structural certificate for the actual complete cw source root.
All payload specializations, rank/offset routes, ABI region names and
launch geometry remain arbitrary. The checker gives no result without
the cooperative premise; the root specialization is checked by
`check_sources.py`. -/
theorem cw_trial_phases (launch_cooperative_grid : Bool)
    (hcoop : launch_cooperative_grid = Bool.true)
    (payloadType : SourceDType)
    (profiler inSplits outSplits localOff scratch signal recv send : RegionName)
    (stride experts align warps : Nat) (rankInRow hasInputOff : Bool) :
    cwPhaseState launch_cooperative_grid
      (all_to_all_v_2d_kernel_repaired_cw payloadType profiler inSplits outSplits localOff scratch signal
        recv send stride experts align warps rankInRow hasInputOff) = some .written := by
  subst launch_cooperative_grid
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;>
    change evalNodes .before _ = some .written <;> solve_phase_paths

/-- The actual original source has a mixed get/store loop, not the repaired
phase separation. This is a structural negative, not a race theorem. -/
theorem original_not_cw_phases (payloadType : SourceDType)
    (profiler inSplits outSplits localOff scratch signal recv send : RegionName)
    (stride experts align warps : Nat) (rankInRow hasInputOff : Bool) :
    cwPhaseState Bool.true
      (all_to_all_v_2d_kernel payloadType profiler inSplits outSplits localOff scratch signal
        recv send stride experts align warps rankInRow hasInputOff) = some .bad := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;>
    change evalNodes .before _ = some .bad <;> solve_phase_paths

theorem cw_noncooperative_excluded (body : Body) :
    cwPhaseState Bool.false body = none := rfl

/-! F1: small synthetic classifier controls, not executable kernels.
Only the node kinds are relevant; the dummy call operands and empty
port lists are deliberately not supplied as a valid launch or layout. -/

private def fixtureSite (id : Nat) (call : Call) : Node :=
  .site { id, call, operands := [], dest := none, waitSource := none, operandTypes := [] }

private def fixtureGet (id : Nat) : Node :=
  fixtureSite id (.shmem (.copy (.get Bool.true)
    Lean.Syntax.missing Lean.Syntax.missing Lean.Syntax.missing Lean.Syntax.missing))

private def phaseFixture (prologue getBody : List Node) : Body :=
  let cta : Body := ⟨[], [], prologue ++
    [.loop "get_idx" (.natRange "pid" "nsplits" "num_pid") getBody,
      fixtureSite 3 (.gridBarrier Lean.Syntax.missing),
      .code [.forRange "write_idx" 0 1 1
        [.store .nat [] (.region ⟨"source_offset"⟩ (.constNat 0)) (.constNat 0) .none]]]⟩
  Body.forRoles cta ⟨[], [], []⟩ "phase_fixture_role"

/-- The shared synthetic control has exactly the intended static phase
shape. The negative fixtures below differ only by an added get site. -/
theorem cw_fixture_phase_control :
    cwPhaseState Bool.true (phaseFixture [] [fixtureGet 1]) = some .written := rfl

/-- A direct NBI get plus another get nested in a branch of that loop
must not qualify as a get-only phase. -/
theorem cw_fixture_nested_get_rejected :
    cwPhaseState Bool.true
      (phaseFixture [] [fixtureGet 1, .branch "cond" [fixtureGet 2] []]) = some .bad := rfl

/-- Even a valid get/grid/writeback suffix is rejected when an additional
direct NBI get appears before its get loop. -/
theorem cw_fixture_stray_get_rejected :
    cwPhaseState Bool.true
      (phaseFixture [fixtureGet 0] [fixtureGet 1]) = some .bad := rfl

/-- Public interpretation of the structural certificate: every choice of
actual CTA branch arms has the ordered get/grid/writeback suffix. This
does not enumerate runtime schedules or prove memory safety. -/
theorem cw_trial_all_paths (launch_cooperative_grid : Bool)
    (hcoop : launch_cooperative_grid = Bool.true)
    (payloadType : SourceDType)
    (profiler inSplits outSplits localOff scratch signal recv send : RegionName)
    (stride experts align warps : Nat) (rankInRow hasInputOff : Bool)
    (trace : List String)
    (htrace : CtaPathTrace
      (all_to_all_v_2d_kernel_repaired_cw payloadType profiler inSplits outSplits localOff scratch signal
        recv send stride experts align warps rankInRow hasInputOff) trace) :
    trace.dropWhile (· != "get-loop") = ["get-loop", "grid", "writeback-loop"] :=
  cwPhaseState_all_paths _ _ hcoop
    (cw_trial_phases _ hcoop payloadType profiler inSplits outSplits localOff scratch signal
      recv send stride experts align warps rankInRow hasInputOff) trace htrace

/-- There is a syntactic CTA path; the preceding statement is not vacuous
because of a failed role projection or empty branch enumeration. -/
theorem cw_trial_has_path (launch_cooperative_grid : Bool)
    (hcoop : launch_cooperative_grid = Bool.true)
    (payloadType : SourceDType)
    (profiler inSplits outSplits localOff scratch signal recv send : RegionName)
    (stride experts align warps : Nat) (rankInRow hasInputOff : Bool) :
    ∃ trace, CtaPathTrace
      (all_to_all_v_2d_kernel_repaired_cw payloadType profiler inSplits outSplits localOff scratch signal
        recv send stride experts align warps rankInRow hasInputOff) trace :=
  cwPhaseState_has_path _ _ hcoop
    (cw_trial_phases _ hcoop payloadType profiler inSplits outSplits localOff scratch signal
      recv send stride experts align warps rankInRow hasInputOff)

#axiomsClean cwPhaseState_all_paths
#axiomsClean cwPhaseState_has_path
#axiomsClean cw_trial_phases
#axiomsClean original_not_cw_phases
#axiomsClean cw_noncooperative_excluded
#axiomsClean cw_fixture_phase_control
#axiomsClean cw_fixture_nested_get_rejected
#axiomsClean cw_fixture_stray_get_rejected
#axiomsClean cw_trial_all_paths
#axiomsClean cw_trial_has_path

end VeriTile.Bench.AllToAllVdev2DOffset
