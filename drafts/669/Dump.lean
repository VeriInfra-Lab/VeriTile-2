import Lean
import VeriTile.Dist.Access
import VeriTile.Dist.Agent
import VeriTile.Dist.Assumptions
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Event.Counter
import VeriTile.Dist.Event.Transfer
import VeriTile.Dist.HB
import VeriTile.Dist.ScopeCheck
import VeriTile.Dist.Segment
import VeriTile.Dist.Space
import VeriTile.Dist.Spec.AllGather
import VeriTile.Dist.Spec.AllReduce
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Dist.Spec.RankTensor
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.SymmHeap
import VeriTile.Dist.ThreadGuard
import VeriTile.Dist.WaitMonotone
import VeriTile.Equiv.Judgment
import VeriTile.Interp.Adequacy.Exec
import VeriTile.Interp.Bridge.Exec
import VeriTile.Staging.Dist.JudgmentSpec
import VeriTile.Staging.Dist.SegmentSpec
import VeriTile.Staging.Dist.SpecLibSpec
import VeriTile.Staging.Equiv.CrossFrontendSpec
import VeriTile.Staging.Equiv.EquivSpec
import VeriTile.TileLang.DSL.Accepted
import VeriTile.TileLang.DSL.Ast
open Lean Elab Command

private partial def frozenSer : Expr → String
  | .bvar i => s!"#{i}"
  | .sort l => s!"(S {l})"
  | .const n ls => s!"(C {n} {ls})"
  -- A `sorry` carries a tag made from its source position; the tag is not part of the meaning.
  | e@(.app f a) =>
    if e.getAppFn.isConstOf ``sorryAx then "(sorry)" else s!"(A {frozenSer f} {frozenSer a})"
  | .lam _ t b _ => s!"(L {frozenSer t} {frozenSer b})"
  | .forallE _ t b _ => s!"(P {frozenSer t} {frozenSer b})"
  | .letE _ t v b _ => s!"(Z {frozenSer t} {frozenSer v} {frozenSer b})"
  | .lit (.natVal n) => s!"(N {n})"
  | .lit (.strVal s) => s!"(T {s.quote})"
  | .mdata _ e => frozenSer e
  | .proj s i e => s!"(J {s} {i} {frozenSer e})"
  | e => s!"(? {e})"

/-- Declared in this repository, not in the toolchain or a dependency. -/
private def frozenProject (env : Environment) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => #[`VeriTile, `bench, `tests].contains env.header.moduleNames[idx.toNat]!.getRoot
  | none => Bool.true  -- the Triton DSL makes `true` a keyword

/-- The text that fixes a constant's meaning, and the constants that text mentions. -/
private def frozenEntry (info : ConstantInfo) : String × Array Name :=
  let (kind, value, more) : String × Option Expr × Array Name := match info with
    | .defnInfo d => ("def", some d.value, #[])
    | .inductInfo i => ("inductive", none, i.ctors.toArray)
    | .opaqueInfo _ => ("opaque", none, #[])
    | .ctorInfo _ => ("constructor", none, #[])
    | .axiomInfo _ => ("axiom", none, #[])
    | .thmInfo _ => ("theorem", none, #[])
    | _ => ("other", none, #[])
  (s!"{kind} : {frozenSer info.type}" ++ (match value with | some v => s!" := {frozenSer v}" | none => ""),
   info.type.getUsedConstants ++ (match value with | some v => v.getUsedConstants | none => #[]) ++ more)

/-- Binder annotations are recorded only for directly signed inductive
interfaces. The old expression serializer and theorem digests stay fixed. -/
private partial def frozenBinderInfos : Expr → List BinderInfo
  | .forallE _ t b bi | .lam _ t b bi => bi :: (frozenBinderInfos t ++ frozenBinderInfos b)
  | .app f a => frozenBinderInfos f ++ frozenBinderInfos a
  | .letE _ t v b _ => frozenBinderInfos t ++ frozenBinderInfos v ++ frozenBinderInfos b
  | .mdata _ e | .proj _ _ e => frozenBinderInfos e
  | _ => []

-- The Python reader expects one tab-separated record per line, not a pretty-print layout.
private def frozenList (xs : List String) : String :=
  "[" ++ String.intercalate "," (xs.map String.quote) ++ "]"

private def frozenNames (xs : List Name) : String := frozenList (xs.map toString)

private def frozenBinderText (e : Expr) : String :=
  "[" ++ String.intercalate "," ((frozenBinderInfos e).map (fun bi => toString bi.toUInt64)) ++ "]"

private def frozenInductiveShape (env : Environment) (i : InductiveVal) : String :=
  let binders := i.ctors.map fun c =>
    s!"{c} {((env.find? c).map (fun info => frozenBinderText info.type)).getD "missing"}"
  s!"params {i.numParams} indices {i.numIndices} type binders {frozenBinderText i.type} constructors {frozenNames i.ctors} constructor binders {frozenList binders}"

/-- Traverse the registered parent DAG, including implicit parents of a
multiple-inheritance structure. Defaults can be overridden by a child, so
look up effective default functions on each structure's flattened fields. -/
private partial def frozenStructureShape (env : Environment) (root : Name) (work : List Name)
    (seen : NameSet) : List String × List Name :=
  match work with
  | [] => ([], [])
  | n :: rest =>
    if seen.contains n then frozenStructureShape env root rest seen else
    match getStructureInfo? env n with
    | none => frozenStructureShape env root rest (seen.insert n)
    | some s =>
      let fields := s.fieldNames.filterMap (getProjFnForField? env n)
      let projections := fields ++ s.parentInfo.map (·.projFn)
      let parents := s.parentInfo.map (·.structName)
      let defaults := (getStructureFieldsFlattened env n).filterMap (getEffectiveDefaultFnForField? env n)
      let inductiveShape := match env.find? n with
        | some (.inductInfo i) => frozenInductiveShape env i
        | _ => ""
      let marker := if n != root && isClass env n then " (class)" else ""
      let shape := s!"{n} {inductiveShape} fields {frozenNames s.fieldNames.toList} parents {frozenNames parents.toList} projections {frozenNames projections.toList} defaults {frozenNames defaults.toList}{marker}"
      let (shapes, roots) := frozenStructureShape env root (parents.toList ++ rest) (seen.insert n)
      (shape :: shapes, n :: (projections.toList ++ defaults.toList ++ roots))

/-- An explicitly signed type or definition is itself a dependency. Keep the
existing per-constant fingerprint unchanged, including for types already
under theorem rows. The signed type's own fingerprint records ordered
member names and interface metadata in addition to the dependency closure. -/
private def frozenSignedRoot (env : Environment) (info : ConstantInfo) : String × List Name :=
  let ty := frozenSer info.type
  match info with
  | .defnInfo _ => (ty, [info.name])
  | .inductInfo i =>
    -- Keep the existing outer marker for the directly signed type.
    let marker := if isClass env i.name then " (class)" else ""
    match getStructureInfo? env i.name with
    | none => (s!"{ty} (inductive {frozenInductiveShape env i}){marker}", [info.name])
    | some _ =>
      let (shape, roots) := frozenStructureShape env i.name [i.name] {}
      (s!"{ty} (structure {frozenList shape}){marker}", roots)
  | _ => (ty, [])

private partial def frozenClosure (env : Environment) (work : List Name) (seen : NameSet) : NameSet :=
  match work with
  | [] => seen
  | n :: rest =>
    if seen.contains n || !frozenProject env n then frozenClosure env rest seen else
    match env.find? n with
    | none => frozenClosure env rest seen
    | some info => frozenClosure env ((frozenEntry info).2.toList ++ rest) (seen.insert n)



private def trialFamily (n : Name) : String := Id.run do
  let .str _ last := n | return ""
  for part in ["match_", "_sparseCasesOn_", "_proof_"] do
    if let some suffix := last.dropPrefix? part then
      if !suffix.isEmpty && suffix.toString.toNat?.isSome then return part
  return ""

run_cmd do
  let env ← getEnv
  let h ← IO.FS.Handle.mk "corpus.raw" .write
  let names : List String := ["VeriTile.Interp.interp_eq_structural_exec", "VeriTile.Interp.bridge_exec", "VeriTile.Dist.Space.live_of_lifetime_kernel", "VeriTile.Dist.Space.not_live_of_cta_ended", "VeriTile.Dist.Space.not_live_local_of_thread_ended", "VeriTile.Dist.Scope.covers_mono", "VeriTile.Dist.Scope.covers_ne_rank_eq_sys", "VeriTile.Dist.accessible_global", "VeriTile.Dist.accessible_shared_iff", "VeriTile.Dist.accessible_fragment_iff", "VeriTile.Dist.accessible_local_iff", "VeriTile.Dist.accessible_barrier_iff", "VeriTile.Dist.accessible_tmem_iff", "VeriTile.Dist.not_accessibleAt_of_remote_not_symm", "VeriTile.Dist.accessibleAt_of_symmAt", "VeriTile.Dist.symmAt_self", "VeriTile.Dist.symmAt_symmAt", "VeriTile.Dist.symmAt_eq_some_iff", "VeriTile.Dist.ThreadGuard.existsUnique_runs_tidEq", "VeriTile.Dist.allGather_apply", "VeriTile.Dist.allReduce_eq_of_leaves_perm", "VeriTile.Dist.moeCombine_of_moeDispatch", "VeriTile.Dist.SyncEdge.covers", "VeriTile.Dist.not_syncEdge_of_acquire_gpu", "VeriTile.Dist.not_syncEdge_of_plain", "VeriTile.Dist.SyncEdge.shmem_ownRank", "VeriTile.Dist.conflict_of_plain", "VeriTile.Dist.conflict_of_atomic_of_shmem", "VeriTile.Dist.Counter.mono", "VeriTile.Dist.Counter.ge_stable", "VeriTile.Dist.inFlight_of_initiate", "VeriTile.Dist.conflict_complete", "VeriTile.Dist.SyncEdge.of_complete", "VeriTile.Dist.Segment.frame", "VeriTile.Dist.Segment.ofStmts_agent", "VeriTile.Dist.Segment.ofStmts_run", "VeriTile.Dist.Segment.ofStmts_run_view", "VeriTile.Dist.Segment.ofStmts_footprintSound", "VeriTile.Dist.ReduceOrder.eval_eq_sum_of_coversOn", "VeriTile.Dist.ReduceOrder.eval_eq_sum_of_covers", "VeriTile.Dist.allReduce_eq_sum_of_covers", "VeriTile.Dist.reduceScatter_eq_sum_of_covers", "VeriTile.Dist.gemmReduceScatter_eq_sum_of_covers", "VeriTile.Dist.reduceScatter_twoRanks", "VeriTile.Dist.gemm_apply", "VeriTile.Dist.allGatherGemm_eq", "VeriTile.Dist.allGatherGemm_apply", "VeriTile.Dist.gemmReduceScatter_apply", "VeriTile.Dist.allToAll_apply", "VeriTile.Dist.allToAll_involutive", "VeriTile.Dist.AllToAllLayout.receives_iff", "VeriTile.Dist.allToAllV_recv_eq_of_receives", "VeriTile.Dist.allToAllV_exists_of_wellFormed", "VeriTile.Dist.AllToAllLayout.fixedSize_wellFormed", "VeriTile.Dist.allToAllV_fixedSize_iff", "VeriTile.Dist.step_comm", "VeriTile.Dist.wait_enabled_mono", "VeriTile.Dist.threshold_stays_enabled", "VeriTile.Dist.SyncEdge.hb_of_readsFrom", "VeriTile.Dist.CountingEdge.hb", "VeriTile.Dist.scopeConsistent_sound", "VeriTile.Dist.scopeConsistent_crossRankGpu", "VeriTile.Dist.scopeConsistent_crossRankSys", "VeriTile.Dist.TrustAssumptionClass", "VeriTile.Dist.TrustAssumption", "VeriTile.Dist.AgentProgram.Step.deterministic", "VeriTile.Dist.AgentProgram.ofBody_step_noSync", "VeriTile.Dist.slice_noSync", "VeriTile.Dist.slice_sync", "VeriTile.Dist.AgentProgram.ofBody_steps", "VeriTile.Dist.exec_noSync_eq_exec", "VeriTile.TileLang.Mode", "VeriTile.TileLang.Binary", "VeriTile.TileLang.Value", "VeriTile.TileLang.Argument", "VeriTile.TileLang.Index", "VeriTile.TileLang.Place", "VeriTile.TileLang.Parameter", "VeriTile.TileLang.Statement", "VeriTile.TileLang.Procedure", "VeriTile.TileLang.LayoutHelper", "VeriTile.TileLang.OptionKey", "VeriTile.TileLang.JitOption", "VeriTile.TileLang.Definition", "VeriTile.TileLang.Program", "VeriTile.TileLang.syntacticCall_tileLang_excluded", "VeriTile.TileLang.syntacticCall_tileLang_closed", "VeriTile.Equiv.Partition", "VeriTile.Equiv.BlockOrder", "VeriTile.Equiv.GridEquiv", "VeriTile.Equiv.DistEquiv", "VeriTile.Equiv.GridEquiv.refl", "VeriTile.Equiv.GridEquiv.symm", "VeriTile.Equiv.GridEquiv.trans", "VeriTile.Equiv.DistEquiv.refl", "VeriTile.Equiv.DistEquiv.symm", "VeriTile.Equiv.DistEquiv.trans", "VeriTile.Equiv.IOCase", "VeriTile.Equiv.grid_single_io", "VeriTile.Equiv.dist_single_io", "VeriTile.Equiv.grid_single_rules", "VeriTile.Equiv.dist_single_rules", "VeriTile.Equiv.FrontendSemantics", "VeriTile.Equiv.Projection", "VeriTile.Equiv.CrossFrontendEquiv", "VeriTile.Equiv.crossFrontend_of_sameAlg"]
  let mut all : NameSet := {}
  for s in names do
    let n := s.toName
    let some info := env.find? n | throwError "missing: {n}"
    let some idx := env.getModuleIdxFor? n | throwError "missing owner"
    let (fp, roots) := frozenSignedRoot env info
    h.putStrLn s!"S\t{n}\t{env.header.moduleNames[idx.toNat]!}\t{fp}"
    let closure := frozenClosure env (roots ++ info.type.getUsedConstants.toList) {}
    for c in closure.toList do
      all := all.insert c
  for n in all.toList do
    let some info := env.find? n | continue
    h.putStrLn s!"D\t{n}\t{(frozenEntry info).1}"
    let fam := trialFamily n
    let priv := (privateToUserName? n).map toString |>.getD ""
    let src := (← Lean.findDeclarationRangesCore? n).isSome
    let matcher := Meta.isMatcherCore env n
    let sparse := (Meta.getSparseCasesOnInfoCore env n).isSome
    let kind := match info with
      | .defnInfo _ => "def" | .inductInfo _ => "inductive" | .opaqueInfo _ => "opaque" | .ctorInfo _ => "constructor"
      | .axiomInfo _ => "axiom" | .thmInfo _ => "theorem" | .recInfo _ => "rec" | .quotInfo _ => "quot"
    let isProp ← Lean.Elab.Command.liftTermElabM <| Meta.isProp info.type
    let some idx := env.getModuleIdxFor? n | throwError "missing owner"
    h.putStrLn s!"K\t{n}\t{kind}\t{isProp}\t{src}\t{matcher}\t{sparse}\t{env.header.moduleNames[idx.toNat]!}\t{n.isInternalDetail}\t{isAuxRecursor env n}\t{isNoConfusion env n}\t{env.isProjectionFn n}"
    if !fam.isEmpty || !priv.isEmpty then
      h.putStrLn s!"G\t{n}\t{priv}\t{fam}\t{src}\t{matcher}\t{sparse}\t{(frozenEntry info).1}"
  h.flush
