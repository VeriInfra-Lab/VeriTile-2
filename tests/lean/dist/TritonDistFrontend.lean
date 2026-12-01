-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/01-distributed-notify-wait.py:83-116,123-146
-- Licence: MIT
-- Changes: transcribed to Lean; producer and consumer excerpts for two inputs and one scalar slot
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.Tutorial01

namespace VeriTile.Tests.TritonDistFrontend

open Lean Elab Command Term
open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Dist

private def parseBlock (env : Environment) (s : String) :=
  Parser.runParserCategory env `term ("triton { " ++ s ++ " }")

-- RawBodyControl is imported by CallSignature. Exercise the same normalization
-- pass as its call-signature elaborator with the distributed scope closed.
/-- error: affine while requires a final counter increment -/
#guard_msgs in
run_cmd do
  let `(triton { $stmts:tritonStmt* }) ← `(triton { while x < n { } })
    | throwError "expected the base while production"
  liftTermElabM <| liftMacroM <| discard (RawBodyControl.normalize stmts[0]!.raw)

/-- error: affine while requires a final counter increment -/
#guard_msgs in
#check (with_triton_signature ({} : CallSignature) in
  triton { while x < n { } } : ComputeKernel)

#guard_msgs in
run_cmd do
  let .error diagnostic := parseBlock (← getEnv) "while flag != 1 { pass }"
    | throwError "unexpected base pass production"
  unless diagnostic.endsWith "expected '%', '*=', '+=', ',', '-=', '/=', ':', ':=' or '='" do
    throwError "unexpected base pass diagnostic: {diagnostic}"

section
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def mixed (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  r = dl.rank()
  offset = r + $((1 : Nat))
  value = ld(p + offset)
  tl.debug_barrier()
  libshmem_device.fence()
  next = value
}

private def siteSummary (site : CallSite) : Nat × String × List RegName × Option RegName :=
  let tag := match site.call with
    | .dl .rank => "rank"
    | .extra (.memory _ _ _ .load) => "ld"
    | .shmem .fence => "fence"
    | _ => "unexpected"
  (site.id, tag, site.operands, site.dest.map (·.name))

private def flatSites (body : Body) : List CallSite :=
  body.nodes.filterMap fun node => match node with | .site site => some site | _ => none

theorem mixedSites (p : RegionName) :
    (flatSites (mixed p)).map siteSummary =
      [(0, "rank", [], some "__triton_dist_site0_result"),
       (1, "ld", ["__triton_dist_site1_arg0"], some "__triton_dist_site1_result"),
       (2, "fence", [], none)] := rfl

private def registerFlow (nodes : List Node) : Bool :=
  match nodes with
  | .site _ :: .code
      [.assign .nat [] "r" (.ref .nat [] "__triton_dist_site0_result"),
       .assign .nat [] "offset" _,
       .assign .ptr [] "__triton_dist_site1_arg0" _] :: .site _ :: rest =>
    (rest.any fun node => match node with
      | .code (.assign _ _ "value" (.ref _ _ "__triton_dist_site1_result") :: _) => Bool.true
      | _ => Bool.false)
  | _ => Bool.false

theorem mixedRegisterFlow (p : RegionName) : registerFlow (mixed p).nodes = Bool.true := rfl

private def nested (n : Nat) : Body := triton {
  tl.for i in $(n) {
    if i == 0 {
      libshmem_device.fence()
    } else {
      tl.debug_barrier()
    }
  }
  tl.for j in 1 { k = j }
}

private def nestedShape (nodes : List Node) : Bool :=
  match nodes with
  | [.code [.assign .nat [] "__triton_dist_control_0_stop" _],
     .loop "i" (.counted "__triton_dist_control_0_stop") [
       .code [.assign .bool [] "__triton_dist_control_0_0_0_condition" _],
       .branch "__triton_dist_control_0_0_0_condition" [.site ⟨0, .shmem .fence, [], none, none, [], none, Bool.false⟩] _],
     .code [.forLoop "j" 1 _]] => Bool.true
  | _ => Bool.false

theorem controlRegisters (n : Nat) : nestedShape (nested n).nodes = Bool.true := rfl

private def byteCopy (dst src : RegionName) : Body := triton {
  rank = dl.rank()
  libshmem_device.getmem_nbi_block(tl.cast(dst, tl.pointer_type(tl.int8)) + 4, src, 16, rank)
}

private def copyRegisters (site : CallSite) : Option (Name × List RegName) :=
  match site.call with
  | .shmem (.copy (.get Bool.true) dst _ _ _) => some (dst.getKind, site.operands)
  | _ => none

theorem byteViewRegisters (dst src : RegionName) :
    (flatSites (byteCopy dst src)).map copyRegisters =
      [none, some (``shmemByteView, ["__triton_dist_site1_arg0", "__triton_dist_site1_arg1",
        "__triton_dist_site1_arg2", "__triton_dist_site1_arg3", "__triton_dist_site1_arg4"])] := rfl

private def nestedOperands (p : RegionName) : Body := triton {
  prior = atomic_add(dl.symm_at(p, 0), dl.rank(), semantic="release", scope="gpu")
}

private def nestedSiteKind (site : CallSite) : String :=
  match site.call with
  | .dl (.symmAt ..) => "symm_at"
  | .dl .rank => "rank"
  | .extra (.memory _ _ _ (.add _)) => "atomic_add"
  | _ => "unexpected"

theorem operandEvaluationOrder (p : RegionName) :
    (flatSites (nestedOperands p)).map nestedSiteKind = ["symm_at", "rank", "atomic_add"] := rfl

-- C1 exercises the base kwarg checker on a mixed block.
/-- error: tl.load: unknown kwarg `foo`. Only `mask`, `other`, `dtype`, `boundary_check`, `padding_option`, and `eviction_policy` are recognized. -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  rank = dl.rank()
  x = tl.load(p + 0, foo=1)
}

-- C2 and D4 distinguish a parser rejection from an elaboration rejection.
#guard_msgs in
run_cmd for (src, suffix) in [
    ("r = dl.rank() tok = dl.wait(p, 1, \"gpu\", \"acquire\", 2)", "expected 'waitValue'"),
    ("r = dl.rank() libshmem_device.quiet()", "expected '%', '*=', '+=', ',', '-=', '/=', ':', ':=' or '='")] do
  let .error diagnostic := parseBlock (← getEnv) src
    | throwError "unexpected parser acceptance: {src}"
  unless diagnostic.endsWith suffix do
    throwError "unexpected parser diagnostic: {diagnostic}"

/-- error: random source helper requires an explicit tl.source_helper binding -/
#guard_msgs in
example : Body := triton {
  r = dl.rank()
  x = dl.allocate_smem(1)
}

/-- error: random source helper requires an explicit tl.source_helper binding -/
#guard_msgs in
example : Body := triton {
  r = dl.rank()
  x = dl.rank(1)
}

/-- error: dl.consume_token: expected a token bound by an earlier dl.wait in this agent -/
#guard_msgs in
example : Body := triton { x = dl.consume_token(2, missingToken) }

/-- error: dl.consume_token: expected a token bound by an earlier dl.wait in this agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tok = dl.wait(p, 1, "gpu", "acquire")
  tok = 0
  x = dl.consume_token(2, tok)
}

private def linked (p : RegionName) : Body := triton {
  tok = dl.wait(p, 2, scope="gpu", semantic="acquire", waitValue=7)
  x = dl.consume_token(3, tok)
}

theorem waitLink (p : RegionName) :
    (flatSites (linked p)).map (·.waitSource) = [none, some 0] := rfl

/-- error: TritonDist: empty while requires a language_extra polling call -/
#guard_msgs in
example : Body := triton { while x < n { } }

/-- error: TritonDist: empty while requires a language_extra polling call -/
#guard_msgs in
example : Body := triton { while flag != 1 { pass } }

private def spins (p : RegionName) : Body := triton {
  while ld(p) < 1 { }
  while ld_acquire(p, "gpu") != 2 { pass }
  while atomic_cas(p, 3, 4, "gpu", "acq_rel") != 3 { }
}

private def addr : Addr := ⟨.global 0, ⟨"test"⟩, 1⟩

private def spinContext : LanguageExtra.Context Nat where
  agent := .cta ⟨0, [0]⟩
  symmetric := fun _ => Bool.true
  evalValue := fun _ _ => some 0
  evalMask := fun _ => some [Bool.true]
  evalWordValue := fun stx =>
    match stx[0].getId with
    | `__triton_dist_site0_arg1 => some 1
    | `__triton_dist_site1_arg1 => some 2
    | `__triton_dist_site2_arg1 => some 3
    | `__triton_dist_site2_arg2 => some 4
    | _ => none
  laneCount := fun _ => some 1
  evalAddr := fun _ _ => some addr
  threadCoord := fun _ => none

private def spinEvents (s : CallSite) : Option (List Event) := do
  let .extra call := s.call | none
  let .step events ← call.lower spinContext | none
  return events

private def nestedToken (p : RegionName) : Body := triton {
  tok = dl.wait(p, 1, "gpu", "acquire")
  for i in range(1) {
    x = dl.consume_token(i, tok)
  }
}

theorem enclosingWaitLink (p : RegionName) :
    (nestedToken p).nodes.any (fun n => match n with
      | .loop _ _ ns => ns.any fun child => match child with
        | .site site => site.waitSource == some 0
        | _ => Bool.false
      | _ => Bool.false) = Bool.true := rfl

/-- error: dl.consume_token: expected a token bound by an earlier dl.wait in this agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  for i in range(1) { tok = dl.wait(p, 1, "gpu", "acquire") }
  x = dl.consume_token(2, tok)
}

/-- error: dl.consume_token: expected a token bound by an earlier dl.wait in this agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tok = dl.wait(p, 1, "gpu", "acquire")
  for tok in range(1) { x = dl.consume_token(2, tok) }
}

private def implicitPorts (p : RegionName) : Body := triton {
  v = ld(p)
  st(p, v)
}

theorem basePortMetadata (p : RegionName) :
    ((implicitPorts p).inputs, (implicitPorts p).outputs) = ([p], []) := rfl

/--
error: unexpected syntax
  triton {r = dl.rank()x = dl.extract()}
-/
#guard_msgs in
example : Body := triton {
  r = dl.rank()
  x = dl.extract()
}

/-- error: TritonDist: duplicate cut marker for site 0 -/
#guard_msgs in
run_cmd liftTermElabM do
  let source ← `(triton { libshmem_device.fence() })
  let duplicate : Expr → TermElabM Expr := fun expanded => do
    let list ← Lean.Meta.whnf expanded
    unless list.getAppFn.isConstOf ``List.cons do
      throwError "expected the expanded fence marker"
    Lean.Meta.mkAppM ``List.cons #[list.getAppArgs[1]!, expanded]
  discard (elaborateBodyWithStatements duplicate source (some (mkConst ``Body)))

/-- error: TritonDist: duplicate cut marker for site 1 -/
#guard_msgs in
run_cmd do
  -- Marker 1 is present at two positions in the recovered base list.
  match checkCutCoverage [0, 1] [0, 1, 1] with
  | .ok () => pure ()
  | .error msg => throwError "{msg}"

/-- error: TritonDist: missing cut marker for site 1 -/
#guard_msgs in
run_cmd do
  match checkCutCoverage [0, 1] [0] with
  | .ok () => pure ()
  | .error msg => throwError "{msg}"

set_option maxRecDepth 4096 in
theorem a3Spins (p : RegionName) :
    (flatSites (spins p)).map spinEvents =
      [some [.wait (.word addr) .ge 1 (.atomic .gpu .relaxed)],
       some [.wait (.word addr) .eq 2 .plain],
       some [.wait (.word addr) .eq 3 (.atomic .gpu .acqRel),
         .bump ⟨.word addr, .set, 4, .atomic .gpu .acqRel⟩]] := rfl

/--
error: TritonDist: base kernel cannot project to algorithm statements
  Except.error (EraseDTypeError.requiresEffectProjection "tl.async_wait")
-/
#guard_msgs in
example : Body := triton {
  r = dl.rank()
  tl.async_wait()
}

-- Q8 excludes mixed CTA and thread-program granularity.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example : Body := triton {
  __syncthreads()
  with dl.simt_exec_region() as (lane, size) {
    __syncthreads()
  }
}

private def launchArgs (a : Agent) (reading : DL.WaitReading := .eq) : LaunchArgs :=
  { agent := a, numRanks := 2, symmetric := fun _ => Bool.true
    waitReading := reading, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

-- Keep the two polling sites of `spins`; the CAS emits a group and uses the cursor.
private def pollingPrefix (p : RegionName) : Body :=
  let body := spins p
  { body with nodes := body.nodes.takeWhile fun
      | .site site => site.id < 2
      | _ => Bool.true }

set_option maxRecDepth 8192 in
set_option maxHeartbeats 10000 in
theorem gpuSpinWaitTag :
    let cfg := launchArgs (.cta ⟨0, [0]⟩)
    let cursor := (pollingPrefix "gpu_flag").start
    (projectFlatSites cfg 2 cursor default).bind (·[5]?) =
      some (.inr (.ldAcquire ⟨⟨.global 0, "gpu_flag", 0⟩, .eq, 2⟩)) := by rfl'

private def flatEvents (program : List (Stmt ⊕ Emission)) : List Event :=
  program.filterMap fun item => item.getRight?.map (·.event)

private def twoFences : Body := triton {
  libshmem_device.fence()
  membar(scope="cta")
}

private def fenceArgs : LaunchArgs := { launchArgs (.cta ⟨0, [5]⟩) with numRanks := 1 }

private noncomputable def fenceState : DistState := DistState.single default

theorem defaultAtFenceView :
    projectFlat fenceArgs 2 twoFences.start default =
      projectFlat fenceArgs 2 twoFences.start (fenceState.view fenceArgs.agent) :=
  projectFlat_of_normalized_view (c := ⟨0, [5]⟩) rfl (by rfl') _ _

#print axioms defaultAtFenceView

private def fenceEmission (m : Mode) : Emission := ⟨fenceArgs.agent, .fence m, .noValue⟩

private noncomputable def afterFence (pc : Cursor) (v : Option MemCell) : Cursor :=
  match (agentProgram fenceArgs).next pc fenceState with
  | .emitGroup _ _ k => k [v]
  | .finish => pc

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem twoFenceSteps :
    let cfg := fenceArgs
    let pc := twoFences.start
    let flat := [.inr (fenceEmission (.shmem .release)), .inr (fenceEmission .plain)]
    ∃ observed trace, (agentProgram cfg).Steps pc (observed.map Prod.snd) ∧
      (AgentProgram.ofBody cfg.agent).Steps flat trace ∧ List.Forall₂ AgreesAt observed trace ∧
      (observed.map Prod.snd).filterMap Sum.getRight? = [.fence (.shmem .release), .fence .plain] := by
  dsimp only
  let pc₀ := twoFences.start
  let pc₁ := afterFence pc₀ (some (.of .nat 17))
  let pc₂ := afterFence pc₁ none
  let prog := agentProgram fenceArgs
  let obs : List (DistState × (Segment ⊕ Event)) :=
    [(fenceState, .inl (prog.segment pc₀)), (fenceState, .inr (.fence (.shmem .release))),
    (fenceState, .inl (prog.segment pc₁)), (fenceState, .inr (.fence .plain)),
    (fenceState, .inl (prog.segment pc₂))]
  have path : ViewStableSteps fenceArgs pc₀ fenceState obs := by
    apply ViewStableSteps.emit (e := fenceEmission (.shmem .release)) (es := [])
      (vs := [some (.of .nat 17)]) (τ := fenceState) (observed := obs.drop 2) rfl
    · rfl'
    · rfl
    · intro ready h
      injection h with h
      subst ready
      rfl'
    apply ViewStableSteps.emit (e := fenceEmission .plain) (es := [])
      (vs := [none]) (τ := fenceState) (observed := obs.drop 4) rfl
    · rfl'
    · rfl
    · intro ready h
      injection h with h
      subst ready
      rfl'
    apply ViewStableSteps.finish rfl
    rfl'
  obtain ⟨dyn, trace, flatSteps, same⟩ := agentProgram_projectFlat_steps path
    (cuts := 2) (flat := [.inr (fenceEmission (.shmem .release)), .inr (fenceEmission .plain)])
    rfl (by rfl')
  exact ⟨obs, trace, dyn, flatSteps, same, rfl⟩

#print axioms twoFenceSteps

private def flagFences (p : RegionName) : Body := triton {
  libshmem_device.fence()
  flag = tl.load(p, dtype=tl.uint64)
  if flag == 1 {
    membar(scope="cta")
  } else {
    libshmem_device.fence()
  }
}

private noncomputable def flagState (word : Nat) : DistState :=
  DistState.single ((default : BlockState).writeCell "flag" 0 (.of .nat word))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Changing the loaded word after the first cut changes the event at the next cut. -/
theorem changedViewChangesTail :
    let rest := afterFence (flagFences "flag").start none
    let events := fun n => (projectFlat fenceArgs 1 rest ((flagState n).view fenceArgs.agent)).map flatEvents
    events 0 = some [.fence (.shmem .release)] ∧ events 1 = some [.fence .plain] := by
  constructor <;> rfl'

#print axioms changedViewChangesTail

private def twoWords (p : RegionName) : Body := triton {
  token = dl.wait(p, 2, "gpu", "acquire", waitValue=3)
}

private def signalWord (offset : Nat) : Counter := .word ⟨.global 0, "signal", offset⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem waitBothOrders :
    let cfg := launchArgs Tutorial01.producer .ge
    let reversed := { cfg with order := fun _ _ => ⟨Fin.rev, Fin.rev, Fin.rev_rev, Fin.rev_rev⟩ }
    let cursor := (twoWords "signal").start
    let first := Event.wait (signalWord 0) .ge 3 (.atomic .gpu .acquire)
    let second := Event.wait (signalWord 1) .ge 3 (.atomic .gpu .acquire)
    (projectFlat cfg 2 cursor default).map flatEvents = some [first, second] ∧
    (projectFlat reversed 2 cursor default).map flatEvents = some [second, first] :=
  by constructor <;> rfl'

private def symmLoad (p : RegionName) : Body := triton {
  peerPtr = dl.symm_at(p, 1)
  v = tl.load(peerPtr, dtype=tl.uint64)
}

private def readDistinctRanks : BlockState :=
  { (default : BlockState) with mem := fun region _ =>
      ⟨TileDType.nat, if (ViewName.address Tutorial01.producer region 0).space = Space.global 1
        then 19 else 7⟩ }

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem peerLoad :
    (((symmLoad "queue").start.prepare (launchArgs Tutorial01.producer) readDistinctRanks).bind
      fun cut => (cut.evaluated.state.regs .nat [] "v").map (·.data PUnit.unit)) = some 19 := by rfl'

private def producerBody (inputPtr queuePtr signalPtr : RegionName) : Body := triton {
  rank = dl.rank()
  numRanks = dl.num_ranks()
  peer = (rank + $((1 : Nat))) % numRanks
  input = inputPtr + $((0 : Nat))
  tl.for i in 2 {
    queueOffset = i % $((1 : Nat))
    queueRepeat = i // $((1 : Nat))
    token = dl.wait(dl.symm_at(signalPtr, peer) + queueOffset, 1, "gpu", "acquire",
      waitValue=queueRepeat * $((2 : Nat)))
    input = dl.consume_token(input, token)
    data = tl.load(input + i)
    tl.store(dl.symm_at(queuePtr, peer) + queueOffset, data)
    __syncthreads()
    libshmem_device.fence()
    dl.notify(signalPtr + queueOffset, peer, signal=queueRepeat * $((2 : Nat)) + $((1 : Nat)),
      sig_op="set", comm_scope="intra_node")
  }
}

private def consumerBody (outputPtr queuePtr signalPtr : RegionName) : Body := triton {
  rank = dl.rank()
  queueBase = queuePtr + $((0 : Nat))
  tl.for i in 2 {
    queueOffset = i % $((1 : Nat))
    queueRepeat = i // $((1 : Nat))
    token = dl.wait(signalPtr + queueOffset, 1, "gpu", "acquire",
      waitValue=queueRepeat * $((2 : Nat)) + $((1 : Nat)))
    queueBase = dl.consume_token(queueBase, token)
    data = tl.load(queueBase + queueOffset)
    tl.store(outputPtr + i, data)
    __syncthreads()
    libshmem_device.fence()
    dl.notify(signalPtr + queueOffset, rank, signal=queueRepeat * $((2 : Nat)) + $((2 : Nat)),
      sig_op="set", comm_scope="intra_node")
  }
}

private def t01Events (cmp : Cmp) (a : Agent) : List Event :=
  (Tutorial01.events cmp (fun _ => 0) a).filterMap (fun item =>
    match item.event with
    | .access .. => none
    | event => some event)

private noncomputable def producerFlat (r : DL.WaitReading) : Option (List (Stmt ⊕ Emission)) :=
  projectFlat (launchArgs Tutorial01.producer r) 10
    (producerBody "input" "queue" "signal").start default

-- The two producer rounds share code but have different barrier phases and signal values.
private def producerRound (iteration phase threshold notification : Nat) : List (Stmt ⊕ Emission) :=
  let nat := Op.ref .nat []
  let ptr := Op.ref .ptr []
  let number := fun name (value : Op .nat []) => Sum.inl (Stmt.assign .nat [] name value)
  let pointer := fun name (value : Op .ptr []) => Sum.inl (Stmt.assign .ptr [] name value)
  let base := fun (region : RegionName) => Op.ptrAdd .nil (.ptrBase region) (.constNat 0)
  let peer := fun (region : RegionName) =>
    base (ViewName.ofSpace Tutorial01.producer (.global 1) region)
  let cta : Cta := ⟨0, [0]⟩
  let emit := fun event => Sum.inr (⟨.cta cta, event, .noValue⟩ : Emission)
  let flag : Counter := .word ⟨.global 1, "signal", 0⟩
  let barrier := Counter.phase cta 0
  [number "i" (.constNat iteration),
   number "queueOffset" (.mod .nat .nil (nat "i") (.constNat 1)),
   number "queueRepeat" (.floorDiv .nat .nil (nat "i") (.constNat 1)),
   pointer "__triton_dist_site3_arg0" (base "signal"),
   number "__triton_dist_site3_arg1" (nat "peer"),
   pointer "__triton_dist_site3_result" (peer "signal"),
   pointer "__triton_dist_site2_arg0"
     (.ptrAdd .nil (ptr "__triton_dist_site3_result") (nat "queueOffset")),
   number "__triton_dist_site2_arg1" (.constNat 1),
   number "__triton_dist_site2_arg2" (.mul .nat .nil (nat "queueRepeat") (.constNat 2)),
   emit (.wait flag .eq threshold (.atomic .gpu .acquire)),
   number "__triton_dist_site2_result" (.constNat 2),
   number "token" (nat "__triton_dist_site2_result"),
   pointer "__triton_dist_site4_arg0" (ptr "input"),
   pointer "__triton_dist_site4_result" (ptr "__triton_dist_site4_arg0"),
   pointer "input" (ptr "__triton_dist_site4_result"),
   .inl (.assign .real [] "data"
     (.load .real (.ptr (.ptrAdd .nil (ptr "input") (nat "i"))) .none)),
   pointer "__triton_dist_site5_arg0" (base "queue"),
   number "__triton_dist_site5_arg1" (nat "peer"),
   pointer "__triton_dist_site5_result" (peer "queue"),
   .inl (.store .real []
     (.ptr (.ptrAdd .nil (ptr "__triton_dist_site5_result") (nat "queueOffset")))
     (.ref .real [] "data") .none),
   emit (.bump ⟨barrier, .add, 1, .atomic .cta .release⟩),
   emit (.wait barrier .ge phase (.atomic .cta .acquire)),
   emit (.fence (.shmem .release)),
   pointer "__triton_dist_site8_arg0" (.ptrAdd .nil (.ptrBase ("signal" : RegionName)) (nat "queueOffset")),
   number "__triton_dist_site8_arg1" (nat "peer"),
   number "__triton_dist_site8_arg2"
     (.add .nat .nil (.mul .nat .nil (nat "queueRepeat") (.constNat 2)) (.constNat 1)),
   emit (.bump ⟨flag, .set, notification, .atomic .sys .release⟩)]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem tutorial01ProducerFull :
    let nat := Op.ref .nat []
    producerFlat .eq = some
      ([.inl (.assign .nat [] "__triton_dist_site0_result" (.constNat 0)),
        .inl (.assign .nat [] "rank" (nat "__triton_dist_site0_result")),
        .inl (.assign .nat [] "__triton_dist_site1_result" (.constNat 2)),
        .inl (.assign .nat [] "numRanks" (nat "__triton_dist_site1_result")),
        .inl (.assign .nat [] "peer"
          (.mod .nat .nil (.add .nat .nil (nat "rank") (.constNat 1)) (nat "numRanks"))),
        .inl (.assign .ptr [] "input" (.ptrAdd .nil (.ptrBase ("input" : RegionName)) (.constNat 0))),
        .inl (.assign .nat [] "__triton_dist_control_6_stop" (.constNat 2))] ++
        producerRound 0 1 0 1 ++ producerRound 1 2 2 3) := by rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem producerRequiresWholeCta :
    projectFlat { launchArgs Tutorial01.producer with wholeCta := Bool.false } 10
      (producerBody "input" "queue" "signal").start default = none := by rfl'

private noncomputable def consumerFlat (r : DL.WaitReading) : Option (List (Stmt ⊕ Emission)) :=
  projectFlat (launchArgs Tutorial01.consumer r) 10
    (consumerBody "output" "queue" "signal").start default

-- K1 represents its queue accesses by explicit access events. The composed
-- source keeps the queue load/store as Triton code, so compare the waits,
-- CTA phase pairs, fences and notifies to the synchronization skeleton.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem tutorial01Producer :
    (producerFlat .eq).map flatEvents = some (t01Events .eq Tutorial01.producer) ∧
    (producerFlat .ge).map flatEvents = some (t01Events .ge Tutorial01.producer) :=
  by constructor <;> rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem tutorial01Consumer :
    (consumerFlat .eq).map flatEvents = some (t01Events .eq Tutorial01.consumer) ∧
    (consumerFlat .ge).map flatEvents = some (t01Events .ge Tutorial01.consumer) :=
  by constructor <;> rfl'

private def plainBlock : ComputeKernel := triton { x = $((3 : Nat)) }

theorem singlePlainSegment :
    (plainBlock.toAlgorithm?.toOption.bind projectPlain).map (slice Tutorial01.producer) =
      some [.inl (Segment.ofStmts Tutorial01.producer [.assign .nat [] "x" (.constNat 3)])] := by
  rfl'

private def vectorRead (p : RegionName) : Body := triton {
  value = ld(p + tl.arange(0, 2), scope="gpu", semantic="relaxed")
}

private noncomputable def returnedLanes : Option (List (TileCarrier .real)) := do
  let args := launchArgs Tutorial01.producer
  let first ← (vectorRead "lane_input").start.prepare args default
  let (firstLoad, afterFirst) ← first.next
  let second ← (afterFirst.resume firstLoad [some (.of .real 19)]).prepare args first.evaluated.state
  let (secondLoad, afterSecond) ← second.next
  let finished ← (afterSecond.resume secondLoad [some (.of .real 27)]).prepare args second.evaluated.state
  let tile ← finished.evaluated.state.regs .real [2] "value"
  return (TileShape.allIndices [2]).map tile.data

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem cursorReadsReturnedLanes : returnedLanes = some [19, 27] := by rfl'

private def atomicKernel : Kernel :=
  ⟨[], [], [.forLoop "i" 1 [.atomicAdd .nat [] (.region "counter" (.constNat 0))
    (.constNat 1) .none]]⟩

theorem plainProjectionRejectsAtomic : (projectPlain atomicKernel).isNone = Bool.true := rfl

#print axioms singlePlainSegment
#print axioms cursorReadsReturnedLanes
#print axioms plainProjectionRejectsAtomic

#print axioms waitBothOrders
#print axioms peerLoad
#print axioms tutorial01Producer
#print axioms tutorial01ProducerFull
#print axioms producerRequiresWholeCta
#print axioms tutorial01Consumer

#print axioms mixedSites
#print axioms mixedRegisterFlow
#print axioms controlRegisters
#print axioms byteViewRegisters
#print axioms operandEvaluationOrder
#print axioms waitLink
#print axioms a3Spins
#print axioms gpuSpinWaitTag
#print axioms enclosingWaitLink
#print axioms basePortMetadata

end
end VeriTile.Tests.TritonDistFrontend
