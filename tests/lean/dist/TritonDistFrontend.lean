-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/01-distributed-notify-wait.py:83-116,123-146
-- Licence: MIT
-- Changes: transcribed to Lean; producer and consumer excerpts for two inputs and one scalar slot
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.Tutorial01
import tests.lean.dist.Tutorial05Whole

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
       .branch "__triton_dist_control_0_0_0_condition" [.site ⟨0, .shmem .fence, [], none, none, [], none, Bool.false, []⟩] _],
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
    ("r = dl.rank() libshmem_device.quiet_pe()", "expected '%', '*=', '+=', ',', '-=', '/=', ':', ':=' or '='")] do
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
  signalRegion := fun p => if p = addr then some .int32 else none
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
       some [.wait (.word addr) .eq 3 (.atomic .gpu .acquire),
         .bump ⟨.word addr, .set, 4, .atomic .gpu .release⟩]] := rfl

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

def launchArgs (a : Agent) (reading : DL.WaitReading := .eq) : LaunchArgs :=
  { agent := a, numRanks := 2, symmetric := fun _ => Bool.true
    signalRegion := fun p => if p.region = "nvflag" then some (.nvshmem Bool.true) else
      if p.region = "signal" then some .int64 else
      if p.region = "gpu_flag" || p.region = "flag" then some .int32 else none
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

def k11Body (flags : RegionName) (rank : Nat := 0) : Body := triton {
  barrier_all_intra_node_atomic_cas_block($(rank), $(rank), $((2 : Nat)), flags)
}

private def k11Cta : Cta := ⟨0, [0]⟩

abbrev K11Group := Emission × List Emission

noncomputable def k11Cuts (args : LaunchArgs) (pc : Cursor) (state : BlockState) :
    Nat → Option (List K11Group)
  | 0 => do
    guard (← pc.prepare args state).next.isNone
    return []
  | fuel + 1 => do
    let prepared ← pc.prepare args state
    let (group, rest) ← prepared.next
    guard group.readLane.isNone
    return (group.head.emission args.agent, group.tail.map (·.emission args.agent)) ::
      (← k11Cuts args rest prepared.evaluated.state fuel)

private def k11Expected (lane : Nat) : List K11Group :=
  let actor := Agent.thread k11Cta 0 lane
  let send := Counter.word ⟨.global lane, "flag", 0⟩
  let receive := Counter.word ⟨.global 0, "flag", lane⟩
  let phase := Counter.phase k11Cta 0
  [(⟨actor, .wait send .eq 0 (.atomic .sys .relaxed), .noValue⟩,
      [⟨actor, .bump ⟨send, .set, 1, .atomic .sys .release⟩, .noValue⟩]),
   (⟨actor, .wait receive .eq 1 (.atomic .sys .acquire), .noValue⟩,
      [⟨actor, .bump ⟨receive, .set, 0, .atomic .sys .relaxed⟩, .noValue⟩]),
   (⟨actor, .bump ⟨phase, .add, 1, .atomic .cta .release⟩, .noValue⟩, []),
   (⟨actor, .wait phase .ge 2 (.atomic .cta .acquire), .noValue⟩, [])]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
theorem k11TwoThreads :
    (do
      let body := k11Body "flag"
      let roster ← body.threadArgs (launchArgs (.cta k11Cta)) 2
      roster.mapM fun args => k11Cuts args body.start default 4) =
        some [k11Expected 0, k11Expected 1] := by rfl'

noncomputable def k11Programs (rank : Nat) : Option (List (Agent × List K11Group)) := do
  let body := k11Body "flag" rank
  let roster ← body.threadArgs (launchArgs (.cta ⟨rank, [0]⟩)) 2
  roster.mapM fun args => return (args.agent, ← k11Cuts args body.start default 4)

-- The source kernel lies between the pilot's host-stream markers.
def k11PilotGroups (rank lane : Fin 2) : List K11Group :=
  let role : VeriTile.Tests.T05Pilot.Whole.Role 2 2 256 64 := .lane rank lane
  ((role.groups Bool.true).drop 1).take 4

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
theorem k11MatchesPilot :
    ∀ rank : Fin 2, k11Programs rank =
      some [(.thread ⟨rank, [0]⟩ 0 0, k11PilotGroups rank 0),
            (.thread ⟨rank, [0]⟩ 0 1, k11PilotGroups rank 1)] := by
  intro rank
  fin_cases rank <;> rfl'

section K11
open VeriTile.Tests.E2ReadsFromDetermined

private noncomputable def k11Script (a : Agent) : Option (List Group) := do
  let programs ← k11Programs 0
  programs.findSome? fun (actor, groups) => if a = actor then some groups else none

private theorem k11Script_cases {a : Agent} {gs : List Group} (h : k11Script a = some gs) :
    (a = .thread k11Cta 0 0 ∧ gs = k11Expected 0) ∨
    (a = .thread k11Cta 0 1 ∧ gs = k11Expected 1) := by
  unfold k11Script at h
  change ((k11Programs (0 : Fin 2)).bind _) = some gs at h
  rw [k11MatchesPilot 0] at h
  change ([(Agent.thread k11Cta 0 0, k11Expected 0),
    (Agent.thread k11Cta 0 1, k11Expected 1)].findSome?
      fun (actor, groups) => if a = actor then some groups else none) = some gs at h
  by_cases first : a = .thread k11Cta 0 0
  · exact .inl ⟨first, by simpa [List.findSome?, first] using h.symm⟩
  · by_cases second : a = .thread k11Cta 0 1
    · exact .inr ⟨second, by simpa [List.findSome?, first, second] using h.symm⟩
    · simp [List.findSome?, first, second] at h

private theorem k11Actor {lane : Nat} {g : Group} (hg : g ∈ k11Expected lane)
    {e : Emission} (he : e ∈ g.1 :: g.2) : e.actor = .thread k11Cta 0 lane := by
  simp [k11Expected] at hg
  rcases hg with rfl | rfl | rfl | rfl <;>
    simp at he <;> rcases he with rfl | rfl <;> rfl

private theorem k11NoInit {lane : Nat} {g : Group} (hg : g ∈ k11Expected lane)
    {e : Emission} (he : e ∈ g.1 :: g.2) (t : Transfer) : e.event ≠ .initiate t := by
  simp [k11Expected] at hg
  rcases hg with rfl | rfl | rfl | rfl <;>
    simp at he <;> rcases he with rfl | rfl <;> simp

private theorem k11Group {lane : Nat} {g : Group} (hg : g ∈ k11Expected lane) :
    CASGroup g.1 g.2 := by
  simp [k11Expected] at hg
  rcases hg with rfl | rfl | rfl | rfl
  · exact .inr ⟨_, _, 0, 1, .sys, .relaxed, .release, rfl, rfl, rfl, rfl⟩
  · exact .inr ⟨_, _, 1, 0, .sys, .acquire, .relaxed, rfl, rfl, rfl, rfl⟩
  · exact .inl rfl
  · exact .inl rfl

private noncomputable def k11EventLaunch (w : CellWrites) : Launch Nat :=
  { lineLaunch k11Script w with
    roster := fun counter => if counter = .phase k11Cta 0 then
      (k11Programs 0).map (List.map Prod.fst) else none }

theorem k11LaunchRoster (w : CellWrites) :
    (k11EventLaunch w).roster (.phase k11Cta 0) =
      some [.thread k11Cta 0 0, .thread k11Cta 0 1] := by
  change (if Counter.phase k11Cta 0 = .phase k11Cta 0 then
    (k11Programs (0 : Fin 2)).map (List.map Prod.fst) else none) = _
  rw [if_pos rfl, k11MatchesPilot 0]
  rfl

set_option hygiene false in
local macro "k11_entry" : tactic => `(tactic| (
  refine ⟨fun b hb hc => ?_, fun cmp' k' m' ms hw hrost => ?_⟩
  · first
    | (cases hb; done)
    | (subst hb; subst hc; simp [Counter.IsBarrier] at barrier; done)
    | (subst hb; subst hc
       refine ⟨[.thread k11Cta 0 0, .thread k11Cta 0 1], _, k11LaunchRoster w, by decide, rfl, by simp, rfl, ?_⟩
       first
       | (left; simp [Trace.arrivals, Event.bump?]; done)
       | (right; refine ⟨.atomic .cta .acquire, ?_⟩; simp [Trace.arrivals, Event.bump?]))
  · first
    | (cases hw; done)
    | (obtain ⟨rfl, -⟩ := hw; simp [Counter.IsBarrier] at barrier; done)
    | (obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
       obtain rfl : [.thread k11Cta 0 0, .thread k11Cta 0 1] = ms := Option.some.inj ((k11LaunchRoster w).symm.trans hrost)
       refine ⟨by simp, rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?])))

/-- The fixed-event K11 launch uses the groups projected from the source,
including the two local participants for its CTA phase. Since #818 B its
`rosters` field checks each lane's script against that roster. -/
theorem k11LaunchSound (w : CellWrites) : SoundLaunch (k11EventLaunch w) := by
  refine line_sound_with (r := (k11EventLaunch w).roster) ?_ ?_ ?_ ?_ ?_
  · intro a gs hs g hg e he transfer
    rcases k11Script_cases hs with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> exact k11NoInit hg he transfer
  · intro a gs hs g hg
    rcases k11Script_cases hs with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> exact k11Group hg
  · intro a gs hs g hg e he
    rcases k11Script_cases hs with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact k11Actor hg he
  · intro a gs c hs hc
    rcases k11Script_cases hs with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hc <;> rfl
  · intro a gs hs
    rcases k11Script_cases hs with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      refine RosterDiscipline.of_entries fun i hi c barrier => ?_ <;>
      simp only [lineEvents, k11Expected, List.flatMap_cons, List.flatMap_nil, List.cons_append,
        List.nil_append, List.append_nil, List.map_cons, List.map_nil, List.length_cons,
        List.length_nil] at hi ⊢ <;>
      interval_cases i <;>
      simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons, List.take_zero,
        Event.bump?, Option.some.injEq, reduceCtorEq, Event.wait.injEq] <;>
      k11_entry

#print axioms k11MatchesPilot
#print axioms k11LaunchRoster
#print axioms k11LaunchSound

end K11

-- Signed Q5(d): a CTA fence is not a CTA rendezvous before an elected release.
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  threadIdx = tid(axis=0)
  libshmem_device.fence()
  if threadIdx == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

/-- Repaired K6 client: D8 orders the CTA prefix before thread zero. -/
private def k6SignalBranch (p : RegionName) (signal : Nat) : Body := triton {
  threadIdx = tid(axis=0)
  libshmem_device.fence()
  __syncthreads()
  if threadIdx == 0 {
    if $(signal) == $((1 : Nat)) {
      libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 100000 in
theorem k6SignalActor :
    let args := launchArgs (.cta k11Cta)
    let lane := Agent.thread k11Cta 0 0
    (projectFlat args 5 (k6SignalBranch "nvflag" 1).start default).map (List.filterMap Sum.getRight?) =
      some [⟨args.agent, .fence (.shmem .release), .noValue⟩,
        ⟨args.agent, .bump ⟨.phase k11Cta 0,.add,1,.atomic .cta .release⟩,.noValue⟩,
        ⟨args.agent, .wait (.phase k11Cta 0) .ge 1 (.atomic .cta .acquire),.noValue⟩,
        ⟨lane, .bump ⟨.word ⟨.global 1, "nvflag", 0⟩, .set, 7, .shmem .release⟩, .noValue⟩,
        ⟨lane, .wait (.word ⟨.global 0, "nvflag", 0⟩) .eq 7 (.shmem .acquire), .noValue⟩] := by
  rfl'

#print axioms k11TwoThreads
#print axioms k6SignalActor

private def cooperativeBarrier (p : RegionName) : Body := triton {
  barrier_on_this_grid(p, use_cooperative=true)
  barrier_on_this_grid(p, true)
}

-- W4 (#800): a false flag lowers the body of `unsafe_barrier_on_this_grid`.
private def nonCooperativeKeyword (p : RegionName) : Body := triton {
  barrier_on_this_grid(p, use_cooperative=false)
  __syncthreads()
}

private def nonCooperativePositional (p : RegionName) : Body := triton {
  barrier_on_this_grid(p, false)
  __syncthreads()
}

private def nonCooperativeBarrier (p : RegionName) : Body := triton {
  cooperative = false
  barrier_on_this_grid(p, use_cooperative=cooperative)
}

private def gridCta : Agent := .cta ⟨0, [1]⟩
private def cooperativeArgs : LaunchArgs :=
  { launchArgs gridCta with cooperativeGrid := some (7, 3) }

set_option maxRecDepth 8192 in
set_option maxHeartbeats 100000 in
theorem gridBarrierRounds :
    (projectFlat cooperativeArgs 4 (cooperativeBarrier "grid").start default).map
        (List.filterMap Sum.getRight?) =
      some [⟨gridCta, .bump ⟨.rendezvous 14, .add, 1, .atomic .gpu .release⟩, .noValue⟩,
        ⟨gridCta, .wait (.rendezvous 14) .ge 3 (.atomic .gpu .acquire), .noValue⟩,
        ⟨gridCta, .bump ⟨.rendezvous 14, .add, 1, .atomic .gpu .release⟩, .noValue⟩,
        ⟨gridCta, .wait (.rendezvous 14) .ge 6 (.atomic .gpu .acquire), .noValue⟩] := by rfl'

set_option maxRecDepth 8192 in
theorem gridBarrierRequiresLaunch :
    projectFlat (launchArgs gridCta) 4 (cooperativeBarrier "grid").start default = none := by rfl'

/-- Run the cursor, answering its reads in order; the emissions it issues. -/
private noncomputable def drive (args : LaunchArgs) :
    Nat → Cursor → BlockState → List MemCell → Option (List Emission)
  | 0, _, _, _ => none
  | fuel + 1, pc, state, answers => do
    let cut ← pc.prepare args state
    match cut.next with
    | none => return []
    | some (g, rest) =>
      let e := g.head.emission args.agent
      match g.readLane, answers with
      | none, _ => return e :: (← drive args fuel (rest.resume g []) cut.evaluated.state answers)
      | some _, v :: more => return e :: (← drive args fuel (rest.resume g [some v]) cut.evaluated.state more)
      | some _, [] => none

/-- Two CTAs along axis 0; `pid` is this CTA's program id. -/
private def gridState (pid : Nat) : BlockState :=
  { (default : BlockState) with
    pids := (fun a => if a = 0 then pid else 0)
    numPids := (fun a => if a = 0 then 2 else 1) }

private def gridWord : Addr := ViewName.address gridCta "grid" 0

/-- The W4 body (L61–L85) with the given addend and number of loads, then the
caller's own `__syncthreads()`. -/
private def w4Events (nb loads : Nat) : List Emission :=
  [⟨gridCta, .bump ⟨.phase ⟨0, [1]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
   ⟨gridCta, .wait (.phase ⟨0, [1]⟩ 0) .ge 1 (.atomic .cta .acquire), .noValue⟩,
   ⟨gridCta, .access .update gridWord (.atomic .gpu .release), (AtomicOp.add .nat nb).toValue⟩] ++
  List.replicate loads ⟨gridCta, .access .load gridWord .plain, .noValue⟩ ++
  [⟨gridCta, .bump ⟨.phase ⟨0, [1]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
   ⟨gridCta, .wait (.phase ⟨0, [1]⟩ 0) .ge 2 (.atomic .cta .acquire), .noValue⟩,
   ⟨gridCta, .bump ⟨.phase ⟨0, [1]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
   ⟨gridCta, .wait (.phase ⟨0, [1]⟩ 0) .ge 3 (.atomic .cta .acquire), .noValue⟩]

/-- The update returns 0; the first load keeps bit 31 and the second flips it. -/
private def w4Answers : List MemCell := [.of .nat 0, .of .nat 1, .of .nat (2 ^ 31)]

-- T1: both spellings of a literal false flag project to the W4 body. The
-- master polls until bit 31 differs, then the closing barrier precedes the
-- caller's next statement (T5).
set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem gridBarrierW4 :
    drive (launchArgs gridCta) 12 (nonCooperativeKeyword "grid").start (gridState 0) w4Answers =
      some (w4Events (2 ^ 31 - 1) 2) ∧
    drive (launchArgs gridCta) 12 (nonCooperativePositional "grid").start (gridState 0) w4Answers =
      some (w4Events (2 ^ 31 - 1) 2) := by
  constructor <;> rfl'

-- T2: the GPU master adds `0x80000000 − (expected − 1)`, every other CTA one.
set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem gridBarrierW4Addend :
    drive (launchArgs gridCta) 12 (nonCooperativeKeyword "grid").start (gridState 1) w4Answers =
      some (w4Events 1 2) ∧
    w4Addend (gridState 0).pids (gridState 0).numPids = some (2 ^ 31 - 1) ∧
    w4Addend (gridState 1).pids (gridState 1).numPids = some 1 := by
  refine ⟨by rfl', by decide, by decide⟩

-- A false flag discovered only at projection still forbids A9, even when the
-- launch supplies cooperative metadata: no rendezvous counter, only the body.
set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem gridBarrierNonCooperative :
    drive cooperativeArgs 12 (nonCooperativeBarrier "grid").start (gridState 0) w4Answers =
      some ((w4Events (2 ^ 31 - 1) 2).take 7) := by
  rfl'

-- T4: what stays unsupported has no projection: a thread agent (no
-- whole-CTA barrier), a word with a declared signal reading, and (A13) the
-- CTA program of a kernel with thread programs, which carries A14 handoff
-- words. The last is driven with the same answers as T1.
set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem gridBarrierW4Unsupported :
    (nonCooperativeKeyword "grid").start.prepare
        { launchArgs (.thread ⟨0, [1]⟩ 0 0) with wholeCta := Bool.false, threadCount := 1 }
        (gridState 0) = none ∧
    (nonCooperativeKeyword "flag").start.prepare (launchArgs gridCta) (gridState 0) = none ∧
    drive { launchArgs gridCta with
        handoffWords := some ⟨Frontend.RegionHandoff.perCta, Frontend.RegionHandoff.perCta_separated⟩ }
      12 (nonCooperativeKeyword "grid").start (gridState 0) w4Answers = none := by
  refine ⟨by rfl', by rfl', by rfl'⟩

#print axioms gridBarrierRounds
#print axioms gridBarrierRequiresLaunch
#axiomsClean gridBarrierW4
#axiomsClean gridBarrierW4Addend
#axiomsClean gridBarrierNonCooperative
#axiomsClean gridBarrierW4Unsupported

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
      (AgentProgram.ofBody cfg.agent .executingAgent).Steps flat trace ∧ List.Forall₂ AgreesAt observed trace ∧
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
  have dyn := path.framed.steps
  obtain ⟨trace, flatSteps, same⟩ := agentProgram_projectFlat_steps path.framed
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

/-- The old flat tail cannot be reused when another write changes the actual
flag from 0 to 1. A fresh projection selects the other fence. -/
theorem changedViewHasNoFrame :
    let pc := afterFence (flagFences "flag").start none
    ¬ SuffixFrame fenceArgs pc ((flagState 0).view fenceArgs.agent) ((flagState 1).view fenceArgs.agent) := by
  dsimp only
  intro frame
  obtain ⟨old,fresh⟩ := changedViewChangesTail
  dsimp only at old fresh
  obtain ⟨flat,run,events⟩ := Option.map_eq_some_iff.mp old
  have replay := projectFlat_frame frame run
  rw [replay] at fresh
  simp only [Option.map_some,Option.some.injEq] at fresh
  rw [events] at fresh
  cases fresh

#print axioms changedViewHasNoFrame

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
/-- A write to the flag changes the second fence, but the first SHMEM fence and
the preceding segment remain a common prefix of the two signed traces. -/
theorem firstFenceBeforeChangedFlag :
    let pc := (flagFences "flag").start
    let σ := flagState 0
    let seen : List (DistState × (Segment ⊕ Event)) :=
      [(σ, .inl ((agentProgram fenceArgs).segment pc)), (σ, .inr (.fence (.shmem .release)))]
    ∃ flat later before after, projectFlat fenceArgs 2 pc (σ.view fenceArgs.agent) = some flat ∧
      (agentProgram fenceArgs).Steps pc (seen.map Prod.snd ++ later) ∧
      (AgentProgram.ofBody fenceArgs.agent).Steps flat (before ++ after) ∧
      List.Forall₂ AgreesAt seen before := by
  dsimp only
  let pc := (flagFences "flag").start
  let σ := flagState 0
  let τ := flagState 1
  let seen : List (DistState × (Segment ⊕ Event)) :=
    [(σ, .inl ((agentProgram fenceArgs).segment pc)), (σ, .inr (.fence (.shmem .release)))]
  have h : ∃ later, UntilUnstable fenceArgs pc σ seen later := by
    eapply Exists.intro
    eapply UntilUnstable.stop (τ := τ) (e := fenceEmission (.shmem .release)) (es := [])
      (vs := [none]) (ranks := rfl) (arity := rfl)
    · rfl'
    · rfl'
    · rfl'
    · exact changedViewHasNoFrame
    · eapply CursorStepsAt.emit (e := fenceEmission .plain) (es := []) (vs := [none]) (arity := rfl)
      · rfl'
      · apply AgentProgram.Steps.finish (σ := τ)
        rfl'
  obtain ⟨later, boundary⟩ := h
  have existsFlat : (projectFlat fenceArgs 2 pc (σ.view fenceArgs.agent)).isSome := by rfl'
  obtain ⟨flat,projection⟩ := Option.isSome_iff_exists.mp existsFlat
  obtain ⟨before,after,issues,same⟩ := agentProgram_projectFlat_untilUnstable boundary rfl projection
  exact ⟨flat,later,before,after,projection,boundary.steps,issues,same⟩
#print axioms firstFenceBeforeChangedFlag

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- #884: On the `flagFences` path, `agentProgram_projectFlat_untilUnstable_boundary`
yields existential witnesses at which `projectFlat` succeeds and `SuffixFrame`
fails. The statement does not relate those witnesses to this path's stopping cut
or to `flat`. -/
theorem firstFenceStopBoundary :
    ∃ (flat : List (Stmt ⊕ Emission))
      (pc' : Cursor) (σ' τ' : DistState) (ready : CutResult) (group : SiteGroup) (rest : Cursor)
      (n : Nat) (flat' : List (Stmt ⊕ Emission)),
      projectFlat fenceArgs 2 (flagFences "flag").start ((flagState 0).view fenceArgs.agent) =
        some flat ∧
      projectFlat fenceArgs (n + 1) pc' (σ'.view fenceArgs.agent) = some flat' ∧
      pc'.prepare fenceArgs (σ'.view fenceArgs.agent) = some ready ∧
      ready.next = some (group, rest) ∧
      ¬ SuffixFrame fenceArgs rest ready.evaluated.state (τ'.view fenceArgs.agent) := by
  let pc := (flagFences "flag").start
  let σ := flagState 0
  let τ := flagState 1
  let seen : List (DistState × (Segment ⊕ Event)) :=
    [(σ, .inl ((agentProgram fenceArgs).segment pc)), (σ, .inr (.fence (.shmem .release)))]
  have h : ∃ later, UntilUnstable fenceArgs pc σ seen later := by
    eapply Exists.intro
    eapply UntilUnstable.stop (τ := τ) (e := fenceEmission (.shmem .release)) (es := [])
      (vs := [none]) (ranks := rfl) (arity := rfl)
    · rfl'
    · rfl'
    · rfl'
    · exact changedViewHasNoFrame
    · eapply CursorStepsAt.emit (e := fenceEmission .plain) (es := []) (vs := [none]) (arity := rfl)
      · rfl'
      · apply AgentProgram.Steps.finish (σ := τ)
        rfl'
  obtain ⟨_, boundary⟩ := h
  have existsFlat : (projectFlat fenceArgs 2 pc (σ.view fenceArgs.agent)).isSome := by rfl'
  obtain ⟨flat, projection⟩ := Option.isSome_iff_exists.mp existsFlat
  obtain ⟨pc', σ', τ', ready, group, rest, n, flat', hflat', hprep, hnext, hunstable⟩ :=
    agentProgram_projectFlat_untilUnstable_boundary boundary rfl projection
  exact ⟨flat, pc', σ', τ', ready, group, rest, n, flat', projection, hflat', hprep, hnext, hunstable⟩
#print axioms firstFenceStopBoundary
#axiomsClean firstFenceStopBoundary
#axiomsClean UntilUnstable.stop_no_suffixFrame
#axiomsClean agentProgram_projectFlat_untilUnstable_boundary

private def leadingFlagFences (p : RegionName) : Body := triton {
  membar(scope="cta")
  libshmem_device.fence()
  flag = tl.load(p, dtype=tl.uint64)
  if flag == 1 {
    membar(scope="cta")
  } else {
    libshmem_device.fence()
  }
}

private noncomputable def afterLeadingFence (p : RegionName) : Cursor :=
  match ((leadingFlagFences p).start.prepare fenceArgs ((flagState 0).view fenceArgs.agent)).bind (·.next) with
  | some (group, rest) => rest.resume group [none]
  | none => (leadingFlagFences p).start

private noncomputable def afterSecondFence (p : RegionName) : Cursor :=
  match ((afterLeadingFence p).prepare fenceArgs ((flagState 0).view fenceArgs.agent)).bind (·.next) with
  | some (group, rest) => rest.resume group [none]
  | none => afterLeadingFence p

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
private theorem leadingFlagChangedViewChangesTail :
    let rest := afterSecondFence "flag"
    let events := fun n => (projectFlat fenceArgs 1 rest ((flagState n).view fenceArgs.agent)).map flatEvents
    events 0 = some [.fence (.shmem .release)] ∧ events 1 = some [.fence .plain] := by
  constructor <;> rfl'

private theorem leadingFlagChangedViewHasNoFrame :
    ¬ SuffixFrame fenceArgs (afterSecondFence "flag")
        ((flagState 0).view fenceArgs.agent) ((flagState 1).view fenceArgs.agent) := by
  intro frame
  obtain ⟨old, fresh⟩ := leadingFlagChangedViewChangesTail
  dsimp only at old fresh
  obtain ⟨flat, run, events⟩ := Option.map_eq_some_iff.mp old
  have replay := projectFlat_frame frame run
  rw [replay] at fresh
  simp only [Option.map_some, Option.some.injEq] at fresh
  rw [events] at fresh
  cases fresh

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
/-- #884: Committed `UntilUnstable.emit` instance on a two-group prefix
(`membar(scope="cta")` via `emit` in `flagState 0`, followed by
`libshmem_device.fence()` via `stop` when the flag changes from `0` to `1`).
Exercises both `agentProgram_projectFlat_untilUnstable` across the two-group
prefix (`seen` of length 4) and `agentProgram_projectFlat_untilUnstable_boundary`
to obtain existential witnesses where `projectFlat` succeeds and `SuffixFrame`
fails (without relating those witnesses to the path's stopping cut or `flat`). -/
theorem twoGroupEmitStopBoundary :
    let pc0 := (leadingFlagFences "flag").start
    let pc1 := afterLeadingFence "flag"
    let σ := flagState 0
    let seen : List (DistState × (Segment ⊕ Event)) :=
      [(σ, .inl ((agentProgram fenceArgs).segment pc0)), (σ, .inr (.fence .plain)),
       (σ, .inl ((agentProgram fenceArgs).segment pc1)), (σ, .inr (.fence (.shmem .release)))]
    ∃ (flat : List (Stmt ⊕ Emission))
      (later before after : List (Segment ⊕ Event))
      (pc' : Cursor) (σ' τ' : DistState) (ready : CutResult) (group : SiteGroup) (rest : Cursor)
      (n : Nat) (flat' : List (Stmt ⊕ Emission)),
      projectFlat fenceArgs 3 pc0 (σ.view fenceArgs.agent) = some flat ∧
      UntilUnstable fenceArgs pc0 σ seen later ∧
      (agentProgram fenceArgs).Steps pc0 (seen.map Prod.snd ++ later) ∧
      (AgentProgram.ofBody fenceArgs.agent).Steps flat (before ++ after) ∧
      List.Forall₂ AgreesAt seen before ∧
      projectFlat fenceArgs (n + 1) pc' (σ'.view fenceArgs.agent) = some flat' ∧
      pc'.prepare fenceArgs (σ'.view fenceArgs.agent) = some ready ∧
      ready.next = some (group, rest) ∧
      ¬ SuffixFrame fenceArgs rest ready.evaluated.state (τ'.view fenceArgs.agent) := by
  dsimp only
  let pc0 := (leadingFlagFences "flag").start
  let pc1 := afterLeadingFence "flag"
  let σ := flagState 0
  let τ := flagState 1
  let seen : List (DistState × (Segment ⊕ Event)) :=
    [(σ, .inl ((agentProgram fenceArgs).segment pc0)), (σ, .inr (.fence .plain)),
     (σ, .inl ((agentProgram fenceArgs).segment pc1)), (σ, .inr (.fence (.shmem .release)))]
  have h : ∃ later, UntilUnstable fenceArgs pc0 σ seen later := by
    eapply Exists.intro
    eapply UntilUnstable.emit (τ := σ) (e := fenceEmission .plain) (es := [])
      (vs := [none]) (ranks := rfl) (arity := rfl)
    · rfl'
    · intro ready group rest hprep hnext
      have hsame : ready.evaluated.state = σ.view fenceArgs.agent := by
        have hEq : pc0.prepare fenceArgs (σ.view fenceArgs.agent) = some ready := hprep
        have hVal : ∃ r0, pc0.prepare fenceArgs (σ.view fenceArgs.agent) = some r0 ∧
            r0.evaluated.state = σ.view fenceArgs.agent := ⟨_, rfl, by rfl'⟩
        obtain ⟨r0, hr0, hst⟩ := hVal
        rw [hr0, Option.some.injEq] at hEq
        subst hEq
        exact hst
      rw [hsame]
      exact SuffixFrame.refl fenceArgs rest (σ.view fenceArgs.agent)
    · eapply UntilUnstable.stop (τ := τ) (e := fenceEmission (.shmem .release)) (es := [])
        (vs := [none]) (ranks := rfl) (arity := rfl)
      · rfl'
      · rfl'
      · rfl'
      · exact leadingFlagChangedViewHasNoFrame
      · eapply CursorStepsAt.emit (e := fenceEmission .plain) (es := []) (vs := [none]) (arity := rfl)
        · rfl'
        · apply AgentProgram.Steps.finish (σ := τ)
          rfl'
  obtain ⟨later, boundary⟩ := h
  have existsFlat : (projectFlat fenceArgs 3 pc0 (σ.view fenceArgs.agent)).isSome := by rfl'
  obtain ⟨flat, projection⟩ := Option.isSome_iff_exists.mp existsFlat
  obtain ⟨before, after, issues, same⟩ := agentProgram_projectFlat_untilUnstable boundary rfl projection
  obtain ⟨pc', σ', τ', ready, group, rest, n, flat', hflat', hprep, hnext, hunstable⟩ :=
    agentProgram_projectFlat_untilUnstable_boundary boundary rfl projection
  exact ⟨flat, later, before, after, pc', σ', τ', ready, group, rest, n, flat',
    projection, boundary, boundary.steps, issues, same, hflat', hprep, hnext, hunstable⟩

#print axioms twoGroupEmitStopBoundary
#axiomsClean twoGroupEmitStopBoundary

#print axioms changedViewChangesTail

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- The next real step after a flag update is recovered by re-projecting at
the new state. The old view selected a release fence, while this actual
flat step issues the plain fence. -/
theorem reprojectChangedFlagStep :
    let pc := afterFence (flagFences "flag").start none
    let σ := flagState 1
    ∃ flat final next, projectFlat fenceArgs 1 pc (σ.view fenceArgs.agent) = some flat ∧
      flatEvents flat = [.fence .plain] ∧
      (AgentProgram.ofBody fenceArgs.agent).Step flat σ final next ∧
      sameIssue ((agentProgram fenceArgs).next pc σ) next := by
  dsimp only
  let first := (flagFences "flag").start
  let s := (flagState 0).view fenceArgs.agent
  let ready := (first.prepare fenceArgs s).get (by rfl')
  let pair := ready.next.get (by rfl')
  have hp : first.prepare fenceArgs s = some ready := by rfl'
  have hn : ready.next = some pair := by rfl'
  let pc := afterFence first none
  let σ := flagState 1
  obtain ⟨_,fresh⟩ := changedViewChangesTail
  obtain ⟨flat,projection,events⟩ := Option.map_eq_some_iff.mp fresh
  have cutPC : pair.2.resume pair.1 [none] = pc := by rfl'
  have projected : projectFlat fenceArgs 1 (pair.2.resume pair.1 [none]) (σ.view fenceArgs.agent) =
      some flat := by rw [cutPC]; exact projection
  have runs : (((agentProgram fenceArgs).segment pc).run σ).isSome := by
    let view := σ.block 0 [5]
    have has : (pc.prepare fenceArgs view).isSome := by rfl'
    obtain ⟨cut, ok⟩ := Option.isSome_iff_exists.mp has
    have exec := pc.prepare_code_runs ok (show pc.enter view = some view by rfl')
    change ((pc.prepare fenceArgs view).bind (fun r =>
      (stepStmts r.evaluated.code view).map (σ.setBlock 0 [5]))).isSome
    rw [ok]
    simp only [Option.bind_some,exec,Option.map_some,Option.isSome_some]
  obtain ⟨final,run⟩ := Option.isSome_iff_exists.mp runs
  have dynamic : (agentProgram fenceArgs).Step (pair.2.resume pair.1 [none]) σ final
      ((agentProgram fenceArgs).next pc σ) := by rw [cutPC]; exact ⟨run,rfl⟩
  obtain ⟨next,step,same⟩ := projectFlat_reproject_step hp hn (by rfl') (by rfl) projected dynamic
  exact ⟨flat,final,next,projection,events,step,same⟩

#print axioms reprojectChangedFlagStep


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
          (.mod .nat .nil (.add .nat .nil (nat "rank") (.constNat 1))
            (.natRequire (.ne .nat .nil (nat "numRanks") (.constNat 0)) (nat "numRanks")))),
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

namespace ByteResolverWitness
def body (dst src : Region .nat) : Body := triton {
  libshmem_device.putmem_nbi_block(dst, src, 1, 1)
}
private noncomputable def cfg : LaunchArgs :=
  { agent := .cta ⟨0, [0]⟩, numRanks := 2, symmetric := fun _ => Bool.true
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true
    collectiveReady := fun _ => Bool.true
    byteRange := fun s addr _ count =>
      let d := s.readMemValue .nat "sentinel" 0
      some ((List.range count).map fun i => { addr with offset := addr.offset + i + d }) }
private def mem (n : Nat) : BlockState := (default : BlockState).writeCell "sentinel" 0 (.of .nat n)
private def pc := (body ⟨"dst"⟩ ⟨"src"⟩).start
private noncomputable def srcOffsets (n : Nat) : Option (List (List Nat)) :=
  (projectFlat cfg 1 pc (mem n)).map fun code =>
    code.filterMap fun x => match x with
      | .inr ⟨_, .initiate t, _⟩ => some (t.src.map (·.offset))
      | _ => none
set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem witness : srcOffsets 0 = some [[0]] ∧ srcOffsets 1 = some [[1]] := by
  constructor <;> rfl'
private noncomputable def prefixFoot (n : Nat) : Set BlockCell :=
  match pc.prepare cfg (mem n) with
  | none => Set.univ
  | some cut => (stmtsFoot cut.evaluated.code (mem n)).1
private def code : List Stmt :=
  [.assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase (⟨"dst"⟩ : Region .nat)) (.constNat 0)),
   .assign .ptr [] "__triton_dist_site0_arg1" (.ptrAdd .nil (.ptrBase (⟨"src"⟩ : Region .nat)) (.constNat 0)),
   .assign .nat [] "__triton_dist_site0_arg2" (.constNat 1),
   .assign .nat [] "__triton_dist_site0_arg3" (.constNat 1)]
set_option maxRecDepth 8192 in
set_option maxHeartbeats 8000000 in
theorem emptyReads : prefixFoot 0 = ∅ := by
  have h : prefixFoot 0 = (stmtsFoot code (mem 0)).1 := by rfl'
  rw [h]
  simp [code, stmtsFoot, stmtFoot, opReads, Foot.seq, stepStmt, evalOp]
theorem agrees : BlockAgree (prefixFoot 0) (mem 0) (mem 1) := by
  rw [emptyReads]
  exact ⟨fun _ _ h => False.elim h, rfl, rfl, rfl, rfl⟩
/-- The resolver consults the sentinel, which no ordinary statement reads. -/
theorem noEmptyResolver : ¬ cfg.ByteRangeRespects (prefixFoot 0) := by
  intro invariant
  let addr : Addr := ⟨.global 0,"src",0⟩
  have bad := invariant agrees addr none 1
  have bad' := congrArg (fun result => result.map (List.map (·.offset))) bad
  change some [0] = some [1] at bad'
  cases bad'

#print axioms noEmptyResolver
#print axioms agrees
#print axioms emptyReads
#print axioms witness
end ByteResolverWitness

end
end VeriTile.Tests.TritonDistFrontend

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Tests.IrrelevantWrite

private def launch (pid : Nat) : LaunchArgs :=
  { agent := .cta ⟨0,[pid]⟩, numRanks := 1, symmetric := fun _ => Bool.true,
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }
private def reader (flag : RegionName) : Body := triton {
  libshmem_device.fence()
  flagValue = tl.load(flag, dtype=tl.uint64)
  if flagValue == 1 {
    membar(scope="cta")
  } else {
    libshmem_device.fence()
  }
}
private def store : Stmt := .store .nat [] (.region ⟨"spare"⟩ (.constNat 0)) (.constNat 7) .none
private def writer : Body := ⟨[], ["spare"], [.code [store]]⟩
private def block (word : Nat) : BlockState :=
  ((default : BlockState).writeCell "flag" 0 (.of .nat word)).writeCell "spare" 0 (.of .nat 0)
private noncomputable def before (word : Nat) : DistState := DistState.single (block word)
private noncomputable def otherSegment := (agentProgram (launch 1)).segment writer.start
private noncomputable def after (word : Nat) : DistState :=
  let σ := before word
  σ.setBlock 0 [1] ((σ.block 0 [1]).writeMemTyped .nat "spare" 0 7)
private noncomputable def afterFirst (word : Nat) : Cursor :=
  let pc := (reader "flag").start
  match (agentProgram (launch 0)).next pc (before word) with
  | .emitGroup _ _ k => k [none]
  | .finish => pc
private noncomputable def nextEvents (word : Nat) (s : DistState) : Option (List Event) :=
  (projectFlat (launch 0) 1 (afterFirst word) (s.view (launch 0).agent)).map
    (·.filterMap fun x => x.getRight?.map (·.event))

set_option maxRecDepth 8192
set_option maxHeartbeats 3000000
private theorem scalarStore (s : BlockState) :
    stepStmts [store] s = some (s.writeMemTyped .nat "spare" 0 7) := by
  simp [store, stepStmts, stepStmt]
  rfl

theorem interleavedWrite (word : Nat) :
    otherSegment.run (before word) = some (after word) ∧
    ((before word).view (launch 0).agent).mem "spare" 0 = .of .nat 0 ∧
    ((after word).view (launch 0).agent).mem "spare" 0 = .of .nat 7 ∧
    ((after word).view (launch 0).agent).mem "flag" 0 = .of .nat word := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · let s := (before word).block 0 [1]
    have summary : (writer.start.prepare (launch 1) s).map (·.evaluated.code) = some [store] := by rfl'
    change ((writer.start.prepare (launch 1) s).bind fun cut =>
      (stepStmts cut.evaluated.code s).map ((before word).setBlock 0 [1])) = _
    cases h : writer.start.prepare (launch 1) s with
    | none => simp [h] at summary
    | some cut =>
      have code : cut.evaluated.code = [store] := by simpa [h] using summary
      simp [code, scalarStore, after, s]
  all_goals rfl'

private def watched : Set BlockCell := {((⟨"flag"⟩ : RegionName), 0)}

private theorem changedButAgrees (word : Nat) :
    (before word).view (launch 0).agent ≠ (after word).view (launch 0).agent ∧
    BlockAgree watched ((before word).view (launch 0).agent) ((after word).view (launch 0).agent) := by
  constructor
  · intro h
    have bad := congrArg (fun s : BlockState => s.mem "spare" 0) h
    change MemCell.of .nat 0 = MemCell.of .nat 7 at bad
    cases bad
  · refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro r o h
      change (r,o) = ((⟨"flag"⟩ : RegionName), 0) at h
      cases h
      rfl'
    all_goals rfl'

theorem differentViewSameSuffix :
    nextEvents 1 (before 1) = some [.fence .plain] ∧
    nextEvents 1 (after 1) = some [.fence .plain] ∧
    nextEvents 0 (after 0) = some [.fence (.shmem .release)] := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl'

private def cfg := launch 0
private noncomputable def originalView := (before 1).view cfg.agent
private noncomputable def readCursor := afterFirst 1
private noncomputable def selectedCut :=
  (readCursor.prepare cfg originalView).get (by rfl')
private noncomputable def lastCursor :=
  (selectedCut.next.get (by rfl')).2
private noncomputable def lastCut :=
  (lastCursor.prepare cfg selectedCut.evaluated.state).get (by rfl')
private def loadCode : List Stmt :=
  [.assign .nat [] "flagValue" (.load .nat (.region ⟨"flag"⟩ (.constNat 0)) .none),
   .assign .bool [] "__triton_dist_control_2_condition" (.eq .nat .nil (.ref .nat [] "flagValue") (.constNat 1))]

private theorem onlyFlag : (stmtsFoot loadCode originalView).1 ⊆ watched := by
  simp [loadCode, stmtsFoot, stmtFoot, Foot.seq, opReads, accessCells, watched, stepStmt]
  rintro r off _ _ hr ho
  exact ⟨hr, ho⟩

set_option maxHeartbeats 220000 in
private theorem suffixReads (n : Nat) : ProjectionReads cfg watched n readCursor originalView := by
  have hp : readCursor.prepare cfg originalView = some selectedCut := by
    unfold selectedCut
    exact (Option.some_get (x := readCursor.prepare cfg originalView) (by rfl')).symm
  have code : selectedCut.evaluated.code = loadCode := by rfl'
  have read : CutReads watched readCursor originalView selectedCut := by
    intro entered eh
    have he : readCursor.enter originalView = some originalView := by rfl'
    rw [he] at eh
    rw [← Option.some.inj eh, code]
    exact onlyFlag
  cases n with
  | zero =>
    intro cut eqCut
    rw [hp] at eqCut
    rw [← Option.some.inj eqCut]
    exact read
  | succ n =>
    intro cut eqCut
    rw [hp] at eqCut
    rw [← Option.some.inj eqCut]
    refine ⟨read, ?_⟩
    intro g rest hn _ _
    have endpos : rest = lastCursor := by
      have pick : selectedCut.next.map Prod.snd = some lastCursor := by rfl'
      rw [hn] at pick
      exact Option.some.inj pick
    subst rest
    have pend : lastCursor.prepare cfg selectedCut.evaluated.state = some lastCut := by
      unfold lastCut
      exact (Option.some_get (x := lastCursor.prepare cfg selectedCut.evaluated.state) (by rfl')).symm
    have terminal : CutReads watched lastCursor selectedCut.evaluated.state lastCut := by
      intro entered _
      have empty : lastCut.evaluated.code = [] := by rfl'
      simp [empty, stmtsFoot]
    cases n with
    | zero =>
      intro c h; rw [pend] at h; rw [← Option.some.inj h]; exact terminal
    | succ n =>
      intro c h; rw [pend] at h; rw [← Option.some.inj h]
      refine ⟨terminal, ?_⟩
      intro g t nxt
      have doneCut : lastCut.next = none := by rfl'
      rw [doneCut] at nxt
      cases nxt

private def srcEmit (m : Mode) : Emission := ⟨cfg.agent, .fence m, .noValue⟩
private noncomputable def frameCut := (readCursor.prepare cfg ((after 1).view cfg.agent)).get (by rfl')
private noncomputable def finalState :=
  (after 1).setBlock 0 [0] frameCut.evaluated.state

private noncomputable def secondK : List (Option MemCell) → Cursor :=
  match (agentProgram cfg).next readCursor (after 1) with
  | .emitGroup _ _ k => k
  | .finish => fun _ => readCursor

set_option maxHeartbeats 400000 in
/-- The writer segment actually changes the reader's view across the first fence.
The reader finishes, and the old projection supplies its flat trace on the new view. -/
theorem irrelevantWriteSteps :
    otherSegment.run (before 1) = some (after 1) ∧
    (before 1).view cfg.agent ≠ (after 1).view cfg.agent ∧
    ∃ observed trace, FramedSteps cfg (reader "flag").start (before 1) observed ∧
      (AgentProgram.ofBody cfg.agent).Steps
        ([Sum.inr (srcEmit (.shmem .release))] ++ loadCode.map Sum.inl ++ [.inr (srcEmit .plain)]) trace ∧
      List.Forall₂ AgreesAt observed trace := by
  refine ⟨(interleavedWrite 1).1, (changedButAgrees 1).1, ?_⟩
  have run : ∃ obs, FramedSteps cfg (reader "flag").start (before 1) obs := by
    let finalPc := secondK [none]
    let prog := agentProgram cfg
    let obs : List (DistState × (Segment ⊕ Event)) :=
      [(before 1, .inl (prog.segment (reader "flag").start)), (before 1, .inr (.fence (.shmem .release))),
       (after 1, .inl (prog.segment readCursor)), (after 1, .inr (.fence .plain)),
       (finalState, .inl (prog.segment finalPc))]
    refine ⟨obs, ?_⟩
    apply FramedSteps.emit (e := srcEmit (.shmem .release)) (es := []) (vs := [none]) (τ := after 1) (observed := obs.drop 2) rfl
    · rfl'
    · rfl
    · intro ready group rest obtained nxt
      injection obtained with obtained
      subst ready
      injection nxt with pairEq
      cases pairEq
      exact ⟨watched, cfg.byteRangeRespects_of_static _ (fun _ => rfl) watched,
        (changedButAgrees 1).2, suffixReads⟩
    apply FramedSteps.emit (k := secondK) (e := srcEmit .plain) (es := []) (vs := [none]) (τ := finalState) (observed := obs.drop 4) rfl
    · rfl'
    · rfl
    · intro ready group rest obtained _
      change readCursor.prepare cfg ((after 1).view cfg.agent) = some ready at obtained
      have selected : readCursor.prepare cfg ((after 1).view cfg.agent) = some frameCut := by
        unfold frameCut
        exact (Option.some_get (x := readCursor.prepare cfg ((after 1).view cfg.agent)) (by rfl')).symm
      rw [selected] at obtained
      cases obtained
      have eqv : finalState.view cfg.agent = frameCut.evaluated.state := by
        change ((after 1).setBlock 0 [0] frameCut.evaluated.state).block 0 [0] = _
        rw [DistState.block_setBlock]
        rfl'
      rw [eqv]
      exact SuffixFrame.refl _ _ _
    exact FramedSteps.finish (args := cfg) (pc := finalPc) (σ := finalState) rfl (by rfl')
  obtain ⟨obs,path⟩ := run
  obtain ⟨trace, flat, same⟩ := agentProgram_projectFlat_steps path (cuts := 2)
    (flat := [Sum.inr (srcEmit (.shmem .release))] ++ loadCode.map Sum.inl ++ [.inr (srcEmit .plain)])
    rfl (by rfl')
  exact ⟨obs,trace,path,flat,same⟩

#print axioms irrelevantWriteSteps
end VeriTile.Tests.IrrelevantWrite

namespace VeriTile.Tests.SignalWordGuard

open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist

private def cta0 : Cta := ⟨0, [0]⟩

private def nvArgs : LaunchArgs :=
  { agent := .cta cta0, numRanks := 2, symmetric := fun _ => Bool.true
    signalRegion := fun p =>
      if p.region = "nvflag" && p.offset = 0 then some (.nvshmem Bool.true)
      else if p.region = "signal" then some .int64
      else if p.region = "flag" then some .int32
      else none
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

private def storeTo (p : RegionName) : Body := triton {
  tl.store(p, 0)
  libshmem_device.fence()
}

private def storeOffsetTo (p : RegionName) (off : Nat) : Body := triton {
  tl.store(p + $(off), 0)
  libshmem_device.fence()
}

private def loadFrom (p : RegionName) : Body := triton {
  v = tl.load(p, dtype=tl.uint64)
  libshmem_device.fence()
}

private def electedThenStore (g dst : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(g, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
  }
  libshmem_device.quiet()
  __syncthreads()
  tl.store(dst, 0)
}

private def initUint64 (r : RegionName) : BlockState :=
  (default : BlockState).writeMemTyped .nat r 0 42

-- #1577 item 1 (Option 1B, `projectFlat` guard): upstream `tl.store` on a
-- declared `.nvshmem` signal word is refused by `projectFlat`.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem tlStoreOnNvshmemSignalRefused :
    projectFlat nvArgs 2 (storeTo "nvflag").start default = none := by rfl'

-- Upstream `tl.load` on a declared `.nvshmem` signal word is refused by `projectFlat`.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem tlLoadOnNvshmemSignalRefused :
    projectFlat nvArgs 2 (loadFrom "nvflag").start (initUint64 "nvflag") = none := by rfl'

-- Elected `signal_op` SET followed by `quiet()`, `__syncthreads()`, and CTA `tl.store` on
-- the same `.nvshmem` signal word is still refused by `projectFlat`.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem electedSignalThenTlStoreOnNvshmemRefused :
    projectFlat nvArgs 5 (electedThenStore "nvflag" "nvflag").start default = none := by rfl'

-- Pointer-offset `tl.store(g + 0, 0)` on `.nvshmem` offset 0 is refused.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem tlStoreOffset0OnNvshmemRefused :
    projectFlat nvArgs 2 (storeOffsetTo "nvflag" 0).start default = none := by rfl'

-- Reverse controls:
-- (a) `tl.store` on an ordinary non-signal data region projects.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem tlStoreOnDataAccepted :
    (projectFlat nvArgs 2 (storeTo "data").start default).isSome = Bool.true := by rfl'

-- (b) `tl.load` on an ordinary non-signal data region projects.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem tlLoadOnDataAccepted :
    (projectFlat nvArgs 2 (loadFrom "data").start (initUint64 "data")).isSome = Bool.true := by rfl'

-- (c) `tl.store` on a non-`.nvshmem` (`.int64` / `.int32`) region projects.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem tlStoreOnNonNvshmemSignalAccepted :
    (projectFlat nvArgs 2 (storeTo "signal").start default).isSome = Bool.true ∧
    (projectFlat nvArgs 2 (storeTo "flag").start default).isSome = Bool.true :=
  ⟨by rfl', by rfl'⟩

-- (d) `tl.store` on a non-`.nvshmem` offset (`nvflag + 1` when only offset 0 is `.nvshmem`) projects.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem tlStoreOffset1OutsideNvshmemAccepted :
    (projectFlat nvArgs 2 (storeOffsetTo "nvflag" 1).start default).isSome = Bool.true := by rfl'

-- (e) Elected `signal_op` on `.nvshmem` `"nvflag"`, `quiet()`, `__syncthreads()`, then `tl.store` on `"data"` projects.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 200000 in
theorem electedSignalThenTlStoreOnDataAccepted :
    (projectFlat nvArgs 5 (electedThenStore "nvflag" "data").start default).isSome = Bool.true := by rfl'

#axiomsClean tlStoreOnNvshmemSignalRefused
#axiomsClean tlLoadOnNvshmemSignalRefused
#axiomsClean electedSignalThenTlStoreOnNvshmemRefused
#axiomsClean tlStoreOffset0OnNvshmemRefused
#axiomsClean tlStoreOnDataAccepted
#axiomsClean tlLoadOnDataAccepted
#axiomsClean tlStoreOnNonNvshmemSignalAccepted
#axiomsClean tlStoreOffset1OutsideNvshmemAccepted
#axiomsClean electedSignalThenTlStoreOnDataAccepted

end VeriTile.Tests.SignalWordGuard
