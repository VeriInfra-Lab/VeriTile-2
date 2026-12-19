import VeriTile.Triton.Semantics.Integer
import Mathlib.Tactic.IntervalCases
import bench.dist.tutorials.T02.Proofs.Source

/-! The proof follows the checked quotation through its dispatch guard, scalar
arguments, SHMEM primitive and final return. Private frontend equations are
used only in proofs; the client uses the public Body/Cursor operations. -/

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open private lowerSite lowerShmem operandValue operandAddress pointerAddr bytesAt operandNat
  scalarAddress visitSite visitNodes visitNode visitWork Prefix.run stepPrefixStmt stepPrefixCode
  from VeriTile.Dist.Frontend.TritonDist.Segments
set_option maxRecDepth 24000
set_option maxHeartbeats 1000000
private def srcBody (b : Nat) := nvshmem_device_producer_all_gather_2d_put_block_kernel "payload" "ready" b
private def condition : RegName := "__triton_dist_control_1_condition"
private def pre (b : Nat) : List Stmt := [.assign .nat [] "pid" (.programId 0),.assign .bool [] condition
  (.lt .nat .nil (.ref .nat [] "pid") (.constNat b))]
/-- Read the guarded statements from the quotation. Changing its control shape breaks `nodes`. -/
private def yes (b : Nat) := match (srcBody b).nodes with | [.code _, .branch _ yes _] => yes | _ => []
private theorem nodes (b : Nat) : (srcBody b).nodes = [.code (pre b), .branch condition (yes b) []] := by rfl
private def after (n r p w b : Nat) : BlockState :=
  ((sourceState n r p w).setReg "pid" .nat [] (Tile.scalar p)).setReg condition .bool [] (Tile.scalar (decide (p<b)))
private theorem preRuns (n r p w b : Nat) :
  Prefix.run ⟨sourceState n r p w,[]⟩ (pre b) = some ⟨after n r p w b, pre b⟩ := by
  simp [Prefix.run,pre,stepPrefixCode,stepPrefixStmt,after]
  rfl
private theorem conditionValue (n r p w b : Nat) :
  (after n r p w b).regs .bool [] condition = some (Tile.scalar (decide (p<b))) := by rfl
private def bodyCode : List Stmt := match yes 0 with | [.code c, .site _] => c | _ => []
private def site : CallSite := match yes 0 with
  | [.code _, .site s] => s | _ => { id := 0, call := .shmem .fence, operands := [], dest := none, waitSource := none, operandTypes := [] }
private theorem yesNodes (b : Nat) : yes b = [.code bodyCode, .site site] := by rfl
private def lhs : Op .int [] := .add .int .nil
  (.add .int .nil (.ref .int [] "local_rank") (.castNatToInt (.ref .nat [] "pid"))) (.constInt 1)
private def worldDivisor : Op .int [] :=
  .intRequire (.ne .int .nil (.ref .int [] "world_size") (.constInt 0)) (.ref .int [] "world_size")
private def peerOp : Op .int [] := .tritonMod .int .nil lhs worldDivisor
private theorem codeSplit : bodyCode = (.assign .int [] "peer" peerOp) :: bodyCode.tail := by rfl
private theorem peerVal (n r p w b : Nat) (hn : 0 < n) :
    evalOp peerOp (after n r p w b) = some (Tile.scalar (↑((r+p+1)%n) : Int)) := by
  have hL : evalOp lhs (after n r p w b) = some (Tile.scalar (↑(r+p+1) : Int)) := by
    simp [lhs, evalOp]; rfl
  have hW : evalOp (.ref .int [] "world_size") (after n r p w b) = some (Tile.scalar (↑n : Int)) := by rfl'
  -- The ported divisor check passes because the world size is positive.
  have hR : evalOp worldDivisor (after n r p w b) = some (Tile.scalar (↑n : Int)) := by
    have hne : n ≠ 0 := by omega
    simp [-Tile.scalar_eta, worldDivisor, evalOp, hW, ComparableDType.ne, TileShape.allIndices,
      Tile.scalar, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, hne]
  rw [show peerOp = Op.truncMod .nil lhs worldDivisor from rfl,
    eval_truncMod_of_eq _ _ _ _ _ _ hL hR]
  rfl
/-- The actual typed operands after the quotation has evaluated its eight assignments. -/
private def argsState (n r p w b : Nat) : BlockState :=
  let s := scalarArg (after n r p w b) "peer" ((r+p+1)%n)
  let s := scalarArg s "segment" r
  let s := s.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar ("payload", 0+r*w))
  let s := s.setReg "__triton_dist_site0_arg1" .ptr [] (Tile.scalar ("payload", 0+r*w))
  let s := scalarArg s "__triton_dist_site0_arg2" (w*2)
  let s := s.setReg "__triton_dist_site0_arg3" .ptr [] (Tile.scalar ("ready", 0+r))
  scalarArg (scalarArg s "__triton_dist_site0_arg4" 1) "__triton_dist_site0_arg5" ((r+p+1)%n)
private theorem argsRun (n r p w b : Nat) (hn : 0 < n) :
    Prefix.run ⟨after n r p w b, pre b⟩ bodyCode =
    some ⟨argsState n r p w b, pre b ++ bodyCode⟩ := by
  have atomic : noAtomicStmts bodyCode = Bool.true := rfl
  simp only [Prefix.run,atomic, guard, pure, ite_true, bind, Option.bind_some]
  conv => lhs; rw [codeSplit]
  simp only [stepPrefixCode,stepPrefixStmt, peerVal n r p w b hn, bind, Option.bind_some, pure]
  rfl'

/-- Select the argument syntax from the parsed call itself. -/
private def operand (i : Nat) : Lean.Syntax := match site.call with
  | .shmem (.copy (.signalBlock _ word value _) dst src bytes pe) =>
    match i with | 0 => dst | 1 => src | 2 => bytes | 3 => word | 4 => value | _ => pe
  | _ => .missing
private def call := Shmem.Call.copy (.signalBlock Bool.false (operand 3) (operand 4) .set)
  (operand 0) (operand 1) (operand 2) (operand 5)
private theorem siteCall : site.call = .shmem call := rfl
private theorem bytesOperand (n r p w b : Nat) :
    operandNat (argsState n r p w b) site (operand 2) = some (w*2) := by rfl'
private theorem peerOperand (n r p w b : Nat) :
    operandNat (argsState n r p w b) site (operand 5) = some ((r+p+1)%n) := by rfl'
private theorem addressArg (n r p w b : Nat) :
    scalarAddress (argsState n r p w b) site (sourceArgs n r p w) (operand 0) = some (payload r (r*w)) := by
  have val : operandValue (argsState n r p w b) site (operand 0) 0 =
      some (.of .ptr ("payload",0+r*w)) := by rfl'
  have addr : pointerAddr (sourceArgs n r p w).agent (.of .ptr ("payload",0+r*w)) = some (payload r (0+r*w)) := by rfl'
  rw [scalarAddress]
  change operandAddress (argsState n r p w b) site (sourceArgs n r p w) (operand 0) 0 = _
  simp only [operandAddress,val,bind,Option.bind_some,addr]
  simp [guard, AccessibleAt, Accessible, payload,sourceArgs,Agent.rankOf]
private theorem srcArg (n r p w b : Nat) :
    scalarAddress (argsState n r p w b) site (sourceArgs n r p w) (operand 1) = some (payload r (r*w)) := by
  exact addressArg n r p w b
private theorem wordArg (n r p w b : Nat) :
    scalarAddress (argsState n r p w b) site (sourceArgs n r p w) (operand 3) = some (flag r r) := by
  have val : operandValue (argsState n r p w b) site (operand 3) 0 =
      some (.of .ptr ("ready",0+r)) := by rfl'
  have addr : pointerAddr (sourceArgs n r p w).agent (.of .ptr ("ready",0+r)) = some (flag r (0+r)) := by rfl'
  rw [scalarAddress]
  change operandAddress (argsState n r p w b) site (sourceArgs n r p w) (operand 3) 0 = _
  simp only [operandAddress,val,bind,Option.bind_some,addr]
  simp [guard,AccessibleAt,Accessible,flag,sourceArgs,Agent.rankOf]
private theorem byteLayout (n r p w : Nat) (hr : r < n) (state : BlockState) :
    (sourceArgs n r p w).byteRange state (payload r (r*w)) none (w*2) = some (chunk r r w) := by
  have bound : r*w+w ≤ n*w := by simpa [Nat.succ_mul] using Nat.mul_le_mul_right w hr
  simp [sourceArgs,guard,payload,chunk,bound]
private theorem dstBytes (n r p w b : Nat) (hr : r<n) :
    bytesAt (argsState n r p w b) site (sourceArgs n r p w) (operand 0) (w*2) = some (chunk r r w) := by
  change (do let a ← scalarAddress (argsState n r p w b) site (sourceArgs n r p w) (operand 0); (sourceArgs n r p w).byteRange _ a none (w*2)) = _
  rw [addressArg]; exact byteLayout n r p w hr (argsState n r p w b)
private theorem srcBytes (n r p w b : Nat) (hr : r<n) :
    bytesAt (argsState n r p w b) site (sourceArgs n r p w) (operand 1) (w*2) = some (chunk r r w) := by
  exact dstBytes _ _ _ _ _ hr


open private Shmem.lowerCopy Shmem.localCell Shmem.remoteWord Shmem.isBlock from VeriTile.Dist.Frontend.TritonDist.Shmem
private theorem chunkLocal (r p w : Nat) :
    (chunk r r w).all (Shmem.localCell (.cta ⟨r,[p]⟩)) = Bool.true := by
  simp [List.all_eq_true,chunk,payload,Shmem.localCell,Agent.rankOf]
private theorem chunkRemote (n r p w d : Nat) :
    (chunk r r w).mapM (fun a => symmAt (sourceArgs n r p w).symmetric a d) = some (chunk d r w) := by
  simp [chunk,List.mapM_map,Function.comp_def,sourceArgs,payload,symmAt]
  exact List.mapM_pure
private theorem lower (n r p w b : Nat) (hr : r<n) (pc : VeriTile.Dist.Frontend.TritonDist.Cursor) :
    lowerSite (sourceArgs n r p w) pc (argsState n r p w b) site =
      some (pc,[.emit ⟨.mk (.initiate (transfer r ((r+p+1)%n) w)) none,[],none⟩]) := by
  have peerLt : (r+p+1)%n < n := Nat.mod_lt _ (by omega)
  simp only [lowerSite,siteCall,lowerShmem,call,Shmem.Call.lower,Shmem.lowerCopy,Shmem.isBlock,
    show (sourceArgs n r p w).agent = .cta ⟨r,[p]⟩ from rfl,
    show (sourceArgs n r p w).collectiveReady = (fun _ => Bool.true) from rfl,
    show (sourceArgs n r p w).numRanks = n from rfl, peerOperand, bytesOperand,dstBytes n r p w b hr,
    srcBytes n r p w b hr,peerLt,chunkLocal,Shmem.remoteWord,wordArg,chunkRemote,
    Bool.true_and,guard,ite_true,bind,Option.bind_some,pure,Pure.pure]
  simp [flag,symmAt,Agent.rankOf,sourceArgs,transfer]
  rfl
/-- Run the actual quotation through return. The device emits at most one group
and takes no readback value. Extra events, a group tail or a readback request
invalidate this one-put client. -/
noncomputable def sourceTrace (n r p w b : Nat) : Option (List SiteEvent) := do
  let args := sourceArgs n r p w
  let cut ← (srcBody b).start.prepare args (sourceState n r p w)
  let some (group, pc) := cut.next | return []
  guard (group.tail.isEmpty && group.readLane.isNone)
  let rest ← (pc.resume group [none]).prepare args cut.evaluated.state
  guard rest.next.isNone
  return [group.head]

/-- Every CTA of the pinned kernel, for any dispatch bound, has the indicated
complete communication trace. The original and repaired variants share this body. -/
theorem source_trace (n r p w b : Nat) (hr : r<n) :
    sourceTrace n r p w b = some (if p<b then [.mk (.initiate (transfer r ((r+p+1)%n) w)) none] else []) := by
  have valid : ((sourceArgs n r p w).agent.cta?.isSome && decide ((sourceArgs n r p w).agent.rankOf < n)) = Bool.true := by simpa [sourceArgs,Agent.cta?,Agent.rankOf] using hr
  have whole : (srcBody b).wholeSimt = Bool.false := by rfl
  unfold sourceTrace
  simp only [Cursor.prepare,Body.start,whole,nodes,Cursor.enter,
    show (sourceArgs n r p w).numRanks = n from rfl, valid, Bool.not_false, Bool.true_or, Bool.and_true,
    guard,pure,Pure.pure]
  by_cases active : p<b
  · simp [visitWork,visitNodes,visitNode,visitSite,preRuns,conditionValue,active,yesNodes,
      argsRun n r p w b (by omega),lower n r p w b hr, Cursor.resume]
  · simp [visitWork,visitNodes,visitNode,preRuns,conditionValue,active]
#axiomsClean source_trace

/-- With the repaired host argument `num_ranks - 1`, an S4 launch job exists
exactly when execution of the pinned quotation issues a transfer. -/
theorem active_job_iff_source_issues (n r p width : Nat) (hr : r < n) :
    (jobAt n (.cta ⟨r,[p]⟩)).isSome ↔
      sourceTrace n r p width (n-1) ≠ some [] := by
  rw [source_trace n r p width (n-1) hr]
  by_cases active : p < n-1 <;> simp [jobAt, hr, active]
#axiomsClean active_job_iff_source_issues

/-- Register-only code contributes no physical accesses, whether or not its
execution continues. This uses the signed statement footprint. -/
private theorem emptyFootOf (code : List Stmt)
    (each : ∀ stmt ∈ code, ∀ s, stmtFoot stmt s = (∅,∅)) (s : BlockState) :
    stmtsFoot code s = (∅,∅) := by
  induction code generalizing s with
  | nil => simp [stmtsFoot]
  | cons st xs ih =>
    rw [stmtsFoot,each st (by simp)]
    cases stepStmt st s with
    | none => simp [Foot.seq]
    | some next => simp [Foot.seq,ih (fun x mem => each x (by simp [mem])) next]

private theorem preEmpty (b : Nat) : ∀ stmt ∈ pre b, ∀ s, stmtFoot stmt s = (∅,∅) := by
  intro x hx t
  simp only [pre,List.mem_cons,List.not_mem_nil,or_false] at hx
  rcases hx with rfl | rfl <;> simp [stmtFoot,opReads]

private theorem argsEmpty : ∀ stmt ∈ bodyCode, ∀ s, stmtFoot stmt s = (∅,∅) := by
  intro x hx t
  obtain ⟨i, hi, eq⟩ := List.getElem_of_mem hx
  change i < 8 at hi
  interval_cases i <;> subst x
  all_goals change stmtFoot (.assign _ _ _ _) t = _
  all_goals simp [stmtFoot,opReads,Op.tritonMod,Op.truncMod,Op.truncDiv]

/-- All ordinary statements executed between entry, the put and return.
The physical copy itself is the distributed event in `sourceTrace`. -/
noncomputable def sourceCode (n r p w b : Nat) : Option (List Stmt) := do
  let args := sourceArgs n r p w
  let cut ← (srcBody b).start.prepare args (sourceState n r p w)
  let some (group, pc) := cut.next | return cut.evaluated.code
  let rest ← (pc.resume group [none]).prepare args cut.evaluated.state
  return cut.evaluated.code ++ rest.evaluated.code

theorem register_only (n r p w b : Nat) (hr : r < n) (s : BlockState) :
    (sourceCode n r p w b).map (fun code => stmtsFoot code s) = some (∅, ∅) := by
  have valid : ((sourceArgs n r p w).agent.cta?.isSome &&
      decide ((sourceArgs n r p w).agent.rankOf < n)) = Bool.true := by
    simpa [sourceArgs, Agent.cta?, Agent.rankOf] using hr
  have whole : (srcBody b).wholeSimt = Bool.false := by rfl
  unfold sourceCode
  simp only [Cursor.prepare, Body.start, whole, nodes, Cursor.enter,
    show (sourceArgs n r p w).numRanks = n from rfl, valid, Bool.not_false,
    Bool.true_or, Bool.and_true, guard, pure, Pure.pure]
  by_cases active : p < b
  · simp [visitWork,visitNodes,visitNode,visitSite,preRuns,conditionValue,active,yesNodes,
      argsRun n r p w b (by omega),lower n r p w b hr, Cursor.resume]
    apply emptyFootOf
    intro st member t
    rcases List.mem_append.mp member with first | last
    · exact preEmpty _ st first t
    · exact argsEmpty st last t
  · simp [visitWork,visitNodes,visitNode,preRuns,conditionValue,active,
      emptyFootOf (pre b) (preEmpty b)]
#axiomsClean register_only

private noncomputable def actualEvent (j : Job n) (width : Nat) : Option Event := do
  let [.mk e none] ← sourceTrace n j.src (ctaFor n j.src j.dst) width (n-1) | none
  return e

private theorem actualEvent_eq (j : Job n) (width : Nat) :
    actualEvent j width = some (.initiate (transfer j.src j.dst width)) := by
  obtain ⟨active, routed⟩ := routes_to_each_peer j.src j.dst j.remote
  simp [actualEvent, source_trace _ _ _ _ _ j.src.isLt, active, routed]

/-- Select the event from the fully evaluated source by proof that the CTA
produces precisely one. Malformed or empty projections have no default event. -/
noncomputable def jobEvent (j : Job n) (width : Nat) : Event :=
  (actualEvent j width).get (by simp [actualEvent_eq])

private theorem jobEvent_eq (j : Job n) (width : Nat) :
    jobEvent j width = .initiate (transfer j.src j.dst width) := by
  simp [jobEvent, actualEvent_eq]

/-- Per-cell S4 projection of the entire fixed device dispatch. The only
segment effects before emission are ABI register computations. They have no
physical memory footprint. Inactive grid CTAs terminate without an event. -/
noncomputable def sourceLaunch (n width : Nat) (w : CellWrites) : Launch (Option (Job n)) :=
  { launch n width w with
    program a := ⟨fun _ => idle a, fun pc _ => match pc with
      | none => .finish
      | some j => if j.owner = a then
          .emitGroup ⟨j.owner, jobEvent j width, .noValue⟩ [] (fun _ => none) else .finish⟩ }

theorem sourceLaunch_eq (n width : Nat) (w : CellWrites) :
    sourceLaunch n width w = launch n width w := by
  dsimp only [sourceLaunch, launch]
  congr 1
  funext a
  congr 1
  funext pc s
  cases pc <;> simp [jobEvent_eq, Job.emission]

#axiomsClean sourceLaunch_eq

end VeriTile.Bench.T02.RouteB
