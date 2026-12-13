-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:623-727
-- Licence: MIT
-- Changes: kernel-checked cuts for every stage of the 2-CTA/rank D4 ring consumer (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Kernels
import bench.dist.moe.moe_reduce_rs.Proofs.RepairedProducers
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Step 1 of the D4 ring consumer (#187, Option A2): kernel-checked cuts for every
stage of the two ring consumer CTAs per rank (`npid = 2`, `pid ∈ {0, 1}`).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- **Compiled slices reused unchanged:** `ringReady` (`moe_reduce_rs.py:664–667`),
  `ringReceive` (`moe_reduce_rs.py:685–688`, wait at `686` and `__syncthreads()` at `688`),
  and `CounterRepair.ring` (repaired `moe_reduce_rs_fixed.py`, with `atomic_add`
  repaired to `sys` `acq_rel` at pin `723`, `libshmem_device.fence()` directly before
  `signal_op` inside `if value == npid - 1:`, and `signal_op` at pin `725`).
- **Compiled helper bodies (`Kernels.lean`):** `reduceTopkNoBiasBody` (`rid == 0`,
  `moe_utils.py:396–435` with `if bias_ptr:` omitted, called at `moe_reduce_rs.py:691–702`)
  and `reduceTopkBiasBody` (`rid != 0`, `moe_utils.py:396–435` with `if bias_ptr:` kept,
  called at `moe_reduce_rs.py:707–718`). Base-pointer shifts (`shiftBody`) supply the
  per-segment offsets (`input + 2 * segment`, `peer_symm + segment`, `own_symm + segment`).
- **2-CTA scale-down:** the pinned host launches 6 cooperative CTAs per rank with
  `num_warps=32` (`moe_reduce_rs.py:764, 782–783`). This model scales down to 2 consumer
  CTAs per rank (`npid = 2`, `pid ∈ {0, 1}`) on 2 ranks, 1 token/rank, `TOPK = 2`, `N = 1`,
  `N_CHUNKS = 1`, so `value == npid - 1` (`value == 1`) genuinely exercises the `acq_rel`
  counter repair: `pid = 0` executes the single tile iteration and stores, while `pid = 1`
  executes 0 loop iterations and writes nothing; both execute `CounterRepair.ring`.
- **Ring fence & NVSHMEM visibility caveat:** `moe_reduce_rs_fixed.py` inserts
  `libshmem_device.fence()` inside `if value == npid - 1:` directly before `signal_op`,
  lowering under default A14 as its own `(.fence (.shmem .release), [])` event group
  (`r0Fence` / `r1Fence`). In VeriTile's signed model the fence adds no edge and no write
  (cross-rank payload visibility still uses the signed `.shmem .release` / `.shmem .acquire`
  `Mode.Pairs` reading of `signal_op` / `signal_wait_until` under `.ownRank`, which
  NVSHMEM 3.6.5 does not document — neither for `signal_op` nor as an acquire on
  `signal_wait_until`, E-NV10/E-NV27/E-NV3/E-NV8/E-NV28; no "remove the fence, must fail"
  control exists); the write-side payload visibility argument (that the fence on the
  signalling thread covers other CTAs' earlier P2P writes via the `acq_rel` counter chain)
  rests on the owner-signed named assumption A21 `d4_ring_signal_fence_cumulative`, and
  reader-side visibility after `signal_wait_until` on the owner-signed named assumption A22
  `d4_ring_signal_wait_acquire` (signed 2026-12-13, owner list 13). -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open scoped VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 30000

/-! ### Local kernel-checked `rfl` and single-block `stepPrefixCode` rewrite tactics -/

section tactics
open Lean Meta Elab Tactic

/-- `rfl` checked by the kernel alone, matching `A2AConsumerProducer.kernel_rfl`. -/
elab "ring_kernel_rfl" : tactic => liftMetaFinishingTactic fun g => do
  let g ← g.cleanup
  let (xs, g') ← g.revert (clearAuxDeclsInsteadOfRevert := Bool.true) (← g.getDecl).lctx.getFVarIds
  g'.withContext do
    let ty ← instantiateMVars (← g'.getType)
    let pf ← forallTelescope ty fun ys body => do
      let some (_, lhs, _) := body.eq? | throwError "ring_kernel_rfl: the goal is not an equality"
      mkLambdaFVars ys (← mkEqRefl lhs)
    let lvls := (collectLevelParams {} ty).params.toList
    let c ← withOptions (Elab.async.set · Bool.false) <| mkAuxLemma lvls ty pf
    g'.assign (mkConst c (lvls.map mkLevelParam))
  let _ := xs

private def isStepPrefixCodeApp (e : Expr) : Bool :=
  match e.getAppFn with
  | .const n _ => (privateToUserName? n) == some `VeriTile.Dist.Frontend.TritonDist.stepPrefixCode &&
      e.getAppNumArgs == 2
  | _ => Bool.false

private partial def findStepPrefixCode (e : Expr) : MetaM (Option (Expr × (Expr → Expr))) := do
  if isStepPrefixCodeApp e then return some (e, id)
  let w ← whnf e
  if isStepPrefixCodeApp w then return some (w, id)
  match w with
  | .proj s i b =>
    let some (c, k) ← findStepPrefixCode b | return none
    return some (c, fun x => .proj s i (k x))
  | _ =>
    let .const name _ := w.getAppFn | return none
    let args := w.getAppArgs
    let major? ← do
      if let some mi ← getMatcherInfo? name then pure (some mi.getFirstDiscrPos)
      else if let .recInfo ri ← getConstInfo name then pure (some ri.getMajorIdx)
      else pure none
    let some i := major? | return none
    if h : i < args.size then
      let some (c, k) ← findStepPrefixCode args[i] | return none
      return some (c, fun x => mkAppN w.getAppFn (args.set! i (k x)))
    else return none

/-- Rewrite the first `stepPrefixCode code s` on the LHS using `h : stepStmts code s = some s'`
via the public `stepPrefixCode_eq`. -/
elab "rewrite_ring_chunk " h:term : tactic => withMainContext do
  let hyp ← elabTerm h none
  let goal ← getMainGoal
  let some (_, lhs, rhs) := (← goal.getType').eq? | throwError "rewrite_ring_chunk: expected equality"
  let some (c, k) ← findStepPrefixCode lhs | throwError "rewrite_ring_chunk: no stepPrefixCode found"
  let code := c.getArg! 0
  let s := c.getArg! 1
  let heq ← mkEqTrans (← mkAppM ``stepPrefixCode_eq #[code, s]) hyp
  let g1 ← goal.replaceTargetDefEq (← mkEq (k c) rhs)
  let r ← g1.rewrite (← g1.getType) heq
  let g2 ← g1.replaceTargetEq r.eNew r.eqProof
  replaceMainGoal (g2 :: r.mvarIds)

end tactics

/-! ### Base-pointer shift for inlined `reduce_topk_non_tma_kernel` calls -/

/-- Shift region base offsets in a `MemAccess` (purely structural, zero `WellFounded.fix`). -/
def shiftAccess (shifts : RegionName → Nat) {d : TileDType} {sh : TileShape} :
    MemAccess d sh → MemAccess d sh
  | .region r off =>
    if shifts r = 0 then .region r off
    else
      match sh, off with
      | [], off => .region r (.add .nat .nil off (.constNat (shifts r)))
      | _ :: _, off => .region r (.add .nat .scalarR off (.constNat (shifts r)))
  | a => a

def shiftOp (shifts : RegionName → Nat) {d : TileDType} {sh : TileShape} : Op d sh → Op d sh
  | .ptrBase r =>
    if shifts r = 0 then .ptrBase r
    else .ptrAdd .nil (.ptrBase r) (.constNat (shifts r))
  | .ptrAdd bc p off => .ptrAdd bc (shiftOp shifts p) off
  | .load dt acc mask => .load dt (shiftAccess shifts acc) mask
  | e => e

def shiftLeafStmt (shifts : RegionName → Nat) : Stmt → Stmt
  | .assign d sh n e => .assign d sh n (shiftOp shifts e)
  | .store d sh acc v m => .store d sh (shiftAccess shifts acc) (shiftOp shifts v) m
  | st => st

def shiftMidStmt (shifts : RegionName → Nat) : Stmt → Stmt
  | .forRange idx a b c body => .forRange idx a b c (body.map (shiftLeafStmt shifts))
  | st => shiftLeafStmt shifts st

def shiftTopStmt (shifts : RegionName → Nat) : Stmt → Stmt
  | .forRangeInt idx a b c body => .forRangeInt idx a b c (body.map (shiftMidStmt shifts))
  | st => shiftMidStmt shifts st

def shiftNode (shifts : RegionName → Nat) : Node → Node
  | .code stmts => .code (stmts.map (shiftTopStmt shifts))
  | n => n

/-- Apply base-pointer offsets for an inlined `reduce_topk_non_tma_kernel` call site
(`moe_reduce_rs.py:691–702, 707–718`). -/
def shiftBody (shifts : RegionName → Nat) (b : Body) : Body :=
  { b with nodes := b.nodes.map (shiftNode shifts) }

def bodyCode (b : Body) : List Stmt :=
  match b.nodes with
  | [.code stmts] => stmts
  | _ => []

/-! ### Ring consumer agents, launch arguments, registers, and compiled slice bodies -/

/-- Ring consumer CTA `pid ∈ {0, 1}` on rank `r ∈ {0, 1}` (scaled down from 6 CTAs/rank
at `moe_reduce_rs.py:764`). -/
def ringAgent (r pid : Nat) : Agent := .cta ⟨r, [pid]⟩

/-- Next rank in the 2-rank ring (`peer = (rank + 1) % num_ranks`, `moe_reduce_rs.py:659`). -/
def peerOf (r : Nat) : Nat := (r + 1) % 2

/-- View name of peer `(r + 1) % 2`'s symmetric buffer `"symm"` from rank `r`'s CTA `pid`. -/
def peerSymmView (r pid : Nat) : RegionName :=
  ViewName.ofSpace (ringAgent r pid) (.global (peerOf r)) "symm"

/-- Launch arguments for ring consumer CTA `(r, pid)`: `ready` and `rs_counter` are
host `int32` allocations (`moe_reduce_rs.py:113–119`), `symm_signal` is the NVSHMEM
`int64` signal word (`symm_barrier` passed at `moe_reduce_rs.py:776`), and `symm` /
`symm_signal` are symmetric regions. -/
def ringArgs (r pid : Nat) : LaunchArgs where
  agent := ringAgent r pid
  numRanks := 2
  symmetric := fun x => x == "symm" || x == "symm_signal"
  signalRegion := fun p =>
    if p.region = "ready" ∨ p.region = "rs_counter" then some .int32
    else if p.region = "symm_signal" then some (.nvshmem Bool.true) else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  threadCount := 1

/-- Stamp the 11 ring-consumer scalar arguments and `pids` / `numPids` (`npid = 2`) onto
any `BlockState` without touching `mem` or other local registers. -/
def setRingRegs (r pid seg : Nat) (b : BlockState) : BlockState :=
  let s := b.setReg "n_chunk" .int [] (Tile.scalar 0)
  let s := s.setReg "num_ranks" .int [] (Tile.scalar 2)
  let s := s.setReg "N_per_chunk" .int [] (Tile.scalar 1)
  let s := s.setReg "stride_n" .int [] (Tile.scalar 1)
  let s := s.setReg "stride_m" .int [] (Tile.scalar 1)
  let s := s.setReg "M" .int [] (Tile.scalar 1)
  let s := s.setReg "N" .int [] (Tile.scalar 1)
  let s := s.setReg "segment" .int [] (Tile.scalar (seg : Int))
  let s := s.setReg "thread_idx" .int [] (Tile.scalar 0)
  let s := s.setReg "npid" .int [] (Tile.scalar 2)
  let s := s.setReg "peer" .int [] (Tile.scalar (peerOf r : Int))
  { s with pids := DistState.programIds [pid], numPids := fun _ => 2 }

/-- Initial launch registers for ring consumer CTA `(r, pid)` before round 0 (`segment = peerOf r`). -/
def ringInitRegs (r pid : Nat) : BlockState := setRingRegs r pid (peerOf r) default

/-- Stage guard predicate: `b` agrees with `setRingRegs r pid seg` (independent of `b.mem`). -/
def RingRegsAt (r pid seg : Nat) (b : BlockState) : Prop := b = setRingRegs r pid seg b

theorem ringRegsAt_memFree (r pid seg : Nat) (b : BlockState) (m : RegionName → Nat → MemCell)
    (h : RingRegsAt r pid seg b) : RingRegsAt r pid seg { b with mem := m } := by
  change { b with mem := m } = setRingRegs r pid seg { b with mem := m }
  have hm : ∀ x : BlockState, setRingRegs r pid seg { x with mem := m } = { setRingRegs r pid seg x with mem := m } := by
    intro x; rfl
  rw [hm, ← h]

/-- Stage 0 slice: `ringReady` (`moe_reduce_rs.py:664–667`), reused unchanged from `Kernels.lean`. -/
def ringReadyBody : Body := ringReady "ready" "rs_counter" "symm_signal"

/-- Round 0 compute body (`rid == 0`, `segment = peerOf r`): `reduceTopkNoBiasBody`
(`moe_utils.py:396–435`, called at `moe_reduce_rs.py:691–702`) with `input + 2 * segment`
and `peer_symm + segment`. -/
def r0ComputeBody (r pid : Nat) : Body :=
  let seg := peerOf r
  let outReg := peerSymmView r pid
  shiftBody (fun reg => if reg == "input" then 2 * seg else if reg == outReg then seg else 0)
    (reduceTopkNoBiasBody "input" outReg 2 1 1)

/-- Round 1 compute body (`rid == 1`, `segment = r`): `reduceTopkBiasBody`
(`moe_utils.py:396–435`, called at `moe_reduce_rs.py:707–718`) with `input + 2 * r`,
`symm + r` as `bias_ptr`, and local `output + 0`. -/
def r1ComputeBody (r : Nat) : Body :=
  shiftBody (fun reg => if reg == "input" then 2 * r else if reg == "symm" then r else 0)
    (reduceTopkBiasBody "input" "symm" "output" 2 1 1)

/-- Elected-thread counter publication body (`CounterRepair.ring`, repaired
`moe_reduce_rs_fixed.py`: `sys` `acq_rel` counter RMW followed by `libshmem_device.fence()`
and `libshmem_device.signal_op(...)` inside `if value == npid - 1:`). Under default A14,
`libshmem_device.fence()` lowers to its own `(.fence (.shmem .release), [])` event group
(`r0Fence` / `r1Fence`). -/
def ringElectedBody : Body := CounterRepair.ring "symm_signal" "rs_counter"

/-- Round 1 receive slice (`ringReceive`, `moe_reduce_rs.py:685–688`), reused unchanged. -/
def ringReceiveBody : Body := ringReceive "symm_signal"

/-- Loop-header segment update for round `rid = 1` (`segment = (rank - 1 - 1 + 2) % 2 = rank`,
`moe_reduce_rs.py:675`). -/
def setSegmentStmt (seg : Nat) : Stmt := .assign .int [] "segment" (.constInt (seg : Int))

/-- Restore the caller's integer `npid` register after inlining `reduce_topk_non_tma_kernel`
(`moe_utils.py:412`), whose function-local `npid = tl.num_programs(axis=0)` has `.nat` dtype
while `CounterRepair.ring`'s signature binds `npid` as `.int`. -/
def restoreNpidStmt : Stmt := .assign .int [] "npid" (.castNatToInt (.numPrograms 0))

/-! ### Structural evaluator for `reduce_topk_non_tma_kernel` (sound for `stepStmts`) -/

def rAssign (d : TileDType) (sh : TileShape) (n : RegName) (e : Op d sh) (s : BlockState) :
    Option BlockState :=
  (evalOp e s).bind fun v => some (s.setReg n d sh v)

def rLeafStmt : Stmt → BlockState → Option BlockState
  | .assign d sh n e, s => rAssign d sh n e s
  | .store d sh (.region r off) v (.mask m), s =>
    (evalOp v s).bind fun values =>
      ((evalOp m s).map fun masks => fun i : TileIndex sh => masks.data i).bind fun active =>
        (evalOp off s).bind fun offs =>
          some ((TileShape.allIndices sh).foldl
            (fun acc i => if active i then acc.writeMemTyped d r (offs.data i) (values.data i) else acc) s)
  | _, _ => none

def rLeafStmts : List Stmt → BlockState → Option BlockState
  | [], s => some s
  | st :: rest, s => (rLeafStmt st s).bind (rLeafStmts rest)

def rMidStmt : Stmt → BlockState → Option BlockState
  | .forRange idx a b c body, s =>
    if c ≠ 0 ∧ a < b ∧ b ≤ a + c then rLeafStmts body (s.setReg idx .nat [] (Tile.scalar a))
    else none
  | st, s => rLeafStmt st s

def rMidStmts : List Stmt → BlockState → Option BlockState
  | [], s => some s
  | st :: rest, s => (rMidStmt st s).bind (rMidStmts rest)

def rTopStmt : Stmt → BlockState → Option BlockState
  | .forRangeInt idx start stop step body, s =>
    (evalOp start s).bind fun a =>
      (evalOp stop s).bind fun b =>
        (evalOp step s).bind fun c =>
          let a' := a.data PUnit.unit
          let b' := b.data PUnit.unit
          let c' := c.data PUnit.unit
          if c' = 0 then some s
          else if b' ≤ a' then some s
          else if b' ≤ a' + (c' : Int) then rMidStmts body (s.setReg idx .int [] (Tile.scalar a'))
          else none
  | st, s => rMidStmt st s

def rStmts : List Stmt → BlockState → Option BlockState
  | [], s => some s
  | st :: rest, s => (rTopStmt st s).bind (rStmts rest)

theorem rLeafStmt_sound {st : Stmt} {s s' : BlockState} (h : rLeafStmt st s = some s') :
    stepStmt st s = some s' := by
  cases st with
  | assign d sh n e => rw [stepStmt]; exact h
  | store d sh mem v mask =>
    cases mem with
    | region r off =>
      cases mask with
      | mask m => rw [stepStmt]; exact h
      | _ => cases h
    | _ => cases h
  | _ => cases h

theorem rLeafStmts_sound {code : List Stmt} {s s' : BlockState} (h : rLeafStmts code s = some s') :
    stepStmts code s = some s' := by
  induction code generalizing s with
  | nil => cases h; exact stepStmts.nil
  | cons st rest ih =>
    simp only [rLeafStmts] at h
    cases hs : rLeafStmt st s with
    | none => rw [hs] at h; cases h
    | some t =>
      rw [hs, Option.bind_some] at h
      rw [stepStmts.cons_some (rLeafStmt_sound hs)]
      exact ih h

theorem rMidStmt_sound {st : Stmt} {s s' : BlockState} (h : rMidStmt st s = some s') :
    stepStmt st s = some s' := by
  cases st with
  | forRange idx a b c body =>
    simp only [rMidStmt] at h
    split at h
    · rename_i hc
      rw [stepForRangeAux.forRange_unfold, stepForRangeAux.step_one_iter hc.1 hc.2.1 hc.2.2]
      exact rLeafStmts_sound h
    · cases h
  | _ => exact rLeafStmt_sound h

theorem rMidStmts_sound {code : List Stmt} {s s' : BlockState} (h : rMidStmts code s = some s') :
    stepStmts code s = some s' := by
  induction code generalizing s with
  | nil => cases h; exact stepStmts.nil
  | cons st rest ih =>
    simp only [rMidStmts] at h
    cases hs : rMidStmt st s with
    | none => rw [hs] at h; cases h
    | some t =>
      rw [hs, Option.bind_some] at h
      rw [stepStmts.cons_some (rMidStmt_sound hs)]
      exact ih h

theorem rTopStmt_sound {st : Stmt} {s s' : BlockState} (h : rTopStmt st s = some s') :
    stepStmt st s = some s' := by
  cases st with
  | forRangeInt idx start stop step body =>
    simp only [rTopStmt] at h
    rw [stepForRangeIntAux.forRangeInt_unfold]
    cases ha : evalOp start s with
    | none => simp [ha] at h
    | some a =>
      cases hb : evalOp stop s with
      | none => simp [ha, hb] at h
      | some b =>
        cases hc : evalOp step s with
        | none => simp [ha, hb, hc] at h
        | some c =>
          simp only [ha, hb, hc, Option.bind_some] at h ⊢
          by_cases hc0 : c.data PUnit.unit = 0
          · simp only [hc0, ↓reduceIte] at h
            cases h; rw [hc0]; exact stepForRangeIntAux.step_zero_step
          · simp only [hc0, ↓reduceIte] at h
            by_cases hle : b.data PUnit.unit ≤ a.data PUnit.unit
            · simp only [hle, ↓reduceIte] at h
              cases h; exact stepForRangeIntAux.step_ge hc0 hle
            · simp only [hle, ↓reduceIte] at h
              by_cases h1 : b.data PUnit.unit ≤ a.data PUnit.unit + (c.data PUnit.unit : Int)
              · simp only [h1, ↓reduceIte] at h
                rw [stepForRangeIntAux.step_lt hc0 (Int.not_le.mp hle), rMidStmts_sound h, Option.bind_some]
                exact stepForRangeIntAux.step_ge hc0 h1
              · simp [h1] at h
  | _ => exact rMidStmt_sound h

/-- `rStmts` agrees with upstream `stepStmts` wherever it succeeds. -/
theorem rStmts_sound {code : List Stmt} {s s' : BlockState} (h : rStmts code s = some s') :
    stepStmts code s = some s' := by
  induction code generalizing s with
  | nil => cases h; exact stepStmts.nil
  | cons st rest ih =>
    simp only [rStmts] at h
    cases hs : rTopStmt st s with
    | none => rw [hs] at h; cases h
    | some t =>
      rw [hs, Option.bind_some] at h
      rw [stepStmts.cons_some (rTopStmt_sound hs)]
      exact ih h

/-! ### Total mirror of `rStmts` (so post-compute registers reduce structurally) -/

def rAssignT (d : TileDType) (sh : TileShape) (n : RegName) (e : Op d sh) (s : BlockState) : BlockState :=
  s.setReg n d sh ((evalOp e s).getD ⟨fun _ => BlockState.defaultCarrier d⟩)

def rStoreT (d : TileDType) (sh : TileShape) (r : RegionName) (off : Op .nat sh)
    (v : Op d sh) (m : Op .bool sh) (s : BlockState) : BlockState :=
  match evalOp v s, evalOp m s, evalOp off s with
  | some values, some masks, some offs =>
    (TileShape.allIndices sh).foldl
      (fun acc i => if masks.data i then acc.writeMemTyped d r (offs.data i) (values.data i) else acc) s
  | _, _, _ => s

def rLeafStmtT : Stmt → BlockState → BlockState
  | .assign d sh n e, s => rAssignT d sh n e s
  | .store d sh (.region r off) v (.mask m), s => { s with mem := (rStoreT d sh r off v m s).mem }
  | _, s => s

def rLeafStmtsT : List Stmt → BlockState → BlockState
  | [], s => s
  | st :: rest, s => rLeafStmtsT rest (rLeafStmtT st s)

def rMidStmtT : Stmt → BlockState → BlockState
  | .forRange idx a _ _ body, s => rLeafStmtsT body (s.setReg idx .nat [] (Tile.scalar a))
  | st, s => rLeafStmtT st s

def rMidStmtsT : List Stmt → BlockState → BlockState
  | [], s => s
  | st :: rest, s => rMidStmtsT rest (rMidStmtT st s)

def rTopStmtT : Stmt → BlockState → BlockState
  | .forRangeInt idx start stop step body, s =>
    match evalOp start s, evalOp stop s, evalOp step s with
    | some a, some b, some c =>
      let a' := a.data PUnit.unit
      let b' := b.data PUnit.unit
      let c' := c.data PUnit.unit
      if c' = 0 then s
      else if b' ≤ a' then s
      else rMidStmtsT body (s.setReg idx .int [] (Tile.scalar a'))
    | _, _, _ => s
  | st, s => rMidStmtT st s

def rStmtsT : List Stmt → BlockState → BlockState
  | [], s => s
  | st :: rest, s => rStmtsT rest (rTopStmtT st s)

private theorem fold_mem_only (d : TileDType) (sh : TileShape) (l : List (TileIndex sh))
    (c : TileIndex sh → Bool) (f : TileIndex sh → Nat) (g : TileIndex sh → TileCarrier d)
    (r : RegionName) (s : BlockState) :
    let t := l.foldl (fun acc i => if c i then acc.writeMemTyped d r (f i) (g i) else acc) s
    t = { s with mem := t.mem } := by
  intro t
  have key : t.regs = s.regs ∧ t.pids = s.pids ∧ t.undef = s.undef ∧ t.numPids = s.numPids := by
    induction l generalizing s with
    | nil => exact ⟨rfl, rfl, rfl, rfl⟩
    | cons i l ih =>
      obtain ⟨h1, h2, h3, h4⟩ := ih (if c i then s.writeMemTyped d r (f i) (g i) else s)
      refine ⟨h1.trans ?_, h2.trans ?_, h3.trans ?_, h4.trans ?_⟩ <;> split <;>
        first | rfl | (funext x y z; simp) | (funext x y; simp) | simp
  rcases t with ⟨mt, rt, pt, ut, nt⟩
  rcases s with ⟨ms, rs, ps, us, ns⟩
  obtain ⟨rfl, rfl, rfl, rfl⟩ := key
  rfl

private theorem rStoreT_eta (d sh r off v m s) :
    rStoreT d sh r off v m s = { s with mem := (rStoreT d sh r off v m s).mem } := by
  unfold rStoreT
  split
  · exact fold_mem_only d sh _ _ _ _ r s
  · rfl

private theorem rAssign_total {d sh n e s t} (h : rAssign d sh n e s = some t) :
    t = rAssignT d sh n e s := by
  unfold rAssign at h
  cases he : evalOp e s with
  | none => rw [he] at h; cases h
  | some v => rw [he] at h; cases h; simp [rAssignT, he]

private theorem rLeafStmt_total {st s t} (h : rLeafStmt st s = some t) : t = rLeafStmtT st s := by
  cases st with
  | assign d sh n e => exact rAssign_total h
  | store d sh mem v mask =>
    cases mem with
    | region r off =>
      cases mask with
      | mask m =>
        simp only [rLeafStmtT]
        rw [← rStoreT_eta]
        unfold rStoreT rLeafStmt at *
        cases hv : evalOp v s <;> cases hm : evalOp m s <;> cases ho : evalOp off s <;>
          (simp [hv, hm, ho] at h ⊢; try exact h.symm)
      | _ => cases h
    | _ => cases h
  | _ => cases h

private theorem rLeafStmts_total {code s t} (h : rLeafStmts code s = some t) : t = rLeafStmtsT code s := by
  induction code generalizing s with
  | nil => cases h; rfl
  | cons st rest ih =>
    simp only [rLeafStmts] at h
    cases hs : rLeafStmt st s with
    | none => rw [hs] at h; cases h
    | some u => rw [hs, Option.bind_some] at h; rw [rLeafStmtsT, ← rLeafStmt_total hs]; exact ih h

private theorem rMidStmt_total {st s t} (h : rMidStmt st s = some t) : t = rMidStmtT st s := by
  cases st with
  | forRange idx a b c body =>
    simp only [rMidStmt] at h
    split at h
    · exact rLeafStmts_total h
    · cases h
  | _ => simp only [rMidStmt, rMidStmtT] at h ⊢; exact rLeafStmt_total h

private theorem rMidStmts_total {code s t} (h : rMidStmts code s = some t) : t = rMidStmtsT code s := by
  induction code generalizing s with
  | nil => cases h; rfl
  | cons st rest ih =>
    simp only [rMidStmts] at h
    cases hs : rMidStmt st s with
    | none => rw [hs] at h; cases h
    | some u => rw [hs, Option.bind_some] at h; rw [rMidStmtsT, ← rMidStmt_total hs]; exact ih h

private theorem rTopStmt_total {st s t} (h : rTopStmt st s = some t) : t = rTopStmtT st s := by
  cases st with
  | forRangeInt idx start stop step body =>
    simp only [rTopStmt] at h
    cases ha : evalOp start s with
    | none => simp [ha] at h
    | some a =>
      cases hb : evalOp stop s with
      | none => simp [ha, hb] at h
      | some b =>
        cases hc : evalOp step s with
        | none => simp [ha, hb, hc] at h
        | some c =>
          simp only [ha, hb, hc, Option.bind_some] at h
          simp only [rTopStmtT, ha, hb, hc]
          split at h
          · cases h; simp [*]
          · split at h
            · cases h; simp [*]
            · split at h
              · simp only [*, ↓reduceIte]; exact rMidStmts_total h
              · cases h
  | _ => simp only [rTopStmt, rTopStmtT] at h ⊢; exact rMidStmt_total h

private theorem rStmts_total {code s t} (h : rStmts code s = some t) : t = rStmtsT code s := by
  induction code generalizing s with
  | nil => cases h; rfl
  | cons st rest ih =>
    simp only [rStmts] at h
    cases hs : rTopStmt st s with
    | none => rw [hs] at h; cases h
    | some u => rw [hs, Option.bind_some] at h; rw [rStmtsT, ← rTopStmt_total hs]; exact ih h

theorem rStmtsT_sound {code : List Stmt} {s : BlockState} (h : (rStmts code s).isSome = Bool.true) :
    stepStmts code s = some (rStmtsT code s) := by
  cases hs : rStmts code s with
  | none => rw [hs] at h; cases h
  | some t => rw [rStmts_sound hs, rStmts_total hs]

/-! ### Stage cursors, events, and kernel-checked cuts -/

/-- The 12 stages of a ring consumer CTA `(r, pid)` across `ringReady`, round 0
(`reduceTopkNoBiasBody` + `CounterRepair.ring`, with `r0Fence` before last-arriver `signal_op`),
`ringReceive` (wait + `__syncthreads()`), and round 1 (`reduceTopkBiasBody` +
`CounterRepair.ring`, with `r1Fence` before last-arriver `signal_op`). -/
inductive RPC
  | ready
  | r0ComputePub
  | r0Fence
  | r0Branch (last : Bool)
  | r1Wait
  | r1PhaseArr
  | r1PhaseWait
  | r1ComputePub
  | r1Fence
  | r1Branch (last : Bool)
  | done
  | stuck
  deriving DecidableEq

/-- Round 0 composed cursor: `r0ComputeBody` → restore caller `npid` → `ringElectedBody`
(`CounterRepair.ring`) → `segment := r` → `ringReceiveBody`. -/
def r0Cursor (r pid : Nat) : Cursor :=
  { work := [.code (r0ComputeBody r pid).nodes, .code [.code [restoreNpidStmt]],
             .code ringElectedBody.nodes, .code [.code [setSegmentStmt r]], .code ringReceiveBody.nodes] }

/-- Round 0 post-compute tail (used to obtain the exact resumed cursors cleanly). -/
def r0Tail (r : Nat) : Cursor :=
  { work := [.code ringElectedBody.nodes, .code [.code [setSegmentStmt r]], .code ringReceiveBody.nodes] }

/-- Round 1 composed cursor: `r1ComputeBody` → restore caller `npid` → `ringElectedBody`
(`CounterRepair.ring`). -/
def r1Cursor (r : Nat) : Cursor :=
  { work := [.code (r1ComputeBody r).nodes, .code [.code [restoreNpidStmt]],
             .code ringElectedBody.nodes] }

def resumeNext (o : Option CutResult) (vs : List (Option MemCell)) : Cursor :=
  match o.bind (·.next) with
  | some (g, rest) => rest.resume g vs
  | none => { work := [] }

/-- Exact resumed cursor after round 0's `rs_counter` RMW returns `1` (`last = true`),
entering `libshmem_device.fence()` inside `if value == npid - 1:`. -/
def kR0Fence (r : Nat) : Cursor :=
  resumeNext ((r0Tail r).prepare (ringArgs r 0) (setRingRegs r 0 (peerOf r) default))
    [some (.of .nat 1)]

/-- Exact resumed cursor for round 0's branch after the `rs_counter` RMW: `last = false`
resumes directly from `old = 0` into `ringReceive`; `last = true` resumes past `kR0Fence`
into `signal_op`. -/
def kR0Branch (r : Nat) : Bool → Cursor
  | Bool.false =>
    resumeNext ((r0Tail r).prepare (ringArgs r 0) (setRingRegs r 0 (peerOf r) default))
      [some (.of .nat 0)]
  | Bool.true =>
    resumeNext ((kR0Fence r).prepare (ringArgs r 0) (setRingRegs r 0 (peerOf r) default)) [none]

/-- Exact resumed cursor after round 0's last-arriver `signal_op` (entering `ringReceive`). -/
def kR1Wait (r : Nat) : Cursor :=
  resumeNext ((kR0Branch r Bool.true).prepare (ringArgs r 0) (setRingRegs r 0 (peerOf r) default)) [none]

/-- Exact resumed cursor after `ringReceive`'s `signal_wait_until` (at `__syncthreads()` arrival). -/
def kR1PhaseArr (r : Nat) : Cursor :=
  resumeNext ((kR1Wait r).prepare (ringArgs r 0) (setRingRegs r 0 (peerOf r) default)) [none]

/-- Exact resumed cursor after `ringReceive`'s `__syncthreads()` arrival (at its wait). -/
def kR1PhaseWait (r pid : Nat) : Cursor :=
  resumeNext ((kR1PhaseArr r).prepare (ringArgs r pid) (setRingRegs r pid r default)) [none]

/-- Exact resumed cursor after round 1's `rs_counter` RMW returns `1` (`last = true`),
entering `libshmem_device.fence()` inside `if value == npid - 1:`. -/
def kR1Fence (r : Nat) : Cursor :=
  resumeNext (ringElectedBody.start.prepare (ringArgs r 0) (setRingRegs r 0 r default))
    [some (.of .nat 1)]

/-- Exact resumed cursor for round 1's branch after the `rs_counter` RMW: `last = false`
resumes directly from `old = 0` (finished); `last = true` resumes past `kR1Fence` into
`signal_op`. -/
def kR1Branch (r : Nat) : Bool → Cursor
  | Bool.false =>
    resumeNext (ringElectedBody.start.prepare (ringArgs r 0) (setRingRegs r 0 r default))
      [some (.of .nat 0)]
  | Bool.true =>
    resumeNext ((kR1Fence r).prepare (ringArgs r 0) (setRingRegs r 0 r default)) [none]

/-- Cursor of stage `s` for ring consumer CTA `(r, pid)`. -/
def ringCursor (r pid : Nat) : RPC → Cursor
  | .ready => ringReadyBody.start
  | .r0ComputePub => r0Cursor r pid
  | .r0Fence => kR0Fence r
  | .r0Branch last => kR0Branch r last
  | .r1Wait => kR1Wait r
  | .r1PhaseArr => kR1PhaseArr r
  | .r1PhaseWait => kR1PhaseWait r pid
  | .r1ComputePub => r1Cursor r
  | .r1Fence => kR1Fence r
  | .r1Branch last => kR1Branch r last
  | .done => { work := [] }
  | .stuck => { work := [] }

/-! ### Stage-by-stage compute state & cut theorems -/

def r0PostState (r pid : Nat) (b : BlockState) : BlockState :=
  (rStmtsT (bodyCode (r0ComputeBody r pid)) (setRingRegs r pid (peerOf r) b)).setReg
    "npid" .int [] (Tile.scalar 2)

def r1PostState (r pid : Nat) (b : BlockState) : BlockState :=
  (rStmtsT (bodyCode (r1ComputeBody r)) (setRingRegs r pid r b)).setReg
    "npid" .int [] (Tile.scalar 2)

theorem r0Compute_step (r pid : Fin 2) (b : BlockState) :
    stepStmts (bodyCode (r0ComputeBody r pid)) (setRingRegs r pid (peerOf r) b) =
      some (rStmtsT (bodyCode (r0ComputeBody r pid)) (setRingRegs r pid (peerOf r) b)) :=
  rStmtsT_sound (by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl)

theorem r1Compute_step (r pid : Fin 2) (b : BlockState) :
    stepStmts (bodyCode (r1ComputeBody r)) (setRingRegs r pid r b) =
      some (rStmtsT (bodyCode (r1ComputeBody r)) (setRingRegs r pid r b)) :=
  rStmtsT_sound (by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl)

/-- Extract `(head.emission, tail.map emission)` from an `Option CutResult`. -/
def headsOfCut (a : Agent) (o : Option CutResult) : Option (Emission × List Emission) :=
  (o.bind (·.next)).map fun gk => (gk.1.head.emission a, gk.1.tail.map (·.emission a))

/-- The fixed emission group of stage `s` for ring consumer CTA `(r, pid)` (from the
reference launch state `default`). -/
def ringGroup (r pid : Nat) : RPC → Option (Emission × List Emission)
  | .ready => some (⟨ringAgent r pid, .wait (.word ⟨.global r, "ready", 0⟩) .eq 1 (.atomic .gpu .acquire), .noValue⟩, [])
  | .r0ComputePub => headsOfCut (ringAgent r pid) ((r0Tail r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) default))
  | .r0Fence => some (⟨ringAgent r pid, .fence (.shmem .release), .noValue⟩, [])
  | .r0Branch Bool.true => some (⟨ringAgent r pid, .bump ⟨.word ⟨.global (peerOf r), "symm_signal", peerOf r⟩, .set, 1, .shmem .release⟩, .noValue⟩, [])
  | .r0Branch Bool.false => some (⟨ringAgent r pid, .wait (.word ⟨.global r, "symm_signal", r⟩) .eq 1 (.shmem .acquire), .noValue⟩, [])
  | .r1Wait => some (⟨ringAgent r pid, .wait (.word ⟨.global r, "symm_signal", r⟩) .eq 1 (.shmem .acquire), .noValue⟩, [])
  | .r1PhaseArr => some (⟨ringAgent r pid, .bump ⟨.phase ⟨r, [pid]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩, [])
  | .r1PhaseWait => some (⟨ringAgent r pid, .wait (.phase ⟨r, [pid]⟩ 0) .ge 1 (.atomic .cta .acquire), .noValue⟩, [])
  | .r1ComputePub => headsOfCut (ringAgent r pid) (ringElectedBody.start.prepare (ringArgs r pid) (setRingRegs r pid r default))
  | .r1Fence => some (⟨ringAgent r pid, .fence (.shmem .release), .noValue⟩, [])
  | .r1Branch Bool.true => some (⟨ringAgent r pid, .bump ⟨.word ⟨.global (peerOf r), "symm_signal", r⟩, .set, 1, .shmem .release⟩, .noValue⟩, [])
  | .r1Branch Bool.false => none
  | .done => none
  | .stuck => none

/-- Exact events of the two `rs_counter` RMW groups (`r0ComputePub` and `r1ComputePub`). -/
theorem rmw_groups_event (r pid : Fin 2) :
    (ringGroup r pid .r0ComputePub).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (ringAgent r pid, .access .update ⟨.global r, "rs_counter", peerOf r⟩ (.atomic .sys .acqRel), []) ∧
    (ringGroup r pid .r1ComputePub).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (ringAgent r pid, .access .update ⟨.global r, "rs_counter", r⟩ (.atomic .sys .acqRel), []) := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Stage 0 (`ready`): `ringReady` prepares, enters, and emits the GPU-acquire `EQ 1` wait
on `ready[0]`, for any `b`. -/
theorem cut_ready (r pid : Fin 2) (b : BlockState) :
    ((ringCursor r pid .ready).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((ringCursor r pid .ready).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid .ready).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      ringGroup r pid .ready := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

theorem r0Cursor_prepare_full (r pid : Fin 2) (b : BlockState) :
    ((r0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
      (fun c => (c.evaluated.state, c.evaluated.code, c.next)) =
    ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map
      (fun c => (c.evaluated.state, bodyCode (r0ComputeBody r pid) ++ [restoreNpidStmt] ++ c.evaluated.code, c.next)) := by
  have hstep := r0Compute_step r pid b
  fin_cases r <;> fin_cases pid
  all_goals
    rewrite_ring_chunk hstep
    ring_kernel_rfl

theorem r1Cursor_prepare_full (r pid : Fin 2) (b : BlockState) :
    ((r1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
      (fun c => (c.evaluated.state, c.evaluated.code, c.next)) =
    (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map
      (fun c => (c.evaluated.state, bodyCode (r1ComputeBody r) ++ [restoreNpidStmt] ++ c.evaluated.code, c.next)) := by
  have hstep := r1Compute_step r pid b
  fin_cases r <;> fin_cases pid
  all_goals
    rewrite_ring_chunk hstep
    ring_kernel_rfl

private theorem r0Cursor_prepare_aux (r pid : Fin 2) (b : BlockState) :
    ((r0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map (fun c => (c.evaluated.state, c.next)) =
      ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map (fun c => (c.evaluated.state, c.next)) := by
  have h := congrArg (Option.map fun x => (x.1, x.2.2)) (r0Cursor_prepare_full r pid b)
  simpa [Option.map_map, Function.comp] using h

private theorem r1Cursor_prepare_aux (r pid : Fin 2) (b : BlockState) :
    ((r1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map (fun c => (c.evaluated.state, c.next)) =
      (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map (fun c => (c.evaluated.state, c.next)) := by
  have h := congrArg (Option.map fun x => (x.1, x.2.2)) (r1Cursor_prepare_full r pid b)
  simpa [Option.map_map, Function.comp] using h

/-- Stage 1 (`r0ComputePub`): `r0Cursor` runs `reduceTopkNoBiasBody` then `CounterRepair.ring`'s
`sys` `acq_rel` counter RMW on `rs_counter[peerOf r]`, for any `b`. -/
theorem cut_r0ComputePub (r pid : Fin 2) (b : BlockState) :
    ((ringCursor r pid .r0ComputePub).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((ringCursor r pid .r0ComputePub).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid .r0ComputePub).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      ringGroup r pid .r0ComputePub := by
  have heq := r0Cursor_prepare_aux r pid b
  have htail_some : ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).isSome = Bool.true := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  have htail_heads : headsOfCut (ringAgent r pid) ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)) =
      ringGroup r pid .r0ComputePub := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  obtain ⟨c2, hc2⟩ := Option.isSome_iff_exists.mp htail_some
  rw [hc2] at heq htail_heads
  obtain ⟨c1, hc1, hpair⟩ := Option.map_eq_some_iff.mp heq
  simp only [Prod.mk.injEq] at hpair
  refine ⟨by rw [ringCursor, hc1]; rfl, by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl, ?_⟩
  simp only [ringCursor, headsOfCut, hc1, Option.bind_some, hpair.2]
  simpa [headsOfCut] using htail_heads

/-- Stage 6 (`r1ComputePub`): `r1Cursor` runs `reduceTopkBiasBody` then `CounterRepair.ring`'s
`sys` `acq_rel` counter RMW on `rs_counter[r]`, for any `b`. -/
theorem cut_r1ComputePub (r pid : Fin 2) (b : BlockState) :
    ((ringCursor r pid .r1ComputePub).prepare (ringArgs r pid) (setRingRegs r pid r b)).isSome = Bool.true ∧
    ((ringCursor r pid .r1ComputePub).enter (setRingRegs r pid r b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid .r1ComputePub).prepare (ringArgs r pid) (setRingRegs r pid r b)) =
      ringGroup r pid .r1ComputePub := by
  have heq := r1Cursor_prepare_aux r pid b
  have htail_some : (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).isSome = Bool.true := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  have htail_heads : headsOfCut (ringAgent r pid) (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)) =
      ringGroup r pid .r1ComputePub := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  obtain ⟨c2, hc2⟩ := Option.isSome_iff_exists.mp htail_some
  rw [hc2] at heq htail_heads
  obtain ⟨c1, hc1, hpair⟩ := Option.map_eq_some_iff.mp heq
  simp only [Prod.mk.injEq] at hpair
  refine ⟨by rw [ringCursor, hc1]; rfl, by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl, ?_⟩
  simp only [ringCursor, headsOfCut, hc1, Option.bind_some, hpair.2]
  simpa [headsOfCut] using htail_heads

/-- Stage `r0Fence`: after round 0's counter RMW returns `1` (`last = true`), emits
`libshmem_device.fence()` as `(.fence (.shmem .release), [])` directly before `signal_op`. -/
theorem cut_r0Fence (r pid : Fin 2) (b : BlockState) :
    ((ringCursor r pid .r0Fence).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((ringCursor r pid .r0Fence).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid .r0Fence).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      ringGroup r pid .r0Fence := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Stage `r0Branch`: after round 0's counter RMW returns `0` (`false`, skips `if value == npid - 1:`
and directly enters `ringReceive`) or after `r0Fence` (`true`, emits `signal_op` to peer's `symm_signal[peerOf r]`). -/
theorem cut_r0Branch (r pid : Fin 2) (last : Bool) (b : BlockState) :
    ((ringCursor r pid (.r0Branch last)).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((ringCursor r pid (.r0Branch last)).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid (.r0Branch last)).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      ringGroup r pid (.r0Branch last) := by
  fin_cases r <;> fin_cases pid <;> cases last <;>
    exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Stage 3 (`r1Wait`): after round 0's last-arriver `signal_op`, updates `segment := r` and
emits `ringReceive`'s `signal_wait_until(r.symm_signal[r], EQ 1, .shmem .acquire)`. -/
theorem cut_r1Wait (r pid : Fin 2) (b : BlockState) :
    ((ringCursor r pid .r1Wait).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((ringCursor r pid .r1Wait).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid .r1Wait).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      ringGroup r pid .r1Wait := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Stages 4 & 5 (`r1PhaseArr`, `r1PhaseWait`): `ringReceive`'s `__syncthreads()` arrival and
wait on `.phase ⟨r, [pid]⟩ 0` (`moe_reduce_rs.py:688`), on any `BlockState`. -/
theorem cut_r1Phase (r pid : Fin 2) (b : BlockState) :
    (((ringCursor r pid .r1PhaseArr).prepare (ringArgs r pid) b).isSome = Bool.true ∧
     ((ringCursor r pid .r1PhaseArr).enter b).isSome = Bool.true ∧
     headsOfCut (ringAgent r pid) ((ringCursor r pid .r1PhaseArr).prepare (ringArgs r pid) b) =
       ringGroup r pid .r1PhaseArr) ∧
    (((ringCursor r pid .r1PhaseWait).prepare (ringArgs r pid) b).isSome = Bool.true ∧
     ((ringCursor r pid .r1PhaseWait).enter b).isSome = Bool.true ∧
     headsOfCut (ringAgent r pid) ((ringCursor r pid .r1PhaseWait).prepare (ringArgs r pid) b) =
       ringGroup r pid .r1PhaseWait) := by
  fin_cases r <;> fin_cases pid <;>
    exact ⟨⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩,
           ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩⟩

/-- Stage `r1Fence`: after round 1's counter RMW returns `1` (`last = true`), emits
`libshmem_device.fence()` as `(.fence (.shmem .release), [])` directly before `signal_op`. -/
theorem cut_r1Fence (r pid : Fin 2) (b : BlockState) :
    ((ringCursor r pid .r1Fence).prepare (ringArgs r pid) (setRingRegs r pid r b)).isSome = Bool.true ∧
    ((ringCursor r pid .r1Fence).enter (setRingRegs r pid r b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid .r1Fence).prepare (ringArgs r pid) (setRingRegs r pid r b)) =
      ringGroup r pid .r1Fence := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Stage `r1Branch`: after round 1's counter RMW returns `0` (`false`, finishes) or after `r1Fence`
(`true`, emits `signal_op` to peer's `symm_signal[r]`). -/
theorem cut_r1Branch (r pid : Fin 2) (last : Bool) (b : BlockState) :
    ((ringCursor r pid (.r1Branch last)).prepare (ringArgs r pid) (setRingRegs r pid r b)).isSome = Bool.true ∧
    ((ringCursor r pid (.r1Branch last)).enter (setRingRegs r pid r b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid (.r1Branch last)).prepare (ringArgs r pid) (setRingRegs r pid r b)) =
      ringGroup r pid (.r1Branch last) := by
  fin_cases r <;> fin_cases pid <;> cases last <;>
    exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Stage 8 (`done`): finishes cleanly on any `BlockState`. -/
theorem cut_done (r pid : Fin 2) (b : BlockState) :
    ((ringCursor r pid .done).prepare (ringArgs r pid) b).isSome = Bool.true ∧
    ((ringCursor r pid .done).enter b).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((ringCursor r pid .done).prepare (ringArgs r pid) b) =
      ringGroup r pid .done := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

/-! ### Value and idle-CTA theorems for `reduceTopkNoBiasBody` and `reduceTopkBiasBody` -/

/-- With `npid = 2` and `nblocks = 1`, `pid = 1` executes 0 iterations of `reduce_topk_non_tma_kernel`
and leaves memory untouched in both rounds. -/
theorem pid1_mem_unchanged (r : Fin 2) (b : BlockState) :
    (r0PostState r 1 b).mem = b.mem ∧ (r1PostState r 1 b).mem = b.mem := by
  fin_cases r <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Symbolic FP16 memory helper for `r0_store_eq` and `r1_store_eq`. -/
def symFp16Mem (a b c d s0 s1 : ℝ) : RegionName → Nat → MemCell
  | ⟨"input"⟩, 0 => .of .fp16 a
  | ⟨"input"⟩, 1 => .of .fp16 b
  | ⟨"input"⟩, 2 => .of .fp16 c
  | ⟨"input"⟩, 3 => .of .fp16 d
  | ⟨"symm"⟩, 0 => .of .fp16 s0
  | ⟨"symm"⟩, 1 => .of .fp16 s1
  | _, _ => .of .int 0

/-- FP16 cell read from memory `m` at region `n`, offset `i` (matches `tl.load`). -/
def ldMem (m : RegionName → Nat → MemCell) (n : RegionName) (i : Nat) : TileCarrier .fp16 :=
  ({ (default : BlockState) with mem := m }).readMemAs .fp16 n i

/-- General round-0 memory equality (`pid = 0`): on arbitrary `b`, `r0PostState` writes
the FP16 sum of local `input[2*peerOf r]` and `input[2*peerOf r + 1]` into peer's
`symm[peerOf r]` and leaves all other memory cells unchanged. -/
theorem r0_mem_eq (b : BlockState) :
    (r0PostState 0 0 b).mem =
      (b.writeMemTyped .fp16 (peerSymmView 0 0) 1
        (ldMem b.mem "input" 2 + ldMem b.mem "input" 3)).mem ∧
    (r0PostState 1 0 b).mem =
      (b.writeMemTyped .fp16 (peerSymmView 1 0) 0
        (ldMem b.mem "input" 0 + ldMem b.mem "input" 1)).mem :=
  ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- General round-1 memory equality (`pid = 0`): on arbitrary `b`, `r1PostState` writes
the FP16 sum of local `input[2*r] + input[2*r + 1]` plus peer-written `symm[r]` directly
into local `output[0]` and leaves all other memory cells unchanged. -/
theorem r1_mem_eq (b : BlockState) :
    (r1PostState 0 0 b).mem =
      (b.writeMemTyped .fp16 "output" 0
        ((ldMem b.mem "input" 0 + ldMem b.mem "input" 1) + ldMem b.mem "symm" 0)).mem ∧
    (r1PostState 1 0 b).mem =
      (b.writeMemTyped .fp16 "output" 0
        ((ldMem b.mem "input" 2 + ldMem b.mem "input" 3) + ldMem b.mem "symm" 1)).mem :=
  ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Round 0 (`reduceTopkNoBiasBody`, `pid = 0`) stores rank 0's `input[2] + input[3]` to
rank 1's `symm[1]`, and rank 1's `input[0] + input[1]` to rank 0's `symm[0]`. -/
theorem r0_store_eq (a b c d s0 s1 : ℝ) :
    (r0PostState 0 0 { (default : BlockState) with mem := symFp16Mem a b c d s0 s1 }).mem (peerSymmView 0 0) 1 =
      .of .fp16 (c + d) ∧
    (r0PostState 1 0 { (default : BlockState) with mem := symFp16Mem a b c d s0 s1 }).mem (peerSymmView 1 0) 0 =
      .of .fp16 (a + b) :=
  ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Round 1 (`reduceTopkBiasBody`, `pid = 0`) loads local `input` + peer-written `symm[r]`
as `bias_ptr` and stores the combined sum directly to local `output[0]`. -/
theorem r1_store_eq (a b c d s0 s1 : ℝ) :
    (r1PostState 0 0 { (default : BlockState) with mem := symFp16Mem a b c d s0 s1 }).mem "output" 0 =
      .of .fp16 ((a + b) + s0) ∧
    (r1PostState 1 0 { (default : BlockState) with mem := symFp16Mem a b c d s0 s1 }).mem "output" 0 =
      .of .fp16 ((c + d) + s1) :=
  ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

#axiomsClean rStmts_sound
#axiomsClean rmw_groups_event
#axiomsClean cut_ready
#axiomsClean cut_r0ComputePub
#axiomsClean cut_r0Fence
#axiomsClean cut_r0Branch
#axiomsClean cut_r1Wait
#axiomsClean cut_r1Phase
#axiomsClean cut_r1ComputePub
#axiomsClean cut_r1Fence
#axiomsClean cut_r1Branch
#axiomsClean cut_done
#axiomsClean pid1_mem_unchanged
#axiomsClean r0_store_eq
#axiomsClean r1_store_eq
#print_trust_assumptions cut_r0ComputePub
#print_trust_assumptions cut_r1ComputePub
#print_trust_assumptions r1_store_eq

end
end VeriTile.Bench.MoeReduceRS.RingConsumerCuts
