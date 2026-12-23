import bench.tilelang.k17_ag_gemm.References
import VeriTile.TileLang.DSL.NoncoherentCheck
import VeriTile.TileLang.DSL.Sync
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Dist.ScopeCheck
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Equiv.ChunkedMulti
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.FinCases

/-!
# K17 TileScale Counterpart (`#2683`): AST Audit, Swizzle Bijection, and S4 Consumer-Producer Contract

Dedicated, self-contained verification module for the K17 TileScale counterpart
(`gemm_kernel.main` and `gemm_kernel.main_persistent`, pinned at
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:48-157`).

Contents:
1. **Elaborated AST audit** directly on `References.mainProgram` and
   `References.mainPersistentProgram`: `.tileScale` mode, E-TS5 `noncoherentLoadsAccepted`,
   extracted `T.get_rank()`, `T.wait_eq(signal_buffer[owner_rank], 1)` (0 kwargs),
   conditional `T.sync_threads()` inside `if owner_rank != local_rank`, `T.Pipelined`
   GEMM loop, `T.copy` output store, and `main_persistent` pre-guard `group_size_m` (O4).
2. **Primitive lowerings** from extracted AST statements (`T.get_rank`, `Scale.Comm.lowerWait .eq`
   in default-aware and explicit modes, signed `TileLangSync.blockBarrier`), AST notes
   (omitted `scope`/`semantics` kwargs defaulting to `sys`/`acquire` at `sync.py:62-71`;
   conditional `T.sync_threads()` inside `if owner_rank != local_rank`, whose predicate
   mentions no thread index), and arithmetic checks for existing findings O3 and O4
   (`bench/tilelang/overlap/allgather_gemm/REPORT.md`, class `source-read defect`).
3. **Exact swizzle + cyclic rank-offset bijection** (`k17SwizzleEquiv` and
   `k17PersistentTileEquiv`) for arbitrary `num_pid_m ≥ 1`, `num_pid_n ≥ 1`,
   `group_size_m ≥ 1`, `pid_m_offset : Nat` (proved standalone, not composed with the S4 launch).
4. **S4 consumer-producer handoff** (with `reach := .global`) for arbitrary rank count
   `W = n + 2 ≥ 2`, aligned shard rows `m ≥ 1`, contraction depth `K ≥ 1`, and fixed `N = 1`
   (`B : RankTensor (n + 2) (TileIndex [K, 1])`), assuming a `sys`-release producer (as in
   `example_allgather_gemm_overlapped_fixed.py`, rather than upstream's host-signal producer O1),
   proving `DRF`, `Safe`, `Completes`, `ImplementsAll` against signed
   `VeriTile.Dist.allGatherGemm`, plus issued-wait guarantee, three negative controls
   (O3 straddle arithmetic paired with the `W = 2, m = 1, K = 2` dropped-wait launch control,
   weak/plain/relaxed/volatile/`.gpu` S5 scope failure, and dropped `T.wait_eq` S4 race +
   corruption), and a zero-binder non-vacuity witness.
-/

namespace VeriTile.Bench.TileScale.K17AGGemm.Proofs

open VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Dist.Frontend.TritonDist VeriTile.TileLang.Scale VeriTile.Equiv.ChunkedMulti
open VeriTile.Bench.TileScale.K17AGGemm.References

/-! ## 1. Elaborated AST Walking & Extraction -/

/-- Extract the `@T.prim_func` body statements of a factory `Program`. -/
def primFuncBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => pf.body
  | .direct f => f.body

mutual
/-- Collect every `Statement` recursively in pre-order (source order), structurally recursive. -/
def allStatements : Statement → List Statement
  | s@(.branch _ yes no) => s :: (allStatementsList yes ++ allStatementsList no)
  | s@(.loop _ _ _ body) | s@(.kernel _ _ body) | s@(.role _ body) | s@(.whileLoop _ body) =>
    s :: allStatementsList body
  | s => [s]

def allStatementsList : List Statement → List Statement
  | [] => []
  | s :: rest => allStatements s ++ allStatementsList rest
end

/-- All statements inside the `@T.prim_func` of `p` in source order. -/
def programStatements (p : Program) : List Statement :=
  allStatementsList (primFuncBody p)

/-- All `Statement.invoke callee args` matching `callee` in `p`. -/
def invokeCalls (p : Program) (callee : Lean.Name) : List Statement :=
  (programStatements p).filter fun
    | .invoke n _ => n == callee
    | _ => Bool.false

/-- All `Statement.assign (.variable dst) (.call callee args)` matching `callee` in `p`. -/
def callAssigns (p : Program) (callee : Lean.Name) : List Statement :=
  (programStatements p).filter fun
    | .assign (.variable _) (.call n _) => n == callee
    | _ => Bool.false

/-- All `if owner_rank != local_rank:` branches in `p`. -/
def ownerGuardBranches (p : Program) : List (List Statement) :=
  (programStatements p).filterMap fun
    | .branch (.binary .ne (.ident `owner_rank) (.ident `local_rank)) yes [] => some yes
    | _ => none

/-- All `T.Pipelined` loops in `p`. -/
def pipelinedLoops (p : Program) : List (List Argument × List Statement) :=
  (programStatements p).filterMap fun
    | .loop _ `T.Pipelined args body => some (args, body)
    | _ => none

/-- Check whether a statement assigns to variable `name`. -/
def isVarAssign (name : Lean.Name) : Statement → Bool
  | .assign (.variable n) _ => n == name
  | _ => Bool.false

/-- Check whether a statement is a `Statement.branch`. -/
def isBranch : Statement → Bool
  | .branch _ _ _ => Bool.true
  | _ => Bool.false

/-- Extract the body of `for w in T.serial(waves):` from `p`. -/
def serialWavesBody (p : Program) : List Statement :=
  match (programStatements p).findSome? fun
    | .loop [`w] `T.serial [.pos (.ident `waves)] body => some body
    | _ => none with
  | some body => body
  | none => []

/-- Exact expected `T.wait_eq(signal_buffer[owner_rank], 1)` AST node (0 kwargs). -/
def expectedWaitEqStmt : Statement :=
  .invoke `T.wait_eq
    [.pos (.index `signal_buffer [.atIndex (.ident `owner_rank)]), .pos (.integer 1)]

/-- Exact expected `T.sync_threads()` AST node (0 args). -/
def expectedSyncThreadsStmt : Statement :=
  .invoke `T.sync_threads []

/-- Exact expected `local_rank = T.get_rank()` AST node. -/
def expectedGetRankStmt : Statement :=
  .assign (.variable `local_rank) (.call `T.get_rank [])

/-- Exact expected `T.Pipelined` GEMM loop body. -/
def expectedPipelinedBody : List Statement :=
  [ .invoke `T.copy
      [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.ident `block_M)),
                        .atIndex (.binary .mul (.ident `k) (.ident `block_K))]),
       .pos (.ident `A_shared)],
    .invoke `T.copy
      [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.ident `block_K)),
                        .atIndex (.binary .mul (.ident `pid_n) (.ident `block_N))]),
       .pos (.ident `B_shared)],
    .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)] ]

/-- Exact expected trailing output copy statements (`C_local -> C_shared -> C[pid_m*block_M, pid_n*block_N]`). -/
def expectedOutputCopies : List Statement :=
  [ .invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)],
    .invoke `T.copy
      [.pos (.ident `C_shared),
       .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.ident `block_M)),
                        .atIndex (.binary .mul (.ident `pid_n) (.ident `block_N))])] ]

/-- Both elaborated quotations run in `.tileScale` mode and pass E-TS5
`noncoherentLoadsAccepted` with zero violations. -/
theorem k17_mode_and_noncoherent :
    mainProgram.mode = .tileScale ∧
    mainPersistentProgram.mode = .tileScale ∧
    mainProgram.noncoherentLoadsAccepted = Bool.true ∧
    mainPersistentProgram.noncoherentLoadsAccepted = Bool.true ∧
    mainProgram.noncoherentViolations = [] ∧
    mainPersistentProgram.noncoherentViolations = [] := by
  refine ⟨rfl, rfl, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- Elaborated AST audit of `References.mainProgram`: verifies `T.get_rank()`,
`T.wait_eq(signal_buffer[owner_rank], 1)` with omitted `scope`/`semantics` kwargs,
`T.sync_threads()` nested inside `if owner_rank != local_rank`, the 3-stage
`T.Pipelined` GEMM loop, and the trailing `T.copy` output stores. -/
theorem k17_main_ast_audit :
    callAssigns mainProgram `T.get_rank = [expectedGetRankStmt] ∧
    invokeCalls mainProgram `T.wait_eq = [expectedWaitEqStmt] ∧
    invokeCalls mainProgram `T.sync_threads = [expectedSyncThreadsStmt] ∧
    ownerGuardBranches mainProgram = [[expectedWaitEqStmt, expectedSyncThreadsStmt]] ∧
    pipelinedLoops mainProgram =
      [([.pos (.call `T.ceildiv [.pos (.ident `K), .pos (.ident `block_K)]),
         .keyword `num_stages (.integer 3)],
        expectedPipelinedBody)] ∧
    (invokeCalls mainProgram `T.copy).drop 2 = expectedOutputCopies := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Elaborated AST audit of `References.mainPersistentProgram`: verifies the same
extracted constructs plus Finding O4 (`group_size_m`, `pid_m_`, and `pid_n_` are
computed before the bounds guard `if pid_n_ * block_N < ...`). -/
theorem k17_persistent_ast_audit :
    callAssigns mainPersistentProgram `T.get_rank = [expectedGetRankStmt] ∧
    invokeCalls mainPersistentProgram `T.wait_eq = [expectedWaitEqStmt] ∧
    invokeCalls mainPersistentProgram `T.sync_threads = [expectedSyncThreadsStmt] ∧
    ownerGuardBranches mainPersistentProgram = [[expectedWaitEqStmt, expectedSyncThreadsStmt]] ∧
    pipelinedLoops mainPersistentProgram =
      [([.pos (.call `T.ceildiv [.pos (.ident `K), .pos (.ident `block_K)]),
         .keyword `num_stages (.integer 3)],
        expectedPipelinedBody)] ∧
    (invokeCalls mainPersistentProgram `T.copy).drop 2 = expectedOutputCopies ∧
    (serialWavesBody mainPersistentProgram).findIdx (isVarAssign `group_size_m) <
      (serialWavesBody mainPersistentProgram).findIdx isBranch ∧
    (serialWavesBody mainPersistentProgram).findIdx (isVarAssign `pid_m_) <
      (serialWavesBody mainPersistentProgram).findIdx isBranch ∧
    (serialWavesBody mainPersistentProgram).findIdx (isVarAssign `pid_n_) <
      (serialWavesBody mainPersistentProgram).findIdx isBranch := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩ <;> decide

/-! ## 2. Primitive Lowering from Extracted AST Statements & Existing O3/O4 Arithmetic Checks -/

/-- Keyword string extractor on TileLang AST arguments. -/
def findKwString (args : List Argument) (key : Lean.Name) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

/-- Count keyword arguments on an extracted `Statement.invoke`. -/
def invokeKwCount : Statement → Nat
  | .invoke _ args => (args.filter fun | .keyword _ _ => Bool.true | _ => Bool.false).length
  | _ => 0

/-- Lower an extracted `T.get_rank()` assignment statement to its S2 primitive instance. -/
def lowerExtractedGetRank (s : Statement) (x : Args) : Option Instance :=
  match s with
  | .assign _ (.call `T.get_rank []) => Rows.TileScale.«get_rank».instantiate x
  | _ => none

/-- Lower an extracted `T.wait_eq(addr, val, ...)` statement via `Scale.Comm.lowerWait .eq`.
When `useDefaults = Bool.true`, omitted `scope`/`semantics` kwargs use the pinned `71e71457`
`sync.py:62-71` defaults (`"sys"`, `"acquire"`). When `useDefaults = Bool.false`, both
kwargs must be explicitly present in the AST. -/
def lowerExtractedWaitEq (useDefaults : Bool) (s : Statement) (x : Args) : Option Instance :=
  match s with
  | .invoke `T.wait_eq args =>
    let pos : List Value := args.filterMap fun | .pos v => some v | _ => none
    match pos with
    | [_, .integer val] =>
      let scope? := findKwString args `scope <|> if useDefaults then some "sys" else none
      let sem? := findKwString args `semantics <|> if useDefaults then some "acquire" else none
      match scope?, sem? with
      | some sc, some sm => Comm.lowerWait .eq sc sm { x with value := val }
      | _, _ => none
    | _ => none
  | _ => none

/-- Lower an extracted `T.sync_threads()` statement via `Statement.syncOp` and signed
`TileLangSync.blockBarrier`. -/
def lowerExtractedSyncThreads (s : Statement) (x : TileLangSync.Args) : Option Instance :=
  match s.syncOp with
  | .ok .blockBarrier => TileLangSync.blockBarrier x
  | _ => none

/-- Extracted `local_rank = T.get_rank()` from both `mainProgram` and
`mainPersistentProgram` lowers to zero events and equals `Rows.DL.«rank»`. -/
theorem k17_getRank_lower (x : Args) :
    (∀ s ∈ callAssigns mainProgram `T.get_rank,
      lowerExtractedGetRank s x = some (.events []) ∧
      lowerExtractedGetRank s x = Rows.DL.«rank».instantiate x) ∧
    (∀ s ∈ callAssigns mainPersistentProgram `T.get_rank,
      lowerExtractedGetRank s x = some (.events []) ∧
      lowerExtractedGetRank s x = Rows.DL.«rank».instantiate x) := by
  have hr := Comm.get_rank_eq_dl x
  refine ⟨?_, ?_⟩
  · intro s hs
    have hEq : s = expectedGetRankStmt := by simpa [k17_main_ast_audit.1] using hs
    subst hEq
    exact ⟨hr.1.trans hr.2, hr.1⟩
  · intro s hs
    have hEq : s = expectedGetRankStmt := by simpa [k17_persistent_ast_audit.1] using hs
    subst hEq
    exact ⟨hr.1.trans hr.2, hr.1⟩

/-- Extracted `T.wait_eq(signal_buffer[owner_rank], 1)` from both `mainProgram` and
`mainPersistentProgram` omits `scope`/`semantics` kwargs (strict explicit-kwarg mode
returns `none`), while default-aware `71e71457` lowering (`"sys"`, `"acquire"`) matches
explicit `Comm.lowerWait .eq "sys" "acquire"` and signed `DL.Wait.mk`. -/
theorem k17_waitEq_lower (x : Args) (p : Addr) :
    let x' := { x with word := p, value := 1 }
    (∀ s ∈ invokeCalls mainProgram `T.wait_eq ++ invokeCalls mainPersistentProgram `T.wait_eq,
      invokeKwCount s = 0 ∧
      lowerExtractedWaitEq Bool.false s x' = none ∧
      lowerExtractedWaitEq Bool.true s x' =
        some (.events [.wait (.word p) .eq 1 (.atomic .sys .acquire)]) ∧
      lowerExtractedWaitEq Bool.true s x' = Comm.lowerWait .eq "sys" "acquire" x' ∧
      lowerExtractedWaitEq Bool.true s x' =
        some (.events [(DL.Wait.mk p 1 1 .sys .acquire).event .eq 0])) := by
  intro x' s hs
  have hmem : s = expectedWaitEqStmt := by
    have h1 := k17_main_ast_audit.2.1
    have h2 := k17_persistent_ast_audit.2.1
    simp [h1, h2] at hs
    exact hs
  subst hmem
  have hm : Comm.waitMode "sys" "acquire" = some (.atomic .sys .acquire) := rfl
  have hlow := Comm.lowerWait_eq hm .eq x'
  have hdl := (Comm.wait_eq_dl (rel := .eq) (reading := .eq) rfl hm x').1
  refine ⟨rfl, rfl, ?_, rfl, ?_⟩
  · simpa [lowerExtractedWaitEq, findKwString, expectedWaitEqStmt, x'] using hlow
  · simpa [lowerExtractedWaitEq, findKwString, expectedWaitEqStmt, x'] using hdl

/-- Extracted `T.sync_threads()` from both `mainProgram` and `mainPersistentProgram`
parses as `SyncOp.blockBarrier` and lowers via signed `TileLangSync.blockBarrier` to a
CTA-scoped release/acquire phase barrier. -/
theorem k17_syncThreads_lower (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch) (ht : 0 < x.threads)
    (hw : x.warps = (x.threads + 31) / 32) :
    ∀ s ∈ invokeCalls mainProgram `T.sync_threads ++ invokeCalls mainPersistentProgram `T.sync_threads,
      s.syncOp = .ok .blockBarrier ∧
      lowerExtractedSyncThreads s x = some (.barrier
        (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
          (.atomic .cta .acquire)) Bool.false) := by
  intro s hs
  have hmem : s = expectedSyncThreadsStmt := by
    have h1 := k17_main_ast_audit.2.2.1
    have h2 := k17_persistent_ast_audit.2.2.1
    simp [h1, h2] at hs
    exact hs
  subst hmem
  refine ⟨rfl, ?_⟩
  simpa [lowerExtractedSyncThreads, expectedSyncThreadsStmt, Statement.syncOp] using
    TileLangSync.blockBarrier_eq x hi he ht hw

/-- Single-owner expression from `gemm_kernel.{main,main_persistent}` lines 101 and 146:
`owner_rank = pid_m * block_M // M_per_rank`. -/
def k17OwnerRank (pidM blockM mPerRank : Nat) : Nat :=
  (pidM * blockM) / mPerRank

/-- Alignment justification for K17's single-owner check: when `blockM ∣ mPerRank`
(with `0 < blockM` and `0 < mPerRank`), every row `row` in tile `pidM` has the exact
same owner rank `k17OwnerRank pidM blockM mPerRank`. -/
theorem k17_aligned_single_owner {blockM mPerRank pidM row : Nat}
    (hb : 0 < blockM) (hdvd : blockM ∣ mPerRank)
    (hlo : pidM * blockM ≤ row) (hhi : row < (pidM + 1) * blockM) :
    row / mPerRank = k17OwnerRank pidM blockM mPerRank := by
  obtain ⟨t, ht⟩ := hdvd
  cases t with
  | zero =>
    simp [k17OwnerRank, ht]
  | succ t =>
    set q := pidM / (t + 1)
    set r := pidM % (t + 1)
    have hr : r < t + 1 := Nat.mod_lt pidM (Nat.succ_pos t)
    have hpid : pidM = (t + 1) * q + r := (Nat.div_add_mod pidM (t + 1)).symm
    have hbase : pidM * blockM = q * mPerRank + r * blockM := by
      rw [hpid, ht, Nat.add_mul]
      ring
    have hrmul : (r + 1) * blockM ≤ mPerRank := by
      rw [ht, Nat.mul_comm blockM (t + 1)]
      exact Nat.mul_le_mul_right blockM hr
    have h1 : q * mPerRank ≤ pidM * blockM := by omega
    have h2 : pidM * blockM < (q + 1) * mPerRank := by
      have : r * blockM < mPerRank := by
        calc r * blockM < (r + 1) * blockM := by nlinarith
          _ ≤ mPerRank := hrmul
      rw [hbase]; nlinarith
    have h3 : q * mPerRank ≤ row := by omega
    have h4 : row < (q + 1) * mPerRank := by
      have : (pidM + 1) * blockM = q * mPerRank + (r + 1) * blockM := by
        rw [Nat.add_mul, one_mul, hbase, Nat.add_mul, one_mul]; omega
      nlinarith
    have hmpos : 0 < mPerRank := by rw [ht]; exact Nat.mul_pos hb (Nat.succ_pos t)
    have hleft : row / mPerRank = q := by
      apply Nat.le_antisymm
      · exact Nat.lt_succ_iff.mp ((Nat.div_lt_iff_lt_mul hmpos).mpr (by linarith))
      · exact (Nat.le_div_iff_mul_le hmpos).mpr h3
    have hright : (pidM * blockM) / mPerRank = q := by
      apply Nat.le_antisymm
      · exact Nat.lt_succ_iff.mp ((Nat.div_lt_iff_lt_mul hmpos).mpr (by linarith))
      · exact (Nat.le_div_iff_mul_le hmpos).mpr h1
    exact hleft.trans hright.symm

/-- Finding O3 (unaligned straddling tile): at `M = 258, num_local_rank = 2, M_per_rank = 129,
block_M = 128`, tile `pid_m = 1` covers rows `[128, 255]`, where row `128` belongs to rank `0`
and row `129` belongs to rank `1`. K17 computes `owner_rank = 0 = local_rank` on rank `0`,
omitting `T.wait_eq(signal_buffer[1], 1)`. -/
theorem k17_finding_o3_unaligned_straddle :
    let mPerRank := 129
    let blockM := 128
    let pidM := 1
    k17OwnerRank pidM blockM mPerRank = 0 ∧
    (pidM * blockM) / mPerRank = 0 ∧
    (pidM * blockM + 1) / mPerRank = 1 ∧
    pidM * blockM + 1 < (pidM + 1) * blockM := by
  decide

/-- Pre-guard `group_size_m` expression from `main_persistent` (lines 128–133). -/
def k17PersistentGroupSizeM (tileId numPidM numPidN groupSizeM : Nat) : Int :=
  let numPidInGroup := groupSizeM * numPidN
  let groupId := tileId / numPidInGroup
  let firstPidM := groupId * groupSizeM
  min ((numPidM : Int) - (firstPidM : Int)) (groupSizeM : Int)

/-- Finding O4 (unguarded `group_size_m = 0` in `main_persistent`): at `num_pid_m = 8,
num_pid_n = 2, GROUP_SIZE_M = 8` (`total_tiles = 16`), idle CTA `tile_id = 16` computes
`group_size_m = 0` before the bounds guard on line 144. -/
theorem k17_finding_o4_persistent_zero_divisor :
    k17PersistentGroupSizeM 16 8 2 8 = 0 ∧ ¬ (16 < 8 * 2) := by
  decide

/-! ## 3. Exact Swizzle + Cyclic Rank-Offset Bijection -/

/-- Grouped 2D swizzle `(pid_m_, pid_n_)` from `gemm_kernel.py:86-91`. -/
def k17SwizzleRaw (numPidM numPidN groupSizeM bid : Nat) : Nat × Nat :=
  let numPidInGroup := groupSizeM * numPidN
  let groupId := bid / numPidInGroup
  let firstPidM := groupId * groupSizeM
  let gs := min (numPidM - firstPidM) groupSizeM
  let rem := bid % numPidInGroup
  (firstPidM + rem % gs, rem / gs)

/-- Inverse of `k17SwizzleRaw`: recovers `bid` from `(pid_m_, pid_n_)`. -/
def k17UnswizzleRaw (numPidM numPidN groupSizeM m' n' : Nat) : Nat :=
  let groupId := m' / groupSizeM
  let firstPidM := groupId * groupSizeM
  let gs := min (numPidM - firstPidM) groupSizeM
  groupId * (groupSizeM * numPidN) + n' * gs + (m' - firstPidM)

/-- Full K17 tile coordinate map including the cyclic rank-offset rotation
`pid_m = (pid_m_ + pid_m_offset) % num_pid_m`, `pid_n = pid_n_` (`gemm_kernel.py:97-98`). -/
def k17Swizzle (numPidM numPidN groupSizeM pidMOffset bid : Nat) : Nat × Nat :=
  let (m', n') := k17SwizzleRaw numPidM numPidN groupSizeM bid
  ((m' + pidMOffset) % numPidM, n')

/-- Inverse of `k17Swizzle`: unrotates `pid_m` modulo `num_pid_m`, then unswizzles. -/
def k17Unswizzle (numPidM numPidN groupSizeM pidMOffset m n : Nat) : Nat :=
  let m' := (m + (numPidM - pidMOffset % numPidM)) % numPidM
  k17UnswizzleRaw numPidM numPidN groupSizeM m' n

private theorem k17SwizzleRaw_bounds {numPidM numPidN groupSizeM bid : Nat}
    (_hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM)
    (hbid : bid < numPidM * numPidN) :
    (k17SwizzleRaw numPidM numPidN groupSizeM bid).1 < numPidM ∧
    (k17SwizzleRaw numPidM numPidN groupSizeM bid).2 < numPidN := by
  dsimp only [k17SwizzleRaw]
  set numPidInGroup := groupSizeM * numPidN
  set groupId := bid / numPidInGroup
  set firstPidM := groupId * groupSizeM
  set gs := min (numPidM - firstPidM) groupSizeM
  set rem := bid % numPidInGroup
  have hGPN : 0 < numPidInGroup := Nat.mul_pos hG hN
  have hdiv : groupId * numPidInGroup + rem = bid := by
    have h := Nat.div_add_mod bid numPidInGroup
    rw [Nat.mul_comm] at h
    exact h
  have hfirst_mul : firstPidM * numPidN = groupId * numPidInGroup := by
    simp only [firstPidM, numPidInGroup]; ring
  have hfirst_lt : firstPidM < numPidM := by
    have : firstPidM * numPidN < numPidM * numPidN := by omega
    exact Nat.lt_of_mul_lt_mul_right this
  have hgs_pos : 0 < gs := by
    simp only [gs, lt_min_iff]
    exact ⟨Nat.sub_pos_of_lt hfirst_lt, hG⟩
  have hrem_lt_gs : rem < gs * numPidN := by
    by_cases hle : groupSizeM ≤ numPidM - firstPidM
    · have hgs_eq : gs = groupSizeM := Nat.min_eq_right hle
      rw [hgs_eq]
      exact Nat.mod_lt bid hGPN
    · have hgs_eq : gs = numPidM - firstPidM := Nat.min_eq_left (Nat.le_of_not_ge hle)
      rw [hgs_eq, Nat.sub_mul]
      omega
  refine ⟨?_, ?_⟩
  · have : rem % gs < gs := Nat.mod_lt rem hgs_pos
    have : gs ≤ numPidM - firstPidM := Nat.min_le_left _ _
    omega
  · exact (Nat.div_lt_iff_lt_mul hgs_pos).mpr (by rwa [Nat.mul_comm])

private theorem k17UnswizzleRaw_lt {numPidM numPidN groupSizeM m' n' : Nat}
    (hG : 0 < groupSizeM) (hm : m' < numPidM) (hn : n' < numPidN) :
    k17UnswizzleRaw numPidM numPidN groupSizeM m' n' < numPidM * numPidN := by
  dsimp only [k17UnswizzleRaw]
  set groupId := m' / groupSizeM
  set firstPidM := groupId * groupSizeM
  set gs := min (numPidM - firstPidM) groupSizeM
  have hdm : firstPidM + m' % groupSizeM = m' := by
    have h := Nat.div_add_mod m' groupSizeM
    rw [Nat.mul_comm] at h
    exact h
  have hmod : m' - firstPidM = m' % groupSizeM := by omega
  have hfirst_le : firstPidM ≤ m' := by omega
  have hdiff_lt_gs : m' - firstPidM < gs := by
    simp only [gs, lt_min_iff]
    exact ⟨by omega, by rw [hmod]; exact Nat.mod_lt m' hG⟩
  have hinner : n' * gs + (m' - firstPidM) < numPidN * gs := by
    have h1 : (n' + 1) * gs ≤ numPidN * gs := Nat.mul_le_mul_right gs hn
    have h2 : (n' + 1) * gs = n' * gs + gs := by ring
    omega
  have hfg : firstPidM + gs ≤ numPidM := by
    have : gs ≤ numPidM - firstPidM := Nat.min_le_left _ _
    omega
  have hmul : groupId * (groupSizeM * numPidN) = firstPidM * numPidN := by
    simp only [firstPidM]; ring
  calc groupId * (groupSizeM * numPidN) + n' * gs + (m' - firstPidM)
      = firstPidM * numPidN + (n' * gs + (m' - firstPidM)) := by omega
    _ < firstPidM * numPidN + numPidN * gs := Nat.add_lt_add_left hinner _
    _ = (firstPidM + gs) * numPidN := by ring
    _ ≤ numPidM * numPidN := Nat.mul_le_mul_right numPidN hfg

private theorem k17UnswizzleRaw_swizzleRaw {numPidM numPidN groupSizeM bid : Nat}
    (hN : 0 < numPidN) (hG : 0 < groupSizeM) (hbid : bid < numPidM * numPidN) :
    k17UnswizzleRaw numPidM numPidN groupSizeM
      (k17SwizzleRaw numPidM numPidN groupSizeM bid).1
      (k17SwizzleRaw numPidM numPidN groupSizeM bid).2 = bid := by
  dsimp only [k17SwizzleRaw, k17UnswizzleRaw]
  set numPidInGroup := groupSizeM * numPidN
  set groupId := bid / numPidInGroup
  set firstPidM := groupId * groupSizeM
  set gs := min (numPidM - firstPidM) groupSizeM
  set rem := bid % numPidInGroup
  have hGPN : 0 < numPidInGroup := Nat.mul_pos hG hN
  have hdiv : groupId * numPidInGroup + rem = bid := by
    have h := Nat.div_add_mod bid numPidInGroup
    rw [Nat.mul_comm] at h
    exact h
  have hfirst_mul : firstPidM * numPidN = groupId * numPidInGroup := by
    simp only [firstPidM, numPidInGroup]; ring
  have hfirst_lt : firstPidM < numPidM := by
    have : firstPidM * numPidN < numPidM * numPidN := by omega
    exact Nat.lt_of_mul_lt_mul_right this
  have hgs_pos : 0 < gs := by
    simp only [gs, lt_min_iff]
    exact ⟨Nat.sub_pos_of_lt hfirst_lt, hG⟩
  have hrem_mod_lt_G : rem % gs < groupSizeM :=
    lt_of_lt_of_le (Nat.mod_lt rem hgs_pos) (Nat.min_le_right _ _)
  have hgid_eq : (firstPidM + rem % gs) / groupSizeM = groupId := by
    rw [show firstPidM = groupSizeM * groupId from Nat.mul_comm _ _,
        Nat.mul_add_div hG, Nat.div_eq_of_lt hrem_mod_lt_G, Nat.add_zero]
  rw [hgid_eq]
  have hsub : firstPidM + rem % gs - firstPidM = rem % gs := Nat.add_sub_cancel_left _ _
  rw [show groupId * groupSizeM = firstPidM from rfl, hsub]
  have hrem_eq : rem / gs * gs + rem % gs = rem := by
    have h := Nat.div_add_mod rem gs
    rw [Nat.mul_comm] at h
    exact h
  rw [Nat.add_assoc, hrem_eq]
  exact hdiv

private theorem k17SwizzleRaw_unswizzleRaw {numPidM numPidN groupSizeM m' n' : Nat}
    (hN : 0 < numPidN) (hG : 0 < groupSizeM) (hm : m' < numPidM) (hn : n' < numPidN) :
    k17SwizzleRaw numPidM numPidN groupSizeM
      (k17UnswizzleRaw numPidM numPidN groupSizeM m' n') = (m', n') := by
  dsimp only [k17SwizzleRaw, k17UnswizzleRaw]
  set numPidInGroup := groupSizeM * numPidN
  set groupId := m' / groupSizeM
  set firstPidM := groupId * groupSizeM
  set gs := min (numPidM - firstPidM) groupSizeM
  have hGPN : 0 < numPidInGroup := Nat.mul_pos hG hN
  have hdm : firstPidM + m' % groupSizeM = m' := by
    have h := Nat.div_add_mod m' groupSizeM
    rw [Nat.mul_comm] at h
    exact h
  have hfirst_le : firstPidM ≤ m' := by omega
  have hmod : m' - firstPidM = m' % groupSizeM := by omega
  have hgs_pos : 0 < gs := by
    simp only [gs, lt_min_iff]
    exact ⟨by omega, hG⟩
  have hdiff_lt_gs : m' - firstPidM < gs := by
    simp only [gs, lt_min_iff]
    exact ⟨by omega, by rw [hmod]; exact Nat.mod_lt m' hG⟩
  have hinner_lt : n' * gs + (m' - firstPidM) < numPidInGroup := by
    have hgs_le_G : gs ≤ groupSizeM := Nat.min_le_right _ _
    have h1 : (n' + 1) * gs ≤ numPidN * gs := Nat.mul_le_mul_right gs hn
    have h2 : numPidN * gs ≤ numPidN * groupSizeM := Nat.mul_le_mul_left numPidN hgs_le_G
    have h3 : (n' + 1) * gs = n' * gs + gs := by ring
    have h4 : numPidN * groupSizeM = numPidInGroup := Nat.mul_comm _ _
    omega
  have hbid_div :
      (groupId * numPidInGroup + n' * gs + (m' - firstPidM)) / numPidInGroup = groupId := by
    rw [Nat.add_assoc, show groupId * numPidInGroup = numPidInGroup * groupId from Nat.mul_comm _ _,
        Nat.mul_add_div hGPN, Nat.div_eq_of_lt hinner_lt, Nat.add_zero]
  have hbid_mod :
      (groupId * numPidInGroup + n' * gs + (m' - firstPidM)) % numPidInGroup =
        n' * gs + (m' - firstPidM) := by
    rw [Nat.add_assoc, show groupId * numPidInGroup = numPidInGroup * groupId from Nat.mul_comm _ _,
        Nat.mul_add_mod, Nat.mod_eq_of_lt hinner_lt]
  rw [hbid_div, hbid_mod]
  have hm_eq : (n' * gs + (m' - firstPidM)) % gs = m' - firstPidM := by
    rw [show n' * gs = gs * n' from Nat.mul_comm _ _, Nat.mul_add_mod,
        Nat.mod_eq_of_lt hdiff_lt_gs]
  have hn_eq : (n' * gs + (m' - firstPidM)) / gs = n' := by
    rw [show n' * gs = gs * n' from Nat.mul_comm _ _, Nat.mul_add_div hgs_pos,
        Nat.div_eq_of_lt hdiff_lt_gs, Nat.add_zero]
  rw [hm_eq, hn_eq]
  exact Prod.ext (Nat.add_sub_of_le hfirst_le) rfl

private theorem rot_unrot {M off x : Nat} (hx : x < M) :
    ((x + off) % M + (M - off % M)) % M = x := by
  have hM : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le x) hx
  have hoff : off % M < M := Nat.mod_lt off hM
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h1 : (x + off + (M - off % M)) % M = (x + (off % M + (M - off % M))) % M := by
    rw [Nat.add_assoc, Nat.add_mod x, Nat.add_mod off,
        Nat.add_mod x (off % M + (M - off % M)), Nat.add_mod (off % M)]
    simp
  rw [h1, Nat.add_sub_of_le (Nat.le_of_lt hoff), Nat.add_mod_right, Nat.mod_eq_of_lt hx]

private theorem unrot_rot {M off x : Nat} (hx : x < M) :
    ((x + (M - off % M)) % M + off) % M = x := by
  have hM : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le x) hx
  have hoff : off % M < M := Nat.mod_lt off hM
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h1 : (x + (M - off % M) + off) % M = (x + ((M - off % M) + off % M)) % M := by
    rw [Nat.add_assoc, Nat.add_mod x, Nat.add_mod (M - off % M) off,
        Nat.add_mod x ((M - off % M) + off % M), Nat.add_mod (M - off % M) (off % M)]
    simp
  rw [h1, Nat.sub_add_cancel (Nat.le_of_lt hoff), Nat.add_mod_right, Nat.mod_eq_of_lt hx]

/-- Exact bijection between CTA indices `Fin (numPidM * numPidN)` and output tiles
`Fin numPidM × Fin numPidN` under K17's grouped swizzle + cyclic rank-offset rotation
(`gemm_kernel.py:86-98`), for arbitrary `numPidM ≥ 1`, `numPidN ≥ 1`, `groupSizeM ≥ 1`,
and `pidMOffset : Nat`. -/
def k17SwizzleEquiv (numPidM numPidN groupSizeM pidMOffset : Nat)
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM) :
    Fin (numPidM * numPidN) ≃ Fin numPidM × Fin numPidN where
  toFun bid :=
    let p := k17Swizzle numPidM numPidN groupSizeM pidMOffset bid.val
    (⟨p.1, Nat.mod_lt _ hM⟩,
     ⟨p.2, (k17SwizzleRaw_bounds hM hN hG bid.isLt).2⟩)
  invFun mn :=
    ⟨k17Unswizzle numPidM numPidN groupSizeM pidMOffset mn.1.val mn.2.val,
     k17UnswizzleRaw_lt hG (Nat.mod_lt _ hM) mn.2.isLt⟩
  left_inv bid := by
    ext
    dsimp only [k17Swizzle, k17Unswizzle]
    have hbounds := k17SwizzleRaw_bounds hM hN hG bid.isLt
    rw [rot_unrot hbounds.1]
    exact k17UnswizzleRaw_swizzleRaw hN hG bid.isLt
  right_inv mn := by
    rcases mn with ⟨⟨m, hm⟩, ⟨n, hn⟩⟩
    have hraw := k17SwizzleRaw_unswizzleRaw hN hG (Nat.mod_lt (m + (numPidM - pidMOffset % numPidM)) hM) hn
    ext
    · dsimp only [k17Swizzle, k17Unswizzle]
      rw [hraw]
      exact unrot_rot hm
    · dsimp only [k17Swizzle, k17Unswizzle]
      rw [hraw]

/-- Every output tile `(m, n) ∈ Fin numPidM × Fin numPidN` is computed by a unique CTA
`bid ∈ Fin (numPidM * numPidN)` (bijection: zero collisions, zero omissions). -/
theorem k17Swizzle_bijective (numPidM numPidN groupSizeM pidMOffset : Nat)
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM) :
    Function.Bijective (k17SwizzleEquiv numPidM numPidN groupSizeM pidMOffset hM hN hG) :=
  (k17SwizzleEquiv numPidM numPidN groupSizeM pidMOffset hM hN hG).bijective

/-- Persistent wave-CTA bijection (`gemm_kernel.main_persistent`, lines 126–142):
with `waves = (total + smNum - 1) / smNum` and `0 < smNum`, active pairs
`{(bid, w) : Fin smNum × Fin waves // bid + w * smNum < total}` biject onto
`Fin total`, and therefore via `k17SwizzleEquiv` onto `Fin numPidM × Fin numPidN`. -/
def k17PersistentTileEquiv (numPidM numPidN groupSizeM pidMOffset smNum : Nat)
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM) (hSM : 0 < smNum) :
    { p : Fin smNum × Fin ((numPidM * numPidN + smNum - 1) / smNum) //
        p.1.val + p.2.val * smNum < numPidM * numPidN } ≃ Fin numPidM × Fin numPidN :=
  let total := numPidM * numPidN
  let waves := (total + smNum - 1) / smNum
  let waveEquiv : { p : Fin smNum × Fin waves // p.1.val + p.2.val * smNum < total } ≃ Fin total :=
    { toFun := fun x => ⟨x.1.1.val + x.1.2.val * smNum, x.2⟩
      invFun := fun tid =>
        ⟨(⟨tid.val % smNum, Nat.mod_lt _ hSM⟩,
          ⟨tid.val / smNum, by
            have h1 : tid.val + 1 ≤ total := tid.isLt
            have h2 : (tid.val / smNum + 1) * smNum ≤ tid.val + smNum := by
              have hdm := Nat.div_add_mod tid.val smNum
              rw [Nat.mul_comm smNum] at hdm
              rw [Nat.add_mul, one_mul]
              omega
            have h3 : (tid.val / smNum + 1) * smNum ≤ total + smNum - 1 := by omega
            have h4 : tid.val / smNum + 1 ≤ (total + smNum - 1) / smNum :=
              (Nat.le_div_iff_mul_le hSM).mpr h3
            omega⟩),
         by
          dsimp only
          rw [Nat.add_comm, Nat.mul_comm, Nat.div_add_mod]
          exact tid.isLt⟩
      left_inv := fun ⟨⟨⟨b, hb⟩, ⟨w, hw⟩⟩, hlt⟩ => by
        apply Subtype.ext
        apply Prod.ext
        · ext
          dsimp only
          rw [Nat.add_comm, show w * smNum = smNum * w from Nat.mul_comm _ _,
              Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
        · ext
          dsimp only
          rw [Nat.add_comm, show w * smNum = smNum * w from Nat.mul_comm _ _,
              Nat.mul_add_div hSM, Nat.div_eq_of_lt hb, Nat.add_zero]
      right_inv := fun ⟨tid, hlt⟩ => by
        ext
        dsimp only
        have := Nat.div_add_mod tid smNum
        have : tid / smNum * smNum = smNum * (tid / smNum) := Nat.mul_comm _ _
        omega }
  waveEquiv.trans (k17SwizzleEquiv numPidM numPidN groupSizeM pidMOffset hM hN hG)

theorem k17PersistentTile_bijective (numPidM numPidN groupSizeM pidMOffset smNum : Nat)
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM) (hSM : 0 < smNum) :
    Function.Bijective
      (k17PersistentTileEquiv numPidM numPidN groupSizeM pidMOffset smNum hM hN hG hSM) :=
  (k17PersistentTileEquiv numPidM numPidN groupSizeM pidMOffset smNum hM hN hG hSM).bijective

/-! ## 4. S4 Consumer-Producer Handoff (`reach := .global`) & Negative Controls -/

section S4Handoff

noncomputable section

/-- Canonical cell store for the standalone K17 launch environment. -/
def k17CellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

/-- Standalone K17 ambient launch environment with `reach := .global`. -/
def k17Env : Launch Unit where
  program a := ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start _ := none
  symm reg := reg == ⟨"ag_buffer"⟩ || reg == ⟨"signal_buffer"⟩
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := k17CellWrites

/-- Physical global addresses for rank `rank` (row shard height `m`, contraction depth `K`). -/
def k17AgAddr (rank m K owner row k : Nat) : Addr :=
  ⟨.global rank, ⟨"ag_buffer"⟩, (owner * m + row) * K + k⟩

def k17BAddr (rank k : Nat) : Addr :=
  ⟨.global rank, ⟨"B"⟩, k⟩

def k17SigAddr (rank owner : Nat) : Addr :=
  ⟨.global rank, ⟨"signal_buffer"⟩, owner⟩

def k17CAddr (rank m owner row : Nat) : Addr :=
  ⟨.global rank, ⟨"C"⟩, owner * m + row⟩

/-- Positive S5 `scopeConsistent` check: explicit `T.st(sys, release)` producer signal
paired with `T.wait_eq(sys, acquire)` consumer wait satisfies `Mode.Pairs .global`,
`SyncEdge .global`, and `scopeConsistent .global = true` for arbitrary producer/consumer
agents (same-rank or remote). -/
theorem k17_explicit_sys_scopeConsistent (writer reader : Agent) (flag payload : Addr) :
    Mode.Pairs .global payload writer reader (.atomic .sys .release) (.atomic .sys .acquire) ∧
    SyncEdge .global payload
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
    scopeConsistent .global
      [⟨payload, (writer, .access .store flag (.atomic .sys .release)),
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩] = Bool.true := by
  have hp : Mode.Pairs .global payload writer reader
      (.atomic .sys .release) (.atomic .sys .acquire) := by
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  have hs : SyncEdge .global payload
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
    ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, hp⟩
  refine ⟨hp, hs, (scopeConsistent_iff .global _).2 ?_⟩
  intro r hr
  simp only [List.mem_singleton] at hr
  subst hr
  exact hs

/-! ### 4.1 Arbitrary-Rank (`W = n + 2 ≥ 2`), Arbitrary Aligned-Shard (`m ≥ 1`, `K ≥ 1`) Positive Contract -/

private def k17RealVal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some x) => x
  | _ => 0

private theorem k17RealVal_real (x : ℝ) : k17RealVal (.real x) = x := rfl

/-- Initial state for `W = n + 2` ranks, aligned shard height `m` (`0 < m`), and
contraction depth `K` (`0 < K`): each rank `t` holds its own `A` shard at
`ag_buffer[t][t, :, :]` and local weights `B[t][:, 0]`; remote `ag_buffer` slots hold
stale sentinel `99`; all signal words start at `0`. -/
def k17Init {n m K : Nat} (A : RankTensor (n + 2) (TileIndex [m, K]))
    (B : RankTensor (n + 2) (TileIndex [K, 1])) : DistState where
  numRanks := n + 2
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell p :=
    match p.space with
    | .global t =>
      if ht : t < n + 2 then
        let r : Fin (n + 2) := ⟨t, ht⟩
        if p.region = ⟨"ag_buffer"⟩ then
          if hK : 0 < K then
            let flatRow := p.offset / K
            let k := p.offset % K
            let owner := flatRow / m
            let row := flatRow % m
            if hown : owner = t ∧ row < m then
              .real (A r (⟨row, hown.2⟩, ⟨k, Nat.mod_lt _ hK⟩, PUnit.unit))
            else
              .real 99
          else .real 99
        else if p.region = ⟨"B"⟩ then
          if hk : p.offset < K then
            .real (B r (⟨p.offset, hk⟩, 0, PUnit.unit))
          else .of .nat 0
        else .of .nat 0
      else .of .nat 0
    | _ => .of .nat 0

private theorem k17Init_source_cell {n m K : Nat} (hm : 0 < m) (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (q : Fin (n + 2)) (i : Fin m) (k : Fin K) :
    (k17Init A B).cell (k17AgAddr q.val m K q.val i.val k.val) = .real (A q (i, k, PUnit.unit)) := by
  have hdiv1 : ((q.val * m + i.val) * K + k.val) / K = q.val * m + i.val := by
    rw [show (q.val * m + i.val) * K = K * (q.val * m + i.val) from Nat.mul_comm _ _,
        Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hmod1 : ((q.val * m + i.val) * K + k.val) % K = k.val := by
    rw [show (q.val * m + i.val) * K = K * (q.val * m + i.val) from Nat.mul_comm _ _,
        Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  have hdiv2 : (q.val * m + i.val) / m = q.val := by
    rw [show q.val * m = m * q.val from Nat.mul_comm _ _,
        Nat.mul_add_div hm, Nat.div_eq_of_lt i.isLt, Nat.add_zero]
  have hmod2 : (q.val * m + i.val) % m = i.val := by
    rw [show q.val * m = m * q.val from Nat.mul_comm _ _,
        Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
  simp [k17Init, k17AgAddr, q.isLt, hK, hdiv1, hmod1, hdiv2, hmod2, i.isLt]

private theorem k17Init_remote_stale {n m K : Nat} (hm : 0 < m) (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (hne : q ≠ r) (i : Fin m) (k : Fin K) :
    (k17Init A B).cell (k17AgAddr r.val m K q.val i.val k.val) = .real 99 := by
  have hdiv1 : ((q.val * m + i.val) * K + k.val) / K = q.val * m + i.val := by
    rw [show (q.val * m + i.val) * K = K * (q.val * m + i.val) from Nat.mul_comm _ _,
        Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hdiv2 : (q.val * m + i.val) / m = q.val := by
    rw [show q.val * m = m * q.val from Nat.mul_comm _ _,
        Nat.mul_add_div hm, Nat.div_eq_of_lt i.isLt, Nat.add_zero]
  have hqne : q.val ≠ r.val := fun h => hne (Fin.ext h)
  simp [k17Init, k17AgAddr, r.isLt, hK, hdiv1, hdiv2, hqne]

private theorem k17Init_b_cell {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r : Fin (n + 2)) (k : Fin K) :
    (k17Init A B).cell (k17BAddr r.val k.val) = .real (B r (k, 0, PUnit.unit)) := by
  simp [k17Init, k17BAddr, r.isLt, k.isLt]

/-- Cyclic remote source rank order starting from `r + 1`. -/
def k17Sources {n : Nat} (r : Fin (n + 2)) : List (Fin (n + 2)) :=
  ((List.finRange (n + 2)).map (r + ·)).filter (· ≠ r)

private theorem mem_k17Sources {n : Nat} (r q : Fin (n + 2)) :
    q ∈ k17Sources r ↔ q ≠ r := by
  simp only [k17Sources, List.mem_filter, List.mem_map, decide_eq_true_eq]
  exact ⟨fun h => h.2, fun h => ⟨⟨q - r, by simp, by simp⟩, h⟩⟩

private theorem k17Sources_nodup {n : Nat} (r : Fin (n + 2)) : (k17Sources r).Nodup :=
  ((List.nodup_finRange _).map (fun _ _ e => add_left_cancel e)).filter _

private theorem k17_next_ne {n : Nat} (r : Fin (n + 2)) : r + 1 ≠ r := by
  intro h
  have e : (1 : Fin (n + 2)) = 0 := add_left_cancel (h.trans (add_zero r).symm)
  exact one_ne_zero e

/-- Tile GEMM dot product computed by the K17 consumer chunk from observed payload and
local input cells (`A_row · B_col`). -/
private def k17TileDot (m K : Nat) (payload inputs : List MemCell) (idx : Nat) : MemCell :=
  .real <| ∑ k : Fin K,
    let aCell :=
      if idx < m then
        payload.getD (idx * K + k.val) (.of .nat 0)
      else
        inputs.getD (K + (idx - m) * K + k.val) (.of .nat 0)
    let bCell := inputs.getD k.val (.of .nat 0)
    k17RealVal aCell * k17RealVal bCell

/-- One aligned shard chunk from producer CTA `⟨r, [0]⟩` to K17 consumer CTA `⟨r, [2]⟩`
using explicit `.atomic .sys .release` / `.atomic .sys .acquire` synchronization on
`signal_buffer[r][q]`. The first remote chunk (`q = r + 1`) also computes the local
bootstrap shard `r` (which requires no wait). -/
def k17Chunk {n m K : Nat} (A : RankTensor (n + 2) (TileIndex [m, K]))
    (B : RankTensor (n + 2) (TileIndex [K, 1])) (r q : Fin (n + 2)) : MultiChunk where
  publisher := ⟨r.val, [0]⟩
  flag := k17SigAddr r.val q.val
  waitCmp := .eq
  waitVal := 1
  releaseMode := .atomic .sys .release
  acquireMode := .atomic .sys .acquire
  payload := (List.finRange (m * K)).map fun idx =>
    let row := idx.val / K
    let col := idx.val % K
    (k17AgAddr r.val m K q.val row col,
      (k17Init A B).cell (k17AgAddr q.val m K q.val row col))
  inputs :=
    ((List.finRange K).map fun k => k17BAddr r.val k.val) ++
    ((List.finRange (m * K)).map fun idx =>
      k17AgAddr r.val m K r.val (idx.val / K) (idx.val % K))
  outputs :=
    ((List.finRange m).map fun i => k17CAddr r.val m q.val i.val) ++
    (if q = r + 1 then (List.finRange m).map fun i => k17CAddr r.val m r.val i.val else [])
  value data inputs _ i := k17TileDot m K data inputs i.val

/-- Multi-chunk K17 layout for destination rank `r`. -/
def k17Layout {n m K : Nat} (A : RankTensor (n + 2) (TileIndex [m, K]))
    (B : RankTensor (n + 2) (TileIndex [K, 1])) (r : Fin (n + 2)) : MultiLayout :=
  ⟨[⟨r.val, [0]⟩], ⟨r.val, [2]⟩, (k17Sources r).map (k17Chunk A B r)⟩

/-- K17 overlapped consumer-producer S4 launch with `reach := .global`. -/
def k17Launch {n m K : Nat} (A : RankTensor (n + 2) (TileIndex [m, K]))
    (B : RankTensor (n + 2) (TileIndex [K, 1])) (r : Fin (n + 2)) : Launch Nat :=
  (k17Layout A B r).launch k17Env (eager [] (k17Layout A B r).chunks)

private theorem k17AgAddr_inj_offset {rank m K q₁ q₂ r₁ r₂ k₁ k₂ : Nat}
    (hr₁ : r₁ < m) (hr₂ : r₂ < m) (hk₁ : k₁ < K) (hk₂ : k₂ < K)
    (heq : k17AgAddr rank m K q₁ r₁ k₁ = k17AgAddr rank m K q₂ r₂ k₂) :
    q₁ = q₂ ∧ r₁ = r₂ ∧ k₁ = k₂ := by
  have hoff : (q₁ * m + r₁) * K + k₁ = (q₂ * m + r₂) * K + k₂ := congrArg Addr.offset heq
  have hK : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le k₁) hk₁
  have hm : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le r₁) hr₁
  have hflat : q₁ * m + r₁ = q₂ * m + r₂ := by
    have h1 := congrArg (· / K) hoff
    dsimp only at h1
    rw [show (q₁ * m + r₁) * K = K * (q₁ * m + r₁) from Nat.mul_comm _ _,
        show (q₂ * m + r₂) * K = K * (q₂ * m + r₂) from Nat.mul_comm _ _,
        Nat.mul_add_div hK, Nat.mul_add_div hK,
        Nat.div_eq_of_lt hk₁, Nat.div_eq_of_lt hk₂] at h1
    omega
  have hk : k₁ = k₂ := by
    have h1 := congrArg (· % K) hoff
    dsimp only at h1
    rw [show (q₁ * m + r₁) * K = K * (q₁ * m + r₁) from Nat.mul_comm _ _,
        show (q₂ * m + r₂) * K = K * (q₂ * m + r₂) from Nat.mul_comm _ _,
        Nat.mul_add_mod, Nat.mul_add_mod,
        Nat.mod_eq_of_lt hk₁, Nat.mod_eq_of_lt hk₂] at h1
    exact h1
  have hq : q₁ = q₂ := by
    have h1 := congrArg (· / m) hflat
    dsimp only at h1
    rw [show q₁ * m = m * q₁ from Nat.mul_comm _ _,
        show q₂ * m = m * q₂ from Nat.mul_comm _ _,
        Nat.mul_add_div hm, Nat.mul_add_div hm,
        Nat.div_eq_of_lt hr₁, Nat.div_eq_of_lt hr₂] at h1
    omega
  have hr : r₁ = r₂ := by subst hq; omega
  exact ⟨hq, hr, hk⟩

private theorem k17CAddr_inj {rank m q₁ q₂ r₁ r₂ : Nat}
    (hr₁ : r₁ < m) (hr₂ : r₂ < m)
    (heq : k17CAddr rank m q₁ r₁ = k17CAddr rank m q₂ r₂) :
    q₁ = q₂ ∧ r₁ = r₂ := by
  have hoff : q₁ * m + r₁ = q₂ * m + r₂ := congrArg Addr.offset heq
  have hm : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le r₁) hr₁
  have hq : q₁ = q₂ := by
    have h1 := congrArg (· / m) hoff
    dsimp only at h1
    rw [show q₁ * m = m * q₁ from Nat.mul_comm _ _,
        show q₂ * m = m * q₂ from Nat.mul_comm _ _,
        Nat.mul_add_div hm, Nat.mul_add_div hm,
        Nat.div_eq_of_lt hr₁, Nat.div_eq_of_lt hr₂] at h1
    omega
  exact ⟨hq, by subst hq; omega⟩

private theorem k17_mem_chunk {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r : Fin (n + 2)) (c : MultiChunk) :
    c ∈ (k17Layout A B r).chunks ↔ ∃ q, q ≠ r ∧ k17Chunk A B r q = c := by
  simp [k17Layout, mem_k17Sources]

private theorem k17_published_iff {n m K : Nat} (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (p : Addr) :
    p ∈ (k17Chunk A B r q).flag :: (k17Chunk A B r q).payload.map Prod.fst ↔
      p = k17SigAddr r.val q.val ∨
        ∃ (i : Fin m) (k : Fin K), p = k17AgAddr r.val m K q.val i.val k.val := by
  simp only [k17Chunk, List.mem_cons, List.mem_map, Prod.exists]
  constructor
  · rintro (rfl | ⟨a, b, ⟨idx, _, hpair⟩, rfl⟩)
    · exact .inl rfl
    · right
      have hp : a = k17AgAddr r.val m K q.val (idx.val / K) (idx.val % K) :=
        congrArg Prod.fst hpair.symm
      exact ⟨⟨idx.val / K, (Nat.div_lt_iff_lt_mul hK).mpr idx.isLt⟩,
             ⟨idx.val % K, Nat.mod_lt _ hK⟩, hp⟩
  · rintro (rfl | ⟨i, k, rfl⟩)
    · exact .inl rfl
    · right
      have hidx : i.val * K + k.val < m * K := by
        have h1 : (i.val + 1) * K ≤ m * K := Nat.mul_le_mul_right K i.isLt
        have h2 : (i.val + 1) * K = i.val * K + K := by ring
        omega
      let idx : Fin (m * K) := ⟨i.val * K + k.val, hidx⟩
      have hdiv : idx.val / K = i.val := by
        dsimp only [idx]
        rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
            Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
      have hmod : idx.val % K = k.val := by
        dsimp only [idx]
        rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
            Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
      refine ⟨k17AgAddr r.val m K q.val i.val k.val,
        (k17Init A B).cell (k17AgAddr q.val m K q.val i.val k.val),
        ⟨idx, List.mem_finRange idx, ?_⟩, rfl⟩
      simp [hdiv, hmod]

private theorem k17_protocol_valid {n m K : Nat} (_hm : 0 < m) (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r : Fin (n + 2)) :
    (k17Layout A B r).Valid k17Env (k17Init A B) where
  canonicalWrites := rfl
  producersNodup := by simp [k17Layout]
  different := by simp [k17Layout]
  chunkPublisher := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    exact List.mem_singleton.mpr rfl
  dims := by
    refine ⟨fun p h => ?_, rfl⟩
    obtain rfl := List.mem_singleton.mp h
    rfl
  waitCondition := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    exact ⟨.inl rfl, Nat.zero_lt_one⟩
  modeAtomic := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    trivial
  modePairs := by
    intro c hc pv _
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    exact (k17_explicit_sys_scopeConsistent _ _ (k17SigAddr r.val q.val) _).1
  fresh := by
    simp only [k17Layout, List.flatMap_map, List.nodup_flatMap]
    refine ⟨fun q _ => ?_, (k17Sources_nodup r).imp fun {x y} hne => ?_⟩
    · rw [List.nodup_cons]
      refine ⟨?_, ?_⟩
      · intro hmem
        simp only [k17Chunk, List.map_map, List.mem_map] at hmem
        obtain ⟨idx, _, heq⟩ := hmem
        simp [k17SigAddr, k17AgAddr] at heq
      · simp only [k17Chunk, List.map_map]
        apply (List.nodup_finRange (m * K)).map
        intro a b hab
        dsimp only [Function.comp_apply] at hab
        have hdiva : a.val / K < m := (Nat.div_lt_iff_lt_mul hK).mpr a.isLt
        have hdivb : b.val / K < m := (Nat.div_lt_iff_lt_mul hK).mpr b.isLt
        obtain ⟨_, hr, hk⟩ := k17AgAddr_inj_offset hdiva hdivb (Nat.mod_lt _ hK) (Nat.mod_lt _ hK) hab
        apply Fin.ext
        have ha := Nat.div_add_mod a.val K
        have hb := Nat.div_add_mod b.val K
        rw [hr, hk] at ha
        omega
    · intro p hx hy
      rw [k17_published_iff hK] at hx hy
      rcases hx with rfl | ⟨i₁, k₁, rfl⟩
      · rcases hy with heq | ⟨i₂, k₂, heq⟩
        · exact hne (Fin.ext (congrArg Addr.offset heq))
        · simp [k17SigAddr, k17AgAddr] at heq
      · rcases hy with heq | ⟨i₂, k₂, heq⟩
        · simp [k17SigAddr, k17AgAddr] at heq
        · obtain ⟨hq, _, _⟩ := k17AgAddr_inj_offset i₁.isLt i₂.isLt k₁.isLt k₂.isLt heq
          exact hne (Fin.ext hq)
  separate := by
    intro c hc p hp hit
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    obtain ⟨d, hd, hpub⟩ := List.mem_flatMap.mp hit
    obtain ⟨t, htne, rfl⟩ := (k17_mem_chunk A B r d).mp hd
    rw [k17_published_iff hK] at hpub
    simp only [List.mem_append, k17Chunk] at hp
    rcases hp with (ho | ho) | (hb | ha)
    · simp only [List.mem_map] at ho
      obtain ⟨i, _, rfl⟩ := ho
      rcases hpub with heq | ⟨_, _, heq⟩ <;> simp [k17CAddr, k17SigAddr, k17AgAddr] at heq
    · by_cases hfirst : q = r + 1
      · simp only [hfirst, ↓reduceIte, List.mem_map] at ho
        obtain ⟨i, _, rfl⟩ := ho
        rcases hpub with heq | ⟨_, _, heq⟩ <;> simp [k17CAddr, k17SigAddr, k17AgAddr] at heq
      · simp [hfirst] at ho
    · simp only [List.mem_map] at hb
      obtain ⟨k, _, rfl⟩ := hb
      rcases hpub with heq | ⟨_, _, heq⟩ <;> simp [k17BAddr, k17SigAddr, k17AgAddr] at heq
    · simp only [List.mem_map] at ha
      obtain ⟨idx, _, rfl⟩ := ha
      rcases hpub with heq | ⟨i₂, k₂, heq⟩
      · simp [k17AgAddr, k17SigAddr] at heq
      · have hdiv : idx.val / K < m := (Nat.div_lt_iff_lt_mul hK).mpr idx.isLt
        obtain ⟨hq, _, _⟩ := k17AgAddr_inj_offset hdiv i₂.isLt (Nat.mod_lt _ hK) k₂.isLt heq
        exact htne (Fin.ext hq.symm)
  outputVisible := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    simp only [k17Chunk, List.mem_append] at hp
    rcases hp with h | h
    · obtain ⟨i, _, rfl⟩ := List.mem_map.mp h
      exact ViewName.visible_global ..
    · by_cases hfirst : q = r + 1
      · simp only [hfirst, ↓reduceIte, List.mem_map] at h
        obtain ⟨i, _, rfl⟩ := h
        exact ViewName.visible_global ..
      · simp [hfirst] at h
  initial := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    simp [k17Chunk, k17Init, k17SigAddr]
  shared := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    rcases (k17_published_iff hK A B r q p).mp hp with rfl | ⟨i, k, rfl⟩
    · exact ⟨⟨r.val, rfl⟩, ⟨trivial, .inl rfl⟩, ⟨trivial, .inl rfl⟩⟩
    · exact ⟨⟨r.val, rfl⟩, ⟨trivial, .inl rfl⟩, ⟨trivial, .inl rfl⟩⟩
  localCells := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (k17_mem_chunk A B r c).mp hc
    simp only [k17Chunk, List.mem_append] at hp
    rcases hp with (hb | ha) | (ho1 | ho2)
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hb; exact ⟨trivial, .inl rfl⟩
    · obtain ⟨idx, _, rfl⟩ := List.mem_map.mp ha; exact ⟨trivial, .inl rfl⟩
    · obtain ⟨i, _, rfl⟩ := List.mem_map.mp ho1; exact ⟨trivial, .inl rfl⟩
    · by_cases hfirst : q = r + 1
      · simp only [hfirst, ↓reduceIte, List.mem_map] at ho2
        obtain ⟨i, _, rfl⟩ := ho2; exact ⟨trivial, .inl rfl⟩
      · simp [hfirst] at ho2

private structure K17Inputs {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r : Fin (n + 2)) (s : DistState) : Prop where
  a : ∀ (q : Fin (n + 2)) (i : Fin m) (k : Fin K),
    s.cell (k17AgAddr r.val m K q.val i.val k.val) = .real (A q (i, k, PUnit.unit))
  b : ∀ (k : Fin K), s.cell (k17BAddr r.val k.val) = .real (B r (k, 0, PUnit.unit))

private theorem k17_published_inputs {n m K : Nat} (hm : 0 < m) (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r : Fin (n + 2)) :
    K17Inputs A B r (publishedState (k17Layout A B r).chunks (k17Init A B)) := by
  have hv := k17_protocol_valid hm hK A B r
  have outside (q : Fin (n + 2)) (p : Addr) (hp : p ∈ (k17Chunk A B r q).inputs) (hne : q ≠ r) :
      (publishedState (k17Layout A B r).chunks (k17Init A B)).cell p = (k17Init A B).cell p :=
    publishedState_frame_outside
      (hv.separate _ ((k17_mem_chunk A B r _).mpr ⟨q, hne, rfl⟩) p (List.mem_append_right _ hp)) _
  constructor
  · intro q i k
    by_cases hloc : q = r
    · subst q
      have hidx : i.val * K + k.val < m * K := by
        have h1 : (i.val + 1) * K ≤ m * K := Nat.mul_le_mul_right K i.isLt
        have h2 : (i.val + 1) * K = i.val * K + K := by ring
        omega
      let idx : Fin (m * K) := ⟨i.val * K + k.val, hidx⟩
      have hdiv : idx.val / K = i.val := by
        dsimp only [idx]
        rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
            Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
      have hmod : idx.val % K = k.val := by
        dsimp only [idx]
        rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
            Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
      have hin : k17AgAddr r.val m K r.val i.val k.val ∈ (k17Chunk A B r (r + 1)).inputs := by
        simp only [k17Chunk, List.mem_append]
        right
        exact List.mem_map.mpr ⟨idx, List.mem_finRange idx, by simp [hdiv, hmod]⟩
      rw [outside (r + 1) _ hin (k17_next_ne r)]
      exact k17Init_source_cell hm hK A B r i k
    · have hc := (k17_mem_chunk A B r _).mpr ⟨q, hloc, rfl⟩
      have hidx : i.val * K + k.val < m * K := by
        have h1 : (i.val + 1) * K ≤ m * K := Nat.mul_le_mul_right K i.isLt
        have h2 : (i.val + 1) * K = i.val * K + K := by ring
        omega
      let idx : Fin (m * K) := ⟨i.val * K + k.val, hidx⟩
      have hdiv : idx.val / K = i.val := by
        dsimp only [idx]
        rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
            Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
      have hmod : idx.val % K = k.val := by
        dsimp only [idx]
        rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
            Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
      have hpay : (k17AgAddr r.val m K q.val i.val k.val,
          (k17Init A B).cell (k17AgAddr q.val m K q.val i.val k.val)) ∈
          (k17Chunk A B r q).payload := by
        simp only [k17Chunk, List.mem_map]
        exact ⟨idx, List.mem_finRange idx, by simp [hdiv, hmod]⟩
      exact (publishedState_payload hv.fresh hc hpay _).trans (k17Init_source_cell hm hK A B q i k)
  · intro k
    have hin : k17BAddr r.val k.val ∈ (k17Chunk A B r (r + 1)).inputs := by
      simp only [k17Chunk, List.mem_append]
      left
      exact List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩
    rw [outside (r + 1) _ hin (k17_next_ne r)]
    exact k17Init_b_cell A B r k

private theorem k17_out_iff {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (p : Addr) :
    p ∈ (k17Chunk A B r q).outputs ↔
      (∃ i : Fin m, p = k17CAddr r.val m q.val i.val) ∨
      (q = r + 1 ∧ ∃ i : Fin m, p = k17CAddr r.val m r.val i.val) := by
  by_cases hfirst : q = r + 1 <;> simp [k17Chunk, hfirst, eq_comm]

private theorem k17_keeps_inputs {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (s : DistState) (h : K17Inputs A B r s) :
    K17Inputs A B r (applyCanonical (k17Chunk A B r q) s) := by
  constructor
  · intro t i k
    rw [applyCanonical_frame]
    · exact h.a t i k
    · intro ho
      rcases (k17_out_iff A B r q _).mp ho with ⟨_, heq⟩ | ⟨_, _, heq⟩ <;>
        simp [k17AgAddr, k17CAddr] at heq
  · intro k
    rw [applyCanonical_frame]
    · exact h.b k
    · intro ho
      rcases (k17_out_iff A B r q _).mp ho with ⟨_, heq⟩ | ⟨_, _, heq⟩ <;>
        simp [k17BAddr, k17CAddr] at heq

private theorem k17_outputs_nodup {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (_hne : q ≠ r) :
    (k17Chunk A B r q).outputs.Nodup := by
  have hmap (t : Fin (n + 2)) : ((List.finRange m).map fun i => k17CAddr r.val m t.val i.val).Nodup := by
    apply (List.nodup_finRange m).map
    intro a b hab
    exact Fin.ext (k17CAddr_inj a.isLt b.isLt hab).2
  by_cases hfirst : q = r + 1
  · simp only [k17Chunk, hfirst, ↓reduceIte, List.nodup_append]
    refine ⟨hmap (r + 1), hmap r, ?_⟩
    intro p hp₁ p' hp₂ hEq
    subst hEq
    obtain ⟨i₁, _, rfl⟩ := List.mem_map.mp hp₁
    obtain ⟨i₂, _, heq⟩ := List.mem_map.mp hp₂
    exact k17_next_ne r (Fin.ext (k17CAddr_inj i₁.isLt i₂.isLt heq.symm).1)
  · simp only [k17Chunk, hfirst, ↓reduceIte, List.append_nil]
    exact hmap q

private theorem k17_getD_payload {n m K : Nat} (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (s : DistState) (i : Fin m) (k : Fin K) :
    ((k17Chunk A B r q).payload.map fun pv => s.cell pv.1).getD (i.val * K + k.val) (.of .nat 0) =
      s.cell (k17AgAddr r.val m K q.val i.val k.val) := by
  have hidx : i.val * K + k.val < m * K := by
    have h1 : (i.val + 1) * K ≤ m * K := Nat.mul_le_mul_right K i.isLt
    have h2 : (i.val + 1) * K = i.val * K + K := by ring
    omega
  have hdiv : (i.val * K + k.val) / K = i.val := by
    rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
        Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hmod : (i.val * K + k.val) % K = k.val := by
    rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
        Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  simp only [k17Chunk, List.map_map, List.getD_eq_getElem?_getD]
  rw [List.getElem?_eq_getElem (by simp [hidx])]
  simp [hdiv, hmod]

private theorem k17_getD_inputs_b {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (s : DistState) (k : Fin K) :
    ((k17Chunk A B r q).inputs.map s.cell).getD k.val (.of .nat 0) =
      s.cell (k17BAddr r.val k.val) := by
  simp only [k17Chunk, List.map_append, List.map_map, List.getD_eq_getElem?_getD]
  rw [List.getElem?_append_left (by simp [k.isLt]),
      List.getElem?_eq_getElem (by simp [k.isLt])]
  simp

private theorem k17_getD_inputs_localA {n m K : Nat} (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (s : DistState) (i : Fin m) (k : Fin K) :
    ((k17Chunk A B r q).inputs.map s.cell).getD (K + i.val * K + k.val) (.of .nat 0) =
      s.cell (k17AgAddr r.val m K r.val i.val k.val) := by
  have hidx : i.val * K + k.val < m * K := by
    have h1 : (i.val + 1) * K ≤ m * K := Nat.mul_le_mul_right K i.isLt
    have h2 : (i.val + 1) * K = i.val * K + K := by ring
    omega
  have hdiv : (i.val * K + k.val) / K = i.val := by
    rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
        Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hmod : (i.val * K + k.val) % K = k.val := by
    rw [show i.val * K = K * i.val from Nat.mul_comm _ _,
        Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  simp only [k17Chunk, List.map_append, List.map_map, List.getD_eq_getElem?_getD]
  rw [List.getElem?_append_right (by simp; omega)]
  simp only [List.length_map, List.length_finRange, show K + i.val * K + k.val - K = i.val * K + k.val by omega]
  rw [List.getElem?_eq_getElem (by simp [hidx])]
  simp [hdiv, hmod]

private theorem k17_writes_result {n m K : Nat} (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (hne : q ≠ r) (s : DistState) (h : K17Inputs A B r s)
    (t : Fin (n + 2)) (i : Fin m) (ho : k17CAddr r.val m t.val i.val ∈ (k17Chunk A B r q).outputs) :
    (applyCanonical (k17Chunk A B r q) s).cell (k17CAddr r.val m t.val i.val) =
      .real (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (t, i), 0, PUnit.unit)) := by
  have nd := k17_outputs_nodup A B r q hne
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp ho
  rw [← show (k17Chunk A B r q).outputs[idx] = k17CAddr r.val m t.val i.val from hidx,
      applyCanonical_mem nd]
  rw [allGatherGemm_apply A B r t i 0]
  dsimp only [k17Chunk, k17TileDot]
  congr 1
  by_cases hlt : idx.val < m
  · have helem : (k17Chunk A B r q).outputs[idx.val]'(idx.isLt) = k17CAddr r.val m q.val idx.val := by
      simp only [k17Chunk]
      rw [List.getElem_append_left (by simp [hlt])]
      simp
    have hEq : k17CAddr r.val m q.val idx.val = k17CAddr r.val m t.val i.val := by
      simpa [helem] using hidx
    obtain ⟨hqt, hidx_i⟩ := k17CAddr_inj hlt i.isLt hEq
    have hqt' : q = t := Fin.ext hqt
    subst hqt'
    apply Finset.sum_congr rfl
    intro k _
    have hidx_fin : (⟨idx.val, hlt⟩ : Fin m) = i := Fin.ext hidx_i
    simp only [hlt, ↓reduceIte]
    have hpay := k17_getD_payload hK A B r q s i k
    have hb := k17_getD_inputs_b A B r q s k
    rw [show idx.val * K + k.val = i.val * K + k.val by rw [hidx_i],
        show List.map (fun pv => s.cell pv.1)
          (List.map (fun idx : Fin (m * K) => (k17AgAddr r.val m K q.val (idx.val / K) (idx.val % K),
            (k17Init A B).cell (k17AgAddr q.val m K q.val (idx.val / K) (idx.val % K))))
            (List.finRange (m * K))) = (k17Chunk A B r q).payload.map (fun pv => s.cell pv.1) from rfl,
        hpay, h.a q i k,
        show List.map s.cell (List.map (fun k : Fin K => k17BAddr r.val k.val) (List.finRange K) ++
          List.map (fun idx : Fin (m * K) => k17AgAddr r.val m K r.val (idx.val / K) (idx.val % K))
            (List.finRange (m * K))) = (k17Chunk A B r q).inputs.map s.cell from rfl,
        hb, h.b k]
    rw [k17RealVal_real, k17RealVal_real]
  · have hfirst : q = r + 1 := by
      by_contra hnf
      have hlen : (k17Chunk A B r q).outputs.length = m := by simp [k17Chunk, hnf]
      have := idx.isLt
      omega
    have hge : m ≤ idx.val := Nat.le_of_not_lt hlt
    have hsub_lt : idx.val - m < m := by
      have hlen : (k17Chunk A B r q).outputs.length = m + m := by simp [k17Chunk, hfirst]
      have := idx.isLt
      omega
    have helem : (k17Chunk A B r q).outputs[idx.val]'(idx.isLt) = k17CAddr r.val m r.val (idx.val - m) := by
      simp only [k17Chunk, hfirst, ↓reduceIte]
      rw [List.getElem_append_right (by simp [hge])]
      simp
    have hEq : k17CAddr r.val m r.val (idx.val - m) = k17CAddr r.val m t.val i.val := by
      simpa [helem] using hidx
    obtain ⟨hrt, hidx_i⟩ := k17CAddr_inj hsub_lt i.isLt hEq
    have hrt' : r = t := Fin.ext hrt
    subst hrt'
    apply Finset.sum_congr rfl
    intro k _
    simp only [hlt, ↓reduceIte]
    have ha := k17_getD_inputs_localA hK A B r q s i k
    have hb := k17_getD_inputs_b A B r q s k
    rw [show K + (idx.val - m) * K + k.val = K + i.val * K + k.val by rw [hidx_i],
        show List.map s.cell (List.map (fun k : Fin K => k17BAddr r.val k.val) (List.finRange K) ++
          List.map (fun idx : Fin (m * K) => k17AgAddr r.val m K r.val (idx.val / K) (idx.val % K))
            (List.finRange (m * K))) = (k17Chunk A B r q).inputs.map s.cell from rfl,
        ha, h.a r i k, hb, h.b k]
    rw [k17RealVal_real, k17RealVal_real]

private theorem k17_apply_result {n m K : Nat} (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r : Fin (n + 2)) (cs : List MultiChunk) (hsub : ∀ c ∈ cs, c ∈ (k17Layout A B r).chunks)
    (s : DistState) (h : K17Inputs A B r s) (t : Fin (n + 2)) (i : Fin m)
    (hcov : k17CAddr r.val m t.val i.val ∈ cs.flatMap MultiChunk.outputs ∨
      s.cell (k17CAddr r.val m t.val i.val) =
        .real (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (t, i), 0, PUnit.unit))) :
    (applyAll cs s).cell (k17CAddr r.val m t.val i.val) =
      .real (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (t, i), 0, PUnit.unit)) := by
  induction cs generalizing s with
  | nil => exact hcov.resolve_left (by simp)
  | cons c cs ih =>
    obtain ⟨q, hne, rfl⟩ := (k17_mem_chunk A B r c).mp (hsub c (List.mem_cons_self ..))
    apply ih (fun d hd => hsub d (List.mem_cons_of_mem _ hd)) _ (k17_keeps_inputs A B r q s h)
    by_cases hit : k17CAddr r.val m t.val i.val ∈ (k17Chunk A B r q).outputs
    · exact .inr (k17_writes_result hK A B r q hne s h t i hit)
    · rw [applyCanonical_frame hit]
      simpa only [List.flatMap_cons, List.mem_append, hit, false_or] using hcov

private theorem k17_final_result {n m K : Nat} (hm : 0 < m) (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r t : Fin (n + 2)) (i : Fin m) :
    (finalState (k17Layout A B r).chunks (k17Init A B)).cell (k17CAddr r.val m t.val i.val) =
      .real (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (t, i), 0, PUnit.unit)) := by
  apply k17_apply_result hK A B r _ (fun _ h => h) _ (k17_published_inputs hm hK A B r)
  left
  apply List.mem_flatMap.mpr
  by_cases hloc : t = r
  · subst t
    exact ⟨_, (k17_mem_chunk A B r _).mpr ⟨r + 1, k17_next_ne r, rfl⟩,
      (k17_out_iff A B r _ _).mpr (.inr ⟨rfl, i, rfl⟩)⟩
  · exact ⟨_, (k17_mem_chunk A B r _).mpr ⟨t, hloc, rfl⟩,
      (k17_out_iff A B r _ _).mpr (.inl ⟨i, rfl⟩)⟩

/-- Positive S4 consumer-producer handoff theorem (`reach := .global`):
for arbitrary rank count `W = n + 2 ≥ 2`, aligned shard height `m ≥ 1`
(justified by `k17_aligned_single_owner` when `block_M ∣ M_per_rank`), contraction depth
`K ≥ 1`, and fixed `N = 1` (`B : RankTensor (n + 2) (TileIndex [K, 1])`), assuming a
`sys`/`release` producer (as in `example_allgather_gemm_overlapped_fixed.py`, rather than
upstream's host-signal producer O1), the single-consumer-agent K17 launch (`⟨r, [2]⟩`
computing shards serially in `k17Sources` order, with local shard `r` computed in the
first remote chunk) is `DRF`, `Safe`, `Completes`, and satisfies `ImplementsAll` against
signed `VeriTile.Dist.allGatherGemm`. -/
theorem k17_consumer_handoff_correct {n m K : Nat} (hm : 0 < m) (hK : 0 < K)
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r : Fin (n + 2)) :
    DRF (k17Launch A B r) (k17Init A B) ∧
    ImplementsAll (k17Launch A B r) (k17Init A B) (fun f =>
      ∀ (q : Fin (n + 2)) (i : Fin m),
        f.mem.cell (k17CAddr r.val m q.val i.val) =
          .real (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (q, i), 0, PUnit.unit))) ∧
    Completes (k17Launch A B r) (k17Init A B) := by
  obtain ⟨hsafe, hcomp, hpost⟩ :=
    (k17Layout A B r).eager_correct k17Env (k17Init A B) (k17_protocol_valid hm hK A B r)
  refine ⟨hsafe.2.1, ⟨hsafe, ?_⟩, hcomp⟩
  intro sched f run done q i
  rw [hpost sched f run done]
  exact k17_final_result hm hK A B r q i

/-! ### 4.2 Issued-Wait Guarantee on Every Complete Run -/

private def k17WaitEmission (a : Agent) (c : MultiChunk) : Emission :=
  ⟨a, .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue⟩

private theorem k17_eager_wait (cs prev : List MultiChunk) (i : Nat) (c : MultiChunk)
    (entry : cs[i]? = some c) :
    ((eager prev cs)[i]? >>= MultiCut.issue) =
      some ((k17WaitEmission (.rank 0) c).event, .noValue) := by
  induction cs generalizing prev i with
  | nil => simp at entry
  | cons d ds ih =>
    cases i with
    | zero => simp at entry; subst c; rfl
    | succ i => exact ih [d] i entry

private theorem k17_fire_keeps {l : Launch Nat} {a s xs f vs x}
    (fire : FireGroup l a s xs f vs) (h : x ∈ s.history) : x ∈ f.history := by
  induction fire with
  | nil => exact h
  | cons _ _ _ _ _ ih => exact ih (List.mem_append_left _ h)

private def K17NotPassed (cs : List MultiChunk) (a : Agent) (i : Nat) (s : Config Nat) : Prop :=
  ∃ j ≤ i, s.pc a = some (.ready j) ∨
    ∃ c, cs[j]? = some c ∧ s.pc a = some (.waiting (k17WaitEmission a c) [] (fun _ => j + 1))

private theorem k17_wait_fires_aux {q : MultiLayout} {c : MultiChunk} {i : Nat}
    (hit : q.chunks[i]? = some c) {sched s f}
    (run : Run (q.launch k17Env (eager [] q.chunks)) s sched f) (done : Complete f)
    (start : K17NotPassed q.chunks (.cta q.receiver) i s) :
    Occurrence.issued (.cta q.receiver) (k17WaitEmission (.cta q.receiver) c) ∈ f.history := by
  let a := Agent.cta q.receiver
  let ev := Occurrence.issued a (k17WaitEmission a c)
  suffices ∀ {s t sched}, Run (q.launch k17Env (eager [] q.chunks)) s sched t →
      ev ∈ s.history ∨ K17NotPassed q.chunks a i s →
      ev ∈ t.history ∨ K17NotPassed q.chunks a i t by
    rcases this run (.inr start) with e | ⟨j, _, hj | ⟨_, _, hj⟩⟩
    · exact e
    · rw [done.1] at hj; contradiction
    · rw [done.1] at hj; contradiction
  intro s t sched steps inv
  induction steps with
  | nil => exact inv
  | cons st _ ih =>
    apply ih
    cases st with
    | @segment b pc seg mem cursor =>
      rcases inv with e | ⟨j, le, pending⟩
      · exact .inl (List.mem_append_left _ e)
      by_cases same : a = b
      · subst same
        rcases pending with ready | ⟨_, _, waiting⟩
        · rw [ready] at cursor; cases cursor
          have hj := lt_of_le_of_lt le (List.getElem?_eq_some_iff.mp hit).1
          have eq := List.getElem?_eq_getElem hj
          refine .inr ⟨pc, le, .inr ⟨_, eq, ?_⟩⟩
          simp only [Function.update_self, MultiLayout.launch, a, ↓reduceIte, program,
            k17_eager_wait q.chunks [] pc _ eq, Next.cursor]
          rfl
        · rw [waiting] at cursor; cases cursor
      · right
        refine ⟨j, le, ?_⟩
        simp only [Function.update_of_ne same]
        exact pending
    | @fire b x xs k final values cursor _ fire =>
      rcases inv with e | ⟨j, le, pending⟩
      · exact .inl (k17_fire_keeps fire e)
      by_cases same : a = b
      · subst same
        rcases pending with ready | ⟨d, entry, waiting⟩
        · rw [ready] at cursor; cases cursor
        rw [waiting] at cursor; cases cursor
        rcases le.eq_or_lt with rfl | earlier
        · rw [hit] at entry; cases entry
          cases fire with
          | cons _ _ _ _ rest =>
            exact .inl (k17_fire_keeps rest (List.mem_append_right _ (by simp [ev])))
        · exact .inr ⟨j + 1, earlier, .inl (Function.update_self ..)⟩
      · right
        refine ⟨j, le, ?_⟩
        simp only [Function.update_of_ne same]
        exact pending
    | deliver =>
      rcases inv with e | p
      · exact .inl (List.mem_append_left _ e)
      · exact .inr p

/-- Every remote shard `q ≠ r` actually issues its `.atomic .sys .acquire` wait in
every complete run of `k17Launch A B r`. -/
theorem k17_consumer_waits_fire {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) (hne : q ≠ r) {sched f}
    (run : Run (k17Launch A B r) ((k17Launch A B r).initial (k17Init A B)) sched f)
    (done : Complete f) :
    let a := Agent.cta ⟨r.val, [2]⟩
    Occurrence.issued a ⟨a, .wait (.word (k17SigAddr r.val q.val)) .eq 1
      (.atomic .sys .acquire), .noValue⟩ ∈ f.history := by
  have hc := (k17_mem_chunk A B r _).mpr ⟨q, hne, rfl⟩
  obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp hc
  apply k17_wait_fires_aux (q := k17Layout A B r) hit run done
  exact ⟨0, Nat.zero_le _, .inl (by simp [k17Launch, Launch.initial, MultiLayout.launch])⟩

/-! ### 4.3 Negative Control (b): Weak/Plain, Relaxed, Volatile, and `.gpu`-Scoped Signals Fail S5 -/

/-- Negative control (b): weak/plain, relaxed, volatile, and cross-rank `.gpu`-scoped
synchronization all fail `SyncEdge` and S5 `scopeConsistent .global`. -/
theorem k17_neg_weak_plain_and_gpu_scope_fail (x : Args) (writer reader : Agent)
    (hne : writer.rankOf ≠ reader.rankOf) (flag payload : Addr) :
    -- 1. Host plain signal (`cuStreamWriteValue32` / `Rows.Host.set_signal`)
    (Rows.Host.«set_signal».instantiate { x with word := flag, value := 1 } =
      some (.events [.bump ⟨.word flag, .set, 1, .plain⟩]) ∧
     ¬ SyncEdge .global payload
        (writer, .bump ⟨.word flag, .set, 1, .plain⟩)
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
     scopeConsistent .global
       [⟨payload, (writer, .bump ⟨.word flag, .set, 1, .plain⟩),
         (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩] = Bool.false) ∧
    -- 2. Weak `T.st(..., sem="weak")`
    (Mem.lower .tileScale71e7145 .st "sys" "weak" { x with cells := [flag] } =
      some (.lanes [[.access .store flag .plain]]) ∧
     ¬ SyncEdge .global payload
        (writer, .access .store flag .plain)
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
     scopeConsistent .global
       [⟨payload, (writer, .access .store flag .plain),
         (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩] = Bool.false) ∧
    -- 3. Relaxed `T.st(..., sem="relaxed")`
    (Mem.lower .tileScale71e7145 .st "sys" "relaxed" { x with cells := [flag] } =
      some (.lanes [[.access .store flag (.atomic .sys .relaxed)]]) ∧
     ¬ SyncEdge .global payload
        (writer, .access .store flag (.atomic .sys .relaxed))
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
     scopeConsistent .global
       [⟨payload, (writer, .access .store flag (.atomic .sys .relaxed)),
         (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩] = Bool.false) ∧
    -- 4. Remote `.gpu`-scoped producer `T.st(..., scope="gpu", sem="release")` vs `T.wait_eq(sys, acquire)`
    (Mem.lower .tileScale71e7145 .st "gpu" "release" { x with cells := [flag] } =
      some (.lanes [[.access .store flag (.atomic .gpu .release)]]) ∧
     ¬ Mode.Pairs .global payload writer reader (.atomic .gpu .release) (.atomic .sys .acquire) ∧
     ¬ SyncEdge .global payload
        (writer, .access .store flag (.atomic .gpu .release))
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
     scopeConsistent .global
       [⟨payload, (writer, .access .store flag (.atomic .gpu .release)),
         (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩] = Bool.false) ∧
    -- 5. Remote `.gpu`-scoped producer vs `.gpu`-scoped consumer `T.wait_eq(gpu, acquire)`
    (¬ Mode.Pairs .global payload writer reader (.atomic .gpu .release) (.atomic .gpu .acquire) ∧
     ¬ SyncEdge .global payload
        (writer, .access .store flag (.atomic .gpu .release))
        (reader, .wait (.word flag) .eq 1 (.atomic .gpu .acquire)) ∧
     scopeConsistent .global
       [⟨payload, (writer, .access .store flag (.atomic .gpu .release)),
         (reader, .wait (.word flag) .eq 1 (.atomic .gpu .acquire))⟩] = Bool.false) ∧
    -- 6. Volatile consumer wait `T.wait_eq(..., semantics="volatile")`
    (Comm.lowerWait .eq "sys" "volatile" { x with word := flag, value := 1 } =
      some (.events [.wait (.word flag) .eq 1 .plain]) ∧
     ¬ SyncEdge .global payload
        (writer, .access .store flag (.atomic .sys .release))
        (reader, .wait (.word flag) .eq 1 .plain) ∧
     scopeConsistent .global
       [⟨payload, (writer, .access .store flag (.atomic .sys .release)),
         (reader, .wait (.word flag) .eq 1 .plain)⟩] = Bool.false) := by
  have h1 : ¬ SyncEdge .global payload
      (writer, .bump ⟨.word flag, .set, 1, .plain⟩)
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
    not_syncEdge_of_plain (c := .word flag) (.inl rfl)
  have h2 : ¬ SyncEdge .global payload
      (writer, .access .store flag .plain)
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
    not_syncEdge_of_plain (c := .word flag) (.inl rfl)
  have h3 : ¬ SyncEdge .global payload
      (writer, .access .store flag (.atomic .sys .relaxed))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) := by
    rintro ⟨_, _, m2, hr, _, hp⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
    rcases hr with ⟨rfl, rfl⟩
    cases m2 <;> simp [Mode.Pairs, MemOrder.releases] at hp
  have h4p : ¬ Mode.Pairs .global payload writer reader
      (.atomic .gpu .release) (.atomic .sys .acquire) := by
    simp [Mode.Pairs, Scope.covers, hne]
  have h4 : ¬ SyncEdge .global payload
      (writer, .access .store flag (.atomic .gpu .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) := by
    rintro ⟨_, _, _, hr, ha, hp⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
    simp [Event.acquireOf?] at ha
    rcases hr with ⟨rfl, rfl⟩
    rcases ha with ⟨_, rfl⟩
    exact h4p hp
  have h5p : ¬ Mode.Pairs .global payload writer reader
      (.atomic .gpu .release) (.atomic .gpu .acquire) := by
    simp [Mode.Pairs, Scope.covers, hne]
  have h5 : ¬ SyncEdge .global payload
      (writer, .access .store flag (.atomic .gpu .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .gpu .acquire)) :=
    not_syncEdge_of_acquire_gpu (c := .word flag) (o := .acquire) rfl hne
  have h6 : ¬ SyncEdge .global payload
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq 1 .plain) :=
    not_syncEdge_of_plain (c := .word flag) (.inr rfl)
  have h6low : Comm.lowerWait .eq "sys" "volatile" { x with word := flag, value := 1 } =
      some (.events [.wait (.word flag) .eq 1 .plain]) :=
    Comm.lowerWait_eq (m := .plain) rfl .eq _
  have hfalse {c : Addr} {w r : Agent × Event} (hno : ¬ SyncEdge .global c w r) :
      scopeConsistent .global [⟨c, w, r⟩] = Bool.false :=
    Bool.eq_false_iff.mpr fun hc => hno (scopeConsistent_sound .global _ hc _ (List.mem_singleton_self _))
  exact ⟨⟨rfl, h1, hfalse h1⟩, ⟨rfl, h2, hfalse h2⟩, ⟨rfl, h3, hfalse h3⟩,
    ⟨rfl, h4p, h4, hfalse h4⟩, ⟨h5p, h5, hfalse h5⟩, ⟨h6low, h6, hfalse h6⟩⟩

/-! ### 4.4 Negative Controls (a) & (c): Dropped `T.wait_eq` and Unaligned O3 Straddling Tile -/

private theorem k17_disjoint_first {n m K : Nat}
    (A : RankTensor (n + 2) (TileIndex [m, K])) (B : RankTensor (n + 2) (TileIndex [K, 1]))
    (r q : Fin (n + 2)) {cs : List MultiChunk}
    (head : (k17Layout A B r).chunks = k17Chunk A B r q :: cs) :
    ∀ p ∈ (k17Chunk A B r q).outputs, p ∉ cs.flatMap MultiChunk.outputs := by
  have nd : (k17Layout A B r).chunks.Nodup := by
    apply (k17Sources_nodup r).map
    exact fun _ _ h => Fin.ext (congrArg (fun c : MultiChunk => c.flag.offset) h)
  rw [head, List.nodup_cons] at nd
  have hq : q ≠ r := by
    have hc : k17Chunk A B r q ∈ (k17Layout A B r).chunks := by rw [head]; exact List.mem_cons_self ..
    obtain ⟨t, ht, eq⟩ := (k17_mem_chunk A B r _).mp hc
    exact (Fin.ext (congrArg (fun c : MultiChunk => c.flag.offset) eq) : t = q) ▸ ht
  intro p hp hit
  obtain ⟨d, hd, hout⟩ := List.mem_flatMap.mp hit
  obtain ⟨t, ht, rfl⟩ := (k17_mem_chunk A B r d).mp (by rw [head]; exact List.mem_cons_of_mem _ hd)
  have hqt : q ≠ t := fun eq => nd.1 (eq.symm ▸ hd)
  rw [k17_out_iff] at hp hout
  rcases hp with ⟨i₁, rfl⟩ | ⟨hfirst1, i₁, rfl⟩
  · rcases hout with ⟨i₂, heq⟩ | ⟨_, i₂, heq⟩
    · exact hqt (Fin.ext (k17CAddr_inj i₁.isLt i₂.isLt heq).1)
    · exact hq (Fin.ext (k17CAddr_inj i₁.isLt i₂.isLt heq).1)
  · rcases hout with ⟨i₂, heq⟩ | ⟨hfirst2, _, _⟩
    · exact ht (Fin.ext (k17CAddr_inj i₁.isLt i₂.isLt heq).1.symm)
    · exact hqt (hfirst1.trans hfirst2.symm)

/-- Negative control (c): dropping `T.wait_eq` on the first remote rank (`eager [c0] cs`)
produces an S4 `DataRace` (`¬ DRF`, `¬ Safe`) AND admits a complete run storing stale
corrupted output `198 ≠ 6 = allGatherGemm` (with `A = 3, B = 1, stale = 99`, `K = 2`)
for every rank count `W = n + 2 ≥ 2` and every destination rank `r`. -/
theorem k17_neg_dropped_wait_races_and_corrupts {n : Nat} (r : Fin (n + 2)) :
    let a : RankTensor (n + 2) (TileIndex [1, 2]) := fun _ _ => 3
    let b : RankTensor (n + 2) (TileIndex [2, 1]) := fun _ _ => 1
    ∃ (q : Fin (n + 2)) (cs : List MultiChunk), q ≠ r ∧
      (k17Layout a b r).chunks = k17Chunk a b r q :: cs ∧
      let bad := (k17Layout a b r).launch k17Env (eager [k17Chunk a b r q] cs)
      ((∃ sched f, Run bad (bad.initial (k17Init a b)) sched f ∧ DataRace bad f.history) ∧
       ¬ DRF bad (k17Init a b) ∧ ¬ Safe bad (k17Init a b)) ∧
      (∃ sched f, Run bad (bad.initial (k17Init a b)) sched f ∧ Complete f ∧
        f.mem.cell (k17CAddr r.val 1 q.val 0) = .real 198 ∧
        VeriTile.Dist.allGatherGemm a b r (finProdFinEquiv (q, (0 : Fin 1)), 0, PUnit.unit) = 6) := by
  intro a b
  have hv := k17_protocol_valid (m := 1) (K := 2) (by decide) (by decide) a b r
  have hfirst := (k17_mem_chunk a b r _).mpr ⟨r + 1, k17_next_ne r, rfl⟩
  have hex : ∃ c cs, (k17Layout a b r).chunks = c :: cs := by
    cases h : (k17Layout a b r).chunks with
    | nil => rw [h] at hfirst; contradiction
    | cons c cs => exact ⟨c, cs, rfl⟩
  obtain ⟨c, cs, hlist⟩ := hex
  obtain ⟨q, hne, rfl⟩ := (k17_mem_chunk a b r c).mp (by rw [hlist]; exact List.mem_cons_self ..)
  have hpay : (k17Chunk a b r q).payload =
      (k17AgAddr r.val 1 2 q.val 0 0, (k17Init a b).cell (k17AgAddr q.val 1 2 q.val 0 0)) ::
      [(k17AgAddr r.val 1 2 q.val 0 1, (k17Init a b).cell (k17AgAddr q.val 1 2 q.val 0 1))] := by
    simp [k17Chunk, List.finRange]
  have hrace := DropWait.dropFirstWait_races (k17Layout a b r) k17Env (k17Init a b) hv hlist hpay
  obtain ⟨sched, f, run, done, hwrite⟩ :=
    DropWait.dropFirstWait_complete_stale (k17Layout a b r) k17Env (k17Init a b) hv hlist
      (k17_disjoint_first a b r q hlist)
  refine ⟨q, cs, hne, hlist, hrace, sched, f, run, done, ?_, ?_⟩
  · have hout : k17CAddr r.val 1 q.val 0 ∈ (k17Chunk a b r q).outputs :=
      (k17_out_iff a b r q _).mpr (.inl ⟨0, rfl⟩)
    rw [hwrite _ hout]
    have nd := k17_outputs_nodup a b r q hne
    have hlen : 0 < (k17Chunk a b r q).outputs.length := by
      simp [k17Chunk]
    have h0 : (k17Chunk a b r q).outputs[(⟨0, hlen⟩ : Fin _)] =
        k17CAddr r.val 1 q.val 0 := by
      by_cases hfirst : q = r + 1 <;> simp [k17Chunk, hfirst, List.finRange]
    rw [← h0, applyCanonical_mem nd ⟨0, hlen⟩ (k17Init a b)]
    dsimp only [k17Chunk, k17TileDot]
    simp only [Nat.zero_lt_one, ↓reduceIte, Fin.sum_univ_two]
    have hs0 := k17Init_remote_stale (m := 1) (K := 2) (by decide) (by decide) a b r q hne 0 0
    have hs1 := k17Init_remote_stale (m := 1) (K := 2) (by decide) (by decide) a b r q hne 0 1
    have hb0 := k17Init_b_cell a b r (0 : Fin 2)
    have hb1 := k17Init_b_cell a b r (1 : Fin 2)
    have hp0 := k17_getD_payload (m := 1) (K := 2) (by decide) a b r q (k17Init a b) 0 0
    have hp1 := k17_getD_payload (m := 1) (K := 2) (by decide) a b r q (k17Init a b) 0 1
    have hgb0 := k17_getD_inputs_b a b r q (k17Init a b) (0 : Fin 2)
    have hgb1 := k17_getD_inputs_b a b r q (k17Init a b) (1 : Fin 2)
    simp only [Fin.val_zero, Fin.val_one] at hs0 hs1 hb0 hb1 hp0 hp1 hgb0 hgb1
    change MemCell.real
      (k17RealVal (((k17Chunk a b r q).payload.map fun pv => (k17Init a b).cell pv.1).getD (0 * 2 + 0) (.of .nat 0)) *
       k17RealVal (((k17Chunk a b r q).inputs.map (k17Init a b).cell).getD 0 (.of .nat 0)) +
       k17RealVal (((k17Chunk a b r q).payload.map fun pv => (k17Init a b).cell pv.1).getD (0 * 2 + 1) (.of .nat 0)) *
       k17RealVal (((k17Chunk a b r q).inputs.map (k17Init a b).cell).getD 1 (.of .nat 0))) = .real 198
    rw [hp0, hp1, hgb0, hgb1, hs0, hs1, hb0, hb1]
    simp only [k17RealVal_real]
    congr 1; norm_num [a, b]
  · rw [allGatherGemm_apply a b r q 0 0, Fin.sum_univ_two]
    norm_num [a, b]

/-- Negative control (a) — Existing finding O3 (`source-read defect`,
`bench/tilelang/overlap/allgather_gemm/REPORT.md`): combines the straddle arithmetic
(`k17_finding_o3_unaligned_straddle` at `M_per_rank = 129, block_M = 128`, where tile
`pid_m = 1` on rank `0` has `owner_rank = 0` yet row `129` belongs to rank `1`) with the
`W = 2, m = 1, K = 2` dropped-wait launch control (`k17_neg_dropped_wait_races_and_corrupts`
at `n = 0`, where omitting rank `1`'s wait yields a `DataRace`, `¬ DRF`, `¬ Safe`, and
corrupted output `198 ≠ 6`). The S4 launch itself is `k17Layout` at `m = 1, K = 2` with the
remote chunk's wait dropped; `198 ≠ 6` does not depend on the `129 / 128` straddling geometry. -/
theorem k17_neg_straddling_tile_o3_race_and_corrupt :
    let a : RankTensor 2 (TileIndex [1, 2]) := fun _ _ => 3
    let b : RankTensor 2 (TileIndex [2, 1]) := fun _ _ => 1
    let r0 : Fin 2 := 0
    let r1 : Fin 2 := 1
    k17OwnerRank 1 128 129 = r0.val ∧
    (1 * 128 + 1) / 129 = r1.val ∧
    (k17Layout a b r0).chunks = [k17Chunk a b r0 r1] ∧
    let straddleNoWait := (k17Layout a b r0).launch k17Env (eager [k17Chunk a b r0 r1] [])
    ((∃ sched f, Run straddleNoWait (straddleNoWait.initial (k17Init a b)) sched f ∧
        DataRace straddleNoWait f.history) ∧
     ¬ DRF straddleNoWait (k17Init a b) ∧ ¬ Safe straddleNoWait (k17Init a b)) ∧
    (∃ sched f, Run straddleNoWait (straddleNoWait.initial (k17Init a b)) sched f ∧ Complete f ∧
      f.mem.cell (k17CAddr 0 1 1 0) = .real 198 ∧
      VeriTile.Dist.allGatherGemm a b r0 (finProdFinEquiv (r1, (0 : Fin 1)), 0, PUnit.unit) = 6) := by
  intro a b r0 r1
  have hchunks : (k17Layout a b r0).chunks = [k17Chunk a b r0 r1] := by
    simp [k17Layout, k17Sources, List.finRange, r0, r1]
  obtain ⟨q, cs, hne, hlist, hrace, hcorrupt⟩ := k17_neg_dropped_wait_races_and_corrupts (n := 0) r0
  rw [hchunks] at hlist
  have hcs : cs = [] := by
    have := List.cons.inj hlist
    exact this.2.symm
  have hq : q = r1 := by
    fin_cases q
    · exact absurd rfl hne
    · rfl
  subst hq; subst hcs
  exact ⟨by decide, by decide, hchunks, hrace, hcorrupt⟩

/-! ### 4.5 Zero-Binder Non-Vacuity Witness on Concrete Dimensions -/

/-- Concrete 2-rank fixture inputs: `A[0] = [[1, 2]]`, `A[1] = [[3, 4]]`. -/
def k17FixtureA : RankTensor 2 (TileIndex [1, 2]) :=
  fun q idx =>
    match q.val, idx.2.1.val with
    | 0, 0 => 1
    | 0, 1 => 2
    | 1, 0 => 3
    | _, _ => 4

/-- Concrete 2-rank fixture weights: `B[0] = [[5], [7]]`, `B[1] = [[2], [6]]`. -/
def k17FixtureB : RankTensor 2 (TileIndex [2, 1]) :=
  fun r idx =>
    match r.val, idx.1.val with
    | 0, 0 => 5
    | 0, 1 => 7
    | 1, 0 => 2
    | _, _ => 6

/-- Zero-binder non-vacuity witness instantiating the K17 swizzle bijection (`4 × 3`,
`group_size_m = 2`, `pid_m_offset = 1`), the positive S4 consumer-producer handoff on
concrete 2-rank dimensions (`C[0] = [19, 43]`, `C[1] = [14, 30]`), and the negative
controls (`O3`, `O4`, and dropped wait `198 ≠ 6`). -/
theorem k17_concrete_nonvacuity_witness :
    -- 1. Concrete swizzle bijection (`num_pid_m = 4, num_pid_n = 3, G = 2, offset = 1`)
    Function.Bijective (k17SwizzleEquiv 4 3 2 1 (by decide) (by decide) (by decide)) ∧
    k17Swizzle 4 3 2 1 0 = (1, 0) ∧
    k17Swizzle 4 3 2 1 11 = (0, 2) ∧
    -- 2. Positive S4 consumer-producer handoff on rank 0 (`C[0] = [19, 43]`)
    DRF (k17Launch k17FixtureA k17FixtureB 0) (k17Init k17FixtureA k17FixtureB) ∧
    ImplementsAll (k17Launch k17FixtureA k17FixtureB 0) (k17Init k17FixtureA k17FixtureB)
      (fun f => f.mem.cell (k17CAddr 0 1 0 0) = .real 19 ∧
                f.mem.cell (k17CAddr 0 1 1 0) = .real 43) ∧
    Completes (k17Launch k17FixtureA k17FixtureB 0) (k17Init k17FixtureA k17FixtureB) ∧
    -- 3. Positive S4 consumer-producer handoff on rank 1 (`C[1] = [14, 30]`)
    DRF (k17Launch k17FixtureA k17FixtureB 1) (k17Init k17FixtureA k17FixtureB) ∧
    ImplementsAll (k17Launch k17FixtureA k17FixtureB 1) (k17Init k17FixtureA k17FixtureB)
      (fun f => f.mem.cell (k17CAddr 1 1 0 0) = .real 14 ∧
                f.mem.cell (k17CAddr 1 1 1 0) = .real 30) ∧
    Completes (k17Launch k17FixtureA k17FixtureB 1) (k17Init k17FixtureA k17FixtureB) := by
  obtain ⟨hdrf0, ⟨hsafe0, hpost0⟩, hcomp0⟩ :=
    k17_consumer_handoff_correct (n := 0) (m := 1) (K := 2) (by decide) (by decide)
      k17FixtureA k17FixtureB 0
  obtain ⟨hdrf1, ⟨hsafe1, hpost1⟩, hcomp1⟩ :=
    k17_consumer_handoff_correct (n := 0) (m := 1) (K := 2) (by decide) (by decide)
      k17FixtureA k17FixtureB 1
  refine ⟨k17Swizzle_bijective 4 3 2 1 (by decide) (by decide) (by decide),
    by decide, by decide, hdrf0, ⟨hsafe0, ?_⟩, hcomp0, hdrf1, ⟨hsafe1, ?_⟩, hcomp1⟩
  · intro sched f run done
    refine ⟨?_, ?_⟩
    · have h := hpost0 sched f run done 0 0
      simp only [Fin.val_zero] at h
      rw [h, allGatherGemm_apply, Fin.sum_univ_two]
      congr 1; norm_num [k17FixtureA, k17FixtureB]
    · have h := hpost0 sched f run done 1 0
      simp only [Fin.val_zero, Fin.val_one] at h
      rw [h, allGatherGemm_apply, Fin.sum_univ_two]
      congr 1; norm_num [k17FixtureA, k17FixtureB]
  · intro sched f run done
    refine ⟨?_, ?_⟩
    · have h := hpost1 sched f run done 0 0
      simp only [Fin.val_zero, Fin.val_one] at h
      rw [h, allGatherGemm_apply, Fin.sum_univ_two]
      congr 1; norm_num [k17FixtureA, k17FixtureB]
    · have h := hpost1 sched f run done 1 0
      simp only [Fin.val_zero, Fin.val_one] at h
      rw [h, allGatherGemm_apply, Fin.sum_univ_two]
      congr 1; norm_num [k17FixtureA, k17FixtureB]

end
end S4Handoff

/-! ## 5. Axiom & Trust-Assumption Audit (Every Public Theorem) -/

#axiomsClean k17_mode_and_noncoherent
#axiomsClean k17_main_ast_audit
#axiomsClean k17_persistent_ast_audit
#axiomsClean k17_getRank_lower
#axiomsClean k17_waitEq_lower
#axiomsClean k17_syncThreads_lower
#axiomsClean k17_aligned_single_owner
#axiomsClean k17_finding_o3_unaligned_straddle
#axiomsClean k17_finding_o4_persistent_zero_divisor
#axiomsClean k17Swizzle_bijective
#axiomsClean k17PersistentTile_bijective
#axiomsClean k17_explicit_sys_scopeConsistent
#axiomsClean k17_consumer_handoff_correct
#axiomsClean k17_consumer_waits_fire
#axiomsClean k17_neg_weak_plain_and_gpu_scope_fail
#axiomsClean k17_neg_dropped_wait_races_and_corrupts
#axiomsClean k17_neg_straddling_tile_o3_race_and_corrupt
#axiomsClean k17_concrete_nonvacuity_witness

/--
info: Trust assumptions used by k17_mode_and_noncoherent:
  none
-/
#guard_msgs in #print_trust_assumptions k17_mode_and_noncoherent

/--
info: Trust assumptions used by k17_main_ast_audit:
  none
-/
#guard_msgs in #print_trust_assumptions k17_main_ast_audit

/--
info: Trust assumptions used by k17_persistent_ast_audit:
  none
-/
#guard_msgs in #print_trust_assumptions k17_persistent_ast_audit

/--
info: Trust assumptions used by k17_getRank_lower:
  none
-/
#guard_msgs in #print_trust_assumptions k17_getRank_lower

/--
info: Trust assumptions used by k17_waitEq_lower:
  none
-/
#guard_msgs in #print_trust_assumptions k17_waitEq_lower

/--
info: Trust assumptions used by k17_syncThreads_lower:
  none
-/
#guard_msgs in #print_trust_assumptions k17_syncThreads_lower

/--
info: Trust assumptions used by k17_aligned_single_owner:
  none
-/
#guard_msgs in #print_trust_assumptions k17_aligned_single_owner

/--
info: Trust assumptions used by k17_finding_o3_unaligned_straddle:
  none
-/
#guard_msgs in #print_trust_assumptions k17_finding_o3_unaligned_straddle

/--
info: Trust assumptions used by k17_finding_o4_persistent_zero_divisor:
  none
-/
#guard_msgs in #print_trust_assumptions k17_finding_o4_persistent_zero_divisor

/--
info: Trust assumptions used by k17Swizzle_bijective:
  none
-/
#guard_msgs in #print_trust_assumptions k17Swizzle_bijective

/--
info: Trust assumptions used by k17PersistentTile_bijective:
  none
-/
#guard_msgs in #print_trust_assumptions k17PersistentTile_bijective

/--
info: Trust assumptions used by k17_explicit_sys_scopeConsistent:
  none
-/
#guard_msgs in #print_trust_assumptions k17_explicit_sys_scopeConsistent

/--
info: Trust assumptions used by k17_consumer_handoff_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k17_consumer_handoff_correct

/--
info: Trust assumptions used by k17_consumer_waits_fire:
  none
-/
#guard_msgs in #print_trust_assumptions k17_consumer_waits_fire

/--
info: Trust assumptions used by k17_neg_weak_plain_and_gpu_scope_fail:
  none
-/
#guard_msgs in #print_trust_assumptions k17_neg_weak_plain_and_gpu_scope_fail

/--
info: Trust assumptions used by k17_neg_dropped_wait_races_and_corrupts:
  none
-/
#guard_msgs in #print_trust_assumptions k17_neg_dropped_wait_races_and_corrupts

/--
info: Trust assumptions used by k17_neg_straddling_tile_o3_race_and_corrupt:
  none
-/
#guard_msgs in #print_trust_assumptions k17_neg_straddling_tile_o3_race_and_corrupt

/--
info: Trust assumptions used by k17_concrete_nonvacuity_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k17_concrete_nonvacuity_witness

end VeriTile.Bench.TileScale.K17AGGemm.Proofs
