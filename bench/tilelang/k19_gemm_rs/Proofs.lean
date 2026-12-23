import bench.tilelang.k19_gemm_rs.References
import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Dist.ScopeCheck
import VeriTile.Dist.Roster
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! # TileScale K19 (`gemm_kernel`) Verification Proofs (#2683 Step 2C-3)

Covers the dedicated TileScale counterpart of K19 (`gemm_kernel.main` from
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:14-74`):

1. **Direct AST inspection of `References.program` + E-TS5 + primitive lowering:**
   Walks the elaborated `References.program` AST directly to extract `.tileScale` mode,
   E-TS5 `noncoherentLoadsAccepted`, `swizzle_2d`, `T.get_rank`, `T.copy` GEMM output store,
   `T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")`,
   last-arriver check `T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1`,
   `T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")`, and the
   absence of `T.sync_threads()` between `T.copy` and `T.atom_add`; lowers the
   extracted primitives through `Scale.Mem.lower` and `Rows.TileScale.*`.
2. **2D swizzle + cyclic rank-offset bijection (symbolic):**
   Proves `Function.Bijective` (with explicit inverse) for arbitrary `G ≥ 1`,
   `numPidM ≥ 1`, `numPidN ≥ 1`, and arbitrary rank offset `offset : Nat`, plus
   the exact per-segment tile cardinality `numPidN * tiledMSize`.
3. **Last-arriver counting-barrier completeness (symbolic for arbitrary `numPidN ≥ 1`, `tiledMSize ≥ 1`):**
   Proves `SoundLaunch`, `DRF`, `NoFault`, per-tile `HB`, `ImplementsAll`,
   `Completes`, and `CanCompleteFromEveryPrefix` on the repaired intra-GPU handoff
   launch (`reach := .global`, zero `CountingEdge`s, CTA-level tile write + GPU
   `acq_rel` counter RMW + GPU `release` scatter store + local GPU `acquire` wait).
4. **Explicit upstream `71e71457` findings and negative controls:**
   - Missing intra-CTA `T.sync_threads()` before `T.atom_add` (stale read + `DataRace`);
   - Upstream release-only `T.atom_add(..., scope="gpu", sem="release")` (no `SyncEdge`
     from earlier CTAs to last arriver; `DataRace` on earlier CTA's tile);
   - GPU-scope `T.st` vs cross-rank consumer (`¬ SyncEdge` across distinct ranks,
     contrasted with positive same-rank `SyncEdge`);
   - Premature threshold (`K - 2` instead of `K - 1`) and weak release (`sem="weak"`).
5. **Zero-binder concrete non-vacuity witness** on concrete dimensions and values.
-/

namespace VeriTile.Bench.TileScaleK19GemmRS.Proofs

open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Triton (MemCell RegionName BlockState)
open scoped BigOperators

/-! ## Section 1: Direct AST Walking of `References.program`, E-TS5, and Primitive Lowering -/

/-- Extract the launch body of `main` from a factory `Program`. -/
def extractMainKernelBody (p : Program) : Option (List Statement) :=
  match p.definition with
  | .factory _ _ prim _ =>
    prim.body.findSome? fun
      | .kernel _ _ body => some body
      | _ => none
  | .direct _ => none

/-- Extract a named `@T.macro` helper from a factory `Program`. -/
def extractMacro (p : Program) (name : Name) : Option Procedure :=
  match p.definition with
  | .factory _ macros _ _ => macros.find? (fun m => m.name == name)
  | .direct _ => none

-- Recursively collect all assignments `dst = callee(args)` in a statement list.
mutual
def collectAssignCalls (callee : Name) : Statement → List (Place × List Argument)
  | .assign dst (.call fn args) => if fn == callee then [(dst, args)] else []
  | .branch _ yes no => collectAssignCallsList callee yes ++ collectAssignCallsList callee no
  | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      collectAssignCallsList callee body
  | _ => []

def collectAssignCallsList (callee : Name) : List Statement → List (Place × List Argument)
  | [] => []
  | s :: ss => collectAssignCalls callee s ++ collectAssignCallsList callee ss
end

-- Recursively collect all statement invocations `callee(args)` in a statement list.
mutual
def collectInvokes (callee : Name) : Statement → List (List Argument)
  | .invoke fn args => if fn == callee then [args] else []
  | .branch _ yes no => collectInvokesList callee yes ++ collectInvokesList callee no
  | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      collectInvokesList callee body
  | _ => []

def collectInvokesList (callee : Name) : List Statement → List (List Argument)
  | [] => []
  | s :: ss => collectInvokes callee s ++ collectInvokesList callee ss
end

-- Recursively collect all `if cond:` branch conditions in a statement list.
mutual
def collectBranchConds : Statement → List Value
  | .branch cond yes no => cond :: (collectBranchCondsList yes ++ collectBranchCondsList no)
  | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      collectBranchCondsList body
  | _ => []

def collectBranchCondsList : List Statement → List Value
  | [] => []
  | s :: ss => collectBranchConds s ++ collectBranchCondsList ss
end

/-- Extract a literal string keyword argument `key = "..."` from an argument list. -/
def extractStrKw (args : List Argument) (key : Name) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

/-- Check whether `T.sync_threads` appears anywhere after `T.copy(C_shared, C[...])`
in the main kernel body (including inside the barrier branch before `T.atom_add`). -/
def hasSyncThreadsAfterCopyToC (p : Program) : Bool :=
  match extractMainKernelBody p with
  | none => Bool.false
  | some body =>
    let tail := body.dropWhile fun
      | .invoke `T.copy [.pos (.ident `C_shared), .pos (.index `C _)] => Bool.false
      | _ => Bool.true
    !(collectInvokesList `T.sync_threads (tail.drop 1)).isEmpty

/-- Extracted `T.atom_add` keyword `scope` from `program`. -/
def extractedAtomAddScope : Option String :=
  match extractMainKernelBody program with
  | some body =>
    match collectAssignCallsList `T.atom_add body with
    | [(_, args)] => extractStrKw args `scope
    | _ => none
  | none => none

/-- Extracted `T.atom_add` keyword `sem` from `program`. -/
def extractedAtomAddSem : Option String :=
  match extractMainKernelBody program with
  | some body =>
    match collectAssignCallsList `T.atom_add body with
    | [(_, args)] => extractStrKw args `sem
    | _ => none
  | none => none

/-- Extracted `T.st` keyword `scope` from `program`. -/
def extractedStScope : Option String :=
  match extractMainKernelBody program with
  | some body =>
    match collectInvokesList `T.st body with
    | [args] => extractStrKw args `scope
    | _ => none
  | none => none

/-- Extracted `T.st` keyword `sem` from `program`. -/
def extractedStSem : Option String :=
  match extractMainKernelBody program with
  | some body =>
    match collectInvokesList `T.st body with
    | [args] => extractStrKw args `sem
    | _ => none
  | none => none

/-- Extracted last-arriver threshold condition from `program`. -/
def expectedThresholdCond : Value :=
  .binary .eq
    (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `val [.atIndex (.integer 0)])])
    (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1))

theorem program_mode_and_ets5 :
    program.mode = .tileScale ∧
    program.noncoherentLoadsAccepted = Bool.true ∧
    program.noncoherentViolations = [] := by
  refine ⟨rfl, ?_, ?_⟩ <;> decide +kernel

theorem program_extracts_k19_ast :
    (extractMacro program `swizzle_2d).map Procedure.params =
      some [.required `tile_id, .required `num_pid_m, .required `num_pid_n] ∧
    (extractMainKernelBody program).map (collectAssignCallsList `T.get_rank) =
      some [(.variable `local_rank, [])] ∧
    (extractMainKernelBody program).map (collectInvokesList `T.copy) =
      some [
        [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.ident `block_M)),
                          .atIndex (.binary .mul (.ident `k) (.ident `block_K))]),
         .pos (.ident `A_shared)],
        [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.ident `block_K)),
                          .atIndex (.binary .mul (.ident `pid_n) (.ident `block_N))]),
         .pos (.ident `B_shared)],
        [.pos (.ident `C_local), .pos (.ident `C_shared)],
        [.pos (.ident `C_shared),
         .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.ident `block_M)),
                          .atIndex (.binary .mul (.ident `pid_n) (.ident `block_N))])]] ∧
    extractedAtomAddScope = some "gpu" ∧
    extractedAtomAddSem = some "release" ∧
    (extractMainKernelBody program).map collectBranchCondsList =
      some [.binary .le (.ident `segment) (.ident `segment_end), expectedThresholdCond] ∧
    extractedStScope = some "gpu" ∧
    extractedStSem = some "release" ∧
    hasSyncThreadsAfterCopyToC program = Bool.false :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Lower the exact `T.get_rank`, `T.atom_add`, and `T.st` strings extracted directly
from `References.program` through `Rows.TileScale.*` and `Scale.Mem.lower`, alongside
the repaired `acq_rel` counter update and local GPU `acquire` wait. -/
theorem extracted_primitives_lower (args : Args) (cnt sig : Addr) :
    Rows.TileScale.«get_rank».instantiate args = some (.events []) ∧
    (do
      let sc ← extractedAtomAddScope
      let sm ← extractedAtomAddSem
      Mem.lower .tileScale71e7145 .atomAdd sc sm { args with cells := [cnt] }) =
      some (.lanes [[.access .update cnt (.atomic .gpu .release)]]) ∧
    (do
      let sc ← extractedStScope
      let sm ← extractedStSem
      Mem.lower .tileScale71e7145 .st sc sm { args with cells := [sig] }) =
      some (.lanes [[.access .store sig (.atomic .gpu .release)]]) ∧
    Mem.lower .tileScale71e7145 .atomAdd "gpu" "acq_rel" { args with cells := [cnt] } =
      some (.lanes [[.access .update cnt (.atomic .gpu .acqRel)]]) ∧
    Comm.lowerWait .eq "gpu" "acquire" { args with word := sig, value := 1 } =
      some (.events [.wait (.word sig) .eq 1 (.atomic .gpu .acquire)]) :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-! ## Section 2: 2D Swizzle + Cyclic Rank-Offset Bijection (Symbolic) -/

/-- Exact 2D group swizzle from `gemm_rs_producer.py:19-26` (`GROUP_SIZE_M = G`). -/
def swizzle2d (G numPidM numPidN tileId : Nat) : Nat × Nat :=
  let numPidInGroup := G * numPidN
  let groupId := tileId / numPidInGroup
  let firstPidM := groupId * G
  let groupSizeM := min (numPidM - firstPidM) G
  let pidM := firstPidM + (tileId % groupSizeM)
  let pidN := (tileId % numPidInGroup) / groupSizeM
  (pidM, pidN)

/-- Explicit inverse of `swizzle2d`. -/
def swizzle2dInv (G numPidM numPidN pidM pidN : Nat) : Nat :=
  let groupId := pidM / G
  let firstPidM := groupId * G
  let groupSizeM := min (numPidM - firstPidM) G
  let mOff := pidM - firstPidM
  let base := groupId * (G * numPidN)
  let r := (mOff + groupSizeM - base % groupSizeM) % groupSizeM
  base + pidN * groupSizeM + r

/-- Exact rank-offset swizzled tile coordinates from `gemm_rs_producer.py:47-49`. -/
def k19TileCoords (G numPidM numPidN offset tileId : Nat) : Nat × Nat :=
  let (pidM_, pidN) := swizzle2d G numPidM numPidN tileId
  ((pidM_ + offset) % numPidM, pidN)

/-- Explicit inverse of `k19TileCoords`. -/
def k19TileCoordsInv (G numPidM numPidN offset pidM pidN : Nat) : Nat :=
  let pidM_ := (pidM + numPidM - offset % numPidM) % numPidM
  swizzle2dInv G numPidM numPidN pidM_ pidN

private theorem mod_shift_cancel {m a r : Nat} (hr : r < m) :
    ((a % m + r) % m + m - a % m) % m = r := by
  have hm : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have ha : a % m < m := Nat.mod_lt a hm
  by_cases hsum : a % m + r < m
  · rw [Nat.mod_eq_of_lt hsum]
    have h1 : a % m + r + m - a % m = r + m := by omega
    rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hr]
  · have hlt : a % m + r - m < m := by omega
    have hmod : (a % m + r) % m = a % m + r - m := by
      have hge : m ≤ a % m + r := Nat.le_of_not_lt hsum
      have := Nat.mod_eq_sub_mod hge
      rw [this, Nat.mod_eq_of_lt hlt]
    rw [hmod]
    have h2 : a % m + r - m + m - a % m = r := by omega
    rw [h2, Nat.mod_eq_of_lt hr]

private theorem mod_shift_uncancel {m a x : Nat} (hx : x < m) :
    (a % m + (x + m - a % m) % m) % m = x := by
  have hm : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le x) hx
  have ha : a % m < m := Nat.mod_lt a hm
  by_cases hlt : x < a % m
  · have h1 : x + m - a % m < m := by omega
    rw [Nat.mod_eq_of_lt h1]
    have h2 : a % m + (x + m - a % m) = x + m := by omega
    rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt hx]
  · have hge : m ≤ x + m - a % m := by omega
    have hsub : x + m - a % m - m = x - a % m := by omega
    have hlt' : x - a % m < m := by omega
    have hmod : (x + m - a % m) % m = x - a % m := by
      rw [Nat.mod_eq_sub_mod hge, hsub, Nat.mod_eq_of_lt hlt']
    rw [hmod]
    have h2 : a % m + (x - a % m) = x := by omega
    rw [h2, Nat.mod_eq_of_lt hx]

private theorem swizzle2d_bounds {G numPidM numPidN tileId : Nat}
    (hG : 0 < G) (hN : 0 < numPidN) (ht : tileId < numPidM * numPidN) :
    (swizzle2d G numPidM numPidN tileId).1 < numPidM ∧
    (swizzle2d G numPidM numPidN tileId).2 < numPidN := by
  unfold swizzle2d
  dsimp only
  set numPidInGroup := G * numPidN
  set groupId := tileId / numPidInGroup
  set firstPidM := groupId * G
  set groupSizeM := min (numPidM - firstPidM) G
  have hgnPos : 0 < numPidInGroup := Nat.mul_pos hG hN
  have hle : firstPidM * numPidN ≤ tileId := by
    have := Nat.div_mul_le_self tileId numPidInGroup
    simpa [firstPidM, numPidInGroup, Nat.mul_assoc] using this
  have hfirstLt : firstPidM < numPidM := by
    have hmul : firstPidM * numPidN < numPidM * numPidN := Nat.lt_of_le_of_lt hle ht
    exact Nat.lt_of_mul_lt_mul_right hmul
  have hgsPos : 0 < groupSizeM := by
    simp only [groupSizeM]
    exact lt_min (Nat.sub_pos_of_lt hfirstLt) hG
  have hremLt : tileId % numPidInGroup < groupSizeM * numPidN := by
    by_cases hmin : numPidM - firstPidM ≤ G
    · have hgs : groupSizeM = numPidM - firstPidM := min_eq_left hmin
      rw [hgs]
      have hdiv : numPidInGroup * groupId + tileId % numPidInGroup = tileId :=
        Nat.div_add_mod tileId numPidInGroup
      have hmulEq : numPidInGroup * groupId = firstPidM * numPidN := by
        dsimp only [numPidInGroup, firstPidM]
        calc G * numPidN * groupId = groupId * (G * numPidN) := Nat.mul_comm _ _
          _ = groupId * G * numPidN := (Nat.mul_assoc groupId G numPidN).symm
      have hsub : (numPidM - firstPidM) * numPidN = numPidM * numPidN - firstPidM * numPidN :=
        Nat.sub_mul numPidM firstPidM numPidN
      omega
    · have hgs : groupSizeM = G := min_eq_right (Nat.le_of_not_le hmin)
      rw [hgs]
      exact Nat.mod_lt tileId hgnPos
  refine ⟨?_, ?_⟩
  · have hmodLt : tileId % groupSizeM < groupSizeM := Nat.mod_lt tileId hgsPos
    have hgsLe : groupSizeM ≤ numPidM - firstPidM := min_le_left _ _
    omega
  · exact (Nat.div_lt_iff_lt_mul hgsPos).mpr (by simpa [Nat.mul_comm] using hremLt)

private theorem swizzle2dInv_bounds {G numPidM numPidN pidM pidN : Nat}
    (hG : 0 < G) (hm : pidM < numPidM) (hn : pidN < numPidN) :
    swizzle2dInv G numPidM numPidN pidM pidN < numPidM * numPidN := by
  unfold swizzle2dInv
  dsimp only
  set groupId := pidM / G
  set firstPidM := groupId * G
  set groupSizeM := min (numPidM - firstPidM) G
  have hfirstLe : firstPidM ≤ pidM := by
    simpa [firstPidM, Nat.mul_comm] using Nat.mul_div_le pidM G
  have hfirstLt : firstPidM < numPidM := Nat.lt_of_le_of_lt hfirstLe hm
  have hgsPos : 0 < groupSizeM := lt_min (Nat.sub_pos_of_lt hfirstLt) hG
  have hrLt : (pidM - firstPidM + groupSizeM - groupId * (G * numPidN) % groupSizeM) % groupSizeM <
      groupSizeM := Nat.mod_lt _ hgsPos
  have hremLt : pidN * groupSizeM +
      (pidM - firstPidM + groupSizeM - groupId * (G * numPidN) % groupSizeM) % groupSizeM <
      numPidN * groupSizeM := by
    have h1 : (pidN + 1) * groupSizeM ≤ numPidN * groupSizeM :=
      Nat.mul_le_mul_right groupSizeM hn
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hgsLe : groupSizeM ≤ numPidM - firstPidM := min_le_left _ _
  have hmul : groupId * (G * numPidN) = firstPidM * numPidN := by
    simp [firstPidM, Nat.mul_assoc]
  have hsum : firstPidM * numPidN + numPidN * groupSizeM ≤ numPidM * numPidN := by
    have h1 : firstPidM + groupSizeM ≤ numPidM := by omega
    have h2 : (firstPidM + groupSizeM) * numPidN ≤ numPidM * numPidN :=
      Nat.mul_le_mul_right numPidN h1
    rw [Nat.add_mul] at h2
    simpa [Nat.mul_comm] using h2
  omega

private theorem swizzle2dInv_swizzle2d {G numPidM numPidN tileId : Nat}
    (hG : 0 < G) (hN : 0 < numPidN) (ht : tileId < numPidM * numPidN) :
    let (pM, pN) := swizzle2d G numPidM numPidN tileId
    swizzle2dInv G numPidM numPidN pM pN = tileId := by
  dsimp only [swizzle2d, swizzle2dInv]
  set numPidInGroup := G * numPidN
  set groupId := tileId / numPidInGroup
  set firstPidM := groupId * G
  set groupSizeM := min (numPidM - firstPidM) G
  have hgnPos : 0 < numPidInGroup := Nat.mul_pos hG hN
  have hle : firstPidM * numPidN ≤ tileId := by
    have := Nat.div_mul_le_self tileId numPidInGroup
    simpa [firstPidM, numPidInGroup, Nat.mul_assoc] using this
  have hfirstLt : firstPidM < numPidM :=
    Nat.lt_of_mul_lt_mul_right (Nat.lt_of_le_of_lt hle ht)
  have hgsPos : 0 < groupSizeM := lt_min (Nat.sub_pos_of_lt hfirstLt) hG
  have hgsLeG : groupSizeM ≤ G := min_le_right _ _
  have hmodLtG : tileId % groupSizeM < G := Nat.lt_of_lt_of_le (Nat.mod_lt tileId hgsPos) hgsLeG
  have hgidEq : (firstPidM + tileId % groupSizeM) / G = groupId := by
    rw [show firstPidM = G * groupId from Nat.mul_comm groupId G]
    rw [Nat.mul_add_div hG, Nat.div_eq_of_lt hmodLtG, Nat.add_zero]
  simp only [hgidEq]
  have hmOff : firstPidM + tileId % groupSizeM - firstPidM = tileId % groupSizeM :=
    Nat.add_sub_cancel_left _ _
  rw [hmOff]
  set base := groupId * numPidInGroup
  set rem := tileId % numPidInGroup
  have htileEq : tileId = base + rem := by
    have := Nat.div_add_mod tileId numPidInGroup
    simpa [base, rem, groupId, Nat.mul_comm] using this.symm
  set pN := rem / groupSizeM
  set r0 := rem % groupSizeM
  have hremEq : rem = pN * groupSizeM + r0 := by
    have := Nat.div_add_mod rem groupSizeM
    simpa [pN, r0, Nat.mul_comm] using this.symm
  have hmodTile : tileId % groupSizeM = (base % groupSizeM + r0) % groupSizeM := by
    rw [htileEq, hremEq, show base + (pN * groupSizeM + r0) = (base + r0) + pN * groupSizeM by omega]
    rw [Nat.add_mul_mod_self_right, Nat.add_mod, Nat.mod_eq_of_lt (Nat.mod_lt rem hgsPos)]
  have hr0Lt : r0 < groupSizeM := Nat.mod_lt rem hgsPos
  have hrEq : (tileId % groupSizeM + groupSizeM - base % groupSizeM) % groupSizeM = r0 := by
    rw [hmodTile]
    exact mod_shift_cancel hr0Lt
  change base + pN * groupSizeM +
      (tileId % groupSizeM + groupSizeM - base % groupSizeM) % groupSizeM = tileId
  rw [hrEq]
  omega

private theorem swizzle2d_swizzle2dInv {G numPidM numPidN pidM pidN : Nat}
    (hG : 0 < G) (hm : pidM < numPidM) (hn : pidN < numPidN) :
    swizzle2d G numPidM numPidN (swizzle2dInv G numPidM numPidN pidM pidN) = (pidM, pidN) := by
  dsimp only [swizzle2d, swizzle2dInv]
  set numPidInGroup := G * numPidN
  set groupId := pidM / G
  set firstPidM := groupId * G
  set groupSizeM := min (numPidM - firstPidM) G
  set mOff := pidM - firstPidM
  set base := groupId * numPidInGroup
  set r := (mOff + groupSizeM - base % groupSizeM) % groupSizeM
  have hfirstLe : firstPidM ≤ pidM := by
    simpa [firstPidM, Nat.mul_comm] using Nat.mul_div_le pidM G
  have hfirstLt : firstPidM < numPidM := Nat.lt_of_le_of_lt hfirstLe hm
  have hgsPos : 0 < groupSizeM := lt_min (Nat.sub_pos_of_lt hfirstLt) hG
  have hmOffLt : mOff < groupSizeM := by
    have h1 : mOff < numPidM - firstPidM := by omega
    have h2 : mOff < G := by
      have hdm : G * groupId + pidM % G = pidM := Nat.div_add_mod pidM G
      have hmodLt : pidM % G < G := Nat.mod_lt pidM hG
      have hmul : firstPidM = G * groupId := Nat.mul_comm _ _
      omega
    exact lt_min h1 h2
  have hrLt : r < groupSizeM := Nat.mod_lt _ hgsPos
  have hremLt : pidN * groupSizeM + r < numPidInGroup := by
    have h1 : (pidN + 1) * groupSizeM ≤ numPidN * groupSizeM :=
      Nat.mul_le_mul_right groupSizeM hn
    have h2 : numPidN * groupSizeM ≤ numPidN * G :=
      Nat.mul_le_mul_left numPidN (min_le_right _ _)
    rw [Nat.add_mul, Nat.one_mul] at h1
    have h3 : numPidN * G = numPidInGroup := Nat.mul_comm _ _
    omega
  have hgnPos : 0 < numPidInGroup := Nat.lt_of_le_of_lt (Nat.zero_le _) hremLt
  have hdiv : (base + pidN * groupSizeM + r) / numPidInGroup = groupId := by
    rw [show base + pidN * groupSizeM + r = numPidInGroup * groupId + (pidN * groupSizeM + r) by
      simp [base, Nat.mul_comm, Nat.add_assoc]]
    rw [Nat.mul_add_div hgnPos, Nat.div_eq_of_lt hremLt, Nat.add_zero]
  have hmod : (base + pidN * groupSizeM + r) % numPidInGroup = pidN * groupSizeM + r := by
    rw [show base + pidN * groupSizeM + r = numPidInGroup * groupId + (pidN * groupSizeM + r) by
      simp [base, Nat.mul_comm, Nat.add_assoc]]
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hremLt]
  have hpN : (pidN * groupSizeM + r) / groupSizeM = pidN := by
    rw [show pidN * groupSizeM + r = groupSizeM * pidN + r by rw [Nat.mul_comm]]
    rw [Nat.mul_add_div hgsPos, Nat.div_eq_of_lt hrLt, Nat.add_zero]
  have hpMmod : (base + pidN * groupSizeM + r) % groupSizeM = mOff := by
    rw [show base + pidN * groupSizeM + r = (base + r) + pidN * groupSizeM by omega]
    rw [Nat.add_mul_mod_self_right, Nat.add_mod, Nat.mod_eq_of_lt hrLt]
    exact mod_shift_uncancel hmOffLt
  apply Prod.ext
  · change (base + pidN * groupSizeM + r) / numPidInGroup * G +
        (base + pidN * groupSizeM + r) % min (numPidM - (base + pidN * groupSizeM + r) / numPidInGroup * G) G = pidM
    rw [hdiv]
    change firstPidM + (base + pidN * groupSizeM + r) % groupSizeM = pidM
    rw [hpMmod]
    omega
  · change (base + pidN * groupSizeM + r) % numPidInGroup /
        min (numPidM - (base + pidN * groupSizeM + r) / numPidInGroup * G) G = pidN
    rw [hdiv, hmod]
    exact hpN

/-- Total equivalence `Fin (numPidM * numPidN) ≃ Fin numPidM × Fin numPidN` given by
`swizzle_2d` followed by the cyclic rank offset `(pid_m_ + offset) % num_pid_m`. -/
def k19TileEquiv (G numPidM numPidN offset : Nat) (hG : 0 < G) (hM : 0 < numPidM) (hN : 0 < numPidN) :
    Fin (numPidM * numPidN) ≃ Fin numPidM × Fin numPidN where
  toFun bid :=
    let c := k19TileCoords G numPidM numPidN offset bid.val
    (⟨c.1, Nat.mod_lt _ hM⟩, ⟨c.2, (swizzle2d_bounds hG hN bid.isLt).2⟩)
  invFun p :=
    ⟨k19TileCoordsInv G numPidM numPidN offset p.1.val p.2.val,
     swizzle2dInv_bounds hG (Nat.mod_lt _ hM) p.2.isLt⟩
  left_inv bid := by
    apply Fin.ext
    dsimp only [k19TileCoords, k19TileCoordsInv]
    have hbm := (swizzle2d_bounds hG hN bid.isLt).1
    have hshift :
        ((swizzle2d G numPidM numPidN bid.val).1 + offset) % numPidM =
        (offset % numPidM + (swizzle2d G numPidM numPidN bid.val).1) % numPidM := by
      rw [Nat.add_comm, Nat.add_mod, Nat.mod_eq_of_lt hbm]
    rw [hshift, mod_shift_cancel hbm]
    exact swizzle2dInv_swizzle2d hG hN bid.isLt
  right_inv p := by
    rcases p with ⟨⟨pm, hpm⟩, ⟨pn, hpn⟩⟩
    apply Prod.ext <;> apply Fin.ext
    · dsimp only [k19TileCoords, k19TileCoordsInv]
      have hsw := swizzle2d_swizzle2dInv hG (Nat.mod_lt (pm + numPidM - offset % numPidM) hM) hpn
      rw [hsw]
      dsimp only
      have h1 : ((pm + numPidM - offset % numPidM) % numPidM + offset) % numPidM =
          (offset % numPidM + (pm + numPidM - offset % numPidM) % numPidM) % numPidM := by
        rw [Nat.add_comm, Nat.add_mod, Nat.mod_mod]
      rw [h1, mod_shift_uncancel hpm]
    · dsimp only [k19TileCoords, k19TileCoordsInv]
      have hsw := swizzle2d_swizzle2dInv hG (Nat.mod_lt (pm + numPidM - offset % numPidM) hM) hpn
      rw [hsw]

/-- Every tile `(pid_m, pid_n)` is produced by a unique CTA `bid ∈ Fin (numPidM * numPidN)`
with zero duplicates and zero omissions, for arbitrary `G ≥ 1`, `numPidM ≥ 1`, `numPidN ≥ 1`,
and arbitrary rank offset `offset`. -/
theorem k19TileCoords_bijective (G numPidM numPidN offset : Nat)
    (hG : 0 < G) (hM : 0 < numPidM) (hN : 0 < numPidN) :
    Function.Bijective (k19TileEquiv G numPidM numPidN offset hG hM hN) :=
  (k19TileEquiv G numPidM numPidN offset hG hM hN).bijective

/-- Exact per-segment tile cardinality: when `numPidM = numLocalRank * tiledMSize`,
every segment `s : Fin numLocalRank` receives exactly `numPidN * tiledMSize` distinct CTAs
from the swizzled grid, matching `num_pid_n * tiled_m_size` at `gemm_rs_producer.py:71`. -/
theorem segment_tile_count (G numLocalRank tiledMSize numPidN offset : Nat)
    (hG : 0 < G) (hR : 0 < numLocalRank) (hT : 0 < tiledMSize) (hN : 0 < numPidN)
    (s : Fin numLocalRank) :
    (Finset.univ.filter fun bid : Fin ((numLocalRank * tiledMSize) * numPidN) =>
      (k19TileEquiv G (numLocalRank * tiledMSize) numPidN offset hG (Nat.mul_pos hR hT) hN bid).1.val /
        tiledMSize = s.val).card = numPidN * tiledMSize := by
  let e := k19TileEquiv G (numLocalRank * tiledMSize) numPidN offset hG (Nat.mul_pos hR hT) hN
  have hbij : (Finset.univ.filter fun bid : Fin ((numLocalRank * tiledMSize) * numPidN) =>
      (e bid).1.val / tiledMSize = s.val).card =
      (Finset.univ : Finset (Fin numPidN × Fin tiledMSize)).card := by
    refine Finset.card_bij
      (fun bid _ => ((e bid).2, ⟨(e bid).1.val % tiledMSize, Nat.mod_lt _ hT⟩))
      (fun _ _ => Finset.mem_univ _) ?_ ?_
    · intro b1 hb1 b2 hb2 heq
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hb1 hb2
      have h2 : (e b1).2 = (e b2).2 := congrArg Prod.fst heq
      have hmod : (e b1).1.val % tiledMSize = (e b2).1.val % tiledMSize :=
        congrArg (fun x => x.2.val) heq
      have h1 : (e b1).1 = (e b2).1 := by
        apply Fin.ext
        have d1 := Nat.div_add_mod (e b1).1.val tiledMSize
        have d2 := Nat.div_add_mod (e b2).1.val tiledMSize
        rw [hb1] at d1; rw [hb2] at d2; omega
      exact e.injective (Prod.ext h1 h2)
    · rintro ⟨pn, tm⟩ _
      have hpmLt : s.val * tiledMSize + tm.val < numLocalRank * tiledMSize := by
        have h1 : (s.val + 1) * tiledMSize ≤ numLocalRank * tiledMSize :=
          Nat.mul_le_mul_right tiledMSize s.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      let target : Fin (numLocalRank * tiledMSize) × Fin numPidN :=
        (⟨s.val * tiledMSize + tm.val, hpmLt⟩, pn)
      refine ⟨e.symm target, ?_, ?_⟩
      · simp only [Finset.mem_filter, Finset.mem_univ, true_and, e.apply_symm_apply, target]
        rw [Nat.mul_comm s.val tiledMSize, Nat.mul_add_div hT, Nat.div_eq_of_lt tm.isLt, Nat.add_zero]
      · simp only [e.apply_symm_apply, target]
        apply Prod.ext
        · rfl
        · apply Fin.ext
          dsimp only
          rw [Nat.mul_comm s.val tiledMSize, Nat.mul_add_mod, Nat.mod_eq_of_lt tm.isLt]
  rw [hbij, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]

/-! ## Section 3: Symbolic Last-Arriver Counting-Barrier S4 Handoff (`numPidN ≥ 1`, `tiledMSize ≥ 1`) -/

noncomputable section

/-- Concrete `CellWrites` backed by `Function.update`. -/
def putCellWrites : CellWrites where
  put s p v := { s with cell := Function.update s.cell p v }
  read_same s p v := by simp
  read_other s p q v hne := by simp [Function.update_of_ne hne]
  local_frame s p v a := by
    simp only [DistState.SameLocal]
    cases a <;> rfl
  commute s p q u v hne := by
    cases s
    simp only [DistState.mk.injEq, and_true, true_and]
    funext x
    by_cases h1 : x = p
    · subst h1; simp [hne]
    · by_cases h2 : x = q
      · subst h2; simp [Ne.symm hne]
      · simp [h1, h2]

/-- Read an exact real payload stored in a `MemCell`, defaulting to `0`. -/
def readRealCell (v : MemCell) : ℝ :=
  match v.readAs .real with
  | some (some x) => x
  | _ => 0

/-- Atomic uint32-like increment on a `.of .nat` cell. -/
def addOneCell : MemCell → MemCell
  | .of .nat n => .of .nat (n + 1)
  | c => c

/-- Extract the old natural count returned by `Fire.update`. -/
def oldNatOf (vs : List (Option MemCell)) : Nat :=
  match vs with
  | [some cell] => (cell.readAs .nat).getD 0
  | _ => 0

private theorem setView_self (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  cases a with
  | rank _ => rfl
  | cta c => exact σ.setBlock_block c.rank c.pid
  | group c g => exact σ.setSubView_subView (.group c g)
  | thread c g t => exact σ.setSubView_subView (.thread c g t)

/-- Zero-footprint idle segment owned by `a`. -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound := by
  refine ⟨fun _ _ h _ _ => by cases h; rfl,
    fun σ _ h => by
      cases h
      exact ⟨⟨σ.view a, (setView_self σ a).symm⟩, fun _ _ _ => rfl⟩,
    fun σ₁ σ₂ _ hloc => ⟨rfl, rfl, fun σ₁' h1 => by
      cases h1; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩

/-- Single-cell write segment through `DistState.setView`, sound for any CTA, group,
or thread agent writing a visible global cell as a function of `readSet`. -/
def singleWriteSeg (a : Agent) (readSet : Set Addr) (target : Addr)
    (eval : DistState → MemCell) : Segment where
  agent := a
  run σ :=
    some (σ.setView a { σ.view a with
      mem := fun n i =>
        if ViewName.address a n i = target then eval σ else (σ.view a).mem n i })
  reads _ := readSet
  writes _ := {target}

private theorem setView_single_cell {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (target : Addr) (hvis : ViewName.Visible a target) (v : MemCell) (p : Addr) :
    (σ.setView a { σ.view a with
      mem := fun n i =>
        if ViewName.address a n i = target then v else (σ.view a).mem n i }).cell p =
      if p = target then v else σ.cell p := by
  rw [DistState.setView_eq_setSubView]
  by_cases hp : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible σ ha _ p hp]
    dsimp only
    have haddr : ViewName.address a (ViewName.name a p hp) p.offset = p :=
      ViewName.address_name a p hp
    rw [haddr]
    split_ifs with hpt
    · rfl
    · rw [DistState.view_eq_subView]
      exact DistState.subView_mem_visible σ ha p hp
  · rw [DistState.cell_setSubView_of_not_visible σ a _ p hp]
    have hne : p ≠ target := fun h => hp (h ▸ hvis)
    simp [hne]

private theorem sameLocal_setView_same_regs {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (m : RegionName → Nat → MemCell) (b : Agent) :
    DistState.SameLocal b σ (σ.setView a { σ.view a with mem := m }) := by
  by_cases hba : b = a
  · subst hba
    unfold DistState.SameLocal
    cases b with
    | rank _ => cases ha
    | cta c' =>
      simp only [DistState.view, DistState.setView, DistState.block_setBlock]
      rfl
    | group c' g =>
      simp only [DistState.view, DistState.setView]
      rw [DistState.subView_setSubView σ ha]
      cases ha; rfl
    | thread c' g t =>
      simp only [DistState.view, DistState.setView]
      rw [DistState.subView_setSubView σ ha]
      cases ha; rfl
  · exact DistState.sameLocal_setView_ne σ hba _

theorem singleWriteSeg_footprintSound {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (readSet : Set Addr) (target : Addr) (hvis : ViewName.Visible a target)
    (eval : DistState → MemCell)
    (hdep : ∀ σ₁ σ₂, DistState.AgreesOn readSet σ₁ σ₂ → eval σ₁ = eval σ₂) :
    (singleWriteSeg a readSet target eval).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun p hnot
    simp only [singleWriteSeg, Option.some.injEq] at hrun
    subst hrun
    rw [setView_single_cell ha σ target hvis (eval σ) p]
    have hne : p ≠ target := by simpa [singleWriteSeg] using hnot
    simp [hne]
  · intro σ σ' hrun
    simp only [singleWriteSeg, Option.some.injEq] at hrun
    subst hrun
    exact ⟨⟨_, rfl⟩, fun b _ _ => sameLocal_setView_same_regs ha σ _ b⟩
  · intro σ₁ σ₂ hag hloc
    refine ⟨rfl, rfl, fun σ₁' hrun1 => ?_⟩
    simp only [singleWriteSeg, Option.some.injEq] at hrun1
    subst hrun1
    refine ⟨_, rfl, ?_, ?_⟩
    · intro p hp
      have hpt : p = target := by simpa [singleWriteSeg] using hp
      subst p
      rw [setView_single_cell ha σ₁ target hvis (eval σ₁) target,
          setView_single_cell ha σ₂ target hvis (eval σ₂) target]
      simp [hdep σ₁ σ₂ hag]
    · have hl1 := sameLocal_setView_same_regs ha σ₁
        (fun n i => if ViewName.address a n i = target then eval σ₁ else (σ₁.view a).mem n i) a
      have hl2 := sameLocal_setView_same_regs ha σ₂
        (fun n i => if ViewName.address a n i = target then eval σ₂ else (σ₂.view a).mem n i) a
      unfold DistState.SameLocal at hloc hl1 hl2 ⊢
      dsimp only [singleWriteSeg] at hloc ⊢
      have hr1 := (congrArg BlockState.regs hl1).symm
      have hp1 := (congrArg BlockState.pids hl1).symm
      have hu1 := (congrArg BlockState.undef hl1).symm
      have hn1 := (congrArg BlockState.numPids hl1).symm
      have hr2 := congrArg BlockState.regs hl2
      have hp2 := congrArg BlockState.pids hl2
      have hu2 := congrArg BlockState.undef hl2
      have hn2 := congrArg BlockState.numPids hl2
      have hr0 := congrArg BlockState.regs hloc
      have hp0 := congrArg BlockState.pids hloc
      have hu0 := congrArg BlockState.undef hloc
      have hn0 := congrArg BlockState.numPids hloc
      dsimp only at hr1 hp1 hu1 hn1 hr2 hp2 hu2 hn2 hr0 hp0 hu0 hn0
      generalize hB1 : (σ₁.setView a { σ₁.view a with
        mem := fun n i => if ViewName.address a n i = target then eval σ₁ else (σ₁.view a).mem n i }).view a = B1 at hr1 hp1 hu1 hn1 ⊢
      generalize hB2 : (σ₂.setView a { σ₂.view a with
        mem := fun n i => if ViewName.address a n i = target then eval σ₂ else (σ₂.view a).mem n i }).view a = B2 at hr2 hp2 hu2 hn2 ⊢
      cases B1; cases B2
      dsimp only at hr1 hp1 hu1 hn1 hr2 hp2 hu2 hn2 hr0 hp0 hu0 hn0 ⊢
      have hr := hr1.trans (hr0.trans hr2)
      have hp := hp1.trans (hp0.trans hp2)
      have hu := hu1.trans (hu0.trans hu2)
      have hn := hn1.trans (hn0.trans hn2)
      subst hr; subst hp; subst hu; subst hn; rfl

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Physical addresses on rank `r`, segment `s`, with `K = numPidN * tiledMSize` tiles. -/
def tileAddr (r : Rank) (s K : Nat) (i : Fin K) : Addr := ⟨.global r, ⟨"C"⟩, s * K + i.val⟩
def counterAddr (r : Rank) (s : Nat) : Addr := ⟨.global r, ⟨"counter_signal_buf"⟩, s⟩
def scatterAddr (r : Rank) (s : Nat) : Addr := ⟨.global r, ⟨"scatter_signal_buf"⟩, s⟩
def outAddr (r : Rank) (s : Nat) : Addr := ⟨.global r, ⟨"rs_out"⟩, s⟩

theorem tileAddr_inj {r s K} {i j : Fin K} (h : tileAddr r s K i = tileAddr r s K j) : i = j := by
  have ho : s * K + i.val = s * K + j.val := congrArg Addr.offset h
  exact Fin.ext (by omega)

/-- Producer CTA `i : Fin K` and intra-GPU consumer CTA on rank `r`. -/
def prodCta (r : Rank) (i : Nat) : Cta := ⟨r, [i]⟩
def prodAgent (r : Rank) (i : Nat) : Agent := .cta (prodCta r i)
def consCta (r : Rank) (K : Nat) : Cta := ⟨r, [K]⟩
def consAgent (r : Rank) (K : Nat) : Agent := .cta (consCta r K)

theorem prodAgent_inj {r i j} (h : prodAgent r i = prodAgent r j) : i = j := by
  cases h; rfl

theorem prodAgent_ne_consAgent {r K} (i : Fin K) : prodAgent r i.val ≠ consAgent r K := by
  intro h
  have : i.val = K := prodAgent_inj h
  omega

/-- Program counter for the symbolic-`K` K19 counting-barrier handoff launch. -/
inductive K19PC where
  | pWrite
  | pSignal
  | pDone
  | cWait
  | cRead
  deriving DecidableEq

/-- Counter RMW emission for producer CTA `i` with configurable memory order. -/
def prodAddEmit (r : Rank) (s i : Nat) (ord : MemOrder) : Emission :=
  ⟨prodAgent r i, .access .update (counterAddr r s) (.atomic .gpu ord), .update addOneCell⟩

/-- Scatter-signal release store emission for producer CTA `i` with configurable mode. -/
def prodSignalEmit (r : Rank) (s i : Nat) (mode : Dist.Mode) : Emission :=
  ⟨prodAgent r i, .access .store (scatterAddr r s) mode, .store (.of .nat 1)⟩

/-- Intra-GPU acquire wait emission for the local `reduce_scatter_2d_op` consumer. -/
def consWaitEmit (r : Rank) (s K : Nat) : Emission :=
  ⟨consAgent r K, .wait (.word (scatterAddr r s)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

/-- Producer CTA program: write disjoint tile `i`, execute GPU `acq_rel` `atom_add`
on `counter_signal_buf[s]`, and if `old == K - 1` execute GPU `release` `T.st` on
`scatter_signal_buf[s]`. -/
def prodProg (r : Rank) (s K : Nat) (i : Fin K) (tileVal : Fin K → ℝ) : AgentProgram K19PC where
  segment
    | .pWrite => singleWriteSeg (prodAgent r i.val) ∅ (tileAddr r s K i) (fun _ => .real (tileVal i))
    | _ => idleSeg (prodAgent r i.val)
  next
    | .pWrite, _ =>
        .emitGroup (prodAddEmit r s i.val .acqRel) []
          (fun vs => if oldNatOf vs = K - 1 then .pSignal else .pDone)
    | .pSignal, _ =>
        .emitGroup (prodSignalEmit r s i.val (.atomic .gpu .release)) [] (fun _ => .pDone)
    | _, _ => .finish

/-- Local intra-GPU consumer CTA program: wait for `scatter_signal_buf[s] == 1` with
GPU `acquire`, then read all `K` tiles of segment `s` and write their sum to `rs_out[s]`. -/
def consProg (r : Rank) (s K : Nat) : AgentProgram K19PC where
  segment
    | .cRead =>
        singleWriteSeg (consAgent r K)
          {p | ∃ i : Fin K, p = tileAddr r s K i}
          (outAddr r s)
          (fun m => .real (∑ i : Fin K, readRealCell (m.cell (tileAddr r s K i))))
    | _ => idleSeg (consAgent r K)
  next
    | .cWait, _ => .emitGroup (consWaitEmit r s K) [] (fun _ => .cRead)
    | _, _ => .finish

/-- Symbolic-`K` (`K = numPidN * tiledMSize ≥ 1`) S4 launch for one rank `r` and
segment `s`, with `reach := .global` and zero `CountingEdge`s. -/
def k19Launch (r : Rank) (s numPidN tiledMSize : Nat) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) : Launch K19PC :=
  let K := numPidN * tiledMSize
  { program := fun a =>
      match a with
      | .cta ⟨r', [idx]⟩ =>
        if r' = r then
          if hi : idx < K then prodProg r s K ⟨idx, hi⟩ tileVal
          else if idx = K then consProg r s K
          else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
        else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
      | _ => ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
    start := fun a =>
      match a with
      | .cta ⟨r', [idx]⟩ =>
        if r' = r then
          if idx < K then some .pWrite
          else if idx = K then some .cWait
          else none
        else none
      | _ => none
    symm := fun _ => Bool.false
    reach := .global
    gridRank := fun _ => 1
    abstractInitial := fun _ => 0
    roster := fun _ => none
    cells := w }

/-- Initial flag precondition: counter and scatter signal start cleared at `0`. -/
def ClearedK19Flags (r : Rank) (s : Nat) (init : DistState) : Prop :=
  init.cell (counterAddr r s) = .of .nat 0 ∧
  init.cell (scatterAddr r s) = .of .nat 0

/-- Target postcondition on completed runs of `k19Launch`. -/
def k19Post (r : Rank) (s numPidN tiledMSize : Nat)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) (f : Config K19PC) : Prop :=
  let K := numPidN * tiledMSize
  (∀ i : Fin K, f.mem.cell (tileAddr r s K i) = .real (tileVal i)) ∧
  f.mem.cell (outAddr r s) = .real (∑ i : Fin K, tileVal i) ∧
  f.mem.cell (counterAddr r s) = .of .nat K ∧
  f.mem.cell (scatterAddr r s) = .of .nat 1

private theorem k19Launch_prog_prod {r s numPidN tiledMSize w tileVal}
    (i : Fin (numPidN * tiledMSize)) :
    (k19Launch r s numPidN tiledMSize w tileVal).program (prodAgent r i.val) =
      prodProg r s (numPidN * tiledMSize) i tileVal := by
  simp [k19Launch, prodAgent, prodCta, i.isLt]

private theorem k19Launch_prog_cons {r s numPidN tiledMSize w tileVal} :
    (k19Launch r s numPidN tiledMSize w tileVal).program (consAgent r (numPidN * tiledMSize)) =
      consProg r s (numPidN * tiledMSize) := by
  simp [k19Launch, consAgent, consCta]

private theorem k19Launch_start_prod {r s numPidN tiledMSize w tileVal}
    (i : Fin (numPidN * tiledMSize)) :
    (k19Launch r s numPidN tiledMSize w tileVal).start (prodAgent r i.val) = some .pWrite := by
  simp [k19Launch, prodAgent, prodCta, i.isLt]

private theorem k19Launch_start_cons {r s numPidN tiledMSize w tileVal} :
    (k19Launch r s numPidN tiledMSize w tileVal).start (consAgent r (numPidN * tiledMSize)) =
      some .cWait := by
  simp [k19Launch, consAgent, consCta]

private theorem k19Launch_start_other {r s numPidN tiledMSize w tileVal} {a : Agent}
    (hp : ∀ i : Fin (numPidN * tiledMSize), a ≠ prodAgent r i.val)
    (hc : a ≠ consAgent r (numPidN * tiledMSize)) :
    (k19Launch r s numPidN tiledMSize w tileVal).start a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨r', pid⟩
    cases pid with
    | nil => rfl
    | cons idx rest =>
      cases rest with
      | nil =>
        simp only [k19Launch]
        split_ifs with hr hi hk
        · subst hr; exact absurd rfl (hp ⟨idx, hi⟩)
        · subst hr; subst hk; exact absurd rfl hc
        · rfl
        · rfl
      | cons _ _ => rfl
  | _ => rfl

/-- Reachable state invariant for `k19Launch`. -/
private structure K19Ghost (K : Nat) where
  wrote : Fin K → Option Nat
  added : Fin K → Option Nat
  winner : Option (Fin K)
  signaled : Option Nat
  waited : Option Nat
  readAt : Option Nat

private def countAdded {K : Nat} (g : K19Ghost K) : Nat :=
  (Finset.univ.filter fun i : Fin K => (g.added i).isSome).card

private inductive K19HistEntry (r : Rank) (s K : Nat) (g : K19Ghost K) (idx : Nat) : Occurrence → Prop where
  | prodWrite (i : Fin K) (h : g.wrote i = some idx) :
      K19HistEntry r s K g idx (.segment (prodAgent r i.val) ∅ {tileAddr r s K i})
  | prodIdle (i : Fin K) :
      K19HistEntry r s K g idx (.segment (prodAgent r i.val) ∅ ∅)
  | prodAdd (i : Fin K) (h : g.added i = some idx) :
      K19HistEntry r s K g idx (.issued (prodAgent r i.val) (prodAddEmit r s i.val .acqRel))
  | prodSig (w0 : Fin K) (hw : g.winner = some w0) (hs : g.signaled = some idx) :
      K19HistEntry r s K g idx (.issued (prodAgent r w0.val) (prodSignalEmit r s w0.val (.atomic .gpu .release)))
  | consIdle :
      K19HistEntry r s K g idx (.segment (consAgent r K) ∅ ∅)
  | consWait (h : g.waited = some idx) :
      K19HistEntry r s K g idx (.issued (consAgent r K) (consWaitEmit r s K))
  | consRead (h : g.readAt = some idx) :
      K19HistEntry r s K g idx (.segment (consAgent r K) {p | ∃ i : Fin K, p = tileAddr r s K i} {outAddr r s})

private def K19Inv {r : Rank} {s numPidN tiledMSize : Nat}
    {tileVal : Fin (numPidN * tiledMSize) → ℝ}
    (g : K19Ghost (numPidN * tiledMSize)) (c : Config K19PC) : Prop :=
  let K := numPidN * tiledMSize
  c.pending = [] ∧
  -- Counter and scatter cells track exact ghost counts.
  c.mem.cell (counterAddr r s) = .of .nat (countAdded g) ∧
  c.mem.cell (scatterAddr r s) = .of .nat (if g.signaled.isSome then 1 else 0) ∧
  -- Every tile written holds its exact value.
  (∀ i : Fin K, (g.wrote i).isSome → c.mem.cell (tileAddr r s K i) = .real (tileVal i)) ∧
  -- If consumer finished reading, output holds exact sum.
  (g.readAt.isSome → c.mem.cell (outAddr r s) = .real (∑ i : Fin K, tileVal i)) ∧
  -- Other agents have no cursor.
  (∀ a, (∀ i : Fin K, a ≠ prodAgent r i.val) → a ≠ consAgent r K → c.pc a = none) ∧
  -- Producer PCs align with ghost state.
  (∀ i : Fin K,
    (g.wrote i = none ∧ g.added i = none ∧ g.winner ≠ some i ∧ c.pc (prodAgent r i.val) = some (.ready .pWrite)) ∨
    (∃ iw, g.wrote i = some iw ∧ g.added i = none ∧ g.winner ≠ some i ∧
      c.pc (prodAgent r i.val) = some (.waiting (prodAddEmit r s i.val .acqRel) []
        (fun vs => if oldNatOf vs = K - 1 then .pSignal else .pDone))) ∨
    (∃ iw ia, g.wrote i = some iw ∧ g.added i = some ia ∧ iw < ia ∧ g.winner = some i ∧ g.signaled = none ∧
      (c.pc (prodAgent r i.val) = some (.ready .pSignal) ∨
       c.pc (prodAgent r i.val) = some (.waiting (prodSignalEmit r s i.val (.atomic .gpu .release)) [] (fun _ => .pDone)))) ∨
    (∃ iw ia, g.wrote i = some iw ∧ g.added i = some ia ∧ iw < ia ∧
      (g.winner = some i → g.signaled.isSome) ∧
      (c.pc (prodAgent r i.val) = some (.ready .pDone) ∨ c.pc (prodAgent r i.val) = none))) ∧
  -- Consumer PC aligns with ghost state.
  ((g.waited = none ∧ g.readAt = none ∧
      (c.pc (consAgent r K) = some (.ready .cWait) ∨
       c.pc (consAgent r K) = some (.waiting (consWaitEmit r s K) [] (fun _ => .cRead)))) ∨
   (∃ iw, g.waited = some iw ∧ g.readAt = none ∧ c.pc (consAgent r K) = some (.ready .cRead)) ∨
   (∃ iw ir, g.waited = some iw ∧ g.readAt = some ir ∧ iw < ir ∧ c.pc (consAgent r K) = none)) ∧
  -- Winner iff full count (for `0 < K`), and winner implies every producer has added at or before winner's add.
  ((0 < K → countAdded g = K → g.winner.isSome) ∧
   ∀ w0, g.winner = some w0 → ∃ iaw, g.added w0 = some iaw ∧
    ∀ j : Fin K, ∃ iaj, g.added j = some iaj ∧ iaj ≤ iaw) ∧
  -- Signaled implies winner exists and signal happened after winner's add.
  (∀ isig, g.signaled = some isig → ∃ w0 iaw, g.winner = some w0 ∧ g.added w0 = some iaw ∧ iaw < isig ∧
    isig < c.history.length ∧
    c.history[isig]? = some (.issued (prodAgent r w0.val) (prodSignalEmit r s w0.val (.atomic .gpu .release)))) ∧
  -- Waited implies signaled happened before wait.
  (∀ iw, g.waited = some iw → ∃ isig, g.signaled = some isig ∧ isig < iw ∧
    iw < c.history.length ∧
    c.history[iw]? = some (.issued (consAgent r K) (consWaitEmit r s K))) ∧
  -- Read happened after wait.
  (∀ ir, g.readAt = some ir → ∃ iw, g.waited = some iw ∧ iw < ir ∧ ir < c.history.length ∧
    c.history[ir]? = some (.segment (consAgent r K) {p | ∃ i : Fin K, p = tileAddr r s K i} {outAddr r s})) ∧
  -- Wrote/added history anchors.
  (∀ i iw, g.wrote i = some iw → iw < c.history.length ∧
    c.history[iw]? = some (.segment (prodAgent r i.val) ∅ {tileAddr r s K i})) ∧
  (∀ i ia, g.added i = some ia → ia < c.history.length ∧
    c.history[ia]? = some (.issued (prodAgent r i.val) (prodAddEmit r s i.val .acqRel))) ∧
  -- Exact classification of every history entry.
  (∀ idx occ, c.history[idx]? = some occ → K19HistEntry r s K g idx occ)

private theorem k19Inv_init {r s numPidN tiledMSize w tileVal init}
    (hClr : ClearedK19Flags r s init) :
    K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal)
      ⟨fun _ => none, fun _ => none, none, none, none, none⟩
      ((k19Launch r s numPidN tiledMSize w tileVal).initial init) := by
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [Launch.initial, countAdded, hClr.1]
  · simp [Launch.initial, hClr.2]
  · intro i h; simp at h
  · intro h; simp at h
  · intro a hp hc; simp [Launch.initial, k19Launch_start_other hp hc]
  · intro i; left; refine ⟨rfl, rfl, by simp, ?_⟩; simp [Launch.initial, k19Launch_start_prod i]
  · left; refine ⟨rfl, rfl, Or.inl ?_⟩; simp [Launch.initial, k19Launch_start_cons]
  · exact ⟨fun hK hcnt => by
        have h0 : countAdded (⟨fun _ => none, fun _ => none, none, none, none, none⟩ : K19Ghost (numPidN * tiledMSize)) = 0 := by
          simp [countAdded]
        omega,
      fun w0 h => by cases h⟩
  · intro isig h; cases h
  · intro iw h; cases h
  · intro ir h; cases h
  · intro i iw h; cases h
  · intro i ia h; cases h
  · intro idx occ h; simp [Launch.initial] at h

private theorem countAdded_update_some {K : Nat} {g : K19Ghost K} {i : Fin K} {idx : Nat}
    (hnone : g.added i = none) :
    countAdded { g with added := Function.update g.added i (some idx) } = countAdded g + 1 := by
  unfold countAdded
  have hsub : (Finset.univ.filter fun j : Fin K => (Function.update g.added i (some idx) j).isSome) =
      insert i (Finset.univ.filter fun j : Fin K => (g.added j).isSome) := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    by_cases hj : j = i
    · subst hj; simp
    · simp [hj]
  rw [hsub, Finset.card_insert_of_notMem]
  simp [hnone]

private theorem countAdded_eq_sub_one_iff {K : Nat} {g : K19Ghost K} {i : Fin K}
    (hnone : g.added i = none) :
    countAdded g = K - 1 ↔ ∀ j : Fin K, j ≠ i → (g.added j).isSome := by
  unfold countAdded
  let S := Finset.univ.filter (fun j : Fin K => (g.added j).isSome)
  have hnotmem : i ∉ S := by simp [S, hnone]
  have hsub : S ⊆ Finset.univ.erase i := by
    intro j hj
    exact Finset.mem_erase.mpr ⟨fun h => hnotmem (h ▸ hj), Finset.mem_univ j⟩
  have hcardErase : (Finset.univ.erase i : Finset (Fin K)).card = K - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
  constructor
  · intro hcard j hj
    have heq : S = Finset.univ.erase i :=
      Finset.eq_of_subset_of_card_le hsub (by rw [hcardErase, hcard])
    have hmem : j ∈ S := heq ▸ Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩
    exact (Finset.mem_filter.mp hmem).2
  · intro hall
    have heq : S = Finset.univ.erase i := by
      ext j
      simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase, and_true]
      exact ⟨fun hj hji => by subst hji; simp [hnone] at hj, hall j⟩
    change S.card = K - 1
    rw [heq, hcardErase]

private theorem countAdded_lt_of_none {K : Nat} {g : K19Ghost K} {i : Fin K}
    (hnone : g.added i = none) : countAdded g < K := by
  unfold countAdded
  have hss : (Finset.univ.filter fun j : Fin K => (g.added j).isSome) ⊂ Finset.univ := by
    rw [Finset.ssubset_iff_subset_ne]
    refine ⟨Finset.filter_subset _ _, fun h => ?_⟩
    have : i ∈ Finset.univ.filter (fun j : Fin K => (g.added j).isSome) := h.symm ▸ Finset.mem_univ i
    simp [hnone] at this
  have := Finset.card_lt_card hss
  simpa using this

private theorem list_getElem?_append_old {α} {xs : List α} {x : α} {k : Nat}
    (hk : k < xs.length) : (xs ++ [x])[k]? = xs[k]? :=
  List.getElem?_append_left hk

private theorem k19Inv_step {r s numPidN tiledMSize w tileVal}
    {g : K19Ghost (numPidN * tiledMSize)} {c c' : Config K19PC} {ch : Choice}
    (inv : K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal) g c)
    (st : step (k19Launch r s numPidN tiledMSize w tileVal) c ch c') :
    ∃ g', K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal) g' c' := by
  let K := numPidN * tiledMSize
  let l := k19Launch r s numPidN tiledMSize w tileVal
  obtain ⟨hpend, hcnt, hsig, htiles, hout, hother, hprods, hcons, ⟨hfullWin, hwin⟩, hsigH, hwaitH, hreadH, hwroteH, haddH, hhist⟩ := inv
  cases st with
  | deliver houtst => simp [hpend] at houtst
  | @segment a pc seg mem atPC hcode howner hacc hrun =>
    -- Identify whether `a` is a producer `prodAgent r i` or consumer `consAgent r K`.
    by_cases hconsEq : a = consAgent r K
    · subst hconsEq
      rw [k19Launch_prog_cons] at hcode
      rcases hcons with ⟨hwN, hrN, hpc | hpc⟩ | ⟨iw, hwS, hrN, hpc⟩ | ⟨_, _, _, _, _, hpc⟩
      · -- Consumer at `.cWait`: empty segment -> `.waiting (consWaitEmit ...)`
        rw [hpc] at atPC; cases atPC
        subst hcode
        simp [consProg, idleSeg] at hrun; subst hrun
        refine ⟨g, hpend, hcnt, hsig, htiles, hout,
          (fun b hbp hbc => by dsimp only; rw [Function.update_of_ne hbc]; exact hother b hbp hbc),
          (fun j => by
            have hne : prodAgent r j.val ≠ consAgent r K := prodAgent_ne_consAgent (r := r) (K := K) j
            dsimp only
            simpa [Function.update_of_ne hne] using hprods j),
          Or.inl ⟨hwN, hrN, Or.inr (by dsimp only; rw [Function.update_self]; simp [k19Launch_prog_cons, consProg, Next.cursor, K])⟩,
          ⟨hfullWin, hwin⟩,
          (fun isig hs => by
            obtain ⟨w0, iaw, hw0, haw, hlt, hlen, hget⟩ := hsigH isig hs
            exact ⟨w0, iaw, hw0, haw, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩),
          (fun iw hw => by rw [hwN] at hw; cases hw),
          (fun ir hr => by rw [hrN] at hr; cases hr),
          (fun j iw hw => by
            obtain ⟨hlen, hget⟩ := hwroteH j iw hw
            exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩),
          (fun j ia ha => by
            obtain ⟨hlen, hget⟩ := haddH j ia ha
            exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩),
          (fun idx occ hidx => ?_)⟩
        by_cases hlt : idx < c.history.length
        · rw [list_getElem?_append_old hlt] at hidx; exact hhist idx occ hidx
        · have heq : idx = c.history.length := by
            have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
          subst heq; simp at hidx; subst hidx
          exact .consIdle
      · rw [hpc] at atPC; cases atPC
      · -- Consumer at `.cRead`: reads all K tiles and writes sum to `outAddr r s`.
        rw [hpc] at atPC; cases atPC
        subst hcode
        simp only [consProg, singleWriteSeg, Option.some.injEq] at hrun
        subst hrun
        have hallWrote : ∀ j : Fin K, (g.wrote j).isSome := by
          obtain ⟨isig, hs, _, _, _⟩ := hwaitH iw hwS
          obtain ⟨w0, iaw, hw0, _, _, _, _⟩ := hsigH isig hs
          obtain ⟨_, _, hall⟩ := hwin w0 hw0
          intro j
          obtain ⟨iaj, haj, _⟩ := hall j
          rcases hprods j with ⟨_, hn, _, _⟩ | ⟨_, _, hn, _, _⟩ | ⟨iwj, _, hwj, _, _, _, _, _⟩ | ⟨iwj, _, hwj, _, _, _, _⟩
          · rw [hn] at haj; cases haj
          · rw [hn] at haj; cases haj
          · simp [hwj]
          · simp [hwj]
        have hcell : ∀ p, (c.mem.setView (consAgent r K) { c.mem.view (consAgent r K) with
            mem := fun n i =>
              if ViewName.address (consAgent r K) n i = outAddr r s then
                .real (∑ i : Fin K, readRealCell (c.mem.cell (tileAddr r s K i)))
              else (c.mem.view (consAgent r K)).mem n i }).cell p =
            if p = outAddr r s then .real (∑ i : Fin K, readRealCell (c.mem.cell (tileAddr r s K i)))
            else c.mem.cell p :=
          fun p => setView_single_cell (c := consCta r K) rfl c.mem (outAddr r s)
            (ViewName.visible_global _ _ _ _) _ p
        have hsum : (∑ i : Fin K, readRealCell (c.mem.cell (tileAddr r s K i))) = ∑ i : Fin K, tileVal i := by
          apply Finset.sum_congr rfl
          intro i _
          rw [htiles i (hallWrote i)]
          rfl
        let g' : K19Ghost K := { g with readAt := some c.history.length }
        refine ⟨g', hpend, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ⟨hfullWin, hwin⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · dsimp only; rw [hcell]; rw [if_neg (by intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, outAddr] at this)]; exact hcnt
        · dsimp only; rw [hcell]; rw [if_neg (by intro h; have := congrArg (fun a => a.region.name) h; simp [scatterAddr, outAddr] at this)]; exact hsig
        · intro i hwi; dsimp only; rw [hcell]; rw [if_neg (by intro h; have := congrArg (fun a => a.region.name) h; simp [tileAddr, outAddr] at this)]; exact htiles i hwi
        · intro _; dsimp only; rw [hcell, if_pos rfl, hsum]
        · intro b hbp hbc; dsimp only; rw [Function.update_of_ne hbc]; exact hother b hbp hbc
        · intro j
          have hne : prodAgent r j.val ≠ consAgent r K := prodAgent_ne_consAgent (r := r) (K := K) j
          dsimp only
          simpa [g', K, Function.update_of_ne hne] using hprods j
        · right; right
          obtain ⟨_, _, _, hlenW, _⟩ := hwaitH iw hwS
          refine ⟨iw, c.history.length, hwS, rfl, hlenW, ?_⟩
          dsimp only; rw [Function.update_self]; simp [Next.cursor, k19Launch_prog_cons, consProg, K]
        · intro isig hs
          obtain ⟨w0, iaw, hw0, haw, hlt, hlen, hget⟩ := hsigH isig hs
          exact ⟨w0, iaw, hw0, haw, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro iw' hw'
          obtain ⟨isig, hs, hlt, hlen, hget⟩ := hwaitH iw' hw'
          exact ⟨isig, hs, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro ir hr
          have heq : ir = c.history.length := Option.some.inj hr.symm
          subst heq
          obtain ⟨_, _, _, hlenW, _⟩ := hwaitH iw hwS
          exact ⟨iw, hwS, hlenW, by simp, by simp [consProg, singleWriteSeg, K]⟩
        · intro j iwj hwj
          obtain ⟨hlen, hget⟩ := hwroteH j iwj hwj
          exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro j iaj haj
          obtain ⟨hlen, hget⟩ := haddH j iaj haj
          exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro idx occ hidx
          by_cases hlt : idx < c.history.length
          · rw [list_getElem?_append_old hlt] at hidx
            cases hhist idx occ hidx with
            | prodWrite j h => exact .prodWrite j h
            | prodIdle j => exact .prodIdle j
            | prodAdd j h => exact .prodAdd j h
            | prodSig w0 hw hs => exact .prodSig w0 hw hs
            | consIdle => exact .consIdle
            | consWait h => exact .consWait h
            | consRead hr' => rw [hrN] at hr'; cases hr'
          · have heq : idx = c.history.length := by
              have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
            subst heq; simp at hidx; subst hidx
            exact .consRead rfl
      · rw [hpc] at atPC; cases atPC
    · -- Must be a producer `prodAgent r i`.
      have hprodEx : ∃ i : Fin K, a = prodAgent r i.val := by
        by_contra hno
        push Not at hno
        rw [hother a hno hconsEq] at atPC
        cases atPC
      obtain ⟨i, rfl⟩ := hprodEx
      rw [k19Launch_prog_prod i] at hcode
      rcases hprods i with ⟨hwN, haN, hwn, hpc⟩ | ⟨_, _, _, _, hpc⟩ | ⟨iw, ia, hwi, hai, hltwa, hwiEq, hsigN, hpc | hpc⟩ | ⟨iw, ia, hwi, hai, hltwa, hws, hpc | hpc⟩
      · -- Producer `i` at `.pWrite`: writes tile `i`, moves to `.waiting (prodAddEmit ...)`
        rw [hpc] at atPC; cases atPC
        subst hcode
        simp only [prodProg, singleWriteSeg, Option.some.injEq] at hrun
        subst hrun
        have hcell : ∀ p, (c.mem.setView (prodAgent r i.val) { c.mem.view (prodAgent r i.val) with
            mem := fun n j =>
              if ViewName.address (prodAgent r i.val) n j = tileAddr r s K i then .real (tileVal i)
              else (c.mem.view (prodAgent r i.val)).mem n j }).cell p =
            if p = tileAddr r s K i then .real (tileVal i) else c.mem.cell p :=
          fun p => setView_single_cell (c := prodCta r i.val) rfl c.mem (tileAddr r s K i)
            (ViewName.visible_global _ _ _ _) _ p
        let g' : K19Ghost K := { g with wrote := Function.update g.wrote i (some c.history.length) }
        refine ⟨g', hpend, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ⟨hfullWin, hwin⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · dsimp only; rw [hcell]; rw [if_neg (by intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, tileAddr] at this)]; exact hcnt
        · dsimp only; rw [hcell]; rw [if_neg (by intro h; have := congrArg (fun a => a.region.name) h; simp [scatterAddr, tileAddr] at this)]; exact hsig
        · intro j hwj
          dsimp only; rw [hcell]
          by_cases hji : j = i
          · subst j; rw [if_pos rfl]
          · have hne : tileAddr r s K j ≠ tileAddr r s K i := fun h => hji (tileAddr_inj h)
            rw [if_neg hne]
            dsimp only [g'] at hwj
            rw [Function.update_of_ne hji] at hwj
            exact htiles j hwj
        · intro hr; dsimp only; rw [hcell]; rw [if_neg (by intro h; have := congrArg (fun a => a.region.name) h; simp [outAddr, tileAddr] at this)]; exact hout hr
        · intro b hbp hbc
          dsimp only; rw [Function.update_of_ne (hbp i)]; exact hother b hbp hbc
        · intro j
          by_cases hji : j = i
          · subst j
            right; left
            refine ⟨c.history.length, by simp [g'], haN, hwn, ?_⟩
            dsimp only; rw [Function.update_self]; simp [k19Launch_prog_prod i, prodProg, Next.cursor, K]
          · have hne : prodAgent r j.val ≠ prodAgent r i.val := fun h => hji (Fin.ext (prodAgent_inj h))
            dsimp only
            simpa [g', Function.update_of_ne hji, Function.update_of_ne hne] using hprods j
        · have hne : consAgent r K ≠ prodAgent r i.val := (prodAgent_ne_consAgent (r := r) (K := K) i).symm
          dsimp only
          simpa [g', K, Function.update_of_ne hne] using hcons
        · intro isig hs
          obtain ⟨w0, iaw, hw0, haw, hlt, hlen, hget⟩ := hsigH isig hs
          exact ⟨w0, iaw, hw0, haw, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro iw' hw'
          obtain ⟨isig, hs, hlt, hlen, hget⟩ := hwaitH iw' hw'
          exact ⟨isig, hs, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro ir hr
          obtain ⟨iw', hw', hlt, hlen, hget⟩ := hreadH ir hr
          exact ⟨iw', hw', hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro j iwj hwj
          by_cases hji : j = i
          · subst j
            dsimp only [g'] at hwj; rw [Function.update_self] at hwj
            cases hwj
            exact ⟨by simp, by simp [prodProg, singleWriteSeg]⟩
          · dsimp only [g'] at hwj; rw [Function.update_of_ne hji] at hwj
            obtain ⟨hlen, hget⟩ := hwroteH j iwj hwj
            exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro j iaj haj
          obtain ⟨hlen, hget⟩ := haddH j iaj haj
          exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
        · intro idx occ hidx
          by_cases hlt : idx < c.history.length
          · rw [list_getElem?_append_old hlt] at hidx
            cases hhist idx occ hidx with
            | prodWrite j hwj =>
              have hji : j ≠ i := fun h => by subst h; rw [hwN] at hwj; cases hwj
              exact .prodWrite j (by dsimp [g']; rw [Function.update_of_ne hji]; exact hwj)
            | prodIdle j => exact .prodIdle j
            | prodAdd j h => exact .prodAdd j h
            | prodSig w0 hw hs => exact .prodSig w0 hw hs
            | consIdle => exact .consIdle
            | consWait h => exact .consWait h
            | consRead h => exact .consRead h
          · have heq : idx = c.history.length := by
              have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
            subst heq; simp at hidx; subst hidx
            exact .prodWrite i (by simp [g'])
      · rw [hpc] at atPC; cases atPC
      · -- Producer `i` at `.pSignal`: empty segment -> `.waiting (prodSignalEmit ...)`
        rw [hpc] at atPC; cases atPC
        subst hcode; simp [prodProg, idleSeg] at hrun; subst hrun
        refine ⟨g, hpend, hcnt, hsig, htiles, hout,
          fun b hbp hbc => by dsimp only; rw [Function.update_of_ne (hbp i)]; exact hother b hbp hbc,
          fun j => ?_,
          by have hne : consAgent r K ≠ prodAgent r i.val := (prodAgent_ne_consAgent (r := r) (K := K) i).symm
             dsimp only
             simpa [K, Function.update_of_ne hne] using hcons,
          ⟨hfullWin, hwin⟩,
          (fun isig hs => by rw [hsigN] at hs; cases hs),
          (fun iw' hw' => by
            obtain ⟨isig, hs, _, _, _⟩ := hwaitH iw' hw'; rw [hsigN] at hs; cases hs),
          (fun ir hr => by
            obtain ⟨iw', hw', _, _, _⟩ := hreadH ir hr
            obtain ⟨isig, hs, _, _, _⟩ := hwaitH iw' hw'; rw [hsigN] at hs; cases hs),
          fun j iwj hwj => by
            obtain ⟨hlen, hget⟩ := hwroteH j iwj hwj
            exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
          fun j iaj haj => by
            obtain ⟨hlen, hget⟩ := haddH j iaj haj
            exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
          fun idx occ hidx => ?_⟩
        · by_cases hji : j = i
          · subst j; right; right; left
            refine ⟨iw, ia, hwi, hai, hltwa, hwiEq, hsigN, Or.inr ?_⟩
            dsimp only; rw [Function.update_self]; simp [k19Launch_prog_prod i, prodProg, Next.cursor]
          · have hne : prodAgent r j.val ≠ prodAgent r i.val := fun h => hji (Fin.ext (prodAgent_inj h))
            dsimp only
            simpa [Function.update_of_ne hne] using hprods j
        · by_cases hlt : idx < c.history.length
          · rw [list_getElem?_append_old hlt] at hidx; exact hhist idx occ hidx
          · have heq : idx = c.history.length := by
              have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
            subst heq; simp at hidx; subst hidx
            exact .prodIdle i
      · rw [hpc] at atPC; cases atPC
      · -- Producer `i` at `.pDone`: empty segment -> `none`
        rw [hpc] at atPC; cases atPC
        subst hcode; simp [prodProg, idleSeg] at hrun; subst hrun
        refine ⟨g, hpend, hcnt, hsig, htiles, hout,
          fun b hbp hbc => by dsimp only; rw [Function.update_of_ne (hbp i)]; exact hother b hbp hbc,
          fun j => ?_,
          by have hne : consAgent r K ≠ prodAgent r i.val := (prodAgent_ne_consAgent (r := r) (K := K) i).symm
             dsimp only
             simpa [K, Function.update_of_ne hne] using hcons,
          ⟨hfullWin, hwin⟩,
          fun isig hs => by
            obtain ⟨w0, iaw, hw0, haw, hlt, hlen, hget⟩ := hsigH isig hs
            exact ⟨w0, iaw, hw0, haw, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
          fun iw' hw' => by
            obtain ⟨isig, hs, hlt, hlen, hget⟩ := hwaitH iw' hw'
            exact ⟨isig, hs, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
          fun ir hr => by
            obtain ⟨iw', hw', hlt, hlen, hget⟩ := hreadH ir hr
            exact ⟨iw', hw', hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
          fun j iwj hwj => by
            obtain ⟨hlen, hget⟩ := hwroteH j iwj hwj
            exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
          fun j iaj haj => by
            obtain ⟨hlen, hget⟩ := haddH j iaj haj
            exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
          fun idx occ hidx => ?_⟩
        · by_cases hji : j = i
          · subst j; right; right; right
            refine ⟨iw, ia, hwi, hai, hltwa, hws, Or.inr ?_⟩
            dsimp only; rw [Function.update_self]; simp [k19Launch_prog_prod i, prodProg, Next.cursor]
          · have hne : prodAgent r j.val ≠ prodAgent r i.val := fun h => hji (Fin.ext (prodAgent_inj h))
            dsimp only
            simpa [Function.update_of_ne hne] using hprods j
        · by_cases hlt : idx < c.history.length
          · rw [list_getElem?_append_old hlt] at hidx; exact hhist idx occ hidx
          · have heq : idx = c.history.length := by
              have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
            subst heq; simp at hidx; subst hidx
            exact .prodIdle i
      · rw [hpc] at atPC; cases atPC
  | @fire a h t k final vals atPC owned events =>
    by_cases hconsEq : a = consAgent r K
    · subst hconsEq
      rcases hcons with ⟨hwN, hrN, hpc | hpc⟩ | ⟨_, _, _, hpc⟩ | ⟨_, _, _, _, _, hpc⟩
      · rw [hpc] at atPC; cases atPC
      · rw [hpc] at atPC; cases atPC
        cases events with
        | cons _ _ _ hf rest =>
          cases rest with
          | nil =>
            cases hf with
            | wait _ _ _ _ _ old hread henab =>
              simp only [Machine.count?, hsig] at hread
              have hold : old = (if g.signaled.isSome then 1 else 0) := by
                change some (if g.signaled.isSome then 1 else 0) = some old at hread
                exact (Option.some.inj hread).symm
              simp only [Cmp.holds] at henab
              have hsigSome : g.signaled.isSome := by
                by_cases hs : g.signaled.isSome
                · exact hs
                · simp [hs] at hold; omega
              obtain ⟨isig, hisig⟩ := Option.isSome_iff_exists.mp hsigSome
              obtain ⟨_, _, _, _, _, hlenSig, _⟩ := hsigH isig hisig
              let g' : K19Ghost K := { g with waited := some c.history.length }
              refine ⟨g', hpend, hcnt, hsig, htiles, hout,
                fun b hbp hbc => by dsimp only; rw [Function.update_of_ne hbc]; exact hother b hbp hbc,
                fun j => by
                  have hne : prodAgent r j.val ≠ consAgent r K := prodAgent_ne_consAgent (r := r) (K := K) j
                  dsimp only
                  simpa [g', K, Function.update_of_ne hne] using hprods j,
                Or.inr (Or.inl ⟨c.history.length, rfl, hrN, by dsimp only; rw [Function.update_self]⟩),
                ⟨hfullWin, hwin⟩,
                fun isig' hs' => by
                  obtain ⟨w0, iaw, hw0, haw, hlt, hlen, hget⟩ := hsigH isig' hs'
                  exact ⟨w0, iaw, hw0, haw, hlt, by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
                fun iw' hw' => by
                  have heq : iw' = c.history.length := Option.some.inj hw'.symm
                  subst heq
                  exact ⟨isig, hisig, hlenSig, by simp, by simp [K]⟩,
                (fun ir hr => by rw [hrN] at hr; cases hr),
                fun j iwj hwj => by
                  obtain ⟨hlen, hget⟩ := hwroteH j iwj hwj
                  exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
                fun j iaj haj => by
                  obtain ⟨hlen, hget⟩ := haddH j iaj haj
                  exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩,
                fun idx occ hidx => ?_⟩
              by_cases hlt : idx < c.history.length
              · rw [list_getElem?_append_old hlt] at hidx
                cases hhist idx occ hidx with
                | prodWrite j h => exact .prodWrite j h
                | prodIdle j => exact .prodIdle j
                | prodAdd j h => exact .prodAdd j h
                | prodSig w0 hw hs => exact .prodSig w0 hw hs
                | consIdle => exact .consIdle
                | consWait hw' => rw [hwN] at hw'; cases hw'
                | consRead h => exact .consRead h
              · have heq : idx = c.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
                subst heq; simp at hidx; subst hidx
                exact .consWait rfl
      · rw [hpc] at atPC; cases atPC
      · rw [hpc] at atPC; cases atPC
    · have hprodEx : ∃ i : Fin K, a = prodAgent r i.val := by
        by_contra hno; push Not at hno
        rw [hother a hno hconsEq] at atPC; cases atPC
      obtain ⟨i, rfl⟩ := hprodEx
      rcases hprods i with ⟨_, _, _, hpc⟩ | ⟨iw, hwi, haN, hwn, hpc⟩ | ⟨iw, ia, hwi, hai, hltwa, hwiEq, hsigN, hpc | hpc⟩ | ⟨_, _, _, _, _, _, hpc | hpc⟩
      · rw [hpc] at atPC; cases atPC
      · -- Producer `i` fires `prodAddEmit` (`atom_add` on `counter_signal_buf[s]`).
        rw [hpc] at atPC; cases atPC
        cases events with
        | cons _ _ _ hf rest =>
          cases rest with
          | nil =>
            cases hf with
            | update =>
              have hputCnt : (w.put c.mem (counterAddr r s) (addOneCell (c.mem.cell (counterAddr r s)))).cell
                  (counterAddr r s) = .of .nat (countAdded g + 1) := by
                rw [w.read_same, hcnt]; rfl
              have holdVal : oldNatOf [some (c.mem.cell (counterAddr r s))] = countAdded g := by
                rw [hcnt]; rfl
              have hlenW : iw < c.history.length := (hwroteH i iw hwi).1
              have hnoWinBefore : g.winner = none := by
                cases hw0 : g.winner with
                | none => rfl
                | some w0 =>
                  obtain ⟨_, _, hall⟩ := hwin w0 hw0
                  obtain ⟨iaj, haj, _⟩ := hall i
                  rw [haN] at haj; cases haj
              let g' : K19Ghost K :=
                { g with
                  added := Function.update g.added i (some c.history.length)
                  winner := if countAdded g = K - 1 then some i else g.winner }
              have hcnt' : countAdded g' = countAdded g + 1 := countAdded_update_some haN
              have hputOther : ∀ p, p ≠ counterAddr r s →
                  (w.put c.mem (counterAddr r s) (addOneCell (c.mem.cell (counterAddr r s)))).cell p = c.mem.cell p :=
                fun p hne => w.read_other c.mem (counterAddr r s) p _ hne
              refine ⟨g', hpend, by dsimp only [k19Launch]; rw [hputCnt, hcnt'], ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · dsimp only [k19Launch]; rw [hputOther _ (by intro h; have := congrArg (fun a => a.region.name) h; simp [scatterAddr, counterAddr] at this)]; exact hsig
              · intro j hwj
                dsimp only [k19Launch]; rw [hputOther _ (by intro h; have := congrArg (fun a => a.region.name) h; simp [tileAddr, counterAddr] at this)]; exact htiles j hwj
              · intro hr
                dsimp only [k19Launch]; rw [hputOther _ (by intro h; have := congrArg (fun a => a.region.name) h; simp [outAddr, counterAddr] at this)]; exact hout hr
              · intro b hbp hbc
                dsimp only; rw [Function.update_of_ne (hbp i)]; exact hother b hbp hbc
              · intro j
                by_cases hji : j = i
                · subst j
                  by_cases hlast : countAdded g = K - 1
                  · right; right; left
                    have hsigNone : g.signaled = none := by
                      cases hs0 : g.signaled with
                      | none => rfl
                      | some isig =>
                        obtain ⟨w0, _, hw0, _, _, _, _⟩ := hsigH isig hs0
                        rw [hnoWinBefore] at hw0; cases hw0
                    refine ⟨iw, c.history.length, hwi, by simp [g'], hlenW, by simp [g', hlast], hsigNone, Or.inl ?_⟩
                    dsimp only; rw [Function.update_self]; simp [holdVal, hlast, K]
                  · right; right; right
                    refine ⟨iw, c.history.length, hwi, by simp [g'], hlenW, ?_, Or.inl ?_⟩
                    · intro hw'; simp [g', hlast, hnoWinBefore] at hw'
                    · dsimp only; rw [Function.update_self]; simp [holdVal, hlast, K]
                · have hne : prodAgent r j.val ≠ prodAgent r i.val := fun h => hji (Fin.ext (prodAgent_inj h))
                  have hwinJ : g'.winner ≠ some j := by
                    dsimp [g']; split_ifs with hlast
                    · intro h; exact hji (Option.some.inj h).symm
                    · rw [hnoWinBefore]; simp
                  rcases hprods j with ⟨h1, h2, _, h4⟩ | ⟨iwj, h1, h2, _, h4⟩ | ⟨_, _, _, _, _, hwj, _, _⟩ | ⟨iwj, iaj, h1, h2, h3, _, h5⟩
                  · left; exact ⟨h1, by dsimp [g']; rw [Function.update_of_ne hji]; exact h2, hwinJ, by dsimp only; rw [Function.update_of_ne hne]; exact h4⟩
                  · right; left; exact ⟨iwj, h1, by dsimp [g']; rw [Function.update_of_ne hji]; exact h2, hwinJ, by dsimp only; rw [Function.update_of_ne hne]; exact h4⟩
                  · rw [hnoWinBefore] at hwj; cases hwj
                  · right; right; right
                    refine ⟨iwj, iaj, h1, by dsimp [g']; rw [Function.update_of_ne hji]; exact h2, h3,
                      fun h => absurd h hwinJ, by dsimp only; rw [Function.update_of_ne hne]; exact h5⟩
              · have hne : consAgent r K ≠ prodAgent r i.val := (prodAgent_ne_consAgent (r := r) (K := K) i).symm
                dsimp only
                simpa [g', K, Function.update_of_ne hne] using hcons
              · refine ⟨?_, ?_⟩
                · intro hK hfull
                  rw [hcnt'] at hfull
                  have hlast : countAdded g = K - 1 := by omega
                  simp [g', hlast]
                · intro w0 hw0
                  dsimp [g'] at hw0
                  split_ifs at hw0 with hlast
                  · cases hw0
                    refine ⟨c.history.length, by simp [g'], fun j => ?_⟩
                    by_cases hji : j = i
                    · subst hji; exact ⟨c.history.length, by simp [g'], Nat.le_refl _⟩
                    · have hsome : (g.added j).isSome := (countAdded_eq_sub_one_iff haN).mp hlast j hji
                      obtain ⟨iaj, haj⟩ := Option.isSome_iff_exists.mp hsome
                      exact ⟨iaj, by dsimp [g']; rw [Function.update_of_ne hji]; exact haj, Nat.le_of_lt (haddH j iaj haj).1⟩
                  · rw [hnoWinBefore] at hw0; cases hw0
              · intro isig hs
                obtain ⟨w0, _, hw0, _, _, _, _⟩ := hsigH isig hs
                rw [hnoWinBefore] at hw0; cases hw0
              · intro iw' hw'
                obtain ⟨isig, hs, _, _, _⟩ := hwaitH iw' hw'
                obtain ⟨w0, _, hw0, _, _, _, _⟩ := hsigH isig hs
                rw [hnoWinBefore] at hw0; cases hw0
              · intro ir hr
                obtain ⟨iw', hw', _, _, _⟩ := hreadH ir hr
                obtain ⟨isig, hs, _, _, _⟩ := hwaitH iw' hw'
                obtain ⟨w0, _, hw0, _, _, _, _⟩ := hsigH isig hs
                rw [hnoWinBefore] at hw0; cases hw0
              · intro j iwj hwj
                obtain ⟨hlen, hget⟩ := hwroteH j iwj hwj
                exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
              · intro j iaj haj
                by_cases hji : j = i
                · subst hji; dsimp [g'] at haj; rw [Function.update_self] at haj; cases haj
                  exact ⟨by simp, by simp⟩
                · dsimp [g'] at haj; rw [Function.update_of_ne hji] at haj
                  obtain ⟨hlen, hget⟩ := haddH j iaj haj
                  exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
              · intro idx occ hidx
                by_cases hlt : idx < c.history.length
                · rw [list_getElem?_append_old hlt] at hidx
                  cases hhist idx occ hidx with
                  | prodWrite j h => exact .prodWrite j h
                  | prodIdle j => exact .prodIdle j
                  | prodAdd j haj =>
                    have hji : j ≠ i := fun h => by subst h; rw [haN] at haj; cases haj
                    exact .prodAdd j (by dsimp [g']; rw [Function.update_of_ne hji]; exact haj)
                  | prodSig w0 hw0 _ => rw [hnoWinBefore] at hw0; cases hw0
                  | consIdle => exact .consIdle
                  | consWait h => exact .consWait h
                  | consRead h => exact .consRead h
                · have heq : idx = c.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
                  subst heq; simp at hidx; subst hidx
                  exact .prodAdd i (by simp [g'])
      · rw [hpc] at atPC; cases atPC
      · -- Producer `i` (unique winner) fires `prodSignalEmit` (`T.st(scatter_signal_buf[s], 1)`).
        rw [hpc] at atPC; cases atPC
        cases events with
        | cons _ _ _ hf rest =>
          cases rest with
          | nil =>
            cases hf with
            | store =>
              have hlenAdd : ia < c.history.length := (haddH i ia hai).1
              have hputSig : (w.put c.mem (scatterAddr r s) (.of .nat 1)).cell (scatterAddr r s) = .of .nat 1 :=
                w.read_same ..
              have hputOther : ∀ p, p ≠ scatterAddr r s →
                  (w.put c.mem (scatterAddr r s) (.of .nat 1)).cell p = c.mem.cell p :=
                fun p hne => w.read_other c.mem (scatterAddr r s) p _ hne
              let g' : K19Ghost K := { g with signaled := some c.history.length }
              refine ⟨g', hpend, ?_, by dsimp only [k19Launch]; rw [hputSig]; rfl, ?_, ?_, ?_, ?_, ?_, ⟨hfullWin, hwin⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · dsimp only [k19Launch]; rw [hputOther _ (by intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, scatterAddr] at this)]; exact hcnt
              · intro j hwj; dsimp only [k19Launch]; rw [hputOther _ (by intro h; have := congrArg (fun a => a.region.name) h; simp [tileAddr, scatterAddr] at this)]; exact htiles j hwj
              · intro hr; dsimp only [k19Launch]; rw [hputOther _ (by intro h; have := congrArg (fun a => a.region.name) h; simp [outAddr, scatterAddr] at this)]; exact hout hr
              · intro b hbp hbc; dsimp only; rw [Function.update_of_ne (hbp i)]; exact hother b hbp hbc
              · intro j
                by_cases hji : j = i
                · subst j; right; right; right
                  exact ⟨iw, ia, hwi, hai, hltwa, fun _ => by simp [g'], Or.inl (by dsimp only; rw [Function.update_self])⟩
                · have hne : prodAgent r j.val ≠ prodAgent r i.val := fun h => hji (Fin.ext (prodAgent_inj h))
                  have hwinNe : g.winner ≠ some j := by rw [hwiEq]; intro h; exact hji (Option.some.inj h).symm
                  rcases hprods j with h | h | ⟨_, _, _, _, _, hwj, _, _⟩ | ⟨iwj, iaj, h1, h2, h3, _, h5⟩
                  · left; dsimp only; simpa [g', Function.update_of_ne hne] using h
                  · right; left; dsimp only; simpa [g', Function.update_of_ne hne] using h
                  · exact absurd hwj hwinNe
                  · right; right; right
                    exact ⟨iwj, iaj, h1, h2, h3, fun h => absurd h hwinNe, by dsimp only; rw [Function.update_of_ne hne]; exact h5⟩
              · have hne : consAgent r K ≠ prodAgent r i.val := (prodAgent_ne_consAgent (r := r) (K := K) i).symm
                dsimp only
                simpa [g', K, Function.update_of_ne hne] using hcons
              · intro isig hs
                have heq : isig = c.history.length := Option.some.inj hs.symm
                subst heq
                exact ⟨i, ia, hwiEq, hai, hlenAdd, by simp, by simp⟩
              · intro iw' hw'
                obtain ⟨isig, hs, _, _, _⟩ := hwaitH iw' hw'; rw [hsigN] at hs; cases hs
              · intro ir hr
                obtain ⟨iw', hw', _, _, _⟩ := hreadH ir hr
                obtain ⟨isig, hs, _, _, _⟩ := hwaitH iw' hw'; rw [hsigN] at hs; cases hs
              · intro j iwj hwj
                obtain ⟨hlen, hget⟩ := hwroteH j iwj hwj
                exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
              · intro j iaj haj
                obtain ⟨hlen, hget⟩ := haddH j iaj haj
                exact ⟨by simp; omega, by rw [list_getElem?_append_old hlen]; exact hget⟩
              · intro idx occ hidx
                by_cases hlt : idx < c.history.length
                · rw [list_getElem?_append_old hlt] at hidx
                  cases hhist idx occ hidx with
                  | prodWrite j h => exact .prodWrite j h
                  | prodIdle j => exact .prodIdle j
                  | prodAdd j h => exact .prodAdd j h
                  | prodSig _ _ hs => rw [hsigN] at hs; cases hs
                  | consIdle => exact .consIdle
                  | consWait h => exact .consWait h
                  | consRead h => exact .consRead h
                · have heq : idx = c.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hidx).1; simp at this; omega
                  subst heq; simp at hidx; subst hidx
                  exact .prodSig i hwiEq rfl
      · rw [hpc] at atPC; cases atPC
      · rw [hpc] at atPC; cases atPC

private theorem k19Inv_run {r s numPidN tiledMSize w tileVal init sched final}
    (hClr : ClearedK19Flags r s init)
    (run : Run (k19Launch r s numPidN tiledMSize w tileVal)
      ((k19Launch r s numPidN tiledMSize w tileVal).initial init) sched final) :
    ∃ g, K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize)
      (tileVal := tileVal) g final := by
  have go : ∀ {c1 c2 cs},
      Run (k19Launch r s numPidN tiledMSize w tileVal) c1 cs c2 →
      (∃ g1, K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize)
        (tileVal := tileVal) g1 c1) →
      ∃ g2, K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize)
        (tileVal := tileVal) g2 c2 := by
    intro c1 c2 cs r_
    induction r_ with
    | nil => exact id
    | cons st _ ih =>
      rintro ⟨g1, inv1⟩
      exact ih (k19Inv_step inv1 st)
  exact go run ⟨_, k19Inv_init hClr⟩

/-- `SoundLaunch` for the symbolic-`K` K19 handoff launch (zero `CountingEdge`s, `reach := .global`). -/
theorem k19_sound_launch (r : Rank) (s numPidN tiledMSize : Nat) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) :
    SoundLaunch (k19Launch r s numPidN tiledMSize w tileVal) where
  localNext := by
    intro a pc σ τ _ _
    cases a with
    | cta c =>
      rcases c with ⟨r', pid⟩
      cases pid with
      | nil => rfl
      | cons idx rest =>
        cases rest with
        | nil =>
          simp only [k19Launch]
          split_ifs <;> cases pc <;> rfl
        | cons _ _ => rfl
    | _ => rfl
  footprints := by
    intro a pc
    cases a with
    | cta c =>
      rcases c with ⟨r', pid⟩
      cases pid with
      | nil => exact idleSeg_footprintSound _
      | cons idx rest =>
        cases rest with
        | nil =>
          simp only [k19Launch]
          split_ifs with hr hi hk
          · subst r'
            cases pc with
            | pWrite =>
              exact singleWriteSeg_footprintSound (c := prodCta r idx) rfl _ _
                (ViewName.visible_global _ _ _ _) _ (fun _ _ _ => rfl)
            | _ => exact idleSeg_footprintSound _
          · subst r'; subst idx
            cases pc with
            | cRead =>
              refine singleWriteSeg_footprintSound (c := consCta r (numPidN * tiledMSize)) rfl _ _
                (ViewName.visible_global _ _ _ _) _ (fun σ₁ σ₂ hag => ?_)
              congr 1
              apply Finset.sum_congr rfl
              intro i _
              rw [hag (tileAddr r s (numPidN * tiledMSize) i) ⟨i, rfl⟩]
            | _ => exact idleSeg_footprintSound _
          · exact idleSeg_footprintSound _
          · exact idleSeg_footprintSound _
        | cons _ _ => exact idleSeg_footprintSound _
    | _ => exact idleSeg_footprintSound _
  pidLength := by
    intro a c hstart hcta
    cases a with
    | cta c' =>
      cases hcta
      rcases c with ⟨r', pid⟩
      cases pid with
      | nil => simp [k19Launch] at hstart
      | cons idx rest =>
        cases rest with
        | nil => rfl
        | cons _ _ => simp [k19Launch] at hstart
    | _ => simp [k19Launch] at hstart
  groups := by
    intro a pc σ h t k hnx
    cases a with
    | cta c =>
      rcases c with ⟨r', pid⟩
      cases pid with
      | nil => simp [k19Launch] at hnx
      | cons idx rest =>
        cases rest with
        | nil =>
          simp only [k19Launch] at hnx
          split_ifs at hnx with hr hi hk
          · subst hr
            cases pc <;> simp [prodProg] at hnx
            · obtain ⟨rfl, rfl, _⟩ := hnx
              exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact agent_within_refl _⟩
            · obtain ⟨rfl, rfl, _⟩ := hnx
              exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact agent_within_refl _⟩
          · subst hr; subst hk
            cases pc <;> simp [consProg] at hnx
            obtain ⟨rfl, rfl, _⟩ := hnx
            exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact agent_within_refl _⟩
        | cons _ _ => simp [k19Launch] at hnx
    | _ => simp [k19Launch] at hnx
  nestedPath := by
    intro σ sched f run x hx y hy a px py
    have hown : ∀ z ∈ f.history, z.program? = some a → z.owner = a := by
      have go : ∀ {c1 c2 cs}, Run (k19Launch r s numPidN tiledMSize w tileVal) c1 cs c2 →
          (∀ z ∈ c1.history, z.program? = some a → z.owner = a) →
          (∀ b h t k, c1.pc b = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = b) →
          ∀ z ∈ c2.history, z.program? = some a → z.owner = a := by
        intro c1 c2 cs r_
        induction r_ with
        | nil => exact fun h _ => h
        | @cons s0 _ _ _ _ st _ ih =>
          intro hhist hw
          cases st with
          | @segment b pc seg _ _ hcode howner _ _ =>
            apply ih
            · intro z hz hp
              simp only [List.mem_append, List.mem_singleton] at hz
              rcases hz with hz | rfl
              · exact hhist z hz hp
              · simp [Occurrence.program?] at hp; exact hp
            · intro b' h' t' k' hpc e he
              dsimp only at hpc
              by_cases hbb : b' = b
              · subst b'; simp only [Function.update_self] at hpc
                cases hnx : ((k19Launch r s numPidN tiledMSize w tileVal).program b).next pc s0.mem with
                | finish => rw [hnx] at hpc; simp [Next.cursor] at hpc
                | emitGroup h0 t0 k0 =>
                  rw [hnx] at hpc
                  simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                  obtain ⟨rfl, rfl, rfl⟩ := hpc
                  cases b with
                  | cta c =>
                    rcases c with ⟨r', pid⟩
                    cases pid with
                    | nil => simp [k19Launch] at hnx
                    | cons idx rest =>
                      cases rest with
                      | nil =>
                        simp only [k19Launch] at hnx
                        split_ifs at hnx with hr hi hk
                        · subst r'
                          cases pc <;> simp [prodProg] at hnx
                          · obtain ⟨rfl, rfl, _⟩ := hnx; simp at he; subst he; rfl
                          · obtain ⟨rfl, rfl, _⟩ := hnx; simp at he; subst he; rfl
                        · subst r'; subst idx
                          cases pc <;> simp [consProg] at hnx
                          obtain ⟨rfl, rfl, _⟩ := hnx; simp at he; subst he; rfl
                      | cons _ _ => simp [k19Launch] at hnx
                  | _ => simp [k19Launch] at hnx
              · rw [Function.update_of_ne hbb] at hpc; exact hw b' h' t' k' hpc e he
          | @fire b h0 t0 k0 _ _ atPC _ events =>
            have hfg : ∀ {m1 m2 es vs}, FireGroup (k19Launch r s numPidN tiledMSize w tileVal) b m1 es m2 vs →
                (∀ e ∈ es, e.actor = b) →
                (∀ z ∈ m1.history, z.program? = some a → z.owner = a) →
                ∀ z ∈ m2.history, z.program? = some a → z.owner = a := by
              intro m1 m2 es vs fg
              induction fg with
              | nil => exact fun _ h => h
              | cons _ _ _ _ _ ihfg =>
                intro hes h1
                apply ihfg (fun e he => hes e (.tail _ he))
                intro z hz hp
                simp only [List.mem_append, List.mem_singleton] at hz
                rcases hz with hz | rfl
                · exact h1 z hz hp
                · simp [Occurrence.program?] at hp; subst hp
                  exact hes _ (.head _)
            apply ih (hfg events (hw b h0 t0 k0 atPC) hhist)
            intro b' h' t' k' hpc e he
            dsimp only at hpc
            by_cases hbb : b' = b
            · subst hbb; simp at hpc
            · rw [Function.update_of_ne hbb] at hpc; exact hw b' h' t' k' hpc e he
          | deliver =>
            apply ih _ hw
            intro z hz hp
            simp only [List.mem_append, List.mem_singleton] at hz
            rcases hz with hz | rfl
            · exact hhist z hz hp
            · simp [Occurrence.program?] at hp
      exact go run (by simp [Launch.initial]) (fun b h t k hpc => by
        cases hs : (k19Launch r s numPidN tiledMSize w tileVal).start b <;> simp [Launch.initial, hs] at hpc)
    rw [hown x hx px, hown y hy py]
    exact Or.inl (agent_within_refl a)
  uniqueThreadPath := by
    intro σ sched f run x hx _ _ c g t hth
    have hnoThread : ∀ z ∈ f.history, ∀ c g t, z.owner ≠ .thread c g t := by
      have go : ∀ {c1 c2 cs}, Run (k19Launch r s numPidN tiledMSize w tileVal) c1 cs c2 →
          c1.pending = [] →
          (∀ z ∈ c1.history, ∀ c g t, z.owner ≠ .thread c g t) →
          (∀ b pc, c1.pc b = some (.ready pc) → ∃ c, b = .cta c) →
          (∀ b h t k, c1.pc b = some (.waiting h t k) →
            (∃ c, b = .cta c) ∧ ∀ e ∈ h :: t, e.actor = b ∧ ∀ tr, e.event ≠ .initiate tr) →
          ∀ z ∈ c2.history, ∀ c g t, z.owner ≠ .thread c g t := by
        intro c1 c2 cs r_
        induction r_ with
        | nil => exact fun _ h _ _ => h
        | @cons s0 _ _ _ _ st _ ih =>
          intro hpend hhist hrd hwt
          cases st with
          | @segment b pc seg _ atPC _ _ _ _ =>
            obtain ⟨cb, hcb⟩ := hrd b pc atPC
            apply ih hpend
            · intro z hz c' g' t'
              simp only [List.mem_append, List.mem_singleton] at hz
              rcases hz with hz | rfl
              · exact hhist z hz c' g' t'
              · rw [hcb]; simp [Occurrence.owner]
            · intro b' pc' hpc
              dsimp only at hpc
              by_cases hbb : b' = b
              · subst b'; simp only [Function.update_self] at hpc
                cases hnx : ((k19Launch r s numPidN tiledMSize w tileVal).program b).next pc s0.mem <;>
                  (rw [hnx] at hpc; simp [Next.cursor] at hpc)
              · rw [Function.update_of_ne hbb] at hpc; exact hrd b' pc' hpc
            · intro b' h' t' k' hpc
              dsimp only at hpc
              by_cases hbb : b' = b
              · subst b'; simp only [Function.update_self] at hpc
                cases hnx : ((k19Launch r s numPidN tiledMSize w tileVal).program b).next pc s0.mem with
                | finish => rw [hnx] at hpc; simp [Next.cursor] at hpc
                | emitGroup h0 t0 k0 =>
                  rw [hnx] at hpc
                  simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                  obtain ⟨rfl, rfl, rfl⟩ := hpc
                  refine ⟨⟨cb, hcb⟩, fun e he => ?_⟩
                  rw [hcb] at hnx ⊢
                  rcases cb with ⟨r', pid⟩
                  cases pid with
                  | nil => simp [k19Launch] at hnx
                  | cons idx rest =>
                    cases rest with
                    | nil =>
                      simp only [k19Launch] at hnx
                      split_ifs at hnx with hr hi hk
                      · subst r'; cases pc <;> simp [prodProg] at hnx
                        · obtain ⟨rfl, rfl, _⟩ := hnx; simp [prodAddEmit] at he; subst he; exact ⟨rfl, fun _ h => by cases h⟩
                        · obtain ⟨rfl, rfl, _⟩ := hnx; simp [prodSignalEmit] at he; subst he; exact ⟨rfl, fun _ h => by cases h⟩
                      · subst r'; subst idx; cases pc <;> simp [consProg] at hnx
                        obtain ⟨rfl, rfl, _⟩ := hnx; simp [consWaitEmit] at he; subst he; exact ⟨rfl, fun _ h => by cases h⟩
                    | cons _ _ => simp [k19Launch] at hnx
              · rw [Function.update_of_ne hbb] at hpc; exact hwt b' h' t' k' hpc
          | @fire b h0 t0 k0 _ _ atPC _ events =>
            obtain ⟨⟨cb, hcb⟩, hact⟩ := hwt b h0 t0 k0 atPC
            have hfg : ∀ {m1 m2 es vs}, FireGroup (k19Launch r s numPidN tiledMSize w tileVal) b m1 es m2 vs →
                m1.pending = [] →
                (∀ e ∈ es, e.actor = b ∧ ∀ tr, e.event ≠ .initiate tr) →
                (∀ z ∈ m1.history, ∀ c' g' t', z.owner ≠ .thread c' g' t') →
                m2.pending = [] ∧ ∀ z ∈ m2.history, ∀ c' g' t', z.owner ≠ .thread c' g' t' := by
              intro m1 m2 es vs fg
              induction fg with
              | nil => exact fun hp _ h => ⟨hp, h⟩
              | @cons s0 x0 _ _ _ _ _ _ _ _ _ hf _ ihfg =>
                intro hp hes h1
                have htail : ∀ z ∈ s0.history ++ [.issued b x0], ∀ c' g' t', z.owner ≠ .thread c' g' t' := by
                  intro z hz c' g' t'
                  simp only [List.mem_append, List.mem_singleton] at hz
                  rcases hz with hz | rfl
                  · exact h1 z hz c' g' t'
                  · simp [Occurrence.owner, (hes _ (.head _)).1, hcb]
                cases hf with
                | initiate => exact absurd rfl ((hes _ (.head _)).2 _)
                | _ => exact ihfg hp (fun e he => hes e (.tail _ he)) htail
            obtain ⟨hpend', hhist'⟩ := hfg events hpend hact hhist
            apply ih hpend' hhist'
            · intro b' pc' hpc
              dsimp only at hpc
              by_cases hbb : b' = b
              · subst hbb; exact ⟨cb, hcb⟩
              · rw [Function.update_of_ne hbb] at hpc; exact hrd b' pc' hpc
            · intro b' h' t' k' hpc
              dsimp only at hpc
              by_cases hbb : b' = b
              · subst hbb; simp at hpc
              · rw [Function.update_of_ne hbb] at hpc; exact hwt b' h' t' k' hpc
          | deliver houtst => simp [hpend] at houtst
      exact go run rfl (by simp [Launch.initial]) (fun b pc hpc => by
        cases b with
        | cta c => exact ⟨c, rfl⟩
        | _ => simp [Launch.initial, k19Launch] at hpc) (fun b h t k hpc => by
        cases hs : (k19Launch r s numPidN tiledMSize w tileVal).start b <;> simp [Launch.initial, hs] at hpc)
    exact absurd hth (hnoThread x hx c g t)
  rosters := by
    apply Launch.BarrierFree.rosters
    rintro x ⟨a, pc, σ, h, t, k, hnx, hmem⟩
    cases a with
    | cta c =>
      rcases c with ⟨r', pid⟩
      cases pid with
      | nil => simp [k19Launch] at hnx
      | cons idx rest =>
        cases rest with
        | nil =>
          simp only [k19Launch] at hnx
          split_ifs at hnx with hr hi hk
          · subst hr; cases pc <;> simp [prodProg] at hnx
            · obtain ⟨rfl, rfl, _⟩ := hnx; simp [prodAddEmit] at hmem; subst hmem; simp [Event.bump?]
            · obtain ⟨rfl, rfl, _⟩ := hnx; simp [prodSignalEmit] at hmem; subst hmem; simp [Event.bump?]
          · subst r'; subst idx; cases pc <;> simp [consProg] at hnx
            obtain ⟨rfl, rfl, _⟩ := hnx; simp [consWaitEmit] at hmem; subst hmem
            refine ⟨by simp [Event.bump?], ?_, ?_⟩
            · intro c cmp n m h1 hbar
              simp at h1; rcases h1 with ⟨rfl, _, _, _⟩; simp [Counter.IsBarrier] at hbar
            · intro t b h1 _; simp at h1
        | cons _ _ => simp [k19Launch] at hnx
    | _ => simp [k19Launch] at hnx

/-- Happens-before chain from every tile write `i : Fin K` to the consumer's read,
constructed purely from program order + CUDA `ReadsFrom` release sequences + `SyncEdge.hb_of_readsFrom`
(zero `CountingEdge`s). -/
private theorem k19Inv_hb_write_to_read {r s numPidN tiledMSize w tileVal}
    {g : K19Ghost (numPidN * tiledMSize)} {c : Config K19PC}
    (inv : K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal) g c)
    {ir : Nat} (hr : g.readAt = some ir) (i : Fin (numPidN * tiledMSize)) :
    ∃ iw, g.wrote i = some iw ∧ iw < ir ∧
      HB (k19Launch r s numPidN tiledMSize w tileVal) c.history (tileAddr r s (numPidN * tiledMSize) i) iw ir := by
  let K := numPidN * tiledMSize
  let l := k19Launch r s numPidN tiledMSize w tileVal
  obtain ⟨_, _, _, _, _, _, hprods, _, ⟨_, hwin⟩, hsigH, hwaitH, hreadH, hwroteH, haddH, hhist⟩ := inv
  obtain ⟨iwait, hwaitEq, hltWR, hlenR, hgetR⟩ := hreadH ir hr
  obtain ⟨isig, hsigEq, hltSW, hlenW, hgetW⟩ := hwaitH iwait hwaitEq
  obtain ⟨w0, iaw, hwinEq, hawEq, hltAS, hlenS, hgetS⟩ := hsigH isig hsigEq
  obtain ⟨iaw', hawEq', hallAdd⟩ := hwin w0 hwinEq
  rw [hawEq] at hawEq'; cases hawEq'
  obtain ⟨iai, haiEq, hleIW⟩ := hallAdd i
  obtain ⟨iwi, hwiEq, hltWAi⟩ : ∃ iwi, g.wrote i = some iwi ∧ iwi < iai := by
    rcases hprods i with ⟨_, hn, _, _⟩ | ⟨_, _, hn, _, _⟩ | ⟨iwi, iai', h1, h2, h3, _, _, _⟩ | ⟨iwi, iai', h1, h2, h3, _, _⟩
    · rw [hn] at haiEq; cases haiEq
    · rw [hn] at haiEq; cases haiEq
    · rw [haiEq] at h2; cases h2; exact ⟨iwi, h1, h3⟩
    · rw [haiEq] at h2; cases h2; exact ⟨iwi, h1, h3⟩
  obtain ⟨_, hgetWi⟩ := hwroteH i iwi hwiEq
  obtain ⟨_, hgetAi⟩ := haddH i iai haiEq
  obtain ⟨_, hgetAw⟩ := haddH w0 iaw hawEq
  let p := tileAddr r s K i
  -- Step 1: PO from `iwi` (write tile i) to `iai` (atom_add by prod i).
  have h1 : HB l c.history p iwi iai :=
    .single ⟨_, _, hgetWi, hgetAi, hltWAi, Or.inl ⟨prodAgent r i.val, rfl, rfl⟩⟩
  -- Step 2: `iai` to `iaw` via CUDA release sequence (`ReadsFrom` + `SyncEdge.hb_of_readsFrom`) if `iai < iaw`.
  have h12 : HB l c.history p iwi iaw := by
    by_cases hlt : iai < iaw
    · have hrf : ReadsFrom c.history iai iaw (.word (counterAddr r s)) := by
        refine ⟨hlt, fun k x _ _ hkx => ?_, by simp [Counter.IsBarrier]⟩
        intro kd m hacc hwr
        cases hhist k x hkx with
        | prodWrite _ _ => cases kd <;> cases m <;> simp [Occurrence.access, tileAddr, counterAddr] at hacc
        | prodIdle _ => cases kd <;> cases m <;> simp [Occurrence.access] at hacc
        | prodAdd _ _ =>
          simp only [Occurrence.access, prodAddEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          exact ⟨hacc.1, .gpu, .acqRel, hacc.2.2⟩
        | prodSig _ _ _ => simp [Occurrence.access, prodSignalEmit, Event.accesses, scatterAddr, counterAddr] at hacc
        | consIdle => cases kd <;> cases m <;> simp [Occurrence.access] at hacc
        | consWait _ => simp [Occurrence.access, consWaitEmit, Event.accesses, scatterAddr, counterAddr] at hacc
        | consRead _ => cases kd <;> cases m <;> simp [Occurrence.access, outAddr, tileAddr, counterAddr] at hacc
      have hsync : SyncEdge l.reach p
          (prodAgent r i.val, .access .update (counterAddr r s) (.atomic .gpu .acqRel))
          (prodAgent r w0.val, .access .update (counterAddr r s) (.atomic .gpu .acqRel)) :=
        ⟨.word (counterAddr r s), .atomic .gpu .acqRel, .atomic .gpu .acqRel,
         by simp [Event.releaseOf?, AccessKind.writes],
         by simp [Event.acquireOf?, AccessKind.reads],
         by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prodAgent, prodCta, Agent.rankOf]⟩
      have h2 : HB l c.history p iai iaw :=
        SyncEdge.hb_of_readsFrom (m := .atomic .gpu .acqRel) hsync
          (by simp [hgetAi, Occurrence.event?, prodAddEmit])
          (by simp [hgetAw, Occurrence.event?, prodAddEmit])
          (by simp [Event.releaseOf?, AccessKind.writes]) hrf
      exact h1.trans h2
    · have heq : iai = iaw := by omega
      exact heq ▸ h1
  -- Step 3: PO from `iaw` (winner's atom_add) to `isig` (winner's T.st(scatter, 1)).
  have h3 : HB l c.history p iaw isig :=
    .single ⟨_, _, hgetAw, hgetS, hltAS, Or.inl ⟨prodAgent r w0.val, rfl, rfl⟩⟩
  -- Step 4: SyncEdge on `scatter_signal_buf[s]` from `isig` to `iwait` (no write between them).
  have hrfSig : ReadsFrom c.history isig iwait (.word (scatterAddr r s)) := by
    refine ⟨hltSW, fun k x hik _ hkx => ?_, by simp [Counter.IsBarrier]⟩
    intro kd m hacc hwr
    cases hhist k x hkx with
    | prodWrite _ _ => cases kd <;> cases m <;> simp [Occurrence.access, tileAddr, scatterAddr] at hacc
    | prodIdle _ => cases kd <;> cases m <;> simp [Occurrence.access] at hacc
    | prodAdd _ _ => simp [Occurrence.access, prodAddEmit, Event.accesses, counterAddr, scatterAddr] at hacc
    | prodSig _ _ hs' => rw [hsigEq] at hs'; cases hs'; omega
    | consIdle => cases kd <;> cases m <;> simp [Occurrence.access] at hacc
    | consWait _ =>
      simp only [Occurrence.access, consWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
      rw [hacc.1] at hwr; cases hwr
    | consRead _ => cases kd <;> cases m <;> simp [Occurrence.access, outAddr, tileAddr, scatterAddr] at hacc
  have hsyncSig : SyncEdge l.reach p
      (prodAgent r w0.val, .access .store (scatterAddr r s) (.atomic .gpu .release))
      (consAgent r K, .wait (.word (scatterAddr r s)) .eq 1 (.atomic .gpu .acquire)) :=
    ⟨.word (scatterAddr r s), .atomic .gpu .release, .atomic .gpu .acquire,
     by simp [Event.releaseOf?, AccessKind.writes],
     by simp [Event.acquireOf?],
     by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
          prodAgent, prodCta, consAgent, consCta, Agent.rankOf]⟩
  have h4 : HB l c.history p isig iwait :=
    SyncEdge.hb_of_readsFrom (m := .atomic .gpu .release) hsyncSig
      (by simp [hgetS, Occurrence.event?, prodSignalEmit])
      (by simp [hgetW, Occurrence.event?, consWaitEmit, K])
      (by simp [Event.releaseOf?, AccessKind.writes]) hrfSig
  -- Step 5: PO from `iwait` to `ir` (consumer's read segment).
  have h5 : HB l c.history p iwait ir :=
    .single ⟨_, _, hgetW, hgetR, hltWR, Or.inl ⟨consAgent r K, rfl, rfl⟩⟩
  exact ⟨iwi, hwiEq, by omega, ((h12.trans h3).trans h4).trans h5⟩

/-- Data-race freedom of `k19Launch` for arbitrary `numPidN ≥ 1`, `tiledMSize ≥ 1`. -/
theorem k19_drf (r : Rank) (s numPidN tiledMSize : Nat) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) (init : DistState)
    (hClr : ClearedK19Flags r s init) :
    DRF (k19Launch r s numPidN tiledMSize w tileVal) init := by
  intro sched final run
  obtain ⟨g, inv⟩ := k19Inv_run hClr run
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hax, hay, hwr, hnotAt, hnotHB⟩
  have hhist := inv.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  -- Classify `x` and `y` using `hhist`; only tile accesses can conflict, and they are ordered by `k19Inv_hb_write_to_read`.
  cases hhist i x hxi with
  | prodWrite pi hpi =>
    rcases k with _ | _ | _ <;> rcases m with _ | _ | _ <;> simp [Occurrence.access] at hax
    subst p
    cases hhist j y hyj with
    | prodWrite pj hpj =>
      rcases k' with _ | _ | _ <;> rcases m' with _ | _ | _ <;> simp [Occurrence.access] at hay
      have heq := tileAddr_inj hay; subst heq
      rw [hpi] at hpj; cases hpj; omega
    | prodIdle _ => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | prodAdd _ _ => simp [Occurrence.access, prodAddEmit, Event.accesses, counterAddr, tileAddr] at hay
    | prodSig _ _ _ => simp [Occurrence.access, prodSignalEmit, Event.accesses, scatterAddr, tileAddr] at hay
    | consIdle => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | consWait _ => simp [Occurrence.access, consWaitEmit, Event.accesses, scatterAddr, tileAddr] at hay
    | consRead hrj =>
      obtain ⟨iwi, hwiEq, _, hhb⟩ := k19Inv_hb_write_to_read inv hrj pi
      rw [hpi] at hwiEq; cases hwiEq
      exact hnotHB hhb
  | prodIdle _ => cases k <;> cases m <;> simp [Occurrence.access] at hax
  | prodAdd _ _ =>
    simp only [Occurrence.access, prodAddEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hhist j y hyj with
    | prodWrite _ _ => cases k' <;> cases m' <;> simp [Occurrence.access, tileAddr, counterAddr] at hay
    | prodIdle _ => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | prodAdd _ _ =>
      simp only [Occurrence.access, prodAddEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      obtain ⟨rfl, _, rfl⟩ := hay
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, prodAddEmit, prodAgent, prodCta, Agent.rankOf])
    | prodSig _ _ _ => simp [Occurrence.access, prodSignalEmit, Event.accesses, scatterAddr, counterAddr] at hay
    | consIdle => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | consWait _ => simp [Occurrence.access, consWaitEmit, Event.accesses, scatterAddr, counterAddr] at hay
    | consRead _ => cases k' <;> cases m' <;> simp [Occurrence.access, tileAddr, outAddr, counterAddr] at hay
  | prodSig _ _ hsi =>
    simp only [Occurrence.access, prodSignalEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hhist j y hyj with
    | prodWrite _ _ => cases k' <;> cases m' <;> simp [Occurrence.access, tileAddr, scatterAddr] at hay
    | prodIdle _ => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | prodAdd _ _ => simp [Occurrence.access, prodAddEmit, Event.accesses, counterAddr, scatterAddr] at hay
    | prodSig _ _ hsj => rw [hsi] at hsj; cases hsj; omega
    | consIdle => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | consWait _ =>
      simp only [Occurrence.access, consWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      obtain ⟨rfl, _, rfl⟩ := hay
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, prodSignalEmit, consWaitEmit,
        prodAgent, prodCta, consAgent, consCta, Agent.rankOf])
    | consRead _ => cases k' <;> cases m' <;> simp [Occurrence.access, tileAddr, outAddr, scatterAddr] at hay
  | consIdle => cases k <;> cases m <;> simp [Occurrence.access] at hax
  | consWait hwi =>
    simp only [Occurrence.access, consWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hhist j y hyj with
    | prodWrite _ _ => cases k' <;> cases m' <;> simp [Occurrence.access, tileAddr, scatterAddr] at hay
    | prodIdle _ => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | prodAdd _ _ => simp [Occurrence.access, prodAddEmit, Event.accesses, counterAddr, scatterAddr] at hay
    | prodSig _ _ _ =>
      simp only [Occurrence.access, prodSignalEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      obtain ⟨rfl, _, rfl⟩ := hay
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, prodSignalEmit, consWaitEmit,
        prodAgent, prodCta, consAgent, consCta, Agent.rankOf])
    | consIdle => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | consWait hwj => rw [hwi] at hwj; cases hwj; omega
    | consRead _ => cases k' <;> cases m' <;> simp [Occurrence.access, tileAddr, outAddr, scatterAddr] at hay
  | consRead hri =>
    cases hhist j y hyj with
    | prodWrite pj hpj =>
      rcases k' with _ | _ | _ <;> rcases m' with _ | _ | _ <;> simp [Occurrence.access] at hay
      obtain ⟨iwj, hwjEq, hlt, _⟩ := k19Inv_hb_write_to_read (w := w) inv hri pj
      rw [hpj] at hwjEq; cases hwjEq; omega
    | prodIdle _ => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | prodAdd _ _ =>
      simp only [Occurrence.access, prodAddEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      obtain ⟨rfl, rfl, rfl⟩ := hay
      cases k <;> cases m <;> simp [Occurrence.access, tileAddr, outAddr, counterAddr] at hax
    | prodSig _ _ _ =>
      simp only [Occurrence.access, prodSignalEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      obtain ⟨rfl, rfl, rfl⟩ := hay
      cases k <;> cases m <;> simp [Occurrence.access, tileAddr, outAddr, scatterAddr] at hax
    | consIdle => cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    | consWait _ =>
      simp only [Occurrence.access, consWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      obtain ⟨rfl, rfl, rfl⟩ := hay
      cases k <;> cases m <;> simp [Occurrence.access, tileAddr, outAddr, scatterAddr] at hax
    | consRead hrj => rw [hri] at hrj; cases hrj; omega

private theorem no_inFlight_of_k19Inv {r s numPidN tiledMSize tileVal g c}
    (inv : K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal) g c)
    (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, hpos, _⟩
  have h1 : 0 < c.trace.countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨ae, haeMem, haeEq⟩ := List.countP_pos_iff.mp h1
  have htEq : ae.2 = .initiate t := of_decide_eq_true haeEq
  obtain ⟨occ, hoccMem, hoccEv⟩ := List.mem_filterMap.mp haeMem
  obtain ⟨idx, hlt, rfl⟩ := List.mem_iff_getElem.mp hoccMem
  have hidx : c.history[idx]? = some c.history[idx] := List.getElem?_eq_getElem hlt
  have hhist := inv.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  generalize hx : c.history[idx] = x at hoccEv hidx
  cases hhist idx x hidx <;>
    simp [Occurrence.event?, prodAddEmit, prodSignalEmit, consWaitEmit] at hoccEv
  all_goals (subst hoccEv; cases htEq)

/-- Fault freedom of `k19Launch` on every reachable configuration. -/
theorem k19_no_fault (r : Rank) (s numPidN tiledMSize : Nat) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) (init : DistState)
    (hClr : ClearedK19Flags r s init) :
    ∀ sched final, Run (k19Launch r s numPidN tiledMSize w tileVal)
      ((k19Launch r s numPidN tiledMSize w tileVal).initial init) sched final →
      ¬ Fault (k19Launch r s numPidN tiledMSize w tileVal) final := by
  intro sched final run
  obtain ⟨g, inv⟩ := k19Inv_run hClr run
  let K := numPidN * tiledMSize
  let l := k19Launch r s numPidN tiledMSize w tileVal
  have hnf := no_inFlight_of_k19Inv inv
  rintro (⟨a, cur, atPC, hstuck, hmatch⟩ | ⟨o, ho, _⟩)
  · by_cases hconsEq : a = consAgent r K
    · subst hconsEq
      rcases inv.2.2.2.2.2.2.2.1 with ⟨_, _, hpc | hpc⟩ | ⟨_, _, _, hpc⟩ | ⟨_, _, _, _, _, hpc⟩
      · rw [hpc] at atPC; cases atPC
        apply hstuck
        refine ⟨_, step.segment (seg := (consProg r s K).segment .cWait) hpc (by rw [k19Launch_prog_cons]) rfl ?_ rfl⟩
        intro p hp; simp [consProg, idleSeg] at hp
      · rw [hpc] at atPC; cases atPC
        by_cases hsigS : g.signaled.isSome
        · apply hstuck
          refine ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
            (FireGroup.cons
              (fun kd p m hp => by
                simp only [consWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
                obtain ⟨_, rfl, _⟩ := hp
                exact ⟨trivial, Or.inl rfl⟩)
              (fun _ p _ _ => hnf p)
              (by rintro (⟨o, ho, _⟩ | ⟨⟨_, _, heq⟩, _⟩)
                  · rw [inv.1] at ho; cases ho
                  · cases heq)
              (Fire.wait (consAgent r K) (.word (scatterAddr r s)) .eq 1 (.atomic .gpu .acquire) 1
                (by simp [Machine.count?, inv.2.2.1, hsigS]) rfl)
              (.nil _))⟩
        · apply hmatch
          refine ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
            [], consWaitEmit r s K, [], final.toMachine, [], rfl, .nil _, ?_, (fun _ p _ _ => hnf p), Or.inr ?_⟩
          · intro kd p m hp
            simp only [consWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
            obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
          · refine ⟨.word (scatterAddr r s), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl, ?_, by simp [Cmp.holds]⟩
            simp [Machine.count?, inv.2.2.1, hsigS]
      · rw [hpc] at atPC; cases atPC
        apply hstuck
        refine ⟨_, step.segment (seg := (consProg r s K).segment .cRead) hpc (by rw [k19Launch_prog_cons]) rfl ?_ rfl⟩
        intro p hp
        refine ⟨?_, hnf p⟩
        rcases hp with ⟨i, rfl⟩ | rfl <;> exact ⟨trivial, Or.inl rfl⟩
      · rw [hpc] at atPC; cases atPC
    · have hprodEx : ∃ i : Fin K, a = prodAgent r i.val := by
        by_contra hno; push Not at hno
        rw [inv.2.2.2.2.2.1 a hno hconsEq] at atPC; cases atPC
      obtain ⟨i, rfl⟩ := hprodEx
      rcases inv.2.2.2.2.2.2.1 i with ⟨_, _, _, hpc⟩ | ⟨_, _, _, _, hpc⟩ | ⟨_, _, _, _, _, _, _, hpc | hpc⟩ | ⟨_, _, _, _, _, _, hpc | hpc⟩
      · rw [hpc] at atPC; cases atPC
        apply hstuck
        refine ⟨_, step.segment (seg := (prodProg r s K i tileVal).segment .pWrite) hpc (by rw [k19Launch_prog_prod i]) rfl ?_ rfl⟩
        intro p hp
        refine ⟨?_, hnf p⟩
        rcases hp with hp | rfl
        · exact hp.elim
        · exact ⟨trivial, Or.inl rfl⟩
      · rw [hpc] at atPC; cases atPC
        apply hstuck
        refine ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
          (FireGroup.cons
            (fun kd p m hp => by
              simp only [prodAddEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
              obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => hnf p)
            (by rintro (⟨o, ho, _⟩ | ⟨⟨_, _, heq⟩, _⟩)
                · rw [inv.1] at ho; cases ho
                · cases heq)
            (Fire.update ..) (.nil _))⟩
      · rw [hpc] at atPC; cases atPC
        apply hstuck
        refine ⟨_, step.segment (seg := (prodProg r s K i tileVal).segment .pSignal) hpc (by rw [k19Launch_prog_prod i]) rfl ?_ rfl⟩
        intro p hp; simp [prodProg, idleSeg] at hp
      · rw [hpc] at atPC; cases atPC
        apply hstuck
        refine ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
          (FireGroup.cons
            (fun kd p m hp => by
              simp only [prodSignalEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
              obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => hnf p)
            (by rintro (⟨o, ho, _⟩ | ⟨⟨_, _, heq⟩, _⟩)
                · rw [inv.1] at ho; cases ho
                · cases heq)
            (Fire.store ..) (.nil _))⟩
      · rw [hpc] at atPC; cases atPC
        apply hstuck
        refine ⟨_, step.segment (seg := (prodProg r s K i tileVal).segment .pDone) hpc (by rw [k19Launch_prog_prod i]) rfl ?_ rfl⟩
        intro p hp; simp [prodProg, idleSeg] at hp
      · rw [hpc] at atPC; cases atPC
  · rw [inv.1] at ho; cases ho

/-- Full `ImplementsAll` for the symbolic-`K` K19 counting-barrier handoff launch. -/
theorem k19_implements_all (r : Rank) (s numPidN tiledMSize : Nat)
    (hN : 0 < numPidN) (hM : 0 < tiledMSize) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) (init : DistState)
    (hClr : ClearedK19Flags r s init) :
    ImplementsAll (k19Launch r s numPidN tiledMSize w tileVal) init
      (k19Post r s numPidN tiledMSize tileVal) := by
  refine ⟨⟨k19_sound_launch r s numPidN tiledMSize w tileVal,
    k19_drf r s numPidN tiledMSize w tileVal init hClr,
    k19_no_fault r s numPidN tiledMSize w tileVal init hClr⟩, ?_⟩
  intro sched final run hcomp
  obtain ⟨g, inv⟩ := k19Inv_run hClr run
  let K := numPidN * tiledMSize
  have hK : 0 < K := Nat.mul_pos hN hM
  have hconsDone := hcomp.1 (consAgent r K)
  obtain ⟨iwait, ir, hwaitS, hreadS, _, _⟩ : ∃ iw ir, g.waited = some iw ∧ g.readAt = some ir ∧ iw < ir ∧ final.pc (consAgent r K) = none := by
    rcases inv.2.2.2.2.2.2.2.1 with ⟨_, _, hpc | hpc⟩ | ⟨_, _, _, hpc⟩ | h
    · rw [hpc] at hconsDone; cases hconsDone
    · rw [hpc] at hconsDone; cases hconsDone
    · rw [hpc] at hconsDone; cases hconsDone
    · exact h
  obtain ⟨isig, hsigS, _, _, _⟩ := inv.2.2.2.2.2.2.2.2.2.2.1 iwait hwaitS
  have hallWrote : ∀ i : Fin K, (g.wrote i).isSome := fun i => by
    have hpc := hcomp.1 (prodAgent r i.val)
    rcases inv.2.2.2.2.2.2.1 i with ⟨_, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, _, h | h⟩ | ⟨iw, _, hwi, _, _, _, _⟩
    · rw [h] at hpc; cases hpc
    · rw [h] at hpc; cases hpc
    · rw [h] at hpc; cases hpc
    · rw [h] at hpc; cases hpc
    · simp [hwi]
  have hallAdd : ∀ i : Fin K, (g.added i).isSome := fun i => by
    have hpc := hcomp.1 (prodAgent r i.val)
    rcases inv.2.2.2.2.2.2.1 i with ⟨_, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, _, h | h⟩ | ⟨_, ia, _, hai, _, _, _⟩
    · rw [h] at hpc; cases hpc
    · rw [h] at hpc; cases hpc
    · rw [h] at hpc; cases hpc
    · rw [h] at hpc; cases hpc
    · simp [hai]
  have hcntFull : countAdded g = K := by
    unfold countAdded
    have hfilt : (Finset.univ.filter fun i : Fin K => (g.added i).isSome) = Finset.univ := by
      ext i; simp [hallAdd i]
    rw [hfilt, Finset.card_univ, Fintype.card_fin]
  refine ⟨fun i => inv.2.2.2.1 i (hallWrote i),
    inv.2.2.2.2.1 (by simp [hreadS]),
    by rw [inv.2.1, hcntFull],
    by rw [inv.2.2.1]; simp [hsigS]⟩

/-- Every completed execution has a happens-before chain from EVERY producer tile write
`i : Fin (numPidN * tiledMSize)` to the local intra-GPU consumer's read. -/
theorem k19_hb_all_tiles (r : Rank) (s numPidN tiledMSize : Nat) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) (init : DistState)
    (hClr : ClearedK19Flags r s init) {sched final}
    (run : Run (k19Launch r s numPidN tiledMSize w tileVal)
      ((k19Launch r s numPidN tiledMSize w tileVal).initial init) sched final)
    (hcomp : Complete final) (i : Fin (numPidN * tiledMSize)) :
    ∃ iw ir, iw < ir ∧
      final.history[iw]? = some (.segment (prodAgent r i.val) ∅ {tileAddr r s (numPidN * tiledMSize) i}) ∧
      final.history[ir]? = some (.segment (consAgent r (numPidN * tiledMSize))
        {p | ∃ j : Fin (numPidN * tiledMSize), p = tileAddr r s (numPidN * tiledMSize) j} {outAddr r s}) ∧
      HB (k19Launch r s numPidN tiledMSize w tileVal) final.history
        (tileAddr r s (numPidN * tiledMSize) i) iw ir := by
  obtain ⟨g, inv⟩ := k19Inv_run hClr run
  have hconsDone := hcomp.1 (consAgent r (numPidN * tiledMSize))
  obtain ⟨_, ir, _, hreadS, _, _⟩ : ∃ iw ir, g.waited = some iw ∧ g.readAt = some ir ∧ iw < ir ∧
      final.pc (consAgent r (numPidN * tiledMSize)) = none := by
    rcases inv.2.2.2.2.2.2.2.1 with ⟨_, _, hpc | hpc⟩ | ⟨_, _, _, hpc⟩ | h
    · rw [hpc] at hconsDone; cases hconsDone
    · rw [hpc] at hconsDone; cases hconsDone
    · rw [hpc] at hconsDone; cases hconsDone
    · exact h
  obtain ⟨iw, hwi, hlt, hhb⟩ := k19Inv_hb_write_to_read inv hreadS i
  obtain ⟨_, hgetW⟩ := inv.2.2.2.2.2.2.2.2.2.2.2.2.1 i iw hwi
  obtain ⟨_, _, _, _, hgetR⟩ := inv.2.2.2.2.2.2.2.2.2.2.2.1 ir hreadS
  exact ⟨iw, ir, hlt, hgetW, hgetR, hhb⟩

/-- Measure decreasing strictly on every step from any reachable state to completion. -/
private def prodRem {r : Rank} {numPidN tiledMSize : Nat}
    (g : K19Ghost (numPidN * tiledMSize)) (c : Config K19PC) (i : Fin (numPidN * tiledMSize)) : Nat :=
  match c.pc (prodAgent r i.val) with
  | none => 0
  | some (.ready .pDone) => 1
  | some (.waiting ..) => if (g.added i).isSome then 2 else 4
  | some (.ready .pSignal) => 3
  | some (.ready .pWrite) => 5
  | _ => 0

private def consRem {r : Rank} {numPidN tiledMSize : Nat} (c : Config K19PC) : Nat :=
  match c.pc (consAgent r (numPidN * tiledMSize)) with
  | none => 0
  | some (.ready .cRead) => 1
  | some (.waiting ..) => 2
  | some (.ready .cWait) => 3
  | _ => 0

private def totalRem {r : Rank} {numPidN tiledMSize : Nat}
    (g : K19Ghost (numPidN * tiledMSize)) (c : Config K19PC) : Nat :=
  (∑ i : Fin (numPidN * tiledMSize), prodRem (r := r) g c i) +
    consRem (r := r) (numPidN := numPidN) (tiledMSize := tiledMSize) c

private theorem run_trans {P} {l : Launch P} {a b c : Config P} {s1 s2 : Schedule}
    (r1 : Run l a s1 b) (r2 : Run l b s2 c) : Run l a (s1 ++ s2) c := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- From any `K19Inv` state, either the configuration is `Complete` or there exists a
single step strictly decreasing `totalRem`. -/
private theorem k19_progress_step {r s numPidN tiledMSize w tileVal}
    (hN : 0 < numPidN) (hM : 0 < tiledMSize)
    {g : K19Ghost (numPidN * tiledMSize)} {c : Config K19PC}
    (inv : K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal) g c) :
    Complete c ∨
    ∃ ch c' g', step (k19Launch r s numPidN tiledMSize w tileVal) c ch c' ∧
      K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal) g' c' ∧
      totalRem (r := r) g' c' < totalRem (r := r) g c := by
  let K := numPidN * tiledMSize
  let l := k19Launch r s numPidN tiledMSize w tileVal
  have hK : 0 < K := Nat.mul_pos hN hM
  have hnf := no_inFlight_of_k19Inv inv
  -- First, if any producer still has a cursor, step that producer (never blocks!).
  by_cases hexP : ∃ i : Fin K, c.pc (prodAgent r i.val) ≠ none
  · right
    obtain ⟨i, hi⟩ := hexP
    have hstepP : ∃ c', step l c (.agent (prodAgent r i.val)) c' := by
      rcases inv.2.2.2.2.2.2.1 i with ⟨_, _, _, hpc⟩ | ⟨_, _, _, _, hpc⟩ | ⟨_, _, _, _, _, _, _, hpc | hpc⟩ | ⟨_, _, _, _, _, _, hpc | hpc⟩
      · refine ⟨_, step.segment (seg := (prodProg r s K i tileVal).segment .pWrite) hpc (by rw [k19Launch_prog_prod i]) rfl ?_ rfl⟩
        intro p hp; refine ⟨?_, hnf p⟩
        rcases hp with hp | rfl
        · exact hp.elim
        · exact ⟨trivial, Or.inl rfl⟩
      · refine ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
          (FireGroup.cons
            (fun kd p m hp => by
              simp only [prodAddEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
              obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => hnf p)
            (by rintro (⟨o, ho, _⟩ | ⟨⟨_, _, heq⟩, _⟩)
                · rw [inv.1] at ho; cases ho
                · cases heq)
            (Fire.update ..) (.nil _))⟩
      · refine ⟨_, step.segment (seg := (prodProg r s K i tileVal).segment .pSignal) hpc (by rw [k19Launch_prog_prod i]) rfl ?_ rfl⟩
        intro p hp; simp [prodProg, idleSeg] at hp
      · refine ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
          (FireGroup.cons
            (fun kd p m hp => by
              simp only [prodSignalEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
              obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => hnf p)
            (by rintro (⟨o, ho, _⟩ | ⟨⟨_, _, heq⟩, _⟩)
                · rw [inv.1] at ho; cases ho
                · cases heq)
            (Fire.store ..) (.nil _))⟩
      · refine ⟨_, step.segment (seg := (prodProg r s K i tileVal).segment .pDone) hpc (by rw [k19Launch_prog_prod i]) rfl ?_ rfl⟩
        intro p hp; simp [prodProg, idleSeg] at hp
      · exact absurd hpc hi
    obtain ⟨c', hst⟩ := hstepP
    obtain ⟨g', inv'⟩ := k19Inv_step inv hst
    refine ⟨.agent (prodAgent r i.val), c', g', hst, inv', ?_⟩
    -- Consumer PC unchanged; every producer `j ≠ i` keeps same `prodRem`; producer `i` strictly decreases `prodRem`.
    have hconsUnch : consRem (r := r) (numPidN := numPidN) (tiledMSize := tiledMSize) c' =
        consRem (r := r) (numPidN := numPidN) (tiledMSize := tiledMSize) c := by
      have hne : consAgent r (numPidN * tiledMSize) ≠ prodAgent r i.val := (prodAgent_ne_consAgent i).symm
      cases hst <;> simp [consRem, Function.update_of_ne hne]
    have hotherLe : ∀ j : Fin K, j ≠ i →
        prodRem (r := r) g' c' j = prodRem (r := r) g c j := by
      intro j hji
      have hne : prodAgent r j.val ≠ prodAgent r i.val := fun h => hji (Fin.ext (prodAgent_inj h))
      have hpcEq : c'.pc (prodAgent r j.val) = c.pc (prodAgent r j.val) := by
        cases hst <;> simp [Function.update_of_ne hne]
      -- If `j` is waiting, `(g'.added j).isSome = (g.added j).isSome` because `c.pc` distinguishes `pWrite`-wait vs `pSignal`-wait.
      have haddEq : (g'.added j).isSome = (g.added j).isSome := by
        -- From `inv` and `inv'`, if `c.pc (prodAgent r j)` is `.waiting`, which emission determines `added j`.
        rcases inv.2.2.2.2.2.2.1 j with ⟨_, ha1, _, h1⟩ | ⟨_, _, ha1, _, h1⟩ | ⟨_, _, _, ha1, _, _, _, h1 | h1⟩ | ⟨_, _, _, ha1, _, _, h1 | h1⟩ <;>
        rcases inv'.2.2.2.2.2.2.1 j with ⟨_, ha2, _, h2⟩ | ⟨_, _, ha2, _, h2⟩ | ⟨_, _, _, ha2, _, _, _, h2 | h2⟩ | ⟨_, _, _, ha2, _, _, h2 | h2⟩ <;>
        rw [hpcEq] at h2 <;> rw [h1] at h2 <;> simp [prodAddEmit, prodSignalEmit] at h2 <;> simp [ha1, ha2]
      simp [prodRem, hpcEq, haddEq]
    have hltI : prodRem (r := r) g' c' i < prodRem (r := r) g c i := by
      cases hst with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.2.2.2.2.2.2.1 i with ⟨_, ha1, _, h1⟩ | ⟨_, _, _, _, h1⟩ | ⟨_, _, _, ha1, _, _, _, h1 | h1⟩ | ⟨_, _, _, ha1, _, _, h1 | h1⟩
        · rw [h1] at atPC; cases atPC
          have hpc' : Function.update c.pc (prodAgent r i.val) (((l.program (prodAgent r i.val)).next .pWrite c.mem).cursor)
              (prodAgent r i.val) = some (.waiting (prodAddEmit r s i.val .acqRel) []
              (fun vs => if oldNatOf vs = K - 1 then .pSignal else .pDone)) := by
            simp [l, k19Launch_prog_prod i, prodProg, Next.cursor, K]
          have ha2 : g'.added i = none := by
            rcases inv'.2.2.2.2.2.2.1 i with ⟨_, _, _, h2⟩ | ⟨_, _, ha2, _, h2⟩ | ⟨_, _, _, _, _, _, _, h2 | h2⟩ | ⟨_, _, _, _, _, _, h2 | h2⟩ <;>
              (dsimp only at h2; rw [hpc'] at h2; simp [prodAddEmit, prodSignalEmit] at h2)
            exact ha2
          simp only [prodRem, h1, hpc', ha2, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
          decide
        · rw [h1] at atPC; cases atPC
        · rw [h1] at atPC; cases atPC
          have hpc' : Function.update c.pc (prodAgent r i.val) (((l.program (prodAgent r i.val)).next .pSignal c.mem).cursor)
              (prodAgent r i.val) = some (.waiting (prodSignalEmit r s i.val (.atomic .gpu .release)) [] (fun _ => .pDone)) := by
            simp [l, k19Launch_prog_prod i, prodProg, Next.cursor]
          have ha2 : (g'.added i).isSome := by
            rcases inv'.2.2.2.2.2.2.1 i with ⟨_, _, _, h2⟩ | ⟨_, _, _, _, h2⟩ | ⟨_, _, _, ha2, _, _, _, h2 | h2⟩ | ⟨_, _, _, _, _, _, h2 | h2⟩ <;>
              (dsimp only at h2; rw [hpc'] at h2; simp [prodAddEmit, prodSignalEmit] at h2)
            simp [ha2]
          simp only [prodRem, h1, hpc', ha2, ↓reduceIte]
          decide
        · rw [h1] at atPC; cases atPC
        · rw [h1] at atPC; cases atPC
          have hpc' : Function.update c.pc (prodAgent r i.val) (((l.program (prodAgent r i.val)).next .pDone c.mem).cursor)
              (prodAgent r i.val) = none := by
            simp [l, k19Launch_prog_prod i, prodProg, Next.cursor]
          simp only [prodRem, h1, hpc']
          decide
        · rw [h1] at atPC; cases atPC
      | @fire _ _ _ _ _ _ atPC _ _ =>
        rcases inv.2.2.2.2.2.2.1 i with ⟨_, _, _, h1⟩ | ⟨_, _, ha1, _, h1⟩ | ⟨_, _, _, ha1, _, _, _, h1 | h1⟩ | ⟨_, _, _, _, _, _, h1 | h1⟩
        · rw [h1] at atPC; cases atPC
        · rw [h1] at atPC; cases atPC
          simp only [prodRem, h1, ha1, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Function.update_self]
          split_ifs <;> decide
        · rw [h1] at atPC; cases atPC
        · rw [h1] at atPC; cases atPC
          simp [prodRem, h1, ha1]
        · rw [h1] at atPC; cases atPC
        · rw [h1] at atPC; cases atPC
    unfold totalRem
    rw [hconsUnch]
    have hsumLt : (∑ j : Fin (numPidN * tiledMSize), prodRem (r := r) g' c' j) <
        ∑ j : Fin (numPidN * tiledMSize), prodRem (r := r) g c j :=
      Finset.sum_lt_sum (fun j _ => by
        by_cases hji : j = i
        · subst hji; omega
        · rw [hotherLe j hji])
        ⟨i, Finset.mem_univ i, hltI⟩
    omega
  · -- All producers are finished (`pc = none`). Therefore `g.signaled.isSome` holds!
    push Not at hexP
    by_cases hconsDone : c.pc (consAgent r K) = none
    · left
      refine ⟨fun a => ?_, fun o ho => by rw [inv.1] at ho; cases ho⟩
      by_cases hc : a = consAgent r K
      · exact hc ▸ hconsDone
      · by_cases hp : ∃ i : Fin K, a = prodAgent r i.val
        · obtain ⟨i, rfl⟩ := hp; exact hexP i
        · push Not at hp; exact inv.2.2.2.2.2.1 a hp hc
    · right
      have hsigSome : g.signaled.isSome := by
        have hallAdd : ∀ j : Fin K, (g.added j).isSome := fun j => by
          have hpc := hexP j
          rcases inv.2.2.2.2.2.2.1 j with ⟨_, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, _, h | h⟩ | ⟨_, ia, _, hai, _, _, _⟩
          · rw [h] at hpc; cases hpc
          · rw [h] at hpc; cases hpc
          · rw [h] at hpc; cases hpc
          · rw [h] at hpc; cases hpc
          · simp [hai]
        have hcntFull : countAdded g = K := by
          unfold countAdded
          have hfilt : (Finset.univ.filter fun j : Fin K => (g.added j).isSome) = Finset.univ := by
            ext j; simp [hallAdd j]
          rw [hfilt, Finset.card_univ, Fintype.card_fin]
        have hwinSome : g.winner.isSome := inv.2.2.2.2.2.2.2.2.1.1 hK hcntFull
        obtain ⟨w0, hw0⟩ := Option.isSome_iff_exists.mp hwinSome
        have hpcW := hexP w0
        rcases inv.2.2.2.2.2.2.1 w0 with ⟨_, _, hne, _⟩ | ⟨_, _, _, hne, _⟩ | ⟨_, _, _, _, _, _, _, h | h⟩ | ⟨_, _, _, _, _, hws, _⟩
        · exact absurd hw0 hne
        · exact absurd hw0 hne
        · rw [h] at hpcW; cases hpcW
        · rw [h] at hpcW; cases hpcW
        · exact hws hw0
      have hprodsZero : ∀ {g' c'}, (∀ j : Fin K, c'.pc (prodAgent r j.val) = none) →
          (∑ j : Fin K, prodRem (r := r) g' c' j) = 0 := by
        intro g' c' hz
        apply Finset.sum_eq_zero
        intro j _
        simp [prodRem, hz j]
      rcases inv.2.2.2.2.2.2.2.1 with ⟨_, _, hpc | hpc⟩ | ⟨_, _, _, hpc⟩ | ⟨_, _, _, _, _, hpc⟩
      · have hst : step l c (.agent (consAgent r K)) _ :=
          step.segment (seg := (consProg r s K).segment .cWait) hpc (by rw [k19Launch_prog_cons]) rfl
            (fun p hp => by simp [consProg, idleSeg] at hp) rfl
        obtain ⟨g', inv'⟩ := k19Inv_step inv hst
        refine ⟨_, _, g', hst, inv', ?_⟩
        unfold totalRem
        rw [hprodsZero hexP, hprodsZero (fun j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_consAgent (r := r) (K := K) j)]; exact hexP j)]
        simp [consRem, hpc, l, k19Launch_prog_cons, consProg, Next.cursor, K]
      · have hst : step l c (.agent (consAgent r K)) _ :=
          step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
            (FireGroup.cons
              (fun kd p m hp => by
                simp only [consWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
                obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
              (fun _ p _ _ => hnf p)
              (by rintro (⟨o, ho, _⟩ | ⟨⟨_, _, heq⟩, _⟩)
                  · rw [inv.1] at ho; cases ho
                  · cases heq)
              (Fire.wait (consAgent r K) (.word (scatterAddr r s)) .eq 1 (.atomic .gpu .acquire) 1
                (by simp [Machine.count?, inv.2.2.1, hsigSome]) rfl)
              (.nil _))
        obtain ⟨g', inv'⟩ := k19Inv_step inv hst
        refine ⟨_, _, g', hst, inv', ?_⟩
        unfold totalRem
        rw [hprodsZero hexP, hprodsZero (fun j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_consAgent (r := r) (K := K) j)]; exact hexP j)]
        simp [consRem, hpc, K]
      · have hst : step l c (.agent (consAgent r K)) _ :=
          step.segment (seg := (consProg r s K).segment .cRead) hpc (by rw [k19Launch_prog_cons]) rfl
            (fun p hp => ⟨by rcases hp with ⟨i, rfl⟩ | rfl <;> exact ⟨trivial, Or.inl rfl⟩, hnf p⟩) rfl
        obtain ⟨g', inv'⟩ := k19Inv_step inv hst
        refine ⟨_, _, g', hst, inv', ?_⟩
        unfold totalRem
        rw [hprodsZero hexP, hprodsZero (fun j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_consAgent (r := r) (K := K) j)]; exact hexP j)]
        simp [consRem, hpc, l, k19Launch_prog_cons, consProg, Next.cursor, K]
      · exact absurd hpc hconsDone

/-- Deadlock freedom (`CanCompleteFromEveryPrefix`) for symbolic `numPidN ≥ 1`, `tiledMSize ≥ 1`. -/
theorem k19_can_complete_from_every_prefix (r : Rank) (s numPidN tiledMSize : Nat)
    (hN : 0 < numPidN) (hM : 0 < tiledMSize) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) (init : DistState)
    (hClr : ClearedK19Flags r s init) :
    CanCompleteFromEveryPrefix (k19Launch r s numPidN tiledMSize w tileVal) init := by
  intro sched f run
  obtain ⟨g, inv⟩ := k19Inv_run hClr run
  have go : ∀ n c g,
      K19Inv (r := r) (s := s) (numPidN := numPidN) (tiledMSize := tiledMSize) (tileVal := tileVal) g c →
      totalRem (r := r) g c ≤ n →
      ∃ rest final, Run (k19Launch r s numPidN tiledMSize w tileVal) c rest final ∧ Complete final := by
    intro n
    induction n with
    | zero =>
      intro c g inv hle
      rcases k19_progress_step (w := w) hN hM inv with hcomp | ⟨_, _, _, _, _, hlt⟩
      · exact ⟨[], c, .nil c, hcomp⟩
      · omega
    | succ n ih =>
      intro c g inv hle
      rcases k19_progress_step (w := w) hN hM inv with hcomp | ⟨ch, c', g', hst, inv', hlt⟩
      · exact ⟨[], c, .nil c, hcomp⟩
      · obtain ⟨rest, final, rrest, hcomp⟩ := ih c' g' inv' (by omega)
        exact ⟨ch :: rest, final, .cons hst rrest, hcomp⟩
  exact go (totalRem (r := r) g f) f g inv (Nat.le_refl _)

/-- Existential completion (`Completes`) for symbolic `numPidN ≥ 1`, `tiledMSize ≥ 1`. -/
theorem k19_completes (r : Rank) (s numPidN tiledMSize : Nat)
    (hN : 0 < numPidN) (hM : 0 < tiledMSize) (w : CellWrites)
    (tileVal : Fin (numPidN * tiledMSize) → ℝ) (init : DistState)
    (hClr : ClearedK19Flags r s init) :
    Completes (k19Launch r s numPidN tiledMSize w tileVal) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    k19_can_complete_from_every_prefix r s numPidN tiledMSize hN hM w tileVal init hClr [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, k19_drf r s numPidN tiledMSize w tileVal init hClr sched final run⟩

/-! ## Section 4: Upstream `71e71457` Findings & Negative Controls -/

/-! ### Helper for proving `¬ HB` on concrete barrier-free, transfer-free histories -/

private noncomputable def putViewCell (σ : DistState) (a : Agent) (target : Addr) (v : MemCell) : DistState :=
  σ.setView a { σ.view a with
    mem := fun n i => if ViewName.address a n i = target then v else (σ.view a).mem n i }

private theorem step_segment_ex {P} {l : Launch P} {s : Config P} {a : Agent} {pc : P}
    {seg : Segment} {mem' : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = (l.program a).segment pc)
    (owner : seg.agent = a)
    (access : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt l.symm a p ∧ ¬ InFlight s.trace p)
    (success : seg.run s.mem = some mem')
    (hp0 : s.pending = []) :
    ∃ s', step l s (.agent a) s' ∧
      s'.mem = mem' ∧
      s'.history = s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)] ∧
      s'.pending = [] ∧
      s'.pc = Function.update s.pc a (((l.program a).next pc s.mem).cursor) :=
  ⟨_, step.segment atPC code owner access success, rfl, rfl, hp0, rfl⟩

private theorem step_fire1_ex {P} {l : Launch P} {s : Config P} {a : Agent} {e : Emission}
    {k : List (Option MemCell) → P} {mem' : DistState} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting e [] k))
    (owned : e.actor.within a)
    (access : e.event.AccessibleBy l.symm e.actor)
    (available : ∀ kd p m, (kd, p, m) ∈ e.event.accesses → ¬ InFlight s.trace p)
    (hp0 : s.pending = [])
    (hf : Fire l s.toMachine e mem' s.pending v) :
    ∃ s', step l s (.agent a) s' ∧
      s'.mem = mem' ∧
      s'.history = s.history ++ [.issued a e] ∧
      s'.pending = [] ∧
      s'.pc = Function.update s.pc a (some (.ready (k [v]))) :=
  ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; exact owned)
      (FireGroup.cons access available
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hp0] at ho; cases ho))
        hf (.nil _)),
   rfl, rfl, hp0, rfl⟩

private theorem not_hb_of_closed {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (S : Nat → Prop) (hi : S i) (hj : ¬ S j)
    (hclosed : ∀ a b, S a → DirectHB l h p a b → S b) : ¬ HB l h p i j := by
  intro hhb
  have go : ∀ {a b}, HB l h p a b → S a → S b := by
    intro a b h_
    induction h_ with
    | single d => exact fun ha => hclosed _ _ ha d
    | tail _ d ih => exact fun ha => hclosed _ _ (ih ha) d
  exact hj (go hhb hi)

/-! ### Negative Control 1: Missing intra-CTA `T.sync_threads()` before `T.atom_add`

In upstream `example_gemm_rs_overlapped.py:58-72`, `T.copy(C_shared, C[...])` is followed
directly by thread `tid` issuing `T.atom_add(counter_signal_buf[segment], 1, ...)` and
`T.st(scatter_signal_buf[segment], 1, ...)` with NO `T.sync_threads()` in between (as verified
directly on `References.program` by `program_extracts_k19_ast`).

We model a 2-thread CTA (`t0`, `t1`) plus an intra-GPU consumer (`cons`) on rank `0`:
- `t1` writes its subtile of `C` (`tileCell := 42`);
- `t0` executes `T.atom_add` + `T.st(scatter, 1)` without a CTA barrier after `t1`'s store;
- `cons` waits with GPU `acquire` on `scatter == 1` and reads `tileCell` into `outCell`.

Without an intra-CTA barrier, `t0` can signal before `t1` stores, causing `cons` to read
the stale pre-store sentinel `99` (refuting `ImplementsAll`), and `t1`'s subsequent store
races with `cons`'s load (`¬ HB`, refuting `DRF`). -/

def nc1Cta : Cta := ⟨0, [0]⟩
def nc1T0 : Agent := .thread nc1Cta 0 0
def nc1T1 : Agent := .thread nc1Cta 0 1
def nc1Cons : Agent := .cta ⟨0, [1]⟩
def nc1Tile : Addr := ⟨.global 0, ⟨"C"⟩, 0⟩
def nc1Cnt : Addr := ⟨.global 0, ⟨"counter_signal_buf"⟩, 0⟩
def nc1Sig : Addr := ⟨.global 0, ⟨"scatter_signal_buf"⟩, 0⟩
def nc1Out : Addr := ⟨.global 0, ⟨"rs_out"⟩, 0⟩

inductive NC1PC | t0Add | t0Sig | t0Done | t1Write | cWait | cRead
  deriving DecidableEq

def nc1T0AddEmit : Emission :=
  ⟨nc1T0, .access .update nc1Cnt (.atomic .gpu .acqRel), .update addOneCell⟩

def nc1T0SigEmit : Emission :=
  ⟨nc1T0, .access .store nc1Sig (.atomic .gpu .release), .store (.of .nat 1)⟩

def nc1ConsWaitEmit : Emission :=
  ⟨nc1Cons, .wait (.word nc1Sig) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def noCtaBarrierLaunch (w : CellWrites) : Launch NC1PC where
  program a :=
    if a = nc1T0 then
      { segment := fun _ => idleSeg nc1T0
        next := fun pc _ => match pc with
          | .t0Add => .emitGroup nc1T0AddEmit [] (fun _ => .t0Sig)
          | .t0Sig => .emitGroup nc1T0SigEmit [] (fun _ => .t0Done)
          | _ => .finish }
    else if a = nc1T1 then
      { segment := fun pc => match pc with
          | .t1Write => singleWriteSeg nc1T1 ∅ nc1Tile (fun _ => .real 42)
          | _ => idleSeg nc1T1
        next := fun _ _ => .finish }
    else if a = nc1Cons then
      { segment := fun pc => match pc with
          | .cRead => singleWriteSeg nc1Cons {nc1Tile} nc1Out (fun m => m.cell nc1Tile)
          | _ => idleSeg nc1Cons
        next := fun pc _ => match pc with
          | .cWait => .emitGroup nc1ConsWaitEmit [] (fun _ => .cRead)
          | _ => .finish }
    else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
  start a :=
    if a = nc1T0 then some .t0Add
    else if a = nc1T1 then some .t1Write
    else if a = nc1Cons then some .cWait
    else none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Concrete negative control: omitting `T.sync_threads()` between cooperative `T.copy`
and thread-0 signaling yields a reachable completing run where the consumer reads stale
sentinel `99 ≠ 42` AND has a `DataRace` on `C[0]` (refuting both `ImplementsAll` and `DRF`). -/
theorem missing_cta_barrier_refutes_implementsAll_and_drf (w : CellWrites) (init : DistState)
    (_hCnt : init.cell nc1Cnt = .of .nat 0)
    (_hSig : init.cell nc1Sig = .of .nat 0)
    (hTile : init.cell nc1Tile = .real 99) :
    ¬ ImplementsAll (noCtaBarrierLaunch w) init (fun f => f.mem.cell nc1Out = .real 42) ∧
    ¬ DRF (noCtaBarrierLaunch w) init := by
  let l := noCtaBarrierLaunch w
  have hne01 : nc1T0 ≠ nc1T1 := by decide
  have hne0c : nc1T0 ≠ nc1Cons := by decide
  have hne1c : nc1T1 ≠ nc1Cons := by decide
  -- Build the 9-step interleaving: t0 runs to completion, cons waits & reads stale 99, then t1 stores 42.
  let c0 := l.initial init
  have hm0 : c0.mem = init := rfl
  have hh0 : c0.history = [] := rfl
  have hp0 : c0.pending = [] := rfl
  obtain ⟨c1, s1, hm1, hh1, hp1, hpc1⟩ := step_segment_ex (l := l) (s := c0) (a := nc1T0) (pc := .t0Add)
    (seg := idleSeg nc1T0) (mem' := c0.mem)
    (by simp [c0, l, Launch.initial, noCtaBarrierLaunch])
    (by simp [l, noCtaBarrierLaunch]) rfl (fun p hp => by simp [idleSeg] at hp) rfl hp0
  obtain ⟨c2, s2, hm2, hh2, hp2, hpc2⟩ := step_fire1_ex (l := l) (s := c1) (a := nc1T0)
    (e := nc1T0AddEmit) (k := fun _ => .t0Sig)
    (by simp [hpc1, l, noCtaBarrierLaunch, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [nc1T0AddEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh1, hh0, Occurrence.event?])
    hp1 (Fire.update ..)
  obtain ⟨c3, s3, hm3, hh3, hp3, hpc3⟩ := step_segment_ex (l := l) (s := c2) (a := nc1T0) (pc := .t0Sig)
    (seg := idleSeg nc1T0) (mem' := c2.mem)
    (by simp [hpc2]) (by simp [l, noCtaBarrierLaunch]) rfl (fun p hp => by simp [idleSeg] at hp) rfl hp2
  obtain ⟨c4, s4, hm4, hh4, hp4, hpc4⟩ := step_fire1_ex (l := l) (s := c3) (a := nc1T0)
    (e := nc1T0SigEmit) (k := fun _ => .t0Done)
    (by simp [hpc3, l, noCtaBarrierLaunch, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [nc1T0SigEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh3, hh2, hh1, hh0, Occurrence.event?, nc1T0AddEmit])
    hp3 (Fire.store ..)
  obtain ⟨c5, s5, hm5, hh5, hp5, hpc5⟩ := step_segment_ex (l := l) (s := c4) (a := nc1T0) (pc := .t0Done)
    (seg := idleSeg nc1T0) (mem' := c4.mem)
    (by simp [hpc4]) (by simp [l, noCtaBarrierLaunch]) rfl (fun p hp => by simp [idleSeg] at hp) rfl hp4
  obtain ⟨c6, s6, hm6, hh6, hp6, hpc6⟩ := step_segment_ex (l := l) (s := c5) (a := nc1Cons) (pc := .cWait)
    (seg := idleSeg nc1Cons) (mem' := c5.mem)
    (by simp [hpc5, hpc4, hpc3, hpc2, hpc1, c0, Launch.initial, l, noCtaBarrierLaunch, hne0c.symm, hne1c.symm])
    (by simp [l, noCtaBarrierLaunch, hne0c.symm, hne1c.symm]) rfl (fun p hp => by simp [idleSeg] at hp) rfl hp5
  have hsig6 : c6.mem.cell nc1Sig = .of .nat 1 := by
    rw [hm6, hm5, hm4]; exact w.read_same ..
  obtain ⟨c7, s7, hm7, hh7, hp7, hpc7⟩ := step_fire1_ex (l := l) (s := c6) (a := nc1Cons)
    (e := nc1ConsWaitEmit) (k := fun _ => .cRead)
    (by simp [hpc6, l, noCtaBarrierLaunch, hne0c.symm, hne1c.symm, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [nc1ConsWaitEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, nc1T0AddEmit, nc1T0SigEmit])
    hp6 (Fire.wait nc1Cons (.word nc1Sig) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, hsig6]) rfl)
  obtain ⟨c8, s8, hm8, hh8, hp8, hpc8⟩ := step_segment_ex (l := l) (s := c7) (a := nc1Cons) (pc := .cRead)
    (seg := singleWriteSeg nc1Cons {nc1Tile} nc1Out (fun m => m.cell nc1Tile))
    (mem' := putViewCell c7.mem nc1Cons nc1Out (c7.mem.cell nc1Tile))
    (by simp [hpc7]) (by simp [l, noCtaBarrierLaunch, hne0c.symm, hne1c.symm]) rfl
    (fun p hp => ⟨by
        simp only [singleWriteSeg, Set.mem_union, Set.mem_singleton_iff] at hp
        rcases hp with rfl | rfl <;> exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, nc1T0AddEmit, nc1T0SigEmit, nc1ConsWaitEmit]⟩) rfl hp7
  obtain ⟨c9, s9, hm9, hh9, hp9, hpc9⟩ := step_segment_ex (l := l) (s := c8) (a := nc1T1) (pc := .t1Write)
    (seg := singleWriteSeg nc1T1 ∅ nc1Tile (fun _ => .real 42))
    (mem' := putViewCell c8.mem nc1T1 nc1Tile (.real 42))
    (by simp [hpc8, hpc7, hpc6, hpc5, hpc4, hpc3, hpc2, hpc1, c0, Launch.initial, l, noCtaBarrierLaunch, hne01.symm, hne1c])
    (by simp [l, noCtaBarrierLaunch, hne01.symm]) rfl
    (fun p hp => ⟨by
        simp only [singleWriteSeg, Set.mem_union, Set.mem_empty_iff_false, false_or, Set.mem_singleton_iff] at hp
        subst hp; exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, nc1T0AddEmit, nc1T0SigEmit, nc1ConsWaitEmit]⟩) rfl hp8
  have hrun : Run l c0 [.agent nc1T0, .agent nc1T0, .agent nc1T0, .agent nc1T0, .agent nc1T0,
      .agent nc1Cons, .agent nc1Cons, .agent nc1Cons, .agent nc1T1] c9 :=
    .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6 (.cons s7 (.cons s8 (.cons s9 (.nil _)))))))))
  have hcomp : Complete c9 := by
    refine ⟨fun a => ?_, fun o ho => by rw [hp9] at ho; cases ho⟩
    by_cases h1 : a = nc1T1
    · subst h1; simp [hpc9, l, noCtaBarrierLaunch, hne01.symm, Next.cursor]
    · by_cases hc : a = nc1Cons
      · subst hc; simp [hpc9, hpc8, l, noCtaBarrierLaunch, hne0c.symm, hne1c.symm, Next.cursor]
      · by_cases h0 : a = nc1T0
        · subst h0; simp [hpc9, hpc8, hpc7, hpc6, hpc5, l, noCtaBarrierLaunch, h1, hc, Next.cursor]
        · simp [hpc9, hpc8, hpc7, hpc6, hpc5, hpc4, hpc3, hpc2, hpc1, c0, Launch.initial, l, noCtaBarrierLaunch, h1, hc, h0]
  -- Stale read: c9.mem.cell nc1Out = .real 99 ≠ .real 42.
  have htile7 : c7.mem.cell nc1Tile = .real 99 := by
    have hne1 : nc1Tile ≠ nc1Sig := by intro h; have := congrArg (fun a => a.region.name) h; simp [nc1Tile, nc1Sig] at this
    have hne2 : nc1Tile ≠ nc1Cnt := by intro h; have := congrArg (fun a => a.region.name) h; simp [nc1Tile, nc1Cnt] at this
    rw [hm7, hm6, hm5, hm4]; dsimp only [l, noCtaBarrierLaunch]
    rw [w.read_other _ _ _ _ hne1, hm3, hm2]; dsimp only [l, noCtaBarrierLaunch]
    rw [w.read_other _ _ _ _ hne2, hm1, hm0, hTile]
  have hout8 : c8.mem.cell nc1Out = .real 99 := by
    rw [hm8]
    have hcell := setView_single_cell (a := nc1Cons) (c := ⟨0, [1]⟩) rfl c7.mem nc1Out
      (ViewName.visible_global _ _ _ _) (c7.mem.cell nc1Tile) nc1Out
    simpa [putViewCell, htile7] using hcell
  have hout9 : c9.mem.cell nc1Out = .real 99 := by
    rw [hm9]
    have hcell := setView_single_cell (a := nc1T1) (c := nc1Cta) rfl c8.mem nc1Tile
      (ViewName.visible_global _ _ _ _) (.real 42) nc1Out
    have hne : nc1Out ≠ nc1Tile := by intro h; have := congrArg (fun a => a.region.name) h; simp [nc1Out, nc1Tile] at this
    simpa [putViewCell, hne, hout8] using hcell
  have hhist9 : c9.history = [
      .segment nc1T0 ∅ ∅, .issued nc1T0 nc1T0AddEmit, .segment nc1T0 ∅ ∅,
      .issued nc1T0 nc1T0SigEmit, .segment nc1T0 ∅ ∅, .segment nc1Cons ∅ ∅,
      .issued nc1Cons nc1ConsWaitEmit, .segment nc1Cons {nc1Tile} {nc1Out},
      .segment nc1T1 ∅ {nc1Tile}] := by
    simp [hh9, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, idleSeg, singleWriteSeg]
  -- DataRace at indices 7 (cons plain read of nc1Tile) and 8 (t1 plain write of nc1Tile).
  have hrace : DataRace l c9.history := by
    rw [hhist9]
    refine ⟨7, 8, _, _, nc1Tile, .load, .store, .plain, .plain, by decide, rfl, rfl,
      by simp [Occurrence.access], by simp [Occurrence.access], Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
    apply not_hb_of_closed (fun k => k = 7) rfl (by decide)
    intro a b ha hdir
    subst ha
    obtain ⟨x, y, hx, hy, hlt, hbody⟩ := hdir
    have hb8 : b = 8 := by
      have hlen := (List.getElem?_eq_some_iff.mp hy).1
      simp at hlen; omega
    subst hb8
    simp at hx hy; subst hx; subst hy
    rcases hbody with ⟨a', ha1, ha2⟩ | ⟨_, _, _, _, _, _, _, _, hr, _⟩ | ⟨_, _, he, _⟩ |
        ⟨_, _, _, _, he, _⟩ | ⟨_, _, _, _, _, _, _, _, _, _, he, _⟩ |
        ⟨_, _, _, _, _, _, hd, _⟩ | ⟨_, _, _, _, _, _, _, _, hd, _⟩
    · simp [Occurrence.program?] at ha1 ha2; rw [← ha1] at ha2; exact absurd ha2 hne1c
    · simp [l, noCtaBarrierLaunch] at hr
    · simp [Occurrence.event?] at he
    · simp [Occurrence.event?] at he
    · simp [Occurrence.event?] at he
    · simp at hd
    · simp at hd
  refine ⟨fun himp => ?_, fun hdrf => hdrf _ _ hrun hrace⟩
  have h42 := himp.2 _ _ hrun hcomp
  dsimp only at h42
  rw [hout9] at h42
  have hval : (99 : ℝ) = 42 := congrArg readRealCell h42
  norm_num at hval

/-! ### Negative Control 2: Upstream release-only `T.atom_add(..., scope="gpu", sem="release")`

Exact TileScale parallel to Triton-distributed K19: upstream `gemm_rs_producer.py:70` uses
`T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")`. Because a release-only
RMW has `MemOrder.release.acquires = false`, the last-arriving CTA does NOT acquire earlier
CTAs' release-adds (`¬ SyncEdge`). Thus on a 2-CTA + local consumer launch (`releaseOnlyLaunch`),
earlier CTA 0's tile write has NO `HB` to the consumer's read, yielding a `DataRace` on tile 0
(refuting `DRF`), whereas last-arriver CTA 1's tile write IS ordered by `HB`. -/

theorem upstream_release_only_atom_add_no_sync (r : Rank) (s : Nat) (p : Addr) :
    let cnt := counterAddr r s
    let relEv := Event.access .update cnt (.atomic .gpu .release)
    Mem.lower .tileScale71e7145 .atomAdd "gpu" "release"
        { issuer := prodAgent r 0, cells := [cnt], src := [], dst := [], word := cnt } =
      some (.lanes [[relEv]]) ∧
    ¬ SyncEdge .global p (prodAgent r 0, relEv) (prodAgent r 1, relEv) := by
  refine ⟨rfl, ?_⟩
  rintro ⟨_, m, m', hr, ha, hp⟩
  simp [Event.releaseOf?, AccessKind.writes] at hr
  simp [Event.acquireOf?, AccessKind.reads] at ha
  obtain ⟨_, rfl⟩ := hr
  obtain ⟨_, rfl⟩ := ha
  simp [Mode.Pairs, MemOrder.acquires] at hp

/-- 2-CTA + consumer launch using upstream's release-only `T.atom_add(..., scope="gpu", sem="release")`. -/
def releaseOnlyLaunch (w : CellWrites) : Launch K19PC where
  program a :=
    if a = prodAgent 0 0 then
      { segment := fun pc => match pc with
          | .pWrite => singleWriteSeg (prodAgent 0 0) ∅ (tileAddr 0 0 2 ⟨0, by decide⟩) (fun _ => .real 10)
          | _ => idleSeg (prodAgent 0 0)
        next := fun pc _ => match pc with
          | .pWrite => .emitGroup (prodAddEmit 0 0 0 .release) []
              (fun vs => if oldNatOf vs = 1 then .pSignal else .pDone)
          | .pSignal => .emitGroup (prodSignalEmit 0 0 0 (.atomic .gpu .release)) [] (fun _ => .pDone)
          | _ => .finish }
    else if a = prodAgent 0 1 then
      { segment := fun pc => match pc with
          | .pWrite => singleWriteSeg (prodAgent 0 1) ∅ (tileAddr 0 0 2 ⟨1, by decide⟩) (fun _ => .real 20)
          | _ => idleSeg (prodAgent 0 1)
        next := fun pc _ => match pc with
          | .pWrite => .emitGroup (prodAddEmit 0 0 1 .release) []
              (fun vs => if oldNatOf vs = 1 then .pSignal else .pDone)
          | .pSignal => .emitGroup (prodSignalEmit 0 0 1 (.atomic .gpu .release)) [] (fun _ => .pDone)
          | _ => .finish }
    else if a = consAgent 0 2 then consProg 0 0 2
    else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
  start a :=
    if a = prodAgent 0 0 ∨ a = prodAgent 0 1 then some .pWrite
    else if a = consAgent 0 2 then some .cWait
    else none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Upstream `sem="release"` on `T.atom_add` refutes `DRF`: CTA 0 writes tile 0 and does a
release-only `atom_add`, CTA 1 writes tile 1, observes `old = 1`, and signals `scatter = 1`,
and the consumer acquires `scatter = 1` and reads both tiles — producing a `DataRace` on
CTA 0's tile (`¬ HB`). -/
theorem release_only_atom_add_refutes_drf (w : CellWrites) (init : DistState)
    (hClr : ClearedK19Flags 0 0 init) :
    ¬ DRF (releaseOnlyLaunch w) init := by
  let l := releaseOnlyLaunch w
  let p0 := prodAgent 0 0
  let p1 := prodAgent 0 1
  let cc := consAgent 0 2
  have h01 : p0 ≠ p1 := by decide
  have h0c : p0 ≠ cc := by decide
  have h1c : p1 ≠ cc := by decide
  let c0 := l.initial init
  have hm0 : c0.mem = init := rfl
  have hh0 : c0.history = [] := rfl
  have hp0 : c0.pending = [] := rfl
  -- 0: p0 writes tile 0
  obtain ⟨c1, s0, hm1, hh1, hp1, hpc1⟩ := step_segment_ex (l := l) (s := c0) (a := p0) (pc := .pWrite)
    (seg := singleWriteSeg p0 ∅ (tileAddr 0 0 2 ⟨0, by decide⟩) (fun _ => .real 10))
    (mem' := putViewCell c0.mem p0 (tileAddr 0 0 2 ⟨0, by decide⟩) (.real 10))
    (by simp [c0, l, Launch.initial, releaseOnlyLaunch, p0])
    (by simp [l, releaseOnlyLaunch, p0]) rfl
    (fun p hp => ⟨by
      simp only [singleWriteSeg, Set.mem_union, Set.mem_empty_iff_false, false_or, Set.mem_singleton_iff] at hp
      subst hp; exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh0]⟩) rfl hp0
  -- 1: p0 fires release-only atom_add (0 -> 1)
  obtain ⟨c2, s1, hm2, hh2, hp2, hpc2⟩ := step_fire1_ex (l := l) (s := c1) (a := p0)
    (e := prodAddEmit 0 0 0 .release) (k := fun vs => if oldNatOf vs = 1 then .pSignal else .pDone)
    (by simp [hpc1, l, releaseOnlyLaunch, p0, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [prodAddEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh1, hh0, Occurrence.event?])
    hp1 (Fire.update ..)
  -- 2: p1 writes tile 1
  obtain ⟨c3, s2, hm3, hh3, hp3, hpc3⟩ := step_segment_ex (l := l) (s := c2) (a := p1) (pc := .pWrite)
    (seg := singleWriteSeg p1 ∅ (tileAddr 0 0 2 ⟨1, by decide⟩) (fun _ => .real 20))
    (mem' := putViewCell c2.mem p1 (tileAddr 0 0 2 ⟨1, by decide⟩) (.real 20))
    (by simp [hpc2, hpc1, c0, Launch.initial, l, releaseOnlyLaunch, p0, p1, h01.symm])
    (by simp [l, releaseOnlyLaunch, p0, p1, h01.symm]) rfl
    (fun p hp => ⟨by
      simp only [singleWriteSeg, Set.mem_union, Set.mem_empty_iff_false, false_or, Set.mem_singleton_iff] at hp
      subst hp; exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh2, hh1, hh0, Occurrence.event?, prodAddEmit]⟩) rfl hp2
  -- Check counter cell in c3 is 1.
  have hcnt3 : c3.mem.cell (counterAddr 0 0) = .of .nat 1 := by
    have hcell1 := setView_single_cell (a := p0) (c := prodCta 0 0) rfl init (tileAddr 0 0 2 ⟨0, by decide⟩)
      (ViewName.visible_global _ _ _ _) (.real 10) (counterAddr 0 0)
    have hne0 : counterAddr 0 0 ≠ tileAddr 0 0 2 ⟨0, by decide⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, tileAddr] at this
    have hcnt1 : c1.mem.cell (counterAddr 0 0) = .of .nat 0 := by
      rw [hm1, hm0]; simpa [putViewCell, hne0, hClr.1] using hcell1
    have hcnt2 : c2.mem.cell (counterAddr 0 0) = .of .nat 1 := by
      rw [hm2]; dsimp only [l, releaseOnlyLaunch]; rw [w.read_same, hcnt1]; rfl
    have hcell3 := setView_single_cell (a := p1) (c := prodCta 0 1) rfl c2.mem (tileAddr 0 0 2 ⟨1, by decide⟩)
      (ViewName.visible_global _ _ _ _) (.real 20) (counterAddr 0 0)
    have hne1 : counterAddr 0 0 ≠ tileAddr 0 0 2 ⟨1, by decide⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, tileAddr] at this
    rw [hm3]; simpa [putViewCell, hne1, hcnt2] using hcell3
  -- 3: p1 fires release-only atom_add (1 -> 2), sees old = 1 -> .pSignal
  obtain ⟨c4, s3, hm4, hh4, hp4, hpc4⟩ := step_fire1_ex (l := l) (s := c3) (a := p1)
    (e := prodAddEmit 0 0 1 .release) (k := fun vs => if oldNatOf vs = 1 then .pSignal else .pDone)
    (by simp [hpc3, l, releaseOnlyLaunch, p0, p1, h01.symm, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [prodAddEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit])
    hp3 (Fire.update ..)
  -- 4: p1 runs empty .pSignal segment
  obtain ⟨c5, s4, hm5, hh5, hp5, hpc5⟩ := step_segment_ex (l := l) (s := c4) (a := p1) (pc := .pSignal)
    (seg := idleSeg p1) (mem' := c4.mem)
    (by simp [hpc4, hcnt3, oldNatOf]) (by simp [l, releaseOnlyLaunch, p0, p1, h01.symm]) rfl
    (fun p hp => by simp [idleSeg] at hp) rfl hp4
  -- 5: p1 fires release T.st(scatter, 1)
  obtain ⟨c6, s5, hm6, hh6, hp6, hpc6⟩ := step_fire1_ex (l := l) (s := c5) (a := p1)
    (e := prodSignalEmit 0 0 1 (.atomic .gpu .release)) (k := fun _ => .pDone)
    (by simp [hpc5, l, releaseOnlyLaunch, p0, p1, h01.symm, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [prodSignalEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit])
    hp5 (Fire.store ..)
  -- 6: cons runs empty .cWait segment
  obtain ⟨c7, s6, hm7, hh7, hp7, hpc7⟩ := step_segment_ex (l := l) (s := c6) (a := cc) (pc := .cWait)
    (seg := idleSeg cc) (mem' := c6.mem)
    (by simp [hpc6, hpc5, hpc4, hpc3, hpc2, hpc1, c0, Launch.initial, l, releaseOnlyLaunch, p0, p1, cc, h0c.symm, h1c.symm])
    (by simp [l, releaseOnlyLaunch, p0, p1, cc, h0c.symm, h1c.symm, consProg]) rfl
    (fun p hp => by simp [idleSeg] at hp) rfl hp6
  have hsig7 : c7.mem.cell (scatterAddr 0 0) = .of .nat 1 := by
    rw [hm7, hm6]; exact w.read_same ..
  -- 7: cons fires GPU acquire wait_eq(scatter, 1)
  obtain ⟨c8, s7, hm8, hh8, hp8, hpc8⟩ := step_fire1_ex (l := l) (s := c7) (a := cc)
    (e := consWaitEmit 0 0 2) (k := fun _ => .cRead)
    (by simp [hpc7, l, releaseOnlyLaunch, p0, p1, cc, h0c.symm, h1c.symm, consProg, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [consWaitEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit, prodSignalEmit])
    hp7 (Fire.wait cc (.word (scatterAddr 0 0)) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, hsig7]) rfl)
  -- 8: cons runs .cRead reading tile 0 and tile 1
  obtain ⟨c9, s8, hm9, hh9, hp9, hpc9⟩ := step_segment_ex (l := l) (s := c8) (a := cc) (pc := .cRead)
    (seg := (consProg 0 0 2).segment .cRead)
    (mem' := putViewCell c8.mem cc (outAddr 0 0) (.real (∑ i : Fin 2, readRealCell (c8.mem.cell (tileAddr 0 0 2 i)))))
    (by simp [hpc8]) (by simp [l, releaseOnlyLaunch, p0, p1, cc, h0c.symm, h1c.symm]) rfl
    (fun p hp => ⟨by
      simp only [consProg, singleWriteSeg, Set.mem_union, Set.mem_setOf_eq, Set.mem_singleton_iff] at hp
      rcases hp with ⟨_, rfl⟩ | rfl <;> exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit, prodSignalEmit, consWaitEmit]⟩) rfl hp8
  have hrun : Run l c0 [.agent p0, .agent p0, .agent p1, .agent p1, .agent p1, .agent p1,
      .agent cc, .agent cc, .agent cc] c9 :=
    .cons s0 (.cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6 (.cons s7 (.cons s8 (.nil _)))))))))
  have hhist9 : c9.history = [
      .segment p0 ∅ {tileAddr 0 0 2 ⟨0, by decide⟩},
      .issued p0 (prodAddEmit 0 0 0 .release),
      .segment p1 ∅ {tileAddr 0 0 2 ⟨1, by decide⟩},
      .issued p1 (prodAddEmit 0 0 1 .release),
      .segment p1 ∅ ∅,
      .issued p1 (prodSignalEmit 0 0 1 (.atomic .gpu .release)),
      .segment cc ∅ ∅,
      .issued cc (consWaitEmit 0 0 2),
      .segment cc {p | ∃ i : Fin 2, p = tileAddr 0 0 2 i} {outAddr 0 0}] := by
    simp [hh9, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, consProg, singleWriteSeg, idleSeg]
  -- DataRace between index 0 (p0's plain store to tile 0) and index 8 (cons's plain read of tile 0)!
  intro hdrf
  have hrace := hdrf _ _ hrun
  apply hrace
  rw [hhist9]
  refine ⟨0, 8, _, _, tileAddr 0 0 2 ⟨0, by decide⟩, .store, .load, .plain, .plain, by decide, rfl, rfl,
    by simp [Occurrence.access], by simp only [Occurrence.access, Set.mem_setOf_eq]; exact ⟨⟨0, by decide⟩, rfl⟩,
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  -- Forward-closed set S = {0, 1}: from 0 or 1, no DirectHB reaches any index ≥ 2!
  apply not_hb_of_closed (fun k => k = 0 ∨ k = 1) (Or.inl rfl) (by decide)
  intro a b ha hdir
  obtain ⟨x, y, hx, hy, hlt, hbody⟩ := hdir
  have hlen : b < 9 := by
    have := (List.getElem?_eq_some_iff.mp hy).1; simp at this; omega
  rcases ha with rfl | rfl
  · simp at hx; subst hx
    rcases hbody with ⟨a', ha1, ha2⟩ | ⟨_, _, _, _, _, _, _, _, hr, _⟩ | ⟨_, _, he, _⟩ |
        ⟨_, _, _, _, he, _⟩ | ⟨_, _, _, _, _, _, _, _, _, _, he, _⟩ |
        ⟨_, _, _, _, _, _, hd, _⟩ | ⟨_, _, _, _, _, _, _, _, hd, _⟩
    · simp [Occurrence.program?] at ha1; subst ha1
      interval_cases b
      · exact Or.inr rfl
      all_goals (simp at hy; subst hy; simp [Occurrence.program?, h01.symm, h0c.symm] at ha2)
    · simp [releaseOnlyLaunch] at hr
    · simp [Occurrence.event?] at he
    · simp [Occurrence.event?] at he
    · simp [Occurrence.event?] at he
    · simp at hd
    · simp at hd
  · simp at hx; subst hx
    rcases hbody with ⟨a', ha1, ha2⟩ | ⟨_, _, _, _, _, _, _, _, hr, _⟩ | ⟨_, _, he, _⟩ |
        ⟨ea, eb, c', m', he1, he2, hrel, _, hsync⟩ | ⟨_, _, _, _, _, _, _, _, _, _, he, hbp, _⟩ |
        ⟨_, _, _, _, _, _, hd, _⟩ | ⟨_, _, _, _, _, _, _, _, hd, _⟩
    · simp [Occurrence.program?] at ha1; subst ha1
      interval_cases b <;> (simp at hy; subst hy; simp [Occurrence.program?, h01.symm, h0c.symm] at ha2)
    · simp [releaseOnlyLaunch] at hr
    · simp [Occurrence.event?, prodAddEmit] at he
    · simp [Occurrence.event?, prodAddEmit] at he1; subst he1
      interval_cases b <;> (simp at hy; subst hy; simp [Occurrence.event?, prodAddEmit, prodSignalEmit, consWaitEmit] at he2)
      · subst he2
        obtain ⟨_, m1, m2, hrr, haa, hpp⟩ := hsync
        simp [Event.releaseOf?, AccessKind.writes] at hrr
        simp [Event.acquireOf?, AccessKind.reads] at haa
        obtain ⟨_, rfl⟩ := hrr; obtain ⟨_, rfl⟩ := haa
        simp [Mode.Pairs, MemOrder.acquires] at hpp
      · subst he2
        obtain ⟨_, _, _, _, haa, _⟩ := hsync
        simp [Event.acquireOf?, AccessKind.reads] at haa
      · subst he2
        obtain ⟨_, _, _, hrr, haa, _⟩ := hsync
        simp [Event.releaseOf?, AccessKind.writes] at hrr
        simp [Event.acquireOf?] at haa
        obtain ⟨hceq, _⟩ := hrr
        rw [← hceq] at haa
        simp [counterAddr, scatterAddr] at haa
    · simp [Occurrence.event?, prodAddEmit] at he; obtain ⟨_, rfl⟩ := he; simp [Event.bump?] at hbp
    · simp at hd
    · simp at hd

/-! ### Negative Control 3: GPU-scope `T.st` vs cross-rank consumer

Upstream `gemm_rs_producer.py:72` executes `T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")`.
This pairs with an intra-GPU `acquire` consumer (matching `reduce_scatter_2d_op`'s local CUDA stream wait),
NOT with a remote rank's consumer (even if the remote consumer acquires at `sys` scope!). -/

theorem gpu_scope_st_cross_rank_no_sync (r1 r2 : Rank) (hne : r1 ≠ r2) (s : Nat) (p : Addr)
    (acqScope : Scope) (acqOrder : MemOrder) :
    let sig := scatterAddr r1 s
    let stEv := Event.access .store sig (.atomic .gpu .release)
    let waitEv := Event.wait (.word sig) .eq 1 (.atomic acqScope acqOrder)
    Mem.lower .tileScale71e7145 .st "gpu" "release"
        { issuer := prodAgent r1 0, cells := [sig], src := [], dst := [], word := sig } =
      some (.lanes [[stEv]]) ∧
    ¬ SyncEdge .global p (prodAgent r1 0, stEv) (consAgent r2 1, waitEv) := by
  refine ⟨rfl, ?_⟩
  rintro ⟨_, m, m', hr, ha, hp⟩
  simp [Event.releaseOf?, AccessKind.writes] at hr
  simp [Event.acquireOf?] at ha
  obtain ⟨_, rfl⟩ := hr
  obtain ⟨_, rfl⟩ := ha
  simp [Mode.Pairs, Scope.covers, prodAgent, prodCta, consAgent, consCta, Agent.rankOf] at hp
  exact hne hp.2.2.1

theorem gpu_scope_st_same_rank_sync (r : Rank) (s : Nat) (p : Addr) :
    let sig := scatterAddr r s
    let stEv := Event.access .store sig (.atomic .gpu .release)
    let waitEv := Event.wait (.word sig) .eq 1 (.atomic .gpu .acquire)
    SyncEdge .global p (prodAgent r 0, stEv) (consAgent r 1, waitEv) :=
  ⟨.word (scatterAddr r s), .atomic .gpu .release, .atomic .gpu .acquire,
   by simp [Event.releaseOf?, AccessKind.writes],
   by simp [Event.acquireOf?],
   by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
        prodAgent, prodCta, consAgent, consCta, Agent.rankOf]⟩

/-! ### Negative Control 4: Premature threshold (`K - 2` instead of `K - 1`) and weak release (`sem="weak"`) -/

/-- Mutated `K = 2` launch that signals at `old = K - 2 = 0` instead of `K - 1 = 1`. -/
def prematureThresholdLaunch (w : CellWrites) : Launch K19PC where
  program a :=
    if a = prodAgent 0 0 then
      { segment := fun pc => match pc with
          | .pWrite => singleWriteSeg (prodAgent 0 0) ∅ (tileAddr 0 0 2 ⟨0, by decide⟩) (fun _ => .real 10)
          | _ => idleSeg (prodAgent 0 0)
        next := fun pc _ => match pc with
          | .pWrite => .emitGroup (prodAddEmit 0 0 0 .acqRel) []
              (fun vs => if oldNatOf vs = 0 then .pSignal else .pDone)
          | .pSignal => .emitGroup (prodSignalEmit 0 0 0 (.atomic .gpu .release)) [] (fun _ => .pDone)
          | _ => .finish }
    else if a = prodAgent 0 1 then
      { segment := fun pc => match pc with
          | .pWrite => singleWriteSeg (prodAgent 0 1) ∅ (tileAddr 0 0 2 ⟨1, by decide⟩) (fun _ => .real 20)
          | _ => idleSeg (prodAgent 0 1)
        next := fun pc _ => match pc with
          | .pWrite => .emitGroup (prodAddEmit 0 0 1 .acqRel) []
              (fun vs => if oldNatOf vs = 0 then .pSignal else .pDone)
          | .pSignal => .emitGroup (prodSignalEmit 0 0 1 (.atomic .gpu .release)) [] (fun _ => .pDone)
          | _ => .finish }
    else if a = consAgent 0 2 then consProg 0 0 2
    else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
  start a :=
    if a = prodAgent 0 0 ∨ a = prodAgent 0 1 then some .pWrite
    else if a = consAgent 0 2 then some .cWait
    else none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Premature threshold (`K - 2 = 0` for `K = 2`) refutes both `ImplementsAll` (consumer reads
stale sentinel `99` from tile 1, computing `10 + 99 = 109 ≠ 30`) and `DRF` (race on tile 1). -/
theorem premature_threshold_refutes_implementsAll_and_drf (w : CellWrites) (init : DistState)
    (hClr : ClearedK19Flags 0 0 init)
    (hTile1 : init.cell (tileAddr 0 0 2 ⟨1, by decide⟩) = .real 99) :
    ¬ ImplementsAll (prematureThresholdLaunch w) init (fun f => f.mem.cell (outAddr 0 0) = .real 30) ∧
    ¬ DRF (prematureThresholdLaunch w) init := by
  let l := prematureThresholdLaunch w
  let p0 := prodAgent 0 0
  let p1 := prodAgent 0 1
  let cc := consAgent 0 2
  have h01 : p0 ≠ p1 := by decide
  have h0c : p0 ≠ cc := by decide
  have h1c : p1 ≠ cc := by decide
  let c0 := l.initial init
  have hm0 : c0.mem = init := rfl
  have hh0 : c0.history = [] := rfl
  have hp0 : c0.pending = [] := rfl
  -- p0 writes tile 0 (10), fires atom_add (0 -> 1, sees 0 -> .pSignal), fires T.st(scatter, 1), finishes.
  obtain ⟨c1, s0, hm1, hh1, hp1, hpc1⟩ := step_segment_ex (l := l) (s := c0) (a := p0) (pc := .pWrite)
    (seg := singleWriteSeg p0 ∅ (tileAddr 0 0 2 ⟨0, by decide⟩) (fun _ => .real 10))
    (mem' := putViewCell c0.mem p0 (tileAddr 0 0 2 ⟨0, by decide⟩) (.real 10))
    (by simp [c0, l, Launch.initial, prematureThresholdLaunch, p0])
    (by simp [l, prematureThresholdLaunch, p0]) rfl
    (fun p hp => ⟨by
      simp only [singleWriteSeg, Set.mem_union, Set.mem_empty_iff_false, false_or, Set.mem_singleton_iff] at hp
      subst hp; exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh0]⟩) rfl hp0
  have hcnt1 : c1.mem.cell (counterAddr 0 0) = .of .nat 0 := by
    have hcell := setView_single_cell (a := p0) (c := prodCta 0 0) rfl init (tileAddr 0 0 2 ⟨0, by decide⟩)
      (ViewName.visible_global _ _ _ _) (.real 10) (counterAddr 0 0)
    have hne : counterAddr 0 0 ≠ tileAddr 0 0 2 ⟨0, by decide⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, tileAddr] at this
    rw [hm1, hm0]; simpa [putViewCell, hne, hClr.1] using hcell
  obtain ⟨c2, s1, hm2, hh2, hp2, hpc2⟩ := step_fire1_ex (l := l) (s := c1) (a := p0)
    (e := prodAddEmit 0 0 0 .acqRel) (k := fun vs => if oldNatOf vs = 0 then .pSignal else .pDone)
    (by simp [hpc1, l, prematureThresholdLaunch, p0, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [prodAddEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh1, hh0, Occurrence.event?])
    hp1 (Fire.update ..)
  obtain ⟨c3, s2, hm3, hh3, hp3, hpc3⟩ := step_segment_ex (l := l) (s := c2) (a := p0) (pc := .pSignal)
    (seg := idleSeg p0) (mem' := c2.mem)
    (by simp [hpc2, hcnt1, oldNatOf]) (by simp [l, prematureThresholdLaunch, p0]) rfl
    (fun p hp => by simp [idleSeg] at hp) rfl hp2
  obtain ⟨c4, s3, hm4, hh4, hp4, hpc4⟩ := step_fire1_ex (l := l) (s := c3) (a := p0)
    (e := prodSignalEmit 0 0 0 (.atomic .gpu .release)) (k := fun _ => .pDone)
    (by simp [hpc3, l, prematureThresholdLaunch, p0, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [prodSignalEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit])
    hp3 (Fire.store ..)
  obtain ⟨c5, s4, hm5, hh5, hp5, hpc5⟩ := step_segment_ex (l := l) (s := c4) (a := p0) (pc := .pDone)
    (seg := idleSeg p0) (mem' := c4.mem)
    (by simp [hpc4]) (by simp [l, prematureThresholdLaunch, p0]) rfl
    (fun p hp => by simp [idleSeg] at hp) rfl hp4
  -- Consumer waits and reads tile 0 (10) + stale tile 1 (99) = 109 into outAddr!
  obtain ⟨c6, s5, hm6, hh6, hp6, hpc6⟩ := step_segment_ex (l := l) (s := c5) (a := cc) (pc := .cWait)
    (seg := idleSeg cc) (mem' := c5.mem)
    (by simp [hpc5, hpc4, hpc3, hpc2, hpc1, c0, Launch.initial, l, prematureThresholdLaunch, p0, p1, cc, h0c.symm, h1c.symm])
    (by simp [l, prematureThresholdLaunch, p0, p1, cc, h0c.symm, h1c.symm, consProg]) rfl
    (fun p hp => by simp [idleSeg] at hp) rfl hp5
  have hsig6 : c6.mem.cell (scatterAddr 0 0) = .of .nat 1 := by
    rw [hm6, hm5, hm4]; exact w.read_same ..
  obtain ⟨c7, s6, hm7, hh7, hp7, hpc7⟩ := step_fire1_ex (l := l) (s := c6) (a := cc)
    (e := consWaitEmit 0 0 2) (k := fun _ => .cRead)
    (by simp [hpc6, l, prematureThresholdLaunch, p0, p1, cc, h0c.symm, h1c.symm, consProg, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [consWaitEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit, prodSignalEmit])
    hp6 (Fire.wait cc (.word (scatterAddr 0 0)) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, hsig6]) rfl)
  obtain ⟨c8, s7, hm8, hh8, hp8, hpc8⟩ := step_segment_ex (l := l) (s := c7) (a := cc) (pc := .cRead)
    (seg := (consProg 0 0 2).segment .cRead)
    (mem' := putViewCell c7.mem cc (outAddr 0 0) (.real (∑ i : Fin 2, readRealCell (c7.mem.cell (tileAddr 0 0 2 i)))))
    (by simp [hpc7]) (by simp [l, prematureThresholdLaunch, p0, p1, cc, h0c.symm, h1c.symm]) rfl
    (fun p hp => ⟨by
      simp only [consProg, singleWriteSeg, Set.mem_union, Set.mem_setOf_eq, Set.mem_singleton_iff] at hp
      rcases hp with ⟨_, rfl⟩ | rfl <;> exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit, prodSignalEmit, consWaitEmit]⟩) rfl hp7
  -- Now p1 writes tile 1 (20), fires atom_add (1 -> 2, sees 1 ≠ 0 -> .pDone), finishes.
  obtain ⟨c9, s8, hm9, hh9, hp9, hpc9⟩ := step_segment_ex (l := l) (s := c8) (a := p1) (pc := .pWrite)
    (seg := singleWriteSeg p1 ∅ (tileAddr 0 0 2 ⟨1, by decide⟩) (fun _ => .real 20))
    (mem' := putViewCell c8.mem p1 (tileAddr 0 0 2 ⟨1, by decide⟩) (.real 20))
    (by simp [hpc8, hpc7, hpc6, hpc5, hpc4, hpc3, hpc2, hpc1, c0, Launch.initial, l, prematureThresholdLaunch, p0, p1, cc, h01.symm, h1c])
    (by simp [l, prematureThresholdLaunch, p0, p1, h01.symm]) rfl
    (fun p hp => ⟨by
      simp only [singleWriteSeg, Set.mem_union, Set.mem_empty_iff_false, false_or, Set.mem_singleton_iff] at hp
      subst hp; exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit, prodSignalEmit, consWaitEmit]⟩) rfl hp8
  have hcnt9 : c9.mem.cell (counterAddr 0 0) = .of .nat 1 := by
    have hcnt2 : c2.mem.cell (counterAddr 0 0) = .of .nat 1 := by
      rw [hm2]; dsimp only [l, prematureThresholdLaunch]; rw [w.read_same, hcnt1]; rfl
    have hneCS : counterAddr 0 0 ≠ scatterAddr 0 0 := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, scatterAddr] at this
    have hcnt4 : c4.mem.cell (counterAddr 0 0) = .of .nat 1 := by
      rw [hm4]; dsimp only [l, prematureThresholdLaunch]; rw [w.read_other _ _ _ _ hneCS, hm3, hcnt2]
    have hcell8 := setView_single_cell (a := cc) (c := consCta 0 2) rfl c7.mem (outAddr 0 0)
      (ViewName.visible_global _ _ _ _) (.real (∑ i : Fin 2, readRealCell (c7.mem.cell (tileAddr 0 0 2 i)))) (counterAddr 0 0)
    have hne8 : counterAddr 0 0 ≠ outAddr 0 0 := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, outAddr] at this
    have hcnt8 : c8.mem.cell (counterAddr 0 0) = .of .nat 1 := by
      rw [hm8]; simpa [putViewCell, hne8, hm7, hm6, hm5, hcnt4] using hcell8
    have hcell9 := setView_single_cell (a := p1) (c := prodCta 0 1) rfl c8.mem (tileAddr 0 0 2 ⟨1, by decide⟩)
      (ViewName.visible_global _ _ _ _) (.real 20) (counterAddr 0 0)
    have hne9 : counterAddr 0 0 ≠ tileAddr 0 0 2 ⟨1, by decide⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [counterAddr, tileAddr] at this
    rw [hm9]; simpa [putViewCell, hne9, hcnt8] using hcell9
  obtain ⟨c10, s9, hm10, hh10, hp10, hpc10⟩ := step_fire1_ex (l := l) (s := c9) (a := p1)
    (e := prodAddEmit 0 0 1 .acqRel) (k := fun vs => if oldNatOf vs = 0 then .pSignal else .pDone)
    (by simp [hpc9, l, prematureThresholdLaunch, p0, p1, h01.symm, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [prodAddEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh9, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, Occurrence.event?, prodAddEmit, prodSignalEmit, consWaitEmit])
    hp9 (Fire.update ..)
  obtain ⟨c11, s10, hm11, hh11, hp11, hpc11⟩ := step_segment_ex (l := l) (s := c10) (a := p1) (pc := .pDone)
    (seg := idleSeg p1) (mem' := c10.mem)
    (by simp [hpc10, hcnt9, oldNatOf]) (by simp [l, prematureThresholdLaunch, p0, p1, h01.symm]) rfl
    (fun p hp => by simp [idleSeg] at hp) rfl hp10
  have hrun : Run l c0 [.agent p0, .agent p0, .agent p0, .agent p0, .agent p0,
      .agent cc, .agent cc, .agent cc, .agent p1, .agent p1, .agent p1] c11 :=
    .cons s0 (.cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6 (.cons s7 (.cons s8 (.cons s9 (.cons s10 (.nil _)))))))))))
  have hcomp : Complete c11 := by
    refine ⟨fun a => ?_, fun o ho => by rw [hp11] at ho; cases ho⟩
    by_cases h1 : a = p1
    · subst h1; simp [hpc11, l, prematureThresholdLaunch, p0, p1, h01.symm, Next.cursor]
    · by_cases hc : a = cc
      · subst hc; simp [hpc11, hpc10, hpc9, hpc8, l, prematureThresholdLaunch, p0, p1, cc, h0c.symm, h1c.symm, consProg, Next.cursor]
      · by_cases h0 : a = p0
        · subst h0; simp [hpc11, hpc10, hpc9, hpc8, hpc7, hpc6, hpc5, l, prematureThresholdLaunch, p0, h1, hc, Next.cursor]
        · simp [hpc11, hpc10, hpc9, hpc8, hpc7, hpc6, hpc5, hpc4, hpc3, hpc2, hpc1, c0, Launch.initial, l, prematureThresholdLaunch, p0, p1, cc, h1, hc, h0]
  -- Stale output: consumer read tile 0 = 10 and tile 1 = 99 -> out = 109 ≠ 30.
  have ht0_7 : c7.mem.cell (tileAddr 0 0 2 ⟨0, by decide⟩) = .real 10 := by
    have h1 := setView_single_cell (a := p0) (c := prodCta 0 0) rfl init (tileAddr 0 0 2 ⟨0, by decide⟩)
      (ViewName.visible_global _ _ _ _) (.real 10) (tileAddr 0 0 2 ⟨0, by decide⟩)
    have ht1 : c1.mem.cell (tileAddr 0 0 2 ⟨0, by decide⟩) = .real 10 := by
      rw [hm1, hm0]; simpa [putViewCell] using h1
    have hneS : tileAddr 0 0 2 ⟨0, by decide⟩ ≠ scatterAddr 0 0 := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [tileAddr, scatterAddr] at this
    have hneC : tileAddr 0 0 2 ⟨0, by decide⟩ ≠ counterAddr 0 0 := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [tileAddr, counterAddr] at this
    rw [hm7, hm6, hm5, hm4]; dsimp only [l, prematureThresholdLaunch]
    rw [w.read_other _ _ _ _ hneS, hm3, hm2]; dsimp only [l, prematureThresholdLaunch]
    rw [w.read_other _ _ _ _ hneC, ht1]
  have ht1_7 : c7.mem.cell (tileAddr 0 0 2 ⟨1, by decide⟩) = .real 99 := by
    have h1 := setView_single_cell (a := p0) (c := prodCta 0 0) rfl init (tileAddr 0 0 2 ⟨0, by decide⟩)
      (ViewName.visible_global _ _ _ _) (.real 10) (tileAddr 0 0 2 ⟨1, by decide⟩)
    have hne : tileAddr 0 0 2 ⟨1, by decide⟩ ≠ tileAddr 0 0 2 ⟨0, by decide⟩ := fun h => by
      have := tileAddr_inj h; cases this
    have ht1 : c1.mem.cell (tileAddr 0 0 2 ⟨1, by decide⟩) = .real 99 := by
      rw [hm1, hm0]; unfold putViewCell; rw [h1, if_neg hne, hTile1]
    have hneS : tileAddr 0 0 2 ⟨1, by decide⟩ ≠ scatterAddr 0 0 := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [tileAddr, scatterAddr] at this
    have hneC : tileAddr 0 0 2 ⟨1, by decide⟩ ≠ counterAddr 0 0 := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [tileAddr, counterAddr] at this
    rw [hm7, hm6, hm5, hm4]; dsimp only [l, prematureThresholdLaunch]
    rw [w.read_other _ _ _ _ hneS, hm3, hm2]; dsimp only [l, prematureThresholdLaunch]
    rw [w.read_other _ _ _ _ hneC, ht1]
  have hout8 : c8.mem.cell (outAddr 0 0) = .real (10 + 99) := by
    rw [hm8]
    have hcell := setView_single_cell (a := cc) (c := consCta 0 2) rfl c7.mem (outAddr 0 0)
      (ViewName.visible_global _ _ _ _) (.real (∑ i : Fin 2, readRealCell (c7.mem.cell (tileAddr 0 0 2 i)))) (outAddr 0 0)
    have hsum : (∑ i : Fin 2, readRealCell (c7.mem.cell (tileAddr 0 0 2 i))) = 10 + 99 := by
      rw [Fin.sum_univ_two]
      change readRealCell (c7.mem.cell (tileAddr 0 0 2 ⟨0, by decide⟩)) +
        readRealCell (c7.mem.cell (tileAddr 0 0 2 ⟨1, by decide⟩)) = 10 + 99
      rw [ht0_7, ht1_7]; rfl
    simpa [putViewCell, hsum] using hcell
  have hout11 : c11.mem.cell (outAddr 0 0) = .real (10 + 99) := by
    have hcell9 := setView_single_cell (a := p1) (c := prodCta 0 1) rfl c8.mem (tileAddr 0 0 2 ⟨1, by decide⟩)
      (ViewName.visible_global _ _ _ _) (.real 20) (outAddr 0 0)
    have hne : outAddr 0 0 ≠ tileAddr 0 0 2 ⟨1, by decide⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [outAddr, tileAddr] at this
    have hout9 : c9.mem.cell (outAddr 0 0) = .real (10 + 99) := by
      rw [hm9]; simpa [putViewCell, hne, hout8] using hcell9
    have hneOC : outAddr 0 0 ≠ counterAddr 0 0 := by
      intro h; have := congrArg (fun a => a.region.name) h; simp [outAddr, counterAddr] at this
    rw [hm11, hm10]; dsimp only [l, prematureThresholdLaunch]; rw [w.read_other _ _ _ _ hneOC, hout9]
  -- DataRace at indices 7 (cons plain load of tile 1) and 8 (p1 plain store to tile 1) in c9.history!
  have hrun9 : Run l c0 [.agent p0, .agent p0, .agent p0, .agent p0, .agent p0,
      .agent cc, .agent cc, .agent cc, .agent p1] c9 :=
    .cons s0 (.cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6 (.cons s7 (.cons s8 (.nil _)))))))))
  have hhist9 : c9.history = [
      .segment p0 ∅ {tileAddr 0 0 2 ⟨0, by decide⟩},
      .issued p0 (prodAddEmit 0 0 0 .acqRel),
      .segment p0 ∅ ∅,
      .issued p0 (prodSignalEmit 0 0 0 (.atomic .gpu .release)),
      .segment p0 ∅ ∅,
      .segment cc ∅ ∅,
      .issued cc (consWaitEmit 0 0 2),
      .segment cc {p | ∃ i : Fin 2, p = tileAddr 0 0 2 i} {outAddr 0 0},
      .segment p1 ∅ {tileAddr 0 0 2 ⟨1, by decide⟩}] := by
    simp [hh9, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, hh0, consProg, singleWriteSeg, idleSeg]
  have hrace : DataRace l c9.history := by
    rw [hhist9]
    refine ⟨7, 8, _, _, tileAddr 0 0 2 ⟨1, by decide⟩, .load, .store, .plain, .plain, by decide, rfl, rfl,
      by simp only [Occurrence.access, Set.mem_setOf_eq]; exact ⟨⟨1, by decide⟩, rfl⟩,
      by simp [Occurrence.access], Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
    apply not_hb_of_closed (fun k => k = 7) rfl (by decide)
    intro a b ha hdir
    subst ha
    obtain ⟨x, y, hx, hy, hlt, hbody⟩ := hdir
    have hb8 : b = 8 := by
      have hlen := (List.getElem?_eq_some_iff.mp hy).1; simp at hlen; omega
    subst hb8
    simp at hx hy; subst hx; subst hy
    rcases hbody with ⟨a', ha1, ha2⟩ | ⟨_, _, _, _, _, _, _, _, hr, _⟩ | ⟨_, _, he, _⟩ |
        ⟨_, _, _, _, he, _⟩ | ⟨_, _, _, _, _, _, _, _, _, _, he, _⟩ |
        ⟨_, _, _, _, _, _, hd, _⟩ | ⟨_, _, _, _, _, _, _, _, hd, _⟩
    · simp [Occurrence.program?] at ha1 ha2; rw [← ha1] at ha2; exact absurd ha2 h1c
    · simp [l, prematureThresholdLaunch] at hr
    · simp [Occurrence.event?] at he
    · simp [Occurrence.event?] at he
    · simp [Occurrence.event?] at he
    · simp at hd
    · simp at hd
  refine ⟨fun himp => ?_, fun hdrf => hdrf _ _ hrun9 hrace⟩
  have h30 := himp.2 _ _ hrun hcomp
  dsimp only at h30
  rw [hout11] at h30
  have hval : (10 + 99 : ℝ) = 30 := congrArg readRealCell h30
  norm_num at hval

/-- Weak release (`sem="weak"` on `T.st`) lowers via `Scale.Mem.lower` to a `.plain` store,
breaks `SyncEdge`, and causes a `DataRace` on `scatter_signal_buf[0]` (plain store vs atomic
acquire wait) in a `K = 1` launch, refuting `DRF`. -/
def weakReleaseLaunch (w : CellWrites) : Launch K19PC where
  program a :=
    if a = prodAgent 0 0 then
      { segment := fun pc => match pc with
          | .pWrite => singleWriteSeg (prodAgent 0 0) ∅ (tileAddr 0 0 1 ⟨0, by decide⟩) (fun _ => .real 7)
          | _ => idleSeg (prodAgent 0 0)
        next := fun pc _ => match pc with
          | .pWrite => .emitGroup (prodSignalEmit 0 0 0 .plain) [] (fun _ => .pDone)
          | _ => .finish }
    else if a = consAgent 0 1 then consProg 0 0 1
    else ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
  start a :=
    if a = prodAgent 0 0 then some .pWrite
    else if a = consAgent 0 1 then some .cWait
    else none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem weak_release_refutes_drf (w : CellWrites) (init : DistState)
    (_hClr : ClearedK19Flags 0 0 init) :
    (Mem.lower .tileScale71e7145 .st "gpu" "weak"
      { issuer := prodAgent 0 0, cells := [scatterAddr 0 0], src := [], dst := [], word := scatterAddr 0 0 } =
      some (.lanes [[.access .store (scatterAddr 0 0) .plain]])) ∧
    (∀ p, ¬ SyncEdge .global p
      (prodAgent 0 0, .access .store (scatterAddr 0 0) .plain)
      (consAgent 0 1, .wait (.word (scatterAddr 0 0)) .eq 1 (.atomic .gpu .acquire))) ∧
    ¬ DRF (weakReleaseLaunch w) init := by
  refine ⟨rfl, fun p => not_syncEdge_of_plain (c := .word (scatterAddr 0 0))
    (Or.inl (by simp [Event.releaseOf?, AccessKind.writes])), ?_⟩
  let l := weakReleaseLaunch w
  let p0 := prodAgent 0 0
  let cc := consAgent 0 1
  have h0c : p0 ≠ cc := by decide
  let c0 := l.initial init
  have hm0 : c0.mem = init := rfl
  have hh0 : c0.history = [] := rfl
  have hp0 : c0.pending = [] := rfl
  obtain ⟨c1, s0, hm1, hh1, hp1, hpc1⟩ := step_segment_ex (l := l) (s := c0) (a := p0) (pc := .pWrite)
    (seg := singleWriteSeg p0 ∅ (tileAddr 0 0 1 ⟨0, by decide⟩) (fun _ => .real 7))
    (mem' := putViewCell c0.mem p0 (tileAddr 0 0 1 ⟨0, by decide⟩) (.real 7))
    (by simp [c0, l, Launch.initial, weakReleaseLaunch, p0])
    (by simp [l, weakReleaseLaunch, p0]) rfl
    (fun p hp => ⟨by
      simp only [singleWriteSeg, Set.mem_union, Set.mem_empty_iff_false, false_or, Set.mem_singleton_iff] at hp
      subst hp; exact ⟨trivial, Or.inl rfl⟩,
      by simp [Machine.trace, InFlight, Transfer.pending, hh0]⟩) rfl hp0
  obtain ⟨c2, s1, hm2, hh2, hp2, hpc2⟩ := step_fire1_ex (l := l) (s := c1) (a := p0)
    (e := prodSignalEmit 0 0 0 .plain) (k := fun _ => .pDone)
    (by simp [hpc1, l, weakReleaseLaunch, p0, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [prodSignalEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh1, hh0, Occurrence.event?])
    hp1 (Fire.store ..)
  obtain ⟨c3, s2, hm3, hh3, hp3, hpc3⟩ := step_segment_ex (l := l) (s := c2) (a := cc) (pc := .cWait)
    (seg := idleSeg cc) (mem' := c2.mem)
    (by simp [hpc2, hpc1, c0, Launch.initial, l, weakReleaseLaunch, p0, cc, h0c.symm])
    (by simp [l, weakReleaseLaunch, p0, cc, h0c.symm, consProg]) rfl
    (fun p hp => by simp [idleSeg] at hp) rfl hp2
  have hsig3 : c3.mem.cell (scatterAddr 0 0) = .of .nat 1 := by
    rw [hm3, hm2]; exact w.read_same ..
  obtain ⟨c4, s3, hm4, hh4, hp4, hpc4⟩ := step_fire1_ex (l := l) (s := c3) (a := cc)
    (e := consWaitEmit 0 0 1) (k := fun _ => .cRead)
    (by simp [hpc3, l, weakReleaseLaunch, p0, cc, h0c.symm, consProg, Next.cursor]) (agent_within_refl _)
    (fun kd p m hp => by simp [consWaitEmit, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
    (fun _ p _ _ => by simp [Machine.trace, InFlight, Transfer.pending, hh3, hh2, hh1, hh0, Occurrence.event?, prodSignalEmit])
    hp3 (Fire.wait cc (.word (scatterAddr 0 0)) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, hsig3]) rfl)
  have hrun : Run l c0 [.agent p0, .agent p0, .agent cc, .agent cc] c4 :=
    .cons s0 (.cons s1 (.cons s2 (.cons s3 (.nil _))))
  have hhist4 : c4.history = [
      .segment p0 ∅ {tileAddr 0 0 1 ⟨0, by decide⟩},
      .issued p0 (prodSignalEmit 0 0 0 .plain),
      .segment cc ∅ ∅,
      .issued cc (consWaitEmit 0 0 1)] := by
    simp [hh4, hh3, hh2, hh1, hh0, singleWriteSeg, idleSeg]
  intro hdrf
  apply hdrf _ _ hrun
  rw [hhist4]
  -- DataRace at index 1 (plain store to scatterAddr) and index 3 (atomic wait on scatterAddr)!
  refine ⟨1, 3, _, _, scatterAddr 0 0, .store, .load, .plain, .atomic .gpu .acquire, by decide, rfl, rfl,
    by simp [Occurrence.access, prodSignalEmit, Event.accesses],
    by simp [Occurrence.access, consWaitEmit, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  apply not_hb_of_closed (fun k => k = 1) rfl (by decide)
  intro a b ha hdir
  subst ha
  obtain ⟨x, y, hx, hy, hlt, hbody⟩ := hdir
  have hlen : b < 4 := by
    have := (List.getElem?_eq_some_iff.mp hy).1; simp at this; omega
  simp at hx; subst hx
  rcases hbody with ⟨a', ha1, ha2⟩ | ⟨_, _, _, _, _, _, _, _, hr, _⟩ | ⟨_, _, he, _⟩ |
      ⟨ea, eb, c', m', he1, _, _, _, hsync⟩ | ⟨_, _, _, _, _, _, _, _, _, _, he, hbp, _⟩ |
      ⟨_, _, _, _, _, _, hd, _⟩ | ⟨_, _, _, _, _, _, _, _, hd, _⟩
  · simp [Occurrence.program?] at ha1; subst ha1
    interval_cases b <;> (simp at hy; subst hy; simp [Occurrence.program?, h0c.symm] at ha2)
  · simp [weakReleaseLaunch] at hr
  · simp [Occurrence.event?, prodSignalEmit] at he
  · simp [Occurrence.event?, prodSignalEmit] at he1; subst he1
    exact absurd hsync (not_syncEdge_of_plain (c := .word (scatterAddr 0 0))
      (Or.inl (by simp [Event.releaseOf?, AccessKind.writes])))
  · simp [Occurrence.event?, prodSignalEmit] at he; obtain ⟨_, rfl⟩ := he; simp [Event.bump?] at hbp
  · simp at hd
  · simp at hd

/-! ## Section 5: Zero-Binder Concrete Non-Vacuity Witness -/

/-- Concrete initial state with cleared flags and sentinel `99` in tile cells. -/
def concreteK19Init : DistState where
  numRanks := 4
  cell p :=
    if p = counterAddr 0 0 ∨ p = scatterAddr 0 0 then .of .nat 0
    else .real 99
  context _ := ⟨default, default, fun _ => 1⟩

/-- Concrete 4-tile values (`num_pid_n = 2`, `tiled_m_size = 2`, `K = 4`, sum = `100`). -/
def concreteTileVals : Fin (2 * 2) → ℝ
  | ⟨0, _⟩ => 10
  | ⟨1, _⟩ => 20
  | ⟨2, _⟩ => 30
  | ⟨3, _⟩ => 40

/-- Zero-binder non-vacuity witness instantiating:
1. The symbolic swizzle bijection & per-segment tile cardinality on concrete dimensions
   (`M = 1024, N = 512, num_local_rank = 4, block_M = 128, block_N = 128, GROUP_SIZE_M = 8, local_rank = 1`,
   giving `num_pid_m = 8, num_pid_n = 4, tiled_m_size = 2, offset = 4`, `8` tiles per segment);
2. The symbolic S4 counting-barrier handoff (`ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`,
   exact sum `100`) on `num_pid_n = 2, tiled_m_size = 2` (`K = 4` CTAs) with `putCellWrites` and `concreteK19Init`;
3. All four negative controls on the exact same `putCellWrites` and `concreteK19Init`. -/
theorem concrete_k19_non_vacuity_witness :
    Function.Bijective (k19TileEquiv 8 8 4 4 (by decide) (by decide) (by decide)) ∧
    (∀ s : Fin 4,
      (Finset.univ.filter fun bid : Fin ((4 * 2) * 4) =>
        (k19TileEquiv 8 (4 * 2) 4 4 (by decide) (by decide) (by decide) bid).1.val / 2 = s.val).card = 8) ∧
    (∑ i : Fin (2 * 2), concreteTileVals i) = 100 ∧
    ImplementsAll (k19Launch 0 0 2 2 putCellWrites concreteTileVals) concreteK19Init
      (k19Post 0 0 2 2 concreteTileVals) ∧
    Completes (k19Launch 0 0 2 2 putCellWrites concreteTileVals) concreteK19Init ∧
    CanCompleteFromEveryPrefix (k19Launch 0 0 2 2 putCellWrites concreteTileVals) concreteK19Init ∧
    ¬ ImplementsAll (noCtaBarrierLaunch putCellWrites) concreteK19Init (fun f => f.mem.cell nc1Out = .real 42) ∧
    ¬ DRF (noCtaBarrierLaunch putCellWrites) concreteK19Init ∧
    ¬ DRF (releaseOnlyLaunch putCellWrites) concreteK19Init ∧
    ¬ ImplementsAll (prematureThresholdLaunch putCellWrites) concreteK19Init (fun f => f.mem.cell (outAddr 0 0) = .real 30) ∧
    ¬ DRF (prematureThresholdLaunch putCellWrites) concreteK19Init ∧
    ¬ DRF (weakReleaseLaunch putCellWrites) concreteK19Init := by
  have hClr : ClearedK19Flags 0 0 concreteK19Init := ⟨by simp [concreteK19Init], by simp [concreteK19Init]⟩
  have hTile99 : concreteK19Init.cell nc1Tile = .real 99 := by
    simp [concreteK19Init, nc1Tile, counterAddr, scatterAddr]
  have hTile1_99 : concreteK19Init.cell (tileAddr 0 0 2 ⟨1, by decide⟩) = .real 99 := by
    simp [concreteK19Init, tileAddr, counterAddr, scatterAddr]
  have hnc1 := missing_cta_barrier_refutes_implementsAll_and_drf putCellWrites concreteK19Init
    hClr.1 hClr.2 hTile99
  have hnc4 := premature_threshold_refutes_implementsAll_and_drf putCellWrites concreteK19Init
    hClr hTile1_99
  have hweak := weak_release_refutes_drf putCellWrites concreteK19Init hClr
  refine ⟨k19TileCoords_bijective 8 8 4 4 (by decide) (by decide) (by decide),
    fun s => segment_tile_count 8 4 2 4 4 (by decide) (by decide) (by decide) (by decide) s,
    by simp [Fin.sum_univ_four, concreteTileVals]; norm_num,
    k19_implements_all 0 0 2 2 (by decide) (by decide) putCellWrites concreteTileVals concreteK19Init hClr,
    k19_completes 0 0 2 2 (by decide) (by decide) putCellWrites concreteTileVals concreteK19Init hClr,
    k19_can_complete_from_every_prefix 0 0 2 2 (by decide) (by decide) putCellWrites concreteTileVals concreteK19Init hClr,
    hnc1.1, hnc1.2,
    release_only_atom_add_refutes_drf putCellWrites concreteK19Init hClr,
    hnc4.1, hnc4.2, hweak.2.2⟩

end

/-! ## Audit Checks (`#axiomsClean` and `#print_trust_assumptions`) -/

#axiomsClean program_mode_and_ets5
#axiomsClean program_extracts_k19_ast
#axiomsClean extracted_primitives_lower
#axiomsClean k19TileCoords_bijective
#axiomsClean segment_tile_count
#axiomsClean k19_sound_launch
#axiomsClean k19_drf
#axiomsClean k19_no_fault
#axiomsClean k19_hb_all_tiles
#axiomsClean k19_implements_all
#axiomsClean k19_can_complete_from_every_prefix
#axiomsClean k19_completes
#axiomsClean missing_cta_barrier_refutes_implementsAll_and_drf
#axiomsClean upstream_release_only_atom_add_no_sync
#axiomsClean release_only_atom_add_refutes_drf
#axiomsClean gpu_scope_st_cross_rank_no_sync
#axiomsClean gpu_scope_st_same_rank_sync
#axiomsClean premature_threshold_refutes_implementsAll_and_drf
#axiomsClean weak_release_refutes_drf
#axiomsClean concrete_k19_non_vacuity_witness

/--
info: Trust assumptions used by k19_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions k19_implements_all

/--
info: Trust assumptions used by k19_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions k19_completes

/--
info: Trust assumptions used by k19_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions k19_can_complete_from_every_prefix

/--
info: Trust assumptions used by concrete_k19_non_vacuity_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_k19_non_vacuity_witness

end VeriTile.Bench.TileScaleK19GemmRS.Proofs
