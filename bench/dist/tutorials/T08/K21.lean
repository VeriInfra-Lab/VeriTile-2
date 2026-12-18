-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:182-191
-- Licence: MIT
-- Changes: transcribed verbatim to Lean with BF16 pointer ABI matching T08's ring reduction.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.SegmentBridge
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Semantics.Integer
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08.K21
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def signature : CallSignature where
  pointers := [("lhs_ptr", .bf16), ("rhs_ptr", .bf16), ("out_ptr", .bf16)]
  scalars := [("N", .integer)]
  constexpr := ["BLOCK_SIZE"]

/-- Verbatim K21 `add_continuous_kernel` (`reduce_scatter.py:182–191`, `def` at 182,
body at 183–191) with T08's BF16 pointer ABI.
Elaborates as a pure `ComputeKernel` (zero synchronization or communication sites).
Note: S3 `bf16` cells store exact mathematical reals (dtype-erased S3 semantics; no floating-point claim). -/
def addContinuous (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    pid = tl.program_id(axis=0)
    n_blocks = tl.cdiv(N, BLOCK_SIZE)
    num_pid = tl.num_programs(axis=0)
    for n in range(pid, n_blocks, num_pid):
      offs = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
      mask = offs < N
      lhs = tl.load(lhs_ptr + offs, mask)
      rhs = tl.load(rhs_ptr + offs, mask)
      tl.store(out_ptr + offs, lhs + rhs, mask)
  }

/-- The flat statement list of K21's pure compute kernel. -/
def stmts (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) : List Stmt :=
  (addContinuous lhs_ptr rhs_ptr out_ptr BLOCK_SIZE).body

/-- The S3 segment executing K21 as CTA `c`. -/
noncomputable def segment (c : Cta) (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) : Segment :=
  Segment.ofStmts (.cta c) (stmts lhs_ptr rhs_ptr out_ptr BLOCK_SIZE)

theorem segment_footprintSound (c : Cta) (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) :
    (segment c lhs_ptr rhs_ptr out_ptr BLOCK_SIZE).FootprintSound :=
  Segment.ofStmts_footprintSound c (stmts lhs_ptr rhs_ptr out_ptr BLOCK_SIZE)

private theorem evalOp_castNatToInt {sh : TileShape} (a : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt a) s =
      (evalOp a s).bind (fun va => some (Tile.mk (dtype := .int) (shape := sh) fun i => Int.ofNat (va.data i))) := by
  rw [evalOp]; cases evalOp a s <;> rfl

private theorem evalOp_castIntToNat {sh : TileShape} (a : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat a) s =
      (evalOp a s).bind (fun va => some (Tile.mk (dtype := .nat) (shape := sh) fun i => (va.data i).toNat)) := by
  rw [evalOp]; cases evalOp a s <;> rfl

private theorem evalOp_constInt (c : Int) (s : BlockState) :
    evalOp (.constInt c) s = some (Tile.scalar c) := by
  rw [evalOp]

private theorem evalOp_load_bf16_region_mask {sh : TileShape} (reg : RegionName)
    (off : Op .nat sh) (mask : Op .bool sh) (s : BlockState) :
    evalOp (.load .bf16 (.region (.cast reg) off) (.mask mask)) s =
      (evalOp off s).bind (fun offs =>
        (evalOp mask s).bind (fun masks =>
          some (Tile.mk (dtype := .bf16) (shape := sh) fun i =>
            if masks.data i then s.readMemValue .bf16 reg (offs.data i)
            else FloatDType.bf16.ofReal (s.undef reg (offs.data i))))) := by
  rw [evalOp]
  cases evalOp off s with
  | none => rfl
  | some offs =>
    dsimp only [Option.bind_some]
    cases evalOp mask s <;> rfl

/-- Two-element K21 execution (`N = 2`, `BLOCK_SIZE = 2`, single CTA `pid = 0, num_pid = 1`).
Works both in-place (`out_ptr = rhs_ptr`, ring stages 1..2) and out-of-place (`stage = 3`).
Reads BF16 values `a0, a1` at `lhs_ptr[0, 1]` and `b0, b1` at `rhs_ptr[0, 1]`, stores
`a0 + b0` and `a1 + b1` at `out_ptr[0, 1]`, and preserves every other physical cell as well
as the CTA's `pids`, `numPids`, and scalar `N` register. -/
theorem k21_run_two (c : Cta) (lhs_ptr rhs_ptr out_ptr : RegionName)
    (hL : ∀ i, ViewName.address (.cta c) lhs_ptr i = ⟨.global c.rank, lhs_ptr, i⟩)
    (hR : ∀ i, ViewName.address (.cta c) rhs_ptr i = ⟨.global c.rank, rhs_ptr, i⟩)
    (hO : ∀ i, ViewName.address (.cta c) out_ptr i = ⟨.global c.rank, out_ptr, i⟩)
    (σ : DistState) (a0 a1 b0 b1 : ℝ)
    (hpid : (σ.view (.cta c)).pids 0 = 0)
    (hnpid : (σ.view (.cta c)).numPids 0 = 1)
    (hN : (σ.view (.cta c)).regs .int [] "N" = some (Tile.scalar (2 : Int)))
    (hl0 : σ.cell ⟨.global c.rank, lhs_ptr, 0⟩ = .of .bf16 (some a0))
    (hl1 : σ.cell ⟨.global c.rank, lhs_ptr, 1⟩ = .of .bf16 (some a1))
    (hr0 : σ.cell ⟨.global c.rank, rhs_ptr, 0⟩ = .of .bf16 (some b0))
    (hr1 : σ.cell ⟨.global c.rank, rhs_ptr, 1⟩ = .of .bf16 (some b1)) :
    ∃ σ', (segment c lhs_ptr rhs_ptr out_ptr 2).run σ = some σ' ∧
      (segment c lhs_ptr rhs_ptr out_ptr 2).reads σ =
        {⟨.global c.rank, lhs_ptr, 0⟩, ⟨.global c.rank, lhs_ptr, 1⟩,
         ⟨.global c.rank, rhs_ptr, 0⟩, ⟨.global c.rank, rhs_ptr, 1⟩} ∧
      (segment c lhs_ptr rhs_ptr out_ptr 2).writes σ =
        {⟨.global c.rank, out_ptr, 0⟩, ⟨.global c.rank, out_ptr, 1⟩} ∧
      σ'.cell ⟨.global c.rank, out_ptr, 0⟩ = .of .bf16 (some (a0 + b0)) ∧
      σ'.cell ⟨.global c.rank, out_ptr, 1⟩ = .of .bf16 (some (a1 + b1)) ∧
      (∀ p, p ≠ ⟨.global c.rank, out_ptr, 0⟩ → p ≠ ⟨.global c.rank, out_ptr, 1⟩ →
        σ'.cell p = σ.cell p) ∧
      (σ'.view (.cta c)).pids 0 = 0 ∧
      (σ'.view (.cta c)).numPids 0 = 1 ∧
      (σ'.view (.cta c)).regs .int [] "N" = some (Tile.scalar (2 : Int)) ∧
      (∀ a', a' ≠ .cta c → DistState.SameLocal a' σ σ') := by
  let s0 := σ.view (.cta c)
  have hmem : ∀ (reg : RegionName) (off : Nat),
      ViewName.address (.cta c) reg off = ⟨.global c.rank, reg, off⟩ →
      s0.mem reg off = σ.cell ⟨.global c.rank, reg, off⟩ := fun reg off ha => by
    have h := DistState.subView_mem_visible σ (a := .cta c) (c := c) rfl
      (ViewName.address (.cta c) reg off) (ViewName.visible_address (.cta c) reg off)
    rw [← DistState.view_eq_subView, ViewName.name_address, ha] at h
    exact h
  have hrm : ∀ (reg : RegionName) (off : Nat) (x : ℝ),
      ViewName.address (.cta c) reg off = ⟨.global c.rank, reg, off⟩ →
      σ.cell ⟨.global c.rank, reg, off⟩ = .of .bf16 (some x) →
      s0.readMemValue .bf16 reg off = some x := fun reg off x ha hx => by
    change s0.readMemAs .bf16 reg off = some x
    unfold BlockState.readMemAs
    rw [hmem reg off ha, hx]
    rfl
  let tOffs : Tile .int [2] := ⟨fun i => (i.1.val : Int)⟩
  let tMask : Tile .bool [2] := ⟨fun _ => Bool.true⟩
  let tLhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some a0 else some a1⟩
  let tRhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some b0 else some b1⟩
  let s1 := s0.setReg "pid" .nat [] (Tile.scalar (0 : Nat))
  let s2 := s1.setReg "n_blocks" .int [] (Tile.scalar (1 : Int))
  let s3 := s2.setReg "num_pid" .nat [] (Tile.scalar (1 : Nat))
  let s4 := s3.setReg "n" .int [] (Tile.scalar (0 : Int))
  let s5 := s4.setReg "offs" .int [2] tOffs
  let s6 := s5.setReg "mask" .bool [2] tMask
  let s7 := s6.setReg "lhs" .bf16 [2] tLhs
  let s8 := s7.setReg "rhs" .bf16 [2] tRhs
  have hpid0 : evalOp (.programId 0) s0 = some (Tile.scalar (0 : Nat)) := by
    rw [evalOp_programId, hpid]
  have hN1 : s1.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hN
  have hConst2 : ∀ st : BlockState, evalOp (.castNatToInt (.constNat 2)) st = some (Tile.scalar (2 : Int)) := fun st => by
    rw [evalOp_castNatToInt, evalOp_constNat]; rfl
  let divisor : Op .int [] :=
    let d := Op.castNatToInt (.constNat 2)
    .intRequire (.ne .int .nil d (.constInt 0)) d
  have hDivisor : evalOp divisor s1 = some (Tile.scalar (2 : Int)) := by rfl'
  have hnb : evalOp (Op.tritonDiv .int .nil
      (.add .int .nil (.ref .int [] "N") (.sub .int .nil (.castNatToInt (.constNat 2)) (.constInt 1)))
      divisor) s1 = some (Tile.scalar (1 : Int)) := by
    have hnum : evalOp (.add .int .nil (.ref .int [] "N") (.sub .int .nil (.castNatToInt (.constNat 2)) (.constInt 1))) s1 =
        some (Tile.scalar (3 : Int)) := by
      rw [evalOp_add, evalOp_ref, hN1, evalOp_sub, hConst2 s1, evalOp_constInt]; rfl
    have htd := eval_truncDiv_of_eq .nil _ _ s1 (Tile.scalar (3 : Int)) (Tile.scalar (2 : Int)) hnum hDivisor
    rw [show Op.tritonDiv .int .nil _ _ = Op.truncDiv .nil _ _ from rfl, htd]; rfl
  have hnp : evalOp (.numPrograms 0) s2 = some (Tile.scalar (1 : Nat)) := by
    rw [evalOp_numPrograms]; exact congrArg (fun n => some (Tile.scalar n)) hnpid
  have hoffs : evalOp (.add .int .scalarL
      (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat 2)))
      (.castNatToInt (.arange 2))) s4 = some tOffs := by
    have har : evalOp (.castNatToInt (.arange 2)) s4 = some tOffs := by
      rw [evalOp_castNatToInt, evalOp_arange]; congr 1
    have hn4 : s4.regs .int [] "n" = some (Tile.scalar (0 : Int)) := BlockState.setReg_same ..
    rw [evalOp_add, evalOp_mul, evalOp_ref, hn4, hConst2 s4, har]
    apply congrArg some; ext i; rcases i with ⟨⟨v, hv⟩, ⟨⟩⟩; interval_cases v <;> rfl
  have hN5 : s5.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
    change ((((s1.setReg "n_blocks" _ _ _).setReg "num_pid" _ _ _).setReg "n" _ _ _).setReg "offs" _ _ _).regs .int [] "N" = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact hN1
  have hmask : evalOp (.lt .int .scalarR (.ref .int [2] "offs") (.ref .int [] "N")) s5 = some tMask := by
    have ho5 : s5.regs .int [2] "offs" = some tOffs := BlockState.setReg_same ..
    rw [evalOp_lt, evalOp_ref, ho5, evalOp_ref, hN5]
    apply congrArg some; ext i; rcases i with ⟨⟨v, hv⟩, ⟨⟩⟩; interval_cases v <;> rfl
  have hOffsNat : ∀ st : BlockState, st.regs .int [2] "offs" = some tOffs →
      evalOp (.castIntToNat (.ref .int [2] "offs")) st = some ⟨fun i => i.1.val⟩ := by
    intro st ho
    rw [evalOp_castIntToNat, evalOp_ref, ho]; simp only [Option.bind_some, Option.some.injEq]
    ext i; simp [tOffs]
  have hOffsNat6 : evalOp (.castIntToNat (.ref .int [2] "offs")) s6 = some ⟨fun i => i.1.val⟩ :=
    hOffsNat s6 (by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..)
  have hOffsNat7 : evalOp (.castIntToNat (.ref .int [2] "offs")) s7 = some ⟨fun i => i.1.val⟩ :=
    hOffsNat s7 (by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..)
  have hOffsNat8 : evalOp (.castIntToNat (.ref .int [2] "offs")) s8 = some ⟨fun i => i.1.val⟩ :=
    hOffsNat s8 (by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..)
  have hMask6 : s6.regs .bool [2] "mask" = some tMask := BlockState.setReg_same ..
  have hMask7 : s7.regs .bool [2] "mask" = some tMask := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hMask6
  have hMask8 : s8.regs .bool [2] "mask" = some tMask := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hMask7
  have hlhs : evalOp (.load .bf16 (.region (.cast lhs_ptr) (.castIntToNat (.ref .int [2] "offs")))
      (.mask (.ref .bool [2] "mask"))) s6 = some tLhs := by
    rw [evalOp_load_bf16_region_mask, hOffsNat6, evalOp_ref, hMask6]
    simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩
    interval_cases val
    · exact hrm lhs_ptr 0 a0 (hL 0) hl0
    · exact hrm lhs_ptr 1 a1 (hL 1) hl1
  have hrhs : evalOp (.load .bf16 (.region (.cast rhs_ptr) (.castIntToNat (.ref .int [2] "offs")))
      (.mask (.ref .bool [2] "mask"))) s7 = some tRhs := by
    rw [evalOp_load_bf16_region_mask, hOffsNat7, evalOp_ref, hMask7]
    simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩
    interval_cases val
    · exact hrm rhs_ptr 0 b0 (hR 0) hr0
    · exact hrm rhs_ptr 1 b1 (hR 1) hr1
  let tSum : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some (a0 + b0) else some (a1 + b1)⟩
  have hsum : evalOp (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs")) s8 = some tSum := by
    have hl8 : s8.regs .bf16 [2] "lhs" = some tLhs := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
    have hr8 : s8.regs .bf16 [2] "rhs" = some tRhs := BlockState.setReg_same ..
    rw [evalOp_add, evalOp_ref, hl8, evalOp_ref, hr8]; apply congrArg some
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩; interval_cases val <;> rfl
  let s9 := (s8.writeMemTyped .bf16 out_ptr 0 (some (a0 + b0))).writeMemTyped .bf16 out_ptr 1 (some (a1 + b1))
  have hAllIdx2 : TileShape.allIndices [2] = [(⟨0, by decide⟩, ()), (⟨1, by decide⟩, ())] := rfl
  have hstore : stepStmt (.store .bf16 [2]
      (.region (.cast out_ptr) (.castIntToNat (.ref .int [2] "offs")))
      (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs"))
      (.mask (.ref .bool [2] "mask"))) s8 = some s9 := by
    unfold stepStmt
    rw [hsum]
    have hmk : (evalOp (.ref .bool [2] "mask") s8).map (fun masks (i : TileIndex [2]) => masks.data i) =
        some (fun _ => Bool.true) := by
      rw [evalOp_ref, hMask8]; rfl
    change (some tSum).bind (fun values =>
      ((evalOp (.ref .bool [2] "mask") s8).map (fun masks (i : TileIndex [2]) => masks.data i)).bind (fun active =>
        (evalOp (.castIntToNat (.ref .int [2] "offs")) s8).bind (fun offsets =>
          some ((TileShape.allIndices [2]).foldl
            (fun acc i => if active i then acc.writeMemTyped .bf16 out_ptr (offsets.data i) (values.data i) else acc) s8)))) = some s9
    rw [hmk, hOffsNat8]
    simp only [Option.bind_some, hAllIdx2, List.foldl_cons, List.foldl_nil, tSum]
    rfl
  have ha3 : evalOp (.castNatToInt (.ref .nat [] "pid")) s3 = some (Tile.scalar (0 : Int)) := by
    rw [evalOp_castNatToInt, evalOp_ref]
    have hp3 : s3.regs .nat [] "pid" = some (Tile.scalar (0 : Nat)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    rw [hp3]; rfl
  have hb3 : evalOp (.ref .int [] "n_blocks") s3 = some (Tile.scalar (1 : Int)) := by
    rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
  have hc3 : evalOp (.ref .nat [] "num_pid") s3 = some (Tile.scalar (1 : Nat)) := by
    rw [evalOp_ref]; exact BlockState.setReg_same ..
  let loopBody := match stmts lhs_ptr rhs_ptr out_ptr 2 with
    | [_, _, _, .forRangeInt _ _ _ _ b] => b | _ => []
  have hbody : stepStmts loopBody s4 = some s9 := by
    change stepStmts [
      .assign .int [2] "offs" (.add .int .scalarL (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat 2))) (.castNatToInt (.arange 2))),
      .assign .bool [2] "mask" (.lt .int .scalarR (.ref .int [2] "offs") (.ref .int [] "N")),
      .assign .bf16 [2] "lhs" (.load .bf16 (.region (.cast lhs_ptr) (.castIntToNat (.ref .int [2] "offs"))) (.mask (.ref .bool [2] "mask"))),
      .assign .bf16 [2] "rhs" (.load .bf16 (.region (.cast rhs_ptr) (.castIntToNat (.ref .int [2] "offs"))) (.mask (.ref .bool [2] "mask"))),
      .store .bf16 [2] (.region (.cast out_ptr) (.castIntToNat (.ref .int [2] "offs"))) (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs")) (.mask (.ref .bool [2] "mask"))
    ] s4 = some s9
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hoffs)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hmask)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hlhs)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hrhs)]
    rw [stepStmts.cons_some hstore, stepStmts.nil]
  have hloop : stepStmt (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") loopBody) s3 = some s9 := by
    rw [stepForRangeIntAux.forRangeInt_unfold, ha3, hb3, hc3]
    dsimp only [Option.bind_some, Tile.scalar]
    rw [stepForRangeIntAux.eq_1]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
    change (match stepStmts loopBody s4 with | some s' => _ | none => none) = some s9
    rw [hbody]; dsimp only
    rw [stepForRangeIntAux.eq_1]; simp
  have hrunStmts : stepStmts (stmts lhs_ptr rhs_ptr out_ptr 2) s0 = some s9 := by
    change stepStmts [
      .assign .nat [] "pid" (.programId 0),
      .assign .int [] "n_blocks" (Op.tritonDiv .int .nil (.add .int .nil (.ref .int [] "N") (.sub .int .nil (.castNatToInt (.constNat 2)) (.constInt 1))) divisor),
      .assign .nat [] "num_pid" (.numPrograms 0),
      .forRangeInt "n" (.castNatToInt (.ref .nat [] "pid")) (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") loopBody
    ] s0 = some s9
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hpid0)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hnb)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hnp)]
    rw [stepStmts.cons_some hloop, stepStmts.nil]
  have hAccess2 : ∀ (reg : RegionName) (st : BlockState),
      evalOp (.castIntToNat (.ref .int [2] "offs")) st = some ⟨fun i => i.1.val⟩ →
      st.regs .bool [2] "mask" = some tMask →
      accessCells (d := .bf16) (.region (.cast reg) (.castIntToNat (.ref .int [2] "offs"))) st
        (MaskOpt.Active (dtype := .bf16) st (.mask (.ref .bool [2] "mask"))) = {(reg, 0), (reg, 1)} := by
    intro reg st hoff hmk
    ext ⟨r, o⟩
    simp only [accessCells, hoff, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq,
      MaskOpt.Active, evalOp_ref, Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨⟨v, hlt⟩, ⟨⟩⟩, _, hrEq, hoEq⟩
      subst hrEq; subst hoEq
      interval_cases o <;> simp
    · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
      · exact ⟨(⟨0, by decide⟩, ()), ⟨tMask, hmk, rfl⟩, rfl, rfl⟩
      · exact ⟨(⟨1, by decide⟩, ()), ⟨tMask, hmk, rfl⟩, rfl, rfl⟩
  have hfoot : stmtsFoot (stmts lhs_ptr rhs_ptr out_ptr 2) s0 =
      ({(lhs_ptr, 0), (lhs_ptr, 1), (rhs_ptr, 0), (rhs_ptr, 1)},
       {(out_ptr, 0), (out_ptr, 1)}) := by
    have hAccL := hAccess2 lhs_ptr s6 hOffsNat6 hMask6
    have hAccR := hAccess2 rhs_ptr s7 hOffsNat7 hMask7
    have hAccO := hAccess2 out_ptr s8 hOffsNat8 hMask8
    have hStmtsCons : ∀ (st : Stmt) (rest : List Stmt) (st0 st1 : BlockState),
        stepStmt st st0 = some st1 →
        stmtsFoot (st :: rest) st0 = Foot.seq (stmtFoot st st0) (stmtsFoot rest st1) := by
      intro st rest st0 st1 hstep; simp [stmtsFoot, hstep]
    have hLoopFoot : rangeIntFoot "n" 0 1 1 loopBody s3 =
        ({(lhs_ptr, 0), (lhs_ptr, 1), (rhs_ptr, 0), (rhs_ptr, 1)},
         {(out_ptr, 0), (out_ptr, 1)}) := by
      rw [rangeIntFoot]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
      change Foot.seq (stmtsFoot loopBody s4)
        (match stepStmts loopBody s4 with | some s' => rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 loopBody s' | none => (∅, ∅)) = _
      rw [hbody]; dsimp only
      have hdone : rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 loopBody s9 = (∅, ∅) := by
        rw [rangeIntFoot]; simp
      rw [hdone]
      change Foot.seq (stmtsFoot [
        .assign .int [2] "offs" (.add .int .scalarL (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat 2))) (.castNatToInt (.arange 2))),
        .assign .bool [2] "mask" (.lt .int .scalarR (.ref .int [2] "offs") (.ref .int [] "N")),
        .assign .bf16 [2] "lhs" (.load .bf16 (.region (.cast lhs_ptr) (.castIntToNat (.ref .int [2] "offs"))) (.mask (.ref .bool [2] "mask"))),
        .assign .bf16 [2] "rhs" (.load .bf16 (.region (.cast rhs_ptr) (.castIntToNat (.ref .int [2] "offs"))) (.mask (.ref .bool [2] "mask"))),
        .store .bf16 [2] (.region (.cast out_ptr) (.castIntToNat (.ref .int [2] "offs"))) (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs")) (.mask (.ref .bool [2] "mask"))
      ] s4) (∅, ∅) = _
      rw [hStmtsCons _ _ s4 s5 (stepStmt_assign_eq_some hoffs),
          hStmtsCons _ _ s5 s6 (stepStmt_assign_eq_some hmask),
          hStmtsCons _ _ s6 s7 (stepStmt_assign_eq_some hlhs),
          hStmtsCons _ _ s7 s8 (stepStmt_assign_eq_some hrhs),
          hStmtsCons _ _ s8 s9 hstore]
      simp only [stmtsFoot, stmtFoot, Foot.seq, opReads, memReads, maskReads,
        hAccL, hAccR, hAccO, Set.empty_union, Set.union_empty, Set.insert_union, Set.singleton_union]
    change stmtsFoot [
      .assign .nat [] "pid" (.programId 0),
      .assign .int [] "n_blocks" (Op.tritonDiv .int .nil (.add .int .nil (.ref .int [] "N") (.sub .int .nil (.castNatToInt (.constNat 2)) (.constInt 1))) divisor),
      .assign .nat [] "num_pid" (.numPrograms 0),
      .forRangeInt "n" (.castNatToInt (.ref .nat [] "pid")) (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") loopBody
    ] s0 = _
    rw [hStmtsCons _ _ s0 s1 (stepStmt_assign_eq_some hpid0),
        hStmtsCons _ _ s1 s2 (stepStmt_assign_eq_some hnb),
        hStmtsCons _ _ s2 s3 (stepStmt_assign_eq_some hnp),
        hStmtsCons _ _ s3 s9 hloop]
    simp only [stmtsFoot, stmtFoot, Foot.seq, opReads, Op.tritonDiv, Op.truncDiv, divisor,
      ha3, hb3, hc3, Tile.scalar, hLoopFoot, Set.empty_union, Set.union_empty]
  let σ' := σ.setView (.cta c) s9
  have hrun : (segment c lhs_ptr rhs_ptr out_ptr 2).run σ = some σ' := by
    rw [segment, Segment.ofStmts_run_view]; exact congrArg (Option.map _) hrunStmts
  have hreads : (segment c lhs_ptr rhs_ptr out_ptr 2).reads σ =
      {⟨.global c.rank, lhs_ptr, 0⟩, ⟨.global c.rank, lhs_ptr, 1⟩,
       ⟨.global c.rank, rhs_ptr, 0⟩, ⟨.global c.rank, rhs_ptr, 1⟩} := by
    ext p; simp only [segment, Segment.ofStmts, show σ.view (.cta c) = s0 from rfl, hfoot,
      Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨q, rfl | rfl | rfl | rfl, rfl⟩
      · exact Or.inl (hL 0)
      · exact Or.inr (Or.inl (hL 1))
      · exact Or.inr (Or.inr (Or.inl (hR 0)))
      · exact Or.inr (Or.inr (Or.inr (hR 1)))
    · rintro (rfl | rfl | rfl | rfl)
      · exact ⟨(lhs_ptr, 0), Or.inl rfl, hL 0⟩
      · exact ⟨(lhs_ptr, 1), Or.inr (Or.inl rfl), hL 1⟩
      · exact ⟨(rhs_ptr, 0), Or.inr (Or.inr (Or.inl rfl)), hR 0⟩
      · exact ⟨(rhs_ptr, 1), Or.inr (Or.inr (Or.inr rfl)), hR 1⟩
  have hwrites : (segment c lhs_ptr rhs_ptr out_ptr 2).writes σ =
      {⟨.global c.rank, out_ptr, 0⟩, ⟨.global c.rank, out_ptr, 1⟩} := by
    ext p; simp only [segment, Segment.ofStmts, show σ.view (.cta c) = s0 from rfl, hfoot,
      Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨q, rfl | rfl, rfl⟩
      · exact Or.inl (hO 0)
      · exact Or.inr (hO 1)
    · rintro (rfl | rfl)
      · exact ⟨(out_ptr, 0), Or.inl rfl, hO 0⟩
      · exact ⟨(out_ptr, 1), Or.inr rfl, hO 1⟩
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have hset := DistState.cell_setSubView_of_visible σ (a := .cta c) (c := c) rfl s9
      (ViewName.address (.cta c) out_ptr 0) (ViewName.visible_address (.cta c) out_ptr 0)
    dsimp only [σ']; rw [DistState.setView_eq_setSubView, ← hO 0, hset, ViewName.name_address, hO 0]
    simp [s9, BlockState.writeMemTyped, BlockState.writeMemAs]; rfl
  · have hset := DistState.cell_setSubView_of_visible σ (a := .cta c) (c := c) rfl s9
      (ViewName.address (.cta c) out_ptr 1) (ViewName.visible_address (.cta c) out_ptr 1)
    dsimp only [σ']; rw [DistState.setView_eq_setSubView, ← hO 1, hset, ViewName.name_address, hO 1]
    simp [s9, BlockState.writeMemTyped, BlockState.writeMemAs]; rfl
  · intro p hp0 hp1
    exact (segment_footprintSound c lhs_ptr rhs_ptr out_ptr 2).frame σ σ' hrun p
      (by rw [hwrites]; simp [hp0, hp1])
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl σ _ hrunStmts]
    exact hpid
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl σ _ hrunStmts]
    exact hnpid
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl σ _ hrunStmts]
    change s8.regs .int [] "N" = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact hN5
  · intro a' hne
    exact DistState.sameLocal_setView_ne σ hne s9

#axiomsClean segment_footprintSound
#axiomsClean k21_run_two
#print_trust_assumptions k21_run_two
end VeriTile.Bench.T08.K21
