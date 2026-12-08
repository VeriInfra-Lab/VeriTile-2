-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:185-196
-- Licence: MIT
-- Changes: transcribed verbatim to Lean with BF16 pointer ABI matching T08's ring reduction.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.SegmentBridge
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08.K21
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def signature : CallSignature where
  pointers := [("lhs_ptr", .bf16), ("rhs_ptr", .bf16), ("out_ptr", .bf16)]
  scalars := [("N", .integer)]
  constexpr := ["BLOCK_SIZE"]

/-- Verbatim K21 `add_continuous_kernel` (`reduce_scatter.py:185-196`) with T08's BF16 pointers.
Elaborates as a pure `ComputeKernel` (zero synchronization or communication sites). -/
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

/-- Two-element K21 execution (`N = 2`, `BLOCK_SIZE = 2`, single CTA `pid = 0, num_pid = 1`).
Works both in-place (`out_ptr = rhs_ptr`, ring stages 1..2) and out-of-place (`stage = 3`).
Reads BF16 values `a0, a1` at `lhs_ptr[0, 1]` and `b0, b1` at `rhs_ptr[0, 1]`, stores
`a0 + b0` and `a1 + b1` at `out_ptr[0, 1]`, and preserves every other physical cell as well
as the CTA's `pids`, `numPids`, and scalar `N` register. -/
theorem k21_run_two (c : Cta) (lhs_ptr rhs_ptr out_ptr : RegionName)
    (hL : ViewName.unpack lhs_ptr = (.global, lhs_ptr))
    (hR : ViewName.unpack rhs_ptr = (.global, rhs_ptr))
    (hO : ViewName.unpack out_ptr = (.global, out_ptr))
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
  have hAddr : ∀ (reg : RegionName) (off : Nat), ViewName.unpack reg = (.global, reg) →
      ViewName.address (.cta c) reg off = ⟨.global c.rank, reg, off⟩ := fun reg off hu => by
    simp [ViewName.address, hu, ViewName.spaceAt, Agent.rankOf]
  have hmem : ∀ (reg : RegionName) (off : Nat), ViewName.unpack reg = (.global, reg) →
      s0.mem reg off = σ.cell ⟨.global c.rank, reg, off⟩ := fun reg off hu => by
    have h := DistState.subView_mem_visible σ (a := .cta c) (c := c) rfl
      (ViewName.address (.cta c) reg off) (ViewName.visible_address (.cta c) reg off)
    rw [← DistState.view_eq_subView, ViewName.name_address, hAddr reg off hu] at h
    exact h
  have hrm : ∀ (reg : RegionName) (off : Nat) (x : ℝ), ViewName.unpack reg = (.global, reg) →
      σ.cell ⟨.global c.rank, reg, off⟩ = .of .bf16 (some x) →
      s0.readMemValue .bf16 reg off = some x := fun reg off x hu hx => by
    change s0.readMemAs .bf16 reg off = some x
    unfold BlockState.readMemAs
    rw [hmem reg off hu, hx]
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
  have hnb : evalOp (.tritonDiv .int .nil
      (.add .int .nil (.ref .int [] "N") (.sub .int .nil (.castNatToInt (.constNat 2)) (.constInt 1)))
      (.castNatToInt (.constNat 2))) s1 = some (Tile.scalar (1 : Int)) := by
    change (do
      let va ← evalOp (.add .int .nil (.ref .int [] "N") (.sub .int .nil (.castNatToInt (.constNat 2)) (.constInt 1))) s1
      let vb ← evalOp (.castNatToInt (.constNat 2)) s1
      some (Tile.bop IntegralDType.int.tritonDiv .nil va vb)) = _
    have hc2 : evalOp (.castNatToInt (.constNat 2)) s1 = some (Tile.scalar (2 : Int)) := rfl
    have hc1 : evalOp (.constInt 1) s1 = some (Tile.scalar (1 : Int)) := rfl
    rw [evalOp_add, evalOp_ref, hN1, evalOp_sub, hc2, hc1]
    simp only [Option.bind_some]
    congr 1; ext i; rcases i with ⟨⟩; decide
  have hnp : evalOp (.numPrograms 0) s2 = some (Tile.scalar (1 : Nat)) := by
    rw [evalOp_numPrograms]; exact congrArg (fun n => some (Tile.scalar n)) hnpid
  have hoffs : evalOp (.add .int .scalarL
      (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat 2)))
      (.castNatToInt (.arange 2))) s4 = some tOffs := by
    have hc2 : evalOp (.castNatToInt (.constNat 2)) s4 = some (Tile.scalar (2 : Int)) := rfl
    have har : evalOp (.castNatToInt (.arange 2)) s4 = some tOffs := by
      change (evalOp (.arange 2) s4).bind (fun va => some ⟨fun i => Int.ofNat (va.data i)⟩) = _
      rw [evalOp_arange]; simp only [Option.bind_some, Option.some.injEq]
      ext i; rfl
    have hn4 : s4.regs .int [] "n" = some (Tile.scalar (0 : Int)) := BlockState.setReg_same ..
    rw [evalOp_add, evalOp_mul, evalOp_ref, hn4, hc2, har]
    simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨v, hv⟩, ⟨⟩⟩; interval_cases v <;> decide
  have hN5 : s5.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
    change ((((s1.setReg "n_blocks" _ _ _).setReg "num_pid" _ _ _).setReg "n" _ _ _).setReg "offs" _ _ _).regs .int [] "N" = _
    simp only [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("N" : RegName) ≠ "offs"),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("N" : RegName) ≠ "n"),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("N" : RegName) ≠ "num_pid"),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("N" : RegName) ≠ "n_blocks")]
    exact hN1
  have hmask : evalOp (.lt .int .scalarR (.ref .int [2] "offs") (.ref .int [] "N")) s5 = some tMask := by
    have ho5 : s5.regs .int [2] "offs" = some tOffs := BlockState.setReg_same ..
    rw [evalOp_lt, evalOp_ref, ho5, evalOp_ref, hN5]
    simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨v, hv⟩, ⟨⟩⟩; interval_cases v <;> decide
  have hOffsNat : ∀ st : BlockState, st.regs .int [2] "offs" = some tOffs →
      evalOp (.castIntToNat (.ref .int [2] "offs")) st = some ⟨fun i => i.1.val⟩ := by
    intro st ho
    change (evalOp (.ref .int [2] "offs") st).bind (fun va => some ⟨fun i => (va.data i).toNat⟩) = _
    rw [evalOp_ref, ho]; simp only [Option.bind_some, Option.some.injEq]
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
    change (do
      let offs ← evalOp (.castIntToNat (.ref .int [2] "offs")) s6
      let m ← evalOp (.ref .bool [2] "mask") s6
      some (Tile.mk (dtype := .bf16) (shape := [2]) fun i =>
        if m.data i then s6.readMemValue .bf16 lhs_ptr (offs.data i) else BlockState.defaultCarrier .bf16)) = _
    rw [hOffsNat6, evalOp_ref, hMask6]; simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩
    interval_cases val
    · exact hrm lhs_ptr 0 a0 hL hl0
    · exact hrm lhs_ptr 1 a1 hL hl1
  have hrhs : evalOp (.load .bf16 (.region (.cast rhs_ptr) (.castIntToNat (.ref .int [2] "offs")))
      (.mask (.ref .bool [2] "mask"))) s7 = some tRhs := by
    change (do
      let offs ← evalOp (.castIntToNat (.ref .int [2] "offs")) s7
      let m ← evalOp (.ref .bool [2] "mask") s7
      some (Tile.mk (dtype := .bf16) (shape := [2]) fun i =>
        if m.data i then s7.readMemValue .bf16 rhs_ptr (offs.data i) else BlockState.defaultCarrier .bf16)) = _
    rw [hOffsNat7, evalOp_ref, hMask7]; simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩
    interval_cases val
    · exact hrm rhs_ptr 0 b0 hR hr0
    · exact hrm rhs_ptr 1 b1 hR hr1
  let tSum : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some (a0 + b0) else some (a1 + b1)⟩
  have hsum : evalOp (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs")) s8 = some tSum := by
    have hl8 : s8.regs .bf16 [2] "lhs" = some tLhs := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
    have hr8 : s8.regs .bf16 [2] "rhs" = some tRhs := BlockState.setReg_same ..
    rw [evalOp_add, evalOp_ref, hl8, evalOp_ref, hr8]; simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩; interval_cases val <;> rfl
  let s9 := (s8.writeMemTyped .bf16 out_ptr 0 (some (a0 + b0))).writeMemTyped .bf16 out_ptr 1 (some (a1 + b1))
  have hAllIdx2 : TileShape.allIndices [2] = [(⟨0, by decide⟩, ()), (⟨1, by decide⟩, ())] := rfl
  have hstore : stepStmt (.store .bf16 [2]
      (.region (.cast out_ptr) (.castIntToNat (.ref .int [2] "offs")))
      (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs"))
      (.mask (.ref .bool [2] "mask"))) s8 = some s9 := by
    unfold stepStmt
    rw [hsum, evalOp_ref, hMask8]
    simp only [Option.map_some, Option.bind_some]
    rw [hOffsNat8]
    simp only [Option.bind_some, hAllIdx2, List.foldl_cons, List.foldl_nil, tMask, tSum]
    rfl
  have ha3 : evalOp (.castNatToInt (.ref .nat [] "pid")) s3 = some (Tile.scalar (0 : Int)) := by
    change (evalOp (.ref .nat [] "pid") s3).bind (fun va => some ⟨fun i => Int.ofNat (va.data i)⟩) = _
    have hp3 : s3.regs .nat [] "pid" = some (Tile.scalar (0 : Nat)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    rw [evalOp_ref, hp3]; rfl
  have hb3 : evalOp (.ref .int [] "n_blocks") s3 = some (Tile.scalar (1 : Int)) := by
    rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
  have hc3 : evalOp (.ref .nat [] "num_pid") s3 = some (Tile.scalar (1 : Nat)) := by
    rw [evalOp_ref]; exact BlockState.setReg_same ..
  let loopBody := match stmts lhs_ptr rhs_ptr out_ptr 2 with
    | [_, _, _, .forRangeInt _ _ _ _ b] => b | _ => []
  have hbody : stepStmts loopBody s4 = some s9 := by
    dsimp [loopBody, stmts, addContinuous, ComputeKernel.body]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hoffs)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hmask)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hlhs)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hrhs)]
    rw [stepStmts.cons_some hstore, stepStmts.nil]
  have hloop : stepStmt (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") loopBody) s3 = some s9 := by
    rw [stepForRangeIntAux.forRangeInt_unfold, ha3, hb3, hc3]
    dsimp only [Option.bind_some, Tile.scalar]
    rw [stepForRangeIntAux]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
    change (match stepStmts loopBody s4 with | some s' => _ | none => none) = some s9
    rw [hbody]
    rw [stepForRangeIntAux]; simp
  have hrunStmts : stepStmts (stmts lhs_ptr rhs_ptr out_ptr 2) s0 = some s9 := by
    dsimp [stmts, addContinuous, ComputeKernel.body]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hpid0)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hnb)]
    rw [stepStmts.cons_some (stepStmt_assign_eq_some hnp)]
    rw [stepStmts.cons_some hloop, stepStmts.nil]
  have hAccess2 : ∀ (reg : RegionName) (st : BlockState),
      evalOp (.castIntToNat (.ref .int [2] "offs")) st = some ⟨fun i => i.1.val⟩ →
      st.regs .bool [2] "mask" = some tMask →
      accessCells (d := .bf16) (.region (.cast reg) (.castIntToNat (.ref .int [2] "offs"))) st
        (MaskOpt.Active (d := .bf16) (.mask (.ref .bool [2] "mask")) st) = {(reg, 0), (reg, 1)} := by
    intro reg st hoff hmk
    ext ⟨r, o⟩
    simp only [accessCells, hoff, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq,
      MaskOpt.Active, evalOp_ref, hmk, tMask, Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨⟨v, hlt⟩, ⟨⟩⟩, _, rfl, rfl⟩
      interval_cases v <;> simp
    · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
      · exact ⟨(⟨0, by decide⟩, ()), trivial, rfl, rfl⟩
      · exact ⟨(⟨1, by decide⟩, ()), trivial, rfl, rfl⟩
  have hfoot : stmtsFoot (stmts lhs_ptr rhs_ptr out_ptr 2) s0 =
      ({(lhs_ptr, 0), (lhs_ptr, 1), (rhs_ptr, 0), (rhs_ptr, 1)},
       {(out_ptr, 0), (out_ptr, 1)}) := by
    have hAccL := hAccess2 lhs_ptr s6 hOffsNat6 hMask6
    have hAccR := hAccess2 rhs_ptr s7 hOffsNat7 hMask7
    have hAccO := hAccess2 out_ptr s8 hOffsNat8 hMask8
    have hLoopFoot : rangeIntFoot "n" 0 1 1 loopBody s3 =
        ({(lhs_ptr, 0), (lhs_ptr, 1), (rhs_ptr, 0), (rhs_ptr, 1)},
         {(out_ptr, 0), (out_ptr, 1)}) := by
      rw [rangeIntFoot]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
      change Foot.seq (stmtsFoot loopBody s4)
        (match stepStmts loopBody s4 with | some s' => rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 loopBody s' | none => (∅, ∅)) = _
      rw [hbody]
      have hdone : rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 loopBody s9 = (∅, ∅) := by
        rw [rangeIntFoot]; simp
      rw [hdone]
      dsimp [loopBody, stmts, addContinuous, ComputeKernel.body]
      simp only [stmtsFoot, stmtFoot, Foot.seq, opReads, memReads, maskReads,
        stepStmt_assign_eq_some hoffs, stepStmt_assign_eq_some hmask,
        stepStmt_assign_eq_some hlhs, stepStmt_assign_eq_some hrhs, hstore,
        hAccL, hAccR, hAccO, Set.empty_union, Set.union_empty]
      rfl
    dsimp [stmts, addContinuous, ComputeKernel.body]
    simp only [stmtsFoot, stmtFoot, Foot.seq, opReads,
      stepStmt_assign_eq_some hpid0, stepStmt_assign_eq_some hnb, stepStmt_assign_eq_some hnp,
      ha3, hb3, hc3, Tile.scalar, hLoopFoot, hloop, Set.empty_union, Set.union_empty]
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
      · exact Or.inl (hAddr lhs_ptr 0 hL)
      · exact Or.inr (Or.inl (hAddr lhs_ptr 1 hL))
      · exact Or.inr (Or.inr (Or.inl (hAddr rhs_ptr 0 hR)))
      · exact Or.inr (Or.inr (Or.inr (hAddr rhs_ptr 1 hR)))
    · rintro (rfl | rfl | rfl | rfl)
      · exact ⟨(lhs_ptr, 0), Or.inl rfl, hAddr lhs_ptr 0 hL⟩
      · exact ⟨(lhs_ptr, 1), Or.inr (Or.inl rfl), hAddr lhs_ptr 1 hL⟩
      · exact ⟨(rhs_ptr, 0), Or.inr (Or.inr (Or.inl rfl)), hAddr rhs_ptr 0 hR⟩
      · exact ⟨(rhs_ptr, 1), Or.inr (Or.inr (Or.inr rfl)), hAddr rhs_ptr 1 hR⟩
  have hwrites : (segment c lhs_ptr rhs_ptr out_ptr 2).writes σ =
      {⟨.global c.rank, out_ptr, 0⟩, ⟨.global c.rank, out_ptr, 1⟩} := by
    ext p; simp only [segment, Segment.ofStmts, show σ.view (.cta c) = s0 from rfl, hfoot,
      Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨q, rfl | rfl, rfl⟩
      · exact Or.inl (hAddr out_ptr 0 hO)
      · exact Or.inr (hAddr out_ptr 1 hO)
    · rintro (rfl | rfl)
      · exact ⟨(out_ptr, 0), Or.inl rfl, hAddr out_ptr 0 hO⟩
      · exact ⟨(out_ptr, 1), Or.inr rfl, hAddr out_ptr 1 hO⟩
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have hset := DistState.cell_setSubView_of_visible σ (a := .cta c) (c := c) rfl s9
      (ViewName.address (.cta c) out_ptr 0) (ViewName.visible_address (.cta c) out_ptr 0)
    rw [DistState.setView_eq_setSubView, ← hAddr out_ptr 0 hO, hset, ViewName.name_address]
    simp [s9, BlockState.writeMemTyped, BlockState.writeMem]
  · have hset := DistState.cell_setSubView_of_visible σ (a := .cta c) (c := c) rfl s9
      (ViewName.address (.cta c) out_ptr 1) (ViewName.visible_address (.cta c) out_ptr 1)
    rw [DistState.setView_eq_setSubView, ← hAddr out_ptr 1 hO, hset, ViewName.name_address]
    simp [s9, BlockState.writeMemTyped, BlockState.writeMem]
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
