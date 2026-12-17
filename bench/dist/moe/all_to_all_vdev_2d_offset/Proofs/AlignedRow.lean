import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedWarp
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedShuffleMem

/-! #1530. From the resumed or masked load, execute the actual remainder
of the aligned first row scan through the possible partial-sum store cut.
Other lanes continue to the unchanged barrier work. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedRow
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanExtract ScanBridge ScanI32 ScanExec AlignedExtract AlignedEntry AlignedLoad
open AlignedExec (reg Storage)
open private visitWork visitNodes visitNode Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments

variable {b : Bool} {width n : Nat} {cta : Cta} {warp lane : Fin 32} {ev : Prefix}

private theorem append_more {xs : List Node} {ev mid : Prefix} {pc next : Cursor}
    {a : LaunchArgs} (run : visitNodes a xs ev pc = some (Advance.more mid next))
    (ys : List Node) : visitNodes a (xs ++ ys) ev pc = visitNodes a ys mid next := by
  induction xs generalizing ev pc with
  | nil =>
    simp only [visitNodes, Option.some.injEq, Advance.more.injEq] at run
    rw [run.1, run.2, List.nil_append]
  | cons x xs ih =>
    rw [visitNodes] at run
    rw [List.cons_append, visitNodes]
    obtain ⟨step,hit,last⟩ := Option.bind_eq_some_iff.mp run
    cases step with
    | more e k => rw [hit]; exact ih last
    | cut => simp at last

def total (x : WarpVec Int) (len : Nat) :=
  ∑ j ∈ Finset.range len, if h : j < 32 then x ⟨j, h⟩ else 0

theorem prefix_sum (x : WarpVec Int) (lane : Fin 32) :
    windowSumInt 5 x lane = total x lane.val + x lane := by
  have all : (Finset.range (lane.val + 1)).filter (fun j => lane.val - j < 2 ^ 5) =
      Finset.range (lane.val + 1) := by
    apply Finset.filter_true_of_mem
    intro j _
    omega
  rw [windowSumInt, all, Finset.sum_range_succ, dif_pos lane.isLt]
  rfl

def tailWork (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : List Work :=
  .code (afterRow b loc psum A st) :: (bodyWork b loc psum A st).tail

/-- The branch that stores supplies both the destination and value at
the cut. The other branch passes its updated register file to the next
source phase, without asserting success of that phase. -/
def Result (a : LaunchArgs) (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage)
    (width : Nat) (warp lane : Fin 32) (x : WarpVec Int)
    (mem : RegionName → Nat → MemCell) (r : Option CutResult) : Prop :=
  ∃ out : Prefix, out.state.mem = mem ∧ out.state.regs .int [] (reg b "prefix_target") =
      some (Tile.scalar (total x lane.val)) ∧
    RowRegs b width (warp.val * 32 + lane.val) out.state ∧
    (if lane.val + 1 = width then
      r = some ⟨out, some (storeSiteGroup (AlignedPartial.storeId b)
        (ViewName.address a.agent psum warp.val) (total x width),
        { AlignedPartial.pc with work := [.code [], .code []] ++ tailWork b loc psum A st })⟩
    else r = visitWork a (tailWork b loc psum A st) out AlignedPartial.pc)

theorem execute (rank : cta.rank < n) (pid : cta.pid.length = 1)
    (loc psum : RegionName) (A : Nat) (st : Storage) (o : WarpPremiseOracle)
    (lo : 16 ≤ width) (hi : width ≤ 32)
    (x : WarpVec Int) (nn : ∀ j, 0 ≤ x j) (lim : warpTotalInt x < (2 ^ 31 : Int))
    (oracle : ∀ j < 5, CudaShflUpWarpStepI32 warp.val
      ((scanLayout b).siteBase + 19 + 5 + j) (1+j) (2^j) (windowSumInt j x) o)
    (live : Live b width (warp.val * 32 + lane.val) (x lane) ev.state) :
    let a := args cta n o (warp.val * 32 + lane.val)
    Result a b loc psum A st width warp lane x ev.state.mem
      (visitWork a (shuffleWork b loc psum A st) ev bodyPC) := by
  intro a
  obtain ⟨mid, hit, ready⟩ := AlignedWarp.advance rank pid loc psum A st o lo hi x nn lim oracle live
  obtain ⟨out, mem, excl, regs, done⟩ := AlignedPartial.suffix ready cta n o loc psum A st
  have whole := append_more hit ((rowRest b loc psum A st).drop 2)
  rw [List.take_append_drop, done] at whole
  rw [prefix_sum, add_sub_cancel_right] at excl
  refine ⟨out, mem.trans (AlignedShuffleMem.preserved hit), excl, regs, ?_⟩
  unfold shuffleWork
  rw [visitWork]
  dsimp only [a]
  rw [whole]
  split
  · next last =>
      have eq : windowSumInt 5 x lane = total x width := by
        rw [← last, prefix_sum]
        unfold total
        rw [Finset.sum_range_succ, dif_pos lane.isLt]
      rw [eq]
      rfl
  · rfl

#axiomsClean append_more
/--
info: Trust assumptions used by append_more:
  none
-/
#guard_msgs in
#print_trust_assumptions append_more

#axiomsClean prefix_sum
/--
info: Trust assumptions used by prefix_sum:
  none
-/
#guard_msgs in
#print_trust_assumptions prefix_sum

#axiomsClean execute
/--
info: Trust assumptions used by execute:
  none
-/
#guard_msgs in
#print_trust_assumptions execute

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedRow
