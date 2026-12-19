import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExtract
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRows
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec

/-! # D2:125–133, execution of the indexed row-end loop (#1530), UNSIGNED

Cut at the inner loop in `AlignedExtract.alignedLoopBody`. In batch zero with
one tile per row, the branch at every k selects an indexed shuffle on every
lane of warp zero. We check the compiled registers and the dynamic shuffle
key before using the explicit i32 value premise. This is a cursor fragment.
The phase-two input, loop bounds and entry step are hypotheses. No claim
about reaching this point, memory effects, or machine arithmetic overflow. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedExec
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open OffsetLayout ScanBridge ScanExtract ScanExec AlignedExtract AlignedRows

open private visitNodes visitNode visitSite visitIterations lowerSite lowerExtra lowerWarpPremise
  Prefix.run stepPrefixCode iterationBindings intBindings writeCode intOrNatResult
  operandName CallSite.operandType readOperand operandValue natReg intReg Advance Advance.more
  from VeriTile.Dist.Frontend.TritonDist.Segments

abbrev Storage := List (RegionName × SignalStorage)
def site (b : Bool) := (scanLayout b).siteBase + 38
def ctrl (b : Bool) := (scanLayout b).ctrl ++ "_1_3_0_9_0_8"
def reg (b : Bool) (r : String) := (scanLayout b).proc ++ r

/-- Warp zero in the 32-warp host configuration. -/
def args (cta : Cta) (numRanks : Nat) (o : WarpPremiseOracle) (l : Fin 32) : LaunchArgs where
  agent := .thread cta 0 l.val
  numRanks := numRanks
  symmetric := fun _ => Bool.true
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false
  threadCount := 1024
  warpPremise := some o

/-- Indexed lowering reads the three typed operands and consults the oracle
at the actual site, lane and warp step. -/
theorem lowerSite_index {cta : Cta} {numRanks : Nat} {o : WarpPremiseOracle}
    {l : Fin 32} {pc : Cursor} {state : BlockState} {id : Nat} {st : Storage}
    {m : Tile .int []} {v src : Tile .int []}
    (hm : state.regs .int [] (siteReg id "_arg0") = some m)
    (hv : state.regs .int [] (siteReg id "_arg1") = some v)
    (hs : state.regs .int [] (siteReg id "_arg2") = some src) :
    lowerSite (args cta numRanks o l) pc state (mkIndexSite id st) =
      some ({ pc with warpStep := pc.warpStep + 1 },
        [writeCode (.assign .int [] (siteReg id "_result")
          (.constInt (o.shuffle .index id l.val pc.warpStep)))]) := by
  have ht : l.val < 1024 := by omega
  have hne01 : siteReg id "_arg0" ≠ siteReg id "_arg1" := by simp [siteReg]
  have hne02 : siteReg id "_arg0" ≠ siteReg id "_arg2" := by simp [siteReg]
  have hne12 : siteReg id "_arg1" ≠ siteReg id "_arg2" := by simp [siteReg]
  simp [lowerSite, lowerExtra, mkIndexSite, mkShflUpSite, args, LanguageExtra.Call.lower,
    operandValue, CallSite.operandType, operandName_mkArgSyntax,
    hne01, hne02, hne12, readOperand, hm, hv, hs,
    TileShape.allIndices, discard, Functor.mapConst, Option.map, lowerWarpPremise, ht, intOrNatResult]

private theorem reg_eq {b : Bool} {r s : String} : reg b r = reg b s ↔ r = s := by
  simp [reg]

private theorem reg_ctrl (b : Bool) (r s : String) : reg b r ≠ ctrl b ++ s := by
  intro e
  have := congrArg String.toList e
  cases b <;> simp [reg, ctrl, scanLayout, String.toList_append] at this

private theorem reg_site (b : Bool) (r s : String) : reg b r ≠ siteReg (site b) s := by
  intro e
  have := congrArg String.toList e
  cases b <;> simp [reg, siteReg, scanLayout, String.toList_append] at this

attribute [local simp] reg_eq reg_ctrl reg_site

structure Live (b : Bool) (l : Fin 32) (v : Int) (s : BlockState) : Prop where
  batch : s.regs .int [] (reg b "i") = some (Tile.scalar (0 : Int))
  tiles : s.regs .int [] (reg b "num_tiles_per_row") = some (Tile.scalar (1 : Int))
  lane : s.regs .nat [] (reg b "lane_id") = some (Tile.scalar l.val)
  val : s.regs .int [] (reg b "prefix_inclusive") = some (Tile.scalar v)

structure Entry (b : Bool) (l : Fin 32) (v : Int) (s : BlockState) : Prop extends Live b l v s where
  start : s.regs .int [] (ctrl b ++ "_start") = some (Tile.scalar (0 : Int))
  stop : s.regs .int [] (ctrl b ++ "_stop") = some (Tile.scalar (32 : Int))
  stride : s.regs .nat [] (ctrl b ++ "_step") = some (Tile.scalar 1)

/- Split the compiled node at its code boundaries. The loop theorem folds
these back by definitional equality against the existing extraction. -/
def bindK (b : Bool) (k : Nat) : Stmt := .assign .int [] (reg b "k") (.constInt k)

def testCode (b : Bool) : List Stmt :=
  [.assign .int [] (reg b "g_tile_id")
      (.add .int .nil (.mul .int .nil (.ref .int [] (reg b "i")) (.castNatToInt (.constNat 32)))
        (.ref .int [] (reg b "k"))),
   .assign .bool [] (ctrl b ++ "_0_1_condition")
      (.eq .int .nil (remOp (.add .int .nil (.ref .int [] (reg b "g_tile_id")) (.constInt 1))
        (.ref .int [] (reg b "num_tiles_per_row"))) (.constInt 0))]

def inputs (b : Bool) : List Stmt :=
  [.assign .int [] (siteReg (site b) "_arg0") (.constInt 4294967295),
   .assign .int [] (siteReg (site b) "_arg1") (.ref .int [] (reg b "prefix_inclusive")),
   .assign .int [] (siteReg (site b) "_arg2") (.ref .int [] (reg b "k"))]

def adjust (b : Bool) (A : Nat) : List Stmt :=
  let x : Op .int [] := .ref .int [] (reg b "row_end_sum")
  let y : Op .int [] := .ref .int [] (reg b "aligned_val")
  let a : Op .int [] := .castNatToInt (.constNat A)
  [.assign .int [] (reg b "row_end_sum") (.ref .int [] (siteReg (site b) "_result")),
   .assign .int [] (reg b "aligned_val") (.mul .int .nil
     (quotOp (.sub .int .nil (.add .int .nil x a) (.constInt 1)) a) a),
   .assign .int [] (reg b "aligned_val") (.where (.gt .int .nil y a) y a),
   .assign .int [] (reg b "delta") (.sub .int .nil y x),
   .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] (reg b "lane_id")))
      (.ref .int [] (reg b "k")))
     [.assign .int [] (reg b "prefix_inclusive") (.add .int .nil
       (.ref .int [] (reg b "prefix_inclusive")) (.ref .int [] (reg b "delta")))]]

def body (b : Bool) (A : Nat) (st : Storage) : List Node :=
  [.code (testCode b), .branch (ctrl b ++ "_0_1_condition")
      [.code (inputs b), .site (mkIndexSite (site b) st), .code (adjust b A)] []]


/-- Register facts at the actual taken site, before consulting A16. -/
structure Prepared (b : Bool) (k l : Fin 32) (v : Int) (s : BlockState) : Prop
    extends Live b l v s where
  index : s.regs .int [] (reg b "k") = some (Tile.scalar (k.val : Int))
  mask : s.regs .int [] (siteReg (site b) "_arg0") =
    some (Tile.scalar (4294967295 : Int))
  data : s.regs .int [] (siteReg (site b) "_arg1") = some (Tile.scalar v)
  src : s.regs .int [] (siteReg (site b) "_arg2") = some (Tile.scalar (k.val : Int))

set_option maxHeartbeats 1600000 in
theorem prepare_index {b : Bool} {k l : Fin 32} {v : Int} {ev : Prefix}
    (h : Live b l v ev.state) :
    ∃ bound tested ready : Prefix,
      Prefix.run ev [bindK b k.val] = some bound ∧
      Prefix.run bound (testCode b) = some tested ∧
      tested.state.regs .bool [] (ctrl b ++ "_0_1_condition") = some (Tile.scalar Bool.true) ∧
      Prefix.run tested (inputs b) = some ready ∧ Prepared b k l v ready.state := by
  let s0 := ev.state.setReg (reg b "k") .int [] (Tile.scalar (k.val : Int))
  let bound : Prefix := ⟨s0, ev.code ++ [bindK b k.val]⟩
  let s1 := s0.setReg (reg b "g_tile_id") .int [] (Tile.scalar (k.val : Int))
  let s2 := s1.setReg (ctrl b ++ "_0_1_condition") .bool [] (Tile.scalar Bool.true)
  let tested : Prefix := ⟨s2, bound.code ++ testCode b⟩
  let s3 := s2.setReg (siteReg (site b) "_arg0") .int []
    (Tile.scalar (4294967295 : Int))
  let s4 := s3.setReg (siteReg (site b) "_arg1") .int [] (Tile.scalar v)
  let s5 := s4.setReg (siteReg (site b) "_arg2") .int [] (Tile.scalar (k.val : Int))
  refine ⟨bound, tested, ⟨s5, tested.code ++ inputs b⟩, ?_, ?_, ?_, ?_, ?_⟩
  · apply prefixRun_eq (by rfl)
    unfold bindK
    rw [stepPrefixCode_assign (v := Tile.scalar (k.val : Int)) (by simp [evalOp])]
    rfl
  · apply prefixRun_eq (by rfl)
    unfold testCode
    change stepPrefixCode _ s0 = some s2
    rw [stepPrefixCode_assign (v := Tile.scalar (k.val : Int)) (by
      simp [s0, BlockState.setReg, h.batch, evalOp, Tile.bop, NumericDType.add,
        NumericDType.mul, -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s1 = some s2
    have hn : ¬ ((k.val : Int) + 1 < 0) := by omega
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      simp [s1, s0, BlockState.setReg, h.tiles, evalOp, remOp, quotOp, ComparableDType.ne,
        TileShape.allIndices, Broadcast.leftIndex, Broadcast.rightIndex, Tile.bop, Tile.cop,
        Tile.select, NumericDType.add, NumericDType.mul, NumericDType.sub, ComparableDType.eq,
        ComparableDType.lt, IntegralDType.floorDiv, -Tile.scalar_eta, Tile.scalar, hn])]
    rfl
  · simp [tested, s2, BlockState.setReg]
  · apply prefixRun_eq (by rfl)
    unfold inputs
    change stepPrefixCode _ s2 = some s5
    rw [stepPrefixCode_assign (v := Tile.scalar (4294967295 : Int)) (by simp [evalOp])]
    change stepPrefixCode _ s3 = some s5
    rw [stepPrefixCode_assign (v := Tile.scalar v)
      (by simp [s3, s2, s1, s0, BlockState.setReg, h.val])]
    change stepPrefixCode _ s4 = some s5
    rw [stepPrefixCode_assign (v := Tile.scalar (k.val : Int))
      (by simp [s4, s3, s2, s1, s0, BlockState.setReg])]
    rfl
  · have ha : siteReg (site b) "_arg0" ≠ siteReg (site b) "_arg1" := by simp [siteReg]
    have hb : siteReg (site b) "_arg0" ≠ siteReg (site b) "_arg2" := by simp [siteReg]
    have hc : siteReg (site b) "_arg1" ≠ siteReg (site b) "_arg2" := by simp [siteReg]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩ <;>
      simp [s5, s4, s3, s2, s1, s0, BlockState.setReg, h.batch, h.tiles, h.lane, h.val,
        ha, hb, hc]

/-- Execute the indexed node, keeping the data needed for the suffix update. -/
theorem visit_index {b : Bool} {k l : Fin 32} {v : Int} {ev : Prefix}
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (st : Storage) (pc : Cursor)
    (h : Prepared b k l v ev.state) :
    ∃ out : Prefix, visitNode (args cta n o l) (.site (mkIndexSite (site b) st)) ev pc =
        some (Advance.more out { pc with warpStep := pc.warpStep + 1 }) ∧
      Live b l v out.state ∧
      out.state.regs .int [] (reg b "k") = some (Tile.scalar (k.val : Int)) ∧
      out.state.regs .int [] (siteReg (site b) "_result") =
        some (Tile.scalar (o.shuffle .index (site b) l.val pc.warpStep)) := by
  let r := siteReg (site b) "_result"
  let x := o.shuffle .index (site b) l.val pc.warpStep
  let code := [Stmt.assign .int [] r (.constInt x)]
  let s := ev.state.setReg r .int [] (Tile.scalar x)
  have hr : Prefix.run ev code = some ⟨s, ev.code ++ code⟩ := by
    apply prefixRun_eq (by rfl)
    unfold code
    rw [stepPrefixCode_assign (v := Tile.scalar x) (by simp [evalOp])]
    rfl
  refine ⟨⟨s, ev.code ++ code⟩, ?_, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · dsimp [code, r, x] at hr ⊢
    simp [visitNode, visitSite, lowerSite_index h.mask h.data h.src, writeCode, hr]
  all_goals simp [s, r, x, BlockState.setReg, h.batch, h.tiles, h.lane, h.val, h.index]


set_option maxHeartbeats 1600000 in
theorem run_adjust {b : Bool} {k l : Fin 32} {A : Nat} {x v : Int} {ev : Prefix}
    (ha : 1 < A) (hx : 0 ≤ x) (h : Live b l v ev.state)
    (hk : ev.state.regs .int [] (reg b "k") = some (Tile.scalar (k.val : Int)))
    (hr : ev.state.regs .int [] (siteReg (site b) "_result") = some (Tile.scalar x)) :
    ∃ out : Prefix, Prefix.run ev (adjust b A) = some out ∧
      Live b l (if k.val ≤ l.val then v + (alignRowEnd A x - x) else v) out.state := by
  let y := ((x + (A : Int) - 1) / A) * A
  let d := alignRowEnd A x - x
  let s1 := ev.state.setReg (reg b "row_end_sum") .int [] (Tile.scalar x)
  let s2 := s1.setReg (reg b "aligned_val") .int [] (Tile.scalar y)
  let s3 := s2.setReg (reg b "aligned_val") .int [] (Tile.scalar (alignRowEnd A x))
  let s4 := s3.setReg (reg b "delta") .int [] (Tile.scalar d)
  let s5 := if k.val ≤ l.val then
      s4.setReg (reg b "prefix_inclusive") .int [] (Tile.scalar (v + d)) else s4
  refine ⟨⟨s5, ev.code ++ adjust b A⟩, ?_, ?_⟩
  · apply prefixRun_eq (by rfl)
    dsimp only [adjust]
    rw [stepPrefixCode_assign (v := Tile.scalar x) (by simp [hr])]
    change stepPrefixCode _ s1 = some s5
    have hn : ¬ (x + (A : Int) - 1 < 0) := by omega
    rw [stepPrefixCode_assign (v := Tile.scalar y) (by
      simp [s1, y, BlockState.setReg, evalOp, show A ≠ 0 by omega, quotOp, ComparableDType.ne,
        TileShape.allIndices, Broadcast.leftIndex, Broadcast.rightIndex, Tile.bop, Tile.cop, Tile.select,
        NumericDType.add, NumericDType.mul, NumericDType.sub, IntegralDType.floorDiv,
        ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, hn])]
    change stepPrefixCode _ s2 = some s5
    rw [stepPrefixCode_assign (v := Tile.scalar (alignRowEnd A x)) (by
      rw [show alignRowEnd A x = max y (A : Int) from rfl]
      by_cases hgt : (A : Int) < y
      · simp [s2, BlockState.setReg, evalOp, Tile.cop, Tile.select, ComparableDType.gt,
          -Tile.scalar_eta, Tile.scalar, hgt, max_eq_left (le_of_lt hgt)]
      · simp [s2, BlockState.setReg, evalOp, Tile.cop, Tile.select, ComparableDType.gt,
          -Tile.scalar_eta, Tile.scalar, hgt, max_eq_right (le_of_not_gt hgt)])]
    change stepPrefixCode _ s3 = some s5
    rw [stepPrefixCode_assign (v := Tile.scalar d) (by
      simp [d, s3, s2, s1, BlockState.setReg, Tile.bop, NumericDType.sub,
        -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s4 = some s5
    have hge : evalOp (.ge .int .nil (.castNatToInt (.ref .nat [] (reg b "lane_id")))
        (.ref .int [] (reg b "k"))) s4 = some (Tile.scalar (decide (k.val ≤ l.val))) := by
      simp [s4, s3, s2, s1, BlockState.setReg, h.lane, hk, evalOp, Tile.cop, ComparableDType.ge,
        -Tile.scalar_eta, Tile.scalar]
    rw [stepPrefixCode_ifThen_assign hge]
    have hadd : evalOp (.add .int .nil (.ref .int [] (reg b "prefix_inclusive"))
        (.ref .int [] (reg b "delta"))) s4 = some (Tile.scalar (v + d)) := by
      simp [s4, s3, s2, s1, BlockState.setReg, h.val, Tile.bop, NumericDType.add,
        -Tile.scalar_eta, Tile.scalar]
    by_cases hle : k.val ≤ l.val <;> simp [hle, hadd, s5, stepPrefixCode]
  · by_cases hle : k.val ≤ l.val <;>
      refine ⟨?_, ?_, ?_, ?_⟩ <;>
      simp [s5, s4, s3, s2, s1, d, BlockState.setReg, hle, h.batch, h.tiles, h.lane, h.val]

/-- One unrolled binding and body. The witness for the taken shuffle is
reachable through the test and input blocks from that same binding. -/
theorem visit_round {b : Bool} {k l : Fin 32} {A width : Nat} {x : Nat → Nat}
    {ev : Prefix} (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (st : Storage) (pc : Cursor)
    (ha : 1 < A) (valid : Valid A o (site b) pc.warpStep (initial width x) 32)
    (h : Live b l (rows A o (site b) pc.warpStep (initial width x) k.val l) ev.state) :
    ∃ bound out : Prefix,
      Prefix.run ev [bindK b k.val] = some bound ∧
      visitNodes (args cta n o l) (body b A st) bound
        { pc with warpStep := pc.warpStep + k.val } =
          some (Advance.more out { pc with warpStep := pc.warpStep + (k.val + 1) }) ∧
      Live b l (rows A o (site b) pc.warpStep (initial width x) (k.val + 1) l) out.state ∧
      ∃ tested ready : Prefix, Prefix.run bound (testCode b) = some tested ∧
        tested.state.regs .bool [] (ctrl b ++ "_0_1_condition") = some (Tile.scalar Bool.true) ∧
        Prefix.run tested (inputs b) = some ready ∧
        Prepared b k l (rows A o (site b) pc.warpStep (initial width x) k.val l) ready.state := by
  obtain ⟨bound, tested, ready, hb, ht, hc, hi, hp⟩ := prepare_index (k := k) h
  obtain ⟨mid, hm, hl, hk, hr⟩ :=
    visit_index cta n o st { pc with warpStep := pc.warpStep + k.val } hp
  have hx : 0 ≤ o.shuffle .index (site b) l.val (pc.warpStep + k.val) := by
    rw [valid.index k.val k.isLt (valid.range k.val k.isLt) l]
    change 0 ≤ rows A o (site b) pc.warpStep (initial width x) k.val k
    rw [rows_invariant ha valid k.val k.isLt.le k]
    simp only [lt_self_iff_false, if_false, initial, Route.exclScan, Nat.cast_add]
    omega
  obtain ⟨out, hu, ho⟩ := run_adjust (k := k) ha hx hl hk hr
  refine ⟨bound, out, hb, ?_, ?_, tested, ready, ht, hc, hi, hp⟩
  · have hs : visitNodes (args cta n o l) [.site (mkIndexSite (site b) st), .code (adjust b A)]
        ready { pc with warpStep := pc.warpStep + k.val } =
          some (Advance.more out { pc with warpStep := pc.warpStep + (k.val + 1) }) := by
      rw [visitNodes, hm]
      simp [visitNodes, visitNode, hu, Nat.add_assoc]
    have hs' : visitNodes (args cta n o l)
        [.code (inputs b), .site (mkIndexSite (site b) st), .code (adjust b A)] tested
        { pc with warpStep := pc.warpStep + k.val } =
          some (Advance.more out { pc with warpStep := pc.warpStep + (k.val + 1) }) := by
      rw [visitNodes, visitNode, hi]
      exact hs
    have hb' : visitNodes (args cta n o l)
        [.branch (ctrl b ++ "_0_1_condition")
          [.code (inputs b), .site (mkIndexSite (site b) st), .code (adjust b A)] []]
        tested { pc with warpStep := pc.warpStep + k.val } =
          some (Advance.more out { pc with warpStep := pc.warpStep + (k.val + 1) }) := by
      rw [visitNodes, visitNode, hc]
      simp [-Tile.scalar_eta, Tile.scalar, hs']
      rfl
    unfold body
    rw [visitNodes, visitNode, ht]
    exact hb'
  · rw [rows, dif_pos k.isLt]
    exact ho


theorem visit_tail {b : Bool} {l : Fin 32} {A width : Nat} {x : Nat → Nat}
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (st : Storage) (pc : Cursor)
    (ha : 1 < A) (valid : Valid A o (site b) pc.warpStep (initial width x) 32)
    (remaining k : Nat) (hcount : k + remaining = 32) (ev : Prefix)
    (h : Live b l (rows A o (site b) pc.warpStep (initial width x) k l) ev.state) :
    ∃ out : Prefix,
      visitIterations (visitNodes (args cta n o l) (body b A st)) (body b A st)
        ((List.range' k remaining).map (bindK b)) ev { pc with warpStep := pc.warpStep + k } =
          some (Advance.more out { pc with warpStep := pc.warpStep + 32 }) ∧
      Live b l (rows A o (site b) pc.warpStep (initial width x) 32 l) out.state := by
  induction remaining generalizing k ev with
  | zero =>
    have : k = 32 := by omega
    subst k
    exact ⟨ev, by simp [visitIterations], h⟩
  | succ m ih =>
    have hk : k < 32 := by omega
    obtain ⟨bound, next, hb, hv, hn, _⟩ :=
      visit_round (k := ⟨k, hk⟩) cta n o st pc ha valid h
    obtain ⟨out, hr, ho⟩ := ih (k + 1) (by omega) next hn
    refine ⟨out, ?_, ho⟩
    rw [List.range'_succ, List.map_cons, visitIterations, hb]
    simp only [Bind.bind, Option.bind_some, hv]
    exact hr

set_option maxRecDepth 4096 in
private theorem bindings {b : Bool} {l : Fin 32} {v : Int} {s : BlockState}
    (h : Entry b l v s) :
    iterationBindings s (reg b "k")
      (.intRange (ctrl b ++ "_start") (ctrl b ++ "_stop") (ctrl b ++ "_step")) =
      some ((List.range' 0 32).map (bindK b)) := by
  have he : intBindings (reg b "k") 0 32 1 = (List.range' 0 32).map (bindK b) := by rfl
  simp [iterationBindings, intReg, natReg, h.start, h.stop, h.stride,
    -Tile.scalar_eta, Tile.scalar, he]

/-- All 32 iterations of the inner compiled node run without a cut and
consume exactly 32 oracle steps, starting at the caller's cursor. -/
theorem visitNodes_rowEndLoop {b : Bool} {l : Fin 32} {A width : Nat} {x : Nat → Nat}
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (st : Storage) (pc : Cursor)
    (ha : 1 < A) (valid : Valid A o (site b) pc.warpStep (initial width x) 32)
    (ev : Prefix) (h : Entry b l (initial width x l) ev.state) :
    ∃ out : Prefix,
      visitNodes (args cta n o l) [rowEndLoop (scanLayout b) A 32 st] ev pc =
        some (Advance.more out { pc with warpStep := pc.warpStep + 32 }) ∧
      Live b l (rows A o (site b) pc.warpStep (initial width x) 32 l) out.state := by
  obtain ⟨out, hr, ho⟩ := visit_tail (l := l) cta n o st pc ha valid 32 0 rfl ev h.toLive
  refine ⟨out, ?_, ho⟩
  have he : rowEndLoop (scanLayout b) A 32 st =
      .loop (reg b "k") (.intRange (ctrl b ++ "_start") (ctrl b ++ "_stop") (ctrl b ++ "_step"))
        (body b A st) := rfl
  rw [he, visitNodes, visitNode, bindings h]
  simp only [Nat.add_zero] at hr
  simp only [Bind.bind, Option.bind_some, hr]
  rfl

/-- Collect the 32 actual exit values in warp zero. Reading these as
row ends, with mathematical local exclusive sums, gives the specified
offset on all receiver cells. Both static allocation bounds hold.
No stores, outer-loop steps or host observations are asserted here. -/
theorem executed_one_batch (p : Route) (input : Nat → Nat → Nat) (d : Nat)
    {b : Bool} {A : Nat} (o : WarpPremiseOracle) (st : Storage) (pc : Cursor)
    (ha : 1 < A) (hw : 16 ≤ p.M ∧ p.M ≤ 32) (hn : p.nsplits = 32 * p.M)
    (valid : Valid A o (site b) pc.warpStep (initial p.M (p.outSplits input d)) 32)
    (ev : Fin 32 → Prefix)
    (h : ∀ l, Entry b l (initial p.M (p.outSplits input d) l) (ev l).state) :
    outputFits 32 p.M ∧ partialFits 32 p.M ∧
    ∃ ends : WarpVec Int,
      (∀ l, ∃ out : Prefix,
        visitNodes (args ⟨d, [0]⟩ p.W o l) [rowEndLoop (scanLayout b) A 32 st] (ev l) pc =
          some (Advance.more out { pc with warpStep := pc.warpStep + 32 }) ∧
        out.state.regs .int [] (reg b "prefix_inclusive") = some (Tile.scalar (ends l))) ∧
      ∀ j < p.nsplits, offset ends p.M (p.outSplits input d) j =
        (p.localOffSpec A input d j : Int) := by
  obtain ⟨ho, hp, hoff⟩ := one_batch p input d ha hw valid
  refine ⟨ho, hp, rows A o (site b) pc.warpStep (initial p.M (p.outSplits input d)) 32,
    ?_, fun j hj => hoff j (hn ▸ hj)⟩
  intro l
  obtain ⟨out, hv, hl⟩ :=
    visitNodes_rowEndLoop ⟨d, [0]⟩ p.W o st pc ha valid (ev l) (h l)
  exact ⟨out, hv, hl.val⟩

#axiomsClean lowerSite_index
/--
info: Trust assumptions used by lowerSite_index:
  none
-/
#guard_msgs in
#print_trust_assumptions lowerSite_index

#axiomsClean reg_eq
/--
info: Trust assumptions used by reg_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_eq

#axiomsClean reg_ctrl
/--
info: Trust assumptions used by reg_ctrl:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_ctrl

#axiomsClean reg_site
/--
info: Trust assumptions used by reg_site:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_site

#axiomsClean prepare_index
/--
info: Trust assumptions used by prepare_index:
  none
-/
#guard_msgs in
#print_trust_assumptions prepare_index

#axiomsClean visit_index
/--
info: Trust assumptions used by visit_index:
  none
-/
#guard_msgs in
#print_trust_assumptions visit_index

#axiomsClean run_adjust
/--
info: Trust assumptions used by run_adjust:
  none
-/
#guard_msgs in
#print_trust_assumptions run_adjust

#axiomsClean visit_round
/--
info: Trust assumptions used by visit_round:
  none
-/
#guard_msgs in
#print_trust_assumptions visit_round

#axiomsClean visit_tail
/--
info: Trust assumptions used by visit_tail:
  none
-/
#guard_msgs in
#print_trust_assumptions visit_tail

#axiomsClean bindings
/--
info: Trust assumptions used by bindings:
  none
-/
#guard_msgs in
#print_trust_assumptions bindings

#axiomsClean visitNodes_rowEndLoop
/--
info: Trust assumptions used by visitNodes_rowEndLoop:
  none
-/
#guard_msgs in
#print_trust_assumptions visitNodes_rowEndLoop

#axiomsClean executed_one_batch
/--
info: Trust assumptions used by executed_one_batch:
  none
-/
#guard_msgs in
#print_trust_assumptions executed_one_batch

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedExec
