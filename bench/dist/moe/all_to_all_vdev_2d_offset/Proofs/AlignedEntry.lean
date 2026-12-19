import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExec

/-! D2 (#1530). Entry into the V1 aligned output scan after exchange.
Run the compiled prelude and the aligned branch's loop header. In the
one-batch geometry the body is entered exactly once at i = 0. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedEntry
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise (cdiv)
open ScanExtract ScanBridge ScanExec AlignedExtract
open AlignedExec (reg Storage)
open private visitWork visitNode visitNodes visitIterations visitSite
  lowerSite lowerExtra lowerWarpPremise Prefix.run stepPrefixCode
  iterationBindings intBindings writeCode scalarResult intOrNatResult
  threadCoord natReg intReg Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments

def args (cta : Cta) (numRanks : Nat) (o : WarpPremiseOracle) (t : Nat) : LaunchArgs where
  agent := .thread cta 0 t
  numRanks := numRanks
  symmetric := fun _ => Bool.true
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false
  threadCount := 1024
  warpPremise := some o

def bodyPC : Cursor := { work := [], wholeSimt := Bool.true, warpStep := 1 }

/-- Exact continuation placed on the work stack by the header, including
the empty iteration tail and both enclosing node tails. -/
def bodyWork (b : Bool) (loc psum : RegionName) (A : Nat) (storage : Storage) : List Work :=
  let body := alignedLoopBody (scanLayout b) loc psum A 32 storage
  [.code body, .iterations [] body, .code [], .code []]

/-- Live fields before the first statement of `alignedLoopBody`. The
prelude swaps the root dimensions when binding the scan procedure. -/
structure Ready (b : Bool) (width t : Nat) (outs : RegionName) (s : BlockState) : Prop where
  ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))
  guard : s.regs .bool [] ((scanLayout b).ctrl ++ "_condition") = some (Tile.scalar Bool.false)
  height : s.regs .int [] (reg b "M") = some (Tile.scalar 32)
  widthReg : s.regs .int [] (reg b "N") = some (Tile.scalar (width : Int))
  warp : s.regs .nat [] (reg b "warp_id") = some (Tile.scalar (t / 32))
  lane : s.regs .nat [] (reg b "lane_id") = some (Tile.scalar (t % 32))
  tiles : s.regs .int [] (reg b "num_tiles_per_row") = some (Tile.scalar 1)
  total : s.regs .int [] (reg b "total_tiles") = some (Tile.scalar 32)
  iters : s.regs .int [] (reg b "iters") = some (Tile.scalar 1)
  batch : s.regs .int [] (reg b "i") = some (Tile.scalar 0)
  target : s.regs .int [] (reg b "prefix_target") = some (Tile.scalar 0)

variable {cta : Cta} {n t width A : Nat} {o : WarpPremiseOracle} {b : Bool}
  {s : BlockState} {outs : RegionName}

private def pc0 : Cursor := { work := [], wholeSimt := Bool.true }

private theorem lower_param {state : BlockState} {id : Nat} {storage : Storage} {wide : Bool} :
    lowerSite (args cta n o t) pc0 state
      { id := id, call := .simtParam wide, operands := [],
        dest := some ⟨siteReg id "_result", .nat, []⟩, waitSource := none,
        operandTypes := [], sourceStorage := storage } =
      some (pc0, [writeCode (.assign .nat [] (siteReg id "_result")
        (.constNat (if wide then 1024 else t)))]) := by
  simp [lowerSite, args, pc0, scalarResult]

private theorem lower_tid {state : BlockState} {id : Nat} {storage : Storage} :
    lowerSite (args cta n o t) pc0 state
      { id := id, call := .extra (.tid .x), operands := [],
        dest := some ⟨siteReg id "_result", .nat, []⟩, waitSource := none,
        operandTypes := [], sourceStorage := storage } =
      some (pc0, [writeCode (.assign .nat [] (siteReg id "_result") (.constNat t))]) := by
  simp [lowerSite, lowerExtra, args, pc0, LanguageExtra.Call.lower, threadCoord, scalarResult]

private theorem lower_lane (ht : t < 1024)
    {state : BlockState} {id : Nat} {storage : Storage} :
    lowerSite (args cta n o t) pc0 state
      { id := id, call := .extra .laneid, operands := [],
        dest := some ⟨siteReg id "_result", .nat, []⟩, waitSource := none,
        operandTypes := [], sourceStorage := storage } =
      some (bodyPC, [writeCode (.assign .nat [] (siteReg id "_result")
        (.constNat (o.laneId id t 0)))]) := by
  have hnn : ¬ ((o.laneId id t 0 : Int) < 0) := Int.not_lt.mpr (Int.natCast_nonneg _)
  simp [lowerSite, lowerExtra, lowerWarpPremise, args, ht, pc0, bodyPC,
    LanguageExtra.Call.lower, hnn, intOrNatResult]

private theorem nat_write (ev : Prefix) (r : RegName) (v : Nat) :
    Prefix.run ev [.assign .nat [] r (.constNat v)] =
      some ⟨ev.state.setReg r .nat [] (Tile.scalar v), ev.code ++ [.assign .nat [] r (.constNat v)]⟩ :=
  prefixRun_eq rfl (by rw [stepPrefixCode_assign (v := Tile.scalar v) (by simp)]; rfl)

private theorem root_dim {v : Nat} {r : RegName}
    (input : s.regs .nat [] r = some (Tile.scalar v)) :
    evalOp (.castNatToInt (.ref .nat [] r)) s = some (Tile.scalar (v : Int)) := by
  simp [evalOp, input, -Tile.scalar_eta, Tile.scalar]

private structure PreludeRegs (b : Bool) (width t : Nat) (outs : RegionName)
    (s : BlockState) : Prop where
  ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))
  guard : s.regs .bool [] ((scanLayout b).ctrl ++ "_condition") = some (Tile.scalar Bool.false)
  height : s.regs .int [] (reg b "M") = some (Tile.scalar 32)
  widthReg : s.regs .int [] (reg b "N") = some (Tile.scalar (width : Int))
  warp : s.regs .nat [] (reg b "warp_id") = some (Tile.scalar (t / 32))
  lane : s.regs .nat [] (reg b "lane_id") = some (Tile.scalar (t % 32))
  target : s.regs .int [] (reg b "prefix_target") = some (Tile.scalar 0)

set_option maxHeartbeats 2400000 in
private theorem prelude (cta : Cta) (n : Nat) (storage : Storage)
    (ht : t < 1024) (ha : 1 < A)
    (lane : o.laneId ((scanLayout b).siteBase + 3) t 0 = t % 32)
    (hm : s.regs .nat [] "M" = some (Tile.scalar width))
    (hn : s.regs .nat [] "N" = some (Tile.scalar 32))
    (ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))) :
    ∃ ev : Prefix, PreludeRegs b width t outs ev.state ∧ ev.state.mem = s.mem ∧
      visitNodes (args cta n o t) (scanSpecPrelude (scanLayout b) A storage) ⟨s, []⟩ pc0 =
        some (Advance.more ev bodyPC) := by
  let L := scanLayout b
  let id := L.siteBase
  let s1 := (s.setReg (siteReg id "_result") .nat [] (Tile.scalar t)).setReg
    (L.proc ++ "lane") .nat [] (Tile.scalar t)
  let s2 := (((((s1.setReg (siteReg (id+1) "_result") .nat [] (Tile.scalar 1024)).setReg
    (L.proc ++ "width") .nat [] (Tile.scalar 1024)).setReg
    (L.proc ++ "M") .int [] (Tile.scalar 32)).setReg
    (L.proc ++ "N") .int [] (Tile.scalar (width : Int))).setReg
    (L.procNext ++ "nsplits") .int [] (Tile.scalar (32 * (width : Int))))
  let s3 := (s2.setReg (siteReg (id+2) "_result") .nat [] (Tile.scalar t)).setReg
    (L.procNext ++ "thread_idx") .nat [] (Tile.scalar t)
  let s4 := (((s3.setReg (siteReg (id+3) "_result") .nat [] (Tile.scalar (t%32))).setReg
    (L.proc ++ "lane_id") .nat [] (Tile.scalar (t%32))).setReg
    (L.proc ++ "warp_id") .nat [] (Tile.scalar (t/32))).setReg
    (L.proc ++ "prefix_target") .int [] (Tile.scalar 0)
  let done := s4.setReg (L.ctrl ++ "_condition") .bool [] (Tile.scalar Bool.false)
  have live : PreludeRegs b width t outs done := by
    cases b <;> constructor <;> first | rfl | exact ptr
  have c1 (code : List Stmt) :
      Prefix.run ⟨s.setReg (siteReg id "_result") .nat [] (Tile.scalar t), code⟩
        [.assign .nat [] (L.proc ++ "lane") (.ref .nat [] (siteReg id "_result"))] =
        some ⟨s1, code ++ [.assign .nat [] (L.proc ++ "lane") (.ref .nat [] (siteReg id "_result"))]⟩ :=
    prefixRun_eq rfl (by rw [stepPrefixCode_assign (v := Tile.scalar t)
      (by simp [BlockState.setReg])]; rfl)
  let code2 := [
    Stmt.assign .nat [] (L.proc ++ "width") (.ref .nat [] (siteReg (id+1) "_result")),
    .assign .int [] (L.proc ++ "M") (.castNatToInt (.ref .nat [] "N")),
    .assign .int [] (L.proc ++ "N") (.castNatToInt (.ref .nat [] "M")),
    .assign .int [] (L.procNext ++ "nsplits")
      (.mul .int .nil (.ref .int [] (L.proc ++ "M")) (.ref .int [] (L.proc ++ "N")))]
  have c2 (code : List Stmt) :
      Prefix.run ⟨s1.setReg (siteReg (id+1) "_result") .nat [] (Tile.scalar 1024), code⟩
        code2 = some ⟨s2, code ++ code2⟩ := by
    apply prefixRun_eq rfl
    dsimp only [code2]
    rw [stepPrefixCode_assign (v := Tile.scalar 1024) (by simp [BlockState.setReg])]
    rw [stepPrefixCode_assign (v := Tile.scalar (32 : Int)) (by
      apply root_dim (v := 32); cases b <;> exact hn)]
    rw [stepPrefixCode_assign (v := Tile.scalar (width : Int)) (by
      apply root_dim (v := width); cases b <;> exact hm)]
    rw [stepPrefixCode_assign (v := Tile.scalar (32 * (width : Int))) (by
      have hM : L.proc ++ "M" ≠ L.proc ++ "N" := by cases b <;> decide
      simp [BlockState.setReg, hM, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar])]
    rfl
  have c3 (code : List Stmt) :
      Prefix.run ⟨s2.setReg (siteReg (id+2) "_result") .nat [] (Tile.scalar t), code⟩
        [.assign .nat [] (L.procNext ++ "thread_idx") (.ref .nat [] (siteReg (id+2) "_result"))] =
        some ⟨s3, code ++ [.assign .nat [] (L.procNext ++ "thread_idx")
          (.ref .nat [] (siteReg (id+2) "_result"))]⟩ :=
    prefixRun_eq rfl (by rw [stepPrefixCode_assign (v := Tile.scalar t)
      (by simp [BlockState.setReg])]; rfl)
  let code4 := [
    Stmt.assign .nat [] (L.proc ++ "lane_id") (.ref .nat [] (siteReg (id+3) "_result")),
    .assign .nat [] (L.proc ++ "warp_id")
      (.floorDiv .nat .nil (.ref .nat [] (L.procNext ++ "thread_idx"))
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
    .assign .int [] (L.proc ++ "prefix_target") cast0Int32Op,
    .assign .bool [] (L.ctrl ++ "_condition") (.le .nat .nil (.constNat A) (.constNat 1))]
  have c4 (code : List Stmt) :
      Prefix.run ⟨s3.setReg (siteReg (id+3) "_result") .nat [] (Tile.scalar (t%32)), code⟩ code4 =
        some ⟨done, code ++ code4⟩ := by
    apply prefixRun_eq rfl
    dsimp only [code4]
    rw [stepPrefixCode_assign (v := Tile.scalar (t%32)) (by simp [BlockState.setReg])]
    rw [stepPrefixCode_assign (v := Tile.scalar (t/32)) (by
      have h1 : L.procNext ++ "thread_idx" ≠ L.proc ++ "lane_id" := by cases b <;> decide
      have h2 : L.procNext ++ "thread_idx" ≠ siteReg (id+3) "_result" := by cases b <;> decide
      simp [evalOp, s3, BlockState.setReg, h1, h2, Tile.bop, IntegralDType.floorDiv,
        -Tile.scalar_eta, Tile.scalar])]
    rw [stepPrefixCode_assign (evalOp_cast0Int32Op _)]
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.false) (by
      simp [evalOp, Tile.cop, ComparableDType.le, -Tile.scalar_eta, Tile.scalar, not_le.mpr ha])]
    rfl
  suffices ∃ code, visitNodes (args cta n o t) (scanSpecPrelude L A storage) ⟨s, []⟩ pc0 =
      some (Advance.more ⟨done, code⟩ bodyPC) by
    obtain ⟨code, eq⟩ := this
    exact ⟨⟨done, code⟩, live, rfl, eq⟩
  dsimp only [code2, code4, id] at c1 c2 c3 c4
  have lan : o.laneId (L.siteBase + 3) t 0 = t % 32 := lane
  simp [scanSpecPrelude, visitNodes, visitNode, lower_param, lower_tid, lower_lane ht, lan, visitSite, writeCode,
    nat_write, c1, c2, c3, c4]

private def headerCode (b : Bool) : List Stmt :=
  let loopCtrl := (scanLayout b).ctrl ++ "_1_3"
  [.assign .int [] (reg b "num_tiles_per_row")
      (cdivIntOp (.ref .int [] (reg b "N")) 32),
   .assign .int [] (reg b "total_tiles")
      (.mul .int .nil (.ref .int [] (reg b "M")) (.ref .int [] (reg b "num_tiles_per_row"))),
   .assign .int [] (reg b "iters") (cdivIntOp (.ref .int [] (reg b "total_tiles")) 32),
   .assign .int [] (loopCtrl ++ "_start") (.constInt 0),
   .assign .int [] (loopCtrl ++ "_stop") (.ref .int [] (reg b "iters")),
   .assign .nat [] (loopCtrl ++ "_step") (.constNat 1)]

private def loopBounds (b : Bool) : LoopBounds :=
  let loopCtrl := (scanLayout b).ctrl ++ "_1_3"
  .intRange (loopCtrl ++ "_start") (loopCtrl ++ "_stop") (loopCtrl ++ "_step")

private def bindZero (b : Bool) : Stmt := .assign .int [] (reg b "i") (.constInt 0)

set_option maxHeartbeats 1600000 in
private theorem header {ev : Prefix} (hw : 16 ≤ width ∧ width ≤ 32)
    (live : PreludeRegs b width t outs ev.state) :
    ∃ mid out : Prefix,
      Prefix.run ev (headerCode b) = some mid ∧
      iterationBindings mid.state (reg b "i") (loopBounds b) = some [bindZero b] ∧
      Prefix.run mid [bindZero b] = some out ∧ Ready b width t outs out.state ∧
      out.state.mem = ev.state.mem := by
  let ctrl := (scanLayout b).ctrl ++ "_1_3"
  let done := (((((ev.state.setReg (reg b "num_tiles_per_row") .int [] (Tile.scalar 1)).setReg
    (reg b "total_tiles") .int [] (Tile.scalar 32)).setReg (reg b "iters") .int []
    (Tile.scalar 1)).setReg (ctrl ++ "_start") .int [] (Tile.scalar 0)).setReg
    (ctrl ++ "_stop") .int [] (Tile.scalar 1)).setReg (ctrl ++ "_step") .nat [] (Tile.scalar 1)
  let mid : Prefix := ⟨done, ev.code ++ headerCode b⟩
  let out : Prefix := ⟨done.setReg (reg b "i") .int [] (Tile.scalar 0), mid.code ++ [bindZero b]⟩
  refine ⟨mid, out, ?_, ?_, ?_, ?_, rfl⟩
  · apply prefixRun_eq rfl
    dsimp only [headerCode]
    have ceil : cdiv width 32 = 1 := by unfold cdiv; omega
    rw [stepPrefixCode_assign (v := Tile.scalar (1 : Int)) (by
      have result := evalOp_cdivIntOp (d := 32) (a := .ref .int [] (reg b "N"))
        (s := ev.state) (n := width) (by simp [live.widthReg]) (by decide)
      rw [ceil] at result
      exact result)]
    rw [stepPrefixCode_assign (v := Tile.scalar (32 : Int)) (by
      have ne : reg b "M" ≠ reg b "num_tiles_per_row" := by cases b <;> decide
      simp [BlockState.setReg, ne, live.height, Tile.bop, NumericDType.mul,
        -Tile.scalar_eta, Tile.scalar])]
    rw [stepPrefixCode_assign (evalOp_cdivIntOp (n := 32) (d := 32)
      (by simp [BlockState.setReg]) (by decide))]
    rw [stepPrefixCode_assign (v := Tile.scalar (0 : Int)) (by simp [evalOp])]
    rw [stepPrefixCode_assign (v := Tile.scalar (1 : Int)) (by
      have ne : reg b "iters" ≠ (scanLayout b).ctrl ++ "_1_3" ++ "_start" := by cases b <;> decide
      simp [BlockState.setReg, ne]
      rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar (1 : Nat)) (by simp)]
    rfl
  · cases b <;> rfl
  · exact prefixRun_eq rfl (by unfold bindZero; rw [stepPrefixCode_assign (v := Tile.scalar (0 : Int)) (by simp [evalOp])]; rfl)
  · cases b <;> exact ⟨live.ptr, live.guard, live.height, live.widthReg, live.warp, live.lane,
      rfl, rfl, rfl, rfl, live.target⟩

private theorem append_more (a : LaunchArgs) (xs ys : List Node) (ev u : Prefix) (pc k : Cursor)
    (more : visitNodes a xs ev pc = some (Advance.more u k)) :
    visitNodes a (xs ++ ys) ev pc = visitNodes a ys u k := by
  induction xs generalizing ev pc with
  | nil =>
    simp only [visitNodes, Option.some.injEq, Advance.more.injEq] at more
    obtain ⟨rfl, rfl⟩ := more
    rfl
  | cons x xs ih =>
    rw [visitNodes] at more
    rw [List.cons_append, visitNodes]
    cases hh : visitNode a x ev pc with
    | none => simp [hh] at more
    | some act =>
      cases act with
      | cut => simp [hh] at more
      | more ev' pc' => exact ih ev' pc' (by simpa [hh] using more)

private theorem enter_body {a : LaunchArgs} {ev mid out : Prefix} (body : List Node)
    (guard : ev.state.regs .bool [] ((scanLayout b).ctrl ++ "_condition") = some (Tile.scalar Bool.false))
    (runHeader : Prefix.run ev (headerCode b) = some mid)
    (bindings : iterationBindings mid.state (reg b "i") (loopBounds b) = some [bindZero b])
    (bind : Prefix.run mid [bindZero b] = some out) :
    visitWork a [.code [.branch ((scanLayout b).ctrl ++ "_condition") []
      [.code (headerCode b), .loop (reg b "i") (loopBounds b) body]]] ev bodyPC =
    visitWork a [.code body, .iterations [] body, .code [], .code []] out bodyPC := by
  cases hb : visitNodes a body out bodyPC with
  | none =>
    simp [visitWork, visitNodes, visitNode, guard, runHeader, bindings,
      visitIterations, bind, hb, -Tile.scalar_eta, Tile.scalar]
  | some op =>
    cases op <;> simp [visitWork, visitNodes, visitNode, guard, runHeader, bindings,
      visitIterations, bind, hb, -Tile.scalar_eta, Tile.scalar]

/-- After exchange, the real V1 scan cursor selects the aligned branch
and binds a single iteration. Its first cut, including failure and the
full continuation, is that of the loop body with these live registers.
No later memory action or synchronization is assumed to succeed. -/
theorem compiled_entry_mem (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E A : Nat)
    (rankInRow b : Bool) (cta : Cta) (n : Nat) (o : WarpPremiseOracle)
    (width t : Nat) (s : BlockState)
    (rank : cta.rank < n) (ht : t < 1024) (ha : 1 < A) (hw : 16 ≤ width ∧ width ≤ 32)
    (lane : o.laneId ((scanLayout b).siteBase + 3) t 0 = t % 32)
    (hm : s.regs .nat [] "M" = some (Tile.scalar width))
    (hn : s.regs .nat [] "N" = some (Tile.scalar 32))
    (ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))) :
    ∃ ev : Prefix, Ready b width t outs ev.state ∧ ev.state.mem = s.mem ∧
      Cursor.prepare { work := [.code (v1CompiledAlignedNodes payloadType prof ins outs loc psum
        sig recv send stride E A 32 rankInRow b)], wholeSimt := Bool.true } (args cta n o t) s =
      visitWork (args cta n o t) (bodyWork b loc psum A
        (v1SourceStorage payloadType prof ins outs loc psum sig recv send)) ev bodyPC := by
  let storage := v1SourceStorage payloadType prof ins outs loc psum sig recv send
  let body := alignedLoopBody (scanLayout b) loc psum A 32 storage
  obtain ⟨ev, live, ep, pre⟩ := prelude cta n storage ht ha lane hm hn ptr
  obtain ⟨mid, out, setup, bindings, bind, ready, hp⟩ := header hw live
  refine ⟨out, ready, hp.trans ep, ?_⟩
  rw [v1CompiledAlignedNodes_eq]
  let start : Cursor :=
    { work := [.code (alignedSpecNodes b loc psum A 32 storage)], wholeSimt := Bool.true }
  have enter : start.enter s = some s := rfl
  change Cursor.prepare start (args cta n o t) s = _
  have prep : Cursor.prepare start (args cta n o t) s =
      visitWork (args cta n o t) start.work ⟨s, []⟩ pc0 := by
    simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, rank, ht, enter]
    rfl
  rw [prep]
  dsimp only [start, alignedSpecNodes]
  rw [visitWork, append_more _ _ _ _ _ _ _ pre]
  exact enter_body (a := args cta n o t) body live.guard setup bindings bind


theorem compiled_entry (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E A : Nat)
    (rankInRow b : Bool) (cta : Cta) (n : Nat) (o : WarpPremiseOracle)
    (width t : Nat) (s : BlockState)
    (rank : cta.rank < n) (ht : t < 1024) (ha : 1 < A) (hw : 16 ≤ width ∧ width ≤ 32)
    (lane : o.laneId ((scanLayout b).siteBase + 3) t 0 = t % 32)
    (hm : s.regs .nat [] "M" = some (Tile.scalar width))
    (hn : s.regs .nat [] "N" = some (Tile.scalar 32))
    (ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))) :
    ∃ ev : Prefix, Ready b width t outs ev.state ∧
      Cursor.prepare { work := [.code (v1CompiledAlignedNodes payloadType prof ins outs loc psum
        sig recv send stride E A 32 rankInRow b)], wholeSimt := Bool.true } (args cta n o t) s =
      visitWork (args cta n o t) (bodyWork b loc psum A
        (v1SourceStorage payloadType prof ins outs loc psum sig recv send)) ev bodyPC := by
  obtain ⟨ev,ready,_,eq⟩ := compiled_entry_mem payloadType prof ins outs loc psum sig recv send
    stride E A rankInRow b cta n o width t s rank ht ha hw lane hm hn ptr
  exact ⟨ev,ready,eq⟩

#axiomsClean lower_param
/--
info: Trust assumptions used by lower_param:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_param

#axiomsClean lower_tid
/--
info: Trust assumptions used by lower_tid:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_tid

#axiomsClean lower_lane
/--
info: Trust assumptions used by lower_lane:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_lane

#axiomsClean nat_write
/--
info: Trust assumptions used by nat_write:
  none
-/
#guard_msgs in
#print_trust_assumptions nat_write

#axiomsClean root_dim
/--
info: Trust assumptions used by root_dim:
  none
-/
#guard_msgs in
#print_trust_assumptions root_dim

#axiomsClean prelude
/--
info: Trust assumptions used by prelude:
  none
-/
#guard_msgs in
#print_trust_assumptions prelude

#axiomsClean header
/--
info: Trust assumptions used by header:
  none
-/
#guard_msgs in
#print_trust_assumptions header

#axiomsClean append_more
/--
info: Trust assumptions used by append_more:
  none
-/
#guard_msgs in
#print_trust_assumptions append_more

#axiomsClean enter_body
/--
info: Trust assumptions used by enter_body:
  none
-/
#guard_msgs in
#print_trust_assumptions enter_body

#axiomsClean compiled_entry_mem
/--
info: Trust assumptions used by compiled_entry_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_entry_mem

#axiomsClean compiled_entry
/--
info: Trust assumptions used by compiled_entry:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_entry

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedEntry
