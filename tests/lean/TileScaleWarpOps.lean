import VeriTile.TileLang.Scale.WarpOps
import bench.tilelang.deepep_v1.intranode.References
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! #2804 F6. Warp operations on the DeepEP sites. The statements are taken from the quoted
references, not retyped: `T.shuffle_elect` at K25 `DD:311`, K26 `DD:653`/`DD:739` and K28
`DC:174`/`DC:217`; `T.tvm_warp_shuffle` at K25 `DD:440`/`DD:442`, K26 `DD:682`/`DD:684`,
K27 `DC:62` and K28 `DC:297`. -/
namespace TileScaleWarpOpsTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def k25 := kernelBody VeriTile.Bench.References.NcAdmission.k25Original
private def k26 := kernelBody VeriTile.Bench.References.NcAdmission.k26Original
private def k27 := kernelBody VeriTile.Bench.References.CachedNotifyCombine.program
private def k28 := kernelBody VeriTile.Bench.References.NcAdmission.k28Original

private def elect (n : Nat) : Value := .call `T.shuffle_elect [.pos (.integer n)]

/-- The first branch, at any depth, whose condition satisfies `p`. -/
private partial def findIf (p : Value → Bool) : List Statement → Option Statement
  | [] => none
  | s :: ss =>
    let inner := match s with
      | .branch c' y n => if p c' then some s else (findIf p y).orElse fun _ => findIf p n
      | .loop _ _ _ b | .role _ b | .whileLoop _ b | .kernel _ _ b => findIf p b
      | _ => none
    inner.orElse fun _ => findIf p ss

private def findBranch (c : Value) : List Statement → Option Statement := findIf (· == c)

private def calls (c : Name) : Value → Bool
  | .call c' _ => c' == c
  | _ => Bool.false

private def hasShuffle (b : List Statement) : Bool := Macro.anyNestedList (fun
  | .assign _ v => calls `T.tvm_warp_shuffle v
  | _ => Bool.false) b

/-- The elected threads of a 768-thread block (DeepEP `dispatch` and `combine`). -/
private def electedOf (ℓ : Nat) (s : Option Statement) : List Nat :=
  (List.range 768).filter fun t => match s with
    | some (.branch c _ _) => match WarpOps.lowerV ℓ [768, 1, 1] t c with
      | .ok (.boolean b) => b
      | _ => Bool.false
    | _ => Bool.false

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

/-! ## `T.shuffle_elect`: positive, on the quoted sites -/

-- K26 `DD:653` `if T.shuffle_elect(96):` (tail store) is in the quoted body. With lane 0
-- elected, threads 0, 96, …, 672 take it: one leader per three warps.
#guard (findBranch (elect 96) k26).isSome
#guard electedOf 0 (findBranch (elect 96) k26) = (List.range 8).map (· * 96)
-- With another elected lane, the leaders move by that offset only.
#guard electedOf 5 (findBranch (elect 96) k26) = (List.range 8).map (· * 96 + 5)
-- K28 `DC:174` `if T.shuffle_elect(32):`: one leader per warp.
#guard electedOf 0 (findBranch (elect 32) k28) = (List.range 24).map (· * 32)
-- K25 `DD:311`: the condition `send_warp_id_in_rank == 0 and T.shuffle_elect(32)` keeps its
-- first operand and has its call replaced.
private def dd311 := findIf (fun | .binary .and _ c => c == elect 32 | _ => Bool.false) k25
#guard match dd311 with
  | some (.branch (.binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0)) _) _ _) => Bool.true
  | _ => Bool.false
#guard match dd311 with
  | some s => match WarpOps.lowerS 0 [768, 1, 1] 64 s, WarpOps.lowerS 0 [768, 1, 1] 65 s with
    | .ok (.branch (.binary .and _ (.boolean Bool.true)) _ _),
      .ok (.branch (.binary .and _ (.boolean Bool.false)) _ _) => Bool.true
    | _, _ => Bool.false
  | none => Bool.false

/-! ## Refusals -/

-- K25 `DD:440`, K26 `DD:682`, K27 `DC:62`, K28 `DC:297`: every body with a warp shuffle is
-- refused by name, at every thread.
#guard [k25, k26, k27, k28].all hasShuffle
#guard [k25, k26, k27, k28].all fun b =>
  (List.range 768).all fun t => errorOf (WarpOps.lowerL 0 [768, 1, 1] t b) == WarpOps.shuffleRefusal
-- An extent below the warp width, a symbolic extent and a 2D block are refused.
#guard errorOf (WarpOps.lowerV 0 [768, 1, 1] 0 (elect 16)) ==
  "shuffle_elect thread extent below the warp width"
#guard errorOf (WarpOps.lowerV 0 [768, 1, 1] 0 (.call `T.shuffle_elect [.pos (.ident `n)])) ==
  "shuffle_elect needs a literal thread extent"
#guard errorOf (WarpOps.lowerV 0 [32, 2, 1] 0 (elect 32)) ==
  "shuffle_elect needs a one-dimensional thread block"
-- The block-wide form elects one thread of warp 0.
#guard (List.range 768).filter (fun t => WarpOps.elected 0 0 t) = [0]

/-- A refused body starts no participant. -/
example (ℓ : Nat) (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (a : ScaleArgs) (h : threads a.threadAgent = some a) :
    (WarpOps.threadLaunch ℓ env σ threads
      [.assign (.variable `x) (.call `T.tvm_warp_shuffle [.pos (.integer 0)])] [] none).start
        a.threadAgent = some (.error WarpOps.shuffleRefusal) :=
  WarpOps.threadLaunch_refused h (by
    simp [WarpOps.lowerL, WarpOps.lowerS, WarpOps.lowerP, WarpOps.lowerV_shuffle (c := `T.tvm_warp_shuffle)
      (by rfl), bind, Except.bind])

/-! ## Symbolic statements -/

example {n ℓ t : Nat} (hn : 32 ∣ n) (h0 : 0 < n) (hℓ : ℓ < 32) :
    WarpOps.elected n ℓ t = Bool.true ↔ t % n = ℓ := WarpOps.elected_iff hn h0 hℓ

#print axioms WarpOps.elected_iff
#print axioms WarpOps.elected_zero_iff
#print axioms WarpOps.lowerV_elect
#print axioms WarpOps.lowerV_shuffle
#print axioms WarpOps.threadLaunch_program
#print axioms WarpOps.threadLaunch_start
#print axioms WarpOps.threadLaunch_refused

end TileScaleWarpOpsTests
