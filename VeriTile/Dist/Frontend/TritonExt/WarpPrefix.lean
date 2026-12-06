-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/gemm_rs_threadblock_swizzle.py:43-51; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/language/extra/cuda/language_extra.py:492-504
-- Licence: MIT
-- Changes: transcribed to Lean; retain the imported helper source and validate its bounded doubling loop and lower it to five nested guards.
import VeriTile.Dist.Frontend.TritonDist.Syntax
import VeriTile.Triton.DSL.SourceProcedures
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases
import Mathlib.Data.Fintype.Basic

/-! The coordinator's #1097 decision admits only this bounded non-affine loop.
The proof is a fork-side relational reading of the actual Python while and
its bounded, guarded lowering (signed Stmt has no while). It is relational
over an arbitrary step: it does not interpret the shuffle, assume equal
lane contributions, or extend M7/#889. -/
namespace VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open Lean Elab Term Meta VeriTile.Triton VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist

/-- The source loop starts at 1, doubles i after a successful iteration,
and compares against a bound that never exceeds 32. Five nested guards
therefore suffice, independently of the values returned by the shuffle. -/
def unrollFuel : Nat := 5

/-- Abstract a single iteration by a relation on the complete remaining
state, including the trace. No determinism or value law for shuffles. -/
inductive LoopRun {α : Type} (bound : Int) (step : Nat → α → α → Prop) :
    Nat → α → α → Prop where
  | stop {i : Nat} {v : α} : ¬ (i : Int) < bound → LoopRun bound step i v v
  | next {i : Nat} {v w out : α} : (i : Int) < bound → step i v w →
      LoopRun bound step (i * 2) w out → LoopRun bound step i v out

/-- The compiler emits five nested conditionals (not eager evaluation of
both sides), each containing the original iteration with i's update. -/
inductive UnrollRun {α : Type} (bound : Int) (step : Nat → α → α → Prop) :
    Nat → Nat → α → α → Prop where
  | exhausted {i : Nat} {v : α} : UnrollRun bound step 0 i v v
  | stop {fuel i : Nat} {v : α} : ¬ (i : Int) < bound → UnrollRun bound step (fuel+1) i v v
  | next {fuel i : Nat} {v w out : α} : (i : Int) < bound → step i v w →
      UnrollRun bound step fuel (i * 2) w out →
      UnrollRun bound step (fuel+1) i v out

theorem exactFuel {α : Type} (bound : Int) (step : Nat → α → α → Prop)
    (fuel i : Nat) (v out : α) (fit : bound ≤ (i * 2^fuel : Nat)) :
    LoopRun bound step i v out ↔ UnrollRun bound step fuel i v out := by
  induction fuel generalizing i v out with
  | zero =>
    have stop : ¬ (i : Int) < bound := by simpa using not_lt.mpr fit
    constructor
    · intro h
      cases h with
      | stop _ => exact .exhausted
      | next guard _ _ => exact (stop guard).elim
    · intro h
      cases h
      exact .stop stop
  | succ fuel ih =>
    have fit' : bound ≤ ((i*2)*2^fuel : Nat) := by
      simpa only [Nat.pow_succ, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using fit
    constructor
    · intro h
      cases h with
      | stop h => exact .stop h
      | next guard one rest => exact .next guard one ((ih _ _ _ fit').mp rest)
    · intro h
      cases h with
      | stop h => exact .stop h
      | next guard one rest => exact .next guard one ((ih _ _ _ fit').mpr rest)

/-- This is the exact source bound min(len*2, 32), signed length permitted.
The relation abstracts every possible shuffle result and all effects;
twiceLen is the result of the original typed len * 2 expression. -/
theorem sourceLoop {α : Type} (twiceLen : Int) (step : Nat → α → α → Prop) (v out : α) :
    LoopRun (min twiceLen 32) step 1 v out ↔
      UnrollRun (min twiceLen 32) step unrollFuel 1 v out := by
  apply exactFuel
  norm_num [unrollFuel]

theorem counterFitsInt32 (k : Fin (unrollFuel + 1)) : (2^k.val : Nat) < 2^31 := by
  fin_cases k <;> decide

/-- Scalar interpretation of the existing derived signed conversion. -/
def signed64 (z : Int) : Int :=
  let bits := z % (2^64 : Int)
  if bits * 2 < 2^64 then bits else bits - 2^64

theorem signed64Identity (z : Int) (lo : -(2^63 : Int) ≤ z)
    (hi : z < (2^63 : Int)) : signed64 z = z := by
  norm_num [signed64] at *
  by_cases hz : 0 ≤ z
  · rw [Int.emod_eq_of_lt hz (by omega : z < 18446744073709551616)]
    simp [show z*2 < 18446744073709551616 by omega]
  · have hm : z % 18446744073709551616 = z + 18446744073709551616 := by
      have h := Int.emod_eq_of_lt (by omega : 0 ≤ z + 18446744073709551616)
        (by omega : z + 18446744073709551616 < 18446744073709551616)
      simpa [Int.add_emod] using h
    rw [hm]
    simp [show ¬ (z + 18446744073709551616) * 2 < 18446744073709551616 by omega]

theorem guardWidening (a b : Int) (alo : -(2^63 : Int) ≤ a) (ahi : a < 2^63)
    (blo : -(2^63 : Int) ≤ b) (bhi : b < 2^63) :
    (signed64 a < signed64 b ↔ a < b) ∧ (signed64 a ≥ signed64 b ↔ a ≥ b) := by
  rw [signed64Identity a alo ahi, signed64Identity b blo bhi]
  exact ⟨Iff.rfl, Iff.rfl⟩


private abbrev StmtSyntax := TSyntax `tritonStmt
private abbrev ExprSyntax := TSyntax `tritonExpr

private def parseBody (body : String) : TermElabM (Array StmtSyntax) := do
  let .ok parsed := Parser.runParserCategory (← getEnv) `term ("triton {\n" ++ body ++ "\n}")
    | throwError "cannot parse pinned warp prefix helper"
  let `(triton { $stmts:tritonStmt* }) := parsed | throwError "expected the complete prefix helper"
  return stmts

private def shape (stmts : Array StmtSyntax) : Option (StmtSyntax × ExprSyntax × Array StmtSyntax × ExprSyntax) := do
  let #[init, loop, ret] := stmts | none
  let `(tritonStmt| $i:ident = $one:num) := init | none
  guard (i.getId.eraseMacroScopes == `i && one.getNat == 1)
  let `(tritonStmt| while $cond:tritonExpr { $body:tritonStmt* }) := loop | none
  let `(tritonExpr| $index:ident < min($len:tritonExpr, $cap:tritonExpr)) := cond | none
  guard (index.getId.eraseMacroScopes == `i)
  let `(tritonExpr| $length:ident * $two:num) := len | none
  let `(tritonExpr| $limit:num) := cap | none
  guard (length.getId.eraseMacroScopes == `len && two.getNat == 2 && limit.getNat == 32)
  let #[shuffle, update, double] := body | none
  let `(tritonStmt| $val:ident = $rhs:tritonExpr) := shuffle | none
  guard (val.getId.eraseMacroScopes == `val && rhs.raw.isOfKind ``VeriTile.Dist.Frontend.TritonDist.pendingExtraExpr)
  let `(extraCallExpr| __shfl_up_sync_i32($m:tritonExpr, $v:tritonExpr, $a:tritonExpr)) :=
    (⟨rhs.raw[0]⟩ : TSyntax `extraCallExpr) | none
  let `(tritonExpr| $mask:num) := m | none
  let `(tritonExpr| $value:ident) := v | none
  let `(tritonExpr| $arg:ident) := a | none
  guard (mask.getNat == 0xffffffff && value.getId.eraseMacroScopes == `value && arg.getId.eraseMacroScopes == `i)
  let `(tritonStmt| if $lane:ident >= $threshold:ident { $addition:tritonStmt }) := update | none
  let `(tritonStmt| $dst:ident += $src:ident) := addition | none
  guard (lane.getId.eraseMacroScopes == `lane_id && threshold.getId.eraseMacroScopes == `i &&
    dst.getId.eraseMacroScopes == `value && src.getId.eraseMacroScopes == `val)
  let `(tritonStmt| $dst:ident = $prior:ident * $two:num) := double | none
  guard (dst.getId.eraseMacroScopes == `i && prior.getId.eraseMacroScopes == `i && two.getNat == 2)
  let `(tritonStmt| return $results:tritonExpr,*) := ret | none
  let #[res] := results.getElems | none
  let `(tritonExpr| $result:ident) := res | none
  guard (result.getId.eraseMacroScopes == `value)
  return (init,cond,body,res)

@[term_elab VeriTile.Triton.DSL.SourceProcedures.sourceParams]
def elaborateWarpSource : TermElab := fun stx expected => do
  let some target := expected | throwUnsupportedSyntax
  unless (← whnf target).isConstOf ``StatementJitFunction do throwUnsupportedSyntax
  let params := stx[2].getSepArgs.toList.map (·.getId.eraseMacroScopes)
  unless params == [`value,`lane_id,`len] && stx[6].getSepArgs.isEmpty && stx[8].getArgs.isEmpty do
    throwUnsupportedSyntax
  let .ok source := RawSourceText.normalize stx.getArgs.back!.getAtomVal | throwUnsupportedSyntax
  let stmts ← parseBody source
  unless (shape stmts).isSome do throwUnsupportedSyntax
  let parameters ← mkListLit (mkConst ``String) (params.map (mkStrLit ∘ Name.toString))
  let constexpr ← mkListLit (mkConst ``String) []
  ensureHasType expected (mkApp3 (mkConst ``StatementJitFunction.mk) parameters constexpr (mkStrLit source))

/-- Actual imported source, not a scan formula. -/
def warpPrefix : StatementJitFunction :=
  with_triton_params (value, lane_id, len) constexpr_args [] in triton {
    i = 1
    while i < min(len * 2, 32):
        val = __shfl_up_sync_i32(0xFFFFFFFF, value, i)
        if lane_id >= i:
            value += val
        i = i * 2

    return value
  }

def boundedBody (source : StatementJitFunction) : TermElabM (Array StmtSyntax × ExprSyntax) := do
  unless source.parameters == ["value", "lane_id", "len"] && source.constexpr.isEmpty do
    throwError "not the reviewed warp helper parameter list"
  let stmts ← parseBody source.source
  let some (init,cond,loop,res) := shape stmts | throwError "not the reviewed bounded warp loop"
  let `(tritonStmt| $i:ident = $one:num) := init | throwError "invalid counter initializer"
  -- Bare numeric literals elaborate as `ℝ` in the base Triton DSL (`Main.lean`).
  -- Triton infers `int32` for `1` and `32`; emit signed integer literals
  -- (`Op.constInt`) so `i` and `min(len * 2, 32)` stay integer-typed and the
  -- widened `tl.int64` guards below never emit `Op.floatToInt` (#1177).
  let oneTerm ← `(($one:num : Int))
  let init ← `(tritonStmt| $i:ident = $($oneTerm:term))
  let `(tritonExpr| $a:tritonExpr < min($len:tritonExpr, $cap:tritonExpr)) := cond
    | throwError "invalid guard"
  let `(tritonExpr| $limit:num) := cap | throwError "invalid guard cap"
  let capTerm ← `(($limit:num : Int))
  -- The native laneid result has int32 type (language_extra.py:492–504).
  -- The power-of-two counter fits int32; the min operand is a signed
  -- source integer or a capped natural. Widen only the comparisons:
  -- guardWidening proves they are unchanged on the source integer range.
  -- In particular, len * 2 and min are the original expressions.
  let cond ← `(tritonExpr| tl.cast($a, tl.int64) < tl.cast(min($len, $($capTerm:term)), tl.int64))
  let `(tritonStmt| if $left:tritonExpr >= $right:tritonExpr { $inside:tritonStmt* }) := loop[1]!
    | throwError "invalid lane guard"
  let upd ← `(tritonStmt| if tl.cast($left, tl.int64) >= tl.cast($right, tl.int64) { $inside* })
  let loop := loop.set! 1 upd
  let mut out := #[]
  for _ in [:unrollFuel] do
    let inner := loop ++ out
    let next ← `(tritonStmt| if $cond:tritonExpr { $inner* })
    out := #[next]
  return (#[init] ++ out,res)

end VeriTile.Dist.Frontend.TritonExt.WarpPrefix
