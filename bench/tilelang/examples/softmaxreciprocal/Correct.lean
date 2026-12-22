import bench.tilelang.examples.softmaxreciprocal.Kernels
import bench.tilelang.examples.softmax.RealCorrect
import bench.examples.SoftmaxReciprocal.RealCorrect

/-! A complete row, on the K-L.4 exact-real model with rounding at the BF16 store.
The division rule below does not model a rounded FP32 reciprocal. -/
namespace VeriTile.Bench.TileLang.Examples.SoftmaxReciprocal
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Bench.Examples.SoftmaxReciprocalCorrect

noncomputable section
open scoped Classical
set_option maxHeartbeats 1600000

/-- Keep the K-L.4 shape through reduce_sum, replacing only the final store loop. -/
def invShape (M B : Nat) : Program :=
  let p := Shape.bound .stable M B
  match p.definition with
  | .direct f =>
    let body := f.body.map fun st => match st with
      | .kernel grid ids steps =>
        .kernel grid ids (steps.dropLast ++ [
          .assign (.variable `inv) (.binary .div (.decimal "1.0")
            (.index `Total [.atIndex (.integer 0)])),
          .loop [`j] `T.serial [.pos (.integer B)] [
            .assign (.index `Out [.atIndex (.ident `i), .atIndex (.ident `j)])
              (.binary .mul (.index `E [.atIndex (.integer 0), .atIndex (.ident `j)]) (.ident `inv))]])
      | other => other
    {p with definition := .direct {f with name := `reciprocal_softmax, body := body}}
  | _ => p

theorem specialization_inv (M B : Nat) :
    reciprocal.bind [(`M, .integer M), (`B, .integer B)] = .ok (invShape M B) := by rfl

theorem reciprocal_calls : reciprocal.tileOps = .ok [maxCall, sumCall] := by
  unfold Program.tileOps
  rw [show reciprocal.accepted = Bool.true by decide +kernel]
  simp [reciprocal, Statement.tileOps, tileSignature?]
  rfl

def finishInv (R : RoundingModel) (i B : Nat) (s : DistState) : DistState :=
  let inv := WithBot.realDiv (some 1) (read s (frag i "Total" 0))
  writeRow (globalCell "Out" i B) (fun j =>
    store R .bf16 (WithBot.realMul (read s (frag i "E" j)) inv)) s B

private theorem mul_inv (x y : WithBot ℝ) :
    WithBot.realMul x (WithBot.realDiv (some 1) y) = WithBot.realDiv x y := by
  cases x <;> cases y <;> simp [Option.map₂, div_eq_mul_inv] <;> rfl

theorem finish_eq (R : RoundingModel) (i B : Nat) (s : DistState) :
    finishInv R i B s = finish R .bf16 i B s := by
  simp only [finishInv, finish, mul_inv]

def runInv (p : Program) (R : RoundingModel) (M B i : Nat) (s : DistState) : Option DistState := do
  guard (0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B < 2^31 ∧ 0 < s.numRanks)
  guard (p.bind [(`M, .integer M), (`B, .integer B)] = .ok (invShape M B))
  let [high, add] ← p.tileOps.toOption | none
  let t ← dispatch high i B (stage i B s)
  let u ← dispatch add i B (exponentiate Bool.true i B t)
  return finishInv R i B u

theorem same_execution (R : RoundingModel) (M B i : Nat) (s : DistState) :
    runInv reciprocal R M B i s = runCTA .stable R M B i s direct := by
  change _ = runCTA .stable R M B i s (Form.source .stable)
  simp only [runInv, runCTA, specialization_inv, specialization, reciprocal_calls,
    calls, finish_eq, Form.dtype, Except.toOption, Option.bind_eq_bind, Option.bind_some]

/-- Both complete rows agree on every output lane with the corresponding Triton
execution under the real interpretation. The TileLang call also preserves the global frame. -/
theorem cross_frontend (useInv : Bool) (M B : Nat) (s : BlockState) (d : DistState)
    (xs : Fin B → ℝ) (hv : Valid M B s.pid d) (hd : Input s.pid d xs)
    (hs : ∀ i, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ t u, exec (if useInv then (recipMathKernel "x" "y" B).toAlgKernel
      else (divMathKernel "x" "y" B).toAlgKernel) s = some t ∧
      (if useInv then runInv reciprocal .triv M B s.pid d
       else runCTA .stable .triv M B s.pid d direct) = some u ∧
      (∀ j : Fin B, u.cell (globalCell "Out" s.pid B j.val) =
        floatCell .bf16 (some (t.readMem "y" (s.pid * B + j.val)))) ∧ Frame s.pid B d u := by
  obtain ⟨u, hrun, hout, hframe⟩ := stable_softmax .triv hv hd
  rw [same_execution]
  cases useInv
  · obtain ⟨t, ht, hval, _⟩ := div_region_run B hv.1 s xs hs
    exact ⟨t, u, ht, hrun, fun j => by rw [hval]; exact hout j, hframe⟩
  · obtain ⟨t, ht, hval, _⟩ := recip_region_run B hv.1 s xs hs
    exact ⟨t, u, ht, hrun, fun j => by rw [hval]; exact hout j, hframe⟩

-- The division loop cannot substitute for the reciprocal store graph.
example : runInv direct .triv 1 2 0 (DistState.single default) = none := by
  have h : direct.bind [(`M, .integer 1), (`B, .integer 2)] ≠ .ok (invShape 1 2) := by
    intro he
    have hn := congrArg (fun p => p.toOption.map (fun q => match q.definition with
      | .direct f => f.name | _ => Lean.Name.anonymous)) he
    exact (by decide : (`stable_softmax : Lean.Name) ≠ `reciprocal_softmax) (Option.some.inj hn)
  simp [runInv, guard, h, DistState.single]

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TileLang.Examples.SoftmaxReciprocal
