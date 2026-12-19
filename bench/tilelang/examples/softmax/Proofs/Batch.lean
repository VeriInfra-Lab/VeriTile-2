import bench.tilelang.examples.softmax.Proofs.Row

/-! The actual A5.5 calls of the batch forms, including readback of Peak and
Total and the effect of the final serial loop at every lane. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.Reduce

variable {M B i : Nat} {s : DistState} {xs : Fin B → ℝ}

private theorem fragment_addr (buf : String) (j : Nat) :
    (rowFragment (cta i) buf B).pointAddr [0, j] = frag i buf j := by
  simp [rowFragment, Expr.Region.pointAddr, frag]

private theorem stage_row (hx : Input i s xs) (j : Fin B) :
    (stage i B s).cell (frag i "Row" j.val) = floatCell .fp32 (some (xs j)) := by
  rw [stage, read_writeRow (show Function.Injective (frag i "Row") from
    fun _ _ e => congrArg Addr.offset e) _ _ _ _ j.isLt]
  exact hx.row j

private theorem stage_frame (i B : Nat) (s : DistState) (p : Addr) (hg : p.space = .global 0) :
    (stage i B s).cell p = s.cell p := by
  apply frame_writeRow
  intro j e
  rw [e] at hg
  cases hg

private theorem max_run (hB : 0 < B) (hx : Input i s xs) :
    ∃ t, dispatch maxCall i B (stage i B s) = some t ∧
      read t (frag i "Peak" 0) = some (TiledSoftmax.tileMax hB xs) ∧
      (∀ j : Fin B, read t (frag i "Row" j.val) = some (xs j)) ∧
      ∀ p : Addr, p.space = .global 0 → t.cell p = s.cell p := by
  obtain ⟨t, hr, hm, hf⟩ := fragment_run hB xs (cta i) "Row" "Peak" .max (stage i B s)
    (fun j => by rw [fragment_addr]; exact stage_row hx j)
  rw [max_values hB] at hm
  have he : TiledReduction.tileMax hB xs = TiledSoftmax.tileMax hB xs := by
    cases B with
    | zero => omega
    | succ => rfl
  rw [he] at hm
  refine ⟨t, hr, read_fp32 hm, ?_, ?_⟩
  · intro j
    apply read_fp32
    rw [hf _ (by intro e; have : "Row" = "Peak" := congrArg (fun p : Addr => p.region.name) e
                 contradiction)]
    exact stage_row hx j
  · intro p hg
    rw [hf _ (by intro e; rw [e] at hg; cases hg), stage_frame i B s p hg]

private theorem sum_run (hB : 0 < B) (z : Fin B → ℝ) (t : DistState) (shift : Bool)
    (hc : read t (constant 0) = some log2e)
    (hz : ∀ j : Fin B, (if shift then
        WithBot.realSub (read t (frag i "Row" j.val)) (read t (frag i "Peak" 0))
      else read t (frag i "Row" j.val)) = some (z j)) :
    ∃ u, dispatch sumCall i B (exponentiate shift i B t) = some u ∧
      read u (frag i "Total" 0) = some (∑ j, Real.exp (z j)) ∧
      (∀ j : Fin B, read u (frag i "E" j.val) = some (Real.exp (z j))) ∧
      ∀ p : Addr, p.space = .global 0 → u.cell p = t.cell p := by
  have he (j : Fin B) : (exponentiate shift i B t).cell (frag i "E" j.val) =
      floatCell .fp32 (some (Real.exp (z j))) := by
    unfold exponentiate
    rw [read_writeRow (show Function.Injective (frag i "E") from
        fun _ _ e => congrArg Addr.offset e) _ _ _ _ j.isLt]
    simp only [hc, hz j, exp2e_log2e]
    rfl
  obtain ⟨u, hr, hs, hf⟩ := fragment_run hB (fun j => Real.exp (z j)) (cta i)
    "E" "Total" .sum (exponentiate shift i B t)
    (fun j => by rw [fragment_addr]; exact he j)
  rw [sum_values hB] at hs
  refine ⟨u, hr, read_fp32 hs, ?_, ?_⟩
  · intro j
    apply read_fp32
    rw [hf _ (by intro e; have : "E" = "Total" := congrArg (fun p : Addr => p.region.name) e
                 contradiction)]
    exact he j
  · intro p hg
    rw [hf _ (by intro e; rw [e] at hg; cases hg)]
    apply frame_writeRow
    intro j e
    rw [e] at hg
    cases hg

private theorem finish_row (f : Form) (R : RoundingModel) (t : DistState) (z : Fin B → ℝ)
    (hr : runCTA f R M B i s = some (finish R f.dtype i B t))
    (ht : read t (frag i "Total" 0) = some (∑ j, Real.exp (z j)))
    (he : ∀ j : Fin B, read t (frag i "E" j.val) = some (Real.exp (z j)))
    (hf : ∀ p : Addr, p.space = .global 0 → t.cell p = s.cell p) :
    Writes f R M B i s (TiledSoftmax.naiveSoftmaxMath z) := by
  unfold finish at hr
  refine write_outputs f R _ _ hr ?_ hf
  intro j
  rw [he j, ht]
  rfl

theorem naive_run (R : RoundingModel) (hv : Valid M B i s) (hx : Input i s xs) :
    Writes .naive R M B i s (TiledSoftmax.naiveSoftmaxMath xs) := by
  have hg : 0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B < 2^31 ∧ 0 < s.numRanks := hv
  have hc : read (stage i B s) (constant 0) = some log2e :=
    read_fp32 ((stage_frame i B s _ rfl).trans hx.scale)
  obtain ⟨t, hr, ht, he, hf⟩ := sum_run (i := i) hv.1 xs (stage i B s) false hc
    (fun j => read_fp32 (stage_row hx j))
  refine finish_row .naive R t xs ?_ ht he
    (fun p h => (hf p h).trans (stage_frame i B s p h))
  rw [runCTA, specialization, calls]
  simp only [guard, if_pos hg, bind, Option.bind, Except.toOption, hr]
  rfl

theorem shifted_run (f : Form) (ho : f.source.tileOps = .ok [maxCall, sumCall])
    (R : RoundingModel) (hv : Valid M B i s) (hx : Input i s xs) :
    Writes f R M B i s (TiledSoftmax.stableSoftmaxMath xs (TiledSoftmax.tileMax hv.1 xs)) := by
  have hg : 0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B < 2^31 ∧ 0 < s.numRanks := hv
  obtain ⟨t, hr, hm, hrw, hf⟩ := max_run hv.1 hx
  have hc : read t (constant 0) = some log2e := read_fp32 ((hf _ rfl).trans hx.scale)
  let z := fun j => xs j - TiledSoftmax.tileMax hv.1 xs
  obtain ⟨u, hu, ht, he, hfu⟩ := sum_run (i := i) hv.1 z t true hc
    (fun j => by rw [hrw j, hm]; rfl)
  refine finish_row f R u z ?_ ht he (fun p h => (hfu p h).trans (hf p h))
  rw [runCTA, specialization, ho]
  simp only [guard, if_pos hg, bind, Option.bind, Except.toOption, hr, hu]
  rfl

end VeriTile.Bench.TileLang.Examples.Softmax
