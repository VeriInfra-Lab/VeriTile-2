import bench.dist.tutorials.T05.Proofs.WordOutput

namespace VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole

abbrev CompiledWordState := State (Option Word)

/-- Interpret the actual physical BF16 output address as a finite S7 scalar. -/
def sourceOutputValue {rows cols} (s : CompiledWordState) (u : Coordinate rows cols) :
    Option Rat :=
  ((s.read "output" (u.1.val * cols + u.2.val)).read .bf16).bind FP.Value.toRat?

/-- Decode one source store of the ordered BF16 fold. Finite per-sender words
and exact intermediate sums suffice for its signed S7 value. -/
private theorem decoded_source_store {n rows cols}
    (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (r : Fin n) (u : Coordinate rows cols) (s : CompiledWordState)
    (stored : (s.read "output" (u.1.val * cols + u.2.val)).read .bf16 =
      some (addWords ((senders r).map (fun q => word q (finProdFinEquiv (r,u.1),u.2)))))
    (finite : ∀ q, (word q (finProdFinEquiv (r,u.1),u.2)).toRat? =
        some (value q (finProdFinEquiv (r,u.1),u.2)))
    (exactSums : ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2)))) :
    (sourceOutputValue s u).map (fun (v : Rat) => (v : ℝ)) =
      some (reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun q xy => (value q xy : ℝ)) r u) := by
  simpa only [sourceOutputValue, stored, Option.bind_some] using
    reduceScatter_exact word value r u.1 u.2 finite exactSums

/-- A T05 rank-local source buffer contains the pre-reduction input words
in the host's sender-major scatter layout. -/
def ScatterWords {n rows cols} (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (r : Fin n) (s : CompiledWordState) : Prop :=
  ∀ (q : Fin n) (u : Coordinate rows cols),
    (s.read "scatter" ((q.val * rows + u.1.val) * cols + u.2.val)).read .bf16 =
      some (word q (finProdFinEquiv (r,u.1),u.2))

abbrev quotedK10 (n rows cols rank : Nat) :=
  ringAt.mirror "scatter" "output" rows cols rank n 256 64

/-- Construct the BF16 snapshot of a receiver's scatter allocation after the
host copies. Unrelated regions and words beyond the allocation use ambient memory. -/
def placedWordState {n rows cols : Nat}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (dst : Fin n)
    (pid grid : Nat) (ambient : RegionName → Nat → FP.Structural.Cell (Option Word)) :
    State (Option Word) where
  pids := fun _ => pid
  numPids := fun _ => grid
  undef := fun d _ _ => FP.Structural.defaultValue d
  init := fun region off =>
    if region = "scatter" then
      if h : off < (n*rows)*cols then
        let (row, col) := finProdFinEquiv.symm (⟨off,h⟩ : Fin ((n*rows)*cols))
        let (sender, localRow) := (finProdFinEquiv (m := n) (n := rows)).symm row
        .mk .bf16 (some (word sender (finProdFinEquiv (dst,localRow), col)))
      else ambient region off
    else ambient region off

theorem placedWordState_read {n rows cols : Nat}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (dst src : Fin n) (u : Coordinate rows cols)
    (pid grid : Nat) (ambient : RegionName → Nat → FP.Structural.Cell (Option Word)) :
    ((placedWordState word dst pid grid ambient).read "scatter"
      ((src.val*rows + u.1.val)*cols + u.2.val)).read .bf16 =
        some (word src (finProdFinEquiv (dst,u.1),u.2)) := by
  let k := finProdFinEquiv (finProdFinEquiv (src,u.1),u.2)
  have hk : k.val = (src.val*rows + u.1.val)*cols + u.2.val := by
    simp [k,finProdFinEquiv,Nat.mul_comm,Nat.add_comm]
  rw [← hk]
  simp only [placedWordState,State.read,dif_pos k.isLt]
  simp only [Std.HashMap.getD_empty]
  have outer := (finProdFinEquiv (m := n*rows) (n := cols)).symm_apply_apply
    (finProdFinEquiv (src,u.1),u.2)
  have inner := (finProdFinEquiv (m := n) (n := rows)).symm_apply_apply (src,u.1)
  change (let (ij,j) := (finProdFinEquiv (m := n*rows) (n := cols)).symm k
          let (q,i) := (finProdFinEquiv (m := n) (n := rows)).symm ij
          some (word q (finProdFinEquiv (dst,i),j))) = _
  rw [show (finProdFinEquiv (m := n*rows) (n := cols)).symm k = _ from outer]
  change some (word (finProdFinEquiv.symm (finProdFinEquiv (src,u.1))).1
    (finProdFinEquiv (dst,(finProdFinEquiv.symm (finProdFinEquiv (src,u.1))).2),u.2)) = _
  rw [inner]

/-- Run the full, default 256×64 source CTA at the PID owning the chosen output.
The returned state is also the one produced by structural execution. Its raw
output word and its exact S7 readback describe the same physical address. -/
theorem valid_physical_tile_result {n rows cols : Nat} (r : Fin n) (u : Coordinate rows cols)
    (src : CompiledWordState)
    (pid : src.pids 0 = tileIndex u) (grid : src.numPids 0 = tiles rows cols)
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (placed : ScatterWords word r src)
    (finite : ∀ q, (word q (finProdFinEquiv (r,u.1),u.2)).toRat? = some (value q (finProdFinEquiv (r,u.1),u.2)))
    (exactSums : ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2)))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 n rows cols r.val) src = some f ∧
      FP.Structural.exec (FPValue.partialAlgebra .bf16).lift
        (ringAt "scatter" "output" rows cols r.val n 256 64) src.lift = some f.lift ∧
      (f.read "output" (u.1.val*cols+u.2.val)).read .bf16 =
        some (addWords ((senders r).map (fun q => word q (finProdFinEquiv (r,u.1),u.2)))) ∧
      (sourceOutputValue f u).map (fun (q : Rat) => (q : ℝ)) =
        some (reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun q xy => (value q xy : ℝ)) r u) := by
  obtain ⟨f,ran,raw⟩ := valid_output_of_placement r u src pid grid word (fun q => placed q u)
  refine ⟨f,ran,?_,raw,decoded_source_store word value r u f raw finite exactSums⟩
  rw [← sourceExecution]
  change (interp _ (quotedK10 n rows cols r.val) src).map _ = _
  rw [ran]; rfl

set_option linter.unusedVariables false in
/-- Compatibility with the aligned-shard call shape. -/
theorem physical_tile_result {n rows cols : Nat} (r : Fin n) (u : Coordinate rows cols)
    (aligned : 256 ∣ rows) (src : CompiledWordState)
    (pid : src.pids 0 = tileIndex u) (grid : src.numPids 0 = tiles rows cols)
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (placed : ScatterWords word r src)
    (finite : ∀ q, (word q (finProdFinEquiv (r,u.1),u.2)).toRat? = some (value q (finProdFinEquiv (r,u.1),u.2)))
    (exactSums : ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2)))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 n rows cols r.val) src = some f ∧
      FP.Structural.exec (FPValue.partialAlgebra .bf16).lift
        (ringAt "scatter" "output" rows cols r.val n 256 64) src.lift = some f.lift ∧
      (f.read "output" (u.1.val*cols+u.2.val)).read .bf16 =
        some (addWords ((senders r).map (fun q => word q (finProdFinEquiv (r,u.1),u.2)))) ∧
      (sourceOutputValue f u).map (fun (q : Rat) => (q : ℝ)) =
        some (reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun q xy => (value q xy : ℝ)) r u) :=
  valid_physical_tile_result r u src pid grid word value placed finite exactSums


#axiomsClean placedWordState_read
#axiomsClean valid_physical_tile_result
#print_trust_assumptions valid_physical_tile_result
#axiomsClean physical_tile_result
#print_trust_assumptions physical_tile_result
end VeriTile.Bench.T05.BF16
