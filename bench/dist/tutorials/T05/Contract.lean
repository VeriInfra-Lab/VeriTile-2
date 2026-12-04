import tests.lean.dist.Tutorial05K10
import VeriTile.Triton.Float.ScalarOps

/-! The signed S7 specification uses reals. K10 consumes BF16 words in the
rank-rotated source order. Exactness is a property of the rational prefix sums
under the software nearest-even BF16 profile, including either encoding of zero. -/
namespace VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot

abbrev Word := FP.Value .bf16

def Representable (q : Rat) : Prop :=
  ∀ zeroSign, (FP.round .bf16 .ieeeValue q zeroSign).toRat? = some q

/-- The first sender seeds the accumulator. Each subsequent rounded addition
requires the exact mathematical prefix to be representable. -/
def ExactFrom (acc : Rat) : List Rat → Prop
  | [] => True
  | x :: xs => Representable (acc + x) ∧ ExactFrom (acc + x) xs

def ExactOrder : List Rat → Prop
  | [] => True
  | x :: xs => ExactFrom x xs

/-- A source reduction with zero senders denotes zero, as in `shapeOrder`. -/
def addWords : List Word → Word
  | [] => FP.Value.zero .bf16
  | x :: xs => xs.foldl (FP.add .ieeeValue) x

open private finiteAdd signed from VeriTile.Triton.Float.ScalarOps in
private theorem add_exact (x y : Word) (a b : Rat) (hx : x.toRat? = some a)
    (hy : y.toRat? = some b) (exactSum : Representable (a+b)) :
    (FP.add .ieeeValue x y).toRat? = some (a+b) := by
  cases dx : x.decode with
  | nan _ _ _ => simp [FP.Value.toRat?,dx] at hx
  | infinity _ => simp [FP.Value.toRat?,dx] at hx
  | finite sx ax =>
    cases dy : y.decode with
    | nan _ _ _ => simp [FP.Value.toRat?,dy] at hy
    | infinity _ => simp [FP.Value.toRat?,dy] at hy
    | finite sy by' =>
      simp [FP.Value.toRat?,dx] at hx
      simp [FP.Value.toRat?,dy] at hy
      subst a; subst b
      simp [FP.add,FP.prepare,FP.Config.ieeeValue,dx,dy,finiteAdd,signed]
      apply exactSum

private theorem fold_exact {ι : Type} (word : ι → Word) (value : ι → Rat)
    (values : ∀ i, (word i).toRat? = some (value i)) (rest : List ι)
    (acc : Word) (q : Rat) (seed : acc.toRat? = some q)
    (exactSums : ExactFrom q (rest.map value)) :
    ((rest.map word).foldl (FP.add .ieeeValue) acc).toRat? =
      some ((rest.map value).foldl (· + ·) q) := by
  induction rest generalizing acc q with
  | nil => exact seed
  | cons head tail ih =>
    exact ih _ _ (add_exact _ _ _ _ seed (values head) exactSums.1) exactSums.2

/-- The word operations compute exactly the source-ordered rational reduction
when each input decodes and every intermediate sum rounds exactly to BF16. -/
theorem words_exact {ι : Type} (word : ι → Word) (value : ι → Rat) (order : List ι)
    (values : ∀ i, (word i).toRat? = some (value i))
    (exactSums : ExactOrder (order.map value)) :
    (addWords (order.map word)).toRat? = some (foldValues value order) := by
  cases order with
  | nil =>
    change (FP.Value.zero .bf16).toRat? = some (0 : Rat)
    have ex : (FP.Value.zero .bf16).exponent = 0 := rfl
    have fr : (FP.Value.zero .bf16).fraction = 0 := rfl
    have sg : (FP.Value.zero .bf16).sign = Bool.false := rfl
    simp [FP.Value.toRat?, FP.Value.decode,ex,fr,sg]
  | cons head tail =>
    simpa [addWords,foldValues,List.foldl_map] using
      fold_exact word value values tail (word head) _ (values head) exactSums

private theorem fold_cast {ι : Type} (value : ι → Rat) (order : List ι) (q : Rat) :
    (↑(order.foldl (fun a i => a + value i) q) : ℝ) =
      order.foldl (fun (a : ℝ) i => a + (value i : ℝ)) (q : ℝ) := by
  induction order generalizing q with
  | nil => rfl
  | cons h t ih => simp [ih]

/-- Signed S7 result at one destination coordinate for arbitrary rank counts.
The index order is K10's `FIRST` seed and left-associated rank-rotated additions.
Finite input decoding and exact intermediates are the numerical domain. This
statement describes one tile element after its input words have been placed. -/
theorem reduceScatter_exact {n rows cols : Nat}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (r : Fin n) (i : Fin rows) (j : Fin cols)
    (finite : ∀ q, (word q (finProdFinEquiv (r,i),j)).toRat? = some (value q (finProdFinEquiv (r,i),j)))
    (exactSums : ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,i),j)))) :
    ((addWords ((senders r).map (fun q => word q (finProdFinEquiv (r,i),j)))).toRat?).map (fun (v : Rat) => (v : ℝ)) =
      some (reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun src coord => (value src coord : ℝ)) r (i,j)) := by
  let get q := value q (finProdFinEquiv (r,i),j)
  rw [words_exact _ get _ finite exactSums]
  simp only [reduceScatter, order_eval]
  apply congrArg some
  cases h : senders r with
  | nil => simp [foldValues]
  | cons x xs => exact fold_cast get xs (get x)

#axiomsClean words_exact
#axiomsClean reduceScatter_exact
end VeriTile.Bench.T05.BF16
