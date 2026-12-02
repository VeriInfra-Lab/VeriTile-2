import VeriTile.Staging.Dist.SpecLibSpec

namespace ProbeAY
open VeriTile.Dist
open scoped BigOperators

section general
variable {n t : Nat} {ι : Type}

/-- keep only the order of one token; every other token gets the empty tree -/
def only (order : Fin n → Fin t → ReduceOrder (Fin n)) (s : Fin n) (tok : Fin t) :
    Fin n → Fin t → ReduceOrder (Fin n) :=
  fun s' t' => if s' = s ∧ t' = tok then order s tok else .zero

theorem only_self (order : Fin n → Fin t → ReduceOrder (Fin n)) (s : Fin n) (tok : Fin t) :
    only order s tok s tok = order s tok := by simp [only]

/-- STEP 5. Normalization-free per-token form, PER-TOKEN coverage only,
derived from the signed theorem (applied to `only order s tok`). -/
theorem moeCombine_token_scaled (R : MoERouting n t)
    (rows : MoERows n t) (order : Fin n → Fin t → ReduceOrder (Fin n))
    (tokens : RankTensor n (Fin t × ι)) (recv results : RankTensor n (Nat × ι))
    (back : Fin n → RankTensor n (Fin t × ι)) (dispatch : MoEDispatch R rows tokens recv)
    (expert : ∀ d p s tok, rows d p = some (s,tok) → ∀ j,
      results d (p,j) = R.weight s tok d * recv d (p,j))
    (store : MoEStoreBack rows results back)
    (s : Fin n) (tok : Fin t) (cover : (order s tok).CoversOn (R.dest s tok)) (j : ι) :
    moeCombine order back s (tok, j) =
      (∑ d ∈ R.dest s tok, R.weight s tok d) * tokens s (tok, j) := by
  have h := moeCombine_of_moeDispatch R rows (only order s tok) tokens recv results back
    dispatch expert store
    (by
      intro s' t' d hd
      by_cases hst : s' = s ∧ t' = tok
      · obtain ⟨rfl, rfl⟩ := hst
        rw [only_self] at hd
        exact (cover.2 d).mp hd
      · simp [only, hst, ReduceOrder.leaves] at hd)
  have h2 := congrFun (congrFun h s) (tok, j)
  have h1 : moeCombine order back s (tok, j) = moeCombine (only order s tok) back s (tok, j) := by
    show (order s tok).eval _ = (only order s tok s tok).eval _
    rw [only_self]
  rw [h1, h2]
  dsimp only
  rw [only_self, ReduceOrder.eval_eq_sum_of_coversOn _ cover, Finset.sum_mul]

/-- token-level `•` form of the same statement -/
theorem moeCombine_token_scaled_smul (R : MoERouting n t)
    (rows : MoERows n t) (order : Fin n → Fin t → ReduceOrder (Fin n))
    (tokens : RankTensor n (Fin t × ι)) (recv results : RankTensor n (Nat × ι))
    (back : Fin n → RankTensor n (Fin t × ι)) (dispatch : MoEDispatch R rows tokens recv)
    (expert : ∀ d p s tok, rows d p = some (s,tok) → ∀ j,
      results d (p,j) = R.weight s tok d * recv d (p,j))
    (store : MoEStoreBack rows results back)
    (s : Fin n) (tok : Fin t) (cover : (order s tok).CoversOn (R.dest s tok)) :
    (fun j => moeCombine order back s (tok, j)) =
      (∑ d ∈ R.dest s tok, R.weight s tok d) • (fun j => tokens s (tok, j)) := by
  funext j
  rw [moeCombine_token_scaled R rows order tokens recv results back dispatch expert store s tok
    cover j]
  rfl

/-- unrouted token comes back as 0 -/
theorem moeCombine_token_unrouted (R : MoERouting n t)
    (rows : MoERows n t) (order : Fin n → Fin t → ReduceOrder (Fin n))
    (tokens : RankTensor n (Fin t × ι)) (recv results : RankTensor n (Nat × ι))
    (back : Fin n → RankTensor n (Fin t × ι)) (dispatch : MoEDispatch R rows tokens recv)
    (expert : ∀ d p s tok, rows d p = some (s,tok) → ∀ j,
      results d (p,j) = R.weight s tok d * recv d (p,j))
    (store : MoEStoreBack rows results back)
    (s : Fin n) (tok : Fin t) (cover : (order s tok).CoversOn (R.dest s tok))
    (unrouted : R.dest s tok = ∅) (j : ι) :
    moeCombine order back s (tok, j) = 0 := by
  rw [moeCombine_token_scaled R rows order tokens recv results back dispatch expert store s tok
    cover j, unrouted]
  simp

/-- STEP 2, variant (b) with PER-TOKEN coverage: one-line corollary of the scaled form. -/
theorem moeCombine_token_identity (R : MoERouting n t)
    (rows : MoERows n t) (order : Fin n → Fin t → ReduceOrder (Fin n))
    (tokens : RankTensor n (Fin t × ι)) (recv results : RankTensor n (Nat × ι))
    (back : Fin n → RankTensor n (Fin t × ι)) (dispatch : MoEDispatch R rows tokens recv)
    (expert : ∀ d p s tok, rows d p = some (s,tok) → ∀ j,
      results d (p,j) = R.weight s tok d * recv d (p,j))
    (store : MoEStoreBack rows results back)
    (s : Fin n) (tok : Fin t) (cover : (order s tok).CoversOn (R.dest s tok))
    (normalized : ∑ d ∈ R.dest s tok, R.weight s tok d = 1) (j : ι) :
    moeCombine order back s (tok, j) = tokens s (tok, j) := by
  rw [moeCombine_token_scaled R rows order tokens recv results back dispatch expert store s tok
    cover j, normalized, one_mul]

/-- STEP 2, variant (b) exactly as the list describes it: GLOBAL coverage,
direct call of the signed theorem (no `only` trick). -/
theorem moeCombine_token_identity_globalCover (R : MoERouting n t)
    (rows : MoERows n t) (order : Fin n → Fin t → ReduceOrder (Fin n))
    (tokens : RankTensor n (Fin t × ι)) (recv results : RankTensor n (Nat × ι))
    (back : Fin n → RankTensor n (Fin t × ι)) (dispatch : MoEDispatch R rows tokens recv)
    (expert : ∀ d p s tok, rows d p = some (s,tok) → ∀ j,
      results d (p,j) = R.weight s tok d * recv d (p,j))
    (store : MoEStoreBack rows results back)
    (covers : ∀ s tok, (order s tok).CoversOn (R.dest s tok))
    (s : Fin n) (tok : Fin t)
    (normalized : ∑ d ∈ R.dest s tok, R.weight s tok d = 1) (j : ι) :
    moeCombine order back s (tok, j) = tokens s (tok, j) := by
  have h := congrFun (congrFun (moeCombine_of_moeDispatch R rows order tokens recv results back
    dispatch expert store (fun s tok d hd => ((covers s tok).2 d).mp hd)) s) (tok, j)
  rw [h]
  dsimp only
  rw [ReduceOrder.eval_eq_sum_of_coversOn _ (covers s tok), ← Finset.sum_mul, normalized, one_mul]

/-- STEP 3. (b) implies the current all-token client (a): one funext. -/
theorem client_a_of_b (R : MoERouting n t)
    (rows : MoERows n t) (order : Fin n → Fin t → ReduceOrder (Fin n))
    (tokens : RankTensor n (Fin t × ι)) (recv results : RankTensor n (Nat × ι))
    (back : Fin n → RankTensor n (Fin t × ι)) (dispatch : MoEDispatch R rows tokens recv)
    (expert : ∀ d p s tok, rows d p = some (s,tok) → ∀ j,
      results d (p,j) = R.weight s tok d * recv d (p,j))
    (store : MoEStoreBack rows results back)
    (covers : ∀ s tok, (order s tok).CoversOn (R.dest s tok))
    (normalized : ∀ s tok, ∑ d ∈ R.dest s tok, R.weight s tok d = 1) :
    moeCombine order back = tokens := by
  funext s ⟨tok, j⟩
  exact moeCombine_token_identity_globalCover R rows order tokens recv results back dispatch expert
    store covers s tok (normalized s tok) j

/-- STEP 10. The signed conclusion needs neither uniqueness of the row nor `mem_dest`. -/
theorem moeCombine_weakAssigns (R : MoERouting n t) (rows : MoERows n t)
    (order : Fin n → Fin t → ReduceOrder (Fin n))
    (tokens : RankTensor n (Fin t × ι)) (recv results : RankTensor n (Nat × ι))
    (back : Fin n → RankTensor n (Fin t × ι))
    (hex : ∀ s t', ∀ d ∈ R.dest s t', ∃ p, rows d p = some (s, t'))
    (hdata : ∀ d p s t', rows d p = some (s, t') → ∀ j, recv d (p, j) = tokens s (t', j))
    (hexpert : ∀ d p s t', rows d p = some (s, t') → ∀ j,
      results d (p, j) = R.weight s t' d * recv d (p, j))
    (hback : MoEStoreBack rows results back)
    (horder : ∀ s t', ∀ d ∈ (order s t').leaves, d ∈ R.dest s t') :
    moeCombine order back =
      fun s i => (order s i.1).eval fun d => R.weight s i.1 d * tokens s i := by
  funext s ⟨t', j⟩
  simp only [moeCombine, ReduceOrder.eval_eq_sum_leaves]
  apply congrArg List.sum
  apply List.map_congr_left
  intro d hd
  obtain ⟨p, row⟩ := hex s t' d (horder s t' d hd)
  rw [hback d p s t' row j, hexpert d p s t' row j, hdata d p s t' row j]

end general

/-! ## STEP 4 / 9: concrete instance. 2 ranks, 2 tokens per rank, any feature type, ANY token values.
token 0 of each rank goes to both ranks with gates `w0` (rank 0) and `w1` (rank 1);
token 1 of each rank is UNROUTED (`dest = ∅`, junk weight 5). -/
namespace Inst
variable {ι : Type} (tokens : RankTensor 2 (Fin 2 × ι)) (w0 w1 : ℝ)

def R : MoERouting 2 2 :=
  ⟨fun _ tok => if tok = 0 then Finset.univ else ∅,
   fun _ tok d => if tok = 0 then (if d = 0 then w0 else w1) else 5⟩

def rows : MoERows 2 2 := fun _ p => if h : p < 2 then some (⟨p, h⟩, 0) else none

def order : Fin 2 → Fin 2 → ReduceOrder (Fin 2) :=
  fun _ tok => if tok = 0 then .add (.input 1) (.input 0) else .zero

def recv : RankTensor 2 (Nat × ι) :=
  fun _ pj => if h : pj.1 < 2 then tokens ⟨pj.1, h⟩ (0, pj.2) else 77

def results : RankTensor 2 (Nat × ι) :=
  fun d pj => if h : pj.1 < 2 then (if d = 0 then w0 else w1) * tokens ⟨pj.1, h⟩ (0, pj.2) else 55

def back : Fin 2 → RankTensor 2 (Fin 2 × ι) :=
  fun s d tj => if tj.1 = 0 then (if d = 0 then w0 else w1) * tokens s (0, tj.2) else 33

theorem rows_iff (d : Fin 2) (p : Nat) (s tk : Fin 2) :
    rows d p = some (s, tk) ↔ p = s.val ∧ tk = 0 := by
  unfold rows
  by_cases h : p < 2
  · rw [dif_pos h]
    constructor
    · intro e
      simp only [Option.some.injEq, Prod.mk.injEq] at e
      obtain ⟨rfl, rfl⟩ := e
      exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, rfl⟩
      rfl
  · rw [dif_neg h]
    constructor
    · intro e; cases e
    · rintro ⟨rfl, _⟩
      exact absurd s.isLt h

theorem dispatch : MoEDispatch (R w0 w1) rows tokens (recv tokens) := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro s tk d hd
    have htk : tk = 0 := by
      by_contra hne
      simp [R, hne] at hd
    subst htk
    refine ⟨s.val, (rows_iff d _ s 0).mpr ⟨rfl, rfl⟩, ?_⟩
    intro p hp
    exact ((rows_iff d p s 0).mp hp).1
  · intro d p s tk h
    obtain ⟨_, rfl⟩ := (rows_iff d p s tk).mp h
    simp [R]
  · intro d p s tk h j
    obtain ⟨rfl, rfl⟩ := (rows_iff d p s tk).mp h
    show (if h : s.val < 2 then tokens ⟨s.val, h⟩ (0, j) else 77) = _
    rw [dif_pos s.isLt]

theorem expert : ∀ d p s tok, rows d p = some (s, tok) → ∀ j,
    results tokens w0 w1 d (p, j) = (R w0 w1).weight s tok d * recv tokens d (p, j) := by
  intro d p s tk h j
  obtain ⟨rfl, rfl⟩ := (rows_iff d p s tk).mp h
  show (if h : s.val < 2 then (if d = 0 then w0 else w1) * tokens ⟨s.val, h⟩ (0, j) else 55) =
    (if (0 : Fin 2) = 0 then (if d = 0 then w0 else w1) else 5) *
      (if h : s.val < 2 then tokens ⟨s.val, h⟩ (0, j) else 77)
  rw [dif_pos s.isLt, dif_pos s.isLt, if_pos rfl]

theorem store : MoEStoreBack rows (results tokens w0 w1) (back tokens w0 w1) := by
  intro d p s tk h j
  obtain ⟨rfl, rfl⟩ := (rows_iff d p s tk).mp h
  show (if (0 : Fin 2) = 0 then (if d = 0 then w0 else w1) * tokens s (0, j) else 33) =
    (if h : s.val < 2 then (if d = 0 then w0 else w1) * tokens ⟨s.val, h⟩ (0, j) else 55)
  rw [if_pos rfl, dif_pos s.isLt]

theorem covers (s tok : Fin 2) : (order s tok).CoversOn ((R w0 w1).dest s tok) := by
  show ReduceOrder.CoversOn (if tok = 0 then .add (.input 1) (.input 0) else .zero)
    (if tok = 0 then Finset.univ else ∅)
  revert tok
  decide

theorem sum2 (f : Fin 2 → ℝ) : ∑ x, f x = f 0 + f 1 := by
  rw [show (Finset.univ : Finset (Fin 2)) = {0, 1} from by decide, Finset.sum_pair (by decide)]

/-- (a)'s premise is FALSE for this instance, for every choice of gates. -/
theorem not_all_normalized :
    ¬ ∀ s tok, ∑ d ∈ (R w0 w1).dest s tok, (R w0 w1).weight s tok d = 1 := by
  intro h
  have h01 := h 0 1
  simp [R] at h01

/-- The SIGNED theorem, invoked on the instance (all hypotheses discharged). -/
theorem signed_applied :
    moeCombine order (back tokens w0 w1) =
      fun s i => (order s i.1).eval fun d => (R w0 w1).weight s i.1 d * tokens s i :=
  moeCombine_of_moeDispatch (R w0 w1) rows order tokens (recv tokens) (results tokens w0 w1)
    (back tokens w0 w1) (dispatch tokens w0 w1) (expert tokens w0 w1) (store tokens w0 w1)
    (fun s tok d hd => ((covers w0 w1 s tok).2 d).mp hd)

/-- reading the signed conclusion at the routed token: order is rank 1 then rank 0. -/
theorem signed_applied_routed (s : Fin 2) (j : ι) :
    moeCombine order (back tokens w0 w1) s (0, j) = w1 * tokens s (0, j) + w0 * tokens s (0, j) := by
  rw [signed_applied tokens w0 w1]
  simp [order, R, ReduceOrder.eval]

/-- any gates: routed token comes back scaled by the gate sum (DeepSeek-style non-normalized). -/
theorem routed_scaled (s : Fin 2) (j : ι) :
    moeCombine order (back tokens w0 w1) s (0, j) = (w0 + w1) * tokens s (0, j) := by
  rw [moeCombine_token_scaled (R w0 w1) rows order tokens (recv tokens) (results tokens w0 w1)
    (back tokens w0 w1) (dispatch tokens w0 w1) (expert tokens w0 w1) (store tokens w0 w1) s 0
    (covers w0 w1 s 0) j]
  congr 1
  simp [R, sum2]

/-- (b) applies to the routed token with gates 1/4 and 3/4. -/
theorem routed_recovered (s : Fin 2) (j : ι) :
    moeCombine order (back tokens (1/4) (3/4)) s (0, j) = tokens s (0, j) :=
  moeCombine_token_identity (R (1/4) (3/4)) rows order tokens (recv tokens)
    (results tokens (1/4) (3/4)) (back tokens (1/4) (3/4)) (dispatch tokens _ _)
    (expert tokens _ _) (store tokens _ _) s 0 (covers _ _ s 0)
    (by norm_num [R, sum2]) j

/-- the unrouted token comes back as 0 (not as the junk 33 in `back`, not as the token). -/
theorem unrouted_zero (s : Fin 2) (j : ι) :
    moeCombine order (back tokens w0 w1) s (1, j) = 0 :=
  moeCombine_token_unrouted (R w0 w1) rows order tokens (recv tokens) (results tokens w0 w1)
    (back tokens w0 w1) (dispatch tokens w0 w1) (expert tokens w0 w1) (store tokens w0 w1) s 1
    (covers w0 w1 s 1) (by simp [R]) j

/-- so the all-token conclusion `moeCombine = tokens` is FALSE here whenever an unrouted token is nonzero. -/
theorem whole_tensor_fails (s : Fin 2) (j : ι) (hne : tokens s (1, j) ≠ 0) :
    moeCombine order (back tokens w0 w1) ≠ tokens := by
  intro h
  have := congrFun (congrFun h s) (1, j)
  rw [unrouted_zero] at this
  exact hne this.symm

/-- STEP 10: a rank added twice by the combine order satisfies `horder`; the signed
theorem applies and reports the double count. -/
def orderDup : Fin 2 → Fin 2 → ReduceOrder (Fin 2) :=
  fun _ tok => if tok = 0 then .add (.add (.input 0) (.input 0)) (.input 1) else .zero

theorem dup_leaf_double_counts (s : Fin 2) (j : ι) :
    moeCombine orderDup (back tokens w0 w1) s (0, j) =
      w0 * tokens s (0, j) + w0 * tokens s (0, j) + w1 * tokens s (0, j) := by
  rw [moeCombine_of_moeDispatch (R w0 w1) rows orderDup tokens (recv tokens) (results tokens w0 w1)
    (back tokens w0 w1) (dispatch tokens w0 w1) (expert tokens w0 w1) (store tokens w0 w1)
    (by
      intro s' tk d hd
      by_cases h : tk = 0
      · simp [R, h]
      · simp [orderDup, h, ReduceOrder.leaves] at hd)]
  simp [orderDup, R, ReduceOrder.eval]

end Inst
end ProbeAY

#print axioms ProbeAY.moeCombine_token_scaled
#print axioms ProbeAY.moeCombine_token_scaled_smul
#print axioms ProbeAY.moeCombine_token_unrouted
#print axioms ProbeAY.moeCombine_token_identity
#print axioms ProbeAY.moeCombine_token_identity_globalCover
#print axioms ProbeAY.client_a_of_b
#print axioms ProbeAY.moeCombine_weakAssigns
#print axioms ProbeAY.Inst.not_all_normalized
#print axioms ProbeAY.Inst.signed_applied
#print axioms ProbeAY.Inst.signed_applied_routed
#print axioms ProbeAY.Inst.routed_scaled
#print axioms ProbeAY.Inst.routed_recovered
#print axioms ProbeAY.Inst.unrouted_zero
#print axioms ProbeAY.Inst.whole_tensor_fails
#print axioms ProbeAY.Inst.dup_leaf_double_counts
#print axioms VeriTile.Dist.moeCombine_of_moeDispatch
#print axioms VeriTile.Dist.moeCombine_identity_of_normalized
#print axioms VeriTile.Dist.S75Examples.single_route_readback
