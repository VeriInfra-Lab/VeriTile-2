import VeriTile.Dist.Spec.MoE

/-! Token 0 is sent to both ranks. Token 1 is unrouted. -/
namespace VeriTile.Tests.MoEToken
open VeriTile.Dist
open scoped BigOperators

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

/-- An unrouted token rules out global normalization for any gates. -/
theorem not_all_normalized :
    ¬ ∀ s tok, ∑ d ∈ (R w0 w1).dest s tok, (R w0 w1).weight s tok d = 1 := by
  intro h
  have h01 := h 0 1
  simp [R] at h01

/-- Apply the signed dispatch theorem with the concrete row assignment. -/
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

/-- The routed token has normalized weights 1/4 and 3/4. -/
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

/-- A nonzero unrouted token refutes whole-tensor identity. -/
theorem whole_tensor_fails (s : Fin 2) (j : ι) (hne : tokens s (1, j) ≠ 0) :
    moeCombine order (back tokens w0 w1) ≠ tokens := by
  intro h
  have := congrFun (congrFun h s) (1, j)
  rw [unrouted_zero] at this
  exact hne this.symm

/-- A duplicated leaf meets the signed theorem’s membership premise. Exact-once
coverage in `CoversOn` supplies the distinctness needed for the scaled result. -/
def orderDup : Fin 2 → Fin 2 → ReduceOrder (Fin 2) :=
  fun _ tok => if tok = 0 then .add (.add (.input 0) (.input 0)) (.input 1) else .zero

example : ¬ (orderDup 0 0).CoversOn ((R 2 3).dest 0 0) := by decide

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

#print axioms moeCombine_token_scaled
#print axioms routed_recovered
#print axioms unrouted_zero
#print axioms dup_leaf_double_counts

end VeriTile.Tests.MoEToken
