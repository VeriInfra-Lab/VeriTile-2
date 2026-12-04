import VeriTile.Dist.Spec.AllToAll
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FinCases

namespace VeriTile.Dist

open scoped BigOperators

/-! ## MoE dispatch and combine (S7.5) -/

/-- Owner: S7.5. The routing table of an MoE dispatch. Each rank has
`numTokens` tokens. Token `t` of rank `s` is sent once to each rank in
`dest s t`: the ranks that own an expert the token selects. The set may be
empty. `weight s t d` is the sum of the gate weights of the experts on rank `d`
that the token selects. -/
structure MoERouting (numRanks numTokens : Nat) where
  dest : Fin numRanks → Fin numTokens → Finset (Fin numRanks)
  weight : Fin numRanks → Fin numTokens → Fin numRanks → ℝ

/-- Owner: S7.5. A row assignment of an MoE dispatch: which token
each row of each receive buffer holds. `rows d p = some (s, t)` says that row
`p` of rank `d` holds token `t` of rank `s`; `none` says that the row holds no
token. A row holds at most one token. The assignment is not fixed in advance:
it depends on the schedule. -/
abbrev MoERows (numRanks numTokens : Nat) : Type :=
  Fin numRanks → Nat → Option (Fin numRanks × Fin numTokens)

/-- Owner: S7.5. The row assignments that a routing table allows: a
token has exactly one row on each rank it is sent to, and no row on any other
rank. An assignment that holds one token in two rows of one rank is not
allowed. -/
structure MoERouting.Assigns {numRanks numTokens : Nat} (R : MoERouting numRanks numTokens)
    (rows : MoERows numRanks numTokens) : Prop where
  existsUnique_row : ∀ s t, ∀ d ∈ R.dest s t, ∃! p, rows d p = some (s, t)
  mem_dest : ∀ d p s t, rows d p = some (s, t) → d ∈ R.dest s t

/-- Owner: S7.5. MoE dispatch with the row assignment `rows`. The
routing table allows the assignment, and every row that holds a token holds
the values of that token. Rows that hold no token are not constrained. A
dispatch guarantees this for some `rows`, not for a given one. -/
def MoEDispatch {numRanks numTokens : Nat} {ι : Type} (R : MoERouting numRanks numTokens)
    (rows : MoERows numRanks numTokens) (tokens : RankTensor numRanks (Fin numTokens × ι))
    (recv : RankTensor numRanks (Nat × ι)) : Prop :=
  R.Assigns rows ∧ ∀ d p s t, rows d p = some (s, t) → ∀ j, recv d (p, j) = tokens s (t, j)

/-- Owner: S7.5. The first step of an MoE combine. Every rank
returns the result in each row that holds a token to the rank the token came
from: `back s d (t, j)` is what rank `d` returns for token `t` of rank `s`.
Entries for a rank that holds no row of the token are not constrained. -/
def MoEStoreBack {numRanks numTokens : Nat} {ι : Type} (rows : MoERows numRanks numTokens)
    (results : RankTensor numRanks (Nat × ι))
    (back : Fin numRanks → RankTensor numRanks (Fin numTokens × ι)) : Prop :=
  ∀ d p s t, rows d p = some (s, t) → ∀ j, back s d (t, j) = results d (p, j)

/-- Owner: S7.5. The second step of an MoE combine. Token `t` of
rank `s` becomes the sum of what the ranks returned for it, added in the order
`order s t`. The order names the ranks to add: those in `dest s t`. No weight
is applied here; a returned row already carries its weight. -/
noncomputable def moeCombine {numRanks numTokens : Nat} {ι : Type}
    (order : Fin numRanks → Fin numTokens → ReduceOrder (Fin numRanks))
    (back : Fin numRanks → RankTensor numRanks (Fin numTokens × ι)) :
    RankTensor numRanks (Fin numTokens × ι) :=
  fun s i => (order s i.1).eval fun d => back s d i

/-- The generic theorem can use the destination set of a token directly. -/
example {numRanks numTokens : Nat} {ι : Type} (R : MoERouting numRanks numTokens)
    (order : Fin numRanks → Fin numTokens → ReduceOrder (Fin numRanks))
    (back : Fin numRanks → RankTensor numRanks (Fin numTokens × ι))
    (s : Fin numRanks) (t : Fin numTokens) (j : ι) (h : (order s t).CoversOn (R.dest s t)) :
    moeCombine order back s (t, j) = ∑ d ∈ R.dest s t, back s d (t, j) :=
  ReduceOrder.eval_eq_sum_of_coversOn (fun d => back s d (t, j)) h

/-- Owner: S7.5. With identity experts, combine after dispatch gives
each token times its weights, added in the order of the combine, for every row
assignment of the dispatch. An identity expert returns a received row times
the weight of its token on that rank (`hexpert`). The order adds only ranks
that the token is sent to (`horder`). -/
theorem moeCombine_of_moeDispatch {numRanks numTokens : Nat} {ι : Type}
    (R : MoERouting numRanks numTokens) (rows : MoERows numRanks numTokens)
    (order : Fin numRanks → Fin numTokens → ReduceOrder (Fin numRanks))
    (tokens : RankTensor numRanks (Fin numTokens × ι))
    (recv results : RankTensor numRanks (Nat × ι))
    (back : Fin numRanks → RankTensor numRanks (Fin numTokens × ι))
    (hdispatch : MoEDispatch R rows tokens recv)
    (hexpert : ∀ d p s t, rows d p = some (s, t) → ∀ j,
      results d (p, j) = R.weight s t d * recv d (p, j))
    (hback : MoEStoreBack rows results back)
    (horder : ∀ s t, ∀ d ∈ (order s t).leaves, d ∈ R.dest s t) :
    moeCombine order back =
      fun s i => (order s i.1).eval fun d => R.weight s i.1 d * tokens s i := by
  funext s ⟨t, j⟩
  simp only [moeCombine, ReduceOrder.eval_eq_sum_leaves]
  apply congrArg List.sum
  apply List.map_congr_left
  intro d hd
  obtain ⟨p, row, _⟩ := hdispatch.1.existsUnique_row s t d (horder s t d hd)
  rw [hback d p s t row j, hexpert d p s t row j, hdispatch.2 d p s t row j]

section general
variable {n t : Nat} {ι : Type}

/-- Keep the order of one token and assign every other token the empty tree. -/
private def tokenOrder (order : Fin n → Fin t → ReduceOrder (Fin n)) (s : Fin n) (tok : Fin t) :
    Fin n → Fin t → ReduceOrder (Fin n) :=
  fun s' t' => if s' = s ∧ t' = tok then order s tok else .zero

private theorem tokenOrder_self (order : Fin n → Fin t → ReduceOrder (Fin n)) (s : Fin n) (tok : Fin t) :
    tokenOrder order s tok s tok = order s tok := by simp [tokenOrder]

/-- UNSIGNED. Owner: S7.5. The selected token returns its value scaled by the sum of its route weights.
Its tree's `CoversOn` premise excludes double counting by requiring every destination exactly once.
The signed `moeCombine_of_moeDispatch` checks membership and permits repeated leaves: each
occurrence contributes again, as `dup_leaf_double_counts` in `tests/lean/dist/MoEToken.lean` shows. -/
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
  have h := moeCombine_of_moeDispatch R rows (tokenOrder order s tok) tokens recv results back
    dispatch expert store
    (by
      intro s' t' d hd
      by_cases hst : s' = s ∧ t' = tok
      · obtain ⟨rfl, rfl⟩ := hst
        rw [tokenOrder_self] at hd
        exact (cover.2 d).mp hd
      · simp [tokenOrder, hst, ReduceOrder.leaves] at hd)
  have h2 := congrFun (congrFun h s) (tok, j)
  have h1 : moeCombine order back s (tok, j) = moeCombine (tokenOrder order s tok) back s (tok, j) := by
    show (order s tok).eval _ = (tokenOrder order s tok s tok).eval _
    rw [tokenOrder_self]
  rw [h1, h2]
  dsimp only
  rw [tokenOrder_self, ReduceOrder.eval_eq_sum_of_coversOn _ cover, Finset.sum_mul]

/-- UNSIGNED. Owner: S7.5. An unrouted token has an empty weight sum. -/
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

/-- UNSIGNED. Owner: S7.5. Normalized weights on the selected token recover its input value. -/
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

end general

namespace S75Examples

private def oneRoute : MoERouting 1 1 := ⟨fun _ _ => {0},fun _ _ _ => 1⟩
private def rows (duplicate : Bool) : MoERows 1 1 := fun _ p =>
  if p = 0 ∨ (duplicate = true ∧ p = 1) then some (0,0) else none

/-- Two rows of the same destination contain the same token. Even correct
payloads in both rows cannot make this a valid dispatch. -/
theorem duplicate_dispatch (tokens : RankTensor 1 (Fin 1 × Unit)) (recv : RankTensor 1 (Nat × Unit)) :
    ¬ MoEDispatch oneRoute (rows true) tokens recv := by
  intro h
  obtain ⟨p,_,unique⟩ := h.1.existsUnique_row 0 0 0 (by simp [oneRoute])
  have h0 := unique 0 (by decide)
  have h1 := unique 1 (by decide)
  omega

theorem single_route_readback :
    let tokens : RankTensor 1 (Fin 1 × Unit) := fun _ _ => 9
    let recv : RankTensor 1 (Nat × Unit) := fun _ _ => 9
    let back : Fin 1 → RankTensor 1 (Fin 1 × Unit) := fun _ _ _ => 9
    MoEDispatch oneRoute (rows false) tokens recv ∧
      MoEStoreBack (rows false) recv back ∧
      moeCombine (fun _ _ => .input 0) back (0 : Fin 1) (0,()) = 9 := by
  refine ⟨⟨⟨?_,?_⟩,by intros; rfl⟩,by intro d p s t row j; rfl,rfl⟩
  · intro s t d _
    fin_cases s; fin_cases t; fin_cases d
    refine ⟨0,rfl,?_⟩
    intro p h
    simpa [rows] using h
  · intro d p s t _
    fin_cases d; simp [oneRoute]

end S75Examples

end VeriTile.Dist
