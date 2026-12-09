import VeriTile.Staging.Dist.ProtocolSpec

/-!
# S6.4/#63: the phase barrier

Proof of `PhaseBarrier.phaseBarrier_correct`, stated in
`VeriTile/Staging/Dist/ProtocolSpec.lean` and moved here unchanged with its proof. It stays
in staging because `Outcome`, `Realizes` and `PhaseBarrier` are staging definitions.

The proof works on every launch that `Realizes` the body; it does not use C3.

* `Inv` holds on every reachable configuration. Each member's issued emissions are a
  prefix of the emissions of its first `ph a` generations (`bodyUpTo ph`; `body` is
  `ph = phases`). A member's waits never exceed any member's arrivals (`lag`), and a
  wait that fires saw one more arrival of every member than its own earlier waits
  (`round`): the threshold `(w+1) * members.length` is reached only then, since no member
  is more than one arrival ahead of another member's waits.
* Race freedom (`Inv.drf`): every stored cell is stored once. A copy of generation `n`
  reads the peer's payload cell after the reader's generation-`n` wait, which follows the
  peer's generation-`n` arrival by a `RoundEdge`, which follows the peer's store in
  program order.
* No fault (`Inv.no_fault`): the program issues no transfer, so nothing is in flight or
  pending, and a disabled wait is a blocked group.
* `Completes` (`completes_run`): all members run the stores and arrival of a generation,
  then all wait and copy, generation by generation.
* The final memory is the reference fold of `sequentialWrites` (`Inv.final_mem`): the
  stores of a complete run are a permutation of the reference writes, which write
  distinct cells.
-/

namespace VeriTile.Dist.Protocol

open VeriTile.Triton (MemCell)
open private bumpMem from VeriTile.Dist.Exec

theorem bumpMem_nonword (w : CellWrites) (σ : DistState) (bb : Bump) (old : Nat)
    (h : ∀ p, bb.counter ≠ .word p) : bumpMem w σ bb old = σ := by
  unfold bumpMem
  split
  · rename_i p hp; exact absurd hp (h p)
  · rfl

namespace PhaseBarrier

/-! ## List helpers -/

theorem prefix_append_cases {α} {Q A B : List α} (h : Q <+: A ++ B) :
    Q <+: A ∨ ∃ R, Q = A ++ R ∧ R <+: B := by
  obtain ⟨T, hT⟩ := h
  rcases List.append_eq_append_iff.mp hT with ⟨a', rfl, -⟩ | ⟨c', rfl, rfl⟩
  · exact Or.inl ⟨a', rfl⟩
  · exact Or.inr ⟨c', rfl, ⟨T, rfl⟩⟩

theorem prefix_snoc_cases {α} {Q A B : List α} {x : α} (h : Q ++ [x] <+: A ++ B) :
    Q ++ [x] <+: A ∨ ∃ R, Q = A ++ R ∧ R ++ [x] <+: B := by
  rcases prefix_append_cases h with h | ⟨R, hR, hp⟩
  · exact Or.inl h
  · rcases List.eq_nil_or_concat R with rfl | ⟨R', y, rfl⟩
    · exact Or.inl ⟨[], by simp [hR]⟩
    · simp only [List.concat_eq_append, ← List.append_assoc] at hR hp
      obtain ⟨rfl, hxy⟩ := List.append_inj' hR rfl
      obtain rfl : x = y := by simpa using hxy
      exact Or.inr ⟨R', rfl, hp⟩

/-- The first position at which a count passes `n`. -/
theorem countP_cross {α} (L : List α) (p : α → Bool) (n : Nat) (h : n < L.countP p) :
    ∃ q, ∃ hq : q < L.length, p L[q] = true ∧ (L.take q).countP p = n := by
  induction L generalizing n with
  | nil => simp at h
  | cons x xs ih =>
    by_cases px : p x = true
    · cases n with
      | zero => exact ⟨0, by simp, px, by simp⟩
      | succ n =>
        obtain ⟨q, hq, pq, cq⟩ := ih n (by simp [List.countP_cons, px] at h; omega)
        exact ⟨q+1, by simp; omega, by simpa using pq, by simp [List.countP_cons, px, cq]⟩
    · obtain ⟨q, hq, pq, cq⟩ := ih n (by simp [List.countP_cons, px] at h; omega)
      exact ⟨q+1, by simp; omega, by simpa using pq, by simp [List.countP_cons, px, cq]⟩

/-! ## Generated code and its emissions -/

variable (b : PhaseBarrier)

/-- The arrival every member issues once per generation. -/
abbrev arrival : Bump := ⟨b.counter, .add, 1, b.release⟩

/-- Member `a` runs its first `ph a` generations. `b.body` runs all of them. -/
def entry (ph : Agent → Nat) (a : Agent) : List Instr :=
  (List.range (ph a)).flatMap fun n => b.round n a

def bodyUpTo (ph : Agent → Nat) (a : Agent) : Option (List Instr) :=
  if a ∈ b.members then some (b.entry ph a) else none

theorem body_eq : b.body = b.bodyUpTo (fun _ => b.phases) := rfl

/-- The emissions of straight-line code when every copy loads `val src`. -/
def emits (val : Addr → MemCell) (a : Agent) : List Instr → List Emission
  | [] => []
  | .emit e d :: rest => ⟨a, e, d⟩ :: emits val a rest
  | .copy src dst :: rest => ⟨a, .access .load src .plain, .noValue⟩ ::
      ⟨a, .access .store dst .plain, .store (val src)⟩ :: emits val a rest

theorem emits_append (val : Addr → MemCell) (a : Agent) (c₁ c₂ : List Instr) :
    emits val a (c₁ ++ c₂) = emits val a c₁ ++ emits val a c₂ := by
  induction c₁ with
  | nil => rfl
  | cons i rest ih => cases i <;> simp [emits, ih]

theorem emits_flatMap (val : Addr → MemCell) (a : Agent) (L : List Nat) (f : Nat → List Instr) :
    emits val a (L.flatMap f) = L.flatMap fun n => emits val a (f n) := by
  induction L with
  | nil => rfl
  | cons n L ih => simp [List.flatMap_cons, emits_append, ih]

def storeEm (a : Agent) (p : Addr) (v : MemCell) : Emission :=
  ⟨a, .access .store p .plain, .store v⟩

def loadEm (a : Agent) (p : Addr) : Emission := ⟨a, .access .load p .plain, .noValue⟩

def arrEm (a : Agent) : Emission := ⟨a, .bump b.arrival, .noValue⟩

def waitEm (a : Agent) (n : Nat) : Emission :=
  ⟨a, .wait b.counter .ge ((n+1) * b.members.length) b.acquire, .noValue⟩

def storesR (n : Nat) (a : Agent) : List Emission :=
  (List.finRange b.width).map fun k => storeEm a (b.payload n a k) (b.value n a k)

def copiesR (val : Addr → MemCell) (n : Nat) (a : Agent) : List Emission :=
  (List.finRange b.width).flatMap fun k =>
    [loadEm a (b.payload n (b.peer a) k), storeEm a (b.receipt n a k) (val (b.payload n (b.peer a) k))]

theorem emits_round (val : Addr → MemCell) (n : Nat) (a : Agent) :
    emits val a (b.round n a) = b.storesR n a ++ [b.arrEm a, b.waitEm a n] ++ b.copiesR val n a := by
  have st : ∀ L : List (Fin b.width), emits val a (L.map fun k => store (b.payload n a k) (b.value n a k)) =
      L.map fun k => storeEm a (b.payload n a k) (b.value n a k) := by
    intro L; induction L with
    | nil => rfl
    | cons k L ih => rw [List.map_cons, List.map_cons, ← ih]; rfl
  have cp : ∀ L : List (Fin b.width),
      emits val a (L.map fun k => Instr.copy (b.payload n (b.peer a) k) (b.receipt n a k)) =
      L.flatMap fun k => [loadEm a (b.payload n (b.peer a) k),
        storeEm a (b.receipt n a k) (val (b.payload n (b.peer a) k))] := by
    intro L; induction L with
    | nil => rfl
    | cons k L ih => simp [emits, loadEm, storeEm, ih]
  simp only [round, emits_append, st, cp, storesR, copiesR]
  rfl

/-- Emissions of generations `n₀ … n₀+k-1`. -/
def gens (val : Addr → MemCell) (a : Agent) (n₀ k : Nat) : List Emission :=
  (List.range' n₀ k).flatMap fun n => emits val a (b.round n a)

theorem emits_entry (val : Addr → MemCell) (ph : Agent → Nat) (a : Agent) :
    emits val a (b.entry ph a) = b.gens val a 0 (ph a) := by
  simp [entry, gens, emits_flatMap, List.range_eq_range']

theorem gens_succ (val : Addr → MemCell) (a : Agent) (n₀ k : Nat) :
    b.gens val a n₀ (k+1) = emits val a (b.round n₀ a) ++ b.gens val a (n₀+1) k := by
  simp [gens, List.range'_succ]

/-! ## Counting arrivals and waits -/

def isWait (c : Counter) : Event → Bool
  | .wait c' .. => decide (c' = c)
  | _ => false

def isArrE (x : Emission) : Bool := decide (x.event.bump? = some b.arrival)
def isWaitE (x : Emission) : Bool := isWait b.counter x.event

def arrs (Q : List Emission) : Nat := Q.countP b.isArrE
def wts (Q : List Emission) : Nat := Q.countP b.isWaitE

theorem barrier_counter_nonword {P : Type} {l : Launch P} (valid : b.Valid l) (p : Addr) :
    b.counter ≠ .word p := by
  have h := valid.barrierObject
  intro e; rw [e] at h; exact h

@[simp] theorem arrs_append (A B : List Emission) : b.arrs (A ++ B) = b.arrs A + b.arrs B := by
  simp [arrs, List.countP_append]
@[simp] theorem wts_append (A B : List Emission) : b.wts (A ++ B) = b.wts A + b.wts B := by
  simp [wts, List.countP_append]
@[simp] theorem arrs_nil : b.arrs [] = 0 := rfl
@[simp] theorem wts_nil : b.wts [] = 0 := rfl
theorem arrs_cons (x : Emission) (Q : List Emission) :
    b.arrs (x :: Q) = (if b.isArrE x then 1 else 0) + b.arrs Q := by
  simp [arrs, List.countP_cons]; split <;> omega
theorem wts_cons (x : Emission) (Q : List Emission) :
    b.wts (x :: Q) = (if b.isWaitE x then 1 else 0) + b.wts Q := by
  simp [wts, List.countP_cons]; split <;> omega

section counts
variable {b}
variable (val : Addr → MemCell) (a : Agent)

theorem arrs_storesR (n : Nat) : b.arrs (b.storesR n a) = 0 := by
  simp [arrs, storesR, List.countP_eq_zero, isArrE, storeEm, Event.bump?]
theorem wts_storesR (n : Nat) : b.wts (b.storesR n a) = 0 := by
  simp [wts, storesR, List.countP_eq_zero, isWaitE, storeEm, isWait]
theorem arrs_copiesR (n : Nat) : b.arrs (b.copiesR val n a) = 0 := by
  simp only [arrs, List.countP_eq_zero]
  intro x hx
  simp only [copiesR, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hx
  obtain ⟨_, _, rfl | rfl⟩ := hx <;> simp [isArrE, storeEm, loadEm, Event.bump?]
theorem wts_copiesR (n : Nat) : b.wts (b.copiesR val n a) = 0 := by
  simp only [wts, List.countP_eq_zero]
  intro x hx
  simp only [copiesR, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hx
  obtain ⟨_, _, rfl | rfl⟩ := hx <;> simp [isWaitE, storeEm, loadEm, isWait]

theorem isArrE_arrEm : b.isArrE (b.arrEm a) = true := by simp [isArrE, arrEm, Event.bump?]
theorem isWaitE_arrEm : b.isWaitE (b.arrEm a) = false := by simp [isWaitE, arrEm, isWait]
theorem isArrE_waitEm (n : Nat) : b.isArrE (b.waitEm a n) = false := by simp [isArrE, waitEm, Event.bump?]
theorem isWaitE_waitEm (n : Nat) : b.isWaitE (b.waitEm a n) = true := by simp [isWaitE, waitEm, isWait]

theorem arrs_round (n : Nat) : b.arrs (emits val a (b.round n a)) = 1 := by
  simp [emits_round, arrs_storesR, arrs_copiesR, arrs_cons, isArrE_arrEm, isArrE_waitEm]
theorem wts_round (n : Nat) : b.wts (emits val a (b.round n a)) = 1 := by
  simp [emits_round, wts_storesR, wts_copiesR, wts_cons, isWaitE_arrEm, isWaitE_waitEm]

end counts

theorem prefix_pair {α} {R : List α} {x y : α} (h : R <+: [x, y]) : R = [] ∨ R = [x] ∨ R = [x, y] := by
  obtain ⟨T, hT⟩ := h
  rcases R with _ | ⟨r₁, _ | ⟨r₂, R⟩⟩
  · exact Or.inl rfl
  · simp at hT; exact Or.inr (Or.inl (by rw [hT.1]))
  · simp at hT; obtain ⟨rfl, rfl, h⟩ := hT
    rcases R with _ | _
    · exact Or.inr (Or.inr rfl)
    · simp at h

theorem mem_of_snoc_prefix {α} {Q L : List α} {x : α} (h : Q ++ [x] <+: L) : x ∈ L :=
  h.subset (by simp)

section static
variable {b}
variable (val : Addr → MemCell) (a : Agent)

theorem arrs_le_of_prefix {Q L : List Emission} (h : Q <+: L) : b.arrs Q ≤ b.arrs L :=
  h.sublist.countP_le
theorem wts_le_of_prefix {Q L : List Emission} (h : Q <+: L) : b.wts Q ≤ b.wts L :=
  h.sublist.countP_le

theorem not_wait_storesR {n : Nat} {x : Emission} (h : x ∈ b.storesR n a) : b.isWaitE x = false := by
  simp only [storesR, List.mem_map] at h
  obtain ⟨_, _, rfl⟩ := h; simp [isWaitE, storeEm, isWait]
theorem not_wait_copiesR {n : Nat} {x : Emission} (h : x ∈ b.copiesR val n a) : b.isWaitE x = false := by
  simp only [copiesR, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at h
  obtain ⟨_, _, rfl | rfl⟩ := h <;> simp [isWaitE, storeEm, loadEm, isWait]

/-- Inside one generation: nothing, the stores and the arrival, or also the wait. -/
theorem round_prefix {n : Nat} {Q : List Emission} (h : Q <+: emits val a (b.round n a)) :
    (b.arrs Q = 0 ∧ b.wts Q = 0) ∨ (b.arrs Q = 1 ∧ b.wts Q = 0 ∧ ∀ e ∈ b.storesR n a, e ∈ Q) ∨
      (b.arrs Q = 1 ∧ b.wts Q = 1 ∧ ∀ e ∈ b.storesR n a, e ∈ Q) := by
  rw [emits_round] at h
  rcases prefix_append_cases h with h | ⟨R, rfl, hR⟩
  · rcases prefix_append_cases h with h | ⟨R, rfl, hR⟩
    · left
      have h1 := arrs_le_of_prefix (b := b) h; have h2 := wts_le_of_prefix (b := b) h
      rw [arrs_storesR] at h1; rw [wts_storesR] at h2; omega
    · rcases prefix_pair hR with rfl | rfl | rfl
      · left; simp [arrs_storesR, wts_storesR]
      · right; left
        refine ⟨?_, ?_, fun e he => by simp [he]⟩ <;>
          simp [arrs_storesR, wts_storesR, arrs_cons, wts_cons, isArrE_arrEm, isWaitE_arrEm]
      · right; right
        refine ⟨?_, ?_, fun e he => by simp [he]⟩ <;>
          simp [arrs_storesR, wts_storesR, arrs_cons, wts_cons, isArrE_arrEm, isWaitE_arrEm,
            isArrE_waitEm, isWaitE_waitEm]
  · right; right
    have h1 := arrs_le_of_prefix (b := b) hR; have h2 := wts_le_of_prefix (b := b) hR
    rw [arrs_copiesR] at h1; rw [wts_copiesR] at h2
    refine ⟨?_, ?_, fun e he => by simp [he]⟩ <;>
      simp [arrs_storesR, wts_storesR, arrs_cons, wts_cons, isArrE_arrEm, isWaitE_arrEm,
        isArrE_waitEm, isWaitE_waitEm] <;> omega

theorem round_wait {n : Nat} {Q : List Emission} {x : Emission}
    (h : Q ++ [x] <+: emits val a (b.round n a)) (w : b.isWaitE x = true) :
    x = b.waitEm a n ∧ b.arrs Q = 1 ∧ b.wts Q = 0 := by
  rw [emits_round] at h
  rcases prefix_snoc_cases h with h | ⟨R, rfl, hR⟩
  · rcases prefix_snoc_cases h with h | ⟨R, rfl, hR⟩
    · rw [not_wait_storesR a (mem_of_snoc_prefix h)] at w; cases w
    · rcases prefix_pair hR with h | h | h
      · simp at h
      · have : R = [] ∧ x = b.arrEm a := by rcases R with _ | ⟨r, R⟩ <;> simp_all
        obtain ⟨rfl, rfl⟩ := this; rw [isWaitE_arrEm] at w; cases w
      · have : R = [b.arrEm a] ∧ x = b.waitEm a n := by
          rcases R with _ | ⟨r, _ | ⟨r₂, R⟩⟩ <;> simp_all
        obtain ⟨rfl, rfl⟩ := this
        exact ⟨rfl, by simp [arrs_storesR, arrs_cons, isArrE_arrEm],
          by simp [wts_storesR, wts_cons, isWaitE_arrEm]⟩
  · rw [not_wait_copiesR val a (mem_of_snoc_prefix hR)] at w; cases w

theorem round_load {n : Nat} {Q : List Emission} {x : Emission}
    (h : Q ++ [x] <+: emits val a (b.round n a)) {p : Addr} {m : Mode}
    (ld : x.event = .access .load p m) :
    (∃ k, p = b.payload n (b.peer a) k) ∧ b.wts Q = 1 := by
  rw [emits_round] at h
  rcases prefix_snoc_cases h with h | ⟨R, rfl, hR⟩
  · rcases prefix_snoc_cases h with h | ⟨R, rfl, hR⟩
    · have hx := mem_of_snoc_prefix h
      simp only [storesR, List.mem_map] at hx
      obtain ⟨_, _, rfl⟩ := hx; simp [storeEm] at ld
    · have hx := mem_of_snoc_prefix hR
      simp [arrEm, waitEm] at hx
      rcases hx with rfl | rfl <;> simp at ld
  · have hx := mem_of_snoc_prefix hR
    simp only [copiesR, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hx
    obtain ⟨k, _, rfl | rfl⟩ := hx
    · simp [loadEm] at ld
      have h2 := wts_le_of_prefix (b := b) ((List.prefix_append R _).trans hR)
      rw [wts_copiesR] at h2
      refine ⟨⟨k, ld.1.symm⟩, ?_⟩
      simp [wts_storesR, wts_cons, isWaitE_arrEm, isWaitE_waitEm]; omega
    · simp [storeEm] at ld

/-- Arrivals never run more than one ahead of waits. -/
theorem gens_lag (n₀ k : Nat) {Q : List Emission} (h : Q <+: b.gens val a n₀ k) :
    b.arrs Q ≤ b.wts Q + 1 := by
  induction k generalizing n₀ Q with
  | zero => simp [gens] at h; subst h; simp
  | succ k ih =>
    rw [gens_succ] at h
    rcases prefix_append_cases h with h | ⟨R, rfl, hR⟩
    · rcases round_prefix val a h with ⟨h1, h2⟩ | ⟨h1, h2, -⟩ | ⟨h1, h2, -⟩ <;> omega
    · have := ih _ hR; simp [arrs_round, wts_round]; omega

/-- The wait after `w` waits is the generation-`n₀+w` wait, after its arrival. -/
theorem gens_wait (n₀ k : Nat) {Q : List Emission} {x : Emission} (h : Q ++ [x] <+: b.gens val a n₀ k)
    (w : b.isWaitE x = true) : x = b.waitEm a (n₀ + b.wts Q) ∧ b.arrs Q = b.wts Q + 1 := by
  induction k generalizing n₀ Q with
  | zero => simp [gens] at h
  | succ k ih =>
    rw [gens_succ] at h
    rcases prefix_snoc_cases h with h | ⟨R, rfl, hR⟩
    · obtain ⟨rfl, h1, h2⟩ := round_wait val a h w
      exact ⟨by rw [h2, Nat.add_zero], by omega⟩
    · obtain ⟨rfl, h1⟩ := ih _ hR
      refine ⟨?_, ?_⟩
      · simp [wts_round]; congr 1; omega
      · simp [arrs_round, wts_round]; omega

/-- After the arrival of generation `n`, its stores have been issued. -/
theorem gens_stores (n₀ k : Nat) {Q : List Emission} (h : Q <+: b.gens val a n₀ k) {n : Nat}
    (lo : n₀ ≤ n) (arr : n + 1 ≤ n₀ + b.arrs Q) : ∀ e ∈ b.storesR n a, e ∈ Q := by
  induction k generalizing n₀ Q with
  | zero => simp [gens] at h; subst h; simp at arr; omega
  | succ k ih =>
    rw [gens_succ] at h
    rcases prefix_append_cases h with h | ⟨R, rfl, hR⟩
    · rcases round_prefix val a h with ⟨h1, -⟩ | ⟨h1, -, st⟩ | ⟨h1, -, st⟩
      · omega
      · obtain rfl : n = n₀ := by omega
        exact st
      · obtain rfl : n = n₀ := by omega
        exact st
    · by_cases e : n = n₀
      · subst e; intro x hx; rw [emits_round]; simp [hx]
      · intro x hx
        exact List.mem_append_right _ (ih (n₀ + 1) hR (by omega) (by simp [arrs_round] at arr; omega) x hx)

/-- A load of generation `n` follows that generation's wait. -/
theorem gens_load (n₀ k : Nat) {Q : List Emission} {x : Emission} (h : Q ++ [x] <+: b.gens val a n₀ k)
    {p : Addr} {m : Mode} (ld : x.event = .access .load p m) :
    ∃ n kk, n₀ ≤ n ∧ n < n₀ + k ∧ p = b.payload n (b.peer a) kk ∧ n + 1 ≤ n₀ + b.wts Q := by
  induction k generalizing n₀ Q with
  | zero => simp [gens] at h
  | succ k ih =>
    rw [gens_succ] at h
    rcases prefix_snoc_cases h with h | ⟨R, rfl, hR⟩
    · obtain ⟨⟨kk, rfl⟩, w⟩ := round_load val a h ld
      exact ⟨n₀, kk, le_refl _, by omega, rfl, by omega⟩
    · obtain ⟨n, kk, h1, h2, h3, h4⟩ := ih _ hR
      exact ⟨n, kk, by omega, by omega, h3, by simp [wts_round]; omega⟩

/-- Every counter write in the generated code is an arrival. -/
theorem gens_bump (n₀ k : Nat) {x : Emission} (h : x ∈ b.gens val a n₀ k) {bb : Bump}
    (hb : x.event.bump? = some bb) : x = b.arrEm a ∧ bb = b.arrival := by
  simp only [gens, List.mem_flatMap, emits_round, List.mem_append, List.mem_cons, List.not_mem_nil,
    or_false] at h
  obtain ⟨n, -, ((hx | rfl | rfl) | hx)⟩ := h
  · simp only [storesR, List.mem_map] at hx; obtain ⟨_, _, rfl⟩ := hx; simp [storeEm, Event.bump?] at hb
  · simp [arrEm, Event.bump?] at hb; exact ⟨rfl, hb.symm⟩
  · simp [waitEm, Event.bump?] at hb
  · simp only [copiesR, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hx
    obtain ⟨_, _, rfl | rfl⟩ := hx <;> simp [loadEm, storeEm, Event.bump?] at hb

end static

/-! ## Histories -/

def issuedBy (a : Agent) (h : History) : List Emission :=
  h.filterMap fun o => match o with
    | .issued p x => if p = a then some x else none
    | _ => none

def storeOf (x : Emission) : Option (Addr × MemCell) :=
  match x.event, x.data with
  | .access .store p _, .store v => some (p, v)
  | _, _ => none

def storesE (Q : List Emission) : List (Addr × MemCell) := Q.filterMap storeOf

def storesOf (h : History) : List (Addr × MemCell) :=
  h.filterMap fun o => match o with
    | .issued _ x => storeOf x
    | _ => none

def Shaped (h : History) : Prop :=
  ∀ o ∈ h, (∃ a, o = .segment a ∅ ∅) ∨ ∃ a x, o = .issued a x ∧ x.actor = a

@[simp] theorem issuedBy_nil (a : Agent) : issuedBy a [] = [] := rfl
@[simp] theorem storesOf_nil : storesOf [] = [] := rfl

theorem issuedBy_append (a : Agent) (h h' : History) :
    issuedBy a (h ++ h') = issuedBy a h ++ issuedBy a h' := by simp [issuedBy]
theorem storesOf_append (h h' : History) : storesOf (h ++ h') = storesOf h ++ storesOf h' := by
  simp [storesOf]
@[simp] theorem issuedBy_segment (a b : Agent) (r w : Set Addr) : issuedBy a [.segment b r w] = [] := rfl
@[simp] theorem storesOf_segment (b : Agent) (r w : Set Addr) : storesOf [.segment b r w] = [] := rfl
theorem issuedBy_issued (a b : Agent) (x : Emission) :
    issuedBy a [.issued b x] = if b = a then [x] else [] := by
  by_cases h : b = a <;> simp [issuedBy, h]
@[simp] theorem storesOf_issued (b : Agent) (x : Emission) :
    storesOf [.issued b x] = (storeOf x).toList := by
  rcases hx : storeOf x with _ | v <;> simp [storesOf, hx]
@[simp] theorem issuedBy_delivered (a b : Agent) (t : Transfer) (n : Nat) :
    issuedBy a [.delivered b t n] = [] := rfl
@[simp] theorem storesOf_delivered (b : Agent) (t : Transfer) (n : Nat) :
    storesOf [.delivered b t n] = [] := rfl

theorem issuedBy_prefix {a : Agent} {h h' : History} (p : h <+: h') : issuedBy a h <+: issuedBy a h' :=
  p.filterMap _

theorem storesOf_eq_flatMap (h : History) :
    storesOf h = h.flatMap fun o => match o with | .issued _ x => (storeOf x).toList | _ => [] := by
  induction h with
  | nil => rfl
  | cons o h ih =>
    rw [show o :: h = [o] ++ h from rfl, storesOf_append, List.flatMap_append, ih]
    cases o with
    | issued p x => rcases hx : storeOf x with _ | v <;> simp [hx]
    | _ => simp

/-! ## Perm and sum helpers -/

theorem flatMap_append_perm {α β} (L : List α) (f g : α → List β) :
    (L.flatMap fun x => f x ++ g x).Perm (L.flatMap f ++ L.flatMap g) := by
  induction L with
  | nil => simp
  | cons x L ih =>
    simp only [List.flatMap_cons, List.append_assoc]
    refine List.Perm.append_left _ ?_
    refine (List.Perm.append_left _ ih).trans ?_
    exact List.perm_append_comm_assoc _ _ _

theorem flatMap_comm_perm {α β γ} (M : List α) (N : List β) (f : α → β → List γ) :
    (M.flatMap fun x => N.flatMap (f x)).Perm (N.flatMap fun n => M.flatMap fun x => f x n) := by
  induction M with
  | nil => simp
  | cons x M ih =>
    simp only [List.flatMap_cons]
    exact (List.Perm.append_left _ ih).trans (flatMap_append_perm N (f x) _).symm

theorem sum_indicator (M : List Agent) (nd : M.Nodup) (z : Agent) :
    (M.map fun y => if z = y then 1 else 0).sum = if z ∈ M then 1 else 0 := by
  induction M with
  | nil => simp
  | cons y M ih =>
    have nd' := List.nodup_cons.mp nd
    simp only [List.map_cons, List.sum_cons, ih nd'.2, List.mem_cons]
    by_cases e : z = y
    · subst e; simp [nd'.1]
    · simp [e]

theorem sum_lt (M : List Agent) (f : Agent → Nat) (r : Nat) (hle : ∀ z ∈ M, f z ≤ r)
    {y : Agent} (hy : y ∈ M) (hlt : f y < r) : (M.map f).sum < M.length * r := by
  induction M with
  | nil => simp at hy
  | cons z M ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    by_cases e : y = z
    · subst e
      have : (M.map f).sum ≤ M.length * r := by
        have := List.sum_le_card_nsmul (M.map f) r (by simpa using fun z hz => hle z (by simp [hz]))
        simpa using this
      omega
    · have := ih (fun z hz => hle z (by simp [hz])) (by simpa [e] using hy)
      have := hle z (by simp)
      omega

theorem foldl_put_cell (w : CellWrites) (L : List (Addr × MemCell)) (nd : (L.map Prod.fst).Nodup)
    (σ : DistState) {p : Addr} {v : MemCell} (mem : (p, v) ∈ L) :
    (L.foldl (fun m pv => w.put m pv.1 pv.2) σ).cell p = v := by
  have frame : ∀ (L : List (Addr × MemCell)) σ, p ∉ L.map Prod.fst →
      (L.foldl (fun m pv => w.put m pv.1 pv.2) σ).cell p = σ.cell p := by
    intro L
    induction L with
    | nil => intro σ _; rfl
    | cons q L ih =>
      intro σ hp
      simp only [List.map_cons, List.mem_cons, not_or] at hp
      simp only [List.foldl_cons]
      rw [ih _ hp.2, w.read_other _ _ _ _ hp.1]
  induction L generalizing σ with
  | nil => simp at mem
  | cons q L ih =>
    simp only [List.map_cons, List.nodup_cons] at nd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp mem with rfl | mem
    · rw [frame _ _ nd.1, w.read_same]
    · exact ih nd.2 _ mem

theorem foldl_put_perm (w : CellWrites) {L L' : List (Addr × MemCell)} (pm : L.Perm L')
    (nd : (L.map Prod.fst).Nodup) (σ : DistState) :
    L.foldl (fun m pv => w.put m pv.1 pv.2) σ = L'.foldl (fun m pv => w.put m pv.1 pv.2) σ := by
  refine pm.foldl_eq' (fun x hx y hy z => ?_) σ
  by_cases e : x.1 = y.1
  · rw [List.inj_on_of_nodup_map nd hx hy e]
  · exact w.commute _ _ _ _ _ e

theorem nodup_of_subperm {α} {L L' : List α} (h : L.Subperm L') (nd : L'.Nodup) : L.Nodup := by
  obtain ⟨l, hp, hs⟩ := h
  exact hp.nodup_iff.mp (hs.nodup nd)

theorem flatMap_perm_of {α β} (L : List α) {f g : α → List β} (h : ∀ x ∈ L, (f x).Perm (g x)) :
    (L.flatMap f).Perm (L.flatMap g) := by
  induction L with
  | nil => simp
  | cons x L ih =>
    simp only [List.flatMap_cons]
    exact (h x (by simp)).append (ih fun y hy => h y (by simp [hy]))

theorem flatMap_sublist_of {α β} (L : List α) {f g : α → List β} (h : ∀ x ∈ L, (f x).Sublist (g x)) :
    (L.flatMap f).Sublist (L.flatMap g) := by
  induction L with
  | nil => simp
  | cons x L ih =>
    simp only [List.flatMap_cons]
    exact (h x (by simp)).append (ih fun y hy => h y (by simp [hy]))

theorem flatMap_single {β} (M : List Agent) (nd : M.Nodup) {p : Agent} (hp : p ∈ M) (L : List β) :
    (M.flatMap fun a => if p = a then L else []) = L := by
  induction M with
  | nil => simp at hp
  | cons y M ih =>
    have nd' := List.nodup_cons.mp nd
    simp only [List.flatMap_cons]
    by_cases e : p = y
    · subst e
      have : (M.flatMap fun a => if p = a then L else []) = [] := by
        simp only [List.flatMap_eq_nil_iff, ite_eq_right_iff]
        intro a ha e; subst e; exact absurd ha nd'.1
      simp [this]
    · simp [e, ih nd'.2 (by simpa [e] using hp)]

theorem storesE_append (A B : List Emission) : storesE (A ++ B) = storesE A ++ storesE B := by
  simp [storesE]

/-- The stores of a history interleave the stores issued by each member. -/
theorem storesOf_perm (M : List Agent) (nd : M.Nodup) (h : History)
    (hm : ∀ a x, Occurrence.issued a x ∈ h → a ∈ M) :
    (storesOf h).Perm (M.flatMap fun a => storesE (issuedBy a h)) := by
  induction h with
  | nil => simp [storesE]
  | cons o h ih =>
    have ih := ih fun a x hx => hm a x (by simp [hx])
    rw [show o :: h = [o] ++ h from rfl, storesOf_append]
    simp only [issuedBy_append, storesE_append]
    refine List.Perm.trans ?_ (flatMap_append_perm M _ _).symm
    refine List.Perm.append ?_ ih
    cases o with
    | segment a r w => simp [storesE]
    | issued p x =>
      simp only [issuedBy_issued, storesOf_issued]
      have : (M.flatMap fun a => storesE (if p = a then [x] else [])) =
          M.flatMap fun a => if p = a then storesE [x] else [] := by
        congr 1; funext a; split <;> rfl
      rw [this, flatMap_single M nd (hm p x (by simp))]
      rcases hx : storeOf x with _ | v <;> simp [storesE, hx]
    | delivered a t n => simp [storesE]

section stores
variable {b}
variable (val : Addr → MemCell) (a : Agent)

theorem storesE_round (n : Nat) : storesE (emits val a (b.round n a)) =
    (List.finRange b.width).map (fun k => (b.payload n a k, b.value n a k)) ++
      (List.finRange b.width).map (fun k => (b.receipt n a k, val (b.payload n (b.peer a) k))) := by
  have st : ∀ L : List (Fin b.width), storesE (L.map fun k => storeEm a (b.payload n a k) (b.value n a k)) =
      L.map fun k => (b.payload n a k, b.value n a k) := by
    intro L; induction L with
    | nil => rfl
    | cons k L ih => simp [storesE, storeOf, storeEm] at ih ⊢ <;> exact ih
  have cp : ∀ L : List (Fin b.width), storesE (L.flatMap fun k =>
      [loadEm a (b.payload n (b.peer a) k), storeEm a (b.receipt n a k) (val (b.payload n (b.peer a) k))]) =
      L.map fun k => (b.receipt n a k, val (b.payload n (b.peer a) k)) := by
    intro L; induction L with
    | nil => rfl
    | cons k L ih =>
      simp only [List.flatMap_cons, storesE_append, ih, List.map_cons]
      rfl
  rw [emits_round, storesE_append, storesE_append, storesR, st, copiesR, cp]
  simp [storesE, storeOf, arrEm, waitEm]

theorem storesE_gens (n₀ k : Nat) : storesE (b.gens val a n₀ k) =
    (List.range' n₀ k).flatMap fun n =>
      (List.finRange b.width).map (fun kk => (b.payload n a kk, b.value n a kk)) ++
        (List.finRange b.width).map (fun kk => (b.receipt n a kk, val (b.payload n (b.peer a) kk))) := by
  induction k generalizing n₀ with
  | zero => rfl
  | succ k ih => rw [gens_succ, storesE_append, ih, storesE_round, List.range'_succ, List.flatMap_cons]

end stores

theorem gens_prefix (val : Addr → MemCell) (a : Agent) {k K : Nat} (h : k ≤ K) :
    b.gens val a 0 k <+: b.gens val a 0 K := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
  refine ⟨(List.range' k d).flatMap fun n => emits val a (b.round n a), ?_⟩
  simp only [gens, ← List.flatMap_append]
  rw [show List.range' 0 k ++ List.range' k d = List.range' 0 (k+d) by
    simpa using (List.range'_append_1 (s := 0) (m := k) (n := d))]

/-- Reference values: the cell each reference write leaves. -/
def refVal (w : CellWrites) (s : DistState) (p : Addr) : MemCell :=
  (b.sequentialWrites.foldl (fun m pv => w.put m pv.1 pv.2) s).cell p

theorem mem_seq_payload {n : Nat} (hn : n < b.phases) {a : Agent} (ha : a ∈ b.members) (k : Fin b.width) :
    (b.payload n a k, b.value n a k) ∈ b.sequentialWrites := by
  simp only [sequentialWrites, List.mem_flatMap, List.mem_range, List.mem_append, List.mem_map]
  exact ⟨n, hn, Or.inl ⟨a, ha, k, List.mem_finRange k, rfl⟩⟩

theorem mem_seq_receipt {n : Nat} (hn : n < b.phases) {a : Agent} (ha : a ∈ b.members) (k : Fin b.width) :
    (b.receipt n a k, b.value n (b.peer a) k) ∈ b.sequentialWrites := by
  simp only [sequentialWrites, List.mem_flatMap, List.mem_range, List.mem_append, List.mem_map]
  exact ⟨n, hn, Or.inr ⟨a, ha, k, List.mem_finRange k, rfl⟩⟩

/-- With every member running all generations, the issued stores are the reference writes. -/
theorem all_stores_perm {P : Type} {l : Launch P} (valid : b.Valid l) (s : DistState) :
    (b.members.flatMap fun a => storesE (b.gens (b.refVal l.cells s) a 0 b.phases)).Perm
      b.sequentialWrites := by
  have nd := valid.separate
  simp only [storesE_gens]
  refine (flatMap_comm_perm _ _ _).trans ?_
  rw [← List.range_eq_range', sequentialWrites]
  refine flatMap_perm_of _ fun n hn => ?_
  refine (flatMap_append_perm _ _ _).trans (List.Perm.append_left _ ?_)
  refine List.Perm.of_eq (List.flatMap_congr fun a ha => ?_)
  refine List.map_congr_left fun k _ => ?_
  rw [refVal, foldl_put_cell _ _ nd _ (mem_seq_payload b (List.mem_range.mp hn)
    (valid.participatingPeer a ha) k)]

/-- Stores of members running at most all generations are a sub-multiset of the reference writes. -/
theorem stores_subperm {P : Type} {l : Launch P} (valid : b.Valid l) (s : DistState)
    (ph : Agent → Nat) (hph : ∀ a, ph a ≤ b.phases) (Q : Agent → List Emission)
    (hQ : ∀ a ∈ b.members, Q a <+: b.gens (b.refVal l.cells s) a 0 (ph a)) :
    (b.members.flatMap fun a => storesE (Q a)).Subperm b.sequentialWrites := by
  refine List.Sublist.subperm ?_ |>.trans (all_stores_perm b valid s).subperm
  refine flatMap_sublist_of _ fun a ha => ?_
  exact (((hQ a ha).trans (gens_prefix b _ a (hph a))).sublist).filterMap _

/-! ## The invariant of reachable configurations -/

/-- Where an agent's cursor stands in its remaining code. -/
def CursorAt {P : Type} (encode : List Instr → P) (a : Agent) (code : List Instr) :
    Option (Cursor P) → Prop
  | none => code = []
  | some (.ready pc) => pc = encode code
  | some (.waiting h t k) => nextAction a encode code = .emitGroup h t k

theorem cursorAt_next {P : Type} (encode : List Instr → P) (a : Agent) (code : List Instr) :
    CursorAt encode a code (nextAction a encode code).cursor := by
  cases code with
  | nil => rfl
  | cons i rest => cases i <;> rfl

section inv
variable {P : Type} (l : Launch P) (s : DistState) (ph : Agent → Nat) (enc : Agent → List Instr → P)

/-- The reference value of a cell. -/
abbrev rv : Addr → MemCell := b.refVal l.cells s

structure Inv (c : Config P) : Prop where
  pending : c.pending = []
  outside : ∀ a, a ∉ b.members → c.pc a = none ∧ issuedBy a c.history = []
  agents : ∀ a ∈ b.members, ∃ code, Suffix (b.entry ph a) code ∧ CursorAt (enc a) a code (c.pc a) ∧
    issuedBy a c.history ++ emits (b.rv l s) a code = emits (b.rv l s) a (b.entry ph a)
  shape : Shaped c.history
  mem : c.mem = (storesOf c.history).foldl (fun m pv => l.cells.put m pv.1 pv.2) s
  lag : ∀ x ∈ b.members, ∀ y ∈ b.members, b.wts (issuedBy x c.history) ≤ b.arrs (issuedBy y c.history)
  round : ∀ q a x, c.history[q]? = some (.issued a x) → b.isWaitE x = true →
    ∀ y ∈ b.members, b.wts (issuedBy a (c.history.take q)) + 1 ≤ b.arrs (issuedBy y (c.history.take q))

variable {b l s ph enc}

theorem Inv.issued_prefix {c : Config P} (inv : b.Inv l s ph enc c) {a : Agent} (ha : a ∈ b.members) :
    issuedBy a c.history <+: b.gens (b.rv l s) a 0 (ph a) := by
  obtain ⟨code, -, -, eq⟩ := inv.agents a ha
  rw [← emits_entry, ← eq]; exact List.prefix_append _ _

theorem Inv.issued_mem {c : Config P} (inv : b.Inv l s ph enc c) {a : Agent} {x : Emission}
    (hx : Occurrence.issued a x ∈ c.history) : a ∈ b.members := by
  by_contra ha
  have := (inv.outside a ha).2
  have : x ∈ issuedBy a c.history := List.mem_filterMap.mpr ⟨_, hx, by simp⟩
  simp_all

theorem Inv.stores_nodup (valid : b.Valid l) (hph : ∀ a, ph a ≤ b.phases) {c : Config P}
    (inv : b.Inv l s ph enc c) : ((storesOf c.history).map Prod.fst).Nodup := by
  have pm := storesOf_perm b.members valid.uniqueMembers c.history fun a x hx => inv.issued_mem hx
  have sub := pm.subperm.trans (stores_subperm b valid s ph hph _ fun a ha => inv.issued_prefix ha)
  obtain ⟨l', hp, hs⟩ := sub
  exact (hp.map Prod.fst).nodup_iff.mp ((hs.map Prod.fst).nodup valid.separate)

theorem mem_storesOf {h : History} {a : Agent} {x : Emission} (hx : x ∈ issuedBy a h)
    {pv : Addr × MemCell} (st : storeOf x = some pv) : pv ∈ storesOf h := by
  obtain ⟨o, ho, e⟩ := List.mem_filterMap.mp hx
  refine List.mem_filterMap.mpr ⟨o, ho, ?_⟩
  cases o with
  | issued p y => simp only at e; split at e <;> simp_all
  | _ => simp at e

end inv

/-! ## Allowed instructions -/

inductive Allowed {P : Type} (l : Launch P) (a : Agent) : Instr → Prop
  | store (p : Addr) (v : MemCell) (acc : AccessibleAt l.symm a p) :
      Allowed l a (.emit (.access .store p .plain) (.store v))
  | arrive : Allowed l a (.emit (.bump b.arrival) .noValue)
  | wait (thr : Nat) : Allowed l a (.emit (.wait b.counter .ge thr b.acquire) .noValue)
  | copy (src dst : Addr) (h₁ : AccessibleAt l.symm a src) (h₂ : AccessibleAt l.symm a dst) :
      Allowed l a (.copy src dst)

theorem allowed_entry {P : Type} {l : Launch P} (valid : b.Valid l) {ph : Agent → Nat}
    (hph : ∀ a, ph a ≤ b.phases) {a : Agent} (ha : a ∈ b.members) :
    ∀ i ∈ b.entry ph a, b.Allowed l a i := by
  intro i hi
  simp only [entry, List.mem_flatMap, List.mem_range, round, List.mem_append, List.mem_map,
    List.mem_cons, List.not_mem_nil, or_false] at hi
  obtain ⟨n, hn, ((⟨k, -, rfl⟩ | rfl | rfl) | ⟨k, -, rfl⟩)⟩ := hi
  · exact .store _ _ (valid.storage n (by have := hph a; omega) a ha k).1
  · exact .arrive
  · exact .wait _
  · have st := valid.storage n (by have := hph a; omega) a ha k
    exact .copy _ _ st.2.1 st.2.2

theorem allowed_suffix {P : Type} {l : Launch P} {a : Agent} {entry code : List Instr}
    (suf : Suffix entry code) (ok : ∀ i ∈ entry, b.Allowed l a i) : ∀ i ∈ code, b.Allowed l a i := by
  induction suf with
  | start => exact ok
  | emit _ ih => exact fun i hi => ih i (by simp [hi])
  | copy v _ ih =>
    intro i hi
    rcases List.mem_cons.mp hi with rfl | hi
    · have h := ih (.copy _ _) (List.mem_cons.mpr (Or.inl rfl))
      cases h with
      | copy _ _ _ h₂ => exact .store _ _ h₂
    · exact ih i (by simp [hi])

/-! ## Counting the barrier counter -/

theorem count_nonword (m : Machine) (init : Counter → Nat) {cnt : Counter} (h : ∀ p, cnt ≠ .word p) :
    m.count? init cnt = some (Counter.value init m.trace cnt) := by
  cases cnt with
  | word p => exact absurd rfl (h p)
  | _ => rfl

theorem value_count (init : Counter → Nat) (tr : Trace)
    (hb : ∀ ae ∈ tr, ∀ bb, ae.2.bump? = some bb → bb = b.arrival) :
    Counter.value init tr b.counter =
      init b.counter + tr.countP (fun ae => decide (ae.2.bump? = some b.arrival)) := by
  unfold Counter.value
  generalize init b.counter = v
  induction tr generalizing v with
  | nil => simp
  | cons ae tr ih =>
    simp only [List.foldl_cons, List.countP_cons]
    rw [ih (fun x hx => hb x (by simp [hx])) _]
    cases hx : ae.2.bump? with
    | none => simp
    | some bb =>
      obtain rfl := hb ae (by simp) bb hx
      simp [SignalOp.apply]
      show v + 1 + List.countP (fun ae => decide (ae.2.bump? = some b.arrival)) tr =
        v + (List.countP (fun ae => decide (ae.2.bump? = some b.arrival)) tr + 1)
      omega


theorem sum_single (M : List Agent) (nd : M.Nodup) {z : Agent} (hz : z ∈ M) (t : Nat) :
    (M.map fun y => if z = y then t else 0).sum = t := by
  induction M with
  | nil => simp at hz
  | cons y M ih =>
    have nd' := List.nodup_cons.mp nd
    simp only [List.map_cons, List.sum_cons]
    by_cases e : z = y
    · subst e
      have : (M.map fun y => if z = y then t else 0).sum = 0 := by
        rw [List.sum_eq_zero]; intro x hx; simp only [List.mem_map] at hx
        obtain ⟨y, hy, rfl⟩ := hx; rw [if_neg]; rintro rfl; exact nd'.1 hy
      simp [this]
    · simp [e, ih nd'.2 (by simpa [e] using hz)]

theorem arrivals_total (M : List Agent) (nd : M.Nodup) (h : History) (sh : Shaped h)
    (hm : ∀ a x, Occurrence.issued a x ∈ h → a ∈ M) :
    (h.filterMap Occurrence.event?).countP (fun ae => decide (ae.2.bump? = some b.arrival)) =
      (M.map fun y => b.arrs (issuedBy y h)).sum := by
  induction h with
  | nil => simp
  | cons o h ih =>
    have ih := ih (fun o ho => sh o (by simp [ho])) (fun a x hx => hm a x (by simp [hx]))
    rcases sh o (by simp) with ⟨a, rfl⟩ | ⟨a, x, rfl, hx⟩
    · simpa [issuedBy, Occurrence.event?] using ih
    · have ha := hm a x (by simp)
      have e : ∀ y, issuedBy y (.issued a x :: h) = (if a = y then [x] else []) ++ issuedBy y h := by
        intro y; rw [show Occurrence.issued a x :: h = [.issued a x] ++ h from rfl, issuedBy_append,
          issuedBy_issued]
      simp only [e, arrs_append]
      rw [List.sum_map_add]
      have : (M.map fun y => b.arrs (if a = y then [x] else [])).sum =
          (M.map fun y => if a = y then b.arrs [x] else 0).sum := by
        congr 1; apply List.map_congr_left; intro y _; split <;> rfl
      rw [this, sum_single M nd ha, ← ih]
      simp [Occurrence.event?, List.countP_cons, arrs, isArrE, hx]
      omega


/-! ## Preservation -/

section preserve
variable {b}
variable {P : Type} {l : Launch P} {s : DistState} {ph : Agent → Nat} {enc : Agent → List Instr → P}

theorem issuedBy_snoc_issued (y a : Agent) (h : History) (x : Emission) :
    issuedBy y (h ++ [.issued a x]) = issuedBy y h ++ if a = y then [x] else [] := by
  rw [issuedBy_append, issuedBy_issued]

theorem issuedBy_snoc_segment (y a : Agent) (h : History) :
    issuedBy y (h ++ [.segment a ∅ ∅]) = issuedBy y h := by
  rw [issuedBy_append, issuedBy_segment, List.append_nil]

/-- One appended occurrence of member `a`. -/
theorem Inv.snoc {c c' : Config P} (inv : b.Inv l s ph enc c) {a : Agent} (ha : a ∈ b.members)
    {o : Occurrence} {cur : Option (Cursor (P))}
    (hh : c'.history = c.history ++ [o]) (hpc : c'.pc = Function.update c.pc a cur)
    (hpend : c'.pending = [])
    (hshape : o = .segment a ∅ ∅ ∨ ∃ x, o = .issued a x ∧ x.actor = a)
    (hcode : ∃ code, Suffix (b.entry ph a) code ∧ CursorAt (enc a) a code cur ∧
      issuedBy a (c.history ++ [o]) ++ emits (b.rv l s) a code = emits (b.rv l s) a (b.entry ph a))
    (hmem : c'.mem = (storesOf (c.history ++ [o])).foldl (fun m pv => l.cells.put m pv.1 pv.2) s)
    (hlag : ∀ x ∈ b.members, ∀ y ∈ b.members,
      b.wts (issuedBy x (c.history ++ [o])) ≤ b.arrs (issuedBy y (c.history ++ [o])))
    (hround : ∀ x, o = .issued a x → b.isWaitE x = true →
      ∀ y ∈ b.members, b.wts (issuedBy a c.history) + 1 ≤ b.arrs (issuedBy y c.history)) :
    b.Inv l s ph enc c' := by
  have other : ∀ y, y ≠ a → issuedBy y (c.history ++ [o]) = issuedBy y c.history := by
    intro y ne
    rcases hshape with rfl | ⟨x, rfl, -⟩
    · exact issuedBy_snoc_segment y a _
    · rw [issuedBy_snoc_issued, if_neg (Ne.symm ne), List.append_nil]
  refine ⟨hpend, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro y hy
    have ne : y ≠ a := by rintro rfl; exact hy ha
    rw [hpc, Function.update_of_ne ne, hh, other y ne]
    exact inv.outside y hy
  · intro y hy
    by_cases ne : y = a
    · subst ne; rw [hpc, Function.update_self, hh]; exact hcode
    · rw [hpc, Function.update_of_ne ne, hh, other y ne]; exact inv.agents y hy
  · rw [hh]; intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact inv.shape x hx
    · rw [List.mem_singleton.mp hx]
      rcases hshape with rfl | ⟨e, rfl, he⟩
      · exact Or.inl ⟨a, rfl⟩
      · exact Or.inr ⟨a, e, rfl, he⟩
  · rw [hh]; exact hmem
  · rw [hh]; exact hlag
  · rw [hh]; intro q y x hq w z hz
    by_cases lt : q < c.history.length
    · rw [List.getElem?_append_left lt] at hq
      rw [List.take_append_of_le_length (Nat.le_of_lt lt)]
      exact inv.round q y x hq w z hz
    · by_cases eq : q = c.history.length
      · subst eq
        rw [List.getElem?_append_right (le_refl _)] at hq
        simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hq
        rw [List.take_append_of_le_length (le_refl _), List.take_length]
        rcases hshape with rfl | ⟨x', rfl, -⟩
        · cases hq
        · cases hq; exact hround x rfl w z hz
      · rw [List.getElem?_eq_none (by simp; omega)] at hq; cases hq

end preserve
/-! ## Facts used by a step -/

section facts
variable {b}
variable {P : Type} {l : Launch P} {s : DistState} {ph : Agent → Nat} {enc : Agent → List Instr → P}

theorem Inv.count {c : Config P} (valid : b.Valid l) (inv : b.Inv l s ph enc c) :
    c.count? l.initialCount b.counter = some ((b.members.map fun y => b.arrs (issuedBy y c.history)).sum) := by
  rw [count_nonword _ _ (barrier_counter_nonword b valid)]
  congr 1
  rw [value_count b, valid.initiallyZero, Nat.zero_add]
  · exact arrivals_total b _ valid.uniqueMembers _ inv.shape fun a x hx => inv.issued_mem hx
  · intro ae hae bb hb
    obtain ⟨o, ho, ev⟩ := List.mem_filterMap.mp hae
    rcases inv.shape o ho with ⟨a, rfl⟩ | ⟨a, x, rfl, hx⟩
    · cases ev
    · simp only [Occurrence.event?, Option.some.injEq] at ev
      subst ev
      have ha := inv.issued_mem ho
      have mem : x ∈ issuedBy a c.history := List.mem_filterMap.mpr ⟨_, ho, by simp⟩
      exact (gens_bump _ a 0 (ph a) ((inv.issued_prefix ha).subset mem) hb).2

/-- A member's next wait finds every member's arrivals of that generation. -/
theorem Inv.wait_ready {c : Config P} (valid : b.Valid l) (inv : b.Inv l s ph enc c)
    {a : Agent} (ha : a ∈ b.members)
    (en : (b.wts (issuedBy a c.history) + 1) * b.members.length ≤
      (b.members.map fun y => b.arrs (issuedBy y c.history)).sum) :
    ∀ y ∈ b.members, b.wts (issuedBy a c.history) + 1 ≤ b.arrs (issuedBy y c.history) := by
  intro y hy
  by_contra lt
  have hle : ∀ z ∈ b.members, b.arrs (issuedBy z c.history) ≤ b.wts (issuedBy a c.history) + 1 := by
    intro z hz
    have h1 := gens_lag _ z 0 (ph z) (inv.issued_prefix hz)
    have h2 := inv.lag z hz y hy
    omega
  have := sum_lt b.members (fun z => b.arrs (issuedBy z c.history)) _ hle hy (by dsimp only; omega)
  rw [Nat.mul_comm] at this
  omega

/-- A copy loads the reference value of its source. -/
theorem Inv.load_ok (valid : b.Valid l) (hph : ∀ a, ph a ≤ b.phases) {c : Config P}
    (inv : b.Inv l s ph enc c) {a : Agent} (ha : a ∈ b.members) {src dst : Addr} {rest : List Instr}
    (eq : issuedBy a c.history ++ emits (b.rv l s) a (.copy src dst :: rest) =
      emits (b.rv l s) a (b.entry ph a)) :
    c.mem.cell src = b.rv l s src := by
  have pre : issuedBy a c.history ++ [loadEm a src] <+: b.gens (b.rv l s) a 0 (ph a) := by
    rw [← emits_entry, ← eq]; exact ⟨_, by simp [emits, loadEm]; rfl⟩
  obtain ⟨n, kk, -, hn, rfl, hw⟩ := gens_load _ a 0 (ph a) pre (p := src) (m := .plain) rfl
  have hpeer := valid.participatingPeer a ha
  have lag := inv.lag a ha _ hpeer
  have st := gens_stores _ (b.peer a) 0 (ph (b.peer a)) (inv.issued_prefix hpeer) (n := n)
    (Nat.zero_le _) (by omega) (storeEm (b.peer a) (b.payload n (b.peer a) kk) (b.value n (b.peer a) kk))
    (by simp [storesR])
  have inS := mem_storesOf st (pv := (b.payload n (b.peer a) kk, b.value n (b.peer a) kk)) rfl
  have nphase : n < b.phases := by have := hph a; omega
  rw [inv.mem, foldl_put_cell _ _ (inv.stores_nodup valid hph) _ inS, rv, refVal,
    foldl_put_cell _ _ valid.separate _ (mem_seq_payload b nphase hpeer kk)]

end facts
/-! ## Steps preserve the invariant -/

section step
variable {P : Type} {l : Launch P} {s : DistState} {ph : Agent → Nat} {enc : Agent → List Instr → P}

/-- What `Realizes` supplies for the generated bodies, at a fixed encoding. -/
def Real (l : Launch P) (ph : Agent → Nat) (enc : Agent → List Instr → P) : Prop :=
  (∀ a, l.start a = (b.bodyUpTo ph a).map (enc a)) ∧
  ∀ a ∈ b.members, ∀ code, Suffix (b.entry ph a) code →
    (l.program a).segment (enc a code) = idleSegment a ∧
      ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code

theorem real_of_realizes (program : Realizes l (b.bodyUpTo ph)) :
    ∃ enc, b.Real l ph enc := by
  obtain ⟨enc, hs, hp⟩ := program
  refine ⟨enc, hs, fun a ha code suf => ?_⟩
  obtain ⟨h1, h2⟩ := hp a (b.entry ph a) (by simp [bodyUpTo, ha]) code suf
  exact ⟨h1, h2⟩

variable {b}

theorem Inv.initial (real : b.Real l ph enc) : b.Inv l s ph enc (l.initial s) := by
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a ha
    refine ⟨?_, rfl⟩
    show (l.start a).map Cursor.ready = none
    rw [real.1 a]; simp [bodyUpTo, ha]
  · intro a ha
    refine ⟨b.entry ph a, .start, ?_, rfl⟩
    show CursorAt (enc a) a (b.entry ph a) ((l.start a).map Cursor.ready)
    rw [real.1 a]; simp [bodyUpTo, ha, CursorAt]
  · intro o ho; cases ho
  · rfl
  · intro x _ y _; simp [Launch.initial, wts]
  · intro q a x hq; simp [Launch.initial] at hq

theorem lag_snoc_quiet {h : History} {a : Agent} {x : Emission} (wa : b.isWaitE x = false)
    (ar : b.isArrE x = false ∨ True) (lag : ∀ y ∈ b.members, ∀ z ∈ b.members,
      b.wts (issuedBy y h) ≤ b.arrs (issuedBy z h)) :
    ∀ y ∈ b.members, ∀ z ∈ b.members,
      b.wts (issuedBy y (h ++ [.issued a x])) ≤ b.arrs (issuedBy z (h ++ [.issued a x])) := by
  intro y hy z hz
  have := lag y hy z hz
  simp only [issuedBy_snoc_issued, arrs_append, wts_append]
  split <;> split <;> simp [wts_cons, arrs_cons, wa] <;> omega

theorem Inv.step (valid : b.Valid l) (hph : ∀ a, ph a ≤ b.phases) (real : b.Real l ph enc)
    {c c' : Config P} {ch : Choice} (inv : b.Inv l s ph enc c) (st : step l c ch c') :
    b.Inv l s ph enc c' := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have ha : a ∈ b.members := by
      by_contra ha; rw [(inv.outside a ha).1] at atPC; cases atPC
    obtain ⟨code0, suf, cur, eq⟩ := inv.agents a ha
    rw [atPC] at cur
    change pc = enc a code0 at cur
    subst cur
    obtain ⟨hseg, hnext⟩ := real.2 a ha code0 suf
    subst code
    rw [hseg] at success
    obtain rfl : c.mem = mem := Option.some.inj success
    refine inv.snoc ha (o := .segment a ∅ ∅) (cur := (nextAction a (enc a) code0).cursor) ?_ ?_
      inv.pending (Or.inl rfl)
      ⟨code0, suf, cursorAt_next _ _ _, by rw [issuedBy_snoc_segment]; exact eq⟩ ?_ ?_ ?_
    · show c.history ++ [_] = _; rw [hseg]; rfl
    · show Function.update c.pc a (((l.program a).next (enc a code0) c.mem).cursor) = _
      rw [hnext]
    · show c.mem = _; rw [storesOf_append, storesOf_segment, List.append_nil]; exact inv.mem
    · simp only [issuedBy_snoc_segment]; exact inv.lag
    · intro x hx; cases hx
  | @fire a h t k final values atPC owned events =>
    have ha : a ∈ b.members := by
      by_contra ha; rw [(inv.outside a ha).1] at atPC; cases atPC
    obtain ⟨code0, suf, cur, eq⟩ := inv.agents a ha
    rw [atPC] at cur
    change nextAction a (enc a) code0 = .emitGroup h t k at cur
    have allowed := allowed_suffix b suf (allowed_entry b valid hph ha)
    cases code0 with
    | nil => cases cur
    | cons i rest =>
      have ai := allowed i (by simp)
      have pre : issuedBy a c.history ++ emits (b.rv l s) a (i :: rest) =
          b.gens (b.rv l s) a 0 (ph a) := by rw [eq, emits_entry]
      cases ai with
      | store p v acc =>
        simp only [nextAction, Next.emitGroup.injEq] at cur
        obtain ⟨rfl, rfl, rfl⟩ := cur
        cases events with
        | cons _ _ _ fire tail =>
          cases tail
          cases fire
          refine inv.snoc ha (o := .issued a ⟨a, .access .store p .plain, .store v⟩)
            (cur := some (.ready (enc a rest))) rfl rfl inv.pending (Or.inr ⟨_, rfl, rfl⟩)
            ⟨rest, .emit suf, rfl, ?_⟩ ?_ ?_ ?_
          · rw [issuedBy_snoc_issued, if_pos rfl, List.append_assoc]; exact eq
          · show l.cells.put c.mem p v = _
            rw [storesOf_append, storesOf_issued, inv.mem, List.foldl_append]; rfl
          · exact lag_snoc_quiet (by simp [isWaitE, isWait]) (Or.inr trivial) inv.lag
          · intro x hx w; cases hx; simp [isWaitE, isWait] at w
      | arrive =>
        simp only [nextAction, Next.emitGroup.injEq] at cur
        obtain ⟨rfl, rfl, rfl⟩ := cur
        cases events with
        | cons _ _ _ fire tail =>
          cases tail
          generalize hbb : b.arrival = bb at fire
          cases fire with
          | bump _ _ old read =>
            subst hbb
            refine inv.snoc ha (o := .issued a ⟨a, .bump b.arrival, .noValue⟩)
              (cur := some (.ready (enc a rest))) rfl rfl inv.pending (Or.inr ⟨_, rfl, rfl⟩)
              ⟨rest, .emit suf, rfl, ?_⟩ ?_ ?_ ?_
            · rw [issuedBy_snoc_issued, if_pos rfl, List.append_assoc]; exact eq
            · show bumpMem l.cells c.mem b.arrival old = _
              rw [bumpMem_nonword _ _ _ _ (barrier_counter_nonword b valid), storesOf_append,
                storesOf_issued]
              simpa [storeOf] using inv.mem
            · intro y hy z hz
              have := inv.lag y hy z hz
              simp only [issuedBy_snoc_issued, arrs_append, wts_append]
              split <;> split <;> simp [wts_cons, arrs_cons, isWaitE, isWait, isArrE, Event.bump?] <;> omega
            · intro x hx w; cases hx; simp [isWaitE, isWait] at w
      | wait thr =>
        simp only [nextAction, Next.emitGroup.injEq] at cur
        obtain ⟨rfl, rfl, rfl⟩ := cur
        have pw : issuedBy a c.history ++ [⟨a, .wait b.counter .ge thr b.acquire, .noValue⟩] <+:
            b.gens (b.rv l s) a 0 (ph a) := by rw [← pre]; exact ⟨emits (b.rv l s) a rest, by simp [emits]⟩
        obtain ⟨wx, -⟩ := gens_wait _ a 0 (ph a) pw (by simp [isWaitE, isWait])
        simp only [waitEm, Emission.mk.injEq, Event.wait.injEq, Nat.zero_add, true_and, and_true] at wx
        cases events with
        | cons _ _ _ fire tail =>
          cases tail
          cases fire with
          | wait _ _ _ _ _ old read enabled =>
            rw [inv.count valid, Option.some.injEq] at read
            subst read
            have ready := inv.wait_ready valid ha (by rw [← wx]; exact enabled)
            refine inv.snoc ha (o := .issued a ⟨a, .wait b.counter .ge thr b.acquire, .noValue⟩)
              (cur := some (.ready (enc a rest))) rfl rfl inv.pending (Or.inr ⟨_, rfl, rfl⟩)
              ⟨rest, .emit suf, rfl, ?_⟩ ?_ ?_ ?_
            · rw [issuedBy_snoc_issued, if_pos rfl, List.append_assoc]; exact eq
            · show c.mem = _
              rw [storesOf_append, storesOf_issued]; simpa [storeOf] using inv.mem
            · intro y hy z hz
              have := inv.lag y hy z hz
              have r := ready z hz
              simp only [issuedBy_snoc_issued, arrs_append, wts_append]
              split
              · rename_i e; subst e
                split <;> simp [wts_cons, arrs_cons, isWaitE, isWait, isArrE, Event.bump?] <;> omega
              · split <;> simp [wts_cons, arrs_cons, isWaitE, isWait, isArrE, Event.bump?] <;> omega
            · intro x hx _; cases hx; exact ready
      | copy src dst h₁ h₂ =>
        simp only [nextAction, Next.emitGroup.injEq] at cur
        obtain ⟨rfl, rfl, rfl⟩ := cur
        have ok := inv.load_ok valid hph ha eq
        cases events with
        | cons _ _ _ fire tail =>
          cases tail
          cases fire
          refine inv.snoc ha (o := .issued a ⟨a, .access .load src .plain, .noValue⟩)
            (cur := some (.ready (enc a (store dst (c.mem.cell src) :: rest)))) rfl rfl inv.pending
            (Or.inr ⟨_, rfl, rfl⟩) ⟨_, .copy _ suf, rfl, ?_⟩ ?_ ?_ ?_
          · rw [issuedBy_snoc_issued, if_pos rfl, List.append_assoc, ok]; exact eq
          · show c.mem = _
            rw [storesOf_append, storesOf_issued]; simpa [storeOf] using inv.mem
          · exact lag_snoc_quiet (by simp [isWaitE, isWait]) (Or.inr trivial) inv.lag
          · intro x hx w; cases hx; simp [isWaitE, isWait] at w
  | deliver outstanding =>
    rw [inv.pending] at outstanding; simp at outstanding

theorem Inv.run (valid : b.Valid l) (hph : ∀ a, ph a ≤ b.phases) (real : b.Real l ph enc)
    {c f : Config P} {cs : Schedule} (inv : b.Inv l s ph enc c) (run : Run l c cs f) :
    b.Inv l s ph enc f := by
  induction run with
  | nil => exact inv
  | cons st _ ih => exact ih (inv.step valid hph real st)

end step
/-! ## Race freedom -/

section drf
variable {P : Type} {l : Launch P} {s : DistState} {ph : Agent → Nat} {enc : Agent → List Instr → P}

def isWaitOcc (r : Agent) : Occurrence → Bool
  | .issued a x => decide (a = r) && b.isWaitE x
  | _ => false

def isArrOcc (r : Agent) : Occurrence → Bool
  | .issued a x => decide (a = r) && b.isArrE x
  | _ => false

variable {b}

theorem wts_issuedBy (r : Agent) (h : History) : b.wts (issuedBy r h) = h.countP (b.isWaitOcc r) := by
  induction h with
  | nil => rfl
  | cons o h ih =>
    rw [show o :: h = [o] ++ h from rfl, issuedBy_append, wts_append, List.countP_append, ih]
    cases o with
    | issued a x =>
      rw [issuedBy_issued]; by_cases e : a = r
      · subst e; simp [isWaitOcc, wts]
      · simp [e, isWaitOcc]
    | _ => simp [isWaitOcc]

theorem arrs_issuedBy (r : Agent) (h : History) : b.arrs (issuedBy r h) = h.countP (b.isArrOcc r) := by
  induction h with
  | nil => rfl
  | cons o h ih =>
    rw [show o :: h = [o] ++ h from rfl, issuedBy_append, arrs_append, List.countP_append, ih]
    cases o with
    | issued a x =>
      rw [issuedBy_issued]; by_cases e : a = r
      · subst e; simp [isArrOcc, arrs]
      · simp [e, isArrOcc]
    | _ => simp [isArrOcc]

theorem take_succ_of {h : History} {t : Nat} {o : Occurrence} (ho : h[t]? = some o) :
    h.take (t+1) = h.take t ++ [o] := by
  rw [List.take_succ, ho]; rfl

theorem pos_of_mem_issuedBy {h : History} {a : Agent} {x : Emission} (hx : x ∈ issuedBy a h) :
    ∃ σ : Nat, h[σ]? = some (.issued a x) := by
  obtain ⟨o, ho, e⟩ := List.mem_filterMap.mp hx
  obtain ⟨σ, hσ, rfl⟩ := List.getElem_of_mem ho
  refine ⟨σ, ?_⟩
  rw [List.getElem?_eq_getElem hσ]
  cases hc : h[σ] with
  | issued p y =>
    rw [hc] at e; simp only at e
    split at e
    · cases e; rename_i e'; subst e'; rfl
    · cases e
  | _ => rw [hc] at e; cases e

/-- The trace's arrivals of `who` (as `RoundEdge` counts them) are its issued arrivals. -/
theorem arrivals_bridge {h : History} (sh : Shaped h) (who : Agent) :
    (h.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some b.arrival)) = b.arrs (issuedBy who h) := by
  induction h with
  | nil => rfl
  | cons o h ih =>
    have ih := ih fun o ho => sh o (by simp [ho])
    rcases sh o (by simp) with ⟨a, rfl⟩ | ⟨a, x, rfl, hx⟩
    · simpa [issuedBy, Occurrence.event?] using ih
    · rw [show Occurrence.issued a x :: h = [.issued a x] ++ h from rfl, issuedBy_append,
        issuedBy_issued, arrs_append, List.filterMap_append, List.countP_append, ih]
      by_cases e : a = who
      · subst e; simp [Occurrence.event?, hx, arrs, isArrE]
      · simp [Occurrence.event?, hx, e]

theorem counter_kind {P : Type} {l : Launch P} (valid : b.Valid l) :
    (match b.counter with | .phase .. | .rendezvous .. => True | _ => False) := by
  have bo := valid.barrierObject
  generalize b.counter = cnt at bo ⊢
  cases cnt <;> simp_all

theorem nonword_accesses_bump {bb : Bump} (h : ∀ p, bb.counter ≠ .word p) : bb.accesses = [] := by
  unfold Bump.accesses; split
  · rename_i p hp; exact absurd hp (h p)
  · rfl

theorem nonword_accesses_wait {c : Counter} (h : ∀ p, c ≠ .word p) (cmp : Cmp) (n : Nat) (m : Mode) :
    (Event.wait c cmp n m).accesses = [] := by
  cases c with
  | word p => exact absurd rfl (h p)
  | _ => rfl

/-- The accesses of generated emissions: plain stores and plain loads. -/
theorem gens_access {P : Type} {l : Launch P} (valid : b.Valid l) (val : Addr → MemCell) (a : Agent)
    (n₀ k : Nat) {x : Emission} (hx : x ∈ b.gens val a n₀ k) {kd : AccessKind} {p : Addr} {md : Mode}
    (acc : (kd, p, md) ∈ x.event.accesses) :
    (kd = .store ∧ ∃ v, storeOf x = some (p, v)) ∨ (kd = .load ∧ x = loadEm a p) := by
  have nw := barrier_counter_nonword b valid
  simp only [gens, List.mem_flatMap, emits_round, List.mem_append, List.mem_cons, List.not_mem_nil,
    or_false] at hx
  obtain ⟨n, -, ((hx | rfl | rfl) | hx)⟩ := hx
  · simp only [storesR, List.mem_map] at hx; obtain ⟨_, _, rfl⟩ := hx
    simp [storeEm, Event.accesses] at acc; obtain ⟨rfl, rfl, rfl⟩ := acc
    exact Or.inl ⟨rfl, _, rfl⟩
  · simp [arrEm, Event.accesses, nonword_accesses_bump (bb := b.arrival) nw] at acc
  · simp [waitEm, nonword_accesses_wait nw] at acc
  · simp only [copiesR, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hx
    obtain ⟨_, _, rfl | rfl⟩ := hx
    · simp [loadEm, Event.accesses] at acc; obtain ⟨rfl, rfl, rfl⟩ := acc
      exact Or.inr ⟨rfl, rfl⟩
    · simp [storeEm, Event.accesses] at acc; obtain ⟨rfl, rfl, rfl⟩ := acc
      exact Or.inl ⟨rfl, _, rfl⟩

def storeAddr : Occurrence → Option Addr
  | .issued _ x => (storeOf x).map Prod.fst
  | _ => none

theorem storesOf_fst (h : History) : (storesOf h).map Prod.fst = h.filterMap storeAddr := by
  induction h with
  | nil => rfl
  | cons o h ih =>
    rw [show o :: h = [o] ++ h from rfl, storesOf_append, List.map_append, ih, List.filterMap_append]
    cases o with
    | issued a x => rcases hx : storeOf x with _ | v <;> simp [storeAddr, hx]
    | _ => rfl

theorem filterMap_dup {α β} (f : α → Option β) : ∀ (L : List α) {i j : Nat} {p : β}, i < j →
    (L[i]?).bind f = some p → (L[j]?).bind f = some p → ¬ (L.filterMap f).Nodup
  | [], i, j, p, _, hi, _ => by simp at hi
  | o :: L, 0, j+1, p, _, hi, hj => by
    simp only [List.getElem?_cons_zero, Option.bind_some, List.getElem?_cons_succ] at hi hj
    intro nd
    simp only [List.filterMap_cons, hi] at nd
    have : p ∈ L.filterMap f := by
      obtain ⟨o', ho', e⟩ := Option.bind_eq_some_iff.mp hj
      exact List.mem_filterMap.mpr ⟨o', List.mem_of_getElem? ho', e⟩
    exact (List.nodup_cons.mp nd).1 this
  | o :: L, i+1, j+1, p, lt, hi, hj => by
    intro nd
    simp only [List.getElem?_cons_succ] at hi hj
    apply filterMap_dup f L (by omega) hi hj
    rw [List.filterMap_cons] at nd
    split at nd
    · exact nd
    · exact (List.nodup_cons.mp nd).2
  | _ :: _, _+1, 0, _, lt, _, _ => by omega

/-- Two positions that store one cell are equal. -/
theorem store_unique {h : History} (nd : ((storesOf h).map Prod.fst).Nodup) {i j : Nat} {p : Addr}
    {x y : Occurrence} (hx : h[i]? = some x) (hy : h[j]? = some y)
    (sx : storeAddr x = some p) (sy : storeAddr y = some p) : i = j := by
  rw [storesOf_fst] at nd
  by_contra ne
  rcases Nat.lt_or_gt_of_ne ne with lt | lt
  · exact filterMap_dup storeAddr h (p := p) lt (by simp [hx, sx]) (by simp [hy, sy]) nd
  · exact filterMap_dup storeAddr h (p := p) lt (by simp [hy, sy]) (by simp [hx, sx]) nd

theorem storeAddr_storeEm (a : Agent) (p : Addr) (v : MemCell) :
    storeAddr (.issued a (storeEm a p v)) = some p := rfl

/-- A load of generation `n` is ordered after the store it reads, through the
writer's arrival and the reader's wait of that generation. -/
theorem Inv.load_chain (valid : b.Valid l) (hph : ∀ a, ph a ≤ b.phases) {c : Config P}
    (inv : b.Inv l s ph enc c) {ℓ : Nat} {r : Agent} {p : Addr}
    (hℓ : c.history[ℓ]? = some (.issued r (loadEm r p))) :
    ∃ σ w v, σ < ℓ ∧ c.history[σ]? = some (.issued w (storeEm w p v)) ∧ HB l c.history p σ ℓ := by
  set h := c.history with hh
  have hr : r ∈ b.members := inv.issued_mem (List.mem_of_getElem? hℓ)
  have sh : ∀ t, Shaped (h.take t) := fun t o ho => inv.shape o (List.mem_of_mem_take ho)
  -- the load's generation
  have pre : issuedBy r (h.take ℓ) ++ [loadEm r p] <+: b.gens (b.rv l s) r 0 (ph r) := by
    have := issuedBy_prefix (a := r) (List.take_prefix (ℓ+1) h)
    rw [take_succ_of hℓ, issuedBy_append, issuedBy_issued, if_pos rfl] at this
    exact this.trans (inv.issued_prefix hr)
  obtain ⟨n, kk, -, hn, rfl, hw⟩ := gens_load _ r 0 (ph r) pre (p := p) (m := .plain) rfl
  have nph : n < b.phases := by have := hph r; omega
  -- the reader's wait of generation n
  rw [wts_issuedBy] at hw
  obtain ⟨q, hq, wq, cq⟩ := countP_cross (h.take ℓ) (b.isWaitOcc r) n (by omega)
  have qℓ : q < ℓ := by simp at hq; omega
  rw [List.getElem_take] at wq
  have hqlt : q < h.length := by simp at hq; omega
  have tq : (h.take ℓ).take q = h.take q := by rw [List.take_take, Nat.min_eq_left (by omega)]
  rw [tq] at cq
  cases hoq : h[q] with
  | issued a xq =>
    rw [hoq] at wq
    simp only [isWaitOcc, Bool.and_eq_true, decide_eq_true_eq] at wq
    obtain ⟨rfl, wq⟩ := wq
    have hq' : h[q]? = some (.issued a xq) := by rw [List.getElem?_eq_getElem hqlt, hoq]
    have preq : issuedBy a (h.take q) ++ [xq] <+: b.gens (b.rv l s) a 0 (ph a) := by
      have := issuedBy_prefix (a := a) (List.take_prefix (q+1) h)
      rw [take_succ_of hq', issuedBy_append, issuedBy_issued, if_pos rfl] at this
      exact this.trans (inv.issued_prefix hr)
    obtain ⟨xeq, -⟩ := gens_wait _ a 0 (ph a) preq wq
    rw [wts_issuedBy, cq, Nat.zero_add] at xeq
    have hpeer := valid.participatingPeer a hr
    have arrq := inv.round q a xq hq' wq (b.peer a) hpeer
    rw [← hh, wts_issuedBy, cq, arrs_issuedBy] at arrq
    -- the writer's arrival of generation n
    obtain ⟨ρ, hρ, aρ, cρ⟩ := countP_cross (h.take q) (b.isArrOcc (b.peer a)) n (by omega)
    have ρq : ρ < q := by simp at hρ; omega
    rw [List.getElem_take] at aρ
    have hρlt : ρ < h.length := by omega
    have tρ : (h.take q).take ρ = h.take ρ := by rw [List.take_take, Nat.min_eq_left (by omega)]
    rw [tρ] at cρ
    cases hoρ : h[ρ] with
    | issued w xρ =>
      rw [hoρ] at aρ
      simp only [isArrOcc, Bool.and_eq_true, decide_eq_true_eq] at aρ
      obtain ⟨rfl, aρ⟩ := aρ
      have hρ' : h[ρ]? = some (.issued (b.peer a) xρ) := by rw [List.getElem?_eq_getElem hρlt, hoρ]
      have preρ : issuedBy (b.peer a) (h.take (ρ+1)) <+: b.gens (b.rv l s) (b.peer a) 0 (ph (b.peer a)) :=
        (issuedBy_prefix (List.take_prefix (ρ+1) h)).trans (inv.issued_prefix hpeer)
      have arrρ : b.arrs (issuedBy (b.peer a) (h.take (ρ+1))) = n + 1 := by
        rw [take_succ_of hρ', issuedBy_append, issuedBy_issued, if_pos rfl, arrs_append,
          arrs_issuedBy, cρ]
        simp [arrs, aρ]
      have xρmem : xρ ∈ b.gens (b.rv l s) (b.peer a) 0 (ph (b.peer a)) := by
        refine preρ.subset ?_
        rw [take_succ_of hρ', issuedBy_append, issuedBy_issued, if_pos rfl]; simp
      have xρarr : xρ = b.arrEm (b.peer a) :=
        (gens_bump _ _ 0 _ xρmem (bb := b.arrival) (by simpa [isArrE] using aρ)).1
      have st := gens_stores _ (b.peer a) 0 _ preρ (n := n) (Nat.zero_le _) (by omega)
        (storeEm (b.peer a) (b.payload n (b.peer a) kk) (b.value n (b.peer a) kk)) (by simp [storesR])
      rw [take_succ_of hρ', issuedBy_append, issuedBy_issued, if_pos rfl, xρarr] at st
      have st : storeEm (b.peer a) (b.payload n (b.peer a) kk) (b.value n (b.peer a) kk) ∈
          issuedBy (b.peer a) (h.take ρ) := by
        rcases List.mem_append.mp st with st | st
        · exact st
        · simp [storeEm, arrEm] at st
      obtain ⟨σ, hσ⟩ := pos_of_mem_issuedBy st
      have σρ : σ < ρ := by
        have := (List.getElem?_eq_some_iff.mp hσ).1; simp at this; omega
      rw [List.getElem?_take, if_pos σρ] at hσ
      refine ⟨σ, b.peer a, _, by omega, hσ, ?_⟩
      -- the three edges
      have e1 : DirectHB l h (b.payload n (b.peer a) kk) σ ρ :=
        ⟨_, _, hσ, hρ', σρ, Or.inl ⟨b.peer a, rfl, rfl⟩⟩
      have e3 : DirectHB l h (b.payload n (b.peer a) kk) q ℓ :=
        ⟨_, _, hq', hℓ, qℓ, Or.inl ⟨a, rfl, rfl⟩⟩
      have e2 : DirectHB l h (b.payload n (b.peer a) kk) ρ q := by
        refine ⟨_, _, hρ', hq', ρq, Or.inr (Or.inl ?_)⟩
        refine ⟨b.counter, b.peer a, a, b.release, b.acquire, b.members, n + 1, counter_kind valid,
          valid.roster, valid.uniqueMembers, hpeer, hr, valid.initiallyZero, Nat.succ_pos _, ρq, ?_, ?_,
          ?_, ⟨?_, ?_⟩, valid.visible n nph a hr kk⟩
        · have sx := (inv.shape _ (List.mem_of_getElem? hρ')).elim (fun ⟨_, e⟩ => by cases e)
            (fun ⟨_, _, e, hx⟩ => by cases e; exact hx)
          rw [hρ']; simp [Occurrence.event?, sx, xρarr, arrEm]
        · have sx := (inv.shape _ (List.mem_of_getElem? hq')).elim (fun ⟨_, e⟩ => by cases e)
            (fun ⟨_, _, e, hx⟩ => by cases e; exact hx)
          rw [hq']; simp [Occurrence.event?, sx, xeq, waitEm]
        · intro o ho ae hae bump hbump hc
          have ho' := List.mem_of_mem_take ho
          rcases inv.shape o ho' with ⟨_, rfl⟩ | ⟨y, x, rfl, hx⟩
          · cases hae
          · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
            subst hae
            have hy := inv.issued_mem ho'
            have xm : x ∈ b.gens (b.rv l s) y 0 (ph y) :=
              (inv.issued_prefix hy).subset (List.mem_filterMap.mpr ⟨_, ho', by simp⟩)
            obtain ⟨rfl, rfl⟩ := gens_bump _ y 0 _ xm hbump
            exact ⟨by simpa [arrEm] using hy, rfl⟩
        · dsimp only
          rw [arrivals_bridge (sh _), arrρ]
        · intro who hwho
          dsimp only
          rw [arrivals_bridge (sh _)]
          have := inv.round q a xq hq' wq who hwho
          rw [← hh, wts_issuedBy, cq] at this; exact this
      exact .tail (.tail (.single e1) e2) e3
    | _ => rw [hoρ] at aρ; simp [isArrOcc] at aρ
  | _ => rw [hoq] at wq; simp [isWaitOcc] at wq

theorem Inv.drf (valid : b.Valid l) (hph : ∀ a, ph a ≤ b.phases) {c : Config P}
    (inv : b.Inv l s ph enc c) : ¬ DataRace l c.history := by
  rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, wr, -, nhb⟩
  have nd := inv.stores_nodup valid hph
  -- classify both occurrences
  have cls : ∀ {t : Nat} {o : Occurrence} {kd : AccessKind} {md : Mode}, c.history[t]? = some o → o.access p kd md →
      ∃ a e, o = .issued a e ∧ ((kd = .store ∧ storeAddr o = some p) ∨ (kd = .load ∧ e = loadEm a p)) := by
    intro t o kd md ho acc
    rcases inv.shape o (List.mem_of_getElem? ho) with ⟨a, rfl⟩ | ⟨a, e, rfl, he⟩
    · cases kd <;> cases md <;> simp [Occurrence.access] at acc
    · have ha := inv.issued_mem (List.mem_of_getElem? ho)
      have em : e ∈ b.gens (b.rv l s) a 0 (ph a) :=
        (inv.issued_prefix ha).subset (List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? ho, by simp⟩)
      rcases gens_access valid _ a 0 _ em (kd := kd) (p := p) (md := md) acc with ⟨rfl, v, sv⟩ | ⟨rfl, rfl⟩
      · exact ⟨a, e, rfl, Or.inl ⟨rfl, by simp [storeAddr, sv]⟩⟩
      · exact ⟨a, _, rfl, Or.inr ⟨rfl, rfl⟩⟩
  obtain ⟨a, e, rfl, cx⟩ := cls hx ax
  obtain ⟨a', e', rfl, cy⟩ := cls hy ay
  rcases cx with ⟨rfl, sx⟩ | ⟨rfl, rfl⟩ <;> rcases cy with ⟨rfl, sy⟩ | ⟨rfl, rfl⟩
  · exact absurd (store_unique nd hx hy sx sy) (by omega)
  · obtain ⟨σ, w, v, σlt, hσ, hb⟩ := inv.load_chain valid hph hy
    obtain rfl := store_unique nd hx hσ sx (storeAddr_storeEm _ _ _)
    exact nhb hb
  · obtain ⟨σ, w, v, σlt, hσ, hb⟩ := inv.load_chain valid hph hx
    obtain rfl := store_unique nd hy hσ sy (storeAddr_storeEm _ _ _)
    omega
  · simp [AccessKind.writes] at wr

end drf
/-! ## No fault -/

theorem within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem run_append {P : Type} {l : Launch P} {x y z : Config P} {xs ys : Schedule}
    (h : Run l x xs y) (k : Run l y ys z) : Run l x (xs ++ ys) z := by
  induction h with
  | nil => exact k
  | cons first _ ih => exact .cons first (ih k)

section fault
variable {b}
variable {P : Type} {l : Launch P} {s : DistState} {ph : Agent → Nat} {enc : Agent → List Instr → P}

theorem gens_not_initiate (val : Addr → MemCell) (a : Agent) (n₀ k : Nat) {x : Emission}
    (h : x ∈ b.gens val a n₀ k) (t : Transfer) : x.event ≠ .initiate t := by
  simp only [gens, List.mem_flatMap, emits_round, List.mem_append, List.mem_cons, List.not_mem_nil,
    or_false] at h
  obtain ⟨n, -, ((hx | rfl | rfl) | hx)⟩ := h
  · simp only [storesR, List.mem_map] at hx; obtain ⟨_, _, rfl⟩ := hx; simp [storeEm]
  · simp [arrEm]
  · simp [waitEm]
  · simp only [copiesR, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hx
    obtain ⟨_, _, rfl | rfl⟩ := hx <;> simp [loadEm, storeEm]

theorem Inv.no_inflight {c : Config P} (inv : b.Inv l s ph enc c) (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, pos, -⟩
  have hz : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro ae hae
    obtain ⟨o, ho, ev⟩ := List.mem_filterMap.mp hae
    rcases inv.shape o ho with ⟨a, rfl⟩ | ⟨a, x, rfl, hx⟩
    · cases ev
    · simp only [Occurrence.event?, Option.some.injEq] at ev
      subst ev
      have ha := inv.issued_mem ho
      have xm : x ∈ b.gens (b.rv l s) a 0 (ph a) :=
        (inv.issued_prefix ha).subset (List.mem_filterMap.mpr ⟨_, ho, by simp⟩)
      simpa using gens_not_initiate _ a 0 _ xm t
  simp [Transfer.pending, hz] at pos

/-- One enabled singleton group fires. -/
theorem Inv.fire_one {c : Config P} (inv : b.Inv l s ph enc c) {a : Agent} {x : Emission}
    {k : List (Option MemCell) → P} (hpc : c.pc a = some (.waiting x [] k)) (hxa : x.actor = a)
    (acc : x.event.AccessibleBy l.symm a) {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (fire : Fire l c.toMachine x mem pend v) :
    _root_.VeriTile.Dist.step l c (.agent a) ⟨⟨mem, c.history ++ [.issued a x], pend⟩,
      Function.update c.pc a (some (.ready (k [v])))⟩ := by
  refine _root_.VeriTile.Dist.step.fire hpc (by simp [hxa, within_self]) (.cons (by rw [hxa]; exact acc) (fun _ p _ _ => inv.no_inflight p)
    ?_ fire (.nil _))
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> rw [inv.pending] at hold <;> cases hold

theorem seg_step (real : b.Real l ph enc) {c : Config P} {a : Agent} (ha : a ∈ b.members)
    {code : List Instr} (suf : Suffix (b.entry ph a) code) (hpc : c.pc a = some (.ready (enc a code))) :
    step l c (.agent a) { c with
      history := c.history ++ [.segment a ∅ ∅]
      pc := Function.update c.pc a ((nextAction a (enc a) code).cursor) } := by
  obtain ⟨hseg, hnext⟩ := real.2 a ha code suf
  have st := step.segment (l := l) (s := c) (seg := (l.program a).segment (enc a code)) (mem := c.mem) hpc rfl
    (by rw [hseg]; rfl) (by rw [hseg]; intro p hp; simp [idleSegment] at hp) (by rw [hseg]; rfl)
  rw [hnext, hseg] at st
  exact st

theorem acc_store (a : Agent) (p : Addr) (v : MemCell) {symm : VeriTile.Triton.RegionName → Bool}
    (h : AccessibleAt symm a p) : (Event.access .store p .plain).AccessibleBy symm a := by
  intro _ q _ hq; simp [Event.accesses] at hq; obtain ⟨-, rfl, -⟩ := hq; exact h

theorem acc_load (a : Agent) (p : Addr) {symm : VeriTile.Triton.RegionName → Bool}
    (h : AccessibleAt symm a p) : (Event.access .load p .plain).AccessibleBy symm a := by
  intro _ q _ hq; simp [Event.accesses] at hq; obtain ⟨-, rfl, -⟩ := hq; exact h

theorem acc_nonword_bump {bb : Bump} (h : ∀ p, bb.counter ≠ .word p) (symm : VeriTile.Triton.RegionName → Bool)
    (a : Agent) : (Event.bump bb).AccessibleBy symm a := by
  intro _ q _ hq; simp [Event.accesses, nonword_accesses_bump h] at hq

theorem acc_nonword_wait {c : Counter} (h : ∀ p, c ≠ .word p) (symm : VeriTile.Triton.RegionName → Bool)
    (a : Agent) (cmp : Cmp) (n : Nat) (m : Mode) : (Event.wait c cmp n m).AccessibleBy symm a := by
  intro _ q _ hq; simp [nonword_accesses_wait h] at hq

theorem Inv.no_fault (valid : b.Valid l) (hph : ∀ a, ph a ≤ b.phases) (real : b.Real l ph enc)
    {c : Config P} (inv : b.Inv l s ph enc c) : ¬ Fault l c := by
  have nw := barrier_counter_nonword b valid
  rintro (⟨a, cur, hpc, nostep, hm⟩ | ⟨o, ho, -⟩)
  · have ha : a ∈ b.members := by
      by_contra ha; rw [(inv.outside a ha).1] at hpc; cases hpc
    obtain ⟨code, suf, cat, -⟩ := inv.agents a ha
    rw [hpc] at cat
    cases cur with
    | ready pc =>
      change pc = enc a code at cat; subst cat
      exact nostep ⟨_, seg_step real ha suf hpc⟩
    | waiting x t k =>
      change nextAction a (enc a) code = .emitGroup x t k at cat
      change ¬ ((∀ y ∈ x :: t, y.actor.within a) ∧ BlockedGroup l a c.toMachine (x :: t)) at hm
      have allowed := allowed_suffix b suf (allowed_entry b valid hph ha)
      cases code with
      | nil => cases cat
      | cons i rest =>
        cases allowed i (by simp) with
        | store p v acc =>
          simp only [nextAction, Next.emitGroup.injEq] at cat; obtain ⟨rfl, rfl, rfl⟩ := cat
          exact nostep ⟨_, inv.fire_one hpc rfl (acc_store a p v acc) (.store a p .plain v)⟩
        | arrive =>
          simp only [nextAction, Next.emitGroup.injEq] at cat; obtain ⟨rfl, rfl, rfl⟩ := cat
          exact nostep ⟨_, inv.fire_one hpc rfl (acc_nonword_bump (bb := b.arrival) nw _ a)
            (.bump a b.arrival _ fun _ => inv.count valid)⟩
        | wait thr =>
          simp only [nextAction, Next.emitGroup.injEq] at cat; obtain ⟨rfl, rfl, rfl⟩ := cat
          by_cases en : thr ≤ (b.members.map fun y => b.arrs (issuedBy y c.history)).sum
          · exact nostep ⟨_, inv.fire_one hpc rfl (acc_nonword_wait nw _ a _ _ _)
              (.wait a b.counter .ge thr b.acquire _ (inv.count valid) en)⟩
          · apply hm
            refine ⟨by simp [within_self], ?_⟩
            unfold BlockedGroup
            refine ⟨[], _, [], c.toMachine, [], rfl, .nil _, ?_⟩
            unfold BlockedMember
            exact ⟨acc_nonword_wait nw _ a _ _ _, fun _ p _ _ => inv.no_inflight p,

              Or.inr ⟨b.counter, .ge, thr, b.acquire, _, rfl, rfl, inv.count valid, en⟩⟩
        | copy src dst h₁ h₂ =>
          simp only [nextAction, Next.emitGroup.injEq] at cat; obtain ⟨rfl, rfl, rfl⟩ := cat
          exact nostep ⟨_, inv.fire_one hpc rfl (acc_load a src h₁) (.load a src .plain)⟩
  · rw [inv.pending] at ho; cases ho

end fault

/-! ## A completing schedule -/

def rem (n : Nat) (a : Agent) : List Instr :=
  (List.range' n (b.phases - n)).flatMap fun m => b.round m a

theorem rem_zero (a : Agent) : b.rem 0 a = b.entry (fun _ => b.phases) a := by
  simp [rem, entry, List.range_eq_range']

theorem rem_succ {n : Nat} (hn : n < b.phases) (a : Agent) : b.rem n a = b.round n a ++ b.rem (n+1) a := by
  unfold rem
  rw [show b.phases - n = (b.phases - (n+1)) + 1 by omega, List.range'_succ, List.flatMap_cons]

theorem rem_end (a : Agent) : b.rem b.phases a = [] := by simp [rem]

/-- The rest of generation `n` after its stores and arrival. -/
def afterArrival (n : Nat) (a : Agent) : List Instr :=
  wait b.counter .ge ((n+1) * b.members.length) b.acquire ::
    ((List.finRange b.width).map (fun k => Instr.copy (b.payload n (b.peer a) k) (b.receipt n a k)) ++
      b.rem (n+1) a)

theorem rem_split {n : Nat} (hn : n < b.phases) (a : Agent) :
    b.rem n a = ((List.finRange b.width).map (fun k => store (b.payload n a k) (b.value n a k)) ++
      [signal b.counter .add 1 b.release]) ++ b.afterArrival n a := by
  rw [rem_succ b hn, round, afterArrival]; simp

theorem arrs_gens (val : Addr → MemCell) (a : Agent) (n₀ k : Nat) : b.arrs (b.gens val a n₀ k) = k := by
  induction k generalizing n₀ with
  | zero => rfl
  | succ k ih => rw [gens_succ, arrs_append, arrs_round, ih]; omega

theorem wts_gens (val : Addr → MemCell) (a : Agent) (n₀ k : Nat) : b.wts (b.gens val a n₀ k) = k := by
  induction k generalizing n₀ with
  | zero => rfl
  | succ k ih => rw [gens_succ, wts_append, wts_round, ih]; omega

theorem arrs_rem (val : Addr → MemCell) (n : Nat) (a : Agent) :
    b.arrs (emits val a (b.rem n a)) = b.phases - n := by
  rw [rem, emits_flatMap]; exact arrs_gens b val a n _

theorem arrs_afterArrival (val : Addr → MemCell) (n : Nat) (a : Agent) :
    b.arrs (emits val a (b.afterArrival n a)) = b.phases - (n+1) := by
  have cp : ∀ L : List (Fin b.width), b.arrs (emits val a
      (L.map fun k => Instr.copy (b.payload n (b.peer a) k) (b.receipt n a k))) = 0 := by
    intro L; induction L with
    | nil => rfl
    | cons k L ih => simp [emits, arrs_cons, isArrE, Event.bump?, ih]
  simp only [afterArrival, wait, emits, emits_append, arrs_cons, arrs_append, cp, arrs_rem]
  simp [isArrE, Event.bump?]

theorem sum_const (M : List Agent) (f : Agent → Nat) (t : Nat) (h : ∀ y ∈ M, f y = t) :
    (M.map f).sum = M.length * t := by
  induction M with
  | nil => simp
  | cons y M ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    rw [h y (by simp), ih fun z hz => h z (by simp [hz])]; omega

section complete
variable {b}
variable {P : Type} {l : Launch P} {s : DistState} {enc : Agent → List Instr → P}

/-- Every member stands, ready, at a known code. -/
structure At (c : Config P) (cd : Agent → List Instr) : Prop where
  inv : b.Inv l s (fun _ => b.phases) enc c
  codes : ∀ a ∈ b.members, c.pc a = some (.ready (enc a (cd a))) ∧
    Suffix (b.entry (fun _ => b.phases) a) (cd a) ∧
    issuedBy a c.history ++ emits (b.rv l s) a (cd a) = emits (b.rv l s) a (b.entry (fun _ => b.phases) a)

theorem At.congr {c : Config P} {cd cd' : Agent → List Instr} (h : b.At (l := l) (s := s) (enc := enc) c cd)
    (e : ∀ a ∈ b.members, cd a = cd' a) : b.At (l := l) (s := s) (enc := enc) c cd' :=
  ⟨h.inv, fun a ha => e a ha ▸ h.codes a ha⟩

variable (valid : b.Valid l) (real : b.Real l (fun _ => b.phases) enc)
include valid real

/-- One emitting instruction: its segment, then its group. -/
theorem At.exec_emit {c : Config P} {cd : Agent → List Instr} (hat : b.At (l := l) (s := s) (enc := enc) c cd)
    {a : Agent} (ha : a ∈ b.members) {e : Event} {d : AccessValue} {rest : List Instr}
    (hcd : cd a = .emit e d :: rest) (acc : e.AccessibleBy l.symm a)
    (fires : ∀ c₁ : Config P, b.Inv l s (fun _ => b.phases) enc c₁ →
      c₁.history = c.history ++ [.segment a ∅ ∅] → ∃ mem pend v, Fire l c₁.toMachine ⟨a, e, d⟩ mem pend v) :
    ∃ cs c', Run l c cs c' ∧ b.At (l := l) (s := s) (enc := enc) c' (Function.update cd a rest) := by
  have hph : ∀ a : Agent, (fun _ : Agent => b.phases) a ≤ b.phases := fun _ => Nat.le_refl _
  obtain ⟨hpc, suf, eq⟩ := hat.codes a ha
  rw [hcd] at hpc suf eq
  have st₁ := seg_step real ha suf hpc
  have inv₁ := hat.inv.step valid hph real st₁
  obtain ⟨mem, pend, v, fire⟩ := fires _ inv₁ rfl
  have st₂ := inv₁.fire_one (a := a) (k := fun _ => enc a rest) (by simp; rfl) rfl acc fire
  have inv₂ := inv₁.step valid hph real st₂
  refine ⟨_, _, .cons st₁ (.cons st₂ (.nil _)), inv₂, fun y hy => ?_⟩
  by_cases ne : y = a
  · subst ne
    refine ⟨by simp, by simpa using Suffix.emit suf, ?_⟩
    simp only [Function.update_self]
    rw [issuedBy_snoc_issued, issuedBy_snoc_segment, if_pos rfl, List.append_assoc]
    exact eq
  · obtain ⟨hpc', suf', eq'⟩ := hat.codes y hy
    refine ⟨?_, ?_, ?_⟩
    · simp [Function.update_of_ne ne, hpc']
    · simpa [Function.update_of_ne ne] using suf'
    · rw [Function.update_of_ne ne, issuedBy_snoc_issued, issuedBy_snoc_segment, if_neg (Ne.symm ne),
        List.append_nil]
      exact eq'

/-- The load half of a copy. -/
theorem At.exec_load {c : Config P} {cd : Agent → List Instr} (hat : b.At (l := l) (s := s) (enc := enc) c cd)
    {a : Agent} (ha : a ∈ b.members) {src dst : Addr} {rest : List Instr}
    (hcd : cd a = .copy src dst :: rest) (acc : AccessibleAt l.symm a src) :
    ∃ cs c', Run l c cs c' ∧
      b.At (l := l) (s := s) (enc := enc) c' (Function.update cd a (store dst (b.rv l s src) :: rest)) := by
  have hph : ∀ a : Agent, (fun _ : Agent => b.phases) a ≤ b.phases := fun _ => Nat.le_refl _
  obtain ⟨hpc, suf, eq⟩ := hat.codes a ha
  rw [hcd] at hpc suf eq
  have st₁ := seg_step real ha suf hpc
  have inv₁ := hat.inv.step valid hph real st₁
  have eq₁ : issuedBy a (c.history ++ [.segment a ∅ ∅]) ++ emits (b.rv l s) a (.copy src dst :: rest) =
      emits (b.rv l s) a (b.entry (fun _ => b.phases) a) := by rw [issuedBy_snoc_segment]; exact eq
  have ok := inv₁.load_ok valid hph ha eq₁
  have st₂ := inv₁.fire_one (a := a) (by simp; rfl) rfl (acc_load a src acc) (.load a src .plain)
  have inv₂ := inv₁.step valid hph real st₂
  refine ⟨_, _, .cons st₁ (.cons st₂ (.nil _)), inv₂, fun y hy => ?_⟩
  by_cases ne : y = a
  · subst ne
    refine ⟨?_, ?_, ?_⟩
    · simp only [Function.update_self]
      show some (Cursor.ready (enc y (store dst (c.mem.cell src) :: rest))) = _
      rw [show c.mem.cell src = b.rv l s src from ok]
    · simp only [Function.update_self]; exact Suffix.copy _ suf
    · simp only [Function.update_self]
      rw [issuedBy_snoc_issued, issuedBy_snoc_segment, if_pos rfl, List.append_assoc]
      simpa [emits, loadEm, store] using eq
  · obtain ⟨hpc', suf', eq'⟩ := hat.codes y hy
    refine ⟨?_, ?_, ?_⟩
    · simp [Function.update_of_ne ne, hpc']
    · simpa [Function.update_of_ne ne] using suf'
    · rw [Function.update_of_ne ne, issuedBy_snoc_issued, issuedBy_snoc_segment, if_neg (Ne.symm ne),
        List.append_nil]
      exact eq'

/-- Execute one allowed instruction; a wait needs its threshold reached. -/
theorem At.exec_one {c : Config P} {cd : Agent → List Instr} (hat : b.At (l := l) (s := s) (enc := enc) c cd)
    {a : Agent} (ha : a ∈ b.members) {i : Instr} {rest : List Instr} (hcd : cd a = i :: rest)
    (al : b.Allowed l a i)
    (en : ∀ thr, i = .emit (.wait b.counter .ge thr b.acquire) .noValue →
      thr ≤ (b.members.map fun y => b.arrs (issuedBy y c.history)).sum) :
    ∃ cs c', Run l c cs c' ∧ b.At (l := l) (s := s) (enc := enc) c' (Function.update cd a rest) := by
  have nw := barrier_counter_nonword b valid
  cases al with
  | store p v acc =>
    exact hat.exec_emit valid real ha hcd (acc_store a p v acc) fun c₁ _ _ => ⟨_, _, _, .store a p .plain v⟩
  | arrive =>
    exact hat.exec_emit valid real ha hcd (acc_nonword_bump (bb := b.arrival) nw _ a) fun c₁ inv₁ _ =>
      ⟨_, _, _, .bump a b.arrival _ fun _ => inv₁.count valid⟩
  | wait thr =>
    refine hat.exec_emit valid real ha hcd (acc_nonword_wait nw _ a _ _ _) fun c₁ inv₁ h₁ =>
      ⟨_, _, _, .wait a b.counter .ge thr b.acquire _ (inv₁.count valid) ?_⟩
    simp only [h₁, issuedBy_snoc_segment]
    exact en thr rfl
  | copy src dst h₁ h₂ =>
    obtain ⟨cs₁, c₁, run₁, at₁⟩ := hat.exec_load valid real ha hcd h₁
    obtain ⟨cs₂, c₂, run₂, at₂⟩ := at₁.exec_emit valid real ha (e := .access .store dst .plain)
      (d := .store (b.rv l s src)) (rest := rest) (by simp [store]) (acc_store a dst (b.rv l s src) h₂)
      fun c₁ _ _ => ⟨_, _, _, .store a dst .plain (b.rv l s src)⟩
    refine ⟨_, _, run_append run₁ run₂, at₂.congr fun y _ => ?_⟩
    by_cases e : y = a
    · subst e; simp
    · simp [Function.update_of_ne e]

/-- Execute a block of instructions without waits. -/
theorem At.exec_list {a : Agent} (ha : a ∈ b.members) (rest : List Instr) :
    ∀ (pre : List Instr), (∀ i ∈ pre, b.Allowed l a i ∧ ∀ thr, i ≠ .emit (.wait b.counter .ge thr b.acquire) .noValue) →
    ∀ {c : Config P} {cd : Agent → List Instr}, b.At (l := l) (s := s) (enc := enc) c cd → cd a = pre ++ rest →
    ∃ cs c', Run l c cs c' ∧ b.At (l := l) (s := s) (enc := enc) c' (Function.update cd a rest)
  | [], _, c, cd, hat, hcd => ⟨[], c, .nil _, hat.congr fun y _ => by
      by_cases e : y = a
      · subst e; simp [hcd]
      · simp [Function.update_of_ne e]⟩
  | i :: pre, ok, c, cd, hat, hcd => by
    obtain ⟨cs₁, c₁, run₁, at₁⟩ := hat.exec_one valid real ha (rest := pre ++ rest) hcd (ok i (by simp)).1
      fun thr e => absurd e ((ok i (by simp)).2 thr)
    obtain ⟨cs₂, c₂, run₂, at₂⟩ := At.exec_list ha rest pre (fun j hj => ok j (by simp [hj])) at₁ (by simp)
    refine ⟨_, _, run_append run₁ run₂, at₂.congr fun y _ => ?_⟩
    by_cases e : y = a
    · subst e; simp
    · simp [Function.update_of_ne e]

/-- Move every member of `L` from its `A` code to its `B` code, one after another. -/
theorem At.loop (A B : Agent → List Instr)
    (adv : ∀ (c : Config P) (cd : Agent → List Instr) (y : Agent), y ∈ b.members →
      b.At (l := l) (s := s) (enc := enc) c cd → cd y = A y → (∀ z ∈ b.members, cd z = A z ∨ cd z = B z) →
      ∃ cs c', Run l c cs c' ∧ b.At (l := l) (s := s) (enc := enc) c' (Function.update cd y (B y))) :
    ∀ (L : List Agent), L.Nodup → (∀ y ∈ L, y ∈ b.members) → ∀ c : Config P,
      b.At (l := l) (s := s) (enc := enc) c (fun y => if y ∈ L then A y else B y) →
      ∃ cs c', Run l c cs c' ∧ b.At (l := l) (s := s) (enc := enc) c' B
  | [], _, _, c, hat => ⟨[], c, .nil _, hat.congr fun y _ => by simp⟩
  | y :: L, nd, sub, c, hat => by
    have nd' := List.nodup_cons.mp nd
    obtain ⟨cs₁, c₁, run₁, at₁⟩ := adv c _ y (sub y (by simp)) hat (by simp)
      (fun z _ => by by_cases h : z ∈ y :: L <;> simp [h])
    have at₁' : b.At (l := l) (s := s) (enc := enc) c₁ (fun z => if z ∈ L then A z else B z) :=
      at₁.congr fun z _ => by
        by_cases e : z = y
        · subst e; simp [nd'.1]
        · simp [Function.update_of_ne e, e]
    obtain ⟨cs₂, c₂, run₂, at₂⟩ := At.loop A B adv L nd'.2 (fun z hz => sub z (by simp [hz])) c₁ at₁'
    exact ⟨_, _, run_append run₁ run₂, at₂⟩

theorem At.arrivals {c : Config P} {cd : Agent → List Instr} (hat : b.At (l := l) (s := s) (enc := enc) c cd)
    {a : Agent} (ha : a ∈ b.members) {t : Nat} (ht : b.arrs (emits (b.rv l s) a (cd a)) = b.phases - t)
    (le : t ≤ b.phases) : b.arrs (issuedBy a c.history) = t := by
  have eq := (hat.codes a ha).2.2
  have := congrArg b.arrs eq
  rw [arrs_append, emits_entry, arrs_gens, ht] at this
  omega

/-- One whole generation for all members. -/
theorem At.generation {n : Nat} (hn : n < b.phases) {c : Config P}
    (hat : b.At (l := l) (s := s) (enc := enc) c (b.rem n)) :
    ∃ cs c', Run l c cs c' ∧ b.At (l := l) (s := s) (enc := enc) c' (b.rem (n+1)) := by
  have nw := barrier_counter_nonword b valid
  -- stores and arrivals
  obtain ⟨cs₁, c₁, run₁, at₁⟩ := At.loop valid real (b.rem n) (b.afterArrival n)
    (fun c cd y hy hat hcd _ => by
      have ok : ∀ i ∈ ((List.finRange b.width).map (fun k => store (b.payload n y k) (b.value n y k)) ++
          [signal b.counter .add 1 b.release]),
          b.Allowed l y i ∧ ∀ thr, i ≠ .emit (.wait b.counter .ge thr b.acquire) .noValue := by
        intro i hi
        refine ⟨allowed_suffix b (hat.codes y hy).2.1
          (allowed_entry b valid (ph := fun _ => b.phases) (fun _ => Nat.le_refl _) hy) i ?_, ?_⟩
        · rw [hcd, rem_split b hn y]; exact List.mem_append_left _ hi
        · intro thr e; subst e
          simp [store, signal] at hi
      exact hat.exec_list valid real hy (b.afterArrival n y) _ ok (hcd.trans (rem_split b hn y)))
    b.members valid.uniqueMembers (fun _ h => h) c (hat.congr fun y hy => by simp [hy])
  -- waits and copies
  obtain ⟨cs₂, c₂, run₂, at₂⟩ := At.loop valid real (b.afterArrival n) (b.rem (n+1))
    (fun c cd y hy hat hcd mid => by
      have sum : (b.members.map fun z => b.arrs (issuedBy z c.history)).sum =
          b.members.length * (n+1) := by
        refine sum_const _ _ _ fun z hz => hat.arrivals valid real hz ?_ (by omega)
        rcases mid z hz with e | e <;> rw [e]
        · exact arrs_afterArrival b _ n z
        · rw [arrs_rem]
      have hcd' : cd y = wait b.counter .ge ((n+1) * b.members.length) b.acquire ::
          ((List.finRange b.width).map (fun k => Instr.copy (b.payload n (b.peer y) k) (b.receipt n y k)) ++
            b.rem (n+1) y) := by rw [hcd]; rfl
      obtain ⟨cs₁, c₁, run₁, at₁⟩ := hat.exec_one valid real hy hcd' (by exact .wait _) fun thr e => by
        simp [wait] at e
        subst e
        rw [sum]
        exact Nat.le_of_eq (Nat.mul_comm _ _)
      have ok : ∀ i ∈ (List.finRange b.width).map (fun k => Instr.copy (b.payload n (b.peer y) k) (b.receipt n y k)),
          b.Allowed l y i ∧ ∀ thr, i ≠ .emit (.wait b.counter .ge thr b.acquire) .noValue := by
        intro i hi
        simp only [List.mem_map] at hi
        obtain ⟨k, -, rfl⟩ := hi
        have st := valid.storage n hn y hy k
        exact ⟨.copy _ _ st.2.1 st.2.2, fun thr e => by cases e⟩
      obtain ⟨cs₂, c₂, run₂, at₂⟩ := at₁.exec_list valid real hy (b.rem (n+1) y) _ ok (by simp)
      refine ⟨_, _, run_append run₁ run₂, at₂.congr fun z _ => ?_⟩
      by_cases e : z = y
      · subst e; simp
      · simp [Function.update_of_ne e])

    b.members valid.uniqueMembers (fun _ h => h) c₁ (at₁.congr fun y hy => by simp [hy])
  exact ⟨_, _, run_append run₁ run₂, at₂⟩

theorem At.generations {c : Config P} : ∀ k n, n + k = b.phases →
    b.At (l := l) (s := s) (enc := enc) c (b.rem n) →
    ∃ cs c', Run l c cs c' ∧ b.At (l := l) (s := s) (enc := enc) c' (b.rem b.phases)
  | 0, n, e, hat => by simp at e; subst e; exact ⟨[], c, .nil _, hat⟩
  | k+1, n, e, hat => by
    obtain ⟨cs₁, c₁, run₁, at₁⟩ := hat.generation valid real (by omega)
    obtain ⟨cs₂, c₂, run₂, at₂⟩ := At.generations (c := c₁) k (n+1) (by omega) at₁
    exact ⟨_, _, run_append run₁ run₂, at₂⟩

/-- Members still holding a cursor stand at the end of their code. -/
theorem finish_all : ∀ (L : List Agent), L.Nodup → (∀ y ∈ L, y ∈ b.members) → ∀ c : Config P,
    b.Inv l s (fun _ => b.phases) enc c →
    (∀ y ∈ b.members, (y ∈ L → c.pc y = some (.ready (enc y [])) ∧ Suffix (b.entry (fun _ => b.phases) y) []) ∧
      (y ∉ L → c.pc y = none)) →
    ∃ cs c', Run l c cs c' ∧ Complete c'
  | [], _, _, c, inv, h => ⟨[], c, .nil _, fun a => by
      by_cases ha : a ∈ b.members
      · exact (h a ha).2 (by simp)
      · exact (inv.outside a ha).1, fun o ho => by rw [inv.pending] at ho; cases ho⟩
  | y :: L, nd, sub, c, inv, h => by
    have hph : ∀ a : Agent, (fun _ : Agent => b.phases) a ≤ b.phases := fun _ => Nat.le_refl _
    have nd' := List.nodup_cons.mp nd
    have hy := sub y (by simp)
    obtain ⟨hpc, suf⟩ := (h y hy).1 (by simp)
    have st := seg_step real hy suf hpc
    have inv₁ := inv.step valid hph real st
    obtain ⟨cs, c', run, done⟩ := finish_all L nd'.2 (fun z hz => sub z (by simp [hz])) _ inv₁ (by
      intro z hz
      by_cases e : z = y
      · subst e
        exact ⟨fun h' => absurd h' nd'.1, fun _ => by simp [nextAction, Next.cursor]⟩
      · refine ⟨fun hzL => ?_, fun hzL => ?_⟩
        · simpa [Function.update_of_ne e] using (h z hz).1 (by simp [hzL])
        · simpa [Function.update_of_ne e] using (h z hz).2 (by simp [e, hzL]))
    exact ⟨_, _, .cons st run, done⟩

theorem completes_run :
    ∃ sched f, Run l (l.initial s) sched f ∧ Complete f := by
  have init : b.At (l := l) (s := s) (enc := enc) (l.initial s) (b.rem 0) := by
    refine ⟨Inv.initial real, fun a ha => ?_⟩
    rw [rem_zero]
    refine ⟨?_, .start, rfl⟩
    show (l.start a).map Cursor.ready = _
    rw [real.1 a]; simp [bodyUpTo, ha]
  obtain ⟨cs₁, c₁, run₁, at₁⟩ := At.generations valid real b.phases 0 (by omega) init
  obtain ⟨cs₂, c₂, run₂, done⟩ := finish_all valid real b.members valid.uniqueMembers (fun _ h => h) c₁
    at₁.inv fun y hy => ⟨fun _ => by
      obtain ⟨hpc, suf, -⟩ := at₁.codes y hy
      rw [rem_end] at hpc suf
      exact ⟨hpc, suf⟩, fun h' => absurd hy h'⟩
  exact ⟨_, _, run_append run₁ run₂, done⟩

end complete

/-! ## The final memory -/

theorem Inv.final_mem {P : Type} {l : Launch P} {s : DistState} {enc : Agent → List Instr → P}
    (valid : b.Valid l) {c : Config P} (inv : b.Inv l s (fun _ => b.phases) enc c) (done : Complete c) :
    c.mem = b.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s := by
  have hph : ∀ a : Agent, (fun _ : Agent => b.phases) a ≤ b.phases := fun _ => Nat.le_refl _
  have hfull : ∀ a ∈ b.members, issuedBy a c.history = b.gens (b.rv l s) a 0 b.phases := by
    intro a ha
    obtain ⟨code, -, cur, eq⟩ := inv.agents a ha
    rw [done.1 a] at cur
    change code = [] at cur
    subst cur
    simpa [emits, emits_entry] using eq
  have pm := storesOf_perm b.members valid.uniqueMembers c.history fun a x hx => inv.issued_mem hx
  rw [List.flatMap_congr fun a ha => by rw [hfull a ha]] at pm
  rw [inv.mem]
  exact foldl_put_perm _ (pm.trans (all_stores_perm b valid s)) (inv.stores_nodup valid hph) s

end PhaseBarrier

namespace PhaseBarrier

/-- UNSIGNED. S6.4/#63. With the exact roster, the kth arrival of each member
precedes each kth successful wait. No post-barrier copy reads a future phase. -/
theorem phaseBarrier_correct {P : Type} (b : PhaseBarrier) (l : Launch P) (s : DistState)
    (sound : SoundLaunch l) (valid : b.Valid l) (program : Realizes l b.body) :
    Outcome l s (fun final => final =
      b.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s) := by
  obtain ⟨enc, real⟩ := real_of_realizes b (ph := fun _ => b.phases) program
  have hph : ∀ a : Agent, (fun _ : Agent => b.phases) a ≤ b.phases := fun _ => Nat.le_refl _
  have reach : ∀ sched f, Run l (l.initial s) sched f → b.Inv l s (fun _ => b.phases) enc f :=
    fun _ _ run => (Inv.initial real).run valid hph real run
  refine ⟨⟨⟨sound, fun _ _ run => (reach _ _ run).drf valid hph,
    fun _ _ run => (reach _ _ run).no_fault valid hph real⟩,
    fun _ _ run done => (reach _ _ run).final_mem b valid done⟩, ?_⟩

  obtain ⟨sched, f, run, done⟩ := completes_run (s := s) valid real
  exact ⟨sched, f, run, done, (reach _ _ run).drf valid hph⟩

end PhaseBarrier
end VeriTile.Dist.Protocol
