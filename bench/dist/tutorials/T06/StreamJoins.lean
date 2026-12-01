import Mathlib.Data.Nat.Pairing
import VeriTile.Dist.StreamJoinOrder.Source

/-! Private S4 signal words for the dynamic joins in one or more T06 calls (#721).
The host submission index distinguishes the separate executions of T06:346. -/
namespace VeriTile.Bench.T06.StreamJoins
open VeriTile.Dist VeriTile.Dist.StreamJoinOrder

structure Key where
  rank : Rank
  invocation : Nat
  cut : Nat
  deriving DecidableEq

def key (invocation : Nat) (u : Use) : Key := ⟨u.rank, invocation, u.callAt⟩

def word (k : Key) : Addr :=
  ⟨.global k.rank, "T06.join", Nat.pair k.invocation k.cut⟩

theorem word_injective : Function.Injective word := by
  rintro ⟨r,i,c⟩ ⟨s,j,d⟩ h
  simpa [word, Nat.pair_eq_pair] using h

/-- Words reserved by other dynamic calls include earlier and later iterations
on the same host stream. The exclusion is by dynamic identity. -/
def book (source : Set Addr) (k : Key) : Bookkeeping :=
  ⟨word k, source ∪ {p | ∃ other, other ≠ k ∧ word other = p}⟩

/-- Initialize the invocation's words collectively, leaving other cells unchanged. -/
def zeroWords (keys : List Key) (s : DistState) : DistState :=
  { s with cell := fun p => if p ∈ keys.map word then .of .nat 0 else s.cell p }

theorem source_preserved {keys : List Key} {source : Set Addr} (s : DistState)
    (disjoint : ∀ k ∈ keys, word k ∉ source) {p : Addr} (hp : p ∈ source) :
    (zeroWords keys s).cell p = s.cell p := by
  have h : p ∉ keys.map word := by
    intro h
    obtain ⟨k,hk,rfl⟩ := List.mem_map.mp h
    exact disjoint k hk hp
  exact if_neg h

theorem valid {u : Use} {inv : Nat} {keys : List Key} {source : Set Addr}
    (s : DistState) (member : key inv u ∈ keys) (fresh : word (key inv u) ∉ source) :
    (book source (key inv u)).Valid u (zeroWords keys s) := by
  refine ⟨rfl, ?_, ?_⟩
  · rintro (h | ⟨k, ne, eq⟩)
    · exact fresh h
    · exact ne (word_injective eq)
  · have h := List.mem_map_of_mem (f := word) member
    simp only [book, zeroWords, if_pos h]
    rfl

/-- Each dynamic join uses precisely the plan of the registered source reading.
At T06:390 the plan has no acquire when the P2P stream has no later action. -/
theorem sourceHandoff {u : Use} {inv : Nat} {keys : List Key} {source : Set Addr}
    (s : DistState) (member : key inv u ∈ keys) (fresh : word (key inv u) ∉ source)
    (order : Assumption.same_rank_stream_join_order u) :
    SourceHandoff u (book source (key inv u)) (zeroWords keys s)
      ((book source (key inv u)).plan u) := .pinned order (valid s member fresh)

theorem different_cuts {inv : Nat} {u v : Use} (h : u.callAt ≠ v.callAt) :
    word (key inv u) ≠ word (key inv v) := by
  intro eq
  exact h (congrArg Key.cut (word_injective eq))

theorem different_invocations {i j : Nat} {u v : Use} (h : i ≠ j) :
    word (key i u) ≠ word (key j v) := by
  intro eq
  exact h (congrArg Key.invocation (word_injective eq))

end VeriTile.Bench.T06.StreamJoins
