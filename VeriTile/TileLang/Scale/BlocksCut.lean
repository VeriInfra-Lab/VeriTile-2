import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Exec
import VeriTile.TileLang.DSL.Expr

/-! UNSIGNED (#2804 F4). Launch facts, per-agent rendezvous state and the events of the
`T.sync_blocks(barrier)` and `T.barrier_blocks(barrier)` cuts of the TileScale cursor
(`Cursor.resolveCut`).

**Shared key.** Both calls on one barrier tensor read the signed rows
`Rows.TileScale.«sync_blocks»` and `Rows.TileScale.«barrier_blocks»` with the same key and
one epoch count, so they bump and wait on the same counter `.rendezvous (4 * key + 2)`.
A `T.sync_blocks` before two `T.barrier_blocks` (K23 `DD:61`, `DD:70`, `DD:99`) therefore
waits for `N`, `2 N` and `3 N` arrivals, not `N` and `2 N`.

The cursor holds only lexical state, so the facts live in its bindings under names that no
source identifier can spell, each one per barrier tensor identifier `n`:

- `keyName n`, `countName n`: the rendezvous key and the arrivals per epoch (the signed
  row's `count`, the participating roster size). A launch binds them once, for example with
  `declare n key count` ahead of the body. Without them the cut is refused.
- `phaseName n`: how many rendezvous events this agent has issued on `n`. An even count means
  the next event is an arrival, an odd one a return. A missing binding is the count 0.

**Word release (DL-140).** Tier-A item 1 of the #2597 preparation decision: the arrival of
`T.barrier_blocks` also releases into the `barrier_signal` words, so that a later acquire
load of a word forms a `SyncEdge`. The arm models this as a named lowering premise, since
the template body is not source the front end reads: an agent on rank `r` adds `1`, with a
system-scope release, to word `barrier[r]` of each peer copy it signals (`wordOn`). A CTA
signals every rank below the tensor's extent; thread `t` signals rank `t` only, if
`t < extent`, as DeepEP's `barrier_block` does. `T.sync_blocks` releases nothing: its row has
no memory order.

**Separate groups (#2804 F21).** The pinned template (`tl_templates/cuda/sync.h` at
`9ba8a605`, lines 163–181) enters with `memory_fence_sys()` and `__syncthreads()`, then has each
thread `tid < num_ranks` issue two separate system-scope atomics on the words, then spins on
its own words. The words are not written by the entry, so each word release is its own
singleton group (`wordsName`, `Site.nextRelease`), and every group of the arm is a singleton,
hence a `CASGroup`. The releases come before the arrival: the source exits only once its spin
has seen every peer's write into its own words, and the model's return counts arrivals, so a
return implies every peer's releases only if each agent releases before it arrives. -/

namespace VeriTile.TileLang.Scale.BlocksCut
open Lean VeriTile.Dist VeriTile.Dist.Primitive

/-- Not a Python identifier, so no source name collides with it. -/
def keyName (n : Name) : Name := .str n "#rendezvous_key"

/-- Not a Python identifier, so no source name collides with it. -/
def countName (n : Name) : Name := .str n "#rendezvous_count"

/-- Not a Python identifier, so no source name collides with it. -/
def phaseName (n : Name) : Name := .str n "#rendezvous_phase"

/-- Binds the rendezvous key and the arrivals per epoch of the barrier tensor `n`. -/
def declare (n : Name) (key count : Nat) : List Statement :=
  [.assign (.variable (keyName n)) (.integer key), .assign (.variable (countName n)) (.integer count)]

/-- A non-negative integer launch fact. -/
def natOf (names : List (Name × Expr.Scalar)) (x : Name) (what : String) : Except String Nat :=
  match names.lookup x with
  | some (.integer k) => if 0 ≤ k then .ok k.toNat else .error s!"negative rendezvous {what}"
  | _ => .error s!"block rendezvous needs the launch {what}"

/-- #2804 F21. Not a Python identifier, so no source name collides with it. -/
def wordsName (n : Name) : Name := .str n "#rendezvous_words"

/-- #2804 F21. The word releases issued on `n` since the agent's last arrival or return there.
A missing binding is the count 0. -/
def wordsOf (names : List (Name × Expr.Scalar)) (n : Name) : Nat :=
  match names.lookup (wordsName n) with
  | some (.integer k) => k.toNat
  | _ => 0

/-- The number of rendezvous events issued so far on `n`. -/
def phaseOf (names : List (Name × Expr.Scalar)) (n : Name) : Except String Nat :=
  match names.lookup (phaseName n) with
  | none => .ok 0
  | some (.integer k) => if 0 ≤ k then .ok k.toNat else .error "negative rendezvous phase"
  | some _ => .error "rendezvous phase is not an integer"

/-- The arrivals per epoch from the bindings. -/
def countOf (names : List (Name × Expr.Scalar)) (n : Name) : Except String Nat := do
  let c ← natOf names (countName n) "count"
  unless 0 < c do throw "block rendezvous needs a positive count"
  return c

/-- `true` for `T.barrier_blocks`, `false` for `T.sync_blocks`. -/
def row (release : Bool) : Row :=
  if release then Rows.TileScale.«barrier_blocks» else Rows.TileScale.«sync_blocks»

/-- The signed arguments of the `k / 2 + 1`-th call. -/
def args (a : Agent) (word : Addr) (key count k : Nat) : Primitive.Args :=
  { issuer := a, cells := [], src := [], dst := [], word, key, epoch := k / 2 + 1, count }

/-- The rendezvous counter of `key`. -/
def counter (key : Nat) : Counter := .rendezvous (4 * key + 2)

/-- The arrival mode of the signed row. -/
def arrivalMode (release : Bool) : Dist.Mode := if release then .atomic .sys .release else .plain

/-- Event `k` of an agent's rendezvous calls, written out: the arrival of call `k / 2 + 1`
for an even `k`, its return (a plain wait, E-TS8) for an odd `k`. -/
def half (release : Bool) (key count k : Nat) : Event :=
  if k % 2 = 0 then .bump ⟨counter key, .add, 1, arrivalMode release⟩
  else .wait (counter key) .ge ((k / 2 + 1) * count) .plain

/-- Event `k`, read from the signed row. -/
def roundEvent (release : Bool) (a : Agent) (word : Addr) (key count k : Nat) :
    Except String Event :=
  match (row release).instantiate (args a word key count k) with
  | some (.barrier bump wait _) => .ok (if k % 2 = 0 then bump else wait)
  | _ => .error "block rendezvous needs a positive count"

/-- The two halves are those of the signed rows (`Kernels.notify_sync_blocks_lower` and
`notify_barrier_blocks_lower` state the same instances for the K23/K24 sites). -/
theorem roundEvent_eq (release : Bool) (a : Agent) (word : Addr) (key : Nat) {count : Nat}
    (k : Nat) (hc : 0 < count) :
    roundEvent release a word key count k = .ok (half release key count k) := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hc)
  by_cases hk : k % 2 = 0 <;> cases release <;> simp [roundEvent, row, args, half, counter,
    arrivalMode, hk] <;> rfl

/-- Word `barrier[r]` of the copy of the barrier tensor on rank `d`: the same region and
offset on that rank (the symmetric layout, part of DL-140). -/
def wordOn (base : Addr) (stride r d : Nat) : Addr :=
  ⟨.global d, base.region, base.offset + r * stride⟩

/-- The ranks whose word `barrier[rank]` the agent releases into. -/
def peers (a : Agent) (extent : Nat) : Except String (List Nat) :=
  match a with
  | .cta _ => .ok (List.range extent)
  | .thread _ _ t => .ok (if t < extent then [t] else [])
  | _ => .error "block rendezvous needs a CTA or thread agent"

/-- One word release (DL-140). -/
def wordRelease (base : Addr) (stride r d : Nat) : Event :=
  .bump ⟨.word (wordOn base stride r d), .add, 1, .atomic .sys .release⟩

/-- The checked operands of one call: the barrier view, its extent and stride, the key, the
arrivals per epoch, the agent's phase on the tensor and the ranks it releases into. -/
structure Site where
  view : Expr.Region
  extent : Nat
  stride : Nat
  key : Nat
  count : Nat
  phase : Nat
  peers : List Nat

/-- The extra members of the arrival group of `T.barrier_blocks` (DL-140). -/
def Site.releases (x : Site) (a : Agent) : List VeriTile.Dist.Emission :=
  x.peers.map fun d => ⟨a, wordRelease x.view.base x.stride a.rankOf d, .noValue⟩

/-- #2804 F21. The next word release of the agent: release `j` of `T.barrier_blocks` before
its arrival (an even phase), while one is left. -/
def Site.nextRelease (x : Site) (a : Agent) (release : Bool) (j : Nat) : Option Emission :=
  if release && x.phase % 2 == 0 then (x.releases a)[j]? else none

theorem phaseOf_cons (names : List (Name × Expr.Scalar)) (n : Name) (k : Nat) :
    phaseOf ((phaseName n, .integer (k + 1)) :: names) n = .ok (k + 1) := by
  simp [phaseOf, List.lookup]
  omega

private theorem key_ne_phase (n : Name) : (keyName n == phaseName n) = Bool.false := by
  simp [keyName, phaseName]

private theorem count_ne_phase (n : Name) : (countName n == phaseName n) = Bool.false := by
  simp [countName, phaseName]

theorem natOf_key_cons (names : List (Name × Expr.Scalar)) (n : Name) (v : Expr.Scalar) (w : String) :
    natOf ((phaseName n, v) :: names) (keyName n) w = natOf names (keyName n) w := by
  simp only [natOf, List.lookup, key_ne_phase]

theorem countOf_cons (names : List (Name × Expr.Scalar)) (n : Name) (v : Expr.Scalar) :
    countOf ((phaseName n, v) :: names) n = countOf names n := by
  simp only [countOf, natOf, List.lookup, count_ne_phase]

theorem countOf_pos {names : List (Name × Expr.Scalar)} {n : Name} {c : Nat}
    (h : countOf names n = .ok c) : 0 < c := by
  unfold countOf at h
  cases hn : natOf names (countName n) "count" with
  | error e => simp [hn, bind, Except.bind] at h
  | ok m =>
    by_cases hm : 0 < m
    · simp [hn, hm, bind, Except.bind, pure, Except.pure] at h
      omega
    · simp [hn, hm, bind, Except.bind] at h

private theorem key_ne_words (n : Name) : (keyName n == wordsName n) = Bool.false := by
  simp [keyName, wordsName]

private theorem count_ne_words (n : Name) : (countName n == wordsName n) = Bool.false := by
  simp [countName, wordsName]

private theorem phase_ne_words (n : Name) : (phaseName n == wordsName n) = Bool.false := by
  simp [phaseName, wordsName]

private theorem words_ne_phase (n : Name) : (wordsName n == phaseName n) = Bool.false := by
  simp [phaseName, wordsName]

theorem wordsOf_cons (names : List (Name × Expr.Scalar)) (n : Name) (j : Nat) :
    wordsOf ((wordsName n, .integer j) :: names) n = j := by
  simp [wordsOf, List.lookup]

theorem wordsOf_phase_cons (names : List (Name × Expr.Scalar)) (n : Name) (v : Expr.Scalar) :
    wordsOf ((phaseName n, v) :: names) n = wordsOf names n := by
  simp only [wordsOf, List.lookup, words_ne_phase]

theorem natOf_key_words (names : List (Name × Expr.Scalar)) (n : Name) (v : Expr.Scalar) (w : String) :
    natOf ((wordsName n, v) :: names) (keyName n) w = natOf names (keyName n) w := by
  simp only [natOf, List.lookup, key_ne_words]

theorem countOf_words (names : List (Name × Expr.Scalar)) (n : Name) (v : Expr.Scalar) :
    countOf ((wordsName n, v) :: names) n = countOf names n := by
  simp only [countOf, natOf, List.lookup, count_ne_words]

theorem phaseOf_words (names : List (Name × Expr.Scalar)) (n : Name) (v : Expr.Scalar) :
    phaseOf ((wordsName n, v) :: names) n = phaseOf names n := by
  simp only [phaseOf, List.lookup, phase_ne_words]

/-- A warp-group or rank agent has no rendezvous reading. -/
theorem peers_other {a : Agent} (h : (∀ c, a ≠ .cta c) ∧ ∀ c g t, a ≠ .thread c g t) (e : Nat) :
    peers a e = .error "block rendezvous needs a CTA or thread agent" := by
  cases a with
  | cta c => exact absurd rfl (h.1 c)
  | thread c g t => exact absurd rfl (h.2 c g t)
  | _ => rfl

end VeriTile.TileLang.Scale.BlocksCut
