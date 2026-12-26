import VeriTile.Dist.Event.TileLangNamedBarrier
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.TileLang.Scale.SyncCutMeta

/-! UNSIGNED sign-package TileScale cursor connection for #1557 (owner decision (b) +
owner list 81 item 11 decision (c)): connects `T.sync_threads(barrier_id, arrive_count)` to
`TileLangNamedBarrier.underReading` without modifying `VeriTile/TileLang/Scale/Cursor.lean`,
`SyncCut.lean`, or `SyncCutMeta.lean`.

Existing `Cursor.resolveCut` stays untouched (keeping DL-110 refusal on named `T.sync_threads`
until sign-off). Callers that opt into named barriers use `Cursor.resolveCutWithNamed` and
`Cursor.cutAfterWithNamed` with an explicit `named : List Nat` declaration and an explicit
`NamedBarrierReading` (or signed TileScale A4 + A5(b) via `namedSyncThreads_round_tileScale`).

Launch and per-thread named-barrier state live in the cursor's lexical bindings under names no
source identifier can spell:
- `SyncCut.threadsName`: the block's thread count (shared with plain `T.sync_threads()`).
- `SyncCut.phaseName`: the plain `T.sync_threads()` per-thread event tally (shared with `SyncCut`).
- `NamedSyncCut.phaseName id`: how many named-barrier events this thread has issued on barrier
  `id` (even = next event is arrival, odd = next event is return; missing = 0).

Under owner decision (c) (owner list 81 item 11), plain `T.sync_threads()` stays on
`blockPhaseObjectWithNamed named c threads` (`Counter.phase c (blockPhaseId named warps)`),
named barrier `id = 0` shares that exact same counter (`NamedSyncCut.namedHalf_id0_eq_blockPhaseObject`),
and every non-zero `id ∈ named` (`id ≠ 0`) uses `Counter.phase c id` (provably disjoint from
`blockPhaseObjectWithNamed` via `blockPhaseObjectWithNamed_ne_named`). Per owner list 82 item 5
(answered (a)), the per-kind tallies `SyncCut.phaseName` and `NamedSyncCut.phaseName 0` stay
separate on the shared id-0 counter (`T.sync_threads()` waits for `(k / 2 + 1) * threads` and
`T.sync_threads(0, n)` waits for `(k / 2 + 1) * n`, each on its own per-thread tally), and no
completion claim is made for a CTA that uses both (draft limits row in the sign package). -/

namespace VeriTile.TileLang.Scale

open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang.Exec

namespace NamedSyncCut

/-- Reserved per-ID phase counter binding name; not a Python identifier. -/
def phaseName (id : Nat) : Name := .str .anonymous s!"#named_barrier_phase_{id}"

private theorem digitChar_inj {a b : Nat} (ha : a < 10) (hb : b < 10)
    (h : Nat.digitChar a = Nat.digitChar b) : a = b := by
  have hc := congrArg Char.toNat h
  interval_cases a <;> interval_cases b <;> first | rfl | (simp [Nat.digitChar] at hc)

private theorem toDigitsCore_length_ge (f n : Nat) (ds : List Char) :
    ds.length ≤ (Nat.toDigitsCore 10 f n ds).length := by
  induction f generalizing n ds with
  | zero => simp [Nat.toDigitsCore]
  | succ f ih =>
    simp only [Nat.toDigitsCore]
    split
    · simp
    · have := ih (n / 10) (Nat.digitChar (n % 10) :: ds)
      simp at this ⊢
      omega

private theorem toDigitsCore_length_gt {f n : Nat} {ds : List Char} (hf : 0 < f) (hn : 10 ≤ n) :
    ds.length + 1 < (Nat.toDigitsCore 10 (f + 1) n ds).length := by
  simp only [Nat.toDigitsCore]
  rw [if_neg (by omega : ¬ n / 10 = 0)]
  cases f with
  | zero => omega
  | succ f' =>
    simp only [Nat.toDigitsCore]
    split
    · simp
    · have hge := toDigitsCore_length_ge f' ((n / 10) / 10)
        (Nat.digitChar ((n / 10) % 10) :: Nat.digitChar (n % 10) :: ds)
      simp at hge
      omega

private theorem nat_toDigitsCore_inj :
    ∀ {f₁ f₂ : Nat} {n₁ n₂ : Nat} {ds₁ ds₂ : List Char},
      n₁ < f₁ → n₂ < f₂ →
      Nat.toDigitsCore 10 f₁ n₁ ds₁ = Nat.toDigitsCore 10 f₂ n₂ ds₂ →
      ds₁.length = ds₂.length →
      n₁ = n₂ ∧ ds₁ = ds₂ := by
  intro f₁
  induction f₁ with
  | zero => intro _ _ _ _ _ h1; omega
  | succ f₁ ih =>
    intro f₂ n₁ n₂ ds₁ ds₂ h1 h2 heq hlen
    cases f₂ with
    | zero => omega
    | succ f₂ =>
      by_cases hz1 : n₁ / 10 = 0 <;> by_cases hz2 : n₂ / 10 = 0
      · simp only [Nat.toDigitsCore, hz1, hz2, ↓reduceIte] at heq
        have hcons := List.cons.inj heq
        have hd : n₁ = n₂ := by
          have hm1 : n₁ % 10 = n₁ := Nat.mod_eq_of_lt (by omega)
          have hm2 : n₂ % 10 = n₂ := Nat.mod_eq_of_lt (by omega)
          rw [hm1, hm2] at hcons
          exact digitChar_inj (by omega) (by omega) hcons.1
        exact ⟨hd, hcons.2⟩
      · exfalso
        have hlen1 : (Nat.toDigitsCore 10 (f₁ + 1) n₁ ds₁).length = ds₁.length + 1 := by
          simp [Nat.toDigitsCore, hz1]
        have hlt := toDigitsCore_length_gt (f := f₂) (n := n₂) (ds := ds₂) (by omega) (by omega)
        rw [heq] at hlen1
        omega
      · exfalso
        have hlen2 : (Nat.toDigitsCore 10 (f₂ + 1) n₂ ds₂).length = ds₂.length + 1 := by
          simp [Nat.toDigitsCore, hz2]
        have hlt := toDigitsCore_length_gt (f := f₁) (n := n₁) (ds := ds₁) (by omega) (by omega)
        rw [← heq] at hlen2
        omega
      · simp only [Nat.toDigitsCore, hz1, hz2, ↓reduceIte] at heq
        have h1' : n₁ / 10 < f₁ := by omega
        have h2' : n₂ / 10 < f₂ := by omega
        have hlen' : (Nat.digitChar (n₁ % 10) :: ds₁).length =
            (Nat.digitChar (n₂ % 10) :: ds₂).length := by simp [hlen]
        obtain ⟨hdiv, hds⟩ := ih h1' h2' heq hlen'
        have hcons := List.cons.inj hds
        have hmod : n₁ % 10 = n₂ % 10 :=
          digitChar_inj (Nat.mod_lt n₁ (by decide)) (Nat.mod_lt n₂ (by decide)) hcons.1
        exact ⟨by omega, hcons.2⟩

private theorem nat_repr_inj {n₁ n₂ : Nat} (h : Nat.repr n₁ = Nat.repr n₂) : n₁ = n₂ := by
  unfold Nat.repr Nat.toDigits at h
  have hlist : Nat.toDigitsCore 10 (n₁ + 1) n₁ [] = Nat.toDigitsCore 10 (n₂ + 1) n₂ [] := by
    have := congrArg String.toList h
    simpa [String.toList_ofList] using this
  exact (nat_toDigitsCore_inj (Nat.lt_succ_self n₁) (Nat.lt_succ_self n₂) hlist rfl).1

private theorem nat_toString_inj {n₁ n₂ : Nat} (h : toString n₁ = toString n₂) : n₁ = n₂ :=
  nat_repr_inj h

theorem phaseName_ne_threadsName (id : Nat) : phaseName id ≠ SyncCut.threadsName := by
  intro h
  have hs : ("#named_barrier_phase_" ++ toString id).toList = ("#block_threads" : String).toList :=
    congrArg String.toList (Name.str.inj h).2
  rw [String.toList_append] at hs
  have h2 := congrArg (·[1]?) hs
  simp at h2

theorem phaseName_ne_blockPhaseName (id : Nat) : phaseName id ≠ SyncCut.phaseName := by
  intro h
  have hs : ("#named_barrier_phase_" ++ toString id).toList =
      ("#block_barrier_phase" : String).toList :=
    congrArg String.toList (Name.str.inj h).2
  rw [String.toList_append] at hs
  have h2 := congrArg (·[1]?) hs
  simp at h2

theorem phaseName_ne_of_ne {id₁ id₂ : Nat} (h : id₁ ≠ id₂) : phaseName id₁ ≠ phaseName id₂ := by
  intro heq
  have hs : "#named_barrier_phase_" ++ toString id₁ = "#named_barrier_phase_" ++ toString id₂ :=
    (Name.str.inj heq).2
  have hlist := congrArg String.toList hs
  simp only [String.toList_append] at hlist
  have htail := List.append_cancel_left hlist
  have hstr : toString id₁ = toString id₂ := by
    apply String.ext
    simpa using htail
  exact h (nat_toString_inj hstr)

/-- Number of named-barrier events this thread has issued on `id` so far. -/
def phaseOf (id : Nat) (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup (phaseName id) with
  | none => .ok 0
  | some (.integer k) => if 0 ≤ k then .ok k.toNat else .error "negative named barrier phase"
  | some _ => .error "named barrier phase is not an integer"

/-- The phase object of plain `T.sync_threads()` in a launch with declared `named` barrier IDs. -/
def blockPhaseObjectWithNamed (named : List Nat) (c : Cta) (threads : Nat) : Counter :=
  .phase c (blockPhaseId named ((threads + 31) / 32))

/-- Phase object of a named barrier `id` in a launch declaring `named` with `threads` threads per
block (owner decision (c)): `id = 0` shares `blockPhaseObjectWithNamed named c threads`, while
every `id ≠ 0` uses `Counter.phase c id`. -/
def phaseObject (named : List Nat) (c : Cta) (threads id : Nat) : Counter :=
  TileLangNamedBarrier.namedPhaseObject named ((threads + 31) / 32) c id

/-- Event `k` of a thread's named barrier on `id` in CTA `c` (launch declaring `named`, `threads`
threads per block): arrival for even `k`, return for odd `k`. Under owner decision (c), `id = 0`
emits on `blockPhaseObjectWithNamed named c threads`. -/
def half (named : List Nat) (c : Cta) (threads id count k : Nat) : Event :=
  if k % 2 = 0 then .bump ⟨phaseObject named c threads id, .add, 1, .atomic .cta .release⟩
  else .wait (phaseObject named c threads id) .ge ((k / 2 + 1) * count) (.atomic .cta .acquire)

/-- `NamedArgs` record for event `k` of a named barrier call on `id`. -/
def namedArgs (named : List Nat) (a : Agent) (threads id count k : Nat) :
    TileLangNamedBarrier.NamedArgs :=
  { issuer := a, barrierId := id, count, epoch := k / 2 + 1, named, threads,
    warps := (threads + 31) / 32 }

/-- Event `k` of a thread's named barrier `T.sync_threads(id, count)`, obtained via
`TileLangNamedBarrier.underReading`. -/
def namedEvent (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    (a : Agent) (threads id count k : Nat) : Except String Event :=
  match TileLangNamedBarrier.underReading r (.namedBarrier (.integer id) (.integer count))
      (namedArgs named a threads id count k) with
  | some (.barrier bump wait _) => .ok (if k % 2 = 0 then bump else wait)
  | _ =>
    match a with
    | .thread _ _ _ =>
      if id ∉ named then .error "named sync_threads barrier_id is not declared"
      else if count = 0 then .error "named sync_threads needs a positive arrive_count"
      else if threads < count then .error "named sync_threads arrive_count exceeds block threads"
      else .error "named sync_threads has no reading"
    | _ => .error "named sync_threads needs a thread agent"

/-- Event `k` of plain `T.sync_threads()` in a launch with declared `named` barrier IDs. -/
def blockHalfWithNamed (named : List Nat) (c : Cta) (threads k : Nat) : Event :=
  if k % 2 = 0 then
    .bump ⟨blockPhaseObjectWithNamed named c threads, .add, 1, .atomic .cta .release⟩
  else
    .wait (blockPhaseObjectWithNamed named c threads) .ge ((k / 2 + 1) * threads)
      (.atomic .cta .acquire)

/-- Signed `TileLangSync.Args` for plain `T.sync_threads()` in a launch declaring `named`. -/
def blockArgsWithNamed (named : List Nat) (a : Agent) (threads k : Nat) : TileLangSync.Args :=
  { issuer := a, barrier := ⟨.global a.rankOf, ⟨""⟩, 0⟩, epoch := k / 2 + 1,
    named, threads, warps := (threads + 31) / 32 }

/-- Event `k` of plain `T.sync_threads()` in a launch declaring `named`, via signed
`TileLangSync.blockBarrier`. -/
def blockEventWithNamed (named : List Nat) (a : Agent) (threads k : Nat) : Except String Event :=
  match TileLangSync.blockBarrier (blockArgsWithNamed named a threads k) with
  | some (.barrier bump wait _) => .ok (if k % 2 = 0 then bump else wait)
  | _ => .error "sync_threads needs a thread agent"

/-! ## Event-level characterization and refusal theorems -/

/-- Under valid guards, `namedEvent` emits `half named c threads id count k` (`id = 0` emits on
`blockPhaseObjectWithNamed named c threads`). -/
theorem namedEvent_eq (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    {c : Cta} {g t threads id count : Nat} (k : Nat)
    (hmem : id ∈ named) (hc : 0 < count) (hle : count ≤ threads) :
    namedEvent r named (.thread c g t) threads id count k = .ok (half named c threads id count k) := by
  unfold namedEvent
  rw [TileLangNamedBarrier.namedBarrier_eq r _ _ (namedArgs named (.thread c g t) threads id count k)
    rfl hmem hc hle (Nat.succ_pos _) rfl]
  by_cases h : k % 2 = 0 <;> simp [half, phaseObject, namedArgs, h]

/-- Owner decision (c) at the cursor level (owner list 81 item 11): `NamedSyncCut.half` for
`id = 0` emits on `blockPhaseObjectWithNamed named c threads`, the exact same phase counter as
plain `T.sync_threads()` (`blockHalfWithNamed`). -/
theorem namedHalf_id0_eq_blockPhaseObject (named : List Nat) (c : Cta)
    (threads count k : Nat) :
    half named c threads 0 count k =
      if k % 2 = 0 then
        .bump ⟨blockPhaseObjectWithNamed named c threads, .add, 1, .atomic .cta .release⟩
      else
        .wait (blockPhaseObjectWithNamed named c threads) .ge ((k / 2 + 1) * count)
          (.atomic .cta .acquire) := by
  simp [half, phaseObject, TileLangNamedBarrier.namedPhaseObject, blockPhaseObjectWithNamed]

/-- Connects `namedEvent` to signed `Instances.tileNamedBarrier` (A4 + A5(b)) for `id ≠ 0` under a
matching CTA participant roster. -/
theorem namedEvent_eq_tileNamedBarrier (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) {c : Cta} {g t threads id count : Nat} (k : Nat)
    (roster : List Agent) (hmem : id ∈ named) (h0 : id ≠ 0) (hc : 0 < count) (hle : count ≤ threads)
    (hlen : count = roster.length) (hnodup : roster.Nodup)
    (hact : .thread c g t ∈ roster)
    (hcta : ∀ a ∈ roster, ∃ g' t', a = .thread c g' t') :
    ∃ bump wait cov,
      tileNamedBarrier c id count (k / 2 + 1) roster (.thread c g t) =
        some (.barrier bump wait cov) ∧
      namedEvent r named (.thread c g t) threads id count k =
        .ok (if k % 2 = 0 then bump else wait) := by
  have htile := TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier r
    (.integer id) (.integer count) (namedArgs named (.thread c g t) threads id count k)
    roster rfl hmem h0 hc hle (Nat.succ_pos _) rfl hlen hnodup hact hcta
  have heq := TileLangNamedBarrier.namedBarrier_eq r
    (.integer id) (.integer count) (namedArgs named (.thread c g t) threads id count k)
    rfl hmem hc hle (Nat.succ_pos _) rfl
  refine ⟨.bump ⟨.phase c id, .add, 1, .atomic .cta .release⟩,
    .wait (.phase c id) .ge ((k / 2 + 1) * count) (.atomic .cta .acquire),
    Bool.false, ?_, ?_⟩
  · simpa [namedArgs, TileLangNamedBarrier.namedPhaseObject, h0] using htile.symm.trans heq
  · rw [namedEvent_eq r named k hmem hc hle]
    simp [half, phaseObject, TileLangNamedBarrier.namedPhaseObject, h0]

theorem namedEvent_nonThread (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    {a : Agent} (h : ∀ c g t, a ≠ .thread c g t) (threads id count k : Nat) :
    namedEvent r named a threads id count k = .error "named sync_threads needs a thread agent" := by
  unfold namedEvent
  rw [TileLangNamedBarrier.nonThread_issuer_none r _ _ h]
  cases a with
  | thread c g t => exact absurd rfl (h c g t)
  | _ => rfl

theorem namedEvent_not_in_named (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    (c : Cta) (g t threads id count k : Nat) (hmem : id ∉ named) :
    namedEvent r named (.thread c g t) threads id count k =
      .error "named sync_threads barrier_id is not declared" := by
  unfold namedEvent
  rw [TileLangNamedBarrier.namedBarrier_not_in_named_none r _ _ _ hmem]
  simp [hmem]

theorem namedEvent_zero_count (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    (c : Cta) (g t threads id k : Nat) (hmem : id ∈ named) :
    namedEvent r named (.thread c g t) threads id 0 k =
      .error "named sync_threads needs a positive arrive_count" := by
  unfold namedEvent
  rw [TileLangNamedBarrier.namedBarrier_zero_count_none r _ _ _ rfl]
  simp [hmem]

theorem namedEvent_count_gt_threads (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (c : Cta) (g t threads id count k : Nat)
    (hmem : id ∈ named) (hgt : threads < count) :
    namedEvent r named (.thread c g t) threads id count k =
      .error "named sync_threads arrive_count exceeds block threads" := by
  unfold namedEvent
  rw [TileLangNamedBarrier.namedBarrier_count_gt_threads_none r _ _ _ hgt]
  have hne : count ≠ 0 := by omega
  simp [hmem, hne, hgt]

theorem blockEventWithNamed_eq (named : List Nat) {c : Cta} {g t threads : Nat} (k : Nat)
    (ht : 0 < threads) :
    blockEventWithNamed named (.thread c g t) threads k =
      .ok (blockHalfWithNamed named c threads k) := by
  unfold blockEventWithNamed
  rw [TileLangSync.blockBarrier_eq (blockArgsWithNamed named (.thread c g t) threads k)
    rfl (Nat.succ_pos _) ht rfl]
  by_cases h : k % 2 = 0 <;> simp [blockHalfWithNamed, blockPhaseObjectWithNamed, blockArgsWithNamed, h]

theorem blockEventWithNamed_nonThread (named : List Nat) {a : Agent}
    (h : ∀ c g t, a ≠ .thread c g t) (threads k : Nat) :
    blockEventWithNamed named a threads k = .error "sync_threads needs a thread agent" := by
  unfold blockEventWithNamed TileLangSync.blockBarrier
  cases a with
  | thread c g t => exact absurd rfl (h c g t)
  | _ => rfl

/-- In a launch declaring `named`, plain `T.sync_threads()` never aliases any non-zero declared
named barrier `id ∈ named` (`id ≠ 0`). Under owner decision (c), `id = 0` shares
`blockPhaseObjectWithNamed` (`namedHalf_id0_eq_blockPhaseObject`). -/
theorem blockPhaseObjectWithNamed_ne_named {named : List Nat} {id : Nat} (hmem : id ∈ named)
    (h0 : id ≠ 0) (c : Cta) (threads : Nat) :
    phaseObject named c threads id ≠ blockPhaseObjectWithNamed named c threads := by
  simp only [phaseObject, TileLangNamedBarrier.namedPhaseObject, h0, ↓reduceIte]
  exact TileLangNamedBarrier.namedPhaseId_ne_blockPhaseId hmem ((threads + 31) / 32)

end NamedSyncCut

/-! ## Additive TileScale cursor connection (`Cursor` namespace) -/

namespace Cursor

/-- Continuation after one half-step of named barrier `id` at phase `k`: bumps `phaseName id` to
`k + 1`, keeping `s` at the head of `todo` after an even (arrival) step and advancing to `q.todo`
after an odd (return) step. -/
def namedBarrierNext (q : Cursor) (s : Statement) (id k : Nat) : Cursor :=
  { q with
    names := (NamedSyncCut.phaseName id, .integer (k + 1)) :: q.names
    todo := if k % 2 = 0 then s :: q.todo else q.todo }

/-- Resolve a two-operand `T.sync_threads(barrier_id, arrive_count)` site via signed
`Statement.syncOp`, lexical `Expr.eval`, and `NamedSyncCut.namedEvent`. -/
def resolveNamedBarrier (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    (q : Cursor) (s : Statement) (a : Agent) : Except String (Next (Except String Cursor)) := do
  let .namedBarrier idExpr countExpr ← s.syncOp | throw "expected named sync_threads"
  unless (Params.valueNames idExpr).isEmpty do
    throw "named sync_threads barrier_id reads memory"
  unless (Params.valueNames countExpr).isEmpty do
    throw "named sync_threads arrive_count reads memory"
  let .integer idInt ← Expr.eval (q.frame (.single default)) idExpr
    | throw "expected an integer barrier_id"
  unless 0 ≤ idInt do throw "negative barrier_id"
  let .integer countInt ← Expr.eval (q.frame (.single default)) countExpr
    | throw "expected an integer arrive_count"
  unless 0 < countInt do throw "named sync_threads needs a positive arrive_count"
  let id := idInt.toNat
  let count := countInt.toNat
  let threads ← SyncCut.threadsOf q.names
  let k ← NamedSyncCut.phaseOf id q.names
  let e ← NamedSyncCut.namedEvent r named a threads id count k
  return .emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok (q.namedBarrierNext s id k)

/-- Resolve plain `T.sync_threads()` in a launch declaring `named` barrier IDs, placing the block
barrier on `blockPhaseId named warps` disjoint from every `id ∈ named`. -/
def resolveBlockBarrierWithNamed (named : List Nat) (q : Cursor) (s : Statement) (a : Agent) :
    Except String (Next (Except String Cursor)) := do
  let threads ← SyncCut.threadsOf q.names
  let k ← SyncCut.phaseOf q.names
  let e ← NamedSyncCut.blockEventWithNamed named a threads k
  return .emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok (q.barrierNext s k)

/-- Additive cut resolver supporting named `T.sync_threads(id, count)` alongside plain
`T.sync_threads()` (with `named` phase isolation) while delegating every other statement to
untouched `Cursor.resolveCut`. -/
noncomputable def resolveCutWithNamed (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.sync_threads [] => q.resolveBlockBarrierWithNamed named s a
  | .invoke `T.sync_threads (_ :: _) => q.resolveNamedBarrier r named s a
  | _ => q.resolveCut s a layout

/-- Additive `cutAfter` using `resolveCutWithNamed`. -/
noncomputable def cutAfterWithNamed (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.rest with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCutWithNamed r named s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-! ## Cursor metatheorems -/

theorem resolveCutWithNamed_block (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithNamed r named syncThreads a layout =
      q.resolveBlockBarrierWithNamed named syncThreads a := by
  simp [resolveCutWithNamed, syncThreads]

theorem resolveCutWithNamed_named (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (x : Argument) (xs : List Argument) :
    q.resolveCutWithNamed r named (.invoke `T.sync_threads (x :: xs)) a layout =
      q.resolveNamedBarrier r named (.invoke `T.sync_threads (x :: xs)) a := by
  simp [resolveCutWithNamed]

theorem resolveCutWithNamed_other (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hne : ∀ args, s ≠ .invoke `T.sync_threads args) :
    q.resolveCutWithNamed r named s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke n args =>
    by_cases hn : n = `T.sync_threads
    · subst hn; exact absurd rfl (hne args)
    · cases args <;> simp [resolveCutWithNamed, hn]
  | _ => rfl

theorem namedHalf_even (named : List Nat) (c : Cta) (threads id count m : Nat) :
    NamedSyncCut.half named c threads id count (2 * m) =
      .bump ⟨NamedSyncCut.phaseObject named c threads id, .add, 1, .atomic .cta .release⟩ := by
  simp [NamedSyncCut.half]

theorem namedHalf_odd (named : List Nat) (c : Cta) (threads id count m : Nat) :
    NamedSyncCut.half named c threads id count (2 * m + 1) =
      .wait (NamedSyncCut.phaseObject named c threads id) .ge ((m + 1) * count)
        (.atomic .cta .acquire) := by
  simp only [NamedSyncCut.half]
  rw [if_neg (by omega), show (2 * m + 1) / 2 = m by omega]

theorem resolveNamedBarrier_thread {r : TileLangNamedBarrier.NamedBarrierReading}
    {named : List Nat} {q : Cursor} {s : Statement} {idExpr countExpr : Value}
    {c : Cta} {g t threads id count k : Nat}
    (hs : s.syncOp = .ok (.namedBarrier idExpr countExpr))
    (hvnId : (Params.valueNames idExpr).isEmpty = Bool.true)
    (hvnCnt : (Params.valueNames countExpr).isEmpty = Bool.true)
    (hid : Expr.eval (q.frame (.single default)) idExpr = .ok (.integer id))
    (hcnt : Expr.eval (q.frame (.single default)) countExpr = .ok (.integer count))
    (hmem : id ∈ named) (hc : 0 < count) (hle : count ≤ threads)
    (hn : SyncCut.threadsOf q.names = .ok threads)
    (hk : NamedSyncCut.phaseOf id q.names = .ok k) :
    q.resolveNamedBarrier r named s (.thread c g t) =
      .ok (.emitGroup ⟨.thread c g t, NamedSyncCut.half named c threads id count k, .noValue⟩ []
        fun _ => .ok (q.namedBarrierNext s id k)) := by
  have h0id : (0 : Int) ≤ (id : Int) := Int.natCast_nonneg id
  have hcne : count ≠ 0 := Nat.ne_of_gt hc
  simp [resolveNamedBarrier, hs, hvnId, hvnCnt, hid, hcnt, h0id, hcne, hn, hk,
    NamedSyncCut.namedEvent_eq r named k hmem hc hle, bind, Except.bind, pure, Except.pure]

/-- **ValidWork, named barrier.** Any `.ok n` from `resolveNamedBarrier` comes from a thread
`.thread c g t`, parses `s` as `.namedBarrier idExpr countExpr`, evaluates `id ∈ named` and
`0 < count ≤ threads`, emits `NamedSyncCut.half named c threads id count k`, and continues with
`q.namedBarrierNext s id k`. -/
theorem resolveNamedBarrier_spec {r : TileLangNamedBarrier.NamedBarrierReading}
    {named : List Nat} {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (h : q.resolveNamedBarrier r named s a = .ok n) :
    ∃ (c : Cta) (g t : Nat) (idExpr countExpr : Value) (id count threads k : Nat),
      a = .thread c g t ∧
      s.syncOp = .ok (.namedBarrier idExpr countExpr) ∧
      (Params.valueNames idExpr).isEmpty = Bool.true ∧
      (Params.valueNames countExpr).isEmpty = Bool.true ∧
      Expr.eval (q.frame (.single default)) idExpr = .ok (.integer id) ∧
      Expr.eval (q.frame (.single default)) countExpr = .ok (.integer count) ∧
      id ∈ named ∧ 0 < count ∧ count ≤ threads ∧
      SyncCut.threadsOf q.names = .ok threads ∧
      NamedSyncCut.phaseOf id q.names = .ok k ∧
      n = .emitGroup ⟨a, NamedSyncCut.half named c threads id count k, .noValue⟩ []
        fun _ => .ok (q.namedBarrierNext s id k) := by
  unfold resolveNamedBarrier at h
  cases hs : s.syncOp with
  | error e => simp [hs, bind, Except.bind] at h
  | ok op =>
    cases op with
    | namedBarrier idExpr countExpr =>
      simp only [hs, bind, Except.bind] at h
      cases hvnId : (Params.valueNames idExpr).isEmpty
      · simp [hvnId] at h
      · simp only [hvnId, ↓reduceIte, pure, Except.pure] at h
        cases hvnCnt : (Params.valueNames countExpr).isEmpty
        · simp [hvnCnt] at h
        · simp only [hvnCnt, ↓reduceIte] at h
          cases hid : Expr.eval (q.frame (.single default)) idExpr with
          | error e => simp [hid] at h
          | ok vId =>
            cases vId with
            | integer idInt =>
              simp only [hid] at h
              by_cases h0id : (0 : Int) ≤ idInt
              · simp only [h0id, ↓reduceIte] at h
                cases hcnt : Expr.eval (q.frame (.single default)) countExpr with
                | error e => simp [hcnt] at h
                | ok vCnt =>
                  cases vCnt with
                  | integer countInt =>
                    simp only [hcnt] at h
                    by_cases h0cnt : (0 : Int) < countInt
                    · simp only [h0cnt, ↓reduceIte] at h
                      cases hn : SyncCut.threadsOf q.names with
                      | error e => simp [hn] at h
                      | ok threads =>
                        simp only [hn] at h
                        cases hk : NamedSyncCut.phaseOf idInt.toNat q.names with
                        | error e => simp [hk] at h
                        | ok k =>
                          simp only [hk] at h
                          cases a with
                          | thread c g t =>
                            by_cases hmem : idInt.toNat ∈ named
                            · have hc : 0 < countInt.toNat := by omega
                              by_cases hle : countInt.toNat ≤ threads
                              · rw [NamedSyncCut.namedEvent_eq r named k hmem hc hle] at h
                                simp only [Except.ok.injEq] at h
                                have hidNat : (idInt.toNat : Int) = idInt := Int.toNat_of_nonneg h0id
                                have hcntNat : (countInt.toNat : Int) = countInt :=
                                  Int.toNat_of_nonneg (Int.le_of_lt h0cnt)
                                exact ⟨c, g, t, idExpr, countExpr, idInt.toNat, countInt.toNat,
                                  threads, k, rfl, rfl, hvnId, hvnCnt, hidNat.symm ▸ hid,
                                  hcntNat.symm ▸ hcnt, hmem, hc, hle, rfl, hk, h.symm⟩
                              · have hgt : threads < countInt.toNat := Nat.lt_of_not_le hle
                                rw [NamedSyncCut.namedEvent_count_gt_threads r named c g t threads
                                  idInt.toNat countInt.toNat k hmem hgt] at h
                                cases h
                            · rw [NamedSyncCut.namedEvent_not_in_named r named c g t threads
                                idInt.toNat countInt.toNat k hmem] at h
                              cases h
                          | rank _ | cta _ | group _ _ =>
                            rw [NamedSyncCut.namedEvent_nonThread r named
                              (fun _ _ _ heq => by cases heq)] at h
                            cases h
                    · rw [if_neg h0cnt] at h; cases h
                  | _ => simp [hcnt] at h
              · rw [if_neg h0id] at h; cases h
            | _ => simp [hid] at h
    | _ => simp [hs, bind, Except.bind] at h

/-! ## Continuation and lexical preservation lemmas -/

theorem namedBarrierNext_keeps (q : Cursor) (s : Statement) (id k : Nat) :
    (q.namedBarrierNext s id k).signals = q.signals ∧
    (q.namedBarrierNext s id k).fixed = q.fixed ∧
    (q.namedBarrierNext s id k).floats = q.floats ∧
    (q.namedBarrierNext s id k).pending = q.pending ∧
    (q.namedBarrierNext s id k).terminal = q.terminal ∧
    (q.namedBarrierNext s id k).names = (NamedSyncCut.phaseName id, .integer (k + 1)) :: q.names ∧
    (q.namedBarrierNext s id k).todo = if k % 2 = 0 then s :: q.todo else q.todo :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- **ReadFree, named barrier.** The continuation runs the same statement again or the rest, so
it is read-free whenever the site and the rest are. -/
theorem namedBarrierNext_readFree {ctx : Context} {q : Cursor} {s : Statement} (id k : Nat)
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) : (q.namedBarrierNext s id k).ReadFree ctx := by
  unfold ReadFree
  rw [(namedBarrierNext_keeps q s id k).2.2.2.2.2.2, (namedBarrierNext_keeps q s id k).1]
  split
  · exact hrf
  · exact hrf.tail

theorem namedPhaseOf_cons_same (names : List (Name × Expr.Scalar)) (id k : Nat) :
    NamedSyncCut.phaseOf id ((NamedSyncCut.phaseName id, .integer (k + 1)) :: names) =
      .ok (k + 1) := by
  simp [NamedSyncCut.phaseOf, List.lookup]
  omega

theorem namedPhaseOf_cons_ne (names : List (Name × Expr.Scalar)) {id₁ id₂ : Nat}
    (hne : id₁ ≠ id₂) (v : Expr.Scalar) :
    NamedSyncCut.phaseOf id₁ ((NamedSyncCut.phaseName id₂, v) :: names) =
      NamedSyncCut.phaseOf id₁ names := by
  have hbeq : (NamedSyncCut.phaseName id₁ == NamedSyncCut.phaseName id₂) = Bool.false :=
    beq_false_of_ne (NamedSyncCut.phaseName_ne_of_ne hne)
  simp only [NamedSyncCut.phaseOf, List.lookup, hbeq]

theorem threadsOf_cons_namedPhase (names : List (Name × Expr.Scalar)) (id : Nat) (v : Expr.Scalar) :
    SyncCut.threadsOf ((NamedSyncCut.phaseName id, v) :: names) = SyncCut.threadsOf names := by
  have hbeq : (SyncCut.threadsName == NamedSyncCut.phaseName id) = Bool.false :=
    beq_false_of_ne (Ne.symm (NamedSyncCut.phaseName_ne_threadsName id))
  simp only [SyncCut.threadsOf, List.lookup, hbeq]

theorem blockPhaseOf_cons_namedPhase (names : List (Name × Expr.Scalar)) (id : Nat)
    (v : Expr.Scalar) :
    SyncCut.phaseOf ((NamedSyncCut.phaseName id, v) :: names) = SyncCut.phaseOf names := by
  have hbeq : (SyncCut.phaseName == NamedSyncCut.phaseName id) = Bool.false :=
    beq_false_of_ne (Ne.symm (NamedSyncCut.phaseName_ne_blockPhaseName id))
  simp only [SyncCut.phaseOf, List.lookup, hbeq]

/-- Pushing a fresh binding `x ∉ Params.valueRefs e` onto `f.names` does not change `Expr.eval`
of any memory-free scalar expression `e`. -/
private theorem eval_cons_fresh (f : Expr.Frame) (x : Name) (v : Expr.Scalar) (e : Value)
    (hvn : (Params.valueNames e).isEmpty = Bool.true) (hfresh : x ∉ Params.valueRefs e) :
    Expr.eval { f with names := (x, v) :: f.names } e = Expr.eval f e := by
  match e with
  | .decimal _ => simp only [Expr.eval]; rfl
  | .integer _ | .boolean _ | .string _ | .tuple _ | .list _
  | .layout _ _ _ | .layoutMap _ _ =>
    simp [Expr.eval]
  | .ident n =>
    have hne : n ≠ x := fun h => hfresh (by simp [Params.valueRefs, h])
    have hbeq : (n == x) = Bool.false := beq_false_of_ne hne
    simp [Expr.eval, List.lookup, hbeq]
  | .neg y =>
    have hvn' : (Params.valueNames y).isEmpty = Bool.true := by simpa [Params.valueNames] using hvn
    have hfr' : x ∉ Params.valueRefs y := by simpa [Params.valueRefs] using hfresh
    have ih := eval_cons_fresh f x v y hvn' hfr'
    cases y with
    | call _ _ => simp [Params.valueNames] at hvn'
    | _ => simp [Expr.eval, ih]
  | .not y =>
    have hvn' : (Params.valueNames y).isEmpty = Bool.true := by simpa [Params.valueNames] using hvn
    have hfr' : x ∉ Params.valueRefs y := by simpa [Params.valueRefs] using hfresh
    have ih := eval_cons_fresh f x v y hvn' hfr'
    simp [Expr.eval, ih]
  | .binary op y z =>
    rw [Params.valueNames, List.isEmpty_iff, List.append_eq_nil_iff] at hvn
    simp only [Params.valueRefs, List.mem_append, not_or] at hfresh
    have ihy := eval_cons_fresh f x v y (by rw [List.isEmpty_iff]; exact hvn.1) hfresh.1
    have ihz := eval_cons_fresh f x v z (by rw [List.isEmpty_iff]; exact hvn.2) hfresh.2
    cases op <;> simp [Expr.eval, ihy, ihz]
  | .conditional a b c =>
    rw [Params.valueNames, List.isEmpty_iff, List.append_eq_nil_iff, List.append_eq_nil_iff] at hvn
    simp only [Params.valueRefs, List.mem_append, not_or] at hfresh
    have iha := eval_cons_fresh f x v a (by rw [List.isEmpty_iff]; exact hvn.1.1) hfresh.1.1
    have ihb := eval_cons_fresh f x v b (by rw [List.isEmpty_iff]; exact hvn.1.2) hfresh.1.2
    have ihc := eval_cons_fresh f x v c (by rw [List.isEmpty_iff]; exact hvn.2) hfresh.2
    simp [Expr.eval, iha, ihb, ihc]
  | .call _ _ => simp [Params.valueNames] at hvn
  | .index _ _ => simp [Params.valueNames] at hvn

private theorem after_empty_named {ctx : Worker} {p : Cursor} (hc : p.code = [])
    (hp : p.pending = none) (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [localPrefix, hc, Macro.anyNestedList]
  simp [after, effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

/-! ## WorkRuns: one named-barrier round -/

/-- **WorkRuns, named barrier.** At a `T.sync_threads(idExpr, countExpr)` cut from even phase
`2 * m` on `id ∈ named`, the cursor emits the arrival bump on
`NamedSyncCut.phaseObject named c threads id`, runs an empty segment changing nothing, emits the
return wait with threshold `(m + 1) * count`, and continues with `ss` at phase `2 * m + 2`,
preserving `threads`, `signals`, `fixed`, `floats`, plain block phase tally (`SyncCut.phaseOf`),
and `NamedSyncCut.phaseOf id'` for every `id' ≠ id`. Under owner decision (c), for `id = 0` the
emitted arrival and wait act on the plain block counter `blockPhaseObjectWithNamed named c threads`
while `SyncCut.phaseOf p2.names = SyncCut.phaseOf f.names` stays true of the plain per-thread tally. -/
theorem namedSyncThreads_round (r : TileLangNamedBarrier.NamedBarrierReading)
    {named : List Nat} {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    {s : Statement} {ss : List Statement} {x : Argument} {xs : List Argument}
    {idExpr countExpr : Value} {c : Cta} {g t threads id count m : Nat}
    (hag : ctx.agent = .thread c g t) (hterm : p.terminal = none)
    (hrest : p.rest = s :: ss) (hform : s = .invoke `T.sync_threads (x :: xs))
    (hsync : s.syncOp = .ok (.namedBarrier idExpr countExpr))
    (hvnId : (Params.valueNames idExpr).isEmpty = Bool.true)
    (hvnCnt : (Params.valueNames countExpr).isEmpty = Bool.true)
    (hfrId : NamedSyncCut.phaseName id ∉ Params.valueRefs idExpr)
    (hfrCnt : NamedSyncCut.phaseName id ∉ Params.valueRefs countExpr)
    (hid : Expr.eval { f with memory := .single default } idExpr = .ok (.integer id))
    (hcnt : Expr.eval { f with memory := .single default } countExpr = .ok (.integer count))
    (hmem : id ∈ named) (hc : 0 < count) (hle : count ≤ threads)
    (hn : SyncCut.threadsOf f.names = .ok threads)
    (hk : NamedSyncCut.phaseOf id f.names = .ok (2 * m)) :
    ∃ k1, p.cutAfterWithNamed r named ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, NamedSyncCut.half named c threads id count (2 * m), .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfterWithNamed r named ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, NamedSyncCut.half named c threads id count (2 * m + 1), .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
            p2.fixed = f.fixed ∧ p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            NamedSyncCut.phaseOf id p2.names = .ok (2 * m + 2) ∧
            (∀ id', id' ≠ id → NamedSyncCut.phaseOf id' p2.names = NamedSyncCut.phaseOf id' f.names) ∧
            SyncCut.threadsOf p2.names = .ok threads ∧
            SyncCut.phaseOf p2.names = SyncCut.phaseOf f.names := by
  have h1 : p.cutAfterWithNamed r named ctx layout f =
      (start f ss p.signals).resolveCutWithNamed r named s ctx.agent layout := by
    simp [cutAfterWithNamed, hterm, hrest]
  let q := start f ss p.signals
  have hq : q.names = f.names := rfl
  have hqf : q.frame (.single default) = { f with memory := .single default } := rfl
  have hsite : site p.signals s = Bool.true := by
    rw [hform]; exact site_syncThreads p.signals (x :: xs)
  rw [h1, hform, resolveCutWithNamed_named, ← hform, hag,
    resolveNamedBarrier_thread hsync hvnId hvnCnt (hqf.symm ▸ hid) (hqf.symm ▸ hcnt)
      hmem hc hle (hq ▸ hn) (hq ▸ hk), ← hag]
  refine ⟨_, rfl, fun _ => ⟨q.namedBarrierNext s id (2 * m), rfl, ?_, ?_, fun σ => ?_⟩⟩
  · simp [code, namedBarrierNext, q, start, hsite]
  · exact after_empty_named (by simp [code, namedBarrierNext, q, start, hsite]) rfl
  · let p1 := q.namedBarrierNext s id (2 * m)
    have hr1 : p1.rest = s :: ss := by
      simp [p1, rest, namedBarrierNext, q, start, hsite]
    have h2 : p1.cutAfterWithNamed r named ctx layout (p1.frame σ) =
        (start (p1.frame σ) ss p1.signals).resolveCutWithNamed r named s ctx.agent layout := by
      simp only [cutAfterWithNamed, hr1]
      rfl
    let q1 := start (p1.frame σ) ss p1.signals
    have hq1f : q1.frame (.single default) =
        { { f with memory := .single default } with
          names := (NamedSyncCut.phaseName id, .integer (2 * m + 1)) :: f.names } := rfl
    have hid1 : Expr.eval (q1.frame (.single default)) idExpr = .ok (.integer id) := by
      rw [hq1f, eval_cons_fresh _ _ _ _ hvnId hfrId, hid]
    have hcnt1 : Expr.eval (q1.frame (.single default)) countExpr = .ok (.integer count) := by
      rw [hq1f, eval_cons_fresh _ _ _ _ hvnCnt hfrCnt, hcnt]
    have hn1 : SyncCut.threadsOf q1.names = .ok threads := by
      change SyncCut.threadsOf ((NamedSyncCut.phaseName id, _) :: f.names) = _
      rw [threadsOf_cons_namedPhase, hn]
    have hk1 : NamedSyncCut.phaseOf id q1.names = .ok (2 * m + 1) :=
      namedPhaseOf_cons_same f.names id (2 * m)
    rw [h2, hform, resolveCutWithNamed_named, ← hform, hag,
      resolveNamedBarrier_thread hsync hvnId hvnCnt hid1 hcnt1 hmem hc hle hn1 hk1, ← hag]
    refine ⟨_, rfl, fun _ => ⟨q1.namedBarrierNext s id (2 * m + 1), rfl, ?_, rfl, rfl, rfl, rfl,
      rfl, ?_, ?_, ?_, ?_⟩⟩
    · simp [namedBarrierNext, q1, start, p1, q]
    · exact namedPhaseOf_cons_same _ id (2 * m + 1)
    · intro id' hne
      change NamedSyncCut.phaseOf id'
          ((NamedSyncCut.phaseName id, _) :: (NamedSyncCut.phaseName id, _) :: f.names) = _
      rw [namedPhaseOf_cons_ne _ hne, namedPhaseOf_cons_ne _ hne]
    · change SyncCut.threadsOf ((NamedSyncCut.phaseName id, _) :: q1.names) = _
      rw [threadsOf_cons_namedPhase, hn1]
    · change SyncCut.phaseOf
          ((NamedSyncCut.phaseName id, _) :: (NamedSyncCut.phaseName id, _) :: f.names) = _
      rw [blockPhaseOf_cons_namedPhase, blockPhaseOf_cons_namedPhase]

/-- **WorkRuns, TileScale named barrier (A4 + A5(b)).** Specialization of `namedSyncThreads_round`
carrying the registered TileScale semantic premises `Assumption.sync_threads_group_barrier` (A4)
and `Assumption.tilescale_barrier_orders_memory` (A5(b)) explicitly. For `id = 0` under owner
decision (c), the round bumps the shared plain block counter `blockPhaseObjectWithNamed` while
`SyncCut.phaseOf p2.names = SyncCut.phaseOf f.names` stays true of the plain per-thread tally. -/
theorem namedSyncThreads_round_tileScale
    (hA4 : Assumption.sync_threads_group_barrier)
    (hA5 : Assumption.tilescale_barrier_orders_memory)
    {named : List Nat} {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    {s : Statement} {ss : List Statement} {x : Argument} {xs : List Argument}
    {idExpr countExpr : Value} {c : Cta} {g t threads id count m : Nat}
    (hag : ctx.agent = .thread c g t) (hterm : p.terminal = none)
    (hrest : p.rest = s :: ss) (hform : s = .invoke `T.sync_threads (x :: xs))
    (hsync : s.syncOp = .ok (.namedBarrier idExpr countExpr))
    (hvnId : (Params.valueNames idExpr).isEmpty = Bool.true)
    (hvnCnt : (Params.valueNames countExpr).isEmpty = Bool.true)
    (hfrId : NamedSyncCut.phaseName id ∉ Params.valueRefs idExpr)
    (hfrCnt : NamedSyncCut.phaseName id ∉ Params.valueRefs countExpr)
    (hid : Expr.eval { f with memory := .single default } idExpr = .ok (.integer id))
    (hcnt : Expr.eval { f with memory := .single default } countExpr = .ok (.integer count))
    (hmem : id ∈ named) (hc : 0 < count) (hle : count ≤ threads)
    (hn : SyncCut.threadsOf f.names = .ok threads)
    (hk : NamedSyncCut.phaseOf id f.names = .ok (2 * m)) :
    ∃ k1, p.cutAfterWithNamed (TileLangNamedBarrier.NamedBarrierReading.ofTileScale hA4 hA5)
          named ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, NamedSyncCut.half named c threads id count (2 * m), .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfterWithNamed
              (TileLangNamedBarrier.NamedBarrierReading.ofTileScale hA4 hA5)
              named ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, NamedSyncCut.half named c threads id count (2 * m + 1), .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
            p2.fixed = f.fixed ∧ p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            NamedSyncCut.phaseOf id p2.names = .ok (2 * m + 2) ∧
            (∀ id', id' ≠ id → NamedSyncCut.phaseOf id' p2.names = NamedSyncCut.phaseOf id' f.names) ∧
            SyncCut.threadsOf p2.names = .ok threads ∧
            SyncCut.phaseOf p2.names = SyncCut.phaseOf f.names :=
  namedSyncThreads_round (TileLangNamedBarrier.NamedBarrierReading.ofTileScale hA4 hA5)
    hag hterm hrest hform hsync hvnId hvnCnt hfrId hfrCnt hid hcnt hmem hc hle hn hk

end Cursor

end VeriTile.TileLang.Scale

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale

#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.phaseName_ne_threadsName
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.phaseName_ne_blockPhaseName
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.phaseName_ne_of_ne
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq_tileNamedBarrier
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_nonThread
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_not_in_named
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_zero_count
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_count_gt_threads
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.blockEventWithNamed_eq
#axiomsClean VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.namedBarrierNext_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithNamed_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round
#axiomsClean VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale
