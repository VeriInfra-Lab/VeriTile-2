import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.Dist.Event.Access

/-! UNSIGNED (#2804 F4). The cursor metatheorems for the `T.sync_blocks(barrier)` and
`T.barrier_blocks(barrier)` cut arm of `Cursor.resolveCut`. They extend the results of
`CursorMeta.lean` to the new arm as new statements; no existing statement changes.

- **Admission** (`resolveCut_call`, `resolveCut_callKeyword`): both calls, with the barrier
  positional or as the keyword `barrier`, are resolved by `resolveRendezvous`.
- **ValidWork** (`resolveRendezvous_eq`, `resolveRendezvous_word`, `resolveRendezvous_spec`): a successful cut is
  issued by a CTA or a thread, and its head is event `k` of the signed row
  (`BlocksCut.roundEvent_eq`), where `k` is the agent's rendezvous phase on that tensor.
  Every group is a singleton (#2804 F21, `resolveRendezvous_singleton`): between the
  arrival and the return of `T.barrier_blocks`, each word release of DL-140 is its own group,
  a system-scope release on word `barrier[rank]` of a peer (`resolveRendezvous_word`).
- **Shared key** (`half_counter`, `rendezvous_half_odd`): both rows use the counter of the tensor's
  key, and the return of call `m + 1` waits for `(m + 1) * count` arrivals, whichever of the
  two calls made the earlier rounds.
- **WorkRuns** (`rendezvous_round`): from an even phase `2 m`, the arrival; then an empty
  segment that leaves the frame unchanged; for `T.barrier_blocks`, each word release as its own
  group after an empty segment (`Singles`); then the return; then the statements after the
  call, at phase `2 m + 2`, with the tensor binding, key and count kept.
- **ReadFree** (`rendezvousNext_readFree`, `withWords_readFree`, `wordNext_readFree`).
- **Word edge** (`wordRelease_syncEdge`): a system-scope acquire load of a released word,
  as in the patched references, has a `SyncEdge` from the release.
- **Refusals** (`resolveRendezvous_unbound`, `resolveRendezvous_noKey`,
  `resolveRendezvous_other`). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

/-- `T.barrier_blocks(n)` for `release = true`, `T.sync_blocks(n)` otherwise. -/
def rendezvousCall (release : Bool) (n : Name) : Statement :=
  .invoke (if release then `T.barrier_blocks else `T.sync_blocks) [.pos (.ident n)]

theorem site_rendezvousCall (signals : List Name) (release : Bool) (n : Name) :
    site signals (rendezvousCall release n) = Bool.true := by
  cases release <;> simp [site, rendezvousCall, Elab.isSyncCall, syncSignature?]

/-! ## Admission -/

theorem resolveCut_call (q : Cursor) (a : Agent) (release : Bool) (n : Name)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCut (rendezvousCall release n) a layout =
      q.resolveRendezvous (rendezvousCall release n) a release n := by
  cases release <;> simp [resolveCut, rendezvousCall]

theorem resolveCut_callKeyword (q : Cursor) (a : Agent) (release : Bool) (n : Name)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    let s := Statement.invoke (if release then `T.barrier_blocks else `T.sync_blocks)
      [.keyword `barrier (.ident n)]
    q.resolveCut s a layout = q.resolveRendezvous s a release n := by
  cases release <;> simp [resolveCut]

/-! ## ValidWork -/

theorem rendezvousSite_eq {q : Cursor} {a : Agent} {n : Name}
    {view : Expr.Region} {extent stride key count k : Nat} {ds : List Nat}
    (hv : q.names.lookup n = some (.region view)) (hax : view.axes = [⟨extent, stride⟩])
    (hty : view.dtype = .int) (h64 : view.int64 = Bool.false)
    (hsp : view.base.space = .global a.rankOf) (hr : a.rankOf < extent)
    (hkey : BlocksCut.natOf q.names (BlocksCut.keyName n) "key" = .ok key)
    (hc : BlocksCut.countOf q.names n = .ok count) (hk : BlocksCut.phaseOf q.names n = .ok k)
    (hp : BlocksCut.peers a extent = .ok ds) :
    q.rendezvousSite a n = .ok ⟨view, extent, stride, key, count, k, ds⟩ := by
  unfold rendezvousSite
  rw [hv]
  simp only [hax, hty, h64]
  rw [if_pos ⟨hsp, hr⟩]
  simp [hkey, hc, hk, hp, bind, Except.bind, pure, Except.pure]

theorem peers_lt {a : Agent} {e : Nat} {ds : List Nat} (h : BlocksCut.peers a e = .ok ds) :
    ∀ d ∈ ds, d < e := by
  intro d hd
  cases a <;> simp [BlocksCut.peers] at h <;> subst h
  · simpa using hd
  · split at hd <;> simp_all

/-- Every operand of a successful site check is the one the source and the launch facts
give: the tensor binding, a one-dimensional int32 view of this rank, the key, a positive
count, the phase, and peers below the extent. -/
theorem rendezvousSite_spec {q : Cursor} {a : Agent} {n : Name} {x : BlocksCut.Site}
    (h : q.rendezvousSite a n = .ok x) :
    q.names.lookup n = some (.region x.view) ∧ x.view.axes = [⟨x.extent, x.stride⟩] ∧
      x.view.dtype = .int ∧ x.view.int64 = Bool.false ∧
      x.view.base.space = .global a.rankOf ∧ a.rankOf < x.extent ∧
      BlocksCut.natOf q.names (BlocksCut.keyName n) "key" = .ok x.key ∧
      BlocksCut.countOf q.names n = .ok x.count ∧ 0 < x.count ∧
      BlocksCut.phaseOf q.names n = .ok x.phase ∧ BlocksCut.peers a x.extent = .ok x.peers ∧
      ∀ d ∈ x.peers, d < x.extent := by
  unfold rendezvousSite at h
  cases hv : q.names.lookup n with
  | none => simp [hv] at h
  | some v =>
    cases v with
    | region view =>
      simp only [hv] at h
      cases hax : view.axes with
      | nil => simp [hax] at h
      | cons ax tl =>
        cases tl with
        | cons _ _ => simp [hax] at h
        | nil =>
          obtain ⟨extent, stride⟩ := ax
          cases hty : view.dtype <;> simp [hax, hty] at h
          cases h64 : view.int64 <;> simp [h64] at h
          by_cases hd : view.base.space = .global a.rankOf ∧ a.rankOf < extent
          · rw [if_pos hd] at h
            cases hkey : BlocksCut.natOf q.names (BlocksCut.keyName n) "key" with
            | error e => simp [hkey, bind, Except.bind] at h
            | ok key =>
            cases hc : BlocksCut.countOf q.names n with
            | error e => simp [hkey, hc, bind, Except.bind] at h
            | ok count =>
            cases hk : BlocksCut.phaseOf q.names n with
            | error e => simp [hkey, hc, hk, bind, Except.bind] at h
            | ok k =>
            cases hp : BlocksCut.peers a extent with
            | error e => simp [hkey, hc, hk, hp, bind, Except.bind] at h
            | ok ds =>
              simp [hkey, hc, hk, hp, bind, Except.bind] at h
              subst h
              exact ⟨rfl, hax, hty, h64, hd.1, hd.2, rfl, rfl, BlocksCut.countOf_pos hc, rfl, hp,
                peers_lt hp⟩
          · rw [if_neg hd] at h
            cases h
    | _ => simp [hv] at h

theorem resolveRendezvous_eq {q : Cursor} {s : Statement} {a : Agent} {release : Bool} {n : Name}
    {x : BlocksCut.Site} (hx : q.rendezvousSite a n = .ok x) (hc : 0 < x.count)
    (hw : x.nextRelease a release (BlocksCut.wordsOf q.names n) = none) :
    q.resolveRendezvous s a release n = .ok (.emitGroup
      ⟨a, BlocksCut.half release x.key x.count x.phase, .noValue⟩ []
      fun _ => .ok ((q.rendezvousNext s n x.phase).withWords n 0)) := by
  simp [resolveRendezvous, hx, hw, BlocksCut.roundEvent_eq release a x.view.base x.key x.phase hc,
    bind, Except.bind, pure, Except.pure]

/-- #2804 F21. Word release `j` of the round is a group of its own. -/
theorem resolveRendezvous_word {q : Cursor} {s : Statement} {a : Agent} {release : Bool} {n : Name}
    {x : BlocksCut.Site} {m : Emission} (hx : q.rendezvousSite a n = .ok x)
    (hw : x.nextRelease a release (BlocksCut.wordsOf q.names n) = some m) :
    q.resolveRendezvous s a release n =
      .ok (.emitGroup m [] fun _ => .ok (q.wordNext s n (BlocksCut.wordsOf q.names n))) := by
  simp [resolveRendezvous, hx, hw, bind, Except.bind, pure, Except.pure]

/-- **ValidWork, block rendezvous.** A successful cut has passed the site check
(`rendezvousSite_spec`). It is either the agent's next word release of DL-140 alone (only
between the arrival and the return of `T.barrier_blocks`), or, when none is left, event `k`
of the signed row on the tensor's key alone, where `k` is the agent's phase on the tensor.
The continuation accepts every result list. -/
theorem resolveRendezvous_spec {q : Cursor} {s : Statement} {a : Agent} {release : Bool} {n : Name}
    {y : Next (Except String Cursor)} (h : q.resolveRendezvous s a release n = .ok y) :
    ∃ x, q.rendezvousSite a n = .ok x ∧ 0 < x.count ∧
      ((∃ m, x.nextRelease a release (BlocksCut.wordsOf q.names n) = some m ∧
          y = .emitGroup m [] fun _ => .ok (q.wordNext s n (BlocksCut.wordsOf q.names n))) ∨
        (x.nextRelease a release (BlocksCut.wordsOf q.names n) = none ∧
          y = .emitGroup ⟨a, BlocksCut.half release x.key x.count x.phase, .noValue⟩ []
            fun _ => .ok ((q.rendezvousNext s n x.phase).withWords n 0))) := by
  cases hx : q.rendezvousSite a n with
  | error e => simp [resolveRendezvous, hx, bind, Except.bind] at h
  | ok x =>
    have hc := (rendezvousSite_spec hx).2.2.2.2.2.2.2.2.1
    refine ⟨x, rfl, hc, ?_⟩
    cases hw : x.nextRelease a release (BlocksCut.wordsOf q.names n) with
    | some m =>
      rw [resolveRendezvous_word hx hw] at h
      cases h
      exact .inl ⟨m, rfl, rfl⟩
    | none =>
      rw [resolveRendezvous_eq hx hc hw] at h
      cases h
      exact .inr ⟨rfl, rfl⟩

/-- **#2804 F21: every group of the arm is a singleton** (so a `CASGroup`, whose first
disjunct is an empty tail). -/
theorem resolveRendezvous_singleton {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {n : Name} {hd : Emission} {t : List Emission} {k}
    (h : q.resolveRendezvous s a release n = .ok (.emitGroup hd t k)) : t = [] := by
  obtain ⟨x, -, -, ⟨m, -, hy⟩ | ⟨-, hy⟩⟩ := resolveRendezvous_spec h <;>
  · injection hy

/-- Both calls, positional or keyword, emit only singleton groups. -/
theorem resolveCut_rendezvous_singleton (q : Cursor) (a : Agent) (release : Bool) (n : Name)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {hd : Emission} {t : List Emission}
    {k} :
    (q.resolveCut (rendezvousCall release n) a layout = .ok (.emitGroup hd t k) → t = []) ∧
      (q.resolveCut (.invoke (if release then `T.barrier_blocks else `T.sync_blocks)
        [.keyword `barrier (.ident n)]) a layout = .ok (.emitGroup hd t k) → t = []) := by
  refine ⟨fun h => ?_, fun h => ?_⟩
  · rw [resolveCut_call] at h
    exact resolveRendezvous_singleton h
  · rw [resolveCut_callKeyword] at h
    exact resolveRendezvous_singleton h

/-- A word release the arm issues is one of the site's releases. -/
theorem nextRelease_mem {x : BlocksCut.Site} {a : Agent} {release : Bool} {j : Nat} {m : Emission}
    (h : x.nextRelease a release j = some m) : m ∈ x.releases a := by
  unfold BlocksCut.Site.nextRelease at h
  split at h
  · exact List.mem_of_getElem? h
  · cases h

/-- Each word release is issued by the agent, on word `barrier[rank]` of a peer below the
extent, as a system-scope release add. -/
theorem releases_spec (x : BlocksCut.Site) (a : Agent) (hp : ∀ d ∈ x.peers, d < x.extent) :
    ∀ m ∈ x.releases a, ∃ d, d < x.extent ∧ m = ⟨a, .bump ⟨.word (BlocksCut.wordOn x.view.base
      x.stride a.rankOf d), .add, 1, .atomic .sys .release⟩, .noValue⟩ := by
  intro m hm
  obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hm
  exact ⟨d, hp d hd, rfl⟩

theorem resolveRendezvous_unbound {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {n : Name} (hv : q.names.lookup n = none) :
    q.resolveRendezvous s a release n = .error "unbound rendezvous barrier" := by
  simp [resolveRendezvous, rendezvousSite, hv, bind, Except.bind]

theorem resolveRendezvous_noKey {q : Cursor} {s : Statement} {a : Agent} {release : Bool} {n : Name}
    {view : Expr.Region} {extent stride : Nat}
    (hv : q.names.lookup n = some (.region view)) (hax : view.axes = [⟨extent, stride⟩])
    (hty : view.dtype = .int) (h64 : view.int64 = Bool.false)
    (hsp : view.base.space = .global a.rankOf) (hr : a.rankOf < extent)
    (hkey : q.names.lookup (BlocksCut.keyName n) = none) :
    q.resolveRendezvous s a release n = .error "block rendezvous needs the launch key" := by
  unfold resolveRendezvous rendezvousSite
  rw [hv]
  simp only [hax, hty, h64]
  rw [if_pos ⟨hsp, hr⟩]
  simp [BlocksCut.natOf, hkey, bind, Except.bind]
  rfl

/-- A warp-group or rank agent is refused. -/
theorem resolveRendezvous_other {q : Cursor} {s : Statement} {a : Agent} {release : Bool} {n : Name}
    {view : Expr.Region} {extent stride key count k : Nat}
    (ha : (∀ c, a ≠ .cta c) ∧ ∀ c g t, a ≠ .thread c g t)
    (hv : q.names.lookup n = some (.region view)) (hax : view.axes = [⟨extent, stride⟩])
    (hty : view.dtype = .int) (h64 : view.int64 = Bool.false)
    (hsp : view.base.space = .global a.rankOf) (hr : a.rankOf < extent)
    (hkey : BlocksCut.natOf q.names (BlocksCut.keyName n) "key" = .ok key)
    (hc : BlocksCut.countOf q.names n = .ok count) (hk : BlocksCut.phaseOf q.names n = .ok k) :
    q.resolveRendezvous s a release n = .error "block rendezvous needs a CTA or thread agent" := by
  unfold resolveRendezvous rendezvousSite
  rw [hv]
  simp only [hax, hty, h64]
  rw [if_pos ⟨hsp, hr⟩]
  simp [hkey, hc, hk, BlocksCut.peers_other ha, bind, Except.bind]

/-! ## Shared key -/

/-- Both calls, arrival or return, use the counter of the tensor's key. -/
theorem half_counter (release : Bool) (key count k : Nat) :
    (if k % 2 = 0 then BlocksCut.half release key count k =
        .bump ⟨BlocksCut.counter key, .add, 1, BlocksCut.arrivalMode release⟩
      else BlocksCut.half release key count k =
        .wait (BlocksCut.counter key) .ge ((k / 2 + 1) * count) .plain) := by
  by_cases h : k % 2 = 0 <;> simp [BlocksCut.half, h]

/-- The return of call `m + 1` on a tensor waits for `(m + 1) * count` arrivals, whichever
calls made the first `m` rounds: after one `T.sync_blocks`, a `T.barrier_blocks` returns at
`2 * count`. -/
theorem rendezvous_half_odd (release : Bool) (key count m : Nat) :
    BlocksCut.half release key count (2 * m + 1) =
      .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain := by
  simp only [BlocksCut.half]
  rw [if_neg (by omega), show (2 * m + 1) / 2 = m by omega]

theorem rendezvous_half_even (release : Bool) (key count m : Nat) :
    BlocksCut.half release key count (2 * m) =
      .bump ⟨BlocksCut.counter key, .add, 1, BlocksCut.arrivalMode release⟩ := by
  simp [BlocksCut.half]

/-! ## The word edge (tier-A item 1) -/

/-- A system-scope acquire load of word `barrier[r]` on rank `d` (patched `T.ld(barrier_signal[tx],
…, sem="acquire", scope="sys")`) has a `SyncEdge` from the word release of DL-140. -/
theorem wordRelease_syncEdge (reach : ShmemReach) (base : Addr) (stride r d : Nat) (a b : Agent) :
    SyncEdge reach (BlocksCut.wordOn base stride r d) (a, BlocksCut.wordRelease base stride r d)
      (b, .access .load (BlocksCut.wordOn base stride r d) (.atomic .sys .acquire)) :=
  ⟨_, _, _, rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-! ## The continuation -/

private theorem phase_ne (n : Name) : (n == BlocksCut.phaseName n) = Bool.false := by
  have : n ≠ BlocksCut.phaseName n := fun h => by
    have := congrArg sizeOf h
    simp [BlocksCut.phaseName] at this
    omega
  simpa using this

private theorem words_ne (n : Name) : (n == BlocksCut.wordsName n) = Bool.false := by
  have : n ≠ BlocksCut.wordsName n := fun h => by
    have := congrArg sizeOf h
    simp [BlocksCut.wordsName] at this
    omega
  simpa using this

/-- #2804 F21. The words binding hides none of the tensor's bindings. -/
theorem lookup_withWords (q : Cursor) (n : Name) (j : Nat) :
    (q.withWords n j).names.lookup n = q.names.lookup n ∧
      BlocksCut.natOf (q.withWords n j).names (BlocksCut.keyName n) "key" =
        BlocksCut.natOf q.names (BlocksCut.keyName n) "key" ∧
      BlocksCut.countOf (q.withWords n j).names n = BlocksCut.countOf q.names n ∧
      BlocksCut.phaseOf (q.withWords n j).names n = BlocksCut.phaseOf q.names n ∧
      BlocksCut.wordsOf (q.withWords n j).names n = j :=
  ⟨by simp only [withWords, List.lookup, words_ne], BlocksCut.natOf_key_words .., BlocksCut.countOf_words ..,
    BlocksCut.phaseOf_words .., BlocksCut.wordsOf_cons ..⟩

theorem lookup_rendezvousNext (q : Cursor) (s : Statement) (n : Name) (k : Nat) :
    (q.rendezvousNext s n k).names.lookup n = q.names.lookup n ∧
      BlocksCut.natOf (q.rendezvousNext s n k).names (BlocksCut.keyName n) "key" =
        BlocksCut.natOf q.names (BlocksCut.keyName n) "key" ∧
      BlocksCut.countOf (q.rendezvousNext s n k).names n = BlocksCut.countOf q.names n ∧
      BlocksCut.phaseOf (q.rendezvousNext s n k).names n = .ok (k + 1) :=
  ⟨by simp only [rendezvousNext, List.lookup, phase_ne], BlocksCut.natOf_key_cons .., BlocksCut.countOf_cons ..,
    BlocksCut.phaseOf_cons ..⟩

theorem rendezvousNext_keeps (q : Cursor) (s : Statement) (n : Name) (k : Nat) :
    (q.rendezvousNext s n k).signals = q.signals ∧ (q.rendezvousNext s n k).fixed = q.fixed ∧
      (q.rendezvousNext s n k).floats = q.floats ∧ (q.rendezvousNext s n k).pending = q.pending ∧
      (q.rendezvousNext s n k).terminal = q.terminal ∧
      (q.rendezvousNext s n k).todo = if k % 2 = 0 then s :: q.todo else q.todo :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- **ReadFree, block rendezvous.** The continuation runs the same statement again or the
rest, so it is read-free when the site and the rest are. -/
theorem rendezvousNext_readFree {ctx : Context} {q : Cursor} {s : Statement} (n : Name) (k : Nat)
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) : (q.rendezvousNext s n k).ReadFree ctx := by
  unfold ReadFree
  rw [(rendezvousNext_keeps q s n k).2.2.2.2.2, (rendezvousNext_keeps q s n k).1]
  split
  · exact hrf
  · exact hrf.tail

/-- #2804 F21. The words binding changes no code. -/
theorem withWords_readFree {ctx : Context} {q : Cursor} (n : Name) (j : Nat) (hrf : q.ReadFree ctx) :
    (q.withWords n j).ReadFree ctx := hrf

/-- #2804 F21. After a word release the same statement runs again, then the rest. -/
theorem wordNext_readFree {ctx : Context} {q : Cursor} {s : Statement} (n : Name) (j : Nat)
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) : (q.wordNext s n j).ReadFree ctx := hrf

/-! ## WorkRuns: one rendezvous round -/

private theorem after_empty {ctx : Worker} {p : Cursor} (hc : p.code = []) (hp : p.pending = none)
    (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [localPrefix, hc, Macro.anyNestedList]
  simp [after, effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

/-- #2804 F21. From `p`, the agent issues each emission of `es` as a group of its own, each
followed by an empty segment that changes nothing, and then `P` holds. -/
def Singles (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    List Emission → Cursor → (Cursor → Prop) → Prop
  | [], p, P => P p
  | e :: es, p, P => ∀ σ, ∃ k, p.cutAfter ctx layout (p.frame σ) = .ok (.emitGroup e [] k) ∧
      ∀ vs, ∃ p', k vs = .ok p' ∧ p'.code = [] ∧ (∀ σ, p'.after ctx σ = .ok (p'.frame σ)) ∧
        Singles ctx layout es p' P

theorem Singles.mono {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {P Q : Cursor → Prop} (hPQ : ∀ p, P p → Q p) :
    ∀ {es : List Emission} {p : Cursor}, Singles ctx layout es p P → Singles ctx layout es p Q
  | [], _, h => hPQ _ h
  | _ :: _, _, h => fun σ => by
    obtain ⟨k, hk, hn⟩ := h σ
    exact ⟨k, hk, fun vs => by
      obtain ⟨p', h1, h2, h3, h4⟩ := hn vs
      exact ⟨p', h1, h2, h3, Singles.mono hPQ h4⟩⟩

/-- The cursor between the arrival and the return of a round, after `j` word releases. -/
private def Mid (p : Cursor) (f : Expr.Frame) (s : Statement) (ss : List Statement) (n : Name)
    (view : Expr.Region) (key count m j : Nat) (c : Cursor) : Prop :=
  c.terminal = none ∧ c.todo = s :: ss ∧ c.signals = p.signals ∧ c.pending = none ∧
    c.fixed = f.fixed ∧ c.floats = f.floats ∧ c.names.lookup n = some (.region view) ∧
    BlocksCut.natOf c.names (BlocksCut.keyName n) "key" = .ok key ∧
    BlocksCut.countOf c.names n = .ok count ∧ BlocksCut.phaseOf c.names n = .ok (2 * m + 1) ∧
    BlocksCut.wordsOf c.names n = j

/-- **WorkRuns, block rendezvous.** At a `T.sync_blocks(n)` or `T.barrier_blocks(n)` cut from
the even phase `2 m`, the agent issues the arrival alone. Its continuation has an empty segment
that changes nothing. For `T.barrier_blocks` the agent then issues each word release of
DL-140 as its own group, each followed by an empty segment (#2804 F21). It then issues the
return at `(m + 1) * count`, and continues with the statements after the call at phase
`2 m + 2`, with the same tensor binding, key and count, signals, fixed names and floating
semantics. -/
theorem rendezvous_round {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {release : Bool} {n : Name} {view : Expr.Region} {extent stride key count m : Nat}
    {ds : List Nat} (hterm : p.terminal = none) (hrest : p.rest = rendezvousCall release n :: ss)
    (hv : f.names.lookup n = some (.region view)) (hax : view.axes = [⟨extent, stride⟩])
    (hty : view.dtype = .int) (h64 : view.int64 = Bool.false)
    (hsp : view.base.space = .global ctx.agent.rankOf) (hr : ctx.agent.rankOf < extent)
    (hkey : BlocksCut.natOf f.names (BlocksCut.keyName n) "key" = .ok key)
    (hc : BlocksCut.countOf f.names n = .ok count) (hk : BlocksCut.phaseOf f.names n = .ok (2 * m))
    (hp : BlocksCut.peers ctx.agent extent = .ok ds) :
    ∃ k1, p.cutAfter ctx layout f = .ok (.emitGroup
        ⟨ctx.agent, .bump ⟨BlocksCut.counter key, .add, 1, BlocksCut.arrivalMode release⟩, .noValue⟩
        [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        Singles ctx layout (if release then
            (BlocksCut.Site.mk view extent stride key count (2 * m) ds).releases ctx.agent else [])
          p1 fun p' => ∀ σ, ∃ k2, p'.cutAfter ctx layout (p'.frame σ) = .ok (.emitGroup
            ⟨ctx.agent, .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
            p2.fixed = f.fixed ∧ p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            p2.names.lookup n = some (.region view) ∧
            BlocksCut.natOf p2.names (BlocksCut.keyName n) "key" = .ok key ∧
            BlocksCut.countOf p2.names n = .ok count ∧
            BlocksCut.phaseOf p2.names n = .ok (2 * m + 2) := by
  let s := rendezvousCall release n
  let L := if release then
    (BlocksCut.Site.mk view extent stride key count (2 * m) ds).releases ctx.agent else []
  have h1 : p.cutAfter ctx layout f = (start f ss p.signals).resolveCut s ctx.agent layout := by
    simp [cutAfter, hterm, hrest, s]
  let q := start f ss p.signals
  have hq : q.names = f.names := rfl
  have hc0 := BlocksCut.countOf_pos hc
  have hx := rendezvousSite_eq (q := q) (a := ctx.agent) (hq ▸ hv) hax hty h64 hsp hr (hq ▸ hkey)
    (hq ▸ hc) (hq ▸ hk) hp
  have h2m : (2 * m) % 2 = 0 := by omega
  have hw0 : (BlocksCut.Site.mk view extent stride key count (2 * m) ds).nextRelease ctx.agent release
      (BlocksCut.wordsOf q.names n) = none := by
    simp [BlocksCut.Site.nextRelease, h2m]
  -- One step between the arrival and the return, from the cursor `c` after `j` releases.
  have step : ∀ j c, Mid p f s ss n view key count m j c → ∀ σ,
      let q1 := start (c.frame σ) ss c.signals
      c.cutAfter ctx layout (c.frame σ) = q1.resolveRendezvous s ctx.agent release n ∧
        q1.names = c.names ∧
        q1.rendezvousSite ctx.agent n = .ok ⟨view, extent, stride, key, count, 2 * m + 1, ds⟩ ∧
        (BlocksCut.Site.mk view extent stride key count (2 * m + 1) ds).nextRelease ctx.agent
          release (BlocksCut.wordsOf q1.names n) = L[j]? := by
    rintro j c ⟨ht, htd, hsg, -, -, -, hv1, hkey1, hc1, hk1, hw1⟩ σ
    have hr1 : c.rest = s :: ss := by simp [rest, htd, hsg, s, site_rendezvousCall]
    refine ⟨?_, rfl, rendezvousSite_eq hv1 hax hty h64 hsp hr hkey1 hc1 hk1 hp, ?_⟩
    · simp only [cutAfter, ht, hr1]
      exact resolveCut_call _ _ _ _ _
    · have h2m1 : (2 * m + 1) % 2 = 1 := by omega
      show BlocksCut.Site.nextRelease _ _ _ (BlocksCut.wordsOf c.names n) = _
      rw [hw1]
      cases release
      · simp [BlocksCut.Site.nextRelease, L]
      · simp [BlocksCut.Site.nextRelease, h2m1, L]
        rfl
  have hmid : ∀ d j c, L.length - j = d → j ≤ L.length → Mid p f s ss n view key count m j c →
      Singles ctx layout (L.drop j) c fun p' => ∀ σ, ∃ k2, p'.cutAfter ctx layout (p'.frame σ) =
          .ok (.emitGroup ⟨ctx.agent, .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain,
            .noValue⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
          p2.fixed = f.fixed ∧ p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
          p2.names.lookup n = some (.region view) ∧
          BlocksCut.natOf p2.names (BlocksCut.keyName n) "key" = .ok key ∧
          BlocksCut.countOf p2.names n = .ok count ∧
          BlocksCut.phaseOf p2.names n = .ok (2 * m + 2) := by
    intro d
    induction d with
    | zero =>
      intro j c hd hj hc'
      have hjl : j = L.length := by omega
      subst hjl
      rw [List.drop_length]
      intro σ
      obtain ⟨hcut, hqn, hx1, hw1⟩ := step _ c hc' σ
      rw [List.getElem?_eq_none (by omega)] at hw1
      rw [hcut, resolveRendezvous_eq hx1 hc0 hw1, rendezvous_half_odd]
      refine ⟨_, rfl, fun _ => ⟨_, rfl, ?_⟩⟩
      obtain ⟨ht, htd, hsg, hpd, hfx, hfl, hv1, hkey1, hc1, -, -⟩ := hc'
      let q1 := start (c.frame σ) ss c.signals
      obtain ⟨hv2, hkey2, hc2, hk2, -⟩ := lookup_withWords (q1.rendezvousNext s n (2 * m + 1)) n 0
      obtain ⟨hv3, hkey3, hc3, hk3⟩ := lookup_rendezvousNext q1 s n (2 * m + 1)
      refine ⟨by simp [withWords, rendezvousNext, start], hsg, hfx, hfl, rfl, rfl,
        hv2.trans (hv3.trans (hqn ▸ hv1)), hkey2.trans (hkey3.trans (hqn ▸ hkey1)),
        hc2.trans (hc3.trans (hqn ▸ hc1)), hk2.trans hk3⟩
    | succ d ih =>
      intro j c hd hj hc'
      have hjl : j < L.length := by omega
      rw [List.drop_eq_getElem_cons hjl]
      intro σ
      obtain ⟨hcut, hqn, hx1, hw1⟩ := step _ c hc' σ
      rw [List.getElem?_eq_getElem hjl] at hw1
      rw [hcut, resolveRendezvous_word hx1 hw1]
      refine ⟨_, rfl, fun _ => ⟨_, rfl, ?_, ?_, ih (j + 1) _ (by omega) (by omega) ?_⟩⟩
      · obtain ⟨-, htd, hsg, -⟩ := hc'
        simp [code, wordNext, withWords, start, hsg, s, site_rendezvousCall]
      · exact after_empty (by simp [code, wordNext, withWords, start, s, site_rendezvousCall]) rfl
      · obtain ⟨ht, htd, hsg, hpd, hfx, hfl, hv1, hkey1, hc1, hk1, hw⟩ := hc'
        let q1 := start (c.frame σ) ss c.signals
        obtain ⟨hv2, hkey2, hc2, hk2, hw2⟩ := lookup_withWords q1 n (BlocksCut.wordsOf q1.names n + 1)
        refine ⟨rfl, rfl, hsg, rfl, hfx, hfl, hv2.trans (hqn ▸ hv1), hkey2.trans (hqn ▸ hkey1),
          hc2.trans (hqn ▸ hc1), hk2.trans (hqn ▸ hk1), ?_⟩
        show BlocksCut.wordsOf (q1.withWords n (BlocksCut.wordsOf q1.names n + 1)).names n = j + 1
        rw [hw2, hqn, hw]
  rw [h1, resolveCut_call, resolveRendezvous_eq hx hc0 hw0]
  simp only [rendezvous_half_even]
  refine ⟨_, rfl, fun _ => ⟨(q.rendezvousNext s n (2 * m)).withWords n 0, rfl, ?_, ?_, ?_⟩⟩
  · simp [code, withWords, rendezvousNext, q, start, s, site_rendezvousCall]
  · exact after_empty (by simp [code, withWords, rendezvousNext, q, start, s, site_rendezvousCall]) rfl
  · have hM : Mid p f s ss n view key count m 0 ((q.rendezvousNext s n (2 * m)).withWords n 0) := by
      obtain ⟨hv2, hkey2, hc2, hk2, hw2⟩ := lookup_withWords (q.rendezvousNext s n (2 * m)) n 0
      obtain ⟨hv3, hkey3, hc3, hk3⟩ := lookup_rendezvousNext q s n (2 * m)
      exact ⟨rfl, by simp [withWords, rendezvousNext, q, start, h2m], rfl, rfl, rfl, rfl,
        hv2.trans (hv3.trans (hq ▸ hv)), hkey2.trans (hkey3.trans (hq ▸ hkey)),
        hc2.trans (hc3.trans (hq ▸ hc)), hk2.trans hk3, hw2⟩
    have h := hmid L.length 0 _ (Nat.sub_zero _) (Nat.zero_le _) hM
    rw [List.drop_zero] at h
    exact h

end Cursor
end VeriTile.TileLang.Scale
