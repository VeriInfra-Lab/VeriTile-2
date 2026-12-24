import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.TileLang.Scale.Args

/-! UNSIGNED (#2804 F1). The cursor metatheorems for the `T.st` and `T.ld` cut arms of
`Cursor.resolveCut`. They extend the results of `CursorMeta.lean` to the new arms as new
statements; no existing statement changes.

- **Admission** (`resolveCut_st`, `resolveCut_ld`): the two calls are resolved by
  `resolveSt` and `resolveLd`.
- **ValidWork** (`resolveSt_spec`, `resolveLd_spec`, `resolveLd_validWork`): a successful
  cut emits one group with one member, issued by the given agent, that stores (loads) the
  cell the destination (source) operand names, moved to the peer by `MemCut.peer`. The store's continuation is the cursor itself. The load's
  continuation needs exactly one returned cell and then assigns its int32 value to the
  thread-private destination cell, before the rest; it is `CutValid`. The store's
  continuation accepts every result list, as a store returns none.
- **KeepsSignals** (`resolveSt_keeps`, `resolveLd_keeps`): continuations keep the declared
  signals, fixed names and floating semantics; the store's also keeps the bindings.
- **ReadFree** (`resolveSt_readFree`, `resolveLd_readFree`): every continuation of a
  read-free site and rest is read-free. The load's added assignment reads no cell.
- **Peer** (`peer_eq_resolvePeAddr`): on a symmetric region, `MemCut.peer` agrees with
  `Scale.resolvePeAddr` for a peer operand `k ≥ 0`, error messages included. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

open private access from VeriTile.TileLang.Scale.Mem
open private scaleArg? from VeriTile.TileLang.DSL.Accepted

/-! ## The two lowering rows -/

private theorem access_st {source : Mem.Source} {sc : Scope} {sem : String}
    {row : Primitive.Row} {cuda : Primitive.CudaMode} (h : access source .st sc sem = some (row, cuda)) :
    row = Primitive.Rows.TileScale.st := by
  unfold access at h
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def] at h
  obtain ⟨-, -, h⟩ := h
  split at h <;> (cases h; rfl)

private theorem access_ld {source : Mem.Source} {nc : Bool} {sc : Scope} {sem : String}
    {row : Primitive.Row} {cuda : Primitive.CudaMode} (h : access source (.ld nc) sc sem = some (row, cuda)) :
    row = Primitive.Rows.TileScale.ld := by
  unfold access at h
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def] at h
  obtain ⟨-, -, h⟩ := h
  split at h
  · simp only [Option.bind_eq_some_iff] at h
    obtain ⟨-, -, h⟩ := h
    cases h; rfl
  · split at h <;> (cases h; rfl)

/-- The `st` row of either pin stores exactly the one cell it is given. -/
theorem lower_st {source : Mem.Source} {scope sem : String} {a : Agent} {p : Addr} {e : Event}
    (h : Mem.lower source .st scope sem (MemCut.args a p) = some (.lanes [[e]])) :
    ∃ m, e = .access .store p m := by
  unfold Mem.lower at h
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨sc, -, ⟨row, cuda⟩, hacc, h⟩ := h
  obtain rfl := access_st hacc
  obtain ⟨m, hm⟩ : ∃ m, (Primitive.Rows.TileScale.st).instantiate { MemCut.args a p with cuda } =
      some (.lanes [[.access .store p m]]) := ⟨_, rfl⟩
  rw [hm] at h
  simp only [Option.some.injEq, Primitive.Instance.lanes.injEq, List.cons.injEq, and_true] at h
  exact ⟨m, h.symm⟩

/-- The `ld` row of either pin loads exactly the one cell it is given. -/
theorem lower_ld {source : Mem.Source} {nc : Bool} {scope sem : String} {a : Agent} {p : Addr}
    {e : Event} (h : Mem.lower source (.ld nc) scope sem (MemCut.args a p) = some (.lanes [[e]])) :
    ∃ m, e = .access .load p m := by
  unfold Mem.lower at h
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨sc, -, ⟨row, cuda⟩, hacc, h⟩ := h
  obtain rfl := access_ld hacc
  obtain ⟨m, hm⟩ : ∃ m, (Primitive.Rows.TileScale.ld).instantiate { MemCut.args a p with cuda } =
      some (.lanes [[.access .load p m]]) := ⟨_, rfl⟩
  rw [hm] at h
  simp only [Option.some.injEq, Primitive.Instance.lanes.injEq, List.cons.injEq, and_true] at h
  exact ⟨m, h.symm⟩

/-! ## Admission -/

theorem resolveCut_st (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.st args) a layout = q.resolveSt a args := by
  simp [resolveCut]

theorem resolveCut_ld (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.ld args) a layout = q.resolveLd a args := by
  simp [resolveCut]

/-! ## ValidWork -/

/-- **ValidWork, store.** A successful `T.st` cut emits one store, by `a`, of the destination
cell moved to the peer operand, and continues with the cursor itself. -/
theorem resolveSt_spec {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveSt a args = .ok n) :
    ∃ dst r pe p m cell, scaleArg? args `dst 0 = some dst ∧ q.memCell dst = .ok r ∧
      MemCut.peer a q.names r.base pe = .ok p ∧
      n = .emitGroup ⟨a, .access .store p m, .store cell⟩ [] (fun _ => .ok q) := by
  unfold resolveSt at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  obtain ⟨m, rfl⟩ := lower_st ‹Mem.lower _ .st _ _ _ = some _›
  cases h
  exact ⟨_, _, _, _, m, _, ‹_›, ‹_›, ‹_›, rfl⟩

theorem memCell_indices {q : Cursor} {n : Name} {cs : List Index} {r : Expr.Region}
    (h : q.memCell (.index n cs) = .ok r) : Params.indicesNames cs = [] := by
  unfold memCell at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h
  · rename_i hc
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_iff] at hc
    exact hc.2
  · cases h

/-- **ValidWork, load.** A successful `T.ld` cut is issued by a thread and emits one load,
by `a`, of the source cell moved to the peer operand. Its continuation accepts exactly one
returned cell, whose int32 value it assigns to the thread-private destination cell before
the rest. -/
theorem resolveLd_spec {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveLd a args = .ok n) :
    ∃ src r pe p m dn cs slot k, scaleArg? args `src 0 = some src ∧ q.memCell src = .ok r ∧
      MemCut.peer a q.names r.base pe = .ok p ∧
      scaleArg? args `value 1 = some (.index dn cs) ∧ q.memCell (.index dn cs) = .ok slot ∧
      (∃ c g t, a = .thread c g t ∧ (slot.base.space == .local c t) = Bool.true) ∧
      n = .emitGroup ⟨a, .access .load p m, .noValue⟩ [] k ∧
      (∀ vs x, k vs = .ok x → ∃ cell v, vs = [some cell] ∧ MemCut.loadValue cell = .ok v ∧
        x = {q with todo := .assign (.index dn cs) v :: q.todo}) ∧
      ∀ vs, (∀ c, vs ≠ [some c]) → ∃ msg, k vs = .error msg := by
  unfold resolveLd at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  all_goals
    obtain ⟨m, rfl⟩ := lower_ld ‹Mem.lower _ (.ld _) _ _ _ = some _›
    cases h
    refine ⟨_, _, _, _, m, _, _, _, _, ‹_›, ‹_›, ‹_›, ‹_›, ‹_›, ⟨_, _, _, rfl, ?_⟩, rfl, ?_, ?_⟩
    · assumption
    · intro vs x hx
      match vs, hx with
      | [some cell], hx =>
        cases hv : MemCut.loadValue cell with
        | error e => simp only [hv] at hx; cases hx
        | ok v =>
          simp only [hv, Except.ok.injEq] at hx
          exact ⟨cell, v, rfl, hv, hx.symm⟩
    · intro vs hvs
      match vs, hvs with
      | [], _ => exact ⟨_, rfl⟩
      | none :: _, _ => exact ⟨_, rfl⟩
      | [some c], hvs => exact absurd rfl (hvs c)
      | some _ :: _ :: _, _ => exact ⟨_, rfl⟩

theorem resolveLd_validWork {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveLd a args = .ok n) :
    ∃ p, CutValid a p n := by
  obtain ⟨-, -, -, p, m, -, -, -, k, -, -, -, -, -, -, rfl, -, herr⟩ := resolveLd_spec h
  exact ⟨p, rfl, rfl, ⟨_, _, rfl⟩, herr⟩

/-! ## KeepsSignals -/

theorem resolveSt_keeps {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveSt a args = .ok n) :
    Conts (fun q' => q' = q) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, rfl⟩ := resolveSt_spec h
  intro vs x hx
  cases hx
  rfl

theorem resolveLd_keeps {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveLd a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ q'.names = q.names) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, -, -, -, rfl, hk, -⟩ := resolveLd_spec h
  intro vs x hx
  obtain ⟨-, -, -, -, rfl⟩ := hk vs x hx
  exact ⟨⟨rfl, rfl, rfl⟩, rfl⟩

/-! ## ReadFree -/

/-- A value that names no buffer, callee or attribute base reads no cell. -/
theorem evalReads_nil (f : Expr.Frame) :
    ∀ v : Value, Params.valueNames v = [] → Expr.evalReads f v = ∅
  | .neg x, h | .not x, h => by
    simp only [Params.valueNames] at h
    simp only [Expr.evalReads, evalReads_nil f x h]
  | .binary _ x y, h => by
    simp only [Params.valueNames, List.append_eq_nil_iff] at h
    simp only [Expr.evalReads, evalReads_nil f x h.1, evalReads_nil f y h.2, Set.union_empty]
  | .conditional x y z, h => by
    simp only [Params.valueNames, List.append_eq_nil_iff] at h
    simp only [Expr.evalReads, evalReads_nil f x h.1.1, evalReads_nil f y h.1.2,
      evalReads_nil f z h.2, Set.union_empty]
  | .index .., h | .call .., h => by simp [Params.valueNames] at h
  | .ident _, _ | .tuple _, _ | .list _, _ | .layout .., _ | .layoutMap .., _ | .integer _, _
  | .decimal _, _ | .string _, _ | .boolean _, _ => by simp [Expr.evalReads]

theorem indexReads_nil (f : Expr.Frame) :
    ∀ cs : List Index, Params.indicesNames cs = [] → Expr.indexReads f cs = ∅
  | [], _ => by simp [Expr.indexReads]
  | .atIndex v :: cs, h => by
    simp only [Params.indicesNames, List.append_eq_nil_iff] at h
    simp only [Expr.indexReads, evalReads_nil f v h.1, indexReads_nil f cs h.2, Set.union_empty]
  | .slice lo hi :: cs, h => by
    simp only [Params.indicesNames, List.append_eq_nil_iff] at h
    have hl : Expr.optReads f lo = ∅ := by
      cases lo with
      | none => simp [Expr.optReads]
      | some v => simpa [Expr.optReads] using evalReads_nil f v (by simpa [Params.optionalNames] using h.1.1)
    have hh : Expr.optReads f hi = ∅ := by
      cases hi with
      | none => simp [Expr.optReads]
      | some v => simpa [Expr.optReads] using evalReads_nil f v (by simpa [Params.optionalNames] using h.1.2)
    simp only [Expr.indexReads, hl, hh, indexReads_nil f cs h.2, Set.union_empty]

theorem loadValue_literal {cell : VeriTile.Triton.MemCell} {v : Value}
    (h : MemCut.loadValue cell = .ok v) : ∃ i, v = MemCut.literal i := by
  unfold MemCut.loadValue at h
  split at h
  · split at h
    · cases h; exact ⟨_, rfl⟩
    · cases h
  · cases h

theorem literal_names (i : Int) : Params.valueNames (MemCut.literal i) = [] := by
  unfold MemCut.literal
  split <;> rfl

/-- The assignment of a load result is not a site and reads no cell. -/
theorem loadAssign_readFree {ctx : Context} {signals : List Name} {dn : Name}
    {cs : List Index} {i : Int} (hcs : Params.indicesNames cs = []) {ss : List Statement}
    (hrf : ReadFreeCode ctx signals ss) :
    ReadFreeCode ctx signals (.assign (.index dn cs) (MemCut.literal i) :: ss) := by
  refine .stmt ?_ (fun f => ?_) hrf
  · unfold MemCut.literal; split <;> rfl
  · have hs : stmtFx ctx (.assign (.index dn cs) (MemCut.literal i)) =
        stepFx (.assign (.index dn cs) (MemCut.literal i)) := by
      unfold MemCut.literal; split <;> rfl
    rw [hs]
    simp only [stepFx, Expr.stepReads, evalReads_nil f _ (literal_names i), indexReads_nil f cs hcs,
      Set.union_empty]

/-- **ReadFree, store.** The continuation of a store cut of a read-free site and rest is
read-free. -/
theorem resolveSt_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolveSt a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, rfl⟩ := resolveSt_spec h
  intro vs x hx
  cases hx
  exact hrf.tail

/-- **ReadFree, load.** Every continuation of a load cut of a read-free site and rest is
read-free: the added assignment of the returned value reads no cell. -/
theorem resolveLd_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolveLd a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨-, -, -, -, -, dn, cs, slot, k, -, -, -, -, hslot, -, rfl, hk, -⟩ := resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hv, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := loadValue_literal hv
  exact loadAssign_readFree (memCell_indices hslot) hrf.tail

/-! ## Peer operands -/

/-- On a symmetric region, the cursor's peer remapping is `VeriTile.TileLang.Scale.resolvePeAddr` for a
peer operand `k ≥ 0`, when the agent's rank and the declared world size are the launch's. -/
theorem peer_eq_resolvePeAddr {a : Agent} {names : List (Name × Expr.Scalar)}
    {args : ScaleArgs} {p : Addr} {k : Int} (hr : a.rankOf = args.rank)
    (hn : MemCut.ranksOf names = .ok args.numRanks) (hs : args.symmetric p.region = Bool.true)
    (hk : 0 ≤ k) :
    MemCut.peer a names p (some k) = VeriTile.TileLang.Scale.resolvePeAddr args p (some k) := by
  obtain ⟨m, rfl⟩ := Int.eq_ofNat_of_zero_le hk
  have hm : ¬ ((m : Int) < 0) := by omega
  simp only [MemCut.peer, VeriTile.TileLang.Scale.resolvePeAddr,
    VeriTile.TileLang.Scale.mapPeerAddr, hn, hr, bind, Except.bind, pure, Except.pure]
  by_cases hlt : m < args.numRanks
  · by_cases hsp : p.space = .global args.rank
    · have hsm : symmAt args.symmetric p m = some { p with space := .global m } := by
        rw [symmAt_eq_some_iff]; exact ⟨hs, ⟨args.rank, hsp⟩, rfl⟩
      simp [hm, hlt, hsp, hsm]
    · simp [hm, hlt, hsp]
  · simp [hm, hlt]

end Cursor
end VeriTile.TileLang.Scale
