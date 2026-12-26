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
- **Success** (`resolveSt_dstPe_eq`, #2804 P15): the converse of `resolveSt_spec` on the call
  `T.st(buf[cs], v, dst_pe=pe)` of the K23 `DD:66`/`DD:68` stores. With step lemmas for the
  cell (`memCell_eq`, `subscripts_ident`, `select_dense2`), the peer (`peArg_ident`,
  `ranksOf_eq`, `peer_some_eq`), the value (`storeCell_integer`) and the default lowering
  (`lower_st_gpu_weak`), the cut is one plain store at the peer address.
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
  repeat' split at h
  all_goals first | (cases h; exact ⟨_, rfl⟩) | cases h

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

/-! ## Signal words (#2804 F1c) -/

/-- The 32 bits of an int32 word read back as the word. -/
theorem toInt_ofInt_bits {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    (BitVec.ofNat 32 (BitVec.ofInt 32 i).toNat).toInt = i := by
  rw [BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.toInt_ofInt]
  rw [Int.bmod_eq_of_le] <;> omega

/-- **Existing conversion.** On the counting range `0 ≤ i < 2^31`, the signal-store cell is
the counting view that `SignalRegion.Reading.int32.fromStorage` gives the int32 cell. -/
theorem signalCell_fromStorage {i : Int} (h0 : 0 ≤ i) (h1 : i < 2^31) (context : String) :
    ∃ n, Frontend.SignalRegion.Reading.int32.fromStorage context (.of .int i) = .ok n ∧
      MemCut.signalCell (.integer i) = .ok (.of .nat n) := by
  refine ⟨i.toNat, ?_, ?_⟩
  · have : (0 ≤ i && i.toNat < Frontend.SignalRegion.Reading.int32.limit) = Bool.true := by
      simp [Frontend.SignalRegion.Reading.limit]; omega
    simp [Frontend.SignalRegion.Reading.fromStorage, this, bind, Except.bind, pure, Except.pure]
  · have hA : -2147483648 ≤ i := by omega
    have hB : i < 2147483648 := by omega
    have h3 : (BitVec.ofInt 32 i).toNat = i.toNat := by rw [BitVec.toNat_ofInt]; omega
    simp [MemCut.signalCell, hA, hB, h3]

/-- **Existing conversion, load side.** On the counting range, a counting-view word loads as
the int32 cell that `SignalRegion.Reading.int32.toStorage` gives it. -/
theorem loadValue_toStorage {n : Nat} (h : n < 2^31) (context : String) :
    Frontend.SignalRegion.Reading.int32.toStorage context (.of .nat n) = .ok (.of .int n) ∧
      MemCut.loadValue (.of .nat n) = MemCut.loadValue (.of .int n) := by
  constructor
  · have : n < Frontend.SignalRegion.Reading.int32.limit := h
    simp [Frontend.SignalRegion.Reading.toStorage, Frontend.SignalRegion.Reading.readCount, this,
      bind, Except.bind, pure, Except.pure]
  · have h2 : (BitVec.ofNat 32 n).toInt = n := by
      rw [BitVec.toInt_eq_toNat_of_lt] <;> simp [BitVec.toNat_ofNat] <;> omega
    have h3 : n < 4294967296 := by omega
    have h4 : n < 2147483648 := by omega
    simp [MemCut.loadValue, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs, h2, h3, h4]

/-- **Round trip.** A `T.ld` of a word that a signal `T.st` wrote returns the stored int32,
negative values included. -/
theorem loadValue_signalCell {v : Expr.Scalar} {c : VeriTile.Triton.MemCell}
    (h : MemCut.signalCell v = .ok c) : ∃ i, v = .integer i ∧ MemCut.loadValue c = .ok (MemCut.literal i) := by
  unfold MemCut.signalCell at h
  split at h
  · rename_i i
    by_cases hr : -2^31 ≤ i ∧ i < 2^31
    · rw [if_pos hr] at h
      cases h
      have key : ∀ b : BitVec 32, b.toInt = i →
          MemCut.loadValue (.of .nat b.toNat) = .ok (MemCut.literal i) := by
        intro b hb
        have hlt : b.toNat < 4294967296 := b.isLt
        simp [MemCut.loadValue, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs, hlt, hb]
      refine ⟨i, rfl, key _ ?_⟩
      rw [BitVec.toInt_ofInt, Int.bmod_eq_of_le] <;> omega
    · rw [if_neg hr] at h; cases h
  · cases h

/-- **The counting view a wait sees.** A signal store of `i` leaves the word's 32 bits, which
are `0` exactly when `i = 0`, and are `i` itself when `i ≥ 0`. -/
theorem signalCell_count {i : Int} {c : VeriTile.Triton.MemCell}
    (h : MemCut.signalCell (.integer i) = .ok c) :
    c.readAs .nat = some (BitVec.ofInt 32 i).toNat ∧ ((BitVec.ofInt 32 i).toNat = 0 ↔ i = 0) ∧
      (0 ≤ i → (BitVec.ofInt 32 i).toNat = i.toNat) := by
  simp only [MemCut.signalCell] at h
  by_cases hr : -2^31 ≤ i ∧ i < 2^31
  · rw [if_pos hr] at h
    cases h
    refine ⟨by simp, ?_, ?_⟩ <;> rw [BitVec.toNat_ofInt] <;> omega
  · rw [if_neg hr] at h; cases h

/-- **ValidWork, signal store.** A successful `T.st` cut whose destination is a declared signal
buffer stores the counting-view cell of the stored value (`MemCut.signalCell`). -/
theorem resolveSt_signal {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} {dn : Name} {cs : List Index}
    (hd : scaleArg? args `dst 0 = some (.index dn cs)) (hs : q.signals.contains dn = Bool.true)
    (h : q.resolveSt a args = .ok n) :
    ∃ p m v cell, MemCut.signalCell v = .ok cell ∧
      n = .emitGroup ⟨a, .access .store p m, .store cell⟩ [] (fun _ => .ok q) := by
  unfold resolveSt at h
  simp only [hd, hs, bind, Except.bind, pure, Except.pure, if_true] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  obtain ⟨m, rfl⟩ := lower_st ‹Mem.lower _ .st _ _ _ = some _›
  cases h
  exact ⟨_, m, _, _, ‹_›, rfl⟩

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


/-! ## Store-cut success (#2804 P15)

Sufficient conditions, with the result, for the `T.st` cut on the call shape
`T.st(buf[…], v, dst_pe=k)` of the K23 `DD:66`/`DD:68` stores: the converse direction of
`resolveSt_spec`, split into the steps `resolveSt` takes. -/

theorem subscripts_nil (f : Expr.Frame) : Expr.subscripts f [] = .ok [] := by
  rw [Expr.subscripts]; rfl

open private integer from VeriTile.TileLang.DSL.Expr in
/-- A subscript that names an integer is that point. -/
theorem subscripts_ident {f : Expr.Frame} {x : Name} {i : Int} {xs : List Index}
    {ss : List Expr.Subscript} (hx : f.names.lookup x = some (.integer i))
    (hs : Expr.subscripts f xs = .ok ss) :
    Expr.subscripts f (.atIndex (.ident x) :: xs) = .ok (.point i :: ss) := by
  rw [Expr.subscripts]
  simp [Expr.eval, hx, hs, integer, bind, Except.bind, pure, Except.pure]

/-- A dense two-axis view selects its in-bounds point `[i, j]`. -/
theorem select_dense2 {v : Expr.Region} {N M : Nat} {i j : Int} (ha : v.axes = Expr.denseAxes [N, M])
    (hi0 : 0 ≤ i) (hi : i < N) (hj0 : 0 ≤ j) (hj : j < M) :
    v.select [.point i, .point j] =
      .ok {v with base := {v.base with offset := v.base.offset + i.toNat * M + j.toNat}, axes := []} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at ha
  subst ha
  simp [Expr.Region.select, Expr.denseAxes, hi0, hi, hj0, hj, bind, Except.bind, pure, Except.pure]

/-- One int32 cell of a bound buffer. -/
theorem memCell_eq {q : Cursor} {n : Name} {cs : List Index} {v r : Expr.Region}
    {ss : List Expr.Subscript} (hne : cs ≠ []) (hi : Params.indicesNames cs = [])
    (hl : q.names.lookup n = some (.region v))
    (hs : Expr.subscripts (q.frame (.single default)) cs = .ok ss) (hsel : v.select ss = .ok r)
    (ha : r.axes = []) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false) :
    q.memCell (.index n cs) = .ok r := by
  simp [memCell, hne, hi, hl, hs, hsel, ha, hd, h64, bind, Except.bind, pure, Except.pure]

/-- A peer operand that names an integer. -/
theorem peArg_ident {q : Cursor} {x : Name} {k : Int} (hb : Params.attributeBase x = [])
    (hx : q.names.lookup x = some (.integer k)) : q.peArg (some (.ident x)) = .ok (some k) := by
  simp [peArg, Params.valueNames, hb, Expr.eval, frame, hx, bind, Except.bind, pure, Except.pure]

theorem ranksOf_eq {names : List (Name × Expr.Scalar)} {N : Nat}
    (hl : names.lookup MemCut.ranksName = some (.integer N)) (h0 : 0 < N) :
    MemCut.ranksOf names = .ok N := by
  simp [MemCut.ranksOf, hl, h0]

/-- A peer `k` inside the world size moves a global address of the agent's rank to rank `k`. -/
theorem peer_some_eq {a : Agent} {names : List (Name × Expr.Scalar)} {p : Addr} {k N : Nat}
    (hn : MemCut.ranksOf names = .ok N) (hk : k < N) (hp : p.space = .global a.rankOf) :
    MemCut.peer a names p (some (k : Int)) = .ok {p with space := .global k} := by
  simp [MemCut.peer, hn, hk, hp, bind, Except.bind, pure, Except.pure]

theorem storeCell_integer {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    MemCut.storeCell (.integer i) = .ok (.of .int i) := by
  rw [MemCut.storeCell, if_pos ⟨h0, h1⟩]

/-- The default (`scope="gpu"`, `sem="weak"`) `st` of either pin is one plain store. -/
theorem lower_st_gpu_weak (source : Mem.Source) (a : Agent) (p : Addr) :
    Mem.lower source .st "gpu" "weak" (MemCut.args a p) = some (.lanes [[.access .store p .plain]]) := by
  cases source <;> rfl

/-- **Store-cut success.** `T.st(buf[cs], value, dst_pe=pe)` with defaults otherwise resolves,
when the cell, the peer operand, the peer address, the lexical value and its int32 cell
resolve and `buf` is not a declared signal, to one plain store of that cell by `a` at the
peer address, continuing with the cursor itself. -/
theorem resolveSt_dstPe_eq {q : Cursor} {a : Agent} {n : Name} {cs : List Index}
    {value pe : Value} {r : Expr.Region} {k : Int} {p : Addr} {x : Expr.Scalar}
    {cell : VeriTile.Triton.MemCell}
    (hm : q.memCell (.index n cs) = .ok r) (hk : q.peArg (some pe) = .ok (some k))
    (hp : MemCut.peer a q.names r.base (some k) = .ok p) (hs : q.signals.contains n = Bool.false)
    (hv : Params.valueNames value = []) (hx : Expr.eval (q.frame (.single default)) value = .ok x)
    (hc : MemCut.storeCell x = .ok cell) :
    q.resolveSt a [.pos (.index n cs), .pos value, .keyword `dst_pe pe] =
      .ok (.emitGroup ⟨a, .access .store p .plain, .store cell⟩ [] fun _ => .ok q) := by
  let args : List Argument := [.pos (.index n cs), .pos value, .keyword `dst_pe pe]
  have hb : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ args = Bool.true := rfl
  have h0 : scaleArg? args `dst 0 = some (.index n cs) := rfl
  have h1 : scaleArg? args `value 1 = some value := rfl
  have h2 : scaleArg? args `scope 2 = none := rfl
  have h3 : scaleArg? args `sem 3 = none := rfl
  have h4 : scaleArg? args `na 4 = none := rfl
  have h5 : scaleArg? args `dst_pe 5 = some pe := rfl
  unfold resolveSt
  simp only [args] at hb h0 h1 h2 h3 h4 h5
  simp only [hb, h0, h1, h2, h3, h4, h5, Option.getD_none, MemCut.naLiteral, hv, hm, hk, hp, hs, hx, hc,
    lower_st_gpu_weak, bind, Except.bind, pure, Except.pure, if_true, if_false, Bool.false_eq_true,
    List.isEmpty_nil]

end Cursor
end VeriTile.TileLang.Scale
