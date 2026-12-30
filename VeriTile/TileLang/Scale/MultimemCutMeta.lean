import VeriTile.TileLang.Scale.MultimemCut
import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Metatheorems for the additive `T.multimem_ld_reduce` and `T.multimem_st`
cursor cuts (`VeriTile.TileLang.Scale.MultimemCut`), leaving every existing `VeriTile/` module
and every frozen definition untouched.

- **Agreement with `ScaleArgs.multimemArgs` & `Scale.Mem.lowerMultimem`**
  (`MultimemCut.primArgs_eq_multimemArgs`, `lowerReplicaEvents_eq_multimemArgs_ldReduce`,
  `lowerReplicaEvents_eq_multimemArgs_st`): on any symmetric global cell `p` of `args.rank`
  with `0 < args.numRanks`, `MultimemCut.primArgs` equals `args.multimemArgs p a` and its
  replica events match `Scale.Mem.lowerMultimem`.
- **Non-`ADD` fail-closed refusal** (`MultimemCut.stepLdReduce_nonAdd_error`,
  `Cursor.resolveMultimemLdReduce_nonAdd_error`, `Cursor.resolveMultimemLdReduce_nonAdd_exact`):
  every non-`ADD` `reduce_op` is refused fail-closed.
- **Exact replica addresses (symbolic in `numRanks > 0`)**
  (`Cursor.resolveMultimemLdReduce_replicas`, `Cursor.resolveMultimemSt_replicas`): every rank
  `r < numRanks` is loaded (`T.multimem_ld_reduce`) or stored (`T.multimem_st`) at
  `{ base with space := .global r }` in plain mode.
- **W1 no-`SyncEdge` & `CASGroup`** (`Cursor.resolveMultimemLdReduce_no_syncEdge`,
  `Cursor.resolveMultimemSt_no_syncEdge`): every emitted group is a singleton (`tail = []`,
  satisfying `CASGroup`), issued by `a`, whose event is a `.plain` access forming no `SyncEdge`.
- **Cursor invariants** (`Cursor.resolveMultimemLdReduce_keeps`, `resolveMultimemSt_keeps`,
  `resolveMultimemLdReduce_readFree`, `resolveMultimemSt_readFree`,
  `resolveMultimemLdReduce_scoped`, `resolveMultimemSt_scoped`).
- **`FootprintSound`, Frame, `next_determine`, and Agreement with frozen programs**
  (`Cursor.programWithMultimem_sound_lib`, `Nested.programWithMultimem_sound_lib`,
  `Unroll.programWithMultimem_sound_lib`, `Nested.threadLaunchAtWithMultimem_footprints`,
  `Cursor.programWithMultimem_frame`, `Cursor.nextWithMultimem_determine_lib`,
  `Nested.nextWithMultimem_determine_lib`, `Unroll.nextWithMultimem_determine_lib`,
  `Cursor.programWithMultimem_eq_program`, `Nested.programWithMultimem_eq_program`,
  `Unroll.programWithMultimem_eq_program`).

Zero `sorry`, zero `native_decide`, zero `open private`; every theorem is `#axiomsClean`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

/-! ## Part 1: `ScaleArgs.multimemArgs` & `MultimemCut` Step Metatheorems -/

namespace MultimemCut

/-- `MultimemCut.primArgs` agrees identically with `ScaleArgs.multimemArgs` on every symmetric
global cell of the local rank with positive world size. -/
theorem primArgs_eq_multimemArgs {args : ScaleArgs} {p : Addr} {a : Agent}
    (hpos : 0 < args.numRanks) (hrank : args.rank = a.rankOf)
    (hsp : p.space = .global args.rank) (hsym : args.symmetric p.region = Bool.true) :
    args.multimemArgs p a = .ok (primArgs a p args.numRanks) := by
  unfold ScaleArgs.multimemArgs
  rw [mapAllPeersAddr_spec hpos hsp hsym]
  simp [primArgs, replicaAddrs, hrank]

/-- `lowerReplicaEvents (.ldReduce .add)` emits the exact singleton-lane events produced by
`Scale.Mem.lowerMultimem (.ldReduce .add)` on `args.multimemArgs p a`. -/
theorem lowerReplicaEvents_eq_multimemArgs_ldReduce {args : ScaleArgs} {p : Addr} {a : Agent}
    (hpos : 0 < args.numRanks) (hrank : args.rank = a.rankOf)
    (hsp : p.space = .global args.rank) (hsym : args.symmetric p.region = Bool.true) :
    ∃ pArgs es, args.multimemArgs p a = .ok pArgs ∧
      lowerReplicaEvents (.ldReduce .add) a p args.numRanks = .ok es ∧
      Mem.lowerMultimem (.ldReduce .add) pArgs = some (.lanes (es.map fun e => [e])) := by
  refine ⟨primArgs a p args.numRanks,
    (List.range args.numRanks).map fun r => .access .load { p with space := .global r } .plain,
    primArgs_eq_multimemArgs hpos hrank hsp hsym,
    lowerReplicaEvents_ldReduce_add a p hpos, ?_⟩
  simp [Mem.lowerMultimem_ldReduce_add_eq, primArgs, replicaAddrs, List.map_map, Function.comp_def]

/-- `lowerReplicaEvents .st` emits the exact singleton-lane events produced by
`Scale.Mem.lowerMultimem .st` on `args.multimemArgs p a`. -/
theorem lowerReplicaEvents_eq_multimemArgs_st {args : ScaleArgs} {p : Addr} {a : Agent}
    (hpos : 0 < args.numRanks) (hrank : args.rank = a.rankOf)
    (hsp : p.space = .global args.rank) (hsym : args.symmetric p.region = Bool.true) :
    ∃ pArgs es, args.multimemArgs p a = .ok pArgs ∧
      lowerReplicaEvents .st a p args.numRanks = .ok es ∧
      Mem.lowerMultimem .st pArgs = some (.lanes (es.map fun e => [e])) := by
  refine ⟨primArgs a p args.numRanks,
    (List.range args.numRanks).map fun r => .access .store { p with space := .global r } .plain,
    primArgs_eq_multimemArgs hpos hrank hsp hsym,
    lowerReplicaEvents_st a p hpos, ?_⟩
  simp [Mem.lowerMultimem_st_eq, primArgs, replicaAddrs, List.map_map, Function.comp_def]

private theorem lowerReplicaEvents_zero_err (op : Mem.MultimemOp) (a : Agent) (p : Addr)
    {numRanks : Nat} (hneg : ¬ 0 < numRanks) :
    lowerReplicaEvents op a p numRanks = .error "multimem needs a positive world size" := by
  unfold lowerReplicaEvents
  simp [hneg, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- Every non-`ADD` `reduceOp` causes `stepLdReduce` to return `.error` fail-closed. -/
theorem stepLdReduce_nonAdd_error {α : Type} (a : Agent) (P : LdReducePlan) (j q : Nat)
    (acc : Option Expr.Scalar) (again : Nat → Nat → Option Expr.Scalar → α) (done : α)
    (hop : P.reduceOp ≠ .add) :
    ∃ msg, stepLdReduce a P j q acc again done = .error msg := by
  unfold stepLdReduce
  cases hs : P.srcAddrs[j]? with
  | none => exact ⟨_, rfl⟩
  | some srcAddr =>
    cases hd : P.dstAddrs[j]? with
    | none => exact ⟨_, rfl⟩
    | some dstAddr =>
      by_cases hpos : 0 < P.numRanks
      · refine ⟨"unsupported multimem_ld_reduce reduce_op", ?_⟩
        simp only [lowerReplicaEvents_ldReduce_nonAdd hop a srcAddr hpos, bind, Except.bind]
      · refine ⟨"multimem needs a positive world size", ?_⟩
        simp only [lowerReplicaEvents_zero_err _ a srcAddr hpos, bind, Except.bind]

/-- Complete characterization of any successful `stepLdReduce` emission. -/
theorem stepLdReduce_spec {α : Type} {a : Agent} {P : LdReducePlan} {j q : Nat}
    {acc : Option Expr.Scalar} {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)}
    (h : stepLdReduce a P j q acc again done = .ok n) :
    ∃ srcAddr dstAddr, P.srcAddrs[j]? = some srcAddr ∧ P.dstAddrs[j]? = some dstAddr ∧
      P.reduceOp = .add ∧ 0 < P.numRanks ∧
      ((q < P.numRanks ∧
          n = .emitGroup ⟨a, .access .load { srcAddr with space := .global q } .plain, .noValue⟩ []
            fun
              | [some cell] => do
                let acc' ← accumulateCell P.dtype acc cell
                return again j (q + 1) (some acc')
              | _ => .error "expected a single multimem_ld_reduce load result") ∨
       (q = P.numRanks ∧ ∃ v c, acc = some v ∧ storeCellOf P.dtype v = .ok c ∧
          n = .emitGroup ⟨a, .access .store dstAddr .plain, .store c⟩ [] fun _ =>
            .ok (if j + 1 < P.srcAddrs.length then again (j + 1) 0 none else done))) := by
  unfold stepLdReduce at h
  cases hsrc : P.srcAddrs[j]? with
  | none => simp [hsrc] at h
  | some srcAddr =>
    cases hdst : P.dstAddrs[j]? with
    | none => simp [hsrc, hdst] at h
    | some dstAddr =>
      by_cases hpos : 0 < P.numRanks
      · cases hop : P.reduceOp with
        | min | max | none =>
          have hne : P.reduceOp ≠ .add := by rw [hop]; intro hc; cases hc
          have herr := lowerReplicaEvents_ldReduce_nonAdd hne a srcAddr hpos
          rw [hop] at herr
          simp [hsrc, hdst, hop, herr, bind, Except.bind] at h
        | add =>
          rw [hsrc, hdst, hop] at h
          simp only [lowerReplicaEvents_ldReduce_add a srcAddr hpos,
            bind, Except.bind, pure, Except.pure] at h
          by_cases hq : q < P.numRanks
          · have hget : ((List.range P.numRanks).map fun r =>
                Event.access .load { srcAddr with space := .global r } .plain)[q]? =
                some (.access .load { srcAddr with space := .global q } .plain) := by
              simp [List.getElem?_range hq]
            simp only [hq, ↓reduceIte, hget, Except.ok.injEq] at h
            exact ⟨srcAddr, dstAddr, rfl, rfl, rfl, hpos, .inl ⟨hq, h.symm⟩⟩
          · by_cases heq : q = P.numRanks
            · subst heq
              simp only [Nat.lt_irrefl, ↓reduceIte] at h
              cases hacc : acc with
              | none => simp [hacc] at h
              | some v =>
                cases hc : storeCellOf P.dtype v with
                | error _ => simp [hacc, hc] at h
                | ok c =>
                  simp only [hacc, hc, Except.ok.injEq] at h
                  exact ⟨srcAddr, dstAddr, rfl, rfl, rfl, hpos,
                    .inr ⟨rfl, v, c, rfl, hc, h.symm⟩⟩
            · simp [hq, heq, throw, throwThe, MonadExceptOf.throw] at h
      · simp [hsrc, hdst, lowerReplicaEvents_zero_err _ a srcAddr hpos, bind, Except.bind] at h

/-- Complete characterization of any successful `stepSt` emission. -/
theorem stepSt_spec {α : Type} {a : Agent} {P : StPlan} {j q : Nat}
    {val : Option Expr.Scalar} {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)}
    (h : stepSt a P j q val again done = .ok n) :
    ∃ srcAddr dstAddr, P.srcAddrs[j]? = some srcAddr ∧ P.dstAddrs[j]? = some dstAddr ∧
      0 < P.numRanks ∧
      ((q = 0 ∧
          n = .emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ [] fun
            | [some cell] => do
              let v ← loadStoreCell P.dtype cell
              return again j 1 (some v)
            | _ => .error "expected a single multimem_st load result") ∨
       (0 < q ∧ q ≤ P.numRanks ∧ ∃ v c, val = some v ∧ storeCellOf P.dtype v = .ok c ∧
          n = .emitGroup ⟨a, .access .store { dstAddr with space := .global (q - 1) } .plain,
              .store c⟩ [] fun _ =>
            .ok (if q < P.numRanks then again j (q + 1) (some v)
                 else if j + 1 < P.srcAddrs.length then again (j + 1) 0 none
                 else done))) := by
  unfold stepSt at h
  cases hsrc : P.srcAddrs[j]? with
  | none => simp [hsrc] at h
  | some srcAddr =>
    cases hdst : P.dstAddrs[j]? with
    | none => simp [hsrc, hdst] at h
    | some dstAddr =>
      by_cases hpos : 0 < P.numRanks
      · rw [hsrc, hdst] at h
        simp only [lowerReplicaEvents_st a dstAddr hpos, bind, Except.bind, pure, Except.pure] at h
        by_cases hq0 : q = 0
        · simp only [hq0, ↓reduceIte, Except.ok.injEq] at h
          exact ⟨srcAddr, dstAddr, rfl, rfl, hpos, .inl ⟨hq0, h.symm⟩⟩
        · by_cases hqle : q ≤ P.numRanks
          · have hlt : q - 1 < P.numRanks := by omega
            have hget : ((List.range P.numRanks).map fun r =>
                Event.access .store { dstAddr with space := .global r } .plain)[q - 1]? =
                some (.access .store { dstAddr with space := .global (q - 1) } .plain) := by
              simp [List.getElem?_range hlt]
            simp only [hq0, ↓reduceIte, hqle, hget] at h
            cases hval : val with
            | none => simp [hval] at h
            | some v =>
              cases hc : storeCellOf P.dtype v with
              | error _ => simp [hval, hc] at h
              | ok c =>
                simp only [hval, hc, Except.ok.injEq] at h
                exact ⟨srcAddr, dstAddr, rfl, rfl, hpos,
                  .inr ⟨by omega, hqle, v, c, rfl, hc, h.symm⟩⟩
          · simp [hq0, hqle, throw, throwThe, MonadExceptOf.throw] at h
      · simp [hsrc, hdst, lowerReplicaEvents_zero_err _ a dstAddr hpos, bind, Except.bind] at h

end MultimemCut

/-! ## Part 2: Cursor Cut Metatheorems (`resolveMultimemLdReduce` / `resolveMultimemSt`) -/

namespace Cursor

/-- `T.multimem_ld_reduce` is already a communication site in frozen `Cursor.site`. -/
theorem site_multimemLdReduce (signals : List Name) (args : List Argument) :
    site signals (.invoke `T.multimem_ld_reduce args) = Bool.true := by
  simp [site]

/-- `T.multimem_st` is already a communication site in frozen `Cursor.site`. -/
theorem site_multimemSt (signals : List Name) (args : List Argument) :
    site signals (.invoke `T.multimem_st args) = Bool.true := by
  simp [site]

/-- `resolveCutWithMultimem` dispatches `T.multimem_ld_reduce` directly to `resolveMultimemLdReduce`. -/
theorem resolveCutWithMultimem_ldReduce (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithMultimem (.invoke `T.multimem_ld_reduce args) a layout =
      q.resolveMultimemLdReduce (.invoke `T.multimem_ld_reduce args) a args :=
  rfl

/-- `resolveCutWithMultimem` dispatches `T.multimem_st` directly to `resolveMultimemSt`. -/
theorem resolveCutWithMultimem_st (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithMultimem (.invoke `T.multimem_st args) a layout =
      q.resolveMultimemSt (.invoke `T.multimem_st args) a args :=
  rfl

private theorem ranksOf_pos {names : List (Name × Expr.Scalar)} {n : Nat}
    (h : MemCut.ranksOf names = .ok n) : 0 < n := by
  unfold MemCut.ranksOf at h
  cases hlu : names.lookup MemCut.ranksName with
  | none => simp [hlu] at h
  | some s =>
    cases s with
    | integer k =>
      simp only [hlu] at h
      split at h
      · cases h; omega
      · cases h
    | _ => simp [hlu] at h

/-- Extract the parsed `reduceOp` and validated bounds from an admitted `multimemLdReducePlan`. -/
theorem multimemLdReducePlan_reduceOp {q : Cursor} {a : Agent} {args : List Argument}
    {P : MultimemCut.LdReducePlan} (h : q.multimemLdReducePlan a args = .ok P) :
    MultimemCut.parseReduceOp (MultimemCut.arg? args `reduce_op 2) = .ok P.reduceOp ∧
    0 < P.numRanks ∧ a.rankOf < P.numRanks ∧ P.srcAddrs.length = P.dstAddrs.length ∧
    0 < P.srcAddrs.length := by
  unfold multimemLdReducePlan at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  obtain ⟨reduceOp, hrop, h⟩ := Expr.bind_ok h
  obtain ⟨numRanks, hnr, h⟩ := Expr.bind_ok h
  split at h; swap; · cases h
  rename_i hrankLt
  obtain ⟨src, -, h⟩ := Expr.bind_ok h
  obtain ⟨dst, -, h⟩ := Expr.bind_ok h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  rename_i hext
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  rename_i hne
  cases h
  have hlen : src.addrs.length = dst.addrs.length := by
    have heq : src.extents = dst.extents := beq_iff_eq.mp hext
    simp [Expr.Region.addrs, heq]
  have hne' : 0 < src.addrs.length := by
    cases hxs : src.addrs with
    | nil => simp [hxs] at hne
    | cons _ _ => simp
  exact ⟨hrop, ranksOf_pos hnr, hrankLt, hlen, hne'⟩

/-- Complete decomposition of a successful `resolveMultimemLdReduce`. -/
theorem resolveMultimemLdReduce_spec {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (h : q.resolveMultimemLdReduce s a args = .ok n) :
    ∃ P j qRank, q.multimemDone.multimemLdReducePlan a args = .ok P ∧
      MultimemCut.elemOf q.names = .ok j ∧ MultimemCut.rankOf q.names = .ok qRank ∧
      MultimemCut.stepLdReduce a P j qRank (q.names.lookup MultimemCut.accName)
        (q.multimemNext s) q.multimemDone = .ok n := by
  unfold resolveMultimemLdReduce at h
  obtain ⟨P, hP, h⟩ := Expr.bind_ok h
  obtain ⟨j, hj, h⟩ := Expr.bind_ok h
  obtain ⟨qRank, hq, h⟩ := Expr.bind_ok h
  exact ⟨P, j, qRank, hP, hj, hq, h⟩

/-- Complete decomposition of a successful `resolveMultimemSt`. -/
theorem resolveMultimemSt_spec {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (h : q.resolveMultimemSt s a args = .ok n) :
    ∃ P j qRank, q.multimemDone.multimemStPlan a args = .ok P ∧
      MultimemCut.elemOf q.names = .ok j ∧ MultimemCut.rankOf q.names = .ok qRank ∧
      MultimemCut.stepSt a P j qRank (q.names.lookup MultimemCut.accName)
        (q.multimemNext s) q.multimemDone = .ok n := by
  unfold resolveMultimemSt at h
  obtain ⟨P, hP, h⟩ := Expr.bind_ok h
  obtain ⟨j, hj, h⟩ := Expr.bind_ok h
  obtain ⟨qRank, hq, h⟩ := Expr.bind_ok h
  exact ⟨P, j, qRank, hP, hj, hq, h⟩

/-- **Non-`ADD` fail-closed refusal.** Whenever `reduce_op` parses to any `op ≠ .add` (`MIN`,
`MAX`, `NONE`), `resolveMultimemLdReduce` never succeeds (always returns `.error`). -/
theorem resolveMultimemLdReduce_nonAdd_error {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {op : Mem.MultimemReduceOp}
    (hparse : MultimemCut.parseReduceOp (MultimemCut.arg? args `reduce_op 2) = .ok op)
    (hop : op ≠ .add) :
    ∃ msg, q.resolveMultimemLdReduce s a args = .error msg := by
  cases h : q.resolveMultimemLdReduce s a args with
  | error msg => exact ⟨msg, rfl⟩
  | ok n =>
    obtain ⟨P, j, qRank, hP, -, -, hstep⟩ := resolveMultimemLdReduce_spec h
    obtain ⟨hp', -, -, -, -⟩ := multimemLdReducePlan_reduceOp hP
    rw [hparse] at hp'
    cases hp'
    obtain ⟨-, -, -, -, hadd, -⟩ := MultimemCut.stepLdReduce_spec hstep
    exact absurd hadd hop

/-- **Exact non-`ADD` refusal string** when the plan and element index are valid. -/
theorem resolveMultimemLdReduce_nonAdd_exact {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {P : MultimemCut.LdReducePlan} {j qRank : Nat}
    {srcAddr dstAddr : Addr}
    (hP : q.multimemDone.multimemLdReducePlan a args = .ok P)
    (hj : MultimemCut.elemOf q.names = .ok j)
    (hq : MultimemCut.rankOf q.names = .ok qRank)
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hop : P.reduceOp ≠ .add) :
    q.resolveMultimemLdReduce s a args = .error "unsupported multimem_ld_reduce reduce_op" := by
  have hpos := (multimemLdReducePlan_reduceOp hP).2.1
  unfold resolveMultimemLdReduce
  simp only [hP, hj, hq, bind, Except.bind, MultimemCut.stepLdReduce, hsrc, hdst,
    MultimemCut.lowerReplicaEvents_ldReduce_nonAdd hop a srcAddr hpos]

/-- **Symbolic replica addresses (`T.multimem_ld_reduce`).** For ANY `numRanks > 0` and EVERY
rank `r < numRanks`, at phase `r` of element `j`, `resolveMultimemLdReduce` emits the singleton
W1 plain load at `{ srcAddr with space := .global r }`, matching `MultimemCut.replicaAddrs`. -/
theorem resolveMultimemLdReduce_replicas {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {P : MultimemCut.LdReducePlan} {j r : Nat}
    {srcAddr dstAddr : Addr}
    (hP : q.multimemDone.multimemLdReducePlan a args = .ok P)
    (hop : P.reduceOp = .add)
    (hj : MultimemCut.elemOf q.names = .ok j)
    (hr : MultimemCut.rankOf q.names = .ok r)
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hlt : r < P.numRanks) :
    ∃ k, q.resolveMultimemLdReduce s a args =
        .ok (.emitGroup ⟨a, .access .load { srcAddr with space := .global r } .plain, .noValue⟩ [] k) ∧
      (MultimemCut.replicaAddrs srcAddr P.numRanks)[r]? = some { srcAddr with space := .global r } := by
  have hstep : q.resolveMultimemLdReduce s a args =
      .ok (.emitGroup ⟨a, .access .load { srcAddr with space := .global r } .plain, .noValue⟩ []
        fun
          | [some cell] => do
            let acc' ← MultimemCut.accumulateCell P.dtype (q.names.lookup MultimemCut.accName) cell
            return q.multimemNext s j (r + 1) (some acc')
          | _ => .error "expected a single multimem_ld_reduce load result") := by
    unfold resolveMultimemLdReduce
    simp only [hP, hj, hr, bind, Except.bind,
      MultimemCut.stepLdReduce_load hsrc hdst hop hlt]
    rfl
  exact ⟨_, hstep, by simp [MultimemCut.replicaAddrs, List.getElem?_range hlt]⟩

/-- **Symbolic replica addresses (`T.multimem_st`).** For ANY `numRanks > 0` and EVERY rank
`r < numRanks`, at phase `r + 1` of element `j`, `resolveMultimemSt` emits the singleton W1
plain store of `c` at `{ dstAddr with space := .global r }`, matching `MultimemCut.replicaAddrs`. -/
theorem resolveMultimemSt_replicas {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {P : MultimemCut.StPlan} {j r : Nat}
    {srcAddr dstAddr : Addr} {v : Expr.Scalar} {c : MemCell}
    (hP : q.multimemDone.multimemStPlan a args = .ok P)
    (hj : MultimemCut.elemOf q.names = .ok j)
    (hr : MultimemCut.rankOf q.names = .ok (r + 1))
    (hv : q.names.lookup MultimemCut.accName = some v)
    (hc : MultimemCut.storeCellOf P.dtype v = .ok c)
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hlt : r < P.numRanks) :
    ∃ k, q.resolveMultimemSt s a args =
        .ok (.emitGroup ⟨a, .access .store { dstAddr with space := .global r } .plain, .store c⟩ [] k) ∧
      (MultimemCut.replicaAddrs dstAddr P.numRanks)[r]? = some { dstAddr with space := .global r } := by
  have hstep : q.resolveMultimemSt s a args =
      .ok (.emitGroup ⟨a, .access .store { dstAddr with space := .global r } .plain, .store c⟩ []
        fun _ => .ok (if r + 1 < P.numRanks then q.multimemNext s j (r + 2) (some v)
                      else if j + 1 < P.srcAddrs.length then q.multimemNext s (j + 1) 0 none
                      else q.multimemDone)) := by
    unfold resolveMultimemSt
    simp only [hP, hj, hr, hv, bind, Except.bind,
      MultimemCut.stepSt_store hsrc hdst hlt hc]
  exact ⟨_, hstep, by simp [MultimemCut.replicaAddrs, List.getElem?_range hlt]⟩

private theorem plain_access_no_syncEdge (kind : AccessKind) (p qAddr : Addr)
    (reach : ShmemReach) (a : Agent) (other : Agent × Event) :
    ¬ SyncEdge reach qAddr (a, .access kind p .plain) other ∧
    ¬ SyncEdge reach qAddr other (a, .access kind p .plain) := by
  constructor
  · cases kind with
    | load =>
      rintro ⟨_, _, _, hr, _, _⟩
      simp [Event.releaseOf?, AccessKind.writes] at hr
    | store | update =>
      exact not_syncEdge_of_plain (c := .word p) (.inl rfl)
  · cases kind with
    | store =>
      rintro ⟨_, _, _, _, ha, _⟩
      simp [Event.acquireOf?, AccessKind.reads] at ha
    | load | update =>
      exact not_syncEdge_of_plain (c := .word p) (.inr rfl)

/-- **W1 no-`SyncEdge` & `CASGroup` (`T.multimem_ld_reduce`).** Every emission of
`resolveMultimemLdReduce` is a singleton plain access by `a` that neither starts nor ends any
`SyncEdge`. -/
theorem resolveMultimemLdReduce_no_syncEdge {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → Except String Cursor}
    (hres : q.resolveMultimemLdReduce s a args = .ok (.emitGroup h t k)) :
    h.actor = a ∧ t = [] ∧ CASGroup h t ∧
      (∃ kind p, h.event = .access kind p .plain) ∧
      ∀ reach qAddr other,
        ¬ SyncEdge reach qAddr (h.actor, h.event) other ∧
        ¬ SyncEdge reach qAddr other (h.actor, h.event) := by
  obtain ⟨P, j, qRank, -, -, -, hstep⟩ := resolveMultimemLdReduce_spec hres
  obtain ⟨srcAddr, dstAddr, -, -, -, -, hcases⟩ := MultimemCut.stepLdReduce_spec hstep
  rcases hcases with ⟨-, heq⟩ | ⟨-, v, c, -, -, heq⟩
  · cases heq
    exact ⟨rfl, rfl, .inl rfl, ⟨.load, _, rfl⟩,
      fun reach qAddr other => plain_access_no_syncEdge .load _ qAddr reach a other⟩
  · cases heq
    exact ⟨rfl, rfl, .inl rfl, ⟨.store, _, rfl⟩,
      fun reach qAddr other => plain_access_no_syncEdge .store _ qAddr reach a other⟩

/-- **W1 no-`SyncEdge` & `CASGroup` (`T.multimem_st`).** Every emission of `resolveMultimemSt`
is a singleton plain access by `a` that neither starts nor ends any `SyncEdge`. -/
theorem resolveMultimemSt_no_syncEdge {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → Except String Cursor}
    (hres : q.resolveMultimemSt s a args = .ok (.emitGroup h t k)) :
    h.actor = a ∧ t = [] ∧ CASGroup h t ∧
      (∃ kind p, h.event = .access kind p .plain) ∧
      ∀ reach qAddr other,
        ¬ SyncEdge reach qAddr (h.actor, h.event) other ∧
        ¬ SyncEdge reach qAddr other (h.actor, h.event) := by
  obtain ⟨P, j, qRank, -, -, -, hstep⟩ := resolveMultimemSt_spec hres
  obtain ⟨srcAddr, dstAddr, -, -, -, hcases⟩ := MultimemCut.stepSt_spec hstep
  rcases hcases with ⟨-, heq⟩ | ⟨-, -, v, c, -, -, heq⟩
  · cases heq
    exact ⟨rfl, rfl, .inl rfl, ⟨.load, _, rfl⟩,
      fun reach qAddr other => plain_access_no_syncEdge .load _ qAddr reach a other⟩
  · cases heq
    exact ⟨rfl, rfl, .inl rfl, ⟨.store, _, rfl⟩,
      fun reach qAddr other => plain_access_no_syncEdge .store _ qAddr reach a other⟩

/-! ## Part 3: `KeepsSignals`, `ReadFree`, and `Scoped` -/

private theorem stepLdReduce_conts {α : Type} {a : Agent} {P : MultimemCut.LdReducePlan}
    {j q : Nat} {acc : Option Expr.Scalar} {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : MultimemCut.stepLdReduce a P j q acc again done = .ok n) :
    Conts (fun x => (∃ j' q' v, x = again j' q' v) ∨ x = done) n := by
  obtain ⟨_, _, -, -, -, -, ⟨-, rfl⟩ | ⟨-, _, _, -, -, rfl⟩⟩ := MultimemCut.stepLdReduce_spec h
  · intro vs x hx
    match vs, hx with
    | [some cell], hx =>
      obtain ⟨acc', -, hx⟩ := Expr.bind_ok hx
      cases hx
      exact .inl ⟨j, q + 1, some acc', rfl⟩
  · intro vs x hx
    cases hx
    split
    · exact .inl ⟨j + 1, 0, none, rfl⟩
    · exact .inr rfl

private theorem stepSt_conts {α : Type} {a : Agent} {P : MultimemCut.StPlan}
    {j q : Nat} {val : Option Expr.Scalar} {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : MultimemCut.stepSt a P j q val again done = .ok n) :
    Conts (fun x => (∃ j' q' v, x = again j' q' v) ∨ x = done) n := by
  obtain ⟨_, _, -, -, -, ⟨-, rfl⟩ | ⟨-, -, _, _, -, -, rfl⟩⟩ := MultimemCut.stepSt_spec h
  · intro vs x hx
    match vs, hx with
    | [some cell], hx =>
      obtain ⟨v, -, hx⟩ := Expr.bind_ok hx
      cases hx
      exact .inl ⟨j, 1, some v, rfl⟩
  · intro vs x hx
    cases hx
    split
    · exact .inl ⟨j, q + 1, _, rfl⟩
    · split
      · exact .inl ⟨j + 1, 0, none, rfl⟩
      · exact .inr rfl

/-- **KeepsSignals (`T.multimem_ld_reduce`).** -/
theorem resolveMultimemLdReduce_keeps {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (h : q.resolveMultimemLdReduce s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ MultimemCut.clear q'.names = MultimemCut.clear q.names) n := by
  obtain ⟨_, _, _, -, -, -, hstep⟩ := resolveMultimemLdReduce_spec h
  have hc := stepLdReduce_conts hstep
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨j', q', v, rfl⟩ | rfl
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [multimemNext, MultimemCut.clear_bindState, MultimemCut.clear_clear]⟩
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [multimemDone, MultimemCut.clear_clear]⟩

/-- **KeepsSignals (`T.multimem_st`).** -/
theorem resolveMultimemSt_keeps {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (h : q.resolveMultimemSt s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ MultimemCut.clear q'.names = MultimemCut.clear q.names) n := by
  obtain ⟨_, _, _, -, -, -, hstep⟩ := resolveMultimemSt_spec h
  have hc := stepSt_conts hstep
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨j', q', v, rfl⟩ | rfl
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [multimemNext, MultimemCut.clear_bindState, MultimemCut.clear_clear]⟩
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [multimemDone, MultimemCut.clear_clear]⟩

/-- **ReadFree (`T.multimem_ld_reduce`).** -/
theorem resolveMultimemLdReduce_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo))
    (h : q.resolveMultimemLdReduce s a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨_, _, _, -, -, -, hstep⟩ := resolveMultimemLdReduce_spec h
  have hc := stepLdReduce_conts hstep
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨_, _, _, rfl⟩ | rfl
    · exact hrf
    · exact hrf.tail

/-- **ReadFree (`T.multimem_st`).** -/
theorem resolveMultimemSt_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo))
    (h : q.resolveMultimemSt s a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨_, _, _, -, -, -, hstep⟩ := resolveMultimemSt_spec h
  have hc := stepSt_conts hstep
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨_, _, _, rfl⟩ | rfl
    · exact hrf
    · exact hrf.tail

private theorem clear_scoped {a : Agent} {names : List (Name × Expr.Scalar)}
    (hs : Expr.Scoped a names) : Expr.Scoped a (MultimemCut.clear names) :=
  fun n r hm => hs n r (List.mem_filter.mp hm).1

private theorem bindState_scoped {a : Agent} {names : List (Name × Expr.Scalar)}
    {j q : Nat} {v : Option Expr.Scalar}
    (hv : ∀ r, v ≠ some (.region r)) (hs : Expr.Scoped a names) :
    Expr.Scoped a (MultimemCut.bindState j q v names) := by
  intro n r hm
  cases v with
  | none =>
    simp only [MultimemCut.bindState, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false,
      false_or] at hm
    exact hs n r hm
  | some w =>
    simp only [MultimemCut.bindState, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false,
      false_or] at hm
    rcases hm with ⟨-, hwr⟩ | hm
    · exact False.elim (hv r (congrArg some hwr.symm))
    · exact hs n r hm

private theorem readReduceCell_ne_region {d : VeriTile.Triton.TileDType} {cell : MemCell}
    {v : Expr.Scalar} (h : MultimemCut.readReduceCell d cell = .ok v) (r : Expr.Region) :
    v ≠ .region r := by
  unfold MultimemCut.readReduceCell at h
  cases d with
  | int =>
    cases hread : cell.readAs .int with
    | none => simp [hread] at h
    | some i =>
      simp only [hread] at h
      split at h
      · cases h; intro hr; cases hr
      · cases h
  | real | fp32 | fp16 | bf16 =>
    simp only [MultimemCut.floatOfTile] at h
    split at h
    · cases h; intro hr; cases hr
    · cases h
  | f8e4 | f8e5 | nat | bool | ptr | blockPtr =>
    simp [MultimemCut.floatOfTile] at h

private theorem accumulateCell_ne_region {d : VeriTile.Triton.TileDType}
    {acc : Option Expr.Scalar} {cell : MemCell} {v : Expr.Scalar}
    (h : MultimemCut.accumulateCell d acc cell = .ok v) (r : Expr.Region) :
    v ≠ .region r := by
  unfold MultimemCut.accumulateCell at h
  obtain ⟨cur, hcur, h⟩ := Expr.bind_ok h
  cases acc with
  | none =>
    cases h
    exact readReduceCell_ne_region hcur r
  | some prev =>
    dsimp only at h
    split at h
    · split at h
      · cases h; intro hr; cases hr
      · cases h
    · split at h
      · cases h; intro hr; cases hr
      · cases h
    · cases h

private theorem loadStoreCell_ne_region {d : VeriTile.Triton.TileDType} {cell : MemCell}
    {v : Expr.Scalar} (h : MultimemCut.loadStoreCell d cell = .ok v) (r : Expr.Region) :
    v ≠ .region r := by
  unfold MultimemCut.loadStoreCell at h
  split at h
  · cases hsc : PutCut.toScalar cell with
    | none => simp [hsc] at h
    | some w =>
      simp only [hsc, Except.ok.injEq] at h
      subst h
      obtain ⟨dt, x⟩ := cell
      cases dt <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at hsc <;>
        subst hsc <;> intro hr <;> cases hr
  · cases h

private theorem storeCellOf_ne_region {d : VeriTile.Triton.TileDType} {v : Expr.Scalar}
    {c : MemCell} (h : MultimemCut.storeCellOf d v = .ok c) (r : Expr.Region) :
    v ≠ .region r := by
  intro hr
  subst hr
  simp [MultimemCut.storeCellOf, PutCut.ofScalar] at h

/-- **Scoped (`T.multimem_ld_reduce`).** Every continuation cursor preserves `Expr.Scoped a`. -/
theorem resolveMultimemLdReduce_scoped {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.resolveMultimemLdReduce s a args = .ok n) :
    Conts (fun q' => Expr.Scoped a q'.names) n := by
  obtain ⟨P, j, qRank, -, -, -, hstep⟩ := resolveMultimemLdReduce_spec h
  obtain ⟨_, _, -, -, -, -, ⟨-, rfl⟩ | ⟨-, v, c, -, hc, rfl⟩⟩ := MultimemCut.stepLdReduce_spec hstep
  · intro vs q' hq
    match vs, hq with
    | [some cell], hq =>
      obtain ⟨acc', hacc', hq⟩ := Expr.bind_ok hq
      cases hq
      exact bindState_scoped (fun r hr => accumulateCell_ne_region hacc' r (Option.some.inj hr))
        (clear_scoped hs)
  · intro vs q' hq
    cases hq
    split
    · exact bindState_scoped (v := none) (fun _ hr => nomatch hr) (clear_scoped hs)
    · exact clear_scoped hs

/-- **Scoped (`T.multimem_st`).** Every continuation cursor preserves `Expr.Scoped a`. -/
theorem resolveMultimemSt_scoped {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.resolveMultimemSt s a args = .ok n) :
    Conts (fun q' => Expr.Scoped a q'.names) n := by
  obtain ⟨P, j, qRank, -, -, -, hstep⟩ := resolveMultimemSt_spec h
  obtain ⟨_, _, -, -, -, ⟨-, rfl⟩ | ⟨-, -, v, c, -, hc, rfl⟩⟩ := MultimemCut.stepSt_spec hstep
  · intro vs q' hq
    match vs, hq with
    | [some cell], hq =>
      obtain ⟨v, hv, hq⟩ := Expr.bind_ok hq
      cases hq
      exact bindState_scoped (fun r hr => loadStoreCell_ne_region hv r (Option.some.inj hr))
        (clear_scoped hs)
  · intro vs q' hq
    cases hq
    split
    · exact bindState_scoped (fun r hr => storeCellOf_ne_region hc r (Option.some.inj hr))
        (clear_scoped hs)
    · split
      · exact bindState_scoped (v := none) (fun _ hr => nomatch hr) (clear_scoped hs)
      · exact clear_scoped hs

/-! ## Part 4: `FootprintSound`, Frame, and `next_determine` -/

theorem programWithMultimem_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMultimem ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithMultimem hk ha layout pc hs

/-- **`next_determine` (`Cursor.programWithMultimem`).** When two memories agree on the segment's
read footprint and agent-local state, `programWithMultimem.next` returns the exact same cut. -/
theorem nextWithMultimem_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame}
    (hag : DistState.AgreesOn (((programWithMultimem ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (p.checkedEffectWithMultimem ctx layout lib).run (p.frame σ) = .ok f) :
    (programWithMultimem ctx layout lib).next (.ok p) τ =
      (programWithMultimem ctx layout lib).next (.ok p) σ := by
  have hse := p.checkedEffectWith_sound_lib Cursor.resolveCutWithMultimem hk ha layout
  obtain ⟨-, -, hd⟩ := hse.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -, -⟩ := hd f h
  obtain ⟨x, hx, h1⟩ := Expr.bind_ok h
  obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
  have hxf : x = f := Except.ok.inj h2
  subst hxf
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'f : x' = { x with memory := υ } := Except.ok.inj h2'
  subst hx'f
  have hx'τ : (p.effect ctx lib).run (p.frame τ) = .ok { x with memory := υ } := hx'
  show ((p.effect ctx lib).run (p.frame τ) >>= p.cutAfterWithMultimem ctx layout).toOption.getD .finish =
    ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfterWithMultimem ctx layout).toOption.getD .finish
  rw [hx'τ, hx]
  show (p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout { x with memory := υ }).toOption.getD .finish =
    (p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout x).toOption.getD .finish
  rw [cutAfterWith_memory]

/-- **Frame + Determinism (`Cursor.programWithMultimem`).** A successful segment of
`Cursor.programWithMultimem` changes no cell outside its write footprint, computes identical
footprints and post-segment written/local state on any state agreeing on its read footprint and
local state, and yields the exact same next cut. -/
theorem programWithMultimem_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hscoped : Expr.Scoped ctx.agent p.names) {σ σ' τ : DistState}
    (hrun : ((programWithMultimem ctx layout lib).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn (((programWithMultimem ctx layout lib).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ q, q ∉ ((programWithMultimem ctx layout lib).segment (.ok p)).writes σ →
        τ.cell q = σ.cell q) ∧
      ((programWithMultimem ctx layout lib).segment (.ok p)).reads σ' =
        ((programWithMultimem ctx layout lib).segment (.ok p)).reads σ ∧
      ((programWithMultimem ctx layout lib).segment (.ok p)).writes σ' =
        ((programWithMultimem ctx layout lib).segment (.ok p)).writes σ ∧
      (∃ τ', ((programWithMultimem ctx layout lib).segment (.ok p)).run σ' = some τ' ∧
        DistState.AgreesOn (((programWithMultimem ctx layout lib).segment (.ok p)).writes σ) τ τ' ∧
        DistState.SameLocal ctx.agent τ τ') ∧
      (programWithMultimem ctx layout lib).next (.ok p) σ' =
        (programWithMultimem ctx layout lib).next (.ok p) σ := by
  have hfs := programWithMultimem_sound_lib hk ha layout (.ok p) (fun _ h => by cases h; exact hscoped)
  obtain ⟨hreads, hwrites, hdet⟩ := hfs.reads_determine σ σ' hag hl
  obtain ⟨τ', hrun', hagW, hlW⟩ := hdet τ hrun
  have hchk : ∃ f, (p.checkedEffectWithMultimem ctx layout lib).run (p.frame σ) = .ok f := by
    change ((p.checkedEffectWithMultimem ctx layout lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at hrun
    cases hc : (p.checkedEffectWithMultimem ctx layout lib).run (p.frame σ) with
    | error _ => rw [hc] at hrun; cases hrun
    | ok f => exact ⟨f, rfl⟩
  obtain ⟨f, hf⟩ := hchk
  refine ⟨fun q hq => hfs.frame σ τ hrun q hq, hreads, hwrites, ⟨τ', hrun', hagW, hlW⟩,
    nextWithMultimem_determine_lib hk ha hag hl hf⟩

end Cursor

namespace Nested

theorem programWithMultimem_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMultimem ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithMultimem hk ha layout pc hs

theorem nextWithMultimem_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithMultimem ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithMultimem ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithMultimem ctx layout lib).next (.ok p) τ =
      (programWithMultimem ctx layout lib).next (.ok p) σ :=
  nextWith_determine_lib Cursor.resolveCutWithMultimem hk ha hag hl h

theorem threadLaunchAtWithMultimem_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithMultimem plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  threadLaunchAtWith_footprints Cursor.resolveCutWithMultimem actor pc hs

end Nested

namespace Unroll

theorem programWithMultimem_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMultimem ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithMultimem hk ha layout pc hs

theorem nextWithMultimem_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithMultimem ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithMultimem ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithMultimem ctx layout lib).next (.ok p) τ =
      (programWithMultimem ctx layout lib).next (.ok p) σ :=
  nextWith_determine_lib Cursor.resolveCutWithMultimem hk ha hag hl h

end Unroll

/-! ## Part 5: Agreement with Frozen `Cursor.program`, `Nested.program`, and `Unroll.program` -/

namespace MultimemCut

mutual
/-- Syntactic predicate: statement `s` contains no `T.multimem_ld_reduce` or `T.multimem_st`
call at any nesting depth. -/
def noMultimemStmt : Statement → Prop
  | .invoke fn _ => fn ≠ `T.multimem_ld_reduce ∧ fn ≠ `T.multimem_st
  | .branch _ yes no => noMultimemList yes ∧ noMultimemList no
  | .loop _ _ _ body => noMultimemList body
  | .whileLoop _ body => noMultimemList body
  | .role _ body => noMultimemList body
  | .kernel _ _ body => noMultimemList body
  | _ => True

/-- Syntactic predicate: statement list `ss` contains no `T.multimem_ld_reduce` or
`T.multimem_st` call at any nesting depth. -/
def noMultimemList : List Statement → Prop
  | [] => True
  | s :: ss => noMultimemStmt s ∧ noMultimemList ss
end

theorem noMultimemList_append {xs ys : List Statement}
    (hx : noMultimemList xs) (hy : noMultimemList ys) :
    noMultimemList (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons _ _ ih => exact ⟨hx.1, ih hx.2⟩

theorem noMultimemList_dropWhile (pred : Statement → Bool) {xs : List Statement}
    (hx : noMultimemList xs) : noMultimemList (xs.dropWhile pred) := by
  induction xs with
  | nil => trivial
  | cons x xs ih =>
    cases h : pred x
    · simp [List.dropWhile, h]; exact hx
    · simp [List.dropWhile, h]; exact ih hx.2

theorem resolveCutWithMultimem_eq_of_noMultimem (q : Cursor) {s : Statement} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (hs : noMultimemStmt s) :
    q.resolveCutWithMultimem s a layout = q.resolveCut s a layout := by
  apply Cursor.resolveCutWithMultimem_other
  · intro args heq; subst heq; exact hs.1 rfl
  · intro args heq; subst heq; exact hs.2 rfl

end MultimemCut

namespace Cursor

/-- When `p.todo` contains no multimem call, `cutAfterWithMultimem` agrees with frozen
`Cursor.cutAfter`. -/
theorem cutAfterWithMultimem_eq_cutAfter (ctx : Worker) {p : Cursor}
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (hno : MultimemCut.noMultimemList p.todo) :
    p.cutAfterWithMultimem ctx layout f = p.cutAfter ctx layout f := by
  unfold cutAfterWithMultimem cutAfterWith cutAfter
  cases hterm : p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    have hrest : MultimemCut.noMultimemList p.rest :=
      MultimemCut.noMultimemList_dropWhile _ hno
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      rw [hr] at hrest
      exact MultimemCut.resolveCutWithMultimem_eq_of_noMultimem _ _ layout hrest.1

/-- When `p.todo` contains no multimem call, `Cursor.programWithMultimem` agrees identically
with frozen `Cursor.program` on both `segment` and `next`. -/
theorem programWithMultimem_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hno : MultimemCut.noMultimemList p.todo) :
    (programWithMultimem ctx layout lib).segment (.ok p) =
        (Cursor.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithMultimem ctx layout lib).next (.ok p) σ =
        (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout = p.cutAfter ctx layout :=
    funext fun f => cutAfterWithMultimem_eq_cutAfter ctx layout f hno
  refine ⟨?_, fun σ => ?_⟩
  · show (p.checkedEffectWithMultimem ctx layout lib).segment ctx (p.frame (.single default)) =
      (p.checkedEffect ctx layout lib).segment ctx (p.frame (.single default))
    simp only [checkedEffectWithMultimem, checkedEffectWith, checkedEffect]
    rw [hcut]
  · show ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout).toOption.getD .finish =
      ((p.after ctx σ lib) >>= p.cutAfter ctx layout).toOption.getD .finish
    simp only [after]
    rw [hcut]

end Cursor

namespace Nested

private theorem checkWithMultimem_eq_check (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : MultimemCut.noMultimemList r) :
    checkWith Cursor.resolveCutWithMultimem ctx layout p r =
      checkWith Cursor.resolveCut ctx layout p r := by
  funext f
  unfold checkWith
  change (fun _ => ()) <$> (resume p r).cutAfterWithMultimem ctx layout f =
    (fun _ => ()) <$> (resume p r).cutAfter ctx layout f
  rw [Cursor.cutAfterWithMultimem_eq_cutAfter ctx layout f hr]

private theorem walkL_congr (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, MultimemCut.noMultimemList r → chk₁ r = chk₂ r) :
    ∀ l after K,
      MultimemCut.noMultimemList l → MultimemCut.noMultimemList after →
      walkL ctx signals chk₁ l after K lib = walkL ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hafter
  cases l with
  | nil => rfl
  | cons s ss =>
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hl.2 hafter
    show walkS ctx signals chk₁ s (ss ++ after) (walkL ctx signals chk₁ ss after K lib) lib =
      walkS ctx signals chk₂ s (ss ++ after) (walkL ctx signals chk₂ ss after K lib) lib
    rw [hss]
    have hfull : MultimemCut.noMultimemList (s :: (ss ++ after)) :=
      ⟨hl.1, MultimemCut.noMultimemList_append hl.2 hafter⟩
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · rw [hchk _ hfull]
      · split
        · have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have h1 := hl.1
          have hwalkY := ih _ hy yes rfl (ss ++ after) (walkL ctx signals chk₂ ss after K lib)
            h1.1 (MultimemCut.noMultimemList_append hl.2 hafter)
          have hwalkN := ih _ hno no rfl (ss ++ after) (walkL ctx signals chk₂ ss after K lib)
            h1.2 (MultimemCut.noMultimemList_append hl.2 hafter)
          congr 1
          funext v
          cases v with
          | boolean b =>
            cases b
            · exact hwalkN
            · exact hwalkY
          | _ => rfl
        · rfl
    | _ =>
      simp only [walkS, plain]
      split
      · rw [hchk _ hfull]
      · rfl

/-- When `p.todo` contains no multimem call, `Nested.walkWithMultimem` equals frozen
`Nested.walk`. -/
theorem walkWithMultimem_eq_walk (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hno : MultimemCut.noMultimemList p.todo) :
    walkWithMultimem ctx layout p lib = Nested.walk ctx layout p lib := by
  have hchk : ∀ r, MultimemCut.noMultimemList r →
      checkWith Cursor.resolveCutWithMultimem ctx layout p r =
        checkWith Cursor.resolveCut ctx layout p r :=
    fun r hr => checkWithMultimem_eq_check ctx layout p hr
  unfold walkWithMultimem walkWith Nested.walk
  split
  · rw [hchk [] trivial]
    exact congrArg (Walk.seq (LocalWord.writeback ctx p.pending))
      (walkL_congr ctx p.signals _ _ lib hchk p.todo [] _ hno trivial)
  · unfold flatWith Nested.flat
    have hcut : p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout = p.cutAfter ctx layout :=
      funext fun f => Cursor.cutAfterWithMultimem_eq_cutAfter ctx layout f hno
    simp only [Cursor.checkedEffectWith, Cursor.checkedEffect, hcut]

private theorem walk_run_noMultimem (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K,
      MultimemCut.noMultimemList l → MultimemCut.noMultimemList after →
      (∀ f g r, K.run f = .ok (g, r) → MultimemCut.noMultimemList r) →
      ∀ f g r, (walkL ctx signals chk l after K lib).run f = .ok (g, r) →
        MultimemCut.noMultimemList r := by
  intro l after K hl hafter hK
  have hrec := walkL_rec_lib ctx signals chk lib
    (fun W rest => MultimemCut.noMultimemList rest →
      ∀ f g r, W.run f = .ok (g, r) → MultimemCut.noMultimemList r)
    (fun s a _ hno f g r h => by
      obtain ⟨_, _, h2⟩ := Walk.map_ok h
      have : r = s :: a := (Prod.mk.inj h2).2.symm
      subst this; exact hno)
    (fun _ _ _ _ _ _ h => by cases h)
    (fun _ _ _ ih hno f g r h => by
      obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
      exact ih hno.2 g₁ g r h)
    (fun c yes no a _ k hb hv ih hno f g r h => by
      obtain ⟨v, -, h⟩ := Expr.bind_ok h
      cases v with
      | boolean b =>
        rw [hb] at h
        cases b with
        | «false» => exact ih Bool.false (MultimemCut.noMultimemList_append hno.1.2 hno.2) f g r h
        | «true» => exact ih Bool.true (MultimemCut.noMultimemList_append hno.1.1 hno.2) f g r h
      | _ =>
        rw [hv _ (fun b hc => by cases hc)] at h; cases h)
    l after K (fun _ => hK)
  exact hrec (MultimemCut.noMultimemList_append hl hafter)

/-- When `p.todo` contains no multimem call, `Nested.programWithMultimem` agrees identically
with frozen `Nested.program` on both `segment` and `next`. -/
theorem programWithMultimem_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hno : MultimemCut.noMultimemList p.todo) :
    (programWithMultimem ctx layout lib).segment (.ok p) =
        (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithMultimem ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  have hw := walkWithMultimem_eq_walk ctx layout p lib hno
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithMultimem ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Nested.walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hw]
  · show ((walkWithMultimem ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithMultimem ctx layout fr.1).toOption.getD .finish =
      ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
    rw [hw]
    cases hrun : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | error _ => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hr : MultimemCut.noMultimemList r := by
        unfold Nested.walk at hrun
        split at hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walk_run_noMultimem ctx p.signals _ lib p.todo [] _ hno trivial
            (fun f g r h => by
              obtain ⟨_, _, h2⟩ := Walk.map_ok h
              have : r = [] := (Prod.mk.inj h2).2.symm
              subst this; trivial)
            g₁ g r hrun
        · obtain ⟨_, -, h2⟩ := Walk.map_ok hrun
          have : r = p.rest := (Prod.mk.inj h2).2.symm
          subst this
          exact MultimemCut.noMultimemList_dropWhile _ hno
      show ((resume p r).cutAfterWithMultimem ctx layout g).toOption.getD .finish =
        ((resume p r).cutAfter ctx layout g).toOption.getD .finish
      rw [Cursor.cutAfterWithMultimem_eq_cutAfter ctx layout g hr]

end Nested

namespace Unroll

private theorem sizeOf_append_right_mm {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem noMultimemList_append_right {xs ys : List Statement}
    (h : MultimemCut.noMultimemList (xs ++ ys)) : MultimemCut.noMultimemList ys := by
  induction xs with
  | nil => exact h
  | cons _ _ ih => exact ih h.2

private theorem replayable_noMultimem {s : Statement} (h : replayable s = Bool.true) :
    MultimemCut.noMultimemStmt s := by
  cases s <;> first | trivial | simp [replayable] at h

private theorem all_replayable_noMultimem {xs : List Statement}
    (h : xs.all replayable = Bool.true) : MultimemCut.noMultimemList xs := by
  induction xs with
  | nil => trivial
  | cons x xs ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    exact ⟨replayable_noMultimem h.1, ih h.2⟩

private theorem units_noMultimem (i : Name) {B : List Statement}
    (hB : MultimemCut.noMultimemList B) (vs : List Nat) :
    MultimemCut.noMultimemList (units i B vs) := by
  induction vs with
  | nil => trivial
  | cons _ _ ih => exact ⟨hB, ih⟩

/-- When `p.todo` contains no multimem call, `Unroll.cutInWithMultimem` equals frozen
`Unroll.cutIn`. -/
theorem cutInWithMultimem_eq_cutIn (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (hno : MultimemCut.noMultimemList p.todo) :
    cutInWithMultimem ctx layout p f = Unroll.cutIn ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  unfold cutInWithMultimem
  rw [cutInWith, Unroll.cutIn]
  cases hterm : p.terminal with
  | some _ =>
    exact Cursor.cutAfterWithMultimem_eq_cutAfter ctx layout f hno
  | none =>
    cases htodo : p.todo with
    | nil =>
      exact Cursor.cutAfterWithMultimem_eq_cutAfter ctx layout f hno
    | cons s ss =>
      rw [htodo] at hno
      dsimp only
      cases hu : unitHead? p.signals s with
      | none =>
        exact Cursor.cutAfterWithMultimem_eq_cutAfter ctx layout f (by rw [htodo]; exact hno)
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hts : MultimemCut.noMultimemList (t :: S) := by
          have hs' : MultimemCut.noMultimemStmt (unit i v (Rb ++ t :: S)) := by
            rw [← hspec.1]; exact hno.1
          exact noMultimemList_append_right hs'
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_mm Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hrec : cutInWith Cursor.resolveCutWithMultimem ctx layout
                  (Cursor.start g (t :: S) p.signals) g =
                  Unroll.cutIn ctx layout (Cursor.start g (t :: S) p.signals) g :=
                ih _ hlt (Cursor.start g (t :: S) p.signals) g hts rfl
              rw [hrec]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              rw [MultimemCut.resolveCutWithMultimem_eq_of_noMultimem _ _ layout hts.1]

private theorem checkWithMultimem_eq_check (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : MultimemCut.noMultimemList r) :
    checkWith Cursor.resolveCutWithMultimem ctx layout p r =
      Unroll.check ctx layout p r := by
  funext f
  unfold checkWith Unroll.check
  rw [show cutInWith Cursor.resolveCutWithMultimem ctx layout (Nested.resume p r) f =
      Unroll.cutIn ctx layout (Nested.resume p r) f from
    cutInWithMultimem_eq_cutIn ctx layout (Nested.resume p r) f hr]

private theorem walk_ext_unroll {W₁ W₂ : Walk}
    (hrun : ∀ f, W₁.run f = W₂.run f)
    (hreads : ∀ f, W₁.reads f = W₂.reads f)
    (hwrites : ∀ f, W₁.writes f = W₂.writes f) : W₁ = W₂ := by
  cases W₁; cases W₂; congr 1 <;> funext f
  · exact hrun f
  · exact hreads f
  · exact hwrites f

private theorem dynK_run_noMultimem (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (i : Name) (B : List Statement)
    (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : MultimemCut.noMultimemList B) (hafter : MultimemCut.noMultimemList after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → MultimemCut.noMultimemList r)
    (hK : ∀ f g r, K.run f = .ok (g, r) → MultimemCut.noMultimemList r) :
    ∀ vs f g r, (dynK ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      MultimemCut.noMultimemList r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    have hr₁no := hWb _ _ _ hr₁
    cases r₁ with
    | nil =>
      exact dynK_run_noMultimem ctx signals chk i B Wb after K hB hafter hWb hK vs _ g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨_, _, h2⟩ := Walk.map_ok h
        have hr : r = unit i v B' :: (units i B vs ++ after) := (Prod.mk.inj h2).2.symm
        subst hr
        obtain ⟨Rb, _, rfl, hRb, -⟩ := scopeStop_spec hB'
        exact ⟨MultimemCut.noMultimemList_append (all_replayable_noMultimem hRb) hr₁no,
          MultimemCut.noMultimemList_append (units_noMultimem i hB vs) hafter⟩
      · cases h

private theorem dynK_congr (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (i : Name) (B : List Statement)
    (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : MultimemCut.noMultimemList B) (hafter : MultimemCut.noMultimemList after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → MultimemCut.noMultimemList r)
    (hchk : ∀ r, MultimemCut.noMultimemList r → chk₁ r = chk₂ r) :
    ∀ vs, dynK ctx signals chk₁ i B Wb after K vs = dynK ctx signals chk₂ i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    unfold dynK
    rw [dynK_congr ctx signals chk₁ chk₂ i B Wb after K hB hafter hWb hchk vs]
    refine walk_ext_unroll (fun f => ?_) (fun f => ?_) (fun f => ?_)
    · simp only [scopeW, bind, Except.bind]
      cases hr : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        obtain ⟨g₁, r₁⟩ := gr
        have hrno := hWb _ _ _ hr
        cases r₁ with
        | nil => rfl
        | cons t S =>
          simp only [iterCont]
          split
          · simp only [Walk.cond, bind, Except.bind]
            cases hs : scopeStop ctx i v { f with memory := g₁.memory } g₁ (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hRb, -⟩ := scopeStop_spec hs
              have harg : MultimemCut.noMultimemList
                  (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                ⟨MultimemCut.noMultimemList_append (all_replayable_noMultimem hRb) hrno,
                  MultimemCut.noMultimemList_append (units_noMultimem i hB vs) hafter⟩
              simp only [Walk.leaf, hchk _ harg]
          · rfl
    · simp only [scopeW]
      cases hr : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        obtain ⟨g₁, r₁⟩ := gr
        have hrno := hWb _ _ _ hr
        cases r₁ with
        | nil => rfl
        | cons t S =>
          simp only [iterCont]
          split
          · simp only [Walk.cond, Fx.cond, Walk.fx, Walk.leaf]
            cases hs : scopeStop ctx i v { f with memory := g₁.memory } g₁ (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hRb, -⟩ := scopeStop_spec hs
              have harg : MultimemCut.noMultimemList
                  (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                ⟨MultimemCut.noMultimemList_append (all_replayable_noMultimem hRb) hrno,
                  MultimemCut.noMultimemList_append (units_noMultimem i hB vs) hafter⟩
              simp only [hchk _ harg]
          · rfl
    · simp only [scopeW]
      cases hr : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        obtain ⟨g₁, r₁⟩ := gr
        have hrno := hWb _ _ _ hr
        cases r₁ with
        | nil => rfl
        | cons t S =>
          simp only [iterCont]
          split
          · simp only [Walk.cond, Fx.cond, Walk.fx, Walk.leaf]
            cases hs : scopeStop ctx i v { f with memory := g₁.memory } g₁ (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hRb, -⟩ := scopeStop_spec hs
              have harg : MultimemCut.noMultimemList
                  (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                ⟨MultimemCut.noMultimemList_append (all_replayable_noMultimem hRb) hrno,
                  MultimemCut.noMultimemList_append (units_noMultimem i hB vs) hafter⟩
              simp only [hchk _ harg]
          · rfl

private theorem walkL_noMultimem_and_congr (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, MultimemCut.noMultimemList r → chk₁ r = chk₂ r) :
    ∀ l after K,
      MultimemCut.noMultimemList l → MultimemCut.noMultimemList after →
      (∀ f g r, K.run f = .ok (g, r) → MultimemCut.noMultimemList r) →
      walkL ctx signals chk₁ l after K lib = walkL ctx signals chk₂ l after K lib ∧
      ∀ f g r, (walkL ctx signals chk₂ l after K lib).run f = .ok (g, r) →
        MultimemCut.noMultimemList r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hafter hK
  cases l with
  | nil => exact ⟨rfl, hK⟩
  | cons s ss =>
    have ⟨hssEq, hssNo⟩ := ih (sizeOf ss)
      (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 hafter hK
    have hfull : MultimemCut.noMultimemList (s :: (ss ++ after)) :=
      ⟨hl.1, MultimemCut.noMultimemList_append hl.2 hafter⟩
    show walkS ctx signals chk₁ s (ss ++ after) (walkL ctx signals chk₁ ss after K lib) lib =
        walkS ctx signals chk₂ s (ss ++ after) (walkL ctx signals chk₂ ss after K lib) lib ∧
        ∀ f g r, (walkS ctx signals chk₂ s (ss ++ after)
          (walkL ctx signals chk₂ ss after K lib) lib).run f = .ok (g, r) →
          MultimemCut.noMultimemList r
    rw [hssEq]
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · refine ⟨by rw [hchk _ hfull], fun f g r h => ?_⟩
        obtain ⟨_, _, h2⟩ := Walk.map_ok h
        have : r = .branch c yes no :: (ss ++ after) := (Prod.mk.inj h2).2.symm
        subst this; exact hfull
      · split
        · have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have h1 := hl.1
          have ⟨hYeq, hYno⟩ := ih _ hy yes rfl (ss ++ after) (walkL ctx signals chk₂ ss after K lib)
            h1.1 (MultimemCut.noMultimemList_append hl.2 hafter) hssNo
          have ⟨hNeq, hNno⟩ := ih _ hno no rfl (ss ++ after) (walkL ctx signals chk₂ ss after K lib)
            h1.2 (MultimemCut.noMultimemList_append hl.2 hafter) hssNo
          refine ⟨?_, fun f g r h => ?_⟩
          · congr 1; funext v
            cases v with
            | boolean b =>
              cases b
              · exact hNeq
              · exact hYeq
            | _ => rfl
          · obtain ⟨v, -, h⟩ := Expr.bind_ok h
            cases v with
            | boolean b =>
              cases b
              · exact hNno f g r h
              · exact hYno f g r h
            | _ => cases h
        · refine ⟨rfl, fun f g r h => ?_⟩
          obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
          exact hssNo g₁ g r h
    | loop bs it args body =>
      simp only [walkS]
      have hbodyLt : sizeOf body < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega
      have hleafNo : ∀ f g r, (Walk.leaf (chk₂ []) []).run f = .ok (g, r) →
          MultimemCut.noMultimemList r := fun f g r h => by
        obtain ⟨_, _, h2⟩ := Walk.map_ok h
        have : r = [] := (Prod.mk.inj h2).2.symm
        subst this; trivial
      have ⟨hBeq, hBno⟩ := ih _ hbodyLt body rfl [] (.leaf (chk₂ []) []) hl.1 trivial hleafNo
      have hBeq' : walkL ctx signals chk₁ body [] (.leaf (chk₁ []) []) lib =
          walkL ctx signals chk₂ body [] (.leaf (chk₂ []) []) lib := by
        rw [hchk [] trivial]; exact hBeq
      rw [hBeq']
      simp only [plain]
      split
      · refine ⟨by rw [hchk _ hfull], fun f g r h => ?_⟩
        obtain ⟨_, _, h2⟩ := Walk.map_ok h
        have : r = .loop bs it args body :: (ss ++ after) := (Prod.mk.inj h2).2.symm
        subst this; exact hfull
      · cases hd : dynamicCells? (threadScalarCells ctx.allocs) signals (.loop bs it args body) with
        | none =>
          simp only
          by_cases hnest : Macro.anyNested (stop signals) (.loop bs it args body) = Bool.true
          · rw [if_pos hnest]
            exact ⟨trivial, fun _ _ _ h => by cases h⟩
          · rw [if_neg hnest]
            refine ⟨trivial, fun f g r h => ?_⟩
            obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
            exact hssNo g₁ g r h
        | some lB =>
          obtain ⟨lf, iv, B⟩ := lB
          have hBeqB : B = body := by
            unfold dynamicCells? at hd
            dsimp only at hd
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => rw [hlf] at hd; cases hd
            | ok l =>
              rw [hlf] at hd
              cases hsch : l.schedule with
              | serial =>
                cases hrng : l.ranges with
                | nil => simp [hsch, hrng] at hd
                | cons rng rest =>
                  cases rest with
                  | cons _ _ => simp [hsch, hrng] at hd
                  | nil =>
                    simp only [hsch, hrng] at hd
                    split at hd
                    · cases hd; rfl
                    · cases hd
              | _ => simp [hsch] at hd
          subst hBeqB
          simp only
          refine ⟨?_, fun f g r h => ?_⟩
          · congr 1; funext vs
            exact dynK_congr ctx signals chk₁ chk₂ iv B _ (ss ++ after) _ hl.1
              (MultimemCut.noMultimemList_append hl.2 hafter) hBno hchk vs
          · obtain ⟨vs, -, h⟩ := Expr.bind_ok h
            exact dynK_run_noMultimem ctx signals chk₂ iv B _ (ss ++ after) _ hl.1
              (MultimemCut.noMultimemList_append hl.2 hafter) hBno hssNo vs f g r h
    | _ =>
      simp only [walkS, plain, dynamicCells?]
      refine ⟨?_, fun f g r h => ?_⟩
      · split
        · rw [hchk _ hfull]
        · rfl
      · split at h
        · obtain ⟨_, _, h2⟩ := Walk.map_ok h
          have : r = _ :: (ss ++ after) := (Prod.mk.inj h2).2.symm
          subst this; exact hfull
        · split at h
          · cases h
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
            exact hssNo g₁ g r h

/-- When `p.todo` contains no multimem call, `Unroll.walkWithMultimem` equals frozen
`Unroll.walk` (including bodies with `T.serial` loops). -/
theorem walkWithMultimem_eq_walk (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hno : MultimemCut.noMultimemList p.todo) :
    walkWithMultimem ctx layout p lib = Unroll.walk ctx layout p lib := by
  have hchk : ∀ r, MultimemCut.noMultimemList r →
      checkWith Cursor.resolveCutWithMultimem ctx layout p r = Unroll.check ctx layout p r :=
    fun r hr => checkWithMultimem_eq_check ctx layout p hr
  unfold walkWithMultimem walkWith Unroll.walk
  split
  · rw [hchk [] trivial]
    have hleafNo : ∀ f g r, (Walk.leaf (Unroll.check ctx layout p []) []).run f = .ok (g, r) →
        MultimemCut.noMultimemList r := fun f g r h => by
      obtain ⟨_, _, h2⟩ := Walk.map_ok h
      have : r = [] := (Prod.mk.inj h2).2.symm
      subst this; trivial
    rw [(walkL_noMultimem_and_congr ctx p.signals _ _ lib hchk p.todo [] _ hno trivial hleafNo).1]
  · unfold Nested.flatWith Nested.flat
    have hcut : p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout = p.cutAfter ctx layout :=
      funext fun f => Cursor.cutAfterWithMultimem_eq_cutAfter ctx layout f hno
    simp only [Cursor.checkedEffectWith, Cursor.checkedEffect, hcut]

/-- When `p.todo` contains no multimem call, `Unroll.programWithMultimem` agrees identically
with frozen `Unroll.program` on both `segment` and `next` (even with `T.serial` loops). -/
theorem programWithMultimem_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hno : MultimemCut.noMultimemList p.todo) :
    (programWithMultimem ctx layout lib).segment (.ok p) =
        (Unroll.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithMultimem ctx layout lib).next (.ok p) σ =
        (Unroll.program ctx layout lib).next (.ok p) σ := by
  have hw := walkWithMultimem_eq_walk ctx layout p lib hno
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithMultimem ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Unroll.walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hw]
  · show ((walkWithMultimem ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithMultimem ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
    rw [hw]
    cases hrun : (Unroll.walk ctx layout p lib).run (p.frame σ) with
    | error _ => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hr : MultimemCut.noMultimemList r := by
        unfold Unroll.walk at hrun
        split at hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          have hleafNo : ∀ f g r, (Walk.leaf (Unroll.check ctx layout p []) []).run f = .ok (g, r) →
              MultimemCut.noMultimemList r := fun f g r h => by
            obtain ⟨_, _, h2⟩ := Walk.map_ok h
            have : r = [] := (Prod.mk.inj h2).2.symm
            subst this; trivial
          exact (walkL_noMultimem_and_congr ctx p.signals _ _ lib
            (fun _ _ => rfl) p.todo [] _ hno trivial hleafNo).2 g₁ g r hrun
        · obtain ⟨_, -, h2⟩ := Walk.map_ok hrun
          have : r = p.rest := (Prod.mk.inj h2).2.symm
          subst this
          exact MultimemCut.noMultimemList_dropWhile _ hno
      show (cutInWithMultimem ctx layout (Nested.resume p r) g).toOption.getD .finish =
        (Unroll.cutIn ctx layout (Nested.resume p r) g).toOption.getD .finish
      rw [cutInWithMultimem_eq_cutIn ctx layout (Nested.resume p r) g hr]

end Unroll

/-! ## Axiom Cleanliness Checks -/

#axiomsClean VeriTile.TileLang.Scale.MultimemCut.reserved_elemName
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.reserved_rankName
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.reserved_accName
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.clear_clear
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.clear_bindState
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.elemOf_bindState
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.rankOf_bindState
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.lookup_acc_bindState
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.lowerReplicaEvents_ldReduce_add
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.lowerReplicaEvents_ldReduce_nonAdd
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.lowerReplicaEvents_st
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.stepLdReduce_load
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.stepLdReduce_store
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.stepSt_load
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.stepSt_store
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.primArgs_eq_multimemArgs
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.lowerReplicaEvents_eq_multimemArgs_ldReduce
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.lowerReplicaEvents_eq_multimemArgs_st
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.stepLdReduce_nonAdd_error
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.stepLdReduce_spec
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.stepSt_spec
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.noMultimemList_append
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.noMultimemList_dropWhile
#axiomsClean VeriTile.TileLang.Scale.MultimemCut.resolveCutWithMultimem_eq_of_noMultimem
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMultimem_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.site_multimemLdReduce
#axiomsClean VeriTile.TileLang.Scale.Cursor.site_multimemSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMultimem_ldReduce
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMultimem_st
#axiomsClean VeriTile.TileLang.Scale.Cursor.multimemLdReducePlan_reduceOp
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_nonAdd_error
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_nonAdd_exact
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_replicas
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_replicas
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_scoped
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_scoped
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMultimem_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.nextWithMultimem_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMultimem_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithMultimem_eq_cutAfter
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMultimem_eq_program
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMultimem_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.nextWithMultimem_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMultimem_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithMultimem_eq_walk
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMultimem_eq_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithMultimem_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.nextWithMultimem_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithMultimem_eq_cutIn
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithMultimem_eq_walk
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithMultimem_eq_program

end VeriTile.TileLang.Scale
