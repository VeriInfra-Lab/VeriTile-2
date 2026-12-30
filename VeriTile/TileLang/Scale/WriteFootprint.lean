import VeriTile.TileLang.Scale.BuilderHome
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Scale.WaitCutMeta
import VeriTile.TileLang.Scale.PutVecCutMeta

/-! UNSIGNED (#2804 P17, for K23 #2597). Name-level write footprints.

`WalkFootprint` bounds the footprints of a segment by `AccessibleAt`, which holds of every
own-rank global cell. This module bounds the write footprint by the buffers the code names as
store targets. It adds definitions and lemmas only; no existing definition changes.

- `Statement.storeNames`, `Statement.storeNamesL`: computable; the buffer names a statement
  syntactically stores to: the target of an indexed assignment or update, and the head name of
  every operand of a call (a tile call, a communication call, or an assigned call).
- `StoreHome N Q names`: every buffer bound in `names` to a name in `N` has a base satisfying
  `Q`. `FxStores N Q F`: `F` keeps `StoreHome`, and in a `StoreHome` frame it writes only cells
  satisfying `Q`. For a `Q` that depends only on a cell's space and region (`BaseClosed`) and
  holds of every non-global cell, it holds of every statement whose store names lie in `N`
  (`stmtFx_stores`), under the named premise `ContractsStore`, which
  `threadLibraryAt_contractsStore` and `libraryAt_contractsStore` discharge.
- **(1)** `Unroll.walk_stores`, `Unroll.program_segment_writes`: every write of the program
  segment at a cursor `p` is a cell of a buffer bound in `p.names` to a name in
  `storeNamesL p.todo`, or a non-global cell (`StoreCells`).
- **(2)** `Dist.Event.writeCells`: the cells an event may write. `Fire.cell_frame`,
  `FireGroup.cell_frame`: a group firing changes no other cell. `deliver_cell_frame`: a
  delivery changes only the transfer's destinations and its completion word. `step_cell_frame`:
  every step of the machine, with sound segments at its ready pcs. `resolveSt_writes`: a `T.st` event writes
  one cell of the region of a buffer its operands name. Rendezvous arrivals bump a
  rendezvous counter, which is no memory word, so they write no cell. A word release has a
  per-cut bound in P17b below (`resolveRendezvous_writes`, `nextRelease_writes`). The write
  cells of `T.atom_add` and of the puts have no per-cut bound here; they are covered only by
  `writeCells` and the frame lemmas. A `T.ld` result is stored by the continuation's next segment, as a
  source assignment to the `value` operand, so (1) covers it.
- **(3)** `Unroll.walk_keeps`, `Unroll.walk_keeps_stores`: the frame after the walk keeps
  `Home` and `StoreHome`; the continuation cursor's names start from it. `resolveSt_writes`
  (and `Cursor.resolveLd_keeps`) show the `T.st` and `T.ld` continuations keep the names. The
  other cuts' continuations are covered by P17b below.
- **P17b, the continuations** (#2804 P17b, for K23's `hSeg`).
  - **Code.** `Unroll.walk_rest`: the statements a walk leaves store only to names that the
    cursor's `todo` stores to, after loop unrolling (`dynK_rest`). `Cursor.resolveCut_todo`
    (every cut arm) and `Unroll.cutIn_todo` (also a unit iteration's exit): every continuation
    stores only to names the site and the rest store to. `Unroll.program_next_todo`: every
    continuation of the program's cut at `p` stores only to names in `storeNamesL p.todo`, so
    `program_segment_writes` applies at every later cursor with the program's store names.
  - **Names.** `RegionsIn names names'`: every buffer `names'` binds, `names` binds; it carries
    `StoreHome` and `Home` (`RegionsIn.storeHome`, `RegionsIn.home`). The continuations of
    `T.sync_threads`, `T.sync_blocks`, `T.barrier_blocks` (phase and word bindings are
    integers), `T.st`, `T.ld`, the waits and the guards satisfy it (`Cursor.resolveCut_names`,
    for every `namesCut` site; `Unroll.cutIn_names`, where a unit iteration's exit restores the
    frame's names). `T.atom_add` and `T.put_warp` are not covered for names.
  - **Writes.** `Cursor.resolveRendezvous_writes`: a word release of `T.barrier_blocks(n)`
    writes one cell of the region `n` is bound to; arrivals and returns write none. At event
    level: `nextRelease_writes`, `roundEvent_writeCells`, `blockEvent_writeCells`. The
    continuations `barrierNext`, `withWords`, `wordNext`, `rendezvousNext` keep the buffer
    bindings (`*_regionsIn`).
    `resolveBlockBarrier_writes`, `resolveWait_writes`: no cell. Not covered: the write
    cells of `T.atom_add` and of the puts.
  - **Pending.** `Dist.step_pending_nil`: with no pending transfer and no waiting initiation, a
    step leaves none pending. The run invariant that no waiting group initiates is K23-side.

- **P17d, group members** (#2804 P17d, for K23's `K23GrpNT`). `Cursor.resolveCut_writeSpace`: at a
  `namesCut` site, every cell a member writes lies in the region of a buffer the cursor binds
  to an operand name of the site, in the base's own space or, for a global base, in a peer's
  global space (`WriteHome`). `Cursor.resolveCut_members` (every arm but `T.atom_add` and
  `T.put_warp`) and `Cursor.cutAfter_members` (also `emitActions`, under `ActionsHome`):
  every member writes only such cells and initiates no transfer (`MemberHome`). The put and
  `T.atom_add` arms stay with the K23-side `K23SiteNames`.

Scope: `storeNames` of a call counts every operand's head name, also a source operand
(shortcut: a precise per-operator list would need one lemma per signature). The operands of an
assigned call (`Value.callNames`) are not needed by the proofs; they only over-approximate. -/

namespace VeriTile.TileLang
open Lean

/-- UNSIGNED (#2804 P17). The buffer an operand names: `n` or `n[...]`. -/
def Value.headName? : Value → Option Name
  | .ident n | .index n _ => some n
  | _ => none

/-- UNSIGNED (#2804 P17). The head names of a call's operands. -/
def argHeadNames (args : List Argument) : List Name :=
  args.filterMap fun
    | .pos v | .keyword _ v => v.headName?

def Place.storeName : Place → List Name
  | .index n _ => [n]
  | _ => []

def Value.callNames : Value → List Name
  | .call _ args => argHeadNames args
  | _ => []

mutual
/-- UNSIGNED (#2804 P17). The buffer names a statement syntactically stores to. -/
def Statement.storeNames : Statement → List Name
  | .assign dst x => dst.storeName ++ x.callNames
  | .update dst _ _ => dst.storeName
  | .invoke _ args => argHeadNames args
  | .branch _ yes no => Statement.storeNamesL yes ++ Statement.storeNamesL no
  | .loop _ _ _ body => Statement.storeNamesL body
  | .kernel _ _ body => Statement.storeNamesL body
  | .role _ body => Statement.storeNamesL body
  | .whileLoop _ body => Statement.storeNamesL body
  | _ => []

/-- UNSIGNED (#2804 P17). The store names of a statement list. -/
def Statement.storeNamesL : List Statement → List Name
  | [] => []
  | s :: ss => s.storeNames ++ Statement.storeNamesL ss
end

theorem Statement.storeNamesL_append (l m : List Statement) :
    Statement.storeNamesL (l ++ m) = Statement.storeNamesL l ++ Statement.storeNamesL m := by
  induction l with
  | nil => rfl
  | cons s ss ih => simp [Statement.storeNamesL, ih]

theorem Statement.storeNamesL_takeWhile (q : Statement → Bool) :
    ∀ l : List Statement, Statement.storeNamesL (l.takeWhile q) ⊆ Statement.storeNamesL l
  | [] => fun _ h => h
  | s :: ss => by
    simp only [List.takeWhile]
    split
    · intro x hx
      simp only [Statement.storeNamesL, List.mem_append] at hx ⊢
      rcases hx with hx | hx
      · exact .inl hx
      · exact .inr (Statement.storeNamesL_takeWhile q ss hx)
    · intro x hx; simp [Statement.storeNamesL] at hx

theorem mem_argHeadNames {args : List Argument} {v : Value} {n : Name}
    (hv : Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args) (hn : v.headName? = some n) :
    n ∈ argHeadNames args := by
  unfold argHeadNames
  rw [List.mem_filterMap]
  rcases hv with hv | ⟨k, hv⟩
  · exact ⟨_, hv, hn⟩
  · exact ⟨_, hv, hn⟩

theorem mem_of_lookup {α : Type} : ∀ {l : List (Name × α)} {n : Name} {v : α},
    l.lookup n = some v → (n, v) ∈ l
  | [], _, _, h => by simp at h
  | (k, w) :: xs, n, v, h => by
    simp only [List.lookup] at h
    split at h
    · rename_i hk
      cases h
      have : n = k := by simpa using hk
      subst this; simp
    · exact List.mem_cons_of_mem _ (mem_of_lookup h)

end VeriTile.TileLang

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist Expr

/-- UNSIGNED (#2804 P17). `Q` depends only on a cell's space and region. -/
def BaseClosed (Q : Addr → Prop) : Prop :=
  ∀ p q : Addr, q.space = p.space → q.region = p.region → Q p → Q q

/-- UNSIGNED (#2804 P17). Every buffer bound in `names` to a name in `N` has a base in `Q`. -/
def StoreHome (N : List Name) (Q : Addr → Prop) (names : List (Name × Scalar)) : Prop :=
  ∀ n r, (n, Scalar.region r) ∈ names → n ∈ N → Q r.base

/-- UNSIGNED (#2804 P17). `F` keeps `StoreHome`, and in a `StoreHome` frame it writes only
cells in `Q`. -/
structure FxStores (N : List Name) (Q : Addr → Prop) (F : Fx) : Prop where
  keeps : ∀ f f', StoreHome N Q f.names → F.run f = .ok f' → StoreHome N Q f'.names
  writes : ∀ f, StoreHome N Q f.names → ∀ p ∈ F.writes f, Q p

open private lookupView from VeriTile.TileLang.DSL.Expr in
private theorem lookupView_mem' {f : Frame} {n : Name} {r : Region} (h : lookupView f n = .ok r) :
    (n, Scalar.region r) ∈ f.names := by
  have hl : f.names.lookup n = some (.region r) := by
    revert h
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
    split <;> intro h <;> cases h; assumption
  exact mem_of_lookup hl

section
variable {N : List Name} {Q : Addr → Prop}

/-- UNSIGNED (#2804 P17). A store to `n[coords]`, for `n ∈ N`, writes a cell in `Q`. -/
theorem indexCell_store (hQ : BaseClosed Q) {f : Frame} (hs : StoreHome N Q f.names)
    {n : Name} {coords : List Index} {p : Addr} (hn : n ∈ N) (hp : p ∈ indexCell f n coords) :
    Q p := by
  unfold indexCell at hp
  split at hp
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hp
    subst hp
    simp only [bind, Except.bind] at hd
    split at hd
    · cases hd
    · rename_i view hv
      split at hd
      · cases hd
      · obtain ⟨h1, h2⟩ := select_base hd
        exact hQ _ _ h1 h2 (hs n view (lookupView_mem' hv) hn)
  · simp at hp

theorem storeHome_append {xs ys : List (Name × Scalar)} (hx : ∀ n r, (n, Scalar.region r) ∉ xs)
    (hy : StoreHome N Q ys) : StoreHome N Q (xs ++ ys) := by
  intro n r hm hn
  rcases List.mem_append.1 hm with hm | hm
  · exact absurd hm (hx n r)
  · exact hy n r hm hn

namespace FxStores

theorem ok : FxStores N Q Fx.ok :=
  ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ p hp => (by simp [Fx.ok] at hp)⟩

theorem fail (e : String) : FxStores N Q (Fx.fail e) :=
  ⟨fun _ _ _ hr => (by cases hr), fun _ _ p hp => (by simp [Fx.fail] at hp)⟩

theorem seq {A B : Fx} (hA : FxStores N Q A) (hB : FxStores N Q B) :
    FxStores N Q (Fx.seq A B) where
  keeps f f' h hr := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    exact hB.keeps g f' (hA.keeps f g h hg) hr
  writes f h p hp := by
    simp only [Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hA.writes f h p hp
    · split at hp
      · rename_i g hg; exact hB.writes g (hA.keeps f g h hg) p hp
      · simp at hp

theorem cond {α : Type} {g : Frame → Except String α} {G : Frame → Set Addr} {k : α → Fx}
    (hk : ∀ x, (∃ f, g f = .ok x) → FxStores N Q (k x)) : FxStores N Q (Fx.cond g G k) where
  keeps f f' h hr := by
    obtain ⟨x, hx, hr⟩ := bind_ok hr
    exact (hk x ⟨f, hx⟩).keeps f f' h hr
  writes f h p hp := by
    simp only [Fx.cond] at hp
    split at hp
    · rename_i x hx; exact (hk x ⟨f, hx⟩).writes f h p hp
    · simp at hp

theorem scope {bs : List (Name × Scalar)} {body : Fx} (hbs : ∀ n r, (n, Scalar.region r) ∉ bs)
    (hb : FxStores N Q body) : FxStores N Q (Fx.scope bs body) where
  keeps f f' h hr := by
    obtain ⟨g, -, hr⟩ := bind_ok hr
    cases hr; exact h
  writes f h p hp := hb.writes _ (storeHome_append hbs h) p hp

theorem iter {β : Type} {k : β → Fx} :
    ∀ xs, (∀ x ∈ xs, FxStores N Q (k x)) → FxStores N Q (Fx.iter k xs)
  | [], _ => ok
  | x :: xs, hk => seq (hk x (by simp)) (iter xs fun y hy => hk y (by simp [hy]))

theorem counter {body : Fx} (h : FxStores N Q body) (c : Value) (code : List Statement) :
    FxStores N Q (counterFx c code body) := by
  unfold counterFx
  split
  · exact fail _
  · exact cond fun _ _ => iter _ fun _ _ => seq h (cond fun _ _ => ok)

end FxStores

open FxStores

/-- UNSIGNED (#2804 P17). An expression statement whose store names lie in `N`. -/
theorem stepFx_stores (hQ : BaseClosed Q) (s : Statement) (hN : s.storeNames ⊆ N) :
    FxStores N Q (stepFx s) where
  keeps f f' h hr := by
    obtain ⟨ns, w, rfl, -, -, hn⟩ := (step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    exact fun n r hm hnN => h n r (hn n r hm) hnN
  writes f h p hp := by
    cases s with
    | assign dst x =>
      cases dst with
      | index n coords =>
        exact indexCell_store hQ h (hN (by simp [Statement.storeNames, Place.storeName])) hp
      | _ => simp [stepFx, stepWrites] at hp
    | update dst o x =>
      cases dst with
      | index n coords =>
        exact indexCell_store hQ h (hN (by simp [Statement.storeNames, Place.storeName])) hp
      | _ => simp [stepFx, stepWrites] at hp
    | _ => simp [stepFx, stepWrites] at hp

/-- UNSIGNED (#2804 P17). An allocation's base is not a global cell. -/
theorem allocation_addr_nonGlobal (ctx : Worker) (alloc : Allocation) (q : Nat) :
    (alloc.addr ctx.cta (ctx.tid.getD 0) 0).space ≠ .global q := by
  cases h : alloc.form <;> simp [Allocation.addr, h, AllocForm.space]

open private allocate_shape from VeriTile.TileLang.Exec.Footprint in
/-- UNSIGNED (#2804 P17). A local allocation binds a non-global region and writes only cells
of that non-global region (or nothing when `havocLocal = false`). -/
theorem allocFx_stores (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
    (ctx : Worker) (alloc : Allocation) (havocLocal : Bool := Bool.true) :
    FxStores N Q (allocFx ctx alloc havocLocal) where
  keeps f f' h hr := by
    obtain ⟨-, hn⟩ := allocate_shape ctx f f' alloc havocLocal hr
    intro n r hmr hnN
    rcases hn n r hmr with hmr | hb
    · exact h n r hmr hnN
    · rw [hb]
      exact hL _ fun q => allocation_addr_nonGlobal ctx alloc q
  writes _ _ p hp := by
    simp only [allocFx] at hp
    have hs := allocWrites_space ctx alloc havocLocal hp
    exact hL p fun q => by rw [hs]; exact allocation_addr_nonGlobal ctx alloc q

/-- UNSIGNED (#2804 P17). Named premise: every contract the executor builds with `lib` for a
statement whose store names lie in `N`, in a `StoreHome` frame, writes only cells in `Q`. -/
def ContractsStore (N : List Name) (Q : Addr → Prop) (ctx : Worker) (lib : Ops.Library) : Prop :=
  ∀ f s k, StoreHome N Q f.names → s.storeNames ⊆ N →
    contractFor ctx.toContext f s ctx.agent lib = .ok k → ∀ σ, ∀ p ∈ k.writes σ, Q p

theorem invokeFx_stores {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (n : Name) (args : List Argument) (hN : (Statement.invoke n args).storeNames ⊆ N) :
    FxStores N Q (invokeFx ctx (.invoke n args) lib) where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := bind_ok hr
    split at hr <;> cases hr
    exact h
  writes f h p hp := by
    simp only [invokeFx] at hp
    split at hp
    · rename_i k hkb; exact hk f _ k h hN hkb f.memory p hp
    · simp at hp

mutual
/-- UNSIGNED (#2804 P17). **(1), statements.** A statement whose store names lie in `N` keeps
`StoreHome` and writes only cells in `Q`. -/
theorem stmtFx_stores (hQ : BaseClosed Q) (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
    (ctx : Worker) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) :
    ∀ (s : Statement), s.storeNames ⊆ N → FxStores N Q (stmtFx ctx s lib)
  | .assign dst x, hN => by
    cases dst <;> cases x
    all_goals first
      | exact stepFx_stores hQ _ hN
      | (simp only [stmtFx]
         split
         · exact allocFx_stores hL ctx _ _
         · exact stepFx_stores hQ _ hN)
  | .annotate .., hN => stepFx_stores hQ _ hN
  | .update .., hN => stepFx_stores hQ _ hN
  | .invoke n args, hN => invokeFx_stores hk n args hN
  | .ret .., hN => stepFx_stores hQ _ hN
  | .kernel .., hN => stepFx_stores hQ _ (fun _ h => by simp [Statement.storeNames] at h ⊢; exact hN h)
  | .role .., hN => stepFx_stores hQ _ (fun _ h => by simp [Statement.storeNames] at h ⊢; exact hN h)
  | .assertStatic .., hN => stepFx_stores hQ _ hN
  | .breakLoop, hN => stepFx_stores hQ _ hN
  | .continueLoop, hN => stepFx_stores hQ _ hN
  | .whileLoop cv code, hN =>
    counter (stmtsFx_stores hQ hL ctx hk code (fun _ h => hN (by simpa [Statement.storeNames] using h)))
      cv code
  | .branch c yes no, hN => by
    refine FxStores.cond fun r _ => ?_
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_stores hQ hL ctx hk no
          (fun _ h => hN (by simp [Statement.storeNames, h]))
      · exact stmtsFx_stores hQ hL ctx hk yes
          (fun _ h => hN (by simp [Statement.storeNames, h]))
    | _ => exact FxStores.fail _
  | .loop bs iter args code, hN => by
    simp only [stmtFx]
    split
    · rename_i l _
      refine FxStores.cond fun plan ⟨f, hf⟩ => ?_
      exact FxStores.iter plan fun b hb =>
        FxStores.scope (loopPlan_integer hf b hb)
          (stmtsFx_stores hQ hL ctx hk code (fun _ h => hN (by simpa [Statement.storeNames] using h)))
    · exact FxStores.fail _

/-- UNSIGNED (#2804 P17). **(1), statement lists.** -/
theorem stmtsFx_stores (hQ : BaseClosed Q) (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
    (ctx : Worker) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) :
    ∀ (ss : List Statement), Statement.storeNamesL ss ⊆ N → FxStores N Q (stmtsFx ctx ss lib)
  | [], _ => FxStores.ok
  | s :: ss, hN =>
    FxStores.seq (stmtFx_stores hQ hL ctx hk s (fun _ h => hN (by simp [Statement.storeNamesL, h])))
      (stmtsFx_stores hQ hL ctx hk ss (fun _ h => hN (by simp [Statement.storeNamesL, h])))
end

end

/-! ## Builders: contracts write only their named operands -/

/-- UNSIGNED (#2804 P17). Every operand of `c` that names a buffer bound in `names` names one
whose base is in `Q`. -/
def OperandsStore (Q : Addr → Prop) (names : List (Name × Scalar)) (c : TileOpCall) : Prop :=
  ∀ key v, (key, some v) ∈ c.operands → ∀ n, v.headName? = some n →
    ∀ r, (n, Scalar.region r) ∈ names → Q r.base

/-- UNSIGNED (#2804 P17). A builder whose contracts write only cells in `Q` when every buffer
its operands name has a base in `Q`. -/
def BuilderStores (Q : Addr → Prop) (a : Agent) (B : Ops.Builder) : Prop :=
  ∀ names c k, OperandsStore Q names c → B a names c = .ok k → ∀ σ, ∀ p ∈ k.writes σ, Q p

/-- UNSIGNED (#2804 P17). A region resolved from operand `v`: a slice of a buffer bound to the
operand's head name. -/
def FromOperand (names : List (Name × Scalar)) (v : Option Value) (r : Region) : Prop :=
  ∃ w n r₀, v = some w ∧ w.headName? = some n ∧ (n, Scalar.region r₀) ∈ names ∧
    r.base.space = r₀.base.space ∧ r.base.region = r₀.base.region

section
variable {Q : Addr → Prop}

theorem fromOperand_select {names : List (Name × Scalar)} {v : Option Value} {r d : Region}
    {subs : List Subscript} (h : FromOperand names v r) (hd : r.select subs = .ok d) :
    FromOperand names v d := by
  obtain ⟨w, n, r₀, hv, hn, hm, h1, h2⟩ := h
  obtain ⟨d1, d2⟩ := select_base hd
  exact ⟨w, n, r₀, hv, hn, hm, d1.trans h1, d2.trans h2⟩

theorem operand_mem {c : TileOpCall} {key : Name} {v : Value} (h : c.operand? key = some v) :
    (key, some v) ∈ c.operands := by
  unfold TileOpCall.operand? at h
  cases hl : c.operands.lookup key with
  | none => rw [hl] at h; cases h
  | some o =>
    rw [hl] at h
    cases o with
    | none => cases h
    | some w => cases h; exact mem_of_lookup hl

theorem operand_base (hQ : BaseClosed Q) {names : List (Name × Scalar)} {c : TileOpCall}
    (ho : OperandsStore Q names c) {key : Name} {r : Region}
    (h : FromOperand names (c.operand? key) r) : Q r.base := by
  obtain ⟨w, n, r₀, hv, hn, hm, h1, h2⟩ := h
  exact hQ _ _ h1 h2 (ho key w (operand_mem hv) n hn r₀ hm)

theorem cells_store (hQ : BaseClosed Q) {r : Region} (h : Q r.base) {p : Addr} (hp : p ∈ r.cells) :
    Q p := by
  obtain ⟨_, _, hd, rfl⟩ := hp
  exact hQ _ _ (select_base hd).1 (select_base hd).2 h

theorem addrAt_store (hQ : BaseClosed Q) {r : Region} (h : Q r.base) (idx : List Nat) :
    Q (r.addrAt idx) := hQ r.base _ rfl rfl h

theorem pointAddr_store (hQ : BaseClosed Q) {r : Region} (h : Q r.base) (idx : List Nat) :
    Q (r.pointAddr idx) := hQ r.base _ rfl rfl h

theorem regionCells_store (hQ : BaseClosed Q) {r : Region} (h : Q r.base) {p : Addr}
    (hp : p ∈ Ops.regionCells r) : Q p := by
  obtain ⟨o, -, rfl⟩ := hp
  exact pointAddr_store hQ h o

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem regionOperand_from {names : List (Name × Scalar)} {v : Option Value} {r : Region}
    (h : regionOperand names v = .ok r) : FromOperand names v r := by
  revert h
  unfold_private VeriTile.TileLang.Ops.Reduce VeriTile.TileLang.Ops.regionOperand
  intro h
  split at h
  · split at h
    · cases h; exact ⟨_, _, _, rfl, rfl, mem_of_lookup ‹_›, rfl, rfl⟩
    · cases h
  · cases h

open private copyOperand from VeriTile.TileLang.Exec.Library in
theorem copyOperand_from {names : List (Name × Scalar)} {v : Option Value} {r : Region}
    (h : copyOperand names v = .ok r) : FromOperand names v r := by
  revert h
  unfold_private VeriTile.TileLang.Exec.Library VeriTile.TileLang.Ops.copyOperand
  intro h
  split at h
  · split at h
    · cases h; exact ⟨_, _, _, rfl, rfl, mem_of_lookup ‹_›, rfl, rfl⟩
    · cases h
  · split at h
    · obtain ⟨_, -, h⟩ := bind_ok h
      obtain ⟨d1, d2⟩ := select_base h
      exact ⟨_, _, _, rfl, rfl, mem_of_lookup ‹_›, d1, d2⟩
    · cases h
  · cases h

open private copyOperand from VeriTile.TileLang.Exec.Library in
theorem copySide_from {names : List (Name × Scalar)} {mode : Mode} {arg other : Option Value}
    {r : Region} (h : Ops.copySide mode names arg other = .ok r) : FromOperand names arg r := by
  unfold Ops.copySide at h
  repeat' split at h
  all_goals (try dsimp only at h)
  all_goals (try simp only [pure_bind] at h)
  all_goals first
    | exact copyOperand_from h
    | (obtain ⟨_, -, h⟩ := bind_ok h
       obtain ⟨buf, hb, h⟩ := bind_ok h
       obtain ⟨_, -, h⟩ := bind_ok h
       obtain ⟨_, hd, h⟩ := bind_ok h
       cases h
       obtain ⟨w, n, r₀, hv, hn, hm, h1, h2⟩ := fromOperand_select (copyOperand_from hb) hd
       cases hv
       exact ⟨_, n, r₀, rfl, by simpa [Value.headName?] using hn, hm, h1, h2⟩)

theorem gemmOperand_from {names : List (Name × Scalar)} {v : Option Value} {r : Region}
    {alloc : List Nat} (h : Ops.gemmOperand names v = .ok (r, alloc)) : FromOperand names v r := by
  unfold Ops.gemmOperand at h
  split at h
  · split at h
    · cases h; exact ⟨_, _, _, rfl, rfl, mem_of_lookup ‹_›, rfl, rfl⟩
    · cases h
  · split at h
    · obtain ⟨_, -, h⟩ := bind_ok h
      obtain ⟨_, hd, h⟩ := bind_ok h
      cases h
      obtain ⟨d1, d2⟩ := select_base hd
      exact ⟨_, _, _, rfl, rfl, mem_of_lookup ‹_›, d1, d2⟩
    · cases h
  · cases h

end

section
variable {Q : Addr → Prop} {a : Agent}

private theorem threadFillFor_stores (hQ : BaseClosed Q) {plan : Ops.FillPlan} {buffer : Region}
    {value : VeriTile.Triton.MemCell} {k : Ops.Contract} (hb : Q buffer.base)
    (h : Ops.threadFillFor plan a buffer value = .ok k) (σ : DistState) :
    ∀ p ∈ k.writes σ, Q p := by
  unfold Ops.threadFillFor at h
  split at h <;> cases h
  · exact fun p hp => cells_store hQ hb hp
  all_goals
    intro p hp
    obtain ⟨o, -, -, rfl⟩ := Ops.mem_fillShare.1 hp
    exact addrAt_store hQ hb o

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce in
theorem threadFillBuilder_stores (hQ : BaseClosed Q) (plan : Ops.FillPlan) :
    BuilderStores Q a (Ops.threadFillBuilder plan) := by
  intro names c k ho h
  simp only [Ops.threadFillBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  exact threadFillFor_stores hQ (operand_base hQ ho (regionOperand_from hbuf)) h

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem threadClearBuilder_stores (hQ : BaseClosed Q) (plan : Ops.FillPlan) :
    BuilderStores Q a (Ops.threadClearBuilder plan) := by
  intro names c k ho h
  simp only [Ops.threadClearBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  exact threadFillFor_stores hQ (operand_base hQ ho (regionOperand_from hbuf)) h

theorem copyBuilder_stores (hQ : BaseClosed Q) (mode : Mode) (R : VeriTile.Triton.RoundingModel) :
    BuilderStores Q a (Ops.copyBuilder mode R) := by
  intro names c k ho h
  simp only [Ops.copyBuilder] at h
  split at h
  · cases h
  simp only [pure_bind] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  obtain ⟨dst, hdst, h⟩ := bind_ok h
  split at h
  · cases h
  cases h
  intro σ p hp
  obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
  exact addrAt_store hQ (operand_base hQ ho (copySide_from hdst)) _

theorem threadCopyBuilder_stores (hQ : BaseClosed Q) (plan : Ops.FillPlan) (mode : Mode)
    (R : VeriTile.Triton.RoundingModel) : BuilderStores Q a (Ops.threadCopyBuilder plan mode R) := by
  intro names c k ho h
  simp only [Ops.threadCopyBuilder] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  obtain ⟨dst, hdst, h⟩ := bind_ok h
  split at h
  · obtain ⟨_, -, h⟩ := bind_ok h
    cases h
    intro σ p hp
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
    exact addrAt_store hQ (operand_base hQ ho (copySide_from hdst)) _
  · split at h
    · cases h
    · split at h
      · cases h
      · exact copyBuilder_stores hQ mode R names c k ho h

theorem syncWarp_stores : BuilderStores Q a fun a _ _ => .ok (Ops.syncWarpContract a) := by
  intro names c k _ h σ p hp
  cases h
  simp [Ops.syncWarpContract] at hp

theorem gemmBuilder_stores (hQ : BaseClosed Q) (support : Ops.GemmSupport) :
    BuilderStores Q a (Ops.gemmBuilder support) := by
  intro names c k ho h
  simp only [Ops.gemmBuilder] at h
  obtain ⟨⟨A, _⟩, hA, h⟩ := bind_ok h
  obtain ⟨⟨B, _⟩, hB, h⟩ := bind_ok h
  obtain ⟨⟨C, _⟩, hC, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  cases h
  intro σ p hp
  obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
  exact addrAt_store hQ (operand_base hQ ho (gemmOperand_from hC)) j

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem reduceBuilder_stores (hQ : BaseClosed Q) (kind : Ops.ReduceKind) :
    BuilderStores Q a (Ops.reduceBuilder kind) := by
  intro names c k ho h
  simp only [Ops.reduceBuilder] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  obtain ⟨dst, hdst, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  cases h
  exact fun σ p hp => regionCells_store hQ (operand_base hQ ho (regionOperand_from hdst)) hp

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem cumsumBuilder_stores (hQ : BaseClosed Q) : BuilderStores Q a Ops.cumsumBuilder := by
  intro names c k ho h
  simp only [Ops.cumsumBuilder] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  have hsrc := operand_base hQ ho (regionOperand_from hsrc)
  split at h
  all_goals
    obtain ⟨dst, hdst, h⟩ := bind_ok h
    obtain ⟨_, -, h⟩ := bind_ok h
    obtain ⟨_, -, h⟩ := bind_ok h
    cases h
  · cases hdst
    exact fun σ p hp => regionCells_store hQ hsrc hp
  · exact fun σ p hp => regionCells_store hQ (operand_base hQ ho (regionOperand_from hdst)) hp

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce in
theorem fillBuilder_stores (hQ : BaseClosed Q) : BuilderStores Q a Ops.fillBuilder := by
  intro names c k ho h
  simp only [Ops.fillBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  cases h
  exact fun σ p hp => cells_store hQ (operand_base hQ ho (regionOperand_from hbuf)) hp

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem clearBuilder_stores (hQ : BaseClosed Q) : BuilderStores Q a Ops.clearBuilder := by
  intro names c k ho h
  simp only [Ops.clearBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  cases h
  unfold Ops.clearContract
  exact fun σ p hp => cells_store hQ (operand_base hQ ho (regionOperand_from hbuf)) hp

private theorem ok_of_bind_const'' {α β : Type} {x : Except String α} {y : Except String β} {k : β}
    (h : (x >>= fun _ => y) = .ok k) : y = .ok k := by
  cases x with
  | error e => cases h
  | ok _ => exact h

open private scaleBuilder from VeriTile.TileLang.Exec.Library in
theorem scaleBuilder_stores {B : Ops.Builder} (hB : BuilderStores Q a B) :
    BuilderStores Q a (scaleBuilder B) := by
  intro names c k ho h
  apply hB names c k ho
  simp only [scaleBuilder] at h
  split at h <;> exact ok_of_bind_const'' h

theorem libraryAt_builderStores (hQ : BaseClosed Q) (mode : Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (n : Name) (B : Ops.Builder)
    (h : Ops.libraryAt mode support R n = some B) : BuilderStores Q a B := by
  have hlib : ∀ B, (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) = some B →
      BuilderStores Q a B := by
    intro B hB
    cases hg : Ops.gemmLibrary support n with
    | some G =>
      rw [hg] at hB; cases hB
      unfold Ops.gemmLibrary at hg; split at hg <;> cases hg
      exact gemmBuilder_stores hQ support
    | none =>
      rw [hg] at hB
      change Ops.reduceLibrary n = some B at hB
      unfold Ops.reduceLibrary at hB
      split at hB <;> cases hB
      all_goals first
        | exact reduceBuilder_stores hQ _
        | exact cumsumBuilder_stores hQ
        | exact fillBuilder_stores hQ
        | exact clearBuilder_stores hQ
  unfold Ops.libraryAt at h
  split at h
  · cases h; exact copyBuilder_stores hQ mode R
  · cases h; exact syncWarp_stores
  · cases hb : (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) with
    | none => rw [hb] at h; cases h
    | some G =>
      rw [hb] at h
      cases h
      split
      · exact scaleBuilder_stores (hlib G hb)
      · exact hlib G hb

theorem threadLibraryAt_builderStores (hQ : BaseClosed Q) (mode : Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : Ops.FillPlan) (n : Name) (B : Ops.Builder)
    (h : Ops.threadLibraryAt mode support R plan n = some B) : BuilderStores Q a B := by
  unfold Ops.threadLibraryAt at h
  split at h
  · cases h; exact threadFillBuilder_stores hQ plan
  · cases h; exact threadClearBuilder_stores hQ plan
  · cases h; exact threadCopyBuilder_stores hQ plan mode R
  · exact libraryAt_builderStores hQ mode support R _ B h

end

theorem findSome_keyword {p : Name} :
    ∀ {args : List Argument} {v : Value},
      args.findSome? (fun | .keyword k v => if k == p then some v else none | _ => none) = some v →
      ∃ k, Argument.keyword k v ∈ args
  | [], _, h => by simp at h
  | x :: xs, v, h => by
    rw [List.findSome?_cons] at h
    split at h
    · rename_i w hw
      cases h
      cases x with
      | pos _ => simp at hw
      | keyword k u =>
        simp only at hw
        split at hw
        · cases hw; exact ⟨k, by simp⟩
        · cases hw
    · obtain ⟨k, hk⟩ := findSome_keyword h
      exact ⟨k, List.mem_cons_of_mem _ hk⟩

private theorem operands_args {params : List (Name × Nat)} {args : List Argument} {key : Name}
    {v : Value}
    (h : (key, some v) ∈ params.map fun (p, i) =>
      (p, (args.filterMap fun | .pos v => some v | _ => none)[i]? <|>
        args.findSome? fun | .keyword k v => if k == p then some v else none | _ => none)) :
    Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args := by
  obtain ⟨⟨p, i⟩, -, he⟩ := List.mem_map.1 h
  simp only [Prod.mk.injEq] at he
  obtain ⟨rfl, he⟩ := he
  cases hp : (args.filterMap fun | .pos v => some v | _ => none)[i]? with
  | some w =>
    rw [hp] at he
    cases he
    left
    have := List.mem_of_getElem? hp
    rw [List.mem_filterMap] at this
    obtain ⟨x, hx, hxv⟩ := this
    cases x with
    | pos u => cases hxv; exact hx
    | keyword _ _ => cases hxv
  | none =>
    rw [hp] at he
    exact .inr (findSome_keyword he)

theorem tileOp_operand {s : Statement} {c : TileOpCall} (h : s.tileOp = .ok c)
    {key : Name} {v : Value} (hm : (key, some v) ∈ c.operands) :
    ∃ n args, s = .invoke n args ∧ (Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args) := by
  cases s
  all_goals simp only [Statement.tileOp, bind, Except.bind, pure, Except.pure] at h
  all_goals repeat' split at h
  all_goals first
    | (cases h; exact ⟨_, _, rfl, operands_args hm⟩)
    | (simp at h)

/-- UNSIGNED (#2804 P17). Every operand of a bound tile call is an operand of its statement. -/
theorem tileOpAt_operand {s : Statement} {mode : Mode} {c : TileOpCall} (h : s.tileOpAt mode = .ok c)
    {key : Name} {v : Value} (hm : (key, some v) ∈ c.operands) :
    ∃ n args, s = .invoke n args ∧ (Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args) := by
  cases mode with
  | tileLang => rw [Statement.tileOpAt_tileLang] at h; exact tileOp_operand h hm
  | tileScale =>
    unfold Statement.tileOpAt at h
    cases s
    all_goals simp only [bind, Except.bind, pure, Except.pure,
      show (Mode.tileScale == Mode.tileLang) = Bool.false from rfl, Bool.false_eq_true, if_false] at h
    all_goals repeat' split at h
    all_goals first
      | (cases h; exact ⟨_, _, rfl, operands_args hm⟩)
      | (simp at h)

theorem operandsStore_of_tileOpAt {N : List Name} {Q : Addr → Prop} {names : List (Name × Scalar)}
    {s : Statement} {mode : Mode} {c : TileOpCall} (hs : StoreHome N Q names)
    (hN : s.storeNames ⊆ N) (h : s.tileOpAt mode = .ok c) : OperandsStore Q names c := by
  intro key v hm n hn r hr
  obtain ⟨m, args, rfl, hv⟩ := tileOpAt_operand h hm
  exact hs n r hr (hN (by simpa [Statement.storeNames] using mem_argHeadNames hv hn))

/-- UNSIGNED (#2804 P17). `ContractsStore` from one `BuilderStores` fact per library entry. -/
theorem contractsStore_of_builders {N : List Name} {Q : Addr → Prop} {ctx : Worker}
    {lib : Ops.Library} (h : ∀ n B, lib n = some B → BuilderStores Q ctx.agent B) :
    ContractsStore N Q ctx lib := by
  intro f s k hs hN hk
  simp only [contractFor] at hk
  obtain ⟨call, hc, hk⟩ := bind_ok hk
  split at hk
  · rename_i B hB
    exact h _ B hB f.names call k (operandsStore_of_tileOpAt hs hN hc) hk
  · cases hk

/-- UNSIGNED (#2804 P17). **`ContractsStore` for the per-thread library.** -/
theorem threadLibraryAt_contractsStore {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
    (ctx : Worker) (mode : Mode) (support : Ops.GemmSupport) (R : VeriTile.Triton.RoundingModel)
    (plan : Ops.FillPlan) : ContractsStore N Q ctx (Ops.threadLibraryAt mode support R plan) :=
  contractsStore_of_builders fun n B h => threadLibraryAt_builderStores hQ mode support R plan n B h

/-- UNSIGNED (#2804 P17). `ContractsStore` for the pinned library. -/
theorem libraryAt_contractsStore {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
    (ctx : Worker) (mode : Mode) (support : Ops.GemmSupport) (R : VeriTile.Triton.RoundingModel) :
    ContractsStore N Q ctx (Ops.libraryAt mode support R) :=
  contractsStore_of_builders fun n B h => libraryAt_builderStores hQ mode support R n B h

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec Expr

/-- UNSIGNED (#2804 P17). The frame part of a walk keeps `StoreHome` and writes only `Q`. -/
def WalkStores (N : List Name) (Q : Addr → Prop) (W : Walk) : Prop := FxStores N Q W.fx

namespace WalkStores
variable {N : List Name} {Q : Addr → Prop}

theorem leaf (chk : Frame → Except String Unit) (r : List Statement) :
    WalkStores N Q (Walk.leaf chk r) := by
  unfold WalkStores; rw [Walk.leaf_fx]
  exact FxStores.cond fun _ _ => FxStores.ok

theorem fail (e : String) : WalkStores N Q (Walk.fail e) := by
  unfold WalkStores; rw [Walk.fail_fx]; exact FxStores.fail e

theorem seq {A : Fx} {W : Walk} (hA : FxStores N Q A) (hW : WalkStores N Q W) :
    WalkStores N Q (Walk.seq A W) := by
  unfold WalkStores; rw [Walk.seq_fx]; exact FxStores.seq hA hW

theorem cond {α : Type} {g : Frame → Except String α} {G : Frame → Set Addr} {k : α → Walk}
    (hk : ∀ x, (∃ f, g f = .ok x) → WalkStores N Q (k x)) : WalkStores N Q (Walk.cond g G k) := by
  unfold WalkStores; rw [Walk.cond_fx]; exact FxStores.cond hk

end WalkStores

open private store from VeriTile.TileLang.Scale.Cursor in
/-- UNSIGNED (#2804 P17). The pending write-back stores only into a non-global cell. -/
theorem writeback_stores {N : List Name} {Q : Addr → Prop}
    (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p) (ctx : Worker) (pending : Option LocalWord) :
    FxStores N Q (LocalWord.writeback ctx pending) := by
  unfold LocalWord.writeback
  split
  · exact FxStores.ok
  split
  · split
    · rename_i hth hsp
      refine ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ p hp => ?_⟩
      simp only [store, Set.mem_singleton_iff] at hp
      subst hp
      exact hL _ fun q h => by rw [hsp] at h; cases h
    · exact FxStores.fail _
  · exact FxStores.fail _

section
variable {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
  (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
include hQ hL

theorem checkedEffect_stores {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ N) : FxStores N Q (p.checkedEffect ctx layout lib) := by
  unfold Cursor.checkedEffect Cursor.effect
  refine FxStores.seq ?_ (FxStores.cond fun _ _ => FxStores.ok)
  split
  · exact FxStores.fail _
  · rename_i code hc
    have : code = p.code := by
      unfold Cursor.localPrefix at hc
      split at hc
      · cases hc
      · cases hc; rfl
    subst this
    exact FxStores.seq (writeback_stores hL _ _)
      (stmtsFx_stores hQ hL ctx hk _ fun _ h => hN (Statement.storeNamesL_takeWhile _ _ h))

theorem flat_stores {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ N) : WalkStores N Q (Nested.flat ctx layout p lib) := by
  have h := checkedEffect_stores hQ hL hk layout p hN
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

end

namespace Unroll

theorem storeHome_enter {N : List Name} {Q : Addr → Prop} {f : Frame} (h : StoreHome N Q f.names)
    (i : Name) (v : Nat) : StoreHome N Q (enter f i v).names := by
  intro n r hm hn
  simp only [enter, List.mem_cons] at hm
  rcases hm with hm | hm
  · simp at hm
  · exact h n r hm hn

theorem scopeW_stores {N : List Name} {Q : Addr → Prop} {i : Name} {v : Nat} {W : Walk}
    {κ : Frame → List Statement → Walk} (hW : WalkStores N Q W)
    (hκ : ∀ g r, WalkStores N Q (κ g r)) : WalkStores N Q (scopeW i v W κ) where
  keeps f f' h hr := by
    obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
    obtain ⟨gr, -, hk⟩ := bind_ok hfr
    exact (hκ gr.1 gr.2).keeps { f with memory := gr.1.memory } fr.1 h
      (by show Prod.fst <$> _ = _; rw [hk]; rfl)
  writes f h p hp := by
    simp only [Walk.fx, scopeW, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hW.writes _ (storeHome_enter h i v) p hp
    · split at hp
      · rename_i gr _
        exact (hκ gr.1 gr.2).writes { f with memory := gr.1.memory } h p hp
      · simp at hp

theorem dynK_stores {N : List Name} {Q : Addr → Prop} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkStores N Q K)
    (hB : WalkStores N Q Wb) : ∀ vs, WalkStores N Q (dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => scopeW_stores hB fun g r => by
      cases r with
      | nil => exact dynK_stores hK hB vs
      | cons t S =>
        simp only [iterCont]
        split
        · exact WalkStores.cond fun _ _ => WalkStores.leaf _ _
        · exact WalkStores.fail _

theorem dynamicCells?_storeNames {cells signals : List Name} {s : Statement} {l : LoopForm}
    {i : Name} {B : List Statement} (h : dynamicCells? cells signals s = some (l, i, B)) :
    Statement.storeNamesL B ⊆ s.storeNames := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals exact fun _ hx => by simpa [Statement.storeNames] using hx
  | _ => simp [dynamicCells?] at h

theorem dynamic_storeNames {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : dynamic? signals s = some (l, i, B)) :
    Statement.storeNamesL B ⊆ s.storeNames :=
  dynamicCells?_storeNames h

section
variable {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
  (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
include hQ hL

/-- UNSIGNED (#2804 P17). **(1), the walk.** The walk of a cursor whose remaining code stores
only to names in `N` keeps `StoreHome` and writes only cells in `Q`. -/
theorem walk_stores {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ N) : WalkStores N Q (walk ctx layout p lib) := by
  unfold walk
  split
  · refine WalkStores.seq (writeback_stores hL _ _) ?_
    refine walkL_rec ctx p.signals (check ctx layout p) lib
      (fun W l => Statement.storeNamesL l ⊆ N → WalkStores N Q W)
      (fun s after _ _ => WalkStores.leaf _ _)
      (fun e _ _ => WalkStores.fail e)
      (fun s _ _ hK hN => WalkStores.seq
        (stmtFx_stores hQ hL ctx hk s fun _ h => hN (by simp [Statement.storeNamesL, h]))
        (hK fun _ h => hN (by simp [Statement.storeNamesL, h])))
      (fun c yes no after K k hb hv hP hN => ?_)
      (fun s after K l i B hd hK hB hN => WalkStores.cond fun vs _ =>
        dynK_stores (hK fun _ h => hN (by simp [Statement.storeNamesL, h]))
          (hB fun _ h => hN (by simp [Statement.storeNamesL, dynamicCells?_storeNames hd h])) vs)
      (fun _ => WalkStores.leaf _ _) p.todo [] _ (fun _ => WalkStores.leaf _ _)
      (by simpa using hN)
    refine WalkStores.cond fun v _ => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      refine hP b fun x hx => hN ?_
      rw [Statement.storeNamesL_append] at hx
      simp only [Statement.storeNamesL, Statement.storeNames, List.mem_append] at hx ⊢
      cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at hx <;>
        tauto
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkStores.fail _
  · exact flat_stores hQ hL hk layout p hN

end

/-- UNSIGNED (#2804 P17). The cells a store to a name in `N` may write, from the names `names`,
together with every non-global cell. -/
def StoreCells (names : List (Name × Scalar)) (N : List Name) : Set Addr :=
  {p | (∃ n ∈ N, ∃ r, (n, Scalar.region r) ∈ names ∧ p.space = r.base.space ∧
      p.region = r.base.region) ∨ ∀ q, p.space ≠ .global q}

theorem storeCells_baseClosed (names : List (Name × Scalar)) (N : List Name) :
    BaseClosed (· ∈ StoreCells names N) := by
  rintro p q hs hr (⟨n, hn, r, hm, h1, h2⟩ | h)
  · exact .inl ⟨n, hn, r, hm, hs.trans h1, hr.trans h2⟩
  · exact .inr fun q' => hs ▸ h q'

theorem storeHome_storeCells (names : List (Name × Scalar)) (N : List Name) :
    StoreHome N (· ∈ StoreCells names N) names :=
  fun n r hm hn => .inl ⟨n, hn, r, hm, rfl, rfl⟩

/-- UNSIGNED (#2804 P17). **(1), the segment.** Every write of the program segment at a cursor
`p` is a cell of a buffer bound in `p.names` to a name the remaining code stores to, or a
non-global cell, in every state. -/
theorem program_segment_writes {ctx : Worker} {lib : Ops.Library}
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hk : ContractsStore (Statement.storeNamesL p.todo)
      (· ∈ StoreCells p.names (Statement.storeNamesL p.todo)) ctx lib) (σ : DistState) :
    ∀ q ∈ ((program ctx layout lib).segment (.ok p)).writes σ,
      q ∈ StoreCells p.names (Statement.storeNamesL p.todo) := by
  intro q hq
  have h := walk_stores (storeCells_baseClosed _ _) (fun _ h => .inr h) hk layout p (fun _ h => h)
  exact h.writes { p.frame (.single default) with memory := σ } (storeHome_storeCells _ _) q hq

/-- UNSIGNED (#2804 P17). **(1)** for the per-thread library: `ContractsStore` discharged. -/
theorem program_segment_writes_thread (ctx : Worker) (mode : Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : Ops.FillPlan)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (σ : DistState) :
    ∀ q ∈ ((program ctx layout (Ops.threadLibraryAt mode support R plan)).segment (.ok p)).writes σ,
      q ∈ StoreCells p.names (Statement.storeNamesL p.todo) :=
  program_segment_writes layout p
    (threadLibraryAt_contractsStore (storeCells_baseClosed _ _) ctx mode support R plan) σ

/-- UNSIGNED (#2804 P17). **(3), the walk's frame.** A run of the walk at a cursor whose
names are `Home` (and `StoreHome`) ends in a frame whose names are `Home` (and
`StoreHome`): the names the continuation cursor starts from. -/
theorem walk_keeps {symm : Triton.RegionName → Bool} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hs : Home symm ctx.agent p.names) {σ : DistState} {fr : Frame × List Statement}
    (hr : (walk ctx layout p lib).run (p.frame σ) = .ok fr) : Home symm ctx.agent fr.1.names :=
  (walk_home hk ha layout p).keeps (p.frame σ) fr.1 hs
    (by show Prod.fst <$> _ = _; rw [hr]; rfl)

theorem walk_keeps_stores {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
    (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsStore N Q ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : Statement.storeNamesL p.todo ⊆ N) (hs : StoreHome N Q p.names)
    {σ : DistState} {fr : Frame × List Statement}
    (hr : (walk ctx layout p lib).run (p.frame σ) = .ok fr) : StoreHome N Q fr.1.names :=
  (walk_stores hQ hL hk layout p hN).keeps (p.frame σ) fr.1 hs
    (by show Prod.fst <$> _ = _; rw [hr]; rfl)

end Unroll

end VeriTile.TileLang.Scale

/-! ## (2) Event write footprints and the machine frame -/

namespace VeriTile.Dist

/-- UNSIGNED (#2804 P17). The cells an event may write when it fires: a store or update of its
cell, or a bump of a memory word. -/
def Event.writeCells : Event → Set Addr
  | .access .store p _ => {p}
  | .access .update p _ => {p}
  | .bump b => {p | b.counter = .word p}
  | _ => ∅

open private bumpMem from VeriTile.Dist.Exec in
private theorem bumpMem_frame {w : CellWrites} {s : DistState} {b : Bump} {old : Nat} {q : Addr}
    (hq : ∀ p, b.counter = .word p → q ≠ p) : (bumpMem w s b old).cell q = s.cell q := by
  unfold_private VeriTile.Dist.Exec VeriTile.Dist.bumpMem
  split
  · rename_i p hp
    exact w.read_other _ _ _ _ (hq p hp)
  · rfl

/-- UNSIGNED (#2804 P17). A fired member changes no cell outside its event's write cells. -/
theorem Fire.cell_frame {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pending : List Outstanding} {v : Option VeriTile.Triton.MemCell} (hf : Fire l s x mem pending v) {q : Addr}
    (hq : q ∉ x.event.writeCells) : mem.cell q = s.mem.cell q := by
  cases hf with
  | load => rfl
  | store a p m v => exact l.cells.read_other _ _ _ _ (by simpa [Event.writeCells] using hq)
  | update a p m f => exact l.cells.read_other _ _ _ _ (by simpa [Event.writeCells] using hq)
  | fence => rfl
  | wait => rfl
  | bump a b old _ =>
    exact bumpMem_frame fun p hp h => hq (by subst h; exact hp)
  | discardAdd a p n m old _ =>
    exact l.cells.read_other _ _ _ _ (by simpa [Event.writeCells] using hq)
  | initiate => rfl

/-- UNSIGNED (#2804 P17). **(2), group firings.** A group changes no cell outside the write
cells of its members. -/
theorem FireGroup.cell_frame {P : Type} {l : Launch P} {a : Agent} {s : Machine}
    {es : List Emission} {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)}
    (hf : FireGroup l a s es final vs) {q : Addr} (hq : ∀ x ∈ es, q ∉ x.event.writeCells) :
    final.mem.cell q = s.mem.cell q := by
  induction hf with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    rw [ih fun y hy => hq y (by simp [hy])]
    exact fire.cell_frame (hq _ (by simp))

private theorem foldl_put_frame (w : CellWrites) {q : Addr} :
    ∀ (L : List (Addr × VeriTile.Triton.MemCell)) (acc : DistState), (∀ e ∈ L, q ≠ e.1) →
      (L.foldl (fun acc (e : Addr × VeriTile.Triton.MemCell) => w.put acc e.1 e.2) acc).cell q =
        acc.cell q
  | [], _, _ => rfl
  | e :: L, acc, h => by
    simp only [List.foldl_cons]
    rw [foldl_put_frame w L _ fun e' he' => h e' (by simp [he'])]
    exact w.read_other _ _ _ _ (h e (by simp))

open private deliverMemory from VeriTile.Dist.Exec in
/-- UNSIGNED (#2804 P17). **(2), deliveries.** A delivery changes only the transfer's
destinations and its completion word. -/
theorem deliver_cell_frame {w : CellWrites} {s : Machine} {o : Outstanding} {b : Bump} {old : Nat}
    {q : Addr} (hd : q ∉ o.transfer.dst) (hb : ∀ p, b.counter = .word p → q ≠ p) :
    (deliverMemory w s o b old).cell q = s.mem.cell q := by
  unfold_private VeriTile.Dist.Exec VeriTile.Dist.deliverMemory
  simp only
  rw [bumpMem_frame hb]
  exact foldl_put_frame w _ s.mem fun e he h => hd (by rw [h]; exact (List.of_mem_zip he).1)

/-- UNSIGNED (#2804 P17). **(2), every step.** With sound segments at the ready pcs of `s`, a
step changes a cell only as a write of a ready agent's segment, a write cell of a waiting
agent's group, or a destination or completion word of a pending transfer. Soundness is asked
only at ready pcs, since a run gives it only at reachable ones. -/
theorem step_cell_frame {P : Type} {l : Launch P} {s t : Config P} {c : Choice}
    (hsound : ∀ a pc, s.pc a = some (.ready pc) → ((l.program a).segment pc).FootprintSound)
    (hs : step l s c t) (q : Addr)
    (hseg : ∀ a pc, s.pc a = some (.ready pc) → q ∉ ((l.program a).segment pc).writes s.mem)
    (hgrp : ∀ a h tl k, s.pc a = some (.waiting h tl k) → ∀ x ∈ h :: tl, q ∉ x.event.writeCells)
    (hdel : ∀ o ∈ s.pending, q ∉ o.transfer.dst ∧
      ∀ b, o.transfer.completion = some b → ∀ p, b.counter = .word p → q ≠ p) :
    t.mem.cell q = s.mem.cell q := by
  cases hs with
  | segment atPC code _ _ success =>
    subst code
    exact (hsound _ _ atPC).frame _ _ success q (hseg _ _ atPC)
  | fire atPC _ events => exact events.cell_frame (hgrp _ _ _ _ atPC)
  | @deliver pre post o b old outstanding bound _ _ _ _ _ =>
    have ho := hdel o (by rw [outstanding]; simp)
    exact deliver_cell_frame ho.1 (ho.2 _ bound)

/-- UNSIGNED (#2804 P17b). A fired member other than an initiation keeps the pending
transfers. -/
theorem Fire.pending_eq {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pending : List Outstanding} {v : Option VeriTile.Triton.MemCell} (hf : Fire l s x mem pending v)
    (hx : ∀ t, x.event ≠ .initiate t) : pending = s.pending := by
  cases hf with
  | initiate a t _ => exact absurd rfl (hx t)
  | _ => rfl

theorem FireGroup.pending_eq {P : Type} {l : Launch P} {a : Agent} {s : Machine}
    {es : List Emission} {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)}
    (hf : FireGroup l a s es final vs) (hx : ∀ x ∈ es, ∀ t, x.event ≠ .initiate t) :
    final.pending = s.pending := by
  induction hf with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    exact (ih fun y hy => hx y (by simp [hy])).trans (fire.pending_eq (hx _ (by simp)))

/-- UNSIGNED (#2804 P17b). **(5), no pending transfer.** A step from a configuration with no
pending transfer, whose waiting groups initiate none, leaves none pending (so `hdel` of
`step_cell_frame` holds vacuously). That every waiting group of every reachable configuration
initiates none is a run invariant of the launch; for the cuts of `T.st`, `T.ld`, the waits,
`T.sync_threads`, `T.sync_blocks` and `T.barrier_blocks` the event shapes of their specs give
it (`Cursor.resolveSt_spec`, `resolveLd_spec`, `resolveWait_spec`, `resolveBlockBarrier_spec`,
`resolveRendezvous_spec`). -/
theorem step_pending_nil {P : Type} {l : Launch P} {s t : Config P} {c : Choice}
    (hs : step l s c t) (h0 : s.pending = [])
    (hgrp : ∀ a h tl k, s.pc a = some (.waiting h tl k) → ∀ x ∈ h :: tl, ∀ tr, x.event ≠ .initiate tr) :
    t.pending = [] := by
  cases hs with
  | segment => exact h0
  | fire atPC _ events => exact (events.pending_eq (hgrp _ _ _ _ atPC)).trans h0
  | deliver outstanding => rw [h0] at outstanding; simp at outstanding

end VeriTile.Dist

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec Expr

/-! ## (2) The `T.st` event -/

open private scaleArg? from VeriTile.TileLang.DSL.Accepted in
theorem scaleArg_mem {args : List Argument} {key : Name} {i : Nat} {v : Value}
    (h : scaleArg? args key i = some v) :
    Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args := by
  revert h
  unfold_private VeriTile.TileLang.DSL.Accepted VeriTile.TileLang.scaleArg?
  intro h
  split at h
  · cases h; exact .inl (List.mem_of_getElem? ‹_›)
  · exact .inr (findSome_keyword h)

theorem peer_region {a : Agent} {names : List (Name × Scalar)} {b p : Addr} {pe : Option Int}
    (h : MemCut.peer a names b pe = .ok p) : p.region = b.region := by
  unfold MemCut.peer at h
  split at h
  all_goals simp only [bind, Except.bind, pure, Except.pure] at h
  all_goals repeat' split at h
  all_goals first | (cases h; rfl) | (simp at h)

theorem memCell_from {q : Cursor} {v : Value} {r : Region} (h : q.memCell v = .ok r) :
    ∃ n cs view, v = .index n cs ∧ (n, Scalar.region view) ∈ q.names ∧
      r.base.region = view.base.region := by
  unfold Cursor.memCell at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp at h; done)
    | skip
  all_goals (try cases h)
  all_goals
    rename_i hd _
    exact ⟨_, _, _, rfl, mem_of_lookup ‹_›, (select_base hd).2⟩

/-- UNSIGNED (#2804 P17). **(2), `T.st`.** A successful `T.st` cut emits one event, whose
write cells lie in the region of a buffer bound in the cursor's names to a name the call's
operands name, and continues with the cursor itself (so its names are kept). -/
theorem resolveSt_writes {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveSt a args = .ok n) :
    ∃ x, n = .emitGroup x [] (fun _ => .ok q) ∧ ∀ p ∈ x.event.writeCells,
      ∃ m ∈ argHeadNames args, ∃ r, (m, Scalar.region r) ∈ q.names ∧ p.region = r.base.region := by
  obtain ⟨dst, r, pe, p, mo, cell, hdst, hmc, hpeer, rfl⟩ := Cursor.resolveSt_spec h
  refine ⟨_, rfl, fun p' hp => ?_⟩
  simp only [Event.writeCells, Set.mem_singleton_iff] at hp
  subst hp
  obtain ⟨m, cs, view, rfl, hm, hr⟩ := memCell_from hmc
  exact ⟨m, mem_argHeadNames (scaleArg_mem hdst) rfl, view, hm, (peer_region hpeer).trans hr⟩

end VeriTile.TileLang.Scale

/-! ## P17b: the continuations of the cuts (#2804 P17b, for K23 #2597) -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec Expr

/-- UNSIGNED (#2804 P17b). Every buffer that `names'` binds, `names` binds too. -/
def RegionsIn (names names' : List (Name × Scalar)) : Prop :=
  ∀ n r, (n, Scalar.region r) ∈ names' → (n, Scalar.region r) ∈ names

namespace RegionsIn

theorem refl (names : List (Name × Scalar)) : RegionsIn names names := fun _ _ h => h

theorem storeHome {N : List Name} {Q : Addr → Prop} {names names' : List (Name × Scalar)}
    (h : RegionsIn names names') (hs : StoreHome N Q names) : StoreHome N Q names' :=
  fun n r hm hn => hs n r (h n r hm) hn

theorem home {symm : Triton.RegionName → Bool} {a : Agent} {names names' : List (Name × Scalar)}
    (h : RegionsIn names names') (hs : Home symm a names) : Home symm a names' :=
  fun n r hm => hs n r (h n r hm)

theorem cons_integer {names : List (Name × Scalar)} (n : Name) (z : Int) :
    RegionsIn names ((n, .integer z) :: names) := by
  intro m r h
  simpa using h

end RegionsIn

theorem storeNamesL_tail {s : Statement} {l : List Statement} {N : List Name}
    (h : Statement.storeNamesL (s :: l) ⊆ N) : Statement.storeNamesL l ⊆ N :=
  fun _ hm => h (by simp [Statement.storeNamesL, hm])

namespace Cursor

theorem resolveSt_todo {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (s :: q.todo) ⊆ N) (h : q.resolveSt a args = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N ∧ RegionsIn q.names q'.names) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact ⟨storeNamesL_tail hN, RegionsIn.refl _⟩

theorem callNames_literal (i : Int) : (MemCut.literal i).callNames = [] := by
  unfold MemCut.literal
  split <;> rfl

theorem resolveLd_todo {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (.invoke `T.ld args :: q.todo) ⊆ N) (h : q.resolveLd a args = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N ∧ RegionsIn q.names q'.names) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := loadValue_literal hl
  refine ⟨fun m hm => hN ?_, RegionsIn.refl _⟩
  have hd : dn ∈ argHeadNames args := mem_argHeadNames (scaleArg_mem hv) rfl
  simp only [Statement.storeNamesL, Statement.storeNames, Place.storeName, callNames_literal,
    List.mem_append, List.mem_singleton, List.append_nil] at hm ⊢
  rcases hm with rfl | hm
  · exact .inl hd
  · exact .inr hm

theorem resolveWait_todo {q : Cursor} {s : Statement} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (s :: q.todo) ⊆ N) (h : q.resolveWait a rel args layout = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N ∧ RegionsIn q.names q'.names) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := resolveWait_spec h
  intro vs x hx
  cases hx
  exact ⟨storeNamesL_tail hN, RegionsIn.refl _⟩

theorem resolveBlockBarrier_todo {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (s :: q.todo) ⊆ N) (h : q.resolveBlockBarrier s a = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N ∧ RegionsIn q.names q'.names) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  refine ⟨?_, RegionsIn.cons_integer _ _⟩
  show Statement.storeNamesL (if k % 2 = 0 then s :: q.todo else q.todo) ⊆ N
  split
  · exact hN
  · exact storeNamesL_tail hN

theorem resolveRendezvous_todo {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (s :: q.todo) ⊆ N) (h : q.resolveRendezvous s a release m = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N ∧ RegionsIn q.names q'.names) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact ⟨hN, RegionsIn.cons_integer _ _⟩
  · intro vs y hy
    cases hy
    refine ⟨?_, fun n' r hr => ?_⟩
    · show Statement.storeNamesL (if x.phase % 2 = 0 then s :: q.todo else q.todo) ⊆ N
      split
      · exact hN
      · exact storeNamesL_tail hN
    · simpa [withWords, rendezvousNext] using hr

theorem guardCut_todo {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (s :: q.todo) ⊆ N) (h : q.guardCut s a p reading mode = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N ∧ RegionsIn q.names q'.names) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  refine ⟨fun m hm => hN ?_, RegionsIn.refl _⟩
  simp only [Statement.storeNamesL_append, List.mem_append] at hm
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  all_goals
    cases b <;> simp only [Statement.storeNamesL, Statement.storeNames, Statement.storeNamesL_append,
      List.mem_append, if_true, if_false, Bool.false_eq_true, List.append_nil,
      List.not_mem_nil, false_or] at hm ⊢ <;> tauto

theorem storeNamesL_dropWhile (q : Statement → Bool) :
    ∀ l : List Statement, Statement.storeNamesL (l.dropWhile q) ⊆ Statement.storeNamesL l
  | [] => fun _ h => h
  | s :: ss => by
    simp only [List.dropWhile]
    split
    · intro x hx
      simp only [Statement.storeNamesL, List.mem_append]
      exact .inr (storeNamesL_dropWhile q ss hx)
    · exact fun _ h => h

open private resolveAtom from VeriTile.TileLang.Scale.Cursor in
theorem resolveAtom_todo {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (h : resolveAtom q s a args layout = .ok n) : Conts (fun q' => q'.todo = q.todo) n := by
  revert h
  unfold_private VeriTile.TileLang.Scale.Cursor VeriTile.TileLang.Scale.Cursor.resolveAtom
  intro h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first | (cases h; done) | skip
  all_goals (try simp only [Except.ok.injEq] at h)
  all_goals (try subst h)
  all_goals first
    | (rename_i hc
       obtain ⟨-, kg, rfl, hk, -⟩ := atomAdd_shape hc
       intro vs x hx
       obtain ⟨w, hw⟩ := hk vs x hx
       cases hw
       rfl)
    | (rename_i hc
       obtain ⟨e, k, rfl, hw⟩ := atomCut_workRuns hc
       intro vs x hx
       exact (hw vs x hx).1)

open private step_conts from VeriTile.TileLang.Scale.PutCutMeta in
theorem resolvePutWarp_todo {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (s :: q.todo) ⊆ N) (h : q.resolvePutWarp s a args = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n := by
  obtain ⟨_, _, _, _, _, _, _, _, hs⟩ := resolvePutWarp_spec h
  have hc := step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
  intro vs x hx
  rcases hc vs x hx with ⟨k, v, rfl⟩ | rfl
  · exact hN
  · exact storeNamesL_tail hN

theorem resolvePutWarpVec_todo {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL (s :: q.todo) ⊆ N) (h : q.resolvePutWarpVec s a args = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n := by
  obtain ⟨_, _, t, P, c, k, -, -, -, hs⟩ := resolvePutWarpVec_spec h
  unfold PutVec.step at hs
  simp only [bind, Except.bind, pure, Except.pure] at hs
  repeat' (split at hs)
  all_goals first | (cases hs; done) | skip
  all_goals cases hs
  · intro vs x hx
    match vs, hx with
    | [some c], hx =>
      simp only [PutCut.loadResult] at hx
      split at hx
      · cases hx; exact hN
      · cases hx
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    exact hN
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    exact storeNamesL_tail hN

private theorem conts_mono {P P' : Cursor → Prop} {n : Next (Except String Cursor)}
    (h : ∀ x, P x → P' x) (hn : Conts P n) : Conts P' n := by
  cases n with
  | finish => trivial
  | emitGroup _ _ k => exact fun vs x hx => h x (hn vs x hx)

open private resolveGuard from VeriTile.TileLang.Scale.Cursor in
theorem resolveGuard_guardCut {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {cond : Value}
    {n : Next (Except String Cursor)} (h : resolveGuard q s a layout cond = .ok n) :
    ∃ p reading mode, q.guardCut s a p reading mode = .ok n := by
  revert h
  unfold_private VeriTile.TileLang.Scale.Cursor VeriTile.TileLang.Scale.Cursor.resolveGuard
  intro h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first | cases h | exact ⟨_, _, _, h⟩

/-- UNSIGNED (#2804 P17b). **The continuation's code, one cut.** Every continuation of a
cut at site `s` stores only to names that `s` and the rest `q.todo` store to. -/
theorem resolveCut_todo {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    {N : List Name} (hN : Statement.storeNamesL (s :: q.todo) ⊆ N)
    (h : q.resolveCut s a layout = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n := by
  have tl := storeNamesL_tail hN
  have fst : ∀ {P : Cursor → Prop}, Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N ∧ P q') n →
      Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n := conts_mono fun _ h => h.1
  have atom : Conts (fun q' => q'.todo = q.todo) n →
      Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n :=
    conts_mono fun x hx => by rw [hx]; exact tl
  unfold resolveCut at h
  split at h
  all_goals first
    | with_reducible exact atom (resolveAtom_todo h)
    | with_reducible exact (resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => fst (guardCut_todo hN hg)
    | with_reducible exact fst (resolveSt_todo hN h)
    | with_reducible exact fst (resolveLd_todo hN h)
    | with_reducible exact fst (resolveWait_todo hN h)
    | with_reducible exact fst (resolveBlockBarrier_todo hN h)
    | with_reducible exact fst (resolveRendezvous_todo hN h)
    | (split at h
       · exact resolvePutWarpVec_todo hN h
       · exact resolvePutWarp_todo hN h)
    | cases h

/-- UNSIGNED (#2804 P17b). The sites whose continuations bind a buffer only where the cursor
does: all but `T.atom_add` (whose scalar result binding is not covered here) and
`T.put_warp` (whose loaded value is bound under a reserved name). -/
def _root_.VeriTile.TileLang.Statement.namesCut : Statement → Bool
  | .invoke `T.atom_add _ | .assign _ (.call `T.atom_add _) | .assign _ (.call `atom_add _)
  | .invoke `T.put_warp _ => Bool.false
  | _ => Bool.true

/-- UNSIGNED (#2804 P17b). **`StoreHome` and `Home` through one cut.** For every site but
`T.atom_add` and `T.put_warp`, every buffer a continuation binds, the cursor binds, so
`RegionsIn.storeHome` and `RegionsIn.home` carry both through the cut. -/
theorem resolveCut_names {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hs : s.namesCut = Bool.true) (h : q.resolveCut s a layout = .ok n) :
    Conts (fun q' => RegionsIn q.names q'.names) n := by
  have hN : Statement.storeNamesL (s :: q.todo) ⊆ Statement.storeNamesL (s :: q.todo) := fun _ h => h
  have snd : ∀ {P : Cursor → Prop}, Conts (fun q' => P q' ∧ RegionsIn q.names q'.names) n →
      Conts (fun q' => RegionsIn q.names q'.names) n := conts_mono fun _ h => h.2
  unfold resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => snd (guardCut_todo hN hg)
    | with_reducible exact snd (resolveSt_todo hN h)
    | with_reducible exact snd (resolveLd_todo hN h)
    | with_reducible exact snd (resolveWait_todo hN h)
    | with_reducible exact snd (resolveBlockBarrier_todo hN h)
    | with_reducible exact snd (resolveRendezvous_todo hN h)
    | cases h

theorem emitActions_todo (a : Agent) :
    ∀ ops, Conts (fun q' => q'.todo = [] ∧ q'.names = []) (emitActions a ops)
  | [] => trivial
  | .issue _ _ :: _ => by
    intro vs x hx
    cases hx
    exact ⟨rfl, rfl⟩
  | .copy _ _ :: _ => by
    intro vs x hx
    dsimp only at hx
    split at hx
    · cases hx
      exact ⟨rfl, rfl⟩
    · cases hx

/-- UNSIGNED (#2804 P17b). The continuation's code after `cutAfter`. -/
theorem cutAfter_todo {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Frame} {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL p.todo ⊆ N) (h : p.cutAfter ctx layout f = .ok n) :
    Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n := by
  unfold cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_todo (fun m hm => hN ?_) h
    rw [todo_split, Statement.storeNamesL_append, hr]
    exact List.mem_append_right _ hm
  · cases h
  · obtain ⟨ops, -, hk⟩ := bind_ok h
    cases hk
    exact conts_mono (fun x hx => by rw [hx.1]; exact fun _ h => by simp [Statement.storeNamesL] at h)
      (emitActions_todo _ ops)

/-- UNSIGNED (#2804 P17b). The continuation's names after `cutAfter`, at a site of
`namesCut`: every buffer they bind, `f` binds. -/
theorem cutAfter_names {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Frame} {n : Next (Except String Cursor)}
    (hs : ∀ s ss, p.rest = s :: ss → s.namesCut = Bool.true) (h : p.cutAfter ctx layout f = .ok n) :
    Conts (fun q' => RegionsIn f.names q'.names) n := by
  unfold cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    exact resolveCut_names (hs s ss hr) h
  · cases h
  · obtain ⟨ops, -, hk⟩ := bind_ok h
    cases hk
    exact conts_mono (fun x hx => by intro m r hm; rw [hx.2] at hm; cases hm) (emitActions_todo _ ops)

/-- UNSIGNED (#2804 P17b). **(4), word releases.** A group of `T.sync_blocks(n)` or
`T.barrier_blocks(n)` is a singleton. A word release writes one cell of the region of the
buffer `n` is bound to; an arrival bumps a rendezvous counter and a return waits, so they write
no cell. -/
theorem resolveRendezvous_writes {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {n : Name} {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveRendezvous s a release n = .ok (.emitGroup x xs k)) :
    xs = [] ∧ ∀ p ∈ x.event.writeCells,
      ∃ r, (n, Scalar.region r) ∈ q.names ∧ p.region = r.base.region := by
  obtain ⟨y, hy, -, ⟨m, hm, he⟩ | ⟨-, he⟩⟩ := resolveRendezvous_spec h
  · simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    refine ⟨rfl, fun p hp => ?_⟩
    have hs := rendezvousSite_spec hy
    obtain ⟨d, -, hd⟩ := releases_spec y a hs.2.2.2.2.2.2.2.2.2.2.2 _ (nextRelease_mem hm)
    subst hd
    simp only [Event.writeCells, Set.mem_setOf_eq, Counter.word.injEq] at hp
    subst hp
    exact ⟨y.view, mem_of_lookup hs.1, rfl⟩
  · simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    refine ⟨rfl, fun p hp => ?_⟩
    simp only [BlocksCut.half] at hp
    split at hp
    · simp [Event.writeCells, BlocksCut.counter] at hp
    · simp [Event.writeCells] at hp

/-- UNSIGNED (#2804 P17b). The continuations `barrierNext`, `withWords`, `wordNext` and
`rendezvousNext` add one integer binding, so they keep every buffer binding and no other
(with `RegionsIn.storeHome`, `StoreHome`). Their `todo` is `s :: q.todo` or `q.todo`
(`barrierNext_keeps`, `rendezvousNext_keeps`; `wordNext` by definition). -/
theorem barrierNext_regionsIn (q : Cursor) (s : Statement) (k : Nat) :
    RegionsIn q.names (q.barrierNext s k).names := RegionsIn.cons_integer _ _

theorem withWords_regionsIn (q : Cursor) (n : Name) (j : Nat) :
    RegionsIn q.names (q.withWords n j).names := RegionsIn.cons_integer _ _

theorem wordNext_regionsIn (q : Cursor) (s : Statement) (n : Name) (j : Nat) :
    RegionsIn q.names (q.wordNext s n j).names := RegionsIn.cons_integer _ _

theorem rendezvousNext_regionsIn (q : Cursor) (s : Statement) (n : Name) (k : Nat) :
    RegionsIn q.names (q.rendezvousNext s n k).names := RegionsIn.cons_integer _ _

/-- UNSIGNED (#2804 P17b). **(4), event level.** A word release `nextRelease` gives writes
only a word of the barrier operand's region. -/
theorem nextRelease_writes {x : BlocksCut.Site} {a : Agent} {release : Bool} {j : Nat}
    {m : Emission} (h : x.nextRelease a release j = some m) :
    ∀ p ∈ m.event.writeCells, p.region = x.view.base.region := by
  intro p hp
  obtain ⟨d, -, rfl⟩ := List.mem_map.1 (nextRelease_mem h)
  simp only [BlocksCut.wordRelease, Event.writeCells, Set.mem_setOf_eq, Counter.word.injEq] at hp
  subst hp
  rfl

/-- UNSIGNED (#2804 P17b). The rendezvous halves bump a rendezvous counter or wait: no cell. -/
theorem blocksHalf_writeCells (release : Bool) (key count k : Nat) :
    (BlocksCut.half release key count k).writeCells = ∅ := by
  unfold BlocksCut.half
  split
  · ext p
    simp [Event.writeCells, BlocksCut.counter]
  · rfl

theorem roundEvent_writeCells {release : Bool} {a : Agent} {word : Addr} {key count k : Nat}
    {e : Event} (hc : 0 < count) (h : BlocksCut.roundEvent release a word key count k = .ok e) :
    e.writeCells = ∅ := by
  rw [BlocksCut.roundEvent_eq release a word key k hc] at h
  cases h
  exact blocksHalf_writeCells _ _ _ _

/-- UNSIGNED (#2804 P17b). The block-barrier halves bump or wait on the phase object: no cell. -/
theorem syncHalf_writeCells (c : Cta) (threads k : Nat) :
    (SyncCut.half c threads k).writeCells = ∅ := by
  unfold SyncCut.half
  split
  · ext p
    simp [Event.writeCells, SyncCut.phaseObject]
  · rfl

theorem blockEvent_writeCells {c : Cta} {g t threads k : Nat} {e : Event} (ht : 0 < threads)
    (h : SyncCut.blockEvent (.thread c g t) threads k = .ok e) : e.writeCells = ∅ := by
  rw [SyncCut.blockEvent_eq k ht] at h
  cases h
  exact syncHalf_writeCells _ _ _

/-- UNSIGNED (#2804 P17b). **(4), block barrier.** A `T.sync_threads()` group is one
member, which bumps or waits on the block phase object, so it writes no cell. -/
theorem resolveBlockBarrier_writes {q : Cursor} {s : Statement} {a : Agent} {x : Emission}
    {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveBlockBarrier s a = .ok (.emitGroup x xs k)) :
    xs = [] ∧ x.event.writeCells = ∅ := by
  obtain ⟨c, -, -, threads, j, -, -, -, -, he⟩ := resolveBlockBarrier_spec h
  simp only [Next.emitGroup.injEq] at he
  obtain ⟨rfl, rfl, -⟩ := he
  refine ⟨rfl, ?_⟩
  simp only [SyncCut.half]
  split
  · ext p; simp [Event.writeCells, SyncCut.phaseObject]
  · rfl

/-- UNSIGNED (#2804 P17b). **(4), waits.** A wait cut emits one wait, which writes no cell. -/
theorem resolveWait_writes {q : Cursor} {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveWait a rel args layout = .ok (.emitGroup x xs k)) :
    xs = [] ∧ x.event.writeCells = ∅ := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, -, -, -, -, -, -, -, he⟩ := resolveWait_spec h
  simp only [Next.emitGroup.injEq] at he
  obtain ⟨rfl, rfl, -⟩ := he
  exact ⟨rfl, rfl⟩

end Cursor

namespace Unroll

private theorem replayValue_callNames : ∀ {v : Value}, replayValue v = Bool.true → v.callNames = []
  | .ident _, _ | .integer _, _ | .boolean _, _ => rfl
  | .neg x, h => by simpa [Value.callNames] using replayValue_callNames h
  | .binary op x y, h => by
    cases op <;> simp [replayValue] at h
    all_goals simp [Value.callNames, replayValue_callNames h.1, replayValue_callNames h.2]
  | .decimal _, h | .string _, h | .tuple _, h | .list _, h | .index _ _, h
  | .not _, h | .conditional _ _ _, h | .call _ _, h | .layout _ _ _, h | .layoutMap _ _, h => by
    simp [replayValue] at h

theorem replayable_storeNames {s : Statement} (h : replayable s = Bool.true) : s.storeNames = [] := by
  unfold replayable at h
  split at h
  · rfl
  · simp [Statement.storeNames, Place.storeName, replayValue_callNames h]
  · cases h

theorem storeNamesL_replayable : ∀ {l : List Statement}, l.all replayable = Bool.true →
    Statement.storeNamesL l = []
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp [Statement.storeNamesL, replayable_storeNames h.1, storeNamesL_replayable h.2]

theorem storeNamesL_units (i : Name) (B : List Statement) :
    ∀ vs, Statement.storeNamesL (units i B vs) ⊆ Statement.storeNamesL B
  | [] => fun _ h => by simp [units, Statement.storeNamesL] at h
  | v :: vs => by
    intro x hx
    simp only [units, List.map_cons, Statement.storeNamesL, List.mem_append] at hx
    rcases hx with hx | hx
    · simpa [unit, Statement.storeNames] using hx
    · exact storeNamesL_units i B vs (by simpa [units] using hx)

/-- UNSIGNED (#2804 P17b). The statements a walk leaves store only to names in `N`. -/
def WalkRest (N : List Name) (W : Walk) : Prop :=
  ∀ f g r, W.run f = .ok (g, r) → Statement.storeNamesL r ⊆ N

theorem dynK_rest {N : List Name} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkRest N K)
    (hB : WalkRest (Statement.storeNamesL B) Wb) (hBN : Statement.storeNamesL B ⊆ N)
    (hA : Statement.storeNamesL after ⊆ N) :
    ∀ vs, WalkRest N (dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_rest hK hB hBN hA vs _ _ _ hk
    | cons t S =>
      simp only [iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := scopeStop_spec hB'
        intro x hx
        simp only [Statement.storeNamesL, unit, Statement.storeNames, Statement.storeNamesL_append,
          storeNamesL_replayable hR, List.nil_append, List.mem_append] at hx
        rcases hx with hx | hx | hx
        · exact hBN (h0 (by simpa [Statement.storeNamesL] using hx))
        · exact hBN (storeNamesL_units i B vs hx)
        · exact hA hx
      · cases hk

section
variable {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)

/-- UNSIGNED (#2804 P17b). The statements a walk of `p` leaves store only to names that
`p.todo` stores to (loop bodies included, after unrolling). -/
theorem walk_rest (p : Cursor) {N : List Name} (hN : Statement.storeNamesL p.todo ⊆ N) :
    WalkRest N (walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement) (N' : List Name), Statement.storeNamesL r ⊆ N' →
      WalkRest N' (Walk.leaf chk r) := fun chk r N' hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk (N' : List Name), WalkRest N' (Walk.leaf chk []) :=
    fun chk N' => leafR chk [] N' (fun _ h => by simp [Statement.storeNamesL] at h)
  unfold walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := bind_ok h
    refine walkL_rec ctx p.signals (check ctx layout p) lib
      (fun W l => ∀ N', Statement.storeNamesL l ⊆ N' → WalkRest N' W)
      (fun s after _ N' hN' => leafR _ _ N' hN')
      (fun e _ _ _ f0 _ _ h => by cases h)
      (fun s _ K hK N' hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := bind_ok h
        exact hK N' (storeNamesL_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP N' hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB N' hN' f0 g r h => ?_)
      (fun N' _ => nilR _ N')
      p.todo [] _ (fun N' _ => nilR _ N') N (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        refine hP b N' (fun x hx => hN' ?_) f0 g r hk
        rw [Statement.storeNamesL_append] at hx
        simp only [Statement.storeNamesL, Statement.storeNames, List.mem_append] at hx ⊢
        cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at hx <;> tauto
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := bind_ok h
      have hsB : Statement.storeNamesL B ⊆ N' :=
        fun _ h => hN' (by simp [Statement.storeNamesL, dynamicCells?_storeNames hd h])
      exact dynK_rest (hK N' (storeNamesL_tail hN')) (hB _ fun _ h => h) hsB
        (storeNamesL_tail hN') vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    intro x hx
    exact hN (by rw [Cursor.todo_split, Statement.storeNamesL_append]; exact List.mem_append_right _ hx)

end

private theorem sizeOf_append_right {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ _ ih =>
    simp only [List.cons_append, List.cons.sizeOf_spec]
    omega

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- UNSIGNED (#2804 P17b). **The continuation's code, one cut of the walk.** After a cut,
also a unit iteration's (#2804 P5b, #2804 P5 1A nested unit stack), the continuation stores only
to names the cursor's `todo` stores to. -/
theorem cutIn_todo {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Frame} {n : Next (Except String Cursor)} {N : List Name}
    (hN : Statement.storeNamesL p.todo ⊆ N) (h : cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ k ih =>
  rw [cutIn] at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := unitHead_spec hu
      have hs : Statement.storeNamesL (t :: S) ⊆ N := fun x hx => hN (by
        rw [hp]
        simp only [Statement.storeNamesL, unit, Statement.storeNames, Statement.storeNamesL_append,
          storeNamesL_replayable hR, List.nil_append, List.mem_append] at hx ⊢
        exact .inl hx)
      have hss := storeNamesL_tail (hp ▸ hN)
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => Statement.storeNamesL q'.todo ⊆ N) n0 := by
            split at h0
            · have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < k := by
                have hle := sizeOf_append_right Rb (t :: S)
                show sizeOf (t :: S) < k
                rw [← hn, hp]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit
                  simp only [Statement.loop.sizeOf_spec]
                  omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) <
                    sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]
                  omega
                omega
              exact ih _ hlt hs h0 rfl
            · exact Cursor.resolveCut_todo (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := bind_ok hx
            have hct := hc vs c hc'
            unfold exitAt at hx
            split at hx
            · cases hx
              intro m hm
              simp only [Statement.storeNamesL, unit, Statement.storeNames, Statement.storeNamesL_append,
                storeNamesL_replayable hR, List.nil_append, List.mem_append] at hm
              rcases hm with hm | hm
              · exact hct hm
              · exact hss hm
            · cases hx
        · cases h
    · exact Cursor.cutAfter_todo hN h
  · exact Cursor.cutAfter_todo hN h

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- UNSIGNED (#2804 P17b). **`StoreHome` and `Home` through one cut of the walk.** After a
unit iteration's cut the continuation has the names of `f` (`exitAt`); after any other cut at
a `namesCut` site, it binds a buffer only where `f` does. -/
theorem cutIn_names {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Frame} {n : Next (Except String Cursor)}
    (hs : ∀ s ss, p.rest = s :: ss → s.namesCut = Bool.true) (h : cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => RegionsIn f.names q'.names) n := by
  unfold cutIn at h
  split at h
  · split at h
    · split at h
      · cases h
      · split at h
        · obtain ⟨n0, -, rfl⟩ := Walk.map_ok h
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, -, hx⟩ := bind_ok hx
            unfold exitAt at hx
            split at hx
            · cases hx
              exact RegionsIn.refl _
            · cases hx
        · cases h
    · exact Cursor.cutAfter_names hs h
  · exact Cursor.cutAfter_names hs h

/-- UNSIGNED (#2804 P17b). **The continuation's code, program step.** Every continuation
of the program's next cut at cursor `p` stores only to names `p.todo` stores to. Hence, by
induction along a run, every cursor reached from a start cursor at `code` stores only to names
in `storeNamesL code`, which `program_segment_writes` turns into a write bound there. -/
theorem program_next_todo {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} (p : Cursor) (σ : DistState) :
    Cursor.Conts (fun q' => Statement.storeNamesL q'.todo ⊆ Statement.storeNamesL p.todo)
      ((program ctx layout lib).next (.ok p) σ) := by
  show Cursor.Conts _ (((Except.ok p : Except String Cursor) >>= fun p =>
      (walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  simp only [bind, Except.bind]
  cases hr : (walk ctx layout p lib).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    dsimp only
    cases hc : cutIn ctx layout (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n => exact cutIn_todo (walk_rest layout p (fun _ h => h) (p.frame σ) fr.1 fr.2 hr) hc

end Unroll
end VeriTile.TileLang.Scale

/-! ## P17c: cell-level segment writes and the stored value of `T.st` (#2804 P17c, for K23 #2597)

UNSIGNED, additive, no claim.

- **(a) Cells.** `Pinned P f`: every name of `P` is bound in `f` to its value in `P` (a
  lookup; the name need not be a fixed name, so a thread index bound by an assignment before
  the segment can be pinned). `NoPinBind P L`: no statement of `L` binds a name of `P`
  (`Statement.binders`: a variable assignment, also an allocation, a variable update, an
  unpack target, a loop binder). Under it every step, allocation and loop scope of the walk
  keeps `Pinned P` (`step_pins`, `allocFx_pin`, `loopPlan_binders`, `dynamic_binder`).
  `Unroll.program_segment_cells`: every write of the program segment at `p` is a non-global
  cell, or the cell `indexCell f n cs` of an indexed store `n[cs] = …` or `n[cs] op= …` of the
  code (`StoreAt`), at a frame `f` that pins `P`, or a write of the contract of a call of the
  code at such a frame (`CellOf`). So a caller that pins the thread index and the buffer
  bindings at a cursor whose remaining code rebinds none of them reads off the column a segment
  may write. For K23 (#2597): `tx` (bound by `tidL`) and `rank` (bound by `factsL`) can be
  pinned at every cursor after those assignments, provided the remaining code binds neither.
- **(b) `T.st` value.** `Cursor.resolveSt_value`: a successful `T.st` cut emits one store of the
  cell `MemCut.storeCell v` (or `signalCell v` for a declared signal word), where `v` is the
  value operand evaluated at the cursor's frame, at the cell its `dst` operand resolves to.
-/

namespace VeriTile.TileLang
open Lean

mutual
/-- UNSIGNED (#2804 P17c). A statement and every statement nested in it. -/
def Statement.subs : Statement → List Statement
  | .branch c yes no => .branch c yes no :: (Statement.subsL yes ++ Statement.subsL no)
  | .loop bs it args body => .loop bs it args body :: Statement.subsL body
  | .kernel g bs body => .kernel g bs body :: Statement.subsL body
  | .role n body => .role n body :: Statement.subsL body
  | .whileLoop c body => .whileLoop c body :: Statement.subsL body
  | s => [s]

/-- UNSIGNED (#2804 P17c). The statements of a list and every statement nested in them. -/
def Statement.subsL : List Statement → List Statement
  | [] => []
  | s :: ss => s.subs ++ Statement.subsL ss
end

theorem Statement.mem_subs_self (s : Statement) : s ∈ s.subs := by
  cases s <;> simp [Statement.subs]

theorem Statement.subsL_append (l m : List Statement) :
    Statement.subsL (l ++ m) = Statement.subsL l ++ Statement.subsL m := by
  induction l with
  | nil => rfl
  | cons s ss ih => simp [Statement.subsL, ih]

theorem Statement.subsL_takeWhile (q : Statement → Bool) :
    ∀ l : List Statement, ∀ t ∈ Statement.subsL (l.takeWhile q), t ∈ Statement.subsL l
  | [] => fun _ h => h
  | s :: ss => by
    simp only [List.takeWhile]
    split
    · intro x hx
      simp only [Statement.subsL, List.mem_append] at hx ⊢
      rcases hx with hx | hx
      · exact .inl hx
      · exact .inr (Statement.subsL_takeWhile q ss x hx)
    · intro x hx; simp [Statement.subsL] at hx

end VeriTile.TileLang

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist Expr

/-- UNSIGNED (#2804 P17c, #3001 review F1). Every name of `P` is bound in `f` to its value in
`P`. It need not be a fixed name. -/
def Pinned (P : List (Name × Scalar)) (f : Frame) : Prop :=
  ∀ n v, (n, v) ∈ P → f.names.lookup n = some v

/-- UNSIGNED (#2804 P17c, #3001 review F1). The names a statement binds in its frame: the target
of a variable assignment (an allocation is one) or of a variable update, the unpack targets, and
the binders of a loop. -/
def _root_.VeriTile.TileLang.Statement.binders : Statement → List Name
  | .assign (.variable n) _ => [n]
  | .assign (.unpack ns) _ => ns
  | .update (.variable n) _ _ => [n]
  | s@(.loop ..) =>
    match s.loopForm with
    | .ok l => l.ranges.map (·.binder)
    | .error _ => []
  | _ => []

/-- UNSIGNED (#2804 P17c, #3001 review F1). No statement of the code `L` binds a name of `P`. -/
def NoPinBind (P : List (Name × Scalar)) (L : List Statement) : Prop :=
  ∀ s ∈ L, ∀ n ∈ s.binders, ∀ v, (n, v) ∉ P

/-- UNSIGNED (#2804 P17c). `L` stores to `n[cs]`, by an indexed assignment or update. -/
def StoreAt (L : List Statement) (n : Name) (cs : List Index) : Prop :=
  (∃ x, Statement.assign (.index n cs) x ∈ L) ∨ ∃ o x, Statement.update (.index n cs) o x ∈ L

/-- UNSIGNED (#2804 P17c). **The cell-level bound**: a non-global cell; the cell an indexed
store of `L` selects at a frame pinning `P`; or a cell a call of `L` writes at such a frame. -/
def CellOf (ctx : Worker) (lib : Ops.Library) (P : List (Name × Scalar)) (L : List Statement) :
    Set Addr :=
  {q | (∀ g, q.space ≠ .global g) ∨
    (∃ n cs, StoreAt L n cs ∧ ∃ f, Pinned P f ∧ q ∈ indexCell f n cs) ∨
    (∃ c args, Statement.invoke c args ∈ L ∧ ∃ f k, Pinned P f ∧
      contractFor ctx.toContext f (.invoke c args) ctx.agent lib = .ok k ∧ ∃ σ, q ∈ k.writes σ)}

open private lookupView from VeriTile.TileLang.DSL.Expr in
/-- UNSIGNED (#2804 P17c). At a frame pinning `n` to a buffer `r`, the cell an indexed store
to `n` selects lies in `r`'s space and region. -/
theorem indexCell_pinned {P : List (Name × Scalar)} {f : Frame} (h : Pinned P f) {n : Name}
    {r : Region} (hn : (n, Scalar.region r) ∈ P) {cs : List Index} {q : Addr}
    (hq : q ∈ indexCell f n cs) : q.space = r.base.space ∧ q.region = r.base.region := by
  have hl := h n _ hn
  unfold indexCell at hq
  split at hq
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hq
    subst hq
    simp only [bind, Except.bind] at hd
    split at hd
    · cases hd
    · rename_i view hv
      split at hd
      · cases hd
      · have e : view = r := by
          revert hv
          unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
          rw [hl]
          intro hv
          cases hv; rfl
        subst e
        exact select_base hd
  · simp at hq

/-- UNSIGNED (#2804 P17c). From frames satisfying `I`, `F` ends in a frame satisfying `O` and
writes only cells in `Q`. -/
structure FxPin (I O : Frame → Prop) (Q : Addr → Prop) (F : Fx) : Prop where
  keeps : ∀ f f', I f → F.run f = .ok f' → O f'
  writes : ∀ f, I f → ∀ p ∈ F.writes f, Q p

theorem lookup_append_of {α : Type} {n : Name} :
    ∀ {bs : List (Name × α)} (l : List (Name × α)), (∀ x ∈ bs, x.1 ≠ n) →
      (bs ++ l).lookup n = l.lookup n
  | [], _, _ => rfl
  | (k, w) :: bs, l, h => by
    have hk : k ≠ n := h (k, w) (by simp)
    have hb : (n == k) = Bool.false := by simpa using fun e => hk e.symm
    simp only [List.cons_append, List.lookup, hb]
    exact lookup_append_of l fun x hx => h x (by simp [hx])

/-- UNSIGNED (#2804 P17c). Bindings of names outside `P` keep `Pinned`. -/
theorem pinned_bind {P : List (Name × Scalar)} {f : Frame} (bs : List (Name × Scalar))
    (hb : ∀ x ∈ bs, ∀ v, (x.1, v) ∉ P) (h : Pinned P f) (fx : List Name) :
    Pinned P { f with names := bs ++ f.names, fixed := fx ++ f.fixed } := by
  intro n v hm
  show (bs ++ f.names).lookup n = some v
  rw [lookup_append_of _ fun x hx e => hb x hx v (e ▸ hm)]
  exact h n v hm

open private assign from VeriTile.TileLang.DSL.Expr in
open private assign_index from VeriTile.TileLang.Exec.Footprint in
/-- UNSIGNED (#2804 P17c, #3001 review F1). An assignment keeps `Pinned P` unless it is a
variable assignment to a name of `P`: it prepends one binding, or changes memory only. -/
theorem assign_pins {P : List (Name × Scalar)} {f f' : Frame} {dst : Place} {v : Scalar}
    (hd : ∀ id, dst = .variable id → ∀ w, (id, w) ∉ P) (h : assign f dst v = .ok f')
    (hp : Pinned P f) : Pinned P f' := by
  revert h
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  intro h
  split at h
  · rename_i id
    simp only [bind, Except.bind, pure, Except.pure] at h
    split at h
    · cases h
    repeat' split at h
    all_goals first
      | (cases h; done)
      | (simp at h; done)
      | skip
    all_goals
      cases h
      intro n w hm
      have hne : n ≠ id := fun e => hd id rfl w (e ▸ hm)
      have hb : (n == id) = Bool.false := by simpa using hne
      show List.lookup n (_ :: f.names) = some w
      simp only [List.lookup, hb]
      exact hp n w hm
  · rename_i id coords
    obtain ⟨p, c, rfl, -, -⟩ := assign_index f f.memory id coords v rfl f' h
    exact hp
  · cases h

open private assign from VeriTile.TileLang.DSL.Expr in
theorem foldl_assign_pins {P : List (Name × Scalar)} :
    ∀ (l : List (Name × Scalar)) {f f' : Frame}, (∀ x ∈ l, ∀ w, (x.1, w) ∉ P) →
      l.foldlM (fun g p => assign g (.variable p.1) p.2) f = .ok f' → Pinned P f → Pinned P f'
  | [], f, f', _, h, hp => by cases h; exact hp
  | x :: xs, f, f', hl, h, hp => by
    simp only [List.foldlM_cons] at h
    obtain ⟨g, hg, h⟩ := bind_ok h
    exact foldl_assign_pins xs (fun y hy => hl y (by simp [hy])) h
      (assign_pins (fun id e w => by cases e; exact hl x (by simp) w) hg hp)

open private assign from VeriTile.TileLang.DSL.Expr in
/-- UNSIGNED (#2804 P17c, #3001 review F1). An expression statement that binds no name of `P`
keeps `Pinned P`. -/
theorem step_pins {P : List (Name × Scalar)} {f f' : Frame} {s : Statement}
    (hs : ∀ n ∈ s.binders, ∀ w, (n, w) ∉ P) (h : Expr.step f s = .ok f') (hp : Pinned P f) :
    Pinned P f' := by
  unfold Expr.step at h
  split at h
  · obtain ⟨vs, -, h⟩ := bind_ok h
    simp only [bind, Except.bind, pure, Except.pure] at h
    repeat' split at h
    all_goals first
      | cases h
      | exact foldl_assign_pins _ (fun x hx w => hs x.1 (List.of_mem_zip hx).1 w) h hp
  all_goals first
    | cases h
    | (obtain ⟨v, -, h⟩ := bind_ok h
       exact assign_pins (fun id e w => by cases e <;> exact hs _ (by simp [Statement.binders]) w) h hp)
    | (dsimp only at h
       split at h
       all_goals first
         | cases h
         | (obtain ⟨old, -, h⟩ := bind_ok h
            obtain ⟨w, -, h⟩ := bind_ok h
            obtain ⟨u, -, h⟩ := bind_ok h
            exact assign_pins (fun id e w => by cases e <;> exact hs _ (by simp [Statement.binders]) w)
              h hp))

namespace FxPin
variable {I O M : Frame → Prop} {Q : Addr → Prop}

theorem mono {I' O' : Frame → Prop} {F : Fx} (h : FxPin I O Q F) (hi : ∀ f, I' f → I f)
    (ho : ∀ f, O f → O' f) : FxPin I' O' Q F :=
  ⟨fun f f' hf hr => ho _ (h.keeps f f' (hi f hf) hr), fun f hf => h.writes f (hi f hf)⟩

theorem ok (h : ∀ f, I f → O f) : FxPin I O Q Fx.ok :=
  ⟨fun f f' hf hr => (by cases hr; exact h f hf), fun _ _ p hp => (by simp [Fx.ok] at hp)⟩

theorem fail (e : String) : FxPin I O Q (Fx.fail e) :=
  ⟨fun _ _ _ hr => (by cases hr), fun _ _ p hp => (by simp [Fx.fail] at hp)⟩

theorem seq {A B : Fx} (hA : FxPin I M Q A) (hB : FxPin M O Q B) : FxPin I O Q (Fx.seq A B) where
  keeps f f' h hr := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    exact hB.keeps g f' (hA.keeps f g h hg) hr
  writes f h p hp := by
    simp only [Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hA.writes f h p hp
    · split at hp
      · rename_i g hg; exact hB.writes g (hA.keeps f g h hg) p hp
      · simp at hp

/-- UNSIGNED (#2804 P17c). The continuation of a condition runs at the frame the condition was
computed at, so it may assume that frame's fixed names. -/
theorem cond {α : Type} {g : Frame → Except String α} {G : Frame → Set Addr} {k : α → Fx}
    (hk : ∀ f x, I f → g f = .ok x → FxPin (fun f' => I f' ∧ f'.fixed = f.fixed) O Q (k x)) :
    FxPin I O Q (Fx.cond g G k) where
  keeps f f' h hr := by
    obtain ⟨x, hx, hr⟩ := bind_ok hr
    exact (hk f x h hx).keeps f f' ⟨h, rfl⟩ hr
  writes f h p hp := by
    simp only [Fx.cond] at hp
    split at hp
    · rename_i x hx; exact (hk f x h hx).writes f ⟨h, rfl⟩ p hp
    · simp at hp

theorem iter {β : Type} {k : β → Fx} :
    ∀ xs, (∀ x ∈ xs, FxPin I I Q (k x)) → FxPin I I Q (Fx.iter k xs)
  | [], _ => ok fun _ h => h
  | x :: xs, hk => seq (hk x (by simp)) (iter xs fun y hy => hk y (by simp [hy]))

theorem counter {body : Fx} (h : FxPin I I Q body) (c : Value) (code : List Statement) :
    FxPin I I Q (counterFx c code body) := by
  unfold counterFx
  split
  · exact fail _
  · exact cond fun _ _ _ _ => mono (iter _ fun _ _ =>
      seq h (cond fun _ _ _ _ => ok fun _ h => h.1)) (fun _ h => h.1) (fun _ h => h)

/-- UNSIGNED (#2804 P17c). A loop scope whose binders are not named in `P` keeps `Pinned P`. -/
theorem scope {P : List (Name × Scalar)} {bs : List (Name × Scalar)} {body : Fx}
    (hbs : ∀ x ∈ bs, ∀ v, (x.1, v) ∉ P) (hb : FxPin (Pinned P) (Pinned P) Q body) :
    FxPin (Pinned P) (Pinned P) Q (Fx.scope bs body) where
  keeps f f' h hr := by
    obtain ⟨g, -, hr⟩ := bind_ok hr
    cases hr; exact h
  writes f h p hp := hb.writes _ (pinned_bind bs hbs h _) p hp

end FxPin

/-- UNSIGNED (#2804 P17c, #3001 review F1). A loop plan binds only the loop's binders. -/
theorem loopPlan_binders {f : Frame} {loop : LoopForm} {plan : List (List (Name × Scalar))}
    (h : loopPlan f loop = .ok plan) : ∀ bs ∈ plan, ∀ x ∈ bs, x.1 ∈ loop.ranges.map (·.binder) := by
  obtain ⟨sched, ranges, lbody⟩ := loop
  unfold loopPlan loopPlanWith at h
  intro bs hbs x hx
  cases sched
  all_goals
    simp only [bind, Except.bind] at h
    repeat' split at h
  all_goals simp only [pure, Except.pure, reduceCtorEq, Except.ok.injEq] at h
  all_goals subst h
  all_goals simp only [List.mem_map] at hbs
  all_goals obtain ⟨_, -, rfl⟩ := hbs
  all_goals first
    | (simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
       subst hx
       simp)
    | exact (List.of_mem_zip hx).1

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Scalar)} {L : List Statement}

theorem stepFx_pin (hA : NoPinBind P L) (s : Statement) (hs : s ∈ L) :
    FxPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (stepFx s) where
  keeps f f' h hr := step_pins (hA s hs) hr h
  writes f h p hp := by
    cases s with
    | assign dst x =>
      cases dst with
      | index n coords => exact .inr (.inl ⟨n, coords, .inl ⟨x, hs⟩, f, h, hp⟩)
      | _ => simp [stepFx, stepWrites] at hp
    | update dst o x =>
      cases dst with
      | index n coords => exact .inr (.inl ⟨n, coords, .inr ⟨o, x, hs⟩, f, h, hp⟩)
      | _ => simp [stepFx, stepWrites] at hp
    | _ => simp [stepFx, stepWrites] at hp

theorem allocFx_pin (a : Allocation) (ha : ∀ v, (a.name, v) ∉ P)
    (havocLocal : Bool := Bool.true) :
    FxPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (allocFx ctx a havocLocal) where
  keeps f f' h hr := by
    simp only [allocFx] at hr
    unfold allocate at hr
    simp only at hr
    split at hr
    all_goals try split_ifs at hr
    all_goals
      obtain ⟨sd, hsd, hr⟩ := bind_ok hr
      try cases hsd
    all_goals
      obtain ⟨r, -, hr⟩ := bind_ok hr
      cases hr
    all_goals
      intro n v hm
      have hne : n ≠ a.name := fun e => ha v (e ▸ hm)
      have hb : (n == a.name) = Bool.false := by simpa using hne
      show List.lookup n (_ :: f.names) = some v
      simp only [List.lookup, hb]
      exact h n v hm
  writes _ _ p hp := by
    simp only [allocFx] at hp
    have hs := allocWrites_space ctx a havocLocal hp
    exact .inl fun q => by rw [hs]; exact allocation_addr_nonGlobal ctx a q

theorem invokeFx_pin (n : Name) (args : List Argument) (hs : Statement.invoke n args ∈ L) :
    FxPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (invokeFx ctx (.invoke n args) lib) where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := bind_ok hr
    split at hr <;> cases hr
    exact h
  writes f h p hp := by
    simp only [invokeFx] at hp
    split at hp
    · rename_i k hkb; exact .inr (.inr ⟨n, args, hs, f, k, h, hkb, f.memory, hp⟩)
    · simp at hp

mutual
/-- UNSIGNED (#2804 P17c). **(a), statements.** A statement all of whose nested statements lie
in `L` keeps `Pinned P` and writes only cells of `CellOf ctx lib P L`. -/
theorem stmtFx_pin (hA : NoPinBind P L) :
    ∀ (s : Statement), (∀ t ∈ s.subs, t ∈ L) →
      FxPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (stmtFx ctx s lib)
  | .assign dst x, hL => by
    have hs := hL _ (Statement.mem_subs_self _)
    cases dst <;> cases x
    all_goals first
      | exact stepFx_pin hA _ hs
      | (simp only [stmtFx]
         split
         · rename_i a ha
           have he := List.find?_some ha
           simp only [beq_iff_eq] at he
           exact allocFx_pin a (by rw [he]; exact hA _ hs _ (by simp [Statement.binders])) _
         · exact stepFx_pin hA _ hs)
  | .annotate .., hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .update .., hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .invoke n args, hL => invokeFx_pin n args (hL _ (Statement.mem_subs_self _))
  | .ret .., hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .kernel .., hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .role .., hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .assertStatic .., hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .breakLoop, hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .continueLoop, hL => stepFx_pin hA _ (hL _ (Statement.mem_subs_self _))
  | .whileLoop cv code, hL =>
    FxPin.counter (stmtsFx_pin hA code (fun t h => hL t (by simp [Statement.subs, h]))) cv code
  | .branch c yes no, hL => by
    refine FxPin.cond fun _ r _ _ => FxPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_pin hA no (fun t h => hL t (by simp [Statement.subs, h]))
      · exact stmtsFx_pin hA yes (fun t h => hL t (by simp [Statement.subs, h]))
    | _ => exact FxPin.fail _
  | .loop bs iter args code, hL => by
    simp only [stmtFx]
    split
    · rename_i l hl
      have hB := hA _ (hL _ (Statement.mem_subs_self _))
      refine FxPin.cond fun f plan _ hf => FxPin.mono
        (FxPin.iter plan fun b hb => FxPin.scope
          (fun x hx v => hB x.1 (by simp only [Statement.binders, hl]; exact loopPlan_binders hf b hb x hx) v)
          (stmtsFx_pin hA code (fun t h => hL t (by simp [Statement.subs, h]))))
        (fun _ h => h.1) (fun _ h => h)
    · exact FxPin.fail _

/-- UNSIGNED (#2804 P17c). **(a), statement lists.** -/
theorem stmtsFx_pin (hA : NoPinBind P L) :
    ∀ (ss : List Statement), (∀ t ∈ Statement.subsL ss, t ∈ L) →
      FxPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (stmtsFx ctx ss lib)
  | [], _ => FxPin.ok fun _ h => h
  | s :: ss, hL =>
    FxPin.seq (stmtFx_pin hA s (fun t h => hL t (by simp [Statement.subsL, h])))
      (stmtsFx_pin hA ss (fun t h => hL t (by simp [Statement.subsL, h])))
end

end

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec Expr

/-- UNSIGNED (#2804 P17c). `FxPin` for the frame part of a walk. -/
def WalkPin (I O : Frame → Prop) (Q : Addr → Prop) (W : Walk) : Prop := FxPin I O Q W.fx

namespace WalkPin
variable {I O : Frame → Prop} {Q : Addr → Prop}

theorem mono {I' O' : Frame → Prop} {W : Walk} (h : WalkPin I O Q W) (hi : ∀ f, I' f → I f)
    (ho : ∀ f, O f → O' f) : WalkPin I' O' Q W := FxPin.mono h hi ho

theorem leaf (h : ∀ f, I f → O f) (chk : Frame → Except String Unit) (r : List Statement) :
    WalkPin I O Q (Walk.leaf chk r) := by
  unfold WalkPin; rw [Walk.leaf_fx]
  exact FxPin.cond fun _ _ _ _ => FxPin.ok fun f hf => h f hf.1

theorem fail (e : String) : WalkPin I O Q (Walk.fail e) := by
  unfold WalkPin; rw [Walk.fail_fx]; exact FxPin.fail e

theorem seq {M : Frame → Prop} {A : Fx} {W : Walk} (hA : FxPin I M Q A) (hW : WalkPin M O Q W) :
    WalkPin I O Q (Walk.seq A W) := by
  unfold WalkPin; rw [Walk.seq_fx]; exact FxPin.seq hA hW

theorem cond {α : Type} {g : Frame → Except String α} {G : Frame → Set Addr} {k : α → Walk}
    (hk : ∀ f x, I f → g f = .ok x → WalkPin (fun f' => I f' ∧ f'.fixed = f.fixed) O Q (k x)) :
    WalkPin I O Q (Walk.cond g G k) := by
  unfold WalkPin; rw [Walk.cond_fx]; exact FxPin.cond hk

end WalkPin

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Scalar)} {L : List Statement}

open private store from VeriTile.TileLang.Scale.Cursor in
theorem writeback_pin (pending : Option LocalWord) :
    FxPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (LocalWord.writeback ctx pending) := by
  unfold LocalWord.writeback
  split
  · exact FxPin.ok fun _ h => h
  split
  · split
    · rename_i hth hsp
      refine ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ p hp => ?_⟩
      simp only [store, Set.mem_singleton_iff] at hp
      subst hp
      exact .inl fun q h => by rw [hsp] at h; cases h
    · exact FxPin.fail _
  · exact FxPin.fail _

theorem flat_pin (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.todo, t ∈ L) :
    WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (Nested.flat ctx layout p lib) := by
  have h : FxPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (p.checkedEffect ctx layout lib) := by
    unfold Cursor.checkedEffect Cursor.effect
    refine FxPin.seq ?_ (FxPin.cond fun _ _ _ _ => FxPin.ok fun _ h => h.1)
    split
    · exact FxPin.fail _
    · rename_i code hc
      have : code = p.code := by
        unfold Cursor.localPrefix at hc
        split at hc
        · cases hc
        · cases hc; rfl
      subst this
      exact FxPin.seq (writeback_pin _)
        (stmtsFx_pin hA _ fun t h => hL t (Statement.subsL_takeWhile _ _ t h))
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

namespace Unroll

theorem scopeW_pin {O : Frame → Prop} {i : Name} {v : Nat} {W : Walk}
    {κ : Frame → List Statement → Walk} (hi : ∀ w, (i, w) ∉ P)
    (hW : WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) W)
    (hκ : ∀ g r, WalkPin (Pinned P) O (· ∈ CellOf ctx lib P L) (κ g r)) :
    WalkPin (Pinned P) O (· ∈ CellOf ctx lib P L) (scopeW i v W κ) where
  keeps f f' h hr := by
    obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
    obtain ⟨gr, -, hk⟩ := bind_ok hfr
    exact (hκ gr.1 gr.2).keeps { f with memory := gr.1.memory } fr.1 h
      (by show Prod.fst <$> _ = _; rw [hk]; rfl)
  writes f h p hp := by
    simp only [Walk.fx, scopeW, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hW.writes _ (pinned_bind [(i, .integer v)] (by simpa using hi) h [i]) p hp
    · split at hp
      · rename_i gr _
        exact (hκ gr.1 gr.2).writes { f with memory := gr.1.memory } h p hp
      · simp at hp

theorem dynK_pin {signals : List Name} {chk : List Statement → Frame → Except String Unit}
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hi : ∀ w, (i, w) ∉ P)
    (hK : WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) K)
    (hB : WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) Wb) :
    ∀ vs, WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L)
      (dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => scopeW_pin hi hB fun g r => by
      cases r with
      | nil => exact dynK_pin hi hK hB vs
      | cons t S =>
        simp only [iterCont]
        split
        · exact WalkPin.cond fun _ _ _ _ => WalkPin.leaf (fun _ h => h.1) _ _
        · exact WalkPin.fail _

theorem dynamicCells_subs {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : dynamicCells? cells signals s = some (l, i, B)) :
    ∀ t ∈ Statement.subsL B, t ∈ s.subs := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals exact fun t ht => by simp [Statement.subs, ht]
  | _ => simp [dynamicCells?] at h

theorem dynamic_subs {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : dynamic? signals s = some (l, i, B)) :
    ∀ t ∈ Statement.subsL B, t ∈ s.subs :=
  dynamicCells_subs h

/-- UNSIGNED (#2804 P17c, #3001 review F1). The binder of an unrolled loop is a binder of
the loop statement. -/
theorem dynamicCells_binder {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : dynamicCells? cells signals s = some (l, i, B)) :
    i ∈ s.binders := by
  unfold dynamicCells? at h
  split at h
  · split at h
    · rename_i l' hl
      split at h
      · split at h
        · cases h
          simp_all [Statement.binders]
        · cases h
      · cases h
    · cases h
  · cases h

/-- UNSIGNED (#2804 P17c, #3001 review F1). The binder of an unrolled loop is a binder of
the loop statement. -/
theorem dynamic_binder {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : dynamic? signals s = some (l, i, B)) : i ∈ s.binders :=
  dynamicCells_binder h

/-- UNSIGNED (#2804 P17c). **(a), the walk.** The walk of a cursor whose code (with every
nested statement) lies in `L` keeps `Pinned P` and writes only cells of `CellOf ctx lib P L`. -/
theorem walk_pin (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.todo, t ∈ L) :
    WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (walk ctx layout p lib) := by
  unfold walk
  split
  · refine WalkPin.seq (writeback_pin _) ?_
    refine walkL_rec ctx p.signals (check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL l, t ∈ L) →
        WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) W)
      (fun s after _ _ => WalkPin.leaf (fun _ h => h) _ _)
      (fun e _ _ => WalkPin.fail e)
      (fun s _ _ hK hL => WalkPin.seq
        (stmtFx_pin hA s fun t h => hL t (by simp [Statement.subsL, h]))
        (hK fun t h => hL t (by simp [Statement.subsL, h])))
      (fun c yes no after K k hb hv hP hL => ?_)
      (fun s after K l i B hd hK hB hL => WalkPin.cond fun f vs _ hvs =>
        WalkPin.mono (dynK_pin (hA s (hL s (by simp [Statement.subsL, Statement.mem_subs_self])) i
            (dynamicCells_binder hd))
          (hK fun t h => hL t (by simp [Statement.subsL, h]))
          (hB fun t h => hL t (by simp [Statement.subsL, dynamicCells_subs hd t h])) vs)
          (fun _ h => h.1) (fun _ h => h))
      (fun _ => WalkPin.leaf (fun _ h => h) _ _) p.todo [] _ (fun _ => WalkPin.leaf (fun _ h => h) _ _)
      (by simpa using hL)
    refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      refine hP b fun t ht => hL t ?_
      rw [Statement.subsL_append] at ht
      simp only [Statement.subsL, Statement.subs, List.mem_append, List.mem_cons] at ht ⊢
      cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at ht <;> tauto
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkPin.fail _
  · exact flat_pin hA layout p hL

/-- UNSIGNED (#2804 P17c). **(a), the segment, cell level.** Let `P` pin names of the cursor
`p` (each is bound in `p` to its value in `P`; it need not be fixed), and let no statement of
`p`'s code, at any depth, bind a name of `P` (`NoPinBind`). Then every write of the program segment at `p`, in every state, is a
non-global cell, or the cell `indexCell f n cs` of an indexed store `n[cs]` of the code at a
frame `f` pinning `P`, or a write of the contract of a call of the code at such a frame. -/
theorem program_segment_cells (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hp : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v)
    (hA : NoPinBind P (Statement.subsL p.todo)) (σ : DistState) :
    ∀ q ∈ ((program ctx layout lib).segment (.ok p)).writes σ,
      q ∈ CellOf ctx lib P (Statement.subsL p.todo) := by
  intro q hq
  exact (walk_pin hA layout p (fun _ h => h)).writes { p.frame (.single default) with memory := σ }
    hp q hq

end Unroll

end

/-! ### (b) `T.st` with the stored value -/

open private scaleArg? from VeriTile.TileLang.DSL.Accepted in
/-- UNSIGNED (#2804 P17c). **(b), `T.st`.** A successful `T.st` cut emits one store event at the
cell `p` its `dst` operand `n[cs]` resolves to, whose data is the cell `MemCut.storeCell v` (or
`MemCut.signalCell v` when `n` is a declared signal), where `v` is the `value` operand evaluated
at the cursor's frame, and continues with the cursor itself. -/
theorem Cursor.resolveSt_value {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveSt a args = .ok n) :
    ∃ m cs value r pe p mo v cell, scaleArg? args `dst 0 = some (.index m cs) ∧
      scaleArg? args `value 1 = some value ∧ q.memCell (.index m cs) = .ok r ∧
      MemCut.peer a q.names r.base pe = .ok p ∧
      Expr.eval (q.frame (.single default)) value = .ok v ∧
      (if q.signals.contains m then MemCut.signalCell else MemCut.storeCell) v = .ok cell ∧
      n = .emitGroup ⟨a, .access .store p mo, .store cell⟩ [] (fun _ => .ok q) := by
  unfold Cursor.resolveSt at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  obtain ⟨m, cs, view, rfl, -, -⟩ := memCell_from ‹q.memCell _ = .ok _›
  obtain ⟨mo, rfl⟩ := lower_st ‹Mem.lower _ .st _ _ _ = some _›
  cases h
  exact ⟨m, cs, _, _, _, _, mo, _, _, ‹_›, ‹_›, ‹_›, ‹_›, ‹_›, ‹_›, rfl⟩

end VeriTile.TileLang.Scale

/-! ## P17d: the write space of a cut, and the dispatch over its arms (#2804 P17d, for K23 #2597)

Proposal (c) of the K23 round-21 hand-back: `K23GrpNT` needs the space of a written cell, not
only its region, since a local base may lie in a `num_tokens_*` region. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec Expr

/-- UNSIGNED (#2804 P17d). **The home of a written cell.** `p` lies in the region of a buffer
that `names` binds to a name in `M`, and its space is the buffer base's own space, or a peer
rank's global space when the base is global (a `dst_pe` store, a word release on a peer). -/
def WriteHome (names : List (Name × Scalar)) (M : List Name) (p : Addr) : Prop :=
  ∃ m ∈ M, ∃ r, (m, Scalar.region r) ∈ names ∧ p.region = r.base.region ∧
    (p.space = r.base.space ∨ ∃ g d, r.base.space = .global g ∧ p.space = .global d)

/-- UNSIGNED (#2804 P17d). A group member that writes only cells satisfying `W` and initiates no
transfer (so `FireGroup.pending_eq` applies to its group). -/
def MemberHome (W : Addr → Prop) (x : Emission) : Prop :=
  (∀ p ∈ x.event.writeCells, W p) ∧ ∀ tr, x.event ≠ .initiate tr

namespace Cursor


/-- UNSIGNED (#2804 P17d). `MemCut.peer` keeps the region; the space is the base's own, or a
peer's global space of a global base on the agent's rank. -/
theorem peer_space {a : Agent} {names : List (Name × Scalar)} {b p : Addr} {pe : Option Int}
    (h : MemCut.peer a names b pe = .ok p) :
    p.region = b.region ∧ (p.space = b.space ∨ ∃ g d, b.space = .global g ∧ p.space = .global d) := by
  unfold MemCut.peer at h
  split at h
  all_goals simp only [bind, Except.bind, pure, Except.pure] at h
  all_goals repeat' split at h
  all_goals first
    | (cases h; exact ⟨rfl, .inl rfl⟩)
    | (cases h; exact ⟨rfl, .inr ⟨_, _, eq_of_beq ‹_›, rfl⟩⟩)
    | (simp at h)

/-- UNSIGNED (#2804 P17d). `memCell_from` with the space: the selected cell has the space and
the region of the bound buffer's base. -/
theorem memCell_home {q : Cursor} {v : Value} {r : Region} (h : q.memCell v = .ok r) :
    ∃ n cs view, v = .index n cs ∧ (n, Scalar.region view) ∈ q.names ∧
      r.base.space = view.base.space ∧ r.base.region = view.base.region := by
  unfold Cursor.memCell at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp at h; done)
    | skip
  all_goals (try cases h)
  all_goals
    rename_i hd _
    exact ⟨_, _, _, rfl, mem_of_lookup ‹_›, select_base hd⟩

theorem writeHome_of {a : Agent} {b : Addr} {pe : Option Int} {names : List (Name × Scalar)} {M : List Name} {m : Name} {r : Region} {p : Addr}
    (hm : m ∈ M) (hr : (m, Scalar.region r) ∈ names) (hb : MemCut.peer a names b pe = .ok p)
    (hs : b.space = r.base.space) (hg : b.region = r.base.region) : WriteHome names M p := by
  obtain ⟨h1, h2⟩ := peer_space hb
  refine ⟨m, hm, r, hr, h1.trans hg, ?_⟩
  rcases h2 with h2 | ⟨g, d, h3, h4⟩
  · exact .inl (h2.trans hs)
  · exact .inr ⟨g, d, hs ▸ h3, h4⟩

/-- UNSIGNED (#2804 P17d). **`T.st`.** The one member stores to a home cell of a buffer the
call's operands name (`dst`, moved to the peer by `MemCut.peer`) and initiates nothing. -/
theorem resolveSt_members {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveSt a args = .ok n) :
    ∃ x, n = .emitGroup x [] (fun _ => .ok q) ∧ MemberHome (WriteHome q.names (argHeadNames args)) x := by
  obtain ⟨dst, r, pe, p, mo, cell, hdst, hmc, hpeer, rfl⟩ := Cursor.resolveSt_spec h
  refine ⟨_, rfl, fun p' hp => ?_, fun _ => nofun⟩
  simp only [Event.writeCells, Set.mem_singleton_iff] at hp
  subst hp
  obtain ⟨m, cs, view, rfl, hm, hs, hr⟩ := memCell_home hmc
  exact writeHome_of (mem_argHeadNames (scaleArg_mem hdst) rfl) hm hpeer hs hr

/-- UNSIGNED (#2804 P17d). **`T.sync_blocks(n)`, `T.barrier_blocks(n)`.** The group is a
singleton. A word release bumps word `wordOn` of `n`'s region on a peer rank `d`, whose base
is this rank's global space; an arrival or return writes no cell. None initiates. -/
theorem resolveRendezvous_members {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {n : Name} {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveRendezvous s a release n = .ok (.emitGroup x xs k)) :
    xs = [] ∧ MemberHome (WriteHome q.names [n]) x := by
  obtain ⟨y, hy, -, ⟨m, hm, he⟩ | ⟨-, he⟩⟩ := resolveRendezvous_spec h
  · simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    have hs := rendezvousSite_spec hy
    obtain ⟨d, -, hd⟩ := releases_spec y a hs.2.2.2.2.2.2.2.2.2.2.2 _ (nextRelease_mem hm)
    subst hd
    refine ⟨rfl, fun p hp => ?_, fun _ => nofun⟩
    simp only [Event.writeCells, Set.mem_setOf_eq, Counter.word.injEq] at hp
    subst hp
    exact ⟨n, List.mem_singleton_self _, y.view, mem_of_lookup hs.1, rfl,
      .inr ⟨_, _, hs.2.2.2.2.1, rfl⟩⟩
  · simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    refine ⟨rfl, fun p hp => ?_, fun tr => ?_⟩
    · simp only [BlocksCut.half] at hp
      split at hp
      · simp [Event.writeCells, BlocksCut.counter] at hp
      · simp [Event.writeCells] at hp
    · simp only [BlocksCut.half]
      split <;> nofun

private theorem single {P : Emission → Prop} {x : Emission} (h : P x) : ∀ y ∈ [x], P y := by
  simpa using h

/-- A member that writes no cell and initiates nothing satisfies every bound. -/
theorem memberHome_quiet {W : Addr → Prop} {x : Emission} (hw : x.event.writeCells = ∅)
    (hi : ∀ tr, x.event ≠ .initiate tr) : MemberHome W x :=
  ⟨fun p hp => by rw [hw] at hp; simp at hp, hi⟩

/-- UNSIGNED (#2804 P17d). The guard, `T.ld` and wait cuts emit one load or wait, and the
block barrier one bump or wait of the phase object: no cell, no initiation. -/
theorem guardCut_members {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} {W : Addr → Prop}
    (h : q.guardCut s a p reading mode = .ok (.emitGroup x xs k)) : ∀ y ∈ x :: xs, MemberHome W y := by
  obtain ⟨-, c, yes, no, -, he0⟩ := guardCut_eq h
  obtain ⟨kg, he, -, -⟩ := signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he] at he0
  simp only [Next.emitGroup.injEq] at he0
  obtain ⟨rfl, rfl, -⟩ := he0
  exact single (memberHome_quiet rfl fun _ h => by cases h)

theorem resolveLd_members {q : Cursor} {a : Agent} {args : List Argument} {x : Emission}
    {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {W : Addr → Prop} (h : q.resolveLd a args = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome W y := by
  obtain ⟨_, _, _, _, _, _, _, _, _, -, -, -, -, -, -, he, -⟩ := resolveLd_spec h
  simp only [Next.emitGroup.injEq] at he
  obtain ⟨rfl, rfl, -⟩ := he
  exact single (memberHome_quiet rfl fun _ h => by cases h)

theorem resolveWait_members {q : Cursor} {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} {W : Addr → Prop}
    (h : q.resolveWait a rel args layout = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome W y := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, -, -, -, -, -, -, -, he⟩ := resolveWait_spec h
  simp only [Next.emitGroup.injEq] at he
  obtain ⟨rfl, rfl, -⟩ := he
  exact single (memberHome_quiet rfl fun _ h => by cases h)

theorem resolveBlockBarrier_members {q : Cursor} {s : Statement} {a : Agent} {x : Emission}
    {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {W : Addr → Prop} (h : q.resolveBlockBarrier s a = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome W y := by
  obtain ⟨hxs, hw⟩ := resolveBlockBarrier_writes h
  obtain ⟨c, -, -, threads, j, -, -, -, -, he⟩ := resolveBlockBarrier_spec h
  simp only [Next.emitGroup.injEq] at he
  obtain ⟨rfl, rfl, -⟩ := he
  refine single (memberHome_quiet hw fun tr => ?_)
  simp only [SyncCut.half]
  split <;> nofun

open private resolveGuard from VeriTile.TileLang.Scale.Cursor in
/-- UNSIGNED (#2804 P17d). **(c) 2, the dispatch over the cut arms.** At every `namesCut` site,
every member of a group the cut emits writes only home cells (`WriteHome`) of the buffers
that the cursor binds to the site's store names, and initiates no transfer. Arms covered:
the guards (`branch`, `whileLoop`), `T.st`, `T.ld`, the six waits, `T.sync_threads()`,
`T.sync_blocks` and `T.barrier_blocks` (both spellings); the refused arms emit nothing.
**Excluded:** `T.atom_add` (all three spellings) and `T.put_warp` (both plans), the sites with
`namesCut = false`. They stay with the K23-side obligation `K23SiteNames` (#2597), that no
reachable walk stops at one. -/
theorem resolveCut_members {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : s.namesCut = Bool.true) (h : q.resolveCut s a layout = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome (WriteHome q.names s.storeNames) y := by
  have st : ∀ {args}, q.resolveSt a args = .ok (.emitGroup x xs k) →
      ∀ y ∈ x :: xs, MemberHome (WriteHome q.names (argHeadNames args)) y := fun h => by
    obtain ⟨y, hy, hm⟩ := resolveSt_members h
    simp only [Next.emitGroup.injEq] at hy
    obtain ⟨rfl, rfl, -⟩ := hy
    exact single hm
  have rv : ∀ {release n}, q.resolveRendezvous s a release n = .ok (.emitGroup x xs k) →
      ∀ y ∈ x :: xs, MemberHome (WriteHome q.names [n]) y := fun h => by
    obtain ⟨rfl, hm⟩ := resolveRendezvous_members h
    exact single hm
  unfold resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | contradiction
    | exact (resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_members hg
    | exact st h
    | exact resolveLd_members h
    | exact resolveWait_members h
    | exact resolveBlockBarrier_members h
    | exact rv h


/-- UNSIGNED (#2804 P17d). **(c) 1, the write space of a resolved cut.** Every cell a member of
a cut's group writes lies in the region of a buffer the cursor binds to one of the site's
operand names; its space is the base's own space, or `.global d` for a peer `d` of a global
base. -/
theorem resolveCut_writeSpace {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : s.namesCut = Bool.true) (h : q.resolveCut s a layout = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, ∀ p ∈ y.event.writeCells, WriteHome q.names s.storeNames p :=
  fun y hy => (resolveCut_members hs h y hy).1

/-- UNSIGNED (#2804 P17d). The issued events of a terminal action list write only cells
satisfying `W` and initiate nothing. A terminal resolver is source-specific, so this is a
premise; a cursor without a terminal (`terminal = none`, as in K23) needs none. -/
def ActionsHome (W : Addr → Prop) (ops : List Action) : Prop :=
  ∀ e v, Action.issue e v ∈ ops → ∀ a, MemberHome W ⟨a, e, v⟩

/-- UNSIGNED (#2804 P17d). **`emitActions`.** The group is one issued action of the list, or the
load of a `put_block` copy, which writes no cell and initiates nothing. -/
theorem emitActions_members {W : Addr → Prop} {a : Agent} {ops : List Action} {x : Emission}
    {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hops : ActionsHome W ops) (h : emitActions a ops = .emitGroup x xs k) :
    ∀ y ∈ x :: xs, MemberHome W y := by
  match ops, h with
  | .issue e v :: _, h =>
    simp only [emitActions, Next.emitGroup.injEq] at h
    obtain ⟨rfl, rfl, -⟩ := h
    exact single (hops e v List.mem_cons_self a)
  | .copy _ _ :: _, h =>
    simp only [emitActions, Next.emitGroup.injEq] at h
    obtain ⟨rfl, rfl, -⟩ := h
    exact single (memberHome_quiet rfl fun _ h => by cases h)

/-- UNSIGNED (#2804 P17d). **(c) 2 at `cutAfter`: the dispatch over every `resolveCut` arm and
`emitActions`.** If the next site is a `namesCut` site whose home cells satisfy `W`, and a
terminal's issued actions satisfy `W` (`ActionsHome`), every member of the next group writes
only cells satisfying `W` and initiates no transfer. For K23 take `W := NotNT`; a unit
iteration's cut (`Unroll.cutIn`) is a `resolveCut` at the body's first statement, where
`resolveCut_members` applies directly. -/
theorem cutAfter_members {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Frame} {x : Emission}
    {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {W : Addr → Prop}
    (hs : ∀ s ss, p.rest = s :: ss → s.namesCut = Bool.true ∧ ∀ c, WriteHome f.names s.storeNames c → W c)
    (hT : ∀ R ops, p.terminal = some R → R {f with memory := .single default} = .ok ops → ActionsHome W ops)
    (h : p.cutAfter ctx layout f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome W y := by
  unfold cutAfter at h
  split at h
  · cases h
  · rename_i s ss _ hr
    obtain ⟨hn, hw⟩ := hs s ss hr
    exact fun y hy => (resolveCut_members hn h y hy).imp_left fun h1 c hc => hw c (h1 c hc)
  · cases h
  · rename_i R hR _
    obtain ⟨ops, hops, hk⟩ := bind_ok h
    exact emitActions_members (hT R ops hR hops) (Except.ok.inj hk)

end Cursor
end VeriTile.TileLang.Scale
