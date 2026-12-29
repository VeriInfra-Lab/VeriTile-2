import bench.tilelang.deepep_v1.GeneratedK23TailDrf

/-! # #2597 K23, round 91 B: the footprints of a CTA `bx ≥ 1` start segment, and no race inside the CTA

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new. It continues
`GeneratedK23TailDrf` (round 90 B), whose `genK23_race_cta` left only the start-against-start pairs
of item 9.

**Step 2, the write footprint.** `genK23_startB_writes`: at every memory, every cell the start
segment of thread `tx` of CTA `(r, bx)`, `bx ≥ 1`, may write is a local cell of the thread, or, if the
thread is the elected lane of its warp, a cell `channel_prefix_matrix[bx - 1, c]` of rank `r` with
`c < C` and `c % 4 = tx / 32` (`StartW`). The walk is computed as in `genK23_startB_walk`: the prefix
writes the site-0 counter (`preS_writes`), the `bx == 0` guard is false, the `dst_rank` step writes
nothing, the channel loop writes inside `StartW` (`chanLoopW_writes`: per iteration `chanBody_writes`,
with the elected `DD:113` store `s112_writes`), and the `DD:114` leaf writes nothing.

**Leader and cross-CTA disjointness.** `startW_inj`: a cell in the write bound of two CTA `bx ≥ 1`
start segments belongs to one thread of one CTA. The four elected stores of a CTA write different
columns of row `bx - 1` (`c % 4` is the warp), and different CTAs write different rows or ranks
(`cpmA_inj`).

**The read footprint.** `genK23_startB_reads`: the start segment reads only its own local cells and
global cells of its rank outside `channel_prefix_matrix` (`StartR`). The `DD:113` store is a target,
not a read.

**Item 9 inside a CTA.** `genK23_race_cta_rw` turns `genK23_race_cta` into: a `DataRace` pair inside a
CTA `bx ≥ 1` is a write of one start segment against a read of the start segment of a different
thread (two writes are excluded by `startW_inj`). `genK23_noRace_cta` excludes that too
(`startW_startR`): **no two segments of one CTA `bx ≥ 1` form a `DataRace` pair**, under
`K23LinkB` and the premises of `genK23_order114`, with no value premise.

**Step 1 (part).** `K23ExchCounts` names the value part of DL-158 that the tail needs.
`k23CpmIn_of_exch` derives `K23CpmIn` from it and from the visibility statement `hst` (row `bx - 1`
holds the four leaders' stores), which is not proved here.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

/-! ## Round 91 B, step 2: the write footprint of the start segment -/

/-- Round 91. A cell in the thread-local space of thread `tx` of CTA `(r, bx)`. -/
def LocT (r bx tx : Nat) (p : Addr) : Prop := p.space = .«local» ⟨r, [bx]⟩ tx

theorem locT_closed (r bx tx : Nat) : BaseClosed (LocT r bx tx) := fun p q hs _ h => by
  unfold LocT at *; rw [hs]; exact h

/-- Round 91. The first eight statements of the channel-loop body, before `DD:112`. -/
def first8 : List Statement := [s103, s104, s105, cntAlloc, s106, lane110P, s111, WarpShuffle.advance 0]

theorem chanBody_split (tx : Nat) : chanBody tx = first8 ++ [s112 (WarpOps.elected 32 0 tx)] := rfl

/-- Round 91. The names the first eight statements store to. -/
def N8 : List Name := Statement.storeNamesL first8

theorem N8_eq : N8 = [`num_channels, `num_tokens, `num_tokens, `cnt, `cnt, `cnt, WarpShuffle.occurrenceName] := by
  decide +kernel

/-- Round 91. `stmtsFx` of `l ++ m` writes what `l` writes, or what `m` writes after `l` ran. -/
theorem stmtsFx_writes_append {ctx : Worker} {lib : Ops.Library} :
    ∀ (l m : List Statement) (f : Expr.Frame) {p : Addr}, p ∈ (stmtsFx ctx (l ++ m) lib).writes f →
      p ∈ (stmtsFx ctx l lib).writes f ∨ ∃ g, (stmtsFx ctx l lib).run f = .ok g ∧ p ∈ (stmtsFx ctx m lib).writes g
  | [], m, f, p, h => .inr ⟨f, rfl, h⟩
  | s :: ss, m, f, p, h => by
    simp only [List.cons_append, stmtsFx, Fx.seq, Set.mem_union] at h ⊢
    rcases h with h | h
    · exact .inl (.inl h)
    · cases hs : (stmtFx ctx s lib).run f with
      | error e => rw [hs] at h; exact h.elim
      | ok g1 =>
        rw [hs] at h
        rcases stmtsFx_writes_append ss m g1 h with h | ⟨g, hg, h⟩
        · exact .inl (.inr h)
        · exact .inr ⟨g, hg, h⟩

/-- Round 91. The allocation of `cnt` binds a region of the thread's local space and writes nothing. -/
theorem cnt_stores {N E C T r bx tx : Nat} (lib : Ops.Library) :
    FxStores N8 (LocT r bx tx) (stmtFx (genArgs N E C T r bx tx).worker cntAlloc lib) where
  keeps f f' h hr := by
    rw [cnt_run] at hr
    cases hr
    intro n rg hm hn
    rcases List.mem_cons.1 hm with e | hm
    · cases e; rfl
    · exact h n rg hm hn
  writes f _ p hp := by
    have e : (stmtFx (genArgs N E C T r bx tx).worker cntAlloc lib).writes f = ∅ := rfl
    rw [e] at hp; exact hp.elim

/-- Round 91. The lane loop `DD:109`–`DD:110` stores only to `cnt`. -/
theorem lane_stores {N E C T r bx tx : Nat} (lib : Ops.Library) :
    FxStores N8 (LocT r bx tx) (stmtFx (genArgs N E C T r bx tx).worker lane110P lib) := by
  have hd : FxStores N8 (LocT r bx tx) (stmtsFx (genArgs N E C T r bx tx).worker [dd110P] lib) := by
    simp only [stmtsFx]
    exact FxStores.seq (stepFx_stores (locT_closed r bx tx) dd110P (by rw [N8_eq]; intro x hx; revert x; decide))
      FxStores.ok
  rw [show stmtFx (genArgs N E C T r bx tx).worker lane110P lib =
    Fx.cond (loopPlan · ⟨.serial, [⟨`i, .binary .add (.ident `token_start_idx) (.ident `lane_id),
      .ident `token_end_idx, .integer 32⟩], [dd110P]⟩) (planReads · ⟨.serial, [⟨`i, .binary .add (.ident `token_start_idx)
        (.ident `lane_id), .ident `token_end_idx, .integer 32⟩], [dd110P]⟩)
      (fun plan => Fx.iter (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker [dd110P] lib)) plan) from rfl]
  exact FxStores.cond fun plan ⟨f, hf⟩ => FxStores.iter plan fun b hb => FxStores.scope (loopPlan_integer hf b hb) hd

/-- Round 91. **The first eight statements of the channel-loop body write only the thread's local
cells** (`cnt` and the site-0 counter), in every frame whose buffers bound to their store names are
local to the thread. -/
theorem first8_stores {N E C T r bx tx : Nat} (lib : Ops.Library) :
    FxStores N8 (LocT r bx tx) (stmtsFx (genArgs N E C T r bx tx).worker first8 lib) := by
  have hQ := locT_closed r bx tx
  have sub : ∀ s : Statement, (∀ x ∈ s.storeNames, x ∈ N8) → s.storeNames ⊆ N8 := fun _ h => h
  simp only [first8, stmtsFx]
  refine FxStores.seq ?_ (FxStores.seq ?_ (FxStores.seq ?_ (FxStores.seq (cnt_stores lib) (FxStores.seq ?_
    (FxStores.seq (lane_stores lib) (FxStores.seq ?_ (FxStores.seq ?_ FxStores.ok)))))))
  · exact stepFx_stores hQ s103 (sub _ (by rw [N8_eq]; decide))
  · exact stepFx_stores hQ s104 (sub _ (by rw [N8_eq]; decide))
  · exact stepFx_stores hQ s105 (sub _ (by rw [N8_eq]; decide))
  · exact stepFx_stores hQ s106 (sub _ (by rw [N8_eq]; decide))
  · exact stepFx_stores hQ s111 (sub _ (by rw [N8_eq]; decide))
  · exact stepFx_stores hQ _ (sub _ (by rw [N8_eq]; decide))

open private Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
/-- Round 91. The cell an in-range two-index store selects. -/
theorem indexCell_idx2e {g : Expr.Frame} {n : Name} {v : Expr.Region} {R C i j : Nat} {iv jv : Value}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hj : Expr.eval g jv = .ok (.integer (j : Int)))
    (hiR : i < R) (hjC : j < C) :
    Expr.indexCell g n [.atIndex iv, .atIndex jv] = {{v.base with offset := v.base.offset + i * C + j}} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax
  subst hax
  have hiR' : (i : Int) < R := by exact_mod_cast hiR
  have hjC' : (j : Int) < C := by exact_mod_cast hjC
  unfold Expr.indexCell
  simp only [Expr.subscripts, hi, hj]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiR', hjC',
    bind, Except.bind, pure, Except.pure, Nat.add_assoc]

/-- Round 91. **`DD:112`–`DD:113` writes at most the cell `channel_prefix_matrix[d, c]`, and only on the
elected lane.** -/
theorem s112_writes {ctx : Worker} {lib : Ops.Library} {f : Expr.Frame} {N C r d c : Nat} (b : Bool)
    (hcp : f.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : f.names.lookup `dst_rank = some (.integer (d : Int)))
    (hc : f.names.lookup `channel_id = some (.integer (c : Int))) (hdN : d < N) (hcC : c < C) :
    ∀ p ∈ (stmtFx ctx (s112 b) lib).writes f, b = Bool.true ∧ p = cpmA C r d c := by
  intro p hp
  have e : (stmtFx ctx (s112 b) lib).writes f = (if b then stmtsFx ctx [s113] lib else stmtsFx ctx [] lib).writes f := by
    simp only [s112, stmtFx, Fx.cond, eval_bool]
  rw [e] at hp
  cases b
  · simp [stmtsFx, Fx.ok] at hp
  · refine ⟨rfl, ?_⟩
    simp only [if_true, stmtsFx, Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · have hc' := indexCell_idx2e (g := f) (R := N) (C := C) (i := d) (j := c) hcp rfl (eval_ident hd) (eval_ident hc) hdN hcC
      change p ∈ Expr.indexCell f `channel_prefix_matrix [.atIndex (.ident `dst_rank), .atIndex (.ident `channel_id)] at hp
      rw [hc'] at hp
      simpa [view, cpmA] using hp
    · split at hp <;> simp [Fx.ok] at hp

/-- Round 91. **One channel iteration writes only the thread's local cells and, on the elected lane,
`channel_prefix_matrix[d, c]`.** -/
theorem chanBody_writes {N E C T r bx tx d c : Nat} {lib : Ops.Library} {G : Expr.Frame}
    (hs : StoreHome N8 (LocT r bx tx) G.names)
    (hcp : G.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : G.names.lookup `dst_rank = some (.integer (d : Int)))
    (hc : G.names.lookup `channel_id = some (.integer (c : Int))) (hdN : d < N) (hcC : c < C) :
    ∀ p ∈ (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib).writes G,
      LocT r bx tx p ∨ (WarpOps.elected 32 0 tx = Bool.true ∧ p = cpmA C r d c) := by
  intro p hp
  rw [chanBody_split] at hp
  rcases stmtsFx_writes_append first8 _ G hp with hp | ⟨g, hg, hp⟩
  · exact .inl ((first8_stores lib).writes G hs p hp)
  · right
    have hn := stmtsFx_names (genArgs N E C T r bx tx).worker lib first8 G g hg
    have k : ∀ x, x ∉ Macro.rebindsList first8 → g.names.lookup x = G.names.lookup x := fun x hx => hn.lookup hx
    have hp' : p ∈ (stmtFx (genArgs N E C T r bx tx).worker (s112 (WarpOps.elected 32 0 tx)) lib).writes g := by
      simp only [stmtsFx, Fx.seq, Set.mem_union] at hp
      rcases hp with hp | hp
      · exact hp
      · split at hp <;> simp [Fx.ok] at hp
    exact s112_writes _ ((k _ (by decide +kernel)).trans hcp) ((k _ (by decide +kernel)).trans hd)
      ((k _ (by decide +kernel)).trans hc) hdN hcC p hp'

/-- Round 91. **The write bound of a CTA `bx ≥ 1` start segment**: a local cell of the thread, or, on
the elected lane of warp `tx / 32`, a cell `channel_prefix_matrix[bx - 1, c]` of the thread's own rank
with `c < C` and `c % 4 = tx / 32`. -/
def StartW (C r bx tx : Nat) (p : Addr) : Prop :=
  LocT r bx tx p ∨ (WarpOps.elected 32 0 tx = Bool.true ∧ ∃ c < C, c % 4 = tx / 32 ∧ p = cpmA C r (bx - 1) c)

/-- Round 91. A loop of scopes over frames that differ only in memory writes inside `S` if every
scope does, at every memory. -/
theorem iter_scope_writes (body : Fx) (S : Addr → Prop) (g : Expr.Frame) :
    ∀ (xs : List (List (Name × Expr.Scalar))) (m : DistState),
      (∀ x ∈ xs, ∀ m', ∀ p ∈ (Fx.scope x body).writes {g with memory := m'}, S p) →
      ∀ p ∈ (Fx.iter (fun b => Fx.scope b body) xs).writes {g with memory := m}, S p
  | [], m, _ => fun p hp => by simp [Fx.iter, Fx.ok] at hp
  | x :: xs, m, h => by
    intro p hp
    simp only [Fx.iter, Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact h x List.mem_cons_self m p hp
    · split at hp
      · rename_i g1 hg1
        obtain ⟨m1, rfl⟩ := iter_scope_shape body [x] {g with memory := m} g1
          (by show (Fx.scope x body).run _ >>= (Fx.iter _ []).run = _; rw [hg1]; rfl)
        exact iter_scope_writes body S g xs m1 (fun y hy => h y (List.mem_cons_of_mem _ hy)) p hp
      · simp at hp

/-- Round 91. The buffers of `dstFrameB` bound to the store names of the body are the thread's own. -/
theorem storeHome_dstB (N E C A T r bx tx : Nat) (σ : DistState) (fl : Option Expr.Floats) :
    StoreHome N8 (LocT r bx tx) (dstFrameB N E C A T r bx tx σ fl).names := by
  intro n rg hm hn
  rw [N8_eq] at hn
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hn
  rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp [dstFrameB, factFrameB, preLaneB, namesB, tensors, wxs_eq, WarpShuffle.occurrenceName,
    WarpShuffle.exchangeName] at hm
  all_goals rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩
  all_goals rfl

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- Round 91. **The channel loop `DD:102`–`DD:113` writes only local cells and, on the elected lane,
cells `channel_prefix_matrix[d, c]` with `c % 4 = w`**, on every frame with the names of `ChanFrame`
whose buffers bound to the body's store names are local to the thread. -/
theorem chanLoop_writes_of {N E C T r bx tx w l d : Nat} {lib : Ops.Library} {g : Expr.Frame}
    (hg : ChanFrame g N C T r bx tx w l d) (hs : StoreHome N8 (LocT r bx tx) g.names) (hw : w < 4) (hdN : d < N) :
    ∀ p ∈ (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).writes g,
      LocT r bx tx p ∨ (WarpOps.elected 32 0 tx = Bool.true ∧ ∃ c < C, c % 4 = w ∧ p = cpmA C r d c) := by
  intro p hp
  have h1 : intBound g (.ident `warp_id) = .ok (w : Int) := by
    simp [intBound, Expr.eval, hg.warp, bind, Except.bind, pure, Except.pure]
  have h2 : intBound g (.ident `num_channels) = .ok (C : Int) := by
    simp [intBound, Expr.eval, hg.chans, bind, Except.bind, pure, Except.pure]
  have h3 : intBound g (.ident `num_warps) = .ok ((4 : Nat) : Int) := by
    simp [intBound, Expr.eval, hg.warps, bind, Except.bind, pure, Except.pure]
  have hpl := loopPlan_ser (B := chanBody tx) h1 h2 h3 (by norm_num) hg.fxc
  have e0 : stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib =
      Fx.cond (loopPlan · ⟨.serial, [⟨`channel_id, .ident `warp_id, .ident `num_channels, .ident `num_warps⟩], chanBody tx⟩)
        (planReads · ⟨.serial, [⟨`channel_id, .ident `warp_id, .ident `num_channels, .ident `num_warps⟩], chanBody tx⟩)
        (fun plan => Fx.iter (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)) plan) := by
    rw [chanLoopW_eq]; rfl
  rw [e0] at hp
  simp only [Fx.cond, hpl] at hp
  refine iter_scope_writes _ (fun q => LocT r bx tx q ∨ (WarpOps.elected 32 0 tx = Bool.true ∧ ∃ c < C, c % 4 = w ∧
    q = cpmA C r d c)) g _ g.memory ?_ p hp
  intro x hx m' q hq
  obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hx
  have hk' := lt_of_range (by norm_num) (List.mem_range.1 hk)
  have hs' : StoreHome N8 (LocT r bx tx)
      ((`channel_id, Expr.Scalar.integer ((w + 4 * k : Nat) : Int)) :: g.names) := by
    intro n rg hm hn
    rcases List.mem_cons.1 hm with e | hm
    · cases e
    · exact hs n rg hm hn
  rcases chanBody_writes (N := N) (E := E) (C := C) (T := T) (r := r) (bx := bx) (tx := tx) (lib := lib)
      (G := ⟨m', [(`channel_id, Expr.Scalar.integer ((w + 4 * k : Nat) : Int))] ++ g.names,
        [`channel_id] ++ g.fixed, g.floats⟩)
      (c := w + 4 * k) hs' (lk rfl hg.cpm) (lk rfl hg.dst) lk_head hdN (by omega) q hq with h | ⟨he, hq⟩
  · exact .inl h
  · exact .inr ⟨he, w + 4 * k, by omega, by omega, hq⟩

/-- CANDIDATE (round 91, step 2). **The channel loop of a CTA `bx ≥ 1` thread writes inside
`StartW`**, from `dstFrameB` at every memory. -/
theorem chanLoopW_writes {N E C A T r bx tx : Nat} {lib : Ops.Library} (h1b : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128)
    (σ : DistState) (fl : Option Expr.Floats) :
    ∀ p ∈ (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).writes (dstFrameB N E C A T r bx tx σ fl),
      StartW C r bx tx p :=
  chanLoop_writes_of (E := E) (chanFrameB N E C A T r bx tx σ fl) (storeHome_dstB N E C A T r bx tx σ fl) (by omega)
    (by omega)

/-- Round 91. A walk over a plain prefix writes what the prefix writes, or what the rest of the walk
writes after the prefix ran. -/
theorem walkL_plain_writes {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk) (f : Expr.Frame) {p : Addr}, l.all (plainTop signals) = Bool.true →
      p ∈ (Unroll.walkL ctx signals chk l after K lib).writes f →
      p ∈ (stmtsFx ctx l lib).writes f ∨ ∃ g, (stmtsFx ctx l lib).run f = .ok g ∧ p ∈ K.writes g
  | [], after, K, f, p, _, h => .inr ⟨f, rfl, h⟩
  | s :: ss, after, K, f, p, hl, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hl
    simp only [Unroll.walkL] at h
    rw [walkS_plainEq hl.1] at h
    simp only [Walk.seq, Fx.seq, Walk.fx, Set.mem_union] at h
    simp only [stmtsFx, Fx.seq, Set.mem_union]
    rcases h with h | h
    · exact .inl (.inl h)
    · cases hs : (stmtFx ctx s lib).run f with
      | error e => rw [hs] at h; exact h.elim
      | ok g1 =>
        rw [hs] at h
        rcases walkL_plain_writes ss after K g1 hl.2 h with h | ⟨g, hg, h⟩
        · exact .inl (.inr h)
        · exact .inr ⟨g, hg, h⟩

/-- Round 91. A list of expression statements stores only to its store names. -/
theorem stmtsFx_stores_step {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q) {ctx : Worker} {lib : Ops.Library} :
    ∀ l : List Statement, (∀ s ∈ l, stmtFx ctx s lib = stepFx s) → Statement.storeNamesL l ⊆ N →
      FxStores N Q (stmtsFx ctx l lib)
  | [], _, _ => FxStores.ok
  | s :: ss, h, hN => by
    simp only [stmtsFx]
    rw [h s List.mem_cons_self]
    exact FxStores.seq (stepFx_stores hQ s fun _ hx => hN (by simp [Statement.storeNamesL, hx]))
      (stmtsFx_stores_step hQ ss (fun t ht => h t (List.mem_cons_of_mem _ ht))
        fun _ hx => hN (by simp [Statement.storeNamesL, hx]))

theorem preS_storeNames (N E C A T r tx : Nat) :
    Statement.storeNamesL (k23PreS N E C A T r tx) = [WarpShuffle.occurrenceName] := rfl

theorem preS_step {ctx : Worker} {lib : Ops.Library} (N E C A T r tx : Nat) :
    ∀ s ∈ k23PreS N E C A T r tx, stmtFx ctx s lib = stepFx s := by
  intro s hs
  simp only [k23PreS, k23F1, k23F2, rankL, factoryFacts, tidL, BlocksCut.declare, SyncCut.declareThreads,
    MemCut.declareRanks, MemCut.declareDeepEP, List.cons_append, List.nil_append, List.mem_cons,
    List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals rfl

/-- Round 91. **The start prefix `occ0`, the launch facts, `DD:56`, `DD:57` writes only the thread's
local cells** (its site-0 counter). -/
theorem preS_writes {ctx : Worker} {lib : Ops.Library} (N E C A T r bx tx : Nat) (m : DistState) :
    ∀ p ∈ (stmtsFx ctx (k23PreS N E C A T r tx) lib).writes
      ⟨m, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, none⟩, LocT r bx tx p := by
  have hst := stmtsFx_stores_step (N := [WarpShuffle.occurrenceName]) (locT_closed r bx tx) (ctx := ctx) (lib := lib)
    (k23PreS N E C A T r tx) (preS_step N E C A T r tx) (by rw [preS_storeNames]; exact fun _ h => h)
  refine hst.writes _ ?_
  intro n rg hm hn
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hn
  subst hn
  simp [namesB, tensors, wxs_eq, WarpShuffle.occurrenceName, WarpShuffle.exchangeName] at hm
  subst hm
  rfl

/-- CANDIDATE (round 91, step 2). **The write footprint of a CTA `bx ≥ 1` start segment**, at every
memory: every cell the segment of thread `tx` of CTA `(r, bx)` at its start may write is a local cell
of the thread, or, if the thread is the elected lane of its warp, a cell
`channel_prefix_matrix[bx - 1, c]` of rank `r` with `c < C` and `c % 4 = tx / 32` (`StartW`). The walk
is computed as in `genK23_startB_walk`: the prefix writes the site-0 counter, the `bx == 0` guard is
false, the `dst_rank` step writes nothing, the channel loop writes inside `StartW`
(`chanLoopW_writes`), and the `DD:114` leaf writes nothing. -/
theorem genK23_startB_writes (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r bx tx : Nat} (hr : r < N)
    (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {pc : Except String Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc) (m : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).writes m,
      StartW C r bx tx q := by
  intro q hq
  rw [genK23_program plan env σ₀ hr hbx htx] at hq
  rcases pc with e | p
  · exact hq.elim
  change q ∈ (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
    (genLib plan N E C T r bx tx)).writes (p.frame m) at hq
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
  have hfr := toExecFrame_eq hf
  subst hfr
  unfold Unroll.walk at hq
  split at hq
  swap
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc
  simp only [Walk.seq, Fx.seq, Set.mem_union] at hq
  rcases hq with hq | hq
  · simp [LocalWord.writeback, Cursor.start, Fx.ok] at hq
  change q ∈ (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ _).writes
    ⟨m, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, none⟩ at hq
  rw [k23Pre_eq, walkL_appendU] at hq
  rcases walkL_plain_writes _ _ _ _ (k23Pre_plain N E C A T r tx) hq with hq | ⟨g, hg, hq⟩
  · exact .inl (preS_writes N E C A T r bx tx m q hq)
  rw [show k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes]))) = k23PreS N E C A T r tx from rfl,
    genK23_preB_run hS hr htx m none] at hg
  cases hg
  simp only [Unroll.walkL] at hq
  rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl] at hq
  simp only [Unroll.walkS] at hq
  have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
  rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)] at hq
  simp only [Walk.cond, Fx.cond, Walk.fx] at hq
  rw [eval_bx0_false (bx := bx) (f := factFrameB N E C A T r bx tx m none) (by omega) (by rfl)] at hq
  change q ∈ (Unroll.walkL _ [] _ (bxRestW tx) _ _ _).writes (factFrameB N E C A T r bx tx m none) at hq
  rw [walkL_bxRestW] at hq
  simp only [Walk.seq, Fx.seq, Walk.fx, Set.mem_union] at hq
  rcases hq with hq | hq
  · exact absurd hq (by simp [stmtFx, stepFx, Expr.stepWrites])
  rw [dst_stepB h1 (by have := hS.2.1; omega) m none] at hq
  rcases hq with hq | hq
  · exact chanLoopW_writes h1 hbx htx m none q hq
  · split at hq
    · simp only [Walk.leaf, Fx.cond, Fx.ok] at hq
      split at hq <;> exact hq.elim
    · exact hq.elim

/-! ## Round 91 B, step 2: leader and cross-CTA disjointness -/

theorem elected_mod {t : Nat} (h : WarpOps.elected 32 0 t = Bool.true) : t % 32 = 0 := by
  simp [WarpOps.elected] at h
  omega

theorem cpmA_inj {C r d c r' d' c' : Nat} (hc : c < C) (hc' : c' < C) (e : cpmA C r d c = cpmA C r' d' c') :
    r = r' ∧ d = d' ∧ c = c' := by
  simp only [cpmA, Addr.mk.injEq, Space.global.injEq] at e
  obtain ⟨rfl, -, ho⟩ := e
  have hC : 0 < C := by omega
  have m1 : (c + d * C) % C = c := by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]
  have m2 : (c' + d' * C) % C = c' := by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc']
  have q1 : (c + d * C) / C = d := by rw [Nat.add_mul_div_right _ _ hC, Nat.div_eq_of_lt hc, Nat.zero_add]
  have q2 : (c' + d' * C) / C = d' := by rw [Nat.add_mul_div_right _ _ hC, Nat.div_eq_of_lt hc', Nat.zero_add]
  have ho' : c + d * C = c' + d' * C := by omega
  refine ⟨rfl, ?_, ?_⟩
  · rw [← q1, ← q2, ho']
  · rw [← m1, ← m2, ho']

/-- CANDIDATE (round 91, step 2). **Leader and cross-CTA disjointness.** A cell in the write bound of
two CTA `bx ≥ 1` start segments belongs to one thread: the local cells of different threads are
different, the elected lanes of different warps of a CTA write different columns of row `bx - 1`,
and different CTAs write different rows (or ranks). -/
theorem startW_inj {C r bx t r' bx' t' : Nat} {p : Addr} (h1 : 1 ≤ bx) (h1' : 1 ≤ bx')
    (h : StartW C r bx t p) (h' : StartW C r' bx' t' p) : r = r' ∧ bx = bx' ∧ t = t' := by
  rcases h with h | ⟨he, c, hc, hcw, rfl⟩ <;> rcases h' with h' | ⟨he', c', hc', hcw', e⟩
  · unfold LocT at h h'
    rw [h] at h'
    simp only [Space.local.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h'
    exact ⟨h'.1.1, h'.1.2, h'.2⟩
  · rw [e] at h; cases h
  · cases h'
  · obtain ⟨rfl, hd, rfl⟩ := cpmA_inj hc hc' e
    have := elected_mod he
    have := elected_mod he'
    refine ⟨rfl, by omega, by omega⟩

/-- Round 91. A segment of `a` at position `i < j` is counted by `segN a` on the first `j` entries. -/
theorem segN_pos {a : Agent} {h : History} {i j : Nat} {o : Occurrence} (hij : i < j) (hi : h[i]? = some o)
    (hs : isSegOf a o = Bool.true) : 0 < segN a (h.take j) := by
  unfold segN
  rw [List.countP_pos_iff]
  refine ⟨o, ?_, hs⟩
  have hl : i < (h.take j).length := by
    have := (List.getElem?_eq_some_iff.1 hi).1
    simp only [List.length_take]; omega
  have e : (h.take j)[i]? = some o := by rw [List.getElem?_take_of_lt hij]; exact hi
  exact List.mem_of_getElem? e

/-- Round 91. **A first segment that touches a cell is the start segment.** In every run whose trace
satisfies `K23LinkB`, a first segment of a CTA `bx ≥ 1` thread that has an access ran at the thread's
start: a `qB114` segment touches no cell, and a `qB115` segment comes after the thread's `DD:114`
return, so after its arrival, which comes after its first segment. -/
theorem genK23_first_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) {i : Nat} {oi : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hi0 : segN (genAgent r bx t) (f.history.take i) = 0) {p : Addr} {k : AccessKind} {md : Dist.Mode}
    (hacc : oi.access p k md) :
    ∃ pc m, (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx t) = some pc ∧
      oi = segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r bx t) pc m := by
  obtain ⟨mi, ⟨pci, hpc, -, ei⟩ | ei | ⟨-, hreti⟩⟩ :=
    (genK23_stageInv plan env σ₀ hN hS hr h1 hbx ht run).seg i oi hoi hsi
  · exact ⟨pci, mi, hpc, ei⟩
  · obtain ⟨hw, hrd⟩ := genK23_seg114_writes plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx ht mi
    rw [ei] at hacc; exact (segOcc_noAccess hw hrd _ _ _ hacc).elim
  · obtain ⟨jr, hjri, hjr⟩ := hreti
    obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
      (by intro t' e; rw [half1_eq] at e; cases e) hjr
    have trB := trace_split_at hob
    rw [heb] at trB
    simp only [Option.toList_some, List.singleton_append] at trB
    have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB t ht
    obtain ⟨ia, hia_lt, hia⟩ := mem_take_filterMap ord
    have := (genK23_first_before plan env σ₀ run hoi hsi hi0 hia).1
    omega

/-- CANDIDATE (round 91, item 9). **Inside a CTA `bx ≥ 1` no `DataRace` pair writes on both sides, and
what is left is a read of one start segment against a write of the other.** Under the premises of
`genK23_race_cta`, if positions `i < j` holding segments of threads `t` and `tx` of CTA `(r, bx)` are
the two positions of a `DataRace` at cell `p`, then both are start segments of different threads, and
`p` is written by one of them and read by the other. Two writes are excluded by `startW_inj`: a cell
both write would belong to one thread, whose two first segments cannot both precede `j`. -/
theorem genK23_race_cta_rw (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r bx tx) oj = Bool.true)
    (race : ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j) :
    t ≠ tx ∧ ∃ p pci pcj mi mj, (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx t) = some pci ∧
      (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pcj ∧
      ((p ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx t)).segment pci).writes mi ∧
          p ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pcj).reads mj) ∨
        (p ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx t)).segment pci).reads mi ∧
          p ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pcj).writes mj)) := by
  obtain ⟨hzi, hzj⟩ := genK23_race_cta plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hij hoi hsi hoj hsj race
  obtain ⟨x, y, p, k, k', md, md', hx, hy, hax, hay, hwr, -, -⟩ := race
  rw [hoi, Option.some.injEq] at hx
  rw [hoj, Option.some.injEq] at hy
  subst hx hy
  obtain ⟨pci, mi, hpi, ei⟩ := genK23_first_start plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht hoi hsi hzi hax
  obtain ⟨pcj, mj, hpj, ej⟩ := genK23_first_start plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx htx hoj hsj hzj hay
  have htt : t ≠ tx := by
    rintro rfl
    have := segN_pos hij hoi hsi
    omega
  refine ⟨htt, p, pci, pcj, mi, mj, hpi, hpj, ?_⟩
  rw [ei] at hax
  rw [ej] at hay
  cases k <;> cases md <;> cases k' <;> cases md' <;>
    simp only [segOcc, Occurrence.access, AccessKind.writes, Bool.false_eq_true, or_self] at hax hay hwr <;>
    first
    | exact .inr ⟨hax, hay⟩
    | exact .inl ⟨hax, hay⟩
    | exact (htt (startW_inj h1 h1 (genK23_startB_writes plan env σ₀ hN hS hr h1 hbx ht hpi mi p hax)
        (genK23_startB_writes plan env σ₀ hN hS hr h1 hbx htx hpj mj p hay)).2.2).elim

/-! ## Round 91 B, step 2: the read footprint of the start segment

The start segment reads no cell of `channel_prefix_matrix` (its `DD:113` store is a target, not a
read) and no local cell of another thread. -/

/-- Round 91. **The read bound of a CTA `bx ≥ 1` start segment**: a local cell of the thread, or a
global cell of its own rank outside `channel_prefix_matrix`. -/
def StartR (r bx tx : Nat) (p : Addr) : Prop :=
  LocT r bx tx p ∨ (p.space = .global r ∧ p.region ≠ ⟨"channel_prefix_matrix"⟩)

theorem startR_closed (r bx tx : Nat) : BaseClosed (StartR r bx tx) := by
  rintro p q hs hr (h | ⟨h1, h2⟩)
  · exact .inl (by unfold LocT at *; rw [hs]; exact h)
  · exact .inr ⟨hs.trans h1, by rw [hr]; exact h2⟩

/-- Round 91. The names the body indexes: its store names, `is_token_in_rank` and the exchange cells. -/
def NR : List Name := N8 ++ [`is_token_in_rank, WarpShuffle.exchangeName]

/-- Round 91. `F` keeps `StoreHome N Q` and, in a `StoreHome N Q` frame, reads only cells in `Q`. -/
structure FxRd (N : List Name) (Q : Addr → Prop) (F : Fx) : Prop where
  stores : FxStores N Q F
  reads : ∀ f, StoreHome N Q f.names → ∀ p ∈ F.reads f, Q p

namespace FxRd
variable {N : List Name} {Q : Addr → Prop}

theorem ok : FxRd N Q Fx.ok := ⟨FxStores.ok, fun _ _ p hp => by simp [Fx.ok] at hp⟩

theorem seq {A B : Fx} (hA : FxRd N Q A) (hB : FxRd N Q B) : FxRd N Q (Fx.seq A B) where
  stores := FxStores.seq hA.stores hB.stores
  reads f h p hp := by
    simp only [Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hA.reads f h p hp
    · split at hp
      · rename_i g hg; exact hB.reads g (hA.stores.keeps f g h hg) p hp
      · simp at hp

theorem cond {α : Type} {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hG : ∀ f, StoreHome N Q f.names → ∀ p ∈ G f, Q p)
    (hk : ∀ x, (∃ f, g f = .ok x) → FxRd N Q (k x)) : FxRd N Q (Fx.cond g G k) where
  stores := FxStores.cond fun x hx => (hk x hx).stores
  reads f h p hp := by
    simp only [Fx.cond, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hG f h p hp
    · split at hp
      · rename_i x hx; exact (hk x ⟨f, hx⟩).reads f h p hp
      · simp at hp

theorem scope {bs : List (Name × Expr.Scalar)} {body : Fx} (hbs : ∀ n r, (n, Expr.Scalar.region r) ∉ bs)
    (hb : FxRd N Q body) : FxRd N Q (Fx.scope bs body) where
  stores := FxStores.scope hbs hb.stores
  reads _ h p hp := hb.reads _ (storeHome_append hbs h) p hp

theorem iter {β : Type} {k : β → Fx} : ∀ xs, (∀ x ∈ xs, FxRd N Q (k x)) → FxRd N Q (Fx.iter k xs)
  | [], _ => ok
  | x :: xs, hk => seq (hk x (by simp)) (iter xs fun y hy => hk y (by simp [hy]))

theorem step (hQ : BaseClosed Q) (s : Statement) (hN : s.storeNames ⊆ N)
    (hr : ∀ f, StoreHome N Q f.names → ∀ p ∈ Expr.stepReads f s, Q p) : FxRd N Q (stepFx s) :=
  ⟨stepFx_stores hQ s hN, hr⟩

end FxRd

theorem NR_eq : NR = [`num_channels, `num_tokens, `num_tokens, `cnt, `cnt, `cnt, WarpShuffle.occurrenceName,
    `is_token_in_rank, WarpShuffle.exchangeName] := by
  decide +kernel

/-- Round 91. A step whose read footprint is empty. -/
theorem rd_step0 {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q) (s : Statement) (hN : s.storeNames ⊆ N)
    (h0 : ∀ f, Expr.stepReads f s = ∅) : FxRd N Q (stepFx s) :=
  FxRd.step hQ s hN fun g _ p hp => by rw [h0 g] at hp; exact hp.elim

/-- Round 91. **The first eight statements of the body read only `StartR` cells**, in every frame whose
buffers bound to `NR` are `StartR`. -/
theorem first8_rd {N E C T r bx tx : Nat} (lib : Ops.Library) :
    FxRd NR (StartR r bx tx) (stmtsFx (genArgs N E C T r bx tx).worker first8 lib) := by
  have hQ := startR_closed r bx tx
  have sub : ∀ s : Statement, (∀ x ∈ s.storeNames, x ∈ NR) → s.storeNames ⊆ NR := fun _ h => h
  have ic : ∀ {f : Expr.Frame} {n : Name} {cs : List Index} {p : Addr}, StoreHome NR (StartR r bx tx) f.names →
      n ∈ NR → p ∈ Expr.indexCell f n cs → StartR r bx tx p := fun hf hn hp => indexCell_store hQ hf hn hp
  have hcnt : FxRd NR (StartR r bx tx) (stmtFx (genArgs N E C T r bx tx).worker cntAlloc lib) := by
    refine ⟨⟨fun f f' h hr => ?_, fun f _ p hp => ?_⟩, fun f _ p hp => ?_⟩
    · rw [cnt_run] at hr
      cases hr
      intro n rg hm hn
      rcases List.mem_cons.1 hm with e | hm
      · cases e; exact .inl rfl
      · exact h n rg hm hn
    · have e : (stmtFx (genArgs N E C T r bx tx).worker cntAlloc lib).writes f = ∅ := rfl
      rw [e] at hp; exact hp.elim
    · have e : (stmtFx (genArgs N E C T r bx tx).worker cntAlloc lib).reads f = ∅ := rfl
      rw [e] at hp; exact hp.elim
  have hd : FxRd NR (StartR r bx tx) (stmtsFx (genArgs N E C T r bx tx).worker [dd110P] lib) := by
    simp only [stmtsFx]
    refine FxRd.seq (FxRd.step hQ dd110P (sub _ (by rw [NR_eq]; decide)) fun f hf p hp => ?_) FxRd.ok
    have e : dd110P = .update (.index `cnt [.atIndex (.integer 0)]) .add (.call `T.if_then_else
        [.pos (.index `is_token_in_rank [.atIndex (.ident `i), .atIndex (.ident `dst_rank)]),
          .pos (.integer 1), .pos (.integer 0)]) := rfl
    rw [e] at hp
    simp [Expr.stepReads, Expr.evalReads, Expr.argReads, Expr.indexReads] at hp
    rcases hp with hp | hp
    · exact ic hf (by rw [NR_eq]; decide) hp
    · exact ic hf (by rw [NR_eq]; decide) hp
  have hlane : FxRd NR (StartR r bx tx) (stmtFx (genArgs N E C T r bx tx).worker lane110P lib) := by
    rw [show stmtFx (genArgs N E C T r bx tx).worker lane110P lib =
      Fx.cond (loopPlan · ⟨.serial, [⟨`i, .binary .add (.ident `token_start_idx) (.ident `lane_id),
        .ident `token_end_idx, .integer 32⟩], [dd110P]⟩) (planReads · ⟨.serial, [⟨`i, .binary .add (.ident `token_start_idx)
          (.ident `lane_id), .ident `token_end_idx, .integer 32⟩], [dd110P]⟩)
        (fun plan => Fx.iter (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker [dd110P] lib)) plan) from rfl]
    refine FxRd.cond (fun f _ p hp => ?_) fun plan ⟨f, hf⟩ => FxRd.iter plan fun b hb => FxRd.scope (loopPlan_integer hf b hb) hd
    obtain ⟨v, hv, hp⟩ := hp
    simp [loopValues] at hv
    rcases hv with rfl | rfl | rfl <;> simp [Expr.evalReads] at hp
  simp only [first8, stmtsFx]
  refine FxRd.seq ?_ (FxRd.seq ?_ (FxRd.seq ?_ (FxRd.seq hcnt (FxRd.seq ?_
    (FxRd.seq hlane (FxRd.seq ?_ (FxRd.seq ?_ FxRd.ok)))))))
  · exact rd_step0 hQ s103 (sub _ (by rw [NR_eq]; decide)) fun f => by
      simp [Expr.stepReads, Expr.evalReads, Expr.argReads, s103]
  · exact rd_step0 hQ s104 (sub _ (by rw [NR_eq]; decide)) fun f => by
      simp [Expr.stepReads, Expr.evalReads, Expr.argReads, s104]
  · exact rd_step0 hQ s105 (sub _ (by rw [NR_eq]; decide)) fun f => by
      simp [Expr.stepReads, Expr.evalReads, Expr.argReads, s105]
  · exact rd_step0 hQ s106 (sub _ (by rw [NR_eq]; decide)) fun f => by
      simp [Expr.stepReads, Expr.evalReads, Expr.indexReads, s106]
  · refine FxRd.step hQ s111 (sub _ (by rw [NR_eq]; decide)) fun f hf p hp => ?_
    simp [Expr.stepReads, Expr.evalReads, Expr.indexReads, s111, WarpShuffle.received, WarpShuffle.occurrence] at hp
    rcases hp with hp | hp
    · exact ic hf (by rw [NR_eq]; decide) hp
    · exact ic hf (by rw [NR_eq]; decide) hp
  · refine FxRd.step hQ _ (sub _ (by rw [NR_eq]; decide)) fun f hf p hp => ?_
    simp [Expr.stepReads, Expr.evalReads, Expr.indexReads, WarpShuffle.occurrence] at hp
    exact ic hf (by rw [NR_eq]; decide) hp

/-- Round 91. `stmtsFx_writes_append` for the read footprint. -/
theorem stmtsFx_reads_append {ctx : Worker} {lib : Ops.Library} :
    ∀ (l m : List Statement) (f : Expr.Frame) {p : Addr}, p ∈ (stmtsFx ctx (l ++ m) lib).reads f →
      p ∈ (stmtsFx ctx l lib).reads f ∨ ∃ g, (stmtsFx ctx l lib).run f = .ok g ∧ p ∈ (stmtsFx ctx m lib).reads g
  | [], m, f, p, h => .inr ⟨f, rfl, h⟩
  | s :: ss, m, f, p, h => by
    simp only [List.cons_append, stmtsFx, Fx.seq, Set.mem_union] at h ⊢
    rcases h with h | h
    · exact .inl (.inl h)
    · cases hs : (stmtFx ctx s lib).run f with
      | error e => rw [hs] at h; exact h.elim
      | ok g1 =>
        rw [hs] at h
        rcases stmtsFx_reads_append ss m g1 h with h | ⟨g, hg, h⟩
        · exact .inl (.inr h)
        · exact .inr ⟨g, hg, h⟩

/-- Round 91. `DD:112`–`DD:113` reads only `cnt[0]`. -/
theorem s112_reads {N E C T r bx tx : Nat} {lib : Ops.Library} {f : Expr.Frame} (b : Bool)
    (hf : StoreHome NR (StartR r bx tx) f.names) :
    ∀ p ∈ (stmtFx (genArgs N E C T r bx tx).worker (s112 b) lib).reads f, StartR r bx tx p := by
  intro p hp
  have e : (stmtFx (genArgs N E C T r bx tx).worker (s112 b) lib).reads f = Expr.evalReads f (.boolean b) ∪
      (if b then stmtsFx (genArgs N E C T r bx tx).worker [s113] lib
        else stmtsFx (genArgs N E C T r bx tx).worker [] lib).reads f := by
    simp only [s112, stmtFx, Fx.cond, eval_bool]
  rw [e] at hp
  simp only [Set.mem_union] at hp
  rcases hp with hp | hp
  · simp [Expr.evalReads] at hp
  cases b
  · simp [stmtsFx, Fx.ok] at hp
  · simp only [if_true, stmtsFx, Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · change p ∈ Expr.stepReads f s113 at hp
      simp [Expr.stepReads, Expr.evalReads, Expr.indexReads, s113] at hp
      exact indexCell_store (startR_closed r bx tx) hf (by rw [NR_eq]; decide) hp
    · split at hp <;> simp [Fx.ok] at hp

/-- Round 91. **One channel iteration reads only `StartR` cells.** -/
theorem chanBody_reads {N E C T r bx tx : Nat} {lib : Ops.Library} {G : Expr.Frame}
    (hs : StoreHome NR (StartR r bx tx) G.names) :
    ∀ p ∈ (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib).reads G, StartR r bx tx p := by
  intro p hp
  rw [chanBody_split] at hp
  rcases stmtsFx_reads_append first8 _ G hp with hp | ⟨g, hg, hp⟩
  · exact (first8_rd lib).reads G hs p hp
  · have hsg := (first8_rd (N := N) (E := E) (C := C) (T := T) lib).stores.keeps G g hs hg
    simp only [stmtsFx, Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact s112_reads _ hsg p hp
    · split at hp <;> simp [Fx.ok] at hp

/-- Round 91. `iter_scope_writes` for the read footprint. -/
theorem iter_scope_reads (body : Fx) (S : Addr → Prop) (g : Expr.Frame) :
    ∀ (xs : List (List (Name × Expr.Scalar))) (m : DistState),
      (∀ x ∈ xs, ∀ m', ∀ p ∈ (Fx.scope x body).reads {g with memory := m'}, S p) →
      ∀ p ∈ (Fx.iter (fun b => Fx.scope b body) xs).reads {g with memory := m}, S p
  | [], m, _ => fun p hp => by simp [Fx.iter, Fx.ok] at hp
  | x :: xs, m, h => by
    intro p hp
    simp only [Fx.iter, Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact h x List.mem_cons_self m p hp
    · split at hp
      · rename_i g1 hg1
        obtain ⟨m1, rfl⟩ := iter_scope_shape body [x] {g with memory := m} g1
          (by show (Fx.scope x body).run _ >>= (Fx.iter _ []).run = _; rw [hg1]; rfl)
        exact iter_scope_reads body S g xs m1 (fun y hy => h y (List.mem_cons_of_mem _ hy)) p hp
      · simp at hp

/-- Round 91. The buffers of `dstFrameB` bound to `NR` are `StartR`. -/
theorem storeHomeR_dstB (N E C A T r bx tx : Nat) (σ : DistState) (fl : Option Expr.Floats) :
    StoreHome NR (StartR r bx tx) (dstFrameB N E C A T r bx tx σ fl).names := by
  intro n rg hm hn
  rw [NR_eq] at hn
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hn
  rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp [dstFrameB, factFrameB, preLaneB, namesB, tensors, wxs_eq, WarpShuffle.occurrenceName,
    WarpShuffle.exchangeName] at hm
  all_goals first
    | (subst hm; exact .inl rfl)
    | (subst hm; exact .inr ⟨rfl, by simp [view]⟩)

/-- CANDIDATE (round 91, step 2). **The channel loop of a CTA `bx ≥ 1` thread reads only `StartR`
cells**, from `dstFrameB` at every memory. -/
theorem chanLoopW_reads {N E C A T r bx tx : Nat} {lib : Ops.Library} (σ : DistState) (fl : Option Expr.Floats) :
    ∀ p ∈ (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).reads (dstFrameB N E C A T r bx tx σ fl),
      StartR r bx tx p := by
  intro p hp
  have e0 : stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib =
      Fx.cond (loopPlan · ⟨.serial, [⟨`channel_id, .ident `warp_id, .ident `num_channels, .ident `num_warps⟩], chanBody tx⟩)
        (planReads · ⟨.serial, [⟨`channel_id, .ident `warp_id, .ident `num_channels, .ident `num_warps⟩], chanBody tx⟩)
        (fun plan => Fx.iter (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)) plan) := by
    rw [chanLoopW_eq]; rfl
  rw [e0] at hp
  simp only [Fx.cond, Set.mem_union] at hp
  rcases hp with hp | hp
  · obtain ⟨v, hv, hp⟩ := hp
    simp [loopValues] at hv
    rcases hv with rfl | rfl | rfl <;> simp [Expr.evalReads] at hp
  split at hp
  · rename_i plan hpl
    refine iter_scope_reads _ (StartR r bx tx) (dstFrameB N E C A T r bx tx σ fl) plan
      (dstFrameB N E C A T r bx tx σ fl).memory (fun x hx m' q hq => ?_) p hp
    refine chanBody_reads (N := N) (E := E) (C := C) (T := T) (r := r) (bx := bx) (tx := tx) (lib := lib)
      (G := ⟨m', x ++ (dstFrameB N E C A T r bx tx σ fl).names, x.map Prod.fst ++ (dstFrameB N E C A T r bx tx σ fl).fixed,
        (dstFrameB N E C A T r bx tx σ fl).floats⟩) ?_ q hq
    exact storeHome_append (loopPlan_integer hpl x hx) (storeHomeR_dstB N E C A T r bx tx σ fl)
  · exact hp.elim

/-- Round 91. `walkL_plain_writes` for the read footprint. -/
theorem walkL_plain_reads {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk) (f : Expr.Frame) {p : Addr}, l.all (plainTop signals) = Bool.true →
      p ∈ (Unroll.walkL ctx signals chk l after K lib).reads f →
      p ∈ (stmtsFx ctx l lib).reads f ∨ ∃ g, (stmtsFx ctx l lib).run f = .ok g ∧ p ∈ K.reads g
  | [], after, K, f, p, _, h => .inr ⟨f, rfl, h⟩
  | s :: ss, after, K, f, p, hl, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hl
    simp only [Unroll.walkL] at h
    rw [walkS_plainEq hl.1] at h
    simp only [Walk.seq, Fx.seq, Walk.fx, Set.mem_union] at h
    simp only [stmtsFx, Fx.seq, Set.mem_union]
    rcases h with h | h
    · exact .inl (.inl h)
    · cases hs : (stmtFx ctx s lib).run f with
      | error e => rw [hs] at h; exact h.elim
      | ok g1 =>
        rw [hs] at h
        rcases walkL_plain_reads ss after K g1 hl.2 h with h | ⟨g, hg, h⟩
        · exact .inl (.inr h)
        · exact .inr ⟨g, hg, h⟩

/-- Round 91. A list of expression steps with empty read footprints reads nothing. -/
theorem stmtsFx_reads_empty {ctx : Worker} {lib : Ops.Library} :
    ∀ l : List Statement, (∀ s ∈ l, stmtFx ctx s lib = stepFx s ∧ ∀ f, Expr.stepReads f s = ∅) →
      ∀ f, ∀ p ∈ (stmtsFx ctx l lib).reads f, False
  | [], _, f, p, hp => by simp [stmtsFx, Fx.ok] at hp
  | s :: ss, h, f, p, hp => by
    simp only [stmtsFx, Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · rw [(h s List.mem_cons_self).1] at hp
      change p ∈ Expr.stepReads f s at hp
      rw [(h s List.mem_cons_self).2 f] at hp
      exact hp
    · split at hp
      · exact stmtsFx_reads_empty ss (fun t ht => h t (List.mem_cons_of_mem _ ht)) _ p hp
      · exact hp

theorem preS_reads0 (N E C A T r tx : Nat) : ∀ s ∈ k23PreS N E C A T r tx, ∀ f, Expr.stepReads f s = ∅ := by
  intro s hs f
  simp only [k23PreS, k23F1, k23F2, rankL, factoryFacts, tidL, BlocksCut.declare, SyncCut.declareThreads,
    MemCut.declareRanks, MemCut.declareDeepEP, List.cons_append, List.nil_append, List.mem_cons,
    List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp [Expr.stepReads, Expr.evalReads, Expr.argReads, Expr.indexReads, occ0, lanes]

/-- CANDIDATE (round 91, step 2). **The read footprint of a CTA `bx ≥ 1` start segment**, at every
memory: every cell the segment of thread `tx` of CTA `(r, bx)` at its start may read is a local cell
of the thread or a global cell of rank `r` outside `channel_prefix_matrix` (`StartR`). The start
prefix, the `bx == 0` guard, the `dst_rank` step and the `DD:114` leaf read nothing; the channel loop
reads `is_token_in_rank`, the thread's exchange cells, its site-0 counter and `cnt`. -/
theorem genK23_startB_reads (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r bx tx : Nat} (hr : r < N)
    (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {pc : Except String Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc) (m : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).reads m,
      StartR r bx tx q := by
  intro q hq
  rw [genK23_program plan env σ₀ hr hbx htx] at hq
  rcases pc with e | p
  · exact hq.elim
  change q ∈ (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
    (genLib plan N E C T r bx tx)).reads (p.frame m) at hq
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
  have hfr := toExecFrame_eq hf
  subst hfr
  unfold Unroll.walk at hq
  split at hq
  swap
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc
  simp only [Walk.seq, Fx.seq, Set.mem_union] at hq
  rcases hq with hq | hq
  · simp [LocalWord.writeback, Cursor.start, Fx.ok] at hq
  change q ∈ (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ _).reads
    ⟨m, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, none⟩ at hq
  rw [k23Pre_eq, walkL_appendU] at hq
  rcases walkL_plain_reads _ _ _ _ (k23Pre_plain N E C A T r tx) hq with hq | ⟨g, hg, hq⟩
  · exact (stmtsFx_reads_empty (k23PreS N E C A T r tx)
      (fun s hs => ⟨preS_step N E C A T r tx s hs, preS_reads0 N E C A T r tx s hs⟩) _ q hq).elim
  rw [show k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes]))) = k23PreS N E C A T r tx from rfl,
    genK23_preB_run hS hr htx m none] at hg
  cases hg
  simp only [Unroll.walkL] at hq
  rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl] at hq
  simp only [Unroll.walkS] at hq
  have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
  rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)] at hq
  simp only [Walk.cond, Fx.cond, Walk.fx, Set.mem_union] at hq
  rcases hq with hq | hq
  · simp [Expr.evalReads] at hq
  rw [eval_bx0_false (bx := bx) (f := factFrameB N E C A T r bx tx m none) (by omega) (by rfl)] at hq
  change q ∈ (Unroll.walkL _ [] _ (bxRestW tx) _ _ _).reads (factFrameB N E C A T r bx tx m none) at hq
  rw [walkL_bxRestW] at hq
  simp only [Walk.seq, Fx.seq, Walk.fx, Set.mem_union] at hq
  rcases hq with hq | hq
  · exact absurd hq (by simp [stmtFx, stepFx, Expr.stepReads, Expr.evalReads])
  rw [dst_stepB h1 (by have := hS.2.1; omega) m none] at hq
  rcases hq with hq | hq
  · exact chanLoopW_reads m none q hq
  · split at hq
    · simp only [Walk.leaf, Fx.cond, Fx.ok, Set.mem_union] at hq
      rcases hq with hq | hq
      · exact hq.elim
      · split at hq <;> exact hq.elim
    · exact hq.elim

/-! ## Round 91 B, item 9: no `DataRace` pair inside a CTA `bx ≥ 1` -/

/-- Round 91. A cell written by the start segment of `t` and read by the start segment of `tx` in
the same CTA belongs to one thread. -/
theorem startW_startR {C r bx t tx : Nat} {p : Addr} (hw : StartW C r bx t p) (hr : StartR r bx tx p) :
    t = tx := by
  rcases hw with hw | ⟨-, c, -, -, rfl⟩ <;> rcases hr with hr | ⟨hs, hreg⟩
  · unfold LocT at hw hr
    rw [hw] at hr
    simp only [Space.local.injEq] at hr
    exact hr.2
  · unfold LocT at hw; rw [hw] at hs; cases hs
  · cases hr
  · exact (hreg rfl).elim

/-- CANDIDATE (round 91, item 9). **No `DataRace` pair inside a CTA `bx ≥ 1`.** In every run of the
generated launch from the int32 range whose trace satisfies `K23LinkB`, two positions `i < j` that
hold segments of threads `t` and `tx` of one CTA `(r, bx)`, `bx ≥ 1`, are not the two positions of a
`DataRace` at any cell. `genK23_race_cta_rw` leaves only a write of one start segment against a read
of the other start segment, of a different thread; `startW_startR` excludes it, because the start
segment writes only its own local cells and its elected `channel_prefix_matrix` cells
(`genK23_startB_writes`) and reads only its own local cells and global cells outside
`channel_prefix_matrix` (`genK23_startB_reads`). No value premise is used. -/
theorem genK23_noRace_cta (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r bx tx) oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  intro race
  obtain ⟨htt, p, pci, pcj, mi, mj, hpi, hpj, h | h⟩ :=
    genK23_race_cta_rw plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hij hoi hsi hoj hsj race
  · exact htt (startW_startR (genK23_startB_writes plan env σ₀ hN hS hr h1 hbx ht hpi mi p h.1)
      (genK23_startB_reads plan env σ₀ hN hS hr h1 hbx htx hpj mj p h.2))
  · exact htt (startW_startR (genK23_startB_writes plan env σ₀ hN hS hr h1 hbx htx hpj mj p h.2)
      (genK23_startB_reads plan env σ₀ hN hS hr h1 hbx ht hpi mi p h.1)).symm

/-! ## Round 91 B, step 1 (part): `K23CpmIn` from the stores and `K23ExchCounts`

Coordinator decision (tier A, round 91): the int32 range of the `channel_prefix_matrix` partial sums
depends on the exchange-cell values, not on sizes, so the tail uses the value part of DL-158 as a
premise. The stored value of `channel_prefix_matrix[bx - 1, c]` is the int32 truncation, twice, of
the exchange cell that the elected lane of warp `c % 4` reads in its iteration `c / 4`
(`s111_s113`): `#warp_exchange[0, c / 4]` of thread `32 * (c % 4)`. -/

/-- **Named premise `K23ExchCounts N C T r bx σ`** (round 91). The value part of DL-158
`WarpShuffle.Faithful`, which K25–K27 already use: for every channel `c < C`, the exchange cell
`#warp_exchange[0, c / 4]` of the elected lane `32 * (c % 4)` of CTA `(r, bx)` holds a token count
`v c` (the `DD:111` warp sum of the 32 lane counts), the counts total at most `T`, and `T < 2^31`. -/
def K23ExchCounts (C T r bx : Nat) (σ : DistState) : Prop :=
  ∃ v : Nat → Nat, (∀ c < C, (σ.cell (exA r bx (32 * (c % 4)) (c / 4))).readAs .int = some (v c : Int)) ∧
    psum (fun j => (v j : Int)) C ≤ T ∧ T < 2^31

/-- CANDIDATE (round 91, step 1). **`K23CpmIn` from the four leaders' stores and `K23ExchCounts`.** If
row `bx - 1` of `channel_prefix_matrix` at memory `τ` holds, at each `c < C`, the value the `DD:113`
store of the elected lane of warp `c % 4` writes (the double int32 truncation of its exchange cell at
memory `σ`, `s111_s113`), then `K23ExchCounts` at `σ` gives `K23CpmIn C r (bx - 1) τ`. The premise
`hst` is the visibility statement of step 1, which is not proved here. -/
theorem k23CpmIn_of_exch {C T r bx : Nat} {σ τ : DistState}
    (hst : ∀ c < C, ∃ z, (σ.cell (exA r bx (32 * (c % 4)) (c / 4))).readAs .int = some z ∧
      τ.cell (cpmA C r (bx - 1) c) = .of .int (nw (nw z)))
    (hx : K23ExchCounts C T r bx σ) : K23CpmIn C r (bx - 1) τ := by
  obtain ⟨v, hv, hT, hT31⟩ := hx
  refine k23CpmIn_of_counts (v := v) (T := T) (fun c hc => ?_) hT hT31
  obtain ⟨z, hz, hcell⟩ := hst c hc
  rw [hv c hc, Option.some.injEq] at hz
  subst hz
  have h1 := psum_nat_mono v (Nat.succ_le_of_lt hc)
  have h2 := psum_nat_nonneg v c
  simp only [psum] at h1
  rw [hcell, nw_nw, nw_of (by omega) (by omega)]

#axiomsClean locT_closed
#axiomsClean chanBody_split
#axiomsClean N8_eq
#axiomsClean stmtsFx_writes_append
#axiomsClean cnt_stores
#axiomsClean lane_stores
#axiomsClean first8_stores
#axiomsClean indexCell_idx2e
#axiomsClean s112_writes
#axiomsClean chanBody_writes
#axiomsClean iter_scope_writes
#axiomsClean storeHome_dstB
#axiomsClean chanLoop_writes_of
#axiomsClean chanLoopW_writes
#axiomsClean walkL_plain_writes
#axiomsClean stmtsFx_stores_step
#axiomsClean preS_storeNames
#axiomsClean preS_step
#axiomsClean preS_writes
#axiomsClean genK23_startB_writes
#axiomsClean elected_mod
#axiomsClean cpmA_inj
#axiomsClean startW_inj
#axiomsClean segN_pos
#axiomsClean genK23_first_start
#axiomsClean genK23_race_cta_rw
#axiomsClean startR_closed
#axiomsClean FxRd.ok
#axiomsClean FxRd.seq
#axiomsClean FxRd.cond
#axiomsClean FxRd.scope
#axiomsClean FxRd.iter
#axiomsClean FxRd.step
#axiomsClean NR_eq
#axiomsClean rd_step0
#axiomsClean first8_rd
#axiomsClean stmtsFx_reads_append
#axiomsClean s112_reads
#axiomsClean chanBody_reads
#axiomsClean iter_scope_reads
#axiomsClean storeHomeR_dstB
#axiomsClean chanLoopW_reads
#axiomsClean walkL_plain_reads
#axiomsClean stmtsFx_reads_empty
#axiomsClean preS_reads0
#axiomsClean genK23_startB_reads
#axiomsClean startW_startR
#axiomsClean genK23_noRace_cta
#axiomsClean k23CpmIn_of_exch
#print axioms genK23_startB_writes
#print axioms genK23_startB_reads
#print axioms startW_inj
#print axioms genK23_race_cta_rw
#print axioms genK23_noRace_cta
#print axioms k23CpmIn_of_exch

end VeriTile.Bench.DeepEP.GeneratedK23
