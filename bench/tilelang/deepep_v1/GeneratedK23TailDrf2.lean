import bench.tilelang.deepep_v1.GeneratedK23TailDrf

/-! # #2597 K23, round 91 B: the write footprint of a CTA `bx ≥ 1` start segment

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new.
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

theorem sub_N8 {s : Statement} (h : s.storeNames ⊆ N8) : s.storeNames ⊆ N8 := h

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

end VeriTile.Bench.DeepEP.GeneratedK23
