import bench.tilelang.deepep_v1.GeneratedK23TailDrf2

/-! # #2597 K23, round 92 B: run-level write bounds, visibility of row `bx - 1`, cross-CTA DRF

UNSIGNED, CANDIDATE, NO CLAIM. Every theorem here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. Item 5 stays the named hypothesis
`K23LinkB` (writer A).

**Step 1, run-level write bounds.** `genK23_step_cpm`: in every run, a step that changes a cell
`channel_prefix_matrix[bx - 1, j]` of rank `r` (`bx ≥ 1`) is the start segment of the elected lane
of warp `j % 4` of CTA `(r, bx)` (before any other segment of it), or the `qB115` tail of its
thread 0. CTA 0 segments write only `Q0` cells (local, or global outside `channel_prefix_matrix`
and `is_token_in_rank`; `genK23_seg0_writes`, through the reachable-state invariant
`genK23_reach0`); CTA 0 group members likewise (`genK23_members0`); other CTAs write their own row
(`genK23_startB_writes`, `genK23_seg115_writes0`); `T.sync_threads()` halves write no cell; no
delivery is ever enabled (`genK23_pending_nil`).

**Step 2, visibility.** `genK23_vis`: when thread 0 is ready at `qB115`, each cell of row `bx - 1`
holds what its leader's start segment left in it. Not proved here: the value that start segment
stores in terms of the exchange cells at the initial memory, so the `_x` twins without `K23CpmIn`
are not stated.

**Step 3, DRF of the CTAs `bx ≥ 1`.** `genK23_noRace_B`: no two segments of threads of CTAs
`bx, bx' ≥ 1` form a `DataRace` pair (same CTA: `genK23_noRace_cta`; different CTAs:
`genK23_noRace_xcta`, from the footprints `genK23_seg_foot`). Pairs with CTA 0 are not covered.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Step 1 (a): the `tx = 0` tail writes only its own row -/

/-- Round 92. A cell of row `d` of rank `r`'s `channel_prefix_matrix`. -/
def RowW (C r d : Nat) (p : Addr) : Prop := ∃ j < C, p = cpmA C r d j

/-- Round 92. **The `DD:115`–`DD:117` tail writes only row `d`**, on every frame naming
`channel_prefix_matrix`, `dst_rank = d < N`, `num_channels = C` and `tx = 0` with `i` free. -/
theorem tail_writes0 {ctx : Worker} {lib : Ops.Library} {G : Expr.Frame} {N C r d : Nat}
    (hcp : G.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : G.names.lookup `dst_rank = some (.integer (d : Int)))
    (hk : G.names.lookup `num_channels = some (.integer (C : Int)))
    (ht : G.names.lookup `tx = some (.integer 0))
    (hi : G.fixed.contains `i = Bool.false) (hdN : d < N) :
    ∀ q ∈ (stmtsFx ctx [.branch (.binary .eq (.ident `tx) (.integer 0)) [loopT] []] lib).writes G,
      RowW C r d q := by
  intro q hq
  simp only [stmtsFx, Fx.seq, Set.mem_union] at hq
  rcases hq with hq | hq
  swap
  · split at hq <;> simp [Fx.ok] at hq
  have e : (stmtFx ctx (.branch (.binary .eq (.ident `tx) (.integer 0)) [loopT] []) lib).writes G =
      (stmtsFx ctx [loopT] lib).writes G := by
    simp only [stmtFx, Fx.cond, eval_tx0_true ht, if_true]
  rw [e] at hq
  simp only [stmtsFx, Fx.seq, Set.mem_union] at hq
  rcases hq with hq | hq
  swap
  · split at hq <;> simp [Fx.ok] at hq
  have e0 : stmtFx ctx loopT lib = Fx.cond (loopPlan · lT) (planReads · lT)
      (fun plan => Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan) := rfl
  rw [e0] at hq
  simp only [Fx.cond, loopPlanT hk hi] at hq
  refine iter_scope_writes _ (RowW C r d) G _ G.memory (fun x hx m' p hp => ?_) q hq
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hx
  have hj' := List.mem_range.1 hj
  simp only [Fx.scope, bodyT, stmtsFx, Fx.seq, Set.mem_union] at hp
  rcases hp with hp | hp
  swap
  · split at hp <;> simp [Fx.ok] at hp
  change p ∈ Expr.indexCell _ `channel_prefix_matrix [.atIndex (.ident `dst_rank), .atIndex (.ident `i)] at hp
  rw [indexCell_idx2e (R := N) (C := C) (i := d) (j := j + 1) (lk rfl hcp) rfl (eval_ident (lk rfl hd))
    (eval_ident lk_head) hdN (by omega)] at hp
  exact ⟨j + 1, by omega, by simpa [view, cpmA] using hp⟩

/-- CANDIDATE (round 92, step 1). **The `qB115` segment of thread 0 of CTA `(r, bx)`, `bx ≥ 1`,
writes only cells of row `bx - 1` of rank `r`'s `channel_prefix_matrix`**, at every memory. -/
theorem genK23_seg115_writes0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (m : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx 0)).segment
        (.ok (qB115 N E C A T r bx 0))).writes m, RowW C r (bx - 1) q := by
  intro q hq
  rw [genK23_program plan env σ₀ hr hbx (by norm_num),
    (program_eq_hides _ _ _ (rfl : hidesL (qB115 N E C A T r bx 0).signals Bool.false
      (qB115 N E C A T r bx 0).todo = Bool.false)).1] at hq
  have hn : Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx 0).signals) (qB115 N E C A T r bx 0).code =
      Bool.false := rfl
  change q ∈ (Nested.walk _ _ (qB115 N E C A T r bx 0) _).writes _ at hq
  unfold Nested.walk at hq
  rw [if_neg (by rw [hn]; decide)] at hq
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond] at hq
  simp only [show (qB115 N E C A T r bx 0).pending = none from rfl,
    show (qB115 N E C A T r bx 0).code = (bxRestW 0).drop 3 from rfl, tailB_eq] at hq
  rcases hq with (hq | hq) | hq
  · exact hq.elim
  · exact tail_writes0 (N := N) rfl rfl rfl rfl rfl (by omega) q hq
  · split at hq
    · split at hq <;> exact hq.elim
    · exact hq.elim

/-! ## Step 1 (b): CTA 0 never writes `channel_prefix_matrix` or `is_token_in_rank` -/

/-- Round 92. A cell that is local, or global outside `channel_prefix_matrix` and
`is_token_in_rank`. -/
def Q0 (p : Addr) : Prop :=
  (∀ q, p.space ≠ .global q) ∨ (p.region ≠ ⟨"channel_prefix_matrix"⟩ ∧ p.region ≠ ⟨"is_token_in_rank"⟩)

theorem q0_closed : BaseClosed Q0 := by
  rintro p q hs hr (h | h)
  · exact .inl fun q' => hs ▸ h q'
  · exact .inr (hr ▸ h)

theorem q0_local (p : Addr) (h : ∀ q, p.space ≠ .global q) : Q0 p := .inl h

open private binary from VeriTile.TileLang.DSL.Expr in
/-- Round 92. On a frame that binds `bx` to `0`, the condition `bx == 0` is `true`. -/
theorem eval_bx0_true {f : Expr.Frame} (h : f.names.lookup `bx = some (.integer ((0 : Nat) : Int))) :
    Expr.eval f (.binary .eq (.ident `bx) (.integer 0)) = .ok (.boolean Bool.true) := by
  have e : Expr.eval f (.binary .eq (.ident `bx) (.integer 0)) =
      binary f.floats .eq (.integer ((0 : Nat) : Int)) (.integer 0) := by
    simp [Expr.eval, h]
  rw [e]
  rfl

/-- CANDIDATE (round 92). **The walk of a CTA 0 start cursor, computed**: it runs the start prefix
to `factFrameB` (`genK23_preB_run`), takes the `bx == 0` arm, and stops at the `DD:61` leaf. -/
theorem genK23_start0_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r tx : Nat} (hr : r < N)
    (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) (σ : DistState) :
    (Unroll.walk (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion p
      (genLib plan N E C T r 0 tx)).run (p.frame σ) =
      (Walk.leaf (Unroll.check (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion p
          (dd61 :: ((bx0 Bool.true).tail ++ ([] ++ [])))) (dd61 :: ((bx0 Bool.true).tail ++ ([] ++ [])))).run
        (factFrameB N E C A T r 0 tx σ none) := by
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (by omega) htx hs
  have hfr := toExecFrame_eq hf
  subst hfr
  unfold Unroll.walk
  split
  swap
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc
  show (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ _).run
    ⟨σ, wxs r 0 tx ++ namesB N E C T r 0, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, none⟩ = _
  rw [k23Pre_eq, walkL_appendU, walkL_plainEq _ _ _ _ (k23Pre_plain N E C A T r tx)]
  rw [show k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes]))) = k23PreS N E C A T r tx from rfl,
    genK23_preB_run hS hr htx σ none, ok_bind']
  rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl]
  simp only [Unroll.walkL, Unroll.walkS]
  have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
  rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)]
  show (Expr.eval _ _ >>= _) = _
  rw [eval_bx0_true (f := factFrameB N E C A T r 0 tx σ none) (by rfl), ok_bind']
  show (Unroll.walkL _ [] _ (bx0 Bool.true) _ _ _).run (factFrameB N E C A T r 0 tx σ none) = _
  have hst : Unroll.stop [] dd61 = Bool.true := by decide +kernel
  simp only [bx0, List.cons_append, Unroll.walkL]
  rw [show dd61 = Cursor.rendezvousCall Bool.false `barrier_signal from rfl]
  simp only [Cursor.rendezvousCall, Unroll.walkS, Unroll.plain]
  rw [if_pos (by rw [← hst]; rfl)]
  rfl

/-- Round 92. The names CTA 0 stores to after its start: those of `DD:61`–`DD:107`. -/
def L0 : List Name := Statement.storeNamesL (dd61 :: (bx0 Bool.true).tail)

theorem L0_noCpm : `channel_prefix_matrix ∉ L0 ∧ `is_token_in_rank ∉ L0 := by decide +kernel

/-- Round 92. The frame after a CTA 0 start walk binds the names of `L0` to buffers in `Q0`. -/
theorem storeHome0 (N E C A T r tx : Nat) (σ : DistState) :
    StoreHome L0 Q0 (factFrameB N E C A T r 0 tx σ none).names := by
  intro n rg hm hn
  obtain ⟨h1, h2⟩ := L0_noCpm
  simp only [factFrameB, preLaneB, namesB, tensors, wxs_eq, List.cons_append, List.nil_append,
    List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
  repeat' rcases hm with ⟨rfl, hm⟩ | hm
  all_goals first
    | exact absurd hn h1
    | exact absurd hn h2
    | (left; intro q; simp [exR, ocR]; done)
    | (right; constructor <;> simp [view]; done)
    | (rename_i hm; injection hm with hm; subst hm; right; constructor <;> simp [view]; done)

/-- Round 92. **The CTA 0 cursor invariant**: the remaining code stores only to `L0`, and the names
bind those to buffers in `Q0`. -/
def K0 (p : Cursor) : Prop := Statement.storeNamesL p.todo ⊆ L0 ∧ StoreHome L0 Q0 p.names

/-- Round 92. **One program step keeps a store invariant** (`genK23_next_inv` for any base-closed
`Q`): from a walk whose frame binds the names of `L` inside `Q` and whose rest stores only to `L`,
every continuation stores only to `L` with names bound inside `Q`. -/
theorem next_invQ (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} {Q : Addr → Prop}
    {p : Cursor} (σ : DistState) {fr : Expr.Frame × List Statement}
    (hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr)
    (hs : StoreHome L Q fr.1.names) (hrest : Statement.storeNamesL fr.2 ⊆ L)
    (hsite : ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true) :
    Cursor.Conts (fun q => Statement.storeNamesL q.todo ⊆ L ∧ StoreHome L Q q.names)
      ((Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  rw [hr]
  show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (Nested.resume p fr.2) fr.1 with
  | error e => trivial
  | ok n =>
    have ht := Unroll.cutIn_todo (p := Nested.resume p fr.2) hrest hc
    have hn := Unroll.cutIn_names hsite hc
    cases n with
    | finish => trivial
    | emitGroup h t k => exact fun vs q hq => ⟨ht vs q hq, (hn vs q hq).storeHome hs⟩

/-- Round 92. The CTA 0 reachable-state invariant: a ready cursor is the start cursor or has `K0`;
every continuation of a waiting group has `K0`. -/
def Cur0 (st : Option (Except String Cursor)) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → st = some (.ok p) ∨ K0 p
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → K0 p

/-- CANDIDATE (round 92, step 1). **Every reachable state of a CTA 0 thread is its start or has `K0`.**
The first step from the start takes the `bx == 0` arm and stops at `DD:61` (`genK23_start0_walk`),
with names in `Q0` (`storeHome0`); every later step keeps `K0` (`next_invQ`, `Unroll.walk_rest`,
`Unroll.walk_keeps_stores`, `genK23_siteNames`). -/
theorem genK23_reach0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r tx : Nat} (hr : r < N)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) c) :
    Cur0 ((genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx)) c := by
  induction h with
  | start h => intro p hp; subst hp; exact .inl h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr (by omega) htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg : Cursor.Conts K0 ((Unroll.program (genArgs N E C T r 0 tx).worker
          (genArgs N E C T r 0 tx).signalRegion (genLib plan N E C T r 0 tx)).next (.ok p) σ) := by
        cases hw : (Unroll.walk (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion p
            (genLib plan N E C T r 0 tx)).run (p.frame σ) with
        | error e =>
          show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
            Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
          rw [hw]; trivial
        | ok fr =>
          have hsite := genK23_siteNames plan env σ₀ hN r 0 tx hr (by omega) htx p σ fr hpc hw
          rcases ih p rfl with hst | hk
          · have hw' := hw
            rw [genK23_start0_walk plan env σ₀ hN hS hr htx hst σ] at hw'
            obtain ⟨_, -, e⟩ := Walk.map_ok hw'
            subst e
            exact next_invQ plan N E C T r 0 tx σ hw (storeHome0 N E C A T r tx σ)
              (fun x hx => by simpa [L0] using hx) hsite
          · exact next_invQ plan N E C T r 0 tx σ hw
              (Unroll.walk_keeps_stores q0_closed q0_local
                (threadLibraryAt_contractsStore q0_closed _ _ _ _ plan) _ p hk.1 hk.2 hw)
              (Unroll.walk_rest _ p hk.1 (p.frame σ) fr.1 fr.2 hw) hsite
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion
        (genLib plan N E C T r 0 tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => .inr (ih _ _ hp)

theorem locT_q0 {r bx tx : Nat} {p : Addr} (h : LocT r bx tx p) : Q0 p :=
  .inl fun q e => by unfold LocT at h; rw [h] at e; cases e

/-- CANDIDATE (round 92). **The start segment of a CTA 0 thread writes only its local cells**, at
every memory: the prefix writes the site-0 counter, the `bx == 0` guard and the `DD:61` leaf write
nothing. -/
theorem genK23_start0_writes (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r tx : Nat} (hr : r < N)
    (htx : tx < 128) {pc : Except String Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (m : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment pc).writes m,
      LocT r 0 tx q := by
  intro q hq
  rw [genK23_program plan env σ₀ hr (by omega) htx] at hq
  rcases pc with e | p
  · exact hq.elim
  change q ∈ (Unroll.walk (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion p
    (genLib plan N E C T r 0 tx)).writes (p.frame m) at hq
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (by omega) htx hs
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
    ⟨m, wxs r 0 tx ++ namesB N E C T r 0, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, none⟩ at hq
  rw [k23Pre_eq, walkL_appendU] at hq
  rcases walkL_plain_writes _ _ _ _ (k23Pre_plain N E C A T r tx) hq with hq | ⟨g, hg, hq⟩
  · exact preS_writes N E C A T r 0 tx m q hq
  rw [show k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes]))) = k23PreS N E C A T r tx from rfl,
    genK23_preB_run hS hr htx m none] at hg
  cases hg
  simp only [Unroll.walkL] at hq
  rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl] at hq
  simp only [Unroll.walkS] at hq
  have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
  rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)] at hq
  simp only [Walk.cond, Fx.cond, Walk.fx] at hq
  rw [eval_bx0_true (f := factFrameB N E C A T r 0 tx m none) (by rfl)] at hq
  change q ∈ (Unroll.walkL _ [] _ (bx0 Bool.true) _ _ _).writes (factFrameB N E C A T r 0 tx m none) at hq
  have hst : Unroll.stop [] dd61 = Bool.true := by decide +kernel
  simp only [bx0, List.cons_append, Unroll.walkL] at hq
  rw [show dd61 = Cursor.rendezvousCall Bool.false `barrier_signal from rfl] at hq
  simp only [Cursor.rendezvousCall, Unroll.walkS, Unroll.plain] at hq
  rw [if_pos (by rw [← hst]; rfl)] at hq
  simp only [Walk.leaf, Fx.cond, Fx.ok] at hq
  split at hq <;> exact hq.elim

/-- CANDIDATE (round 92, step 1). **No segment of a CTA 0 thread writes a `channel_prefix_matrix`
or `is_token_in_rank` cell**, at any reachable program state and any memory: the start segment
writes only local cells (`genK23_start0_writes`); at every later state `K0` holds
(`genK23_reach0`), so the name-level footprint `Unroll.program_segment_writes_thread` lies in `Q0`. -/
theorem genK23_seg0_writes (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r tx : Nat} (hr : r < N)
    (htx : tx < 128) {pc : Except String Cursor}
    (hpc : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ready pc)) (m : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment pc).writes m, Q0 q := by
  intro q hq
  rcases pc with e | p
  · rw [genK23_program plan env σ₀ hr (by omega) htx] at hq
    exact hq.elim
  rcases genK23_reach0 plan env σ₀ hN hS hr htx hpc p rfl with hst | hk
  · exact locT_q0 (genK23_start0_writes plan env σ₀ hN hS hr htx hst m q hq)
  · rw [genK23_program plan env σ₀ hr (by omega) htx] at hq
    rcases Unroll.program_segment_writes_thread (genArgs N E C T r 0 tx).worker
        (genArgs N E C T r 0 tx).worker.mode (genArgs N E C T r 0 tx).worker.support
        (genArgs N E C T r 0 tx).worker.rounding plan _ p m q hq with ⟨n, hn, reg, hm, h1, h2⟩ | h
    · exact q0_closed _ _ h1 h2 (hk.2 n reg hm (hk.1 hn))
    · exact .inl h

/-! ## Step 1 (c): group members -/

/-- Round 92. `k23_writeHome_notNT` for `Q0`. -/
theorem writeHome_q0 {names : List (Name × Expr.Scalar)} {M L : List Name}
    (hs : StoreHome L Q0 names) (hM : M ⊆ L) {c : Addr} (h : WriteHome names M c) : Q0 c := by
  obtain ⟨m, hm, r, hr, hreg, hsp⟩ := h
  rcases hs m r hr (hM hm) with h1 | h1
  · rcases hsp with e | ⟨g, d, e1, -⟩
    · exact .inl fun q hq => h1 q (e.symm.trans hq)
    · exact absurd e1 (h1 g)
  · exact .inr (hreg ▸ h1)

/-- Round 92. `cutIn_membersNT` for `Q0`, with the same proof. -/
theorem cutIn_members0 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {L : List Name} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCL p.todo) (hL : Statement.storeNamesL p.todo ⊆ L)
    (hs : StoreHome L Q0 f.names) (h : Unroll.cutIn ctx layout p f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome Q0 y := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f x xs k with
  | _ kk ih =>
  have cA : p.cutAfter ctx layout f = .ok (.emitGroup x xs k) → ∀ y ∈ x :: xs, MemberHome Q0 y := by
    intro h
    refine Cursor.cutAfter_members (W := Q0) (fun s ss hr => ⟨?_, fun c hc => ?_⟩)
      (fun R ops hR => by rw [hT] at hR; cases hR) h
    · rw [Cursor.todo_split] at hN
      have h2 := (ncl_append.1 hN).2
      rw [hr] at h2
      exact nc_head (ncl_cons.1 h2).1
    · refine writeHome_q0 hs (fun m hm => hL ?_) hc
      rw [Cursor.todo_split, Statement.storeNamesL_append, hr]
      simp only [Statement.storeNamesL, List.mem_append]
      exact .inr (.inl hm)
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      have hN' := hN
      rw [hp] at hN'
      obtain ⟨h1, -⟩ := ncl_cons.1 hN'
      rw [ncl_unit] at h1
      have hst : NCL (t :: S) := (ncl_append.1 h1).2
      have htL : t.storeNames ⊆ L := fun m hm => hL (by
        rw [hp]
        simp only [Statement.storeNamesL, Unroll.unit, Statement.storeNames, Statement.storeNamesL_append,
          Unroll.storeNamesL_replayable hR, List.nil_append, List.mem_append]
        exact .inl (.inl hm))
      split at h
      · cases h
      · split at h
        · rename_i g hg
          have hsg : StoreHome L Q0 g.names :=
            (stmtsFx_stores q0_closed q0_local ctx
              (libraryAt_contractsStore q0_closed ctx _ _ _) Rb
              (by rw [Unroll.storeNamesL_replayable hR]; exact List.nil_subset _)).keeps _ _
              (fun n r hn hm => by
                change (n, Expr.Scalar.region r) ∈ (i, Expr.Scalar.integer v) :: f.names at hn
                rcases List.mem_cons.1 hn with e | hn
                · cases e
                · exact hs n r hn hm) hg
          obtain ⟨n0, h0, e⟩ := Walk.map_ok h
          cases n0 with
          | finish => cases e
          | emitGroup e0 es k0 =>
            cases e
            split at h0
            · have hSL : Statement.storeNamesL (t :: S) ⊆ L := fun m hm => hL (by
                rw [hp]
                simp only [Statement.storeNamesL, Unroll.unit, Statement.storeNames, Statement.storeNamesL_append,
                  Unroll.storeNamesL_replayable hR, List.nil_append, List.mem_append] at hm ⊢
                exact .inl hm)
              exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) rfl hst hSL hsg h0 rfl
            exact fun y hy => (Cursor.resolveCut_members (nc_head (ncl_cons.1 hst).1) h0 y hy).imp_left
              fun h1 c hc => writeHome_q0 hsg htL (h1 c hc)
        · cases h
    · exact cA h
  · exact cA h

/-- CANDIDATE (round 92, step 1). **Every member of a group a reachable CTA 0 state emits writes only
cells in `Q0`** and initiates no transfer. -/
theorem genK23_members0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r tx : Nat} (hr : r < N)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hw : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.waiting h t k)) :
    ∀ x ∈ h :: t, MemberHome Q0 x := by
  cases hw with
  | @next pc σ _ hpc hc =>
    rw [genK23_program plan env σ₀ hr (by omega) htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some _ at hc
      cases hc
    | ok p =>
      have hcl := genK23_reach_clean plan env σ₀ hN hr (by omega) htx hpc p rfl
      have htn := genK23_reach_tn plan env σ₀ hN hr (by omega) htx hpc p rfl
      change Next.cursor ((((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
        Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)) = _ at hc
      cases hr' : (Unroll.walk (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion p
          (genLib plan N E C T r 0 tx)).run (p.frame σ) with
      | error e => rw [hr'] at hc; cases hc
      | ok fr =>
        rw [hr'] at hc
        change Next.cursor ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ at hc
        have hsr : StoreHome L0 Q0 fr.1.names ∧ Statement.storeNamesL fr.2 ⊆ L0 := by
          rcases genK23_reach0 plan env σ₀ hN hS hr htx hpc p rfl with hst | hk
          · have hw' := hr'
            rw [genK23_start0_walk plan env σ₀ hN hS hr htx hst σ] at hw'
            obtain ⟨_, -, e⟩ := Walk.map_ok hw'
            subst e
            exact ⟨storeHome0 N E C A T r tx σ, fun x hx => by simpa [L0] using hx⟩
          · exact ⟨Unroll.walk_keeps_stores q0_closed q0_local
              (threadLibraryAt_contractsStore q0_closed _ _ _ _ plan) _ p hk.1 hk.2 hr',
              Unroll.walk_rest _ p hk.1 (p.frame σ) fr.1 fr.2 hr'⟩
        cases hcut : Unroll.cutIn (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion
            (Nested.resume p fr.2) fr.1 with
        | error e => rw [hcut] at hc; cases hc
        | ok n =>
          rw [hcut] at hc
          cases n with
          | finish => cases hc
          | emitGroup h' t' k' =>
            cases hc
            exact cutIn_members0 (p := Nested.resume p fr.2) htn (walk_clean _ p hcl (p.frame σ) fr.1 fr.2 hr')
              hsr.2 hsr.1 hcut

/-- Round 92. A `T.sync_threads()` half writes no memory cell. -/
theorem half_writeCells (c : Cta) (k : Nat) : (SyncCut.half c 128 k).writeCells = ∅ := by
  unfold SyncCut.half
  split <;> simp [Event.writeCells, SyncCut.phaseObject]

theorem cpm_not_q0 {C r d j : Nat} : ¬ Q0 (cpmA C r d j) := by
  rintro (h | ⟨h, -⟩)
  · exact h r rfl
  · exact h rfl

/-! ## Step 1 (d): the run-level writers of row `bx - 1` -/

/-- CANDIDATE (round 92, step 1). **The only steps that change a cell of row `bx - 1` of rank `r`'s
`channel_prefix_matrix`**, in every run: the start segment of the elected lane of the warp
`j % 4` of CTA `(r, bx)` (while it has run no segment), or the `qB115` segment of its thread 0.
Every other writer is excluded:
- a CTA 0 segment writes only `Q0` cells (`genK23_seg0_writes`);
- a start segment of another CTA `bx' ≥ 1` writes its own row `bx' - 1` (`genK23_startB_writes`);
- a `qB114` segment, and a `qB115` segment of a thread `≠ 0`, write nothing;
- the `qB115` segment of thread 0 of another CTA writes its own row (`genK23_seg115_writes0`);
- a CTA 0 group member writes only `Q0` cells (`genK23_members0`), and a CTA `bx' ≥ 1` group is a
  `T.sync_threads()` half, which writes no cell;
- no delivery is enabled (`genK23_pending_nil`, `genK23_grpNT`). -/
theorem genK23_step_cpm (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {σ : DistState} {xs : Schedule}
    {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) {r bx j : Nat} (h1 : 1 ≤ bx)
    (hbx : bx < N + 1) (hj : j < C)
    (hne : t.mem.cell (cpmA C r (bx - 1) j) ≠ s.mem.cell (cpmA C r (bx - 1) j)) :
    ∃ tx, tx < 128 ∧ c = .agent (genAgent r bx tx) ∧
      ((∃ pc, s.pc (genAgent r bx tx) = some (.ready pc) ∧
          (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc ∧
          segN (genAgent r bx tx) s.history = 0 ∧ WarpOps.elected 32 0 tx = Bool.true ∧ j % 4 = tx / 32) ∨
        (tx = 0 ∧ s.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0))))) := by
  have hR := run_reach r0
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have hreach := hR.1 _ _ atPC
    have hw : cpmA C r (bx - 1) j ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem := by
      by_contra hw
      exact hne ((genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success _ hw)
    obtain ⟨pc0, hs0⟩ := pcReach_started hreach
    obtain ⟨r', bx', tx', hr', hbx', htx', rfl⟩ := genK23_start_some hs0
    rcases Nat.eq_zero_or_pos bx' with rfl | h1'
    · exact absurd (genK23_seg0_writes plan env σ₀ hN hS hr' htx' hreach s.mem _ hw) cpm_not_q0
    rcases (genK23_stageInv plan env σ₀ hN hS hr' h1' hbx' htx' r0).pc _ atPC with
      ⟨pc1, e, hst, hz⟩ | (e | e) | (e | ⟨e, -⟩)
    · cases e
      rcases genK23_startB_writes plan env σ₀ hN hS hr' h1' hbx' htx' hst s.mem _ hw with hl | ⟨he, c', hc', hcw, e'⟩
      · exact absurd hl (by simp [LocT, cpmA])
      · obtain ⟨rfl, hd, rfl⟩ := cpmA_inj hj hc' e'
        obtain rfl : bx' = bx := by omega
        exact ⟨tx', htx', rfl, .inl ⟨pc, atPC, hst, hz, he, hcw⟩⟩
    · cases e
    · cases e
      rw [(genK23_seg114_writes plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr' hbx' htx' s.mem).1] at hw
      exact hw.elim
    · cases e
    · cases e
      by_cases t0 : tx' = 0
      · subst t0
        obtain ⟨j', hj', e'⟩ := genK23_seg115_writes0 plan env σ₀ hr' h1' hbx' s.mem _ hw
        obtain ⟨rfl, hd, -⟩ := cpmA_inj hj hj' e'
        obtain rfl : bx' = bx := by omega
        exact ⟨0, by omega, rfl, .inr ⟨rfl, atPC⟩⟩
      · rw [(genK23_seg115_ne plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr' hbx' htx' t0 s.mem).1] at hw
        exact hw.elim
  | @fire a h tl k final values atPC owned events =>
    exfalso
    apply hne
    have hreach := hR.1 _ _ atPC
    obtain ⟨pc0, hs0⟩ := pcReach_started hreach
    obtain ⟨r', bx', tx', hr', hbx', htx', rfl⟩ := genK23_start_some hs0
    refine events.cell_frame (fun x hx hwc => ?_)
    rcases Nat.eq_zero_or_pos bx' with rfl | h1'
    · exact cpm_not_q0 ((genK23_members0 plan env σ₀ hN hS hr' htx' hreach x hx).1 _ hwc)
    · rcases (genK23_stageInv plan env σ₀ hN hS hr' h1' hbx' htx' r0).pc _ atPC with
        ⟨_, e, -⟩ | (e | e) | (e | ⟨e, -⟩)
      all_goals cases e
      all_goals
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        subst hx
        rw [half_writeCells] at hwc
        exact hwc
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
    simp at outstanding

/-! ## Step 2: visibility of row `bx - 1` at the tail -/

/-- Round 92. The leader of column `c`: the elected lane of warp `c % 4`. -/
theorem leader_eq {c tx : Nat} (he : WarpOps.elected 32 0 tx = Bool.true) (hw : c % 4 = tx / 32) :
    tx = 32 * (c % 4) := by
  have := elected_mod he
  omega

theorem step_hist {P : Type} {l : Launch P} {u v : Config P} {ch : Choice} (st : step l u ch v) :
    ∃ X, v.history = u.history ++ X := by
  cases st with
  | segment => exact ⟨_, rfl⟩
  | fire _ _ events => exact ⟨_, fireGroup_history events⟩
  | deliver => exact ⟨_, rfl⟩

theorem segN_le_append (a : Agent) (h X : History) : segN a h ≤ segN a (h ++ X) := by
  simp [segN, List.countP_append]

/-- Round 92. **The visibility invariant of column `c`** of row `bx - 1`: the leader `L` of the column
is still at its start with no segment run, or thread 0 has finished, or `L` has run a segment and
the cell holds what `L`'s start segment left in it, from some memory. -/
def VisInv (l : Launch (Except String Cursor)) (r bx C c : Nat) (pc0 : Except String Cursor)
    (u : Config (Except String Cursor)) : Prop :=
  (u.pc (genAgent r bx (32 * (c % 4))) = some (.ready pc0) ∧ segN (genAgent r bx (32 * (c % 4))) u.history = 0) ∨
    u.pc (genAgent r bx 0) = none ∨
    (0 < segN (genAgent r bx (32 * (c % 4))) u.history ∧ ∃ m m',
      ((l.program (genAgent r bx (32 * (c % 4)))).segment pc0).run m = some m' ∧
      u.mem.cell (cpmA C r (bx - 1) c) = m'.cell (cpmA C r (bx - 1) c))

/-- CANDIDATE (round 92, step 2). **One step keeps the visibility invariant**, by the run-level
writer bound `genK23_step_cpm`: once the leader has run its start segment, only thread 0's tail
changes the cell, and after the tail thread 0 has finished (`genK23_finishB`). -/
theorem visInv_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {σ : DistState} {xs : Schedule}
    {u v : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs u)
    (st : step (genK23Launch plan env σ₀ N E C A T) u ch v) {r bx c : Nat} {pc0 : Except String Cursor}
    (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hc : c < C)
    (hV : VisInv (genK23Launch plan env σ₀ N E C A T) r bx C c pc0 u) :
    VisInv (genK23Launch plan env σ₀ N E C A T) r bx C c pc0 v := by
  obtain ⟨X, hX⟩ := step_hist st
  have hmono : segN (genAgent r bx (32 * (c % 4))) u.history ≤ segN (genAgent r bx (32 * (c % 4))) v.history := by
    rw [hX]; exact segN_le_append _ _ _
  have h3 : 0 < segN (genAgent r bx (32 * (c % 4))) u.history → (∃ m m',
      (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx (32 * (c % 4)))).segment pc0).run m = some m' ∧
      u.mem.cell (cpmA C r (bx - 1) c) = m'.cell (cpmA C r (bx - 1) c)) →
      VisInv (genK23Launch plan env σ₀ N E C A T) r bx C c pc0 v := by
    rintro hpos ⟨m, m', hrun, he⟩
    by_cases hne : v.mem.cell (cpmA C r (bx - 1) c) = u.mem.cell (cpmA C r (bx - 1) c)
    · exact .inr (.inr ⟨by omega, m, m', hrun, hne.trans he⟩)
    · obtain ⟨tx, htx, rfl, ⟨pc, -, -, hz, he', hw⟩ | ⟨rfl, hT⟩⟩ :=
        genK23_step_cpm plan env σ₀ hN hS r0 st h1 hbx hc hne
      · obtain rfl := leader_eq he' hw
        omega
      · right; left
        cases st with
        | segment atPC =>
          rw [hT] at atPC; cases atPC
          simp [Function.update_self, genK23_finishB plan env σ₀ hr hbx (by norm_num : 0 < 128), Next.cursor]
        | fire atPC => rw [hT] at atPC; cases atPC
  rcases hV with ⟨hp, hz⟩ | hn | ⟨hpos, hex⟩
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      by_cases ea : a = genAgent r bx (32 * (c % 4))
      · subst ea
        rw [hp] at atPC
        cases atPC
        subst code
        refine .inr (.inr ⟨?_, u.mem, mem, success, rfl⟩)
        simp [segN, List.countP_append, isSegOf]
      · left
        refine ⟨by simp only [Function.update_of_ne (Ne.symm ea)]; exact hp, ?_⟩
        rw [segN_append_nonseg (fun o ho => by simp at ho; subst ho; simp [isSegOf, ea])]
        exact hz
    | @fire a h tl k final values atPC owned events =>
      have ea : a ≠ genAgent r bx (32 * (c % 4)) := fun e => by subst e; rw [hp] at atPC; cases atPC
      left
      refine ⟨by simp only [Function.update_of_ne (Ne.symm ea)]; exact hp, ?_⟩
      show segN _ final.history = 0
      rw [fireGroup_history events, segN_append_nonseg (fun o ho => by
        obtain ⟨x, -, rfl⟩ := List.mem_map.1 ho; rfl)]
      exact hz
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
      simp at outstanding
  · right; left
    cases st with
    | @segment a pc seg mem atPC =>
      have ea : a ≠ genAgent r bx 0 := fun e => by subst e; rw [hn] at atPC; cases atPC
      simp only [Function.update_of_ne (Ne.symm ea)]; exact hn
    | @fire a h tl k final values atPC =>
      have ea : a ≠ genAgent r bx 0 := fun e => by subst e; rw [hn] at atPC; cases atPC
      simp only [Function.update_of_ne (Ne.symm ea)]; exact hn
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
      simp at outstanding
  · exact h3 hpos hex

/-- CANDIDATE (round 92, step 2). **The visibility invariant holds in every run** (`visInv_step`
from the initial configuration, where the leader is at its start with no segment). -/
theorem genK23_visInv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx c : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hc : c < C) {pc0 : Except String Cursor}
    (hst : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx (32 * (c % 4))) = some pc0) :
    VisInv (genK23Launch plan env σ₀ N E C A T) r bx C c pc0 f := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      VisInv (genK23Launch plan env σ₀ N E C A T) r bx C c pc0 s →
      VisInv (genK23Launch plan env σ₀ N E C A T) r bx C c pc0 f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      intro xs r0 h
      exact ih (xs ++ [_]) (k23Run_snoc r0 st) (visInv_step plan env σ₀ hN hS r0 st hr h1 hbx hc h)
  exact H run [] (.nil _) (.inl ⟨by simp [Launch.initial, hst], by simp [Launch.initial, segN]⟩)

/-- CANDIDATE (round 92, step 2). **Visibility: when thread 0 of CTA `(r, bx)`, `bx ≥ 1`, is ready at
its `qB115` tail, each cell `channel_prefix_matrix[bx - 1, c]`, `c < C`, holds what the start
segment of the column's leader (the elected lane `32 · (c % 4)`) left in it.** In every run from the
int32 range whose trace satisfies `K23LinkB`. Thread 0 is past its `DD:114` return
(`genK23_stageInv`), so the leader's `DD:114` arrival is in the trace (`genK23_order114`) and its
start segment has run (`AltInv.iss`); after it only thread 0's tail writes the cell
(`genK23_visInv`). -/
theorem genK23_vis (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx c : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hc : c < C)
    (h0 : f.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0)))) :
    ∃ pc0 m m', (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx (32 * (c % 4))) = some pc0 ∧
      (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx (32 * (c % 4)))).segment pc0).run m = some m' ∧
      f.mem.cell (cpmA C r (bx - 1) c) = m'.cell (cpmA C r (bx - 1) c) := by
  have htx : 32 * (c % 4) < 128 := by omega
  -- thread 0 is past its return
  have hnc : noColStore (Statement.subsL (qB115 N E C A T r bx 0).code) = Bool.true := by
    rw [show (qB115 N E C A T r bx 0).code = (bxRestW 0).drop 3 from rfl]
    decide +kernel
  obtain ⟨jr, hjri, hjr⟩ : RetBefore (genAgent r bx 0) r bx f.history f.history.length := by
    rcases (genK23_stageInv plan env σ₀ hN hS hr h1 hbx (by norm_num) run).pc _ h0 with
      ⟨pc, e, hs0, -⟩ | (e | e) | (e | ⟨-, hret⟩)
    · cases e
      exact absurd hs0 (genK23_start_ne_code plan env σ₀ hN hr hbx (by norm_num) hnc)
    · cases e
    · cases e
    · cases e
    · exact hret
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half1_eq] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB (32 * (c % 4)) htx
  obtain ⟨ia, -, hia⟩ := mem_take_filterMap ord
  obtain ⟨oa, hoa, hea, hpa⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half0_eq] at e; cases e) hia
  have hio : isIssOf (genAgent r bx (32 * (c % 4))) oa = Bool.true := by
    cases oa with
    | segment => simp [Occurrence.event?] at hea
    | delivered => simp [Occurrence.program?] at hpa
    | issued b x => simp only [Occurrence.program?, Option.some.injEq] at hpa; simp [isIssOf, hpa]
  have hpos : 0 < segN (genAgent r bx (32 * (c % 4))) f.history := by
    have h1' := (Run.altInv run (genAgent r bx (32 * (c % 4)))).iss ia oa hoa hio
    have hm : segN (genAgent r bx (32 * (c % 4))) (f.history.take ia) ≤ segN (genAgent r bx (32 * (c % 4))) f.history :=
      (List.take_prefix _ _).sublist.countP_le
    omega
  obtain ⟨pc0, hst⟩ : ∃ pc0, (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx (32 * (c % 4))) = some pc0 := by
    cases oa with
    | issued b x =>
      simp only [Occurrence.program?, Option.some.injEq] at hpa
      subst hpa
      obtain ⟨h, t, k, hw, -⟩ := (run_reach run).2 _ (List.mem_of_getElem? hoa)
      exact pcReach_started hw
    | _ => simp [isIssOf] at hio
  rcases genK23_visInv plan env σ₀ hN hS run hr h1 hbx hc hst with ⟨-, hz⟩ | hn | ⟨-, m, m', hrun, he⟩
  · omega
  · rw [h0] at hn; cases hn
  · exact ⟨pc0, m, m', hst, hrun, he⟩

/-! ## Step 3: no `DataRace` pair between segments of two different CTAs `bx, bx' ≥ 1` -/

/-- Round 92. **The `DD:115`–`DD:117` tail reads only row `d`.** -/
theorem tail_reads0 {ctx : Worker} {lib : Ops.Library} {G : Expr.Frame} {N C r d : Nat}
    (hcp : G.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : G.names.lookup `dst_rank = some (.integer (d : Int)))
    (hk : G.names.lookup `num_channels = some (.integer (C : Int)))
    (ht : G.names.lookup `tx = some (.integer 0))
    (hi : G.fixed.contains `i = Bool.false) (hdN : d < N) (hC : C < 2^31) :
    ∀ q ∈ (stmtsFx ctx [.branch (.binary .eq (.ident `tx) (.integer 0)) [loopT] []] lib).reads G,
      RowW C r d q := by
  intro q hq
  simp only [stmtsFx, Fx.seq, Set.mem_union] at hq
  rcases hq with hq | hq
  swap
  · split at hq <;> simp [Fx.ok] at hq
  simp only [stmtFx, Fx.cond, eval_tx0_true ht, Set.mem_union, if_true] at hq
  rcases hq with hq | hq
  · simp [Expr.evalReads] at hq
  simp only [stmtsFx, Fx.seq, Set.mem_union] at hq
  rcases hq with hq | hq
  swap
  · split at hq <;> simp [Fx.ok] at hq
  have e0 : stmtFx ctx loopT lib = Fx.cond (loopPlan · lT) (planReads · lT)
      (fun plan => Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan) := rfl
  rw [e0] at hq
  simp only [Fx.cond, loopPlanT hk hi, Set.mem_union] at hq
  rcases hq with hq | hq
  · obtain ⟨v, hv, hq⟩ := hq
    have hv' : v = .integer 1 ∨ v = .ident `num_channels ∨ v = .integer 1 := by simpa [lT, loopValues] using hv
    obtain rfl | rfl | rfl := hv' <;> simp [Expr.evalReads] at hq
  refine iter_scope_reads _ (RowW C r d) G _ G.memory (fun x hx m' p hp => ?_) q hq
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hx
  have hj' := List.mem_range.1 hj
  simp only [Fx.scope, bodyT, stmtsFx, Fx.seq, Set.mem_union] at hp
  rcases hp with hp | hp
  swap
  · split at hp <;> simp [Fx.ok] at hp
  change p ∈ Expr.stepReads _ updT at hp
  simp only [updT, Expr.stepReads, Expr.evalReads, Expr.indexReads, Set.mem_union, Set.empty_union,
    Set.union_empty] at hp
  rcases hp with hp | hp
  · rw [indexCell_idx2e (R := N) (C := C) (i := d) (j := j) (lk rfl hcp) rfl (eval_ident (lk rfl hd))
      (eval_sub1 lk_head (by omega)) hdN (by omega)] at hp
    exact ⟨j, by omega, by simpa [view, cpmA] using hp⟩
  · rw [indexCell_idx2e (R := N) (C := C) (i := d) (j := j + 1) (lk rfl hcp) rfl (eval_ident (lk rfl hd))
      (eval_ident lk_head) hdN (by omega)] at hp
    exact ⟨j + 1, by omega, by simpa [view, cpmA] using hp⟩

/-- CANDIDATE (round 92, step 3). **The `qB115` segment of thread 0 of CTA `(r, bx)`, `bx ≥ 1`, reads
only cells of row `bx - 1`** of rank `r`'s `channel_prefix_matrix`, at every memory. -/
theorem genK23_seg115_reads0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hC : C < 2^31) (m : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx 0)).segment
        (.ok (qB115 N E C A T r bx 0))).reads m, RowW C r (bx - 1) q := by
  intro q hq
  rw [genK23_program plan env σ₀ hr hbx (by norm_num),
    (program_eq_hides _ _ _ (rfl : hidesL (qB115 N E C A T r bx 0).signals Bool.false
      (qB115 N E C A T r bx 0).todo = Bool.false)).1] at hq
  have hn : Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx 0).signals) (qB115 N E C A T r bx 0).code =
      Bool.false := rfl
  change q ∈ (Nested.walk _ _ (qB115 N E C A T r bx 0) _).reads _ at hq
  unfold Nested.walk at hq
  rw [if_neg (by rw [hn]; decide)] at hq
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond] at hq
  simp only [show (qB115 N E C A T r bx 0).pending = none from rfl,
    show (qB115 N E C A T r bx 0).code = (bxRestW 0).drop 3 from rfl, tailB_eq] at hq
  rcases hq with (hq | hq) | hq
  · exact hq.elim
  · exact tail_reads0 (N := N) rfl rfl rfl rfl rfl (by omega) hC q hq
  · split at hq
    · simp only [Set.empty_union] at hq
      split at hq <;> exact hq.elim
    · exact hq.elim

/-- Round 92. The write footprint of a segment of thread `t` of a CTA `bx ≥ 1`. -/
def WFoot (C r bx t : Nat) (p : Addr) : Prop := StartW C r bx t p ∨ (t = 0 ∧ RowW C r (bx - 1) p)

/-- Round 92. The read footprint of a segment of thread `t` of a CTA `bx ≥ 1`. -/
def RFoot (C r bx t : Nat) (p : Addr) : Prop := StartR r bx t p ∨ (t = 0 ∧ RowW C r (bx - 1) p)

/-- CANDIDATE (round 92, step 3). **Every segment of a CTA `bx ≥ 1` thread in every run writes inside
`WFoot` and reads inside `RFoot`**: it ran at its start, at `qB114` or at `qB115`
(`genK23_stageInv`), with the footprints of `genK23_startB_writes`, `genK23_startB_reads`,
`genK23_seg114_writes`, `genK23_seg115_ne`, `genK23_seg115_writes0` and `genK23_seg115_reads0`. -/
theorem genK23_seg_foot (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx t : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (ht : t < 128) {n : Nat} {o : Occurrence}
    (hn : f.history[n]? = some o) (hs : isSegOf (genAgent r bx t) o = Bool.true) {p : Addr} {k : AccessKind}
    {md : Dist.Mode} (hacc : o.access p k md) :
    (k.writes = Bool.true → WFoot C r bx t p) ∧ (k.writes = Bool.false → RFoot C r bx t p) := by
  have hC : C < 2^31 := hS.2.2.2.1
  obtain ⟨m, ⟨pc, hst, -, rfl⟩ | rfl | ⟨rfl, -⟩⟩ := (genK23_stageInv plan env σ₀ hN hS hr h1 hbx ht run).seg n o hn hs
  · cases k <;> cases md <;> simp only [segOcc, Occurrence.access] at hacc
    · exact ⟨fun h => absurd h (by decide), fun _ => .inl (genK23_startB_reads plan env σ₀ hN hS hr h1 hbx ht hst m p hacc)⟩
    · exact ⟨fun _ => .inl (genK23_startB_writes plan env σ₀ hN hS hr h1 hbx ht hst m p hacc), fun h => absurd h (by decide)⟩
  · obtain ⟨hw, hrd⟩ := genK23_seg114_writes plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx ht m
    exact (segOcc_noAccess hw hrd p k md hacc).elim
  · by_cases t0 : t = 0
    · subst t0
      cases k <;> cases md <;> simp only [segOcc, Occurrence.access] at hacc
      · exact ⟨fun h => absurd h (by decide), fun _ => .inr ⟨rfl, genK23_seg115_reads0 plan env σ₀ hr h1 hbx hC m p hacc⟩⟩
      · exact ⟨fun _ => .inr ⟨rfl, genK23_seg115_writes0 plan env σ₀ hr h1 hbx m p hacc⟩, fun h => absurd h (by decide)⟩
    · obtain ⟨hw, hrd⟩ := genK23_seg115_ne plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx ht t0 m
      exact (segOcc_noAccess hw hrd p k md hacc).elim

/-- CANDIDATE (round 92, step 3). **A cell written by a segment of CTA `(r, bx)` and touched by a
segment of CTA `(r', bx')`, both `≥ 1`, forces the same CTA**: local cells are the thread's own,
the start segments and the tail write row `bx - 1` of rank `r` (`cpmA_inj`), and the reads outside
the local cells avoid `channel_prefix_matrix`. -/
theorem foot_disj {C r bx t r' bx' t' : Nat} {p : Addr} (h1 : 1 ≤ bx) (h1' : 1 ≤ bx')
    (hw : WFoot C r bx t p) (h' : WFoot C r' bx' t' p ∨ RFoot C r' bx' t' p) : r = r' ∧ bx = bx' := by
  have row : ∀ {r bx j r' bx' j'}, j < C → j' < C → cpmA C r (bx - 1) j = cpmA C r' (bx' - 1) j' →
      1 ≤ bx → 1 ≤ bx' → r = r' ∧ bx = bx' := fun hj hj' e h1 h1' => by
    obtain ⟨rfl, hd, -⟩ := cpmA_inj hj hj' e
    exact ⟨rfl, by omega⟩
  have locCpm : ∀ {r bx t C r' d j}, ¬ LocT r bx t (cpmA C r' d j) := fun h => by simp [LocT, cpmA] at h
  rcases hw with (hl | ⟨-, c, hc, -, rfl⟩) | ⟨-, j, hj, rfl⟩
  · rcases h' with ((hl' | ⟨-, c', hc', -, rfl⟩) | ⟨-, j', hj', rfl⟩) | ((hl' | ⟨hg, -⟩) | ⟨-, j', hj', rfl⟩)
    · unfold LocT at hl hl'; rw [hl] at hl'; simp at hl'; exact ⟨hl'.1.1, hl'.1.2⟩
    · exact (locCpm hl).elim
    · exact (locCpm hl).elim
    · unfold LocT at hl hl'; rw [hl] at hl'; simp at hl'; exact ⟨hl'.1.1, hl'.1.2⟩
    · unfold LocT at hl; rw [hl] at hg; cases hg
    · exact (locCpm hl).elim
  all_goals
    rcases h' with ((hl' | ⟨-, c', hc', -, e⟩) | ⟨-, j', hj', e⟩) | ((hl' | ⟨-, hg⟩) | ⟨-, j', hj', e⟩)
    all_goals first
      | exact (locCpm hl').elim
      | exact (hg rfl).elim
      | exact row (by assumption) (by assumption) e h1 h1'

/-- CANDIDATE (round 92, step 3). **No two segments of two different CTAs `bx, bx' ≥ 1` touch a
common cell with one of them writing it**, in every run: `genK23_seg_foot` and `foot_disj`. No link,
order or value premise is used. -/
theorem genK23_noRace_xcta (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx t r' bx' t' : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (ht : t < 128)
    (hr' : r' < N) (h1' : 1 ≤ bx') (hbx' : bx' < N + 1) (ht' : t' < 128) (hne : ¬ (r = r' ∧ bx = bx'))
    {i j : Nat} {oi oj : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ p k k' md md', oi.access p k md ∧ oj.access p k' md' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) := by
  rintro ⟨p, k, k', md, md', ha, hb, hw⟩
  have fa := genK23_seg_foot plan env σ₀ hN hS run hr h1 hbx ht hoi hsi ha
  have fb := genK23_seg_foot plan env σ₀ hN hS run hr' h1' hbx' ht' hoj hsj hb
  rcases hw with hw | hw
  · have hb' : WFoot C r' bx' t' p ∨ RFoot C r' bx' t' p := by
      cases hk : k'.writes
      · exact .inr (fb.2 hk)
      · exact .inl (fb.1 hk)
    exact hne (foot_disj h1 h1' (fa.1 hw) hb')
  · have ha' : WFoot C r bx t p ∨ RFoot C r bx t p := by
      cases hk : k.writes
      · exact .inr (fa.2 hk)
      · exact .inl (fa.1 hk)
    obtain ⟨e1, e2⟩ := foot_disj h1' h1 (fb.1 hw) ha'
    exact hne ⟨e1.symm, e2.symm⟩

/-- CANDIDATE (round 92, step 3). **DRF of the CTAs `bx ≥ 1`**: in every run from the int32 range
whose trace satisfies `K23LinkB`, no two segments of threads of CTAs `bx, bx' ≥ 1` (of any ranks)
form a `DataRace` pair. The same CTA is `genK23_noRace_cta` (round 91); different CTAs are
`genK23_noRace_xcta`. -/
theorem genK23_noRace_B (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t r' bx' t' : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (hr' : r' < N) (h1' : 1 ≤ bx') (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  by_cases e : r = r' ∧ bx = bx'
  · obtain ⟨rfl, rfl⟩ := e
    exact genK23_noRace_cta plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht ht' hij hoi hsi hoj hsj
  · rintro ⟨x, y, p, k, k', m, m', hx, hy, ha, hb, hw, -, -⟩
    rw [hoi, Option.some.injEq] at hx
    rw [hoj, Option.some.injEq] at hy
    subst hx hy
    exact genK23_noRace_xcta plan env σ₀ hN hS run hr h1 hbx ht hr' h1' hbx' ht' e hoi hsi hoj hsj
      ⟨p, k, k', m, m', ha, hb, hw⟩

#axiomsClean tail_writes0
#axiomsClean genK23_seg115_writes0
#axiomsClean q0_closed
#axiomsClean q0_local
#axiomsClean eval_bx0_true
#axiomsClean genK23_start0_walk
#axiomsClean L0_noCpm
#axiomsClean storeHome0
#axiomsClean next_invQ
#axiomsClean genK23_reach0
#axiomsClean locT_q0
#axiomsClean genK23_start0_writes
#axiomsClean genK23_seg0_writes
#axiomsClean writeHome_q0
#axiomsClean cutIn_members0
#axiomsClean genK23_members0
#axiomsClean half_writeCells
#axiomsClean cpm_not_q0
#axiomsClean genK23_step_cpm
#axiomsClean leader_eq
#axiomsClean step_hist
#axiomsClean segN_le_append
#axiomsClean visInv_step
#axiomsClean genK23_visInv
#axiomsClean genK23_vis
#axiomsClean tail_reads0
#axiomsClean genK23_seg115_reads0
#axiomsClean genK23_seg_foot
#axiomsClean foot_disj
#axiomsClean genK23_noRace_xcta
#axiomsClean genK23_noRace_B
#print axioms genK23_seg0_writes
#print axioms genK23_members0
#print axioms genK23_step_cpm
#print axioms genK23_vis
#print axioms genK23_noRace_xcta
#print axioms genK23_noRace_B

end VeriTile.Bench.DeepEP.GeneratedK23
