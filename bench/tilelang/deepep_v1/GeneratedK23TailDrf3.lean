import bench.tilelang.deepep_v1.GeneratedK23TailDrf2

/-! # #2597 K23, round 92 B: run-level write bounds, visibility of row `bx - 1`, cross-CTA DRF

UNSIGNED, CANDIDATE, NO CLAIM. Every theorem here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes.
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

end VeriTile.Bench.DeepEP.GeneratedK23
