import bench.tilelang.deepep_v1.GeneratedK23Wit

/-! # #2597 K23, round 89A: the `bx ≥ 1` cell frame, the run-to-trace link and the start

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.

**The frame (K23 remaining 1).** The memory condition of `genK23_uwalkB_init` asks that column
`bx - 1` of `is_token_in_rank` and the thread's exchange cells still hold their initial contents
where the thread takes its first step.
- `genK23_itr_frameS`: in every run, every global `is_token_in_rank` cell keeps its initial value.
  It is the round 19–24 `num_tokens_*` frame (`genK23_nt_frameS`) with the predicate `NotItr` in
  place of `NotNT`: the store names of the K23 code bind no `is_token_in_rank` buffer
  (`k23StartTodo_noItr`, by `decide`), and that is kept along every reachable cursor and every
  group member by the same P17/P17b/P17d lemmas.
- `genK23_exA_step`: a step of any other agent, or a delivery, keeps the exchange cells of thread
  `(r, bx, tx)`. They are local cells of that thread, and `AccessibleAt` admits only that thread.

**The link (K23 remaining 5).** `genK23_linkB`: in every run from `σI` with the two input
conditions `hb` and `hx` on `σI`, the entries of a `bx ≥ 1` thread are a prefix of `k23SegB`.
**No fault (K23 remaining 5).** `genK23_startB_seg_ok`, `genK23_seg114_ok`, `genK23_seg115_ok_ne`:
the segments of a `bx ≥ 1` thread run.

**The start (K23 remaining 3).** `genK23_startB_ok`: the start of every thread is `.ok`, for every
`N` with `K23Sizes` and a launch state `σ₀` with `N` ranks.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The `is_token_in_rank` frame -/

/-- Round 89A. A cell that is not a global cell of the `is_token_in_rank` region. -/
def NotItr (p : Addr) : Prop := (∀ q, p.space ≠ .global q) ∨ p.region ≠ ⟨"is_token_in_rank"⟩

theorem notItr_baseClosed : BaseClosed NotItr := by
  rintro p q hs hr (h | h)
  · exact .inl fun q' => hs ▸ h q'
  · exact .inr (hr ▸ h)

theorem notItr_local (p : Addr) (h : ∀ q, p.space ≠ .global q) : NotItr p := .inl h

/-- Round 89A. Column `d` of `is_token_in_rank` is not `NotItr`. -/
theorem not_notItr_itr (N r j d : Nat) : ¬ NotItr (itrAddr N r j d) := by
  rintro (h | h)
  · exact h r rfl
  · exact h rfl

/-- CANDIDATE (round 89A). **The K23 code stores to no `is_token_in_rank` name** (by `decide`). -/
theorem k23StartTodo_noItr (N E C A T r tx : Nat) :
    `is_token_in_rank ∉ Statement.storeNamesL (k23StartTodo N E C A T r tx) := by
  rw [k23StartTodo_storeNames]
  decide +kernel

/-- Round 89A. The buffers of a K23 start frame bound to names the start code stores to are not
`is_token_in_rank` buffers. -/
theorem genK23_start_storeHomeI {N E C A T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    StoreHome (Statement.storeNamesL (k23StartTodo N E C A T r tx)) NotItr (wFrame r bx tx fr).names := by
  intro n reg hm hn
  have h1 := k23StartTodo_noItr N E C A T r tx
  rcases List.mem_append.1 hm with hm | hm
  · simp only [wxs, WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
      List.not_mem_nil, or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact .inl (by simp)
  · unfold ScaleArgs.toExecFrame at h
    split at h
    · cases h
    split at h
    · cases h
    cases h
    rcases List.mem_append.1 hm with hm | hm
    · have := (List.of_mem_zip hm).2
      simp at this
    · simp only [genArgs, tensors, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
        List.not_mem_nil, or_false] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩
      case _ => exact .inr (by simp [view])
      case _ => exact .inr (by simp [view])
      case _ => exact absurd hn h1
      all_goals exact .inr (by simp [view])

/-- Round 89A. **The cursor invariant** for `is_token_in_rank`: the remaining code stores only to
names in `L`, bound to buffers outside `is_token_in_rank`. -/
def K23ItrInv (L : List Name) (p : Cursor) : Prop :=
  Statement.storeNamesL p.todo ⊆ L ∧ StoreHome L NotItr p.names

theorem genK23_start_invI (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    K23ItrInv k23StartNames p := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  have e := k23StartTodo_storeNames N E C A T r tx
  refine ⟨fun x h => ?_, ?_⟩
  · change x ∈ Statement.storeNamesL (k23StartTodo N E C A T r tx) at h
    rw [e] at h; exact h
  · have h2 := genK23_start_storeHomeI (A := A) hf
    rw [e] at h2; exact h2

theorem genK23_next_invI (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} {p : Cursor}
    (σ : DistState) (hi : K23ItrInv L p)
    (hsite : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr →
      ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true) :
    Cursor.Conts (K23ItrInv L) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : StoreHome L NotItr fr.1.names :=
      Unroll.walk_keeps_stores notItr_baseClosed notItr_local
        (threadLibraryAt_contractsStore notItr_baseClosed _ _ _ _ plan) _ p hi.1 hi.2 hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have ht := Unroll.cutIn_todo (Unroll.walk_rest _ p hi.1 (p.frame σ) fr.1 fr.2 hr) hc
      have hn := Unroll.cutIn_names (hsite fr hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => ⟨ht vs q hq, (hn vs q hq).storeHome hs⟩

def K23CurItr (L : List Name) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → K23ItrInv L p
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → K23ItrInv L p

theorem genK23_reach_invI (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurItr k23StartNames c := by
  have hsite := genK23_siteNames plan env σ₀ (N := N) (E := E) (C := C) (A := A) (T := T) hN
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_invI plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_invI plan N E C T r bx tx σ (ih p rfl)
        (fun fr hw => hsite r bx tx hr hbx htx p σ fr hpc hw)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- CANDIDATE (round 89A). `K23ItrInv` at every reachable ready cursor, with no premise but the
size bound. -/
theorem genK23_hinvI (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) :
    ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23ItrInv k23StartNames p := by
  intro a p h
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  exact genK23_reach_invI plan env σ₀ hN hr hbx htx h p rfl

/-- CANDIDATE (round 89A). **No reachable segment writes an `is_token_in_rank` cell.** -/
theorem genK23_segItr (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) :
    ∀ a pc, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready pc) → ∀ m,
      ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes m, NotItr q := by
  intro a pc h m q hq
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  rw [genK23_program plan env σ₀ hr hbx htx] at hq
  cases pc with
  | error e => simp [Unroll.program] at hq
  | ok p =>
    have hi := genK23_hinvI plan env σ₀ hN _ p h
    rcases Unroll.program_segment_writes_thread (genArgs N E C T r bx tx).worker
        (genArgs N E C T r bx tx).worker.mode (genArgs N E C T r bx tx).worker.support
        (genArgs N E C T r bx tx).worker.rounding plan _ p m q hq with ⟨n, hn, reg, hm, h1, h2⟩ | h
    · exact notItr_baseClosed _ _ h1 h2 (hi.2 n reg hm (hi.1 hn))
    · exact .inl h

theorem k23_writeHome_notItr {names : List (Name × Expr.Scalar)} {M L : List Name}
    (hs : StoreHome L NotItr names) (hM : M ⊆ L) {c : Addr} (h : WriteHome names M c) : NotItr c := by
  obtain ⟨m, hm, r, hr, hreg, hsp⟩ := h
  rcases hs m r hr (hM hm) with h1 | h1
  · rcases hsp with e | ⟨g, d, e1, -⟩
    · exact .inl fun q hq => h1 q (e.symm.trans hq)
    · exact absurd e1 (h1 g)
  · exact .inr (hreg ▸ h1)

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 89A). `cutIn_membersNT` for `NotItr`. -/
theorem cutIn_membersItr {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {L : List Name} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCL p.todo) (hL : Statement.storeNamesL p.todo ⊆ L)
    (hs : StoreHome L NotItr f.names) (h : Unroll.cutIn ctx layout p f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome NotItr y := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f x xs k with
  | _ kk ih =>
  have cA : p.cutAfter ctx layout f = .ok (.emitGroup x xs k) → ∀ y ∈ x :: xs, MemberHome NotItr y := by
    intro h
    refine Cursor.cutAfter_members (W := NotItr) (fun s ss hr => ⟨?_, fun c hc => ?_⟩)
      (fun R ops hR => by rw [hT] at hR; cases hR) h
    · rw [Cursor.todo_split] at hN
      have h2 := (ncl_append.1 hN).2
      rw [hr] at h2
      exact nc_head (ncl_cons.1 h2).1
    · refine k23_writeHome_notItr hs (fun m hm => hL ?_) hc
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
          have hsg : StoreHome L NotItr g.names :=
            (stmtsFx_stores notItr_baseClosed notItr_local ctx
              (libraryAt_contractsStore notItr_baseClosed ctx _ _ _) Rb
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
              fun h1 c hc => k23_writeHome_notItr hsg htL (h1 c hc)
        · cases h
    · exact cA h
  · exact cA h

theorem genK23_next_membersItr (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} {p : Cursor}
    (σ : DistState) (hi : K23ItrInv L p) (hc : NCL p.todo) (hT : p.terminal = none)
    {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (genLib plan N E C T r bx tx)).next (.ok p) σ = .emitGroup x xs k) :
    ∀ y ∈ x :: xs, MemberHome NotItr y := by
  change (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ at h
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => rw [hr] at h; cases h
  | ok fr =>
    rw [hr] at h
    change (Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish = _ at h
    have hs : StoreHome L NotItr fr.1.names :=
      Unroll.walk_keeps_stores notItr_baseClosed notItr_local
        (threadLibraryAt_contractsStore notItr_baseClosed _ _ _ _ plan) _ p hi.1 hi.2 hr
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => rw [hcut] at h; cases h
    | ok n =>
      rw [hcut] at h
      cases h
      exact cutIn_membersItr (p := Nested.resume p fr.2) hT (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr)
        (Unroll.walk_rest _ p hi.1 (p.frame σ) fr.1 fr.2 hr) hs hcut

/-- CANDIDATE (round 89A). **No member of a reachable group writes an `is_token_in_rank` cell.** -/
theorem genK23_grpItr (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) :
    ∀ a h t k, PCReach (genK23Launch plan env σ₀ N E C A T) a (.waiting h t k) → ∀ x ∈ h :: t,
      ∀ q ∈ x.event.writeCells, NotItr q := by
  intro a h t k hw
  obtain ⟨pc0, hs⟩ := pcReach_started hw
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  cases hw with
  | @next pc σ _ hpc hc =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some _ at hc
      cases hc
    | ok p =>
      generalize hn : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n at hc
      cases n with
      | finish => cases hc
      | emitGroup h' t' k' =>
        cases hc
        exact fun x hx => (genK23_next_membersItr plan N E C T r bx tx σ
          (genK23_hinvI plan env σ₀ hN _ p hpc)
          (genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl)
          (genK23_reach_tn plan env σ₀ hN hr hbx htx hpc p rfl) hn x hx).1

/-- Round 89A. One step keeps the `is_token_in_rank` cells. -/
theorem genK23_step_itr (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) {q : Addr} (hq : ¬ NotItr q) :
    t.mem.cell q = s.mem.cell q := by
  have hR := run_reach r0
  cases st with
  | segment atPC code owner access success =>
    subst code
    exact (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q
      (fun hw => hq (genK23_segItr plan env σ₀ hN _ _ (hR.1 _ _ atPC) _ q hw))
  | fire atPC _ events =>
    exact events.cell_frame (fun x hx hw => hq (genK23_grpItr plan env σ₀ hN _ _ _ _ (hR.1 _ _ atPC) x hx q hw))
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 89A). **The `is_token_in_rank` frame with no premise** but the size bound: in
every run, every global `is_token_in_rank` cell keeps its initial value. The analogue of
`genK23_nt_frameS`. -/
theorem genK23_itr_frameS (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {q : Addr} (hq : ¬ NotItr q) : f.mem.cell q = σ.cell q := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      s.mem.cell q = σ.cell q → f.mem.cell q = σ.cell q := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st)
        ((genK23_step_itr plan env σ₀ hN r0 st hq).trans h0)
  exact H run [] (.nil _) rfl

/-! ## The exchange-cell frame -/

/-- Round 89A. A cell an event writes is one of its accesses. -/
theorem k23_writeCells_acc {e : Event} {q : Addr} (h : q ∈ e.writeCells) :
    ∃ k m, (k, q, m) ∈ e.accesses := by
  cases e with
  | access kind p mode =>
    refine ⟨kind, mode, ?_⟩
    have : q = p := by cases kind <;> simp_all [Event.writeCells]
    subst this; simp [Event.accesses]
  | bump b =>
    have h' : b.counter = .word q := h
    refine ⟨b.op.kind, b.mode, ?_⟩
    simp only [Event.accesses, Bump.accesses, h']
    simp
  | _ => simp [Event.writeCells] at h

/-- Round 89A. Every member of a fired group is accessible to its actor. -/
theorem k23_fireGroup_acc {P : Type} {l : Launch P} {b : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)} (hf : FireGroup l b s es final vs) :
    ∀ x ∈ es, x.event.AccessibleBy l.symm x.actor := by
  induction hf with
  | nil => simp
  | cons access _ _ _ _ ih =>
    intro x hx
    rcases List.mem_cons.1 hx with rfl | hx
    · exact access
    · exact ih x hx

/-- Round 89A. Only a thread `tx` of CTA `(r, [bx])` may access an exchange cell of thread
`(r, bx, tx)`. -/
theorem exA_acc {symm : VeriTile.Triton.RegionName → Bool} {x : Agent} {r bx tx k : Nat}
    (h : AccessibleAt symm x (exA r bx tx k)) : ∃ g, x = .thread ⟨r, [bx]⟩ g tx := by
  obtain ⟨h1, -⟩ := h
  cases x with
  | thread c g t =>
    simp only [exA, Accessible] at h1
    obtain ⟨rfl, rfl⟩ := h1
    exact ⟨g, rfl⟩
  | _ => simp [exA, Accessible] at h1

/-- Round 89A. A started thread of CTA `(r, [bx])` with index `tx` is `genAgent r bx tx`. -/
theorem genK23_thread_eq {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {N E C A T g r bx tx : Nat} {pc : Except String Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (.thread ⟨r, [bx]⟩ g tx) = some pc) :
    Agent.thread ⟨r, [bx]⟩ g tx = genAgent r bx tx := by
  obtain ⟨r', bx', tx', -, -, -, e⟩ := genK23_start_some h
  simp only [genAgent, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at e
  obtain ⟨⟨rfl, rfl⟩, rfl, rfl⟩ := e
  rfl

/-- CANDIDATE (round 89A). **No other agent writes the exchange cells of thread `(r, bx, tx)`.**
In every run, a step of any agent other than `genAgent r bx tx`, and every delivery, keeps them:
a segment step changes only cells accessible to its agent (`genK23_segment_writes_acc`), a group
member writes only cells accessible to its actor, which lies within the firing agent, and no
transfer is ever pending (`genK23_pending_nil`). -/
theorem genK23_exA_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) {r bx tx : Nat}
    (hc : c ≠ .agent (genAgent r bx tx)) (k : Nat) :
    t.mem.cell (exA r bx tx k) = s.mem.cell (exA r bx tx k) := by
  have hR := run_reach r0
  by_contra hne
  cases st with
  | segment atPC code owner access success =>
    obtain ⟨g, rfl⟩ := exA_acc (genK23_segment_writes_acc plan env σ₀ r0 atPC
      (.segment atPC code owner access success) hne)
    obtain ⟨_, hs⟩ := pcReach_started (hR.1 _ _ atPC)
    exact hc (by rw [genK23_thread_eq hs])
  | @fire b h' t' k' final values atPC owned events =>
    obtain ⟨x, hx, hw⟩ : ∃ x ∈ h' :: t', exA r bx tx k ∈ x.event.writeCells :=
      Classical.byContradiction fun hn => hne (events.cell_frame fun x hx hw => hn ⟨x, hx, hw⟩)
    obtain ⟨kk, m, hm⟩ := k23_writeCells_acc hw
    obtain ⟨g, hg⟩ := exA_acc (k23_fireGroup_acc events x hx kk _ m hm)
    obtain ⟨_, hs⟩ := pcReach_started (hR.1 _ _ atPC)
    obtain ⟨c', g', t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _ (by rw [hs]; rfl)
    have hw' := owned x hx
    simp only [Agent.within] at hw'
    rw [hw'] at hg
    rw [hg] at hs
    exact hc (by rw [hg, genK23_thread_eq hs])
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-! ## The run-to-trace link for a CTA `bx ≥ 1` thread -/

/-- Round 89A. A step appends to the history; each new occurrence is a delivery or belongs to
the stepping agent. -/
theorem k23_step_hist {P : Type} {l : Launch P} {s t : Config P} {ch : Choice} (st : step l s ch t) :
    ∃ ext, t.history = s.history ++ ext ∧
      ∀ o ∈ ext, o.program? = none ∨ ∃ b, ch = .agent b ∧ o.program? = some b := by
  cases st with
  | segment => exact ⟨_, rfl, by simp [Occurrence.program?]⟩
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    exact ⟨_, hh, by simp [Occurrence.program?]⟩
  | deliver => exact ⟨_, rfl, by simp [Occurrence.program?]⟩

theorem k23_step_trace {P : Type} {l : Launch P} {s t : Config P} {ch : Choice} (st : step l s ch t) :
    ∃ ext, t.trace = s.trace ++ ext := by
  obtain ⟨ext, he, -⟩ := k23_step_hist st
  refine ⟨ext.filterMap Occurrence.event?, ?_⟩
  show t.history.filterMap _ = s.history.filterMap _ ++ _
  rw [he, List.filterMap_append]

theorem k23_step_pc_ne {P : Type} {l : Launch P} {s t : Config P} {ch : Choice} (st : step l s ch t)
    {a : Agent} (h : ch ≠ .agent a) : t.pc a = s.pc a := by
  cases st with
  | @segment b _ _ _ _ _ _ _ _ => exact Function.update_of_ne (fun e => h (by rw [e])) _ _
  | @fire b _ _ _ _ _ _ _ _ => exact Function.update_of_ne (fun e => h (by rw [e])) _ _
  | deliver => rfl

/-- Round 89A. **The link invariant of a CTA `bx ≥ 1` thread**: either the thread has not taken a
step and its exchange cells hold their `σI` contents, or it has an own trace entry, or it is not
ready. -/
def K23LinkB (r bx tx : Nat) (σI : DistState) (c : Config (Except String Cursor)) : Prop :=
  ((∀ o ∈ c.history, o.program? ≠ some (genAgent r bx tx)) ∧
      ∀ k, c.mem.cell (exA r bx tx k) = σI.cell (exA r bx tx k)) ∨
    ownOf (genAgent r bx tx) c.trace ≠ [] ∨ ∀ pc, c.pc (genAgent r bx tx) ≠ some (.ready pc)

theorem genK23_linkB_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σI : DistState}
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t) {r bx tx : Nat}
    (inv : K23LinkB r bx tx σI s) : K23LinkB r bx tx σI t := by
  by_cases hc : ch = .agent (genAgent r bx tx)
  · subst hc
    cases st with
    | @segment b pc seg mem atPC code owner access success =>
      refine .inr (.inr fun pc' h => ?_)
      simp only [Function.update_self] at h
      cases hn : ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next pc s.mem <;>
        rw [hn] at h <;> simp [Next.cursor] at h
    | @fire b h t k final values atPC owned events =>
      refine .inr (.inl ?_)
      obtain ⟨hh, -⟩ := FireGroup.k23Shape events
      have hact : h.actor = genAgent r bx tx := by
        have := owned h (by simp)
        simpa [genAgent, Agent.within] using this
      have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
        rw [Machine.trace, hh, List.filterMap_append]
        simp [Machine.trace, Occurrence.event?, List.filterMap_map]
      show ownOf _ (Machine.trace final) ≠ []
      apply List.ne_nil_of_mem (a := (h.actor, h.event))
      rw [htr, ownOf_append]
      simp [ownOf, hact]
  · obtain ⟨ext, he, hext⟩ := k23_step_hist st
    rcases inv with ⟨h1, h2⟩ | h2 | h3
    · refine .inl ⟨fun o ho => ?_, fun k => (genK23_exA_step plan env σ₀ hN r0 st hc k).trans (h2 k)⟩
      rw [he] at ho
      rcases List.mem_append.1 ho with ho | ho
      · exact h1 o ho
      · rcases hext o ho with e | ⟨b, rfl, e⟩
        · rw [e]; simp
        · rw [e]; exact fun e' => hc (by cases e'; rfl)
    · obtain ⟨ext', he'⟩ := k23_step_trace st
      refine .inr (.inl ?_)
      rw [he', ownOf_append]
      intro e
      exact h2 (List.append_eq_nil_iff.1 e).1
    · exact .inr (.inr fun pc => by rw [k23_step_pc_ne st hc]; exact h3 pc)

/-- CANDIDATE (round 89A). **The link invariant holds in every run.** -/
theorem genK23_linkB_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σI : DistState} (r bx tx : Nat)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched c) :
    K23LinkB r bx tx σI c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) xs s →
      K23LinkB r bx tx σI s → K23LinkB r bx tx σI f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (genK23_linkB_step plan env σ₀ hN r0 st h0)
  exact H run [] (.nil _) (.inl ⟨fun o ho => by simp [Launch.initial] at ho, fun _ => rfl⟩)

/-- CANDIDATE (round 89A). **The walk of `genK23_uwalkB_init` with the frame read only at the first
step**: the premise of the head entry `y` with `n` entries after it is the cell frame when
`n = z.length + 1` (the first entry), and nothing otherwise. -/
theorem genK23_uwalkB_YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σI : DistState}
    (hb : ∀ j < T, ∃ b, (σI.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z) (z : Trace) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx)
      (fun n _ σ => n = z.length + 1 →
        (∀ j < T, σ.cell (itrAddr N r j (bx - 1)) = σI.cell (itrAddr N r j (bx - 1))) ∧
          ∀ k, σ.cell (exA r bx tx k) = σI.cell (exA r bx tx k))
      (.ok p) (k23SegB r bx tx ++ z) := by
  simp only [k23SegB, List.cons_append, List.nil_append]
  have e1 := fun (σ : DistState) (hσ : (∀ j < T, σ.cell (itrAddr N r j (bx - 1)) = σI.cell (itrAddr N r j (bx - 1))) ∧
      ∀ k, σ.cell (exA r bx tx k) = σI.cell (exA r bx tx k)) =>
    genK23_startB_next plan env σ₀ hN hS hTC hr h1 hbx htx hs (σ := σ)
      (fun j hj => by rw [hσ.1 j hj]; exact hb j hj) (fun k => by rw [hσ.2 k]; exact hx k)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, e1 σ (hσ (by simp)), rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (e1 σ (hσ (by simp)))
  have e2 := fun σ' => genK23_syncB114_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx htx σ'
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, e2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => ?_)
  cases hn.symm.trans (e2 σ')
  exact .stop fun σ'' => genK23_finishB plan env σ₀ hr hbx htx σ''

/-- Round 89A. A list that, for every `z`, is a prefix of `S ++ z` or extends it, is a prefix of
`S`. -/
theorem k23_prefix_of_forall {α : Type} {o S : List α} {y₁ y₂ : α} (hne : y₁ ≠ y₂)
    (h : ∀ z, o <+: S ++ z ∨ S ++ z <+: o) : o <+: S := by
  have key : ∀ y, o <+: S ++ List.replicate (o.length + 1) y := fun y => by
    rcases h (List.replicate (o.length + 1) y) with h | h
    · exact h
    · have := h.length_le; simp at this; omega
  by_cases hl : o.length ≤ S.length
  · exact List.prefix_of_prefix_length_le (key y₁) (List.prefix_append _ _) hl
  · exfalso
    have g : ∀ y, o[S.length]? = some y := fun y => by
      rw [List.prefix_iff_eq_take.1 (key y), List.getElem?_take_of_lt (by omega),
        List.getElem?_append_right (le_refl _)]
      simp
    exact hne (Option.some.inj ((g y₁).symm.trans (g y₂)))

/-- CANDIDATE (round 89A). **The run-to-trace link for a CTA `bx ≥ 1` thread.** In every run from
`σI`, with the two input conditions `hb` and `hx` on `σI` and the start `.ok`, the entries of the
thread are a prefix of its two `DD:114` halves `k23SegB r bx tx`. The frame of
`genK23_uwalkB_init` is discharged where it is read: `genK23_itr_frameS` for the
`is_token_in_rank` column and `genK23_linkB_run` for the exchange cells. -/
theorem genK23_linkB (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σI : DistState}
    (hb : ∀ j < T, ∃ b, (σI.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f) :
    ownOf (genAgent r bx tx) f.trace <+: k23SegB r bx tx := by
  have hall : ∀ z, ownOf (genAgent r bx tx) f.trace <+: k23SegB r bx tx ++ z ∨
      k23SegB r bx tx ++ z <+: ownOf (genAgent r bx tx) f.trace := fun z =>
    (Run.k23_ownWalkYP (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by
        rw [hs] at h; cases h
        exact genK23_uwalkB_YP plan env σ₀ hN hS hTC hr h1 hbx htx hs hb hx z)
      (fun sched c rc pc hpc y rest he hlen => by
        have hown : ownOf (genAgent r bx tx) c.trace = [] := by
          have := congrArg List.length he
          simp [k23SegB] at this
          exact List.eq_nil_of_length_eq_zero (by omega)
        rcases genK23_linkB_run plan env σ₀ hN r bx tx rc with ⟨-, hx'⟩ | h2 | h3
        · exact ⟨fun j _ => genK23_itr_frameS plan env σ₀ hN rc (not_notItr_itr N r j (bx - 1)), hx'⟩
        · exact absurd hown h2
        · exact absurd hpc (h3 pc))
      run).1
  exact k23_prefix_of_forall (y₁ := (genAgent r bx tx, .fence .plain))
    (y₂ := (genAgent r (bx + 1) tx, .fence .plain)) (by simp [genAgent]) hall

/-! ## No fault in a CTA `bx ≥ 1` thread -/

/-- Round 89A. A step that emits a group has a walk that runs. -/
theorem k23_walk_ok_of_next {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {σ : DistState} {e : Emission} {es : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : (Unroll.program ctx layout lib).next (.ok p) σ = .emitGroup e es k) :
    ∃ fr, (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr := by
  change ((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish = _ at h
  cases hr : (Unroll.walk ctx layout p lib).run (p.frame σ) with
  | error e => rw [hr] at h; cases h
  | ok fr => exact ⟨fr, rfl⟩

/-- Round 89A. A segment whose walk runs succeeds, with the walk's memory. -/
theorem k23_seg_of_walk {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {σ : DistState} {fr : Expr.Frame × List Statement}
    (h : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr) :
    ((Unroll.program ctx layout lib).segment (.ok p)).run σ = some fr.1.memory := by
  show ((Prod.fst <$> (Unroll.walk ctx layout p lib).run (p.frame σ)).toOption.map (·.memory)) = _
  rw [h]; rfl

/-- CANDIDATE (round 89A). **The start segment of a CTA `bx ≥ 1` thread runs** (the `DD:102`–`DD:113`
channel loop), at every memory with the two input conditions. -/
theorem genK23_startB_seg_ok (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σ : DistState}
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) :
    ∃ σ', (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).run σ = some σ' := by
  have hn := genK23_startB_next plan env σ₀ hN hS hTC hr h1 hbx htx hs hb hx
  rw [genK23_program plan env σ₀ hr hbx htx] at hn ⊢
  obtain ⟨fr, hw⟩ := k23_walk_ok_of_next hn
  exact ⟨_, k23_seg_of_walk hw⟩

/-- CANDIDATE (round 89A). **The `DD:114` return segment runs**, at every memory. -/
theorem genK23_seg114_ok (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (σ : DistState) :
    ∃ σ', (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment
      (.ok (qB114 N E C A T r bx tx))).run σ = some σ' := by
  have hn := genK23_syncB114_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx htx σ
  rw [genK23_program plan env σ₀ hr hbx htx] at hn ⊢
  obtain ⟨fr, hw⟩ := k23_walk_ok_of_next hn
  exact ⟨_, k23_seg_of_walk hw⟩

/-- CANDIDATE (round 89A). **The `DD:115`–`DD:117` tail segment runs for `tx ≠ 0`**, at every
memory, and leaves it unchanged. (`tx = 0` is K23 remaining 4.) -/
theorem genK23_seg115_ok_ne (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (h0 : tx ≠ 0) (σ : DistState) :
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment
      (.ok (qB115 N E C A T r bx tx))).run σ = some σ := by
  rw [genK23_program plan env σ₀ hr hbx htx]
  have hn : Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx tx).signals) (qB115 N E C A T r bx tx).code =
      Bool.false := rfl
  have he : Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (qB115 N E C A T r bx tx) (genLib plan N E C T r bx tx) =
      Nested.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (qB115 N E C A T r bx tx) (genLib plan N E C T r bx tx) := by
    unfold Unroll.walk Nested.walk
    rw [if_neg (by rw [hn]; decide), if_neg (by rw [hn]; decide)]
  have hw := genK23_tailB_walk_ne (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (bx := bx)
    (ctx := (genArgs N E C T r bx tx).worker)
    (layout := (genArgs N E C T r bx tx).signalRegion) (lib := genLib plan N E C T r bx tx) h0 σ
  rw [← he] at hw
  exact k23_seg_of_walk hw

/-- Round 89A. **The program states of a CTA `bx ≥ 1` thread in a run**: ready at its start with
its exchange cells as in `σI`, waiting on the `DD:114` arrival, ready at `qB114`, waiting on the
`DD:114` return, ready at `qB115`, or finished. -/
def K23PcB (N E C A T r bx tx : Nat) (p : Cursor) (σI : DistState) (c : Config (Except String Cursor)) : Prop :=
  (c.pc (genAgent r bx tx) = some (.ready (.ok p)) ∧ ∀ k, c.mem.cell (exA r bx tx k) = σI.cell (exA r bx tx k)) ∨
  c.pc (genAgent r bx tx) = some (.waiting ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
    (fun _ => .ok (qB114 N E C A T r bx tx))) ∨
  c.pc (genAgent r bx tx) = some (.ready (.ok (qB114 N E C A T r bx tx))) ∨
  c.pc (genAgent r bx tx) = some (.waiting ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1, .noValue⟩ []
    (fun _ => .ok (qB115 N E C A T r bx tx))) ∨
  c.pc (genAgent r bx tx) = some (.ready (.ok (qB115 N E C A T r bx tx))) ∨
  c.pc (genAgent r bx tx) = none

/-- CANDIDATE (round 89A). **`K23PcB` holds in every run** from `σI`, with the input conditions on
`σI` and the start `.ok`. -/
theorem genK23_pcB_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σI : DistState}
    (hb : ∀ j < T, ∃ b, (σI.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched c) :
    K23PcB N E C A T r bx tx p σI c := by
  have stepI : ∀ {xs s t ch}, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) xs s →
      step (genK23Launch plan env σ₀ N E C A T) s ch t → K23PcB N E C A T r bx tx p σI s →
      K23PcB N E C A T r bx tx p σI t := by
    intro xs s t ch r0 st inv
    by_cases hc : ch = .agent (genAgent r bx tx)
    · subst hc
      cases st with
      | @segment b pc seg mem atPC code owner access success =>
        simp only [K23PcB, Function.update_self]
        rcases inv with ⟨h0, hx0⟩ | h0 | h0 | h0 | h0 | h0 <;> rw [h0] at atPC <;> cases atPC
        · rw [genK23_startB_next plan env σ₀ hN hS hTC hr h1 hbx htx hs
            (fun j hj => by rw [genK23_itr_frameS plan env σ₀ hN r0 (not_notItr_itr N r j (bx - 1))]; exact hb j hj)
            (fun k => by rw [hx0 k]; exact hx k)]
          simp [Next.cursor]
        · rw [genK23_syncB114_return plan env σ₀ hr hbx htx]
          simp [Next.cursor]
        · rw [genK23_finishB plan env σ₀ hr hbx htx]
          simp [Next.cursor]
      | @fire b h t k final values atPC owned events =>
        simp only [K23PcB, Function.update_self]
        rcases inv with ⟨h0, -⟩ | h0 | h0 | h0 | h0 | h0 <;> rw [h0] at atPC <;> cases atPC <;> simp
    · have hp := k23_step_pc_ne st hc
      simp only [K23PcB, hp]
      rcases inv with ⟨h0, hx0⟩ | h0 <;> [exact .inl ⟨h0, fun k => (genK23_exA_step plan env σ₀ hN r0 st hc k).trans (hx0 k)⟩;
        exact .inr h0]
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) xs s →
      K23PcB N E C A T r bx tx p σI s → K23PcB N E C A T r bx tx p σI f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih => exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (stepI r0 st h0)
  exact H run [] (.nil _) (.inl ⟨by simp [Launch.initial, hs], fun _ => rfl⟩)

/-- CANDIDATE (round 89A). **No segment of a CTA `bx ≥ 1` thread fails to run.** In every run from
`σI` (input conditions on `σI`, start `.ok`), wherever the thread is ready, its segment runs, except
the `DD:115`–`DD:117` tail of thread `tx = 0` (K23 remaining 4). -/
theorem genK23_segB_ok (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σI : DistState}
    (hb : ∀ j < T, ∃ b, (σI.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched c)
    {pc : Except String Cursor} (hpc : c.pc (genAgent r bx tx) = some (.ready pc))
    (h0 : tx ≠ 0 ∨ pc ≠ .ok (qB115 N E C A T r bx tx)) :
    ∃ σ', (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).run c.mem = some σ' := by
  rcases genK23_pcB_run plan env σ₀ hN hS hTC hr h1 hbx htx hs hb hx run with
    ⟨e, hx0⟩ | e | e | e | e | e <;> rw [e] at hpc <;> cases hpc
  · exact genK23_startB_seg_ok plan env σ₀ hN hS hTC hr h1 hbx htx hs
      (fun j hj => by rw [genK23_itr_frameS plan env σ₀ hN run (not_notItr_itr N r j (bx - 1))]; exact hb j hj)
      (fun k => by rw [hx0 k]; exact hx k)
  · exact genK23_seg114_ok plan env σ₀ hr hbx htx _
  · rcases h0 with h0 | h0
    · exact ⟨_, genK23_seg115_ok_ne plan env σ₀ hr hbx htx h0 _⟩
    · exact absurd rfl h0

#print axioms genK23_itr_frameS
#print axioms genK23_linkB
#print axioms genK23_segB_ok

end VeriTile.Bench.DeepEP.GeneratedK23
