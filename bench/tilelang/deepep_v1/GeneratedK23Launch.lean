import bench.tilelang.deepep_v1.GeneratedK23LaunchP3

/-! # #2597 K23: `GeneratedK23Launch`, part 4 of 4, and the import of the whole module

Round 84 split (600 s guard): the module's first sections are in `GeneratedK23LaunchP1`–`P3`
(imported below), moved unchanged; the module docstring is at the top of `GeneratedK23LaunchP1`.
Importing this file brings in every name of the module. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Round 29: the start segment of CTA 0, the writer of a column cell, and `K23SegCol` reduced -/

/-- Round 29. The start prefix of a K23 thread: `occ0`, the launch facts, `DD:56` and `DD:57`. -/
def k23PreS (N E C A T r tx : Nat) : List Statement :=
  k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))

/-- Round 29. The pins of the start segment of CTA 0: `bx` and the two column buffers. -/
def k23P0 (N E r : Nat) : List (Name × Expr.Scalar) := (`bx, .integer 0) :: k23Pb N E r

theorem mem_subsL_of : ∀ {l : List Statement} {s t : Statement}, s ∈ l → t ∈ s.subs →
    t ∈ Statement.subsL l
  | _ :: _, _, _, .head _, ht => by simp [Statement.subsL, ht]
  | _ :: _, _, _, .tail _ hs, ht => by
    simp only [Statement.subsL, List.mem_append]; exact .inr (mem_subsL_of hs ht)

theorem k23PreS_npb (N E C A T r tx : Nat) :
    NPB [`bx, `per_rank_buffer, `per_expert_buffer] (k23PreS N E C A T r tx) := by
  have e : Macro.anyNestedList (pinQ [`bx, `per_rank_buffer, `per_expert_buffer]) (k23PreS N E C A T r tx) =
      Macro.anyNestedList (pinQ [`bx, `per_rank_buffer, `per_expert_buffer]) (k23PreS 0 0 0 0 0 0 0) := rfl
  unfold NPB; rw [e]; decide +kernel

/-- Round 29. No statement of `l` stores into a column buffer. -/
def noColStore (l : List Statement) : Bool :=
  l.all fun s => match s with
    | .assign (.index n _) _ => !isCol n
    | .update (.index n _) _ _ => !isCol n
    | _ => Bool.true

theorem noColStore_storeAt {l : List Statement} (h : noColStore l = Bool.true) {n : Name}
    {cs : List Index} (hs : StoreAt l n cs) : isCol n = Bool.false := by
  rcases hs with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · simpa using List.all_eq_true.1 h _ hx
  · simpa using List.all_eq_true.1 h _ hx

theorem k23PreS_noColStore (N E C A T r tx : Nat) :
    noColStore (Statement.subsL (k23PreS N E C A T r tx)) = Bool.true := by
  have e : noColStore (Statement.subsL (k23PreS N E C A T r tx)) =
      noColStore (Statement.subsL (k23PreS 0 0 0 0 0 0 0)) := rfl
  rw [e]; decide +kernel

theorem k23PreS_nc2 (N E C A T r tx : Nat) : NCB2 (k23PreS N E C A T r tx) := by
  have h := k23StartTodo_colc2 N E C A T r tx
  unfold k23StartTodo at h
  rw [k23Pre_eq] at h
  exact (nc2_append.1 h).1

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

/-- Round 29. A walk over a plain prefix keeps an invariant that each statement keeps. -/
theorem walkL_plain_pinW {I O : Expr.Frame → Prop} {Q : Addr → Prop} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} :
    ∀ (l after : List Statement) (K : Walk), l.all (plainTop signals) = Bool.true →
      (∀ s ∈ l, FxPin I I Q (stmtFx ctx s lib)) → WalkPin I O Q K →
        WalkPin I O Q (Unroll.walkL ctx signals chk l after K lib)
  | [], _, _, _, _, hK => hK
  | s :: ss, after, K, hl, hs, hK => by
    simp only [List.all_cons, Bool.and_eq_true] at hl
    have hK' := walkL_plain_pinW (chk := chk) ss after K hl.2 (fun t ht => hs t (by simp [ht])) hK
    have h := hl.1
    simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at h
    simp only [Unroll.walkL]
    cases s
    case branch => simp at h
    all_goals
      simp only [Unroll.walkS, Unroll.plain, h.1.1, dynamicCells_none_of h.1.2, h.1.2,
        Bool.false_eq_true, if_false]
      first
        | exact WalkPin.seq (hs _ (by simp)) hK'
        | (split <;> first | exact WalkPin.fail _ | exact WalkPin.seq (hs _ (by simp)) hK')

/-- Round 29. **The walk of a CTA 0 start cursor** keeps `PinCol (k23P0 …)` and writes only cells
of `CellOfC` over the start prefix: the walk runs the prefix, takes the `bx == 0` arm and stops
at the `DD:61` rendezvous. -/
theorem start0_walkPin (layout : Addr → Option Frontend.SignalRegion.Reading) (fr : Expr.Frame)
    (N E C A T r tx : Nat) :
    WalkPin (PinCol (k23P0 N E r)) (PinCol (k23P0 N E r))
      (· ∈ CellOfC ctx lib (k23P0 N E r) (Statement.subsL (k23PreS N E C A T r tx)))
      (Unroll.walk ctx layout (Cursor.start fr (k23StartTodo N E C A T r tx) []) lib) := by
  have hA : NoPinBind (k23P0 N E r) (Statement.subsL (k23PreS N E C A T r tx)) :=
    npb_noPinBind (Ns := [`bx, `per_rank_buffer, `per_expert_buffer])
      (fun x hx => by simp [k23P0, k23Pb] at hx; rcases hx with rfl | rfl | rfl <;> simp)
      (k23PreS_npb N E C A T r tx)
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pinCol _) ?_
    show WalkPin _ _ _ (Unroll.walkL ctx [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ lib)
    rw [k23Pre_eq, walkL_appendU]
    refine walkL_plain_pinW _ _ _ (k23Pre_plain N E C A T r tx)
      (fun s hs => stmtFx_pinCol hA s fun t ht => mem_subsL_of hs ht) ?_
    show WalkPin _ _ _ (Unroll.walkS ctx [] _ (k23BrW tx) ([] ++ []) (Unroll.walkL ctx [] _ [] [] _ lib) lib)
    rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl]
    simp only [Unroll.walkS]
    have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
    rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)]
    refine WalkPin.cond fun f v hf hv => ?_
    have hbx : f.names.lookup `bx = some (.integer 0) := hf.1 `bx _ (by simp [k23P0])
    have hc : Expr.eval f (.binary .eq (.ident `bx) (.integer 0)) = .ok (.boolean Bool.true) := by
      simp [Expr.eval, hbx]; rfl
    rw [hc] at hv
    cases hv
    exact WalkPin.leaf (fun _ h => h.1) _ _
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

end

/-- Round 29. No statement of `l` is a `T.copy` call. -/
def noCopy (l : List Statement) : Bool :=
  l.all fun s => match s with
    | .invoke c _ => c != `T.copy
    | _ => Bool.true

/-- CANDIDATE (round 29). **The start segment of CTA 0 writes no column cell**: every cell it
writes is local or outside the two column regions. The walk stops at `DD:61` (`start0_walkPin`);
the prefix stores into no column buffer (`k23PreS_noColStore`), its calls have no column operand
but the `DD:91` form (`k23PreS_nc2`), and the start frame satisfies `ColOK`. -/
theorem genK23_start0_notCol (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).writes σ,
      NotCol q := by
  have hc0 := genK23_start_colOKc plan env σ₀ hN hr (by omega) htx h
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (by omega) htx h
  rw [genK23_program plan env σ₀ hr (by omega) htx]
  intro q hq
  have hcell := (start0_walkPin (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    (genArgs N E C T r 0 tx).signalRegion (wFrame r 0 tx fr0) N E C A T r tx).writes
    { (Cursor.start (wFrame r 0 tx fr0) (k23StartTodo N E C A T r tx) []).frame (.single default) with memory := σ }
    ⟨by
      have hfr := toExecFrame_eq hf
      subst hfr
      intro n v hm
      simp only [k23P0, k23Pb, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl, hc0⟩ q hq
  rcases hcell with h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact .inl h1
  · exact indexCell_store notCol_baseClosed (colOK_storeHome hf.2 (L := [n])
      (by simp [noColStore_storeAt (k23PreS_noColStore N E C A T r tx) hs])) (by simp) hc
  · obtain ⟨m, call, hcall, hcopy, key, v, n, r', hm, hn, hr', h1, h2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact notCol_baseClosed _ _ h1 h2 (hf.2 n r' hr' hcn)
    · exfalso
      have hq2 := nc2_call (k23PreS_nc2 N E C A T r tx) hin
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        -- the `DD:91` copy is not in the prefix
        have hcp : noCopy (Statement.subsL (k23PreS N E C A T r tx)) = Bool.true := by
          have e : noCopy (Statement.subsL (k23PreS N E C A T r tx)) =
              noCopy (Statement.subsL (k23PreS 0 0 0 0 0 0 0)) := rfl
          rw [e]; decide +kernel
        have := List.all_eq_true.1 hcp _ hin
        simp at this
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl


/-- CANDIDATE (round 29). **(1) Only `DD:75` writes a column cell in a segment, the start of CTA 0
included**: `genK23_ready_colOnly` at every reachable ready cursor of CTA 0, and at every one
but the start of a CTA `bx ≥ 1` (held for #2887). -/
theorem genK23_ready_colOnlyZ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : bx = 0 ∨ (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p))
    (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      ∀ g, q.space = .global g → q.region ∈ k23ColRegions →
      ∃ f, PinCol (k23P N E r tx) f ∧
        q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  intro q hq g hg hcr
  by_cases hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)
  · rcases hns with rfl | hns
    · rcases genK23_start0_notCol plan env σ₀ hN hr htx hs σ q hq with h | h
      · exact absurd hg (h g)
      · exact absurd hcr h
    · exact absurd hs hns
  · exact genK23_ready_colOnly plan env σ₀ hN hr hbx htx hreach hs σ q hq g hg hcr

open private Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
/-- Round 29. The cell of `n[x, t]` at a frame binding `n` to a dense `R × C` buffer and `t` to
`c`: `c < C`, and the cell is in row `i < R`, column `c`. -/
theorem indexCell_idx2 {f : Expr.Frame} {n t : Name} {v : Expr.Region} {R C c : Nat} {iv : Value}
    (hb : f.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (ht : f.names.lookup t = some (.integer (c : Int))) {q : Addr}
    (hq : q ∈ Expr.indexCell f n [.atIndex iv, .atIndex (.ident t)]) :
    c < C ∧ ∃ i < R, q = {v.base with offset := v.base.offset + i * C + c} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax
  subst hax
  unfold Expr.indexCell at hq
  split at hq
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hq
    subst hq
    cases hi : Expr.eval f iv with
    | error e => simp [Expr.lookupView, hb, Expr.subscripts, hi, bind, Except.bind] at hd
    | ok x =>
      cases x with
      | integer z | int64 z =>
        simp [Expr.lookupView, hb, Expr.subscripts, hi, eval_ident ht, Expr.integer, Expr.Region.select,
          Expr.denseAxes, bind, Except.bind, pure, Except.pure] at hd
        by_cases hz : 0 ≤ z ∧ z < (R : Int)
        · by_cases hcC : c < C
          · simp [hz, hcC] at hd
            subst hd
            exact ⟨hcC, z.toNat, by omega, rfl⟩
          · simp [hz, hcC] at hd
        · simp [hz] at hd
      | _ => simp [Expr.lookupView, hb, Expr.subscripts, hi, Expr.integer, bind, Except.bind] at hd
  · simp at hq

theorem mod_row {N a b : Nat} (hb : b < N) : (a * N + b) % N = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

/-- CANDIDATE (round 29). **The column cells a segment writes, by owner, with the thread**: at every
reachable ready cursor of CTA 0, and at every one but the start of a CTA `bx ≥ 1`, of thread `tx'`
on rank `r'`, a segment write into a column cell of `(r, tx)` is a `DD:75` cell of the writer's own
rank and own column: `r' = r`, `tx' = tx`, `tx < N`, a cell `prbAddr N r tx j`. -/
theorem genK23_ready_colOwnerZ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r' bx tx' : Nat} (hr : r' < N) (hbx : bx < N + 1)
    (htx : tx' < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r' bx tx') (.ready (.ok p)))
    (hns : bx = 0 ∨ (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx') ≠ some (.ok p))
    (σ : DistState) {q : Addr}
    (hq : q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' bx tx')).segment (.ok p)).writes σ)
    {r tx : Nat} (hc : K23Col N E r tx q) :
    r' = r ∧ tx' = tx ∧ tx < N ∧ (∃ j < N, q = prbAddr N r tx j) ∧ ∃ f, PinCol (k23P N E r' tx') f ∧
      q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  have hg : q.space = .global r := by
    rcases hc with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> rfl
  obtain ⟨f, hf, hcell⟩ := genK23_ready_colOnlyZ plan env σ₀ hN hr hbx htx hreach hns σ q hq r hg
    (k23Col_region hc)
  have hb : f.names.lookup `per_rank_buffer = some (.region (view r' "per_rank_buffer" [N, N])) :=
    hf.1 _ _ (by simp [k23P, k23Pb])
  have ht : f.names.lookup `tx = some (.integer (tx' : Int)) := hf.1 _ _ (by simp [k23P])
  obtain ⟨hlt', i, -, e⟩ := indexCell_idx2 hb rfl ht hcell
  rcases hc with ⟨hlt, j, hj, rfl⟩ | ⟨-, j, -, rfl⟩
  · simp only [prbAddr, view, Addr.mk.injEq, Space.global.injEq, Nat.zero_add] at e
    obtain ⟨e1, -, e2⟩ := e
    have e3 := congrArg (· % N) e2
    simp only [mod_row hlt, mod_row hlt'] at e3
    exact ⟨e1.symm, e3.symm, hlt, ⟨j, hj, rfl⟩, f, hf, hcell⟩
  · simp [pebAddr, view] at e

theorem k23Col_not_notCol {N E r tx : Nat} {q : Addr} (h : K23Col N E r tx q) : ¬ NotCol q := by
  have hg : q.space = .global r := by rcases h with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> rfl
  rintro (h' | h')
  · exact h' r hg
  · exact h' (k23Col_region h)

/-- Round 29. **The start segments of the CTAs `bx ≥ 1` write no column cell** (named; held for
#2887). -/
def K23RestStartCol (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx p, 1 ≤ bx → l.start (genAgent r bx tx) = some (.ok p) → ∀ σ,
    ∀ q ∈ ((l.program (genAgent r bx tx)).segment (.ok p)).writes σ, NotCol q

/-- Round 29. **The position clause of the columns** (named, on the runs): a ready thread `tx` of
CTA `bx` on rank `r` whose segment writes a column cell of `(r, tx)` is in CTA 0, has `|k23Own3|`
own entries, and its next event is the `DD:87` arrival. `K23SegCol` with the writer fixed to the
column's own rank and thread. -/
def K23ColPos (N E r tx : Nat) (l : Dist.Launch (Except String Cursor)) (σ : DistState) : Prop :=
  ∀ sched c, Run l (l.initial σ) sched c → ∀ bx pc, c.pc (genAgent r bx tx) = some (.ready pc) →
    ∀ q ∈ ((l.program (genAgent r bx tx)).segment pc).writes c.mem, K23Col N E r tx q →
      bx = 0 ∧ (ownOf (genAgent r 0 tx) c.trace).length = (k23Own3 N E r tx).length ∧
        ∃ e t k, (l.program (genAgent r 0 tx)).next pc c.mem = .emitGroup e t k ∧ e.event = k23Arr r

/-- CANDIDATE (round 29). **(2) `K23SegCol` reduced to the position clause**: a writer of a column
cell of `(r, tx)` is thread `tx` of rank `r` (`genK23_ready_colOwnerZ`), so `K23SegCol` follows from
`K23ColPos` (which CTA, and where in its run) and `K23RestStartCol` (the start segments of the
CTAs `bx ≥ 1`, held for #2887). -/
theorem genK23_segCol_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} {σ : DistState}
    (hst : K23RestStartCol (genK23Launch plan env σ₀ N E C A T))
    (hpos : K23ColPos N E r tx (genK23Launch plan env σ₀ N E C A T) σ) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run a pc hpc q hq hc
  have hreach := (run_reach run).1 a _ hpc
  obtain ⟨pc0, hs⟩ := pcReach_started hreach
  obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
  cases pc with
  | error e =>
    rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
    simp [Unroll.program] at hq
  | ok p =>
    have hns : bx = 0 ∨ (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx') ≠ some (.ok p) := by
      by_cases hb : bx = 0
      · exact .inl hb
      · exact .inr fun h' => k23Col_not_notCol hc (hst r' bx tx' p (by omega) h' c.mem q hq)
    obtain ⟨e1, e2, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach hns c.mem hq hc
    subst e1 e2
    obtain ⟨rfl, h2, h3⟩ := hpos sched c run bx (.ok p) hpc q hq hc
    exact ⟨rfl, h2, h3⟩

/-- CANDIDATE (round 29). **The reachability premises shown at the `N = 2` witness** (vacuity
sweep): the cursor invariant `hinv`, `K23GrpNT`, `K23SegNT`, `K23FootReach`, `K23CasReach`, the
rosters and the two input premises hold at the `N = 2` instance (`E = 2`, `C = A = T = 1`) from
the all-zero memory. -/
theorem k23N2_premises_sat (e : Dist.Launch Unit) (σ₀ : DistState) :
    (∀ a p, PCReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) a (.ready (.ok p)) →
      K23NTInv k23StartNames p) ∧
    K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23SegNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23FootReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23CasReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23Roster 2 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    ∀ r tx, K23NTIn 2 2 r tx zeroMem ∧ K23MixIn 2 2 1 r tx (fun _ => k23Zero) zeroMem :=
  have hN : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  ⟨genK23_hinv _ _ _ hN, genK23_grpNT _ _ _ hN, genK23_segNT _ _ _ hN, genK23_footReach_all _ _ _ 2 2 1 1 1,
    genK23_casReach_all _ _ _ 2 2 1 1 1, k23N2_roster_sat e σ₀, k23N2_inputs⟩

#axiomsClean walk_pinCol
#axiomsClean program_segment_cellsC
#axiomsClean walk_colOK
#axiomsClean genK23_start_colOK
#axiomsClean genK23_next_colOK
#axiomsClean genK23_reach_colOK
#axiomsClean genK23_ready_cellsC
#axiomsClean resolveCut_colc2
#axiomsClean walk_colc2
#axiomsClean cutIn_colc2
#axiomsClean genK23_reach_colc2
#axiomsClean nc2_call
#axiomsClean threadCopy_writes_dst
#axiomsClean threadLib_call_writes
#axiomsClean copy91_call
#axiomsClean tileOpAt_sig
#axiomsClean genK23_ready_colOnly
#axiomsClean genK23_ready_colOwner
#print axioms walk_pinCol
#print axioms program_segment_cellsC
#print axioms walk_colOK
#print axioms genK23_start_colOK
#print axioms genK23_next_colOK
#print axioms genK23_reach_colOK
#print axioms genK23_ready_cellsC
#print axioms resolveCut_colc2
#print axioms walk_colc2
#print axioms cutIn_colc2
#print axioms genK23_reach_colc2
#print axioms nc2_call
#print axioms threadCopy_writes_dst
#print axioms threadLib_call_writes
#print axioms copy91_call
#print axioms tileOpAt_sig
#print axioms genK23_ready_colOnly
#print axioms genK23_ready_colOwner

#axiomsClean walkL_plain_pinW
#axiomsClean start0_walkPin
#axiomsClean genK23_start0_notCol
#axiomsClean genK23_ready_colOnlyZ
#axiomsClean indexCell_idx2
#axiomsClean genK23_ready_colOwnerZ
#axiomsClean genK23_segCol_of
#axiomsClean k23N2_premises_sat
#print axioms walkL_plain_pinW
#print axioms start0_walkPin
#print axioms genK23_start0_notCol
#print axioms genK23_ready_colOnlyZ
#print axioms indexCell_idx2
#print axioms genK23_ready_colOwnerZ
#print axioms genK23_segCol_of
#print axioms k23N2_premises_sat


/-! ## Round 30: the walk bound over the statements run before the first stop -/

/-- Round 30. `Unroll.walkL_rec` with the fact that a statement the walk runs is no stop. -/
theorem walkL_recS (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Unroll.stop signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, Unroll.stop signals s = Bool.false → P K after →
      P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      Unroll.stop signals (.branch c yes no) = Bool.false →
      (∀ b : Bool, k (.boolean b) = Unroll.walkL ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (Unroll.walkL ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (loop : ∀ s after K l i B, Unroll.stop signals s = Bool.false → Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) signals s = some (l, i, B) →
      P K after →
      P (Unroll.walkL ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (Unroll.dynPlan l i) (planReads · l)
        (Unroll.dynK ctx signals chk i B (Unroll.walkL ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (done : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (Unroll.walkL ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (Unroll.walkL ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (Unroll.walkS ctx signals chk s (ss ++ after) (Unroll.walkL ctx signals chk ss after K lib) lib)
      (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [Unroll.walkS]
      split
      next h => exact leaf _ _ h
      next h0 =>
      have h0' : Unroll.stop signals (.branch c yes no) = Bool.false := by simpa using h0
      split
      · refine branch c yes no _ _ _ h0' (fun b => by cases b <;> rfl)
          (fun v hv => ?_) (fun b => ?_)
        · cases v with
          | boolean b => exact absurd rfl (hv b)
          | _ => rfl
        · have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
      · exact step _ _ _ h0' hss
    case loop bs it args body =>
      simp only [Unroll.walkS, Unroll.plain]
      split
      next h => exact leaf _ _ h
      next h0 =>
      have h0' : Unroll.stop signals (.loop bs it args body) = Bool.false := by simpa using h0
      split
      · rename_i l i B hd
        have hB : body = B := by
          obtain ⟨_, _, _, h, -⟩ := Unroll.dynamicCells_shape hd
          injection h with _ _ _ h
        subst hB
        have hb : sizeOf body < n := by
          subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega
        have hw := ih _ hb body rfl [] _ done
        rw [List.append_nil] at hw
        exact loop _ _ _ _ _ _ h0' hd hss hw
      split
      · exact fail _ _
      · exact step _ _ _ h0' hss
    all_goals
      simp only [Unroll.walkS, Unroll.plain, Unroll.dynamicCells?]
      split
      next h => exact leaf _ _ h
      next h0 =>
      split
      · exact fail _ _
      · exact step _ _ _ (by simpa using h0) hss

theorem site_false_of_stop {signals : List Name} {s : Statement} (h : Unroll.stop signals s = Bool.false) :
    Cursor.site signals s = Bool.false := by
  unfold Unroll.stop at h; simp only [Bool.or_eq_false_iff] at h; exact h.1

theorem tw_cons {signals : List Name} {s : Statement} (l : List Statement)
    (h : Cursor.site signals s = Bool.false) :
    (s :: l).takeWhile (fun s => !Cursor.site signals s) = s :: l.takeWhile (fun s => !Cursor.site signals s) := by
  simp [h]

theorem tw_append_mem {q : Statement → Bool} : ∀ (l m : List Statement) {t : Statement},
    t ∈ Statement.subsL ((l ++ m).takeWhile q) → t ∈ Statement.subsL l ∨ t ∈ Statement.subsL (m.takeWhile q)
  | [], m, t, h => .inr h
  | s :: ss, m, t, h => by
    simp only [List.cons_append, List.takeWhile_cons] at h
    split at h
    · simp only [Statement.subsL, List.mem_append] at h
      rcases h with h | h
      · exact .inl (by simp [Statement.subsL, h])
      · rcases tw_append_mem ss m h with h | h
        · exact .inl (by simp [Statement.subsL, h])
        · exact .inr h
    · simp [Statement.subsL] at h

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

/-- Round 30. `flat_pinCol` with the bound over the cursor's code only. -/
theorem flat_pinColW (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.code, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Nested.flat ctx layout p lib) := by
  have h : FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (p.checkedEffect ctx layout lib) := by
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
      exact FxPin.seq (writeback_pinCol _) (stmtsFx_pinCol hA _ hL)
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

/-- CANDIDATE (round 30). **The walk bound before the first stop**: `walk_pinCol` with the bound
over the statements of the cursor's code (`p.code`, the statements before the first site) only. -/
theorem walk_pinColW (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.code, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pinCol _) ?_
    refine walkL_recS ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL (l.takeWhile fun s => !Cursor.site p.signals s), t ∈ L) →
        WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) W)
      (fun s after _ _ => WalkPin.leaf (fun _ h => h) _ _)
      (fun e _ _ => WalkPin.fail e)
      (fun s after _ hst hK hL => by
        rw [tw_cons _ (site_false_of_stop hst)] at hL
        exact WalkPin.seq
          (stmtFx_pinCol hA s fun t h => hL t (by simp [Statement.subsL, h]))
          (hK fun t h => hL t (by simp [Statement.subsL, h])))
      (fun c yes no after K k hst hb hv hP hL => ?_)
      (fun s after K l i B hst hd hK hB hL => by
        rw [tw_cons _ (site_false_of_stop hst)] at hL
        exact WalkPin.cond fun f vs _ hvs =>
          WalkPin.mono (dynK_pinCol (hA s (hL s (by simp [Statement.subsL, Statement.mem_subs_self])) i
              (Unroll.dynamicCells_binder hd))
            (hK fun t h => hL t (by simp [Statement.subsL, h]))
            (hB fun t h => hL t (by simp [Statement.subsL,
              Unroll.dynamicCells_subs hd t (Statement.subsL_takeWhile _ _ t h)])) vs)
            (fun _ h => h.1) (fun _ h => h))
      (fun _ => WalkPin.leaf (fun _ h => h) _ _) p.todo [] _ (fun _ => WalkPin.leaf (fun _ h => h) _ _)
      (by simpa [Cursor.code] using hL)
    rw [tw_cons _ (site_false_of_stop hst)] at hL
    refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      refine hP b fun t ht => hL t ?_
      rcases tw_append_mem _ _ ht with ht | ht
      · simp only [Statement.subsL, Statement.subs, List.mem_append, List.mem_cons]
        cases b <;> simp_all
      · simp only [Statement.subsL, List.mem_append]; exact .inr ht
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkPin.fail _
  · exact flat_pinColW hA layout p hL

/-- CANDIDATE (round 30). **The segment, bounded by the code before the first stop**:
`program_segment_cellsC` over `p.code` instead of `p.todo`. -/
theorem program_segment_cellsW (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hp : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v) (hc : ColOK p.names)
    (hA : NoPinBind P (Statement.subsL p.code)) (σ : DistState) :
    ∀ q ∈ ((Unroll.program ctx layout lib).segment (.ok p)).writes σ,
      q ∈ CellOfC ctx lib P (Statement.subsL p.code) := by
  intro q hq
  exact (walk_pinColW hA layout p (fun _ h => h)).writes { p.frame (.single default) with memory := σ }
    ⟨hp, hc⟩ q hq

end


/-! ### Round 30: the column cells of a reachable segment come from its code before the first stop -/

/-- CANDIDATE (round 30). `genK23_ready_cellsC` over the code before the first stop (`p.code`). -/
theorem genK23_ready_cellsW (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOfC (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.code) := by
  rcases genK23_reach_pin plan env σ₀ hN hr hbx htx hreach p rfl with hs | ⟨-, hN', hpin⟩
  · exact absurd hs hns
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact program_segment_cellsW _ p hpin (genK23_reach_colOK plan env σ₀ hN hr hbx htx hreach p rfl)
    (fun s hs => (npb_noPinBind (k23P_names N E r tx) hN') s (Statement.subsL_takeWhile _ _ s hs)) σ

theorem storeAt_code {p : Cursor} {n : Name} {cs : List Index} (hs : StoreAt (Statement.subsL p.code) n cs) :
    StoreAt (Statement.subsL p.todo) n cs := by
  rcases hs with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · exact .inl ⟨x, Statement.subsL_takeWhile _ _ _ hx⟩
  · exact .inr ⟨o, x, Statement.subsL_takeWhile _ _ _ hx⟩

/-- CANDIDATE (round 30). **(1) The walk bound**: at every reachable ready cursor but the start, of
every thread of every CTA, a segment write into a global cell of a column region comes from a
`DD:75` store `per_rank_buffer[i, tx]` among the statements the walk runs before its first stop
(`p.code`). `genK23_ready_colOnly` bounded the same writes by the cursor's whole code. -/
theorem genK23_ready_colCode (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      ∀ g, q.space = .global g → q.region ∈ k23ColRegions →
      StoreAt (Statement.subsL p.code) `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  intro q hq g hg hcr
  have hnc : ¬ NotCol q := by
    rintro (h | h)
    · exact h g hg
    · exact h hcr
  rcases genK23_ready_cellsW plan env σ₀ hN hr hbx htx hreach hns σ q hq with
    h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact absurd hg (h1 g)
  · cases hn : isCol n
    · exact absurd (indexCell_store notCol_baseClosed (colOK_storeHome hf.2 (L := [n]) (by simp [hn]))
        (by simp) hc) hnc
    · obtain ⟨rfl, rfl⟩ := genK23_ready_colStore plan env σ₀ hN hr hbx htx hreach (storeAt_code hs) hn
      exact hs
  · exfalso
    have hin' : Statement.invoke c args ∈ Statement.subsL p.todo := Statement.subsL_takeWhile _ _ _ hin
    obtain ⟨m, call, hcall, hcopy, key, v, n, r', hm, hn, hr', h1, h2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact hnc (notCol_baseClosed _ _ h1 h2 (hf.2 n r' hr' hcn))
    · have hq2 := nc2_call (genK23_reach_colc2 plan env σ₀ hN hr hbx htx hreach p rfl) hin'
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        obtain ⟨hct, hdst⟩ := copy91_call hcall
        obtain ⟨d, ⟨w, n', r₀, hw', hn', hm', e1, e2⟩, d1, d2⟩ := hcopy hct
        rw [hdst] at hw'
        cases hw'
        simp only [Value.headName?, Option.some.injEq] at hn'
        subst hn'
        exact hnc (notCol_baseClosed _ _ (d1.trans e1) (d2.trans e2)
          (hf.2 _ r₀ hm' (by simp [isCol])))
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl

/-- CANDIDATE (round 30). **A cursor whose code before the first stop stores into no column buffer
writes no column cell** (reachable, not the start; any thread of any CTA). -/
theorem genK23_ready_notColCode (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p))
    (hnc : noColStore (Statement.subsL p.code) = Bool.true) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      NotCol q := by
  intro q hq
  by_cases hg : ∃ g, q.space = .global g
  · obtain ⟨g, hg⟩ := hg
    by_cases hcr : q.region ∈ k23ColRegions
    · have := noColStore_storeAt hnc (genK23_ready_colCode plan env σ₀ hN hr hbx htx hreach hns σ q hq g hg hcr)
      simp [isCol] at this
    · exact .inr hcr
  · exact .inl fun g h => hg ⟨g, h⟩

/-! ### Round 30: the walk of one agent's own events with a cursor clause -/

/-- Round 30. **`UWalk` with a cursor clause**: as `UWalk`, but every program state the walk
reaches with a nonempty rest `w` (the head event included) satisfies `Q w`. -/
inductive UWalkQ {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (Q : Trace → P → Prop) :
    P → Trace → Prop
  | nil (pc : P) : UWalkQ l a G Q pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hq : Q (y :: tr) pc) (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G σ → (l.program a).next pc σ = .emitGroup e [] k → UWalkQ l a G Q (k vs) tr) :
      UWalkQ l a G Q pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hq : Q tr pc) (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) :
      UWalkQ l a G Q pc tr

theorem UWalkQ.head {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {pc : P} {y : Agent × Event} {tr : Trace} (w : UWalkQ l a G Q pc (y :: tr)) : Q (y :: tr) pc := by
  cases w with
  | cons hq => exact hq
  | stop hq => exact hq

/-- Round 30. `UWalkQ` forgets to `UWalk`. -/
theorem UWalkQ.toUWalk {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {pc : P} {tr : Trace} (w : UWalkQ l a G Q pc tr) : UWalk l a G pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons _ hni h _ ih => exact .cons hni h ih
  | stop _ hf => exact .stop hf

/-- Round 30. The link invariant of `Run.k23_linkQ` (`LinkInv` with `UWalkQ`). -/
def LinkInvQ {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (Q : Trace → P → Prop) (tr : Trace)
    (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalkQ l a G Q pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalkQ l a G Q (k vs) rest) ∨ c.pc a = none))

/-- Round 30. `LinkInv.step` for `LinkInvQ`. -/
theorem LinkInvQ.step {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInvQ l a G Q tr s) (hG : G s.mem) (move : step l s ch u) :
    LinkInvQ l a G Q tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        cases w with
        | stop _ hf => exact .inr (.inr (by simp [hf s.mem hG, Next.cursor]))
        | cons _ hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hG
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hG hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- Round 30. **From a run to the agent's own walk, with the cursor clause**: the link invariant of
`Run.k23_ownWalk` for `UWalkQ`, at the end of every run. -/
theorem Run.k23_linkQ {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalkQ l a G Q pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → G c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    LinkInvQ l a G Q tr f := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInvQ l a G Q tr s → LinkInvQ l a G Q tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInvQ l a G Q tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  exact go (.nil _) run inv0

/-! ### Round 30: `K23ColPos` from the walk with the cursor clause -/

/-- Round 30. The segment of `pc` writes no column cell, at any memory. -/
def NoColSeg (l : Dist.Launch (Except String Cursor)) (a : Agent) (pc : Except String Cursor) : Prop :=
  ∀ σ, ∀ q ∈ ((l.program a).segment pc).writes σ, NotCol q

/-- Round 30. The cursor after the patched `74` return, as `genK23_sync87_arrive` reads it. -/
def K23ArrHyp (N E A r tx : Nat) (p : Cursor) : Prop :=
  p.todo = (bx0 Bool.true).drop 6 ∧ p.signals = [] ∧ p.pending = none ∧ p.terminal = none ∧
    SegNames N E A r tx p.names ∧ p.fixed.contains `i = Bool.false ∧
    p.names.lookup SyncCut.phaseName = some (.integer 2)

/-- Round 30. **The cursor clause of the columns**: a reachable CTA 0 cursor with walked rest `w`
writes no column cell, or it is the cursor after the patched `74` return (`K23ArrHyp`) and `w` is
the rest after `k23Own3` (the `DD:87` and `DD:99` events and one extra entry). -/
def K23PosQ (l : Dist.Launch (Except String Cursor)) (N E A r tx : Nat) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  PCReach l (genAgent r 0 tx) (.ready pc) → NoColSeg l (genAgent r 0 tx) pc ∨
    (w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 ∧ ∃ p, pc = .ok p ∧ K23ArrHyp N E A r tx p)

/-- Round 30. **The walk with the cursor clause** (named): every start of CTA 0 thread `tx` walks
`k23Own5 ++ [z]` under `K23G4`, with `K23PosQ` at every program state it reaches. `genK23_uwalk5`
is the same walk without the clause. -/
def K23WalkQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T r tx : Nat)
    (z : Agent × Event) : Prop :=
  ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) pc (k23Own5 N E r tx ++ [z])

/-- Round 30. **No reachable segment of a CTA `bx ≥ 1` writes a column cell** (named; held for
#2887). It implies `K23RestStartCol` (`k23RestCol_start`). -/
def K23RestCol (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx pc, 1 ≤ bx → PCReach l (genAgent r bx tx) (.ready pc) → NoColSeg l (genAgent r bx tx) pc

theorem k23RestCol_start {l : Dist.Launch (Except String Cursor)} (h : K23RestCol l) : K23RestStartCol l :=
  fun r bx tx p hbx hs σ q hq => h r bx tx (.ok p) hbx (.start hs) σ q hq

/-- CANDIDATE (round 30). **`K23ColPos` from the walk with the cursor clause**: in every run, a
thread whose segment writes a column cell of `(r, tx)` is thread `tx` of CTA 0 (the CTAs `bx ≥ 1`
by `K23RestCol`, held for #2887); the run-to-trace link with the clause (`Run.k23_linkQ`) puts it
at the cursor after the patched `74` return with `|k23Own3|` own entries, and the next event is the
`DD:87` arrival (`genK23_sync87_arrive`, under `K23SumsInt`). -/
theorem genK23_colPos_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState} {z : Agent × Event}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hW : r < N → tx < 128 → K23WalkQ plan env σ₀ N E C A T r tx z) :
    K23ColPos N E r tx (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run bx pc hpc q hq hc
  have hreach := (run_reach run).1 _ _ hpc
  obtain ⟨pc0, hs⟩ := pcReach_started hreach
  obtain ⟨r', bx', tx', hr', hbx', htx', he⟩ := genK23_start_some hs
  obtain ⟨rfl, rfl, rfl⟩ := genAgent_inj he
  by_cases hb : bx = 0
  · subst hb
    have hN : N < 2^31 := by have := hS.2.1; omega
    have link := Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T) (hW hr' htx')
      (fun sched c run => hG sched c run) run
    obtain ⟨-, -, main⟩ := link
    have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr' htx' hNE hG run
    rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
    · have := (hpre.trans h5).length_le
      simp at this
    rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [hpc] at h1 <;> cases h1
    rcases w.head hreach with hno | ⟨hlen, p, rfl, h1, h2, h3, h4, h5', h6, h7⟩
    · exact absurd (hno c.mem q hq) (k23Col_not_notCol hc)
    refine ⟨rfl, ?_, _, _, _, genK23_sync87_arrive plan env σ₀ hr' htx' hN p h1 h2 h3 h4 h5' h6 h7 c.mem
      (hG _ _ run).2, rfl⟩
    have hl := congrArg List.length e1
    have h87 : (k23Seg87 r tx).length = 2 := rfl
    rw [e2]
    simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_nil, h87] at hl hlen ⊢
    omega
  · exact absurd (hrest r bx tx pc (by omega) hreach c.mem q hq) (k23Col_not_notCol hc)

/-- CANDIDATE (round 30). **`K23SegCol` from the walk with the cursor clause** (`genK23_segCol_of`
with `genK23_colPos_of`). -/
theorem genK23_segCol_ofQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState} {z : Agent × Event}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hW : r < N → tx < 128 → K23WalkQ plan env σ₀ N E C A T r tx z) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segCol_of plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) (k23RestCol_start hrest)
    (genK23_colPos_of plan env σ₀ hS hP hNE hG hrest hW)

#axiomsClean walkL_recS
#axiomsClean walk_pinColW
#axiomsClean program_segment_cellsW
#axiomsClean genK23_ready_cellsW
#axiomsClean genK23_ready_colCode
#axiomsClean genK23_ready_notColCode
#axiomsClean UWalkQ.head
#axiomsClean UWalkQ.toUWalk
#axiomsClean LinkInvQ.step
#axiomsClean Run.k23_linkQ
#axiomsClean k23RestCol_start
#axiomsClean genK23_colPos_of
#axiomsClean genK23_segCol_ofQ
#print axioms walkL_recS
#print axioms walk_pinColW
#print axioms program_segment_cellsW
#print axioms genK23_ready_cellsW
#print axioms genK23_ready_colCode
#print axioms genK23_ready_notColCode
#print axioms UWalkQ.head
#print axioms UWalkQ.toUWalk
#print axioms LinkInvQ.step
#print axioms Run.k23_linkQ
#print axioms k23RestCol_start
#print axioms genK23_colPos_of
#print axioms genK23_segCol_ofQ


/-! ### Round 30: the cursor clause at each cursor of the round 13–16 walks (`K23WalkQ`) -/

/-- Round 30. The code of a K23 start cursor stores into a column buffer (the `bx` branch holds
`DD:75`), so a cursor whose code stores into none is not a start cursor. -/
theorem k23StartCode_col (F : Expr.Frame) (N E C A T r tx : Nat) :
    noColStore (Statement.subsL (Cursor.start F (k23StartTodo N E C A T r tx) []).code) = Bool.false := by
  have e : noColStore (Statement.subsL (Cursor.start F (k23StartTodo N E C A T r tx) []).code) =
      noColStore (Statement.subsL ((k23StartTodo 0 0 0 0 0 0 0).takeWhile fun s => !Cursor.site [] s)) := rfl
  rw [e]; decide +kernel

theorem genK23_start_ne_code (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (hnc : noColStore (Statement.subsL p.code) = Bool.true) :
    (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p) := by
  intro hs
  obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
  exact Bool.noConfusion (hnc.symm.trans (k23StartCode_col (wFrame r bx tx fr) N E C A T r tx))

/-- Round 30. The clause at a cursor whose code stores into no column buffer. -/
theorem k23PosQ_code (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) {p : Cursor}
    (hnc : noColStore (Statement.subsL p.code) = Bool.true) (w : Trace) :
    K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx w (.ok p) :=
  fun hreach => .inl fun σ => genK23_ready_notColCode plan env σ₀ hN hr (by omega) htx hreach
    (genK23_start_ne_code plan env σ₀ hN hr (by omega) htx hnc) hnc σ

/-- Round 30. The clause at the start cursor of CTA 0 (`genK23_start0_notCol`). -/
theorem k23PosQ_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) (w : Trace) :
    K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx w (.ok p) :=
  fun _ => .inl fun σ => genK23_start0_notCol plan env σ₀ hN hr htx hs σ

/-- Round 30. The clause at an error state, whose segment writes nothing. -/
theorem k23PosQ_error (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (_hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) (e : String) (w : Trace) :
    K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx w (.error e) := by
  intro _; left; intro σ q hq
  rw [genK23_program plan env σ₀ hr (by omega) htx] at hq
  simp [Unroll.program] at hq

/-- Round 30. The clause at the cursor after the patched `74` return. -/
theorem k23PosQ_arr {l : Dist.Launch (Except String Cursor)} {N E A r tx : Nat} {w : Trace} {p : Cursor}
    (hl : w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1) (h : K23ArrHyp N E A r tx p) :
    K23PosQ l N E A r tx w (.ok p) :=
  fun _ => .inr ⟨hl, p, rfl, h⟩

theorem noColStore_append (l m : List Statement) :
    noColStore (l ++ m) = (noColStore l && noColStore m) := List.all_append

theorem units_noCol (B : List Statement) (hB : noColStore (Statement.subsL B) = Bool.true) :
    ∀ vs : List Nat, noColStore (Statement.subsL (Unroll.units `i B vs)) = Bool.true
  | [] => rfl
  | v :: vs => by
    have e : Statement.subsL (Unroll.units `i B (v :: vs)) =
        (Unroll.unit `i v B :: Statement.subsL B) ++ Statement.subsL (Unroll.units `i B vs) := rfl
    have e2 : noColStore (Unroll.unit `i v B :: Statement.subsL B) = noColStore (Statement.subsL B) := rfl
    rw [e, noColStore_append, e2, hB, units_noCol B hB vs]; rfl

/-- Round 30. The code of a `DD:68` loop cursor `cIt` stores into no column buffer if the rest
`R` does not before its first site. -/
theorem cIt_noCol (F : Expr.Frame) (v : Nat) (Rb : List Statement) (vs : List Nat) (R : List Statement)
    (hRb : noColStore (Statement.subsL Rb) = Bool.true)
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true) :
    noColStore (Statement.subsL (cIt F v Rb vs R).code) = Bool.true := by
  have hX : noColStore (Statement.subsL (Unroll.unit `i v Rb :: Unroll.units `i body68 vs)) = Bool.true := by
    have e : Statement.subsL (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) =
        (Unroll.unit `i v Rb :: Statement.subsL Rb) ++ Statement.subsL (Unroll.units `i body68 vs) := rfl
    have e2 : noColStore (Unroll.unit `i v Rb :: Statement.subsL Rb) = noColStore (Statement.subsL Rb) := rfl
    rw [e, noColStore_append, e2, hRb, units_noCol body68 rfl vs]; rfl
  apply List.all_eq_true.2
  intro t ht
  rcases tw_append_mem (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) R ht with h | h
  · exact List.all_eq_true.1 hX t h
  · exact List.all_eq_true.1 hR t h

theorem site_asg73_lit (S : List Name) (i : Int) : Cursor.site S (asg73 (MemCut.literal i)) = Bool.false := by
  unfold MemCut.literal; split <;> rfl

/-- Round 30. The cursor after a `T.ld` acquire returned `i` (`k72_spec`): its code is the
assignment `asg73` and then the code of `q`. -/
theorem k72_noCol (q : Cursor) (i : Int) (h : noColStore (Statement.subsL q.code) = Bool.true) :
    noColStore (Statement.subsL ({q with todo := asg73 (MemCut.literal i) :: q.todo} : Cursor).code) = Bool.true := by
  unfold Cursor.code
  rw [tw_cons _ (site_asg73_lit _ _)]
  exact h

set_option hygiene false in
/-- Round 30. The clause at a cursor of the walks: an error state, a cursor whose code stores into
no column buffer (by evaluation), a `DD:68` loop cursor, or the start. -/
macro "k23q" : tactic => `(tactic| first
  | exact k23PosQ_error plan env σ₀ Fact.out ‹_› ‹_› _ _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_› rfl _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_› (cIt_noCol _ _ _ _ _ rfl ‹_›) _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_› (k72_noCol _ _ rfl) _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_›
      (by unfold Cursor.code; rw [‹Cursor.todo _ = _›, ‹Cursor.signals _ = _›]; rfl) _
  | exact k23PosQ_start plan env σ₀ Fact.out ‹_› ‹_› ‹_› _)

theorem genK23_uwalk_itersGQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (by k23q) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersGQ plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlGQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (by k23q) (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (by k23q) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersGQ plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_geGQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk99Q (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons (by k23q) (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact .stop (by k23q) fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact .stop (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact .stop (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

theorem genK23_uwalk87GQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (k23PosQ_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩) (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5Q (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (by k23q) (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop (by k23q) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87GQ plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99Q plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0]))

theorem genK23_uwalk5Q (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop (by k23q) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlGQ plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5Q plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geGQ plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87GQ plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99Q plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0]))


/-- CANDIDATE (round 30). **`K23WalkQ` holds**: the walk of `genK23_uwalk5` with the clause
`K23PosQ` at every cursor it reaches (`genK23_uwalk5Q`). -/
theorem genK23_walkQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) : K23WalkQ plan env σ₀ N E C A T r tx z0 := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  exact fun pc hs => genK23_uwalk5Q plan env σ₀ hS hP hr htx hNE pc hs z0

/-- CANDIDATE (round 30). **`K23ColPos` holds** in every run from `σ` with `K23G4` along the run,
given `K23RestCol` (the CTAs `bx ≥ 1`, held for #2887). -/
theorem genK23_colPos (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    K23ColPos N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_colPos_of plan env σ₀ hS hP hNE (z := (genAgent r 0 tx, k23Arr r)) hG hrest
    (fun hr htx => genK23_walkQ plan env σ₀ hS hP hr htx hNE _)

/-- CANDIDATE (round 30). **`K23SegCol` holds** under `K23G4` along the run and `K23RestCol`
(held for #2887). -/
theorem genK23_segColQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segCol_ofQ plan env σ₀ hS hP hNE (z := (genAgent r 0 tx, k23Arr r)) hG hrest
    (fun hr htx => genK23_walkQ plan env σ₀ hS hP hr htx hNE _)

#axiomsClean k23StartCode_col
#axiomsClean genK23_start_ne_code
#axiomsClean k23PosQ_code
#axiomsClean k23PosQ_start
#axiomsClean k23PosQ_error
#axiomsClean k23PosQ_arr
#axiomsClean noColStore_append
#axiomsClean units_noCol
#axiomsClean cIt_noCol
#axiomsClean site_asg73_lit
#axiomsClean k72_noCol
#axiomsClean genK23_uwalk_itersGQ
#axiomsClean genK23_uwalk_lt_tlGQ
#axiomsClean genK23_uwalk_geGQ
#axiomsClean genK23_uwalk99Q
#axiomsClean genK23_uwalk87GQ
#axiomsClean genK23_uwalk71_lt5Q
#axiomsClean genK23_uwalk5Q
#axiomsClean genK23_walkQ
#axiomsClean genK23_colPos
#axiomsClean genK23_segColQ
#print axioms k23StartCode_col
#print axioms genK23_start_ne_code
#print axioms k23PosQ_code
#print axioms k23PosQ_start
#print axioms k23PosQ_error
#print axioms k23PosQ_arr
#print axioms noColStore_append
#print axioms units_noCol
#print axioms cIt_noCol
#print axioms site_asg73_lit
#print axioms k72_noCol
#print axioms genK23_uwalk_itersGQ
#print axioms genK23_uwalk_lt_tlGQ
#print axioms genK23_uwalk_geGQ
#print axioms genK23_uwalk99Q
#print axioms genK23_uwalk87GQ
#print axioms genK23_uwalk71_lt5Q
#print axioms genK23_uwalk5Q
#print axioms genK23_walkQ
#print axioms genK23_colPos
#print axioms genK23_segColQ


/-! ## Round 31: the values the `DD:75` segment writes -/

/-- Round 31. `fold80` with the frame of every cell but `sum[0]`. -/
theorem fold80F {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx : Nat} {w : Nat → Int}
    (hsum : F.names.lookup `sum = some (.region (sumRegion N E C T r tx)))
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < E / N) (hN : N < 2^31)
    (h0 : (F.memory.cell (sumAddr N E C T r tx)).readAs .int = some 0)
    (hw : ∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) :
    ∀ n, n ≤ N → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx [upd80] lib)).run acc) F = .ok {F with memory := m} ∧
      (m.cell (sumAddr N E C T r tx)).readAs .int = some (psum (fun j => nw (w j)) n) ∧
      (∀ j < N, (m.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
      ∀ p, p ≠ sumAddr N E C T r tx → m.cell p = F.memory.cell p
  | 0, _ => ⟨F.memory, rfl, by simpa [psum] using h0, hw, fun _ _ => rfl⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hsm, hwm, hfm⟩ := fold80F hsum hpe ht htx hN h0 hw hs n (by omega)
    have hps : psum (fun j => nw (w j)) (n + 1) = nw (psum (fun j => nw (w j)) n) + nw (w n) := by
      obtain ⟨a0, a1⟩ := hs n (by omega)
      rw [nw_of a0 a1]; rfl
    obtain ⟨c0, c1⟩ := hs (n + 1) hn
    rw [hps] at c0 c1
    refine ⟨m.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (nw (psum (fun j => nw (w j)) n) + nw (w n))), ?_, ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iter80_step hsum hpe ht htx (by omega) hsm (hwm n (by omega)) c0 c1]
      rfl
    · rw [hps]; simp
    · intro j hj
      rw [DistState.cell_putCell_ne _ sumAddr_ne_peb, hwm j hj]
    · intro p hp
      rw [DistState.cell_putCell_ne _ hp, hfm p hp]

/-- Round 31. `expert80_run` with its frame: `DD:80`–`DD:86` change only `sum[0]` and
`moe_recv_expert_counter_mapped`. -/
theorem expert80_runF {lib : Ops.Library} {F : Expr.Frame} {N E C A T r tx : Nat}
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (hme : F.names.lookup `moe_recv_expert_counter_mapped =
      some (.region (view r "moe_recv_expert_counter_mapped" [E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hle : F.names.lookup `num_local_experts = some (.integer ((E / N : Nat) : Int)))
    (ha : F.names.lookup `expert_alignment = some (.integer (A : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hw : tx < E / N → ∃ w : Nat → Int, (∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
      (∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) ∧ 0 < A ∧
      psum (fun j => nw (w j)) N + A < 2^31 ∧
      In32 ((psum (fun j => nw (w j)) N + A - 1).fdiv A * A)) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker expert80 lib).run F = .ok (add80 N E C T r tx F m) ∧
      ∀ p : Addr, p.region ≠ ⟨"moe_recv_expert_counter_mapped"⟩ → p ≠ sumAddr N E C T r tx →
        m.cell p = F.memory.cell p := by
  rw [expert80_eq, branch_run (eval_lt_ii ht hle)]
  by_cases htx : tx < E / N
  · obtain ⟨w, hw, hs, hA, hsa, hq⟩ := hw htx
    rw [if_pos (by simpa using htx)]
    let F1 : Expr.Frame := ⟨F.memory, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩
    have hsum1 : F1.names.lookup `sum = some (.region (sumRegion N E C T r tx)) := by simp [F1]
    have hpe1 : F1.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])) :=
      (lookup_sum rfl).trans hpe
    have hme1 : F1.names.lookup `moe_recv_expert_counter_mapped =
        some (.region (view r "moe_recv_expert_counter_mapped" [E / N])) := (lookup_sum rfl).trans hme
    have ht1 : F1.names.lookup `tx = some (.integer (tx : Int)) := (lookup_sum rfl).trans ht
    have hn1 : F1.names.lookup `num_ranks = some (.integer (N : Int)) := (lookup_sum rfl).trans hn
    have ha1 : F1.names.lookup `expert_alignment = some (.integer (A : Int)) := (lookup_sum rfl).trans ha
    have hi1 : F1.fixed.contains `i = Bool.false := by simpa [F1] using hi
    have z2 := assign_idx1 (g := F1) (L := 1) (i := 0) (x := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
    let F2 : Expr.Frame := {F1 with memory := F.memory.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int 0)}
    have hz2 : (stmtFx (genArgs N E C T r 0 tx).worker sumZero lib).run F1 = .ok F2 := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumZero lib = stepFx sumZero from rfl]
      rw [stepFx_run', sumZero, Expr.step]
      simp only [bind, Except.bind, eval_int (f := F1) (n := 0) (by norm_num), Nat.cast_zero, z2]
      simp [F2, F1, sumAddr, sumRegion, nw]
    obtain ⟨m3, hm3, hs3, -, hf3⟩ := fold80F (ctx := (genArgs N E C T r 0 tx).worker) (lib := lib) (F := F2)
      hsum1 hpe1 ht1 htx hN (by simp [F2]) (fun j hj => by
        rw [show F2.memory = _ from rfl, DistState.cell_putCell_ne _ sumAddr_ne_peb]; exact hw j hj) hs N le_rfl
    have hl3 : (stmtFx (genArgs N E C T r 0 tx).worker loop80 lib).run F2 = .ok {F2 with memory := m3} := by
      show loopPlan F2 l80 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx _ [upd80] lib)) plan).run F2) = _
      rw [loopPlan80 (F := F2) hn1 hi1, ok_bind', Fx.iter_run]
      exact hm3
    set S := psum (fun j => nw (w j)) N with hS
    obtain ⟨s0, s1⟩ := hs N le_rfl
    have hc := ceildiv_eval (g := {F2 with memory := m3}) (a := .index `sum [.atIndex (.integer 0)]) (b := .ident `expert_alignment)
      (x := S) (y := A)
      (by rw [eval_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
            (by simpa [sumAddr, sumRegion] using hs3), nw_of s0 s1])
      (eval_ident ha1) (by exact_mod_cast hA) hsa (by omega)
      (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).1 (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).2
    set q := (S + A - 1).fdiv A with hq'
    obtain ⟨q0, q1⟩ := hq
    have z4 := assign_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) (x := q * A) hsum1 rfl rfl rfl
      (eval_int (n := 0) (by norm_num)) (by norm_num)
    have hz4 : (stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib).run {F2 with memory := m3} =
        .ok {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))} := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib = stepFx sumCeil from rfl]
      have c0 : (-2147483648 : Int) ≤ q * A := by simpa using q0
      have c1 : q * A < 2147483648 := by simpa using q1
      rw [stepFx_run', sumCeil, Expr.step]
      simp only [bind, Except.bind, eval_mul, hc, eval_ident (f := {F2 with memory := m3}) ha1, binary_mul c0 c1, z4]
      simp [nw_of q0 q1, sumAddr, sumRegion]
    have hr5 := eval_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := 1) (i := 0) (z := q * A) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
      (by simp [sumAddr, sumRegion])
    have z5 := assign_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := E / N) (i := tx) (x := nw (q * A)) hme1 rfl rfl rfl (eval_ident ht1) htx
    refine ⟨(m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))).putCell
      {(view r "moe_recv_expert_counter_mapped" [E / N]).base with
        offset := (view r "moe_recv_expert_counter_mapped" [E / N]).base.offset + tx}
      (VeriTile.Triton.MemCell.of .int (nw (nw (q * A)))), ?_, ?_⟩
    · show ((stmtFx _ sumAlloc lib).run F >>= fun g => (stmtFx _ sumZero lib).run g >>= fun g =>
        (stmtFx _ loop80 lib).run g >>= fun g => (stmtFx _ sumCeil lib).run g >>= fun g =>
        (stmtFx _ moeW lib).run g >>= fun g => Fx.ok.run g) = _
      rw [sum_run, ok_bind', hz2, ok_bind', hl3, ok_bind', hz4, ok_bind']
      rw [show stmtFx (genArgs N E C T r 0 tx).worker moeW lib = stepFx moeW from rfl]
      rw [stepFx_run', moeW, Expr.step]
      simp only [bind, Except.bind, hr5, z5]
      simp only [add80, if_pos htx]
      rfl
    · intro p h1 h2
      rw [DistState.cell_putCell_ne _ (fun e => h1 (by rw [e]; rfl)), DistState.cell_putCell_ne _ h2, hf3 p h2]
      exact DistState.cell_putCell_ne _ h2 _
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, by simp only [add80, if_neg htx]; rfl, fun _ _ _ => rfl⟩

/-- Round 31. `prefix73_run` with the `DD:74` prefix sums it leaves in column `tx`
(`Inv73` after the last iteration). -/
theorem prefix73_runV {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat} {z : Nat → Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (hmc : F.names.lookup `moe_recv_counter_mapped = some (.region (view r "moe_recv_counter_mapped" [1])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hrk : F.names.lookup `rank = some (.integer (r : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hz : tx < N → (∀ j < N, (F.memory.cell (prbAddr N r tx j)).readAs .int = some (z j)) ∧
       ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) :
    ∃ m, (stmtFx ctx prefix73 lib).run F = .ok {F with memory := m} ∧
      (∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → p.region ≠ ⟨"moe_recv_counter_mapped"⟩ →
        m.cell p = F.memory.cell p) ∧ (tx < N → Inv73 N r tx z m (N - 1)) := by
  rw [prefix73_eq, branch_run (eval_lt_ii ht hn)]
  by_cases htx : tx < N
  · obtain ⟨hz, hs⟩ := hz htx
    rw [if_pos (by simpa using htx)]
    obtain ⟨m, hm, hinv, hkeep⟩ := fold73 (ctx := ctx) (lib := lib) hpb ht htx hN hz hs (N - 1) (by omega)
    have hl : (stmtFx ctx loop73 lib).run F = .ok {F with memory := m} := by
      show loopPlan F l73 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx body73 lib)) plan).run F) = _
      rw [loopPlan73 hn hi, ok_bind', Fx.iter_run]
      exact hm
    have hrun : (stmtsFx ctx [loop73, eq73] lib).run F = (stmtsFx ctx [eq73] lib).run {F with memory := m} := by
      show (stmtFx ctx loop73 lib).run F >>= (stmtsFx ctx [eq73] lib).run = _
      rw [hl, ok_bind']
    rw [hrun, stmts_single, eq73, branch_run (eval_eq_ii (f := {F with memory := m}) ht hrk)]
    by_cases e : tx = r
    · subst e
      rw [if_pos (by simp)]
      obtain ⟨v, hv, -⟩ := hinv (N - 1) (by omega)
      have hN1 : ({F with memory := m} : Expr.Frame).names.lookup `num_ranks =
          some (.integer ((N - 1 + 1 : Nat) : Int)) := by
        rw [Nat.sub_add_cancel (by omega)]; exact hn
      have e1 := eval_idx2 (g := {F with memory := m}) (R := N) (C := N) (i := N - 1) (j := tx) (z := v) hpb rfl rfl rfl
        (eval_sub1 hN1 (by omega)) (eval_ident hrk) (by omega) htx (by simpa [view, prbAddr] using hv)
      have e2 := assign_idx1 (g := {F with memory := m}) (L := 1) (i := 0) (x := nw v) hmc rfl rfl rfl
        (eval_int (n := 0) (by norm_num)) (by norm_num)
      rw [stmts_single, show stmtFx ctx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) lib =
        stepFx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) from rfl]
      rw [stepFx_run', Expr.step, e1, ok_bind', e2]
      have hpm : ∀ a b j, (prbAddr N a b j).region ≠ ⟨"moe_recv_counter_mapped"⟩ := fun a b j => by simp [prbAddr]
      refine ⟨_, rfl, fun p h1 h2 => by
        rw [DistState.cell_putCell_ne _ (fun e => h2 (by rw [e]; rfl)), hkeep p h1], fun _ j hj => ?_⟩
      obtain ⟨v', hv', ev⟩ := hinv j hj
      exact ⟨v', by rw [DistState.cell_putCell_ne _ (fun e => hpm _ _ j (by rw [e]; rfl))]; exact hv', ev⟩
    · rw [if_neg (by simpa using e)]
      exact ⟨m, rfl, fun p h1 _ => hkeep p h1, fun _ => hinv⟩
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, rfl, fun _ _ _ => rfl, fun h => absurd h htx⟩

/-- Round 31. **The segment of a flat cursor** is the memory of its local run. -/
theorem seg_flat {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {code : List Statement} {σ σ' : DistState} {H : Expr.Frame}
    (hcode : p.code = code) (hn : Macro.anyNestedList (Cursor.site p.signals) code = Bool.false)
    (hp : p.pending = none) (hH : (stmtsFx ctx code lib).run (p.frame σ) = .ok H)
    (h : ((Nested.program ctx layout lib).segment (.ok p)).run σ = some σ') : σ' = H.memory := by
  have hloc : p.localPrefix = .ok code := by
    unfold Cursor.localPrefix; rw [hcode, hn]; rfl
  have he : (p.effect ctx lib).run (p.frame σ) = .ok H := by
    unfold Cursor.effect; rw [hloc]
    show (LocalWord.writeback ctx p.pending).run _ >>= _ = _
    rw [hp]; exact hH
  have hw : Nested.walk ctx layout p lib = Nested.flat ctx layout p lib := by
    unfold Nested.walk; rw [if_neg (by rw [hcode, hn]; decide)]
  have hs : ((Nested.program ctx layout lib).segment (.ok p)).run σ =
      ((p.checkedEffect ctx layout lib).run (p.frame σ)).toOption.map (·.memory) := by
    show ((Nested.walk ctx layout p lib).fx.run (p.frame σ)).toOption.map _ = _
    rw [hw]
    show ((Prod.fst <$> ((·, p.rest) <$> (p.checkedEffect ctx layout lib).run (p.frame σ)))).toOption.map _ = _
    cases (p.checkedEffect ctx layout lib).run (p.frame σ) <;> rfl
  have hc : (p.checkedEffect ctx layout lib).run (p.frame σ) =
      (p.cutAfter ctx layout H >>= fun _ => Except.ok H) := by
    show (p.effect ctx lib).run (p.frame σ) >>= _ = _
    rw [he]; rfl
  rw [hs, hc] at h
  revert h
  cases p.cutAfter ctx layout H with
  | error e => intro h; cases h
  | ok _ => intro h; cases h; rfl

/-- CANDIDATE (round 31). **The values the `DD:73`–`DD:86` segment leaves in column `tx` of
`per_rank_buffer`**: from the cursor after the patched `74` return (`K23ArrHyp`), at a memory
satisfying `K23SumsInt` whose column holds `z`, a successful segment leaves the `DD:74` prefix sums
of `z` there (`Inv73` after the last iteration). -/
theorem genK23_seg75_val (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31)
    {p : Cursor} (h : K23ArrHyp N E A r tx p) {z : Nat → Int} {σ σ' : DistState}
    (hz : ∀ j < N, (σ.cell (prbAddr N r tx j)).readAs .int = some (z j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) (hS : K23SumsInt N E A r tx σ)
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run σ = some σ') :
    Inv73 N r tx z σ' (N - 1) := by
  obtain ⟨htodo, hsig, hpend, -, hL, hi, -⟩ := h
  have hcode : p.code = [prefix73, expert80] := by
    simp only [Cursor.code, htodo, hsig, drop6_eq]; rfl
  have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).1] at hrun
  obtain ⟨m1, h1, hk1, hinv⟩ := prefix73_runV (ctx := (genArgs N E C T r 0 tx).worker)
    (lib := genLib plan N E C T r 0 tx) (F := p.frame σ) (z := z)
    hL.prb hL.mrc hL.tx hL.nr hL.rk hi hN (fun _ => ⟨hz, hs⟩)
  obtain ⟨m2, h2, hk2⟩ := expert80_runF (lib := genLib plan N E C T r 0 tx) (F := {p.frame σ with memory := m1})
    (C := C) (T := T) hL.peb hL.mrec hL.tx hL.nr hL.nle hL.ea hi hN (fun h => by
      obtain ⟨w, hw, rest⟩ := hS.2 h
      exact ⟨w, fun j hj => by rw [show ({p.frame σ with memory := m1} : Expr.Frame).memory = m1 from rfl,
        hk1 _ (by simp [pebAddr]) (by simp [pebAddr])]; exact hw j hj, rest⟩)
  have hm : (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] (genLib plan N E C T r 0 tx)).run
      (p.frame σ) = .ok (add80 N E C T r tx {p.frame σ with memory := m1} m2) := by
    show (stmtFx _ prefix73 _).run _ >>= (fun g => (stmtFx _ expert80 _).run g >>= Fx.ok.run) = _
    rw [h1, ok_bind', h2]; rfl
  have e := seg_flat hcode (by rw [hsig]; rfl) hpend hm hrun
  have em : (add80 N E C T r tx {p.frame σ with memory := m1} m2).memory = m2 := by unfold add80; split <;> rfl
  rw [em] at e; subst e
  intro j hj
  obtain ⟨v, hv, ev⟩ := hinv hlt j hj
  refine ⟨v, ?_, ev⟩
  rw [hk2 _ (by simp [prbAddr]) (by simp [prbAddr, sumAddr, sumRegion])]
  exact hv


/-! ## Round 31: one induction along the run for `K23G4` and the column frame -/

/-- Round 31. `LinkInvQ` at the initial configuration (the start of `Run.k23_linkQ`). -/
theorem LinkInvQ.init {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {tr : Trace} (σ : DistState) (hwalk : ∀ pc, l.start a = some pc → UWalkQ l a G Q pc tr) :
    LinkInvQ l a G Q tr (l.initial σ) := by
  have h0 : (l.initial σ).trace = [] := rfl
  refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
  · cases hs : l.start b <;> simp_all [Launch.initial]
  · cases tr with
    | nil => exact .inl (List.nil_prefix)
    | cons y rest =>
      cases hs : l.start a with
      | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
          .inr (.inr (by simp [Launch.initial, hs]))⟩
      | some pc =>
        exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩

/-- Round 31. Two link invariants whose walks differ only in the last entry put a ready agent
inside its walk. -/
theorem k23_link_ready {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {L : Trace} {y₀ y₁ : Agent × Event} (hne : y₀ ≠ y₁) {c : Config P} {pc : P}
    (h0 : LinkInvQ l a G Q (L ++ [y₀]) c) (h1 : LinkInvQ l a G Q (L ++ [y₁]) c)
    (hpc : c.pc a = some (.ready pc)) : ∃ y rest, UWalkQ l a G Q pc (y :: rest) := by
  rcases h0.2.2 with hp0 | ⟨done, y, rest, -, -, -, hc⟩
  · rcases h1.2.2 with hp1 | ⟨done, y, rest, -, -, -, hc⟩
    · exfalso
      have e := (List.prefix_of_prefix_length_le hp0 hp1 (by simp)).eq_of_length (by simp)
      exact hne (by simpa using e)
    · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
      exact ⟨_, _, w⟩
  · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
    exact ⟨_, _, w⟩

/-- Round 31. The extra entry after `k23Own5` in the two link invariants of the run induction. -/
def k23Z (r tx i : Nat) : Agent × Event := (genAgent r 0 tx, ld72Ev r i)

/-- Round 31. **The column invariant of the run induction** (named obligations on a memory
predicate `I` that reads only the column cells): `I` holds initially; with the `num_tokens_*` cells
at their initial values it gives `K23G4` for every CTA 0 thread; the `DD:73`–`DD:86` segment of a
CTA 0 thread, run from the cursor after the patched `74` return, keeps it when it changes only the
thread's own `per_rank_buffer` column; and every group fire of a run keeps it. -/
structure K23ColInv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (σ : DistState) (I : DistState → Prop) : Prop where
  init : I σ
  g4 : ∀ m, I m → (∀ q, ¬ NotNT q → m.cell q = σ.cell q) → ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx m
  col : ∀ m m', (∀ r tx q, r < N → tx < 128 → K23Col N E r tx q → m'.cell q = m.cell q) → I m → I m'
  seg75 : ∀ r tx p m m', r < N → tx < 128 → tx < N → K23ArrHyp N E A r tx p → I m → K23G4 N E A r tx m →
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run m = some m' →
    (∀ r' tx' q, r' < N → tx' < 128 → K23Col N E r' tx' q → (∀ j < N, q ≠ prbAddr N r tx j) →
      m'.cell q = m.cell q) → I m'
  grp : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
    I c.mem → ∀ a h t k final vs, c.pc a = some (.waiting h t k) →
      FireGroup (genK23Launch plan env σ₀ N E C A T) a c.toMachine (h :: t) final vs → I final.mem

/-- Round 31. The invariant of the run induction: the column invariant, and for every CTA 0 thread
the two link invariants with the cursor clause (`LinkInvQ`, walk `k23Own5 ++ [k23Z r tx i]`). -/
def K23RunJ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (I : DistState → Prop) (c : Config (Except String Cursor)) : Prop :=
  I c.mem ∧ ∀ r tx, r < N → tx < 128 → ∀ i < 2,
    LinkInvQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (k23Own5 N E r tx ++ [k23Z r tx i]) c

/-- CANDIDATE (round 31). **One step of the run induction.** `K23G4` at the step's start comes
from the column invariant and the `num_tokens_*` frame; it moves the link invariants
(`LinkInvQ.step`). A segment that writes a column cell is a CTA 0 thread's (the CTAs `bx ≥ 1` by
`K23RestCol`, held for #2887), of the column's own thread (`genK23_ready_colOwnerZ`); its link
invariants put it inside its walk, where the cursor clause (`K23PosQ`) makes it the cursor after
the patched `74` return; every other column cell is outside the segment's write footprint. -/
theorem genK23_runJ_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σ : DistState} {I : DistState → Prop}
    (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hJ : K23RunJ plan env σ₀ N E C A T I s) : K23RunJ plan env σ₀ N E C A T I t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  obtain ⟨hIs, hL⟩ := hJ
  have hG : ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx s.mem :=
    hI.g4 _ hIs (fun q hq => genK23_nt_frameS plan env σ₀ hN r0 hq)
  refine ⟨?_, fun r tx hr htx i hi =>
    (hL r tx hr htx i hi).step (genK23_threads plan env σ₀ N E C A T) (hG r tx hr htx) st⟩
  have hR := run_reach r0
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    change I mem
    by_cases hB : ∃ r tx q, r < N ∧ tx < 128 ∧ K23Col N E r tx q ∧
        q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
    · obtain ⟨r, tx, q, hr, htx, hc, hq⟩ := hB
      have hreach := hR.1 a _ atPC
      obtain ⟨pc0, hs⟩ := pcReach_started hreach
      obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
      cases pc with
      | error e =>
        rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
        simp [Unroll.program] at hq
      | ok p =>
        have hb : bx = 0 := by
          by_contra hb
          exact k23Col_not_notCol hc (hrest r' bx tx' (.ok p) (by omega) hreach s.mem q hq)
        subst hb
        obtain ⟨e1, e2, hlt, -, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hq hc
        subst e1 e2
        obtain ⟨y, rest, w⟩ := k23_link_ready (by simp [k23Z, ld72Ev]) (hL r' tx' hr' htx' 0 (by norm_num))
          (hL r' tx' hr' htx' 1 (by norm_num)) atPC
        rcases w.head hreach with hno | ⟨-, p', e, harr⟩
        · exact absurd (hno s.mem q hq) (k23Col_not_notCol hc)
        cases e
        refine hI.seg75 r' tx' p s.mem mem hr' htx' hlt harr hIs (hG r' tx' hr' htx') success
          fun r'' tx'' q' _ _ hc' hne => ?_
        by_cases hw : q' ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' 0 tx')).segment (.ok p)).writes s.mem
        · obtain ⟨e1', e2', -, ⟨j, hj, ej⟩, -⟩ :=
            genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hw hc'
          exact (hne j hj (by rw [ej, ← e1', ← e2'])).elim
        · exact (genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success q' hw
    · push Not at hB
      exact hI.col s.mem mem (fun r tx q hr htx hc =>
        (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q (hB r tx q hr htx hc)) hIs
  | @fire b h tl k final values atPC owned events =>
    exact hI.grp xs s r0 hIs b h tl k final values atPC events
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 31). **The run invariant** (breaking the `hG` ↔ `K23SegCol` circle): under
the column invariant `K23ColInv` and `K23RestCol` (the CTAs `bx ≥ 1`, held for #2887), every run
from `σ` ends in a configuration where `I` holds and every CTA 0 thread has its two link
invariants. One induction along the run carries both: `K23G4` at each step comes from `I`, and
the column frame at each step from the link invariants. -/
theorem genK23_runInv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} {I : DistState → Prop} (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23RunJ plan env σ₀ N E C A T I c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23RunJ plan env σ₀ N E C A T I s → K23RunJ plan env σ₀ N E C A T I f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (genK23_runJ_step plan env σ₀ hS hI hrest r0 st h0)
  intro sched c run
  exact H run [] (.nil _) ⟨hI.init, fun r tx hr htx i _ =>
    LinkInvQ.init σ (fun pc hs => genK23_walkQ plan env σ₀ hS hP hr htx hNE _ pc hs)⟩

/-- CANDIDATE (round 31). **`hG` from the run invariant**: `K23G4` holds at every memory of every
run, for every CTA 0 thread, under `K23ColInv` and `K23RestCol` (held for #2887). -/
theorem genK23_hG_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} {I : DistState → Prop} (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem :=
  fun r tx hr htx sched c run => hI.g4 _ (genK23_runInv plan env σ₀ hS hP hNE hI hrest sched c run).1
    (fun q hq => genK23_nt_frameS plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) run hq) r tx hr htx

/-- CANDIDATE (round 31). **`K23SegCol` with no run premise but `K23ColInv`**: `genK23_segColQ`
with `hG` from the run invariant; `K23RestCol` stays held for #2887. -/
theorem genK23_segColR (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} {I : DistState → Prop} (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segColQ plan env σ₀ hS hP hNE (genK23_hG_of plan env σ₀ hS hP hNE hI hrest r tx hr htx) hrest


/-! ## Round 31: the run invariant at the `N = 2` witness -/

/-- Round 31. **Every column cell holds an int32 zero**: each column cell of every CTA 0 thread
reads as an integer whose int32 truncation is `0`. -/
def K23ColZ (N E : Nat) (m : DistState) : Prop :=
  ∀ r tx q, r < N → tx < 128 → K23Col N E r tx q → ∃ v, (m.cell q).readAs .int = some v ∧ nw v = 0

theorem psum2_zero {f : Nat → Int} (h0 : f 0 = 0) (h1 : f 1 = 0) : ∀ k ≤ 2, psum f k = 0 := by
  intro k hk; interval_cases k <;> simp [psum, h0, h1]

/-- CANDIDATE (round 31). **`K23ColInv` at the `N = 2` witness** with `I = K23ColZ 2 2`, from
`zeroMem`, under the group obligation `K23GrpColR` with the stored value `0` (CTA 0 and the CTAs
`bx ≥ 1`). The `DD:73`–`DD:86` step keeps `K23ColZ` because the `DD:74` prefix sums of int32 zeros
are zero (`genK23_seg75_val`). -/
theorem k23N2_colInv (e : Dist.Launch Unit) (σ₀ : DistState)
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :
    K23ColInv k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1 zeroMem (K23ColZ 2 2) := by
  have hz0 : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨fun r tx q _ _ _ => ⟨0, hz0 q, rfl⟩, ?_, ?_, ?_, ?_⟩
  · intro m hm hfr r tx hr htx
    have hnt : ∀ (n : String) (o : Nat), n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert" →
        (m.cell ⟨.global r, ⟨n⟩, o⟩).readAs .int = some 0 := fun n o hn => by
      rw [hfr _ (by rintro (h | h); exact h r rfl; rcases hn with rfl | rfl <;> simp [k23NT] at h)]
      exact hz0 _
    have hcol : ∀ q, K23Col 2 2 r tx q → (m.cell q).readAs .int = some (((m.cell q).readAs .int).getD 0) ∧
        nw (((m.cell q).readAs .int).getD 0) = 0 := fun q hq => by
      obtain ⟨v, hv, hn⟩ := hm r tx q hr htx hq
      rw [hv]; exact ⟨rfl, hn⟩
    refine ⟨fun _ => ⟨⟨0, hnt _ _ (.inl rfl)⟩, fun v _ => ⟨0, hnt _ _ (.inr rfl), by decide⟩⟩, ?_, ?_⟩
    · intro hlt
      refine ⟨fun j => ((m.cell (prbAddr 2 r tx j)).readAs .int).getD 0,
        fun j hj => (hcol _ (.inl ⟨hlt, j, hj, rfl⟩)).1, ?_⟩
      intro k hk
      rw [psum2_zero (hcol _ (.inl ⟨hlt, 0, by norm_num, rfl⟩)).2 (hcol _ (.inl ⟨hlt, 1, by norm_num, rfl⟩)).2 k hk]
      simp [In32]
    · intro hlt
      have h0 := (hcol _ (.inr ⟨hlt, 0, by norm_num, rfl⟩)).2
      have h1 := (hcol _ (.inr ⟨hlt, 1, by norm_num, rfl⟩)).2
      refine ⟨fun j => ((m.cell (pebAddr 2 2 r tx j)).readAs .int).getD 0,
        fun j hj => (hcol _ (.inr ⟨hlt, j, hj, rfl⟩)).1, fun k hk => ?_, by norm_num, ?_, ?_⟩
      · rw [psum2_zero h0 h1 k hk]; simp [In32]
      · rw [psum2_zero h0 h1 2 le_rfl]; norm_num
      · rw [psum2_zero h0 h1 2 le_rfl]; simp [In32]
  · intro m m' h hm r tx q hr htx hc
    rw [h r tx q hr htx hc]; exact hm r tx q hr htx hc
  · intro r tx p m m' hr htx hlt harr hm hG hrun hfr
    obtain ⟨z, hz, hs⟩ := hG.2.1 hlt
    have hzz : ∀ j < 2, nw (z j) = 0 := fun j hj => by
      obtain ⟨v, hv, hn⟩ := hm r tx _ hr htx (.inl ⟨hlt, j, hj, rfl⟩)
      rw [hz j hj] at hv; cases hv; exact hn
    have hinv := genK23_seg75_val k23N2Plan (k23N2Env e) σ₀ hr htx hlt (by norm_num) harr hz hs hG.2 hrun
    intro r' tx' q hr' htx' hc
    by_cases hq : ∃ j < 2, q = prbAddr 2 r tx j
    · obtain ⟨j, hj, rfl⟩ := hq
      obtain ⟨v, hv, ev⟩ := hinv j hj
      refine ⟨v, hv, ?_⟩
      rw [ev, if_pos (by omega)]
      exact psum2_zero (hzz 0 (by norm_num)) (hzz 1 (by norm_num)) (j + 1) (by omega)
    · push Not at hq
      rw [hfr r' tx' q hr' htx' hc hq]; exact hm r' tx' q hr' htx' hc
  · intro sched c run hm a h t k final vs hpc hf r tx q hr htx hc
    rcases k23_fireGroup_col (sv := fun _ => k23Zero) hf (fun x hx hw => hgc r tx hr htx sched c run a h t k hpc x hx q hw hc) with e | e
    · rw [e]; exact hm r tx q hr htx hc
    · rw [e]; exact ⟨0, by simp [k23Zero], rfl⟩

/-- CANDIDATE (round 31). **`K23G4` along every run at the `N = 2` witness** (not vacuous): from
`zeroMem`, every memory of every run satisfies `K23G4` for every CTA 0 thread, under `K23RestCol`
(the segments of the CTAs `bx ≥ 1`, held for #2887) and `K23GrpColR` with the stored value `0`. -/
theorem genK23_hG_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      K23G4 2 2 1 r tx c.mem :=
  genK23_hG_of k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_colInv e σ₀ hgc) hrest

/-- CANDIDATE (round 31). **`K23SegCol` at the `N = 2` witness** with no run premise: under
`K23RestCol` (held for #2887) and `K23GrpColR` with the stored value `0`. -/
theorem genK23_segCol_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :
    ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem :=
  fun _ _ hr htx => genK23_segColR k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1)
    (by norm_num) (k23N2_colInv e σ₀ hgc) hrest hr htx

/-- CANDIDATE (round 31). **The `N = 2` CTA 0 rosters with `K23SegCol` discharged**: what remains
are `K23RestCol` (held for #2887) and `K23GrpColR` with the stored value `0`. -/
theorem genK23_cta0_rosters_N2R (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2G e σ₀ (genK23_segCol_N2 e σ₀ hrest hgc) hgc run


/-! ## Round 31: the stored values of the column groups (the data clause) -/

/-- Round 31. Every global `num_tokens_*` cell holds the int32 zero. -/
def K23NTZ (m : DistState) : Prop := ∀ q, ¬ NotNT q → m.cell q = k23Zero

theorem k23NTZ_read {m : DistState} (h : K23NTZ m) {n : String}
    (hn : n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert") (r o : Nat) :
    (m.cell ⟨.global r, ⟨n⟩, o⟩).readAs .int = some 0 := by
  rw [h _ (by rintro (h' | h'); exact h' r rfl; rcases hn with rfl | rfl <;> simp [k23NT] at h')]
  simp [k23Zero]

/-- Round 31. **The data clause**: if the walked entry writes a column-region cell `q`, then at
every memory satisfying `G` whose `num_tokens_*` cells are zero, the group the cursor emits is a
store of the int32 zero into `q`. -/
def K23DataQ {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) : Trace → P → Prop
  | [], _ => True
  | y :: _, pc => ∀ q ∈ y.2.writeCells, ¬ NotCol q → ∀ σ, G σ → K23NTZ σ → ∀ e k,
      (l.program a).next pc σ = .emitGroup e [] k → e.data = .store k23Zero ∧ ∃ m, e.event = .access .store q m

theorem k23DataQ_nocol {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {y : Agent × Event}
    {tr : Trace} {pc : P} (h : ∀ q ∈ y.2.writeCells, NotCol q) : K23DataQ l a G (y :: tr) pc :=
  fun q hq hc => absurd (h q hq) hc

theorem k23DataQ_stop {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {tr : Trace} {pc : P}
    (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) : K23DataQ l a G tr pc := by
  cases tr with
  | nil => trivial
  | cons y tr => intro q _ _ σ hG _ e k hn; rw [hf σ hG] at hn; cases hn

/-- Round 31. The cursor clause with the data clause. -/
def K23PQ (l : Dist.Launch (Except String Cursor)) (N E A r tx : Nat) (G : DistState → Prop) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  K23PosQ l N E A r tx w pc ∧ K23DataQ l (genAgent r 0 tx) G w pc

theorem UWalkQ.stopPQ {l : Dist.Launch (Except String Cursor)} {N E A r tx : Nat} {G : DistState → Prop}
    {tr : Trace} {pc : Except String Cursor} (hq : K23PosQ l N E A r tx tr pc)
    (hf : ∀ σ, G σ → (l.program (genAgent r 0 tx)).next pc σ = .finish) :
    UWalkQ l (genAgent r 0 tx) G (K23PQ l N E A r tx G) pc tr :=
  .stop ⟨hq, k23DataQ_stop hf⟩ hf

macro "k23d" : tactic => `(tactic| (
    apply k23DataQ_nocol
    intro q hq
    simp [Event.writeCells, BlocksCut.half, SyncCut.half, ld72Ev, BlocksCut.counter, SyncCut.phaseObject,
      BlocksCut.wordRelease] at hq
    try (subst hq; exact .inr (by simp [k23ColRegions, BlocksCut.wordOn, view]))))

macro "k23z" : tactic => `(tactic| first | rfl | simp [k23Zero] | decide)

theorem genK23_uwalk_itersGQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1
        (k23NTZ_read hZ (.inr rfl) _ _) (by decide)] at hn
      cases hn; simp [st68Tr, Event.writeCells] at hq; subst hq; exact ⟨by k23z, _, rfl⟩⟩
      (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersGQD plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlGQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons ⟨by k23q, fun q hq _ σ'' hG hZ e k hn => by
      rw [genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' (k23NTZ_read hZ (.inl rfl) _ _)] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq; exact ⟨by k23z, _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
        (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ (k23NTZ_read hZ (.inr rfl) _ _) (by decide)] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq; exact ⟨by k23z, _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersGQD plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_geGQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk99QD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact UWalkQ.stopPQ (by k23q) fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact UWalkQ.stopPQ (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact UWalkQ.stopPQ (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

theorem genK23_uwalk87GQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons ⟨k23PosQ_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5QD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact UWalkQ.stopPQ (by k23q) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87GQD plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99QD plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0]))

theorem genK23_uwalk5QD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx (K23G4 N E A r tx)) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact UWalkQ.stopPQ (by k23q) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlGQD plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5QD plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geGQD plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87GQD plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99QD plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0]))

/-- Round 31. **The walk with the cursor and data clauses** (`K23WalkQ` with `K23PQ`). -/
def K23WalkQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T r tx : Nat)
    (z : Agent × Event) : Prop :=
  ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx (K23G4 N E A r tx)) pc (k23Own5 N E r tx ++ [z])

/-- CANDIDATE (round 31). **`K23WalkQD` holds**: the round 30 walk with the data clause at every
cursor; the three column stores (`DD:66`, the first and the later `DD:68`) store the int32
truncation of a `num_tokens_*` cell read in the same segment (`genK23_dd66_next`,
`genK23_cta0_dd67_st`, `genK23_dd68_next_cell`), which is zero when those cells are. -/
theorem genK23_walkQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) : K23WalkQD plan env σ₀ N E C A T r tx z0 := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  exact fun pc hs => genK23_uwalk5QD plan env σ₀ hS hP hr htx hNE pc hs z0


/-! ## Round 31: the run invariant with the data clause, from int32-zero inputs -/

theorem psum_zeroN {f : Nat → Int} {N : Nat} (h : ∀ j < N, f j = 0) : ∀ k ≤ N, psum f k = 0
  | 0, _ => rfl
  | k + 1, hk => by
    simp only [psum]; rw [psum_zeroN h k (by omega), h k (by omega)]; simp

/-- CANDIDATE (round 31). **`K23G4` from int32-zero columns and `num_tokens_*` cells**, for every
CTA 0 thread, when `0 < A < 2^31`. -/
theorem k23G4_of_colZ {N E A : Nat} (hA : 0 < A) (hA2 : A < 2^31) {m : DistState} (hC : K23ColZ N E m)
    (hT : K23NTZ m) : ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx m := by
  intro r tx hr htx
  have hcol : ∀ q, K23Col N E r tx q → (m.cell q).readAs .int = some (((m.cell q).readAs .int).getD 0) ∧
      nw (((m.cell q).readAs .int).getD 0) = 0 := fun q hq => by
    obtain ⟨v, hv, hn⟩ := hC r tx q hr htx hq
    rw [hv]; exact ⟨rfl, hn⟩
  refine ⟨fun _ => ⟨⟨0, k23NTZ_read hT (.inl rfl) _ _⟩, fun v _ => ⟨0, k23NTZ_read hT (.inr rfl) _ _, by decide⟩⟩, ?_, ?_⟩
  · intro hlt
    refine ⟨fun j => ((m.cell (prbAddr N r tx j)).readAs .int).getD 0,
      fun j hj => (hcol _ (.inl ⟨hlt, j, hj, rfl⟩)).1, fun k hk => ?_⟩
    rw [psum_zeroN (fun j hj => (hcol _ (.inl ⟨hlt, j, hj, rfl⟩)).2) k hk]; simp [In32]
  · intro hlt
    have hz := psum_zeroN (fun j hj => (hcol _ (.inr ⟨hlt, j, hj, rfl⟩)).2)
    refine ⟨fun j => ((m.cell (pebAddr N E r tx j)).readAs .int).getD 0,
      fun j hj => (hcol _ (.inr ⟨hlt, j, hj, rfl⟩)).1, fun k hk => ?_, hA, ?_, ?_⟩
    · rw [hz k hk]; simp [In32]
    · rw [hz N le_rfl]; omega
    · rw [hz N le_rfl, zero_add, Int.fdiv_eq_ediv_of_nonneg _ (by omega : (0 : Int) ≤ A),
        Int.ediv_eq_zero_of_lt (by omega) (by omega)]
      simp [In32]

/-- CANDIDATE (round 31). **The `DD:73`–`DD:86` segment keeps the columns int32 zero**: the
`DD:74` prefix sums of int32 zeros are zero (`genK23_seg75_val`). -/
theorem k23ColZ_seg75 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) {p : Cursor}
    (harr : K23ArrHyp N E A r tx p) {m m' : DistState} (hm : K23ColZ N E m) (hG : K23G4 N E A r tx m)
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run m = some m')
    (hfr : ∀ r' tx' q, r' < N → tx' < 128 → K23Col N E r' tx' q → (∀ j < N, q ≠ prbAddr N r tx j) →
      m'.cell q = m.cell q) : K23ColZ N E m' := by
  obtain ⟨z, hz, hs⟩ := hG.2.1 hlt
  have hzz : ∀ j < N, nw (z j) = 0 := fun j hj => by
    obtain ⟨v, hv, hn⟩ := hm r tx _ hr htx (.inl ⟨hlt, j, hj, rfl⟩)
    rw [hz j hj] at hv; cases hv; exact hn
  have hinv := genK23_seg75_val plan env σ₀ hr htx hlt hN harr hz hs hG.2 hrun
  intro r' tx' q hr' htx' hc
  by_cases hq : ∃ j < N, q = prbAddr N r tx j
  · obtain ⟨j, hj, rfl⟩ := hq
    obtain ⟨v, hv, ev⟩ := hinv j hj
    refine ⟨v, hv, ?_⟩
    rw [ev, if_pos (by omega)]
    exact psum_zeroN hzz (j + 1) (by omega)
  · push Not at hq
    rw [hfr r' tx' q hr' htx' hc hq]; exact hm r' tx' q hr' htx' hc

/-- Round 31. **No reachable group of a CTA `bx ≥ 1` writes a column cell** (named; held for
#2887). The group half of the CTAs `bx ≥ 1`, beside `K23RestCol` for their segments. -/
def K23RestColG (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx h t k, 1 ≤ bx → PCReach l (genAgent r bx tx) (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, NotCol q

/-- Round 31. The invariant of the run induction with the data clause: int32-zero columns; for
every CTA 0 thread the two link invariants with `K23PQ`; and every group a CTA 0 thread waits to
fire stores the int32 zero into each column-region cell it writes. -/
def K23RunJD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (c : Config (Except String Cursor)) : Prop :=
  K23ColZ N E c.mem ∧
  (∀ r tx, r < N → tx < 128 → ∀ i < 2,
    LinkInvQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx (K23G4 N E A r tx)) (k23Own5 N E r tx ++ [k23Z r tx i]) c) ∧
  ∀ r tx h t k, r < N → tx < 128 → c.pc (genAgent r 0 tx) = some (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, ¬ NotCol q → x.data = .store k23Zero ∧ ∃ m, x.event = .access .store q m

/-- CANDIDATE (round 31). **One step of the run induction with the data clause.** -/
theorem genK23_runJD_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hA : 0 < A) {σ : DistState} (hZ : K23NTZ σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hJ : K23RunJD plan env σ₀ N E C A T s) : K23RunJD plan env σ₀ N E C A T t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  obtain ⟨hIs, hL, hD⟩ := hJ
  have hNT : K23NTZ s.mem := fun q hq => (genK23_nt_frameS plan env σ₀ hN r0 hq).trans (hZ q hq)
  have hG : ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx s.mem :=
    k23G4_of_colZ hA hS.2.2.2.2.1 hIs hNT
  have hR := run_reach r0
  refine ⟨?_, fun r tx hr htx i hi =>
    (hL r tx hr htx i hi).step (genK23_threads plan env σ₀ N E C A T) (hG r tx hr htx) st, ?_⟩
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      change K23ColZ N E mem
      by_cases hB : ∃ r tx q, r < N ∧ tx < 128 ∧ K23Col N E r tx q ∧
          q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
      · obtain ⟨r, tx, q, hr, htx, hc, hq⟩ := hB
        have hreach := hR.1 a _ atPC
        obtain ⟨pc0, hs⟩ := pcReach_started hreach
        obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
        cases pc with
        | error e =>
          rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
          simp [Unroll.program] at hq
        | ok p =>
          have hb : bx = 0 := by
            by_contra hb
            exact k23Col_not_notCol hc (hrest r' bx tx' (.ok p) (by omega) hreach s.mem q hq)
          subst hb
          obtain ⟨e1, e2, hlt, -, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hq hc
          subst e1 e2
          obtain ⟨y, rest, w⟩ := k23_link_ready (by simp [k23Z, ld72Ev]) (hL r' tx' hr' htx' 0 (by norm_num))
            (hL r' tx' hr' htx' 1 (by norm_num)) atPC
          rcases w.head.1 hreach with hno | ⟨-, p', e, harr⟩
          · exact absurd (hno s.mem q hq) (k23Col_not_notCol hc)
          cases e
          refine k23ColZ_seg75 plan env σ₀ hr' htx' hlt (by have := hS.2.1; omega) harr hIs (hG r' tx' hr' htx') success
            fun r'' tx'' q' _ _ hc' hne => ?_
          by_cases hw : q' ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' 0 tx')).segment (.ok p)).writes s.mem
          · obtain ⟨e1', e2', -, ⟨j, hj, ej⟩, -⟩ :=
              genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hw hc'
            exact (hne j hj (by rw [ej, ← e1', ← e2'])).elim
          · exact (genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success q' hw
      · push Not at hB
        intro r tx q hr htx hc
        rw [(genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q (hB r tx q hr htx hc)]
        exact hIs r tx q hr htx hc
    | @fire b h tl k final values atPC owned events =>
      change K23ColZ N E final.mem
      intro r tx q hr htx hc
      obtain ⟨pc0, hs⟩ := pcReach_started (hR.1 _ _ atPC)
      obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
      by_cases hb : bx = 0
      · subst hb
        rcases k23_fireGroup_col (sv := fun _ => k23Zero) events (fun x hx hw =>
            let d := hD r' tx' h tl k hr' htx' atPC x hx q hw (k23Col_not_notCol hc); ⟨d.2, d.1⟩) with e | e
        · rw [e]; exact hIs r tx q hr htx hc
        · rw [e]; exact ⟨0, by simp [k23Zero], rfl⟩
      · rw [events.cell_frame (fun x hx hw =>
          k23Col_not_notCol hc (hrestG r' bx tx' h tl k (by omega) (hR.1 _ _ atPC) x hx q hw))]
        exact hIs r tx q hr htx hc
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      intro r tx h' t' k hr htx hpc
      by_cases ea : genAgent r 0 tx = a
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc
        obtain ⟨y, rest, w⟩ := k23_link_ready (by simp [k23Z, ld72Ev]) (hL r tx hr htx 0 (by norm_num))
          (hL r tx hr htx 1 (by norm_num)) atPC
        cases w with
        | cons hq _ hh _ =>
          obtain ⟨e, k0, hn, -, hy⟩ := hh s.mem (hG r tx hr htx)
          rw [hn] at hpc
          cases hpc
          intro x hx q hw hc
          rcases List.mem_singleton.1 hx with rfl
          exact hq.2 q (by rw [← hy]; exact hw) hc s.mem (hG r tx hr htx) hNT _ _ hn
        | stop _ hf =>
          rw [hf s.mem (hG r tx hr htx)] at hpc; cases hpc
      · change Function.update s.pc a _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k hr htx hpc
    | @fire b h tl k final values atPC owned events =>
      intro r tx h' t' k' hr htx hpc
      by_cases ea : genAgent r 0 tx = b
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc; cases hpc
      · change Function.update s.pc b _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k' hr htx hpc
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 31). **The run invariant from int32-zero inputs** (the `hG` ↔ `K23SegCol`
circle broken for CTA 0): from a memory whose `num_tokens_*` and column cells are int32 zeros,
every run keeps the columns int32 zero, carries the link invariants with the cursor and data
clauses, and every waiting CTA 0 group stores zeros into column cells. The CTAs `bx ≥ 1` are the
named held premises `K23RestCol` (segments) and `K23RestColG` (groups), for #2887. -/
theorem genK23_runInvD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23RunJD plan env σ₀ N E C A T c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23RunJD plan env σ₀ N E C A T s → K23RunJD plan env σ₀ N E C A T f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (genK23_runJD_step plan env σ₀ hS hA hZ hrest hrestG r0 st h0)
  intro sched c run
  refine H run [] (.nil _) ⟨hC, fun r tx hr htx i _ =>
    LinkInvQ.init σ (fun pc hs => genK23_walkQD plan env σ₀ hS hP hr htx hNE _ pc hs), ?_⟩
  intro r tx h t k _ _ hpc
  simp [Launch.initial] at hpc

/-- CANDIDATE (round 31). **`K23G4` along every run from int32-zero inputs** (`hG`). -/
theorem genK23_hG_zero (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem :=
  fun r tx hr htx sched c run => k23G4_of_colZ hA hS.2.2.2.2.1
    (genK23_runInvD plan env σ₀ hS hP hNE hA hZ hC hrest hrestG sched c run).1
    (fun q hq => (genK23_nt_frameS plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) run hq).trans (hZ q hq))
    r tx hr htx

/-- CANDIDATE (round 31). **`K23GrpColR` from int32-zero inputs**, with the stored value `0`:
CTA 0 groups by the data clause, the CTAs `bx ≥ 1` by `K23RestColG` (held for #2887). -/
theorem genK23_grpColR_zero (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) (r tx : Nat) :
    K23GrpColR N E r tx (fun _ => k23Zero) (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run a h t k hpc x hx q hw hc
  obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach run).1 _ _ hpc)
  obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
  by_cases hb : bx = 0
  · subst hb
    obtain ⟨d1, d2⟩ := (genK23_runInvD plan env σ₀ hS hP hNE hA hZ hC hrest hrestG sched c run).2.2
      r' tx' h t k hr' htx' hpc x hx q hw (k23Col_not_notCol hc)
    exact ⟨d2, d1⟩
  · exact absurd (hrestG r' bx tx' h t k (by omega) ((run_reach run).1 _ _ hpc) x hx q hw) (k23Col_not_notCol hc)

/-- CANDIDATE (round 31). **`K23SegCol` from int32-zero inputs** (`genK23_segColQ` with `hG`). -/
theorem genK23_segCol_zero (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segColQ plan env σ₀ hS hP hNE (genK23_hG_zero plan env σ₀ hS hP hNE hA hZ hC hrest hrestG r tx hr htx) hrest

theorem k23N2_zeroIn : K23NTZ zeroMem ∧ K23ColZ 2 2 zeroMem :=
  ⟨fun _ _ => rfl, fun _ _ q _ _ _ => ⟨0, by simp [zeroMem], rfl⟩⟩

/-- CANDIDATE (round 31). **(1)–(2) at the `N = 2` witness**: from `zeroMem`, `K23G4` holds along
every run (not vacuous) and `K23SegCol` and `K23GrpColR` hold, with only the CTAs `bx ≥ 1` left as
the named held premises `K23RestCol` and `K23RestColG` (#2887). -/
theorem genK23_N2_runInv (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    (∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c → K23G4 2 2 1 r tx c.mem) ∧
    (∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) ∧
    (∀ r tx, K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :=
  have hS : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]
  ⟨genK23_hG_zero _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) (by norm_num) k23N2_zeroIn.1 k23N2_zeroIn.2 hrest hrestG,
   fun _ _ hr htx => genK23_segCol_zero _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) (by norm_num)
     k23N2_zeroIn.1 k23N2_zeroIn.2 hrest hrestG hr htx,
   genK23_grpColR_zero _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) (by norm_num) k23N2_zeroIn.1 k23N2_zeroIn.2 hrest hrestG⟩

/-- CANDIDATE (round 31). **The `N = 2` CTA 0 rosters with only the CTAs `bx ≥ 1` held**
(`genK23_cta0_rosters5YP_init_N2G` with `K23SegCol` and `K23GrpColR` discharged). -/
theorem genK23_cta0_rosters_N2D (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2G e σ₀ (genK23_N2_runInv e σ₀ hrest hrestG).2.1
    (fun r tx _ _ => (genK23_N2_runInv e σ₀ hrest hrestG).2.2 r tx) run


#axiomsClean fold80F
#axiomsClean expert80_runF
#axiomsClean prefix73_runV
#axiomsClean seg_flat
#axiomsClean genK23_seg75_val
#axiomsClean LinkInvQ.init
#axiomsClean k23_link_ready
#axiomsClean genK23_runJ_step
#axiomsClean genK23_runInv
#axiomsClean genK23_hG_of
#axiomsClean genK23_segColR
#axiomsClean psum2_zero
#axiomsClean k23N2_colInv
#axiomsClean genK23_hG_N2
#axiomsClean genK23_segCol_N2
#axiomsClean genK23_cta0_rosters_N2R
#axiomsClean k23NTZ_read
#axiomsClean k23DataQ_nocol
#axiomsClean k23DataQ_stop
#axiomsClean UWalkQ.stopPQ
#axiomsClean genK23_uwalk_itersGQD
#axiomsClean genK23_uwalk_lt_tlGQD
#axiomsClean genK23_uwalk_geGQD
#axiomsClean genK23_uwalk99QD
#axiomsClean genK23_uwalk87GQD
#axiomsClean genK23_uwalk71_lt5QD
#axiomsClean genK23_uwalk5QD
#axiomsClean genK23_walkQD
#axiomsClean psum_zeroN
#axiomsClean k23G4_of_colZ
#axiomsClean k23ColZ_seg75
#axiomsClean genK23_runJD_step
#axiomsClean genK23_runInvD
#axiomsClean genK23_hG_zero
#axiomsClean genK23_grpColR_zero
#axiomsClean genK23_segCol_zero
#axiomsClean k23N2_zeroIn
#axiomsClean genK23_N2_runInv
#axiomsClean genK23_cta0_rosters_N2D
#print axioms fold80F
#print axioms expert80_runF
#print axioms prefix73_runV
#print axioms seg_flat
#print axioms genK23_seg75_val
#print axioms LinkInvQ.init
#print axioms k23_link_ready
#print axioms genK23_runJ_step
#print axioms genK23_runInv
#print axioms genK23_hG_of
#print axioms genK23_segColR
#print axioms psum2_zero
#print axioms k23N2_colInv
#print axioms genK23_hG_N2
#print axioms genK23_segCol_N2
#print axioms genK23_cta0_rosters_N2R
#print axioms k23NTZ_read
#print axioms k23DataQ_nocol
#print axioms k23DataQ_stop
#print axioms UWalkQ.stopPQ
#print axioms genK23_uwalk_itersGQD
#print axioms genK23_uwalk_lt_tlGQD
#print axioms genK23_uwalk_geGQD
#print axioms genK23_uwalk99QD
#print axioms genK23_uwalk87GQD
#print axioms genK23_uwalk71_lt5QD
#print axioms genK23_uwalk5QD
#print axioms genK23_walkQD
#print axioms psum_zeroN
#print axioms k23G4_of_colZ
#print axioms k23ColZ_seg75
#print axioms genK23_runJD_step
#print axioms genK23_runInvD
#print axioms genK23_hG_zero
#print axioms genK23_grpColR_zero
#print axioms genK23_segCol_zero
#print axioms k23N2_zeroIn
#print axioms genK23_N2_runInv
#print axioms genK23_cta0_rosters_N2D


/-- CANDIDATE (round 31). **`hSeg` at the `N = 2` witness**, with only the CTAs `bx ≥ 1` held
(`k23SegPre_of_G4` on `genK23_N2_runInv`). -/
theorem genK23_hSeg_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 2 2 r tx → K23SegPre 2 2 1 r tx y c.mem :=
  fun r tx hr htx sched c run _ _ y _ =>
    k23SegPre_of_G4 ((genK23_N2_runInv e σ₀ hrest hrestG).1 r tx hr htx sched c run) y

/-- CANDIDATE (round 31). **`h107` at the `N = 2` witness**, with only the CTAs `bx ≥ 1` held. -/
theorem genK23_h107_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 2 2 r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 2 2 r tx →
      K23SumsInt 2 2 1 r tx c.mem :=
  fun r tx hr htx sched c run _ _ _ _ => ((genK23_N2_runInv e σ₀ hrest hrestG).1 r tx hr htx sched c run).2

#axiomsClean genK23_hSeg_N2
#axiomsClean genK23_h107_N2
#print axioms genK23_hSeg_N2
#print axioms genK23_h107_N2


/-! ## Round 32: the run invariant for general int32 inputs -/

/-- Round 32. **The `num_tokens_*` cell a column store reads for `q`**: `DD:66` of rank `j`,
thread `t` stores `num_tokens_per_rank[t]` of rank `j` into `per_rank_buffer[j, t]` of rank `t`;
`DD:68` of rank `j`, thread `t`, iteration `v` stores `num_tokens_per_expert[t * (E / N) + v]` of
rank `j` into `per_expert_buffer[j, v]` of rank `t`. -/
def k23SrcAddr (N E : Nat) (q : Addr) : Addr :=
  match q.space with
  | .global t =>
    if q.region = ⟨"per_rank_buffer"⟩ then ⟨.global (q.offset / N), ⟨"num_tokens_per_rank"⟩, t⟩
    else ⟨.global (q.offset / (E / N)), ⟨"num_tokens_per_expert"⟩, t * (E / N) + q.offset % (E / N)⟩
  | _ => q

/-- Round 32. **The stored value of a column cell `q`** for the input `σ`: the int32 truncation of
the `num_tokens_*` cell its store reads (`k23SrcAddr`). -/
def k23SV (N E : Nat) (σ : DistState) (q : Addr) : VeriTile.Triton.MemCell :=
  .of .int (nw (((σ.cell (k23SrcAddr N E q)).readAs .int).getD 0))

/-- Round 32. The `num_tokens_*` cells of `σ` are those of the input `σI`. -/
def K23NTEq (σI σ : DistState) : Prop := ∀ q, ¬ NotNT q → σ.cell q = σI.cell q

theorem k23SV_prb {N E : Nat} {σI σ : DistState} (hZ : K23NTEq σI σ) {r tx : Nat} (htx : tx < N) {z : Int}
    (hz : (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) :
    k23SV N E σI ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ = .of .int (Int32.ofInt z).toInt := by
  have e : (r * N + tx) / N = r := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega : 0 < N), Nat.div_eq_of_lt htx, zero_add]
  have hn : ¬ NotNT ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩ := by
    rintro (h | h)
    · exact h r rfl
    · simp [k23NT] at h
  simp only [k23SV, k23SrcAddr, e, ↓reduceIte]
  rw [← hZ _ hn, hz]; rfl

theorem k23SV_peb {N E : Nat} {σI σ : DistState} (hZ : K23NTEq σI σ) {r tx v : Nat} (hv : v < E / N) {z : Int}
    (hz : (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z) :
    k23SV N E σI ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩ = .of .int (Int32.ofInt z).toInt := by
  have e : (r * (E / N) + v) / (E / N) = r := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega : 0 < E / N), Nat.div_eq_of_lt hv, zero_add]
  have hn : ¬ NotNT ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩ := by
    rintro (h | h)
    · exact h r rfl
    · simp [k23NT] at h
  have hne : (⟨"per_expert_buffer"⟩ : VeriTile.Triton.RegionName) ≠ ⟨"per_rank_buffer"⟩ := by simp
  simp only [k23SV, k23SrcAddr, e, mod_row hv, hne, ↓reduceIte]
  rw [← hZ _ hn, hz]; rfl

/-- Round 32. **The data clause for general inputs**: if the walked entry writes a column-region
cell `q`, then at every memory satisfying `G` whose `num_tokens_*` cells are those of `σI`, the
group the cursor emits is a store of the stored value `k23SV N E σI q` into `q`. -/
def K23DataV {P : Type} (l : Launch P) (a : Agent) (N E : Nat) (σI : DistState) (G : DistState → Prop) :
    Trace → P → Prop
  | [], _ => True
  | y :: _, pc => ∀ q ∈ y.2.writeCells, ¬ NotCol q → ∀ σ, G σ → K23NTEq σI σ → ∀ e k,
      (l.program a).next pc σ = .emitGroup e [] k →
        e.data = .store (k23SV N E σI q) ∧ ∃ m, e.event = .access .store q m

theorem k23DataV_nocol {P : Type} {l : Launch P} {a : Agent} {N E : Nat} {σI : DistState} {G : DistState → Prop}
    {y : Agent × Event} {tr : Trace} {pc : P} (h : ∀ q ∈ y.2.writeCells, NotCol q) :
    K23DataV l a N E σI G (y :: tr) pc :=
  fun q hq hc => absurd (h q hq) hc

theorem k23DataV_stop {P : Type} {l : Launch P} {a : Agent} {N E : Nat} {σI : DistState} {G : DistState → Prop}
    {tr : Trace} {pc : P} (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) : K23DataV l a N E σI G tr pc := by
  cases tr with
  | nil => trivial
  | cons y tr => intro q _ _ σ hG _ e k hn; rw [hf σ hG] at hn; cases hn

/-- Round 32. The cursor clause with the data clause for general inputs. -/
def K23PV (l : Dist.Launch (Except String Cursor)) (N E A r tx : Nat) (σI : DistState) (G : DistState → Prop)
    (w : Trace) (pc : Except String Cursor) : Prop :=
  K23PosQ l N E A r tx w pc ∧ K23DataV l (genAgent r 0 tx) N E σI G w pc

theorem UWalkQ.stopPV {l : Dist.Launch (Except String Cursor)} {N E A r tx : Nat} {σI : DistState}
    {G : DistState → Prop} {tr : Trace} {pc : Except String Cursor} (hq : K23PosQ l N E A r tx tr pc)
    (hf : ∀ σ, G σ → (l.program (genAgent r 0 tx)).next pc σ = .finish) :
    UWalkQ l (genAgent r 0 tx) G (K23PV l N E A r tx σI G) pc tr :=
  .stop ⟨hq, k23DataV_stop hf⟩ hf

macro "k23dv" : tactic => `(tactic| (
    apply k23DataV_nocol
    intro q hq
    simp [Event.writeCells, BlocksCut.half, SyncCut.half, ld72Ev, BlocksCut.counter, SyncCut.phaseObject,
      BlocksCut.wordRelease] at hq
    try (subst hq; exact .inr (by simp [k23ColRegions, BlocksCut.wordOn, view]))))

theorem genK23_uwalk_itersGQV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      obtain ⟨z, hz, hwz⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hwz] at hn
      cases hn; simp [st68Tr, Event.writeCells] at hq; subst hq; exact ⟨by rw [k23SV_peb hZ hv' hz], _, rfl⟩⟩
      (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersGQV plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlGQV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons ⟨by k23q, fun q hq _ σ'' hG hZ e k hn => by
      obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
      rw [genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq; exact ⟨by rw [k23SV_prb hZ hlt hz], _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      obtain ⟨z, hz, hwz⟩ := h0 σ₁ hG
      rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
        (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hwz] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq
      exact ⟨by rw [k23SV_peb (v := 0) hZ hk0 (by simpa using hz)], _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersGQV plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_geGQV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk99QV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact UWalkQ.stopPV (by k23q) fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact UWalkQ.stopPV (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact UWalkQ.stopPV (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

theorem genK23_uwalk87GQV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons ⟨k23PosQ_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5QV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact UWalkQ.stopPV (by k23q) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87GQV plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99QV plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0]))

theorem genK23_uwalk5QV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI (K23G4 N E A r tx)) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact UWalkQ.stopPV (by k23q) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlGQV plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5QV plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geGQV plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87GQV plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99QV plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0]))

/-- Round 32. **The walk with the cursor and data clauses for general inputs** (`K23WalkQD` with
`K23PV`). -/
def K23WalkQV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T r tx : Nat)
    (σI : DistState) (z : Agent × Event) : Prop :=
  ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI (K23G4 N E A r tx)) pc (k23Own5 N E r tx ++ [z])

/-- CANDIDATE (round 32). **`K23WalkQV` holds**: the round 30 walk with the data clause at every
cursor; the three column stores (`DD:66`, the first and the later `DD:68`) store the int32
truncation of a `num_tokens_*` cell read in the same segment (`genK23_dd66_next`,
`genK23_cta0_dd67_st`, `genK23_dd68_next_cell`), which is the stored value `k23SV` of the input
`σI` when the `num_tokens_*` cells are those of `σI`. -/
theorem genK23_walkQV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) : K23WalkQV plan env σ₀ N E C A T r tx σI z0 := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  exact fun pc hs => genK23_uwalk5QV plan env σ₀ hS hP hr htx hNE pc hs z0




/-! ## Round 32: the column invariant for general inputs -/

/-- Round 32. A column cell content is the input content or the stored value. -/
def K23Ok0 (N E : Nat) (σI : DistState) (q : Addr) (c : VeriTile.Triton.MemCell) : Prop :=
  c = σI.cell q ∨ c = k23SV N E σI q

/-- Round 32. **Before the thread's `DD:75` rewrite**: every column cell of `(r, tx)` holds its
input content or its stored value. -/
def K23ColPre (N E r tx : Nat) (σI m : DistState) : Prop :=
  ∀ q, K23Col N E r tx q → K23Ok0 N E σI q (m.cell q)

/-- Round 32. **After the thread's `DD:75` rewrite**: `tx < N`; the `per_expert_buffer` column
holds input contents or stored values; and for a mix `x` of input and stored values (with int32
prefix sums), each `per_rank_buffer` cell holds the `DD:74` prefix sum of `x` or a stored value. -/
def K23ColPost (N E r tx : Nat) (σI m : DistState) : Prop :=
  tx < N ∧ (∀ q, K23Col N E r tx q → (∀ j < N, q ≠ prbAddr N r tx j) → K23Ok0 N E σI q (m.cell q)) ∧
  ∃ x : Nat → Int, (∀ j < N, ∃ c, K23Ok0 N E σI (prbAddr N r tx j) c ∧ c.readAs .int = some (x j)) ∧
    (∀ k ≤ N, In32 (psum (fun j => nw (x j)) k)) ∧
    ∀ j < N, K23Ok0 N E σI (prbAddr N r tx j) (m.cell (prbAddr N r tx j)) ∨
      ∃ v, (m.cell (prbAddr N r tx j)).readAs .int = some v ∧ nw v = psum (fun j => nw (x j)) (j + 1)

/-- Round 32. The column clause of the run invariant: before the rewrite, or after it (and the
thread has run its own `DD:73`–`DD:86` segment, `¬ K23Pre87`). -/
def K23ColV (N E r tx : Nat) (σI : DistState) (c : Config (Except String Cursor)) : Prop :=
  K23ColPre N E r tx σI c.mem ∨
    (¬ K23Pre87 N E r tx c.trace (c.pc (genAgent r 0 tx)) ∧ K23ColPost N E r tx σI c.mem)

/-- Round 32. **The input premise of the general run invariant** (named): every memory whose
column `(r, tx)` is before or after the rewrite in the sense above satisfies `K23SumsInt`. It is a
premise on the input `σI` only (`k23MixV_of_range` derives it from the int32 range). -/
def K23MixV (N E A : Nat) (σI : DistState) : Prop :=
  ∀ r tx m, r < N → tx < 128 → (K23ColPre N E r tx σI m ∨ K23ColPost N E r tx σI m) →
    K23SumsInt N E A r tx m

theorem k23ColPP_mono {N E r tx : Nat} {σI m m' : DistState}
    (h : ∀ q, K23Col N E r tx q → m'.cell q = m.cell q ∨ m'.cell q = k23SV N E σI q) :
    (K23ColPre N E r tx σI m → K23ColPre N E r tx σI m') ∧
    (K23ColPost N E r tx σI m → K23ColPost N E r tx σI m') := by
  have ok : ∀ q, K23Col N E r tx q → K23Ok0 N E σI q (m.cell q) → K23Ok0 N E σI q (m'.cell q) :=
    fun q hq ho => by rcases h q hq with e | e <;> rw [e]; exacts [ho, .inr rfl]
  refine ⟨fun hp q hq => ok q hq (hp q hq), fun ⟨hlt, ho, x, hx, hs, hc⟩ =>
    ⟨hlt, fun q hq hne => ok q hq (ho q hq hne), x, hx, hs, fun j hj => ?_⟩⟩
  rcases h _ (.inl ⟨hlt, j, hj, rfl⟩) with e | e
  · rw [e]; exact hc j hj
  · exact .inl (.inr e)

/-- Round 32. `K23Pre87` after a step holds before it (the first half of `genK23_col_step`,
with no column premise). -/
theorem k23Pre87_back (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hN : N < int32Limit) {σ : DistState}
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t)
    (ht : K23Pre87 N E r tx t.trace (t.pc (genAgent r 0 tx))) :
    K23Pre87 N E r tx s.trace (s.pc (genAgent r 0 tx)) := by
  have hR := run_reach r0
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    change K23Pre87 N E r tx (Machine.trace ⟨mem, _, s.pending⟩) _ at ht
    rw [htr _ _ rfl] at ht
    rcases ht with h1 | ⟨h1, h2⟩
    · exact .inl h1
    · refine .inr ⟨h1, fun h t' k e => ?_⟩
      by_cases ea : a = genAgent r 0 tx
      · subst ea; rw [atPC] at e; cases e
      · refine h2 h t' k ?_
        simp only [Function.update_of_ne (Ne.symm ea)]; exact e
  | @fire b h tl k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    obtain ⟨pc0, hs⟩ := pcReach_started (hR.1 _ _ atPC)
    obtain ⟨cc, g, t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _ (by rw [hs]; rfl)
    have hact : ∀ x ∈ h :: tl, x.actor = .thread cc g t'' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    change K23Pre87 N E r tx (Machine.trace final) _ at ht
    rw [htr] at ht
    unfold K23Pre87 at ht
    rw [ownOf_append] at ht
    by_cases ea : Agent.thread cc g t'' = genAgent r 0 tx
    · apply Or.inl
      have hnew : 1 ≤ (ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event))).length := by
        simp [ownOf, hact h (by simp), ea]
      rcases ht with h1 | ⟨h1, -⟩ <;> simp only [List.length_append] at h1 <;> omega
    · have hnew : ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
        simp only [ownOf, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, ea]
      rw [hnew, List.append_nil] at ht
      rcases ht with h1 | ⟨h1, h2⟩
      · exact .inl h1
      · refine .inr ⟨h1, fun h' t' k' e => h2 h' t' k' ?_⟩
        simp only [Function.update_of_ne (Ne.symm ea)]; exact e
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- Round 32. `k23_link_ready` keeping the walked prefix: the agent's own trace is the part of
the walk before the ready cursor's walk. -/
theorem k23_link_readyD {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {L : Trace} {y₀ y₁ : Agent × Event} (hne : y₀ ≠ y₁) {c : Config P} {pc : P}
    (h0 : LinkInvQ l a G Q (L ++ [y₀]) c) (h1 : LinkInvQ l a G Q (L ++ [y₁]) c)
    (hpc : c.pc a = some (.ready pc)) :
    ∃ y₂ done y rest, L ++ [y₂] = done ++ y :: rest ∧ ownOf a c.trace = done ∧ UWalkQ l a G Q pc (y :: rest) := by
  rcases h0.2.2 with hp0 | ⟨done, y, rest, e1, e2, -, hc⟩
  · rcases h1.2.2 with hp1 | ⟨done, y, rest, e1, e2, -, hc⟩
    · exfalso
      have e := (List.prefix_of_prefix_length_le hp0 hp1 (by simp)).eq_of_length (by simp)
      exact hne (by simpa using e)
    · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
      exact ⟨_, done, y, rest, e1, e2, w⟩
  · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
    exact ⟨_, done, y, rest, e1, e2, w⟩

/-- CANDIDATE (round 32). **`K23G4` from the column clause and the input premises.** -/
theorem k23G4_of_colV {N E A : Nat} {σI m : DistState} (hmix : K23MixV N E A σI)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σI) (hT : K23NTEq σI m)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hC : K23ColPre N E r tx σI m ∨ K23ColPost N E r tx σI m) :
    K23G4 N E A r tx m := by
  have hn : ∀ (n : String) (o : Nat), n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert" →
      m.cell ⟨.global r, ⟨n⟩, o⟩ = σI.cell ⟨.global r, ⟨n⟩, o⟩ := fun n o h =>
    hT _ (by rintro (h' | h'); exact h' r rfl; rcases h with rfl | rfl <;> simp [k23NT] at h')
  refine ⟨fun hlt => ⟨?_, fun v hv => ?_⟩, hmix r tx m hr htx hC⟩
  · obtain ⟨z, hz⟩ := (hin r tx hr htx).1 hlt
    exact ⟨z, by rw [hn _ _ (.inl rfl)]; exact hz⟩
  · obtain ⟨z, hz, hw⟩ := (hin r tx hr htx).2 v hv hlt
    exact ⟨z, by rw [hn _ _ (.inr rfl)]; exact hz, hw⟩

/-- Round 32. **The run invariant for general inputs**: the column clause for every CTA 0
column; for every CTA 0 thread the two link invariants with `K23PV`; and every group a CTA 0
thread waits to fire stores the stored value `k23SV N E σI q` into each column-region cell `q` it
writes. -/
def K23RunJV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (σI : DistState) (c : Config (Except String Cursor)) : Prop :=
  (∀ r tx, r < N → tx < 128 → K23ColV N E r tx σI c) ∧
  (∀ r tx, r < N → tx < 128 → ∀ i < 2,
    LinkInvQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI (K23G4 N E A r tx))
      (k23Own5 N E r tx ++ [k23Z r tx i]) c) ∧
  ∀ r tx h t k, r < N → tx < 128 → c.pc (genAgent r 0 tx) = some (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, ¬ NotCol q →
      x.data = .store (k23SV N E σI q) ∧ ∃ m, x.event = .access .store q m

/-- CANDIDATE (round 32). **One step of the general run invariant.** `K23G4` at the step's start
comes from the column clause and the input premises. A segment that writes a column cell of
`(r, tx)` is thread `tx` of CTA 0 on rank `r` (the CTAs `bx ≥ 1` by `K23RestCol`, held for
#2887) at the cursor after the patched `74` return with `|k23Own3|` own entries, so `K23Pre87`
holds, the column is before its rewrite, and the segment leaves the `DD:74` prefix sums of that
mix (`genK23_seg75_val`), after which the thread waits at the `DD:87` arrival (`¬ K23Pre87`).
Group fires store stored values (the data clause; the CTAs `bx ≥ 1` by `K23RestColG`). -/
theorem genK23_runJV_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σ : DistState} (hmix : K23MixV N E A σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hJ : K23RunJV plan env σ₀ N E C A T σ s) : K23RunJV plan env σ₀ N E C A T σ t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  obtain ⟨hIs, hL, hD⟩ := hJ
  have hNT : K23NTEq σ s.mem := fun q hq => genK23_nt_frameS plan env σ₀ hN r0 hq
  have hG : ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx s.mem := fun r tx hr htx =>
    k23G4_of_colV hmix hin hNT hr htx ((hIs r tx hr htx).imp id (fun h => h.2))
  have hR := run_reach r0
  have hback : ∀ r tx, ¬ K23Pre87 N E r tx s.trace (s.pc (genAgent r 0 tx)) →
      ¬ K23Pre87 N E r tx t.trace (t.pc (genAgent r 0 tx)) :=
    fun r tx h h' => h (k23Pre87_back plan env σ₀ hN r0 st h')
  have hkeep : ∀ r tx, r < N → tx < 128 →
      (∀ q, K23Col N E r tx q → t.mem.cell q = s.mem.cell q ∨ t.mem.cell q = k23SV N E σ q) →
      K23ColV N E r tx σ t := fun r tx hr htx h =>
    (hIs r tx hr htx).imp (k23ColPP_mono h).1 (fun hp => ⟨hback r tx hp.1, (k23ColPP_mono h).2 hp.2⟩)
  refine ⟨?_, fun r tx hr htx i hi =>
    (hL r tx hr htx i hi).step (genK23_threads plan env σ₀ N E C A T) (hG r tx hr htx) st, ?_⟩
  · intro r tx hr htx
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      by_cases hB : ∃ q, K23Col N E r tx q ∧
          q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
      · obtain ⟨q, hc, hq⟩ := hB
        have hreach := hR.1 a _ atPC
        obtain ⟨pc0, hs⟩ := pcReach_started hreach
        obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
        cases pc with
        | error e =>
          rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
          simp [Unroll.program] at hq
        | ok p =>
          have hb : bx = 0 := by
            by_contra hb
            exact k23Col_not_notCol hc (hrest r' bx tx' (.ok p) (by omega) hreach s.mem q hq)
          subst hb
          obtain ⟨e1, e2, hlt, -, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hq hc
          subst e1 e2
          obtain ⟨y₂, done, y, rest, ed, eo, w⟩ := k23_link_readyD (by simp [k23Z, ld72Ev])
            (hL r' tx' hr' htx' 0 (by norm_num)) (hL r' tx' hr' htx' 1 (by norm_num)) atPC
          rcases w.head.1 hreach with hno | ⟨hlen, p', e, harr⟩
          · exact absurd (hno s.mem q hq) (k23Col_not_notCol hc)
          cases e
          have hown : (ownOf (genAgent r' 0 tx') s.trace).length = (k23Own3 N E r' tx').length := by
            have hl := congrArg List.length ed
            have h87 : (k23Seg87 r' tx').length = 2 := rfl
            rw [eo]
            simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_nil, h87] at hl hlen ⊢
            omega
          have hpre : K23Pre87 N E r' tx' s.trace (s.pc (genAgent r' 0 tx')) :=
            .inr ⟨hown, fun h t k e => by rw [atPC] at e; cases e⟩
          have hcp : K23ColPre N E r' tx' σ s.mem := (hIs r' tx' hr' htx').resolve_right (fun h => h.1 hpre)
          obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := harr
          have hn := genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr' htx' (by have := hS.2.1; omega)
            p h1 h2 h3 h4 h5 h6 h7 s.mem (hG r' tx' hr' htx').2
          have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
              Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
            simp [Machine.trace, List.filterMap_append, ho]
          refine .inr ⟨fun hp => ?_, ?_⟩
          · change K23Pre87 N E r' tx' (Machine.trace ⟨mem, _, s.pending⟩) _ at hp
            rw [htr _ _ rfl] at hp
            rcases hp with hl | ⟨-, h⟩
            · omega
            · refine h ⟨genAgent r' 0 tx', SyncCut.half ⟨r', [0]⟩ 128 2, .noValue⟩ [] (fun _ => .ok (q87 N E C T r' tx' p)) ?_ rfl
              show Function.update s.pc (genAgent r' 0 tx') _ (genAgent r' 0 tx') = _
              rw [Function.update_self, hn]; rfl
          · change K23ColPost N E r' tx' σ mem
            obtain ⟨z, hz, hs⟩ := (hG r' tx' hr' htx').2.1 hlt
            have hinv := genK23_seg75_val plan env σ₀ hr' htx' hlt (by have := hS.2.1; omega)
              ⟨h1, h2, h3, h4, h5, h6, h7⟩ hz hs (hG r' tx' hr' htx').2 success
            have hfr : ∀ q', K23Col N E r' tx' q' → (∀ j < N, q' ≠ prbAddr N r' tx' j) →
                mem.cell q' = s.mem.cell q' := fun q' hc' hne => by
              by_cases hw : q' ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' 0 tx')).segment (.ok p)).writes s.mem
              · obtain ⟨-, -, -, ⟨j, hj, ej⟩, -⟩ :=
                  genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hw hc'
                exact (hne j hj ej).elim
              · exact (genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success q' hw
            refine ⟨hlt, fun q' hc' hne => by rw [hfr q' hc' hne]; exact hcp q' hc', z,
              fun j hj => ⟨_, hcp _ (.inl ⟨hlt, j, hj, rfl⟩), hz j hj⟩, hs, fun j hj => .inr ?_⟩
            obtain ⟨v, hv, ev⟩ := hinv j hj
            exact ⟨v, hv, by rw [ev, if_pos (by omega)]⟩
      · push Not at hB
        exact hkeep r tx hr htx fun q hc => .inl
          ((genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q (hB q hc))
    | @fire b h tl k final values atPC owned events =>
      refine hkeep r tx hr htx fun q hc => ?_
      obtain ⟨pc0, hs⟩ := pcReach_started (hR.1 _ _ atPC)
      obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
      by_cases hb : bx = 0
      · subst hb
        exact k23_fireGroup_col (sv := k23SV N E σ) events (fun x hx hw =>
          let d := hD r' tx' h tl k hr' htx' atPC x hx q hw (k23Col_not_notCol hc); ⟨d.2, d.1⟩)
      · exact .inl (events.cell_frame (fun x hx hw =>
          k23Col_not_notCol hc (hrestG r' bx tx' h tl k (by omega) (hR.1 _ _ atPC) x hx q hw)))
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      intro r tx h' t' k hr htx hpc
      by_cases ea : genAgent r 0 tx = a
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc
        obtain ⟨y, rest, w⟩ := k23_link_ready (by simp [k23Z, ld72Ev]) (hL r tx hr htx 0 (by norm_num))
          (hL r tx hr htx 1 (by norm_num)) atPC
        cases w with
        | cons hq _ hh _ =>
          obtain ⟨e, k0, hn, -, hy⟩ := hh s.mem (hG r tx hr htx)
          rw [hn] at hpc
          cases hpc
          intro x hx q hw hc
          rcases List.mem_singleton.1 hx with rfl
          exact hq.2 q (by rw [← hy]; exact hw) hc s.mem (hG r tx hr htx) hNT _ _ hn
        | stop _ hf =>
          rw [hf s.mem (hG r tx hr htx)] at hpc; cases hpc
      · change Function.update s.pc a _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k hr htx hpc
    | @fire b h tl k final values atPC owned events =>
      intro r tx h' t' k' hr htx hpc
      by_cases ea : genAgent r 0 tx = b
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc; cases hpc
      · change Function.update s.pc b _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k' hr htx hpc
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 32). **The run invariant for general inputs** (the `hG` ↔ `K23SegCol` circle
broken for CTA 0, beyond zero inputs): under the input premises `K23MixV` and `K23NTIn`, every run
from `σ` carries the column clause, the link invariants with the cursor and data clauses, and the
data clause of the waiting CTA 0 groups. The CTAs `bx ≥ 1` are the named held premises
`K23RestCol` and `K23RestColG` (#2887). -/
theorem genK23_runInvV (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hmix : K23MixV N E A σ) (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23RunJV plan env σ₀ N E C A T σ c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23RunJV plan env σ₀ N E C A T σ s → K23RunJV plan env σ₀ N E C A T σ f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st)
        (genK23_runJV_step plan env σ₀ hS hmix hin hrest hrestG r0 st h0)
  intro sched c run
  refine H run [] (.nil _) ⟨fun r tx _ _ => .inl (fun q _ => .inl rfl), fun r tx hr htx i _ =>
    LinkInvQ.init σ (fun pc hs => genK23_walkQV plan env σ₀ hS hP hr htx hNE _ pc hs), ?_⟩
  intro r tx h t k _ _ hpc
  simp [Launch.initial] at hpc



/-! ## Round 32: the int32 range as the only input premise -/

/-- Round 32. **The int32 range of the input** (CANDIDATE, named; the only input premise of the
general results): every column cell of every CTA 0 thread and every `num_tokens_*` cell reads as
an integer whose int32 truncation lies in `[-B, B]`, `0 < A`, and `N * N * B + A < 2^31` (the
`DD:74` prefix sums of the rewritten column, the `DD:80` sum and the `DD:86` rounding stay in the
int32 range). -/
def K23Range (N E A B : Nat) (σ : DistState) : Prop :=
  (∀ r tx q, r < N → tx < 128 → K23Col N E r tx q →
    ∃ v, (σ.cell q).readAs .int = some v ∧ -(B : Int) ≤ nw v ∧ nw v ≤ B) ∧
  (∀ q, ¬ NotNT q → ∃ v, (σ.cell q).readAs .int = some v ∧ -(B : Int) ≤ nw v ∧ nw v ≤ B) ∧
  0 < A ∧ N * N * B + A < 2^31

theorem psum_bound {f : Nat → Int} {b : Int} {n : Nat} (h : ∀ j < n, -b ≤ f j ∧ f j ≤ b) :
    ∀ k ≤ n, -((k : Int) * b) ≤ psum f k ∧ psum f k ≤ (k : Int) * b
  | 0, _ => by simp [psum]
  | k + 1, hk => by
    obtain ⟨a0, a1⟩ := psum_bound h k (by omega)
    obtain ⟨b0, b1⟩ := h k (by omega)
    have e : ((k + 1 : Nat) : Int) * b = (k : Int) * b + b := by push_cast; ring
    simp only [psum]; rw [e]; constructor <;> linarith

theorem k23Src_nt {N E r tx : Nat} {q : Addr} (hq : K23Col N E r tx q) : ¬ NotNT (k23SrcAddr N E q) := by
  rcases hq with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> simp [NotNT, k23SrcAddr, prbAddr, pebAddr, k23NT]

/-- Round 32. Under the range premise, an input content or stored value of a column cell reads as
an integer whose int32 truncation lies in `[-B, B]`. -/
theorem k23Ok0_bound {N E A B : Nat} {σI : DistState} (hR : K23Range N E A B σI) {r tx : Nat} {q : Addr}
    (hr : r < N) (htx : tx < 128) (hq : K23Col N E r tx q) {c : VeriTile.Triton.MemCell}
    (ho : K23Ok0 N E σI q c) : ∃ v, c.readAs .int = some v ∧ -(B : Int) ≤ nw v ∧ nw v ≤ B := by
  have hB : (B : Int) < 2^31 := by
    have h := hR.2.2.2
    have : B ≤ N * N * B := Nat.le_mul_of_pos_left B (Nat.mul_pos (by omega) (by omega))
    exact_mod_cast (show B < 2^31 by omega)
  rcases ho with rfl | rfl
  · exact hR.1 r tx q hr htx hq
  · obtain ⟨v, hv, h0, h1⟩ := hR.2.1 _ (k23Src_nt hq)
    refine ⟨nw v, by simp [k23SV, hv], ?_⟩
    rw [nw_of (by omega) (by omega)]
    exact ⟨h0, h1⟩

/-- CANDIDATE (round 32). **The input premise `K23MixV` from the int32 range**: before the
rewrite every column value lies in `[-B, B]`; after it every `per_rank_buffer` value is a `DD:74`
prefix sum of such values, in `[-N B, N B]`; so the prefix sums `K23SumsInt` reads lie in
`[-N N B, N N B]`, and the `DD:80` sum and its `DD:86` rounding stay below `2^31`. -/
theorem k23MixV_of_range {N E A B : Nat} {σI : DistState} (hR : K23Range N E A B σI) : K23MixV N E A σI := by
  intro r tx m hr htx hC
  have hA := hR.2.2.1
  have hNB := hR.2.2.2
  have hok := fun q (hq : K23Col N E r tx q) c (ho : K23Ok0 N E σI q c) => k23Ok0_bound hR hr htx hq ho
  have hN1 : (1 : Int) ≤ N := by exact_mod_cast (show 1 ≤ N by omega)
  have hb0 : (0 : Int) ≤ B := by positivity
  have hBig : (N : Int) * N * B + A < 2^31 := by exact_mod_cast hNB
  have hA' : (0 : Int) < A := by exact_mod_cast hA
  have hBN : (B : Int) ≤ N * B := by nlinarith
  have hNN : (N : Int) * B ≤ N * N * B := by nlinarith
  have hprb : tx < N → ∀ j < N, ∃ v, (m.cell (prbAddr N r tx j)).readAs .int = some v ∧
      -((N : Int) * B) ≤ nw v ∧ nw v ≤ N * B := by
    intro hlt j hj
    have hq : K23Col N E r tx (prbAddr N r tx j) := .inl ⟨hlt, j, hj, rfl⟩
    have fromOk : K23Ok0 N E σI _ (m.cell (prbAddr N r tx j)) → ∃ v, (m.cell (prbAddr N r tx j)).readAs .int = some v ∧
        -((N : Int) * B) ≤ nw v ∧ nw v ≤ N * B := fun ho => by
      obtain ⟨v, hv, h0, h1⟩ := hok _ hq _ ho
      exact ⟨v, hv, by linarith, by linarith⟩
    rcases hC with hp | ⟨-, -, x, hx, -, hc⟩
    · exact fromOk (hp _ hq)
    rcases hc j hj with ho | ⟨v, hv, ev⟩
    · exact fromOk ho
    refine ⟨v, hv, ?_⟩
    rw [ev]
    have hxb : ∀ i < N, -(B : Int) ≤ nw (x i) ∧ nw (x i) ≤ B := fun i hi => by
      obtain ⟨c, hco, hcx⟩ := hx i hi
      obtain ⟨v', hv', h0, h1⟩ := hok _ (.inl ⟨hlt, i, hi, rfl⟩) _ hco
      rw [hcx] at hv'; cases hv'; exact ⟨h0, h1⟩
    obtain ⟨a0, a1⟩ := psum_bound hxb (j + 1) (by omega)
    have : ((j + 1 : Nat) : Int) * B ≤ N * B := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) hb0
    constructor <;> linarith
  have hpeb : tx < E / N → ∀ j < N, ∃ v, (m.cell (pebAddr N E r tx j)).readAs .int = some v ∧
      -(B : Int) ≤ nw v ∧ nw v ≤ B := by
    intro hlt j hj
    have hq : K23Col N E r tx (pebAddr N E r tx j) := .inr ⟨hlt, j, hj, rfl⟩
    refine hok _ hq _ ?_
    rcases hC with hp | ⟨-, ho, -⟩
    · exact hp _ hq
    · exact ho _ hq (fun j' _ h => by simp [pebAddr, prbAddr] at h)
  refine ⟨fun hlt => ?_, fun hlt => ?_⟩
  · choose! v hv hb using hprb hlt
    refine ⟨v, hv, fun k hk => ?_⟩
    obtain ⟨a0, a1⟩ := psum_bound (b := (N : Int) * B) (fun j hj => hb j hj) k hk
    have : (k : Int) * (N * B) ≤ N * (N * B) := mul_le_mul_of_nonneg_right (by exact_mod_cast hk) (by positivity)
    constructor <;> nlinarith
  · choose! w hw hb using hpeb hlt
    have hs := psum_bound (b := (B : Int)) (fun j hj => hb j hj)
    obtain ⟨s0, s1⟩ := hs N le_rfl
    refine ⟨w, hw, fun k hk => ?_, hA, ?_, ?_⟩
    · obtain ⟨a0, a1⟩ := hs k hk
      have : (k : Int) * B ≤ N * B := mul_le_mul_of_nonneg_right (by exact_mod_cast hk) hb0
      constructor <;> nlinarith
    · nlinarith
    · rw [Int.fdiv_eq_ediv_of_nonneg _ (le_of_lt hA')]
      have e := Int.emod_add_mul_ediv (psum (fun j => nw (w j)) N + A - 1) A
      have h0 := Int.emod_nonneg (psum (fun j => nw (w j)) N + A - 1) (ne_of_gt hA')
      have h1 := Int.add_one_le_of_lt (Int.emod_lt_of_pos (psum (fun j => nw (w j)) N + A - 1) hA')
      constructor <;> nlinarith

/-- CANDIDATE (round 32). **`K23NTIn` from the int32 range.** -/
theorem k23NTIn_of_range {N E A B : Nat} {σI : DistState} (hR : K23Range N E A B σI) {r tx : Nat}
    (hr : r < N) : K23NTIn N E r tx σI := by
  have hB : (B : Int) < 2^31 := by
    have h := hR.2.2.2
    have : B ≤ N * N * B := Nat.le_mul_of_pos_left B (Nat.mul_pos (by omega) (by omega))
    exact_mod_cast (show B < 2^31 by omega)
  have nt : ∀ (n : String) (o : Nat), n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert" →
      ¬ NotNT ⟨.global r, ⟨n⟩, o⟩ := fun n o h => by
    rintro (h' | h'); exact h' r rfl; rcases h with rfl | rfl <;> simp [k23NT] at h'
  refine ⟨fun _ => ?_, fun v _ _ => ?_⟩
  · obtain ⟨z, hz, -⟩ := hR.2.1 _ (nt _ tx (.inl rfl)); exact ⟨z, hz⟩
  · obtain ⟨z, hz, h0, -⟩ := hR.2.1 _ (nt _ (tx * (E / N) + v) (.inr rfl))
    exact ⟨z, hz, by show -2^31 < nw z; linarith⟩

/-- CANDIDATE (round 32). **`hG` for general inputs**: from the int32 range `K23Range` (the only
input premise), `K23G4` holds at every memory of every run, for every CTA 0 thread. The CTAs
`bx ≥ 1` are `K23RestCol` and `K23RestColG` (held for #2887). -/
theorem genK23_hG_range (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem :=
  fun r tx hr htx sched c run => k23G4_of_colV (k23MixV_of_range hR) (fun _ _ hr' _ => k23NTIn_of_range hR hr')
    (fun q hq => genK23_nt_frameS plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) run hq) hr htx
    (((genK23_runInvV plan env σ₀ hS hP hNE (k23MixV_of_range hR) (fun _ _ hr' _ => k23NTIn_of_range hR hr')
      hrest hrestG sched c run).1 r tx hr htx).imp id (fun h => h.2))

/-- CANDIDATE (round 32). **`K23GrpColR` for general inputs**, with the stored value
`k23SV N E σ`: CTA 0 groups by the data clause, the CTAs `bx ≥ 1` by `K23RestColG` (held for
#2887). -/
theorem genK23_grpColR_range (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) (r tx : Nat) :
    K23GrpColR N E r tx (k23SV N E σ) (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run a h t k hpc x hx q hw hc
  obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach run).1 _ _ hpc)
  obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
  by_cases hb : bx = 0
  · subst hb
    obtain ⟨d1, d2⟩ := (genK23_runInvV plan env σ₀ hS hP hNE (k23MixV_of_range hR)
      (fun _ _ hr'' _ => k23NTIn_of_range hR hr'') hrest hrestG sched c run).2.2
      r' tx' h t k hr' htx' hpc x hx q hw (k23Col_not_notCol hc)
    exact ⟨d2, d1⟩
  · exact absurd (hrestG r' bx tx' h t k (by omega) ((run_reach run).1 _ _ hpc) x hx q hw) (k23Col_not_notCol hc)

/-- CANDIDATE (round 32). **`K23SegCol` for general inputs** (`genK23_segColQ` with `hG`). -/
theorem genK23_segCol_range (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segColQ plan env σ₀ hS hP hNE (genK23_hG_range plan env σ₀ hS hP hNE hR hrest hrestG r tx hr htx) hrest

/-- CANDIDATE (round 32). **The CTA 0 rosters for general inputs**
(`genK23_cta0_rosters5YP_initG` with `K23SegCol`, `K23GrpColR`, `K23NTIn` and `K23MixIn` from the
int32 range). What remains are `K23Roster`, `K23RestCol` and `K23RestColG` (the last two held for
#2887). -/
theorem genK23_cta0_rosters_range (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_initG plan env σ₀ hS hP hNE hro (sv := k23SV N E σ)
    (fun _ _ hr htx => genK23_segCol_range plan env σ₀ hS hP hNE hR hrest hrestG hr htx)
    (fun r tx _ _ => genK23_grpColR_range plan env σ₀ hS hP hNE hR hrest hrestG r tx)
    (fun _ _ hr _ => k23NTIn_of_range hR hr)
    (fun r tx hr htx σ' h => k23MixV_of_range hR r tx σ' hr htx (.inl h)) run

/-- CANDIDATE (round 32). **`hSeg` for general inputs** (`k23SegPre_of_G4` on `genK23_hG_range`). -/
theorem genK23_hSeg_range (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem :=
  fun r tx hr htx sched c run _ _ y _ =>
    k23SegPre_of_G4 (genK23_hG_range plan env σ₀ hS hP hNE hR hrest hrestG r tx hr htx sched c run) y

/-- CANDIDATE (round 32). **`h107` for general inputs**: `K23SumsInt` at the `DD:107` point, after
the thread's own `DD:75` rewrite, from the int32 range. -/
theorem genK23_h107_range (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem :=
  fun r tx hr htx sched c run _ _ _ _ => (genK23_hG_range plan env σ₀ hS hP hNE hR hrest hrestG r tx hr htx sched c run).2


/-! ## Round 32: a nonzero input at the `N = 2` witness -/

/-- The memory whose every cell is the int32 `1`. -/
def oneMem : DistState := {zeroMem with cell := fun _ => VeriTile.Triton.MemCell.of .int (1 : Int)}

/-- CANDIDATE (round 32). **The int32 range holds of `oneMem` at `N = 2`** with `B = 1`; its
stored values are the int32 `1`, not zero. -/
theorem k23N2_oneRange : K23Range 2 2 1 1 oneMem ∧ ∀ q, k23SV 2 2 oneMem q = .of .int (1 : Int) := by
  have hc : ∀ p, (oneMem.cell p).readAs .int = some (1 : Int) := fun p => by simp [oneMem]
  have h1 : nw 1 = 1 := by decide
  refine ⟨⟨fun _ _ q _ _ _ => ⟨1, hc q, by rw [h1]; norm_num, by rw [h1]; norm_num⟩,
    fun q _ => ⟨1, hc q, by rw [h1]; norm_num, by rw [h1]; norm_num⟩, by norm_num, by norm_num⟩, fun q => ?_⟩
  simp [k23SV, hc, h1]

/-- CANDIDATE (round 32). **(1) at the `N = 2` witness with a nonzero input**: from `oneMem`,
`K23G4` holds along every run (not vacuous), `K23SegCol` holds, `K23GrpColR` holds with the
stored value `k23SV 2 2 oneMem` (the int32 `1`), and the CTA 0 rosters hold, with only the CTAs
`bx ≥ 1` left as the named held premises `K23RestCol` and `K23RestColG` (#2887). -/
theorem genK23_N2_runInvOne (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    (∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial oneMem) sched c → K23G4 2 2 1 r tx c.mem) ∧
    (∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) oneMem) ∧
    (∀ r tx, K23GrpColR 2 2 r tx (k23SV 2 2 oneMem) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) oneMem) ∧
    (∀ sched (f : Config (Except String Cursor)), Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial oneMem) sched f →
      RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1)) :=
  have hS : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]
  ⟨genK23_hG_range _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) k23N2_oneRange.1 hrest hrestG,
   fun _ _ hr htx => genK23_segCol_range _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) k23N2_oneRange.1 hrest hrestG hr htx,
   genK23_grpColR_range _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) k23N2_oneRange.1 hrest hrestG,
   fun _ _ run => genK23_cta0_rosters_range _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) (k23N2_roster_sat e σ₀)
     k23N2_oneRange.1 hrest hrestG run⟩



/-! ## Round 32: the `genK23_order70H` post-store frame -/

/-- CANDIDATE (round 32). A group whose members store `sv q` whenever they write `q`, and one of
whose members writes `q`, leaves `sv q` in `q`. -/
theorem k23_fireGroup_colW {P : Type} {l : Launch P} {a : Agent} {s : Machine} {es : List Emission}
    {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} (hf : FireGroup l a s es final vs)
    {sv : Addr → VeriTile.Triton.MemCell} {q : Addr}
    (h : ∀ x ∈ es, q ∈ x.event.writeCells → (∃ m, x.event = .access .store q m) ∧ x.data = .store (sv q))
    (hw : ∃ x ∈ es, q ∈ x.event.writeCells) : final.mem.cell q = sv q := by
  induction hf with
  | nil => simp at hw
  | @cons s x mem pending v xs final vs _ _ _ fire rest ih =>
    by_cases hx : ∃ y ∈ xs, q ∈ y.event.writeCells
    · exact ih (fun y hy => h y (by simp [hy])) hx
    · have hxw : q ∈ x.event.writeCells := by
        obtain ⟨y, hy, hq⟩ := hw
        rcases List.mem_cons.1 hy with rfl | hy
        · exact hq
        · exact absurd ⟨y, hy, hq⟩ hx
      rw [rest.cell_frame (fun y hy hyw => hx ⟨y, hy, hyw⟩)]
      show mem.cell q = sv q
      obtain ⟨⟨m, he⟩, hd⟩ := h x (by simp) hxw
      cases fire with
      | store a' p m' v =>
        simp at he hd
        obtain ⟨rfl, -⟩ := he
        subst hd
        exact l.cells.read_same _ _ _
      | _ => simp at he

/-- Round 32. **The stored-value frame** (the run invariant of the post-store frame): a column
cell of `(r, tx)` whose store is in the trace holds its stored value while the thread has not run
its own `DD:73`–`DD:86` segment (`K23Pre87`). -/
def K23StF (N E : Nat) (σI : DistState) (c : Config (Except String Cursor)) : Prop :=
  ∀ r tx q, r < N → tx < 128 → K23Col N E r tx q → (∃ b m, (b, Event.access .store q m) ∈ c.trace) →
    K23Pre87 N E r tx c.trace (c.pc (genAgent r 0 tx)) → c.mem.cell q = k23SV N E σI q

/-- CANDIDATE (round 32). **One step of the stored-value frame**, from the int32 range: a segment
that writes a column cell of `(r, tx)` leaves the thread waiting at its `DD:87` arrival
(`genK23_segCol_range`), so `K23Pre87` fails after it; a group that writes the cell stores the
stored value (the data clause of `genK23_runInvV`; the CTAs `bx ≥ 1` by `K23RestColG`); any other
step keeps the cell and adds no store of it to the trace. -/
theorem genK23_stF_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hF : K23StF N E σ s) : K23StF N E σ t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  have hR' := run_reach r0
  have hJ := genK23_runInvV plan env σ₀ hS hP hNE (k23MixV_of_range hR) (fun _ _ hr _ => k23NTIn_of_range hR hr)
    hrest hrestG _ _ r0
  intro r tx q hr htx hc hst hpre
  have hpre_s := k23Pre87_back plan env σ₀ hN r0 st hpre
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    change ∃ b m, (b, _) ∈ Machine.trace ⟨mem, _, s.pending⟩ at hst
    rw [htr _ _ rfl] at hst
    by_cases hw : q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
    · exfalso
      obtain ⟨ea, hl, e, t', k, hn, he⟩ :=
        genK23_segCol_range plan env σ₀ hS hP hNE hR hrest hrestG hr htx _ _ r0 a pc atPC q hw hc
      subst ea
      change K23Pre87 N E r tx (Machine.trace ⟨mem, _, s.pending⟩) _ at hpre
      rw [htr _ _ rfl] at hpre
      rcases hpre with h1 | ⟨-, h2⟩
      · rw [hl] at h1; exact lt_irrefl _ h1
      · exact h2 e t' k (by simp [Function.update_self, hn, Next.cursor]) he
    · change mem.cell q = _
      rw [(genK23_footReach_all plan env σ₀ N E C A T _ _ (hR'.1 _ _ atPC)).frame _ _ success q hw]
      exact hF r tx q hr htx hc hst hpre_s
  | @fire b h tl k final values atPC owned events =>
    obtain ⟨pc0, hs⟩ := pcReach_started (hR'.1 _ _ atPC)
    obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
    have hdat : ∀ x ∈ h :: tl, q ∈ x.event.writeCells →
        (∃ m, x.event = .access .store q m) ∧ x.data = .store (k23SV N E σ q) := fun x hx hw => by
      by_cases hb : bx = 0
      · subst hb
        obtain ⟨d1, d2⟩ := hJ.2.2 r' tx' h tl k hr' htx' atPC x hx q hw (k23Col_not_notCol hc)
        exact ⟨d2, d1⟩
      · exact absurd (hrestG r' bx tx' h tl k (by omega) (hR'.1 _ _ atPC) x hx q hw) (k23Col_not_notCol hc)
    by_cases hw : ∃ x ∈ h :: tl, q ∈ x.event.writeCells
    · exact k23_fireGroup_colW events hdat hw
    · push Not at hw
      change final.mem.cell q = _
      rw [events.cell_frame hw]
      refine hF r tx q hr htx hc ?_ hpre_s
      obtain ⟨b', m, hm⟩ := hst
      obtain ⟨hh, -⟩ := FireGroup.k23Shape events
      have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
        rw [Machine.trace, hh, List.filterMap_append]
        simp [Machine.trace, Occurrence.event?, List.filterMap_map]
      change (b', _) ∈ Machine.trace final at hm
      rw [htr] at hm
      rcases List.mem_append.1 hm with hm | hm
      · exact ⟨b', m, hm⟩
      · obtain ⟨x, hx, ex⟩ := List.mem_map.1 hm
        exact absurd (by rw [(Prod.mk.inj ex).2]; simp [Event.writeCells]) (hw x hx)
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 32). **The stored-value frame along every run**, from the int32 range. -/
theorem genK23_stF (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23StF N E σ c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23StF N E σ s → K23StF N E σ f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st)
        (genK23_stF_step plan env σ₀ hS hP hNE hR hrest hrestG r0 st h0)
  intro sched c run
  refine H run [] (.nil _) ?_
  intro r tx q _ _ _ hst
  obtain ⟨b, m, hm⟩ := hst
  simp [Launch.initial, Machine.trace] at hm

/-- CANDIDATE (round 32). **The `genK23_order70H` post-store frame.** In every run from the int32
range, once some CTA 0 thread has returned from its `DD:70` barrier (and under the roster
discipline `hdisc` of the whole trace), every column cell of `(r', tx')` that a `DD:66` or `DD:68`
store writes holds its stored value until the thread's own `DD:73`–`DD:86` segment
(`K23Pre87`): the whole `per_expert_buffer` column (`DD:68` of rank `j`, thread `r'`, iteration
`tx'`, when thread `r'` exists) and, for `tx' = r'`, the `per_rank_buffer` column (`DD:66` of rank `j`, thread `r'`). The
`DD:66` store of rank `j`, thread `t` writes column `t` of rank `t` (`k23Mid`), so the second
conjunct is the diagonal column. Possibly
vacuous (hdisc). Not covered: `hdisc`, `K23RestCol` and `K23RestColG` for the CTAs `bx ≥ 1` (held
for #2887). -/
theorem genK23_order70_postStore (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post)
    {r' tx' : Nat} (hr' : r' < N) (htx' : tx' < 128)
    (hpre : K23Pre87 N E r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < E / N → r' < 128 → ∀ j < N, f.mem.cell (pebAddr N E r' tx' j) = k23SV N E σ (pebAddr N E r' tx' j)) ∧
    (tx' = r' → ∀ j < N, f.mem.cell (prbAddr N r' tx' j) = k23SV N E σ (prbAddr N r' tx' j)) := by
  have hmid := genK23_order70H plan env σ₀ hS hNE hro (fun _ _ hr'' _ => k23NTIn_of_range hR hr'') run hdisc hr tr
  have inTr : ∀ y, y ∈ pre → y ∈ f.trace := fun y hy => by rw [tr]; exact List.mem_append_left _ hy
  have hF := genK23_stF plan env σ₀ hS hP hNE hR hrest hrestG _ _ run
  refine ⟨fun hlt h128 j hj => ?_, fun e j hj => ?_⟩
  · refine hF r' tx' _ hr' htx' (.inr ⟨hlt, j, hj, rfl⟩)
      ⟨genAgent j 0 r', .plain, inTr _ (hmid j r' hj h128 _ ?_)⟩ hpre
    rw [k23Mid, if_pos (by omega)]
    exact List.mem_cons_of_mem _ (List.mem_append_left _ (List.mem_map.2 ⟨tx', List.mem_range.2 hlt, rfl⟩))
  · rw [e] at hpre htx' ⊢
    refine hF r' r' _ hr' htx' (.inl ⟨hr', j, hj, rfl⟩)
      ⟨genAgent j 0 r', .plain, inTr _ (hmid j r' hj htx' _ ?_)⟩ hpre
    rw [k23Mid, if_pos hr']
    exact List.mem_cons_self ..

/-- CANDIDATE (round 32). **The post-store frame at the `N = 2` witness with a nonzero input**
(`oneMem`): only `hdisc`, `K23RestCol` and `K23RestColG` remain. Possibly vacuous (hdisc). -/
theorem genK23_order70_postStore_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial oneMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post)
    {r' tx' : Nat} (hr' : r' < 2) (htx' : tx' < 128)
    (hpre : K23Pre87 2 2 r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < 2 / 2 → ∀ j < 2, f.mem.cell (pebAddr 2 2 r' tx' j) = .of .int (1 : Int)) ∧
    (tx' = r' → ∀ j < 2, f.mem.cell (prbAddr 2 r' tx' j) = .of .int (1 : Int)) := by
  obtain ⟨h1, h2⟩ := genK23_order70_postStore _ _ σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) k23N2_oneRange.1 hrest hrestG run hdisc hr tr hr' htx' hpre
  exact ⟨fun hlt j hj => (h1 hlt (by omega) j hj).trans (k23N2_oneRange.2 _),
    fun ht j hj => (h2 ht j hj).trans (k23N2_oneRange.2 _)⟩


#axiomsClean k23SV_prb
#axiomsClean k23SV_peb
#axiomsClean k23DataV_nocol
#axiomsClean k23DataV_stop
#axiomsClean UWalkQ.stopPV
#axiomsClean genK23_uwalk_itersGQV
#axiomsClean genK23_uwalk_lt_tlGQV
#axiomsClean genK23_uwalk_geGQV
#axiomsClean genK23_uwalk99QV
#axiomsClean genK23_uwalk87GQV
#axiomsClean genK23_uwalk71_lt5QV
#axiomsClean genK23_uwalk5QV
#axiomsClean genK23_walkQV
#axiomsClean k23ColPP_mono
#axiomsClean k23Pre87_back
#axiomsClean k23_link_readyD
#axiomsClean k23G4_of_colV
#axiomsClean genK23_runJV_step
#axiomsClean genK23_runInvV
#axiomsClean psum_bound
#axiomsClean k23Src_nt
#axiomsClean k23Ok0_bound
#axiomsClean k23MixV_of_range
#axiomsClean k23NTIn_of_range
#axiomsClean genK23_hG_range
#axiomsClean genK23_grpColR_range
#axiomsClean genK23_segCol_range
#axiomsClean genK23_cta0_rosters_range
#axiomsClean genK23_hSeg_range
#axiomsClean genK23_h107_range
#axiomsClean k23N2_oneRange
#axiomsClean genK23_N2_runInvOne
#axiomsClean k23_fireGroup_colW
#axiomsClean genK23_stF_step
#axiomsClean genK23_stF
#axiomsClean genK23_order70_postStore
#axiomsClean genK23_order70_postStore_N2
#print axioms k23SV_prb
#print axioms k23SV_peb
#print axioms k23DataV_nocol
#print axioms k23DataV_stop
#print axioms UWalkQ.stopPV
#print axioms genK23_uwalk_itersGQV
#print axioms genK23_uwalk_lt_tlGQV
#print axioms genK23_uwalk_geGQV
#print axioms genK23_uwalk99QV
#print axioms genK23_uwalk87GQV
#print axioms genK23_uwalk71_lt5QV
#print axioms genK23_uwalk5QV
#print axioms genK23_walkQV
#print axioms k23ColPP_mono
#print axioms k23Pre87_back
#print axioms k23_link_readyD
#print axioms k23G4_of_colV
#print axioms genK23_runJV_step
#print axioms genK23_runInvV
#print axioms psum_bound
#print axioms k23Src_nt
#print axioms k23Ok0_bound
#print axioms k23MixV_of_range
#print axioms k23NTIn_of_range
#print axioms genK23_hG_range
#print axioms genK23_grpColR_range
#print axioms genK23_segCol_range
#print axioms genK23_cta0_rosters_range
#print axioms genK23_hSeg_range
#print axioms genK23_h107_range
#print axioms k23N2_oneRange
#print axioms genK23_N2_runInvOne
#print axioms k23_fireGroup_colW
#print axioms genK23_stF_step
#print axioms genK23_stF
#print axioms genK23_order70_postStore
#print axioms genK23_order70_postStore_N2

/-! ## Round 33: `K23Roster` at every `N`

The source's `DD:66` is `T.st(per_rank_buffer[rank, tx], num_tokens_per_rank[tx], dst_pe=tx)`,
so rank `j`, thread `t` writes cell `[j, t]` of rank `t`, and the generated store of `k23Mid`
(`r * N + tx` on `.global tx`) is the same cell. On rank `r` only column `r` of `per_rank_buffer`
is stored; the consumers of the pinned source read `rank_prefix_matrix[·, rank]` only. -/

/-- Round 33. The CTA 0 threads of the launch (`genThreads` with `bx = 0`) on ranks `r < N`:
agent `i ↦ genAgent (i / 128) 0 (i % 128)`. -/
def k23L0G (N : Nat) : List Agent := (List.range (128 * N)).map fun i => genAgent (i / 128) 0 (i % 128)

/-- Round 33. The roster at `N`: the CTA 0 threads for `BlocksCut.counter 0` and the CTA's 128
threads for each phase object (`k23N2Lb`). -/
def k23RosterG (N : Nat) : Counter → Option (List Agent)
  | .rendezvous 2 => some (k23L0G N)
  | .phase ⟨r, [bx]⟩ _ => some (k23N2Lb r bx)
  | _ => none

/-- Round 33. The environment at `N`: any base environment, with the roster `k23RosterG N` and
every initial count `0`. -/
noncomputable def k23EnvG (N : Nat) (e : Dist.Launch Unit) : Dist.Launch Unit :=
  { e with roster := k23RosterG N, abstractInitial := fun _ => 0 }

/-- Round 33. Every agent of `k23L0G N` is a CTA 0 thread of a rank `r < N` (with the converse
in `K23Roster`, the roster is exactly the launch's CTA 0 threads). -/
theorem k23L0G_mem {N : Nat} {a : Agent} (h : a ∈ k23L0G N) :
    ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r 0 tx := by
  obtain ⟨i, hi, rfl⟩ := List.mem_map.1 h
  simp at hi
  exact ⟨i / 128, i % 128, by omega, Nat.mod_lt _ (by norm_num), rfl⟩

/-- CANDIDATE (round 33). **`K23Roster N` holds at every `N`** for the launch on the environment
`k23EnvG N e`, at every fill plan, base environment, `E`, `C`, `A` and `T`. -/
theorem k23_rosterG_sat (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat) :
    K23Roster N (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) := by
  have hro : (genK23Launch plan (k23EnvG N e) σ₀ N E C A T).roster = k23RosterG N := rfl
  have hin : (genK23Launch plan (k23EnvG N e) σ₀ N E C A T).abstractInitial = fun _ => 0 := rfl
  rw [K23Roster, hro]
  refine ⟨⟨k23L0G N, rfl, ?_, by simp [k23L0G], by simp [Launch.initialCount, BlocksCut.counter, hin], ?_⟩, ?_⟩
  · refine List.Nodup.map_on (fun i hi j hj h => ?_) List.nodup_range
    obtain ⟨h1, -, h3⟩ := genAgent_inj h
    rw [← Nat.div_add_mod i 128, ← Nat.div_add_mod j 128, h1, h3]
  · intro r tx hr htx
    exact List.mem_map.2 ⟨r * 128 + tx, by simp; omega, by
      rw [show (r * 128 + tx) / 128 = r by omega, show (r * 128 + tx) % 128 = tx by omega]⟩
  · intro r bx hr hbx
    refine ⟨k23N2Lb r bx, rfl, ?_, by simp [k23N2Lb], by simp [Launch.initialCount, SyncCut.phaseObject, hin],
      fun tx htx => List.mem_map.2 ⟨tx, by simpa using htx, rfl⟩⟩
    refine List.Nodup.map_on (fun i _ j _ h => (genAgent_inj h).2.2) List.nodup_range

/-- CANDIDATE (round 33). **The CTA 0 rosters at every `N`** on `k23EnvG N e`
(`genK23_cta0_rosters_range` with `k23_rosterG_sat`): only `K23RestCol` and `K23RestColG` remain
(held for #2887). -/
theorem genK23_cta0_rosters_rangeG (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters_range plan _ σ₀ hS hP hNE (k23_rosterG_sat plan e σ₀ N E C A T) hR hrest hrestG run

/-- CANDIDATE (round 33). **The post-store frame at every `N`** on `k23EnvG N e`
(`genK23_order70_postStore` with `k23_rosterG_sat`): only `hdisc`, `K23RestCol` and `K23RestColG`
remain. Possibly vacuous (hdisc). -/
theorem genK23_order70_postStoreG (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    (hrest : K23RestCol (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post)
    {r' tx' : Nat} (hr' : r' < N) (htx' : tx' < 128)
    (hpre : K23Pre87 N E r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < E / N → r' < 128 → ∀ j < N, f.mem.cell (pebAddr N E r' tx' j) = k23SV N E σ (pebAddr N E r' tx' j)) ∧
    (tx' = r' → ∀ j < N, f.mem.cell (prbAddr N r' tx' j) = k23SV N E σ (prbAddr N r' tx' j)) :=
  genK23_order70_postStore plan _ σ₀ hS hP hNE (k23_rosterG_sat plan e σ₀ N E C A T) hR hrest hrestG run hdisc hr tr
    hr' htx' hpre

#axiomsClean k23L0G_mem
#axiomsClean k23_rosterG_sat
#axiomsClean genK23_cta0_rosters_rangeG
#axiomsClean genK23_order70_postStoreG
#print axioms k23_rosterG_sat
#print axioms genK23_cta0_rosters_rangeG
#print axioms genK23_order70_postStoreG

end VeriTile.Bench.DeepEP.GeneratedK23
