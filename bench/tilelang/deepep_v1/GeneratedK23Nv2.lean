import bench.tilelang.deepep_v1.GeneratedK23Nv

/-! # #2597 K23, round 91 C: the segment obligation `K23SegBS` holds

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new.

Round 90 C reduced `K23SigFrame` to the segment obligation `K23SegBS`: no reachable segment of
the K23 launch writes the word `k23W00` (`barrier_signal[0]` on rank `0`). The library footprint
`Unroll.program_segment_writes_thread` bounds a segment's writes by every store name of the
cursor's whole remaining code, which names `barrier_signal` at the cut sites `DD:61`, `DD:70` and
the patched `72` `T.ld`. A segment never runs those sites. Here, without a library change:

* `NBS`: no statement of the code, at any depth, stores to `barrier_signal` as a plain statement
  (an assignment, update or non-site call naming it), and no `T.ld` site loads into it
  (`k23BW`). The start code satisfies it (`k23StartTodo_nbs`, by `decide`).
* `NBS` and `NCL` are kept by the walk and by every cut (`walk_bs`, `cutIn_bs`, the round 87
  `NCB5` chain copied for `k23BW`).
* The walk of a cursor with `NBS` code runs only statements without a nested site
  (`walkL_recA`, `Unroll.walkL_rec` with that fact), and such a statement stores to no
  `barrier_signal` name (`k23_bsFreeS`). So the walk keeps `StoreHome` and writes only cells in
  `QB` for the start names without `barrier_signal` (`walk_bsStores`), and `QB` excludes every
  global `barrier_signal` cell.
* `K23BSInv` holds at every reachable program state of every thread (`genK23_reach_bs`), so
  `K23SegBS` holds with no premise but the size bound (`genK23_segBS`), and `K23SigFrame` follows
  from `K23Range` alone (`genK23_sigFrame_R`).

Step 2 (partial): the segment step and the singleton-group step of every thread, uniform in the
thread (`genK23_segment_step`, `genK23_fire1_step`), and at `N = 2` the first two steps of every
CTA 0 thread from an `.ok` start (`genK23_N2_cta0_arrive61`). The `.ok` start itself and the
schedule of step 3 are not proved here. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Round 91 C: the statement predicate `k23BW` and the code predicate `NBS` -/

/-- Round 91 C. A buffer cell of `barrier_signal`. -/
def bsIdx : Value → Bool
  | .index m _ => m == `barrier_signal
  | _ => Bool.false

/-- Round 91 C. An argument that names a `barrier_signal` cell. -/
def bsArg : Argument → Bool
  | .pos v | .keyword _ v => bsIdx v

/-- Round 91 C. A keyword argument that names a `barrier_signal` cell. -/
def bsKw : Argument → Bool
  | .keyword _ v => bsIdx v
  | _ => Bool.false

/-- Round 91 C. The `value` operand of a `T.ld` (its position `1`, or a keyword) may name a
`barrier_signal` cell. -/
def k23ValBS (args : List Argument) : Bool := (args.drop 1).any bsArg || args.any bsKw

/-- Round 91 C. **The statement predicate.** `s` itself stores to `barrier_signal` as a plain
statement, or is a `T.ld` site whose destination may be a `barrier_signal` cell. -/
def k23BW : Statement → Bool
  | .assign dst x => (dst.storeName ++ x.callNames).contains `barrier_signal
  | .update dst _ _ => dst.storeName.contains `barrier_signal
  | .invoke n args =>
    if Cursor.site [] (.invoke n args) then n == `T.ld && k23ValBS args
    else (argHeadNames args).contains `barrier_signal
  | _ => Bool.false

/-- Round 91 C. **The code predicate**: no statement at any depth satisfies `k23BW`. -/
def NBS (l : List Statement) : Prop := Macro.anyNestedList k23BW l = Bool.false

theorem nbs_nil : NBS [] := rfl

theorem nbs_cons {s : Statement} {l : List Statement} :
    NBS (s :: l) ↔ Macro.anyNested k23BW s = Bool.false ∧ NBS l := by
  simp only [NBS, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem nbs_tail {s : Statement} {l : List Statement} (h : NBS (s :: l)) : NBS l := (nbs_cons.1 h).2

theorem nbs_append : ∀ {l m : List Statement}, NBS (l ++ m) ↔ NBS l ∧ NBS m
  | [], m => by simp [nbs_nil]
  | s :: ss, m => by
    rw [List.cons_append, nbs_cons, nbs_cons, nbs_append]
    exact and_assoc.symm

theorem nbs_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23BW (Unroll.unit i v B) =
      Macro.anyNestedList k23BW B := by
  simp [Unroll.unit, Macro.anyNested, k23BW]

theorem nbs_units {i : Name} {B : List Statement} (hB : NBS B) : ∀ vs, NBS (Unroll.units i B vs)
  | [] => nbs_nil
  | v :: vs => show NBS (Unroll.unit i v B :: Unroll.units i B vs) from
      nbs_cons.2 ⟨by rw [nbs_unit]; exact hB, nbs_units hB vs⟩

theorem nbs_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NBS l
  | [], _ => nbs_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine nbs_cons.2 ⟨?_, nbs_replayable h.2⟩
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; rfl)
      | simp [Macro.anyNested, k23BW, Place.storeName, Value.callNames]

theorem nbs_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested k23BW s = Bool.false) : NBS B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem nbs_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23BW (.branch c yes no) = Bool.false) : NBS yes ∧ NBS no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem nbs_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NBS l → NBS (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact nbs_dropWhile p (nbs_tail h)
    · exact h


theorem resolveSt_bs {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NBS q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NBS q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_bs {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : k23ValBS args = Bool.false) (tl : NBS q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NBS q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine nbs_cons.2 ⟨?_, tl⟩
  have hd : dn ≠ `barrier_signal := by
    revert hv
    unfold_private VeriTile.TileLang.DSL.Accepted VeriTile.TileLang.scaleArg?
    intro hv
    simp only [k23ValBS, Bool.or_eq_false_iff, List.any_eq_false] at hs
    split at hv
    · rename_i v hget
      cases hv
      have hm : Argument.pos (.index dn cs) ∈ args.drop 1 :=
        List.mem_of_getElem? (show (args.drop 1)[0]? = some (Argument.pos (.index dn cs)) by
          rw [List.getElem?_drop]; exact hget)
      simpa [bsArg, bsIdx] using hs.1 _ hm
    · obtain ⟨k', hk⟩ := findSome_keyword hv
      simpa [bsKw, bsIdx] using hs.2 _ hk
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, k23BW, Place.storeName, Value.callNames, Ne.symm hd]

theorem resolveWait_bs {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NBS q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NBS q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_bs {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NBS (s :: q.todo)) (tl : NBS q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NBS q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NBS (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_bs {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NBS (s :: q.todo)) (tl : NBS q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NBS q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NBS (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_bs {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NBS (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NBS q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := nbs_cons.1 hN
  refine nbs_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := nbs_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NBS body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using nbs_nil
    · simpa using nbs_append.2 ⟨hb, nbs_cons.2 ⟨h1, nbs_nil⟩⟩

theorem resolveCut_bs {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NBS (s :: q.todo)) (hC : NCL (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NBS q'.todo) n := by
  have tl := nbs_tail hN
  have hs := nc_head (ncl_cons.1 hC).1
  have hq := anyNested_false_self (nbs_cons.1 hN).1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_bs hN hg
    | with_reducible exact resolveSt_bs tl h
    | exact resolveLd_bs (by simpa [k23BW, Cursor.site, Elab.isSyncCall] using hq) tl h
    | with_reducible exact resolveWait_bs tl h
    | with_reducible exact resolveBlockBarrier_bs hN tl h
    | with_reducible exact resolveRendezvous_bs hN tl h
    | cases h

theorem cutAfter_bs {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NBS p.todo) (hC : NCL p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NBS q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_bs ?_ ?_ h
    · rw [Cursor.todo_split] at hN
      have h2 := (nbs_append.1 hN).2
      rw [hr] at h2
      exact h2
    · rw [Cursor.todo_split] at hC
      have h2 := (ncl_append.1 hC).2
      rw [hr] at h2
      exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact nbs_nil) (Cursor.emitActions_todo _ ops)


def WalkBS (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NBS r

theorem dynK_bs {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkBS K)
    (hB : WalkBS Wb) (hBc : NBS B) (hA : NBS after) :
    ∀ vs, WalkBS (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_bs hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine nbs_cons.2 ⟨?_, nbs_append.2 ⟨nbs_units hBc vs, hA⟩⟩
        rw [nbs_unit]
        exact nbs_append.2 ⟨nbs_replayable hR, h0⟩
      · cases hk

theorem leaf_bs (chk : Expr.Frame → Except String Unit) (r : List Statement) (hr : NBS r) :
    WalkBS (Walk.leaf chk r) := fun f g r' h => by
  obtain ⟨-, -, he⟩ := Walk.map_ok h
  cases he
  exact hr

/-- Round 87. `walk_bs` for a list walk (`Unroll.walkL`), with any signals and check. -/
theorem walkL_bs {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk), (NBS after → WalkBS K) → NBS (l ++ after) →
      WalkBS (Unroll.walkL ctx signals chk l after K lib) := by
  intro l after K hK hN
  refine Unroll.walkL_rec ctx signals chk lib
    (fun W l => NBS l → WalkBS W)
    (fun s after _ hN' => leaf_bs _ _ hN')
    (fun e _ _ f0 _ _ h => by cases h)
    (fun s _ K hK hN' f0 g r h => by
      obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
      exact hK (nbs_tail hN') f1 g r h1)
    (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
    (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
    (fun _ => leaf_bs _ _ nbs_nil)
    l after K hK hN
  · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb] at hk
      obtain ⟨h1, h2⟩ := nbs_cons.1 hN'
      obtain ⟨hy, hn⟩ := nbs_branch h1
      refine hP b (nbs_append.2 ⟨?_, h2⟩) f0 g r hk
      cases b
      · simpa using hn
      · simpa using hy
    · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
      cases hk
  · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
    obtain ⟨h1, h2⟩ := nbs_cons.1 hN'
    have hBc := nbs_dynamic hd h1
    exact dynK_bs (hK h2) (hB hBc) hBc h2 vs f0 g r hk

theorem walk_bs {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NBS p.todo) : WalkBS (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    exact walkL_bs p.todo [] _ (fun _ => leaf_bs _ _ nbs_nil) (by simpa using hN) f0 g r h1
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (nbs_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_bs {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NBS p.todo) (hC : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NBS q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := nbs_cons.1 hN
      rw [nbs_unit] at h1
      have hs : NBS (t :: S) := (nbs_append.1 h1).2
      rw [hp] at hC
      have hCs : NCL (t :: S) := by
        have h2 := (ncl_cons.1 hC).1
        rw [ncl_unit] at h2
        exact (ncl_append.1 h2).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NBS q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs hCs h0 rfl
            · exact resolveCut_bs (q := Cursor.start g S p.signals) hs hCs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact nbs_cons.2 ⟨by rw [nbs_unit]; exact nbs_append.2 ⟨nbs_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_bs hN hC h
  · exact cutAfter_bs hN hC h



/-! ## Round 91 C: a statement without a nested site stores to no `barrier_signal` name -/

theorem k23_site_invoke (signals : List Name) (n : Name) (args : List Argument) :
    Cursor.site signals (.invoke n args) = Cursor.site [] (.invoke n args) := by
  unfold Cursor.site
  split <;> first | rfl | contradiction

mutual
/-- CANDIDATE (round 91 C). **A statement with no nested site and no nested `k23BW` statement
stores to no `barrier_signal` name.** -/
theorem k23_bsFreeS (signals : List Name) : ∀ s : Statement,
    Macro.anyNested (Cursor.site signals) s = Bool.false → Macro.anyNested k23BW s = Bool.false →
      `barrier_signal ∉ s.storeNames
  | .assign dst x, _, h2 => by
    have := anyNested_false_self h2
    simpa [k23BW, Statement.storeNames] using this
  | .update dst _ _, _, h2 => by
    have := anyNested_false_self h2
    simpa [k23BW, Statement.storeNames] using this
  | .invoke n args, h1, h2 => by
    have e1 := anyNested_false_self h1
    have e2 := anyNested_false_self h2
    rw [k23_site_invoke] at e1
    simp only [k23BW, e1] at e2
    simpa [Statement.storeNames] using e2
  | .branch c yes no, h1, h2 => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h1 h2
    simp only [Statement.storeNames, List.mem_append, not_or]
    exact ⟨k23_bsFreeL signals yes h1.1.2 h2.1.2, k23_bsFreeL signals no h1.2 h2.2⟩
  | .loop _ _ _ body, h1, h2 => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h1 h2
    simpa only [Statement.storeNames] using k23_bsFreeL signals body h1.2 h2.2
  | .kernel _ _ body, h1, h2 => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h1 h2
    simpa only [Statement.storeNames] using k23_bsFreeL signals body h1.2 h2.2
  | .role _ body, h1, h2 => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h1 h2
    simpa only [Statement.storeNames] using k23_bsFreeL signals body h1.2 h2.2
  | .whileLoop _ body, h1, h2 => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h1 h2
    simpa only [Statement.storeNames] using k23_bsFreeL signals body h1.2 h2.2
  | .annotate .., _, _ => by simp [Statement.storeNames]
  | .ret _, _, _ => by simp [Statement.storeNames]
  | .assertStatic .., _, _ => by simp [Statement.storeNames]
  | .breakLoop, _, _ => by simp [Statement.storeNames]
  | .continueLoop, _, _ => by simp [Statement.storeNames]

/-- CANDIDATE (round 91 C). `k23_bsFreeS` for a statement list. -/
theorem k23_bsFreeL (signals : List Name) : ∀ l : List Statement,
    Macro.anyNestedList (Cursor.site signals) l = Bool.false → NBS l →
      `barrier_signal ∉ Statement.storeNamesL l
  | [], _, _ => by simp [Statement.storeNamesL]
  | s :: ss, h1, h2 => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h1
    have h2' := nbs_cons.1 h2
    simp only [Statement.storeNamesL, List.mem_append, not_or]
    exact ⟨k23_bsFreeS signals s h1.1 h2'.1, k23_bsFreeL signals ss h1.2 h2'.2⟩
end

mutual
/-- Round 91 C. `anyNested` is monotone in the predicate. -/
theorem k23_anyNested_mono {p q : Statement → Bool} (h : ∀ s, p s = Bool.true → q s = Bool.true) :
    ∀ s : Statement, Macro.anyNested q s = Bool.false → Macro.anyNested p s = Bool.false
  | .branch c yes no, hq => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hq ⊢
    refine ⟨⟨?_, k23_anyNestedL_mono h yes hq.1.2⟩, k23_anyNestedL_mono h no hq.2⟩
    cases e : p (.branch c yes no)
    · rfl
    · exact absurd (h _ e) (by simp [hq.1.1])
  | .loop a b c body, hq => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hq ⊢
    refine ⟨?_, k23_anyNestedL_mono h body hq.2⟩
    cases e : p (.loop a b c body)
    · rfl
    · exact absurd (h _ e) (by simp [hq.1])
  | .kernel a b body, hq => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hq ⊢
    refine ⟨?_, k23_anyNestedL_mono h body hq.2⟩
    cases e : p (.kernel a b body)
    · rfl
    · exact absurd (h _ e) (by simp [hq.1])
  | .role a body, hq => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hq ⊢
    refine ⟨?_, k23_anyNestedL_mono h body hq.2⟩
    cases e : p (.role a body)
    · rfl
    · exact absurd (h _ e) (by simp [hq.1])
  | .whileLoop a body, hq => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hq ⊢
    refine ⟨?_, k23_anyNestedL_mono h body hq.2⟩
    cases e : p (.whileLoop a body)
    · rfl
    · exact absurd (h _ e) (by simp [hq.1])
  | .assign a b, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p (.assign a b)
    · rfl
    · exact absurd (h _ e) (by simp [hq])
  | .annotate a b c, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p (.annotate a b c)
    · rfl
    · exact absurd (h _ e) (by simp [hq])
  | .update a b c, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p (.update a b c)
    · rfl
    · exact absurd (h _ e) (by simp [hq])
  | .invoke a b, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p (.invoke a b)
    · rfl
    · exact absurd (h _ e) (by simp [hq])
  | .ret a, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p (.ret a)
    · rfl
    · exact absurd (h _ e) (by simp [hq])
  | .assertStatic a b, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p (.assertStatic a b)
    · rfl
    · exact absurd (h _ e) (by simp [hq])
  | .breakLoop, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p .breakLoop
    · rfl
    · exact absurd (h _ e) (by simp [hq])
  | .continueLoop, hq => by
    simp only [Macro.anyNested] at hq ⊢
    cases e : p .continueLoop
    · rfl
    · exact absurd (h _ e) (by simp [hq])

theorem k23_anyNestedL_mono {p q : Statement → Bool} (h : ∀ s, p s = Bool.true → q s = Bool.true) :
    ∀ l : List Statement, Macro.anyNestedList q l = Bool.false → Macro.anyNestedList p l = Bool.false
  | [], _ => rfl
  | s :: ss, hq => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hq ⊢
    exact ⟨k23_anyNested_mono h s hq.1, k23_anyNestedL_mono h ss hq.2⟩
end

/-- Round 91 C. No nested stop, so no nested site. -/
theorem k23_noSite_of_noStop {signals : List Name} {s : Statement}
    (h : Macro.anyNested (Unroll.stop signals) s = Bool.false) :
    Macro.anyNested (Cursor.site signals) s = Bool.false :=
  k23_anyNested_mono (fun t ht => by simp [Unroll.stop, ht]) s h

theorem walkL_recA (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Unroll.stop signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, Macro.anyNested (Unroll.stop signals) s = Bool.false → P K after →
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
      next h1 => exact step _ _ _ (by simpa [Macro.anyNested, h0'] using h1) hss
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
      next h1 => exact step _ _ _ (by simpa using h1) hss
    all_goals
      simp only [Unroll.walkS, Unroll.plain, Unroll.dynamicCells?]
      split
      next h => exact leaf _ _ h
      next h0 =>
      split
      · exact fail _ _
      next h1 => exact step _ _ _ (by simpa using h1) hss


/-! ## Round 91 C: the walk's store frame for the start names without `barrier_signal` -/

/-- Round 91 C. A cell that is not a global `barrier_signal` cell. -/
def QB (p : Addr) : Prop := (∀ q, p.space ≠ .global q) ∨ p.region ≠ ⟨"barrier_signal"⟩

theorem qb_baseClosed : BaseClosed QB := by
  rintro p q hs hr (h | h)
  · exact .inl fun q' => hs ▸ h q'
  · exact .inr (hr ▸ h)

theorem qb_local (p : Addr) (h : ∀ q, p.space ≠ .global q) : QB p := .inl h

/-- Round 91 C. The word `k23W00` is a global `barrier_signal` cell. -/
theorem not_qb_w00 : ¬ QB k23W00 := by
  rw [k23W00_eq]
  rintro (h | h)
  · exact h 0 rfl
  · exact h rfl

/-- Round 91 C. A name list without `barrier_signal`. -/
def bsNames (L : List Name) : List Name := L.filter (· != `barrier_signal)

theorem bsNames_sub {l L : List Name} (h1 : l ⊆ L) (h2 : `barrier_signal ∉ l) : l ⊆ bsNames L := by
  intro x hx
  simp only [bsNames, List.mem_filter, bne_iff_ne, ne_eq]
  exact ⟨h1 hx, fun e => h2 (e ▸ hx)⟩

/-- CANDIDATE (round 91 C). **The list walk of `NBS` code keeps `StoreHome` and writes only `QB`
cells**, for the names `L` without `barrier_signal`, when the code stores only to names in `L`:
every statement the walk runs whole has no nested site (`walkL_recA`), so it stores to no
`barrier_signal` name (`k23_bsFreeS`). -/
theorem walkL_bsStores {L : List Name} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library}
    (hk : ContractsStore (bsNames L) QB ctx lib) :
    ∀ (l after : List Statement) (K : Walk),
      (Statement.storeNamesL after ⊆ L → NBS after → WalkStores (bsNames L) QB K) →
      Statement.storeNamesL (l ++ after) ⊆ L → NBS (l ++ after) →
        WalkStores (bsNames L) QB (Unroll.walkL ctx signals chk l after K lib) := by
  intro l after K hK hN hB
  refine walkL_recA ctx signals chk lib
    (fun W l => Statement.storeNamesL l ⊆ L → NBS l → WalkStores (bsNames L) QB W)
    (fun _ _ _ _ _ => WalkStores.leaf _ _)
    (fun e _ _ _ => WalkStores.fail e)
    (fun s _ _ hs hK hN hB => WalkStores.seq
      (stmtFx_stores qb_baseClosed qb_local ctx hk s
        (bsNames_sub (fun _ h => hN (by simp [Statement.storeNamesL, h]))
          (k23_bsFreeS signals s (k23_noSite_of_noStop hs) (nbs_cons.1 hB).1)))
      (hK (fun _ h => hN (by simp [Statement.storeNamesL, h])) (nbs_tail hB)))
    (fun c yes no after K k _ hb hv hP hN hB => ?_)
    (fun s after K l i B _ hd hK hBw hN hB => WalkStores.cond fun vs _ =>
      Unroll.dynK_stores (hK (fun _ h => hN (by simp [Statement.storeNamesL, h])) (nbs_tail hB))
        (hBw (fun _ h => hN (by simp [Statement.storeNamesL, Unroll.dynamicCells?_storeNames hd h]))
          (nbs_dynamic hd (nbs_cons.1 hB).1)) vs)
    (fun _ _ => WalkStores.leaf _ _) l after K hK hN hB
  refine WalkStores.cond fun v _ => ?_
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'
    rw [hb]
    obtain ⟨h1, h2⟩ := nbs_cons.1 hB
    obtain ⟨hy, hn⟩ := nbs_branch h1
    refine hP b (fun x hx => hN ?_) (nbs_append.2 ⟨?_, h2⟩)
    · rw [Statement.storeNamesL_append] at hx
      simp only [Statement.storeNamesL, Statement.storeNames, List.mem_append] at hx ⊢
      cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at hx <;> tauto
    · cases b
      · simpa using hn
      · simpa using hy
  · rw [hv v fun b h => hv' ⟨b, h⟩]
    exact WalkStores.fail _

/-- Round 91 C. `checkedEffect_stores` with the store names of the local prefix only. -/
theorem checkedEffect_bsStores {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
    (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsStore N Q ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : Statement.storeNamesL p.code ⊆ N) :
    FxStores N Q (p.checkedEffect ctx layout lib) := by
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
    exact FxStores.seq (writeback_stores hL _ _) (stmtsFx_stores hQ hL ctx hk _ hN)

/-- CANDIDATE (round 91 C). **The walk of a cursor with `NBS` code keeps `StoreHome` and writes
only `QB` cells**, for the names `L` without `barrier_signal`, when the code stores only to names
in `L`. In the flat case the local prefix has no nested site, so it stores to no
`barrier_signal` name either. -/
theorem walk_bsStores {L : List Name} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsStore (bsNames L) QB ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : Statement.storeNamesL p.todo ⊆ L) (hB : NBS p.todo) :
    WalkStores (bsNames L) QB (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · exact WalkStores.seq (writeback_stores qb_local _ _)
      (walkL_bsStores hk p.todo [] _ (fun _ _ => WalkStores.leaf _ _) (by simpa using hN)
        (by simpa using hB))
  · rename_i hc
    have hB' : NBS p.code := by
      have h0 := hB
      rw [Cursor.todo_split] at h0
      exact (nbs_append.1 h0).1
    have hcode : Statement.storeNamesL p.code ⊆ bsNames L :=
      bsNames_sub (fun _ h => hN (Statement.storeNamesL_takeWhile _ _ h))
        (k23_bsFreeL p.signals p.code (by simpa using hc) hB')
    have h := checkedEffect_bsStores qb_baseClosed qb_local hk layout p hcode
    refine ⟨fun f f' hs hr => ?_, h.writes⟩
    obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
    obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
    exact h.keeps f g₀ hs hg₀

/-! ## Round 91 C: the invariant at the reachable program states -/

/-- CANDIDATE (round 91 C). **The start code satisfies `NBS`** (by `decide`). -/
theorem k23StartTodo_nbs (N E C A T r tx : Nat) : NBS (k23StartTodo N E C A T r tx) := by
  have e : Macro.anyNestedList k23BW (k23StartTodo N E C A T r tx) =
      Macro.anyNestedList k23BW (k23StartTodo 0 0 0 0 0 0 0) := rfl
  unfold NBS
  rw [e]
  decide +kernel

/-- Round 91 C. The start frame binds the start names other than `barrier_signal` to buffers
outside the `barrier_signal` region. -/
theorem genK23_start_storeHomeBS {N E C T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    StoreHome (bsNames k23StartNames) QB (wFrame r bx tx fr).names := by
  intro n reg hm hn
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
      all_goals first | (right; simp [view]; done) | (exfalso; simp [bsNames] at hn)

/-- Round 91 C. **The cursor invariant**: `NBS` code, and the start names other than
`barrier_signal` bound outside the `barrier_signal` region. -/
def K23BSInv (p : Cursor) : Prop := NBS p.todo ∧ StoreHome (bsNames k23StartNames) QB p.names

/-- CANDIDATE (round 91 C). The invariant at every start cursor of every thread of every CTA. -/
theorem genK23_start_bs (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    K23BSInv p := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact ⟨k23StartTodo_nbs N E C A T r tx, genK23_start_storeHomeBS hf⟩

/-- Round 91 C. `ContractsStore` for the K23 per-thread library and the `QB` frame. -/
theorem genLib_bsStores (plan : Ops.FillPlan) (N E C T r bx tx : Nat) :
    ContractsStore (bsNames k23StartNames) QB (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) :=
  threadLibraryAt_contractsStore qb_baseClosed _ (genArgs N E C T r bx tx).worker.mode
    (genArgs N E C T r bx tx).worker.support (genArgs N E C T r bx tx).worker.rounding plan

/-- CANDIDATE (round 91 C). **One program step keeps the invariant**, at a cursor with
`K23NTInv`, `NCL` code and `namesCut` sites. -/
theorem genK23_next_bs (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : K23NTInv k23StartNames p) (hb : K23BSInv p) (hc : NCL p.todo)
    (hsite : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr →
      ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true) :
    Cursor.Conts K23BSInv ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : StoreHome (bsNames k23StartNames) QB fr.1.names :=
      (walk_bsStores (genLib_bsStores plan N E C T r bx tx) _ p hi.1 hb.1).keeps
        (p.frame σ) fr.1 hb.2 (by show Prod.fst <$> _ = _; rw [hr]; rfl)
    have hB : NBS fr.2 := walk_bs _ p hb.1 (p.frame σ) fr.1 fr.2 hr
    have hC : NCL fr.2 := walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have h1 := cutIn_bs (p := Nested.resume p fr.2) hB hC hcut
      have h2 := Unroll.cutIn_names (hsite fr hr) hcut
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => ⟨h1 vs q hq, (h2 vs q hq).storeHome hs⟩

/-- Round 91 C. The invariant at a program state. -/
def K23CurBS : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → K23BSInv p
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → K23BSInv p

/-- CANDIDATE (round 91 C). **The invariant at every reachable program state** of every thread
of every CTA, with no premise but the size bound. -/
theorem genK23_reach_bs (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurBS c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_bs plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_bs plan N E C T r bx tx σ (genK23_hinv plan env σ₀ hN _ p hpc) (ih p rfl)
        (genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl)
        (fun fr hw => genK23_siteNames plan env σ₀ hN r bx tx hr hbx htx p σ fr hpc hw)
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

/-! ## Round 91 C: `K23SegBS` and `K23SigFrame` -/

/-- CANDIDATE (round 91 C). **`K23SegBS` holds**, with no premise but the size bound: no
reachable segment of any thread writes `k23W00`. -/
theorem genK23_segBS (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23SegBS (genK23Launch plan env σ₀ N E C A T) := by
  intro a pc h m hq
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  rw [genK23_program plan env σ₀ hr hbx htx] at hq
  cases pc with
  | error e => simp [Unroll.program] at hq
  | ok p =>
    have hi := genK23_hinv plan env σ₀ hN _ p h
    have hb := genK23_reach_bs plan env σ₀ hN hr hbx htx h p rfl
    have hw := walk_bsStores (genLib_bsStores plan N E C T r bx tx)
      (genArgs N E C T r bx tx).signalRegion p hi.1 hb.1
    exact not_qb_w00 (hw.writes { p.frame (.single default) with memory := m } hb.2 _ hq)

/-- CANDIDATE (round 91 C). **`K23SigFrame` from `K23Range` alone**: `genK23_sigFrame_ofR` with
`genK23_segBS`. -/
theorem genK23_sigFrame_R (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) : K23SigFrame (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_sigFrame_ofR plan env σ₀ hN hS hP hNE hro hR (genK23_segBS plan env σ₀ hN)

/-- CANDIDATE (round 91 C). **`K23SigFrame` at `N = 2` on `sigNat (itrBool oneMem)`, with no
premise.** -/
theorem genK23_N2_sigOne_frameT (e : Dist.Launch Unit) (σ₀ : DistState) :
    K23SigFrame (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (sigNat (itrBool oneMem)) :=
  genK23_N2_sigOne_frame e σ₀ (genK23_segBS _ _ σ₀ (by unfold int32Limit; omega))

/-- CANDIDATE (round 91 C). **The round 89 C refutation with no premise**: on `itrBool oneMem`,
no run of the `N = 2` launch has a CTA 0 `DD:70` return in its trace. -/
theorem genK23_N2_itrOne_tr_falseT (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False :=
  genK23_N2_itrOne_tr_falseS e σ₀ (genK23_segBS _ _ σ₀ (by unfold int32Limit; omega)) run hr tr

/-- CANDIDATE (round 91 C). **The `DD:70` release step of thread `(0, 0, 0)` on
`sigNat (itrBool oneMem)` with no segment premise.** -/
theorem genK23_N2_sigOne_release_stepT (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched c)
    (hn : k23Rel00 ∉ c.trace)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : c.pc (genAgent 0 0 0) = some (.waiting ⟨k23Rel00.1, k23Rel00.2, .noValue⟩ [] k)) :
    ∃ c', step (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) c (.agent (genAgent 0 0 0)) c' ∧
      k23Rel00 ∈ c'.trace ∧ c'.mem.cell k23W00 = .of .nat 1 :=
  genK23_N2_sigOne_release_step e σ₀ (genK23_segBS _ _ σ₀ (by unfold int32Limit; omega)) run hn hpc



/-! ## Round 91 C (step 2): segment and singleton-group steps, uniform in the thread

`Home` names (every bound buffer is `AccessibleAt` for the thread) hold at every reachable
program state of every thread (`genK23_reach_home`), so every footprint cell of a reachable
segment is accessible (`genK23_seg_home`). With no initiation in any run (`genK23_noInit_trace`),
no cell is in flight. So in every run of the generated launch, from every memory, a thread at a
ready cursor whose next step is a group takes its segment step (`genK23_segment_step`), and a
thread waiting on a singleton group whose member fires takes its group step
(`genK23_fire1_step`). At `N = 2`, every CTA 0 thread at its `.ok` start takes the segment step to
its `DD:61` arrival and fires that arrival (`genK23_N2_cta0_arrive61`). -/

/-- Round 91 C. A run followed by one step. -/
theorem Run.k23_snoc {P : Type} {l : Launch P} {s t u : Config P} {xs : Schedule} {c : Choice}
    (r : Run l s xs t) (st : step l t c u) : Run l s (xs ++ [c]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st' _ ih => exact .cons st' (ih st)

/-- Round 91 C. `Home` at a program state. -/
def K23CurHome (symm : VeriTile.Triton.RegionName → Bool) (a : Agent) :
    VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → Expr.Home symm a p.names
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → Expr.Home symm a p.names

/-- CANDIDATE (round 91 C). One program step keeps `Home`, at a cursor with `namesCut` sites. -/
theorem genK23_next_home (symm : VeriTile.Triton.RegionName → Bool) (plan : Ops.FillPlan)
    (N E C T r bx tx : Nat) {p : Cursor} (σ : DistState)
    (hh : Expr.Home symm (genAgent r bx tx) p.names)
    (hsite : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr →
      ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true) :
    Cursor.Conts (fun q => Expr.Home symm (genAgent r bx tx) q.names) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : Expr.Home symm (genAgent r bx tx) fr.1.names :=
      Unroll.walk_keeps (ctx := (genArgs N E C T r bx tx).worker) (lib := genLib plan N E C T r bx tx)
        (threadLibraryAt_contractsHome symm _ _ _ _ plan) (thread_allocsScoped _ _ _) _ p hh hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have h2 := Unroll.cutIn_names (hsite fr hr) hcut
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => (h2 vs q hq).home hs

/-- CANDIDATE (round 91 C). **`Home` at every reachable program state** of every thread of every
CTA, for every `symm`, with no premise but the size bound. -/
theorem genK23_reach_home (symm : VeriTile.Triton.RegionName → Bool) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) :
    K23CurHome symm (genAgent r bx tx) c := by
  induction h with
  | start h =>
    intro p hp; subst hp
    obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
    exact genK23_start_home symm hf
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_home symm plan N E C T r bx tx σ (ih p rfl)
        (fun fr hw => genK23_siteNames plan env σ₀ hN r bx tx hr hbx htx p σ fr hpc hw)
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

/-- CANDIDATE (round 91 C). **Every footprint cell of a reachable segment is accessible** to its
thread. -/
theorem genK23_seg_home (symm : VeriTile.Triton.RegionName → Bool) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ₀ : DistState) {N E C A T : Nat} (hN : N < int32Limit)
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p))) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).reads σ ∪
        (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      AccessibleAt symm (genAgent r bx tx) q := by
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact Unroll.program_segment_home (symm := symm) (ctx := (genArgs N E C T r bx tx).worker)
    (lib := genLib plan N E C T r bx tx) (threadLibraryAt_contractsHome symm _ _ _ _ plan)
    (thread_allocsScoped _ _ _) _ p (genK23_reach_home symm plan env σ₀ hN hr hbx htx h p rfl) σ

/-- CANDIDATE (round 91 C). **The segment step, uniform in the thread.** In every run of the
generated launch from every memory, a thread at a ready cursor whose next step at the current
memory is a group takes its segment step: the thread then waits on that group, the trace and the
pending list are unchanged, and no other thread's program state changes. -/
theorem genK23_segment_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hpc : c.pc (genAgent r bx tx) = some (.ready (.ok p)))
    {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hn : ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok p) c.mem = .emitGroup h t k) :
    ∃ c', step (genK23Launch plan env σ₀ N E C A T) c (.agent (genAgent r bx tx)) c' ∧
      c'.pc (genAgent r bx tx) = some (.waiting h t k) ∧ c'.trace = c.trace ∧ c'.pending = c.pending ∧
      ∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b := by
  have hreach := (run_reach run).1 _ _ hpc
  have hrun : ∃ τ, (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).run
      c.mem = some τ := by
    rw [genK23_program plan env σ₀ hr hbx htx] at hn ⊢
    revert hn
    show (((Unroll.walk _ _ p _).run (p.frame c.mem) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ → _
    cases hw : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
        (genLib plan N E C T r bx tx)).run (p.frame c.mem) with
    | error e => intro hn; simp [bind, Except.bind, Except.toOption] at hn
    | ok fr =>
      intro _
      exact ⟨fr.1.memory, by
        show (Prod.fst <$> (Unroll.walk _ _ p _).run (p.frame c.mem)).toOption.map (·.memory) = _
        rw [hw]; rfl⟩
  obtain ⟨τ, hτ⟩ := hrun
  have hfl := k23_not_inFlight (genK23_noInit_trace plan env σ₀ hN run)
  refine ⟨_, .segment hpc rfl ?_ (fun q hq => ⟨genK23_seg_home _ plan env σ₀ hN hr hbx htx hreach c.mem q hq,
    hfl q⟩) hτ, ?_, ?_, rfl, fun b hb => ?_⟩
  · rw [genK23_program plan env σ₀ hr hbx htx]; rfl
  · simp [hn, Next.cursor]
  · simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  · simp [Function.update_of_ne hb]

/-- CANDIDATE (round 91 C). **The step of a singleton group, uniform in the thread.** In every
run of the generated launch from every memory, an agent waiting on a one-member group of its
own, whose member is accessible to its actor and fires, takes the group step: the member goes
into the trace, the memory is the one the member's firing leaves, and the agent is ready at the
continuation. -/
theorem genK23_fire1_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {a : Agent} {x : Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : c.pc a = some (.waiting x [] k)) (hown : x.actor.within a)
    (hacc : x.event.AccessibleBy (genK23Launch plan env σ₀ N E C A T).symm x.actor)
    {mem : DistState} {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell}
    (hf : Fire (genK23Launch plan env σ₀ N E C A T) c.toMachine x mem pend v) :
    ∃ c', step (genK23Launch plan env σ₀ N E C A T) c (.agent a) c' ∧
      c'.trace = c.trace ++ [(x.actor, x.event)] ∧ c'.mem = mem ∧ c'.pending = pend ∧
      c'.pc a = some (.ready (k [v])) ∧ ∀ b, b ≠ a → c'.pc b = c.pc b := by
  have hpend := genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) run
  have hfl := k23_not_inFlight (genK23_noInit_trace plan env σ₀ hN run)
  have g : FireGroup (genK23Launch plan env σ₀ N E C A T) a c.toMachine [x] _ _ :=
    .cons hacc (fun _ p _ _ => hfl p)
      (by rintro (⟨old, hold, -⟩ | ⟨-, old, hold, -⟩) <;> simp [hpend] at hold)
      hf (.nil _)
  refine ⟨_, .fire hpc (fun y hy => by simp only [List.mem_singleton] at hy; subst hy; exact hown) g,
    ?_, rfl, rfl, by simp, fun b hb => by simp [Function.update_of_ne hb]⟩
  have h2 := FireGroup.k23Trace g
  rw [List.map_singleton] at h2
  exact h2

/-- CANDIDATE (round 91 C). **At `N = 2`, every CTA 0 thread at its `.ok` start cursor takes its
start segment step and fires its `DD:61` arrival**, in every run from every memory, uniformly in
the rank `r < 2` and the thread `tx < 128`. After the two steps the thread is ready at the
`DD:61` return cursor `q61`, the trace has gained the arrival, and no other thread's program
state has changed. The `.ok` start (`hs`) is a premise. -/
theorem genK23_N2_cta0_arrive61 (e : Dist.Launch Unit) (σ₀ : DistState) {σ : DistState}
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial σ) sched c)
    {r tx : Nat} (hr : r < 2) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).start (genAgent r 0 tx) = some (.ok p))
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok p))) :
    ∃ c₁ c₂, step (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) c (.agent (genAgent r 0 tx)) c₁ ∧
      step (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) c₁ (.agent (genAgent r 0 tx)) c₂ ∧
      c₂.trace = c.trace ++ [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * 2) 0)] ∧
      c₂.pc (genAgent r 0 tx) = some (.ready (.ok (q61 (factFrame 2 2 1 1 1 r tx c.mem none)))) ∧
      ∀ b, b ≠ genAgent r 0 tx → c₂.pc b = c.pc b := by
  have hN : (2 : Nat) < int32Limit := by unfold int32Limit; omega
  obtain ⟨h1, -⟩ := genK23_cta0_chain k23ScalarPin k23N2Plan (k23N2Env e) σ₀ k23N2_sizes hr htx hs
    c.mem c.mem c.mem
  obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step k23N2Plan (k23N2Env e) σ₀ hN run hr
    (by omega) htx hpc h1
  have run1 := Run.k23_snoc run st1
  obtain ⟨c₂, st2, ht2, -, -, hp2, ho2⟩ := genK23_fire1_step k23N2Plan (k23N2Env e) σ₀ hN run1 hp1
    (by simp [genAgent, Agent.within])
    (by simp [BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter])
    (Fire.bump (l := genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (s := c₁.toMachine)
      (genAgent r 0 tx) _ _ (fun _ => rfl))
  refine ⟨c₁, c₂, st1, st2, ?_, hp2, fun b hb => (ho2 b hb).trans (ho1 b hb)⟩
  rw [ht2, ht1]


#axiomsClean nbs_nil
#axiomsClean nbs_cons
#axiomsClean nbs_tail
#axiomsClean nbs_append
#axiomsClean nbs_unit
#axiomsClean nbs_units
#axiomsClean nbs_replayable
#axiomsClean nbs_dynamic
#axiomsClean nbs_branch
#axiomsClean nbs_dropWhile
#axiomsClean resolveSt_bs
#axiomsClean resolveLd_bs
#axiomsClean resolveWait_bs
#axiomsClean resolveBlockBarrier_bs
#axiomsClean resolveRendezvous_bs
#axiomsClean guardCut_bs
#axiomsClean resolveCut_bs
#axiomsClean cutAfter_bs
#axiomsClean dynK_bs
#axiomsClean leaf_bs
#axiomsClean walkL_bs
#axiomsClean walk_bs
#axiomsClean cutIn_bs
#axiomsClean k23_site_invoke
#axiomsClean k23_bsFreeS
#axiomsClean k23_bsFreeL
#axiomsClean k23_anyNested_mono
#axiomsClean k23_anyNestedL_mono
#axiomsClean k23_noSite_of_noStop
#axiomsClean walkL_recA
#axiomsClean qb_baseClosed
#axiomsClean qb_local
#axiomsClean not_qb_w00
#axiomsClean bsNames_sub
#axiomsClean walkL_bsStores
#axiomsClean checkedEffect_bsStores
#axiomsClean walk_bsStores
#axiomsClean k23StartTodo_nbs
#axiomsClean genK23_start_storeHomeBS
#axiomsClean genK23_start_bs
#axiomsClean genLib_bsStores
#axiomsClean genK23_next_bs
#axiomsClean genK23_reach_bs
#axiomsClean genK23_segBS
#axiomsClean genK23_sigFrame_R
#axiomsClean genK23_N2_sigOne_frameT
#axiomsClean genK23_N2_itrOne_tr_falseT
#axiomsClean genK23_N2_sigOne_release_stepT
#axiomsClean Run.k23_snoc
#axiomsClean genK23_next_home
#axiomsClean genK23_reach_home
#axiomsClean genK23_seg_home
#axiomsClean genK23_segment_step
#axiomsClean genK23_fire1_step
#axiomsClean genK23_N2_cta0_arrive61
#print axioms genK23_segBS
#print axioms genK23_N2_itrOne_tr_falseT
#print axioms genK23_N2_cta0_arrive61

end VeriTile.Bench.DeepEP.GeneratedK23
