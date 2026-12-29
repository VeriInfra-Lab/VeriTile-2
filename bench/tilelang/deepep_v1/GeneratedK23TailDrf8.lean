import bench.tilelang.deepep_v1.GeneratedK23TailDrf7

/-! # #2597 K23, round 97 B: the cell footprint of `DD:73`–`DD:86` (`K23Foot1` proved)

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. It imports round 96 B
(`GeneratedK23TailDrf7`).

**Cell footprints.** `FxIn P P' R W F`: from a frame in `P`, `F` ends in a frame in `P'`, loads only
cells in `R` and stores only cells in `W`. It composes over `Fx.seq` (`FxIn.seq`), branches whose
condition is fixed on `P` (`FxIn.branch`) and serial loops over frames that differ only in memory
(`FxIn.loop`). Unlike the name-level `FxStores`, `R` and `W` may pin single cells.

**`K23Foot1`.** `genK23_foot1`: the segment of the cursor after the patched `74` return is
`DD:73`–`DD:86` (`prefix73`, `expert80`). Under the guards `tx < N` (`DD:73`), `tx == rank`
(`DD:77`) and `tx < E / N` (`DD:80`), with the loop binders `i ∈ [1, N)` and `[0, N)`:
- it loads and stores column `tx` of `per_rank_buffer` (`prbAddr N r tx j`, `j < N`);
- it stores `moe_recv_counter_mapped` only on thread `tx = rank`;
- it stores cell `tx` of `moe_recv_expert_counter_mapped`;
- it loads `per_expert_buffer` (a `k23RO` buffer);
- every other cell is the thread's `sum` allocation (`LocT r 0 tx`).
That is the phase-1 footprint `K23PhFoot … r 1 tx`.

**DRF.** `genK23_noRace_allH`, `genK23_noRace_segAllH`: `genK23_noRace_allG`/`_segAllG` with
`K23Foot1` discharged, so the seven premises of `genK23_noRace_segR` plus one named premise,
`K23PlainFoot`.

**`K23PlainFoot` is not proved here.** What it still needs (round 97 B hand-back on #2597):
- a code-level walk footprint. Every walk footprint lemma available (`walk_stores`, `walk_rdR`,
  `walk_pin`) bounds a walk by the names of the whole `p.todo`; the `todo` of a plain cursor still
  holds `DD:73`–`DD:97`, which name `per_rank_buffer` and the other `k23ShN` buffers;
- copies of the store and read footprint chains in which the allocation case uses
  `genK23_alloc_locT` instead of "every non-global cell";
- an invariant that names outside `k23ShN` are never bound to a `k23ShN` buffer.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Cell footprints of an effect -/

/-- Round 97. From a frame in `P`, `F` ends in a frame in `P'`, loads only cells in `R` and stores
only cells in `W`. -/
structure FxIn (P P' : Expr.Frame → Prop) (R W : Addr → Prop) (F : Fx) : Prop where
  keeps : ∀ f g, P f → F.run f = .ok g → P' g
  reads : ∀ f, P f → ∀ p ∈ F.reads f, R p
  writes : ∀ f, P f → ∀ p ∈ F.writes f, W p

namespace FxIn
variable {P P1 P2 : Expr.Frame → Prop} {R W : Addr → Prop}

theorem ok (h : ∀ f, P f → P1 f) : FxIn P P1 R W Fx.ok :=
  ⟨fun f g hf e => by cases e; exact h f hf, fun _ _ p hp => by simp [Fx.ok] at hp,
    fun _ _ p hp => by simp [Fx.ok] at hp⟩

theorem seq {A B : Fx} (hA : FxIn P P1 R W A) (hB : FxIn P1 P2 R W B) : FxIn P P2 R W (Fx.seq A B) where
  keeps f g h e := by
    obtain ⟨g1, h1, h2⟩ := bind_ok90 e
    exact hB.keeps _ _ (hA.keeps _ _ h h1) h2
  reads f h p hp := by
    simp only [Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hA.reads f h p hp
    · split at hp
      · rename_i g hg; exact hB.reads g (hA.keeps f g h hg) p hp
      · simp at hp
  writes f h p hp := by
    simp only [Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hA.writes f h p hp
    · split at hp
      · rename_i g hg; exact hB.writes g (hA.keeps f g h hg) p hp
      · simp at hp

/-- Round 97. A branch whose condition is the same boolean `b` on every frame of `P`. -/
theorem branch {ctx : Worker} {lib : Ops.Library} {c : Value} {yes no : List Statement} (b : Bool)
    (he : ∀ f, P f → Expr.eval f c = .ok (.boolean b)) (hr : ∀ f, P f → ∀ p ∈ Expr.evalReads f c, R p)
    (hy : b = Bool.true → FxIn P P1 R W (stmtsFx ctx yes lib))
    (hn : b = Bool.false → FxIn P P1 R W (stmtsFx ctx no lib)) :
    FxIn P P1 R W (stmtFx ctx (.branch c yes no) lib) := by
  have hX : FxIn P P1 R W (if b then stmtsFx ctx yes lib else stmtsFx ctx no lib) := by
    cases b
    · exact hn rfl
    · exact hy rfl
  have e : ∀ f, P f → (stmtFx ctx (.branch c yes no) lib).run f =
      (if b then stmtsFx ctx yes lib else stmtsFx ctx no lib).run f ∧
      (stmtFx ctx (.branch c yes no) lib).reads f =
      Expr.evalReads f c ∪ (if b then stmtsFx ctx yes lib else stmtsFx ctx no lib).reads f ∧
      (stmtFx ctx (.branch c yes no) lib).writes f =
      (if b then stmtsFx ctx yes lib else stmtsFx ctx no lib).writes f := by
    intro f hf
    refine ⟨?_, ?_, ?_⟩
    all_goals simp only [stmtFx, Fx.cond, he f hf]
    all_goals rfl
  refine ⟨fun f g hf h => ?_, fun f hf p hp => ?_, fun f hf p hp => ?_⟩
  · rw [(e f hf).1] at h; exact hX.keeps f g hf h
  · rw [(e f hf).2.1] at hp
    rcases hp with hp | hp
    · exact hr f hf p hp
    · exact hX.reads f hf p hp
  · rw [(e f hf).2.2] at hp; exact hX.writes f hf p hp

end FxIn

namespace FxIn
variable {P : Expr.Frame → Prop} {R W : Addr → Prop}

/-- Round 97. A serial loop: its iterations change only the memory, so `P` is kept if it depends
on the names; the header loads cells of `R`; each iteration, at each memory, stays in `R` and `W`. -/
theorem loop {ctx : Worker} {lib : Ops.Library} {s : Statement} {l : LoopForm} {body : List Statement}
    (hs : stmtFx ctx s lib = Fx.cond (loopPlan · l) (planReads · l)
        (fun plan => Fx.iter (fun b => Fx.scope b (stmtsFx ctx body lib)) plan))
    (hP : ∀ f (m : DistState), P f → P {f with memory := m})
    (hpr : ∀ f, P f → ∀ p ∈ planReads f l, R p)
    (hb : ∀ f plan, P f → loopPlan f l = .ok plan → ∀ x ∈ plan, ∀ m : DistState,
      (∀ p ∈ (stmtsFx ctx body lib).reads ⟨m, x ++ f.names, x.map Prod.fst ++ f.fixed, f.floats⟩, R p) ∧
      (∀ p ∈ (stmtsFx ctx body lib).writes ⟨m, x ++ f.names, x.map Prod.fst ++ f.fixed, f.floats⟩, W p)) :
    FxIn P P R W (stmtFx ctx s lib) := by
  rw [hs]
  refine ⟨fun f g hf h => ?_, fun f hf p hp => ?_, fun f hf p hp => ?_⟩
  · obtain ⟨plan, -, h2⟩ := bind_ok90 h
    obtain ⟨m, rfl⟩ := iter_scope_shape _ plan f g h2
    exact hP f m hf
  · simp only [Fx.cond, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hpr f hf p hp
    · split at hp
      · rename_i plan hpl
        exact iter_scope_reads _ R f plan f.memory
          (fun x hx m' q hq => (hb f plan hf hpl x hx m').1 q hq) p hp
      · simp at hp
  · simp only [Fx.cond] at hp
    split at hp
    · rename_i plan hpl
      exact iter_scope_writes _ W f plan f.memory
        (fun x hx m' q hq => (hb f plan hf hpl x hx m').2 q hq) p hp
    · simp at hp

end FxIn

/-- Round 97. A one-statement list has the footprint of its statement. -/
theorem stmts1_acc {ctx : Worker} {lib : Ops.Library} {s : Statement} {G : Expr.Frame} {p : Addr} :
    (p ∈ (stmtsFx ctx [s] lib).reads G → p ∈ (stmtFx ctx s lib).reads G) ∧
    (p ∈ (stmtsFx ctx [s] lib).writes G → p ∈ (stmtFx ctx s lib).writes G) := by
  constructor <;>
  · intro h
    simp only [stmtsFx, Fx.seq, Set.mem_union] at h
    rcases h with h | h
    · exact h
    · split at h <;> simp [Fx.ok] at h

open private Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
/-- Round 97. The cell a one-index access selects, in range. -/
theorem indexCell_idx1e {g : Expr.Frame} {n : Name} {v : Expr.Region} {L i : Nat} {iv : Value}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [L])
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hiL : i < L) :
    Expr.indexCell g n [.atIndex iv] = {{v.base with offset := v.base.offset + i}} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax
  subst hax
  have hiL' : (i : Int) < L := by exact_mod_cast hiL
  unfold Expr.indexCell
  simp only [Expr.subscripts, hi]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiL',
    bind, Except.bind, pure, Except.pure]

open private Expr.lookupView from VeriTile.TileLang.DSL.Expr in
/-- Round 97. Every cell `n[…]` selects lies in the space and region of the buffer `n` names. -/
theorem indexCell_space {g : Expr.Frame} {n : Name} {v : Expr.Region} {cs : List Index} {p : Addr}
    (hb : g.names.lookup n = some (.region v)) (hp : p ∈ Expr.indexCell g n cs) :
    p.space = v.base.space ∧ p.region = v.base.region := by
  have hv : Expr.lookupView g n = .ok v := by simp [Expr.lookupView, hb]
  unfold Expr.indexCell at hp
  split at hp
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hp
    subst hp
    simp only [hv, bind, Except.bind] at hd
    split at hd
    · cases hd
    · exact Expr.select_base hd
  · simp at hp


theorem stmtsFx_cons97 {ctx : Worker} {lib : Ops.Library} (s : Statement) (ss : List Statement) :
    stmtsFx ctx (s :: ss) lib = Fx.seq (stmtFx ctx s lib) (stmtsFx ctx ss lib) := by simp only [stmtsFx]

theorem stmtsFx_nil97 {ctx : Worker} {lib : Ops.Library} : stmtsFx ctx [] lib = Fx.ok := by simp only [stmtsFx]

/-! ## `DD:73`–`DD:86` at the cell level -/

/-- Round 97. The names `SegNames` reads. -/
def k23SegN : List Name :=
  [`tx, `num_ranks, `rank, `num_local_experts, `expert_alignment, `per_rank_buffer, `per_expert_buffer,
   `moe_recv_counter_mapped, `moe_recv_expert_counter_mapped, SyncCut.threadsName]

theorem segNames_from97 {ns : List Name} {f g : Expr.Frame} {N E A r tx : Nat} (h : NamesFrom ns f g)
    (hs : SegNames N E A r tx f.names) (hn : ∀ x ∈ k23SegN, x ∉ ns) : SegNames N E A r tx g.names :=
  ⟨(h.lookup (hn _ (by simp [k23SegN]))).trans hs.tx, (h.lookup (hn _ (by simp [k23SegN]))).trans hs.nr,
   (h.lookup (hn _ (by simp [k23SegN]))).trans hs.rk, (h.lookup (hn _ (by simp [k23SegN]))).trans hs.nle,
   (h.lookup (hn _ (by simp [k23SegN]))).trans hs.ea, (h.lookup (hn _ (by simp [k23SegN]))).trans hs.prb,
   (h.lookup (hn _ (by simp [k23SegN]))).trans hs.peb, (h.lookup (hn _ (by simp [k23SegN]))).trans hs.mrc,
   (h.lookup (hn _ (by simp [k23SegN]))).trans hs.mrec, (h.lookup (hn _ (by simp [k23SegN]))).trans hs.thr⟩

/-- Round 97. The loads of `DD:73`–`DD:86`: the thread's local cells, a `k23RO` buffer of rank `r`,
or column `tx` of `per_rank_buffer`. -/
def k23Rd1 (N r tx : Nat) (p : Addr) : Prop :=
  LocT r 0 tx p ∨ (p.space = .global r ∧ (p.region ∈ k23RO ∨ (tx < N ∧ ∃ j < N, p = prbAddr N r tx j)))

/-- Round 97. The stores of `DD:73`–`DD:86`: the thread's local cells, column `tx` of
`per_rank_buffer`, `moe_recv_counter_mapped` on thread `rank`, cell `tx` of
`moe_recv_expert_counter_mapped`, all of rank `r`. -/
def k23Wr1 (N r tx : Nat) (p : Addr) : Prop :=
  LocT r 0 tx p ∨ (p.space = .global r ∧ ((tx < N ∧ ∃ j < N, p = prbAddr N r tx j) ∨
    (p.region = ⟨"moe_recv_counter_mapped"⟩ ∧ tx = r) ∨
    (p.region = ⟨"moe_recv_expert_counter_mapped"⟩ ∧ p.offset = tx)))

/-- Round 97. The frames of the `DD:80` body after the `sum` allocation. -/
def K23SumF (N E C A T r tx : Nat) (f : Expr.Frame) : Prop :=
  SegNames N E A r tx f.names ∧ f.names.lookup `sum = some (.region (sumRegion N E C T r tx))

theorem keeps_seg97 {ctx : Worker} {lib : Ops.Library} {N E A r tx : Nat} (s : Statement)
    (hs : ∀ x ∈ k23SegN, x ∉ Macro.rebinds s) : ∀ f g, SegNames N E A r tx f.names →
      (stmtFx ctx s lib).run f = .ok g → SegNames N E A r tx g.names :=
  fun f g hf h => segNames_from97 (stmtFx_names ctx lib s f g h) hf hs

theorem keeps_sum97 {ctx : Worker} {lib : Ops.Library} {N E C A T r tx : Nat} (s : Statement)
    (hs : ∀ x ∈ k23SegN, x ∉ Macro.rebinds s) (hsum : `sum ∉ Macro.rebinds s) : ∀ f g, K23SumF N E C A T r tx f →
      (stmtFx ctx s lib).run f = .ok g → K23SumF N E C A T r tx g :=
  fun f g hf h => ⟨segNames_from97 (stmtFx_names ctx lib s f g h) hf.1 hs,
    ((stmtFx_names ctx lib s f g h).lookup hsum).trans hf.2⟩

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan73_eq {F : Expr.Frame} {N : Nat} {plan : List (List (Name × Expr.Scalar))}
    (hk : F.names.lookup `num_ranks = some (.integer (N : Int))) (h : loopPlan F l73 = .ok plan) :
    plan = (List.range (N - 1)).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))] := by
  cases hi : F.fixed.contains `i
  · rw [loopPlan73 hk hi] at h; injection h with h; exact h.symm
  · have hn : `i ∈ F.fixed := by simpa using hi
    simp [loopPlan, loopPlanWith, l73, hn, hi, bind, Except.bind, pure, Except.pure] at h

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan80_eq {F : Expr.Frame} {N : Nat} {plan : List (List (Name × Expr.Scalar))}
    (hk : F.names.lookup `num_ranks = some (.integer (N : Int))) (h : loopPlan F l80 = .ok plan) :
    plan = (List.range N).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))] := by
  cases hi : F.fixed.contains `i
  · rw [loopPlan80 hk hi] at h; injection h with h; exact h.symm
  · have hn : `i ∈ F.fixed := by simpa using hi
    simp [loopPlan, loopPlanWith, l80, hn, hi, bind, Except.bind, pure, Except.pure] at h

/-- Round 97. One `DD:75` iteration (`i = j + 1`) loads and stores only `per_rank_buffer[j, tx]` and
`per_rank_buffer[j + 1, tx]`. -/
theorem upd73_acc {ctx : Worker} {lib : Ops.Library} {G : Expr.Frame} {N r tx j : Nat}
    (hpb : G.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (ht : G.names.lookup `tx = some (.integer (tx : Int)))
    (hi : G.names.lookup `i = some (.integer ((j + 1 : Nat) : Int))) (htx : tx < N) (hj : j + 1 < N)
    (hN : N < 2^31) {p : Addr}
    (h : p ∈ (stmtFx ctx upd73 lib).reads G ∨ p ∈ (stmtFx ctx upd73 lib).writes G) :
    p = prbAddr N r tx j ∨ p = prbAddr N r tx (j + 1) := by
  have c1 := indexCell_idx2e (g := G) (R := N) (C := N) (i := j + 1) (j := tx) hpb rfl (eval_ident hi)
    (eval_ident ht) hj htx
  have c0 := indexCell_idx2e (g := G) (R := N) (C := N) (i := j) (j := tx) hpb rfl
    (eval_sub1 hi (by omega)) (eval_ident ht) (by omega) htx
  change p ∈ Expr.stepReads G upd73 ∨ p ∈ Expr.stepWrites G upd73 at h
  simp only [upd73, Expr.stepReads, Expr.stepWrites, Expr.evalReads, Expr.indexReads, c0, c1,
    Set.mem_union, Set.mem_empty_iff_false, Set.mem_singleton_iff, false_or, or_false] at h
  rcases h with (h | h) | h <;> subst h <;> simp [view, prbAddr]

section Seg
variable {N E C A T r tx : Nat}

theorem loop73_in {ctx : Worker} {lib : Ops.Library} (htx : tx < N) (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1 N r tx)
      (k23Wr1 N r tx) (stmtFx ctx loop73 lib) := by
  refine FxIn.loop (l := l73) (body := body73) rfl (fun f m h => h) ?_ ?_
  · intro f _ p ⟨v, hv, hp⟩
    simp [loopValues, l73] at hv
    rcases hv with rfl | rfl | rfl <;> simp [Expr.evalReads] at hp
  · intro f plan hf hpl x hx m
    rw [loopPlan73_eq hf.nr hpl] at hx
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hx
    have hj' := List.mem_range.1 hj
    have hpb : (⟨m, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))] ++ f.names, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
        `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])) := lk rfl hf.prb
    have ht : (⟨m, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))] ++ f.names, [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
        `tx = some (.integer (tx : Int)) := lk rfl hf.tx
    have key : ∀ p, (p = prbAddr N r tx j ∨ p = prbAddr N r tx (j + 1)) → ∃ j' < N, p = prbAddr N r tx j' := by
      rintro p (rfl | rfl)
      · exact ⟨j, by omega, rfl⟩
      · exact ⟨j + 1, by omega, rfl⟩
    constructor
    · intro p hp
      obtain ⟨j', hj', rfl⟩ := key p (upd73_acc hpb ht lk_head htx (by omega) hN (.inl (stmts1_acc.1 hp)))
      exact .inr ⟨rfl, .inr ⟨htx, j', hj', rfl⟩⟩
    · intro p hp
      obtain ⟨j', hj', rfl⟩ := key p (upd73_acc hpb ht lk_head htx (by omega) hN (.inr (stmts1_acc.2 hp)))
      exact .inr ⟨rfl, .inl ⟨htx, j', hj', rfl⟩⟩

def s73 : Statement := .assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
  (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])

theorem eq73_in {ctx : Worker} {lib : Ops.Library} (htx : tx < N) (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1 N r tx)
      (k23Wr1 N r tx) (stmtFx ctx eq73 lib) := by
  refine FxIn.branch (((tx : Nat) : Int) == ((r : Nat) : Int)) (fun f hf => eval_eq_ii hf.tx hf.rk)
    (fun f _ p hp => by simp [Expr.evalReads] at hp) (fun hb => ?_)
    (fun _ => by rw [stmtsFx_nil97]; exact FxIn.ok fun f h => h)
  have e : tx = r := by simpa using hb
  subst e
  rw [stmtsFx_cons97, stmtsFx_nil97]
  refine FxIn.seq ⟨keeps_seg97 s73 (by decide +kernel), fun f hf p hp => ?_, fun f hf p hp => ?_⟩
    (FxIn.ok fun f h => h)
  · have hN1 : f.names.lookup `num_ranks = some (.integer ((N - 1 + 1 : Nat) : Int)) := by
      rw [Nat.sub_add_cancel (by omega)]; exact hf.nr
    have c := indexCell_idx2e (g := f) (R := N) (C := N) (i := N - 1) (j := tx) hf.prb rfl
      (eval_sub1 hN1 (by omega)) (eval_ident hf.rk) (by omega) htx
    change p ∈ Expr.stepReads f s73 at hp
    simp only [s73, Expr.stepReads, Expr.evalReads, Expr.indexReads, c,
      Set.mem_union, Set.mem_empty_iff_false, Set.mem_singleton_iff, false_or, or_false] at hp
    subst hp
    exact .inr ⟨rfl, .inr ⟨htx, N - 1, by omega, by simp [view, prbAddr]⟩⟩
  · change p ∈ Expr.stepWrites f s73 at hp
    obtain ⟨h1, h2⟩ := indexCell_space hf.mrc hp
    exact .inr ⟨h1, .inr (.inl ⟨h2, rfl⟩)⟩

theorem prefix73_in {ctx : Worker} {lib : Ops.Library} (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1 N r tx)
      (k23Wr1 N r tx) (stmtFx ctx prefix73 lib) := by
  rw [prefix73_eq]
  refine FxIn.branch (decide (tx < N)) (fun f hf => eval_lt_ii hf.tx hf.nr)
    (fun f _ p hp => by simp [Expr.evalReads] at hp) (fun hb => ?_)
    (fun _ => by rw [stmtsFx_nil97]; exact FxIn.ok fun f h => h)
  have htx : tx < N := by simpa using hb
  rw [stmtsFx_cons97, stmtsFx_cons97, stmtsFx_nil97]
  exact FxIn.seq (loop73_in htx hN) (FxIn.seq (eq73_in htx hN) (FxIn.ok fun f h => h))

theorem sum_locT {g : Expr.Frame} {cs : List Index} {p : Addr}
    (hs : g.names.lookup `sum = some (.region (sumRegion N E C T r tx))) (hp : p ∈ Expr.indexCell g `sum cs) :
    LocT r 0 tx p := (indexCell_space hs hp).1

theorem expert80_in {lib : Ops.Library} :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1 N r tx)
      (k23Wr1 N r tx) (stmtFx (genArgs N E C T r 0 tx).worker expert80 lib) := by
  rw [expert80_eq]
  refine FxIn.branch (decide (tx < E / N)) (fun f hf => eval_lt_ii hf.tx hf.nle)
    (fun f _ p hp => by simp [Expr.evalReads] at hp) (fun hb => ?_)
    (fun _ => by rw [stmtsFx_nil97]; exact FxIn.ok fun f h => h)
  have htx : tx < E / N := by simpa using hb
  rw [stmtsFx_cons97, stmtsFx_cons97, stmtsFx_cons97, stmtsFx_cons97, stmtsFx_cons97, stmtsFx_nil97]
  have hA : FxIn (fun f => SegNames N E A r tx f.names) (K23SumF N E C A T r tx) (k23Rd1 N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker sumAlloc lib) := by
    refine ⟨fun f g hf h => ?_, fun f _ p hp => ?_, fun f _ p hp => ?_⟩
    · rw [sum_run] at h
      cases h
      exact ⟨segNames_from97 (ns := [`sum]) ⟨[(`sum, .region (sumRegion N E C T r tx))], rfl, by simp⟩ hf
        (by decide +kernel), lk_head⟩
    · exact (show p ∈ (∅ : Set Addr) from hp).elim
    · exact (show p ∈ (∅ : Set Addr) from hp).elim
  have hZ : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1 N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker sumZero lib) := by
    refine ⟨keeps_sum97 sumZero (by decide +kernel) (by decide +kernel), fun f _ p hp => ?_, fun f hf p hp => ?_⟩
    · change p ∈ Expr.stepReads f sumZero at hp
      simp [sumZero, Expr.stepReads, Expr.evalReads, Expr.indexReads] at hp
    · change p ∈ Expr.stepWrites f sumZero at hp
      exact .inl (sum_locT hf.2 hp)
  have hL : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1 N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker loop80 lib) := by
    refine FxIn.loop (l := l80) (body := [upd80]) rfl (fun f m h => h) ?_ ?_
    · intro f _ p ⟨v, hv, hp⟩
      simp [loopValues, l80] at hv
      rcases hv with rfl | rfl | rfl <;> simp [Expr.evalReads] at hp
    · intro f plan hf hpl x hx m
      rw [loopPlan80_eq hf.1.nr hpl] at hx
      obtain ⟨j, -, rfl⟩ := List.mem_map.1 hx
      have hs : (⟨m, [(`i, Expr.Scalar.integer (j : Int))] ++ f.names, [(`i, Expr.Scalar.integer (j : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
          `sum = some (.region (sumRegion N E C T r tx)) := lk rfl hf.2
      have hpe : (⟨m, [(`i, Expr.Scalar.integer (j : Int))] ++ f.names, [(`i, Expr.Scalar.integer (j : Int))].map Prod.fst ++ f.fixed, f.floats⟩ : Expr.Frame).names.lookup
          `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])) := lk rfl hf.1.peb
      constructor
      · intro p hp
        have hp := stmts1_acc.1 hp
        change p ∈ Expr.stepReads _ upd80 at hp
        simp only [upd80, Expr.stepReads, Expr.evalReads, Expr.indexReads,
          Set.mem_union, Set.mem_empty_iff_false, false_or, or_false] at hp
        rcases hp with hp | hp
        · obtain ⟨h1, h2⟩ := indexCell_space hpe hp
          exact .inr ⟨h1, .inl (by rw [h2]; simp [view, k23RO])⟩
        · exact .inl (sum_locT hs hp)
      · intro p hp
        have hp := stmts1_acc.2 hp
        change p ∈ Expr.stepWrites _ upd80 at hp
        exact .inl (sum_locT hs hp)
  have hC : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1 N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib) := by
    refine ⟨keeps_sum97 sumCeil (by decide +kernel) (by decide +kernel), fun f hf p hp => ?_, fun f hf p hp => ?_⟩
    · change p ∈ Expr.stepReads f sumCeil at hp
      simp only [sumCeil, Expr.stepReads, Expr.evalReads, Expr.indexReads, Expr.argReads,
        Set.mem_union, Set.mem_empty_iff_false, false_or, or_false] at hp
      exact .inl (sum_locT hf.2 hp)
    · change p ∈ Expr.stepWrites f sumCeil at hp
      exact .inl (sum_locT hf.2 hp)
  have hM : FxIn (K23SumF N E C A T r tx) (K23SumF N E C A T r tx) (k23Rd1 N r tx) (k23Wr1 N r tx)
      (stmtFx (genArgs N E C T r 0 tx).worker moeW lib) := by
    refine ⟨keeps_sum97 moeW (by decide +kernel) (by decide +kernel), fun f hf p hp => ?_, fun f hf p hp => ?_⟩
    · change p ∈ Expr.stepReads f moeW at hp
      simp only [moeW, Expr.stepReads, Expr.evalReads, Expr.indexReads,
        Set.mem_union, Set.mem_empty_iff_false, false_or, or_false] at hp
      exact .inl (sum_locT hf.2 hp)
    · change p ∈ Expr.stepWrites f moeW at hp
      have c := indexCell_idx1e (g := f) (L := E / N) (i := tx) hf.1.mrec rfl (eval_ident hf.1.tx) htx
      simp only [moeW, Expr.stepWrites, c, Set.mem_singleton_iff] at hp
      subst hp
      exact .inr ⟨rfl, .inr (.inr ⟨rfl, by simp [view]⟩)⟩
  exact FxIn.seq hA (FxIn.seq hZ (FxIn.seq hL (FxIn.seq hC (FxIn.seq hM (FxIn.ok fun f h => h.1)))))

/-- Round 97. **`DD:73`–`DD:86` at the cell level**, at every frame with `SegNames`. -/
theorem seg73_in {lib : Ops.Library} (hN : N < 2^31) :
    FxIn (fun f => SegNames N E A r tx f.names) (fun f => SegNames N E A r tx f.names) (k23Rd1 N r tx)
      (k23Wr1 N r tx) (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] lib) := by
  rw [stmtsFx_cons97, stmtsFx_cons97, stmtsFx_nil97]
  exact FxIn.seq (prefix73_in hN) (FxIn.seq expert80_in (FxIn.ok fun f h => h))

end Seg


/-! ## `K23Foot1` proved -/

theorem rd1_foot {plan : Ops.FillPlan} {N C r tx : Nat} {p : Addr} (h : k23Rd1 N r tx p) :
    LocT r 0 tx p ∨ K23PhFoot plan N C r 1 tx p .load := by
  rcases h with h | ⟨hs, h | ⟨htx, j, hj, rfl⟩⟩
  · exact .inl h
  · exact .inr ⟨hs, .inl ⟨rfl, h⟩⟩
  · exact .inr ⟨hs, .inr (.inl ⟨rfl, htx, j, hj, rfl⟩)⟩

theorem wr1_foot {plan : Ops.FillPlan} {N C r tx : Nat} {p : Addr} (h : k23Wr1 N r tx p) :
    LocT r 0 tx p ∨ K23PhFoot plan N C r 1 tx p .store := by
  rcases h with h | ⟨hs, ⟨htx, j, hj, rfl⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩⟩
  · exact .inl h
  · exact .inr ⟨hs, .inr (.inl ⟨rfl, htx, j, hj, rfl⟩)⟩
  · exact .inr ⟨hs, .inr (.inr (.inl ⟨rfl, h1, h2⟩))⟩
  · exact .inr ⟨hs, .inr (.inr (.inr (.inl ⟨rfl, h1, h2⟩)))⟩

/-- CANDIDATE (round 97). **`K23Foot1` holds**: the segment of the cursor after the patched `74`
return is `DD:73`–`DD:86`; it touches only the thread's local cells and the phase-1 footprint
`K23PhFoot … r 1 tx` (`seg73_in`). -/
theorem genK23_foot1 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23Foot1 plan N E C A (genK23Launch plan env σ₀ N E C A T) := by
  intro r tx p hr htx _ hA m q k md hacc
  obtain ⟨htodo, hsig, hpend, -, hL, -, -⟩ := hA
  have hcode : p.code = [prefix73, expert80] := by unfold Cursor.code; rw [htodo, hsig]; rfl
  have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hn : Macro.anyNestedList (Cursor.site p.signals) [prefix73, expert80] = Bool.false := by rw [hsig]; rfl
  have hF := seg73_in (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx)
    (lib := genLib plan N E C T r 0 tx) hN
  rcases segOcc_access hacc with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · rw [genK23_program plan env σ₀ hr (by omega) htx, (program_eq_hides _ _ _ hh).1] at h
    exact rd1_foot (hF.reads (p.frame m) hL q ((seg_flat_acc hcode hn hpend m).1 h))
  · rw [genK23_program plan env σ₀ hr (by omega) htx, (program_eq_hides _ _ _ hh).1] at h
    exact wr1_foot (hF.writes (p.frame m) hL q ((seg_flat_acc hcode hn hpend m).2 h))

section TwinsH
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 97). **DRF of every segment pair under the one remaining cursor-level
footprint** `K23PlainFoot`: `genK23_noRace_allG` with `K23Foot1` proved (`genK23_foot1`). -/
theorem genK23_noRace_allH {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hpl : K23PlainFoot N (genK23Launch plan env σ₀ N E C A T)) {r bx t r' bx' t' : Nat} (hr : r < N)
    (hbx : bx < N + 1) (ht : t < 128) (hr' : r' < N) (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_allG plan env σ₀ hN hS hP hNE hro hR run hlink hpl (genK23_foot1 plan env σ₀ hN)
    hr hbx ht hr' hbx' ht' hij hoi hsi hoj hsj

/-- CANDIDATE (round 97). `genK23_noRace_segAllG` with `K23Foot1` proved. -/
theorem genK23_noRace_segAllH {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hpl : K23PlainFoot N (genK23Launch plan env σ₀ N E C A T)) {i j : Nat} {a b : Agent}
    {rd wr rd' wr' : Set Addr} (hij : i < j)
    (hoi : f.history[i]? = some (.segment a rd wr)) (hoj : f.history[j]? = some (.segment b rd' wr')) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_segAllG plan env σ₀ hN hS hP hNE hro hR run hlink hpl (genK23_foot1 plan env σ₀ hN) hij hoi hoj

end TwinsH

#axiomsClean FxIn.ok
#axiomsClean FxIn.seq
#axiomsClean FxIn.branch
#axiomsClean FxIn.loop
#axiomsClean stmts1_acc
#axiomsClean indexCell_idx1e
#axiomsClean indexCell_space
#axiomsClean segNames_from97
#axiomsClean keeps_seg97
#axiomsClean keeps_sum97
#axiomsClean loopPlan73_eq
#axiomsClean loopPlan80_eq
#axiomsClean upd73_acc
#axiomsClean loop73_in
#axiomsClean eq73_in
#axiomsClean prefix73_in
#axiomsClean sum_locT
#axiomsClean expert80_in
#axiomsClean rd1_foot
#axiomsClean wr1_foot
#axiomsClean genK23_foot1
#axiomsClean seg73_in
#axiomsClean genK23_noRace_allH
#axiomsClean genK23_noRace_segAllH
#print axioms genK23_noRace_allH

end VeriTile.Bench.DeepEP.GeneratedK23
