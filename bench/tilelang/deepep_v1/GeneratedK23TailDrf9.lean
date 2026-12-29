import bench.tilelang.deepep_v1.GeneratedK23TailDrf8

/-! # #2597 K23, round 98 B: walk footprints over the code before the next stop; `K23PlainFoot` from a code premise

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. It imports round 97 B
(`GeneratedK23TailDrf8`).

**Part 1, prefix-only walk footprints.** `Unroll.walkL_recP98` is `Unroll.walkL_rec` whose `step`,
`branch` and `loop` cases also receive `stop signals s = false` (and `step` the absence of a nested
stop). With it the motive bounds only the code before the next stop:
- `walk_storesP`, `walk_rdRP`, `walk_pinP`: the walk footprints when the names (or statements) of
  the cursor's code `p.code` lie in `N` (or `L`);
- `walk_storesG`, `walk_rdRG` (part 1 b): bounded by the **own** names (`ownS98`, `ownR98`) of the
  non-site statements of `p.code` only, so a spliced branch does not bring in the operands of the
  sites the walk stops at inside it (`own_names98`, `anyNested_subs98`).
Statement-level facts are premises, so the same walks serve the existing statement lemmas
(`walk_storesPL`, `walk_rdRPL`) and the copies of part 3.

**Part 2, the alias invariant.** `walk_keep98`: every walk keeps every `StoreHome N Q` when the
allocations lie in `Q` (`AllocQ98`), with no premise on the code. `genK23_reachSH98` carries it
along every run (cuts bind only what the walk's frame binds, `cutIn_names`).
`genK23_reach_SH98`: at every reachable state of thread `tx` of CTA `(r, bx)`, the names of `N0`
outside `k23ShN` (`k23N1`) are bound only to local cells of the thread or `k23RO` buffers of rank
`r`, and those that are not `k23RO` names (`k23S1`) only to local cells.

**Part 3, local allocations.** `stmtFx_storesA`, `stmtFx_rdRA`: `stmtFx_stores`/`stmtFx_rdR` with the
allocation case through `AllocQ98` (from `genK23_alloc_locT`) and the write-back through `WbQ98`
(`wbQ_locT98`), for `Q := LocT r bx tx`, which does not contain every non-global cell.

**`K23PlainFoot`.** `genK23_plainFoot98`: `K23PlainFoot` from one named code premise, `K23OwnOK`:
at a reachable CTA 0 cursor other than the start, every plain, non-site statement of the remaining
code, at every depth, stores itself only through `k23S1` and loads itself only through `k23N1`.
Evaluation (not a proof): all 35 statements of `C0`, at every depth, satisfy it.
`genK23_noRace_allO`, `genK23_noRace_segAllO`: the DRF twins under the seven premises of
`genK23_noRace_segR` and `K23OwnOK`.

**Not proved here.** `K23OwnOK`: it needs a statement-level invariant of the remaining code along
every run, a copy of the round-28 `NCB2` chain (`walk_colc2`, `cutIn_colc2`, the `resolve*`
continuations) with the predicate of `K23OwnOK`; the `T.ld` continuation `dst[cs] = literal` needs
the destination of each `T.ld` of `C0` in `k23S1`.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- Round 98. **`walkL_rec` with the non-stop facts**: `step`, `branch` and `loop` also receive
`stop signals s = false`, and `step` also `Macro.anyNested (stop signals) s = false`. -/
theorem walkL_recP98 (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stop signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, stop signals s = Bool.false → Macro.anyNested (stop signals) s = Bool.false → P K after →
      P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      stop signals (.branch c yes no) = Bool.false →
      (∀ b : Bool, k (.boolean b) = walkL ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkL ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (loop : ∀ s after K l i B, stop signals s = Bool.false →
      dynamicCells? (threadScalarCells ctx.allocs) signals s = some (l, i, B) → P K after →
      P (walkL ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (dynPlan l i) (planReads · l)
        (dynK ctx signals chk i B (walkL ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (done : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (walkL ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkL ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkS ctx signals chk s (ss ++ after) (walkL ctx signals chk ss after K lib) lib)
      (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkS]
      split
      · exact leaf _ _ (by assumption)
      next hst =>
      have hst' : stop signals (.branch c yes no) = Bool.false := by simpa using hst
      split
      · refine branch c yes no _ _ _ hst' (fun b => by cases b <;> rfl)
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
      · rename_i hn2
        simp only [Bool.not_eq_true, Bool.or_eq_false_iff] at hn2
        exact step _ _ _ hst' (by simp [Macro.anyNested, hst', hn2.1, hn2.2]) hss
    case loop bs it args body =>
      simp only [walkS, plain]
      split
      · exact leaf _ _ (by assumption)
      next hst =>
      have hst' : stop signals (.loop bs it args body) = Bool.false := by simpa using hst
      split
      · rename_i l i B hd
        have hB : body = B := by
          obtain ⟨_, _, _, h, -⟩ := dynamicCells_shape hd
          injection h with _ _ _ h
        subst hB
        have hb : sizeOf body < n := by
          subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega
        have hw := ih _ hb body rfl [] _ done
        rw [List.append_nil] at hw
        exact loop _ _ _ _ _ _ hst' hd hss hw
      split
      · exact fail _ _
      · rename_i hn2
        exact step _ _ _ hst' (by simpa using hn2) hss
    all_goals
      simp only [walkS, plain, dynamicCells?]
      split
      · exact leaf _ _ (by assumption)
      next hst =>
      split
      · exact fail _ _
      · rename_i hn2
        exact step _ _ _ (by simpa using hst) (by simpa using hn2) hss

end

end VeriTile.TileLang.Scale.Unroll

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The code before the next stop -/

/-- Round 98. A `takeWhile` with a stronger test is a prefix. -/
theorem tw_pre98 {q q' : Statement → Bool} (h : ∀ s, q s = Bool.true → q' s = Bool.true) :
    ∀ l : List Statement, ∃ t, l.takeWhile q' = l.takeWhile q ++ t
  | [] => ⟨[], rfl⟩
  | s :: ss => by
    simp only [List.takeWhile]
    cases hq : q s
    · exact ⟨_, rfl⟩
    · rw [h s hq]
      obtain ⟨t, ht⟩ := tw_pre98 h ss
      exact ⟨t, by rw [ht]; rfl⟩

/-- Round 98. The `takeWhile` of an append is a `takeWhile` of the first part, or the first part
followed by a `takeWhile` of the second. -/
theorem tw_app98 (q : Statement → Bool) :
    ∀ a b : List Statement, (a ++ b).takeWhile q = a.takeWhile q ∨ (a ++ b).takeWhile q = a ++ b.takeWhile q
  | [], b => .inr rfl
  | s :: ss, b => by
    simp only [List.cons_append, List.takeWhile]
    cases q s
    · exact .inl rfl
    · rcases tw_app98 q ss b with h | h <;> rw [h]
      · exact .inl rfl
      · exact .inr rfl

/-- Round 98. The code before the next walk stop is a prefix of the cursor's code. -/
theorem stopPre_code98 (p : Cursor) :
    ∃ t, p.code = p.todo.takeWhile (fun s => !Unroll.stop p.signals s) ++ t := by
  refine tw_pre98 (fun s h => ?_) p.todo
  simp only [Unroll.stop, Bool.not_eq_true', Bool.or_eq_false_iff] at h ⊢
  exact h.1

theorem tw_cons_nostop98 {signals : List Name} {s : Statement} (h : Unroll.stop signals s = Bool.false)
    (l : List Statement) :
    (s :: l).takeWhile (fun s => !Unroll.stop signals s) = s :: l.takeWhile (fun s => !Unroll.stop signals s) := by
  simp [List.takeWhile, h]

/-! ## Part 1: stores -/

section
variable {N : List Name} {Q : Addr → Prop} {ctx : Worker} {lib : Ops.Library}

theorem stmtsFx_of98 (hS : ∀ s, s.storeNames ⊆ N → FxStores N Q (stmtFx ctx s lib)) :
    ∀ ss, Statement.storeNamesL ss ⊆ N → FxStores N Q (stmtsFx ctx ss lib)
  | [], _ => FxStores.ok
  | s :: ss, hN =>
    FxStores.seq (hS s (fun _ h => hN (by simp [Statement.storeNamesL, h])))
      (stmtsFx_of98 hS ss (fun _ h => hN (by simp [Statement.storeNamesL, h])))

theorem flat_storesP (hS : ∀ s, s.storeNames ⊆ N → FxStores N Q (stmtFx ctx s lib))
    (hW : ∀ pd, FxStores N Q (LocalWord.writeback ctx pd))
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) : WalkStores N Q (Nested.flat ctx layout p lib) := by
  have h : FxStores N Q (p.checkedEffect ctx layout lib) := by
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
      exact FxStores.seq (hW _) (stmtsFx_of98 hS _ hN)
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

/-- CANDIDATE (round 98). **The walk, prefix only**: if the store names of the cursor's code lie in
`N`, the walk keeps `StoreHome N Q` and writes only `Q` cells. The statement and write-back facts
are premises. -/
theorem walk_storesP (hS : ∀ s, s.storeNames ⊆ N → FxStores N Q (stmtFx ctx s lib))
    (hW : ∀ pd, FxStores N Q (LocalWord.writeback ctx pd))
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) : WalkStores N Q (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkStores.seq (hW _) ?_
    refine Unroll.walkL_recP98 ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => Statement.storeNamesL (l.takeWhile fun s => !Unroll.stop p.signals s) ⊆ N → WalkStores N Q W)
      (fun s after _ _ => WalkStores.leaf _ _)
      (fun e _ _ => WalkStores.fail e)
      (fun s after _ hst _ hK hN => by
        rw [tw_cons_nostop98 hst] at hN
        exact WalkStores.seq (hS s fun _ h => hN (by simp [Statement.storeNamesL, h]))
          (hK fun _ h => hN (by simp [Statement.storeNamesL, h])))
      (fun c yes no after K k hst hb hv hP hN => ?_)
      (fun s after K l i B hst hd hK hB hN => by
        rw [tw_cons_nostop98 hst] at hN
        exact WalkStores.cond fun vs _ =>
          Unroll.dynK_stores (hK fun _ h => hN (by simp [Statement.storeNamesL, h]))
            (hB fun _ h => hN (by
              simp [Statement.storeNamesL,
                Unroll.dynamicCells?_storeNames hd (Statement.storeNamesL_takeWhile _ _ h)])) vs)
      (fun _ => WalkStores.leaf _ _) p.todo [] _ (fun _ => WalkStores.leaf _ _) ?_
    · rw [tw_cons_nostop98 hst] at hN
      refine WalkStores.cond fun v _ => ?_
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb]
        refine hP b fun x hx => hN ?_
        have hy : Statement.storeNamesL (if b then yes else no) ⊆ (Statement.branch c yes no).storeNames := by
          intro y hy; cases b <;> simp at hy <;> simp [Statement.storeNames, hy]
        rcases tw_app98 (fun s => !Unroll.stop p.signals s) (if b then yes else no) after with e | e <;>
          rw [e] at hx
        · exact List.mem_append_left _ (hy (Statement.storeNamesL_takeWhile _ _ hx))
        · rw [Statement.storeNamesL_append] at hx
          rcases List.mem_append.1 hx with hx | hx
          · exact List.mem_append_left _ (hy hx)
          · exact List.mem_append_right _ hx
      · rw [hv v fun b h => hv' ⟨b, h⟩]
        exact WalkStores.fail _
    · obtain ⟨t, ht⟩ := stopPre_code98 p
      intro x hx
      rw [List.append_nil] at hx
      exact hN (by rw [ht, Statement.storeNamesL_append]; exact List.mem_append_left _ hx)
  · obtain ⟨t, ht⟩ := stopPre_code98 p
    exact flat_storesP hS hW layout p hN

/-- CANDIDATE (round 98). `walk_storesP` with the existing statement lemmas (every non-global cell
in `Q`). -/
theorem walk_storesPL (hQ : BaseClosed Q) (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
    (hk : ContractsStore N Q ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) : WalkStores N Q (Unroll.walk ctx layout p lib) :=
  walk_storesP (stmtFx_stores hQ hL ctx hk) (writeback_stores hL ctx) layout p hN

end


/-! ## Part 1: reads -/

section
variable {N : List Name} {Q : Addr → Prop} {ctx : Worker} {lib : Ops.Library}

theorem stmtsFx_rdOf98 (hS : ∀ s, s.storeNames ⊆ N → rdNS s ⊆ N → FxRd N Q (stmtFx ctx s lib)) :
    ∀ ss, Statement.storeNamesL ss ⊆ N → rdNL ss ⊆ N → FxRd N Q (stmtsFx ctx ss lib)
  | [], _, _ => FxRd.ok
  | s :: ss, hN, hR =>
    FxRd.seq (hS s (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_head hR))
      (stmtsFx_rdOf98 hS ss (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_tail hR))

theorem flat_rdRP (hS : ∀ s, s.storeNames ⊆ N → rdNS s ⊆ N → FxRd N Q (stmtFx ctx s lib))
    (hW : ∀ pd, FxRd N Q (LocalWord.writeback ctx pd))
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) (hR : rdNL p.code ⊆ N) :
    WalkRdR N Q (Nested.flat ctx layout p lib) := by
  have h : FxRd N Q (p.checkedEffect ctx layout lib) := by
    unfold Cursor.checkedEffect Cursor.effect
    refine FxRd.seq ?_ (FxRd.cond (fun _ _ q hq => by simp at hq) fun _ _ => FxRd.ok)
    split
    · exact FxRd.fail _
    · rename_i code hc
      have : code = p.code := by
        unfold Cursor.localPrefix at hc
        split at hc
        · cases hc
        · cases hc; rfl
      subst this
      exact FxRd.seq (hW _) (stmtsFx_rdOf98 hS _ hN hR)
  refine ⟨⟨fun f f' hs hr => ?_, h.stores.writes⟩, h.reads⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.stores.keeps f g₀ hs hg₀

/-- CANDIDATE (round 98). **The read walk, prefix only**: if the store and read names of the
cursor's code lie in `N`, the walk keeps `StoreHome N Q` and loads only `Q` cells. -/
theorem walk_rdRP (hQ : BaseClosed Q) (hS : ∀ s, s.storeNames ⊆ N → rdNS s ⊆ N → FxRd N Q (stmtFx ctx s lib))
    (hW : ∀ pd, FxRd N Q (LocalWord.writeback ctx pd))
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) (hR : rdNL p.code ⊆ N) :
    WalkRdR N Q (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkRdR.seq (hW _) ?_
    refine Unroll.walkL_recP98 ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => Statement.storeNamesL (l.takeWhile fun s => !Unroll.stop p.signals s) ⊆ N →
        rdNL (l.takeWhile fun s => !Unroll.stop p.signals s) ⊆ N → WalkRdR N Q W)
      (fun s after _ _ _ => WalkRdR.leaf _ _)
      (fun e _ _ _ => WalkRdR.fail e)
      (fun s _ _ hst _ hK hN hR => by
        rw [tw_cons_nostop98 hst] at hN hR
        exact WalkRdR.seq (hS s (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_head hR))
          (hK (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_tail hR)))
      (fun c yes no after K k hst hb hv hP hN hR => ?_)
      (fun s after K l i B hst hd hK hB hN hR => by
        rw [tw_cons_nostop98 hst] at hN hR
        obtain ⟨hl, hBs, hLs⟩ := dyn_rdR hd
        have hs := rdNL_head hR
        exact WalkRdR.cond (fun f hf => planReads_rdR hQ hf hl (fun _ h => hs (hLs h))) fun vs _ =>
          dynK_rdR (hK (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_tail hR))
            (hB (fun _ h => hN (by
                simp [Statement.storeNamesL,
                  Unroll.dynamicCells?_storeNames hd (Statement.storeNamesL_takeWhile _ _ h)]))
              (fun _ h => hs (hBs (rdNL_takeWhile _ _ h)))) vs)
      (fun _ _ => WalkRdR.leaf _ _) p.todo [] _ (fun _ _ => WalkRdR.leaf _ _) ?_ ?_
    · rw [tw_cons_nostop98 hst] at hN hR
      have hs := rdNL_head hR
      refine WalkRdR.cond (fun f hf => evalReads_rdR hQ hf c (fun _ h => hs (by simp [rdNS, h])))
        fun v _ => ?_
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb]
        have hy : Statement.storeNamesL (if b then yes else no) ⊆ (Statement.branch c yes no).storeNames := by
          intro y hy; cases b <;> simp at hy <;> simp [Statement.storeNames, hy]
        have hy2 : rdNL (if b then yes else no) ⊆ rdNS (Statement.branch c yes no) := by
          intro y hy; cases b <;> simp at hy <;> simp [rdNS, hy]
        refine hP b (fun x hx => hN ?_) (fun x hx => hR ?_)
        · simp only [Statement.storeNamesL, List.mem_append]
          rcases tw_app98 (fun s => !Unroll.stop p.signals s) (if b then yes else no) after with e | e <;>
            rw [e] at hx
          · exact .inl (hy (Statement.storeNamesL_takeWhile _ _ hx))
          · rw [Statement.storeNamesL_append] at hx
            rcases List.mem_append.1 hx with hx | hx
            · exact .inl (hy hx)
            · exact .inr hx
        · simp only [rdNL, List.mem_append]
          rcases tw_app98 (fun s => !Unroll.stop p.signals s) (if b then yes else no) after with e | e <;>
            rw [e] at hx
          · exact .inl (hy2 (rdNL_takeWhile _ _ hx))
          · rw [rdNL_append] at hx
            rcases List.mem_append.1 hx with hx | hx
            · exact .inl (hy2 hx)
            · exact .inr hx
      · rw [hv v fun b h => hv' ⟨b, h⟩]
        exact WalkRdR.fail _
    · obtain ⟨t, ht⟩ := stopPre_code98 p
      intro x hx
      rw [List.append_nil] at hx
      exact hN (by rw [ht, Statement.storeNamesL_append]; exact List.mem_append_left _ hx)
    · obtain ⟨t, ht⟩ := stopPre_code98 p
      intro x hx
      rw [List.append_nil] at hx
      exact hR (by rw [ht, rdNL_append]; exact List.mem_append_left _ hx)
  · exact flat_rdRP hS hW layout p hN hR

/-- CANDIDATE (round 98). `walk_rdRP` with the existing statement lemmas. -/
theorem walk_rdRPL (hQ : BaseClosed Q) (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
    (hk : ContractsStore N Q ctx lib) (hr : ContractsRd N Q ctx lib)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) (hR : rdNL p.code ⊆ N) :
    WalkRdR N Q (Unroll.walk ctx layout p lib) :=
  walk_rdRP hQ (stmtFx_rdR hQ hL ctx hk hr) (writeback_rdR hL ctx) layout p hN hR

end

/-! ## Part 1: pins -/

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

theorem flat_pinP (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.code, t ∈ L) :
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
      exact FxPin.seq (writeback_pin _) (stmtsFx_pin hA _ hL)
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

/-- CANDIDATE (round 98). **The pin walk, prefix only**: if every statement of the cursor's code,
at every depth, lies in `L`, the walk keeps `Pinned P` and writes only `CellOf ctx lib P L`. -/
theorem walk_pinP (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.code, t ∈ L) :
    WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pin _) ?_
    refine Unroll.walkL_recP98 ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL (l.takeWhile fun s => !Unroll.stop p.signals s), t ∈ L) →
        WalkPin (Pinned P) (Pinned P) (· ∈ CellOf ctx lib P L) W)
      (fun s after _ _ => WalkPin.leaf (fun _ h => h) _ _)
      (fun e _ _ => WalkPin.fail e)
      (fun s _ _ hst _ hK hL => by
        rw [tw_cons_nostop98 hst] at hL
        exact WalkPin.seq (stmtFx_pin hA s fun t h => hL t (by simp [Statement.subsL, h]))
          (hK fun t h => hL t (by simp [Statement.subsL, h])))
      (fun c yes no after K k hst hb hv hP hL => ?_)
      (fun s after K l i B hst hd hK hB hL => by
        rw [tw_cons_nostop98 hst] at hL
        exact WalkPin.cond fun f vs _ hvs =>
          WalkPin.mono (Unroll.dynK_pin (hA s (hL s (by simp [Statement.subsL, Statement.mem_subs_self])) i
              (Unroll.dynamicCells_binder hd))
            (hK fun t h => hL t (by simp [Statement.subsL, h]))
            (hB fun t h => hL t (by
              simp [Statement.subsL, Unroll.dynamicCells_subs hd t (Statement.subsL_takeWhile _ _ t h)])) vs)
            (fun _ h => h.1) (fun _ h => h))
      (fun _ => WalkPin.leaf (fun _ h => h) _ _) p.todo [] _ (fun _ => WalkPin.leaf (fun _ h => h) _ _) ?_
    · rw [tw_cons_nostop98 hst] at hL
      refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb]
        refine hP b fun t ht => hL t ?_
        have hy : ∀ t ∈ Statement.subsL (if b then yes else no), t ∈ (Statement.branch c yes no).subs := by
          intro y hy; cases b <;> simp at hy <;> simp [Statement.subs, hy]
        simp only [Statement.subsL, List.mem_append]
        rcases tw_app98 (fun s => !Unroll.stop p.signals s) (if b then yes else no) after with e | e <;>
          rw [e] at ht
        · exact .inl (hy t (Statement.subsL_takeWhile _ _ t ht))
        · rw [Statement.subsL_append] at ht
          rcases List.mem_append.1 ht with ht | ht
          · exact .inl (hy t ht)
          · exact .inr ht
      · rw [hv v fun b h => hv' ⟨b, h⟩]
        exact WalkPin.fail _
    · obtain ⟨t, ht⟩ := stopPre_code98 p
      intro x hx
      rw [List.append_nil] at hx
      exact hL x (by rw [ht, Statement.subsL_append]; exact List.mem_append_left _ hx)
  · exact flat_pinP hA layout p hL

end


/-! ## Part 2: a `StoreHome` frame invariant kept by every walk, whatever the code names

`ColOK` (round 28) is one instance: a name outside a list is bound only to buffers outside some
regions. `walk_keep98` keeps every `StoreHome N Q` along a walk, with no premise on the code: steps
and calls bind no buffer, loop scopes are dropped on exit, and an allocation binds its own region,
whose base `hA` puts in `Q`. -/

/-- Round 98. The frame binds the names of `N` only to buffers with a base in `Q`. -/
def SH98 (N : List Name) (Q : Addr → Prop) (f : Expr.Frame) : Prop := StoreHome N Q f.names

/-- Round 98. Every allocation of `ctx` has its base in `Q`, whatever region name storage gives it. -/
def AllocQ98 (ctx : Worker) (Q : Addr → Prop) : Prop :=
  ∀ a ∈ ctx.allocs, ∀ rg, Q { a.addr ctx.cta (ctx.tid.getD 0) 0 with region := rg }

section
variable {N : List Name} {Q : Addr → Prop} {ctx : Worker} {lib : Ops.Library}

theorem stepFx_keep98 (s : Statement) : FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (stepFx s) where
  keeps f f' h hr := by
    obtain ⟨ns, w, rfl, -, -, hn⟩ := (Expr.step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    exact fun n r hm hnN => h n r (hn n r hm) hnN
  writes _ _ _ _ := trivial

open private allocate_shape from VeriTile.TileLang.Exec.Footprint in
theorem allocFx_keep98 (hA : AllocQ98 ctx Q) (a : Allocation) (ha : a ∈ ctx.allocs) :
    FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (allocFx ctx a) where
  keeps f f' h hr := by
    obtain ⟨-, hn⟩ := allocate_shape ctx f f' a hr
    intro n r hmr hnN
    rcases hn n r hmr with hmr | hb
    · exact h n r hmr hnN
    · rw [hb]; exact hA a ha _
  writes _ _ _ _ := trivial

theorem invokeFx_keep98 (n : Name) (args : List Argument) :
    FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (invokeFx ctx (.invoke n args) lib) where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := Expr.bind_ok hr
    split at hr <;> cases hr
    exact h
  writes _ _ _ _ := trivial

theorem scope_keep98 (bs : List (Name × Expr.Scalar)) (body : Fx) :
    FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (Fx.scope bs body) where
  keeps f f' h hr := by
    obtain ⟨g, -, hr⟩ := Expr.bind_ok hr
    cases hr; exact h
  writes _ _ _ _ := trivial

mutual
/-- CANDIDATE (round 98). **Every statement keeps `StoreHome N Q`** when the allocations lie in `Q`. -/
theorem stmtFx_keep98 (hA : AllocQ98 ctx Q) :
    ∀ (s : Statement), FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (stmtFx ctx s lib)
  | .assign dst x => by
    cases dst <;> cases x
    all_goals first
      | exact stepFx_keep98 _
      | (simp only [stmtFx]
         split
         · rename_i a ha
           exact allocFx_keep98 hA a (List.mem_of_find?_eq_some ha)
         · exact stepFx_keep98 _)
  | .annotate .. => stepFx_keep98 _
  | .update .. => stepFx_keep98 _
  | .invoke n args => invokeFx_keep98 n args
  | .ret .. => stepFx_keep98 _
  | .kernel .. => stepFx_keep98 _
  | .role .. => stepFx_keep98 _
  | .assertStatic .. => stepFx_keep98 _
  | .breakLoop => stepFx_keep98 _
  | .continueLoop => stepFx_keep98 _
  | .whileLoop cv code => FxPin.counter (stmtsFx_keep98 hA code) cv code
  | .branch c yes no => by
    refine FxPin.cond fun _ r _ _ => FxPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_keep98 hA no
      · exact stmtsFx_keep98 hA yes
    | _ => exact FxPin.fail _
  | .loop bs iter args code => by
    simp only [stmtFx]
    split
    · exact FxPin.cond fun f plan _ hf => FxPin.mono
        (FxPin.iter plan fun b _ => scope_keep98 b _) (fun _ h => h.1) (fun _ h => h)
    · exact FxPin.fail _

theorem stmtsFx_keep98 (hA : AllocQ98 ctx Q) :
    ∀ (ss : List Statement), FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (stmtsFx ctx ss lib)
  | [] => FxPin.ok fun _ h => h
  | s :: ss => FxPin.seq (stmtFx_keep98 hA s) (stmtsFx_keep98 hA ss)
end

open private store from VeriTile.TileLang.Scale.Cursor in
theorem writeback_keep98 (pending : Option LocalWord) :
    FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (LocalWord.writeback ctx pending) := by
  unfold LocalWord.writeback
  split
  · exact FxPin.ok fun _ h => h
  split
  · split
    · exact ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ _ _ => trivial⟩
    · exact FxPin.fail _
  · exact FxPin.fail _

theorem flat_keep98 (hA : AllocQ98 ctx Q) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    WalkPin (SH98 N Q) (SH98 N Q) (fun _ => True) (Nested.flat ctx layout p lib) := by
  have h : FxPin (SH98 N Q) (SH98 N Q) (fun _ => True) (p.checkedEffect ctx layout lib) := by
    unfold Cursor.checkedEffect Cursor.effect
    refine FxPin.seq ?_ (FxPin.cond fun _ _ _ _ => FxPin.ok fun _ h => h.1)
    split
    · exact FxPin.fail _
    · exact FxPin.seq (writeback_keep98 _) (stmtsFx_keep98 hA _)
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

theorem scopeW_keep98 {O : Expr.Frame → Prop} {i : Name} {v : Nat} {W : Walk}
    {κ : Expr.Frame → List Statement → Walk} (hκ : ∀ g r, WalkPin (SH98 N Q) O (fun _ => True) (κ g r)) :
    WalkPin (SH98 N Q) O (fun _ => True) (Unroll.scopeW i v W κ) where
  keeps f f' h hr := by
    obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
    obtain ⟨gr, -, hk⟩ := Expr.bind_ok hfr
    exact (hκ gr.1 gr.2).keeps { f with memory := gr.1.memory } fr.1 h
      (by show Prod.fst <$> _ = _; rw [hk]; rfl)
  writes _ _ _ _ := trivial

theorem dynK_keep98 {signals : List Name} {chk : List Statement → Expr.Frame → Except String Unit}
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : WalkPin (SH98 N Q) (SH98 N Q) (fun _ => True) K) :
    ∀ vs, WalkPin (SH98 N Q) (SH98 N Q) (fun _ => True) (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => scopeW_keep98 fun g r => by
      cases r with
      | nil => exact dynK_keep98 hK vs
      | cons t S =>
        simp only [Unroll.iterCont]
        split
        · exact WalkPin.cond fun _ _ _ _ => WalkPin.leaf (fun _ h => h.1) _ _
        · exact WalkPin.fail _

/-- CANDIDATE (round 98). **Every walk keeps `StoreHome N Q`** when the allocations lie in `Q`, with
no premise on the cursor's code. -/
theorem walk_keep98 (hA : AllocQ98 ctx Q) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    WalkPin (SH98 N Q) (SH98 N Q) (fun _ => True) (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_keep98 _) ?_
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W _ => WalkPin (SH98 N Q) (SH98 N Q) (fun _ => True) W)
      (fun s after _ => WalkPin.leaf (fun _ h => h) _ _)
      (fun e _ => WalkPin.fail e)
      (fun s _ _ hK => WalkPin.seq (stmtFx_keep98 hA s) hK)
      (fun c yes no after K k hb hv hP => ?_)
      (fun s after K l i B hd hK hB => WalkPin.cond fun f vs _ hvs =>
        WalkPin.mono (dynK_keep98 hK vs) (fun _ h => h.1) (fun _ h => h))
      (WalkPin.leaf (fun _ h => h) _ _) p.todo [] _ (WalkPin.leaf (fun _ h => h) _ _)
    refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkPin.fail _
  · exact flat_keep98 hA layout p

theorem walk_keepsRun98 (hA : AllocQ98 ctx Q) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hs : StoreHome N Q p.names) {σ : DistState} {fr : Expr.Frame × List Statement}
    (hr : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr) : StoreHome N Q fr.1.names :=
  (walk_keep98 (N := N) hA layout p).keeps (p.frame σ) fr.1 hs (by show Prod.fst <$> _ = _; rw [hr]; rfl)

end

/-! ### Along every run of a K23 thread -/

/-- Round 98. `StoreHome N Q` at a program state: at a ready cursor and at every continuation of a
waiting group. -/
def CurSH98 (N : List Name) (Q : Addr → Prop) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → StoreHome N Q p.names
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → StoreHome N Q p.names

theorem genK23_next_SH98 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {NN : List Name} {Q : Addr → Prop}
    (hA : AllocQ98 (genArgs N E C T r bx tx).worker Q) {p : Cursor} (σ : DistState)
    (hc : NCL p.todo) (hi : StoreHome NN Q p.names) :
    Cursor.Conts (fun q => StoreHome NN Q q.names) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : StoreHome NN Q fr.1.names := walk_keepsRun98 hA _ p hi hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc' : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := Unroll.cutIn_names (rest_namesCut (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr)) hc'
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => (hn vs q hq).storeHome hs

/-- CANDIDATE (round 98). **A `StoreHome` invariant along every run of a K23 thread**: if the start
cursor satisfies `StoreHome NN Q` and the thread's allocations lie in `Q`, every reachable state
does. -/
theorem genK23_reachSH98 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {NN : List Name} {Q : Addr → Prop} (hA : AllocQ98 (genArgs N E C T r bx tx).worker Q)
    (h0 : ∀ p, (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p) →
      StoreHome NN Q p.names)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : CurSH98 NN Q c := by
  induction h with
  | start h => intro p hp; subst hp; exact h0 p h
  | @next pc σ c hpc hc ih =>
    have hC := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_SH98 plan N E C T r bx tx hA σ (hC p rfl) (ih p rfl)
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


/-! ### The K23 instances: names outside `k23ShN` -/

/-- Round 98. The names of `N0` outside `k23ShN`. -/
def k23N1 : List Name := N0.filter fun n => !k23ShN.contains n

/-- Round 98. The names of the four `k23RO` buffers. -/
def k23RON : List Name := [`num_tokens_per_rank, `num_tokens_per_expert, `per_expert_buffer, `barrier_signal]

/-- Round 98. The names of `k23N1` that are not `k23RO` buffers. -/
def k23S1 : List Name := k23N1.filter fun n => !k23RON.contains n

/-- Round 98. A local cell of thread `tx` of CTA `(r, bx)`, or a cell of a `k23RO` buffer of rank `r`. -/
def k23QA (r bx tx : Nat) (p : Addr) : Prop := LocT r bx tx p ∨ (p.space = .global r ∧ p.region ∈ k23RO)

theorem k23QA_closed (r bx tx : Nat) : BaseClosed (k23QA r bx tx) := by
  rintro p q hs hr (h | ⟨h1, h2⟩)
  · exact .inl (by unfold LocT at h ⊢; rw [hs]; exact h)
  · exact .inr ⟨hs.trans h1, hr ▸ h2⟩

theorem allocQ_locT98 (N E C T r bx tx : Nat) : AllocQ98 (genArgs N E C T r bx tx).worker (LocT r bx tx) :=
  fun a ha _ => genK23_alloc_locT N E C T r bx tx a ha 0

theorem allocQ_QA98 (N E C T r bx tx : Nat) : AllocQ98 (genArgs N E C T r bx tx).worker (k23QA r bx tx) :=
  fun a ha _ => .inl (genK23_alloc_locT N E C T r bx tx a ha 0)

/-- Round 98. **The start frame binds the names of `k23N1` only to `k23RO` buffers of rank `r`**
(and `k23S1` to none): the exchange names and the other tensors are not in `k23N1`. -/
theorem genK23_start_SH98 {N E C T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    StoreHome k23N1 (k23QA r bx tx) (wFrame r bx tx fr).names ∧
      StoreHome k23S1 (LocT r bx tx) (wFrame r bx tx fr).names := by
  have key : ∀ n reg, (n, Expr.Scalar.region reg) ∈ (wFrame r bx tx fr).names →
      (n ∉ k23N1) ∨ (n ∉ k23S1 ∧ reg.base.space = .global r ∧ reg.base.region ∈ k23RO) := by
    intro n reg hm
    rcases List.mem_append.1 hm with hm | hm
    · simp only [wxs, WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
        List.not_mem_nil, or_false] at hm
      rcases hm with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> exact .inl (by decide +kernel)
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
        all_goals first
          | exact .inl (by decide +kernel)
          | exact .inr ⟨by decide +kernel, by simp [view], by simp [view, k23RO]⟩
  refine ⟨fun n reg hm hn => ?_, fun n reg hm hn => ?_⟩
  · rcases key n reg hm with h1 | ⟨-, h2, h3⟩
    · exact absurd hn h1
    · exact .inr ⟨h2, h3⟩
  · have hn1 : n ∈ k23N1 := List.mem_of_mem_filter hn
    rcases key n reg hm with h1 | ⟨h1, -⟩
    · exact absurd hn1 h1
    · exact absurd hn h1

/-- CANDIDATE (round 98). **The alias invariant of K23 along every run** (the `ColOK`-style part):
at every reachable state of thread `tx` of CTA `(r, bx)`, every cursor binds a name of `N0` outside
`k23ShN` only to a local cell of the thread or a `k23RO` buffer of rank `r`, and one that is not a
`k23RO` name only to a local cell. In particular no name outside `k23ShN` is bound to a `k23ShN`
buffer. -/
theorem genK23_reach_SH98 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) :
    CurSH98 k23N1 (k23QA r bx tx) c ∧ CurSH98 k23S1 (LocT r bx tx) c :=
  ⟨genK23_reachSH98 plan env σ₀ hN hr hbx htx (allocQ_QA98 N E C T r bx tx)
      (fun p hp => by
        obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hp
        exact (genK23_start_SH98 hf).1) h,
    genK23_reachSH98 plan env σ₀ hN hr hbx htx (allocQ_locT98 N E C T r bx tx)
      (fun p hp => by
        obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hp
        exact (genK23_start_SH98 hf).2) h⟩


/-! ## Part 3: the store and read chains with the allocation case through `genK23_alloc_locT` -/

/-- Round 98. The pending write-back cell of `ctx` (a local cell of its own thread) lies in `Q`. -/
def WbQ98 (ctx : Worker) (Q : Addr → Prop) : Prop :=
  ∀ g t, ctx.thread = some (g, t) → ∀ p : Addr, p.space = .local ctx.cta t → Q p

section
variable {N : List Name} {Q : Addr → Prop} {ctx : Worker} {lib : Ops.Library}

open private store from VeriTile.TileLang.Scale.Cursor in
theorem writeback_storesA (hW : WbQ98 ctx Q) (pending : Option LocalWord) :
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
      exact hW _ _ hth _ hsp
    · exact FxStores.fail _
  · exact FxStores.fail _

open private store from VeriTile.TileLang.Scale.Cursor in
theorem writeback_rdRA (hW : WbQ98 ctx Q) (pending : Option LocalWord) :
    FxRd N Q (LocalWord.writeback ctx pending) := by
  refine ⟨writeback_storesA hW pending, fun f _ p hp => ?_⟩
  unfold LocalWord.writeback at hp
  repeat' split at hp
  all_goals simp [Fx.ok, Fx.fail, store] at hp

open private allocate_shape from VeriTile.TileLang.Exec.Footprint in
theorem allocFx_storesA (hA : AllocQ98 ctx Q) (a : Allocation) (ha : a ∈ ctx.allocs) :
    FxStores N Q (allocFx ctx a) where
  keeps f f' h hr := by
    obtain ⟨-, hn⟩ := allocate_shape ctx f f' a hr
    intro n r hmr hnN
    rcases hn n r hmr with hmr | hb
    · exact h n r hmr hnN
    · rw [hb]; exact hA a ha _
  writes _ _ p hp := by simp [allocFx] at hp

theorem allocFx_rdRA (hA : AllocQ98 ctx Q) (a : Allocation) (ha : a ∈ ctx.allocs) :
    FxRd N Q (allocFx ctx a) := ⟨allocFx_storesA hA a ha, fun _ _ p hp => by simp [allocFx] at hp⟩

end

section
variable {N : List Name} {Q : Addr → Prop}

mutual
/-- CANDIDATE (round 98). `stmtFx_stores` with the allocation case through `AllocQ98` instead of
"every non-global cell is in `Q`". -/
theorem stmtFx_storesA (hQ : BaseClosed Q) (ctx : Worker) (hA : AllocQ98 ctx Q) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) :
    ∀ (s : Statement), s.storeNames ⊆ N → FxStores N Q (stmtFx ctx s lib)
  | .assign dst x, hN => by
    cases dst <;> cases x
    all_goals first
      | exact stepFx_stores hQ _ hN
      | (simp only [stmtFx]
         split
         · rename_i a ha
           exact allocFx_storesA hA a (List.mem_of_find?_eq_some ha)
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
    FxStores.counter (stmtsFx_storesA hQ ctx hA hk code (fun _ h => hN (by simpa [Statement.storeNames] using h)))
      cv code
  | .branch c yes no, hN => by
    refine FxStores.cond fun r _ => ?_
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_storesA hQ ctx hA hk no
          (fun _ h => hN (by simp [Statement.storeNames, h]))
      · exact stmtsFx_storesA hQ ctx hA hk yes
          (fun _ h => hN (by simp [Statement.storeNames, h]))
    | _ => exact FxStores.fail _
  | .loop bs iter args code, hN => by
    simp only [stmtFx]
    split
    · rename_i l _
      refine FxStores.cond fun plan ⟨f, hf⟩ => ?_
      exact FxStores.iter plan fun b hb =>
        FxStores.scope (loopPlan_integer hf b hb)
          (stmtsFx_storesA hQ ctx hA hk code (fun _ h => hN (by simpa [Statement.storeNames] using h)))
    · exact FxStores.fail _

/-- Round 98. Statement lists. -/
theorem stmtsFx_storesA (hQ : BaseClosed Q) (ctx : Worker) (hA : AllocQ98 ctx Q) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) :
    ∀ (ss : List Statement), Statement.storeNamesL ss ⊆ N → FxStores N Q (stmtsFx ctx ss lib)
  | [], _ => FxStores.ok
  | s :: ss, hN =>
    FxStores.seq (stmtFx_storesA hQ ctx hA hk s (fun _ h => hN (by simp [Statement.storeNamesL, h])))
      (stmtsFx_storesA hQ ctx hA hk ss (fun _ h => hN (by simp [Statement.storeNamesL, h])))
end

mutual
/-- CANDIDATE (round 98). `stmtFx_rdR` with the allocation case through `AllocQ98`. -/
theorem stmtFx_rdRA (hQ : BaseClosed Q) (ctx : Worker) (hA : AllocQ98 ctx Q) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) (hr : ContractsRd N Q ctx lib) :
    ∀ (s : Statement), s.storeNames ⊆ N → rdNS s ⊆ N → FxRd N Q (stmtFx ctx s lib)
  | .assign dst x, hN, hR => by
    have st : FxRd N Q (stepFx (.assign dst x)) :=
      FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
    cases dst <;> cases x
    all_goals first
      | exact st
      | (simp only [stmtFx]
         split
         · rename_i a ha
           exact allocFx_rdRA hA a (List.mem_of_find?_eq_some ha)
         · exact st)
  | .annotate .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .update .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .invoke n args, hN, _ => invokeFx_rdR hk hr n args hN
  | .ret .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .kernel .., hN, _ => rd_step0 hQ _ (fun _ h => by simp [Statement.storeNames] at h ⊢; exact hN h)
      fun f => by simp [Expr.stepReads]
  | .role .., hN, _ => rd_step0 hQ _ (fun _ h => by simp [Statement.storeNames] at h ⊢; exact hN h)
      fun f => by simp [Expr.stepReads]
  | .assertStatic .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .breakLoop, hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .continueLoop, hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .whileLoop cv code, hN, hR =>
    counter_rdR hQ (stmtsFx_rdRA hQ ctx hA hk hr code
      (fun _ h => hN (by simpa [Statement.storeNames] using h)) (fun _ h => hR (by simp [rdNS, h])))
      cv code (fun _ h => hR (by simp [rdNS, h]))
  | .branch c yes no, hN, hR => by
    refine FxRd.cond (fun f hs => evalReads_rdR hQ hs c (fun _ h => hR (by simp [rdNS, h]))) fun r _ => ?_
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_rdRA hQ ctx hA hk hr no
          (fun _ h => hN (by simp [Statement.storeNames, h])) (fun _ h => hR (by simp [rdNS, h]))
      · exact stmtsFx_rdRA hQ ctx hA hk hr yes
          (fun _ h => hN (by simp [Statement.storeNames, h])) (fun _ h => hR (by simp [rdNS, h]))
    | _ => exact FxRd.fail _
  | .loop bs iter args code, hN, hR => by
    simp only [stmtFx]
    split
    · rename_i l hl
      refine FxRd.cond (fun f hs => planReads_rdR hQ hs hl (fun _ h => hR (by simp [rdNS, h])))
        fun plan ⟨f, hf⟩ => ?_
      exact FxRd.iter plan fun b hb =>
        FxRd.scope (loopPlan_integer hf b hb)
          (stmtsFx_rdRA hQ ctx hA hk hr code (fun _ h => hN (by simpa [Statement.storeNames] using h))
            (fun _ h => hR (by simp [rdNS, h])))
    · exact FxRd.fail _

/-- Round 98. Statement lists. -/
theorem stmtsFx_rdRA (hQ : BaseClosed Q) (ctx : Worker) (hA : AllocQ98 ctx Q) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) (hr : ContractsRd N Q ctx lib) :
    ∀ (ss : List Statement), Statement.storeNamesL ss ⊆ N → rdNL ss ⊆ N → FxRd N Q (stmtsFx ctx ss lib)
  | [], _, _ => FxRd.ok
  | s :: ss, hN, hR =>
    FxRd.seq (stmtFx_rdRA hQ ctx hA hk hr s (fun _ h => hN (by simp [Statement.storeNamesL, h]))
        (rdNL_head hR))
      (stmtsFx_rdRA hQ ctx hA hk hr ss (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_tail hR))
end

end

section
variable {N : List Name} {Q : Addr → Prop} {ctx : Worker} {lib : Ops.Library}

/-- CANDIDATE (round 98). **`walk_storesP` with the allocations and the write-back in `Q`**, for a
`Q` that need not contain every non-global cell (such as `LocT r bx tx`). -/
theorem walk_storesPA (hQ : BaseClosed Q) (hA : AllocQ98 ctx Q) (hW : WbQ98 ctx Q)
    (hk : ContractsStore N Q ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) : WalkStores N Q (Unroll.walk ctx layout p lib) :=
  walk_storesP (stmtFx_storesA hQ ctx hA hk) (writeback_storesA hW) layout p hN

/-- CANDIDATE (round 98). **`walk_rdRP` with the allocations and the write-back in `Q`.** -/
theorem walk_rdRPA (hQ : BaseClosed Q) (hA : AllocQ98 ctx Q) (hW : WbQ98 ctx Q)
    (hk : ContractsStore N Q ctx lib) (hr : ContractsRd N Q ctx lib)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.code ⊆ N) (hR : rdNL p.code ⊆ N) :
    WalkRdR N Q (Unroll.walk ctx layout p lib) :=
  walk_rdRP hQ (stmtFx_rdRA hQ ctx hA hk hr) (writeback_rdRA hW) layout p hN hR

end

/-- Round 98. The write-back cell of a K23 thread is one of its local cells. -/
theorem wbQ_locT98 (N E C T r bx tx : Nat) : WbQ98 (genArgs N E C T r bx tx).worker (LocT r bx tx) := by
  intro g t h p hp
  have e : (genArgs N E C T r bx tx).worker.thread = some (_, tx) := rfl
  rw [e] at h
  cases h
  exact hp

theorem wbQ_QA98 (N E C T r bx tx : Nat) : WbQ98 (genArgs N E C T r bx tx).worker (k23QA r bx tx) :=
  fun g t h p hp => .inl (wbQ_locT98 N E C T r bx tx g t h p hp)


/-! ## Part 1 b: the walk without the names of nested stops

`walk_storesP`/`walk_rdRP` bound a spliced branch by all names of its arms, including those of
the sites the walk stops at inside them (for K23, the `T.st`/`T.ld` operands of `if65`). The
versions below bound the walk only by the **own** names (`ownS98`, `ownR98`) of the statements of
the code that are not sites: a statement the walk runs whole has no nested stop, so all its
nested statements are non-sites; a spliced branch contributes its condition; a walked loop its
header. -/

/-- Round 98. The names a statement itself (not its nested code) may store through. -/
def ownS98 : Statement → List Name
  | .assign dst x => dst.storeName ++ x.callNames
  | .update dst _ _ => dst.storeName
  | .invoke _ args => argHeadNames args
  | _ => []

/-- Round 98. The names a statement itself (not its nested code) may load through. -/
def ownR98 : Statement → List Name
  | .assign dst x => rdNP dst ++ (rdNV x ++ rdNT x)
  | .update dst _ x => rdNU dst ++ rdNV x
  | .invoke _ args => rdNA args
  | .branch c _ _ => rdNV c
  | .loop bs it args body => loopRdN (.loop bs it args body)
  | .whileLoop c _ => rdNV c
  | _ => []

/-- Round 98. The own names of `t` lie in `NS` (stores) and `NR` (loads). -/
def OwnOK98 (NS NR : List Name) (t : Statement) : Prop := ownS98 t ⊆ NS ∧ ownR98 t ⊆ NR

section
variable {NS NR : List Name}

mutual
/-- Round 98. A statement's store and read names are the own names of its nested statements. -/
theorem own_names98 : ∀ s : Statement, (∀ t ∈ s.subs, OwnOK98 NS NR t) →
    s.storeNames ⊆ NS ∧ rdNS s ⊆ NR
  | .assign dst x, h => by
    have h0 := h _ (Statement.mem_subs_self _)
    exact ⟨by simpa [ownS98, Statement.storeNames] using h0.1, by simpa [ownR98, rdNS] using h0.2⟩
  | .update dst o x, h => by
    have h0 := h _ (Statement.mem_subs_self _)
    exact ⟨by simpa [ownS98, Statement.storeNames] using h0.1, by simpa [ownR98, rdNS] using h0.2⟩
  | .invoke c args, h => by
    have h0 := h _ (Statement.mem_subs_self _)
    exact ⟨by simpa [ownS98, Statement.storeNames] using h0.1, by simpa [ownR98, rdNS] using h0.2⟩
  | .branch c yes no, h => by
    have h0 := h _ (Statement.mem_subs_self _)
    have hy := own_namesL98 yes fun t ht => h t (by simp [Statement.subs, ht])
    have hn := own_namesL98 no fun t ht => h t (by simp [Statement.subs, ht])
    refine ⟨fun x hx => ?_, fun x hx => ?_⟩
    · simp only [Statement.storeNames, List.mem_append] at hx
      rcases hx with hx | hx
      · exact hy.1 hx
      · exact hn.1 hx
    · simp only [rdNS, List.mem_append] at hx
      rcases hx with hx | hx | hx
      · exact h0.2 (by simpa [ownR98] using hx)
      · exact hy.2 hx
      · exact hn.2 hx
  | .loop bs it args body, h => by
    have h0 := h _ (Statement.mem_subs_self _)
    have hb := own_namesL98 body fun t ht => h t (by simp [Statement.subs, ht])
    refine ⟨fun x hx => hb.1 (by simpa [Statement.storeNames] using hx), fun x hx => ?_⟩
    simp only [rdNS, List.mem_append] at hx
    rcases hx with hx | hx
    · exact h0.2 (by simpa [ownR98] using hx)
    · exact hb.2 hx
  | .whileLoop c body, h => by
    have h0 := h _ (Statement.mem_subs_self _)
    have hb := own_namesL98 body fun t ht => h t (by simp [Statement.subs, ht])
    refine ⟨fun x hx => hb.1 (by simpa [Statement.storeNames] using hx), fun x hx => ?_⟩
    simp only [rdNS, List.mem_append] at hx
    rcases hx with hx | hx
    · exact h0.2 (by simpa [ownR98] using hx)
    · exact hb.2 hx
  | .kernel g bs body, h => by
    have hb := own_namesL98 body fun t ht => h t (by simp [Statement.subs, ht])
    exact ⟨fun x hx => hb.1 (by simpa [Statement.storeNames] using hx),
      fun x hx => hb.2 (by simpa [rdNS] using hx)⟩
  | .role n body, h => by
    have hb := own_namesL98 body fun t ht => h t (by simp [Statement.subs, ht])
    exact ⟨fun x hx => hb.1 (by simpa [Statement.storeNames] using hx),
      fun x hx => hb.2 (by simpa [rdNS] using hx)⟩
  | .annotate .., _ => ⟨fun _ h => by simp [Statement.storeNames] at h, fun _ h => by simp [rdNS] at h⟩
  | .ret .., _ => ⟨fun _ h => by simp [Statement.storeNames] at h, fun _ h => by simp [rdNS] at h⟩
  | .assertStatic .., _ => ⟨fun _ h => by simp [Statement.storeNames] at h, fun _ h => by simp [rdNS] at h⟩
  | .breakLoop, _ => ⟨fun _ h => by simp [Statement.storeNames] at h, fun _ h => by simp [rdNS] at h⟩
  | .continueLoop, _ => ⟨fun _ h => by simp [Statement.storeNames] at h, fun _ h => by simp [rdNS] at h⟩

theorem own_namesL98 : ∀ l : List Statement, (∀ t ∈ Statement.subsL l, OwnOK98 NS NR t) →
    Statement.storeNamesL l ⊆ NS ∧ rdNL l ⊆ NR
  | [], _ => ⟨fun _ h => by simp [Statement.storeNamesL] at h, fun _ h => by simp [rdNL] at h⟩
  | s :: ss, h => by
    have h1 := own_names98 s fun t ht => h t (by simp [Statement.subsL, ht])
    have h2 := own_namesL98 ss fun t ht => h t (by simp [Statement.subsL, ht])
    refine ⟨fun x hx => ?_, fun x hx => ?_⟩
    · simp only [Statement.storeNamesL, List.mem_append] at hx
      rcases hx with hx | hx
      · exact h1.1 hx
      · exact h2.1 hx
    · simp only [rdNL, List.mem_append] at hx
      rcases hx with hx | hx
      · exact h1.2 hx
      · exact h2.2 hx
end

end

mutual
/-- Round 98. No nested statement of `s` satisfies `q` if `anyNested q s` is false. -/
theorem anyNested_subs98 {q : Statement → Bool} : ∀ s : Statement, Macro.anyNested q s = Bool.false →
    ∀ t ∈ s.subs, q t = Bool.false
  | .branch c yes no, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons, List.mem_append] at ht
    rcases ht with rfl | ht | ht
    · exact h.1.1
    · exact anyNestedL_subs98 yes h.1.2 t ht
    · exact anyNestedL_subs98 no h.2 t ht
  | .loop bs it args body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedL_subs98 body h.2 t ht
  | .kernel g bs body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedL_subs98 body h.2 t ht
  | .role n body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedL_subs98 body h.2 t ht
  | .whileLoop c body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedL_subs98 body h.2 t ht
  | .assign .., h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h
  | .update .., h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h
  | .invoke .., h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h
  | .annotate .., h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h
  | .ret .., h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h
  | .assertStatic .., h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h
  | .breakLoop, h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h
  | .continueLoop, h, t, ht => by simp only [Statement.subs, List.mem_singleton] at ht; subst ht; exact h

theorem anyNestedL_subs98 {q : Statement → Bool} : ∀ l : List Statement, Macro.anyNestedList q l = Bool.false →
    ∀ t ∈ Statement.subsL l, q t = Bool.false
  | [], _, t, ht => by simp [Statement.subsL] at ht
  | s :: ss, h, t, ht => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [Statement.subsL, List.mem_append] at ht
    rcases ht with ht | ht
    · exact anyNested_subs98 s h.1 t ht
    · exact anyNestedL_subs98 ss h.2 t ht
end

theorem site_of_stop98 {sg : List Name} {t : Statement} (h : Unroll.stop sg t = Bool.false) :
    Cursor.site sg t = Bool.false := by
  simp only [Unroll.stop, Bool.or_eq_false_iff] at h; exact h.1

/-- Round 98. The statements of the walked prefix at every depth are statements of the cursor's code. -/
theorem stopPre_subs98 (p : Cursor) :
    ∀ t ∈ Statement.subsL (p.todo.takeWhile fun s => !Unroll.stop p.signals s), t ∈ Statement.subsL p.code := by
  obtain ⟨t, ht⟩ := stopPre_code98 p
  intro x hx
  rw [ht, Statement.subsL_append]; exact List.mem_append_left _ hx

theorem subs_twApp98 {sg : List Name} {c : Value} {yes no after : List Statement} (b : Bool) :
    ∀ t ∈ Statement.subsL (((if b then yes else no) ++ after).takeWhile fun s => !Unroll.stop sg s),
      t ∈ Statement.subsL (Statement.branch c yes no :: after.takeWhile fun s => !Unroll.stop sg s) := by
  intro t ht
  have hy : ∀ t ∈ Statement.subsL (if b then yes else no), t ∈ (Statement.branch c yes no).subs := by
    intro y hy; cases b <;> simp at hy <;> simp [Statement.subs, hy]
  simp only [Statement.subsL, List.mem_append]
  rcases tw_app98 (fun s => !Unroll.stop sg s) (if b then yes else no) after with e | e <;> rw [e] at ht
  · exact .inl (hy t (Statement.subsL_takeWhile _ _ t ht))
  · rw [Statement.subsL_append] at ht
    rcases List.mem_append.1 ht with ht | ht
    · exact .inl (hy t ht)
    · exact .inr ht

section
variable {NS NR : List Name} {Q : Addr → Prop} {ctx : Worker} {lib : Ops.Library}

/-- CANDIDATE (round 98). **The walk, own names of the non-site code only**: if every non-site
statement of the cursor's code, at every depth, stores only through names of `NS`, the walk keeps
`StoreHome NS Q` and writes only `Q` cells. -/
theorem walk_storesG (hS : ∀ s, s.storeNames ⊆ NS → FxStores NS Q (stmtFx ctx s lib))
    (hW : ∀ pd, FxStores NS Q (LocalWord.writeback ctx pd))
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hG : ∀ t ∈ Statement.subsL p.code, Cursor.site p.signals t = Bool.false → OwnOK98 NS NR t) :
    WalkStores NS Q (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkStores.seq (hW _) ?_
    refine Unroll.walkL_recP98 ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL (l.takeWhile fun s => !Unroll.stop p.signals s),
        Cursor.site p.signals t = Bool.false → OwnOK98 NS NR t) → WalkStores NS Q W)
      (fun s after _ _ => WalkStores.leaf _ _)
      (fun e _ _ => WalkStores.fail e)
      (fun s after _ hst han hK hG => by
        rw [tw_cons_nostop98 hst] at hG
        have hs := (own_names98 (NS := NS) (NR := NR) s fun t ht =>
          hG t (by simp [Statement.subsL, ht]) (site_of_stop98 (anyNested_subs98 s han t ht))).1
        exact WalkStores.seq (hS s hs) (hK fun t ht => hG t (by simp [Statement.subsL, ht])))
      (fun c yes no after K k hst hb hv hP hG => ?_)
      (fun s after K l i B hst hd hK hB hG => by
        rw [tw_cons_nostop98 hst] at hG
        exact WalkStores.cond fun vs _ =>
          Unroll.dynK_stores (hK fun t ht => hG t (by simp [Statement.subsL, ht]))
            (hB fun t ht => hG t (by
              simp [Statement.subsL, Unroll.dynamicCells_subs hd t (Statement.subsL_takeWhile _ _ t ht)])) vs)
      (fun _ => WalkStores.leaf _ _) p.todo [] _ (fun _ => WalkStores.leaf _ _) ?_
    · rw [tw_cons_nostop98 hst] at hG
      refine WalkStores.cond fun v _ => ?_
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb]
        exact hP b fun t ht => hG t (subs_twApp98 b t ht)
      · rw [hv v fun b h => hv' ⟨b, h⟩]
        exact WalkStores.fail _
    · intro t ht; rw [List.append_nil] at ht; exact hG t (stopPre_subs98 p t ht)
  · rename_i hfl
    have hc := anyNestedL_subs98 p.code (by simpa using hfl)
    exact flat_storesP hS hW layout p (own_namesL98 (NS := NS) (NR := NR) p.code fun t ht => hG t ht (hc t ht)).1

/-- CANDIDATE (round 98). **The read walk, own names of the non-site code only.** If every non-site
statement of the cursor's code, at every depth, stores only through names of `NS ⊆ NR` and loads
only through names of `NR`, the walk keeps `StoreHome NR Q` and loads only `Q` cells. -/
theorem walk_rdRG (hQ : BaseClosed Q) (hNR : NS ⊆ NR)
    (hS : ∀ s, s.storeNames ⊆ NR → rdNS s ⊆ NR → FxRd NR Q (stmtFx ctx s lib))
    (hW : ∀ pd, FxRd NR Q (LocalWord.writeback ctx pd))
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hG : ∀ t ∈ Statement.subsL p.code, Cursor.site p.signals t = Bool.false → OwnOK98 NS NR t) :
    WalkRdR NR Q (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkRdR.seq (hW _) ?_
    refine Unroll.walkL_recP98 ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL (l.takeWhile fun s => !Unroll.stop p.signals s),
        Cursor.site p.signals t = Bool.false → OwnOK98 NS NR t) → WalkRdR NR Q W)
      (fun s after _ _ => WalkRdR.leaf _ _)
      (fun e _ _ => WalkRdR.fail e)
      (fun s after _ hst han hK hG => by
        rw [tw_cons_nostop98 hst] at hG
        have hs := own_names98 (NS := NS) (NR := NR) s fun t ht =>
          hG t (by simp [Statement.subsL, ht]) (site_of_stop98 (anyNested_subs98 s han t ht))
        exact WalkRdR.seq (hS s (fun _ h => hNR (hs.1 h)) hs.2)
          (hK fun t ht => hG t (by simp [Statement.subsL, ht])))
      (fun c yes no after K k hst hb hv hP hG => ?_)
      (fun s after K l i B hst hd hK hB hG => by
        rw [tw_cons_nostop98 hst] at hG
        obtain ⟨hl, -, -⟩ := dyn_rdR hd
        have h0 := (hG s (by simp [Statement.subsL, Statement.mem_subs_self]) (site_of_stop98 hst)).2
        obtain ⟨bs, it, args, rfl, -⟩ := Unroll.dynamicCells_shape hd
        exact WalkRdR.cond (fun f hf => planReads_rdR hQ hf hl (fun _ h => h0 (by simpa [ownR98] using h)))
          fun vs _ =>
          dynK_rdR (hK fun t ht => hG t (by simp [Statement.subsL, ht]))
            (hB fun t ht => hG t (by
              simp [Statement.subsL, Unroll.dynamicCells_subs hd t (Statement.subsL_takeWhile _ _ t ht)])) vs)
      (fun _ => WalkRdR.leaf _ _) p.todo [] _ (fun _ => WalkRdR.leaf _ _) ?_
    · rw [tw_cons_nostop98 hst] at hG
      have h0 := (hG _ (by simp [Statement.subsL, Statement.mem_subs_self]) (site_of_stop98 hst)).2
      refine WalkRdR.cond (fun f hf => evalReads_rdR hQ hf c (fun _ h => h0 (by simpa [ownR98] using h)))
        fun v _ => ?_
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb]
        exact hP b fun t ht => hG t (subs_twApp98 b t ht)
      · rw [hv v fun b h => hv' ⟨b, h⟩]
        exact WalkRdR.fail _
    · intro t ht; rw [List.append_nil] at ht; exact hG t (stopPre_subs98 p t ht)
  · rename_i hfl
    have hc := anyNestedL_subs98 p.code (by simpa using hfl)
    have h := own_namesL98 (NS := NS) (NR := NR) p.code fun t ht => hG t ht (hc t ht)
    exact flat_rdRP hS hW layout p (fun _ hx => hNR (h.1 hx)) h.2

end


/-! ## `K23PlainFoot` from a statement-level premise -/

/-- **Named premise `K23OwnOK`** (round 98; not proved here). At a reachable CTA 0 cursor other than
the start, every statement of the remaining code, at every depth, that is plain (`k23PlainS`) and
not a site of the cursor stores itself only through names of `k23S1` (the names of `N0` outside `k23ShN` and the
`k23RO` names) and loads itself only through names of `k23N1` (the names of `N0` outside
`k23ShN`). It is about the code only, not the memory or the frame. Evaluation (not a proof): every
statement of `C0`, at every depth, satisfies it. -/
def K23OwnOK (N : Nat) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r tx p, r < N → tx < 128 → PCReach l (genAgent r 0 tx) (.ready (.ok p)) →
    l.start (genAgent r 0 tx) ≠ some (.ok p) →
    ∀ t ∈ Statement.subsL p.todo, k23PlainS t = Bool.true → Cursor.site p.signals t = Bool.false →
      OwnOK98 k23S1 k23N1 t

theorem k23S1_sub : k23S1 ⊆ k23N1 := fun _ h => List.mem_of_mem_filter h

/-- CANDIDATE (round 98). **`K23PlainFoot` from `K23OwnOK`.** The writes of a plain cursor go
through `walk_storesG` with `Q := LocT r 0 tx` (store names in `k23S1`, bound only to local cells by
`genK23_reach_SH98`); its loads go through `walk_rdRG` with `Q := k23QA r 0 tx` (read names in
`k23N1`, bound only to local cells and `k23RO` buffers). Allocations and the write-back are local
(`genK23_alloc_locT`, `wbQ_locT98`). -/
theorem genK23_plainFoot98 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hok : K23OwnOK N (genK23Launch plan env σ₀ N E C A T)) :
    K23PlainFoot N (genK23Launch plan env σ₀ N E C A T) := by
  intro r tx p hr htx hreach hns hpl m q k md hacc
  obtain ⟨h1, h2⟩ := genK23_reach_SH98 plan env σ₀ hN hr (by omega : 0 < N + 1) htx hreach
  have hA := h1 p rfl
  have hB := h2 p rfl
  have hG : ∀ t ∈ Statement.subsL p.code, Cursor.site p.signals t = Bool.false → OwnOK98 k23S1 k23N1 t := by
    intro t ht hs
    exact hok r tx p hr htx hreach hns t (Statement.subsL_takeWhile _ _ t ht)
      (List.all_eq_true.1 hpl t ht) hs
  rcases segOcc_access hacc with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · rw [genK23_program plan env σ₀ hr (by omega) htx] at h
    have hW := walk_rdRG (k23QA_closed r 0 tx) k23S1_sub
      (stmtFx_rdRA (k23QA_closed r 0 tx) _ (allocQ_QA98 N E C T r 0 tx)
        (threadLibraryAt_contractsStore (k23QA_closed r 0 tx) _ (genArgs N E C T r 0 tx).worker.mode (genArgs N E C T r 0 tx).worker.support (genArgs N E C T r 0 tx).worker.rounding plan)
        (threadLibraryAt_contractsRd (k23QA_closed r 0 tx) _ (genArgs N E C T r 0 tx).worker.mode (genArgs N E C T r 0 tx).worker.support (genArgs N E C T r 0 tx).worker.rounding plan))
      (writeback_rdRA (wbQ_QA98 N E C T r 0 tx)) (genArgs N E C T r 0 tx).signalRegion p hG
    rcases hW.reads { p.frame (.single default) with memory := m } hA q h with hl | ⟨hs, hreg⟩
    · exact .inl hl
    · exact .inr ⟨hs, rfl, hreg⟩
  · rw [genK23_program plan env σ₀ hr (by omega) htx] at h
    have hW := walk_storesG (NR := k23N1)
      (stmtFx_storesA (locT_closed r 0 tx) _ (allocQ_locT98 N E C T r 0 tx)
        (threadLibraryAt_contractsStore (locT_closed r 0 tx) _ (genArgs N E C T r 0 tx).worker.mode (genArgs N E C T r 0 tx).worker.support (genArgs N E C T r 0 tx).worker.rounding plan))
      (writeback_storesA (wbQ_locT98 N E C T r 0 tx)) (genArgs N E C T r 0 tx).signalRegion p hG
    exact .inl (hW.writes { p.frame (.single default) with memory := m } hB q h)

section TwinsO
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 98). **DRF of every segment pair under the code premise `K23OwnOK`**:
`genK23_noRace_allH` with `K23PlainFoot` from `genK23_plainFoot98`. The seven other premises are
those of `genK23_noRace_segR`. -/
theorem genK23_noRace_allO {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hok : K23OwnOK N (genK23Launch plan env σ₀ N E C A T)) {r bx t r' bx' t' : Nat} (hr : r < N)
    (hbx : bx < N + 1) (ht : t < 128) (hr' : r' < N) (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_allH plan env σ₀ hN hS hP hNE hro hR run hlink (genK23_plainFoot98 plan env σ₀ hN hok)
    hr hbx ht hr' hbx' ht' hij hoi hsi hoj hsj

/-- CANDIDATE (round 98). `genK23_noRace_segAllH` with `K23PlainFoot` from `K23OwnOK`. -/
theorem genK23_noRace_segAllO {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace)
    (hok : K23OwnOK N (genK23Launch plan env σ₀ N E C A T)) {i j : Nat} {a b : Agent}
    {rd wr rd' wr' : Set Addr} (hij : i < j)
    (hoi : f.history[i]? = some (.segment a rd wr)) (hoj : f.history[j]? = some (.segment b rd' wr')) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_segAllH plan env σ₀ hN hS hP hNE hro hR run hlink (genK23_plainFoot98 plan env σ₀ hN hok)
    hij hoi hoj

end TwinsO


/-! ## Axiom checks -/

#axiomsClean Unroll.walkL_recP98
#axiomsClean tw_pre98
#axiomsClean tw_app98
#axiomsClean stopPre_code98
#axiomsClean tw_cons_nostop98
#axiomsClean stmtsFx_of98
#axiomsClean flat_storesP
#axiomsClean walk_storesP
#axiomsClean walk_storesPL
#axiomsClean stmtsFx_rdOf98
#axiomsClean flat_rdRP
#axiomsClean walk_rdRP
#axiomsClean walk_rdRPL
#axiomsClean flat_pinP
#axiomsClean walk_pinP
#axiomsClean stepFx_keep98
#axiomsClean allocFx_keep98
#axiomsClean invokeFx_keep98
#axiomsClean scope_keep98
#axiomsClean stmtFx_keep98
#axiomsClean stmtsFx_keep98
#axiomsClean writeback_keep98
#axiomsClean flat_keep98
#axiomsClean scopeW_keep98
#axiomsClean dynK_keep98
#axiomsClean walk_keep98
#axiomsClean walk_keepsRun98
#axiomsClean genK23_next_SH98
#axiomsClean genK23_reachSH98
#axiomsClean k23QA_closed
#axiomsClean allocQ_locT98
#axiomsClean allocQ_QA98
#axiomsClean genK23_start_SH98
#axiomsClean genK23_reach_SH98
#axiomsClean writeback_storesA
#axiomsClean writeback_rdRA
#axiomsClean allocFx_storesA
#axiomsClean allocFx_rdRA
#axiomsClean stmtFx_storesA
#axiomsClean stmtsFx_storesA
#axiomsClean stmtFx_rdRA
#axiomsClean stmtsFx_rdRA
#axiomsClean walk_storesPA
#axiomsClean walk_rdRPA
#axiomsClean wbQ_locT98
#axiomsClean wbQ_QA98
#axiomsClean own_names98
#axiomsClean own_namesL98
#axiomsClean anyNested_subs98
#axiomsClean anyNestedL_subs98
#axiomsClean site_of_stop98
#axiomsClean stopPre_subs98
#axiomsClean subs_twApp98
#axiomsClean walk_storesG
#axiomsClean walk_rdRG
#axiomsClean k23S1_sub
#axiomsClean genK23_plainFoot98
#axiomsClean genK23_noRace_allO
#axiomsClean genK23_noRace_segAllO
#print axioms genK23_noRace_allO

end VeriTile.Bench.DeepEP.GeneratedK23
