import bench.tilelang.deepep_v1.GeneratedK23TailDrf8

/-! # #2597 K23, round 98 B: walk footprints over the code before the next stop

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. It imports round 97 B
(`GeneratedK23TailDrf8`).

**Part 1, prefix-only walk footprints.** `Unroll.walkL_recP98` is `Unroll.walkL_rec` whose `step`,
`branch` and `loop` cases also receive `stop signals s = false`. With it the motive can bound only
the code before the next stop (`l.takeWhile (!stop signals ·)`), which is what the walk runs:
- `walk_storesP`: the walk keeps `StoreHome N Q` and writes only `Q`, if the store names of the
  cursor's code `p.code` lie in `N`;
- `walk_rdRP`: the read twin (store and read names of `p.code` in `N`);
- `walk_pinP`: the pin twin (every statement of `p.code`, at every depth, in `L`).

The statement-level facts are premises (`hS`, `hW`), so the same walk lemmas serve the existing
statement lemmas (`walk_storesPL`, `walk_rdRPL`, with `hL`: every non-global cell is in `Q`) and
the copies of part 3 whose allocation case uses `genK23_alloc_locT`.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- Round 98. **`walkL_rec` with the non-stop facts**: `step`, `branch` and `loop` also receive
`stop signals s = false`. -/
theorem walkL_recP98 (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stop signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, stop signals s = Bool.false → P K after →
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
      · exact step _ _ _ hst' hss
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
      · exact step _ _ _ hst' hss
    all_goals
      simp only [walkS, plain, dynamicCells?]
      split
      · exact leaf _ _ (by assumption)
      next hst =>
      split
      · exact fail _ _
      · exact step _ _ _ (by simpa using hst) hss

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
      (fun s after _ hst hK hN => by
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
      (fun s _ _ hst hK hN hR => by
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
      (fun s _ _ hst hK hL => by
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

end VeriTile.Bench.DeepEP.GeneratedK23
