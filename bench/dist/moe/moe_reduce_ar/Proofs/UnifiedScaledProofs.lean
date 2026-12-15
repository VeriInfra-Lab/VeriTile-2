import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledInv

/-!
# Parametric `P`-CTA Unified Producer + Consumer Distributed Judgments (D5)

Proves the complete distributed judgment suite for `unifiedScaledLaunch P hP twoChunks persistent w`
from `UnifiedScaledValidInit P twoChunks inp init` (initial `gemm_done_flag_ptr = 0`, NOT preset to `1`):

- `unifiedScaled_not_dataRace_for` (launch-parameterized, for raw transfer) and `unifiedScaled_drf`
  (ZERO `CountingEdge`s: uses `RoundEdge` for A9 cooperative grid barriers and `SyncEdge`/`ReadsFrom`
  for `gemm_counter` GPU `acq_rel`, `gemm_done_flag_ptr` SYS `release` / GPU `acquire`, and
  `topk_done_ptr` SYS `release` / SYS `acquire`)
- `unifiedScaled_no_fault` and `unifiedScaled_safe`
- `unifiedScaled_can_complete_from_every_prefix` and `unifiedScaled_completes`
- `unifiedScaled_implements_all` (exact functional postcondition `unifiedScaledPost` against
  signed S7.3 `Reference.output`, `symm_reduce_buffer`, `grouped_gemm_out_ptr`, reset `gemm_counter = 0`,
  `gemm_done_flag_ptr = 1`, and exterior frame)
- Named concrete geometry corollaries for `(P = 2, twoChunks = true)`, `(P = 32, twoChunks = false)`,
  and `(P = 32, twoChunks = true)`.
-/

namespace VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer

set_option linter.unusedVariables false

noncomputable section

private def ch0 (twoChunks : Bool) : Fin (chunkCount twoChunks) :=
  ⟨0, by cases twoChunks <;> simp [chunkCount]⟩

private def ch1 : Fin (chunkCount Bool.true) :=
  ⟨1, by simp [chunkCount]⟩

private theorem col_decomp' {P : Nat} (hP : 0 < P) (twoChunks : Bool) (c : Fin (totalCols P twoChunks)) :
    ∃ (ch : Fin (chunkCount twoChunks)) (p : Fin P), c = colOf P twoChunks ch p := by
  have hlt : c.val < chunkCount twoChunks * P := c.isLt
  refine ⟨⟨c.val / P, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)⟩,
          ⟨c.val % P, Nat.mod_lt c.val hP⟩, ?_⟩
  apply Fin.ext
  change c.val = (c.val / P) * P + c.val % P
  rw [Nat.mul_comm, Nat.div_add_mod]

private theorem not_inFlight_of_clean {h : History}
    (hclean : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
  rintro ⟨t, hpos, _⟩
  have hzero : t.pending (h.filterMap Occurrence.event?) = 0 := by
    unfold Transfer.pending
    have h0 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      rw [List.countP_eq_zero]
      intro ae hae
      obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
      simp only [decide_eq_true_eq]
      intro hinit
      have heq : ae = (ae.1, .initiate t) := Prod.ext rfl hinit
      rw [heq] at hxe
      exact hclean x hx ae.1 t hxe
    omega
  omega

private theorem cutGuard_of_sameLocal' {P : Nat} {twoChunks : Bool}
    {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} {σ τ : DistState}
    (hsame : DistState.SameLocal (cta r p) σ τ) :
    CutGuard P twoChunks r p pc (σ.view (cta r p)) ↔ CutGuard P twoChunks r p pc (τ.view (cta r p)) := by
  cases pc <;> simp only [CutGuard, initView_of_sameLocal hsame, coreView_of_sameLocal hsame]

private theorem run_append {Q : Type} {l : Launch Q} {s m f : Config Q} {c1 c2 : Schedule}
    (r1 : Run l s c1 m) (r2 : Run l m c2 f) : Run l s (c1 ++ c2) f := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact Run.cons st (ih r2)

/-! ### Section 1: Happens-Before lifting from the consumer sub-run -/

private theorem countP_take_step {α : Type} (l : List α) (f : α → Bool) (m : Nat) :
    (l.take (m + 1)).countP f =
      (l.take m).countP f + (match l[m]? with | some x => if f x then 1 else 0 | none => 0) := by
  induction l generalizing m with
  | nil => simp
  | cons hd tl ih =>
    cases m with
    | zero =>
      simp only [List.take_succ_cons, List.take_zero, List.countP_cons, List.countP_nil,
        List.getElem?_cons_zero, Nat.zero_add]
    | succ m =>
      simp only [List.take_succ_cons, List.countP_cons, List.getElem?_cons_succ, ih m]
      omega

private theorem countP_filterMap_eq {α β : Type} (l : List α) (g : α → Option β) (p : β → Bool) :
    (l.filterMap g).countP p = l.countP (fun x => match g x with | some y => p y | none => Bool.false) := by
  induction l with
  | nil => rfl
  | cons hd tl ih =>
    cases hg : g hd with
    | none => simp [List.filterMap_cons, hg, ih]
    | some y => simp [List.filterMap_cons, hg, List.countP_cons, ih]

private theorem countP_take_cmap_aux {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (f : Occurrence → Bool) (hprod : ∀ x, IsProdOcc P twoChunks x → f x = Bool.false) :
    ∀ (m n : Nat), m ≤ s.history.length → n ≤ g.fC.history.length →
      (∀ k, k < g.fC.history.length → (g.cmap k < m ↔ k < n)) →
      (s.history.take m).countP f = (g.fC.history.take n).countP f := by
  intro m
  induction m with
  | zero =>
    intro n _ hn hiff
    have hn0 : n = 0 := by
      by_contra hne
      have h0lt : 0 < g.fC.history.length := by omega
      have := (hiff 0 h0lt).mpr (by omega)
      omega
    subst hn0; simp
  | succ m ih =>
    intro n hm hn hiff
    rw [countP_take_step]
    have hmLt : m < s.history.length := by omega
    have hx : s.history[m]? = some s.history[m] := List.getElem?_eq_getElem hmLt
    let x := s.history[m]
    rw [hx]
    rcases hi.histPart m x hx with ⟨j, hjLt, hmj, _⟩ | hp
    · have hjLtN : j < n := (hiff j hjLt).mp (by omega)
      have hnEq : n = j + 1 := by
        by_contra hne
        have hj1Lt : j + 1 < g.fC.history.length := by omega
        have hltM : g.cmap (j + 1) < m + 1 := (hiff (j + 1) hj1Lt).mpr (by omega)
        have hmono := hi.cmapMono j (j + 1) (by omega) hj1Lt
        omega
      subst hnEq
      rw [countP_take_step]
      have hiffPrev : ∀ k, k < g.fC.history.length → (g.cmap k < m ↔ k < j) := by
        intro k hk
        constructor
        · intro hlt
          have hkn : k < j + 1 := (hiff k hk).mp (by omega)
          have hne : k ≠ j := by intro heq; subst heq; omega
          omega
        · intro hlt
          have hmono := hi.cmapMono k j hlt hjLt
          omega
      rw [ih j (by omega) (by omega) hiffPrev]
      have hxj : g.fC.history[j]? = some x := by rw [← hi.cmapEq j hjLt, ← hmj, hx]
      rw [hxj]
    · dsimp only; rw [hprod x hp]; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      apply ih n (by omega) hn
      intro k hk
      constructor
      · intro hlt; exact (hiff k hk).mp (by omega)
      · intro hlt
        have hlt1 : g.cmap k < m + 1 := (hiff k hk).mpr hlt
        have hne : g.cmap k ≠ m := by
          intro heq
          have hxk : g.fC.history[k]? = some x := by rw [← hi.cmapEq k hk, heq, hx]
          have hcl := hi.consHistClean k x hxk
          rcases hcl.1 with ⟨r1, p1, ho1⟩
          rcases hp with ⟨r2, ch2, k2, ho2, _⟩
          rw [ho1] at ho2; exact prod_ne_cta r2 ch2 k2 r1 p1 ho2.symm
        omega

private theorem countP_take_cmap_at {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (f : Occurrence → Bool) (hprod : ∀ x, IsProdOcc P twoChunks x → f x = Bool.false)
    {j : Nat} (hj : j < g.fC.history.length) :
    (s.history.take (g.cmap j)).countP f = (g.fC.history.take j).countP f := by
  apply countP_take_cmap_aux hi f hprod (g.cmap j) j (Nat.le_of_lt (hi.cmapBound j hj)) (Nat.le_of_lt hj)
  intro k hk
  constructor
  · intro hlt
    by_contra hge
    rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hge) with rfl | hgt
    · exact Nat.lt_irrefl _ hlt
    · have := hi.cmapMono j k hgt hk; omega
  · intro hlt; exact hi.cmapMono k j hlt hj

private theorem countP_take_cmap_succ {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (f : Occurrence → Bool) (hprod : ∀ x, IsProdOcc P twoChunks x → f x = Bool.false)
    {i : Nat} (hiLt : i < g.fC.history.length) :
    (s.history.take (g.cmap i + 1)).countP f = (g.fC.history.take (i + 1)).countP f := by
  apply countP_take_cmap_aux hi f hprod (g.cmap i + 1) (i + 1) (hi.cmapBound i hiLt) hiLt
  intro k hk
  constructor
  · intro hlt
    by_contra hge
    have hgt : i < k := by omega
    have := hi.cmapMono i k hgt hk; omega
  · intro hlt
    rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hlt) with rfl | hlt'
    · omega
    · have := hi.cmapMono k i hlt' hiLt; omega

private theorem scaledLaunch_roster_gridBar {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {c : Counter} {members : List Agent}
    (hr : (scaledLaunch P hP twoChunks w).roster c = some members) :
    ∃ r : Fin 2, c = RepairedSourceConsumer.gridBar r ∧ members = gridRoster P r := by
  simp only [scaledLaunch] at hr
  split at hr
  · cases hr; exact ⟨0, rfl, rfl⟩
  · cases hr; exact ⟨1, rfl, rfl⟩
  · cases hr

private theorem directHB_lift_from_cons {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (hreach : l.reach = .global)
    (hroster : ∀ r : Fin 2, l.roster (RepairedSourceConsumer.gridBar r) = some (gridRoster P r))
    (hinit : ∀ r : Fin 2, l.initialCount (RepairedSourceConsumer.gridBar r) = 0)
    {q : Addr} {i j : Nat}
    (hd : DirectHB (scaledLaunch P hP twoChunks w) g.fC.history q i j) :
    DirectHB l s.history q (g.cmap i) (g.cmap j) := by
  rcases hd with ⟨x, y, hxi, hyj, hij, hkind⟩
  have hjLt : j < g.fC.history.length := (List.getElem?_eq_some_iff.mp hyj).1
  have hiLt : i < g.fC.history.length := Nat.lt_trans hij hjLt
  have hxs : s.history[g.cmap i]? = some x := (hi.cmapEq i hiLt).trans hxi
  have hys : s.history[g.cmap j]? = some y := (hi.cmapEq j hjLt).trans hyj
  have hcmij : g.cmap i < g.cmap j := hi.cmapMono i j hij hjLt
  refine ⟨x, y, hxs, hys, hcmij, ?_⟩
  rcases hkind with hpo | hround | hdeliv | hsync | hcount | hbar | hquiet
  · exact Or.inl hpo
  · refine Or.inr (Or.inl ?_)
    rcases hround with ⟨c, a, b, m, m', members, k, hbarC, hrostC, hnodup, haM, hbM, hinitC, hkPos, _,
      hsrc, hdst, hallBumps, ⟨harrI, harrJ⟩, hpairs⟩
    obtain ⟨r, rfl, rfl⟩ := scaledLaunch_roster_gridBar hrostC
    refine ⟨RepairedSourceConsumer.gridBar r, a, b, m, m', gridRoster P r, k, hbarC,
      hroster r, hnodup, haM, hbM, hinit r, hkPos, hcmij, ?_, ?_, ?_, ⟨?_, ?_⟩, ?_⟩
    · rw [hxs]; rw [hxi] at hsrc; exact hsrc
    · rw [hys]; rw [hyj] at hdst; exact hdst
    · intro z hz ae hae bump hbump hbc
      obtain ⟨u, huLt, hzu⟩ := List.getElem_of_mem hz
      have huTake : u < g.cmap j := by simp only [List.length_take] at huLt; omega
      have hzu' : s.history[u]? = some z := by
        rw [List.getElem_take] at hzu
        exact List.getElem?_eq_some_iff.mpr ⟨Nat.lt_trans huTake (hi.cmapBound j hjLt), hzu⟩
      rcases hi.histPart u z hzu' with ⟨k0, hk0Lt, huk0, _⟩ | hp
      · have hk0LtJ : k0 < j := by
          by_contra hge
          rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hge) with rfl | hgt
          · omega
          · have := hi.cmapMono j k0 hgt hk0Lt; omega
        have hzk0 : g.fC.history[k0]? = some z := by rw [← hi.cmapEq k0 hk0Lt, ← huk0, hzu']
        have hzMem : z ∈ g.fC.history.take j := by
          have hk0Take : k0 < (g.fC.history.take j).length := by simp [List.length_take]; omega
          have hget : (g.fC.history.take j)[k0] = z := by
            rw [List.getElem_take]
            exact Option.some.inj (by rw [← List.getElem?_eq_getElem hk0Lt, hzk0])
          rw [← hget]; exact List.getElem_mem hk0Take
        exact hallBumps z hzMem ae hae bump hbump hbc
      · exact False.elim (isProdOcc_no_bump hp ae bump hae hbump)
    · dsimp only at harrI ⊢
      rw [countP_filterMap_eq] at harrI ⊢
      rw [countP_take_cmap_succ hi _ (fun z hp => by
        cases he : z.event? with
        | none => rfl
        | some ae =>
          cases hb : ae.2.bump? with
          | none => simp [hb]
          | some b0 => exact False.elim (isProdOcc_no_bump hp ae b0 he hb)) hiLt]
      exact harrI
    · intro who hwho
      have hwhoJ := harrJ who hwho
      dsimp only at hwhoJ ⊢
      rw [countP_filterMap_eq] at hwhoJ ⊢
      rw [countP_take_cmap_at hi _ (fun z hp => by
        cases he : z.event? with
        | none => rfl
        | some ae =>
          cases hb : ae.2.bump? with
          | none => simp [hb]
          | some b0 => exact False.elim (isProdOcc_no_bump hp ae b0 he hb)) hjLt]
      exact hwhoJ
    · rw [hreach]; exact hpairs
  · rcases hdeliv with ⟨a, t, hinitX, _⟩
    exact False.elim ((hi.consHistClean i x hxi).2.2.2.2.2.1 a t hinitX)
  · rcases hsync with ⟨a, b, c, m, hex, hey, hrel, ⟨_, hrfMid, hnotBar⟩, hsyncE⟩
    have hclX := hi.consHistClean i x hxi
    have hcWord : ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), c = .word (topkDoneCell r.val ch.val) := by
      cases c with
      | word addr =>
        obtain ⟨r, ch, rfl⟩ := hclX.2.2.2.2.2.2.2.1 a addr m hex hrel
        exact ⟨r, ch, rfl⟩
      | phase _ => exact False.elim (hnotBar trivial)
      | rendezvous _ => exact False.elim (hnotBar trivial)
      | delivered _ =>
        cases ha2 : a.2 with
        | access k0 q0 m0 =>
          rw [ha2] at hrel; simp [Event.releaseOf?] at hrel
        | fence _ => rw [ha2] at hrel; simp [Event.releaseOf?] at hrel
        | bump bm =>
          rw [ha2] at hrel; simp [Event.releaseOf?] at hrel
          rcases hrel with ⟨hbc, _⟩
          have hbIs := hclX.2.2.2.2.1 a bm hex (by simp [ha2, Event.bump?])
          rw [hbc] at hbIs; exact False.elim (hnotBar hbIs)
        | wait _ _ _ _ => rw [ha2] at hrel; simp [Event.releaseOf?] at hrel
        | initiate t => exact False.elim (hclX.2.2.2.2.2.1 a.1 t (by rw [← ha2]; exact hex))
        | complete t =>
          rw [ha2] at hrel; simp only [Event.releaseOf?] at hrel
          cases htc : t.completion with
          | none => simp [htc] at hrel
          | some bm =>
            simp [htc] at hrel; rcases hrel with ⟨hbc, _⟩
            have hbIs := hclX.2.2.2.2.1 a bm hex (by simp [ha2, Event.bump?, htc])
            rw [hbc] at hbIs; exact False.elim (hnotBar hbIs)
    obtain ⟨r, ch, rfl⟩ := hcWord
    refine Or.inr (Or.inr (Or.inr (Or.inl ⟨a, b, .word (topkDoneCell r.val ch.val), m, hex, hey, hrel,
      ⟨hcmij, ?_, hnotBar⟩, ?_⟩)))
    · intro u z hiu huj hzu
      rcases hi.histPart u z hzu with ⟨k0, hk0Lt, rfl, _⟩ | hp
      · have hik0 : i < k0 := by
          by_contra hge
          rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hge) with rfl | hgt
          · omega
          · have := hi.cmapMono k0 i hgt hiLt; omega
        have hk0j : k0 < j := by
          by_contra hge
          rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hge) with rfl | hgt
          · omega
          · have := hi.cmapMono j k0 hgt hk0Lt; omega
        have hzk0 : g.fC.history[k0]? = some z := by rw [← hi.cmapEq k0 hk0Lt, hzu]
        exact hrfMid k0 z hik0 hk0j hzk0
      · exact isProdOcc_extendsRelease_topk hp r ch
    · rw [hreach]; exact hsyncE
  · rcases hcount with ⟨a, ev, b, c, amt, m, cmp, n, m', _, hsrc, hbump, _, _, hnotBar, _, _⟩
    rw [hxi] at hsrc
    exact False.elim (hnotBar ((hi.consHistClean i x hxi).2.2.2.2.1 (a, ev) ⟨c, .add, amt, m⟩ hsrc hbump))
  · obtain ⟨a, t, s0, hdel⟩ := hbar.delivered
    rw [hxi] at hdel; cases hdel
    exact False.elim ((hi.consHistClean i (.delivered a t s0) hxi).2.2.2.2.2.2.1 a t s0 rfl)
  · obtain ⟨a, t, s0, hdel⟩ := hquiet.delivered
    rw [hxi] at hdel; cases hdel
    exact False.elim ((hi.consHistClean i (.delivered a t s0) hxi).2.2.2.2.2.2.1 a t s0 rfl)

private theorem hb_lift_from_cons {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (hreach : l.reach = .global)
    (hroster : ∀ r : Fin 2, l.roster (RepairedSourceConsumer.gridBar r) = some (gridRoster P r))
    (hinit : ∀ r : Fin 2, l.initialCount (RepairedSourceConsumer.gridBar r) = 0)
    {q : Addr} {i j : Nat}
    (h : HB (scaledLaunch P hP twoChunks w) g.fC.history q i j) :
    HB l s.history q (g.cmap i) (g.cmap j) := by
  induction h with
  | single d => exact Relation.TransGen.single (directHB_lift_from_cons hi hreach hroster hinit d)
  | tail _ d ih => exact Relation.TransGen.tail ih (directHB_lift_from_cons hi hreach hroster hinit d)

/-! ### Section 2: Producer-producer and producer-consumer Happens-Before chains -/

private theorem hb_po {Q : Type} {l : Launch Q} {h : History} {q : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hij : i < j) (hxi : h[i]? = some x) (hyj : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h q i j :=
  Relation.TransGen.single ⟨x, y, hxi, hyj, hij, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem hb_cnt_sync {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (q : Addr)
    (hc2 : g.cntCount r ch = 2) :
    HB l s.history q (g.iCnt r ch (g.firstK r ch)) (g.iCnt r ch (flipFin2 (g.firstK r ch))) := by
  have h1 := (hi.cntInv r ch).2.2 hc2
  have hge1 : 2 ≤ g.pStage r ch (g.firstK r ch) := by rcases h1.1 with h | h <;> omega
  have hge2 : 2 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) := by omega
  obtain ⟨_, _, hget1⟩ := hi.cntWit r ch (g.firstK r ch) hge1
  obtain ⟨_, _, hget2⟩ := hi.cntWit r ch (flipFin2 (g.firstK r ch)) hge2
  have hord := hi.cntOrder r ch hc2
  have hsync : SyncEdge l.reach q
      (prod P r ch (g.firstK r ch), .access .update (cntCell r.val ch.val) (.atomic .gpu .acqRel))
      (prod P r ch (flipFin2 (g.firstK r ch)), .access .update (cntCell r.val ch.val) (.atomic .gpu .acqRel)) := by
    refine ⟨.word (cntCell r.val ch.val), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl,
      rfl, rfl, ?_, ?_⟩ <;> simp [Scope.covers, prod, Agent.rankOf]
  have hrf : ReadsFrom s.history (g.iCnt r ch (g.firstK r ch)) (g.iCnt r ch (flipFin2 (g.firstK r ch)))
      (.word (cntCell r.val ch.val)) := by
    refine ⟨hord, ?_, by simp [Counter.IsBarrier]⟩
    intro u z hiu huj hzu k0 m0 ha _
    rcases hi.cntAccessOnly u z r ch k0 m0 hzu ha with ⟨_, hu⟩ | ⟨_, hu⟩ | ⟨_, h7, hu⟩
    · omega
    · omega
    · obtain ⟨hbc, _, _⟩ := hi.barWit r ch hc2 (by omega)
      obtain ⟨hrb, _, _⟩ := hi.resetWit r ch hc2 h7
      omega
  exact SyncEdge.hb_of_readsFrom hsync
    (by rw [hget1]; rfl) (by rw [hget2]; rfl) rfl hrf

private theorem hb_gemmDone_sync {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) (q : Addr)
    (hw : g.cWaited r p ch = Bool.true) :
    HB l s.history q (g.iBar r ch) (g.cWaitGemm r p ch) := by
  obtain ⟨hc2, h6, hord, _, hwaitGet⟩ := hi.consWaitWit r p ch hw
  obtain ⟨_, _, hbarGet⟩ := hi.barWit r ch hc2 h6
  have hsync : SyncEdge l.reach q
      (prod P r ch (flipFin2 (g.firstK r ch)), .access .update (gemmDoneCell r.val ch.val) (.atomic .sys .release))
      (cta r p, .wait (.word (gemmDoneCell r.val ch.val)) .eq 1 (.atomic .gpu .acquire)) := by
    refine ⟨.word (gemmDoneCell r.val ch.val), .atomic .sys .release, .atomic .gpu .acquire,
      rfl, rfl, rfl, rfl, trivial, ?_⟩
    simp [Scope.covers, prod, cta, Agent.rankOf]
  have hrf : ReadsFrom s.history (g.iBar r ch) (g.cWaitGemm r p ch) (.word (gemmDoneCell r.val ch.val)) := by
    refine ⟨hord, ?_, by simp [Counter.IsBarrier]⟩
    intro u z hiu huj hzu k0 m0 ha hw'
    obtain ⟨_, _, hu⟩ := hi.gemmDoneWriteOnly u z r ch k0 m0 hzu ha hw'
    omega
  exact SyncEdge.hb_of_readsFrom hsync
    (by rw [hbarGet]; rfl) (by rw [hwaitGet]; rfl) rfl hrf

private theorem hb_store_to_bar {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (q : Addr)
    (hc2 : g.cntCount r ch = 2) (h6 : 6 ≤ g.pStage r ch (flipFin2 (g.firstK r ch))) :
    HB l s.history q (g.iStore r ch k) (g.iBar r ch) := by
  have h1 := (hi.cntInv r ch).2.2 hc2
  have hkGe2 : 2 ≤ g.pStage r ch k := by
    rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | rfl
    · rcases h1.1 with h | h <;> omega
    · omega
  obtain ⟨_, hstGet⟩ := hi.storeWit r ch k (by omega)
  obtain ⟨hstCnt, _, hcntGet⟩ := hi.cntWit r ch k hkGe2
  obtain ⟨hcntBar, _, hbarGet⟩ := hi.barWit r ch hc2 h6
  have hStoreCnt : HB l s.history q (g.iStore r ch k) (g.iCnt r ch k) :=
    hb_po hstCnt hstGet hcntGet rfl rfl
  rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | rfl
  · obtain ⟨_, _, hcnt2Get⟩ := hi.cntWit r ch (flipFin2 (g.firstK r ch)) (by omega)
    have hSync := hb_cnt_sync (l := l) hi r ch q hc2
    have hCnt2Bar : HB l s.history q (g.iCnt r ch (flipFin2 (g.firstK r ch))) (g.iBar r ch) :=
      hb_po hcntBar hcnt2Get hbarGet rfl rfl
    exact HB.trans (HB.trans hStoreCnt hSync) hCnt2Bar
  · have hCntBar : HB l s.history q (g.iCnt r ch (flipFin2 (g.firstK r ch))) (g.iBar r ch) :=
      hb_po hcntBar hcntGet hbarGet rfl rfl
    exact HB.trans hStoreCnt hCntBar

/-! ### Section 3: Launch-parameterized DRF -/

private theorem isProdOcc_access_cases {P : Nat} {twoChunks : Bool} {x : Occurrence}
    (hp : IsProdOcc P twoChunks x) {q : Addr} {k : AccessKind} {m : Mode}
    (ha : x.access q k m) :
    (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q = cntCell r.val ch.val) ∨
    (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k0 : Fin 2),
      q = gemmDoneCell r.val ch.val ∧ k.writes = Bool.true ∧
      x.owner = prod P r ch k0 ∧ m = .atomic .sys .release) ∨
    (∃ (r k' : Fin 2) (ch : Fin (chunkCount twoChunks)) (p : Fin P),
      q = gemmCell P twoChunks r.val k'.val (ch.val * P + p.val) ∧ k.writes = Bool.true) := by
  rcases hp with ⟨r, ch, k0, hown, h1 | h2 | h3 | h4 | h5⟩
  · subst h1; cases k <;> cases m <;> simp [Occurrence.access] at ha
    rcases ha with ⟨p, rfl⟩
    exact Or.inr (Or.inr ⟨r, k0, ch, p, rfl, rfl⟩)
  · subst h2; simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission] at ha
    rcases ha with ⟨_, rfl, _⟩
    exact Or.inl ⟨r, ch, rfl⟩
  · subst h3; cases k <;> cases m <;> simp [Occurrence.access] at ha
  · subst h4; simp [Occurrence.access, Event.accesses, gProdBarrier, SiteEvent.emission] at ha
    rcases ha with ⟨rfl, rfl, rfl⟩
    exact Or.inr (Or.inl ⟨r, ch, k0, rfl, rfl, rfl, rfl⟩)
  · subst h5; cases k <;> cases m <;> simp [Occurrence.access] at ha
    exact Or.inl ⟨r, ch, ha⟩

/-- Launch-parameterized race freedom for every reachable execution of `unifiedScaledLaunch`,
ready for direct reuse by the raw `agentProgram` transfer theorem. -/
theorem unifiedScaled_not_dataRace_for {Q : Type} {l : Launch Q}
    (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    (hreach : l.reach = .global)
    (hroster : ∀ r : Fin 2, l.roster (RepairedSourceConsumer.gridBar r) = some (gridRoster P r))
    (hinit : ∀ r : Fin 2, l.initialCount (RepairedSourceConsumer.gridBar r) = 0)
    {sched : Schedule} {f : Config (UnifiedScaledPC twoChunks)}
    (run : Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) sched f) :
    ¬ DataRace l f.history := by
  obtain ⟨g, hi⟩ := uniScaledInv_of_run hP twoChunks persistent w hv run
  intro hRace
  rcases hRace with ⟨i, j, x, y, q, kx, ky, mx, my, hij, hxi, hyj, hax, hay, hconf, hna, hnhb⟩
  rcases hi.histPart i x hxi with ⟨iC, hiCLt, rfl, hclX⟩ | hpX <;>
    rcases hi.histPart j y hyj with ⟨jC, hjCLt, rfl, hclY⟩ | hpY
  · -- Consumer-Consumer: project back to `scaled_not_dataRace_for`
    have hijC : iC < jC := by
      by_contra hge
      rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hge) with rfl | hgt
      · exact Nat.lt_irrefl _ hij
      · have := hi.cmapMono jC iC hgt hiCLt; omega
    have hxiC : g.fC.history[iC]? = some x := (hi.cmapEq iC hiCLt).symm.trans hxi
    have hyjC : g.fC.history[jC]? = some y := (hi.cmapEq jC hjCLt).symm.trans hyj
    have hnhbC : ¬ HB (scaledLaunch P hP twoChunks w) g.fC.history q iC jC :=
      fun hhb => hnhb (hb_lift_from_cons hi hreach hroster hinit hhb)
    exact scaled_not_dataRace_for P hP twoChunks w (scaledConsInit_validInit hP hv)
      rfl (fun r => by fin_cases r <;> rfl)
      (fun r => by fin_cases r <;> rfl) hi.runC
      ⟨iC, jC, x, y, q, kx, ky, mx, my, hijC, hxiC, hyjC, hax, hay, hconf, hna, hnhbC⟩
  · -- Consumer (i) vs Producer (j)
    rcases isProdOcc_access_cases hpY hay with ⟨r, ch, rfl⟩ | ⟨r, ch, k0, rfl, _, hownY, hmy⟩ | ⟨r, k', ch, p, rfl, _⟩
    · exact hclX.2.1 _ _ _ hax r ch rfl
    · obtain ⟨p, hownX, hmx⟩ := hclX.2.2.2.2.2.2.2.2 r ch kx mx hax
      apply hna; rw [hmx, hmy, hownX, hownY]
      exact ⟨by simp [Scope.covers, cta, prod, Agent.rankOf], trivial⟩
    · have hnwX : kx.writes = Bool.false := by
        cases hkx : kx.writes
        · rfl
        · exact False.elim (hclX.2.2.2.1 _ _ _ hax hkx r k' (colOf P twoChunks ch p) rfl)
      obtain ⟨hw, hcwLt, _⟩ := hi.consGemmReadOrdered (g.cmap iC) x r k' ch p kx mx hxi hax hnwX
      obtain ⟨hc2, h6, hbarLt, _, _⟩ := hi.consWaitWit r p ch hw
      have hstBar := hb_store_to_bar (l := l) hi r ch k' (gemmCell P twoChunks r.val k'.val (ch.val * P + p.val)) hc2 h6
      have hstLt : g.iStore r ch k' < g.iBar r ch := hstBar.lt
      have hwy : ky.writes = Bool.true := by
        rcases hconf with h | h
        · rw [hnwX] at h; cases h
        · exact h
      obtain ⟨_, hjEq⟩ := hi.gemmWriteOnly j y r k' ch p ky my hyj hay hwy
      omega
  · -- Producer (i) vs Consumer (j)
    rcases isProdOcc_access_cases hpX hax with ⟨r, ch, rfl⟩ | ⟨r, ch, k0, rfl, _, hownX, hmx⟩ | ⟨r, k', ch, p, rfl, hwx⟩
    · exact hclY.2.1 _ _ _ hay r ch rfl
    · obtain ⟨p, hownY, hmy⟩ := hclY.2.2.2.2.2.2.2.2 r ch ky my hay
      apply hna; rw [hmx, hmy, hownX, hownY]
      exact ⟨trivial, by simp [Scope.covers, prod, cta, Agent.rankOf]⟩
    · have hnwY : ky.writes = Bool.false := by
        cases hky : ky.writes
        · rfl
        · exact False.elim (hclY.2.2.2.1 _ _ _ hay hky r k' (colOf P twoChunks ch p) rfl)
      obtain ⟨_, hiEq⟩ := hi.gemmWriteOnly i x r k' ch p kx mx hxi hax hwx
      obtain ⟨hw, hcwLt, hprogY⟩ := hi.consGemmReadOrdered (g.cmap jC) y r k' ch p ky my hyj hay hnwY
      obtain ⟨hc2, h6, _, _, hwaitGet⟩ := hi.consWaitWit r p ch hw
      have h1 := hb_store_to_bar (l := l) hi r ch k' (gemmCell P twoChunks r.val k'.val (ch.val * P + p.val)) hc2 h6
      have h2 := hb_gemmDone_sync (l := l) hi r p ch (gemmCell P twoChunks r.val k'.val (ch.val * P + p.val)) hw
      have h3 : HB l f.history (gemmCell P twoChunks r.val k'.val (ch.val * P + p.val)) (g.cWaitGemm r p ch) (g.cmap jC) :=
        hb_po hcwLt hwaitGet hyj rfl hprogY
      apply hnhb; rw [hiEq]
      exact HB.trans (HB.trans h1 h2) h3
  · -- Producer (i) vs Producer (j)
    rcases isProdOcc_access_cases hpX hax with ⟨r, ch, rfl⟩ | ⟨r, ch, _, rfl, hwx, _, _⟩ | ⟨r, k', ch, p, rfl, hwx⟩
    · -- cntCell r ch
      rcases hi.cntAccessOnly i x r ch kx mx hxi hax with ⟨hc1, rfl⟩ | ⟨hc2, rfl⟩ | ⟨hc2, h7, rfl⟩ <;>
      rcases hi.cntAccessOnly j y r ch ky my hyj hay with ⟨hc1', hjEq⟩ | ⟨hc2', hjEq⟩ | ⟨hc2', h7', hjEq⟩
      · omega
      · subst hjEq; exact hnhb (hb_cnt_sync (l := l) hi r ch (cntCell r.val ch.val) hc2')
      · subst hjEq
        have hsync := hb_cnt_sync (l := l) hi r ch (cntCell r.val ch.val) hc2'
        have hge2 : 2 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) := by omega
        obtain ⟨_, _, hcnt2Get⟩ := hi.cntWit r ch (flipFin2 (g.firstK r ch)) hge2
        obtain ⟨hbc, _, _⟩ := hi.barWit r ch hc2' (by omega)
        obtain ⟨hrb, _, hresGet⟩ := hi.resetWit r ch hc2' h7'
        have hpo : HB l f.history (cntCell r.val ch.val) (g.iCnt r ch (flipFin2 (g.firstK r ch))) (g.iReset r ch) :=
          hb_po (by omega) hcnt2Get hresGet rfl rfl
        exact hnhb (HB.trans hsync hpo)
      · subst hjEq; have := hi.cntOrder r ch hc2; omega
      · omega
      · subst hjEq
        have hge2 : 2 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) := by omega
        obtain ⟨_, _, hcnt2Get⟩ := hi.cntWit r ch (flipFin2 (g.firstK r ch)) hge2
        obtain ⟨hbc, _, _⟩ := hi.barWit r ch hc2' (by omega)
        obtain ⟨hrb, _, hresGet⟩ := hi.resetWit r ch hc2' h7'
        exact hnhb (hb_po (by omega) hcnt2Get hresGet rfl rfl)
      · subst hjEq
        have hord := hi.cntOrder r ch hc2
        obtain ⟨hbc, _, _⟩ := hi.barWit r ch hc2 (by omega)
        obtain ⟨hrb, _, _⟩ := hi.resetWit r ch hc2 h7
        omega
      · subst hjEq
        obtain ⟨hbc, _, _⟩ := hi.barWit r ch hc2 (by omega)
        obtain ⟨hrb, _, _⟩ := hi.resetWit r ch hc2 h7
        omega
      · omega
    · -- gemmDoneCell r ch: producers only write gemmDoneCell (never read it)
      have hwy : ky.writes = Bool.true := by
        rcases isProdOcc_access_cases hpY hay with ⟨_, _, h⟩ | ⟨_, _, _, _, hwy, _, _⟩ | ⟨_, _, _, _, h, _⟩
        · simp [gemmDoneCell, cntCell] at h
        · exact hwy
        · simp [gemmDoneCell, gemmCell] at h
      obtain ⟨_, _, hiEq⟩ := hi.gemmDoneWriteOnly i x r ch kx mx hxi hax hwx
      obtain ⟨_, _, hjEq⟩ := hi.gemmDoneWriteOnly j y r ch ky my hyj hay hwy
      omega
    · -- gemmCell: producers only write gemmCell (never read it)
      have hwy : ky.writes = Bool.true := by
        rcases isProdOcc_access_cases hpY hay with ⟨_, _, h⟩ | ⟨_, _, _, h, _, _, _⟩ | ⟨_, _, _, _, _, hwy⟩
        · simp [gemmCell, cntCell] at h
        · simp [gemmCell, gemmDoneCell] at h
        · exact hwy
      obtain ⟨_, hiEq⟩ := hi.gemmWriteOnly i x r k' ch p kx mx hxi hax hwx
      obtain ⟨_, hjEq⟩ := hi.gemmWriteOnly j y r k' ch p ky my hyj hay hwy
      omega

/-- Data-race freedom (`DRF`) for `unifiedScaledLaunch P hP twoChunks persistent w` from
`gemm_done_flag_ptr = 0`. Zero `CountingEdge`s are constructed. -/
theorem unifiedScaled_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    DRF (unifiedScaledLaunch P hP twoChunks persistent w) init :=
  fun _ _ run =>
    unifiedScaled_not_dataRace_for P hP twoChunks persistent w hv
      rfl (fun r => by fin_cases r <;> simp [unifiedScaledLaunch, RepairedSourceConsumer.gridBar])
      (fun r => by fin_cases r <;> rfl) run

/-! ### Section 4: Fault-freedom and Safety -/

private theorem uniScaledInv_prod_step_exists {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2)
    (hne3 : g.pStage r ch k ≠ 3) (hne7 : g.pStage r ch k ≠ 7) :
    ∃ next, step (unifiedScaledLaunch P hP twoChunks persistent w) s (.agent (prod P r ch k)) next := by
  have hle := prod_stage_le_of_inv hi r ch k
  have hpc := hi.pcProd r ch k
  have hnoIF : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_clean (fun x hx a t => by
    obtain ⟨u, huLt, hxu⟩ := List.getElem_of_mem hx
    have hxu' : s.history[u]? = some x := List.getElem?_eq_some_iff.mpr ⟨huLt, hxu⟩
    rcases hi.histPart u x hxu' with ⟨_, _, _, hcl⟩ | hp
    · exact hcl.2.2.2.2.2.1 a t
    · rcases hp with ⟨r0, ch0, k0, _, h1 | h2 | h3 | h4 | h5⟩
      · subst h1; simp [Occurrence.event?]
      · subst h2; simp [Occurrence.event?, gProdCounter, SiteEvent.emission]
      · subst h3; simp [Occurrence.event?]
      · subst h4; simp [Occurrence.event?, gProdBarrier, SiteEvent.emission]
      · subst h5; simp [Occurrence.event?])
  have hnoPF : ∀ e, ¬ PendingFence s.toMachine e := fun e hpf => by
    rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> rw [hi.pendingNil] at hold <;> cases hold
  have hpg := (hi.prodView r ch k).2 hne3 hne7
  match hst : g.pStage r ch k with
  | 0 =>
    obtain ⟨_, htb, hgt⟩ := (hi.prodView r ch k).1 hst
    rw [hst] at hpc
    obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _, _⟩ :=
      prod_cut_segment_counter P twoChunks persistent (inp := inp) r ch k s.mem hpg htb hgt
    refine ⟨_, step.segment hpc (by rw [unifiedScaledLaunch_program_prod]; rfl) rfl ?_ hrun⟩
    intro q hq; rw [hreads, hwrites] at hq
    rcases hq with h | ⟨p0, rfl⟩
    · exact False.elim h
    · exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, prod, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
  | 1 =>
    rw [hst] at hpc
    refine ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdCounter, SiteEvent.emission, Agent.within, prod])
      (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) (by dsimp only [gProdCounter, SiteEvent.emission]; exact Fire.update _ _ _ _) (FireGroup.nil _))⟩
    intro k0 q0 m0 hmem
    simp [gProdCounter, SiteEvent.emission, Event.accesses] at hmem
    rcases hmem with ⟨_, rfl, _⟩
    simp [gProdCounter, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, cntCell, prod]
  | 2 =>
    rw [hst] at hpc
    obtain ⟨σ', hrun, hreads, hwrites, _, _, _⟩ :=
      prod_cut_segment_afterFirst P persistent r ch k s.mem hpg
    refine ⟨_, step.segment hpc (by rw [unifiedScaledLaunch_program_prod]; rfl) rfl ?_ hrun⟩
    intro q hq; rw [hreads, hwrites] at hq; simp at hq
  | 3 => exact False.elim (hne3 hst)
  | 4 =>
    rw [hst] at hpc
    obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _⟩ :=
      prod_cut_segment_afterLast P persistent r ch k s.mem hpg
    refine ⟨_, step.segment hpc (by rw [unifiedScaledLaunch_program_prod]; rfl) rfl ?_ hrun⟩
    intro q hq; rw [hreads, hwrites] at hq; simp at hq
  | 5 =>
    rw [hst] at hpc
    refine ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdBarrier, SiteEvent.emission, Agent.within, prod])
      (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) (by dsimp only [gProdBarrier, SiteEvent.emission]; exact Fire.update _ _ _ _) (FireGroup.nil _))⟩
    intro k0 q0 m0 hmem
    simp [gProdBarrier, SiteEvent.emission, Event.accesses] at hmem
    rcases hmem with ⟨_, rfl, _⟩
    simp [gProdBarrier, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, gemmDoneCell, prod]
  | 6 =>
    rw [hst] at hpc
    obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _⟩ :=
      prod_cut_segment_reset P persistent r ch k s.mem hpg
    refine ⟨_, step.segment hpc (by rw [unifiedScaledLaunch_program_prod]; rfl) rfl ?_ hrun⟩
    intro q hq; rw [hreads, hwrites] at hq
    rcases hq with h | h
    · exact False.elim h
    · rw [Set.mem_singleton_iff] at h; subst h
      exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, cntCell, prod, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
  | 7 => exact False.elim (hne7 hst)
  | n + 8 => omega

private theorem uniScaledInv_cons_ready_step_exists {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {p : Fin P} {cpc : ScaledPC twoChunks}
    (hatC : g.fC.pc (cta r p) = some (.ready cpc)) :
    ∃ next, step (unifiedScaledLaunch P hP twoChunks persistent w) s (.agent (cta r p)) next := by
  obtain ⟨hact, hgC⟩ := hi.consGuardReady r p cpc hatC
  have hgS : CutGuard P twoChunks r p cpc (s.mem.view (cta r p)) :=
    (cutGuard_of_sameLocal' (hi.consLocal r p)).mpr hgC
  have hstCase := cStage_of_ready (hi.cStageValid r p) ((hi.cPcEq r p).symm.trans hatC)
  have hnoIF : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_clean (fun x hx a t => by
    obtain ⟨u, huLt, hxu⟩ := List.getElem_of_mem hx
    have hxu' : s.history[u]? = some x := List.getElem?_eq_some_iff.mpr ⟨huLt, hxu⟩
    rcases hi.histPart u x hxu' with ⟨_, _, _, hcl⟩ | hp
    · exact hcl.2.2.2.2.2.1 a t
    · rcases hp with ⟨r0, ch0, k0, _, h1 | h2 | h3 | h4 | h5⟩ <;>
        (subst ‹x = _›; simp [Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission]))
  have hpcS : s.pc (cta r p) = some (.ready (.inr cpc)) := by
    rw [hi.pcCons r p, hatC]; rfl
  by_cases hloc : ∃ ch : Fin (chunkCount twoChunks), cpc = .inChunk ch .localReduce
  · rcases hloc with ⟨ch, rfl⟩
    have hstEq : g.cStage r p = 16 * ch.val + 2 := by
      rcases hstCase with ⟨_, h⟩ | ⟨ch', h | h | h | h | h | h | h | h⟩
      · cases h
      · cases h.2; exact h.1
      · cases h.2
      · cases h.2
      · cases h.2.1
      · cases h.2.1
      · cases h.2.1
      · cases h.2
      · cases h.2
    have hwait := hi.consLocalReduceReady r p ch (by omega)
    obtain ⟨hc2, _, _, _, _⟩ := hi.consWaitWit r p ch hwait
    have h0S : s.mem.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) =
        .of .bf16 (some (inp r 0 (colOf P twoChunks ch p))) :=
      hi.gemmCellVal r ch 0 (by have := prod_both_stored_of_cnt2 hi r ch hc2 0; omega) p
    have h1S : s.mem.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) =
        .of .bf16 (some (inp r 1 (colOf P twoChunks ch p))) :=
      hi.gemmCellVal r ch 1 (by have := prod_both_stored_of_cnt2 hi r ch hc2 1; omega) p
    obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _, _⟩ :=
      scaled_cut_segment_localReduce (hP := hP) (w := w) hgS h0S h1S
    refine ⟨_, step.segment hpcS (by rw [unifiedScaledLaunch_program_cta]; rfl) (by rw [scaledLaunch_program_cta]; rfl) ?_ hrun⟩
    intro q hq; rw [hreads, hwrites] at hq
    rcases hq with (h | h) | h
    · rw [h]; exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
    · rw [Set.mem_singleton_iff] at h; rw [h]; exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
    · rw [Set.mem_singleton_iff] at h; rw [h]; exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, reduceCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
  · by_cases hall : ∃ ch : Fin (chunkCount twoChunks), cpc = .inChunk ch .allreduce
    · rcases hall with ⟨ch, rfl⟩
      have hstEq : g.cStage r p = 16 * ch.val + 16 := by
        rcases hstCase with ⟨_, h⟩ | ⟨ch', h | h | h | h | h | h | h | h⟩
        · cases h
        · cases h.2
        · cases h.2
        · cases h.2
        · cases h.2.1
        · cases h.2.1
        · cases h.2.1
        · cases h.2
        · cases h.2; exact h.1
      have hredVal : ∀ src : Fin 2,
          s.mem.cell (reduceCell src.val (ch.val * P + p.val)) =
            .of .bf16 (some (inp src 0 (colOf P twoChunks ch p) + inp src 1 (colOf P twoChunks ch p))) := by
        intro src
        have hsrc8 : 16 * ch.val + 8 ≤ g.cStage src ⟨0, hP⟩ := by
          have h14 := hi.cPhase2Mono r ch ⟨p, by omega⟩ ⟨0, hP⟩
          exact hi.cPollMono r src ch (by fin_cases src <;> simp <;> omega)
        have hsrc4 := hi.cPhase1Mono src ch ⟨⟨0, hP⟩, by omega⟩ p
        exact (hi.cellAgreeOther _ (fun _ _ h => by simp [reduceCell, cntCell] at h)
          (fun _ _ h => by simp [reduceCell, gemmDoneCell] at h)
          (fun _ _ _ h => by simp [reduceCell, gemmCell] at h)).trans (hi.cReduceVal src p ch (by omega))
      obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _, _⟩ :=
        scaled_cut_segment_allreduce (hP := hP) (w := w) hgS (hredVal 0) (hredVal 1)
      refine ⟨_, step.segment hpcS (by rw [unifiedScaledLaunch_program_cta]; rfl) (by rw [scaledLaunch_program_cta]; rfl) ?_ hrun⟩
      intro q hq; rw [hreads, hwrites] at hq
      rcases hq with (h | h) | h
      · rw [h]; exact ⟨by simp [AccessibleAt, Accessible, reduceCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
      · rw [Set.mem_singleton_iff] at h; rw [h]; exact ⟨by simp [AccessibleAt, Accessible, reduceCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
      · rw [Set.mem_singleton_iff] at h; rw [h]; exact ⟨by simp [AccessibleAt, Accessible, outCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm], hnoIF _⟩
    · have hpure : ∀ ch, cpc ≠ .inChunk ch .localReduce ∧ cpc ≠ .inChunk ch .allreduce :=
        fun ch => ⟨fun h => hloc ⟨ch, h⟩, fun h => hall ⟨ch, h⟩⟩
      obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _⟩ :=
        scaled_cut_segment_pure (hP := hP) (w := w) hact hgS hpure
      refine ⟨_, step.segment hpcS (by rw [unifiedScaledLaunch_program_cta]; rfl) (by rw [scaledLaunch_program_cta]; rfl) ?_ hrun⟩
      intro q hq; rw [hreads, hwrites] at hq; simp at hq

/-- Fault-freedom for every reachable configuration of `unifiedScaledLaunch`. -/
theorem unifiedScaled_no_fault (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    ∀ sched final, Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) sched final →
      ¬ Fault (unifiedScaledLaunch P hP twoChunks persistent w) final := by
  intro sched s run hfault
  obtain ⟨g, hi⟩ := uniScaledInv_of_run hP twoChunks persistent w hv run
  rcases hfault with ⟨a, cur, hpc, hnostep, hbad⟩ | ⟨o, ho, _⟩
  · have hnoIF : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_clean (fun x hx a0 t0 => by
      obtain ⟨u, huLt, hxu⟩ := List.getElem_of_mem hx
      have hxu' : s.history[u]? = some x := List.getElem?_eq_some_iff.mpr ⟨huLt, hxu⟩
      rcases hi.histPart u x hxu' with ⟨_, _, _, hcl⟩ | hp
      · exact hcl.2.2.2.2.2.1 a0 t0
      · rcases hp with ⟨r0, ch0, k0, _, h1 | h2 | h3 | h4 | h5⟩ <;>
          (subst ‹x = _›; simp [Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission]))
    have hnoPF : ∀ e, ¬ PendingFence s.toMachine e := fun e hpf => by
      rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> rw [hi.pendingNil] at hold <;> cases hold
    rcases hi.pcDom a (by simp [hpc]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer never faults: every active producer stage has a step!
      have hne3 : g.pStage r ch k ≠ 3 := by
        intro h3; have h := (hi.pcProd r ch k).symm.trans hpc; rw [h3] at h; simp [expectedProdCursor] at h
      have hne7 : g.pStage r ch k ≠ 7 := by
        intro h7; have h := (hi.pcProd r ch k).symm.trans hpc; rw [h7] at h; simp [expectedProdCursor] at h
      exact hnostep (uniScaledInv_prod_step_exists hi r ch k hne3 hne7)
    · -- Consumer: ready always steps; waiting either steps or is `BlockedGroup.blocked`!
      have hpcCons := (hi.pcCons r p).symm.trans hpc
      cases hfc : g.fC.pc (cta r p) with
      | none => rw [hfc] at hpcCons; cases hpcCons
      | some curC =>
        rw [hfc] at hpcCons
        cases curC with
        | ready cpc =>
          simp only [liftConsCur, Option.some.injEq] at hpcCons; subst hpcCons
          exact hnostep (uniScaledInv_cons_ready_step_exists hi hfc)
        | waiting h t fnC =>
          simp only [liftConsCur, Option.some.injEq] at hpcCons; subst hpcCons
          obtain ⟨rfl, _, _, _, _, _, _, _, _⟩ := hi.consGuardWaiting r p h t fnC hfc
          obtain ⟨ch, hst⟩ := cStage_of_waiting (hi.cStageValid r p) ((hi.cPcEq r p).symm.trans hfc)
          have hown : ∀ x ∈ [h], x.actor.within (cta r p) := fun x hx => by
            rw [List.mem_singleton.mp hx]
            rcases hst with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ |
              ⟨_, _, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ <;>
              simp [gWaitGemmS, RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gWaitGrid,
                gStoreTopkS, gPollTopkS, SiteEvent.emission, Agent.within, Agent.cta?, cta]
          have hwaitOrBlock : ∀ (c : Counter) (cmp : Cmp) (n : Nat) (m : Mode)
              (hheq : h = { actor := cta r p, event := .wait c cmp n m, data := .noValue })
              (hacc : h.event.AccessibleBy (unifiedScaledLaunch P hP twoChunks persistent w).symm h.actor)
              (curVal : Nat) (hcnt : s.toMachine.count? (unifiedScaledLaunch P hP twoChunks persistent w).initialCount c = some curVal),
              False := by
            intro c cmp n m hheq hacc curVal hcnt
            subst hheq
            by_cases hge : cmp.holds curVal n
            · apply hnostep
              have hf := Fire.wait (l := unifiedScaledLaunch P hP twoChunks persistent w)
                (s := s.toMachine) (cta r p) c cmp n m curVal hcnt hge
              exact ⟨_, step.fire hpc hown (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
            · apply hbad; refine ⟨hown, ?_⟩
              exact ⟨[], { actor := cta r p, event := .wait c cmp n m, data := .noValue }, [], s.toMachine, [],
                rfl, FireGroup.nil _, hacc, fun _ q _ _ => hnoIF q,
                Or.inr ⟨c, cmp, n, m, curVal, rfl, rfl, hcnt, hge⟩⟩
          rcases hst with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ |
            ⟨_, _, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
          · -- gWaitGemmS
            have hgd := hi.gemmDoneVal r ch
            split_ifs at hgd with hcond
            · exact hwaitOrBlock (.word (gemmDoneCell r.val ch.val)) .eq 1 (.atomic .gpu .acquire) rfl
                (by intro _ _ _ hm; simp [gWaitGemmS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gWaitGemmS, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, gemmDoneCell, cta])
                1 (by simp [Machine.count?, hgd])
            · exact hwaitOrBlock (.word (gemmDoneCell r.val ch.val)) .eq 1 (.atomic .gpu .acquire) rfl
                (by intro _ _ _ hm; simp [gWaitGemmS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gWaitGemmS, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, gemmDoneCell, cta])
                0 (by simp [Machine.count?, hgd])
          · -- gBumpGrid (pre)
            apply hnostep
            have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
                ((RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p)) s.mem s.pending none :=
              Fire.bump _ _ (Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace (RepairedSourceConsumer.gridBar r))
                (fun _ => by fin_cases r <;> rfl)
            refine ⟨_, step.fire hpc hown (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
            intro _ _ _ hm; fin_cases r <;> simp [RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission, Event.accesses, Bump.accesses] at hm
          · -- gWaitGrid (pre)
            exact hwaitOrBlock (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 1) * P) (.atomic .gpu .acquire) rfl
              (by intro _ _ _ hm; fin_cases r <;> simp [RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission, Event.accesses] at hm)
              (Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace (RepairedSourceConsumer.gridBar r))
              (by fin_cases r <;> rfl)
          · -- gStoreTopkS
            apply hnostep
            have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
                ((gStoreTopkS r ch.val).head.emission (cta r p))
                (w.put s.mem (topkDoneCell r.val ch.val) (.of .nat 1)) s.pending none :=
              Fire.store _ _ _ _
            refine ⟨_, step.fire hpc hown (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
            intro _ _ _ hm; simp [gStoreTopkS, SiteEvent.emission, Event.accesses] at hm
            rcases hm with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, topkDoneCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm]
          · -- gPollTopkS 0
            have htk := (hi.cellAgreeOther (topkDoneCell 0 ch.val) (fun _ _ h => by simp [topkDoneCell, cntCell] at h)
              (fun _ _ h => by simp [topkDoneCell, gemmDoneCell] at h)
              (fun _ _ _ h => by simp [topkDoneCell, gemmCell] at h)).trans (hi.cTopkVal 0 ch)
            split_ifs at htk with hcond
            · exact hwaitOrBlock (.word (topkDoneCell 0 ch.val)) .eq 1 (.atomic .sys .acquire) rfl
                (by intro _ _ _ hm; simp [gPollTopkS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, topkDoneCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm])
                1 (by simp [Machine.count?, htk])
            · exact hwaitOrBlock (.word (topkDoneCell 0 ch.val)) .eq 1 (.atomic .sys .acquire) rfl
                (by intro _ _ _ hm; simp [gPollTopkS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, topkDoneCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm])
                0 (by simp [Machine.count?, htk])
          · -- gPollTopkS 1
            have htk := (hi.cellAgreeOther (topkDoneCell 1 ch.val) (fun _ _ h => by simp [topkDoneCell, cntCell] at h)
              (fun _ _ h => by simp [topkDoneCell, gemmDoneCell] at h)
              (fun _ _ _ h => by simp [topkDoneCell, gemmCell] at h)).trans (hi.cTopkVal 1 ch)
            split_ifs at htk with hcond
            · exact hwaitOrBlock (.word (topkDoneCell 1 ch.val)) .eq 1 (.atomic .sys .acquire) rfl
                (by intro _ _ _ hm; simp [gPollTopkS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, topkDoneCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm])
                1 (by simp [Machine.count?, htk])
            · exact hwaitOrBlock (.word (topkDoneCell 1 ch.val)) .eq 1 (.atomic .sys .acquire) rfl
                (by intro _ _ _ hm; simp [gPollTopkS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, topkDoneCell, cta, unifiedScaledLaunch, RepairedSourceConsumer.isSymm])
                0 (by simp [Machine.count?, htk])
          · -- gBumpGrid (post)
            apply hnostep
            have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
                ((RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p)) s.mem s.pending none :=
              Fire.bump _ _ (Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace (RepairedSourceConsumer.gridBar r))
                (fun _ => by fin_cases r <;> rfl)
            refine ⟨_, step.fire hpc hown (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
            intro _ _ _ hm; fin_cases r <;> simp [RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission, Event.accesses, Bump.accesses] at hm
          · -- gWaitGrid (post)
            exact hwaitOrBlock (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 2) * P) (.atomic .gpu .acquire) rfl
              (by intro _ _ _ hm; fin_cases r <;> simp [RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission, Event.accesses] at hm)
              (Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace (RepairedSourceConsumer.gridBar r))
              (by fin_cases r <;> rfl)
  · rw [hi.pendingNil] at ho; cases ho

/-- Combined safety (`Safe`: `SoundLaunch` ∧ `DRF` ∧ no reachable `Fault`) for `unifiedScaledLaunch`. -/
theorem unifiedScaled_safe (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    Safe (unifiedScaledLaunch P hP twoChunks persistent w) init :=
  ⟨unifiedScaled_sound P hP twoChunks persistent w,
   unifiedScaled_drf P hP twoChunks persistent w hv,
   unifiedScaled_no_fault P hP twoChunks persistent w hv⟩

/-! ### Section 5: Progress (`CanCompleteFromEveryPrefix`, `Completes`) and `ImplementsAll` -/

private theorem all_prods_done_facts {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (hd : ∀ r ch k, g.pStage r ch k = 3 ∨ g.pStage r ch k = 7) :
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), g.cntCount r ch = 2 ∧ g.pStage r ch (g.firstK r ch) = 3 ∧
      g.pStage r ch (flipFin2 (g.firstK r ch)) = 7) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    (∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)), s.mem.cell (gemmCell P twoChunks r.val k.val c.val) = .of .bf16 (some (inp r k c))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), s.mem.cell (cntCell r.val ch.val) = .of .int 0) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), s.pc (prod P r ch k) = none) := by
  have hc2all : ∀ r ch, g.cntCount r ch = 2 ∧ g.pStage r ch (g.firstK r ch) = 3 ∧
      g.pStage r ch (flipFin2 (g.firstK r ch)) = 7 := by
    intro r ch
    have hb := hi.cntBound r ch; have hc := hi.cntInv r ch
    have hd0 := hd r ch 0; have hd1 := hd r ch 1
    match hcc : g.cntCount r ch with
    | 0 => have := hc.1 hcc; omega
    | 1 =>
      have := hc.2.1 hcc
      have hdf := hd r ch (flipFin2 (g.firstK r ch)); omega
    | 2 =>
      have h2 := hc.2.2 hcc
      have hdF := hd r ch (g.firstK r ch)
      have hdL := hd r ch (flipFin2 (g.firstK r ch))
      exact ⟨rfl, by omega, by omega⟩
    | n + 3 => omega
  refine ⟨hc2all, ?_, ?_, ?_, ?_⟩
  · intro r ch
    obtain ⟨hc2, _, h7⟩ := hc2all r ch
    rw [hi.gemmDoneVal r ch, if_pos ⟨hc2, by omega⟩]
  · intro r k c
    obtain ⟨ch, p, rfl⟩ := col_decomp' hP twoChunks c
    have hge1 : 1 ≤ g.pStage r ch k := by rcases hd r ch k with h | h <;> omega
    exact hi.gemmCellVal r ch k hge1 p
  · intro r ch
    obtain ⟨hc2, _, h7⟩ := hc2all r ch
    rw [(hi.cntCellVal r ch).2.2 hc2, if_pos h7]
  · intro r ch k
    rw [hi.pcProd r ch k]
    rcases hd r ch k with h | h <;> simp [h, expectedProdCursor]

private theorem list_sum_lt_of_le_and_exists_lt {α : Type} (l : List α) (f g : α → Nat)
    (hle : ∀ x ∈ l, f x ≤ g x) (hex : ∃ x ∈ l, f x < g x) :
    (l.map f).sum < (l.map g).sum := by
  induction l with
  | nil => rcases hex with ⟨_, hm, _⟩; cases hm
  | cons hd tl ih =>
    simp only [List.map_cons, List.sum_cons]
    have hhd : f hd ≤ g hd := hle hd (List.mem_cons_self ..)
    have htlLe : (tl.map f).sum ≤ (tl.map g).sum := by
      clear ih hex hhd
      induction tl with
      | nil => exact Nat.le_refl 0
      | cons y ys ihy =>
        simp only [List.map_cons, List.sum_cons]
        have hy := hle y (List.mem_cons_of_mem _ (List.mem_cons_self ..))
        have hys := ihy (fun z hz => hle z (by
          rcases List.mem_cons.mp hz with rfl | hz'
          · exact List.mem_cons_self ..
          · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hz')))
        omega
    rcases hex with ⟨x, hx, hlt⟩
    rcases List.mem_cons.mp hx with rfl | hx'
    · omega
    · have htlLt := ih (fun z hz => hle z (List.mem_cons_of_mem _ hz)) ⟨x, hx', hlt⟩
      omega

private def prodWeight (st : Nat) : Nat :=
  if st = 3 ∨ st = 7 then 0 else 7 - st

private theorem prodWeight_eq_of_expected_eq {P : Nat} {twoChunks : Bool}
    {r : Fin 2} {ch : Fin (chunkCount twoChunks)} {k : Fin 2} {st1 st2 : Nat}
    (h1 : st1 ≤ 7) (h2 : st2 ≤ 7)
    (heq : expectedProdCursor P r ch k st1 = expectedProdCursor P r ch k st2) :
    prodWeight st1 = prodWeight st2 := by
  interval_cases st1 <;> interval_cases st2 <;> simp [expectedProdCursor, prodWeight] at heq ⊢
  · rcases heq with ⟨he, _⟩; simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at he
  · rcases heq with ⟨he, _⟩; simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at he

private theorem drain_all_prods {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g) :
    ∃ rest s' g',
      Run (unifiedScaledLaunch P hP twoChunks persistent w) s rest s' ∧
      UniScaledInv P hP twoChunks persistent w inp init s' g' ∧
      (∀ r ch k, g'.pStage r ch k = 3 ∨ g'.pStage r ch k = 7) := by
  let allProds : List (Fin 2 × Fin (chunkCount twoChunks) × Fin 2) :=
    (List.finRange 2).flatMap fun r =>
      (List.finRange (chunkCount twoChunks)).flatMap fun ch =>
        (List.finRange 2).map fun k => (r, ch, k)
  have hmemAll : ∀ r ch k, (r, ch, k) ∈ allProds := fun r ch k =>
    List.mem_flatMap.mpr ⟨r, List.mem_finRange r,
      List.mem_flatMap.mpr ⟨ch, List.mem_finRange ch,
        List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩⟩⟩
  let meas (gh : UniScaledGhost P twoChunks) : Nat :=
    (allProds.map fun p => prodWeight (gh.pStage p.1 p.2.1 p.2.2)).sum
  have go : ∀ (n : Nat) (s0 : Config (UnifiedScaledPC twoChunks)) (g0 : UniScaledGhost P twoChunks),
      UniScaledInv P hP twoChunks persistent w inp init s0 g0 → meas g0 ≤ n →
      ∃ rest s' g',
        Run (unifiedScaledLaunch P hP twoChunks persistent w) s0 rest s' ∧
        UniScaledInv P hP twoChunks persistent w inp init s' g' ∧
        (∀ r ch k, g'.pStage r ch k = 3 ∨ g'.pStage r ch k = 7) := by
    intro n
    induction n with
    | zero =>
      intro s0 g0 hi0 hm0
      refine ⟨[], s0, g0, Run.nil s0, hi0, fun r ch k => ?_⟩
      have hle := prod_stage_le_of_inv hi0 r ch k
      have hsub : prodWeight (g0.pStage r ch k) ≤ meas g0 :=
        List.le_sum_of_mem (List.mem_map.mpr ⟨(r, ch, k), hmemAll r ch k, rfl⟩)
      unfold prodWeight at hsub
      split_ifs at hsub with hd
      · exact hd
      · omega
    | succ n ih =>
      intro s0 g0 hi0 hm
      by_cases hdone : ∀ r ch k, g0.pStage r ch k = 3 ∨ g0.pStage r ch k = 7
      · exact ⟨[], s0, g0, Run.nil s0, hi0, hdone⟩
      · have hex : ∃ r ch k, g0.pStage r ch k ≠ 3 ∧ g0.pStage r ch k ≠ 7 := by
          by_contra hall
          apply hdone; intro r ch k
          by_contra hnot
          exact hall ⟨r, ch, k, fun h3 => hnot (Or.inl h3), fun h7 => hnot (Or.inr h7)⟩
        rcases hex with ⟨r, ch, k, hne3, hne7⟩
        obtain ⟨s1, hstep⟩ := uniScaledInv_prod_step_exists hi0 r ch k hne3 hne7
        obtain ⟨g1, hi1⟩ := uniScaledInv_step hi0 hstep
        have hpcOther : ∀ r' ch' k', (r' ≠ r ∨ ch' ≠ ch ∨ k' ≠ k) →
            s1.pc (prod P r' ch' k') = s0.pc (prod P r' ch' k') := by
          intro r' ch' k' hne
          have hneA : prod P r' ch' k' ≠ prod P r ch k := fun heq => by
            obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq
            rcases hne with h | h | h <;> exact h rfl
          cases hstep with
          | segment _ _ _ _ _ => simp [Function.update_of_ne hneA]
          | fire _ _ _ => simp [Function.update_of_ne hneA]
        have hwtLt : prodWeight (g1.pStage r ch k) < prodWeight (g0.pStage r ch k) := by
          have hle0 := prod_stage_le_of_inv hi0 r ch k
          have hle1 := prod_stage_le_of_inv hi1 r ch k
          have hpc0 := hi0.pcProd r ch k
          have hpc1 := hi1.pcProd r ch k
          have hpg0 := (hi0.prodView r ch k).2 hne3 hne7
          cases hstep with
          | @segment _ pc0 _ _ hpcS _ _ _ _ =>
            simp only [Function.update_self] at hpc1
            rw [hpc0] at hpcS
            have hst0 : g0.pStage r ch k = 0 ∨ g0.pStage r ch k = 2 ∨ g0.pStage r ch k = 4 ∨ g0.pStage r ch k = 6 := by
              interval_cases hs : g0.pStage r ch k <;> simp [expectedProdCursor] at hpcS <;> omega
            rcases hst0 with h0 | h2 | h4 | h6
            · rw [h0] at hpcS; cases hpcS
              obtain ⟨_, htb, hgt⟩ := (hi0.prodView r ch k).1 h0
              have hpsg : ProdPcGuard P ch.val .counter (s0.mem.view (prod P r ch k)) :=
                ⟨hpg0, by simp [htb], by simp [hgt]⟩
              rw [unifiedScaledLaunch_program_prod] at hpc1
              simp only [liftProd, prodProgram_next_of_guard P persistent r ch k .counter s0.mem hpsg, Next.cursor] at hpc1
              interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1
              · simp [h0, prodWeight]
              · rcases hpc1 with ⟨he, _⟩; simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at he
            · rw [h2] at hpcS; cases hpcS
              rw [unifiedScaledLaunch_program_prod] at hpc1
              simp only [liftProd, prodProgram_next_of_guard P persistent r ch k .afterFirst s0.mem hpg0, Next.cursor] at hpc1
              interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1 <;> simp [h2, prodWeight]
            · rw [h4] at hpcS; cases hpcS
              rw [unifiedScaledLaunch_program_prod] at hpc1
              simp only [liftProd, prodProgram_next_of_guard P persistent r ch k .afterLast s0.mem hpg0, Next.cursor] at hpc1
              interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1
              · rcases hpc1 with ⟨he, _⟩; simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at he
              · simp [h4, prodWeight]
            · rw [h6] at hpcS; cases hpcS
              rw [unifiedScaledLaunch_program_prod] at hpc1
              simp only [liftProd, prodProgram_next_of_guard P persistent r ch k .reset s0.mem hpg0, Next.cursor] at hpc1
              interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1 <;> simp [h6, prodWeight]
          | @fire _ _ _ fn0 _ vs0 hpcS _ _ =>
            simp only [Function.update_self] at hpc1
            rw [hpc0] at hpcS
            have hst0 : g0.pStage r ch k = 1 ∨ g0.pStage r ch k = 5 := by
              interval_cases hs : g0.pStage r ch k <;> simp [expectedProdCursor] at hpcS <;> omega
            rcases hst0 with h1 | h5
            · rw [h1] at hpcS; simp only [expectedProdCursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpcS
              rcases hpcS with ⟨_, _, rfl⟩
              cases vs0 with
              | nil =>
                interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1
                simp [h1, prodWeight]
              | cons v tl =>
                cases tl with
                | nil =>
                  cases v with
                  | none =>
                    interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1
                    simp [h1, prodWeight]
                  | some mc =>
                    cases mc with
                    | mk dt val =>
                      cases dt with
                      | nat =>
                        by_cases hv : val = 1
                        · subst hv
                          dsimp only [MemCell.of] at hpc1
                          interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1
                          simp [h1, prodWeight]
                        · have hpc1' : some (.ready (.inl ProdPC.afterFirst)) = expectedProdCursor P r ch k (g1.pStage r ch k) := by
                            rw [← hpc1]; simp [hv]
                          interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1'
                          simp [h1, prodWeight]
                      | _ =>
                        have hpc1' : some (.ready (.inl ProdPC.afterFirst)) = expectedProdCursor P r ch k (g1.pStage r ch k) := by
                          rw [← hpc1]
                        interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1'
                        simp [h1, prodWeight]
                | cons _ _ =>
                  interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1
                  simp [h1, prodWeight]
            · rw [h5] at hpcS; simp only [expectedProdCursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpcS
              rcases hpcS with ⟨_, _, rfl⟩
              interval_cases hs1 : g1.pStage r ch k <;> simp [expectedProdCursor] at hpc1
              simp [h5, prodWeight]
        have hwtLe : ∀ p ∈ allProds, prodWeight (g1.pStage p.1 p.2.1 p.2.2) ≤ prodWeight (g0.pStage p.1 p.2.1 p.2.2) := by
          intro ⟨r', ch', k'⟩ _
          by_cases heq : r' = r ∧ ch' = ch ∧ k' = k
          · rcases heq with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact Nat.le_of_lt hwtLt
          · have hne : r' ≠ r ∨ ch' ≠ ch ∨ k' ≠ k := by tauto
            have heqCur := (hi1.pcProd r' ch' k').symm.trans ((hpcOther r' ch' k' hne).trans (hi0.pcProd r' ch' k'))
            have hwt := prodWeight_eq_of_expected_eq (prod_stage_le_of_inv hi1 r' ch' k')
              (prod_stage_le_of_inv hi0 r' ch' k') heqCur
            exact Nat.le_of_eq hwt
        have hltMeas : meas g1 < meas g0 :=
          list_sum_lt_of_le_and_exists_lt allProds _ _ hwtLe ⟨(r, ch, k), hmemAll r ch k, hwtLt⟩
        obtain ⟨rest, s', g', hrun, hi', hd'⟩ := ih s1 g1 hi1 (by omega)
        exact ⟨.agent (prod P r ch k) :: rest, s', g', Run.cons hstep hrun, hi', hd'⟩
  exact go (meas g) s g hi (Nat.le_refl _)

private def consCursorStage {twoChunks : Bool} : Option (VeriTile.Dist.Cursor (ScaledPC twoChunks)) → Nat
  | none => finalStage twoChunks
  | some (.ready .start) => 0
  | some (.ready (.inChunk ch st)) => 16 * ch.val + match st with
      | .localReduce => 2 | .preWait => 4 | .afterPre => 6
      | .poll0 => 8 | .poll1 => 10 | .postArrive => 12 | .postWait => 14 | .allreduce => 16
  | some (.waiting _ _ k) => match k [] with
      | .start => 0
      | .inChunk ch st => 16 * ch.val + match st with
          | .localReduce => 1 | .preWait => 3 | .afterPre => 5
          | .poll0 => 7 | .poll1 => 9 | .postArrive => 11 | .postWait => 13 | .allreduce => 15

private theorem consCursorStage_expectedCursor (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (st : Nat) (hle : st ≤ finalStage twoChunks) :
    consCursorStage (expectedCursor P twoChunks r p st) = st := by
  cases twoChunks
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> rfl
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> rfl

private theorem liftConsCur_inj {twoChunks : Bool}
    {c1 c2 : Option (VeriTile.Dist.Cursor (ScaledPC twoChunks))}
    (h : liftConsCur c1 = liftConsCur c2) : c1 = c2 := by
  cases c1 with
  | none => cases c2 with | none => rfl | some c => cases c <;> simp [liftConsCur] at h
  | some a =>
    cases c2 with
    | none => cases a <;> simp [liftConsCur] at h
    | some b =>
      cases a <;> cases b <;> simp [liftConsCur] at h
      · rcases h with rfl; rfl
      · rcases h with ⟨rfl, rfl, hfn⟩
        congr 2; funext xs
        exact Sum.inr.inj (congrFun hfn xs)

private theorem scaledLaunch_run_pc_dom_aux {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {s f : Config (ScaledPC twoChunks)} {sched : Schedule}
    (run : Run (scaledLaunch P hP twoChunks w) s sched f)
    (hs : ∀ a, s.pc a ≠ none → ∃ (r : Fin 2) (p : Fin P), a = cta r p) :
    ∀ a, f.pc a ≠ none → ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
  induction run with
  | nil => exact hs
  | @cons s0 mid _ _ _ hst _ ih =>
    apply ih
    intro b hb
    cases hst with
    | @segment a0 _ _ _ hpc0 _ _ _ _ =>
      by_cases hba : b = a0
      · subst hba; exact hs b (by simp [hpc0])
      · simp only [Function.update_of_ne hba] at hb; exact hs b hb
    | @fire a0 _ _ _ _ _ hpc0 _ _ =>
      by_cases hba : b = a0
      · subst hba; exact hs b (by simp [hpc0])
      · simp only [Function.update_of_ne hba] at hb; exact hs b hb
    | deliver _ _ _ _ _ _ _ => exact hs b hb

private theorem scaledLaunch_run_pc_dom {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config (ScaledPC twoChunks)}
    (run : Run (scaledLaunch P hP twoChunks w) ((scaledLaunch P hP twoChunks w).initial init) sched f) :
    ∀ a, f.pc a ≠ none → ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
  apply scaledLaunch_run_pc_dom_aux run
  intro a ha
  simp only [Launch.initial, scaledLaunch] at ha
  cases a with
  | cta c =>
    rcases c with ⟨r, coords⟩
    cases coords with
    | nil => simp at ha
    | cons p rest =>
      cases rest with
      | nil =>
        by_cases hr : r < 2
        · by_cases hp : p < P
          · exact ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩
          · simp [hr, hp] at ha
        · simp [hr] at ha
      | cons _ _ => simp at ha
  | rank _ | group _ _ | thread _ _ _ => simp at ha

private theorem lift_cons_step_when_prods_done {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (hpd : ∀ r ch k, g.pStage r ch k = 3 ∨ g.pStage r ch k = 7)
    {chC : Choice} {fC1 : Config (ScaledPC twoChunks)}
    (hstC : step (scaledLaunch P hP twoChunks w) g.fC chC fC1) :
    ∃ r p s' g',
      step (unifiedScaledLaunch P hP twoChunks persistent w) s (.agent (cta r p)) s' ∧
      UniScaledInv P hP twoChunks persistent w inp init s' g' ∧
      (∀ r' ch' k', g'.pStage r' ch' k' = 3 ∨ g'.pStage r' ch' k' = 7) ∧
      (∀ r' p', g.cStage r' p' ≤ g'.cStage r' p') ∧
      g.cStage r p < g'.cStage r p := by
  obtain ⟨_, hgd1All, _, _, hpcProdNone⟩ := all_prods_done_facts hi hpd
  have hnoIF : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_clean (fun x hx a t => by
    obtain ⟨u, huLt, hxu⟩ := List.getElem_of_mem hx
    have hxu' : s.history[u]? = some x := List.getElem?_eq_some_iff.mpr ⟨huLt, hxu⟩
    rcases hi.histPart u x hxu' with ⟨_, _, _, hcl⟩ | hp
    · exact hcl.2.2.2.2.2.1 a t
    · rcases hp with ⟨r0, ch0, k0, _, h1 | h2 | h3 | h4 | h5⟩ <;>
        (subst ‹x = _›; simp [Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission]))
  have hnoPF : ∀ e, ¬ PendingFence s.toMachine e := fun e hpf => by
    rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> rw [hi.pendingNil] at hold <;> cases hold
  have hagentC : ∃ (r : Fin 2) (p : Fin P), chC = .agent (cta r p) := by
    cases hstC with
    | @segment a _ _ _ hpc _ _ _ _ =>
      obtain ⟨r, p, rfl⟩ := scaledLaunch_run_pc_dom hi.runC a (by simp [hpc])
      exact ⟨r, p, rfl⟩
    | @fire a _ _ _ _ _ hpc _ _ =>
      obtain ⟨r, p, rfl⟩ := scaledLaunch_run_pc_dom hi.runC a (by simp [hpc])
      exact ⟨r, p, rfl⟩
    | @deliver _ pre _ _ _ hmem _ _ _ _ _ _ =>
      exfalso; rw [hi.consPendingNil] at hmem; cases pre <;> simp at hmem
  rcases hagentC with ⟨r, p, rfl⟩
  have hstepExists : ∃ s', step (unifiedScaledLaunch P hP twoChunks persistent w) s (.agent (cta r p)) s' := by
    cases hstC with
    | @segment _ cpc _ _ hpc _ _ _ _ =>
      exact uniScaledInv_cons_ready_step_exists hi hpc
    | @fire _ h t fnC finC vsC hpc owned hfg =>
      obtain ⟨rfl, _, _, _, _, _, _, _, _⟩ := hi.consGuardWaiting r p h t fnC hpc
      have hpcS : s.pc (cta r p) = some (.waiting h [] (fun vs => .inr (fnC vs))) := by
        rw [hi.pcCons r p, hpc]; rfl
      cases hfg with
      | cons hacc _ _ hfC hnil =>
        cases hnil
        obtain ⟨ch, hst⟩ := cStage_of_waiting (hi.cStageValid r p) ((hi.cPcEq r p).symm.trans hpc)
        rcases hst with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ |
          ⟨_, _, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
        · have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
              ((gWaitGemmS r ch.val).head.emission (cta r p)) s.mem s.pending (some (.of .nat 1)) :=
            Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hgd1All r ch]) rfl
          exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
        · have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
              ((RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p)) s.mem s.pending none :=
            Fire.bump _ _ (Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace (RepairedSourceConsumer.gridBar r))
              (fun _ => by fin_cases r <;> rfl)
          exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
        · cases hfC with
          | wait _ _ _ _ _ old hread henb =>
            have hcntEq := counter_value_eq_of_cmap hi r
            have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
                ((RepairedSourceConsumer.gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p)) s.mem s.pending none :=
              Fire.wait _ _ _ _ _ old (by
                fin_cases r
                · have hc0 := counter_value_eq_of_cmap hi 0
                  simp only [RepairedSourceConsumer.gridBar, Fin.val_zero, ↓reduceIte] at hc0
                  simp only [Machine.count?, RepairedSourceConsumer.gridBar, Fin.val_zero, ↓reduceIte] at hread ⊢
                  rw [hc0]; exact hread
                · have hc1 := counter_value_eq_of_cmap hi 1
                  simp only [RepairedSourceConsumer.gridBar, Fin.val_one, one_ne_zero, ↓reduceIte] at hc1
                  simp only [Machine.count?, RepairedSourceConsumer.gridBar, Fin.val_one, one_ne_zero, ↓reduceIte] at hread ⊢
                  rw [hc1]; exact hread) henb
            exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
        · have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
              ((gStoreTopkS r ch.val).head.emission (cta r p))
              (w.put s.mem (topkDoneCell r.val ch.val) (.of .nat 1)) s.pending none :=
            Fire.store _ _ _ _
          exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
        · cases hfC with
          | wait _ _ _ _ _ old hread henb =>
            have htkEq : s.mem.cell (topkDoneCell 0 ch.val) = g.fC.mem.cell (topkDoneCell 0 ch.val) :=
              hi.cellAgreeOther _ (fun _ _ h => by simp [topkDoneCell, cntCell] at h)
                (fun _ _ h => by simp [topkDoneCell, gemmDoneCell] at h)
                (fun _ _ _ h => by simp [topkDoneCell, gemmCell] at h)
            have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
                ((gPollTopkS 0 ch.val).head.emission (cta r p)) s.mem s.pending (some (.of .nat old)) :=
              Fire.wait _ _ _ _ _ old (by simp [Machine.count?, htkEq]; exact hread) henb
            exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
        · cases hfC with
          | wait _ _ _ _ _ old hread henb =>
            have htkEq : s.mem.cell (topkDoneCell 1 ch.val) = g.fC.mem.cell (topkDoneCell 1 ch.val) :=
              hi.cellAgreeOther _ (fun _ _ h => by simp [topkDoneCell, cntCell] at h)
                (fun _ _ h => by simp [topkDoneCell, gemmDoneCell] at h)
                (fun _ _ _ h => by simp [topkDoneCell, gemmCell] at h)
            have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
                ((gPollTopkS 1 ch.val).head.emission (cta r p)) s.mem s.pending (some (.of .nat old)) :=
              Fire.wait _ _ _ _ _ old (by simp [Machine.count?, htkEq]; exact hread) henb
            exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
        · have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
              ((RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p)) s.mem s.pending none :=
            Fire.bump _ _ (Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace (RepairedSourceConsumer.gridBar r))
              (fun _ => by fin_cases r <;> rfl)
          exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
        · cases hfC with
          | wait _ _ _ _ _ old hread henb =>
            have hcntEq := counter_value_eq_of_cmap hi r
            have hf : Fire (unifiedScaledLaunch P hP twoChunks persistent w) s.toMachine
                ((RepairedSourceConsumer.gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p)) s.mem s.pending none :=
              Fire.wait _ _ _ _ _ old (by
                fin_cases r
                · have hc0 := counter_value_eq_of_cmap hi 0
                  simp only [RepairedSourceConsumer.gridBar, Fin.val_zero, ↓reduceIte] at hc0
                  simp only [Machine.count?, RepairedSourceConsumer.gridBar, Fin.val_zero, ↓reduceIte] at hread ⊢
                  rw [hc0]; exact hread
                · have hc1 := counter_value_eq_of_cmap hi 1
                  simp only [RepairedSourceConsumer.gridBar, Fin.val_one, one_ne_zero, ↓reduceIte] at hc1
                  simp only [Machine.count?, RepairedSourceConsumer.gridBar, Fin.val_one, one_ne_zero, ↓reduceIte] at hread ⊢
                  rw [hc1]; exact hread) henb
            exact ⟨_, step.fire hpcS owned (FireGroup.cons hacc (fun _ q _ _ => hnoIF q) (hnoPF _) hf (FireGroup.nil _))⟩
  obtain ⟨s', hstepS⟩ := hstepExists
  obtain ⟨g', hi'⟩ := uniScaledInv_step hi hstepS
  have hpd' : ∀ r' ch' k', g'.pStage r' ch' k' = 3 ∨ g'.pStage r' ch' k' = 7 := by
    intro r' ch' k'
    have hnoneS' : s'.pc (prod P r' ch' k') = none := by
      have hne := prod_ne_cta (P := P) r' ch' k' r p
      cases hstepS with
      | segment _ _ _ _ _ => simp [Function.update_of_ne hne, hpcProdNone r' ch' k']
      | fire _ _ _ => simp [Function.update_of_ne hne, hpcProdNone r' ch' k']
    have hpc' := (hi'.pcProd r' ch' k').symm.trans hnoneS'
    have hle' := prod_stage_le_of_inv hi' r' ch' k'
    interval_cases hs : g'.pStage r' ch' k' <;> simp [expectedProdCursor] at hpc' <;> omega
  have hstageOther : ∀ r' p', (r' ≠ r ∨ p' ≠ p) → g'.cStage r' p' = g.cStage r' p' := by
    intro r' p' hne
    have hneA : cta r' p' ≠ cta r p := fun heq => by
      obtain ⟨rfl, rfl⟩ := cta_inj heq
      exact hne.elim (fun h => h rfl) (fun h => h rfl)
    have hpcS' : s'.pc (cta r' p') = s.pc (cta r' p') := by
      cases hstepS with
      | segment _ _ _ _ _ => simp [Function.update_of_ne hneA]
      | fire _ _ _ => simp [Function.update_of_ne hneA]
    have hpcC' : g'.fC.pc (cta r' p') = g.fC.pc (cta r' p') :=
      liftConsCur_inj ((hi'.pcCons r' p').symm.trans (hpcS'.trans (hi.pcCons r' p')))
    have heq := (hi'.cPcEq r' p').symm.trans (hpcC'.trans (hi.cPcEq r' p'))
    rw [← consCursorStage_expectedCursor P twoChunks r' p' (g'.cStage r' p') (hi'.cStageValid r' p').1,
        ← consCursorStage_expectedCursor P twoChunks r' p' (g.cStage r' p') (hi.cStageValid r' p').1, heq]
  have hstageGt : g.cStage r p < g'.cStage r p := by
    have h1 := (hi.cStageValid r p).1
    have h2 := (hi'.cStageValid r p).1
    have hcs' : g'.cStage r p = consCursorStage (g'.fC.pc (cta r p)) := by
      rw [← consCursorStage_expectedCursor P twoChunks r p (g'.cStage r p) h2, ← hi'.cPcEq r p]
    rw [hcs']
    cases hstepS with
    | @segment _ upc _ _ hpcS _ _ _ _ =>
      have hpcCons := (hi.pcCons r p).symm.trans hpcS
      cases hfc : g.fC.pc (cta r p) with
      | none => rw [hfc] at hpcCons; cases hpcCons
      | some curC =>
        rw [hfc] at hpcCons
        cases curC with
        | waiting _ _ _ => simp [liftConsCur] at hpcCons
        | ready cpc =>
          simp only [liftConsCur, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hpcCons
          subst hpcCons
          obtain ⟨hact, hgC⟩ := hi.consGuardReady r p cpc hfc
          have hgS : CutGuard P twoChunks r p cpc (s.mem.view (cta r p)) :=
            (cutGuard_of_sameLocal' (hi.consLocal r p)).mpr hgC
          have hpcS' := hi'.pcCons r p
          simp only [Function.update_self, unifiedScaledLaunch_program_cta, liftCons] at hpcS'
          rw [scaled_prog_next_of_guard (hP := hP) (w := w) hact hgS] at hpcS'
          have hpcC' : g'.fC.pc (cta r p) = (match fixedGroup P twoChunks r p cpc with
              | none => none
              | some grp => some (.waiting (grp.head.emission (cta r p)) [] (fun _ => fixedCont p cpc))) := by
            apply liftConsCur_inj; rw [← hpcS']
            cases hfg : fixedGroup P twoChunks r p cpc <;> rfl
          rw [hpcC']
          have hpcEq := (hi.cPcEq r p).symm.trans hfc
          cases twoChunks
          · simp [finalStage, chunkCount] at h1
            interval_cases hs1 : g.cStage r p <;> try (simp [expectedCursor] at hpcEq)
            all_goals
              cases hpcEq
              by_cases hp0 : p.val = 0 <;> (simp only [hp0, ↓reduceIte, fixedGroup, fixedCont, consCursorStage, finalStage, chunkCount]; first | exact Nat.lt_succ_self _ | exact by decide)
          · simp [finalStage, chunkCount] at h1
            interval_cases hs1 : g.cStage r p <;> try (simp [expectedCursor] at hpcEq)
            all_goals
              cases hpcEq
              by_cases hp0 : p.val = 0 <;> (simp only [hp0, ↓reduceIte, fixedGroup, fixedCont, consCursorStage, finalStage, chunkCount]; first | exact Nat.lt_succ_self _ | exact by decide)
    | @fire _ h0 t0 fn0 _ vs0 hpcS _ _ =>
      have hpcCons := (hi.pcCons r p).symm.trans hpcS
      cases hfc : g.fC.pc (cta r p) with
      | none => rw [hfc] at hpcCons; cases hpcCons
      | some curC =>
        rw [hfc] at hpcCons
        cases curC with
        | ready _ => simp [liftConsCur] at hpcCons
        | waiting h' t' fnC =>
          simp only [liftConsCur, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpcCons
          rcases hpcCons with ⟨rfl, rfl, rfl⟩
          have hpcS' := hi'.pcCons r p
          simp only [Function.update_self] at hpcS'
          have hpcC' : g'.fC.pc (cta r p) = some (.ready (fnC vs0)) :=
            liftConsCur_inj hpcS'.symm
          rw [hpcC']
          have hpcEq := (hi.cPcEq r p).symm.trans hfc
          cases twoChunks
          · simp [finalStage, chunkCount] at h1
            interval_cases hs1 : g.cStage r p <;> simp [expectedCursor] at hpcEq
            all_goals rcases hpcEq with ⟨_, _, rfl⟩; exact Nat.lt_succ_self _
          · simp [finalStage, chunkCount] at h1
            interval_cases hs1 : g.cStage r p <;> simp [expectedCursor] at hpcEq
            all_goals rcases hpcEq with ⟨_, _, rfl⟩; exact Nat.lt_succ_self _
  refine ⟨r, p, s', g', hstepS, hi', hpd', fun r' p' => ?_, hstageGt⟩
  by_cases h : r' = r ∧ p' = p
  · rcases h with ⟨rfl, rfl⟩; omega
  · have hne : r' ≠ r ∨ p' ≠ p := by tauto
    rw [hstageOther r' p' hne]

/-- Deadlock-freedom / progress from every reachable prefix for `unifiedScaledLaunch`
starting from `gemm_done_flag_ptr = 0`. -/
theorem unifiedScaled_can_complete_from_every_prefix (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (unifiedScaledLaunch P hP twoChunks persistent w) init := by
  intro sched s run
  obtain ⟨g, hi⟩ := uniScaledInv_of_run hP twoChunks persistent w hv run
  obtain ⟨restP, s1, g1, hrunP, hi1, hpd1⟩ := drain_all_prods hi
  let allCtas : List (Fin 2 × Fin P) :=
    (List.finRange 2).flatMap fun r => (List.finRange P).map fun p => (r, p)
  have hmemAll : ∀ r p, (r, p) ∈ allCtas := fun r p =>
    List.mem_flatMap.mpr ⟨r, List.mem_finRange r, List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩⟩
  let cMeas (gh : UniScaledGhost P twoChunks) : Nat :=
    (allCtas.map fun rp => finalStage twoChunks - gh.cStage rp.1 rp.2).sum
  have goCons : ∀ (n : Nat) (sc : Config (UnifiedScaledPC twoChunks)) (gc : UniScaledGhost P twoChunks),
      UniScaledInv P hP twoChunks persistent w inp init sc gc →
      (∀ r ch k, gc.pStage r ch k = 3 ∨ gc.pStage r ch k = 7) →
      cMeas gc ≤ n →
      ∃ rest final, Run (unifiedScaledLaunch P hP twoChunks persistent w) sc rest final ∧ Complete final := by
    intro n
    induction n with
    | zero =>
      intro sc gc hic hpdc hm0
      obtain ⟨_, _, _, _, hprodNone⟩ := all_prods_done_facts hic hpdc
      refine ⟨[], sc, Run.nil sc, ?_, fun o ho => by rw [hic.pendingNil] at ho; cases ho⟩
      intro a
      cases hpc : sc.pc a with
      | none => rfl
      | some _ =>
        rcases hic.pcDom a (by simp [hpc]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
        · rw [hprodNone r ch k] at hpc; cases hpc
        · have hle := (hic.cStageValid r p).1
          have hsub : finalStage twoChunks - gc.cStage r p ≤ cMeas gc :=
            List.le_sum_of_mem (List.mem_map.mpr ⟨(r, p), hmemAll r p, rfl⟩)
          have hstF : gc.cStage r p = finalStage twoChunks := by omega
          have hpcC := hic.cPcEq r p; rw [hstF] at hpcC
          have hnoneC : gc.fC.pc (cta r p) = none := by
            rw [hpcC]; cases twoChunks <;> simp [finalStage, chunkCount, expectedCursor]
          rw [hic.pcCons r p, hnoneC] at hpc; cases hpc
    | succ n ih =>
      intro sc gc hic hpdc hm
      obtain ⟨_, _, _, _, hprodNone⟩ := all_prods_done_facts hic hpdc
      by_cases hdone : ∀ r p, gc.cStage r p = finalStage twoChunks
      · refine ⟨[], sc, Run.nil sc, ?_, fun o ho => by rw [hic.pendingNil] at ho; cases ho⟩
        intro a
        cases hpc : sc.pc a with
        | none => rfl
        | some _ =>
          rcases hic.pcDom a (by simp [hpc]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
          · rw [hprodNone r ch k] at hpc; cases hpc
          · have hpcC := hic.cPcEq r p; rw [hdone r p] at hpcC
            have hnoneC : gc.fC.pc (cta r p) = none := by
              rw [hpcC]; cases twoChunks <;> simp [finalStage, chunkCount, expectedCursor]
            rw [hic.pcCons r p, hnoneC] at hpc; cases hpc
      · obtain ⟨restC, fCfin, hrunC, hcompC⟩ :=
          scaled_can_complete_from_every_prefix P hP twoChunks w (scaledConsInit_validInit hP hv)
            gc.schedC gc.fC hic.runC
        cases hrunC with
        | nil =>
          exfalso; apply hdone; intro r p
          have hnone := hcompC.1 (cta r p)
          have hpcEq := (hic.cPcEq r p).symm.trans hnone
          rw [← consCursorStage_expectedCursor P twoChunks r p (gc.cStage r p) (hic.cStageValid r p).1, hpcEq]
          rfl
        | cons hstC _ =>
          obtain ⟨r, p, sc', gc', hstepS, hic', hpdc', hmono, hlt⟩ :=
            lift_cons_step_when_prods_done hic hpdc hstC
          have hltMeas : cMeas gc' < cMeas gc := by
            apply list_sum_lt_of_le_and_exists_lt allCtas
            · intro rp _; have := hmono rp.1 rp.2; omega
            · refine ⟨(r, p), hmemAll r p, ?_⟩
              have hle1 := (hic.cStageValid r p).1
              have hle2 := (hic'.cStageValid r p).1
              dsimp only; omega
          obtain ⟨rest', fin, hrun', hcomp'⟩ := ih sc' gc' hic' hpdc' (by omega)
          exact ⟨.agent (cta r p) :: rest', fin, Run.cons hstepS hrun', hcomp'⟩
  obtain ⟨restC, fin, hrunC, hcomp⟩ := goCons (cMeas g1) s1 g1 hi1 hpd1 (Nat.le_refl _)
  exact ⟨restP ++ restC, fin, run_append hrunP hrunC, hcomp⟩

/-- Every valid initial state of `unifiedScaledLaunch` (with `gemm_done_flag_ptr = 0`) has a
completing, race-free execution. -/
theorem unifiedScaled_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    Completes (unifiedScaledLaunch P hP twoChunks persistent w) init := by
  obtain ⟨rest, final, hrun, hcomp⟩ :=
    unifiedScaled_can_complete_from_every_prefix P hP twoChunks persistent w hv [] _ (Run.nil _)
  exact ⟨rest, final, hrun, hcomp, unifiedScaled_drf P hP twoChunks persistent w hv rest final hrun⟩

/-- Universal functional correctness (`ImplementsAll`) for `unifiedScaledLaunch`:
every completing execution from `UnifiedScaledValidInit` (`gemm_done_flag_ptr = 0`) produces the
exact S7.3 reduced output (`outCell`), intermediate local reductions (`reduceCell`), producer GEMM
tiles (`gemmCell`), reset producer counter (`cntCell = 0`), published notification flag
(`gemmDoneCell = 1`), and preserves all exterior cells. -/
theorem unifiedScaled_implements_all (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    ImplementsAll (unifiedScaledLaunch P hP twoChunks persistent w) init
      (fun f => unifiedScaledPost P twoChunks inp init f.mem) := by
  refine ⟨unifiedScaled_safe P hP twoChunks persistent w hv, fun sched final run hcomp => ?_⟩
  obtain ⟨g, hi⟩ := uniScaledInv_of_run hP twoChunks persistent w hv run
  have hpd : ∀ r ch k, g.pStage r ch k = 3 ∨ g.pStage r ch k = 7 := by
    intro r ch k
    have hnone := hcomp.1 (prod P r ch k)
    have hpc := (hi.pcProd r ch k).symm.trans hnone
    have hle := prod_stage_le_of_inv hi r ch k
    interval_cases hs : g.pStage r ch k <;> simp [expectedProdCursor] at hpc <;> omega
  obtain ⟨_, hgd1All, hgemmAll, hcnt0All, _⟩ := all_prods_done_facts hi hpd
  have hcompC : Complete g.fC := by
    refine ⟨fun a => ?_, fun o ho => by rw [hi.consPendingNil] at ho; cases ho⟩
    cases hpcC : g.fC.pc a with
    | none => rfl
    | some curC =>
      have hpcS : final.pc a = none := hcomp.1 a
      -- a must be a cta (from scaledLaunch reachable domain, or via pcCons if a = cta)
      have haCta : ∃ (r : Fin 2) (p : Fin P), a = cta r p :=
        scaledLaunch_run_pc_dom hi.runC a (by simp [hpcC])
      rcases haCta with ⟨r, p, rfl⟩
      rw [hi.pcCons r p, hpcC] at hpcS
      cases curC <;> simp [liftConsCur] at hpcS
  have hpostC := (scaled_implements_all P hP twoChunks w (scaledConsInit_validInit hP hv)).2
    g.schedC g.fC hi.runC hcompC
  refine ⟨?_, ?_, hgemmAll, fun r ch => ⟨hcnt0All r ch, hgd1All r ch⟩, ?_⟩
  · intro dst c
    have hag := hi.cellAgreeOther (outCell dst.val c.val)
      (fun _ _ h => by simp [outCell, cntCell] at h)
      (fun _ _ h => by simp [outCell, gemmDoneCell] at h)
      (fun _ _ _ h => by simp [outCell, gemmCell] at h)
    rw [hag]; exact hpostC.1 dst c
  · intro r c
    have hag := hi.cellAgreeOther (reduceCell r.val c.val)
      (fun _ _ h => by simp [reduceCell, cntCell] at h)
      (fun _ _ h => by simp [reduceCell, gemmDoneCell] at h)
      (fun _ _ _ h => by simp [reduceCell, gemmCell] at h)
    rw [hag]; exact hpostC.2.1 r c
  · intro q hnw
    have hnoGemm : ∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)), q ≠ gemmCell P twoChunks r.val k.val c.val :=
      fun r k c h => hnw (Or.inl ⟨r, k, c, h⟩)
    have hnoCnt : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q ≠ cntCell r.val ch.val :=
      fun r ch h => hnw (Or.inr (Or.inl ⟨r, ch, h⟩))
    have hnoGD : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q ≠ gemmDoneCell r.val ch.val :=
      fun r ch h => hnw (Or.inr (Or.inr (Or.inl ⟨r, ch, h⟩)))
    have hnwC : ¬ ScaledWritten P twoChunks q :=
      fun h => hnw (Or.inr (Or.inr (Or.inr h)))
    have hag := hi.cellAgreeOther q hnoCnt hnoGD hnoGemm
    rw [hag, hpostC.2.2 q hnwC]
    exact scaledConsInit_other hP twoChunks inp init hnoGD hnoGemm

/-! ### Section 6: Named concrete geometry corollaries -/

theorem unified2x2_2chunk_safe (persistent : Bool) (w : CellWrites)
    {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 2 Bool.true inp init) :
    Safe (unifiedScaledLaunch 2 (by decide) Bool.true persistent w) init :=
  unifiedScaled_safe 2 (by decide) Bool.true persistent w hv

theorem unified2x2_2chunk_can_complete (persistent : Bool) (w : CellWrites)
    {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 2 Bool.true inp init) :
    CanCompleteFromEveryPrefix (unifiedScaledLaunch 2 (by decide) Bool.true persistent w) init :=
  unifiedScaled_can_complete_from_every_prefix 2 (by decide) Bool.true persistent w hv

theorem unified2x2_2chunk_completes (persistent : Bool) (w : CellWrites)
    {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 2 Bool.true inp init) :
    Completes (unifiedScaledLaunch 2 (by decide) Bool.true persistent w) init :=
  unifiedScaled_completes 2 (by decide) Bool.true persistent w hv

theorem unified2x2_2chunk_implements_all (persistent : Bool) (w : CellWrites)
    {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 2 Bool.true inp init) :
    ImplementsAll (unifiedScaledLaunch 2 (by decide) Bool.true persistent w) init
      (fun f => unifiedScaledPost 2 Bool.true inp init f.mem) :=
  unifiedScaled_implements_all 2 (by decide) Bool.true persistent w hv

theorem unified32_1chunk_safe (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.false inp init) :
    Safe (unifiedScaledLaunch 32 (by decide) Bool.false persistent w) init :=
  unifiedScaled_safe 32 (by decide) Bool.false persistent w hv

theorem unified32_1chunk_can_complete (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.false inp init) :
    CanCompleteFromEveryPrefix (unifiedScaledLaunch 32 (by decide) Bool.false persistent w) init :=
  unifiedScaled_can_complete_from_every_prefix 32 (by decide) Bool.false persistent w hv

theorem unified32_1chunk_completes (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.false inp init) :
    Completes (unifiedScaledLaunch 32 (by decide) Bool.false persistent w) init :=
  unifiedScaled_completes 32 (by decide) Bool.false persistent w hv

theorem unified32_1chunk_implements_all (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.false inp init) :
    ImplementsAll (unifiedScaledLaunch 32 (by decide) Bool.false persistent w) init
      (fun f => unifiedScaledPost 32 Bool.false inp init f.mem) :=
  unifiedScaled_implements_all 32 (by decide) Bool.false persistent w hv

theorem unified32_2chunk_safe (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    Safe (unifiedScaledLaunch 32 (by decide) Bool.true persistent w) init :=
  unifiedScaled_safe 32 (by decide) Bool.true persistent w hv

theorem unified32_2chunk_can_complete (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    CanCompleteFromEveryPrefix (unifiedScaledLaunch 32 (by decide) Bool.true persistent w) init :=
  unifiedScaled_can_complete_from_every_prefix 32 (by decide) Bool.true persistent w hv

theorem unified32_2chunk_completes (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    Completes (unifiedScaledLaunch 32 (by decide) Bool.true persistent w) init :=
  unifiedScaled_completes 32 (by decide) Bool.true persistent w hv

theorem unified32_2chunk_implements_all (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    ImplementsAll (unifiedScaledLaunch 32 (by decide) Bool.true persistent w) init
      (fun f => unifiedScaledPost 32 Bool.true inp init f.mem) :=
  unifiedScaled_implements_all 32 (by decide) Bool.true persistent w hv

#axiomsClean unifiedScaled_drf
#axiomsClean unifiedScaled_no_fault
#axiomsClean unifiedScaled_safe
#axiomsClean unifiedScaled_can_complete_from_every_prefix
#axiomsClean unifiedScaled_completes
#axiomsClean unifiedScaled_implements_all
#axiomsClean unified2x2_2chunk_safe
#axiomsClean unified2x2_2chunk_implements_all
#axiomsClean unified32_1chunk_safe
#axiomsClean unified32_1chunk_implements_all
#axiomsClean unified32_2chunk_safe
#axiomsClean unified32_2chunk_implements_all
#print_trust_assumptions unifiedScaled_drf
#print_trust_assumptions unifiedScaled_no_fault
#print_trust_assumptions unifiedScaled_safe
#print_trust_assumptions unifiedScaled_can_complete_from_every_prefix
#print_trust_assumptions unifiedScaled_completes
#print_trust_assumptions unifiedScaled_implements_all

end
end VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
