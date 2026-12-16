import bench.dist.tutorials.T05.Proofs.SymbolicLaunch

/-! #1810. The reachable lane states and all-schedules safety of accesses.
The phase counter names exactly the lanes in this CTA. -/
namespace VeriTile.Bench.T05.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0 Quiet quiet_free)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)
open VeriTile.Bench.T05.BarrierSpec (BarrierGroup preAgent laneAgent preEmission entryEmission
  postEmission cursorCuts)
open private laneArgs from bench.dist.tutorials.T05.Client
open private prepareLocal blockAgree_empty_of_sameLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private stmtWriteFreeBool ofStmts_writes_empty_of_bool noopSeg noopSeg_footprintSound
  deadSeg_footprintSound laneAgent_inj groupEntries blockAgree_trans prepare_agree fireGroup_frame
  cursorCuts_fuel_eq
  from bench.dist.tutorials.T05.Proofs.BarrierSpec
open private k11BarrierProgram
  from bench.dist.tutorials.T05.Proofs.SymbolicLaunch

theorem k11BarrierLaunch_localNext (threads : Nat) (n : Nat) (w : CellWrites) :
    ∀ a, ((k11BarrierLaunch threads n w).program a).NextLocal := by
  intro a pc σ τ _ hlocal
  dsimp only [k11BarrierLaunch, k11BarrierProgram] at hlocal ⊢
  cases a with
  | rank r => rfl
  | group c g => rfl
  | cta c =>
    rcases c with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [dif_pos h]
    · simp only [dif_neg h]
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases g with
    | succ g => rfl
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < threads
      · simp only [dif_pos h] at hlocal ⊢
        cases pc with
        | pre _ | laneEntry _ _ | done _ => rfl
        | laneCursor r' t' cur hreach =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [heq, and_self, ↓reduceIte, ↓reduceDIte] at hlocal ⊢
            have hreach' : K11CursorReachable threads n r t cur := by
              rw [← heq.1, ← heq.2]; exact hreach
            have hcongr :
                (agentProgramLocal (sourceArgs threads n r t)).next cur σ =
                  (agentProgramLocal (sourceArgs threads n r t)).next cur τ :=
              agentProgramLocal_next_congr_of_readFree
                (sourceArgs_byteRangeRespects threads n r t) hreach'.readFree
                (by simpa [sourceArgs, laneArgs, h.2.1] using hlocal)
            split
            · rename_i h1 t1 k1 hn1
              split
              · rename_i h2 t2 k2 hn2
                rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                obtain ⟨rfl, rfl, rfl⟩ := hn1
                rfl
              · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
            · rename_i hn1
              split
              · rename_i h2 t2 k2 hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
              · rfl
          · simp only [dif_neg heq]
      · simp only [dif_neg h]

theorem k11BarrierLaunch_footprints (threads : Nat) (n : Nat) (w : CellWrites) :
    ∀ a pc, (((k11BarrierLaunch threads n w).program a).segment pc).FootprintSound := by
  intro a pc
  dsimp only [k11BarrierLaunch, k11BarrierProgram]
  cases a with
  | rank r => exact deadSeg_footprintSound _
  | group c g => exact deadSeg_footprintSound _
  | cta c =>
    rcases c with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [dif_pos h]; exact noopSeg_footprintSound _
    · simp only [dif_neg h]; exact deadSeg_footprintSound _
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases g with
    | succ g => exact deadSeg_footprintSound _
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < threads
      · simp only [dif_pos h]
        cases pc with
        | pre _ | laneEntry _ _ | done _ => exact noopSeg_footprintSound _
        | laneCursor r' t' cur hreach =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [heq, and_self, ↓reduceIte]
            have hreach' : K11CursorReachable threads n r t cur := by
              rw [← heq.1, ← heq.2]; exact hreach
            exact agentProgramLocal_segment_footprintSound_of_readFree
              (c := ⟨r, [0]⟩) rfl (sourceArgs_byteRangeRespects threads n r t) hreach'.readFree
          · simp only [heq, ↓reduceIte]; exact noopSeg_footprintSound _
      · simp only [dif_neg h]; exact deadSeg_footprintSound _

theorem k11BarrierLaunch_pidLength (threads : Nat) (n : Nat) (w : CellWrites) :
    ∀ a c, ((k11BarrierLaunch threads n w).start a).isSome → a.cta? = some c →
      c.pid.length = (k11BarrierLaunch threads n w).gridRank c.rank := by
  intro a c hs hc
  dsimp only [k11BarrierLaunch] at hs ⊢
  cases a with
  | rank _ | group _ _ => cases hs
  | cta c' =>
    rcases c' with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [Agent.cta?, Option.some.injEq] at hc
      subst hc; simp [h.2]
    · simp only [dif_neg h] at hs; cases hs
  | thread c' g t =>
    rcases c' with ⟨r, pid⟩
    cases g with
    | succ _ => cases hs
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < threads
      · simp only [Agent.cta?, Option.some.injEq] at hc
        subst hc; simp [h.2.1]
      · simp only [dif_neg h] at hs; cases hs

theorem k11BarrierLaunch_groups (threads : Nat) (n : Nat) (w : CellWrites) :
    ∀ a pc s h t k, ((k11BarrierLaunch threads n w).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s hd tl k hnext
  dsimp only [k11BarrierLaunch, k11BarrierProgram] at hnext
  cases a with
  | rank _ | group _ _ => cases hnext
  | cta c =>
    rcases c with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [dif_pos h] at hnext
      cases pc with
      | pre r' =>
        by_cases heq : r'.val = r
        · simp only [heq, ↓reduceIte, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, -⟩ := hnext
          refine ⟨.inl rfl, fun x hx => ?_⟩
          simp only [List.mem_singleton] at hx; subst hx
          simp [preEmission, give, preAgent, Stream.host, h.2, Agent.within, Agent.cta?]
        · simp only [heq, ↓reduceIte] at hnext; cases hnext
      | laneEntry _ _ | laneCursor _ _ _ _ | done _ => cases hnext
    · simp only [dif_neg h] at hnext; cases hnext
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases g with
    | succ _ => cases hnext
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < threads
      · simp only [dif_pos h] at hnext
        cases pc with
        | pre _ | done _ => cases hnext
        | laneEntry r' t' =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [heq, and_self, ↓reduceIte, Next.emitGroup.injEq] at hnext
            obtain ⟨rfl, rfl, -⟩ := hnext
            refine ⟨.inl rfl, fun x hx => ?_⟩
            simp only [List.mem_singleton] at hx; subst hx
            simp [entryEmission, take, laneAgent, Stream.lane, h.2.1, Agent.within]
          · simp only [heq, ↓reduceIte] at hnext; cases hnext
        | laneCursor r' t' cur hreach =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [dif_pos heq] at hnext
            have hreach' : K11CursorReachable threads n r t cur := by
              rw [← heq.1, ← heq.2]; exact hreach
            split at hnext
            · rename_i h' t' k' hn
              cases hnext
              obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup hreach'.validWork hn
              refine ⟨hcas, fun x hx => ?_⟩
              have hw := hwithin x hx
              simpa [sourceArgs, laneArgs, h.2.1] using hw
            · cases hnext
              refine ⟨.inl rfl, fun x hx => ?_⟩
              simp only [List.mem_singleton] at hx; subst hx
              simp [postEmission, give, laneAgent, Stream.lane, h.2.1, Agent.within]
          · simp only [dif_neg heq] at hnext; cases hnext
      · simp only [dif_neg h] at hnext; cases hnext

/-- Cursor resumption invariant for lane `(r, t)` at offset `k` within `k11ExpectedGroups threads n r t`. -/
private def CursorResumes (threads : Nat) (n : Nat) (r : Fin n) (t : Fin threads) (k : Nat)
    (σ : DistState) (pc : Cursor) : Prop :=
  ∃ s₀ fuel, BlockAgree ∅ s₀ (σ.view (laneAgent r.val t.val)) ∧
    cursorCuts (sourceArgs threads n r.val t.val) pc s₀ fuel =
      some ((k11ExpectedGroups threads n r.val t.val).drop k)

private def PreInv (threads : Nat) (n : Nat) (r : Fin n) (c : Config (K11BarrierState threads n)) : Prop :=
  ∃ j ≤ 1,
    c.trace.filter (fun y => decide (y.1 = preAgent r.val)) =
      groupEntries ([(preEmission r.val, [])].take j) ∧
    match c.pc (preAgent r.val) with
    | none => j = 1
    | some (.ready (.pre r')) => r' = r ∧ j = 0
    | some (.ready (.done a)) => a = preAgent r.val ∧ j = 1
    | some (.waiting h tl k) =>
        j = 0 ∧ h = preEmission r.val ∧ tl = [] ∧ ∀ vs, k vs = .done (preAgent r.val)
    | _ => False

private def LaneInv (threads : Nat) (n : Nat) (r : Fin n) (t : Fin threads) (c : Config (K11BarrierState threads n)) : Prop :=
  let L := laneFullGroups threads n r.val t.val
  ∃ j ≤ L.length,
    c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) = groupEntries (L.take j) ∧
    match c.pc (laneAgent r.val t.val) with
    | none => j = L.length
    | some (.ready (.laneEntry r' t')) => r' = r ∧ t' = t ∧ j = 0
    | some (.ready (.laneCursor r' t' pc _)) =>
        r' = r ∧ t' = t ∧ 1 ≤ j ∧ j < L.length ∧ CursorResumes threads n r t (j - 1) c.mem pc
    | some (.ready (.done a)) => a = laneAgent r.val t.val ∧ j = L.length
    | some (.waiting h tl k) =>
        L[j]? = some (h, tl) ∧
        (j = 0 → ∀ vs, k vs = .laneCursor r t (barrierAt "flag" r.val r.val n).start .start) ∧
        (1 ≤ j → j + 1 < L.length → ∀ vs : List (Option MemCell), vs.length = tl.length + 1 →
          ∃ pc hreach, k vs = .laneCursor r t pc hreach ∧ CursorResumes threads n r t j c.mem pc) ∧
        (j + 1 = L.length → ∀ vs, k vs = .done (laneAgent r.val t.val))
    | _ => False

/-- Complete inductive invariant on every reachable configuration of `k11BarrierLaunch threads n w`. -/
structure K11BarrierInv (threads : Nat) (n : Nat) (c : Config (K11BarrierState threads n)) : Prop where
  pending : c.pending = []
  live : ∀ a, (c.pc a).isSome →
    (∃ r : Fin n, a = preAgent r.val) ∨ (∃ (r : Fin n) (t : Fin threads), a = laneAgent r.val t.val)
  histOwn : ∀ x ∈ c.history,
    (∀ a, x.program? = some a → x.owner = a) ∧
    (∀ a rd wr, x = .segment a rd wr → rd = ∅ ∧ wr = ∅) ∧
    (∀ a e, x = .issued a e → e.data = .noValue)
  histActor : ∀ x ∈ c.history,
    (∃ r : Fin n, x.program? = some (preAgent r.val)) ∨
    (∃ (r : Fin n) (t : Fin threads), x.program? = some (laneAgent r.val t.val))
  noInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  preInv : ∀ r : Fin n, PreInv threads n r c
  laneInv : ∀ (r : Fin n) (t : Fin threads), LaneInv threads n r t c

private theorem k11BarrierInv_quiet (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) : Quiet c.history := by
  intro ae hae t he
  obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
  exact inv.noInit o ho ae.1 t (by rwa [← he])

private theorem laneGroup_emission (threads : Nat) {n : Nat} {r : Fin n} {t : Fin threads} {g : BarrierGroup}
    (hg : g ∈ laneFullGroups threads n r.val t.val) :
    ∀ x ∈ g.1 :: g.2, x.actor = laneAgent r.val t.val ∧ x.data = .noValue ∧ ∀ tf, x.event ≠ .initiate tf := by
  intro x hx
  unfold laneFullGroups k11ExpectedGroups at hg
  by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
    List.mem_cons, List.not_mem_nil, or_false] at hg
  all_goals rcases hg with rfl | rfl | rfl | rfl | hg
  all_goals try (rcases hg with rfl | rfl)
  all_goals simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  all_goals rcases hx with rfl | rfl
  all_goals simp [entryEmission, postEmission, take, give, w0, s1, w1, s0,
    VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane]

private theorem preInv_frame (threads : Nat) {n : Nat} {r : Fin n} {c c' : Config (K11BarrierState threads n)}
    (inv : PreInv threads n r c)
    (hpc : c'.pc (preAgent r.val) = c.pc (preAgent r.val))
    (htr : c'.trace.filter (fun y => decide (y.1 = preAgent r.val)) =
      c.trace.filter (fun y => decide (y.1 = preAgent r.val))) :
    PreInv threads n r c' := by
  obtain ⟨j, hj, htr0, hst⟩ := inv
  exact ⟨j, hj, htr.trans htr0, by rwa [hpc]⟩

private theorem laneInv_frame (threads : Nat) {n : Nat} {r : Fin n} {t : Fin threads}
    {c c' : Config (K11BarrierState threads n)}
    (inv : LaneInv threads n r t c)
    (hpc : c'.pc (laneAgent r.val t.val) = c.pc (laneAgent r.val t.val))
    (htr : c'.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
      c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)))
    (agree : BlockAgree ∅ (c.mem.view (laneAgent r.val t.val)) (c'.mem.view (laneAgent r.val t.val))) :
    LaneInv threads n r t c' := by
  obtain ⟨j, hj, htr0, hst⟩ := inv
  have fr : ∀ {k pc}, CursorResumes threads n r t k c.mem pc → CursorResumes threads n r t k c'.mem pc :=
    fun ⟨s₀, fuel, ag, hc⟩ => ⟨s₀, fuel, blockAgree_trans ag agree, hc⟩
  refine ⟨j, hj, htr.trans htr0, ?_⟩
  rw [hpc]
  revert hst
  cases c.pc (laneAgent r.val t.val) with
  | none => exact id
  | some cur =>
    cases cur with
    | ready st =>
      cases st with
      | pre _ | laneEntry _ _ | done _ => exact id
      | laneCursor r' t' pc hreach =>
        exact fun ⟨h1, h2, h3, h4, hr⟩ => ⟨h1, h2, h3, h4, fr hr⟩
    | waiting h tl k =>
      exact fun ⟨hget, h0, hmid, hlast⟩ =>
        ⟨hget, h0, fun h1 h2 vs hl => by
          obtain ⟨pc, hr, hk, hres⟩ := hmid h1 h2 vs hl
          exact ⟨pc, hr, hk, fr hres⟩, hlast⟩

private theorem k11ExpectedGroups_length (threads : Nat) (n r t : Nat) :
    (k11ExpectedGroups threads n r t).length = if t < n then 4 else 2 := by
  unfold k11ExpectedGroups; split <;> rfl

private theorem laneFullGroups_length (threads : Nat) (n r t : Nat) :
    (laneFullGroups threads n r t).length = (k11ExpectedGroups threads n r t).length + 2 := by
  simp [laneFullGroups]

private theorem laneFullGroups_getElem_zero (threads : Nat) (n r t : Nat) :
    (laneFullGroups threads n r t)[0]? = some (entryEmission r t, []) := by
  simp [laneFullGroups]

private theorem laneFullGroups_getElem_mid (threads : Nat) (n r t j : Nat)
    (h1 : 1 ≤ j) (h2 : j < (k11ExpectedGroups threads n r t).length + 1) :
    (laneFullGroups threads n r t)[j]? = (k11ExpectedGroups threads n r t)[j - 1]? := by
  cases j with
  | zero => omega
  | succ k =>
    have hk : k < (k11ExpectedGroups threads n r t).length := by omega
    simp [laneFullGroups, List.getElem?_append_left hk]

private theorem laneFullGroups_getElem_last (threads : Nat) (n r t : Nat) :
    (laneFullGroups threads n r t)[(k11ExpectedGroups threads n r t).length + 1]? = some (postEmission r t, []) := by
  simp [laneFullGroups]

private theorem k11BarrierInv_initial (threads : Nat) (n : Nat) (w : CellWrites) (σ : DistState) :
    K11BarrierInv threads n ((k11BarrierLaunch threads n w).initial σ) where
  pending := rfl
  live a ha := by
    dsimp only [Launch.initial, k11BarrierLaunch] at ha
    cases a with
    | rank _ | group _ _ => cases ha
    | cta c =>
      rcases c with ⟨r, pid⟩
      by_cases h : r < n ∧ pid = [1]
      · exact .inl ⟨⟨r, h.1⟩, by simp [preAgent, Stream.host, h.2]⟩
      · simp only [dif_neg h] at ha; cases ha
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases g with
      | succ _ => cases ha
      | zero =>
        by_cases h : r < n ∧ pid = [0] ∧ t < threads
        · exact .inr ⟨⟨r, h.1⟩, ⟨t, h.2.2⟩, by simp [laneAgent, Stream.lane, h.2.1]⟩
        · simp only [dif_neg h] at ha; cases ha
  histOwn _ hx := nomatch hx
  histActor _ hx := nomatch hx
  noInit _ hx := nomatch hx
  preInv r := by
    refine ⟨0, by omega, by simp [Launch.initial, Machine.trace, groupEntries], ?_⟩
    simp [Launch.initial, k11BarrierLaunch, preAgent, Stream.host, r.isLt]
  laneInv r t := by
    refine ⟨0, by omega, by simp [Launch.initial, Machine.trace, groupEntries], ?_⟩
    simp [Launch.initial, k11BarrierLaunch, laneAgent, Stream.lane, r.isLt, t.isLt]

private theorem k11BarrierProgram_laneCursor_next_finish (threads : Nat) {n : Nat} {w : CellWrites}
    {r : Fin n} {t : Fin threads} {cur : Cursor} {hreach : K11CursorReachable threads n r.val t.val cur}
    {σ : DistState}
    (hfin : (agentProgramLocal (sourceArgs threads n r.val t.val)).next cur σ = .finish) :
    ((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).next (.laneCursor r t cur hreach) σ =
      .emitGroup (postEmission r.val t.val) [] (fun _ => .done (laneAgent r.val t.val)) := by
  simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt,
    and_self, ↓reduceDIte]
  split
  · rename_i hd tl k hn; rw [hfin] at hn; cases hn
  · rfl

private theorem k11BarrierProgram_laneCursor_next_emit (threads : Nat) {n : Nat} {w : CellWrites}
    {r : Fin n} {t : Fin threads} {cur : Cursor} {hreach : K11CursorReachable threads n r.val t.val cur}
    {σ : DistState} {hd : Emission} {tl : List Emission} {k : List (Option MemCell) → Cursor}
    (hemit : (agentProgramLocal (sourceArgs threads n r.val t.val)).next cur σ = .emitGroup hd tl k) :
    ∃ k', ((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).next (.laneCursor r t cur hreach) σ =
      .emitGroup hd tl k' ∧
      ∀ vs (hl : vs.length = tl.length + 1),
        k' vs = .laneCursor r t (k vs) (.step hreach hemit hl) := by
  simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt,
    and_self, ↓reduceDIte]
  split
  · rename_i hd' tl' k' hn
    rw [hemit, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨_, rfl, fun vs hl => by simp [hl]⟩
  · rename_i hn; rw [hemit] at hn; cases hn

private theorem k11BarrierInv_step (threads : Nat) {n : Nat} {w : CellWrites}
    {c c' : Config (K11BarrierState threads n)} {ch : Choice}
    (inv : K11BarrierInv threads n c) (mv : step (k11BarrierLaunch threads n w) c ch c') :
    K11BarrierInv threads n c' := by
  cases mv with
  | @segment a st seg mem atPC code owner _ success =>
    have liveA := inv.live a (by simp [atPC])
    have segFootEmpty : seg.reads c.mem = ∅ ∧ seg.writes c.mem = ∅ := by
      rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
      · have hseg : seg = noopSeg (preAgent r₀.val) := by
          rw [code]; simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r₀.isLt]
        rw [hseg]; exact ⟨rfl, rfl⟩
      · obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.laneInv r₀ t₀
        rw [atPC] at hpc₀
        cases st with
        | pre _ => exact False.elim hpc₀
        | laneEntry _ _ | done _ =>
          have hseg : seg = noopSeg (laneAgent r₀.val t₀.val) := by
            rw [code]; simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r₀.isLt, t₀.isLt]
          rw [hseg]; exact ⟨rfl, rfl⟩
        | laneCursor r' t' cur hreach =>
          obtain ⟨rfl, rfl, h1, h2, s₀, fuel, agree, cuts⟩ := hpc₀
          have hprep_s0 : ∃ prep, cur.prepare (sourceArgs threads n r'.val t'.val) s₀ = some prep ∧
              prep.evaluated.code.all stmtWriteFreeBool = Bool.true := by
            cases fuel with
            | zero =>
              unfold cursorCuts at cuts
              obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
              obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
              exact ⟨prep, hp, by simpa [guard] using hwf⟩
            | succ f =>
              unfold cursorCuts at cuts
              obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
              obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
              exact ⟨prep, hp, by simpa [guard] using hwf⟩
          obtain ⟨prep, hprep, hwf⟩ := hprep_s0
          obtain ⟨prep', hprep', _, hcode, _, _⟩ :=
            prepare_agree (sourceArgs_byteRangeRespects threads n r'.val t'.val) hreach.readFree agree hprep
          have hent : enterDist (sourceArgs threads n r'.val t'.val) cur c.mem = some c.mem := by
            simp [enterDist, hreach.readFree.1]
          have hseg : seg = (agentProgramLocal (sourceArgs threads n r'.val t'.val)).segment cur := by
            rw [code]
            simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt, t'.isLt]
          rw [hseg]
          unfold agentProgramLocal; dsimp only
          have hpl : prepareLocal (sourceArgs threads n r'.val t'.val) cur c.mem = some prep' := hprep'
          rw [hpl, hent]
          dsimp only
          constructor
          · ext p
            have hrf := (Cursor.prepare_readFree hreach.readFree hprep').1
              (c.mem.view (sourceArgs threads n r'.val t'.val).agent)
            simp [Segment.ofStmts, hrf]
          · exact ofStmts_writes_empty_of_bool _ (hcode ▸ hwf) c.mem
    have memAgreeLane : ∀ (r : Fin n) (t : Fin threads), laneAgent r.val t.val ≠ a →
        BlockAgree ∅ (c.mem.view (laneAgent r.val t.val)) (mem.view (laneAgent r.val t.val)) := by
      intro r t hne
      obtain ⟨-, confined⟩ := (k11BarrierLaunch_footprints threads n w a st).confined c.mem mem (code ▸ success)
      apply blockAgree_empty_of_sameLocal
      apply confined (laneAgent r.val t.val)
      · rw [← code, owner]
        rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
        · simp [laneAgent, preAgent, Stream.lane, Stream.host, Agent.within, Agent.cta?]
        · simpa [laneAgent, Stream.lane, Agent.within] using hne
      · rw [← code, owner]
        rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
        · simp [laneAgent, preAgent, Stream.lane, Stream.host, Agent.within]
        · simpa [laneAgent, Stream.lane, Agent.within] using Ne.symm hne
    refine ⟨inv.pending, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxa : x = a
      · exact hxa ▸ liveA
      · exact inv.live x (by simpa [Function.update_of_ne hxa] using hx)
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histOwn x hx
      · simp only [List.mem_singleton] at hx; subst hx
        exact ⟨fun b hb => by simp [Occurrence.program?] at hb; exact hb,
          fun b rd wr h => by cases h; exact segFootEmpty,
          fun _ _ h => by cases h⟩
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histActor x hx
      · simp only [List.mem_singleton] at hx; subst hx
        simpa [Occurrence.program?] using liveA
    · intro x hx b tf
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.noInit x hx b tf
      · simp only [List.mem_singleton] at hx; subst hx
        simp [Occurrence.event?]
    · intro r
      by_cases hsame : preAgent r.val = a
      · subst hsame
        obtain ⟨j, hj, htr, hpc⟩ := inv.preInv r
        rw [atPC] at hpc
        refine ⟨j, hj, by simpa [Machine.trace, Occurrence.event?] using htr, ?_⟩
        simp only [Function.update_self]
        cases st with
        | pre r' =>
          obtain ⟨rfl, rfl⟩ := hpc
          simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r'.isLt, Next.cursor]
        | done b =>
          obtain ⟨rfl, rfl⟩ := hpc
          simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt, Next.cursor]
        | laneEntry _ _ | laneCursor _ _ _ _ => exact False.elim hpc
      · exact preInv_frame threads (inv.preInv r) (by simp [Function.update_of_ne hsame])
          (by simp [Machine.trace, Occurrence.event?])
    · intro r t
      by_cases hsame : laneAgent r.val t.val = a
      · subst hsame
        obtain ⟨j, hj, htr, hpc⟩ := inv.laneInv r t
        rw [atPC] at hpc
        refine ⟨j, hj, by simpa [Machine.trace, Occurrence.event?] using htr, ?_⟩
        simp only [Function.update_self]
        cases st with
        | pre _ => exact False.elim hpc
        | laneEntry r' t' =>
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt, t'.isLt,
            and_self, ↓reduceDIte, ↓reduceIte, Next.cursor]
          refine ⟨laneFullGroups_getElem_zero threads n r'.val t'.val, fun _ _ => trivial, fun h1 => by omega,
            fun hlast => by simp only [laneFullGroups_length threads, k11ExpectedGroups_length threads] at hlast; split at hlast <;> omega⟩
        | done b =>
          obtain ⟨rfl, hjlen⟩ := hpc
          simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt,
            Next.cursor, hjlen]
        | laneCursor r' t' cur hreach =>
          obtain ⟨rfl, rfl, h1, h2, s₀, fuel, agree, cuts⟩ := hpc
          have hfuel := cursorCuts_fuel_eq cuts
          cases fuel with
          | zero =>
            unfold cursorCuts at cuts
            obtain ⟨prep, hprep, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, _, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, hnone, -⟩ := Option.bind_eq_some_iff.mp cuts
            have hnone' : prep.next = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone)
            obtain ⟨prep', hprep', hn, _, _, _⟩ :=
              prepare_agree (sourceArgs_byteRangeRespects threads n r'.val t'.val) hreach.readFree agree hprep
            have hfin : (agentProgramLocal (sourceArgs threads n r'.val t'.val)).next cur c.mem = .finish := by
              unfold agentProgramLocal; dsimp only
              have hpl : prepareLocal (sourceArgs threads n r'.val t'.val) cur c.mem = some prep' := hprep'
              rw [hpl, Option.bind_some, hn, hnone']
            have hjlast : j = (k11ExpectedGroups threads n r'.val t'.val).length + 1 := by
              simp only [List.length_drop] at hfuel
              have := laneFullGroups_length threads n r'.val t'.val
              omega
            rw [k11BarrierProgram_laneCursor_next_finish threads hfin]
            simp only [Next.cursor]
            refine ⟨by rw [hjlast]; exact laneFullGroups_getElem_last threads n r'.val t'.val,
              fun h0 => by omega, fun _ hlt => by rw [laneFullGroups_length threads] at hlt; omega,
              fun _ _ => trivial⟩
          | succ fuel =>
            unfold cursorCuts at cuts
            obtain ⟨prep, hprep, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, _, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨⟨group, rest⟩, hnext, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, hread, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨tail, htail, hret⟩ := Option.bind_eq_some_iff.mp cuts
            have hdrop : (k11ExpectedGroups threads n r'.val t'.val).drop (j - 1) =
                (group.head.emission (sourceArgs threads n r'.val t'.val).agent,
                 group.tail.map (·.emission (sourceArgs threads n r'.val t'.val).agent)) :: tail :=
              (Option.some.inj hret).symm
            have hrl : group.readLane = none :=
              Option.isNone_iff_eq_none.mp (by simpa [guard] using hread)
            obtain ⟨prep', hprep', hn, hcode, agree', enter⟩ :=
              prepare_agree (sourceArgs_byteRangeRespects threads n r'.val t'.val) hreach.readFree agree hprep
            have hemit : (agentProgramLocal (sourceArgs threads n r'.val t'.val)).next cur c.mem =
                .emitGroup (group.head.emission (sourceArgs threads n r'.val t'.val).agent)
                  (group.tail.map (·.emission (sourceArgs threads n r'.val t'.val).agent))
                  (rest.resume group) := by
              unfold agentProgramLocal; dsimp only
              have hpl : prepareLocal (sourceArgs threads n r'.val t'.val) cur c.mem = some prep' := hprep'
              rw [hpl, Option.bind_some, hn, hnext]
            have hmem : mem.view (laneAgent r'.val t'.val) = prep'.evaluated.state := by
              rw [code] at success
              simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt,
                t'.isLt, and_self, ↓reduceDIte, ↓reduceIte] at success
              have runs := Cursor.prepare_code_runs hprep' enter
              have hent : enterDist (sourceArgs threads n r'.val t'.val) cur c.mem = some c.mem := by
                simp [enterDist, hreach.readFree.1]
              unfold agentProgramLocal at success; dsimp only at success
              have hpl : prepareLocal (sourceArgs threads n r'.val t'.val) cur c.mem = some prep' := hprep'
              rw [hpl, hent] at success
              change (stepStmts prep'.evaluated.code (c.mem.view (laneAgent r'.val t'.val))).map
                (c.mem.setView (laneAgent r'.val t'.val)) = some mem at success
              rw [runs, Option.map_some, Option.some.injEq] at success
              rw [← success]
              exact DistState.view_setView_after_stepStmts (c := ⟨r'.val, [0]⟩) rfl c.mem _ runs
            have hjmid : j < (k11ExpectedGroups threads n r'.val t'.val).length + 1 := by
              simp only [List.length_drop] at hfuel; omega
            have hget : (laneFullGroups threads n r'.val t'.val)[j]? =
                some (group.head.emission (sourceArgs threads n r'.val t'.val).agent,
                      group.tail.map (·.emission (sourceArgs threads n r'.val t'.val).agent)) := by
              rw [laneFullGroups_getElem_mid threads n r'.val t'.val j h1 hjmid, ← List.head?_drop, hdrop]
              rfl
            obtain ⟨k', hk', hcont⟩ := k11BarrierProgram_laneCursor_next_emit threads (w := w) (hreach := hreach) hemit
            rw [hk']
            simp only [Next.cursor]
            refine ⟨hget, fun h0 => by omega, fun _ _ vs hl => ?_,
              fun hlast => by rw [laneFullGroups_length threads] at hlast; omega⟩
            have hl' : vs.length = (group.tail.map (·.emission (sourceArgs threads n r'.val t'.val).agent)).length + 1 := hl
            refine ⟨rest.resume group vs, .step hreach hemit hl', hcont vs hl', ?_⟩
            refine ⟨prep.evaluated.state, fuel, hmem ▸ agree', ?_⟩
            rw [show rest.resume group vs = rest by simp [Cursor.resume, hrl], htail]
            have hdrop_succ : (k11ExpectedGroups threads n r'.val t'.val).drop j = tail := by
              have h := congrArg List.tail hdrop
              simpa [show j - 1 + 1 = j by omega] using h
            rw [hdrop_succ]
      · exact laneInv_frame threads (inv.laneInv r t) (by simp [Function.update_of_ne hsame])
          (by simp [Machine.trace, Occurrence.event?]) (memAgreeLane r t hsame)
  | @fire a h tl k final vals atPC _ events =>
    have liveA := inv.live a (by simp [atPC])
    have hemis : ∀ x ∈ h :: tl, x.actor = a ∧ x.data = .noValue ∧ ∀ tf, x.event ≠ .initiate tf := by
      rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
      · obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.preInv r₀
        rw [atPC] at hpc₀
        obtain ⟨rfl, rfl, rfl, _⟩ := hpc₀
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        exact ⟨rfl, rfl, by simp [preEmission, give]⟩
      · obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.laneInv r₀ t₀
        rw [atPC] at hpc₀
        exact laneGroup_emission threads (List.mem_of_getElem? hpc₀.1)
    obtain ⟨hh, hp, agree, hl⟩ := fireGroup_frame events (fun x hx => (hemis x hx).2.2)
    have htrace : final.trace = c.trace ++ (h :: tl).map fun x => (x.actor, x.event) := by
      simp [Machine.trace, hh, List.filterMap_map, Occurrence.event?]
    have hnewActor : ∀ y ∈ (h :: tl).map (fun x => (x.actor, x.event)), y.1 = a := by
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
      exact (hemis x hx).1
    refine ⟨hp.trans inv.pending, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxa : x = a
      · exact hxa ▸ liveA
      · exact inv.live x (by simpa [Function.update_of_ne hxa] using hx)
    · intro x hx
      change x ∈ final.history at hx
      rw [hh, List.mem_append] at hx
      rcases hx with hx | hx
      · exact inv.histOwn x hx
      · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
        exact ⟨fun b hb => by
            simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb
            exact (hemis e he).1,
          fun _ _ _ h => (by cases h),
          fun b e' h => by cases h; exact (hemis e he).2.1⟩
    · intro x hx
      change x ∈ final.history at hx
      rw [hh, List.mem_append] at hx
      rcases hx with hx | hx
      · exact inv.histActor x hx
      · obtain ⟨e, _, rfl⟩ := List.mem_map.mp hx
        simpa [Occurrence.program?] using liveA
    · intro x hx b tf
      change x ∈ final.history at hx
      rw [hh, List.mem_append] at hx
      rcases hx with hx | hx
      · exact inv.noInit x hx b tf
      · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
        intro heq
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heq
        exact (hemis e he).2.2 tf heq.2
    · intro r
      by_cases hsame : preAgent r.val = a
      · subst hsame
        obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.preInv r
        rw [atPC] at hpc₀
        obtain ⟨rfl, rfl, rfl, hk⟩ := hpc₀
        refine ⟨1, by omega, ?_, ?_⟩
        · change final.trace.filter _ = _
          rw [htrace, List.filter_append, htr₀,
            List.filter_eq_self.2 (fun y hy => decide_eq_true (hnewActor y hy))]
          simp [groupEntries]
        · simp [Function.update_self, hk]
      · refine preInv_frame threads (inv.preInv r) (by simp [Function.update_of_ne hsame]) ?_
        change final.trace.filter _ = _
        have hnone : ((h :: tl).map fun x => (x.actor, x.event)).filter
            (fun y => decide (y.1 = preAgent r.val)) = [] :=
          List.filter_eq_nil_iff.2 fun y hy hya =>
            hsame ((of_decide_eq_true hya).symm.trans (hnewActor y hy))
        rw [htrace, List.filter_append, hnone, List.append_nil]
    · intro r t
      by_cases hsame : laneAgent r.val t.val = a
      · subst hsame
        obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.laneInv r t
        rw [atPC] at hpc₀
        obtain ⟨hget, h0, hmid, hlast⟩ := hpc₀
        have hjlt : j₀ < (laneFullGroups threads n r.val t.val).length :=
          (List.getElem?_eq_some_iff.mp hget).1
        refine ⟨j₀ + 1, by omega, ?_, ?_⟩
        · change final.trace.filter _ = _
          rw [htrace, List.filter_append, htr₀,
            List.filter_eq_self.2 (fun y hy => decide_eq_true (hnewActor y hy)),
            List.take_add_one, hget]
          simp [groupEntries]
        · simp only [Function.update_self]
          by_cases hz : j₀ = 0
          · subst hz
            rw [h0 rfl]
            refine ⟨rfl, rfl, by omega, ?_, final.mem.view (laneAgent r.val t.val),
              if t.val < n then 4 else 2, BlockState.AgreeOn.refl _ _, ?_⟩
            · simp only [laneFullGroups_length threads, k11ExpectedGroups_length threads]; split <;> omega
            · simpa using k11Cuts_source threads n r t (final.mem.view (laneAgent r.val t.val))
          · by_cases hlt : j₀ + 1 < (laneFullGroups threads n r.val t.val).length
            · obtain ⟨pc, hreach, hk, s₀, fuel, ag, hc⟩ := hmid (by omega) hlt vals (by simpa using hl)
              rw [hk]
              exact ⟨rfl, rfl, by omega, hlt, s₀, fuel, blockAgree_trans ag (agree _), hc⟩
            · have hlast' : j₀ + 1 = (laneFullGroups threads n r.val t.val).length := by omega
              rw [hlast hlast']
              exact ⟨rfl, hlast'⟩
      · refine laneInv_frame threads (inv.laneInv r t) (by simp [Function.update_of_ne hsame]) ?_ (agree _)
        change final.trace.filter _ = _
        have hnone : ((h :: tl).map fun x => (x.actor, x.event)).filter
            (fun y => decide (y.1 = laneAgent r.val t.val)) = [] :=
          List.filter_eq_nil_iff.2 fun y hy hya =>
            hsame ((of_decide_eq_true hya).symm.trans (hnewActor y hy))
        rw [htrace, List.filter_append, hnone, List.append_nil]
  | @deliver pre post o =>
    rename_i outstanding _ _ _ _ _ _
    rw [inv.pending] at outstanding
    simp at outstanding

private theorem k11BarrierInv_run (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState} {sched f}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f) :
    K11BarrierInv threads n f := by
  have go : ∀ {c d : Config (K11BarrierState threads n)} {cs},
      Run (k11BarrierLaunch threads n w) c cs d → K11BarrierInv threads n c → K11BarrierInv threads n d := by
    intro c d cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k11BarrierInv_step threads inv first)
  exact go run (k11BarrierInv_initial threads n w s)

private theorem k11CtaRoster_nodup (threads : Nat) (r : Nat) : (k11CtaRoster threads r).Nodup := by
  unfold k11CtaRoster
  apply List.Nodup.map
  · intro a b h; exact (laneAgent_inj h).2
  · exact List.nodup_range

private theorem k11CtaRoster_mem (threads : Nat) {r : Nat} {t : Fin threads} :
    laneAgent r t.val ∈ k11CtaRoster threads r := by
  unfold k11CtaRoster
  exact List.mem_map.mpr ⟨t.val, List.mem_range.mpr t.isLt, rfl⟩

private theorem k11CtaRoster_length (threads : Nat) (r : Nat) : (k11CtaRoster threads r).length = threads := by
  simp [k11CtaRoster]

private theorem preTrace_discipline (threads : Nat) (n : Nat) (w : CellWrites) (r : Fin n) :
    RosterDiscipline (k11BarrierLaunch threads n w) (groupEntries [(preEmission r.val, [])]) := by
  intro pre x post hsplit c hbar
  have hx : x = (preAgent r.val, (preEmission r.val).event) := by
    have hm : x ∈ groupEntries [(preEmission r.val, [])] := by rw [hsplit]; simp
    simpa [groupEntries] using hm
  subst hx
  constructor
  · intro b hb hc
    simp [preEmission, give, Event.bump?] at hb
    subst hb; subst hc
    simp [Stream.streamCounter, Counter.IsBarrier] at hbar
  · intro cmp k m members hw _
    simp [preEmission, give] at hw

private theorem laneTrace_discipline (threads : Nat) (n : Nat) (w : CellWrites) (r : Fin n) (t : Fin threads) :
    RosterDiscipline (k11BarrierLaunch threads n w) (groupEntries (laneFullGroups threads n r.val t.val)) := by
  have hroster : (k11BarrierLaunch threads n w).roster (phase r.val) = some (k11CtaRoster threads r.val) := by
    simp [k11BarrierLaunch, phase, r.isLt]
  have hnodup := k11CtaRoster_nodup threads r.val
  have hmem : laneAgent r.val t.val ∈ k11CtaRoster threads r.val := k11CtaRoster_mem threads
  have hlen := k11CtaRoster_length threads r.val
  intro pre x post hsplit c hbar
  by_cases act : t.val < n
  · simp only [laneFullGroups, k11ExpectedGroups, act, ↓reduceIte, groupEntries,
      List.cons_append, List.nil_append, List.flatMap_cons, List.flatMap_nil,
      List.map_cons, List.map_nil, List.append_nil] at hsplit
    rcases pre with _ | ⟨a0, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [entryEmission, take, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [entryEmission, take] at hw; rcases hw with ⟨rfl, -⟩; simp [Stream.streamCounter, Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a1, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [w0, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [w0] at hw; rcases hw with ⟨rfl, -⟩; simp [Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a2, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [s1, Event.bump?] at hb; subst hb; subst hc; simp [Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [s1] at hw⟩
    rcases pre with _ | ⟨a3, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [w1, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [w1] at hw; rcases hw with ⟨rfl, -⟩; simp [Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a4, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [s0, Event.bump?] at hb; subst hb; subst hc; simp [Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [s0] at hw⟩
    rcases pre with _ | ⟨a5, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw _ => by simp at hw⟩
      simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
      exact ⟨k11CtaRoster threads r.val, .atomic .cta .release, hroster, hnodup, rfl, hmem, rfl,
        .inl (by simp [Trace.arrivals, entryEmission, take, w0, s1, w1, s0, Event.bump?, phase, Stream.streamCounter])⟩
    rcases pre with _ | ⟨a6, pre⟩
    · cases hsplit
      refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp k m members hw hr => ?_⟩
      simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
      rw [hroster, Option.some.injEq] at hr; subst hr
      refine ⟨hmem, rfl, ?_, ?_⟩
      · simp [Trace.arrivals, entryEmission, take, w0, s1, w1, s0, Event.bump?, phase, Stream.streamCounter]
      · simp [Trace.arrivals, entryEmission, take, w0, s1, w1, s0, Event.bump?, phase, Stream.streamCounter, hlen]
    rcases pre with _ | ⟨a7, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [postEmission, give, Event.bump?] at hb; subst hb; subst hc; simp [Stream.streamCounter, Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [postEmission, give] at hw⟩
    · simp at hsplit
  · simp only [laneFullGroups, k11ExpectedGroups, act, ↓reduceIte, groupEntries,
      List.cons_append, List.nil_append, List.flatMap_cons, List.flatMap_nil,
      List.map_cons, List.map_nil, List.append_nil] at hsplit
    rcases pre with _ | ⟨a0, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [entryEmission, take, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [entryEmission, take] at hw; rcases hw with ⟨rfl, -⟩; simp [Stream.streamCounter, Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a1, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw _ => by simp at hw⟩
      simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
      exact ⟨k11CtaRoster threads r.val, .atomic .cta .release, hroster, hnodup, rfl, hmem, rfl,
        .inl (by simp [Trace.arrivals, entryEmission, take, Event.bump?, phase, Stream.streamCounter])⟩
    rcases pre with _ | ⟨a2, pre⟩
    · cases hsplit
      refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp k m members hw hr => ?_⟩
      simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
      rw [hroster, Option.some.injEq] at hr; subst hr
      refine ⟨hmem, rfl, ?_, ?_⟩
      · simp [Trace.arrivals, entryEmission, take, Event.bump?, phase, Stream.streamCounter]
      · simp [Trace.arrivals, entryEmission, take, Event.bump?, phase, Stream.streamCounter, hlen]
    rcases pre with _ | ⟨a3, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [postEmission, give, Event.bump?] at hb; subst hb; subst hc; simp [Stream.streamCounter, Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [postEmission, give] at hw⟩
    · simp at hsplit

theorem k11BarrierLaunch_rosters (threads : Nat) (n : Nat) (w : CellWrites) :
    ∀ s sched f, Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f →
      RosterDiscipline (k11BarrierLaunch threads n w) f.trace := by
  intro s sched f run
  have inv := k11BarrierInv_run threads run
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases hpre : ∃ r : Fin n, x = preAgent r.val
  · obtain ⟨r, rfl⟩ := hpre
    obtain ⟨j, _, htr, -⟩ := inv.preInv r
    rw [htr]
    refine (preTrace_discipline threads n w r).of_prefix ⟨groupEntries ([(preEmission r.val, [])].drop j), ?_⟩
    rw [groupEntries, groupEntries, groupEntries, ← List.flatMap_append, List.take_append_drop]
  · by_cases hlane : ∃ (r : Fin n) (t : Fin threads), x = laneAgent r.val t.val
    · obtain ⟨r, t, rfl⟩ := hlane
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      rw [htr]
      refine (laneTrace_discipline threads n w r t).of_prefix ⟨groupEntries ((laneFullGroups threads n r.val t.val).drop j), ?_⟩
      rw [groupEntries, groupEntries, groupEntries, ← List.flatMap_append, List.take_append_drop]
    · rw [List.filter_eq_nil_iff.2 fun y hy hyx => ?_]
      · exact RosterDiscipline.of_quiet (by simp)
      · obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hy
        have hact := inv.histActor o ho
        have hown := (inv.histOwn o ho).1
        have hy1 : y.1 = o.owner := by
          cases o with
          | segment _ _ _ => simp [Occurrence.event?] at he
          | issued a e =>
            simp [Occurrence.event?] at he; rw [← he]; rfl
          | delivered a _ _ =>
            rcases hact with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
        rcases hact with ⟨r, hp⟩ | ⟨r, t, hp⟩
        · exact hpre ⟨r, (of_decide_eq_true hyx).symm.trans (hy1.trans (hown _ hp))⟩
        · exact hlane ⟨r, t, (of_decide_eq_true hyx).symm.trans (hy1.trans (hown _ hp))⟩

/-- **Unconditional `SoundLaunch` for the full source-cursor K11 launch**
for every rank count `n` and `CellWrites` `w` (all seven fields). -/
theorem k11BarrierLaunch_sound (threads : Nat) (n : Nat) (w : CellWrites) :
    SoundLaunch (k11BarrierLaunch threads n w) where
  localNext := k11BarrierLaunch_localNext threads n w
  footprints := k11BarrierLaunch_footprints threads n w
  pidLength := k11BarrierLaunch_pidLength threads n w
  groups := k11BarrierLaunch_groups threads n w
  nestedPath := fun s sched f run x hx y hy a px py => by
    have inv := k11BarrierInv_run threads run
    rw [(inv.histOwn x hx).1 a px, (inv.histOwn y hy).1 a py]
    exact .inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  uniqueThreadPath := fun s sched f run x hx y hy c g t ox oy a b px py => by
    have inv := k11BarrierInv_run threads run
    have ha := (inv.histOwn x hx).1 a px
    have hb := (inv.histOwn y hy).1 b py
    rw [← ha, ← hb, ox, oy]
  rosters := k11BarrierLaunch_rosters threads n w

/-- Every access in a reachable history of `k11BarrierLaunch threads n w` is either a
system-scoped atomic on a `"flag"` word or a GPU-scoped same-rank atomic on a stream word. -/
private theorem k11_access_atomic (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) {x : Occurrence} (hx : x ∈ c.history)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : x.access p k m) :
    (∃ o, m = .atomic .sys o ∧ p.region = "flag") ∨
    (∃ o, m = .atomic .gpu o ∧ p.region = "T05.stream.shadow" ∧ p.space = .global x.owner.rankOf) := by
  cases x with
  | segment a rd wr =>
    obtain ⟨rfl, rfl⟩ := (inv.histOwn _ hx).2.1 a rd wr rfl
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | delivered a _ _ =>
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    have hmemTr : (e.actor, e.event) ∈ c.trace :=
      List.mem_filterMap.mpr ⟨.issued a e, hx, rfl⟩
    have hown := (inv.histOwn _ hx).1 a rfl
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.preInv r
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent r.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hsub := List.take_subset j [(preEmission r.val, ([] : List Emission))]
      have hm : (e.actor, e.event) ∈ groupEntries [(preEmission r.val, ([] : List Emission))] := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, hsub hg, hxy⟩
      simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
        List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨hact, hev⟩ := hm
      change (k, p, m) ∈ e.event.accesses at hacc
      rw [hev] at hacc
      simp only [preEmission, give, Event.accesses, Bump.accesses, Stream.streamCounter,
        List.mem_singleton, Prod.mk.injEq] at hacc
      obtain ⟨-, rfl, rfl⟩ := hacc
      exact .inr ⟨.release, rfl, rfl,
        by simp [Occurrence.owner, hact, preEmission, give, preAgent, Stream.host, Stream.mark, Agent.rankOf]⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups threads n r.val t.val) := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
      change (k, p, m) ∈ e.event.accesses at hacc
      unfold laneFullGroups k11ExpectedGroups at hg
      by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hg
      all_goals rcases hg with rfl | rfl | rfl | rfl | hg
      all_goals try (rcases hg with rfl | rfl)
      all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
      all_goals (try rcases hxy with hxy | hxy)
      all_goals obtain ⟨hact, hev⟩ := hxy
      all_goals rw [hev] at hacc
      all_goals simp only [entryEmission, postEmission, take, give, w0, s1, w1, s0,
        Event.accesses, Bump.accesses, Stream.streamCounter, phase,
        List.mem_singleton, List.not_mem_nil, Prod.mk.injEq] at hacc
      all_goals first
        | (obtain ⟨-, rfl, rfl⟩ := hacc; exact .inl ⟨_, rfl, rfl⟩)
        | (obtain ⟨-, rfl, rfl⟩ := hacc; exact .inr ⟨_, rfl, rfl, by
            simp [Occurrence.owner, hact, entryEmission, postEmission, take, give,
              laneAgent, Stream.lane, Stream.mark, Agent.rankOf]⟩)

/-- **Data-race freedom (`DRF`)** for `k11BarrierLaunch threads n w` from any initial state `s`. -/
theorem k11BarrierLaunch_drf (threads : Nat) (n : Nat) (w : CellWrites) (s : DistState) :
    DRF (k11BarrierLaunch threads n w) s := by
  intro sched f run race
  obtain ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, hax, hay, _, hnotAtom, _⟩ := race
  have inv := k11BarrierInv_run threads run
  have h1 := k11_access_atomic threads inv (List.mem_of_getElem? hx) hax
  have h2 := k11_access_atomic threads inv (List.mem_of_getElem? hy) hay
  apply hnotAtom
  rcases h1 with ⟨o1, rfl, hreg1⟩ | ⟨o1, rfl, hreg1, hr1⟩
  · rcases h2 with ⟨o2, rfl, _⟩ | ⟨o2, rfl, hreg2, _⟩
    · exact ⟨trivial, trivial⟩
    · rw [hreg1] at hreg2; simp at hreg2
  · rcases h2 with ⟨o2, rfl, hreg2⟩ | ⟨o2, rfl, _, hr2⟩
    · rw [hreg1] at hreg2; simp at hreg2
    · have hrank : x.owner.rankOf = y.owner.rankOf := by
        have h := hr1.symm.trans hr2; simpa using h
      exact ⟨by simp [Scope.covers, hrank], by simp [Scope.covers, hrank]⟩

#axiomsClean k11BarrierLaunch_localNext
#print_trust_assumptions k11BarrierLaunch_localNext
#axiomsClean k11BarrierLaunch_footprints
#print_trust_assumptions k11BarrierLaunch_footprints
#axiomsClean k11BarrierLaunch_pidLength
#print_trust_assumptions k11BarrierLaunch_pidLength
#axiomsClean k11BarrierLaunch_groups
#print_trust_assumptions k11BarrierLaunch_groups
#axiomsClean k11BarrierInv_quiet
#print_trust_assumptions k11BarrierInv_quiet
#axiomsClean laneGroup_emission
#print_trust_assumptions laneGroup_emission
#axiomsClean preInv_frame
#print_trust_assumptions preInv_frame
#axiomsClean laneInv_frame
#print_trust_assumptions laneInv_frame
#axiomsClean k11ExpectedGroups_length
#print_trust_assumptions k11ExpectedGroups_length
#axiomsClean laneFullGroups_length
#print_trust_assumptions laneFullGroups_length
#axiomsClean laneFullGroups_getElem_zero
#print_trust_assumptions laneFullGroups_getElem_zero
#axiomsClean laneFullGroups_getElem_mid
#print_trust_assumptions laneFullGroups_getElem_mid
#axiomsClean laneFullGroups_getElem_last
#print_trust_assumptions laneFullGroups_getElem_last
#axiomsClean k11BarrierInv_initial
#print_trust_assumptions k11BarrierInv_initial
#axiomsClean k11BarrierProgram_laneCursor_next_finish
#print_trust_assumptions k11BarrierProgram_laneCursor_next_finish
#axiomsClean k11BarrierProgram_laneCursor_next_emit
#print_trust_assumptions k11BarrierProgram_laneCursor_next_emit
#axiomsClean k11BarrierInv_step
#print_trust_assumptions k11BarrierInv_step
#axiomsClean k11BarrierInv_run
#print_trust_assumptions k11BarrierInv_run
#axiomsClean k11CtaRoster_nodup
#print_trust_assumptions k11CtaRoster_nodup
#axiomsClean k11CtaRoster_mem
#print_trust_assumptions k11CtaRoster_mem
#axiomsClean k11CtaRoster_length
#print_trust_assumptions k11CtaRoster_length
#axiomsClean preTrace_discipline
#print_trust_assumptions preTrace_discipline
#axiomsClean laneTrace_discipline
#print_trust_assumptions laneTrace_discipline
#axiomsClean k11BarrierLaunch_rosters
#print_trust_assumptions k11BarrierLaunch_rosters
#axiomsClean k11BarrierLaunch_sound
#print_trust_assumptions k11BarrierLaunch_sound
#axiomsClean k11_access_atomic
#print_trust_assumptions k11_access_atomic
#axiomsClean k11BarrierLaunch_drf
#print_trust_assumptions k11BarrierLaunch_drf

end VeriTile.Bench.T05.Symbolic
