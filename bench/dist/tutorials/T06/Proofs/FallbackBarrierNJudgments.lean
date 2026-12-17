import bench.dist.tutorials.T06.Proofs.FallbackBarrierN
import VeriTile.Dist.FiniteRuns
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #1940: Symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) K15/K16 fallback barrier
judgments — `DRF`, fault freedom (`¬ Fault`), prefix completion
(`CanCompleteFromEveryPrefix`), and exact step bounds (`17 * N * N` for one round,
`33 * N * N` for two rounds) — under the documented `2N`-word zero-initialized flag
precondition (`FlagsInitZeroN N init`), sitting **beside** the unchanged signed
fixed-configuration (`N = 2`) rows in `FallbackBarrier.lean` and the `#1814`/`#1882`
symbolic-`N` `SoundLaunch` / `barrier_hb` / `completes` theorems in
`FallbackBarrierN.lean`.

Candidate headline theorems in `VeriTile.Bench.T06.Proofs.FallbackBarrierN`:
1. `k15CursorLaunchN_drf`: `DRF` for one symbolic-`N` fallback call (`k15CursorLaunchN N w`).
2. `k15CursorLaunchN_no_fault`: `¬ Fault` on every reachable configuration of `k15CursorLaunchN N w`.
3. `k15CursorLaunchN_can_complete_from_every_prefix`: `CanCompleteFromEveryPrefix` for `k15CursorLaunchN N w`.
4. `k15CursorLaunchN_step_bound`: `sched.length ≤ 17 * N * N` on every run of `k15CursorLaunchN N w`
   (exact on every complete run, `68` at `N = 2` matching `#1802`'s `k15_single_bound`).
5. `k15TwoRoundLaunchN_drf`: `DRF` for two sequential symbolic-`N` fallback calls
   (`k15TwoRoundLaunchN N w segs`) under `segs.PhaseDisjoint`.
6. `k15TwoRoundLaunchN_no_fault`: `¬ Fault` on every reachable configuration of
   `k15TwoRoundLaunchN N w segs` under `segs.Total`.
7. `k15TwoRoundLaunchN_can_complete_from_every_prefix`: `CanCompleteFromEveryPrefix` for
   `k15TwoRoundLaunchN N w segs` under `segs.Total`.
8. `k15TwoRoundLaunchN_step_bound`: `sched.length ≤ 33 * N * N` on every run of
   `k15TwoRoundLaunchN N w segs` (exact on every complete run, `132` at `N = 2` matching
   `#1802`'s `k15_double_bound`).

Gate-checked (unsigned) companion sharpness, refutation, and `N = 2` comparison theorems:
- `k15CursorLaunchN_complete_length`, `k15CursorLaunchN_step_bound_attained`,
  `k15CursorLaunchN_step_bound_sharp`, `k15CursorLaunchN_step_bound_at_2`;
- `k15TwoRoundLaunchN_complete_length`, `k15TwoRoundLaunchN_step_bound_attained`,
  `k15TwoRoundLaunchN_step_bound_sharp`, `k15TwoRoundLaunchN_step_bound_at_2`.

Note: K15 (`CO:184`) and K16 (`CO:172`) remain `findings only` (`#1701` option B, `#1737`),
keeping the unrepaired T06 host `N`-word allocation bank-1 OOB finding (`k15RoundN_bank1_oob_host_n`)
and the A3 / A8 / D5 / D8 source-reading boundaries intact. -/

namespace VeriTile.Bench.T06.Proofs.FallbackBarrierN

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T06.Fallback

open private agentProgramLocal_segment_reads_emptyN
  from bench.dist.tutorials.T06.Proofs.FallbackBarrierNLaunch

open private K15Run1InvN k15Run1InvN_run
  K15Run1InvN.pendingEmpty K15Run1InvN.liveOnly K15Run1InvN.fired K15Run1InvN.firedLe
  K15Run1InvN.pos K15Run1InvN.posLt K15Run1InvN.posMono K15Run1InvN.posIssued
  K15Run1InvN.histClassify K15Run1InvN.pcSync K15Run1InvN.flag0Val K15Run1InvN.flag1Val
  K15Run1InvN.phaseVal
  k15Run1InvN_fired_eq k15Run1InvN_not_inFlight k15Run1N_seg_step k15Run1N_fire_step
  k15_cta_round_hbN k15_flag_sync_hbN phaseArrivalsN_eq_of_indices
  from bench.dist.tutorials.T06.Proofs.FallbackBarrierNOneRound

open private K15Run2InvN k15Run2InvN_run
  K15Run2InvN.pendingEmpty K15Run2InvN.liveOnly K15Run2InvN.fired K15Run2InvN.firedLe
  K15Run2InvN.pos K15Run2InvN.posLt K15Run2InvN.posMono K15Run2InvN.posIssued
  K15Run2InvN.histClassify K15Run2InvN.pcSync K15Run2InvN.flag0Val K15Run2InvN.flag1Val
  K15Run2InvN.phase0Val K15Run2InvN.phase1Val
  K15Run2InvN.wait0r1Order K15Run2InvN.wait1r1Order K15Run2InvN.ld1r1Order
  K15Run2InvN.ld0r2Order K15Run2InvN.wait0r2Order K15Run2InvN.wait1r2Order
  K15Run2InvN.ld1r2Order
  k15Run2InvN_fired_eq k15Run2InvN_not_inFlight k15Run2N_seg_step
  from bench.dist.tutorials.T06.Proofs.FallbackBarrierNTwoRound

/-! ## 1. Caller-segment phase disjointness precondition for two-round DRF -/

/-- Minimal caller-segment race-freedom precondition for symbolic-`N` two-round DRF
(`k15TwoRoundLaunchN_drf`): caller segments do not read K15 flag words (complementing
`preNoFlag`/`midNoFlag`/`postNoFlag` for writes), and distinct lanes' caller segments
within the same barrier phase (`pre`, `mid`, or `post`) do not conflict on any cell.
Cross-phase accesses (`pre` → `mid` → `post`) are permitted and synchronized by K15's
two barriers. -/
structure K15CallerSegmentsN.PhaseDisjoint {N : Nat} (segs : K15CallerSegmentsN N) : Prop where
  preNoFlagRead : ∀ r l σ (r' : Fin N) k, flagAddrN r' k ∉ (segs.preSeg r l).reads σ
  midNoFlagRead : ∀ r l σ (r' : Fin N) k, flagAddrN r' k ∉ (segs.midSeg r l).reads σ
  postNoFlagRead : ∀ r l σ (r' : Fin N) k, flagAddrN r' k ∉ (segs.postSeg r l).reads σ
  preDisjoint : ∀ (r₁ l₁ r₂ l₂ : Fin N), (r₁, l₁) ≠ (r₂, l₂) → ∀ σ₁ σ₂ p,
    p ∈ (segs.preSeg r₁ l₁).writes σ₁ →
    p ∉ (segs.preSeg r₂ l₂).reads σ₂ ∧ p ∉ (segs.preSeg r₂ l₂).writes σ₂
  midDisjoint : ∀ (r₁ l₁ r₂ l₂ : Fin N), (r₁, l₁) ≠ (r₂, l₂) → ∀ σ₁ σ₂ p,
    p ∈ (segs.midSeg r₁ l₁).writes σ₁ →
    p ∉ (segs.midSeg r₂ l₂).reads σ₂ ∧ p ∉ (segs.midSeg r₂ l₂).writes σ₂
  postDisjoint : ∀ (r₁ l₁ r₂ l₂ : Fin N), (r₁, l₁) ≠ (r₂, l₂) → ∀ σ₁ σ₂ p,
    p ∈ (segs.postSeg r₁ l₁).writes σ₁ →
    p ∉ (segs.postSeg r₂ l₂).reads σ₂ ∧ p ∉ (segs.postSeg r₂ l₂).writes σ₂

/-! ## 2. Exact fuel conservation and step bounds (`17 * N * N` and `33 * N * N`) -/

private def readyFlag {P} : Option (Cursor P) → Nat
  | some (.ready _) => 1
  | _ => 0

private def isIssuedOcc : Occurrence → Bool
  | .issued .. => Bool.true
  | _ => Bool.false

private theorem fireGroup_history_eq {P} {l : Launch P} {a : Agent} {m f : Machine} {es vs}
    (g : FireGroup l a m es f vs) : f.history = m.history ++ es.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih]

private theorem sum_update_ready {P} {N : Nat}
    (pc : Agent → Option (Cursor P)) (r₀ l₀ : Fin N) (v : Option (Cursor P)) :
    (∑ p : Fin N × Fin N, readyFlag ((Function.update pc (laneAgentN r₀ l₀) v) (laneAgentN p.1 p.2))) +
      readyFlag (pc (laneAgentN r₀ l₀)) =
    (∑ p : Fin N × Fin N, readyFlag (pc (laneAgentN p.1 p.2))) + readyFlag v := by
  classical
  have h1 : ∀ p : Fin N × Fin N,
      readyFlag ((Function.update pc (laneAgentN r₀ l₀) v) (laneAgentN p.1 p.2)) =
        if p = (r₀, l₀) then readyFlag v else readyFlag (pc (laneAgentN p.1 p.2)) := by
    intro p
    by_cases hp : p = (r₀, l₀)
    · subst hp; simp [Function.update_self]
    · have hne : laneAgentN p.1 p.2 ≠ laneAgentN r₀ l₀ := fun h => by
        obtain ⟨hr, hl⟩ := laneAgentN_inj h
        exact hp (Prod.ext hr hl)
      simp [hp, Function.update_of_ne hne]
  have h2 : (∑ p : Fin N × Fin N,
      if p = (r₀, l₀) then readyFlag v else readyFlag (pc (laneAgentN p.1 p.2))) +
      readyFlag (pc (laneAgentN r₀ l₀)) =
      (∑ p : Fin N × Fin N, readyFlag (pc (laneAgentN p.1 p.2))) + readyFlag v := by
    have ha := Finset.add_sum_erase Finset.univ
      (fun p : Fin N × Fin N => if p = (r₀, l₀) then readyFlag v else readyFlag (pc (laneAgentN p.1 p.2)))
      (Finset.mem_univ (r₀, l₀))
    have hb := Finset.add_sum_erase Finset.univ
      (fun p : Fin N × Fin N => readyFlag (pc (laneAgentN p.1 p.2)))
      (Finset.mem_univ (r₀, l₀))
    have hrest : ∑ p ∈ Finset.univ.erase (r₀, l₀),
        (if p = (r₀, l₀) then readyFlag v else readyFlag (pc (laneAgentN p.1 p.2))) =
        ∑ p ∈ Finset.univ.erase (r₀, l₀), readyFlag (pc (laneAgentN p.1 p.2)) := by
      apply Finset.sum_congr rfl
      intro p hp
      simp [Finset.ne_of_mem_erase hp]
    simp only [↓reduceIte] at ha
    rw [hrest] at ha
    dsimp only at ha hb
    omega
  simp only [h1]
  exact h2

private theorem sum_issued_eq_countP {N : Nat} {h : History}
    (fired : Fin N → Fin N → Nat)
    (hfired : ∀ r l, fired r l = issuedCountN (laneAgentN r l) h)
    (honly : ∀ x ∈ h, ∀ a e, x = .issued a e → ∃ r l : Fin N, a = laneAgentN r l) :
    h.countP isIssuedOcc = ∑ p : Fin N × Fin N, fired p.1 p.2 := by
  have hsum : ∀ (xs : History),
      (∀ x ∈ xs, ∀ a e, x = .issued a e → ∃ r l : Fin N, a = laneAgentN r l) →
      xs.countP isIssuedOcc = ∑ p : Fin N × Fin N, issuedCountN (laneAgentN p.1 p.2) xs := by
    intro xs hxs
    induction xs with
    | nil => simp [issuedCountN]
    | cons x tl ih =>
        have htl := ih (fun y hy => hxs y (List.mem_cons_of_mem x hy))
        cases x with
        | segment a rd wr =>
            simp [isIssuedOcc, issuedCountN, htl]
        | delivered a tr st =>
            simp [isIssuedOcc, issuedCountN, htl]
        | issued a e =>
            obtain ⟨r₀, l₀, rfl⟩ := hxs (.issued a e) (List.mem_cons_self ..) a e rfl
            simp only [List.countP_cons, isIssuedOcc, ↓reduceIte, htl]
            have hadd : ∀ p : Fin N × Fin N,
                issuedCountN (laneAgentN p.1 p.2) (.issued (laneAgentN r₀ l₀) e :: tl) =
                  issuedCountN (laneAgentN p.1 p.2) tl + if p = (r₀, l₀) then 1 else 0 := by
              intro p
              by_cases hp : p = (r₀, l₀)
              · subst hp; simp [issuedCountN]
              · have hne : laneAgentN r₀ l₀ ≠ laneAgentN p.1 p.2 := fun h => by
                  obtain ⟨hr, hl⟩ := laneAgentN_inj h
                  exact hp (Prod.ext hr.symm hl.symm)
                simp [hp, issuedCountN, hne]
            simp only [hadd, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [hsum h honly]
  apply Finset.sum_congr rfl
  intro p _
  exact (hfired p.1 p.2).symm

private theorem run_snocN {P} {l : Launch P} {s t u : Config P} {xs ch}
    (pr : Run l s xs t) (st : step l t ch u) : Run l s (xs ++ [ch]) u := by
  induction pr with
  | nil => exact .cons st (.nil _)
  | cons first _ ih => exact .cons first (ih st)

/-- Generic exact step-conservation lemma for symbolic-`N` fallback launches:
every `.segment` drops `ready` by 1 and adds 0 issuances; every `.fire` is a singleton
group that adds 1 issuance and raises `ready` by 1; no `.deliver` occurs (`pending = []`).
Hence `sched.length + 2 * (limit - issued) + ready = 2 * limit + N * N` is an exact
invariant of every run. -/
private theorem k15_exact_fuel_inv {P} {N : Nat} (l : Launch P) (init : DistState) (perLane : Nat)
    (hstartAll : ∀ r l' : Fin N, ∃ st, (l.initial init).pc (laneAgentN r l') = some (.ready st))
    (hstepInfo : ∀ sched s, Run l (l.initial init) sched s →
      s.pending = [] ∧
      (∀ a, (s.pc a).isSome → ∃ r l' : Fin N, a = laneAgentN r l') ∧
      (∀ a h t k, s.pc a = some (.waiting h t k) → t = []) ∧
      (∀ r l' : Fin N, issuedCountN (laneAgentN r l') s.history ≤ perLane) ∧
      (∀ x ∈ s.history, ∀ a e, x = .issued a e → ∃ r l' : Fin N, a = laneAgentN r l')) :
    ∀ sched final, Run l (l.initial init) sched final →
      sched.length +
        2 * (N * N * perLane - final.history.countP isIssuedOcc) +
        (∑ p : Fin N × Fin N, readyFlag (final.pc (laneAgentN p.1 p.2))) =
      (2 * perLane + 1) * N * N := by
  intro sched final hrun
  suffices hgo : ∀ pre s rest f,
      Run l (l.initial init) pre s →
      Run l s rest f →
      pre.length +
        2 * (N * N * perLane - s.history.countP isIssuedOcc) +
        (∑ p : Fin N × Fin N, readyFlag (s.pc (laneAgentN p.1 p.2))) =
      (2 * perLane + 1) * N * N →
      (pre ++ rest).length +
        2 * (N * N * perLane - f.history.countP isIssuedOcc) +
        (∑ p : Fin N × Fin N, readyFlag (f.pc (laneAgentN p.1 p.2))) =
      (2 * perLane + 1) * N * N by
    have h0 : ([] : Schedule).length +
        2 * (N * N * perLane - (l.initial init).history.countP isIssuedOcc) +
        (∑ p : Fin N × Fin N, readyFlag ((l.initial init).pc (laneAgentN p.1 p.2))) =
        (2 * perLane + 1) * N * N := by
      have hready0 : (∑ p : Fin N × Fin N, readyFlag ((l.initial init).pc (laneAgentN p.1 p.2))) =
          N * N := by
        calc ∑ p : Fin N × Fin N, readyFlag ((l.initial init).pc (laneAgentN p.1 p.2))
            = ∑ _p : Fin N × Fin N, 1 := by
                apply Finset.sum_congr rfl
                intro p _
                obtain ⟨st, hst⟩ := hstartAll p.1 p.2
                simp [hst, readyFlag]
          _ = N * N := by simp [Fintype.card_prod]
      have hhist0 : (l.initial init).history = [] := rfl
      rw [hready0, hhist0]
      simp only [List.length_nil, List.countP_nil, Nat.sub_zero, Nat.zero_add]
      ring
    simpa using hgo [] (l.initial init) sched final (.nil _) hrun h0
  intro pre s rest f hpre hrest hinv
  induction hrest generalizing pre with
  | nil => simpa using hinv
  | @cons s t u ch cs hst hrest' ih =>
      have hpre' := run_snocN hpre hst
      obtain ⟨hpEmpty, hlive, hwaitNil, hbound, honly⟩ := hstepInfo pre s hpre
      obtain ⟨_, _, _, hbound', honly'⟩ := hstepInfo (pre ++ [ch]) t hpre'
      have hcntLe' : t.history.countP isIssuedOcc ≤ N * N * perLane := by
        rw [sum_issued_eq_countP (fun r l' => issuedCountN (laneAgentN r l') t.history)
          (fun _ _ => rfl) honly']
        calc ∑ p : Fin N × Fin N, issuedCountN (laneAgentN p.1 p.2) t.history
            ≤ ∑ _p : Fin N × Fin N, perLane := Finset.sum_le_sum fun p _ => hbound' p.1 p.2
          _ = N * N * perLane := by simp [Fintype.card_prod]
      have hinv' : (pre ++ [ch]).length +
          2 * (N * N * perLane - t.history.countP isIssuedOcc) +
          (∑ p : Fin N × Fin N, readyFlag (t.pc (laneAgentN p.1 p.2))) =
          (2 * perLane + 1) * N * N := by
        cases hst with
        | @segment a pc seg mem atPC =>
            obtain ⟨r₀, l₀, rfl⟩ := hlive a (by simp [atPC])
            have hsum := sum_update_ready s.pc r₀ l₀ (((l.program (laneAgentN r₀ l₀)).next pc s.mem).cursor)
            have hcurZero : readyFlag (((l.program (laneAgentN r₀ l₀)).next pc s.mem).cursor) = 0 := by
              cases ((l.program (laneAgentN r₀ l₀)).next pc s.mem) <;> simp [Next.cursor, readyFlag]
            have hprevOne : readyFlag (s.pc (laneAgentN r₀ l₀)) = 1 := by simp [atPC, readyFlag]
            simp only [List.length_append, List.length_singleton, List.countP_append,
              List.countP_cons, isIssuedOcc, List.countP_nil, Bool.false_eq_true, ↓reduceIte,
              Nat.add_zero]
            omega
        | @fire a h xs k final' vs atPC own events =>
            obtain ⟨r₀, l₀, rfl⟩ := hlive a (by simp [atPC])
            have hxsNil : xs = [] := hwaitNil (laneAgentN r₀ l₀) h xs k atPC
            subst hxsNil
            have hhist : final'.history = s.history ++ [.issued (laneAgentN r₀ l₀) h] := by
              simpa using fireGroup_history_eq events
            have hcnt : final'.history.countP isIssuedOcc = s.history.countP isIssuedOcc + 1 := by
              rw [hhist]
              simp [List.countP_append, isIssuedOcc]
            have hsum := sum_update_ready s.pc r₀ l₀ (some (.ready (k vs)))
            have hprevZero : readyFlag (s.pc (laneAgentN r₀ l₀)) = 0 := by simp [atPC, readyFlag]
            have hnewOne : readyFlag (some (.ready (k vs))) = 1 := rfl
            simp only [List.length_append, List.length_singleton]
            dsimp only at hcntLe' ⊢
            omega
        | deliver pend =>
            rw [hpEmpty] at pend; simp at pend
      have hres := ih (pre ++ [ch]) hpre' hinv'
      simpa [List.append_assoc] using hres

private theorem k15CursorLaunchN_fuel_conservation (N : Nat) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final) :
    sched.length +
      2 * (N * N * 8 - final.history.countP isIssuedOcc) +
      (∑ p : Fin N × Fin N, readyFlag (final.pc (laneAgentN p.1 p.2))) =
    17 * N * N := by
  have h := k15_exact_fuel_inv (N := N) (k15CursorLaunchN N w) init 8
    (fun r l => by simp [Launch.initial, k15CursorLaunchN_start_lane])
    (fun ds s hr => by
      obtain ⟨inv⟩ := k15Run1InvN_run hzero hr
      refine ⟨K15Run1InvN.pendingEmpty inv, K15Run1InvN.liveOnly inv, ?_, ?_, ?_⟩
      · intro a hd t k hpc
        obtain ⟨r, l, rfl⟩ := K15Run1InvN.liveOnly inv a (by simp [hpc])
        have hsync := K15Run1InvN.pcSync inv r l
        rw [hpc] at hsync
        exact hsync.2.2.1
      · intro r l
        rw [← k15Run1InvN_fired_eq inv r l]
        exact K15Run1InvN.firedLe inv r l
      · intro x hx a e heq'
        subst heq'
        obtain ⟨idx, hlt, heq⟩ := List.mem_iff_getElem.mp hx
        have hget : s.history[idx]? = some (.issued a e) := by
          rw [List.getElem?_eq_getElem hlt, heq]
        rcases K15Run1InvN.histClassify inv idx hlt _ hget with ⟨_, _, _, hseg⟩ | ⟨r, l, _, _, hiss⟩
        · cases hseg
        · injection hiss with ha
          exact ⟨r, l, ha⟩)
    sched final hrun
  simpa using h

private theorem k15TwoRoundLaunchN_fuel_conservation (N : Nat) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs)
      ((k15TwoRoundLaunchN N w segs).initial init) sched final) :
    sched.length +
      2 * (N * N * 16 - final.history.countP isIssuedOcc) +
      (∑ p : Fin N × Fin N, readyFlag (final.pc (laneAgentN p.1 p.2))) =
    33 * N * N := by
  have h := k15_exact_fuel_inv (N := N) (k15TwoRoundLaunchN N w segs) init 16
    (fun r l => ⟨.pre r l, by simp [Launch.initial, k15TwoRoundLaunchN_start_lane]⟩)
    (fun ds s hr => by
      obtain ⟨inv⟩ := k15Run2InvN_run hzero hr
      refine ⟨K15Run2InvN.pendingEmpty inv, K15Run2InvN.liveOnly inv, ?_, ?_, ?_⟩
      · intro a hd t k hpc
        obtain ⟨r, l, rfl⟩ := K15Run2InvN.liveOnly inv a (by simp [hpc])
        have hsync := K15Run2InvN.pcSync inv r l
        rw [hpc] at hsync
        exact hsync.2.2.1
      · intro r l
        rw [← k15Run2InvN_fired_eq inv r l]
        exact K15Run2InvN.firedLe inv r l
      · intro x hx a e heq'
        subst heq'
        obtain ⟨idx, hlt, heq⟩ := List.mem_iff_getElem.mp hx
        have hget : s.history[idx]? = some (.issued a e) := by
          rw [List.getElem?_eq_getElem hlt, heq]
        rcases K15Run2InvN.histClassify inv idx hlt _ hget with ⟨_, _, _, _, _, hseg⟩ | ⟨r, l, _, _, hiss⟩
        · cases hseg
        · injection hiss with ha
          exact ⟨r, l, ha⟩)
    sched final hrun
  simpa using h

/-! ## 3. Candidate step-bound theorems + exactness, sharpness, and `N = 2` comparison -/

/-- Candidate signed theorem (`#1940`): symbolic-`N` single-round K15/K16 step bound
(`sched.length ≤ 17 * N * N`) on every run from `FlagsInitZeroN N init`, sitting beside
the fixed `N = 2` bound `68` (`k15_single_bound`). -/
theorem k15CursorLaunchN_step_bound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final) :
    sched.length ≤ 17 * N * N := by
  have h := k15CursorLaunchN_fuel_conservation N w init hzero sched final hrun
  omega

/-- Every complete run of `k15CursorLaunchN N w` from `FlagsInitZeroN N init` has exact
schedule length `17 * N * N` (gate-checked, unsigned sharpness companion). -/
theorem k15CursorLaunchN_complete_length (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final)
    (hcomp : Complete final) :
    sched.length = 17 * N * N := by
  have hfuel := k15CursorLaunchN_fuel_conservation N w init hzero sched final hrun
  obtain ⟨inv⟩ := k15Run1InvN_run hzero hrun
  have hready0 : (∑ p : Fin N × Fin N, readyFlag (final.pc (laneAgentN p.1 p.2))) = 0 := by
    apply Finset.sum_eq_zero
    intro p _
    simp [hcomp.1 (laneAgentN p.1 p.2), readyFlag]
  have hf8 : ∀ r l : Fin N, K15Run1InvN.fired inv r l = 8 := by
    intro r l
    have hsync := K15Run1InvN.pcSync inv r l
    rw [hcomp.1 (laneAgentN r l)] at hsync
    exact hsync
  have hcnt : final.history.countP isIssuedOcc = N * N * 8 := by
    rw [sum_issued_eq_countP (K15Run1InvN.fired inv) (k15Run1InvN_fired_eq inv) (fun x hx a e heq' => by
      subst heq'
      obtain ⟨idx, hlt, heq⟩ := List.mem_iff_getElem.mp hx
      have hget : final.history[idx]? = some (.issued a e) := by
        rw [List.getElem?_eq_getElem hlt, heq]
      rcases K15Run1InvN.histClassify inv idx hlt _ hget with ⟨_, _, _, hseg⟩ | ⟨r, l, _, _, hiss⟩
      · cases hseg
      · injection hiss with ha; exact ⟨r, l, ha⟩)]
    calc ∑ p : Fin N × Fin N, K15Run1InvN.fired inv p.1 p.2
        = ∑ _p : Fin N × Fin N, 8 := Finset.sum_congr rfl fun p _ => hf8 p.1 p.2
      _ = N * N * 8 := by simp [Fintype.card_prod]
  rw [hready0, hcnt] at hfuel
  omega

/-- Exact sharpness witness for `k15CursorLaunchN_step_bound`: for every `N ≥ 2` and
`FlagsInitZeroN N init`, there exists a complete run attaining `sched.length = 17 * N * N`. -/
theorem k15CursorLaunchN_step_bound_attained (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final ∧
      Complete final ∧
      sched.length = 17 * N * N := by
  obtain ⟨sched, final, hrun, hcomp⟩ := k15CursorLaunchN_completes N hN w init hzero
  exact ⟨sched, final, hrun, hcomp,
    k15CursorLaunchN_complete_length N hN w init hzero sched final hrun hcomp⟩

/-- Formal refutation showing `17 * N * N` cannot be tightened by `1` for any `N ≥ 2`. -/
theorem k15CursorLaunchN_step_bound_sharp (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ¬ (∀ sched final,
      Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final →
      sched.length ≤ 17 * N * N - 1) := by
  intro htight
  obtain ⟨sched, final, hrun, _, hlen⟩ := k15CursorLaunchN_step_bound_attained N hN w init hzero
  have hle := htight sched final hrun
  have hpos : 0 < 17 * N * N := by nlinarith
  omega

/-- Specialization comparison at `N = 2`: `17 * 2 * 2 = 68`, matching `#1802`'s
`VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_single_bound`. -/
theorem k15CursorLaunchN_step_bound_at_2 (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN 2 init)
    (sched : Schedule) (final : Config (K15StateN 2))
    (hrun : Run (k15CursorLaunchN 2 w) ((k15CursorLaunchN 2 w).initial init) sched final) :
    sched.length ≤ 68 :=
  k15CursorLaunchN_step_bound 2 (by omega) w init hzero sched final hrun

/-- Candidate signed theorem (`#1940`): symbolic-`N` two-round K15/K16 step bound
(`sched.length ≤ 33 * N * N`) on every run from `FlagsInitZeroN N init`, sitting beside
the fixed `N = 2` bound `132` (`k15_double_bound`). -/
theorem k15TwoRoundLaunchN_step_bound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs)
      ((k15TwoRoundLaunchN N w segs).initial init) sched final) :
    sched.length ≤ 33 * N * N := by
  have h := k15TwoRoundLaunchN_fuel_conservation N w segs init hzero sched final hrun
  omega

/-- Every complete run of `k15TwoRoundLaunchN N w segs` from `FlagsInitZeroN N init` has
exact schedule length `33 * N * N` (gate-checked, unsigned sharpness companion). -/
theorem k15TwoRoundLaunchN_complete_length (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs)
      ((k15TwoRoundLaunchN N w segs).initial init) sched final)
    (hcomp : Complete final) :
    sched.length = 33 * N * N := by
  have hfuel := k15TwoRoundLaunchN_fuel_conservation N w segs init hzero sched final hrun
  obtain ⟨inv⟩ := k15Run2InvN_run hzero hrun
  have hready0 : (∑ p : Fin N × Fin N, readyFlag (final.pc (laneAgentN p.1 p.2))) = 0 := by
    apply Finset.sum_eq_zero
    intro p _
    simp [hcomp.1 (laneAgentN p.1 p.2), readyFlag]
  have hf16 : ∀ r l : Fin N, K15Run2InvN.fired inv r l = 16 := by
    intro r l
    have hsync := K15Run2InvN.pcSync inv r l
    rw [hcomp.1 (laneAgentN r l)] at hsync
    exact hsync
  have hcnt : final.history.countP isIssuedOcc = N * N * 16 := by
    rw [sum_issued_eq_countP (K15Run2InvN.fired inv) (k15Run2InvN_fired_eq inv) (fun x hx a e heq' => by
      subst heq'
      obtain ⟨idx, hlt, heq⟩ := List.mem_iff_getElem.mp hx
      have hget : final.history[idx]? = some (.issued a e) := by
        rw [List.getElem?_eq_getElem hlt, heq]
      rcases K15Run2InvN.histClassify inv idx hlt _ hget with ⟨_, _, _, _, _, hseg⟩ | ⟨r, l, _, _, hiss⟩
      · cases hseg
      · injection hiss with ha; exact ⟨r, l, ha⟩)]
    calc ∑ p : Fin N × Fin N, K15Run2InvN.fired inv p.1 p.2
        = ∑ _p : Fin N × Fin N, 16 := Finset.sum_congr rfl fun p _ => hf16 p.1 p.2
      _ = N * N * 16 := by simp [Fintype.card_prod]
  rw [hready0, hcnt] at hfuel
  omega

/-- Exact sharpness witness for `k15TwoRoundLaunchN_step_bound`: for every `N ≥ 2`,
`segs.Total`, and `FlagsInitZeroN N init`, there exists a complete run attaining
`sched.length = 33 * N * N`. -/
theorem k15TwoRoundLaunchN_step_bound_attained (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15TwoRoundLaunchN N w segs)
        ((k15TwoRoundLaunchN N w segs).initial init) sched final ∧
      Complete final ∧
      sched.length = 33 * N * N := by
  obtain ⟨sched, final, hrun, hcomp⟩ := k15TwoRoundLaunchN_completes N hN w segs htot init hzero
  exact ⟨sched, final, hrun, hcomp,
    k15TwoRoundLaunchN_complete_length N hN w segs init hzero sched final hrun hcomp⟩

/-- Formal refutation showing `33 * N * N` cannot be tightened by `1` for any `N ≥ 2`. -/
theorem k15TwoRoundLaunchN_step_bound_sharp (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ¬ (∀ sched final,
      Run (k15TwoRoundLaunchN N w segs)
        ((k15TwoRoundLaunchN N w segs).initial init) sched final →
      sched.length ≤ 33 * N * N - 1) := by
  intro htight
  obtain ⟨sched, final, hrun, _, hlen⟩ :=
    k15TwoRoundLaunchN_step_bound_attained N hN w segs htot init hzero
  have hle := htight sched final hrun
  have hpos : 0 < 33 * N * N := by nlinarith
  omega

/-- Specialization comparison at `N = 2`: `33 * 2 * 2 = 132`, matching `#1802`'s
`VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_double_bound`. -/
theorem k15TwoRoundLaunchN_step_bound_at_2 (w : CellWrites)
    (segs : K15CallerSegmentsN 2) (init : DistState) (hzero : FlagsInitZeroN 2 init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN 2))
    (hrun : Run (k15TwoRoundLaunchN 2 w segs)
      ((k15TwoRoundLaunchN 2 w segs).initial init) sched final) :
    sched.length ≤ 132 :=
  k15TwoRoundLaunchN_step_bound 2 (by omega) w segs init hzero sched final hrun

/-! ## 4. Fault freedom (`¬ Fault`) for one-round and two-round symbolic-`N` launches -/

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem k15RoundEmN_accessible {P} {N : Nat} (l : Launch P)
    (hsymm : ∀ p, l.symm p = Bool.true) (epoch target : Nat) (r la : Fin N) (k : Fin 8) :
    (k15RoundEmN N epoch target r la k).event.AccessibleBy l.symm (laneAgentN r la) := by
  intro kind p mode hmem
  obtain ⟨j, hj⟩ : ∃ j, k.val = j := ⟨_, rfl⟩
  have hjl : j < 8 := by have := k.isLt; omega
  have hk : k = ⟨j, hjl⟩ := Fin.ext hj
  rw [hk] at hmem
  interval_cases j <;> simp [k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses] at hmem
  all_goals (rcases hmem with ⟨_, hp, _⟩ <;> (rw [hp]; exact ⟨trivial, Or.inr (hsymm _)⟩))

private theorem k15TwoEmN_accessible {N : Nat} (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r la : Fin N) (k : Fin 16) :
    (k15TwoEmN N r la k).event.AccessibleBy (k15TwoRoundLaunchN N w segs).symm (laneAgentN r la) := by
  intro kind p mode hmem
  obtain ⟨j, hj⟩ : ∃ j, k.val = j := ⟨_, rfl⟩
  have hjl : j < 16 := by have := k.isLt; omega
  have hk : k = ⟨j, hjl⟩ := Fin.ext hj
  rw [hk] at hmem
  interval_cases j <;> simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses] at hmem
  all_goals (rcases hmem with ⟨_, hp, _⟩ <;> (rw [hp]; exact ⟨trivial, Or.inr rfl⟩))

private theorem k15_fire_step_of_fire {P} {l : Launch P} {c : Config P} {a : Agent}
    {h : Emission} {cont : List (Option MemCell) → P}
    (atPC : c.pc a = some (.waiting h [] cont))
    (hact : h.actor = a)
    (hacc : h.event.AccessibleBy l.symm a)
    (hnif : ∀ p, ¬ InFlight c.trace p)
    (hpEmpty : c.pending = [])
    {mem pend rv} (hfire : Fire l c.toMachine h mem pend rv) :
    ∃ d, step l c (.agent a) d := by
  have hfg : FireGroup l a c.toMachine [h] ⟨mem, c.history ++ [.issued a h], pend⟩ [rv] :=
    FireGroup.cons (by rw [hact]; exact hacc)
      (fun _ p _ _ => hnif p)
      (not_pendingFence_of_emptyN hpEmpty) hfire (FireGroup.nil _)
  exact ⟨_, step.fire atPC (by intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_refl a) hfg⟩

private theorem k15_blocked_singleton_wait {P} {l : Launch P} {c : Config P} {a : Agent}
    {h : Emission}
    (hact : h.actor = a)
    (hacc : h.event.AccessibleBy l.symm a)
    (hnif : ∀ p, ¬ InFlight c.trace p)
    {cnt : Counter} {cmp : Cmp} {n : Nat} {m : Mode} {actual : Nat}
    (hdata : h.data = .noValue)
    (hev : h.event = .wait cnt cmp n m)
    (hcnt : c.toMachine.count? l.initialCount cnt = some actual)
    (hnot : ¬ cmp.holds actual n) :
    (∀ x ∈ [h], x.actor.within a) ∧ BlockedGroup l a c.toMachine [h] := by
  refine ⟨by intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_refl a,
    [], h, [], c.toMachine, [], rfl, FireGroup.nil _,
    by rw [hact]; exact hacc, fun _ p _ _ => hnif p,
    Or.inr ⟨cnt, cmp, n, m, actual, hdata, hev, hcnt, hnot⟩⟩

/-- Candidate signed theorem (`#1940`): every reachable configuration of the symbolic-`N`
single-round K15 cursor launch from `FlagsInitZeroN N init` is fault-free (`¬ Fault`). -/
theorem k15CursorLaunchN_no_fault (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final) :
    ¬ Fault (k15CursorLaunchN N w) final := by
  obtain ⟨inv⟩ := k15Run1InvN_run hzero hrun
  rintro (⟨a, cursor, atPC, hnoStep, hbad⟩ | ⟨o, ho, _⟩)
  · obtain ⟨r, l, rfl⟩ := K15Run1InvN.liveOnly inv a (by simp [atPC])
    cases cursor with
    | ready st =>
        obtain ⟨d, hst, _⟩ := k15Run1N_seg_step inv r l atPC
        exact hnoStep ⟨d, hst⟩
    | waiting h t cont =>
        have hpc := K15Run1InvN.pcSync inv r l
        rw [atPC] at hpc
        obtain ⟨hfLt, rfl, rfl, _⟩ := hpc
        apply hbad
        have hact : (k15RoundEmN N 0 1 r l ⟨K15Run1InvN.fired inv r l, hfLt⟩).actor = laneAgentN r l :=
          k15RoundEmN_actor N 0 1 r l ⟨K15Run1InvN.fired inv r l, hfLt⟩
        have hacc := k15RoundEmN_accessible (k15CursorLaunchN N w) (fun _ => rfl) 0 1 r l
          ⟨K15Run1InvN.fired inv r l, hfLt⟩
        have hnif := k15Run1InvN_not_inFlight inv
        obtain ⟨j, hj⟩ : ∃ j, K15Run1InvN.fired inv r l = j := ⟨_, rfl⟩
        have hjl : j < 8 := by omega
        have hkEq : (⟨K15Run1InvN.fired inv r l, hfLt⟩ : Fin 8) = ⟨j, hjl⟩ := Fin.ext hj
        have hfireStep : ∀ {mem pend rv},
            Fire (k15CursorLaunchN N w) final.toMachine
              (k15RoundEmN N 0 1 r l ⟨K15Run1InvN.fired inv r l, hfLt⟩) mem pend rv →
            False := fun hf =>
          hnoStep (k15_fire_step_of_fire atPC hact hacc hnif (K15Run1InvN.pendingEmpty inv) hf)
        rw [hkEq] at hfireStep hact hacc ⊢
        interval_cases j
        · exact False.elim (hfireStep (Fire.store _ _ _ _))
        · have hfl := K15Run1InvN.flag0Val inv l r
          by_cases h1 : (if K15Run1InvN.fired inv l r = 0 then 0 else 1) = 1
          · rw [h1] at hfl
            exact False.elim (hfireStep (Fire.wait _ (.word (flagAddrN r (0 + l.val))) .eq 1
              (.atomic .sys .acquire) 1 (by simpa [Machine.count?] using hfl) rfl))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl
              (by simpa [Machine.count?] using hfl) (by simpa [Cmp.holds] using h1)
        · exact False.elim (hfireStep (Fire.bump _ _ _ (fun _ => K15Run1InvN.phaseVal inv r)))
        · have hph := K15Run1InvN.phaseVal inv r
          by_cases hge : N * 1 ≤ ∑ u : Fin N, phaseContrib (K15Run1InvN.fired inv r u)
          · exact False.elim (hfireStep (Fire.wait _ (phaseCounterN r 0) .ge (N * 1)
              (.atomic .cta .acquire) _ hph hge))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl hph
              (by simpa [Cmp.holds] using hge)
        · exact False.elim (hfireStep (Fire.store _ _ _ _))
        · have hfl := K15Run1InvN.flag1Val inv l r
          by_cases h1 : (if K15Run1InvN.fired inv l r ≤ 4 then 0 else 1) = 1
          · rw [h1] at hfl
            exact False.elim (hfireStep (Fire.wait _ (.word (flagAddrN r (N + l.val))) .eq 1
              (.atomic .sys .acquire) 1 (by simpa [Machine.count?] using hfl) rfl))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl
              (by simpa [Machine.count?] using hfl) (by simpa [Cmp.holds] using h1)
        · exact False.elim (hfireStep (Fire.bump _ _ _ (fun _ => K15Run1InvN.phaseVal inv r)))
        · have hph := K15Run1InvN.phaseVal inv r
          by_cases hge : N * 2 ≤ ∑ u : Fin N, phaseContrib (K15Run1InvN.fired inv r u)
          · exact False.elim (hfireStep (Fire.wait _ (phaseCounterN r 0) .ge (N * 2)
              (.atomic .cta .acquire) _ hph hge))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl hph
              (by simpa [Cmp.holds] using hge)
  · rw [K15Run1InvN.pendingEmpty inv] at ho; cases ho

/-- Candidate signed theorem (`#1940`): every reachable configuration of the symbolic-`N`
two-round K15 cursor launch with total caller segments (`segs.Total`) from
`FlagsInitZeroN N init` is fault-free (`¬ Fault`). -/
theorem k15TwoRoundLaunchN_no_fault (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs)
      ((k15TwoRoundLaunchN N w segs).initial init) sched final) :
    ¬ Fault (k15TwoRoundLaunchN N w segs) final := by
  obtain ⟨inv⟩ := k15Run2InvN_run hzero hrun
  rintro (⟨a, cursor, atPC, hnoStep, hbad⟩ | ⟨o, ho, _⟩)
  · obtain ⟨r, l, rfl⟩ := K15Run2InvN.liveOnly inv a (by simp [atPC])
    cases cursor with
    | ready st =>
        obtain ⟨d, hst, _⟩ := k15Run2N_seg_step htot hrun inv r l atPC
        exact hnoStep ⟨d, hst⟩
    | waiting h t cont =>
        have hpc := K15Run2InvN.pcSync inv r l
        rw [atPC] at hpc
        obtain ⟨hfLt, rfl, rfl, _⟩ := hpc
        apply hbad
        have hact : (k15TwoEmN N r l ⟨K15Run2InvN.fired inv r l, hfLt⟩).actor = laneAgentN r l :=
          k15TwoEmN_actor N r l ⟨K15Run2InvN.fired inv r l, hfLt⟩
        have hacc := k15TwoEmN_accessible w segs r l ⟨K15Run2InvN.fired inv r l, hfLt⟩
        have hnif := k15Run2InvN_not_inFlight inv
        obtain ⟨j, hj⟩ : ∃ j, K15Run2InvN.fired inv r l = j := ⟨_, rfl⟩
        have hjl : j < 16 := by omega
        have hkEq : (⟨K15Run2InvN.fired inv r l, hfLt⟩ : Fin 16) = ⟨j, hjl⟩ := Fin.ext hj
        have hfireStep : ∀ {mem pend rv},
            Fire (k15TwoRoundLaunchN N w segs) final.toMachine
              (k15TwoEmN N r l ⟨K15Run2InvN.fired inv r l, hfLt⟩) mem pend rv →
            False := fun hf =>
          hnoStep (k15_fire_step_of_fire atPC hact hacc hnif (K15Run2InvN.pendingEmpty inv) hf)
        rw [hkEq] at hfireStep hact hacc ⊢
        interval_cases j
        all_goals simp only [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, List.cons_append,
          List.nil_append, List.getElem_cons_zero, List.getElem_cons_succ] at hfireStep hact hacc ⊢
        · exact False.elim (hfireStep (Fire.store _ _ _ _))
        · have hfl := K15Run2InvN.flag0Val inv l r
          by_cases h1 : (if K15Run2InvN.fired inv l r = 0 then 0 else if K15Run2InvN.fired inv l r ≤ 8 then 1 else 2) = 1
          · rw [h1] at hfl
            exact False.elim (hfireStep (Fire.wait _ (.word (flagAddrN r (0 + l.val))) .eq 1
              (.atomic .sys .acquire) 1 (by simpa [Machine.count?] using hfl) rfl))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl
              (by simpa [Machine.count?] using hfl) (by simpa [Cmp.holds] using h1)
        · exact False.elim (hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase0Val inv r)))
        · have hph := K15Run2InvN.phase0Val inv r
          by_cases hge : N * 1 ≤ ∑ u : Fin N, phaseContrib (K15Run2InvN.fired inv r u)
          · exact False.elim (hfireStep (Fire.wait _ (phaseCounterN r 0) .ge (N * 1)
              (.atomic .cta .acquire) _ hph hge))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl hph
              (by simpa [Cmp.holds] using hge)
        · exact False.elim (hfireStep (Fire.store _ _ _ _))
        · have hfl := K15Run2InvN.flag1Val inv l r
          by_cases h1 : (if K15Run2InvN.fired inv l r ≤ 4 then 0 else if K15Run2InvN.fired inv l r ≤ 12 then 1 else 2) = 1
          · rw [h1] at hfl
            exact False.elim (hfireStep (Fire.wait _ (.word (flagAddrN r (N + l.val))) .eq 1
              (.atomic .sys .acquire) 1 (by simpa [Machine.count?] using hfl) rfl))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl
              (by simpa [Machine.count?] using hfl) (by simpa [Cmp.holds] using h1)
        · exact False.elim (hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase0Val inv r)))
        · have hph := K15Run2InvN.phase0Val inv r
          by_cases hge : N * 2 ≤ ∑ u : Fin N, phaseContrib (K15Run2InvN.fired inv r u)
          · exact False.elim (hfireStep (Fire.wait _ (phaseCounterN r 0) .ge (N * 2)
              (.atomic .cta .acquire) _ hph hge))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl hph
              (by simpa [Cmp.holds] using hge)
        · exact False.elim (hfireStep (Fire.store _ _ _ _))
        · have hfl := K15Run2InvN.flag0Val inv l r
          by_cases h2 : (if K15Run2InvN.fired inv l r = 0 then 0 else if K15Run2InvN.fired inv l r ≤ 8 then 1 else 2) = 2
          · rw [h2] at hfl
            exact False.elim (hfireStep (Fire.wait _ (.word (flagAddrN r (0 + l.val))) .eq 2
              (.atomic .sys .acquire) 2 (by simpa [Machine.count?] using hfl) rfl))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl
              (by simpa [Machine.count?] using hfl) (by simpa [Cmp.holds] using h2)
        · exact False.elim (hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase1Val inv r)))
        · have hph := K15Run2InvN.phase1Val inv r
          by_cases hge : N * 1 ≤ ∑ u : Fin N, phaseContrib2 (K15Run2InvN.fired inv r u)
          · exact False.elim (hfireStep (Fire.wait _ (phaseCounterN r 1) .ge (N * 1)
              (.atomic .cta .acquire) _ hph hge))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl hph
              (by simpa [Cmp.holds] using hge)
        · exact False.elim (hfireStep (Fire.store _ _ _ _))
        · have hfl := K15Run2InvN.flag1Val inv l r
          by_cases h2 : (if K15Run2InvN.fired inv l r ≤ 4 then 0 else if K15Run2InvN.fired inv l r ≤ 12 then 1 else 2) = 2
          · rw [h2] at hfl
            exact False.elim (hfireStep (Fire.wait _ (.word (flagAddrN r (N + l.val))) .eq 2
              (.atomic .sys .acquire) 2 (by simpa [Machine.count?] using hfl) rfl))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl
              (by simpa [Machine.count?] using hfl) (by simpa [Cmp.holds] using h2)
        · exact False.elim (hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase1Val inv r)))
        · have hph := K15Run2InvN.phase1Val inv r
          by_cases hge : N * 2 ≤ ∑ u : Fin N, phaseContrib2 (K15Run2InvN.fired inv r u)
          · exact False.elim (hfireStep (Fire.wait _ (phaseCounterN r 1) .ge (N * 2)
              (.atomic .cta .acquire) _ hph hge))
          · exact k15_blocked_singleton_wait hact hacc hnif rfl rfl hph
              (by simpa [Cmp.holds] using hge)
  · rw [K15Run2InvN.pendingEmpty inv] at ho; cases ho

/-! ## 5. Prefix completion (`CanCompleteFromEveryPrefix`) via `canComplete_of_bounded` -/

/-- Candidate signed theorem (`#1940`): every reachable finite prefix of the symbolic-`N`
single-round K15 cursor launch from `FlagsInitZeroN N init` admits a finite completing
continuation (`CanCompleteFromEveryPrefix`). -/
theorem k15CursorLaunchN_can_complete_from_every_prefix (N : Nat) (hN : 2 ≤ N)
    (w : CellWrites) (init : DistState) (hzero : FlagsInitZeroN N init) :
    CanCompleteFromEveryPrefix (k15CursorLaunchN N w) init := by
  refine canComplete_of_bounded (17 * N * N)
    (fun cs f hrun => k15CursorLaunchN_step_bound N hN w init hzero cs f hrun) ?_
  intro cs f hrun hterm
  obtain ⟨inv⟩ := k15Run1InvN_run hzero hrun
  refine ⟨?_, fun o ho => by rw [K15Run1InvN.pendingEmpty inv] at ho; cases ho⟩
  intro a
  by_contra hne
  obtain ⟨r₁, l₁, rfl⟩ := K15Run1InvN.liveOnly inv a (Option.isSome_iff_ne_none.mpr hne)
  have hlt1 : K15Run1InvN.fired inv r₁ l₁ < 8 := by
    cases hpc1 : f.pc (laneAgentN r₁ l₁) with
    | none => exact absurd hpc1 hne
    | some cur =>
        cases cur with
        | ready st =>
            obtain ⟨d, hst, _⟩ := k15Run1N_seg_step inv r₁ l₁ hpc1
            exact absurd hst (hterm _ _)
        | waiting h t cont =>
            have hsync := K15Run1InvN.pcSync inv r₁ l₁
            rw [hpc1] at hsync
            exact hsync.1
  obtain ⟨⟨r₀, l₀⟩, _, hmin⟩ := Finset.exists_min_image
    (Finset.univ : Finset (Fin N × Fin N)) (fun p => K15Run1InvN.fired inv p.1 p.2)
    ⟨(r₁, l₁), Finset.mem_univ _⟩
  have hminLe : ∀ r' l' : Fin N, K15Run1InvN.fired inv r₀ l₀ ≤ K15Run1InvN.fired inv r' l' :=
    fun r' l' => hmin (r', l') (Finset.mem_univ _)
  have hlt0 : K15Run1InvN.fired inv r₀ l₀ < 8 := lt_of_le_of_lt (hminLe r₁ l₁) hlt1
  cases hpc0 : f.pc (laneAgentN r₀ l₀) with
  | none =>
      have hsync := K15Run1InvN.pcSync inv r₀ l₀
      rw [hpc0] at hsync
      omega
  | some cur =>
      cases cur with
      | ready st =>
          obtain ⟨d, hst, _⟩ := k15Run1N_seg_step inv r₀ l₀ hpc0
          exact hterm _ _ hst
      | waiting h t cont =>
          obtain ⟨d, hst, _⟩ := k15Run1N_fire_step inv r₀ l₀ hpc0
            (fun h1 => by have := hminLe l₀ r₀; omega)
            (fun h3 u => by have := hminLe r₀ u; omega)
            (fun h5 => by have := hminLe l₀ r₀; omega)
            (fun h7 u => by have := hminLe r₀ u; omega)
          exact hterm _ _ hst

/-- Candidate signed theorem (`#1940`): every reachable finite prefix of the symbolic-`N`
two-round K15 cursor launch with total caller segments (`segs.Total`) from
`FlagsInitZeroN N init` admits a finite completing continuation (`CanCompleteFromEveryPrefix`).
Deadlock freedom at the minimum-progress lane uses bank-1 non-overtaking (`ld1r1Order`,
`ld0r2Order`) to rule out round-2 flag overwrite before round-1 peers finish reading. -/
theorem k15TwoRoundLaunchN_can_complete_from_every_prefix (N : Nat) (hN : 2 ≤ N)
    (w : CellWrites) (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    CanCompleteFromEveryPrefix (k15TwoRoundLaunchN N w segs) init := by
  refine canComplete_of_bounded (33 * N * N)
    (fun cs f hrun => k15TwoRoundLaunchN_step_bound N hN w segs init hzero cs f hrun) ?_
  intro cs f hrun hterm
  obtain ⟨inv⟩ := k15Run2InvN_run hzero hrun
  refine ⟨?_, fun o ho => by rw [K15Run2InvN.pendingEmpty inv] at ho; cases ho⟩
  intro a
  by_contra hne
  obtain ⟨r₁, l₁, rfl⟩ := K15Run2InvN.liveOnly inv a (Option.isSome_iff_ne_none.mpr hne)
  have hlt1 : K15Run2InvN.fired inv r₁ l₁ < 16 := by
    cases hpc1 : f.pc (laneAgentN r₁ l₁) with
    | none => exact absurd hpc1 hne
    | some cur =>
        cases cur with
        | ready st =>
            obtain ⟨d, hst, _⟩ := k15Run2N_seg_step htot hrun inv r₁ l₁ hpc1
            exact absurd hst (hterm _ _)
        | waiting h t cont =>
            have hsync := K15Run2InvN.pcSync inv r₁ l₁
            rw [hpc1] at hsync
            exact hsync.1
  obtain ⟨⟨r₀, l₀⟩, _, hmin⟩ := Finset.exists_min_image
    (Finset.univ : Finset (Fin N × Fin N)) (fun p => K15Run2InvN.fired inv p.1 p.2)
    ⟨(r₁, l₁), Finset.mem_univ _⟩
  have hminLe : ∀ r' l' : Fin N, K15Run2InvN.fired inv r₀ l₀ ≤ K15Run2InvN.fired inv r' l' :=
    fun r' l' => hmin (r', l') (Finset.mem_univ _)
  have hlt0 : K15Run2InvN.fired inv r₀ l₀ < 16 := lt_of_le_of_lt (hminLe r₁ l₁) hlt1
  cases hpc0 : f.pc (laneAgentN r₀ l₀) with
  | none =>
      have hsync := K15Run2InvN.pcSync inv r₀ l₀
      rw [hpc0] at hsync
      omega
  | some cur =>
      cases cur with
      | ready st =>
          obtain ⟨d, hst, _⟩ := k15Run2N_seg_step htot hrun inv r₀ l₀ hpc0
          exact hterm _ _ hst
      | waiting h t cont =>
          have hsync := K15Run2InvN.pcSync inv r₀ l₀
          rw [hpc0] at hsync
          obtain ⟨hfLt, rfl, rfl, _⟩ := hsync
          let k : Fin 16 := ⟨K15Run2InvN.fired inv r₀ l₀, hfLt⟩
          have hact : (k15TwoEmN N r₀ l₀ k).actor = laneAgentN r₀ l₀ := k15TwoEmN_actor N r₀ l₀ k
          have hacc := k15TwoEmN_accessible w segs r₀ l₀ k
          have hnif := k15Run2InvN_not_inFlight inv
          obtain ⟨j, hj⟩ : ∃ j, K15Run2InvN.fired inv r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 16 := by omega
          have hkEq : k = ⟨j, hjl⟩ := Fin.ext hj
          have hfireStep : ∀ {mem pend rv},
              Fire (k15TwoRoundLaunchN N w segs) f.toMachine (k15TwoEmN N r₀ l₀ k) mem pend rv →
              False := fun hf => by
            obtain ⟨d, hst⟩ :=
              k15_fire_step_of_fire hpc0 hact hacc hnif (K15Run2InvN.pendingEmpty inv) hf
            exact hterm _ _ hst
          rw [hkEq] at hfireStep
          interval_cases j
          all_goals simp only [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, List.cons_append,
            List.nil_append, List.getElem_cons_zero, List.getElem_cons_succ] at hfireStep
          · exact hfireStep (Fire.store _ _ _ _)
          · have hfl := K15Run2InvN.flag0Val inv l₀ r₀
            have hge1 : 1 ≤ K15Run2InvN.fired inv l₀ r₀ := by have := hminLe l₀ r₀; omega
            have hle8 : K15Run2InvN.fired inv l₀ r₀ ≤ 8 := by
              by_contra hgt
              obtain ⟨h5, _⟩ := K15Run2InvN.ld1r1Order inv l₀ r₀ (by omega)
              omega
            have h1 : (if K15Run2InvN.fired inv l₀ r₀ = 0 then 0
                else if K15Run2InvN.fired inv l₀ r₀ ≤ 8 then 1 else 2) = 1 := by
              split_ifs <;> omega
            rw [h1] at hfl
            exact hfireStep (Fire.wait _ (.word (flagAddrN r₀ (0 + l₀.val))) .eq 1
              (.atomic .sys .acquire) 1 (by simpa [Machine.count?] using hfl) rfl)
          · exact hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase0Val inv r₀))
          · have hph := K15Run2InvN.phase0Val inv r₀
            have hgeN : N * 1 ≤ ∑ u : Fin N, phaseContrib (K15Run2InvN.fired inv r₀ u) := by
              calc N * 1 = ∑ _u : Fin N, 1 := by simp
                _ ≤ ∑ u : Fin N, phaseContrib (K15Run2InvN.fired inv r₀ u) := by
                    apply Finset.sum_le_sum; intro u _
                    have hu := hminLe r₀ u
                    unfold phaseContrib; split_ifs <;> omega
            exact hfireStep (Fire.wait _ (phaseCounterN r₀ 0) .ge (N * 1)
              (.atomic .cta .acquire) _ hph hgeN)
          · exact hfireStep (Fire.store _ _ _ _)
          · have hfl := K15Run2InvN.flag1Val inv l₀ r₀
            have hge5 : 5 ≤ K15Run2InvN.fired inv l₀ r₀ := by have := hminLe l₀ r₀; omega
            have hle12 : K15Run2InvN.fired inv l₀ r₀ ≤ 12 := by
              by_contra hgt
              obtain ⟨h9, _⟩ := K15Run2InvN.ld0r2Order inv l₀ r₀ (by omega)
              omega
            have h1 : (if K15Run2InvN.fired inv l₀ r₀ ≤ 4 then 0
                else if K15Run2InvN.fired inv l₀ r₀ ≤ 12 then 1 else 2) = 1 := by
              split_ifs <;> omega
            rw [h1] at hfl
            exact hfireStep (Fire.wait _ (.word (flagAddrN r₀ (N + l₀.val))) .eq 1
              (.atomic .sys .acquire) 1 (by simpa [Machine.count?] using hfl) rfl)
          · exact hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase0Val inv r₀))
          · have hph := K15Run2InvN.phase0Val inv r₀
            have hge2N : N * 2 ≤ ∑ u : Fin N, phaseContrib (K15Run2InvN.fired inv r₀ u) := by
              calc N * 2 = ∑ _u : Fin N, 2 := by simp
                _ ≤ ∑ u : Fin N, phaseContrib (K15Run2InvN.fired inv r₀ u) := by
                    apply Finset.sum_le_sum; intro u _
                    have hu := hminLe r₀ u
                    unfold phaseContrib; split_ifs <;> omega
            exact hfireStep (Fire.wait _ (phaseCounterN r₀ 0) .ge (N * 2)
              (.atomic .cta .acquire) _ hph hge2N)
          · exact hfireStep (Fire.store _ _ _ _)
          · have hfl := K15Run2InvN.flag0Val inv l₀ r₀
            have hge9 : 9 ≤ K15Run2InvN.fired inv l₀ r₀ := by have := hminLe l₀ r₀; omega
            have h2 : (if K15Run2InvN.fired inv l₀ r₀ = 0 then 0
                else if K15Run2InvN.fired inv l₀ r₀ ≤ 8 then 1 else 2) = 2 := by
              split_ifs <;> omega
            rw [h2] at hfl
            exact hfireStep (Fire.wait _ (.word (flagAddrN r₀ (0 + l₀.val))) .eq 2
              (.atomic .sys .acquire) 2 (by simpa [Machine.count?] using hfl) rfl)
          · exact hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase1Val inv r₀))
          · have hph := K15Run2InvN.phase1Val inv r₀
            have hgeN : N * 1 ≤ ∑ u : Fin N, phaseContrib2 (K15Run2InvN.fired inv r₀ u) := by
              calc N * 1 = ∑ _u : Fin N, 1 := by simp
                _ ≤ ∑ u : Fin N, phaseContrib2 (K15Run2InvN.fired inv r₀ u) := by
                    apply Finset.sum_le_sum; intro u _
                    have hu := hminLe r₀ u
                    unfold phaseContrib2; split_ifs <;> omega
            exact hfireStep (Fire.wait _ (phaseCounterN r₀ 1) .ge (N * 1)
              (.atomic .cta .acquire) _ hph hgeN)
          · exact hfireStep (Fire.store _ _ _ _)
          · have hfl := K15Run2InvN.flag1Val inv l₀ r₀
            have hge13 : 13 ≤ K15Run2InvN.fired inv l₀ r₀ := by have := hminLe l₀ r₀; omega
            have h2 : (if K15Run2InvN.fired inv l₀ r₀ ≤ 4 then 0
                else if K15Run2InvN.fired inv l₀ r₀ ≤ 12 then 1 else 2) = 2 := by
              split_ifs <;> omega
            rw [h2] at hfl
            exact hfireStep (Fire.wait _ (.word (flagAddrN r₀ (N + l₀.val))) .eq 2
              (.atomic .sys .acquire) 2 (by simpa [Machine.count?] using hfl) rfl)
          · exact hfireStep (Fire.bump _ _ _ (fun _ => K15Run2InvN.phase1Val inv r₀))
          · have hph := K15Run2InvN.phase1Val inv r₀
            have hge2N : N * 2 ≤ ∑ u : Fin N, phaseContrib2 (K15Run2InvN.fired inv r₀ u) := by
              calc N * 2 = ∑ _u : Fin N, 2 := by simp
                _ ≤ ∑ u : Fin N, phaseContrib2 (K15Run2InvN.fired inv r₀ u) := by
                    apply Finset.sum_le_sum; intro u _
                    have hu := hminLe r₀ u
                    unfold phaseContrib2; split_ifs <;> omega
            exact hfireStep (Fire.wait _ (phaseCounterN r₀ 1) .ge (N * 2)
              (.atomic .cta .acquire) _ hph hge2N)

/-! ## 6. Data-race freedom (`DRF`) for one-round and two-round symbolic-`N` launches -/

private theorem segment_access_elim {a : Agent} {rd wr : Set Addr} {p : Addr}
    {k : AccessKind} {m : Mode} (h : (Occurrence.segment a rd wr).access p k m) :
    (k = .load ∧ m = .plain ∧ p ∈ rd) ∨ (k = .store ∧ m = .plain ∧ p ∈ wr) := by
  cases k <;> cases m <;> simp [Occurrence.access] at h
  · exact Or.inl ⟨rfl, rfl, h⟩
  · exact Or.inr ⟨rfl, rfl, h⟩

private theorem k15RoundEmN_access_sys_flag {N epoch target : Nat} {r l : Fin N} {k : Fin 8}
    {p : Addr} {ak : AccessKind} {m : Mode}
    (hmem : (ak, p, m) ∈ (k15RoundEmN N epoch target r l k).event.accesses) :
    (∃ o, m = .atomic .sys o) ∧ (∃ r' : Fin N, ∃ idx : Nat, p = flagAddrN r' idx) := by
  obtain ⟨j, hj⟩ : ∃ j, k.val = j := ⟨_, rfl⟩
  have hjl : j < 8 := by have := k.isLt; omega
  have hk : k = ⟨j, hjl⟩ := Fin.ext hj
  rw [hk] at hmem
  interval_cases j <;>
    simp [k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses, phaseCounterN] at hmem
  all_goals try (rcases hmem with ⟨_, rfl, rfl⟩; exact ⟨⟨_, rfl⟩, ⟨_, _, rfl⟩⟩)

private theorem k15TwoEmN_access_sys_flag {N : Nat} {r l : Fin N} {k : Fin 16}
    {p : Addr} {ak : AccessKind} {m : Mode}
    (hmem : (ak, p, m) ∈ (k15TwoEmN N r l k).event.accesses) :
    (∃ o, m = .atomic .sys o) ∧ (∃ r' : Fin N, ∃ idx : Nat, p = flagAddrN r' idx) := by
  obtain ⟨j, hj⟩ : ∃ j, k.val = j := ⟨_, rfl⟩
  have hjl : j < 16 := by have := k.isLt; omega
  have hk : k = ⟨j, hjl⟩ := Fin.ext hj
  rw [hk] at hmem
  interval_cases j <;>
    simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses, phaseCounterN] at hmem
  all_goals try (rcases hmem with ⟨_, rfl, rfl⟩; exact ⟨⟨_, rfl⟩, ⟨_, _, rfl⟩⟩)

private theorem k15Run1N_segment_reads_empty {N : Nat} {w : CellWrites} {init : DistState}
    (hzero : FlagsInitZeroN N init) {sched : Schedule} {final : Config (K15StateN N)}
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final) :
    ∀ x ∈ final.history, ∀ a rd wr, x = .segment a rd wr → rd = ∅ := by
  suffices hgo : ∀ pre s rest f,
      Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) pre s →
      Run (k15CursorLaunchN N w) s rest f →
      (∀ x ∈ s.history, ∀ a rd wr, x = .segment a rd wr → rd = ∅) →
      (∀ x ∈ f.history, ∀ a rd wr, x = .segment a rd wr → rd = ∅) by
    exact hgo [] _ sched final (.nil _) hrun (fun _ hx => by simp [Launch.initial] at hx)
  intro pre s rest f hpre hrest hinv
  induction hrest generalizing pre with
  | nil => exact hinv
  | @cons s t u ch cs hst hrest' ih =>
      apply ih (pre ++ [ch]) (run_snocN hpre hst)
      obtain ⟨inv⟩ := k15Run1InvN_run hzero hpre
      cases hst with
      | @segment a st seg mem atPC code _ _ _ =>
          intro x hx b rd wr heq
          simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hinv x hx b rd wr heq
          · injection heq with _ hrd _
            obtain ⟨r, l, rfl⟩ := K15Run1InvN.liveOnly inv a (by simp [atPC])
            rw [← hrd, code, k15CursorLaunchN_segment]
            exact agentProgramLocal_segment_reads_emptyN r l st.cursor_readFree s.mem
      | fire _ _ events =>
          intro x hx b rd wr heq
          rw [fireGroup_history_eq events] at hx
          simp only [List.mem_append, List.mem_map] at hx
          rcases hx with hx | ⟨_, _, hne⟩
          · exact hinv x hx b rd wr heq
          · rw [heq] at hne; cases hne
      | deliver pend =>
          rw [K15Run1InvN.pendingEmpty inv] at pend; simp at pend

/-- Candidate signed theorem (`#1940`): the symbolic-`N` single-round K15 cursor launch
is data-race-free (`DRF`) from every `FlagsInitZeroN N init`. Every internal segment has
empty read and write footprints, and every issued memory access is `.atomic .sys`. -/
theorem k15CursorLaunchN_drf (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    DRF (k15CursorLaunchN N w) init := by
  intro sched final hrun
  rintro ⟨i, j, x, y, p, k, k', m, m', _, hxi, hyj, hax, hay, _, hnotAtom, _⟩
  obtain ⟨inv⟩ := k15Run1InvN_run hzero hrun
  have hsegEmpty := k15Run1N_segment_reads_empty hzero hrun
  have hiLt : i < final.history.length := (List.getElem?_eq_some_iff.mp hxi).1
  have hjLt : j < final.history.length := (List.getElem?_eq_some_iff.mp hyj).1
  have hxSys : ∃ o, m = .atomic .sys o := by
    rcases K15Run1InvN.histClassify inv i hiLt x hxi with ⟨r, l, rd, rfl⟩ | ⟨r, l, ki, _, rfl⟩
    · have hrd : rd = ∅ := hsegEmpty _ (List.mem_of_getElem? hxi) _ rd ∅ rfl
      rw [hrd] at hax
      rcases segment_access_elim hax with ⟨_, _, hmem⟩ | ⟨_, _, hmem⟩ <;> simp at hmem
    · exact (k15RoundEmN_access_sys_flag hax).1
  have hySys : ∃ o, m' = .atomic .sys o := by
    rcases K15Run1InvN.histClassify inv j hjLt y hyj with ⟨r, l, rd, rfl⟩ | ⟨r, l, kj, _, rfl⟩
    · have hrd : rd = ∅ := hsegEmpty _ (List.mem_of_getElem? hyj) _ rd ∅ rfl
      rw [hrd] at hay
      rcases segment_access_elim hay with ⟨_, _, hmem⟩ | ⟨_, _, hmem⟩ <;> simp at hmem
    · exact (k15RoundEmN_access_sys_flag hay).1
  obtain ⟨o1, rfl⟩ := hxSys
  obtain ⟨o2, rfl⟩ := hySys
  exact hnotAtom ⟨trivial, trivial⟩

/-! ### Two-round segment classification and prefix 5-hop HB for `k15TwoRoundLaunchN_drf` -/

private theorem issuedCountN_take_eq_of_pos {a : Agent} {h : History} {fired : Nat}
    {pos : Fin fired → Nat}
    (hposLt : ∀ k, pos k < h.length)
    (hposMono : ∀ k₁ k₂, k₁.val < k₂.val → pos k₁ < pos k₂)
    (hposMatch : ∀ k, ∃ e, h[pos k]? = some (.issued a e))
    (honly : ∀ idx < h.length, ∀ e, h[idx]? = some (.issued a e) → ∃ k, idx = pos k)
    (m : Nat) :
    issuedCountN a (h.take m) =
      ((List.finRange fired).filter (fun k => decide (pos k < m))).length := by
  let p : Occurrence → Bool := fun x => match x with
    | .issued a' _ => decide (a' = a)
    | _ => Bool.false
  show (h.take m).countP p = _
  induction m with
  | zero => simp
  | succ m ih =>
      by_cases hlt : m < h.length
      · have hget : h[m]? = some h[m] := List.getElem?_eq_getElem hlt
        rw [List.take_add_one, hget, Option.toList_some, List.countP_append, ih]
        cases hx : h[m] with
        | segment _ _ _ | delivered _ _ _ =>
            have hnone : ∀ k : Fin fired, pos k ≠ m := by
              intro k heq; obtain ⟨e, he⟩ := hposMatch k; rw [heq, hget, hx] at he; cases he
            have hfilt : (List.finRange fired).filter (fun k => decide (pos k < m + 1)) =
                (List.finRange fired).filter (fun k => decide (pos k < m)) := by
              apply List.filter_congr; intro k _
              have hne := hnone k
              by_cases hkm : pos k < m <;> simp [hkm, show (pos k < m + 1) ↔ (pos k < m) by omega]
            rw [hfilt]; simp [p]
        | issued b e =>
            by_cases hba : b = a
            · subst hba
              obtain ⟨k₀, hk₀⟩ := honly m hlt e (by rw [hget, hx])
              have huniq : ∀ k : Fin fired, pos k = m → k = k₀ := by
                intro k hkm; by_contra hne
                rcases lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt' | hgt'
                · have := hposMono k k₀ hlt'; omega
                · have := hposMono k₀ k hgt'; omega
              have hstep : ∀ (ls : List (Fin fired)), ls.Nodup →
                  (ls.filter (fun k => decide (pos k < m + 1))).length =
                  (ls.filter (fun k => decide (pos k < m))).length + if k₀ ∈ ls then 1 else 0 := by
                intro ls hnd
                induction ls with
                | nil => simp
                | cons hd tl ihtl =>
                    obtain ⟨hnot, hnd'⟩ := List.nodup_cons.mp hnd
                    have hi := ihtl hnd'
                    by_cases heq : hd = k₀
                    · subst heq
                      simp only [List.filter_cons, decide_eq_true (show pos hd < m + 1 by omega),
                        decide_eq_false (show ¬ (pos hd < m) by omega), ↓reduceIte,
                        Bool.false_eq_true, List.length_cons, List.mem_cons, true_or, hnot] at hi ⊢
                      omega
                    · have hne : pos hd ≠ m := fun h => heq (huniq hd h)
                      have hne' : k₀ ≠ hd := Ne.symm heq
                      by_cases hkm : pos hd < m
                      · simp only [List.filter_cons, decide_eq_true (show pos hd < m + 1 by omega),
                          decide_eq_true hkm, ↓reduceIte, List.length_cons, List.mem_cons, hne',
                          false_or]
                        omega
                      · simp only [List.filter_cons, decide_eq_false (show ¬ (pos hd < m + 1) by omega),
                          decide_eq_false hkm, Bool.false_eq_true, ↓reduceIte, List.mem_cons, hne',
                          false_or]
                        exact hi
              have hlen := hstep (List.finRange fired) (List.nodup_finRange fired)
              simp only [p, decide_true, List.countP_cons, List.countP_nil, ↓reduceIte,
                List.mem_finRange] at hlen ⊢
              omega
            · have hnone : ∀ k : Fin fired, pos k ≠ m := by
                intro k heq; obtain ⟨e', he'⟩ := hposMatch k; rw [heq, hget, hx] at he'
                injection he' with hi; injection hi with hb; exact hba hb
              have hfilt : (List.finRange fired).filter (fun k => decide (pos k < m + 1)) =
                  (List.finRange fired).filter (fun k => decide (pos k < m)) := by
                apply List.filter_congr; intro k _
                have hne := hnone k
                by_cases hkm : pos k < m <;> simp [hkm, show (pos k < m + 1) ↔ (pos k < m) by omega]
              rw [hfilt]; simp [p, hba]
      · have htake : h.take (m + 1) = h.take m := by
          rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
        rw [htake, ih]
        have hfilt : (List.finRange fired).filter (fun k => decide (pos k < m + 1)) =
            (List.finRange fired).filter (fun k => decide (pos k < m)) := by
          apply List.filter_congr; intro k _
          have := hposLt k
          simp [show pos k < m by omega, show pos k < m + 1 by omega]
        rw [hfilt]

private theorem pos_bounds_of_take_count {fired n idx : Nat} {pos : Fin fired → Nat}
    (hposMono : ∀ k₁ k₂, k₁.val < k₂.val → pos k₁ < pos k₂)
    (hnotPos : ∀ k : Fin fired, pos k ≠ idx)
    (hcnt : ((List.finRange fired).filter (fun k => decide (pos k < idx))).length = n) :
    n ≤ fired ∧
    (∀ k : Fin fired, k.val < n → pos k < idx) ∧
    (∀ k : Fin fired, n ≤ k.val → idx < pos k) := by
  have hle : n ≤ fired := by
    rw [← hcnt]
    exact (List.length_filter_le _ _).trans (by simp)
  have hlt : ∀ k : Fin fired, k.val < n → pos k < idx := by
    intro k hk
    by_contra hge
    have hall : ∀ j : Fin fired, pos j < idx → j.val < k.val := by
      intro j hj
      by_contra hjk
      rcases eq_or_lt_of_le (Nat.le_of_not_lt hjk) with heq | hlt'
      · have : k = j := Fin.ext heq; subst this; exact hge hj
      · have := hposMono k j hlt'; omega
    have hsub : ((List.finRange fired).filter (fun j => decide (pos j < idx))).map Fin.val ⊆
        List.range k.val := by
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
      have hjLt := of_decide_eq_true (List.mem_filter.mp hj).2
      exact List.mem_range.mpr (hall j hjLt)
    have hnd : (((List.finRange fired).filter (fun j => decide (pos j < idx))).map Fin.val).Nodup :=
      List.Nodup.map Fin.val_injective ((List.nodup_finRange _).filter _)
    have hlen := (hnd.subperm hsub).length_le
    simp only [List.length_map, hcnt, List.length_range] at hlen
    omega
  have hgt : ∀ k : Fin fired, n ≤ k.val → idx < pos k := by
    intro k hk
    by_contra hle'
    have hlt' : pos k < idx := lt_of_le_of_ne (Nat.le_of_not_lt hle') (hnotPos k)
    have hsub : List.range (k.val + 1) ⊆
        ((List.finRange fired).filter (fun j => decide (pos j < idx))).map Fin.val := by
      intro x hx
      have hxk : x < k.val + 1 := List.mem_range.mp hx
      have hxf : x < fired := by omega
      refine List.mem_map.mpr ⟨⟨x, hxf⟩, List.mem_filter.mpr ⟨List.mem_finRange _, decide_eq_true ?_⟩, rfl⟩
      rcases eq_or_lt_of_le (Nat.lt_succ_iff.mp hxk) with rfl | hlt''
      · exact hlt'
      · exact lt_trans (hposMono ⟨x, hxf⟩ k hlt'') hlt'
    have hlen := (List.nodup_range.subperm hsub).length_le
    simp only [List.length_range, List.length_map, hcnt] at hlen
    omega
  exact ⟨hle, hlt, hgt⟩

/-- Classify every `.segment` occurrence in a reachable two-round history as either empty
(internal `round1`/`round2` cut) or one of the three caller phases (`pre`, `mid`, `post`)
tagged by `issuedCountN (laneAgentN r l) (history.take idx) ∈ {0, 8, 16}`. -/
private theorem k15Run2N_segment_classify {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} (hzero : FlagsInitZeroN N init)
    {sched : Schedule} {final : Config (K15TwoRoundStateN N)}
    (hrun : Run (k15TwoRoundLaunchN N w segs)
      ((k15TwoRoundLaunchN N w segs).initial init) sched final) :
    ∀ idx < final.history.length, ∀ a rd wr, final.history[idx]? = some (.segment a rd wr) →
      ∃ r l : Fin N, a = laneAgentN r l ∧
        ((rd = ∅ ∧ wr = ∅) ∨
         (issuedCountN (laneAgentN r l) (final.history.take idx) = 0 ∧
           ∃ σ, rd = (segs.preSeg r l).reads σ ∧ wr = (segs.preSeg r l).writes σ) ∨
         (issuedCountN (laneAgentN r l) (final.history.take idx) = 8 ∧
           ∃ σ, rd = (segs.midSeg r l).reads σ ∧ wr = (segs.midSeg r l).writes σ) ∨
         (issuedCountN (laneAgentN r l) (final.history.take idx) = 16 ∧
           ∃ σ, rd = (segs.postSeg r l).reads σ ∧ wr = (segs.postSeg r l).writes σ)) := by
  suffices hgo : ∀ pre s rest f,
      Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) pre s →
      Run (k15TwoRoundLaunchN N w segs) s rest f →
      (∀ idx < s.history.length, ∀ a rd wr, s.history[idx]? = some (.segment a rd wr) →
        ∃ r l : Fin N, a = laneAgentN r l ∧
          ((rd = ∅ ∧ wr = ∅) ∨
           (issuedCountN (laneAgentN r l) (s.history.take idx) = 0 ∧
             ∃ σ, rd = (segs.preSeg r l).reads σ ∧ wr = (segs.preSeg r l).writes σ) ∨
           (issuedCountN (laneAgentN r l) (s.history.take idx) = 8 ∧
             ∃ σ, rd = (segs.midSeg r l).reads σ ∧ wr = (segs.midSeg r l).writes σ) ∨
           (issuedCountN (laneAgentN r l) (s.history.take idx) = 16 ∧
             ∃ σ, rd = (segs.postSeg r l).reads σ ∧ wr = (segs.postSeg r l).writes σ))) →
      (∀ idx < f.history.length, ∀ a rd wr, f.history[idx]? = some (.segment a rd wr) →
        ∃ r l : Fin N, a = laneAgentN r l ∧
          ((rd = ∅ ∧ wr = ∅) ∨
           (issuedCountN (laneAgentN r l) (f.history.take idx) = 0 ∧
             ∃ σ, rd = (segs.preSeg r l).reads σ ∧ wr = (segs.preSeg r l).writes σ) ∨
           (issuedCountN (laneAgentN r l) (f.history.take idx) = 8 ∧
             ∃ σ, rd = (segs.midSeg r l).reads σ ∧ wr = (segs.midSeg r l).writes σ) ∨
           (issuedCountN (laneAgentN r l) (f.history.take idx) = 16 ∧
             ∃ σ, rd = (segs.postSeg r l).reads σ ∧ wr = (segs.postSeg r l).writes σ))) by
    exact hgo [] _ sched final (.nil _) hrun (fun _ hlt => by simp [Launch.initial] at hlt)
  intro pre s rest f hpre hrest hinv
  induction hrest generalizing pre with
  | nil => exact hinv
  | @cons s t u ch cs hst hrest' ih =>
      apply ih (pre ++ [ch]) (run_snocN hpre hst)
      obtain ⟨inv⟩ := k15Run2InvN_run hzero hpre
      cases hst with
      | @segment a st seg mem atPC code _ _ _ =>
          intro idx hlt b rd wr hget
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt0 : idx < s.history.length
          · rw [List.getElem?_append_left hlt0] at hget
            rw [List.take_append_of_le_length (le_of_lt hlt0)]
            exact hinv idx hlt0 b rd wr hget
          · have heq : idx = s.history.length := by omega
            subst heq
            rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
              Option.some.injEq] at hget
            injection hget with hb hrd hwr
            obtain ⟨r, l, rfl⟩ := K15Run2InvN.liveOnly inv a (by simp [atPC])
            have htake : (s.history ++ [Occurrence.segment (laneAgentN r l) (seg.reads s.mem) (seg.writes s.mem)]).take
                s.history.length = s.history := by
              rw [List.take_append_of_le_length (le_refl _), List.take_length]
            have hsync := K15Run2InvN.pcSync inv r l
            rw [atPC] at hsync
            refine ⟨r, l, hb.symm, ?_⟩
            rw [htake, ← k15Run2InvN_fired_eq inv r l]
            rw [← hrd, ← hwr, code, k15TwoRoundLaunchN_prog]
            cases st with
            | pre r' l' =>
                rcases hsync with ⟨rfl, rfl, hf0⟩
                right; left
                exact ⟨hf0, s.mem, rfl, rfl⟩
            | round1 r' l' _ cur hrf _ =>
                rcases hsync with ⟨hr', hl', _, _, _, s₀, n, agree, hcut, hassign⟩
                subst r'; subst l'
                left
                have hrd0 : ((agentProgramLocal (k15LaneArgsN N r l)).segment cur).reads s.mem = ∅ :=
                  agentProgramLocal_segment_reads_emptyN r l hrf s.mem
                have hwr0 : ((agentProgramLocal (k15LaneArgsN N r l)).segment cur).writes s.mem = ∅ := by
                  have hdrop : (k15RoundGroupsN N 0 1 r l).drop (K15Run2InvN.fired inv r l) =
                      (k15RoundEmN N 0 1 r l ⟨K15Run2InvN.fired inv r l, by omega⟩, []) ::
                        (k15RoundGroupsN N 0 1 r l).drop (K15Run2InvN.fired inv r l + 1) := by
                    rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
                    congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r l ⟨K15Run2InvN.fired inv r l, by omega⟩)
                  rw [hdrop] at hcut
                  ext p
                  exact ⟨(agentProgramLocal_step_of_cutsN hrf agree hcut hassign).1 p, False.elim⟩
                exact ⟨hrd0, hwr0⟩
            | mid r' l' =>
                rcases hsync with ⟨hr', hl', hf8⟩
                subst r'; subst l'
                right; right; left
                exact ⟨hf8, s.mem, rfl, rfl⟩
            | round2 r' l' _ cur hrf _ =>
                rcases hsync with ⟨hr', hl', _, _, _, s₀, n, agree, hcut, hassign⟩
                subst r'; subst l'
                left
                have hrd0 : ((agentProgramLocal (k15LaneArgsN N r l)).segment cur).reads s.mem = ∅ :=
                  agentProgramLocal_segment_reads_emptyN r l hrf s.mem
                have hwr0 : ((agentProgramLocal (k15LaneArgsN N r l)).segment cur).writes s.mem = ∅ := by
                  have hdrop : (k15RoundGroupsN N 0 2 r l).drop (K15Run2InvN.fired inv r l - 8) =
                      (k15RoundEmN N 0 2 r l ⟨K15Run2InvN.fired inv r l - 8, by omega⟩, []) ::
                        (k15RoundGroupsN N 0 2 r l).drop (K15Run2InvN.fired inv r l - 8 + 1) := by
                    rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
                    congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 2 r l ⟨K15Run2InvN.fired inv r l - 8, by omega⟩)
                  rw [hdrop] at hcut
                  ext p
                  exact ⟨(agentProgramLocal_step_of_cutsN hrf agree hcut hassign).1 p, False.elim⟩
                exact ⟨hrd0, hwr0⟩
            | post r' l' =>
                rcases hsync with ⟨hr', hl', hf16⟩
                subst r'; subst l'
                right; right; right
                exact ⟨hf16, s.mem, rfl, rfl⟩
      | fire _ _ events =>
          intro idx hlt b rd wr hget
          have hhist := fireGroup_history_eq events
          rw [hhist] at hlt hget ⊢
          by_cases hlt0 : idx < s.history.length
          · rw [List.getElem?_append_left hlt0] at hget
            rw [List.take_append_of_le_length (le_of_lt hlt0)]
            exact hinv idx hlt0 b rd wr hget
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt0)] at hget
            have hmem := List.mem_of_getElem? hget
            simp at hmem
      | deliver pend =>
          rw [K15Run2InvN.pendingEmpty inv] at pend; simp at pend

private theorem k15TwoEmN_extendsRelease {N : Nat} {r' l' : Fin N} {k' : Fin 16} {p : Addr}
    (h0 : k'.val = 0 → flagAddrN l' (0 + r'.val) ≠ p)
    (h4 : k'.val = 4 → flagAddrN l' (N + r'.val) ≠ p)
    (h8 : k'.val = 8 → flagAddrN l' (0 + r'.val) ≠ p)
    (h12 : k'.val = 12 → flagAddrN l' (N + r'.val) ≠ p) :
    (Occurrence.issued (laneAgentN r' l') (k15TwoEmN N r' l' k')).extendsRelease (.word p) := by
  by_cases hlt : k'.val < 8
  · have hEq : k15TwoEmN N r' l' k' = k15RoundEmN N 0 1 r' l' ⟨k'.val, hlt⟩ := by
      simp [k15TwoEmN, hlt]
    rw [hEq]
    exact k15EmN_extendsRelease (fun h => h0 h) (fun h => h4 h)
  · have hEq : k15TwoEmN N r' l' k' = k15RoundEmN N 1 2 r' l' ⟨k'.val - 8, by omega⟩ := by
      simp [k15TwoEmN, hlt]
    rw [hEq]
    exact k15EmN_extendsRelease (fun h => h8 (by dsimp at h; omega)) (fun h => h12 (by dsimp at h; omega))

/-- Prefix 5-hop HB for round 1 of `k15TwoRoundLaunchN` on ANY reachable prefix where
`8 ≤ K15Run2InvN.fired inv r₂ t₂` (without requiring `Complete final`). -/
private theorem k15Run2InvN_round1_prefix_hb {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} {sched : Schedule} {c : Config (K15TwoRoundStateN N)}
    (inv : K15Run2InvN N w segs init sched c)
    (r₁ t₁ r₂ t₂ : Fin N) (p : Addr) (h8 : 8 ≤ K15Run2InvN.fired inv r₂ t₂)
    {iBefore iAfter : Nat}
    (hiLe : ∀ h2 : 2 < K15Run2InvN.fired inv r₁ t₁, iBefore ≤ K15Run2InvN.pos inv r₁ t₁ ⟨2, h2⟩)
    (hiProg : (c.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁))
    (hjGe : K15Run2InvN.pos inv r₂ t₂ ⟨7, by omega⟩ ≤ iAfter)
    (hjProg : (c.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂)) :
    HB (k15TwoRoundLaunchN N w segs) c.history p iBefore iAfter := by
  have hw1 := K15Run2InvN.wait1r1Order inv r₂ t₂ h8
  obtain ⟨h7_r2r1, hpos_r2r1_6_lt_7⟩ := hw1 r₁
  obtain ⟨h5_r1r2, hpos_r1r2_4_lt_5⟩ := K15Run2InvN.ld1r1Order inv r₂ r₁ (by omega)
  have hw0 := K15Run2InvN.wait0r1Order inv r₁ r₂ (by omega)
  obtain ⟨h3_r1t1, hpos_r1t1_2_lt_3⟩ := hw0 t₁
  have hlt1 : K15Run2InvN.pos inv r₁ t₁ ⟨2, by omega⟩ < K15Run2InvN.pos inv r₁ r₂ ⟨3, by omega⟩ :=
    hpos_r1t1_2_lt_3
  have hlt2 : K15Run2InvN.pos inv r₁ r₂ ⟨3, by omega⟩ < K15Run2InvN.pos inv r₁ r₂ ⟨4, by omega⟩ :=
    K15Run2InvN.posMono inv r₁ r₂ ⟨3, by omega⟩ ⟨4, by omega⟩ (by dsimp; omega)
  have hlt3 : K15Run2InvN.pos inv r₁ r₂ ⟨4, by omega⟩ < K15Run2InvN.pos inv r₂ r₁ ⟨5, by omega⟩ :=
    hpos_r1r2_4_lt_5
  have hlt4 : K15Run2InvN.pos inv r₂ r₁ ⟨5, by omega⟩ < K15Run2InvN.pos inv r₂ r₁ ⟨6, by omega⟩ :=
    K15Run2InvN.posMono inv r₂ r₁ ⟨5, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
  have hlt5 : K15Run2InvN.pos inv r₂ r₁ ⟨6, by omega⟩ < K15Run2InvN.pos inv r₂ t₂ ⟨7, by omega⟩ :=
    hpos_r2r1_6_lt_7
  have honly0 : ∀ (r : Fin N) (idx : Nat), idx < c.history.length → ∀ x, c.history[idx]? = some x →
      ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = phaseCounterN r 0 →
        ∃ la : Fin N,
          ((∃ h2 : 2 < K15Run2InvN.fired inv r la, idx = K15Run2InvN.pos inv r la ⟨2, h2⟩) ∨
           (∃ h6 : 6 < K15Run2InvN.fired inv r la, idx = K15Run2InvN.pos inv r la ⟨6, h6⟩)) ∧
          ae = (laneAgentN r la, .bump ⟨phaseCounterN r 0, .add, 1, .atomic .cta .release⟩) := by
    intro r idx hlt x hx ae hae b hb hbc
    rcases K15Run2InvN.histClassify inv idx hlt x hx with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
    · simp [Occurrence.event?] at hae
    · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
      obtain ⟨j, hj⟩ : ∃ j, k'.val = j := ⟨_, rfl⟩
      have hjl : j < 16 := by have := K15Run2InvN.firedLe inv r' l'; have := k'.isLt; omega
      have hkEq : (⟨k'.val, by have := K15Run2InvN.firedLe inv r' l'; omega⟩ : Fin 16) = ⟨j, hjl⟩ :=
        Fin.ext hj
      rw [hkEq] at hb
      interval_cases j <;>
        simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?, phaseCounterN] at hb hbc
      · subst hb; simp only [Counter.phase.injEq, Cta.mk.injEq] at hbc
        have hrEq : r' = r := Fin.ext hbc.1.1; subst hrEq
        refine ⟨l', Or.inl ⟨by have := k'.isLt; omega, ?_⟩, ?_⟩
        · rw [hidx]; congr 1; exact Fin.ext hj
        · rw [hkEq]; rfl
      · subst hb; simp only [Counter.phase.injEq, Cta.mk.injEq] at hbc
        have hrEq : r' = r := Fin.ext hbc.1.1; subst hrEq
        refine ⟨l', Or.inr ⟨by have := k'.isLt; omega, ?_⟩, ?_⟩
        · rw [hidx]; congr 1; exact Fin.ext hj
        · rw [hkEq]; rfl
      · subst hb; simp at hbc
      · subst hb; simp at hbc
  have harr0 : ∀ (r la : Fin N) (n : Nat),
      phaseArrivalsN c.history r 0 n (laneAgentN r la) =
        (((if h2 : 2 < K15Run2InvN.fired inv r la then [K15Run2InvN.pos inv r la ⟨2, h2⟩] else []) ++
          (if h6 : 6 < K15Run2InvN.fired inv r la then [K15Run2InvN.pos inv r la ⟨6, h6⟩] else [])).filter
          (fun k => decide (k < n))).length := by
    intro r la n
    refine phaseArrivalsN_eq_of_indices ?_ ?_ ?_
    · split_ifs with h2 h6
      · have hlt := K15Run2InvN.posMono inv r la ⟨2, h2⟩ ⟨6, h6⟩ (by dsimp; omega)
        simp [Nat.ne_of_lt hlt]
      · simp
      · simp
      · simp
    · intro k hk
      split_ifs at hk <;> simp only [List.cons_append, List.append_nil, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hk
      all_goals (rcases hk with rfl | rfl <;> exact K15Run2InvN.posLt inv r la _)
    · intro k hk
      constructor
      · rintro ⟨x, hx, ae, hae, ha, hb⟩
        obtain ⟨l', hidx, haeEq⟩ := honly0 r k hk x hx ae hae
          ⟨phaseCounterN r 0, .add, 1, .atomic .cta .release⟩ hb rfl
        have hlEq : l' = la := (laneAgentN_inj (congrArg Prod.fst haeEq |>.symm.trans ha)).2
        subst hlEq
        rcases hidx with ⟨h2, rfl⟩ | ⟨h6, rfl⟩
        · simp [h2]
        · simp [h6]
      · intro hmem
        split_ifs at hmem <;> simp only [List.cons_append, List.append_nil, List.nil_append,
          List.mem_cons, List.not_mem_nil, or_false] at hmem
        all_goals (rcases hmem with rfl | rfl; all_goals exact ⟨_, K15Run2InvN.posIssued inv r la _, _, rfl, rfl, rfl⟩)
  have h1 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₁ t₁ ⟨2, by omega⟩) (K15Run2InvN.pos inv r₁ r₂ ⟨3, by omega⟩) := by
    refine k15_cta_round_hbN (t₂ := r₂) (k := 1) (k15TwoRoundLaunchN_roster N w segs r₁ ⟨0, by omega⟩)
      (by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
      (by omega) hlt1 (by rw [K15Run2InvN.posIssued inv r₁ t₁ ⟨2, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨3, by omega⟩]; simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Occurrence.event?]) ?_ ?_ ?_
    · intro x hx ae hae b hb hbc
      obtain ⟨idx, hidxLt, hxEq⟩ := List.mem_iff_getElem.mp hx
      have hidxH : idx < c.history.length := lt_of_lt_of_le hidxLt (by simp)
      have hget : c.history[idx]? = some x := by
        rw [List.getElem?_eq_getElem hidxH, ← hxEq, List.getElem_take]
      obtain ⟨la, _, haeEq⟩ := honly0 r₁ idx hidxH x hget ae hae b hb hbc
      rw [haeEq]
      exact ⟨mem_k15CtaRosterN_iff.mpr ⟨la, rfl⟩, rfl⟩
    · rw [harr0]
      have h2 : 2 < K15Run2InvN.fired inv r₁ t₁ := by omega
      by_cases h6 : 6 < K15Run2InvN.fired inv r₁ t₁
      · have hgt := K15Run2InvN.posMono inv r₁ t₁ ⟨2, h2⟩ ⟨6, h6⟩ (by dsimp; omega)
        simp only [h2, h6, ↓reduceDIte, List.cons_append, List.nil_append, List.filter_cons,
          List.filter_nil, decide_eq_true (Nat.lt_succ_self _),
          decide_eq_false (show ¬ (K15Run2InvN.pos inv r₁ t₁ ⟨6, h6⟩ < K15Run2InvN.pos inv r₁ t₁ ⟨2, h2⟩ + 1) by omega),
          Bool.false_eq_true, ↓reduceIte, List.length_cons, List.length_nil]
      · simp [h2, h6]
    · intro u
      obtain ⟨hu3, huLt⟩ := hw0 u
      rw [harr0]
      have h2 : 2 < K15Run2InvN.fired inv r₁ u := by omega
      by_cases h6 : 6 < K15Run2InvN.fired inv r₁ u
      · simp [h2, h6, huLt]
      · simp [h2, h6, huLt]
  have h2 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₁ r₂ ⟨3, by omega⟩) (K15Run2InvN.pos inv r₁ r₂ ⟨4, by omega⟩) :=
    po_hbN hlt2 (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨3, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨4, by omega⟩]; rfl)
  have h3 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₁ r₂ ⟨4, by omega⟩) (K15Run2InvN.pos inv r₂ r₁ ⟨5, by omega⟩) := by
    refine k15_flag_sync_hbN hlt3
      (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨4, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨5, by omega⟩]; rfl) ?_
    intro m x hlo hhi hxm
    have hmLt : m < c.history.length := lt_trans hhi (K15Run2InvN.posLt inv r₂ r₁ ⟨5, by omega⟩)
    rcases K15Run2InvN.histClassify inv m hmLt x hxm with ⟨_, _, _, wr, hnoFl, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
    · exact segment_extendsReleaseN (hnoFl r₂ (N + r₁.val))
    · refine k15TwoEmN_extendsRelease ?_ ?_ ?_ ?_
      all_goals intro hkeq heq
      · obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
      · obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
        have hrEq : r₁ = r' := Fin.ext (by omega)
        subst hrEq; subst hlEq
        have hkf : k' = ⟨4, by omega⟩ := Fin.ext (by dsimp at hkeq ⊢; omega)
        rw [hkf] at hidx; exact absurd hidx (Nat.ne_of_gt hlo)
      · obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
      · obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
        have hrEq : r₁ = r' := Fin.ext (by omega)
        subst hrEq; subst hlEq
        have h13 : 13 ≤ K15Run2InvN.fired inv r₁ l' := by
          have := k'.isLt; dsimp at hkeq; omega
        obtain ⟨h9, h8lt9⟩ := K15Run2InvN.ld0r2Order inv r₁ l' (by omega)
        have h5lt8 := K15Run2InvN.posMono inv l' r₁ ⟨5, by omega⟩ ⟨8, by omega⟩ (by dsimp; omega)
        have h9lt12 := K15Run2InvN.posMono inv r₁ l' ⟨9, by omega⟩ ⟨12, by omega⟩ (by dsimp; omega)
        have hkf : k' = ⟨12, by omega⟩ := Fin.ext (by dsimp at hkeq ⊢; omega)
        rw [hkf] at hidx; omega
  have h4 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₂ r₁ ⟨5, by omega⟩) (K15Run2InvN.pos inv r₂ r₁ ⟨6, by omega⟩) :=
    po_hbN hlt4 (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨5, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨6, by omega⟩]; rfl)
  have h5 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₂ r₁ ⟨6, by omega⟩) (K15Run2InvN.pos inv r₂ t₂ ⟨7, by omega⟩) := by
    refine k15_cta_round_hbN (t₂ := t₂) (k := 2) (k15TwoRoundLaunchN_roster N w segs r₂ ⟨0, by omega⟩)
      (by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
      (by omega) hlt5 (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨6, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₂ t₂ ⟨7, by omega⟩]; simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Occurrence.event?, Nat.mul_comm]) ?_ ?_ ?_
    · intro x hx ae hae b hb hbc
      obtain ⟨idx, hidxLt, hxEq⟩ := List.mem_iff_getElem.mp hx
      have hidxH : idx < c.history.length := lt_of_lt_of_le hidxLt (by simp)
      have hget : c.history[idx]? = some x := by
        rw [List.getElem?_eq_getElem hidxH, ← hxEq, List.getElem_take]
      obtain ⟨la, _, haeEq⟩ := honly0 r₂ idx hidxH x hget ae hae b hb hbc
      rw [haeEq]
      exact ⟨mem_k15CtaRosterN_iff.mpr ⟨la, rfl⟩, rfl⟩
    · rw [harr0]
      have h2 : 2 < K15Run2InvN.fired inv r₂ r₁ := by omega
      have h6 : 6 < K15Run2InvN.fired inv r₂ r₁ := by omega
      have h26 := K15Run2InvN.posMono inv r₂ r₁ ⟨2, h2⟩ ⟨6, h6⟩ (by dsimp; omega)
      simp only [h2, h6, ↓reduceDIte, List.cons_append, List.nil_append, List.filter_cons,
        List.filter_nil, decide_eq_true (Nat.lt_succ_self _),
        decide_eq_true (show K15Run2InvN.pos inv r₂ r₁ ⟨2, h2⟩ < K15Run2InvN.pos inv r₂ r₁ ⟨6, h6⟩ + 1 by omega),
        ↓reduceIte, List.length_cons, List.length_nil]
    · intro u
      obtain ⟨hu7, huLt⟩ := hw1 u
      rw [harr0]
      have h2 : 2 < K15Run2InvN.fired inv r₂ u := by omega
      have h6 : 6 < K15Run2InvN.fired inv r₂ u := by omega
      have h26 := K15Run2InvN.posMono inv r₂ u ⟨2, h2⟩ ⟨6, h6⟩ (by dsimp; omega)
      simp [h2, h6, huLt, lt_trans h26 huLt]
  have hmid := HB.trans h1 (HB.trans h2 (HB.trans h3 (HB.trans h4 h5)))
  have hpre := po_le_hbN (hiLe (by omega)) hiProg
    (by rw [K15Run2InvN.posIssued inv r₁ t₁ ⟨2, by omega⟩]; rfl) hmid
  exact hb_po_leN hpre hjGe (by rw [K15Run2InvN.posIssued inv r₂ t₂ ⟨7, by omega⟩]; rfl) hjProg

/-- Prefix 5-hop HB for round 2 of `k15TwoRoundLaunchN` on ANY reachable prefix where
`16 ≤ K15Run2InvN.fired inv r₂ t₂` (without requiring `Complete final`). -/
private theorem k15Run2InvN_round2_prefix_hb {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} {sched : Schedule} {c : Config (K15TwoRoundStateN N)}
    (inv : K15Run2InvN N w segs init sched c)
    (r₁ t₁ r₂ t₂ : Fin N) (p : Addr) (h16 : 16 ≤ K15Run2InvN.fired inv r₂ t₂)
    {iBefore iAfter : Nat}
    (hiLe : ∀ h10 : 10 < K15Run2InvN.fired inv r₁ t₁, iBefore ≤ K15Run2InvN.pos inv r₁ t₁ ⟨10, h10⟩)
    (hiProg : (c.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁))
    (hjGe : K15Run2InvN.pos inv r₂ t₂ ⟨15, by omega⟩ ≤ iAfter)
    (hjProg : (c.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂)) :
    HB (k15TwoRoundLaunchN N w segs) c.history p iBefore iAfter := by
  have hw1 := K15Run2InvN.wait1r2Order inv r₂ t₂ h16
  obtain ⟨h15_r2r1, hpos_r2r1_14_lt_15⟩ := hw1 r₁
  obtain ⟨h13_r1r2, hpos_r1r2_12_lt_13⟩ := K15Run2InvN.ld1r2Order inv r₂ r₁ (by omega)
  have hw0 := K15Run2InvN.wait0r2Order inv r₁ r₂ (by omega)
  obtain ⟨h11_r1t1, hpos_r1t1_10_lt_11⟩ := hw0 t₁
  have hlt1 : K15Run2InvN.pos inv r₁ t₁ ⟨10, by omega⟩ < K15Run2InvN.pos inv r₁ r₂ ⟨11, by omega⟩ :=
    hpos_r1t1_10_lt_11
  have hlt2 : K15Run2InvN.pos inv r₁ r₂ ⟨11, by omega⟩ < K15Run2InvN.pos inv r₁ r₂ ⟨12, by omega⟩ :=
    K15Run2InvN.posMono inv r₁ r₂ ⟨11, by omega⟩ ⟨12, by omega⟩ (by dsimp; omega)
  have hlt3 : K15Run2InvN.pos inv r₁ r₂ ⟨12, by omega⟩ < K15Run2InvN.pos inv r₂ r₁ ⟨13, by omega⟩ :=
    hpos_r1r2_12_lt_13
  have hlt4 : K15Run2InvN.pos inv r₂ r₁ ⟨13, by omega⟩ < K15Run2InvN.pos inv r₂ r₁ ⟨14, by omega⟩ :=
    K15Run2InvN.posMono inv r₂ r₁ ⟨13, by omega⟩ ⟨14, by omega⟩ (by dsimp; omega)
  have hlt5 : K15Run2InvN.pos inv r₂ r₁ ⟨14, by omega⟩ < K15Run2InvN.pos inv r₂ t₂ ⟨15, by omega⟩ :=
    hpos_r2r1_14_lt_15
  have honly1 : ∀ (r : Fin N) (idx : Nat), idx < c.history.length → ∀ x, c.history[idx]? = some x →
      ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = phaseCounterN r 1 →
        ∃ la : Fin N,
          ((∃ h10 : 10 < K15Run2InvN.fired inv r la, idx = K15Run2InvN.pos inv r la ⟨10, h10⟩) ∨
           (∃ h14 : 14 < K15Run2InvN.fired inv r la, idx = K15Run2InvN.pos inv r la ⟨14, h14⟩)) ∧
          ae = (laneAgentN r la, .bump ⟨phaseCounterN r 1, .add, 1, .atomic .cta .release⟩) := by
    intro r idx hlt x hx ae hae b hb hbc
    rcases K15Run2InvN.histClassify inv idx hlt x hx with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
    · simp [Occurrence.event?] at hae
    · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
      obtain ⟨j, hj⟩ : ∃ j, k'.val = j := ⟨_, rfl⟩
      have hjl : j < 16 := by have := K15Run2InvN.firedLe inv r' l'; have := k'.isLt; omega
      have hkEq : (⟨k'.val, by have := K15Run2InvN.firedLe inv r' l'; omega⟩ : Fin 16) = ⟨j, hjl⟩ :=
        Fin.ext hj
      rw [hkEq] at hb
      interval_cases j <;>
        simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?, phaseCounterN] at hb hbc
      · subst hb; simp at hbc
      · subst hb; simp at hbc
      · subst hb; simp only [Counter.phase.injEq, Cta.mk.injEq] at hbc
        have hrEq : r' = r := Fin.ext hbc.1.1; subst hrEq
        refine ⟨l', Or.inl ⟨by have := k'.isLt; omega, ?_⟩, ?_⟩
        · rw [hidx]; congr 1; exact Fin.ext hj
        · rw [hkEq]; rfl
      · subst hb; simp only [Counter.phase.injEq, Cta.mk.injEq] at hbc
        have hrEq : r' = r := Fin.ext hbc.1.1; subst hrEq
        refine ⟨l', Or.inr ⟨by have := k'.isLt; omega, ?_⟩, ?_⟩
        · rw [hidx]; congr 1; exact Fin.ext hj
        · rw [hkEq]; rfl
  have harr1 : ∀ (r la : Fin N) (n : Nat),
      phaseArrivalsN c.history r 1 n (laneAgentN r la) =
        (((if h10 : 10 < K15Run2InvN.fired inv r la then [K15Run2InvN.pos inv r la ⟨10, h10⟩] else []) ++
          (if h14 : 14 < K15Run2InvN.fired inv r la then [K15Run2InvN.pos inv r la ⟨14, h14⟩] else [])).filter
          (fun k => decide (k < n))).length := by
    intro r la n
    refine phaseArrivalsN_eq_of_indices ?_ ?_ ?_
    · split_ifs with h10 h14
      · have hlt := K15Run2InvN.posMono inv r la ⟨10, h10⟩ ⟨14, h14⟩ (by dsimp; omega)
        simp [Nat.ne_of_lt hlt]
      · simp
      · simp
      · simp
    · intro k hk
      split_ifs at hk <;> simp only [List.cons_append, List.append_nil, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hk
      all_goals (rcases hk with rfl | rfl <;> exact K15Run2InvN.posLt inv r la _)
    · intro k hk
      constructor
      · rintro ⟨x, hx, ae, hae, ha, hb⟩
        obtain ⟨l', hidx, haeEq⟩ := honly1 r k hk x hx ae hae
          ⟨phaseCounterN r 1, .add, 1, .atomic .cta .release⟩ hb rfl
        have hlEq : l' = la := (laneAgentN_inj (congrArg Prod.fst haeEq |>.symm.trans ha)).2
        subst hlEq
        rcases hidx with ⟨h10, rfl⟩ | ⟨h14, rfl⟩
        · simp [h10]
        · simp [h14]
      · intro hmem
        split_ifs at hmem <;> simp only [List.cons_append, List.append_nil, List.nil_append,
          List.mem_cons, List.not_mem_nil, or_false] at hmem
        all_goals (rcases hmem with rfl | rfl; all_goals exact ⟨_, K15Run2InvN.posIssued inv r la _, _, rfl, rfl, rfl⟩)
  have h1 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₁ t₁ ⟨10, by omega⟩) (K15Run2InvN.pos inv r₁ r₂ ⟨11, by omega⟩) := by
    refine k15_cta_round_hbN (t₂ := r₂) (k := 1) (k15TwoRoundLaunchN_roster N w segs r₁ ⟨1, by omega⟩)
      (by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
      (by omega) hlt1 (by rw [K15Run2InvN.posIssued inv r₁ t₁ ⟨10, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨11, by omega⟩]; simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Occurrence.event?]) ?_ ?_ ?_
    · intro x hx ae hae b hb hbc
      obtain ⟨idx, hidxLt, hxEq⟩ := List.mem_iff_getElem.mp hx
      have hidxH : idx < c.history.length := lt_of_lt_of_le hidxLt (by simp)
      have hget : c.history[idx]? = some x := by
        rw [List.getElem?_eq_getElem hidxH, ← hxEq, List.getElem_take]
      obtain ⟨la, _, haeEq⟩ := honly1 r₁ idx hidxH x hget ae hae b hb hbc
      rw [haeEq]
      exact ⟨mem_k15CtaRosterN_iff.mpr ⟨la, rfl⟩, rfl⟩
    · rw [harr1]
      have h10 : 10 < K15Run2InvN.fired inv r₁ t₁ := by omega
      by_cases h14 : 14 < K15Run2InvN.fired inv r₁ t₁
      · have hgt := K15Run2InvN.posMono inv r₁ t₁ ⟨10, h10⟩ ⟨14, h14⟩ (by dsimp; omega)
        simp only [h10, h14, ↓reduceDIte, List.cons_append, List.nil_append, List.filter_cons,
          List.filter_nil, decide_eq_true (Nat.lt_succ_self _),
          decide_eq_false (show ¬ (K15Run2InvN.pos inv r₁ t₁ ⟨14, h14⟩ < K15Run2InvN.pos inv r₁ t₁ ⟨10, h10⟩ + 1) by omega),
          Bool.false_eq_true, ↓reduceIte, List.length_cons, List.length_nil]
      · simp [h10, h14]
    · intro u
      obtain ⟨hu11, huLt⟩ := hw0 u
      rw [harr1]
      have h10 : 10 < K15Run2InvN.fired inv r₁ u := by omega
      by_cases h14 : 14 < K15Run2InvN.fired inv r₁ u
      · simp [h10, h14, huLt]
      · simp [h10, h14, huLt]
  have h2 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₁ r₂ ⟨11, by omega⟩) (K15Run2InvN.pos inv r₁ r₂ ⟨12, by omega⟩) :=
    po_hbN hlt2 (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨11, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨12, by omega⟩]; rfl)
  have h3 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₁ r₂ ⟨12, by omega⟩) (K15Run2InvN.pos inv r₂ r₁ ⟨13, by omega⟩) := by
    refine k15_flag_sync_hbN hlt3
      (by rw [K15Run2InvN.posIssued inv r₁ r₂ ⟨12, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨13, by omega⟩]; rfl) ?_
    intro m x hlo hhi hxm
    have hmLt : m < c.history.length := lt_trans hhi (K15Run2InvN.posLt inv r₂ r₁ ⟨13, by omega⟩)
    rcases K15Run2InvN.histClassify inv m hmLt x hxm with ⟨_, _, _, wr, hnoFl, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
    · exact segment_extendsReleaseN (hnoFl r₂ (N + r₁.val))
    · refine k15TwoEmN_extendsRelease ?_ ?_ ?_ ?_
      all_goals intro hkeq heq
      · obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
      · obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
        have hrEq : r₁ = r' := Fin.ext (by omega)
        subst hrEq; subst hlEq
        have h4lt12 := K15Run2InvN.posMono inv r₁ l' ⟨4, by omega⟩ ⟨12, by omega⟩ (by dsimp; omega)
        have hkf : k' = ⟨4, by omega⟩ := Fin.ext (by dsimp at hkeq ⊢; omega)
        rw [hkf] at hidx; omega
      · obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
      · obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
        have hrEq : r₁ = r' := Fin.ext (by omega)
        subst hrEq; subst hlEq
        have hkf : k' = ⟨12, by omega⟩ := Fin.ext (by dsimp at hkeq ⊢; omega)
        rw [hkf] at hidx; exact absurd hidx (Nat.ne_of_gt hlo)
  have h4 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₂ r₁ ⟨13, by omega⟩) (K15Run2InvN.pos inv r₂ r₁ ⟨14, by omega⟩) :=
    po_hbN hlt4 (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨13, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨14, by omega⟩]; rfl)
  have h5 : HB (k15TwoRoundLaunchN N w segs) c.history p
      (K15Run2InvN.pos inv r₂ r₁ ⟨14, by omega⟩) (K15Run2InvN.pos inv r₂ t₂ ⟨15, by omega⟩) := by
    refine k15_cta_round_hbN (t₂ := t₂) (k := 2) (k15TwoRoundLaunchN_roster N w segs r₂ ⟨1, by omega⟩)
      (by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
      (by omega) hlt5 (by rw [K15Run2InvN.posIssued inv r₂ r₁ ⟨14, by omega⟩]; rfl)
      (by rw [K15Run2InvN.posIssued inv r₂ t₂ ⟨15, by omega⟩]; simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Occurrence.event?, Nat.mul_comm]) ?_ ?_ ?_
    · intro x hx ae hae b hb hbc
      obtain ⟨idx, hidxLt, hxEq⟩ := List.mem_iff_getElem.mp hx
      have hidxH : idx < c.history.length := lt_of_lt_of_le hidxLt (by simp)
      have hget : c.history[idx]? = some x := by
        rw [List.getElem?_eq_getElem hidxH, ← hxEq, List.getElem_take]
      obtain ⟨la, _, haeEq⟩ := honly1 r₂ idx hidxH x hget ae hae b hb hbc
      rw [haeEq]
      exact ⟨mem_k15CtaRosterN_iff.mpr ⟨la, rfl⟩, rfl⟩
    · rw [harr1]
      have h10 : 10 < K15Run2InvN.fired inv r₂ r₁ := by omega
      have h14 : 14 < K15Run2InvN.fired inv r₂ r₁ := by omega
      have h1014 := K15Run2InvN.posMono inv r₂ r₁ ⟨10, h10⟩ ⟨14, h14⟩ (by dsimp; omega)
      simp only [h10, h14, ↓reduceDIte, List.cons_append, List.nil_append, List.filter_cons,
        List.filter_nil, decide_eq_true (Nat.lt_succ_self _),
        decide_eq_true (show K15Run2InvN.pos inv r₂ r₁ ⟨10, h10⟩ < K15Run2InvN.pos inv r₂ r₁ ⟨14, h14⟩ + 1 by omega),
        ↓reduceIte, List.length_cons, List.length_nil]
    · intro u
      obtain ⟨hu15, huLt⟩ := hw1 u
      rw [harr1]
      have h10 : 10 < K15Run2InvN.fired inv r₂ u := by omega
      have h14 : 14 < K15Run2InvN.fired inv r₂ u := by omega
      have h1014 := K15Run2InvN.posMono inv r₂ u ⟨10, h10⟩ ⟨14, h14⟩ (by dsimp; omega)
      simp [h10, h14, huLt, lt_trans h1014 huLt]
  have hmid := HB.trans h1 (HB.trans h2 (HB.trans h3 (HB.trans h4 h5)))
  have hpre := po_le_hbN (hiLe (by omega)) hiProg
    (by rw [K15Run2InvN.posIssued inv r₁ t₁ ⟨10, by omega⟩]; rfl) hmid
  exact hb_po_leN hpre hjGe (by rw [K15Run2InvN.posIssued inv r₂ t₂ ⟨15, by omega⟩]; rfl) hjProg

/-- Candidate signed theorem (`#1940`): the symbolic-`N` two-round sequential K15 cursor
launch (`k15TwoRoundLaunchN N w segs`) is data-race-free (`DRF`) from every
`FlagsInitZeroN N init` whenever caller segments satisfy `segs.PhaseDisjoint`.
Within-phase conflicts are ruled out by `segs.PhaseDisjoint`; cross-phase accesses
(`pre` → `mid` → `post`) are ordered by K15's two barriers via `HB`, even on unfinished
prefixes. -/
theorem k15TwoRoundLaunchN_drf (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (hpd : segs.PhaseDisjoint)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    DRF (k15TwoRoundLaunchN N w segs) init := by
  intro sched final hrun
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hax, hay, hwr, hnotAtom, hnotHB⟩
  obtain ⟨inv⟩ := k15Run2InvN_run hzero hrun
  have hsegClass := k15Run2N_segment_classify hzero hrun
  have hiLt : i < final.history.length := (List.getElem?_eq_some_iff.mp hxi).1
  have hjLt : j < final.history.length := (List.getElem?_eq_some_iff.mp hyj).1
  have htakeBounds : ∀ (idx : Nat) (r l : Fin N) (n : Nat),
      (∃ rd wr, final.history[idx]? = some (.segment (laneAgentN r l) rd wr)) →
      issuedCountN (laneAgentN r l) (final.history.take idx) = n →
      n ≤ K15Run2InvN.fired inv r l ∧
      (∀ k : Fin (K15Run2InvN.fired inv r l), k.val < n → K15Run2InvN.pos inv r l k < idx) ∧
      (∀ k : Fin (K15Run2InvN.fired inv r l), n ≤ k.val → idx < K15Run2InvN.pos inv r l k) := by
    intro idx r l n ⟨rd, wr, hseg⟩ hcnt
    have htakeEq := issuedCountN_take_eq_of_pos (K15Run2InvN.posLt inv r l) (K15Run2InvN.posMono inv r l)
      (fun k => ⟨_, K15Run2InvN.posIssued inv r l k⟩) (fun m hm e hmget => by
        rcases K15Run2InvN.histClassify inv m hm _ hmget with ⟨_, _, _, _, _, hbad⟩ | ⟨r', l', k', hidx, hiss⟩
        · cases hbad
        · injection hiss with ha
          obtain ⟨rfl, rfl⟩ := laneAgentN_inj ha.symm
          exact ⟨k', hidx⟩) idx
    rw [htakeEq] at hcnt
    refine pos_bounds_of_take_count (K15Run2InvN.posMono inv r l) (fun k heq => ?_) hcnt
    have h1 := K15Run2InvN.posIssued inv r l k
    rw [heq, hseg] at h1
    cases h1
  have hsegNotFlag : ∀ (idx : Nat) (a : Agent) (rd wr : Set Addr)
      (hlt : idx < final.history.length) (hget : final.history[idx]? = some (.segment a rd wr))
      (ak : AccessKind) (mo : Mode) (hacc : (Occurrence.segment a rd wr).access p ak mo)
      (r' : Fin N) (fi : Nat), p = flagAddrN r' fi → False := by
    intro idx a rd wr hlt hget ak mo hacc r' fi hpEq
    subst hpEq
    obtain ⟨r, l, rfl, hcls⟩ := hsegClass idx hlt a rd wr hget
    rcases hcls with ⟨rfl, rfl⟩ | ⟨_, σ, rfl, rfl⟩ | ⟨_, σ, rfl, rfl⟩ | ⟨_, σ, rfl, rfl⟩
    · rcases segment_access_elim hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩ <;> simp at hm
    · rcases segment_access_elim hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩
      · exact hpd.preNoFlagRead r l σ r' fi hm
      · exact segs.preNoFlag r l σ r' fi hm
    · rcases segment_access_elim hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩
      · exact hpd.midNoFlagRead r l σ r' fi hm
      · exact segs.midNoFlag r l σ r' fi hm
    · rcases segment_access_elim hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩
      · exact hpd.postNoFlagRead r l σ r' fi hm
      · exact segs.postNoFlag r l σ r' fi hm
  rcases K15Run2InvN.histClassify inv i hiLt x hxi with ⟨ri, li, rdi, wri, _, rfl⟩ | ⟨ri, li, ki, _, rfl⟩
  · rcases K15Run2InvN.histClassify inv j hjLt y hyj with ⟨rj, lj, rdj, wrj, _, rfl⟩ | ⟨rj, lj, kj, _, rfl⟩
    · by_cases hsame : (ri, li) = (rj, lj)
      · injection hsame with hreq hleq; subst hreq; subst hleq
        exact hnotHB (po_hbN hij (by rw [hxi]; rfl) (by rw [hyj]; rfl))
      · obtain ⟨ri', li', haeqi, hclsi⟩ := hsegClass i hiLt _ rdi wri hxi
        obtain ⟨rfl, rfl⟩ := laneAgentN_inj haeqi
        obtain ⟨rj', lj', haeqj, hclsj⟩ := hsegClass j hjLt _ rdj wrj hyj
        obtain ⟨rfl, rfl⟩ := laneAgentN_inj haeqj
        rcases hclsi with ⟨rfl, rfl⟩ | ⟨hci0, σi, rfl, rfl⟩ | ⟨hci8, σi, rfl, rfl⟩ | ⟨hci16, σi, rfl, rfl⟩
        · rcases segment_access_elim hax with ⟨_, _, hm⟩ | ⟨_, _, hm⟩ <;> simp at hm
        · rcases hclsj with ⟨rfl, rfl⟩ | ⟨hcj0, σj, rfl, rfl⟩ | ⟨hcj8, σj, rfl, rfl⟩ | ⟨hcj16, σj, rfl, rfl⟩
          · rcases segment_access_elim hay with ⟨_, _, hm⟩ | ⟨_, _, hm⟩ <;> simp at hm
          · rcases segment_access_elim hax with ⟨rfl, _, hmi⟩ | ⟨rfl, _, hmi⟩ <;>
              rcases segment_access_elim hay with ⟨rfl, _, hmj⟩ | ⟨rfl, _, hmj⟩
            · simp [AccessKind.writes] at hwr
            · exact (hpd.preDisjoint rj lj ri li (Ne.symm hsame) σj σi p hmj).1 hmi
            · exact (hpd.preDisjoint ri li rj lj hsame σi σj p hmi).1 hmj
            · exact (hpd.preDisjoint ri li rj lj hsame σi σj p hmi).2 hmj
          · obtain ⟨_, _, higt⟩ := htakeBounds i ri li 0 ⟨_, _, hxi⟩ hci0
            obtain ⟨hj8, hjlt, _⟩ := htakeBounds j rj lj 8 ⟨_, _, hyj⟩ hcj8
            exact hnotHB (k15Run2InvN_round1_prefix_hb inv ri li rj lj p hj8
              (fun h2 => le_of_lt (higt ⟨2, h2⟩ (by dsimp; omega)))
              (by rw [hxi]; rfl) (le_of_lt (hjlt ⟨7, by omega⟩ (by dsimp; omega))) (by rw [hyj]; rfl))
          · obtain ⟨_, _, higt⟩ := htakeBounds i ri li 0 ⟨_, _, hxi⟩ hci0
            obtain ⟨hj16, hjlt, _⟩ := htakeBounds j rj lj 16 ⟨_, _, hyj⟩ hcj16
            have h7lt15 := K15Run2InvN.posMono inv rj lj ⟨7, by omega⟩ ⟨15, by omega⟩ (by dsimp; omega)
            have h15ltj := hjlt ⟨15, by omega⟩ (by dsimp; omega)
            exact hnotHB (k15Run2InvN_round1_prefix_hb inv ri li rj lj p (by omega)
              (fun h2 => le_of_lt (higt ⟨2, h2⟩ (by dsimp; omega)))
              (by rw [hxi]; rfl) (le_of_lt (lt_trans h7lt15 h15ltj)) (by rw [hyj]; rfl))
        · rcases hclsj with ⟨rfl, rfl⟩ | ⟨hcj0, σj, rfl, rfl⟩ | ⟨hcj8, σj, rfl, rfl⟩ | ⟨hcj16, σj, rfl, rfl⟩
          · rcases segment_access_elim hay with ⟨_, _, hm⟩ | ⟨_, _, hm⟩ <;> simp at hm
          · obtain ⟨hi8, hilt, _⟩ := htakeBounds i ri li 8 ⟨_, _, hxi⟩ hci8
            obtain ⟨_, _, hjgt⟩ := htakeBounds j rj lj 0 ⟨_, _, hyj⟩ hcj0
            have h7lti := hilt ⟨7, by omega⟩ (by dsimp; omega)
            obtain ⟨h7_rirj, h6lt7⟩ := K15Run2InvN.wait1r1Order inv ri li hi8 rj
            obtain ⟨h5_rjri, h4lt5⟩ := K15Run2InvN.ld1r1Order inv ri rj (by omega)
            obtain ⟨h3_rjlj, h2lt3⟩ := K15Run2InvN.wait0r1Order inv rj ri (by omega) lj
            have hjlt2 := hjgt ⟨2, by omega⟩ (by dsimp; omega)
            have h3lt4 := K15Run2InvN.posMono inv rj ri ⟨3, by omega⟩ ⟨4, by omega⟩ (by dsimp; omega)
            have h5lt6 := K15Run2InvN.posMono inv ri rj ⟨5, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
            omega
          · rcases segment_access_elim hax with ⟨rfl, _, hmi⟩ | ⟨rfl, _, hmi⟩ <;>
              rcases segment_access_elim hay with ⟨rfl, _, hmj⟩ | ⟨rfl, _, hmj⟩
            · simp [AccessKind.writes] at hwr
            · exact (hpd.midDisjoint rj lj ri li (Ne.symm hsame) σj σi p hmj).1 hmi
            · exact (hpd.midDisjoint ri li rj lj hsame σi σj p hmi).1 hmj
            · exact (hpd.midDisjoint ri li rj lj hsame σi σj p hmi).2 hmj
          · obtain ⟨_, _, higt⟩ := htakeBounds i ri li 8 ⟨_, _, hxi⟩ hci8
            obtain ⟨hj16, hjlt, _⟩ := htakeBounds j rj lj 16 ⟨_, _, hyj⟩ hcj16
            exact hnotHB (k15Run2InvN_round2_prefix_hb inv ri li rj lj p hj16
              (fun h10 => le_of_lt (higt ⟨10, h10⟩ (by dsimp; omega)))
              (by rw [hxi]; rfl) (le_of_lt (hjlt ⟨15, by omega⟩ (by dsimp; omega))) (by rw [hyj]; rfl))
        · rcases hclsj with ⟨rfl, rfl⟩ | ⟨hcj0, σj, rfl, rfl⟩ | ⟨hcj8, σj, rfl, rfl⟩ | ⟨hcj16, σj, rfl, rfl⟩
          · rcases segment_access_elim hay with ⟨_, _, hm⟩ | ⟨_, _, hm⟩ <;> simp at hm
          · obtain ⟨hi16, hilt, _⟩ := htakeBounds i ri li 16 ⟨_, _, hxi⟩ hci16
            obtain ⟨_, _, hjgt⟩ := htakeBounds j rj lj 0 ⟨_, _, hyj⟩ hcj0
            have h7lt15 := K15Run2InvN.posMono inv ri li ⟨7, by omega⟩ ⟨15, by omega⟩ (by dsimp; omega)
            have h15lti := hilt ⟨15, by omega⟩ (by dsimp; omega)
            obtain ⟨h7_rirj, h6lt7⟩ := K15Run2InvN.wait1r1Order inv ri li (by omega) rj
            obtain ⟨h5_rjri, h4lt5⟩ := K15Run2InvN.ld1r1Order inv ri rj (by omega)
            obtain ⟨h3_rjlj, h2lt3⟩ := K15Run2InvN.wait0r1Order inv rj ri (by omega) lj
            have hjlt2 := hjgt ⟨2, by omega⟩ (by dsimp; omega)
            have h3lt4 := K15Run2InvN.posMono inv rj ri ⟨3, by omega⟩ ⟨4, by omega⟩ (by dsimp; omega)
            have h5lt6 := K15Run2InvN.posMono inv ri rj ⟨5, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
            omega
          · obtain ⟨hi16, hilt, _⟩ := htakeBounds i ri li 16 ⟨_, _, hxi⟩ hci16
            obtain ⟨_, _, hjgt⟩ := htakeBounds j rj lj 8 ⟨_, _, hyj⟩ hcj8
            have h15lti := hilt ⟨15, by omega⟩ (by dsimp; omega)
            obtain ⟨h15_rirj, h14lt15⟩ := K15Run2InvN.wait1r2Order inv ri li hi16 rj
            obtain ⟨h13_rjri, h12lt13⟩ := K15Run2InvN.ld1r2Order inv ri rj (by omega)
            obtain ⟨h11_rjlj, h10lt11⟩ := K15Run2InvN.wait0r2Order inv rj ri (by omega) lj
            have hjlt10 := hjgt ⟨10, by omega⟩ (by dsimp; omega)
            have h11lt12 := K15Run2InvN.posMono inv rj ri ⟨11, by omega⟩ ⟨12, by omega⟩ (by dsimp; omega)
            have h13lt14 := K15Run2InvN.posMono inv ri rj ⟨13, by omega⟩ ⟨14, by omega⟩ (by dsimp; omega)
            omega
          · rcases segment_access_elim hax with ⟨rfl, _, hmi⟩ | ⟨rfl, _, hmi⟩ <;>
              rcases segment_access_elim hay with ⟨rfl, _, hmj⟩ | ⟨rfl, _, hmj⟩
            · simp [AccessKind.writes] at hwr
            · exact (hpd.postDisjoint rj lj ri li (Ne.symm hsame) σj σi p hmj).1 hmi
            · exact (hpd.postDisjoint ri li rj lj hsame σi σj p hmi).1 hmj
            · exact (hpd.postDisjoint ri li rj lj hsame σi σj p hmi).2 hmj
    · obtain ⟨_, r', fi, hpEq⟩ := k15TwoEmN_access_sys_flag hay
      exact hsegNotFlag i _ rdi wri hiLt hxi k m hax r' fi hpEq
  · rcases K15Run2InvN.histClassify inv j hjLt y hyj with ⟨rj, lj, rdj, wrj, _, rfl⟩ | ⟨rj, lj, kj, _, rfl⟩
    · obtain ⟨_, r', fi, hpEq⟩ := k15TwoEmN_access_sys_flag hax
      exact hsegNotFlag j _ rdj wrj hjLt hyj k' m' hay r' fi hpEq
    · obtain ⟨o1, rfl⟩ := (k15TwoEmN_access_sys_flag hax).1
      obtain ⟨o2, rfl⟩ := (k15TwoEmN_access_sys_flag hay).1
      exact hnotAtom ⟨trivial, trivial⟩

/-! ## 7. Axiom cleanliness, trust prints, and `#stmtSurfaceSubset` pins -/

#axiomsClean k15CursorLaunchN_drf
#axiomsClean k15CursorLaunchN_no_fault
#axiomsClean k15CursorLaunchN_can_complete_from_every_prefix
#axiomsClean k15CursorLaunchN_step_bound
#axiomsClean k15TwoRoundLaunchN_drf
#axiomsClean k15TwoRoundLaunchN_no_fault
#axiomsClean k15TwoRoundLaunchN_can_complete_from_every_prefix
#axiomsClean k15TwoRoundLaunchN_step_bound
#axiomsClean k15CursorLaunchN_complete_length
#axiomsClean k15CursorLaunchN_step_bound_attained
#axiomsClean k15CursorLaunchN_step_bound_sharp
#axiomsClean k15CursorLaunchN_step_bound_at_2
#axiomsClean k15TwoRoundLaunchN_complete_length
#axiomsClean k15TwoRoundLaunchN_step_bound_attained
#axiomsClean k15TwoRoundLaunchN_step_bound_sharp
#axiomsClean k15TwoRoundLaunchN_step_bound_at_2

/--
info: Trust assumptions used by k15CursorLaunchN_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_drf

/--
info: Trust assumptions used by k15CursorLaunchN_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_no_fault

/--
info: Trust assumptions used by k15CursorLaunchN_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_can_complete_from_every_prefix

/--
info: Trust assumptions used by k15CursorLaunchN_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_step_bound

/--
info: Trust assumptions used by k15TwoRoundLaunchN_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_drf

/--
info: Trust assumptions used by k15TwoRoundLaunchN_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_no_fault

/--
info: Trust assumptions used by k15TwoRoundLaunchN_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_can_complete_from_every_prefix

/--
info: Trust assumptions used by k15TwoRoundLaunchN_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_step_bound

/--
info: Trust assumptions used by k15CursorLaunchN_complete_length:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_complete_length

/--
info: Trust assumptions used by k15CursorLaunchN_step_bound_attained:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_step_bound_attained

/--
info: Trust assumptions used by k15CursorLaunchN_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_step_bound_sharp

/--
info: Trust assumptions used by k15CursorLaunchN_step_bound_at_2:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_step_bound_at_2

/--
info: Trust assumptions used by k15TwoRoundLaunchN_complete_length:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_complete_length

/--
info: Trust assumptions used by k15TwoRoundLaunchN_step_bound_attained:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_step_bound_attained

/--
info: Trust assumptions used by k15TwoRoundLaunchN_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_step_bound_sharp

/--
info: Trust assumptions used by k15TwoRoundLaunchN_step_bound_at_2:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_step_bound_at_2

end VeriTile.Bench.T06.Proofs.FallbackBarrierN

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_drf ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15StateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DRF,
   VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_no_fault ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15StateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Fault,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15StateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_step_bound ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15StateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_drf ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.PhaseDisjoint,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15TwoRoundStateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DRF,
   VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_no_fault ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.Total,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15TwoRoundStateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Fault,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.Total,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15TwoRoundStateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_step_bound ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15TwoRoundStateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]
