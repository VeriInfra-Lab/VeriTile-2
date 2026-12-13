-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727,922-924
-- Licence: MIT
-- Changes: four negative / must-fail controls on the fenced 2-CTA/rank D4 ring consumer launch (unrepaired release-only rs_counter, deleted round-1 signal_wait_until, round-0 stage-transition mutation equivalent to value == 0, and wrong wait threshold; using moe_utils.py:396-435 at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerImplements
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Step 2 of the D4 ring consumer (#187, Option A2): all four required negative /
must-fail controls on the 2-CTA/rank (`npid = 2`) D4 ring consumer launch (`reach := .ownRank`),
each with `SoundLaunch` proved and a concrete counterexample from the exact same first-call
state `ringInstalled firstCall` (both `keep = false` ordinary and `keep = true` persistent):

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

1. **Negative 1 — Unrepaired release-only ring counter (`negRelLaunch`, upstream pin `723`):**
   Replaces `CounterRepair.ring` (`sys` `acq_rel`, with `libshmem_device.fence()`) with the
   unrepaired release-only counter atomic (`sys` `release`) while keeping `libshmem_device.fence()`
   directly before `signal_op` on `r0ComputePub` and `r1ComputePub` (isolating the counter repair).
   - `negRelLaunch_sound : SoundLaunch (negRelLaunch keep w)`
   - `unrepaired_ring_counter_not_drf : ¬ DRF (negRelLaunch keep w) (ringInstalled firstCall)`:
     `pid 0` on rank 0 stores `symm[1, 1]` and fires `.sys .release` RMW (`old = 0`);
     `pid 1` on rank 0 arrives last (`old = 1`), fires `libshmem_device.fence()` (`.r0Fence`),
     and fires `signal_op` to rank 1;
     `pid 0` on rank 1 passes `signal_wait_until` and loads `symm[1, 1]`. Because
     `.sys .release` is not acquiring (`CounterRepair.release_has_no_direct_edge`), no `HB`
     edge leaves rank 0 `pid 0`'s round-0 store and RMW, yielding a `DataRace` on `symm[1, 1]`.
2. **Negative 2a — Deleted round-1 `signal_wait_until` (`negNoWaitLaunch`, upstream pin `686`):**
   Drops `signal_wait_until` from `ringReceive` (retaining `__syncthreads()` at pin `688`).
   - `negNoWaitLaunch_sound : SoundLaunch (negNoWaitLaunch keep w)`
   - `dropped_ring_wait_not_drf : ¬ DRF (negNoWaitLaunch keep w) (ringInstalled firstCall)`:
     rank 0 `pid 0` writes `symm[1, 1]` and pauses; rank 1 `pid 0` skips the wait and
     reads `symm[1, 1]` with zero `HB` edge between them.
3. **Negative 3 — Stage-transition mutation equivalent to `value == 0` in round 0 (`negElectLaunch`):**
   Mutates the round-0 stage transition (`negElectCont`) so the first arriver (`old = 0`)
   enters `.r0Fence` → `.r0Branch true` (resuming as if the RMW returned 1) and issues
   `libshmem_device.fence()` then `signal_op` immediately instead of waiting for
   `value == npid - 1` (`old = 1`). The compiled `value == npid - 1` guard is not mutated,
   and round 1 is unchanged.
   - `negElectLaunch_sound : SoundLaunch (negElectLaunch keep w)`
   - `broken_election_not_drf : ¬ DRF (negElectLaunch keep w) (ringInstalled firstCall)`:
     idle `pid 1` on rank 0 arrives first (`old = 0`) and immediately fences and signals rank 1;
     rank 1 `pid 0` passes `signal_wait_until` and reads `symm[1, 1]` before rank 0 `pid 0`
     stores `symm[1, 1]`.
4. **Negative 4 — Liveness control (`negWait2Launch`, `CMP_EQ, 1` → `CMP_EQ, 2`):**
   Mutates `ringReceive`'s `signal_wait_until` threshold from `1` to `2`.
   - `negWait2Launch_sound : SoundLaunch (negWait2Launch keep w)`
   - `wrong_wait_not_can_complete : ¬ CanCompleteFromEveryPrefix (negWait2Launch keep w) (ringInstalled firstCall)`:
     `symm_signal[0, 0]` only ever holds `0` or `1`, so rank 0 `pid 0` can never pass its
     round-1 wait and no reachable configuration is `Complete`.

- **Question B (NVSHMEM payload visibility caveat):** `moe_reduce_rs_fixed.py` now inserts
  `libshmem_device.fence()` directly before `signal_op` in the `if value == npid - 1:` branch.
  In VeriTile's signed model, that fence adds no `HB` edge and no write (cross-rank payload
  ordering still uses the signed `.shmem .release` / `.shmem .acquire` `Mode.Pairs` reading of
  `signal_op` / `signal_wait_until`), and no "remove the fence, must fail" negative control
  exists. On the write side, the fence on the signalling thread covering other CTAs' earlier P2P
  writes via the `acq_rel` counter chain is the owner-signed named assumption A21
  `d4_ring_signal_fence_cumulative`; reader-side visibility after `signal_wait_until` is the
  owner-signed named assumption A22 `d4_ring_signal_wait_acquire` (signed 2026-12-13, owner
  list 13). -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerNegative
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile.Bench.MoeReduceRS.RingConsumerGuards
open VeriTile.Bench.MoeReduceRS.RingConsumerFoot
open VeriTile.Bench.MoeReduceRS.RingConsumerCounter
open VeriTile.Bench.MoeReduceRS.RingConsumerHist
open VeriTile.Bench.MoeReduceRS.RingConsumerDRF
open VeriTile.Bench.MoeReduceRS.RingConsumerComplete
open VeriTile.Bench.MoeReduceRS.RingConsumerImplements
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter (writeAddr rmwEvent)
open scoped VeriTile.Dist.Frontend.TritonDist
open private bumpMem from VeriTile.Dist.Exec
open private prepareLocal from VeriTile.Staging.Dist.TritonDistProgram
open private view_setView_of_enter from bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProducer
noncomputable section
set_option maxRecDepth 30000

/-! ### Shared `RingSpec` launcher and generic `SoundLaunch` -/

/-- Parameterized ring-consumer variant sharing the exact 8-agent roster, guards, and
repaired producers of `RingConsumerSound.launch`. -/
structure RingSpec where
  rc : Nat → Nat → RPC → Cursor
  rg : Nat → Nat → RPC → Option (Emission × List Emission)
  rcont : RPC → List (Option MemCell) → RPC
  facts : ∀ (r pid : Fin 2) (s : RPC) (b : BlockState), ringGuard r pid s b →
    ((rc r pid s).prepare (ringArgs r pid) b).isSome = Bool.true ∧
    ((rc r pid s).enter b).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((rc r pid s).prepare (ringArgs r pid) b) = rg r pid s
  gok : ∀ (r pid : Fin 2) (s : RPC) {h tl}, rg r pid s = some (h, tl) →
    ∀ vs, GroupOk (ringAgent r pid) (ringArr r pid s) (ringArr r pid (rcont s vs)) (.ring (rcont s vs)) h tl

def specRingPC (sp : RingSpec) (r pid : Fin 2) : Stages PC :=
  localStages (ringArgs r pid)
    (fun p => match p with | .ring s => sp.rc r pid s | _ => { work := [] })
    (fun p b => match p with | .ring s => ringGuard r pid s b | _ => False)
    (fun p vs => match p with | .ring s => .ring (sp.rcont s vs) | _ => p)

def specStagesOf (sp : RingSpec) (keep : Bool) : Who → Stages PC
  | .ring r pid => specRingPC sp r pid
  | .prod r j => prodPC keep r j

def specGrpOf (sp : RingSpec) (keep : Bool) : Who → PC → Option (Emission × List Emission)
  | .ring r pid => fun p => match p with | .ring s => sp.rg r pid s | _ => none
  | .prod r j => fun p => match p with | .prod s => prodGroup keep r j s | _ => none

def mkLaunch (sp : RingSpec) (keep : Bool) (w : CellWrites) : Launch PC where
  program a := match who? a with
    | some x => (specStagesOf sp keep x).program
    | none => idle a
  start a := (who? a).map startOf
  symm := (ringArgs 0 0).symmetric
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster := roster
  cells := w

theorem mkLaunch_program (sp : RingSpec) (keep : Bool) (w : CellWrites) (x : Who) :
    (mkLaunch sp keep w).program x.agent = (specStagesOf sp keep x).program := by
  show (match who? x.agent with | some x => (specStagesOf sp keep x).program | none => idle x.agent) = _
  rw [who?_agent]

theorem specStagesOf_good (sp : RingSpec) (keep : Bool) (x : Who) :
    (specStagesOf sp keep x).Good (specGrpOf sp keep x) := by
  cases x with
  | ring r pid =>
    refine localStages_good (c := ⟨r, [pid]⟩) rfl (ringArgs_byteRange r pid) (fun p => ?_)
      (fun p b g => ?_) (fun p b g => ?_) (fun p b g => ?_)
    · cases p with
      | ring s => exact ringGuard_memFree r pid s
      | prod _ => exact fun _ _ g => g
    all_goals cases p with
      | ring s => first
        | exact (sp.facts r pid s b g).1
        | exact (sp.facts r pid s b g).2.1
        | exact (sp.facts r pid s b g).2.2
      | prod _ => exact g.elim
  | prod r j => exact stagesOf_good keep (.prod r j)

theorem specGroupOf_ok (sp : RingSpec) (keep : Bool) (x : Who) (p : PC) {h : Emission} {tl : List Emission}
    (hg : specGrpOf sp keep x p = some (h, tl)) (vs : List (Option MemCell)) :
    GroupOk x.agent (arrOf x p) (arrOf x ((specStagesOf sp keep x).cont p vs))
      ((specStagesOf sp keep x).cont p vs) h tl := by
  cases x with
  | ring r pid =>
    cases p with
    | ring s => exact sp.gok r pid s hg vs
    | prod _ => cases hg
  | prod r j => exact groupOf_ok keep (.prod r j) p hg vs

/-! ### Generic `SoundLaunch` for `mkLaunch sp keep w` -/

private theorem within_refl'' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem mkLaunch_initialCount (sp : RingSpec) (keep : Bool) (w : CellWrites) {c : Counter}
    (hc : c.IsBarrier) : (mkLaunch sp keep w).initialCount c = 0 := by
  cases c <;> rfl

private theorem fireGroup_eq' {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {es : List Emission} {vs : List (Option MemCell)} (fg : FireGroup l a m es final vs) :
    (∀ e ∈ es, ∀ tr, e.event ≠ .initiate tr) →
      final.history = m.history ++ es.map (Occurrence.issued a) ∧ final.pending = m.pending := by
  induction fg with
  | nil => intro _; simp
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    intro ni
    obtain ⟨h1, h2⟩ := ih (fun e he => ni e (List.mem_cons_of_mem _ he))
    have hp : pending = s.pending := by
      cases fire with
      | initiate _ t _ => exact absurd rfl (ni _ (List.mem_cons_self ..) t)
      | _ => rfl
    exact ⟨by rw [h1]; simp, by rw [h2, hp]⟩

private theorem trace_issued' (h : List Occurrence) (a : Agent) (es : List Emission) :
    (h ++ es.map (Occurrence.issued a)).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ es.map (fun e => (e.actor, e.event)) := by
  induction es generalizing h with
  | nil => simp
  | cons e es ih =>
    rw [show h ++ (e :: es).map (Occurrence.issued a) = (h ++ [Occurrence.issued a e]) ++ es.map (Occurrence.issued a) by simp, ih]
    simp [Occurrence.event?]

private theorem arrivals_group' (tr : Trace) (a who : Agent) (c : Counter) (es : List Emission)
    (hact : ∀ e ∈ es, e.actor = a) :
    Trace.arrivals (tr ++ es.map (fun e => (e.actor, e.event))) who c =
      Trace.arrivals tr who c +
        if who = a then es.countP (fun e => decide (e.event.bump?.map Bump.counter = some c)) else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_map]
  congr 1
  split
  · subst_vars; apply List.countP_congr; intro e he; simp [hact e he]
  · rw [List.countP_eq_zero]; intro e he
    simp only [Function.comp, decide_eq_true_eq, not_and]
    intro h; exact absurd (h.symm.trans (hact e he)) (by assumption)

private theorem rosterDiscipline_append_one' {P : Type} {l : Launch P} {tr : Trace} {e : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, e.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          e.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr e.1 c = 0 ∨
            ∃ m', (e.1, .wait c .ge (Trace.arrivals tr e.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, e.2 = .wait c cmp n m → l.roster c = some members →
        e.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr e.1 c ∧
          n = Trace.arrivals tr e.1 c * members.length) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post with
  | nil =>
    have hpre : tr = pre := List.append_inj_left' heq (by simp)
    have hsuf : [e] = [x] := List.append_inj_right' heq (by simp)
    have hxe : e = x := List.cons.inj hsuf |>.1
    subst hpre; subst hxe; exact hnew c hc
  | cons y ys =>
    have hpre : pre ++ x :: (y :: ys).dropLast = tr := by
      have hdl := congrArg List.dropLast heq
      simp only [List.dropLast_append_of_ne_nil (by simp : [e] ≠ []), List.dropLast_singleton,
        List.append_nil, List.dropLast_append_of_ne_nil (by simp : x :: y :: ys ≠ []),
        List.dropLast_cons_of_ne_nil (by simp : y :: ys ≠ [])] at hdl
      exact hdl.symm
    exact hprev pre x (y :: ys).dropLast hpre.symm c hc

private theorem roster_event' {sp : RingSpec} {keep : Bool} {w : CellWrites} {tr : Trace} {a : Agent}
    {arr : Counter → Nat} {ev : Event}
    (hprev : RosterDiscipline (mkLaunch sp keep w) tr)
    (harr : ∀ c, c.IsBarrier → Trace.arrivals tr a c = arr c)
    (hok : EventOk a arr ev) : RosterDiscipline (mkLaunch sp keep w) (tr ++ [(a, ev)]) := by
  apply rosterDiscipline_append_one' hprev
  intro c hc
  constructor
  · intro b hb hbc
    obtain ⟨members, m, hr, hnd, hmem, hbeq, h0⟩ := (hok c hc).1 b hb hbc
    exact ⟨members, m, hr, hnd, mkLaunch_initialCount sp keep w hc, hmem, hbeq, .inl (by rw [harr c hc, h0])⟩
  · intro cmp n m members he hr
    obtain ⟨hmem, hcmp, hpos, hn⟩ := (hok c hc).2 cmp n m members he hr
    exact ⟨hmem, hcmp, by rw [harr c hc]; exact hpos, by rw [harr c hc]; exact hn⟩

private theorem roster_group' {sp : RingSpec} {keep : Bool} {w : CellWrites} {a : Agent} {arr : Counter → Nat} :
    ∀ (es : List Emission) (tr : Trace), RosterDiscipline (mkLaunch sp keep w) tr →
      (∀ c, c.IsBarrier → Trace.arrivals tr a c = arr c) →
      (∀ e ∈ es, e.actor = a) → (∀ e ∈ es, EventOk a arr e.event) →
      (es.length ≤ 1 ∨ ∀ e ∈ es, ∀ c, c.IsBarrier → e.event.bump?.map Bump.counter ≠ some c) →
      RosterDiscipline (mkLaunch sp keep w) (tr ++ es.map (fun e => (e.actor, e.event)))
  | [], tr, hprev, _, _, _, _ => by simpa using hprev
  | e :: rest, tr, hprev, harr, hact, hok, hshape => by
    have h1 : RosterDiscipline (mkLaunch sp keep w) (tr ++ [(e.actor, e.event)]) := by
      rw [hact e (List.mem_cons_self ..)]
      exact roster_event' hprev harr (hok e (List.mem_cons_self ..))
    rw [show tr ++ (e :: rest).map (fun e => (e.actor, e.event)) =
      (tr ++ [(e.actor, e.event)]) ++ rest.map (fun e => (e.actor, e.event)) by simp]
    cases rest with
    | nil => simpa using h1
    | cons e' rest' =>
      have hnb : ∀ x ∈ e :: e' :: rest', ∀ c, c.IsBarrier → x.event.bump?.map Bump.counter ≠ some c := by
        rcases hshape with h | h
        · simp at h
        · exact h
      refine roster_group' (e' :: rest') _ h1 ?_ (fun x hx => hact x (List.mem_cons_of_mem _ hx))
        (fun x hx => hok x (List.mem_cons_of_mem _ hx)) (.inr fun x hx => hnb x (List.mem_cons_of_mem _ hx))
      intro c hc
      have := arrivals_group' tr e.actor a c [e] (by simp)
      simp only [List.map_cons, List.map_nil] at this
      have hz := hnb e (List.mem_cons_self ..) c hc
      rw [this, harr c hc]
      simp only [List.countP_cons, List.countP_nil, hz, decide_false, Bool.false_eq_true, if_false,
        Nat.add_zero, ite_self]

private theorem trace_segment' (s : Config PC) (mem : DistState) (a : Agent) (r w : Set Addr)
    (pc : Agent → Option (VeriTile.Dist.Cursor PC)) :
    ({ s with mem := mem, history := s.history ++ [.segment a r w], pc := pc } : Config PC).trace = s.trace := by
  simp [Machine.trace, Occurrence.event?]

private theorem trace_fire' (final : Machine) (pc : Agent → Option (VeriTile.Dist.Cursor PC)) :
    ({ final with pc := pc } : Config PC).trace = final.trace := rfl

def SpecUInv (sp : RingSpec) (keep : Bool) (w : CellWrites) (s : Config PC) : Prop :=
  (∀ x ∈ s.history, ∃ a, x.program? = some a ∧ x.owner = a) ∧
  (∀ a, s.pc a ≠ none → ∃ x : Who, a = x.agent) ∧
  s.pending = [] ∧
  RosterDiscipline (mkLaunch sp keep w) s.trace ∧
  ∀ x : Who, match s.pc x.agent with
    | none => True
    | some (.ready p) => p = .ring .stuck ∨ ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c
    | some (.waiting h t k) => ∃ p, specGrpOf sp keep x p = some (h, t) ∧ k = (specStagesOf sp keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c

theorem specUInv_init (sp : RingSpec) (keep : Bool) (w : CellWrites) (init : DistState) :
    SpecUInv sp keep w ((mkLaunch sp keep w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, rfl, ?_, fun x => ?_⟩
  · simp only [Launch.initial, mkLaunch, ne_eq, Option.map_eq_none_iff] at ha
    cases h : who? a with
    | none => simp [h] at ha
    | some x => exact ⟨x, eq_of_who? h⟩
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h
  · simp only [Launch.initial, mkLaunch, who?_agent, Option.map_some]
    exact .inr fun c _ => by simp [Trace.arrivals, Machine.trace, arrOf_start]

theorem specUInv_step {sp : RingSpec} {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hi : SpecUInv sp keep w s) (st : step (mkLaunch sp keep w) s ch u) : SpecUInv sp keep w u := by
  obtain ⟨hhist, hdom, hpend, hrost, harr⟩ := hi
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hE := specStagesOf_good sp keep x
    have g : (specStagesOf sp keep x).guard p (s.mem.view (specStagesOf sp keep x).agent) := by
      by_contra g
      rw [mkLaunch_program, (Stages.Exact.not_guard g).1] at success; cases success
    have hp_ne : p ≠ .ring .stuck := by
      rintro rfl; cases x <;> exact g
    have hnx : ((mkLaunch sp keep w).program x.agent).next p s.mem =
        fixedNext ((specStagesOf sp keep x).cont p) (specGrpOf sp keep x p) := by
      rw [mkLaunch_program]; exact hE.next p s.mem g
    have hcur : ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this.resolve_left hp_ne
    refine ⟨?_, ?_, hpend, ?_, ?_⟩
    · intro y hy; simp only [List.mem_append, List.mem_singleton] at hy
      rcases hy with hy | rfl
      · exact hhist y hy
      · exact ⟨x.agent, rfl, rfl⟩
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · dsimp only at hb; rw [Function.update_of_ne hba] at hb; exact hdom b hb
    · rw [trace_segment']; exact hrost
    · intro y; rw [trace_segment']
      by_cases hyx : y = x
      · subst hyx; dsimp only; rw [Function.update_self, hnx]
        cases hg : specGrpOf sp keep y p with
        | none => simp [fixedNext, Next.cursor]
        | some ht =>
          obtain ⟨h, t⟩ := ht; simp only [fixedNext, Next.cursor]; exact ⟨p, hg, rfl, hcur⟩
      · dsimp only; rw [Function.update_of_ne (fun h => hyx (Who.agent_inj h))]; exact harr y
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur : ∃ p, specGrpOf sp keep x p = some (h, t) ∧ k = (specStagesOf sp keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    obtain ⟨p, hg, rfl, hcnt⟩ := hcur
    have gok := specGroupOf_ok sp keep x p hg vs
    obtain ⟨hh, hp⟩ := fireGroup_eq' events gok.noInit
    have htr : final.trace = s.trace ++ (h :: t).map (fun e => (e.actor, e.event)) := by
      simp only [Machine.trace, hh]; exact trace_issued' _ _ _
    refine ⟨?_, ?_, hp.trans hpend, ?_, ?_⟩
    · intro y hy; change y ∈ final.history at hy; rw [hh] at hy
      simp only [List.mem_append, List.mem_map] at hy
      rcases hy with hy | ⟨e, he, rfl⟩
      · exact hhist y hy
      · exact ⟨x.agent, rfl, gok.actor e he⟩
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · change Function.update s.pc x.agent _ b ≠ none at hb
        rw [Function.update_of_ne hba] at hb; exact hdom b hb
    · rw [trace_fire', htr]
      refine roster_group' (h :: t) s.trace hrost hcnt gok.actor gok.ok ?_
      rcases gok.shape with h0 | h0
      · subst h0; exact .inl (by simp)
      · exact .inr h0
    · intro y
      rw [trace_fire', htr]
      by_cases hyx : y = x
      · subst hyx; dsimp only; rw [Function.update_self]
        exact gok.step.imp id fun hs c hc => by
          rw [arrivals_group' _ _ _ _ _ gok.actor, if_pos rfl, hcnt c hc, hs c hc]
      · have hne : y.agent ≠ x.agent := fun h => hyx (Who.agent_inj h)
        dsimp only; rw [Function.update_of_ne hne]
        have hy := harr y
        revert hy
        rcases s.pc y.agent with _ | _ | ⟨h', t', k'⟩
        · simp
        · intro hy
          exact hy.imp id fun hs c hc => by
            rw [arrivals_group' _ _ _ _ _ gok.actor, if_neg hne, Nat.add_zero]; exact hs c hc
        · rintro ⟨p', hg', hk', hy⟩
          refine ⟨p', hg', hk', fun c hc => ?_⟩
          rw [arrivals_group' _ _ _ _ _ gok.actor, if_neg hne, Nat.add_zero]; exact hy c hc
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

theorem specUInv_run (sp : RingSpec) (keep : Bool) (w : CellWrites) (init : DistState)
    {sched : Schedule} {f : Config PC}
    (run : Run (mkLaunch sp keep w) ((mkLaunch sp keep w).initial init) sched f) :
    SpecUInv sp keep w f := by
  have key : ∀ s sched f, Run (mkLaunch sp keep w) s sched f → SpecUInv sp keep w s → SpecUInv sp keep w f := by
    intro s sched f run
    induction run with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (specUInv_step hi st)
  exact key _ _ _ run (specUInv_init sp keep w init)

private theorem mkLaunch_program_cases (sp : RingSpec) (keep : Bool) (w : CellWrites) (a : Agent) :
    (∃ x, who? a = some x ∧ (mkLaunch sp keep w).program a = (specStagesOf sp keep x).program) ∨
      (mkLaunch sp keep w).program a = idle a := by
  cases h : who? a with
  | none => exact .inr (by show (match who? a with | some x => _ | none => idle a) = _; rw [h])
  | some x => exact .inl ⟨x, rfl, by rw [eq_of_who? h, mkLaunch_program]⟩

/-- Generic `SoundLaunch` proof for any `RingSpec` launch. -/
theorem mkLaunch_sound (sp : RingSpec) (keep : Bool) (w : CellWrites) :
    SoundLaunch (mkLaunch sp keep w) where
  localNext a := by
    rcases mkLaunch_program_cases sp keep w a with ⟨x, _, hp⟩ | hp <;> rw [hp]
    · exact (specStagesOf_good sp keep x).nextLocal
    · intro _ _ _ _ _; rfl
  footprints a pc := by
    rcases mkLaunch_program_cases sp keep w a with ⟨x, _, hp⟩ | hp <;> rw [hp]
    · exact (specStagesOf_good sp keep x).footprints pc
    · exact emptySegment_footprintSound a
  pidLength a c hs hc := by
    have : (who? a).isSome := by simpa [mkLaunch] using hs
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp this
    rw [eq_of_who? hx] at hc
    cases x <;> (simp only [Who.agent, ringAgent, prodAgent, Agent.cta?, Option.some.injEq] at hc; subst hc; rfl)
  groups a pc σ h t k hn := by
    rcases mkLaunch_program_cases sp keep w a with ⟨x, hx, hp⟩ | hp <;> rw [hp] at hn
    · obtain ⟨hg, _⟩ := (specStagesOf_good sp keep x).next_emit hn
      have gok := specGroupOf_ok sp keep x pc hg []
      refine ⟨gok.cas, fun e he => ?_⟩
      rw [gok.actor e he, eq_of_who? hx]
      exact within_refl'' _
    · cases hn
  nestedPath s sched f run x hx y hy a hxa hya := by
    obtain ⟨b, hb, hob⟩ := (specUInv_run sp keep w s run).1 x hx
    obtain ⟨b', hb', hob'⟩ := (specUInv_run sp keep w s run).1 y hy
    rw [hxa] at hb; rw [hya] at hb'
    cases hb; cases hb'
    rw [hob, hob']
    exact .inl (within_refl'' _)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hxa hyb := by
    obtain ⟨a', ha', hoa⟩ := (specUInv_run sp keep w s run).1 x hx
    obtain ⟨b', hb', hob⟩ := (specUInv_run sp keep w s run).1 y hy
    rw [hxa] at ha'; rw [hyb] at hb'
    cases ha'; cases hb'
    rw [← hoa, ← hob, hox, hoy]
  rosters s sched f run := (specUInv_run sp keep w s run).2.2.2.1

/-! ### Reusable `GroupOk` and `¬ HB` helpers -/

private theorem eventOk_plain' {a : Agent} {arr : Counter → Nat} {e : Event}
    (hb : ∀ b, e.bump? = some b → ¬ b.counter.IsBarrier)
    (hw : ∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier) : EventOk a arr e := by
  intro c hc
  refine ⟨fun b hb' hbc => (hb b hb' (hbc ▸ hc)).elim, fun cmp n m _ he _ => (hw c cmp n m he hc).elim⟩

private theorem groupOk_single {a : Agent} {arr arr' : Counter → Nat} {pNext : PC}
    {e : Event} {v : AccessValue}
    (ok : EventOk a arr e) (ni : ∀ tr, e ≠ .initiate tr)
    (step : pNext = .ring .stuck ∨ ∀ c, c.IsBarrier →
      arr' c = arr c + if e.bump?.map Bump.counter = some c then 1 else 0) :
    GroupOk a arr arr' pNext ⟨a, e, v⟩ [] where
  actor := by simp
  noInit := by simpa using ni
  cas := .inl rfl
  ok := by simpa using ok
  shape := .inl rfl
  step := step.imp id fun hs c hc => by rw [hs c hc]; simp [List.countP_cons]

private theorem groupOk_access' {a : Agent} {arr arr' : Counter → Nat} {pNext : PC}
    {h : Emission} {tl : List Emission} {k : AccessKind} {p : Addr} {m : Mode}
    (hh : (some (h, tl)).map (fun x : Emission × List Emission => (x.1.actor, x.1.event, x.2)) =
      some (a, Event.access k p m, []))
    (harr : pNext = .ring .stuck ∨ ∀ c, c.IsBarrier → arr' c = arr c) :
    GroupOk a arr arr' pNext h tl := by
  simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at hh
  obtain ⟨ha, he, rfl⟩ := hh
  obtain ⟨a', e', v'⟩ := h
  simp only at ha he; subst ha; subst he
  exact groupOk_single (eventOk_plain' (by simp [Event.bump?]) (by intro c cmp n m he; cases he))
    (by intro tr h; cases h) (harr.imp id fun hs c hc => by rw [hs c hc]; simp [Event.bump?])

/-- A single `.segment` occurrence with no later occurrence of the same agent has zero
outgoing `HB` edges. -/
private theorem not_hb_from_last_seg {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {a : Agent} {R W : Set Addr}
    (hi : h[i]? = some (.segment a R W))
    (hnoLater : ∀ k, i < k → ∀ y, h[k]? = some y → y.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hb
  have hstep : ∀ k, DirectHB l h p i k → False := by
    intro k ⟨x, y, hx, hy, hlt, hedge⟩
    rw [hi] at hx; cases Option.some.inj hx
    rcases hedge with ⟨a', ha1, ha2⟩ | hre | ⟨a', t, hev, _⟩ | ⟨a', b', c', m', hev, _⟩ | hce | hbc | hqc
    · simp [Occurrence.program?] at ha1; subst ha1
      exact hnoLater k hlt y hy ha2
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, -⟩ := hre
      simp [hi, Occurrence.event?] at hsrc
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, -⟩ := hce
      simp [hi, Occurrence.event?] at hsrc
    · obtain ⟨_, _, _, _, _, _, hsrc, -⟩ := hbc
      rw [hi] at hsrc; cases hsrc
    · obtain ⟨_, _, _, _, _, _, _, _, hsrc, -⟩ := hqc
      rw [hi] at hsrc; cases hsrc
  have hwalk : ∀ m, Relation.TransGen (DirectHB l h p) i m → False := by
    intro m hm
    induction hm using Relation.TransGen.head_induction_on with
    | single d => exact hstep _ d
    | head d _ _ => exact hstep _ d
  exact hwalk j hb

/-- A 2-element set `{i, i+1}` consisting of a `.segment` of agent `a` at `i` and a
`.sys .release` update on `q` of agent `a` at `i + 1` — where agent `a` has no later
occurrence after `i + 1` and no later occurrence acquires `q` — has zero outgoing `HB` edges. -/
private theorem not_hb_from_seg_and_rel {P : Type} {l : Launch P} {h : History} {p q : Addr}
    {i j : Nat} {a : Agent} {R W : Set Addr} {v : AccessValue}
    (hi : h[i]? = some (.segment a R W))
    (hi1 : h[i + 1]? = some (.issued a ⟨a, .access .update q (.atomic .sys .release), v⟩))
    (hgt : i + 1 < j)
    (hnoLater : ∀ k, i + 1 < k → ∀ y, h[k]? = some y → y.program? ≠ some a)
    (hnoAcq : ∀ k, i + 1 < k → ∀ y b, h[k]? = some y → y.event? = some b →
      ¬ SyncEdge l.reach p (a, .access .update q (.atomic .sys .release)) b) :
    ¬ HB l h p i j := by
  have hclosed : ∀ m k, (m = i ∨ m = i + 1) → DirectHB l h p m k → (k = i ∨ k = i + 1) := by
    intro m k hm ⟨x, y, hx, hy, hlt, hedge⟩
    rcases hm with rfl | rfl
    · rw [hi] at hx; cases Option.some.inj hx
      rcases hedge with ⟨a', ha1, ha2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hce | hbc | hqc
      · simp [Occurrence.program?] at ha1; subst ha1
        by_cases hk : k = m + 1
        · exact .inr hk
        · exact (hnoLater k (by omega) y hy ha2).elim
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, -⟩ := hre; simp [hi, Occurrence.event?] at hsrc
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?] at hev
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, -⟩ := hce; simp [hi, Occurrence.event?] at hsrc
      · obtain ⟨_, _, _, _, _, _, hsrc, -⟩ := hbc; rw [hi] at hsrc; cases hsrc
      · obtain ⟨_, _, _, _, _, _, _, _, hsrc, -⟩ := hqc; rw [hi] at hsrc; cases hsrc
    · rw [hi1] at hx; cases Option.some.inj hx
      rcases hedge with ⟨a', ha1, ha2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨a', b', c', m', hev, hyev, _, _, hsync⟩ | hce | hbc | hqc
      · simp [Occurrence.program?] at ha1; subst ha1
        exact (hnoLater k hlt y hy ha2).elim
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, -⟩ := hre; simp [hi1, Occurrence.event?] at hsrc
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?] at hev; subst hev
        exact (hnoAcq k hlt y b' hy hyev hsync).elim
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbmp, -⟩ := hce
        simp only [hi1, Bind.bind, Option.bind, Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hsrc
        rw [← hsrc.2] at hbmp; simp [Event.bump?] at hbmp
      · obtain ⟨_, _, _, _, _, _, hsrc, -⟩ := hbc; rw [hi1] at hsrc; cases hsrc
      · obtain ⟨_, _, _, _, _, _, _, _, hsrc, -⟩ := hqc; rw [hi1] at hsrc; cases hsrc
  intro hb
  have hstay : ∀ m, Relation.TransGen (DirectHB l h p) i m → m = i ∨ m = i + 1 := by
    intro m hm
    induction hm with
    | single d => exact hclosed i _ (.inl rfl) d
    | tail _ d ih => exact hclosed _ _ ih d
  rcases hstay j hb with h | h <;> omega

/-! ### Shared producer-readiness prefix and ring step helpers for any `RingSpec` -/

/-- The state reached after all 4 producers finish publishing `ready[0] = 1` and `ready[1] = 1`
from `ringInstalled firstCall`, with zero ring CTA steps taken yet. -/
structure ReadyState (sp : RingSpec) (keep : Bool) (w : CellWrites) (s : Config PC) : Prop where
  run : ∃ sched, Run (mkLaunch sp keep w) ((mkLaunch sp keep w).initial (ringInstalled firstCall)) sched s
  pend : s.pending = []
  noInit : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)
  noBump : ∀ o ∈ s.history, ∀ e, o.event? = some e → e.2.bump? = none
  ringPC : ∀ r pid : Fin 2, s.pc (ringAgent r pid) = some (.ready (.ring .ready))
  ringRegs : ∀ r pid : Fin 2, RingRegsAt r pid (peerOf r) (s.mem.view (ringAgent r pid))
  ready1 : ∀ r : Fin 2, (s.mem.cell (readyAddr r)).readAs .nat = some 1
  rsZero : ∀ r seg : Fin 2, s.mem.cell (rsCounterAddr r seg) = .of .nat 0
  symmSigZero : ∀ r seg : Fin 2, (s.mem.cell (symmSignalAddr r seg)).readAs .nat = some 0
  symm11Int0 : s.mem.cell (symmAddr 1 1) = .of .int 0

private theorem prod_seg_access (sp : RingSpec) (keep : Bool) (w : CellWrites) (r j : Fin 2) (sp0 : PPC)
    (s : Config PC) (hI : prodGuard keep r j sp0 (s.mem.view (prodAgent r j)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∀ q, q ∈ (((mkLaunch sp keep w).program (prodAgent r j)).segment (.prod sp0)).reads s.mem ∪
        (((mkLaunch sp keep w).program (prodAgent r j)).segment (.prod sp0)).writes s.mem →
      AccessibleAt (mkLaunch sp keep w).symm (prodAgent r j) q ∧ ¬ InFlight s.trace q := by
  intro q hq
  have hsame : (mkLaunch sp keep w).program (prodAgent r j) = (launch keep w).program (prodAgent r j) := by
    change (mkLaunch sp keep w).program (Who.prod r j).agent = (launch keep w).program (Who.prod r j).agent
    rw [mkLaunch_program, launch_program]; rfl
  rw [hsame] at hq
  exact seg_access keep w (.prod r j) (.prod sp0) s hI hni q hq

private theorem sameLocal_of_confined {seg : Segment} {σ σ' : DistState} {a : Agent}
    (hconf : ∃ b, σ' = σ.setView seg.agent b) (hne : a ≠ seg.agent) :
    DistState.SameLocal a σ σ' := by
  obtain ⟨b, rfl⟩ := hconf
  exact DistState.sameLocal_setView_ne σ hne b

private theorem sameLocal_trans {a : Agent} {σ τ υ : DistState}
    (h1 : DistState.SameLocal a σ τ) (h2 : DistState.SameLocal a τ υ) :
    DistState.SameLocal a σ υ := by
  unfold DistState.SameLocal at *
  have := congrArg (fun b => { b with mem := (υ.view a).mem }) h1
  simpa using this.trans h2

private theorem ringRegsAt_sameLocal {r pid seg : Nat} {σ τ : DistState}
    (h : DistState.SameLocal (ringAgent r pid) σ τ)
    (hr : RingRegsAt r pid seg (σ.view (ringAgent r pid))) :
    RingRegsAt r pid seg (τ.view (ringAgent r pid)) := by
  rw [← h]; exact ringRegsAt_memFree r pid seg _ _ hr

private theorem prodGuard_sameLocal {keep : Bool} {r j : Nat} {sp0 : PPC} {σ τ : DistState}
    (h : DistState.SameLocal (prodAgent r j) σ τ)
    (hr : prodGuard keep r j sp0 (σ.view (prodAgent r j))) :
    prodGuard keep r j sp0 (τ.view (prodAgent r j)) := by
  rw [← h]; exact prodGuard_memFree keep r j sp0 _ _ hr

private theorem of_nat_one_ne_zero : MemCell.of .nat 1 ≠ MemCell.of .nat 0 := fun h => by cases h

private theorem noInit_seg {h : History} {a : Agent} {R W : Set Addr}
    (hni : ∀ o ∈ h, ∀ a' t, o.event? ≠ some (a', .initiate t)) :
    ∀ o ∈ h ++ [.segment a R W], ∀ a' t, o.event? ≠ some (a', .initiate t) := by
  intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
  rcases ho with ho | rfl
  · exact hni o ho
  · simp [Occurrence.event?]

private theorem noInit_iss {h : History} {a : Agent} {e : Emission}
    (hni : ∀ o ∈ h, ∀ a' t, o.event? ≠ some (a', .initiate t))
    (he : ∀ t, e.event ≠ .initiate t) :
    ∀ o ∈ h ++ [.issued a e], ∀ a' t, o.event? ≠ some (a', .initiate t) := by
  intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
  rcases ho with ho | rfl
  · exact hni o ho
  · intro a' t h'; simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h'; exact he t h'.2

private theorem noInit_step_seg {P : Type} {l : Launch P} {s : Config P} {m : DistState} {a : Agent} {R W : Set Addr}
    {pc' : Agent → Option (VeriTile.Dist.Cursor P)} {c : Choice}
    (_ : step l s c { mem := m, history := s.history ++ [.segment a R W], pending := s.pending, pc := pc' })
    (hni : ∀ o ∈ s.history, ∀ a' t, o.event? ≠ some (a', .initiate t)) :
    ∀ o ∈ s.history ++ [.segment a R W], ∀ a' t, o.event? ≠ some (a', .initiate t) :=
  noInit_seg hni

private theorem noInit_step_iss {P : Type} {l : Launch P} {s : Config P} {m : DistState} {a : Agent} {e : Emission}
    {pc' : Agent → Option (VeriTile.Dist.Cursor P)} {c : Choice}
    (_ : step l s c { mem := m, history := s.history ++ [.issued a e], pending := s.pending, pc := pc' })
    (hni : ∀ o ∈ s.history, ∀ a' t, o.event? ≠ some (a', .initiate t))
    (he : ∀ t, e.event ≠ .initiate t) :
    ∀ o ∈ s.history ++ [.issued a e], ∀ a' t, o.event? ≠ some (a', .initiate t) :=
  noInit_iss hni he

private theorem counter_value_append (init : Counter → Nat) (tr1 tr2 : Trace) (c : Counter) :
    Counter.value init (tr1 ++ tr2) c = Counter.value (fun c' => Counter.value init tr1 c') tr2 c := by
  simp [Counter.value, List.foldl_append]

private theorem counter_value_zero (init : Counter → Nat) (tr : Trace) (c : Counter)
    (h0 : ∀ e ∈ tr, e.2.bump? = none) :
    Counter.value init tr c = init c := by
  unfold Counter.value
  generalize init c = v
  induction tr generalizing v with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl_cons, h0 hd (List.mem_cons_self ..)]
    exact ih (fun e he => h0 e (List.mem_cons_of_mem _ he)) v

private theorem count_phase_of_noBump {sp : RingSpec} {keep : Bool} {w : CellWrites} {m : DistState}
    {h extra : History} {p : List Outstanding} {cta : Cta} {id : Nat}
    (h0 : ∀ o ∈ h, ∀ e, o.event? = some e → e.2.bump? = none)
    (hex : Counter.value (fun _ => 0) (extra.filterMap Occurrence.event?) (.phase cta id) = 1) :
    ({ mem := m, history := h ++ extra, pending := p } : Machine).count?
      (mkLaunch sp keep w).initialCount (.phase cta id) = some 1 := by
  simp only [Machine.count?, Machine.trace, List.filterMap_append, counter_value_append]
  have hz : Counter.value (mkLaunch sp keep w).initialCount (h.filterMap Occurrence.event?) (.phase cta id) = 0 := by
    rw [counter_value_zero _ _ _ (fun e he => by
      obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp he
      exact h0 o ho e heo)]
    exact mkLaunch_initialCount sp keep w (by trivial : (Counter.phase cta id).IsBarrier)
  have hfold : ∀ (tr : Trace) (f g : Counter → Nat), f (.phase cta id) = g (.phase cta id) →
      Counter.value f tr (.phase cta id) = Counter.value g tr (.phase cta id) := by
    intro tr f g hfg; unfold Counter.value; rw [hfg]
  rw [hfold _ _ (fun _ => 0) hz, hex]

private theorem step_prod_seg {sp : RingSpec} {keep : Bool} {w : CellWrites} {s : Config PC}
    {r j : Fin 2} {sp0 : PPC}
    (hpc : s.pc (prodAgent r j) = some (.ready (.prod sp0)))
    (hI : prodGuard keep r j sp0 (s.mem.view (prodAgent r j)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ mem, ((stagesOf keep (.prod r j)).program.segment (.prod sp0)).run s.mem = some mem ∧
      step (mkLaunch sp keep w) s (.agent (prodAgent r j))
        { mem := mem
          history := s.history ++ [.segment (prodAgent r j)
            ((((stagesOf keep (.prod r j)).program.segment (.prod sp0)).reads s.mem))
            ((((stagesOf keep (.prod r j)).program.segment (.prod sp0)).writes s.mem))]
          pending := s.pending
          pc := Function.update s.pc (prodAgent r j)
            (fixedNext ((stagesOf keep (.prod r j)).cont (.prod sp0)) (prodGroup keep r j sp0)).cursor } := by
  obtain ⟨mem, hrun⟩ := seg_run_some keep (.prod r j) (.prod sp0) s.mem hI
  have hprog : (mkLaunch sp keep w).program (prodAgent r j) = (stagesOf keep (.prod r j)).program := by
    change (mkLaunch sp keep w).program (Who.prod r j).agent = _; rw [mkLaunch_program]; rfl
  have hnx : ((mkLaunch sp keep w).program (prodAgent r j)).next (.prod sp0) s.mem =
      fixedNext ((stagesOf keep (.prod r j)).cont (.prod sp0)) (prodGroup keep r j sp0) := by
    rw [hprog]; exact (stagesOf_good keep (.prod r j)).next (.prod sp0) s.mem hI
  have hst : step (mkLaunch sp keep w) s (.agent (prodAgent r j))
      { mem := mem
        history := s.history ++ [.segment (prodAgent r j)
          ((((mkLaunch sp keep w).program (prodAgent r j)).segment (.prod sp0)).reads s.mem)
          ((((mkLaunch sp keep w).program (prodAgent r j)).segment (.prod sp0)).writes s.mem)]
        pending := s.pending
        pc := Function.update s.pc (prodAgent r j)
          (((mkLaunch sp keep w).program (prodAgent r j)).next (.prod sp0) s.mem).cursor } :=
    .segment hpc rfl (by rw [hprog]; rfl) (prod_seg_access sp keep w r j sp0 s hI hni)
      (by rw [hprog]; exact hrun)
  rw [hnx, hprog] at hst
  exact ⟨mem, hrun, hst⟩

private theorem step_prod_seg_after {sp : RingSpec} {keep : Bool} {w : CellWrites} {s0 s : Config PC} {ch : Choice}
    (_prev : step (mkLaunch sp keep w) s0 ch s)
    {r j : Fin 2} {sp0 : PPC}
    (hpc : s.pc (prodAgent r j) = some (.ready (.prod sp0)))
    (hI : prodGuard keep r j sp0 (s.mem.view (prodAgent r j)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ mem, ((stagesOf keep (.prod r j)).program.segment (.prod sp0)).run s.mem = some mem ∧
      step (mkLaunch sp keep w) s (.agent (prodAgent r j))
        { mem := mem
          history := s.history ++ [.segment (prodAgent r j)
            ((((stagesOf keep (.prod r j)).program.segment (.prod sp0)).reads s.mem))
            ((((stagesOf keep (.prod r j)).program.segment (.prod sp0)).writes s.mem))]
          pending := s.pending
          pc := Function.update s.pc (prodAgent r j)
            (fixedNext ((stagesOf keep (.prod r j)).cont (.prod sp0)) (prodGroup keep r j sp0)).cursor } :=
  step_prod_seg hpc hI hni

private theorem step_fire1_neg {sp : RingSpec} {keep : Bool} {w : CellWrites} {s0 s : Config PC} {ch : Choice}
    (_prev : step (mkLaunch sp keep w) s0 ch s)
    {x : Who} {p : PC} {h : Emission} {mem : DistState} {pend : List Outstanding} {ret : Option MemCell}
    (hpc : s.pc x.agent = some (.waiting h [] ((specStagesOf sp keep x).cont p)))
    (hgp : specGrpOf sp keep x p = some (h, []))
    (hpend : s.pending = [])
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hacc : h.event.AccessibleBy (mkLaunch sp keep w).symm h.actor)
    (hf : Fire (mkLaunch sp keep w) s.toMachine h mem pend ret) :
    step (mkLaunch sp keep w) s (.agent x.agent)
      { mem := mem
        history := s.history ++ [.issued x.agent h]
        pending := pend
        pc := Function.update s.pc x.agent (some (.ready ((specStagesOf sp keep x).cont p [ret]))) } := by
  have hact : h.actor = x.agent := (specGroupOf_ok sp keep x p hgp []).actor h (by simp)
  have hnpf : ¬ PendingFence s.toMachine h := by
    rintro (⟨_, ho, -⟩ | ⟨-, _, ho, -⟩) <;> (change _ ∈ s.pending at ho; rw [hpend] at ho; cases ho)
  have hfg : FireGroup (mkLaunch sp keep w) x.agent s.toMachine [h]
      { mem := mem, history := s.history ++ [.issued x.agent h], pending := pend } [ret] :=
    .cons hacc (fun _ q _ _ => not_inFlight_of_noInit hni q) hnpf hf (.nil _)
  exact .fire hpc (by intro e he; simp only [List.mem_singleton] at he; rw [he, hact]; exact within_refl'' _) hfg

private theorem prod_ev_acc (sp : RingSpec) (keep : Bool) (w : CellWrites) (r j : Fin 2) (sp0 : PPC)
    {h : Emission} (hg : prodGroup keep r j sp0 = some (h, [])) :
    h.event.AccessibleBy (mkLaunch sp keep w).symm h.actor := by
  intro k q m hk
  cases sp0 with
  | start =>
    obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
    change prodGroup keep r j .start = some _ at hf
    rw [hf] at hg; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hg)
    simp [rmwEvent, Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
    exact ⟨trivial, .inl rfl⟩
  | rmw b =>
    cases b
    · have G := (prod_groups keep r j).2.2.1; rw [G] at hg; cases hg
    · obtain ⟨v, hv, -⟩ := rdy_group keep r j
      change prodGroup keep r j (.rmw Bool.true) = some _ at hv
      rw [hv] at hg; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hg)
      cases keep <;> (simp [readyEvent, Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
  | ready | stuck =>
    have G := prod_groups keep r j
    first | (rw [G.2.2.2.1] at hg; cases hg) | (rw [G.2.2.2.2] at hg; cases hg)

/-- Run both producers on rank `r` to publish `ready[r] = 1` without touching any ring CTA,
any other rank's `counter`/`ready`, any `rs_counter`, any `symm_signal`, or `symm[1, 1]`. -/
private theorem run_rank_prods {sp : RingSpec} {keep : Bool} {w : CellWrites} {s : Config PC} (r : Fin 2)
    (hpend : s.pending = [])
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hnoBump : ∀ o ∈ s.history, ∀ e, o.event? = some e → e.2.bump? = none)
    (hrpc : ∀ r' pid' : Fin 2, s.pc (ringAgent r' pid') = some (.ready (.ring .ready)))
    (hrregs : ∀ r' pid' : Fin 2, RingRegsAt r' pid' (peerOf r') (s.mem.view (ringAgent r' pid')))
    (hp0 : s.pc (prodAgent r 0) = some (.ready (.prod .start)))
    (hp1 : s.pc (prodAgent r 1) = some (.ready (.prod .start)))
    (hpg0 : prodGuard keep r 0 .start (s.mem.view (prodAgent r 0)))
    (hpg1 : prodGuard keep r 1 .start (s.mem.view (prodAgent r 1)))
    (hcnt : s.mem.cell (counterAddr r) = .of .nat 0)
    (hother_pc : ∀ j : Fin 2, s.pc (prodAgent (peerFin r) j) = some (.ready (.prod .start)) →
      True) :
    ∃ sched u, Run (mkLaunch sp keep w) s sched u ∧
      u.pending = [] ∧
      (∀ o ∈ u.history, ∀ a t, o.event? ≠ some (a, .initiate t)) ∧
      (∀ o ∈ u.history, ∀ e, o.event? = some e → e.2.bump? = none) ∧
      (∀ r' pid' : Fin 2, u.pc (ringAgent r' pid') = some (.ready (.ring .ready))) ∧
      (∀ r' pid' : Fin 2, RingRegsAt r' pid' (peerOf r') (u.mem.view (ringAgent r' pid'))) ∧
      (∀ j : Fin 2, u.pc (prodAgent (peerFin r) j) = s.pc (prodAgent (peerFin r) j)) ∧
      (∀ j : Fin 2, DistState.SameLocal (prodAgent (peerFin r) j) s.mem u.mem) ∧
      (u.mem.cell (readyAddr r)).readAs .nat = some 1 ∧
      (u.mem.cell (readyAddr (peerFin r)) = s.mem.cell (readyAddr (peerFin r))) ∧
      (u.mem.cell (counterAddr (peerFin r)) = s.mem.cell (counterAddr (peerFin r))) ∧
      (∀ r' seg : Fin 2, u.mem.cell (rsCounterAddr r' seg) = s.mem.cell (rsCounterAddr r' seg)) ∧
      (∀ r' seg : Fin 2, u.mem.cell (symmSignalAddr r' seg) = s.mem.cell (symmSignalAddr r' seg)) ∧
      (u.mem.cell (symmAddr 1 1) = s.mem.cell (symmAddr 1 1)) := by
  have hne_pr : ∀ (r1 j1 r2 pid2 : Fin 2), prodAgent r1 j1 ≠ ringAgent r2 pid2 := fun _ _ _ _ h => by
    simp [prodAgent, ringAgent] at h
  have hne_p01 : prodAgent r 0 ≠ prodAgent r 1 := fun h => by
    have := Who.agent_inj (w := .prod r 0) (w' := .prod r 1) h; cases this
  have hne_peer : ∀ (j1 j2 : Fin 2), prodAgent r j1 ≠ prodAgent (peerFin r) j2 := fun j1 j2 h => by
    have heq := Who.agent_inj (w := .prod r j1) (w' := .prod (peerFin r) j2) h
    have hr : r = peerFin r := (Who.prod.inj heq).1
    fin_cases r <;> simp [peerFin] at hr
  have hkeep_nonin : ∀ (j : Fin 2) (sp0 : PPC) (σ σ' : DistState),
      (sp0 = .start ∨ sp0 = .rmw Bool.true) →
      prodGuard keep r j sp0 (σ.view (prodAgent r j)) →
      ((stagesOf keep (.prod r j)).program.segment (.prod sp0)).run σ = some σ' →
      (∀ r' : Fin 2, σ'.cell (counterAddr r') = σ.cell (counterAddr r')) ∧
      (∀ r' : Fin 2, σ'.cell (readyAddr r') = σ.cell (readyAddr r')) ∧
      (∀ r' seg : Fin 2, σ'.cell (rsCounterAddr r' seg) = σ.cell (rsCounterAddr r' seg)) ∧
      (∀ r' seg : Fin 2, σ'.cell (symmSignalAddr r' seg) = σ.cell (symmSignalAddr r' seg)) ∧
      σ'.cell (symmAddr 1 1) = σ.cell (symmAddr 1 1) := by
    intro j sp0 σ σ' hsp hI hrun
    have hI' : Inv keep (.prod r j) (.prod sp0) (σ.view (Who.prod r j).agent) := hI
    have hcnt' : ∀ r' : Fin 2, footW (.prod r j) (.prod sp0) (counterAddr r') = Bool.false := by
      intro r'; rcases hsp with rfl | rfl <;> fin_cases r <;> fin_cases j <;> fin_cases r' <;> decide
    have hsym' : footW (.prod r j) (.prod sp0) (symmAddr 1 1) = Bool.false := by
      rcases hsp with rfl | rfl <;> fin_cases r <;> fin_cases j <;> decide
    exact ⟨fun r' => seg_keep hI' hrun (hcnt' r'),
      fun r' => seg_keep hI' hrun (footW_ready (.prod r j) (.prod sp0) r'),
      fun r' seg => seg_keep hI' hrun (footW_rsCounter (.prod r j) (.prod sp0) r' seg),
      fun r' seg => seg_keep hI' hrun (footW_symmSignal (.prod r j) (.prod sp0) r' seg),
      seg_keep hI' hrun hsym'⟩
  -- Step 1: prod r 0 runs `.start` segment
  obtain ⟨m1, hrun1, hst1⟩ := step_prod_seg (sp := sp) (keep := keep) (w := w) (r := r) (j := 0) hp0 hpg0 hni
  have hconf1 := ((stagesOf_good keep (.prod r 0)).footprints (.prod .start)).confined s.mem m1 hrun1
  have hk1 := hkeep_nonin 0 .start s.mem m1 (.inl rfl) hpg0 hrun1
  -- Step 2: prod r 0 fires RMW (reads 0, writes 1)
  obtain ⟨f0, hf0, hf0_0, -⟩ := prod_rmw_group keep r 0
  have hf0' : prodGroup keep r 0 .start = some (⟨prodAgent r 0, rmwEvent r, .update f0⟩, []) := hf0
  have hpc1 : (Function.update s.pc (prodAgent r 0)
      (fixedNext ((stagesOf keep (.prod r 0)).cont (.prod .start)) (prodGroup keep r 0 .start)).cursor)
      (prodAgent r 0) = some (.waiting ⟨prodAgent r 0, rmwEvent r, .update f0⟩ []
        ((specStagesOf sp keep (.prod r 0)).cont (.prod .start))) := by
    rw [Function.update_self]; change (fixedNext _ (prodGroup keep r 0 .start)).cursor = _
    rw [hf0']; rfl
  have hni1 := noInit_step_seg hst1 hni
  have hst2 := step_fire1_neg hst1 (x := .prod r 0) (p := .prod .start)
    hpc1 hf0 hpend hni1 (prod_ev_acc sp keep w r 0 .start hf0) (.update _ _ _ f0)
  have hm2_cnt : ((mkLaunch sp keep w).cells.put m1 (counterAddr r) (f0 (m1.cell (counterAddr r)))).cell (counterAddr r) = .of .nat 1 := by
    rw [(mkLaunch sp keep w).cells.read_same, hk1.1 r, hcnt, hf0_0]
  -- Step 3: prod r 1 runs `.start` segment
  have hpg1' : prodGuard keep r 1 .start
      (((mkLaunch sp keep w).cells.put m1 (counterAddr r) (f0 (m1.cell (counterAddr r)))).view (prodAgent r 1)) := by
    have h1 := sameLocal_of_confined (a := prodAgent r 1) hconf1.1 (by change prodAgent r 1 ≠ prodAgent r 0; exact hne_p01.symm)
    have h2 := (mkLaunch sp keep w).cells.local_frame m1 (counterAddr r) (f0 (m1.cell (counterAddr r))) (prodAgent r 1)
    exact prodGuard_sameLocal (sameLocal_trans h1 h2) hpg1
  have hni2 := noInit_step_iss hst2 hni1 (fun _ => by simp [rmwEvent])
  obtain ⟨m3, hrun3, hst3⟩ := step_prod_seg_after hst2 (r := r) (j := 1)
    (by simp only [Who.agent, Fin.val_zero, Fin.val_one, Function.update_of_ne hne_p01.symm]; exact hp1) hpg1' hni2
  have hconf3 := ((stagesOf_good keep (.prod r 1)).footprints (.prod .start)).confined _ m3 hrun3
  have hk3 := hkeep_nonin 1 .start _ m3 (.inl rfl) hpg1' hrun3
  -- Step 4: prod r 1 fires RMW (reads 1, writes 2, lands in `.rmw true`)
  obtain ⟨f1, hf1, -, hf1_1⟩ := prod_rmw_group keep r 1
  have hf1' : prodGroup keep r 1 .start = some (⟨prodAgent r 1, rmwEvent r, .update f1⟩, []) := hf1
  have hni3 := noInit_step_seg hst3 hni2
  have hst4 := step_fire1_neg hst3 (x := .prod r 1) (p := .prod .start)
    (by simp only [Who.agent, Function.update_self]; change (fixedNext _ (prodGroup keep r 1 .start)).cursor = _; rw [hf1']; rfl)
    hf1 hpend hni3 (prod_ev_acc sp keep w r 1 .start hf1) (.update _ _ _ f1)
  have hm3_cnt : m3.cell (counterAddr r) = .of .nat 1 := by rw [hk3.1 r, hm2_cnt]
  have hcont4 : (specStagesOf sp keep (.prod r 1)).cont (.prod .start) [some (m3.cell (counterAddr r))] =
      .prod (.rmw Bool.true) := by
    rw [hm3_cnt]; simp [specStagesOf, prodPC, localStages, prodCont, lastVal, of_nat_one_ne_zero]
  -- Step 5: prod r 1 runs `.rmw true` segment
  have hpg1_rmw : prodGuard keep r 1 (.rmw Bool.true)
      (((mkLaunch sp keep w).cells.put m3 (counterAddr r) (f1 (m3.cell (counterAddr r)))).view (prodAgent r 1)) := by
    have hfl := (mkLaunch sp keep w).cells.local_frame m3 (counterAddr r) (f1 (m3.cell (counterAddr r))) (prodAgent r 1)
    have hinv_m3 : Inv keep (.prod r 1) (.prod (.rmw Bool.true)) (m3.view (prodAgent r 1)) := by
      have hnext := inv_next (keep := keep) (x := .prod r 1) (p := .prod .start)
        (σ := (mkLaunch sp keep w).cells.put m1 (counterAddr r) (f0 (m1.cell (counterAddr r))))
        (σ' := m3) hpg1' hrun3 (by rw [hf1]; rfl) [some (.of .nat 1)]
        (by simp [stagesOf, prodPC, localStages, prodCont, lastVal, of_nat_one_ne_zero, IsStuck])
      simpa [stagesOf, prodPC, localStages, prodCont, lastVal, of_nat_one_ne_zero] using hnext
    exact prodGuard_sameLocal hfl hinv_m3
  have hni4 := noInit_step_iss hst4 hni3 (fun _ => by simp [rmwEvent])
  obtain ⟨m5, hrun5, hst5⟩ := step_prod_seg_after hst4 (r := r) (j := 1) (sp0 := .rmw Bool.true)
    (by simp only [Who.agent, Function.update_self]; exact congrArg (fun p => some (VeriTile.Dist.Cursor.ready p)) hcont4) hpg1_rmw hni4
  have hconf5 := ((stagesOf_good keep (.prod r 1)).footprints (.prod (.rmw Bool.true))).confined _ m5 hrun5
  have hk5 := hkeep_nonin 1 (.rmw Bool.true) _ m5 (.inr rfl) hpg1_rmw hrun5
  -- Step 6: prod r 1 fires ready store (`ready[r] := 1`)
  obtain ⟨vr, hvr, hvr1⟩ := rdy_group keep r 1
  have hvr' : prodGroup keep r 1 (.rmw Bool.true) = some (⟨prodAgent r 1, readyEvent keep r, .store vr⟩, []) := hvr
  have hni5 := noInit_step_seg hst5 hni4
  have hst6 := step_fire1_neg hst5 (x := .prod r 1) (p := .prod (.rmw Bool.true))
    (by simp only [Who.agent, Function.update_self]; change (fixedNext _ (prodGroup keep r 1 (.rmw Bool.true))).cursor = _; rw [hvr']; rfl)
    hvr hpend hni5 (prod_ev_acc sp keep w r 1 (.rmw Bool.true) hvr) (.store _ _ _ vr)
  -- Assemble all 6 steps and preserve every non-rank-r cell & register!
  have hrun_all : Run (mkLaunch sp keep w) s _ _ :=
    .cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5 (.cons hst6 (.nil _))))))
  have hne_addr_cnt : ∀ q : Addr, q.region ≠ "counter" → q ≠ counterAddr r := fun q hq he => hq (by rw [he]; rfl)
  have hne_addr_rdy : ∀ q : Addr, q.region ≠ "ready" → q ≠ readyAddr r := fun q hq he => hq (by rw [he]; rfl)
  have hcell_keep : ∀ q : Addr, q ≠ counterAddr r → q ≠ readyAddr r →
      (∀ σ σ', (∀ j : Fin 2, ∀ sp0, (sp0 = .start ∨ sp0 = .rmw Bool.true) →
        prodGuard keep r j sp0 (σ.view (prodAgent r j)) →
        ((stagesOf keep (.prod r j)).program.segment (.prod sp0)).run σ = some σ' → σ'.cell q = σ.cell q)) →
      ((mkLaunch sp keep w).cells.put m5 (readyAddr r) vr).cell q = s.mem.cell q := by
    intro q hqc hqr hseg
    rw [(mkLaunch sp keep w).cells.read_other _ _ _ _ hqr]
    rw [hseg _ _ 1 (.rmw Bool.true) (.inr rfl) hpg1_rmw hrun5]
    rw [(mkLaunch sp keep w).cells.read_other _ _ _ _ hqc]
    rw [hseg _ _ 1 .start (.inl rfl) hpg1' hrun3]
    rw [(mkLaunch sp keep w).cells.read_other _ _ _ _ hqc]
    exact hseg _ _ 0 .start (.inl rfl) hpg0 hrun1
  have hsame_ring : ∀ r' pid' : Fin 2, DistState.SameLocal (ringAgent r' pid') s.mem
      ((mkLaunch sp keep w).cells.put m5 (readyAddr r) vr) := fun r' pid' =>
    sameLocal_trans (sameLocal_of_confined hconf1.1 (hne_pr r 0 r' pid').symm)
      (sameLocal_trans ((mkLaunch sp keep w).cells.local_frame _ _ _ _)
      (sameLocal_trans (sameLocal_of_confined hconf3.1 (hne_pr r 1 r' pid').symm)
      (sameLocal_trans ((mkLaunch sp keep w).cells.local_frame _ _ _ _)
      (sameLocal_trans (sameLocal_of_confined hconf5.1 (hne_pr r 1 r' pid').symm)
        ((mkLaunch sp keep w).cells.local_frame _ _ _ _)))))
  have hsame_peer : ∀ j' : Fin 2, DistState.SameLocal (prodAgent (peerFin r) j') s.mem
      ((mkLaunch sp keep w).cells.put m5 (readyAddr r) vr) := fun j' =>
    sameLocal_trans (sameLocal_of_confined hconf1.1 (hne_peer 0 j').symm)
      (sameLocal_trans ((mkLaunch sp keep w).cells.local_frame _ _ _ _)
      (sameLocal_trans (sameLocal_of_confined hconf3.1 (hne_peer 1 j').symm)
      (sameLocal_trans ((mkLaunch sp keep w).cells.local_frame _ _ _ _)
      (sameLocal_trans (sameLocal_of_confined hconf5.1 (hne_peer 1 j').symm)
        ((mkLaunch sp keep w).cells.local_frame _ _ _ _)))))
  refine ⟨_, _, hrun_all, hpend, ?_, ?_, ?_, ?_, ?_, hsame_peer, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro o ho
    rcases List.mem_append.mp ho with ho | ho
    · exact hni5 o ho
    · simp only [List.mem_singleton] at ho; subst ho; cases keep <;> simp [Occurrence.event?, readyEvent]
  · intro o ho e heo; simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with (((((ho | rfl) | rfl) | rfl) | rfl) | rfl) | rfl
    · exact hnoBump o ho e heo
    · simp [Occurrence.event?] at heo
    · simp only [Occurrence.event?, Option.some.injEq] at heo; rw [← heo]; simp [rmwEvent, Event.bump?]
    · simp [Occurrence.event?] at heo
    · simp only [Occurrence.event?, Option.some.injEq] at heo; rw [← heo]; simp [rmwEvent, Event.bump?]
    · simp [Occurrence.event?] at heo
    · simp only [Occurrence.event?, Option.some.injEq] at heo; rw [← heo]; cases keep <;> simp [readyEvent, Event.bump?]
  · intro r' pid'
    simp only [Who.agent, Function.update_of_ne (hne_pr _ _ r' pid').symm, hrpc r' pid']
  · intro r' pid'
    exact ringRegsAt_sameLocal (hsame_ring r' pid') (hrregs r' pid')
  · intro j'
    simp only [Who.agent, Function.update_of_ne (hne_peer _ j').symm]
  · change (((mkLaunch sp keep w).cells.put m5 (readyAddr r) vr).cell (readyAddr r)).readAs .nat = some 1
    rw [(mkLaunch sp keep w).cells.read_same]; exact hvr1
  · exact hcell_keep (readyAddr (peerFin r)) (by simp [readyAddr, counterAddr])
      (by fin_cases r <;> simp [readyAddr, peerFin])
      (fun σ σ' j sp0 hsp hI hr => (hkeep_nonin j sp0 σ σ' hsp hI hr).2.1 (peerFin r))
  · exact hcell_keep (counterAddr (peerFin r)) (by fin_cases r <;> simp [counterAddr, peerFin])
      (by simp [counterAddr, readyAddr])
      (fun σ σ' j sp0 hsp hI hr => (hkeep_nonin j sp0 σ σ' hsp hI hr).1 (peerFin r))
  · intro r' seg
    exact hcell_keep (rsCounterAddr r' seg) (hne_addr_cnt _ (by simp [rsCounterAddr]))
      (hne_addr_rdy _ (by simp [rsCounterAddr]))
      (fun σ σ' j sp0 hsp hI hr => (hkeep_nonin j sp0 σ σ' hsp hI hr).2.2.1 r' seg)
  · intro r' seg
    exact hcell_keep (symmSignalAddr r' seg) (hne_addr_cnt _ (by simp [symmSignalAddr]))
      (hne_addr_rdy _ (by simp [symmSignalAddr]))
      (fun σ σ' j sp0 hsp hI hr => (hkeep_nonin j sp0 σ σ' hsp hI hr).2.2.2.1 r' seg)
  · exact hcell_keep (symmAddr 1 1) (hne_addr_cnt _ (by simp [symmAddr]))
      (hne_addr_rdy _ (by simp [symmAddr]))
      (fun σ σ' j sp0 hsp hI hr => (hkeep_nonin j sp0 σ σ' hsp hI hr).2.2.2.2)

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs1 cs2 : Schedule}
    (r1 : Run l s cs1 t) (r2 : Run l t cs2 u) : Run l s (cs1 ++ cs2) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- For any `RingSpec`, running all 4 producers from `ringInstalled firstCall` reaches a
`ReadyState` with `ready[0] = ready[1] = 1` and all 4 ring CTAs untouched at `.ready`. -/
private theorem reach_ready_state (sp : RingSpec) (keep : Bool) (w : CellWrites) :
    ∃ s, ReadyState sp keep w s := by
  obtain ⟨hst, hcz, hrz, hsz, hrsz⟩ := ringInstalled_premises (keep := keep) firstCall (firstCall_hstart keep)
  have hpc0 : ∀ x : Who, ((mkLaunch sp keep w).initial (ringInstalled firstCall)).pc x.agent = some (.ready (startOf x)) :=
    fun x => by simp [Launch.initial, mkLaunch, who?_agent]
  obtain ⟨sc0, s1, hr1, hp1, hni1, hnr1, hrpc1, hrr1, hppc1, hpsame1, hrdy0, _, hcnt1, hrs1, hsym1, hs11_1⟩ :=
    run_rank_prods (sp := sp) (keep := keep) (w := w) (s := (mkLaunch sp keep w).initial (ringInstalled firstCall)) 0
      rfl (by simp [Launch.initial]) (by simp [Launch.initial])
      (fun r pid => hpc0 (.ring r pid)) (fun r pid => hst (.ring r pid))
      (hpc0 (.prod 0 0)) (hpc0 (.prod 0 1)) (hst (.prod 0 0)) (hst (.prod 0 1)) (hcz 0) (fun _ _ => trivial)
  have hpg10 : prodGuard keep 1 0 .start (s1.mem.view (prodAgent 1 0)) :=
    prodGuard_sameLocal (hpsame1 0) (hst (.prod 1 0))
  have hpg11 : prodGuard keep 1 1 .start (s1.mem.view (prodAgent 1 1)) :=
    prodGuard_sameLocal (hpsame1 1) (hst (.prod 1 1))
  have hcnt1' : s1.mem.cell (counterAddr 1) = .of .nat 0 := by
    change s1.mem.cell (counterAddr (peerFin 0)) = _; rw [hcnt1]; exact hcz 1
  have hpc10 : s1.pc (prodAgent 1 0) = some (.ready (.prod .start)) := by
    have h0 := hppc1 0; simp only [Fin.val_zero] at h0
    change s1.pc (prodAgent (peerFin 0) 0) = _; rw [h0]; exact hpc0 (.prod 1 0)
  have hpc11 : s1.pc (prodAgent 1 1) = some (.ready (.prod .start)) := by
    have h1 := hppc1 1; simp only [Fin.val_one] at h1
    change s1.pc (prodAgent (peerFin 0) 1) = _; rw [h1]; exact hpc0 (.prod 1 1)
  obtain ⟨sc1, s2, hr2, hp2, hni2, hnr2, hrpc2, hrr2, _, _, hrdy1, hrdy0', _, hrs2, hsym2, hs11_2⟩ :=
    run_rank_prods (sp := sp) (keep := keep) (w := w) (s := s1) 1
      hp1 hni1 hnr1 hrpc1 hrr1 hpc10 hpc11 hpg10 hpg11 hcnt1' (fun _ _ => trivial)
  have hs11_init : (ringInstalled firstCall).cell (symmAddr 1 1) = .of .int 0 := by
    simp [ringInstalled, rsCounterInstalled, symmSignalInstalled, firstCall,
      symmAddr, counterAddr, readyAddr, symmSignalAddr, rsCounterAddr, DistState.cell_putCell_ne]
  refine ⟨s2, ⟨⟨sc0 ++ sc1, run_append hr1 hr2⟩, hp2, hni2, hnr2, hrpc2, hrr2, ?_, ?_, ?_, ?_⟩⟩
  · intro r; fin_cases r
    · change (s2.mem.cell (readyAddr (peerFin 1))).readAs .nat = some 1; rw [hrdy0']; exact hrdy0
    · exact hrdy1
  · intro r seg; rw [hrs2 r seg, hrs1 r seg]; exact hrsz r seg
  · intro r seg; rw [hsym2 r seg, hsym1 r seg]; exact hsz r seg
  · rw [hs11_2, hs11_1]; exact hs11_init

/-! ### Generic ring-stage step helpers for concrete negative traces -/

private theorem ring_seg_acc_of_foot (sp : RingSpec) (keep : Bool) (w : CellWrites) (r pid : Fin 2) (sr : RPC)
    (s : Config PC) (hI : ringGuard r pid sr (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hreads : ∀ q ∈ (((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).reads s.mem,
      AccessibleAt (mkLaunch sp keep w).symm (ringAgent r pid) q)
    (hwrites : ∀ q ∈ (((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).writes s.mem,
      AccessibleAt (mkLaunch sp keep w).symm (ringAgent r pid) q) :
    ∀ q, q ∈ (((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).reads s.mem ∪
        (((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).writes s.mem →
      AccessibleAt (mkLaunch sp keep w).symm (ringAgent r pid) q ∧ ¬ InFlight s.trace q := by
  intro q hq
  refine ⟨?_, not_inFlight_of_noInit hni q⟩
  rcases Set.mem_union _ _ _ |>.mp hq with hr | hw
  · exact hreads q hr
  · exact hwrites q hw

/-- Advance ring CTA `(r, pid)` by one segment step when `sp.rc r pid sr = ringCursor r pid sr`. -/
private theorem step_ring_seg_std {sp : RingSpec} {keep : Bool} {w : CellWrites} {s : Config PC}
    {r pid : Fin 2} {sr : RPC}
    (hrc : sp.rc r pid sr = ringCursor r pid sr)
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring sr)))
    (hI : Inv keep (.ring r pid) (.ring sr) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ mem, ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run s.mem = some mem ∧
      step (mkLaunch sp keep w) s (.agent (ringAgent r pid))
        { mem := mem
          history := s.history ++ [.segment (ringAgent r pid)
            (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads s.mem)
            (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes s.mem)]
          pending := s.pending
          pc := Function.update s.pc (ringAgent r pid)
            (fixedNext ((specStagesOf sp keep (.ring r pid)).cont (.ring sr)) (sp.rg r pid sr)).cursor } := by
  have hgd : ringGuard r pid sr (s.mem.view (ringAgent r pid)) := inv_guard hI
  have hprog : (mkLaunch sp keep w).program (ringAgent r pid) = (specStagesOf sp keep (.ring r pid)).program := by
    change (mkLaunch sp keep w).program (Who.ring r pid).agent = _; rw [mkLaunch_program]
  have hseg_eq : ((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr) =
      (stagesOf keep (.ring r pid)).program.segment (.ring sr) := by
    rw [hprog]; simp only [specStagesOf, specRingPC, stagesOf, ringPC, localStages, Stages.program]
    congr 1 <;> (try funext σ; simp [hrc])
  obtain ⟨mem, hrun⟩ := seg_run_some keep (.ring r pid) (.ring sr) s.mem hI
  have hnx : ((mkLaunch sp keep w).program (ringAgent r pid)).next (.ring sr) s.mem =
      fixedNext ((specStagesOf sp keep (.ring r pid)).cont (.ring sr)) (sp.rg r pid sr) := by
    rw [hprog]; exact (specStagesOf_good sp keep (.ring r pid)).next (.ring sr) s.mem hgd
  have hacc : ∀ q, q ∈ (((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).reads s.mem ∪
      (((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).writes s.mem →
      AccessibleAt (mkLaunch sp keep w).symm (ringAgent r pid) q ∧ ¬ InFlight s.trace q := by
    rw [hseg_eq]
    exact fun q hq => seg_access keep w (.ring r pid) (.ring sr) s hI hni q
      (by change q ∈ (((launch keep w).program (Who.ring r pid).agent).segment (.ring sr)).reads s.mem ∪ _; rw [launch_program]; exact hq)
  have hst : step (mkLaunch sp keep w) s (.agent (ringAgent r pid))
      { mem := mem
        history := s.history ++ [.segment (ringAgent r pid)
          ((((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).reads s.mem)
          ((((mkLaunch sp keep w).program (ringAgent r pid)).segment (.ring sr)).writes s.mem)]
        pending := s.pending
        pc := Function.update s.pc (ringAgent r pid)
          (((mkLaunch sp keep w).program (ringAgent r pid)).next (.ring sr) s.mem).cursor } :=
    .segment hpc rfl (by rw [hprog]; rfl) hacc (by rw [hseg_eq]; exact hrun)
  rw [hnx, hseg_eq] at hst
  exact ⟨mem, hrun, hst⟩

private theorem step_ring_seg_after {sp : RingSpec} {keep : Bool} {w : CellWrites} {s0 s : Config PC} {ch : Choice}
    (_prev : step (mkLaunch sp keep w) s0 ch s)
    {r pid : Fin 2} {sr : RPC}
    (hrc : sp.rc r pid sr = ringCursor r pid sr)
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring sr)))
    (hI : Inv keep (.ring r pid) (.ring sr) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ mem, ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run s.mem = some mem ∧
      step (mkLaunch sp keep w) s (.agent (ringAgent r pid))
        { mem := mem
          history := s.history ++ [.segment (ringAgent r pid)
            (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads s.mem)
            (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes s.mem)]
          pending := s.pending
          pc := Function.update s.pc (ringAgent r pid)
            (fixedNext ((specStagesOf sp keep (.ring r pid)).cont (.ring sr)) (sp.rg r pid sr)).cursor } :=
  step_ring_seg_std (sp := sp) (keep := keep) (w := w) hrc hpc hI hni

/-- Soundness of `symmAddr 1 1 ∈ writes` for `ring 0 0`'s round-0 compute segment whenever
`symmAddr 1 1` holds `.of .int 0` before the store (via `FootprintSound.frame` + `r0_mem_eq`). -/
private theorem r0_writes_symm11_of_int0 {σ σ' : DistState} {seg : Segment}
    (hfp : seg.FootprintSound) (hrun : seg.run σ = some σ')
    (hpre : σ.cell (symmAddr 1 1) = .of .int 0)
    (hpost : ∃ x : ℝ, σ'.cell (symmAddr 1 1) = fp16Cell x) :
    symmAddr 1 1 ∈ seg.writes σ := by
  by_contra hnw
  have heq := hfp.frame σ σ' hrun (symmAddr 1 1) hnw
  obtain ⟨x, hx⟩ := hpost
  rw [hpre, hx] at heq
  cases heq

/-- Soundness of `symmAddr 1 1 ∈ reads` for `ring 1 0`'s round-1 compute segment
(via `FootprintSound.reads_determine` + `r1_mem_eq`). -/
private theorem r1_reads_symm11_of_store {seg : Segment}
    (hfp : seg.FootprintSound) (hag : seg.agent = ringAgent 1 0)
    {σ : DistState}
    (hval : ∀ τ τ', DistState.SameLocal (ringAgent 1 0) σ τ → seg.run τ = some τ' →
      τ'.cell (outAddr 1 0) =
        fp16Cell ((fp16Val (τ.cell (inAddr 1 2)) + fp16Val (τ.cell (inAddr 1 3))) +
                  fp16Val (τ.cell (symmAddr 1 1))))
    (hrun1 : ∃ σ1', seg.run σ = some σ1') :
    symmAddr 1 1 ∈ seg.reads σ := by
  by_contra hnr
  obtain ⟨σ1', hrun1⟩ := hrun1
  let σ2 := σ.putCell (symmAddr 1 1) (fp16Cell (fp16Val (σ.cell (symmAddr 1 1)) + 1))
  have hagrees : DistState.AgreesOn (seg.reads σ) σ σ2 := by
    intro q hq
    have hne : q ≠ symmAddr 1 1 := fun e => hnr (e ▸ hq)
    exact (DistState.cell_putCell_ne (σ := σ) (p := symmAddr 1 1) (q := q) (v := _) hne).symm
  have hsame : DistState.SameLocal seg.agent σ σ2 := by
    rw [hag]; exact DistState.sameLocal_putCell _ _ _ _
  obtain ⟨_, hwEq, hdet⟩ := hfp.reads_determine σ σ2 hagrees hsame
  obtain ⟨σ2', hrun2, hagreeW, _⟩ := hdet σ1' hrun1
  have hv1 := hval σ σ1' (by unfold DistState.SameLocal; rfl) hrun1
  have hv2 := hval σ2 σ2' (DistState.sameLocal_putCell _ _ _ _) hrun2
  have hin2 : σ2.cell (inAddr 1 2) = σ.cell (inAddr 1 2) :=
    DistState.cell_putCell_ne (σ := σ) (p := symmAddr 1 1) (q := inAddr 1 2) (v := _) (by simp [inAddr, symmAddr])
  have hin3 : σ2.cell (inAddr 1 3) = σ.cell (inAddr 1 3) :=
    DistState.cell_putCell_ne (σ := σ) (p := symmAddr 1 1) (q := inAddr 1 3) (v := _) (by simp [inAddr, symmAddr])
  have hsy2 : σ2.cell (symmAddr 1 1) = fp16Cell (fp16Val (σ.cell (symmAddr 1 1)) + 1) :=
    DistState.cell_putCell _ _ _
  have hout_eq : σ1'.cell (outAddr 1 0) = σ2'.cell (outAddr 1 0) := by
    by_cases hw : outAddr 1 0 ∈ seg.writes σ
    · exact hagreeW (outAddr 1 0) hw
    · have hw2 : outAddr 1 0 ∉ seg.writes σ2 := by rw [hwEq]; exact hw
      rw [hfp.frame σ σ1' hrun1 _ hw, hfp.frame σ2 σ2' hrun2 _ hw2]
      exact (DistState.cell_putCell_ne (σ := σ) (p := symmAddr 1 1) (q := outAddr 1 0) (v := _) (by simp [outAddr, symmAddr])).symm
  rw [hv1, hv2, hin2, hin3, hsy2, fp16Val_cell] at hout_eq
  have hreal := congrArg fp16Val hout_eq
  simp only [fp16Val_cell] at hreal
  linarith

private theorem std_r1_store_val {keep : Bool} {τ τ' : DistState}
    (hI : RingRegsAt 1 0 1 (τ.view (ringAgent 1 0)))
    (hrun : ((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).run τ = some τ') :
    τ'.cell (outAddr 1 0) =
      fp16Cell ((fp16Val (τ.cell (inAddr 1 2)) + fp16Val (τ.cell (inAddr 1 3))) +
                fp16Val (τ.cell (symmAddr 1 1))) := by
  have hb : ((stagesOf keep (.ring 1 0)).base.segment ((stagesOf keep (.ring 1 0)).cursorOf (.ring .r1ComputePub))).run τ =
      some τ' := by
    have hgd : (stagesOf keep (.ring 1 0)).guard (.ring .r1ComputePub) (τ.view (stagesOf keep (.ring 1 0)).agent) := hI
    simpa [Stages.program, hgd] using hrun
  obtain ⟨cut, hp, hv⟩ := A2AConsumerGuards.run_view (args := ringArgs 1 0) (c := ⟨1, [0]⟩) rfl hb
  change (r1Cursor 1).prepare (ringArgs 1 0) (τ.view (ringAgent 1 0)) = some cut at hp
  change τ'.view (ringAgent 1 0) = cut.evaluated.state at hv
  have htm : (ringElectedBody.start.prepare (ringArgs 1 0) (r1PostState 1 0 (τ.view (ringAgent 1 0)))).map
      (fun c => c.evaluated.state.mem) = some (r1PostState 1 0 (τ.view (ringAgent 1 0))).mem := by
    ring_kernel_rfl
  have hmem_eq : cut.evaluated.state.mem = (r1PostState 1 0 (τ.view (ringAgent 1 0))).mem := by
    have hfull := congrArg (Option.map fun x => x.1.mem) (r1Cursor_prepare_full 1 0 (τ.view (ringAgent 1 0)))
    simp only [Fin.val_one, Fin.val_zero] at hfull
    have hI' : τ.view (ringAgent 1 0) = setRingRegs 1 0 1 (τ.view (ringAgent 1 0)) := hI
    rw [← hI', hp] at hfull
    simp only [Option.map_map, Option.map_some] at hfull
    exact Option.some.inj (hfull.trans htm)
  have hvis : ∀ n i, ViewName.Visible (ringAgent 1 0) ⟨.global 1, n, i⟩ := fun _ _ =>
    (by decide : ViewName.Visible (ringAgent 1 0) ⟨.global 1, "", 0⟩)
  have hin : ∀ i, (τ.view (ringAgent 1 0)).mem "input" i = τ.cell (inAddr 1 i) := fun i => by
    rw [cell_view (a := ringAgent 1 0) (c := ⟨1, [0]⟩) rfl τ (inAddr 1 i) (hvis _ _)]
    have hn : ViewName.ofSpace (ringAgent 1 0) (.global 1) "input" = "input" := by decide
    exact congrArg (fun nm => (τ.view (ringAgent 1 0)).mem nm i) hn.symm
  have hsym : (τ.view (ringAgent 1 0)).mem "symm" 1 = τ.cell (symmAddr 1 1) := by
    rw [cell_view (a := ringAgent 1 0) (c := ⟨1, [0]⟩) rfl τ (symmAddr 1 1) (hvis _ _)]
    have hn : ViewName.ofSpace (ringAgent 1 0) (.global 1) "symm" = "symm" := by decide
    exact congrArg (fun nm => (τ.view (ringAgent 1 0)).mem nm 1) hn.symm
  rw [cell_view (a := ringAgent 1 0) (c := ⟨1, [0]⟩) rfl τ' (outAddr 1 0) (hvis _ _)]
  have hnm : ViewName.ofSpace (ringAgent 1 0) (.global 1) "output" = "output" := by decide
  change (τ'.view (ringAgent 1 0)).mem (ViewName.ofSpace (ringAgent 1 0) (.global 1) "output") 0 = _
  rw [hnm, hv, hmem_eq, (r1_mem_eq (τ.view (ringAgent 1 0))).2]
  simp only [BlockState.writeMemTyped, ldMem_eq, hin, hsym]; rfl

private theorem std_r0_store_val {keep : Bool} {τ τ' : DistState}
    (hI : RingRegsAt 0 0 1 (τ.view (ringAgent 0 0)))
    (hrun : ((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).run τ = some τ') :
    ∃ x : ℝ, τ'.cell (symmAddr 1 1) = fp16Cell x := by
  have hb : ((stagesOf keep (.ring 0 0)).base.segment ((stagesOf keep (.ring 0 0)).cursorOf (.ring .r0ComputePub))).run τ =
      some τ' := by
    have hgd : (stagesOf keep (.ring 0 0)).guard (.ring .r0ComputePub) (τ.view (stagesOf keep (.ring 0 0)).agent) := hI
    simpa [Stages.program, hgd] using hrun
  obtain ⟨cut, hp, hv⟩ := A2AConsumerGuards.run_view (args := ringArgs 0 0) (c := ⟨0, [0]⟩) rfl hb
  change (r0Cursor 0 0).prepare (ringArgs 0 0) (τ.view (ringAgent 0 0)) = some cut at hp
  change τ'.view (ringAgent 0 0) = cut.evaluated.state at hv
  have htm : ((r0Tail 0).prepare (ringArgs 0 0) (r0PostState 0 0 (τ.view (ringAgent 0 0)))).map
      (fun c => c.evaluated.state.mem) = some (r0PostState 0 0 (τ.view (ringAgent 0 0))).mem := by
    ring_kernel_rfl
  have hmem_eq : cut.evaluated.state.mem = (r0PostState 0 0 (τ.view (ringAgent 0 0))).mem := by
    have hfull := congrArg (Option.map fun x => x.1.mem) (r0Cursor_prepare_full 0 0 (τ.view (ringAgent 0 0)))
    simp only [Fin.val_zero, peerOf] at hfull
    have hI' : τ.view (ringAgent 0 0) = setRingRegs 0 0 1 (τ.view (ringAgent 0 0)) := hI
    rw [← hI', hp] at hfull
    simp only [Option.map_map, Option.map_some] at hfull
    exact Option.some.inj (hfull.trans htm)
  rw [cell_view (a := ringAgent 0 0) (c := ⟨0, [0]⟩) rfl τ' (symmAddr 1 1) (by decide)]
  have hnm : ViewName.ofSpace (ringAgent 0 0) (.global 1) "symm" = peerSymmView 0 0 := by decide
  change ∃ x : ℝ, (τ'.view (ringAgent 0 0)).mem (ViewName.ofSpace (ringAgent 0 0) (.global 1) "symm") 1 = fp16Cell x
  rw [hnm, hv, hmem_eq, (r0_mem_eq (τ.view (ringAgent 0 0))).1]
  simp only [BlockState.writeMemTyped, peerSymmView, ldMem_eq]
  exact ⟨_, rfl⟩

/-! ### Negative 1: Unrepaired release-only `rs_counter` (`moe_reduce_rs.py:723`) -/

/-- Unrepaired release-only elected branch (`moe_reduce_rs.py:723–726` counter atomic with
`libshmem_device.fence()` kept from `moe_reduce_rs_fixed.py`): mutates `acq_rel` back to
`release` on the fenced launch to isolate the counter repair. -/
def origRingElected (symm_signal_this_chunk_ptr counter_this_chunk_ptr : RegionName) : Body :=
  with_triton_signature ringSig in triton {
    value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="release")
    if value == npid - 1:
        libshmem_device.fence()
        libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,
                                  libshmem_device.NVSHMEM_SIGNAL_SET, peer)
}

def origRingElectedBody : Body := origRingElected "symm_signal" "rs_counter"

def origR0Tail (r : Nat) : Cursor :=
  { work := [.code origRingElectedBody.nodes, .code [.code [setSegmentStmt r]], .code ringReceiveBody.nodes] }

def origR0Cursor (r pid : Nat) : Cursor :=
  { work := [.code (r0ComputeBody r pid).nodes, .code [.code [restoreNpidStmt]],
             .code origRingElectedBody.nodes, .code [.code [setSegmentStmt r]], .code ringReceiveBody.nodes] }

def origR1Cursor (r : Nat) : Cursor :=
  { work := [.code (r1ComputeBody r).nodes, .code [.code [restoreNpidStmt]],
             .code origRingElectedBody.nodes] }

def negRelCursor (r pid : Nat) : RPC → Cursor
  | .r0ComputePub => origR0Cursor r pid
  | .r1ComputePub => origR1Cursor r
  | s => ringCursor r pid s

def negRelGroup (r pid : Nat) : RPC → Option (Emission × List Emission)
  | .r0ComputePub => headsOfCut (ringAgent r pid) ((origR0Tail r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) default))
  | .r1ComputePub => headsOfCut (ringAgent r pid) (origRingElectedBody.start.prepare (ringArgs r pid) (setRingRegs r pid r default))
  | s => ringGroup r pid s

private theorem orig_rmw_groups_event (r pid : Fin 2) :
    (negRelGroup r pid .r0ComputePub).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (ringAgent r pid, .access .update (rsCounterAddr r (peerOf r)) (.atomic .sys .release), []) ∧
    (negRelGroup r pid .r1ComputePub).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (ringAgent r pid, .access .update (rsCounterAddr r r) (.atomic .sys .release), []) := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

private def origRmwView (r pid seg : Nat) (o : Option (Emission × List Emission)) :
    Option (Agent × Event × List Emission × MemCell × MemCell) :=
  match o with
  | some (⟨a, e, .update f⟩, t) => some (a, e, t, f (.of .nat 0), f (.of .nat 1))
  | _ => none

private theorem orig_rmw0_group (r pid : Fin 2) : ∃ f : MemCell → MemCell,
    negRelGroup r pid .r0ComputePub =
      some (⟨ringAgent r pid, .access .update (rsCounterAddr r (peerOf r)) (.atomic .sys .release), .update f⟩, []) ∧
    f (.of .nat 0) = .of .nat 1 ∧ f (.of .nat 1) = .of .nat 2 := by
  have hv : origRmwView r pid (peerOf r) (negRelGroup r pid .r0ComputePub) =
      some (ringAgent r pid, .access .update (rsCounterAddr r (peerOf r)) (.atomic .sys .release), [],
        .of .nat 1, .of .nat 2) := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  rcases hg : negRelGroup r pid .r0ComputePub with _ | ⟨⟨a, e, d⟩, t⟩
  · rw [hg] at hv; cases hv
  · rw [hg] at hv
    cases d with
    | update f =>
      simp only [origRmwView, Option.some.injEq, Prod.mk.injEq] at hv
      obtain ⟨rfl, rfl, rfl, h0, h1⟩ := hv; exact ⟨f, rfl, h0, h1⟩
    | _ => simp [origRmwView] at hv

private theorem origR0Cursor_prepare_full (r pid : Fin 2) (b : BlockState) :
    ((origR0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
      (fun c => (c.evaluated.state, c.evaluated.code, c.next)) =
    ((origR0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map
      (fun c => (c.evaluated.state, bodyCode (r0ComputeBody r pid) ++ [restoreNpidStmt] ++ c.evaluated.code, c.next)) := by
  have hstep := r0Compute_step r pid b
  fin_cases r <;> fin_cases pid
  all_goals rewrite_ring_chunk hstep; ring_kernel_rfl

private theorem origR1Cursor_prepare_full (r pid : Fin 2) (b : BlockState) :
    ((origR1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
      (fun c => (c.evaluated.state, c.evaluated.code, c.next)) =
    (origRingElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map
      (fun c => (c.evaluated.state, bodyCode (r1ComputeBody r) ++ [restoreNpidStmt] ++ c.evaluated.code, c.next)) := by
  have hstep := r1Compute_step r pid b
  fin_cases r <;> fin_cases pid
  all_goals rewrite_ring_chunk hstep; ring_kernel_rfl

private theorem orig_cut_r0ComputePub (r pid : Fin 2) (b : BlockState) :
    ((origR0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((origR0Cursor r pid).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((origR0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      negRelGroup r pid .r0ComputePub := by
  have heq := congrArg (Option.map fun x => (x.1, x.2.2)) (origR0Cursor_prepare_full r pid b)
  simp only [Option.map_map] at heq
  have htail_some : ((origR0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).isSome = Bool.true := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  have htail_heads : headsOfCut (ringAgent r pid) ((origR0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)) =
      negRelGroup r pid .r0ComputePub := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  obtain ⟨c2, hc2⟩ := Option.isSome_iff_exists.mp htail_some
  rw [hc2] at heq htail_heads
  obtain ⟨c1, hc1, hpair⟩ := Option.map_eq_some_iff.mp heq
  have hnext : c1.next = c2.next := (Prod.mk.inj hpair).2
  refine ⟨by rw [hc1]; rfl, by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl, ?_⟩
  simp only [headsOfCut, hc1, Option.bind_some, hnext]
  simpa [headsOfCut] using htail_heads

private theorem orig_cut_r1ComputePub (r pid : Fin 2) (b : BlockState) :
    ((origR1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).isSome = Bool.true ∧
    ((origR1Cursor r).enter (setRingRegs r pid r b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((origR1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)) =
      negRelGroup r pid .r1ComputePub := by
  have heq := congrArg (Option.map fun x => (x.1, x.2.2)) (origR1Cursor_prepare_full r pid b)
  simp only [Option.map_map] at heq
  have htail_some : (origRingElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).isSome = Bool.true := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  have htail_heads : headsOfCut (ringAgent r pid) (origRingElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)) =
      negRelGroup r pid .r1ComputePub := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  obtain ⟨c2, hc2⟩ := Option.isSome_iff_exists.mp htail_some
  rw [hc2] at heq htail_heads
  obtain ⟨c1, hc1, hpair⟩ := Option.map_eq_some_iff.mp heq
  have hnext : c1.next = c2.next := (Prod.mk.inj hpair).2
  refine ⟨by rw [hc1]; rfl, by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl, ?_⟩
  simp only [headsOfCut, hc1, Option.bind_some, hnext]
  simpa [headsOfCut] using htail_heads

def negRelSpec : RingSpec where
  rc := negRelCursor
  rg := negRelGroup
  rcont := ringCont
  facts := fun r pid s b g => by
    cases s with
    | r0ComputePub =>
      have hI : b = setRingRegs r pid (peerOf r) b := g
      rw [hI]; exact orig_cut_r0ComputePub r pid b
    | r1ComputePub =>
      have hI : b = setRingRegs r pid r b := g
      rw [hI]; exact orig_cut_r1ComputePub r pid b
    | ready | r0Fence | r0Branch _ | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | r1Branch _ | done | stuck =>
      exact ring_facts r pid _ b g
  gok := fun r pid s h tl hg vs => by
    cases s with
    | r0ComputePub =>
      have hrmw := (orig_rmw_groups_event r pid).1; rw [hg] at hrmw
      refine groupOk_access' hrmw ?_
      by_cases h0 : vs = [some (lastVal Bool.false)]
      · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, h0]
      · by_cases h1 : vs = [some (lastVal Bool.true)]
        · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, if_neg h0, if_pos h1]
        · exact .inl (by simp [ringCont, h0, h1])
    | r1ComputePub =>
      have hrmw := (orig_rmw_groups_event r pid).2; rw [hg] at hrmw
      refine groupOk_access' hrmw ?_
      by_cases h0 : vs = [some (lastVal Bool.false)]
      · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, h0]
      · by_cases h1 : vs = [some (lastVal Bool.true)]
        · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, if_neg h0, if_pos h1]
        · exact .inl (by simp [ringCont, h0, h1])
    | ready | r0Fence | r0Branch _ | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | r1Branch _ | done | stuck =>
      exact groupOf_ok Bool.false (.ring r pid) (.ring _) hg vs

/-- **Negative 1 launch:** unrepaired release-only `rs_counter` (`moe_reduce_rs.py:723`). -/
def negRelLaunch (keep : Bool) (w : CellWrites) : Launch PC :=
  mkLaunch negRelSpec keep w

theorem negRelLaunch_sound (keep : Bool) (w : CellWrites) : SoundLaunch (negRelLaunch keep w) :=
  mkLaunch_sound negRelSpec keep w

/-! ### Negative 2a: Deleted round-1 `signal_wait_until` (`moe_reduce_rs.py:686`) -/

/-- Round-1 receive cursor with `signal_wait_until` (`moe_reduce_rs.py:686`) deleted: sets
`segment := r` and enters `__syncthreads()` (`moe_reduce_rs.py:688`) directly. -/
def noWaitCursor (r : Nat) : Cursor :=
  { work := .code [.code [setSegmentStmt r]] :: (kR1PhaseArr r).work }

def negNoWaitCursor (r pid : Nat) : RPC → Cursor
  | .r0Branch Bool.false => noWaitCursor r
  | .r1Wait => noWaitCursor r
  | s => ringCursor r pid s

def negNoWaitGroup (r pid : Nat) : RPC → Option (Emission × List Emission)
  | .r0Branch Bool.false => ringGroup r pid .r1PhaseArr
  | .r1Wait => ringGroup r pid .r1PhaseArr
  | s => ringGroup r pid s

def negNoWaitCont : RPC → List (Option MemCell) → RPC
  | .r0Branch Bool.false, _ => .r1PhaseWait
  | .r1Wait, _ => .r1PhaseWait
  | s, vs => ringCont s vs

private theorem cut_noWait (r pid : Fin 2) (b : BlockState) :
    ((noWaitCursor r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((noWaitCursor r).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((noWaitCursor r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      ringGroup r pid .r1PhaseArr := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

def negNoWaitSpec : RingSpec where
  rc := negNoWaitCursor
  rg := negNoWaitGroup
  rcont := negNoWaitCont
  facts := fun r pid s b g => by
    cases s with
    | r0Branch b0 =>
      cases b0
      · have hI : b = setRingRegs r pid (peerOf r) b := g; rw [hI]; exact cut_noWait r pid b
      · exact ring_facts r pid (.r0Branch Bool.true) b g
    | r1Wait =>
      have hI : b = setRingRegs r pid (peerOf r) b := g; rw [hI]; exact cut_noWait r pid b
    | ready | r0ComputePub | r0Fence | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done | stuck =>
      exact ring_facts r pid _ b g
  gok := fun r pid s h tl hg vs => by
    cases s with
    | r0Branch b0 =>
      cases b0
      · exact groupOf_ok Bool.false (.ring r pid) (.ring .r1PhaseArr) hg vs
      · exact groupOf_ok Bool.false (.ring r pid) (.ring (.r0Branch Bool.true)) hg vs
    | r1Wait => exact groupOf_ok Bool.false (.ring r pid) (.ring .r1PhaseArr) hg vs
    | ready | r0ComputePub | r0Fence | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done | stuck =>
      exact groupOf_ok Bool.false (.ring r pid) (.ring _) hg vs

/-- **Negative 2a launch:** round-1 `signal_wait_until` (`moe_reduce_rs.py:686`) deleted. -/
def negNoWaitLaunch (keep : Bool) (w : CellWrites) : Launch PC :=
  mkLaunch negNoWaitSpec keep w

theorem negNoWaitLaunch_sound (keep : Bool) (w : CellWrites) : SoundLaunch (negNoWaitLaunch keep w) :=
  mkLaunch_sound negNoWaitSpec keep w

/-! ### Negative 3: Stage-transition mutation equivalent to `value == 0` in round 0 -/

open Classical in
/-- Mutated round-0 election transition: first arriver (`old = 0`) takes `.r0Fence` → `.r0Branch true`
and immediately fences and signals the peer before the second CTA stores. -/
def negElectCont : RPC → List (Option MemCell) → RPC
  | .r0ComputePub, vs =>
    if vs = [some (lastVal Bool.false)] then .r0Fence
    else if vs = [some (lastVal Bool.true)] then .r0Branch Bool.false
    else .stuck
  | s, vs => ringCont s vs

def negElectSpec : RingSpec where
  rc := ringCursor
  rg := ringGroup
  rcont := negElectCont
  facts := fun r pid s b g => ring_facts r pid s b g
  gok := fun r pid s h tl hg vs => by
    cases s with
    | r0ComputePub =>
      have hrmw := (rmw_groups_event r pid).1; rw [hg] at hrmw
      refine groupOk_access' hrmw ?_
      by_cases h0 : vs = [some (lastVal Bool.false)]
      · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, negElectCont, h0]
      · by_cases h1 : vs = [some (lastVal Bool.true)]
        · exact .inr fun c _ => by simp [ringArr, afterPhaseArr, negElectCont, if_neg h0, if_pos h1]
        · exact .inl (by simp [negElectCont, h0, h1])
    | ready => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .ready) hg vs
    | r0Fence => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .r0Fence) hg vs
    | r0Branch b0 => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring (.r0Branch b0)) hg vs
    | r1Wait => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .r1Wait) hg vs
    | r1PhaseArr => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .r1PhaseArr) hg vs
    | r1PhaseWait => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .r1PhaseWait) hg vs
    | r1ComputePub => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .r1ComputePub) hg vs
    | r1Fence => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .r1Fence) hg vs
    | r1Branch b0 => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring (.r1Branch b0)) hg vs
    | done => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .done) hg vs
    | stuck => simpa [negElectCont] using groupOf_ok Bool.false (.ring r pid) (.ring .stuck) hg vs

/-- **Negative 3 launch:** stage-transition mutation equivalent to `value == 0` in round 0
(`negElectCont` sends the first arriver `old = 0` into `.r0Fence` → `.r0Branch true`; compiled
guard and round 1 unchanged). -/
def negElectLaunch (keep : Bool) (w : CellWrites) : Launch PC :=
  mkLaunch negElectSpec keep w

theorem negElectLaunch_sound (keep : Bool) (w : CellWrites) : SoundLaunch (negElectLaunch keep w) :=
  mkLaunch_sound negElectSpec keep w

/-! ### Negative 4: Liveness control (`signal_wait_until` threshold `CMP_EQ, 2`) -/

/-- `ringReceive` (`moe_reduce_rs.py:685–688`) with wait threshold mutated from `1` to `2`. -/
def ringReceiveWait2 (symm_signal_this_chunk_ptr : RegionName) : Body :=
  with_triton_signature ringSig in triton {
  if thread_idx == 0:
      libshmem_device.signal_wait_until(symm_signal_this_chunk_ptr + segment,
                                        libshmem_device.NVSHMEM_CMP_EQ, 2)
  __syncthreads()
}

def wait2Cursor (r : Nat) : Cursor :=
  { work := [.code [.code [setSegmentStmt r]], .code (ringReceiveWait2 "symm_signal").nodes] }

def negWait2Cursor (r pid : Nat) : RPC → Cursor
  | .r0Branch Bool.false => wait2Cursor r
  | .r1Wait => wait2Cursor r
  | s => ringCursor r pid s

def negWait2Group (r pid : Nat) : RPC → Option (Emission × List Emission)
  | .r0Branch Bool.false => some (⟨ringAgent r pid, .wait (.word (symmSignalAddr r r)) .eq 2 (.shmem .acquire), .noValue⟩, [])
  | .r1Wait => some (⟨ringAgent r pid, .wait (.word (symmSignalAddr r r)) .eq 2 (.shmem .acquire), .noValue⟩, [])
  | s => ringGroup r pid s

private theorem cut_wait2 (r pid : Fin 2) (b : BlockState) :
    ((wait2Cursor r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    ((wait2Cursor r).enter (setRingRegs r pid (peerOf r) b)).isSome = Bool.true ∧
    headsOfCut (ringAgent r pid) ((wait2Cursor r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)) =
      negWait2Group r pid .r1Wait := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, by ring_kernel_rfl⟩

def negWait2Spec : RingSpec where
  rc := negWait2Cursor
  rg := negWait2Group
  rcont := ringCont
  facts := fun r pid s b g => by
    cases s with
    | r0Branch b0 =>
      cases b0
      · have hI : b = setRingRegs r pid (peerOf r) b := g; rw [hI]; exact cut_wait2 r pid b
      · exact ring_facts r pid (.r0Branch Bool.true) b g
    | r1Wait =>
      have hI : b = setRingRegs r pid (peerOf r) b := g; rw [hI]; exact cut_wait2 r pid b
    | ready | r0ComputePub | r0Fence | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done | stuck =>
      exact ring_facts r pid _ b g
  gok := fun r pid s h tl hg vs => by
    cases s with
    | r0Branch b0 =>
      cases b0
      · simp only [negWait2Group, Option.some.injEq, Prod.mk.injEq] at hg; obtain ⟨rfl, rfl⟩ := hg
        exact groupOk_single (eventOk_plain' (by simp [Event.bump?]) (by intro c cmp n m he; cases he; exact id))
          (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
      · exact groupOf_ok Bool.false (.ring r pid) (.ring (.r0Branch Bool.true)) hg vs
    | r1Wait =>
      simp only [negWait2Group, Option.some.injEq, Prod.mk.injEq] at hg; obtain ⟨rfl, rfl⟩ := hg
      exact groupOk_single (eventOk_plain' (by simp [Event.bump?]) (by intro c cmp n m he; cases he; exact id))
        (by simp) (.inr fun c _ => by simp [ringArr, afterPhaseArr, ringCont, Event.bump?])
    | ready | r0ComputePub | r0Fence | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done | stuck =>
      exact groupOf_ok Bool.false (.ring r pid) (.ring _) hg vs

/-- **Negative 4 launch:** round-1 `signal_wait_until` threshold mutated from `1` to `2`. -/
def negWait2Launch (keep : Bool) (w : CellWrites) : Launch PC :=
  mkLaunch negWait2Spec keep w

theorem negWait2Launch_sound (keep : Bool) (w : CellWrites) : SoundLaunch (negWait2Launch keep w) :=
  mkLaunch_sound negWait2Spec keep w

/-! ### Proof of Negative 4: `wrong_wait_not_can_complete` -/

/-- Stages of `ring 0 0` before (or at) the mutated `CMP_EQ, 2` wait, plus `stuck`. -/
private def PreWait2 : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring .ready)) => True
  | some (.ready (.ring .r0ComputePub)) => True
  | some (.ready (.ring .r0Fence)) => True
  | some (.ready (.ring (.r0Branch _))) => True
  | some (.ready (.ring .r1Wait)) => True
  | some (.ready (.ring .stuck)) => True
  | some (.waiting h t k) =>
      ∃ sr : RPC, (sr = .ready ∨ sr = .r0ComputePub ∨ sr = .r0Fence ∨ sr = .r0Branch Bool.false ∨
        sr = .r0Branch Bool.true ∨ sr = .r1Wait) ∧
        negWait2Group 0 0 sr = some (h, t) ∧ k = (specStagesOf negWait2Spec Bool.false (.ring 0 0)).cont (.ring sr)
  | _ => False

open Classical in
private theorem wait2_seg_no_symmSig (r pid : Fin 2) (b : BlockState) :
    ∀ σ σ', ((specStagesOf negWait2Spec Bool.false (.ring r pid)).program.segment (.ring .r1Wait)).run σ = some σ' →
      σ'.cell (symmSignalAddr 0 0) = σ.cell (symmSignalAddr 0 0) := by
  intro σ σ' hrun
  -- `wait2Cursor r` only runs `setSegmentStmt r` + `if thread_idx == 0:` (pure statements, no writes!)
  by_cases hg : ringGuard r pid .r1Wait (σ.view (ringAgent r pid))
  · have hfp := (specStagesOf_good negWait2Spec Bool.false (.ring r pid)).footprints (.ring .r1Wait)
    apply hfp.frame σ σ' hrun (symmSignalAddr 0 0)
    intro hm
    have hI : σ.view (ringAgent r pid) = setRingRegs r pid (peerOf r) (σ.view (ringAgent r pid)) := hg
    have hcut := cut_wait2 r pid (σ.view (ringAgent r pid))
    rw [← hI] at hcut
    obtain ⟨cut, h1⟩ := Option.isSome_iff_exists.mp hcut.1
    obtain ⟨e, he⟩ := A2AConsumerGuards.enter_of_prepare h1
    have hcut_pure : cut.evaluated.code.all pureStmt = Bool.true := by
      have hp : ((wait2Cursor r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) (σ.view (ringAgent r pid)))).map
          (fun c => c.evaluated.code.all pureStmt) = some Bool.true := by
        fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
      rw [← hI, h1] at hp; exact Option.some.inj hp
    have hprep : prepareLocal (ringArgs r pid) (wait2Cursor r) σ = some cut := by
      simpa [prepareLocal] using h1
    have hwd : ((specStagesOf negWait2Spec Bool.false (.ring r pid)).program.segment (.ring .r1Wait)).writes σ =
        ((agentProgramLocal (ringArgs r pid)).segment (wait2Cursor r)).writes σ := by
      have hgd' : ringGuard r pid .r1Wait (σ.view (ringArgs r pid).agent) := hg
      simp only [specStagesOf, specRingPC, localStages, Stages.program, negWait2Spec, negWait2Cursor, if_pos hgd']
    rw [hwd] at hm
    simp only [agentProgramLocal, hprep, enterDist_of_enter (args := ringArgs r pid) he, Segment.ofStmts] at hm
    obtain ⟨q', hq', -⟩ := hm
    rw [stmtsFoot_of_pure _ hcut_pure] at hq'
    exact hq'
  · have hgd' : ¬ ringGuard r pid .r1Wait (σ.view (ringArgs r pid).agent) := hg
    have hnone : ((specStagesOf negWait2Spec Bool.false (.ring r pid)).program.segment (.ring .r1Wait)).run σ = none := by
      simp only [specStagesOf, specRingPC, localStages, Stages.program, negWait2Spec, negWait2Cursor, if_neg hgd']
    rw [hnone] at hrun; cases hrun

private theorem pure_stage_no_writes (r pid : Fin 2) (sr : RPC)
    (hgd_tr : ∀ b, ringGuard r pid sr b)
    (hpure : ∀ b, ((negWait2Cursor r pid sr).prepare (ringArgs r pid) b).map (fun x => x.evaluated.code.all pureStmt) = some Bool.true)
    (σ σ' : DistState) (q : Addr)
    (hrun : ((specStagesOf negWait2Spec Bool.false (.ring r pid)).program.segment (.ring sr)).run σ = some σ') :
    σ'.cell q = σ.cell q := by
  have hfp := (specStagesOf_good negWait2Spec Bool.false (.ring r pid)).footprints (.ring sr)
  apply hfp.frame σ σ' hrun q
  intro hm
  have hp := hpure (σ.view (ringAgent r pid))
  obtain ⟨cut, h1, hpc⟩ := Option.map_eq_some_iff.mp hp
  obtain ⟨e, he⟩ := A2AConsumerGuards.enter_of_prepare h1
  have hprep : prepareLocal (ringArgs r pid) (negWait2Cursor r pid sr) σ = some cut := by simpa [prepareLocal] using h1
  have hgd' : ringGuard r pid sr (σ.view (ringArgs r pid).agent) := hgd_tr _
  simp only [specStagesOf, specRingPC, localStages, Stages.program, negWait2Spec, if_pos hgd',
    agentProgramLocal, hprep, enterDist_of_enter (args := ringArgs r pid) he, Segment.ofStmts] at hm
  obtain ⟨q', hq', -⟩ := hm
  rw [stmtsFoot_of_pure _ hpc] at hq'
  exact hq'

private theorem negWait2_other_grp_ne {keep : Bool} {r pid : Fin 2} {sr : RPC} {h : Emission}
    (hne : sr ≠ .r0Branch Bool.false ∧ sr ≠ .r0Branch Bool.true ∧ sr ≠ .r1Wait)
    (hgp : specGrpOf negWait2Spec keep (.ring r pid) (.ring sr) = some (h, []))
    (hw : writeAddr h.event = some (symmSignalAddr 0 0)) : False := by
  have hgp' : grpOf keep (.ring r pid) (.ring sr) = some (h, []) := by
    cases sr with
    | r0Branch b0 => cases b0 <;> simp at hne
    | r1Wait => simp at hne
    | ready | r0ComputePub | r0Fence | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done | stuck => exact hgp
  rcases grp_writeAddr_cases (keep := keep) (x := .ring r pid) (p := .ring sr) hgp' (by simp) hw with
    ⟨_, _, h1, -⟩ | ⟨_, _, h1, -⟩ | ⟨_, _, _, _, he⟩ | ⟨_, _, _, h2, _⟩ | ⟨_, _, _, _, he⟩ | ⟨r', _, _, _, he⟩
  · cases h1
  · cases h1
  · simp [rsCounterAddr, symmSignalAddr] at he
  · exact hne.2.1 (by cases h2; rfl)
  · simp [rsCounterAddr, symmSignalAddr] at he
  · simp [symmSignalAddr] at he
    have hne' : peerOf r' ≠ (r' : Nat) := by fin_cases r' <;> decide
    exact hne' (he.1.symm.trans he.2)

private theorem negWait2_inv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hu : SpecUInv negWait2Spec keep w s)
    (hns2 : (s.mem.cell (symmSignalAddr 0 0)).readAs .nat ≠ some 2)
    (hpre : PreWait2 (s.pc (ringAgent 0 0)))
    (st : step (negWait2Launch keep w) s ch u) :
    (u.mem.cell (symmSignalAddr 0 0)).readAs .nat ≠ some 2 ∧ PreWait2 (u.pc (ringAgent 0 0)) := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hgd : (specStagesOf negWait2Spec keep x).guard p (s.mem.view (specStagesOf negWait2Spec keep x).agent) := by
      by_contra g
      have hsu : (((mkLaunch negWait2Spec keep w).program x.agent).segment p).run s.mem = some mem := success
      rw [mkLaunch_program, (Stages.Exact.not_guard g).1] at hsu; cases hsu
    have hcell : mem.cell (symmSignalAddr 0 0) = s.mem.cell (symmSignalAddr 0 0) := by
      have hsu : (((mkLaunch negWait2Spec keep w).program x.agent).segment p).run s.mem = some mem := success
      rw [mkLaunch_program] at hsu
      cases x with
      | prod r j =>
        cases p with
        | ring _ => exact hgd.elim
        | prod sp0 =>
          have hI : Inv keep (.prod r j) (.prod sp0) (s.mem.view (Who.prod r j).agent) := hgd
          exact seg_keep hI hsu (footW_symmSignal (.prod r j) (.prod sp0) 0 0)
      | ring r pid =>
        cases p with
        | prod _ => exact hgd.elim
        | ring sr =>
          cases sr with
          | r0Branch b0 =>
            cases b0
            · exact wait2_seg_no_symmSig r pid default s.mem mem (by simpa [specStagesOf, specRingPC, localStages, Stages.program, negWait2Spec, negWait2Cursor] using hsu)
            · have hI : Inv keep (.ring r pid) (.ring (.r0Branch Bool.true)) (s.mem.view (Who.ring r pid).agent) := hgd
              exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring (.r0Branch Bool.true)) 0 0)
          | r1Wait =>
            exact wait2_seg_no_symmSig r pid default s.mem mem (by simpa [specStagesOf, specRingPC, localStages, Stages.program, negWait2Spec, negWait2Cursor] using hsu)
          | stuck => exact hgd.elim
          | ready =>
            have hI : Inv keep (.ring r pid) (.ring .ready) (s.mem.view (Who.ring r pid).agent) := hgd
            exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring .ready) 0 0)
          | r0ComputePub =>
            have hI : Inv keep (.ring r pid) (.ring .r0ComputePub) (s.mem.view (Who.ring r pid).agent) := hgd
            exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring .r0ComputePub) 0 0)
          | r0Fence =>
            have hI : Inv keep (.ring r pid) (.ring .r0Fence) (s.mem.view (Who.ring r pid).agent) := hgd
            exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring .r0Fence) 0 0)
          | r1PhaseArr =>
            exact pure_stage_no_writes r pid .r1PhaseArr (fun _ => trivial)
              (fun b => by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl) s.mem mem (symmSignalAddr 0 0) hsu
          | r1PhaseWait =>
            exact pure_stage_no_writes r pid .r1PhaseWait (fun _ => trivial)
              (fun b => by fin_cases r <;> fin_cases pid <;> ring_kernel_rfl) s.mem mem (symmSignalAddr 0 0) hsu
          | r1ComputePub =>
            have hI : Inv keep (.ring r pid) (.ring .r1ComputePub) (s.mem.view (Who.ring r pid).agent) := hgd
            exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring .r1ComputePub) 0 0)
          | r1Fence =>
            have hI : Inv keep (.ring r pid) (.ring .r1Fence) (s.mem.view (Who.ring r pid).agent) := hgd
            exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring .r1Fence) 0 0)
          | r1Branch b0 =>
            have hI : Inv keep (.ring r pid) (.ring (.r1Branch b0)) (s.mem.view (Who.ring r pid).agent) := hgd
            exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring (.r1Branch b0)) 0 0)
          | done =>
            have hI : Inv keep (.ring r pid) (.ring .done) (s.mem.view (Who.ring r pid).agent) := hgd
            exact seg_keep hI hsu (footW_symmSignal (.ring r pid) (.ring .done) 0 0)
    refine ⟨by change (mem.cell (symmSignalAddr 0 0)).readAs .nat ≠ some 2; rw [hcell]; exact hns2, ?_⟩
    by_cases hx : x = .ring 0 0
    · subst hx
      change PreWait2 (Function.update s.pc (ringAgent 0 0) _ (ringAgent 0 0))
      rw [Function.update_self]
      change PreWait2 (((mkLaunch negWait2Spec keep w).program (Who.ring 0 0).agent).next p s.mem).cursor
      rw [mkLaunch_program, (specStagesOf_good negWait2Spec keep (.ring 0 0)).next p s.mem hgd]
      change PreWait2 (s.pc (Who.ring 0 0).agent) at hpre
      rw [atPC] at hpre
      cases p with
      | prod _ => exact hgd.elim
      | ring sr =>
        cases sr with
        | ready =>
          simp only [specGrpOf, negWait2Spec, negWait2Group, ringGroup, fixedNext, Next.cursor, PreWait2]
          exact ⟨.ready, .inl rfl, rfl, rfl⟩
        | r0ComputePub =>
          obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep 0 0
          change ringGroup 0 0 .r0ComputePub = some (_, []) at hf
          simp only [specGrpOf, negWait2Spec, negWait2Group, Fin.val_zero, hf, fixedNext, Next.cursor, PreWait2]
          exact ⟨.r0ComputePub, .inr (.inl rfl), by simpa [negWait2Group] using hf, rfl⟩
        | r0Fence =>
          simp only [specGrpOf, negWait2Spec, negWait2Group, ringGroup, fixedNext, Next.cursor, PreWait2]
          exact ⟨.r0Fence, .inr (.inr (.inl rfl)), rfl, rfl⟩
        | r0Branch b0 =>
          cases b0
          · simp only [specGrpOf, negWait2Spec, negWait2Group, fixedNext, Next.cursor, PreWait2]
            exact ⟨.r0Branch Bool.false, .inr (.inr (.inr (.inl rfl))), rfl, rfl⟩
          · simp only [specGrpOf, negWait2Spec, negWait2Group, ringGroup, fixedNext, Next.cursor, PreWait2]
            exact ⟨.r0Branch Bool.true, by simp, rfl, rfl⟩
        | r1Wait =>
          simp only [specGrpOf, negWait2Spec, negWait2Group, fixedNext, Next.cursor, PreWait2]
          exact ⟨.r1Wait, by simp, rfl, rfl⟩
        | stuck => exact hgd.elim
        | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done => exact hpre.elim
    · have hne : ringAgent 0 0 ≠ x.agent := fun e => hx (Who.agent_inj e.symm)
      change PreWait2 (Function.update s.pc x.agent _ (ringAgent 0 0))
      rw [Function.update_of_ne hne]; exact hpre
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur := harr x; rw [atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    have ht : t = [] := by
      cases x with
      | prod r j => exact grpOf_tail_nil (keep := keep) (x := .prod r j) (p := p) hgp
      | ring r pid =>
        cases p with
        | prod _ => cases hgp
        | ring sr =>
          cases sr with
          | r0Branch b0 =>
            cases b0
            · simp only [specGrpOf, negWait2Spec, negWait2Group, Option.some.injEq, Prod.mk.injEq] at hgp; exact hgp.2.symm
            · exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring (.r0Branch Bool.true)) hgp
          | r1Wait => simp only [specGrpOf, negWait2Spec, negWait2Group, Option.some.injEq, Prod.mk.injEq] at hgp; exact hgp.2.symm
          | ready => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .ready) hgp
          | r0ComputePub => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .r0ComputePub) hgp
          | r0Fence => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .r0Fence) hgp
          | r1PhaseArr => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .r1PhaseArr) hgp
          | r1PhaseWait => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .r1PhaseWait) hgp
          | r1ComputePub => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .r1ComputePub) hgp
          | r1Fence => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .r1Fence) hgp
          | r1Branch b0 => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring (.r1Branch b0)) hgp
          | done => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .done) hgp
          | stuck => exact grpOf_tail_nil (keep := keep) (x := .ring r pid) (p := .ring .stuck) hgp
    subst ht
    have hns2' : (final.mem.cell (symmSignalAddr 0 0)).readAs .nat ≠ some 2 := by
      by_cases hw : writeAddr h.event = some (symmSignalAddr 0 0)
      · -- Only `sig0` of rank 1 (`r0Branch true`) writes `symmSignalAddr 0 0`, and it sets 1!
        cases x with
        | prod r j =>
          rcases grp_writeAddr_cases (keep := keep) (x := .prod r j) (p := p) hgp (by simp) hw with
            ⟨_, _, _, _, he⟩ | ⟨_, _, _, _, he⟩ | ⟨_, _, h1, -⟩ | ⟨_, _, h1, -⟩ | ⟨_, _, h1, -⟩ | ⟨_, _, h1, -⟩
          · simp [counterAddr, symmSignalAddr] at he
          · simp [readyAddr, symmSignalAddr] at he
          all_goals cases h1
        | ring r pid =>
          cases p with
          | prod _ => cases hgp
          | ring sr =>
            cases sr with
            | r0Branch b0 =>
              cases b0
              · simp [specGrpOf, negWait2Spec, negWait2Group] at hgp; obtain ⟨rfl, -⟩ := hgp; simp [writeAddr] at hw
              · simp only [specGrpOf, negWait2Spec, negWait2Group, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
                obtain ⟨rfl, -⟩ := hgp
                cases events with
                | cons _ _ _ hf tail =>
                  cases tail; cases hf
                  fin_cases r
                  · simp [writeAddr, peerOf, symmSignalAddr] at hw
                  · simp [bumpMem, peerOf, symmSignalAddr, (negWait2Launch keep w).cells.read_same, SignalOp.apply]
            | r1Wait => simp [specGrpOf, negWait2Spec, negWait2Group] at hgp; obtain ⟨rfl, -⟩ := hgp; simp [writeAddr] at hw
            | ready | r0ComputePub | r0Fence | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done | stuck =>
              exact (negWait2_other_grp_ne (by simp) hgp hw).elim
      · rw [fireGroup_cell_ne events (fun e he => by simp only [List.mem_singleton] at he; rw [he]; exact hw)]
        exact hns2
    refine ⟨hns2', ?_⟩
    by_cases hx : x = .ring 0 0
    · subst hx
      change PreWait2 (Function.update s.pc (ringAgent 0 0) _ (ringAgent 0 0))
      rw [Function.update_self]
      change PreWait2 (s.pc (Who.ring 0 0).agent) at hpre
      rw [atPC] at hpre
      obtain ⟨sr0, hsr0, hg0, hk0⟩ := hpre
      cases p with
      | prod _ => cases hgp
      | ring sr =>
        -- Identify `sr` from `negWait2Group 0 0 sr = some (h, [])` and continuation `hk0`:
        have hsr : sr = .ready ∨ sr = .r0ComputePub ∨ sr = .r0Fence ∨ sr = .r0Branch Bool.false ∨
            sr = .r0Branch Bool.true ∨ sr = .r1Wait := by
          change negWait2Group 0 0 sr = some (h, []) at hgp
          have heq : negWait2Group 0 0 sr = negWait2Group 0 0 sr0 := by rw [hgp, hg0]
          rcases hsr0 with rfl | rfl | rfl | rfl | rfl | rfl
          · cases sr with
            | ready => exact .inl rfl
            | r0ComputePub =>
              have := (rmw_groups_event 0 0).1; change (negWait2Group 0 0 .r0ComputePub).map _ = _ at this
              rw [heq] at this; simp [negWait2Group, ringGroup] at this
            | r1ComputePub =>
              have := (rmw_groups_event 0 0).2; change (negWait2Group 0 0 .r1ComputePub).map _ = _ at this
              rw [heq] at this; simp [negWait2Group, ringGroup] at this
            | r0Branch b => cases b <;> simp [negWait2Group, ringGroup] at heq
            | r1Branch b => cases b <;> simp [negWait2Group, ringGroup] at heq
            | r0Fence | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | done | stuck => simp [negWait2Group, ringGroup] at heq
          · cases sr with
            | r0ComputePub => exact .inr (.inl rfl)
            | r1ComputePub =>
              have h1 := (rmw_groups_event 0 0).1; have h2 := (rmw_groups_event 0 0).2
              simp only [Fin.val_zero] at h1 h2
              change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
              change (negWait2Group 0 0 .r1ComputePub).map _ = _ at h2
              rw [heq, h1] at h2; simp [peerOf] at h2
            | ready | r0Fence | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | done | stuck =>
              have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
              rw [← heq] at h1; simp [negWait2Group, ringGroup] at h1
            | r0Branch b =>
              cases b
              · have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
                change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
                rw [← heq] at h1; simp [negWait2Group, ringGroup] at h1
              · have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
                change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
                rw [← heq] at h1; simp [negWait2Group, ringGroup] at h1
            | r1Branch b =>
              cases b
              · have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
                change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
                rw [← heq] at h1; simp [negWait2Group, ringGroup] at h1
              · have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
                change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
                rw [← heq] at h1; simp [negWait2Group, ringGroup] at h1
          · cases sr with
            | r0Fence => exact .inr (.inr (.inl rfl))
            | r1Fence =>
              have hc := congrFun hk0 []
              simp [specStagesOf, specRingPC, localStages, negWait2Spec, ringCont] at hc
            | r0ComputePub =>
              have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group, ringGroup] at h1
            | r1ComputePub =>
              have h1 := (rmw_groups_event 0 0).2; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r1ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group, ringGroup] at h1
            | r0Branch b => cases b <;> simp [negWait2Group, ringGroup] at heq
            | r1Branch b => cases b <;> simp [negWait2Group, ringGroup] at heq
            | ready | r1Wait | r1PhaseArr | r1PhaseWait | done | stuck => simp [negWait2Group, ringGroup] at heq
          · cases sr with
            | r0Branch b =>
              cases b
              · exact .inr (.inr (.inr (.inl rfl)))
              · simp [negWait2Group, ringGroup] at heq
            | r1Wait => exact by simp
            | r0ComputePub =>
              have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group] at h1
            | r1ComputePub =>
              have h1 := (rmw_groups_event 0 0).2; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r1ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group] at h1
            | r1Branch b => cases b <;> simp [negWait2Group, ringGroup] at heq
            | ready | r0Fence | r1PhaseArr | r1PhaseWait | r1Fence | done | stuck => simp [negWait2Group, ringGroup] at heq
          · cases sr with
            | r0Branch b =>
              cases b
              · simp [negWait2Group, ringGroup] at heq
              · exact by simp
            | r0ComputePub =>
              have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group, ringGroup] at h1
            | r1ComputePub =>
              have h1 := (rmw_groups_event 0 0).2; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r1ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group, ringGroup] at h1
            | r1Branch b => cases b <;> simp [negWait2Group, ringGroup, peerOf] at heq
            | ready | r0Fence | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | done | stuck => simp [negWait2Group, ringGroup] at heq
          · cases sr with
            | r0Branch b =>
              cases b
              · exact .inr (.inr (.inr (.inl rfl)))
              · simp [negWait2Group, ringGroup] at heq
            | r1Wait => exact by simp
            | r0ComputePub =>
              have h1 := (rmw_groups_event 0 0).1; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r0ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group] at h1
            | r1ComputePub =>
              have h1 := (rmw_groups_event 0 0).2; simp only [Fin.val_zero] at h1
              change (negWait2Group 0 0 .r1ComputePub).map _ = _ at h1
              rw [heq] at h1; simp [negWait2Group] at h1
            | r1Branch b => cases b <;> simp [negWait2Group, ringGroup] at heq
            | ready | r0Fence | r1PhaseArr | r1PhaseWait | r1Fence | done | stuck => simp [negWait2Group, ringGroup] at heq
        rcases hsr with rfl | rfl | rfl | rfl | rfl | rfl
        · simp [specStagesOf, specRingPC, localStages, negWait2Spec, ringCont, Who.agent, Function.update_self, PreWait2]
        · simp only [specStagesOf, specRingPC, localStages, negWait2Spec, ringCont, Who.agent, Function.update_self]
          split_ifs <;> simp [PreWait2]
        · simp [specStagesOf, specRingPC, localStages, negWait2Spec, ringCont, Who.agent, Function.update_self, PreWait2]
        · -- `r0Branch false` waits for `symmSignalAddr 0 0 = 2`, impossible!
          exfalso
          simp only [specGrpOf, negWait2Spec, negWait2Group, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          cases events with
          | cons _ _ _ hf tail =>
            cases tail
            cases hf with
            | wait _ _ _ _ _ actual hread hhold =>
              have heq : actual = 2 := by simpa [Cmp.holds] using hhold
              subst heq; exact hns2 hread
        · simp [specStagesOf, specRingPC, localStages, negWait2Spec, ringCont, Who.agent, Function.update_self, PreWait2]
        · -- `r1Wait` waits for `symmSignalAddr 0 0 = 2`, impossible!
          exfalso
          simp only [specGrpOf, negWait2Spec, negWait2Group, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          cases events with
          | cons _ _ _ hf tail =>
            cases tail
            cases hf with
            | wait _ _ _ _ _ actual hread hhold =>
              have heq : actual = 2 := by simpa [Cmp.holds] using hhold
              subst heq; exact hns2 hread
    · have hne : ringAgent 0 0 ≠ x.agent := fun e => hx (Who.agent_inj e.symm)
      change PreWait2 (Function.update s.pc x.agent _ (ringAgent 0 0))
      rw [Function.update_of_ne hne]; exact hpre
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

/-- **Negative 4 (`wrong_wait_not_can_complete`):** mutating `signal_wait_until`'s threshold
from `CMP_EQ, 1` to `CMP_EQ, 2` deadlocks `negWait2Launch` from `ringInstalled firstCall`,
proving `¬ CanCompleteFromEveryPrefix` (showing `ring_completes` and `firstCall_completes`
are non-vacuous). -/
theorem wrong_wait_not_can_complete (keep : Bool) (w : CellWrites) :
    ¬ CanCompleteFromEveryPrefix (negWait2Launch keep w) (ringInstalled firstCall) := by
  intro hcan
  obtain ⟨rest, g, run, hdone⟩ := hcan [] _ (.nil _)
  have hinv : ∀ s sched f, Run (negWait2Launch keep w) s sched f →
      SpecUInv negWait2Spec keep w s →
      (s.mem.cell (symmSignalAddr 0 0)).readAs .nat ≠ some 2 →
      PreWait2 (s.pc (ringAgent 0 0)) →
      PreWait2 (f.pc (ringAgent 0 0)) := by
    intro s sched f r
    induction r with
    | nil => exact fun _ _ hp => hp
    | cons st _ ih =>
      intro hu hns hp
      obtain ⟨hns', hp'⟩ := negWait2_inv_step hu hns hp st
      exact ih (specUInv_step hu st) hns' hp'
  have h0_ns2 : ((ringInstalled firstCall).cell (symmSignalAddr 0 0)).readAs .nat ≠ some 2 := by
    have hsz := (ringInstalled_premises (keep := keep) firstCall (firstCall_hstart keep)).2.2.2.1 0 0
    simp only [Fin.val_zero] at hsz; rw [hsz]; decide
  have h0_pre : PreWait2 (((negWait2Launch keep w).initial (ringInstalled firstCall)).pc (ringAgent 0 0)) := by
    simp only [Launch.initial, negWait2Launch, mkLaunch, show ringAgent 0 0 = (Who.ring 0 0).agent from rfl,
      who?_agent, Option.map_some, startOf, PreWait2]
  have hpg := hinv _ rest g run (specUInv_init negWait2Spec keep w (ringInstalled firstCall)) h0_ns2 h0_pre
  rw [hdone.1 (ringAgent 0 0)] at hpg
  exact hpg

/-! ### Proof of Negative 2a: `dropped_ring_wait_not_drf` -/

private theorem noWait_pure_and_seg (r pid : Fin 2) (b : BlockState) :
    ((noWaitCursor r).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
      (fun c => c.evaluated.code.all pureStmt &&
        c.evaluated.code.all (isPureOrSeg r) && c.evaluated.code.any (isSetSeg r)) = some Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

private theorem count_phase_of_noBump' {sp : RingSpec} {keep : Bool} {w : CellWrites} {s : Config PC}
    {h extra : History} {cta : Cta} {id : Nat}
    (hhist : s.history = h ++ extra)
    (h0 : ∀ o ∈ h, ∀ e, o.event? = some e → e.2.bump? = none)
    (hex : Counter.value (fun _ => 0) (extra.filterMap Occurrence.event?) (.phase cta id) = 1) :
    s.toMachine.count? (mkLaunch sp keep w).initialCount (.phase cta id) = some 1 := by
  cases s with
  | mk mach pc =>
    cases mach with
    | mk mem hist pend =>
      dsimp only at hhist ⊢; subst hhist
      exact count_phase_of_noBump h0 hex

private theorem fixedNext_cursor_of_some {P : Type} {k : List (Option MemCell) → P}
    {g : Option (Emission × List Emission)} {h : Emission}
    (hg : g = some (h, [])) : (fixedNext k g).cursor = some (.waiting h [] k) := by
  rw [hg]; rfl

private theorem ring_rmw0_isSome (keep : Bool) (r pid : Fin 2) :
    (grpOf keep (.ring r pid) (.ring .r0ComputePub)).isSome = Bool.true := by
  obtain ⟨_, hf, -, -⟩ := ring_rmw0_group keep r pid
  rw [hf]; rfl

private theorem inv_r0_to_fence {keep : Bool} {r pid : Fin 2} {σ σ' : DistState}
    (hI : Inv keep (.ring r pid) (.ring .r0ComputePub) (σ.view (ringAgent r pid)))
    (hrun : ((stagesOf keep (.ring r pid)).program.segment (.ring .r0ComputePub)).run σ = some σ') :
    Inv keep (.ring r pid) (.ring .r0Fence) (σ'.view (ringAgent r pid)) := by
  have hnext := inv_next (keep := keep) (x := .ring r pid) (p := .ring .r0ComputePub)
    hI hrun (ring_rmw0_isSome keep r pid) [some (.of .nat 1)]
    (by simp [stagesOf, ringPC, localStages, ringCont, lastVal, of_nat_one_ne_zero, IsStuck])
  simpa [stagesOf, ringPC, localStages, ringCont, lastVal, of_nat_one_ne_zero] using hnext

private theorem inv_fence_to_br {keep : Bool} {r pid : Fin 2} {σ σ' : DistState}
    (hI : Inv keep (.ring r pid) (.ring .r0Fence) (σ.view (ringAgent r pid)))
    (hrun : ((stagesOf keep (.ring r pid)).program.segment (.ring .r0Fence)).run σ = some σ') :
    Inv keep (.ring r pid) (.ring (.r0Branch Bool.true)) (σ'.view (ringAgent r pid)) := by
  have hnext := inv_next (keep := keep) (x := .ring r pid) (p := .ring .r0Fence)
    hI hrun rfl [none]
    (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
  simpa [stagesOf, ringPC, localStages, ringCont] using hnext

private theorem inv_r0_to_br {keep : Bool} {r pid : Fin 2} {σ σ' : DistState} {b : Bool}
    (hI : Inv keep (.ring r pid) (.ring .r0ComputePub) (σ.view (ringAgent r pid)))
    (hrun : ((stagesOf keep (.ring r pid)).program.segment (.ring .r0ComputePub)).run σ = some σ') :
    Inv keep (.ring r pid) (.ring (.r0Branch b)) (σ'.view (ringAgent r pid)) := by
  cases b
  · have hnext := inv_next (keep := keep) (x := .ring r pid) (p := .ring .r0ComputePub)
      hI hrun (ring_rmw0_isSome keep r pid) [some (.of .nat 0)]
      (by simp [stagesOf, ringPC, localStages, ringCont, lastVal, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont, lastVal] using hnext
  · exact inv_r0_to_fence hI hrun

private theorem step_ring_seg_ex {sp : RingSpec} {keep : Bool} {w : CellWrites} {s : Config PC}
    {r pid : Fin 2} {sr : RPC} {h : Emission}
    (hrc : sp.rc r pid sr = ringCursor r pid sr)
    (hgp : sp.rg r pid sr = some (h, []))
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring sr)))
    (hI : Inv keep (.ring r pid) (.ring sr) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ s' : Config PC,
      step (mkLaunch sp keep w) s (.agent (ringAgent r pid)) s' ∧
      ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run s.mem = some s'.mem ∧
      s'.history = s.history ++ [.segment (ringAgent r pid)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads s.mem)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes s.mem)] ∧
      s'.pending = s.pending ∧
      s'.pc (ringAgent r pid) = some (.waiting h [] ((specStagesOf sp keep (.ring r pid)).cont (.ring sr))) ∧
      (∀ a, a ≠ ringAgent r pid → s'.pc a = s.pc a) ∧
      (∀ o ∈ s'.history, ∀ a t, o.event? ≠ some (a, .initiate t)) := by
  obtain ⟨mem, hrun, hst⟩ := step_ring_seg_std (sp := sp) (keep := keep) (w := w) hrc hpc hI hni
  exact ⟨_, hst, hrun, rfl, rfl,
    by simp only [Function.update_self]; exact fixedNext_cursor_of_some hgp,
    fun a hne => Function.update_of_ne hne _ _, noInit_seg hni⟩

private theorem step_ring_seg_stop_ex {sp : RingSpec} {keep : Bool} {w : CellWrites} {s : Config PC}
    {r pid : Fin 2} {sr : RPC}
    (hrc : sp.rc r pid sr = ringCursor r pid sr)
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring sr)))
    (hI : Inv keep (.ring r pid) (.ring sr) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ s' : Config PC,
      step (mkLaunch sp keep w) s (.agent (ringAgent r pid)) s' ∧
      ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run s.mem = some s'.mem ∧
      s'.history = s.history ++ [.segment (ringAgent r pid)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads s.mem)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes s.mem)] ∧
      s'.pending = s.pending ∧
      (∀ a, a ≠ ringAgent r pid → s'.pc a = s.pc a) ∧
      (∀ o ∈ s'.history, ∀ a t, o.event? ≠ some (a, .initiate t)) := by
  obtain ⟨mem, hrun, hst⟩ := step_ring_seg_std (sp := sp) (keep := keep) (w := w) hrc hpc hI hni
  exact ⟨_, hst, hrun, rfl, rfl, fun a hne => Function.update_of_ne hne _ _, noInit_seg hni⟩

private theorem step_fire1_ex {sp : RingSpec} {keep : Bool} {w : CellWrites} {s : Config PC}
    {x : Who} {p p' : PC} {h : Emission} {mem : DistState} {ret : Option MemCell}
    (hpc : s.pc x.agent = some (.waiting h [] ((specStagesOf sp keep x).cont p)))
    (hgp : specGrpOf sp keep x p = some (h, []))
    (hpend : s.pending = [])
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hacc : h.event.AccessibleBy (mkLaunch sp keep w).symm h.actor)
    (hf : Fire (mkLaunch sp keep w) s.toMachine h mem s.pending ret)
    (hcont : (specStagesOf sp keep x).cont p [ret] = p')
    (hnoI : ∀ t, h.event ≠ .initiate t) :
    ∃ s' : Config PC,
      step (mkLaunch sp keep w) s (.agent x.agent) s' ∧
      s'.mem = mem ∧
      s'.history = s.history ++ [.issued x.agent h] ∧
      s'.pending = [] ∧
      s'.pc x.agent = some (.ready p') ∧
      (∀ a, a ≠ x.agent → s'.pc a = s.pc a) ∧
      (∀ o ∈ s'.history, ∀ a t, o.event? ≠ some (a, .initiate t)) := by
  have hact : h.actor = x.agent := (specGroupOf_ok sp keep x p hgp []).actor h (by simp)
  have hnpf : ¬ PendingFence s.toMachine h := by
    rintro (⟨_, ho, -⟩ | ⟨-, _, ho, -⟩) <;> (change _ ∈ s.pending at ho; rw [hpend] at ho; cases ho)
  have hfg : FireGroup (mkLaunch sp keep w) x.agent s.toMachine [h]
      { mem := mem, history := s.history ++ [.issued x.agent h], pending := s.pending } [ret] :=
    .cons hacc (fun _ q _ _ => not_inFlight_of_noInit hni q) hnpf hf (.nil _)
  have hst : step (mkLaunch sp keep w) s (.agent x.agent)
      { mem := mem, history := s.history ++ [.issued x.agent h], pending := s.pending,
        pc := Function.update s.pc x.agent (some (.ready ((specStagesOf sp keep x).cont p [ret]))) } :=
    .fire hpc (by intro e he; simp only [List.mem_singleton] at he; rw [he, hact]; exact within_refl'' _) hfg
  exact ⟨_, hst, rfl, rfl, hpend, by simp only [Function.update_self, hcont],
    fun a hne => Function.update_of_ne hne _ _, noInit_iss hni hnoI⟩

private theorem noWait_seg_r1_ex {keep : Bool} {w : CellWrites} {s : Config PC} {r pid : Fin 2}
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring (.r0Branch Bool.false))))
    (hI : RingRegsAt r pid (peerOf r) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ s' : Config PC,
      step (negNoWaitLaunch keep w) s (.agent (ringAgent r pid)) s' ∧
      RingRegsAt r pid r (s'.mem.view (ringAgent r pid)) ∧
      (∀ q : Addr, s'.mem.cell q = s.mem.cell q) ∧
      s'.history = s.history ++ [.segment (ringAgent r pid) ∅ ∅] ∧
      s'.pending = s.pending ∧
      s'.pc (ringAgent r pid) = some (.waiting ⟨ringAgent r pid, .bump ⟨.phase ⟨r, [pid]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
        ((specStagesOf negNoWaitSpec keep (.ring r pid)).cont (.ring (.r0Branch Bool.false)))) ∧
      (∀ a, a ≠ ringAgent r pid → s'.pc a = s.pc a) ∧
      (∀ o ∈ s'.history, ∀ a t, o.event? ≠ some (a, .initiate t)) := by
  have hcut := cut_noWait r pid (s.mem.view (ringAgent r pid))
  have hI' : s.mem.view (ringAgent r pid) = setRingRegs r pid (peerOf r) (s.mem.view (ringAgent r pid)) := hI
  rw [← hI'] at hcut
  obtain ⟨cut, hprep⟩ := Option.isSome_iff_exists.mp hcut.1
  obtain ⟨e, he⟩ := A2AConsumerGuards.enter_of_prepare hprep
  have hflags : cut.evaluated.code.all pureStmt = Bool.true ∧
      cut.evaluated.code.all (isPureOrSeg r) = Bool.true ∧
      cut.evaluated.code.any (isSetSeg r) = Bool.true := by
    have hmap := noWait_pure_and_seg r pid (s.mem.view (ringAgent r pid))
    rw [← hI', hprep] at hmap
    have h1 := Bool.and_eq_true_iff.mp (Option.some.inj hmap)
    have h2 := Bool.and_eq_true_iff.mp h1.1
    exact ⟨h2.1, h2.2, h1.2⟩
  have hpure := hflags.1
  have hregs : RingRegsAt r pid r cut.evaluated.state := by
    have hent_eq : ((noWaitCursor r).enter (s.mem.view (ringAgent r pid))) =
        some (s.mem.view (ringAgent r pid)) := rfl
    rw [he] at hent_eq
    have he_eq : e = s.mem.view (ringAgent r pid) := Option.some.inj hent_eq
    exact stepStmts_pureOrSeg hflags.2.1 hflags.2.2 (he_eq ▸ hI) (Cursor.prepare_code_runs hprep he)
  have hgd : ringGuard r pid (.r0Branch Bool.false) (s.mem.view (ringArgs r pid).agent) := hI
  have hlocal : ((agentProgramLocal (ringArgs r pid)).segment (noWaitCursor r)).run s.mem =
      some ((s.mem.setView (ringAgent r pid) e).setView (ringAgent r pid) cut.evaluated.state) := by
    have hc : prepareLocal (ringArgs r pid) (noWaitCursor r) s.mem = some cut := by
      simpa [prepareLocal] using hprep
    have hrun' := Cursor.prepare_code_runs hprep he
    simp only [agentProgramLocal, hc, enterDist_of_enter (args := ringArgs r pid) he]
    change (Segment.ofStmts (ringAgent r pid) cut.evaluated.code).run (s.mem.setView (ringAgent r pid) e) = _
    rw [Segment.ofStmts_run_view, view_setView_of_enter (c := ⟨r, [pid]⟩) rfl s.mem he, hrun']; rfl
  have hcur : negNoWaitSpec.rc r pid (.r0Branch Bool.false) = noWaitCursor r := rfl
  have hrun : ((specStagesOf negNoWaitSpec keep (.ring r pid)).program.segment (.ring (.r0Branch Bool.false))).run s.mem =
      some ((s.mem.setView (ringAgent r pid) e).setView (ringAgent r pid) cut.evaluated.state) := by
    simp only [specStagesOf, specRingPC, localStages, Stages.program]
    rw [if_pos hgd, hcur]
    assumption
  have hfoot : (((specStagesOf negNoWaitSpec keep (.ring r pid)).program.segment (.ring (.r0Branch Bool.false))).reads s.mem = ∅) ∧
      (((specStagesOf negNoWaitSpec keep (.ring r pid)).program.segment (.ring (.r0Branch Bool.false))).writes s.mem = ∅) := by
    have hc : prepareLocal (ringArgs r pid) (noWaitCursor r) s.mem = some cut := by
      simpa [prepareLocal] using hprep
    simp only [specStagesOf, specRingPC, localStages, Stages.program]
    rw [if_pos hgd, if_pos hgd, hcur]
    simp only [agentProgramLocal, hc, enterDist_of_enter (args := ringArgs r pid) he, Segment.ofStmts]
    have hsf := stmtsFoot_of_pure cut.evaluated.code hpure ((s.mem.setView (ringArgs r pid).agent e).view (ringArgs r pid).agent)
    constructor <;> (ext q; simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]; rintro ⟨q', hq', -⟩; rw [hsf] at hq'; exact hq')
  have hfp := (specStagesOf_good negNoWaitSpec keep (.ring r pid)).footprints (.ring (.r0Branch Bool.false))
  have hcell : ∀ q, ((s.mem.setView (ringAgent r pid) e).setView (ringAgent r pid) cut.evaluated.state).cell q = s.mem.cell q :=
    fun q => hfp.frame _ _ hrun q (by rw [hfoot.2]; exact id)
  have hview : (((s.mem.setView (ringAgent r pid) e).setView (ringAgent r pid) cut.evaluated.state).view (ringAgent r pid)) =
      cut.evaluated.state := by
    obtain ⟨cut', hp', hv'⟩ := A2AConsumerGuards.run_view (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hlocal
    change (noWaitCursor r).prepare (ringArgs r pid) (s.mem.view (ringAgent r pid)) = some cut' at hp'
    rw [hprep] at hp'; cases Option.some.inj hp'; exact hv'
  have hprog : (negNoWaitLaunch keep w).program (ringAgent r pid) = (specStagesOf negNoWaitSpec keep (.ring r pid)).program := by
    change (mkLaunch negNoWaitSpec keep w).program (Who.ring r pid).agent = _; rw [mkLaunch_program]
  have hnx : ((negNoWaitLaunch keep w).program (ringAgent r pid)).next (.ring (.r0Branch Bool.false)) s.mem =
      fixedNext ((specStagesOf negNoWaitSpec keep (.ring r pid)).cont (.ring (.r0Branch Bool.false)))
        (specGrpOf negNoWaitSpec keep (.ring r pid) (.ring (.r0Branch Bool.false))) := by
    rw [hprog]
    apply (specStagesOf_good negNoWaitSpec keep (.ring r pid)).next (.ring (.r0Branch Bool.false)) s.mem hgd
  have hst : step (negNoWaitLaunch keep w) s (.agent (ringAgent r pid))
      { mem := (s.mem.setView (ringAgent r pid) e).setView (ringAgent r pid) cut.evaluated.state
        history := s.history ++ [.segment (ringAgent r pid) ∅ ∅]
        pending := s.pending
        pc := Function.update s.pc (ringAgent r pid)
          (fixedNext ((specStagesOf negNoWaitSpec keep (.ring r pid)).cont (.ring (.r0Branch Bool.false)))
            (specGrpOf negNoWaitSpec keep (.ring r pid) (.ring (.r0Branch Bool.false)))).cursor } := by
    have h1 := step.segment (l := negNoWaitLaunch keep w) (a := ringAgent r pid) (pc := .ring (.r0Branch Bool.false))
      hpc rfl (by rw [hprog]; rfl)
      (by intro q hq; rw [hprog, hfoot.1, hfoot.2] at hq; simp at hq)
      (by rw [hprog]; exact hrun)
    rw [hnx, hprog, hfoot.1, hfoot.2] at h1
    assumption
  have hgp_nw : specGrpOf negNoWaitSpec keep (.ring r pid) (.ring (.r0Branch Bool.false)) =
      some (⟨ringAgent r pid, .bump ⟨.phase ⟨r, [pid]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩, []) := by
    simp only [specGrpOf, negNoWaitSpec, negNoWaitGroup, ringGroup]
  let s' : Config PC :=
    { mem := (s.mem.setView (ringAgent r pid) e).setView (ringAgent r pid) cut.evaluated.state
      history := s.history ++ [.segment (ringAgent r pid) ∅ ∅]
      pending := s.pending
      pc := Function.update s.pc (ringAgent r pid)
        (fixedNext ((specStagesOf negNoWaitSpec keep (.ring r pid)).cont (.ring (.r0Branch Bool.false)))
          (specGrpOf negNoWaitSpec keep (.ring r pid) (.ring (.r0Branch Bool.false)))).cursor }
  refine ⟨s', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hst
  · change RingRegsAt r pid r (((s.mem.setView (ringAgent r pid) e).setView (ringAgent r pid) cut.evaluated.state).view (ringAgent r pid))
    rw [hview]; exact hregs
  · exact hcell
  · rfl
  · rfl
  · change Function.update s.pc (ringAgent r pid)
        (fixedNext ((specStagesOf negNoWaitSpec keep (.ring r pid)).cont (.ring (.r0Branch Bool.false)))
          (specGrpOf negNoWaitSpec keep (.ring r pid) (.ring (.r0Branch Bool.false)))).cursor (ringAgent r pid) = _
    rw [Function.update_self]
    exact fixedNext_cursor_of_some hgp_nw
  · intro a hne
    exact Function.update_of_ne hne _ _
  · exact noInit_seg hni

/-- **Negative 2a (`dropped_ring_wait_not_drf`):** deleting round-1 `signal_wait_until`
(`moe_reduce_rs.py:686`) allows rank 0 `pid 0` to write `symm[1, 1]` and rank 1 `pid 0`
to skip the wait and read `symm[1, 1]` with no `HB` edge between them, proving `¬ DRF`. -/
theorem dropped_ring_wait_not_drf (keep : Bool) (w : CellWrites) :
    ¬ DRF (negNoWaitLaunch keep w) (ringInstalled firstCall) := by
  intro hdrf
  obtain ⟨s0, hR⟩ := reach_ready_state negNoWaitSpec keep w
  obtain ⟨sched0, hrun0⟩ := hR.run
  have hne01 : ringAgent 0 0 ≠ ringAgent 1 0 := by decide
  have hnw01 : ¬ (ringAgent 1 0).within (ringAgent 0 0) ∧ ¬ (ringAgent 0 0).within (ringAgent 1 0) :=
    ⟨by decide, by decide⟩
  have hI00_init : Inv keep (.ring 0 0) (.ring .ready) (s0.mem.view (Who.ring 0 0).agent) := hR.ringRegs 0 0
  have hI10_init : Inv keep (.ring 1 0) (.ring .ready) (s0.mem.view (Who.ring 1 0).agent) := hR.ringRegs 1 0
  -- Step 1: ring 0 0 runs `.ready` seg
  obtain ⟨s1, hst1, hrun1, hh1, hp1, hpc1, hoth1, hni1⟩ := step_ring_seg_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (r := 0) (pid := 0) (sr := .ready) rfl rfl (hR.ringPC 0 0) hI00_init hR.noInit
  have hconf1 := ((stagesOf_good keep (.ring 0 0)).footprints (.ring .ready)).confined s0.mem s1.mem hrun1
  -- Step 2: ring 0 0 fires `readyWait`
  have hm1_rdy0 : (s1.mem.cell (readyAddr 0)).readAs .nat = some 1 := by
    rw [seg_keep hI00_init hrun1 (footW_ready (.ring 0 0) (.ring .ready) 0)]; exact hR.ready1 0
  obtain ⟨s2, hst2, hm2, hh2, hp2, hpc2, hoth2, hni2⟩ := step_fire1_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (x := .ring 0 0) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc1 rfl (hp1.trans hR.pend) hni1
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 0 0) (.word (readyAddr 0)) .eq 1 (.atomic .gpu .acquire) 1 hm1_rdy0 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negNoWaitSpec, negNoWaitCont, ringCont])
    (fun _ => by simp)
  -- Step 3: ring 0 0 runs `.r0ComputePub` seg (WRITES `symm[1, 1]` at index `iW`!) and STOPS!
  have hI0_r0 : Inv keep (.ring 0 0) (.ring .r0ComputePub) (s2.mem.view (ringAgent 0 0)) := by
    rw [hm2]
    have := inv_next (keep := keep) (x := .ring 0 0) (p := .ring .ready) hI00_init hrun1 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s3, hst3, hrun3, hh3, hp3, hoth3, hni3⟩ := step_ring_seg_stop_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (r := 0) (pid := 0) (sr := .r0ComputePub) rfl hpc2 hI0_r0 hni2
  have hconf3 := ((stagesOf_good keep (.ring 0 0)).footprints (.ring .r0ComputePub)).confined s2.mem s3.mem hrun3
  have hm2_s11 : s2.mem.cell (symmAddr 1 1) = .of .int 0 := by
    rw [hm2, seg_keep hI00_init hrun1 (by decide)]; exact hR.symm11Int0
  have hW_s11 : symmAddr 1 1 ∈ ((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem :=
    r0_writes_symm11_of_int0 ((stagesOf_good keep (.ring 0 0)).footprints (.ring .r0ComputePub)) hrun3 hm2_s11
      (std_r0_store_val hI0_r0 hrun3)
  -- Now run ring 1 0 all the way through `.r1ComputePub` seg (skipping wait!) — READS `symm[1, 1]` at index `iR`!
  have hreg10_3 : Inv keep (.ring 1 0) (.ring .ready) (s3.mem.view (Who.ring 1 0).agent) :=
    ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 0)
      (sameLocal_trans (hconf1.2 _ hnw01.1 hnw01.2) (hm2 ▸ hconf3.2 _ hnw01.1 hnw01.2)) hI10_init
  have hpc10_3 : s3.pc (ringAgent 1 0) = some (.ready (.ring .ready)) := by
    rw [hoth3 _ hne01.symm, hoth2 _ hne01.symm, hoth1 _ hne01.symm]; exact hR.ringPC 1 0
  -- Step 4: ring 1 0 runs `.ready` seg
  obtain ⟨s4, hst4, hrun4, hh4, hp4, hpc4, _, hni4⟩ := step_ring_seg_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .ready) rfl rfl hpc10_3 hreg10_3 hni3
  -- Step 5: ring 1 0 fires `readyWait`
  have hm4_rdy1 : (s4.mem.cell (readyAddr 1)).readAs .nat = some 1 := by
    rw [seg_keep hreg10_3 hrun4 (footW_ready (.ring 1 0) (.ring .ready) 1),
      seg_keep hI0_r0 hrun3 (footW_ready (.ring 0 0) (.ring .r0ComputePub) 1), hm2,
      seg_keep hI00_init hrun1 (footW_ready (.ring 0 0) (.ring .ready) 1)]
    exact hR.ready1 1
  obtain ⟨s5, hst5, hm5, hh5, hp5, hpc5, _, hni5⟩ := step_fire1_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc4 rfl (hp4.trans (hp3.trans hp2)) hni4
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 1 0) (.word (readyAddr 1)) .eq 1 (.atomic .gpu .acquire) 1 hm4_rdy1 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negNoWaitSpec, negNoWaitCont, ringCont])
    (fun _ => by simp)
  -- Step 6: ring 1 0 runs `.r0ComputePub` seg
  have hI1_r0 : Inv keep (.ring 1 0) (.ring .r0ComputePub) (s5.mem.view (ringAgent 1 0)) := by
    rw [hm5]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .ready) hreg10_3 hrun4 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨f10, hf10, -, -⟩ := ring_rmw0_group keep 1 0
  obtain ⟨s6, hst6, hrun6, hh6, hp6, hpc6, _, hni6⟩ := step_ring_seg_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r0ComputePub) rfl hf10 hpc5 hI1_r0 hni5
  -- Step 7: ring 1 0 fires `rs_counter[1, 0]` RMW (reads 0 → `.r0Branch false`)
  have hm6_rs : s6.mem.cell (rsCounterAddr 1 0) = .of .nat 0 := by
    rw [seg_keep hI1_r0 hrun6 (footW_rsCounter (.ring 1 0) (.ring .r0ComputePub) 1 0), hm5,
      seg_keep hreg10_3 hrun4 (footW_rsCounter (.ring 1 0) (.ring .ready) 1 0),
      seg_keep hI0_r0 hrun3 (footW_rsCounter (.ring 0 0) (.ring .r0ComputePub) 1 0), hm2,
      seg_keep hI00_init hrun1 (footW_rsCounter (.ring 0 0) (.ring .ready) 1 0)]
    exact hR.rsZero 1 0
  obtain ⟨s7, hst7, hm7, hh7, hp7, hpc7, _, hni7⟩ := step_fire1_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r0ComputePub) (p' := .ring (.r0Branch Bool.false)) hpc6 hf10 (hp6.trans hp5) hni6
    (by intro k q m hk; simp [rsRmwEvent, Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.update _ _ _ f10)
    (by simp [specStagesOf, specRingPC, localStages, negNoWaitSpec, negNoWaitCont, ringCont, peerOf, hm6_rs, lastVal])
    (fun _ => by simp [rsRmwEvent])
  -- Step 8: ring 1 0 runs `.r0Branch false` (NO WAIT! jumps directly to `__syncthreads()` arrival!)
  have hI1_br : RingRegsAt 1 0 0 (s7.mem.view (ringAgent 1 0)) := by
    rw [hm7]
    have hfl := (negNoWaitLaunch keep w).cells.local_frame s6.mem (rsCounterAddr 1 0) (f10 (s6.mem.cell (rsCounterAddr 1 0))) (ringAgent 1 0)
    exact ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 0) hfl (inv_r0_to_br (b := Bool.false) hI1_r0 hrun6)
  obtain ⟨s8, hst8, hI1_r1, _, hh8, hp8, hpc8, _, hni8⟩ := noWait_seg_r1_ex (keep := keep) (w := w)
    (r := 1) (pid := 0) hpc7 hI1_br hni7
  -- Step 9: ring 1 0 fires `__syncthreads()` arrival (`.phase ⟨1, [0]⟩ 0`)
  obtain ⟨s9, hst9, hm9, hh9, hp9, hpc9, _, hni9⟩ := step_fire1_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring (.r0Branch Bool.false)) (p' := .ring .r1PhaseWait) hpc8 rfl (hp8.trans hp7) hni8
    (by intro k q m hk; simp [Event.accesses, Bump.accesses] at hk)
    (.bump _ _ _ (fun _ => rfl))
    (by simp [specStagesOf, specRingPC, localStages, negNoWaitSpec, negNoWaitCont])
    (fun _ => by simp)
  -- Step 10: ring 1 0 runs `.r1PhaseWait` seg
  have hI1_r1' : Inv keep (.ring 1 0) (.ring .r1PhaseWait) (s9.mem.view (ringAgent 1 0)) := by
    rw [hm9]; exact hI1_r1
  obtain ⟨s10, hst10, hrun10, hh10, hp10, hpc10, _, hni10⟩ := step_ring_seg_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1PhaseWait) rfl rfl hpc9 hI1_r1' hni9
  -- Step 11: ring 1 0 fires `__syncthreads()` wait (count = 1 ≥ 1)
  have hhist10 : s10.history = s0.history ++
      [.segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).reads s0.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).writes s0.mem),
       .issued (ringAgent 0 0) ⟨ringAgent 0 0, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem),
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).reads s3.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).writes s3.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, readyWaitEvent 1, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).reads s5.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).writes s5.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, rsRmwEvent 1 0, .update f10⟩,
       .segment (ringAgent 1 0) ∅ ∅,
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.phase ⟨1, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).reads s9.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).writes s9.mem)] := by
    simp only [hh10, hh9, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1, List.append_assoc, List.cons_append, List.nil_append]
    rfl
  obtain ⟨s11, hst11, hm11, hh11, _, hpc11, _, hni11⟩ := step_fire1_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r1PhaseWait) (p' := .ring .r1ComputePub) hpc10 rfl (hp10.trans hp9) hni10
    (by intro k q m hk; simp [Event.accesses] at hk)
    (.wait (ringAgent 1 0) (.phase ⟨1, [0]⟩ 0) .ge 1 (.atomic .cta .acquire) 1
      (count_phase_of_noBump' (sp := negNoWaitSpec) (keep := keep) (w := w) hhist10 hR.noBump
        (by simp [Counter.value, Occurrence.event?, readyWaitEvent, rsRmwEvent, Event.bump?, SignalOp.apply]))
      (Nat.le_refl 1))
    (by simp [specStagesOf, specRingPC, localStages, negNoWaitSpec, negNoWaitCont, ringCont])
    (fun _ => by simp)
  -- Step 12: ring 1 0 runs `.r1ComputePub` seg (READS `symm[1, 1]` at index `iR`!)
  have hI1_comp : Inv keep (.ring 1 0) (.ring .r1ComputePub) (s11.mem.view (ringAgent 1 0)) := by
    rw [hm11]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .r1PhaseWait) hI1_r1' hrun10 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s12, hst12, hrun12, hh12, _, _, _⟩ := step_ring_seg_stop_ex (sp := negNoWaitSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1ComputePub) rfl hpc11 hI1_comp hni11
  have hR_s11 : symmAddr 1 1 ∈ ((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s11.mem :=
    r1_reads_symm11_of_store ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r1ComputePub)) rfl
      (fun τ τ' hsame hrun' => std_r1_store_val (ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 1) hsame hI1_comp) hrun')
      ⟨s12.mem, hrun12⟩
  -- Assemble the full run and exhibit the `DataRace` on `symm[1, 1]`!
  have hrun_full := run_append hrun0 (.cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5
    (.cons hst6 (.cons hst7 (.cons hst8 (.cons hst9 (.cons hst10 (.cons hst11 (.cons hst12 (.nil _)))))))))))))
  have hhist12 : s12.history = s0.history ++
      [.segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).reads s0.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).writes s0.mem),
       .issued (ringAgent 0 0) ⟨ringAgent 0 0, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem),
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).reads s3.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).writes s3.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, readyWaitEvent 1, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).reads s5.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).writes s5.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, rsRmwEvent 1 0, .update f10⟩,
       .segment (ringAgent 1 0) ∅ ∅,
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.phase ⟨1, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).reads s9.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).writes s9.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .wait (.phase ⟨1, [0]⟩ 0) .ge 1 (.atomic .cta .acquire), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s11.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).writes s11.mem)] := by
    rw [hh12, hh11, hhist10]; simp only [List.append_assoc, List.cons_append, List.nil_append]; rfl
  apply hdrf _ _ hrun_full
  set iW := s0.history.length + 2
  set iR := s0.history.length + 11
  refine ⟨iW, iR,
    .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
      (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem),
    .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s11.mem)
      (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).writes s11.mem),
    symmAddr 1 1, .store, .load, .plain, .plain, by omega, ?_, ?_,
    hW_s11, hR_s11, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  · rw [hhist12, List.getElem?_append_right (by omega)]; simp [iW, Nat.add_sub_cancel_left]
  · rw [hhist12, List.getElem?_append_right (by omega)]; simp [iR, Nat.add_sub_cancel_left]
  · have hW_get : s12.history[iW]? = some (.segment (ringAgent 0 0)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem)) := by
      rw [hhist12, List.getElem?_append_right (by omega)]; simp [iW]
    exact not_hb_from_last_seg hW_get (by
      intro k hlt y hy
      rw [hhist12, List.getElem?_append_right (by omega)] at hy
      have hidx : k - s0.history.length = 3 ∨ k - s0.history.length = 4 ∨ k - s0.history.length = 5 ∨
          k - s0.history.length = 6 ∨ k - s0.history.length = 7 ∨ k - s0.history.length = 8 ∨
          k - s0.history.length = 9 ∨ k - s0.history.length = 10 ∨ k - s0.history.length = 11 := by
        obtain ⟨hlen, -⟩ := List.getElem?_eq_some_iff.mp hy; simp at hlen; omega
      rcases hidx with h | h | h | h | h | h | h | h | h <;>
        (rw [h] at hy; simp at hy; subst hy; simp [Occurrence.program?, hne01.symm]))

/-! ### Proof of Negative 3: `broken_election_not_drf` -/

/-- **Negative 3 (`broken_election_not_drf`):** stage-transition mutation equivalent to
`value == 0` in round 0 (`negElectCont` sends the first arriver `old = 0` into
`.r0Branch true`; compiled `value == npid - 1` guard and round 1 unchanged). Idle CTA
`pid 1` on rank 0 arrives first (`old = 0`) and signals rank 1 immediately; rank 1 `pid 0`
passes `signal_wait_until` and reads `symm[1, 1]` before rank 0 `pid 0` writes `symm[1, 1]`,
proving `¬ DRF`. -/
theorem broken_election_not_drf (keep : Bool) (w : CellWrites) :
    ¬ DRF (negElectLaunch keep w) (ringInstalled firstCall) := by
  intro hdrf
  obtain ⟨s0, hR⟩ := reach_ready_state negElectSpec keep w
  obtain ⟨sched0, hrun0⟩ := hR.run
  have hne01_00 : ringAgent 0 1 ≠ ringAgent 0 0 := by decide
  have hne01_10 : ringAgent 0 1 ≠ ringAgent 1 0 := by decide
  have hne10_00 : ringAgent 1 0 ≠ ringAgent 0 0 := by decide
  have hnw : ∀ (r1 p1 r2 p2 : Fin 2), (r1, p1) ≠ (r2, p2) →
      ¬ (ringAgent r2 p2).within (ringAgent r1 p1) ∧ ¬ (ringAgent r1 p1).within (ringAgent r2 p2) := by
    intro r1 p1 r2 p2 hne; fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;>
      first | exact (hne rfl).elim | exact ⟨by decide, by decide⟩
  have hI01_init : Inv keep (.ring 0 1) (.ring .ready) (s0.mem.view (Who.ring 0 1).agent) := hR.ringRegs 0 1
  -- Phase A: idle ring 0 1 runs ready, readyWait, r0ComputePub, RMW (old = 0 -> r0Branch true!), sig0 (symm_signal[1,1] := 1)
  obtain ⟨s1, hst1, hrun1, hh1, hp1, hpc1, hoth1, hni1⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .ready) rfl rfl (hR.ringPC 0 1) hI01_init hR.noInit
  have hconf1 := ((stagesOf_good keep (.ring 0 1)).footprints (.ring .ready)).confined s0.mem s1.mem hrun1
  have hm1_rdy0 : (s1.mem.cell (readyAddr 0)).readAs .nat = some 1 := by
    rw [seg_keep hI01_init hrun1 (footW_ready (.ring 0 1) (.ring .ready) 0)]; exact hR.ready1 0
  obtain ⟨s2, hst2, hm2, hh2, hp2, hpc2, hoth2, hni2⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc1 rfl (hp1.trans hR.pend) hni1
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 0 1) (.word (readyAddr 0)) .eq 1 (.atomic .gpu .acquire) 1 hm1_rdy0 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI01_r0 : Inv keep (.ring 0 1) (.ring .r0ComputePub) (s2.mem.view (ringAgent 0 1)) := by
    rw [hm2]
    have := inv_next (keep := keep) (x := .ring 0 1) (p := .ring .ready) hI01_init hrun1 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨f01, hf01, -, -⟩ := ring_rmw0_group keep 0 1
  obtain ⟨s3, hst3, hrun3, hh3, hp3, hpc3, hoth3, hni3⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .r0ComputePub) rfl hf01 hpc2 hI01_r0 hni2
  have hconf3 := ((stagesOf_good keep (.ring 0 1)).footprints (.ring .r0ComputePub)).confined s2.mem s3.mem hrun3
  have hm3_rs : s3.mem.cell (rsCounterAddr 0 1) = .of .nat 0 := by
    rw [seg_keep hI01_r0 hrun3 (footW_rsCounter (.ring 0 1) (.ring .r0ComputePub) 0 1), hm2,
      seg_keep hI01_init hrun1 (footW_rsCounter (.ring 0 1) (.ring .ready) 0 1)]
    exact hR.rsZero 0 1
  -- BROKEN ELECTION: old = 0 -> `.r0Fence` -> `.r0Branch Bool.true`!!
  obtain ⟨s4, hst4, hm4, hh4, hp4, hpc4, hoth4, hni4⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring .r0ComputePub) (p' := .ring .r0Fence) hpc3 hf01 (hp3.trans hp2) hni3
    (by intro k q m hk; simp [rsRmwEvent, Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.update _ _ _ f01)
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, peerOf, hm3_rs, lastVal])
    (fun _ => by simp [rsRmwEvent])
  have hI01_f : Inv keep (.ring 0 1) (.ring .r0Fence) (s4.mem.view (ringAgent 0 1)) := by
    rw [hm4]
    have hfl := (negElectLaunch keep w).cells.local_frame s3.mem (rsCounterAddr 0 1) (f01 (s3.mem.cell (rsCounterAddr 0 1))) (ringAgent 0 1)
    exact ringRegsAt_sameLocal (r := 0) (pid := 1) (seg := 1) hfl (inv_r0_to_fence hI01_r0 hrun3)
  obtain ⟨s4a, hst4a, hrun4a, hh4a, hp4a, hpc4a, hoth4a, hni4a⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .r0Fence) rfl rfl hpc4 hI01_f hni4
  have hconf4a := ((stagesOf_good keep (.ring 0 1)).footprints (.ring .r0Fence)).confined s4.mem s4a.mem hrun4a
  obtain ⟨s4b, hst4b, hm4b, hh4b, hp4b, hpc4b, hoth4b, hni4b⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring .r0Fence) (p' := .ring (.r0Branch Bool.true)) hpc4a rfl (hp4a.trans hp4) hni4a
    (by intro k q m hk; simp [Event.accesses] at hk)
    (.fence (ringAgent 0 1) (.shmem .release))
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI01_br : Inv keep (.ring 0 1) (.ring (.r0Branch Bool.true)) (s4b.mem.view (ringAgent 0 1)) := by
    rw [hm4b]; exact inv_fence_to_br hI01_f hrun4a
  obtain ⟨s5, hst5, hrun5, hh5, hp5, hpc5, hoth5, hni5⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .r0Branch Bool.true) rfl rfl hpc4b hI01_br hni4b
  have hconf5 := ((stagesOf_good keep (.ring 0 1)).footprints (.ring (.r0Branch Bool.true))).confined s4b.mem s5.mem hrun5
  obtain ⟨s6, hst6, hm6, hh6, hp6, _, hoth6, hni6⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring (.r0Branch Bool.true)) (p' := .ring .r1Wait) hpc5 rfl (hp5.trans hp4b) hni5
    (by intro k q m hk; simp [Event.accesses, Bump.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inr (by simp [mkLaunch, ringArgs])⟩)
    (.bump _ _ 0 (fun h => by cases h))
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  -- Phase B: ring 1 0 runs through `r1Wait`, `r1PhaseArr`, `r1PhaseWait`, `r1ComputePub` seg (READS `symm[1, 1]` at `iR`)
  have hsame01_other : ∀ r' p' : Fin 2, (r', p') ≠ (0, 1) → DistState.SameLocal (ringAgent r' p') s0.mem s6.mem := by
    intro r' p' hne
    have h1 := hconf1.2 _ (hnw 0 1 r' p' hne.symm).1 (hnw 0 1 r' p' hne.symm).2
    have h2 : DistState.SameLocal (ringAgent r' p') s1.mem s3.mem := hm2 ▸ hconf3.2 _ (hnw 0 1 r' p' hne.symm).1 (hnw 0 1 r' p' hne.symm).2
    have h3 : DistState.SameLocal (ringAgent r' p') s3.mem s4.mem := hm4 ▸ (negElectLaunch keep w).cells.local_frame _ _ _ _
    have h3a : DistState.SameLocal (ringAgent r' p') s4.mem s4b.mem := hm4b ▸ hconf4a.2 _ (hnw 0 1 r' p' hne.symm).1 (hnw 0 1 r' p' hne.symm).2
    have h4 := hconf5.2 _ (hnw 0 1 r' p' hne.symm).1 (hnw 0 1 r' p' hne.symm).2
    have h5 : DistState.SameLocal (ringAgent r' p') s5.mem s6.mem := by
      rw [hm6]; simp only [bumpMem]; exact (negElectLaunch keep w).cells.local_frame _ _ _ _
    exact sameLocal_trans h1 (sameLocal_trans h2 (sameLocal_trans h3 (sameLocal_trans h3a (sameLocal_trans h4 h5))))
  have hreg10_6 : Inv keep (.ring 1 0) (.ring .ready) (s6.mem.view (Who.ring 1 0).agent) :=
    ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 0) (hsame01_other 1 0 (by decide)) (hR.ringRegs 1 0)
  have hpc10_6 : s6.pc (ringAgent 1 0) = some (.ready (.ring .ready)) := by
    rw [hoth6 _ hne01_10.symm, hoth5 _ hne01_10.symm, hoth4b _ hne01_10.symm, hoth4a _ hne01_10.symm,
        hoth4 _ hne01_10.symm, hoth3 _ hne01_10.symm, hoth2 _ hne01_10.symm, hoth1 _ hne01_10.symm]
    exact hR.ringPC 1 0
  obtain ⟨s7, hst7, hrun7, hh7, hp7, hpc7, hoth7, hni7⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .ready) rfl rfl hpc10_6 hreg10_6 hni6
  have hconf7 := ((stagesOf_good keep (.ring 1 0)).footprints (.ring .ready)).confined s6.mem s7.mem hrun7
  have hm6_rdy1 : (s6.mem.cell (readyAddr 1)).readAs .nat = some 1 := by
    rw [hm6]; simp only [bumpMem]
    rw [(mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_br hrun5 (footW_ready (.ring 0 1) (.ring (.r0Branch Bool.true)) 1), hm4b,
      seg_keep hI01_f hrun4a (footW_ready (.ring 0 1) (.ring .r0Fence) 1), hm4,
      (mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_r0 hrun3 (footW_ready (.ring 0 1) (.ring .r0ComputePub) 1), hm2,
      seg_keep hI01_init hrun1 (footW_ready (.ring 0 1) (.ring .ready) 1)]
    exact hR.ready1 1
  have hm7_rdy1 : (s7.mem.cell (readyAddr 1)).readAs .nat = some 1 := by
    rw [seg_keep hreg10_6 hrun7 (footW_ready (.ring 1 0) (.ring .ready) 1)]; exact hm6_rdy1
  obtain ⟨s8, hst8, hm8, hh8, hp8, hpc8, hoth8, hni8⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc7 rfl (hp7.trans hp6) hni7
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 1 0) (.word (readyAddr 1)) .eq 1 (.atomic .gpu .acquire) 1 hm7_rdy1 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI1_r0 : Inv keep (.ring 1 0) (.ring .r0ComputePub) (s8.mem.view (ringAgent 1 0)) := by
    rw [hm8]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .ready) hreg10_6 hrun7 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨f10, hf10, -, -⟩ := ring_rmw0_group keep 1 0
  obtain ⟨s9, hst9, hrun9, hh9, hp9, hpc9, hoth9, hni9⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r0ComputePub) rfl hf10 hpc8 hI1_r0 hni8
  have hconf9 := ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r0ComputePub)).confined s8.mem s9.mem hrun9
  have hm9_rs : s9.mem.cell (rsCounterAddr 1 0) = .of .nat 0 := by
    rw [seg_keep hI1_r0 hrun9 (footW_rsCounter (.ring 1 0) (.ring .r0ComputePub) 1 0), hm8,
      seg_keep hreg10_6 hrun7 (footW_rsCounter (.ring 1 0) (.ring .ready) 1 0), hm6]
    simp only [bumpMem]
    rw [(mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_br hrun5 (footW_rsCounter (.ring 0 1) (.ring (.r0Branch Bool.true)) 1 0), hm4b,
      seg_keep hI01_f hrun4a (footW_rsCounter (.ring 0 1) (.ring .r0Fence) 1 0), hm4,
      (mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_r0 hrun3 (footW_rsCounter (.ring 0 1) (.ring .r0ComputePub) 1 0), hm2,
      seg_keep hI01_init hrun1 (footW_rsCounter (.ring 0 1) (.ring .ready) 1 0)]
    exact hR.rsZero 1 0
  obtain ⟨s10, hst10, hm10, hh10, hp10, hpc10, hoth10, hni10⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r0ComputePub) (p' := .ring .r0Fence) hpc9 hf10 (hp9.trans hp8) hni9
    (by intro k q m hk; simp [rsRmwEvent, Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.update _ _ _ f10)
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, peerOf, hm9_rs, lastVal])
    (fun _ => by simp [rsRmwEvent])
  have hI1_f : Inv keep (.ring 1 0) (.ring .r0Fence) (s10.mem.view (ringAgent 1 0)) := by
    rw [hm10]
    have hfl := (negElectLaunch keep w).cells.local_frame s9.mem (rsCounterAddr 1 0) (f10 (s9.mem.cell (rsCounterAddr 1 0))) (ringAgent 1 0)
    exact ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 0) hfl (inv_r0_to_fence hI1_r0 hrun9)
  obtain ⟨s10a, hst10a, hrun10a, hh10a, hp10a, hpc10a, hoth10a, hni10a⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r0Fence) rfl rfl hpc10 hI1_f hni10
  have hconf10a := ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r0Fence)).confined s10.mem s10a.mem hrun10a
  obtain ⟨s10b, hst10b, hm10b, hh10b, hp10b, hpc10b, hoth10b, hni10b⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r0Fence) (p' := .ring (.r0Branch Bool.true)) hpc10a rfl (hp10a.trans hp10) hni10a
    (by intro k q m hk; simp [Event.accesses] at hk)
    (.fence (ringAgent 1 0) (.shmem .release))
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI1_br : Inv keep (.ring 1 0) (.ring (.r0Branch Bool.true)) (s10b.mem.view (ringAgent 1 0)) := by
    rw [hm10b]; exact inv_fence_to_br hI1_f hrun10a
  obtain ⟨s11, hst11, hrun11, hh11, hp11, hpc11, hoth11, hni11⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r0Branch Bool.true) rfl rfl hpc10b hI1_br hni10b
  have hconf11 := ((stagesOf_good keep (.ring 1 0)).footprints (.ring (.r0Branch Bool.true))).confined s10b.mem s11.mem hrun11
  obtain ⟨s12, hst12, hm12, hh12, hp12, hpc12, hoth12, hni12⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring (.r0Branch Bool.true)) (p' := .ring .r1Wait) hpc11 rfl (hp11.trans hp10b) hni11
    (by intro k q m hk; simp [Event.accesses, Bump.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inr (by simp [mkLaunch, ringArgs])⟩)
    (.bump _ _ 0 (fun h => by cases h))
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI1_w : Inv keep (.ring 1 0) (.ring .r1Wait) (s12.mem.view (ringAgent 1 0)) := by
    have hnext := inv_next (keep := keep) (x := .ring 1 0) (p := .ring (.r0Branch Bool.true)) hI1_br hrun11 rfl [none]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    have hfl : DistState.SameLocal (ringAgent 1 0) s11.mem s12.mem := by
      rw [hm12]; simp only [bumpMem]; exact (negElectLaunch keep w).cells.local_frame _ _ _ _
    exact ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 0) hfl (by simpa [stagesOf, ringPC, localStages, ringCont] using hnext)
  obtain ⟨s13, hst13, hrun13, hh13, hp13, hpc13, hoth13, hni13⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1Wait) rfl rfl hpc12 hI1_w hni12
  have hconf13 := ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r1Wait)).confined s12.mem s13.mem hrun13
  have hm13_sig11 : (s13.mem.cell (symmSignalAddr 1 1)).readAs .nat = some 1 := by
    rw [seg_keep hI1_w hrun13 (footW_symmSignal (.ring 1 0) (.ring .r1Wait) 1 1), hm12]
    simp only [bumpMem]
    rw [(mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI1_br hrun11 (footW_symmSignal (.ring 1 0) (.ring (.r0Branch Bool.true)) 1 1), hm10b,
      seg_keep hI1_f hrun10a (footW_symmSignal (.ring 1 0) (.ring .r0Fence) 1 1), hm10,
      (mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI1_r0 hrun9 (footW_symmSignal (.ring 1 0) (.ring .r0ComputePub) 1 1), hm8,
      seg_keep hreg10_6 hrun7 (footW_symmSignal (.ring 1 0) (.ring .ready) 1 1), hm6]
    simp only [bumpMem, mkLaunch, Fin.val_zero, peerOf]
    rw [show ({ space := Space.global 1, region := { name := "symm_signal" }, offset := 1 } : Addr) = symmSignalAddr 1 1 from rfl,
      w.read_same]; rfl
  obtain ⟨s14, hst14, hm14, hh14, hp14, hpc14, hoth14, hni14⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r1Wait) (p' := .ring .r1PhaseArr) hpc13 rfl (hp13.trans hp12) hni13
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inr (by simp [mkLaunch, ringArgs])⟩)
    (.wait (ringAgent 1 0) (.word (symmSignalAddr 1 1)) .eq 1 (.shmem .acquire) 1 hm13_sig11 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI1_pa : Inv keep (.ring 1 0) (.ring .r1PhaseArr) (s14.mem.view (ringAgent 1 0)) := by
    rw [hm14]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .r1Wait) hI1_w hrun13 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s15, hst15, hrun15, hh15, hp15, hpc15, hoth15, hni15⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1PhaseArr) rfl rfl hpc14 hI1_pa hni14
  have hconf15 := ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r1PhaseArr)).confined s14.mem s15.mem hrun15
  obtain ⟨s16, hst16, hm16, hh16, hp16, hpc16, hoth16, hni16⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r1PhaseArr) (p' := .ring .r1PhaseWait) hpc15 rfl (hp15.trans hp14) hni15
    (by intro k q m hk; simp [Event.accesses, Bump.accesses] at hk)
    (.bump _ _ _ (fun _ => rfl))
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  simp only [bumpMem] at hm16
  have hI1_pw : Inv keep (.ring 1 0) (.ring .r1PhaseWait) (s16.mem.view (ringAgent 1 0)) := by
    rw [hm16]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .r1PhaseArr) hI1_pa hrun15 rfl [none]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s17, hst17, hrun17, hh17, hp17, hpc17, hoth17, hni17⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1PhaseWait) rfl rfl hpc16 hI1_pw hni16
  have hconf17 := ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r1PhaseWait)).confined s16.mem s17.mem hrun17
  have hhist17 : s17.history = s0.history ++
      [.segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).reads s0.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).writes s0.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).writes s2.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, rsRmwEvent 0 1, .update f01⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).reads s4.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).writes s4.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .fence (.shmem .release), .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).reads s4b.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).writes s4b.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .bump ⟨.word (symmSignalAddr 1 1), .set, 1, .shmem .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).reads s6.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).writes s6.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, readyWaitEvent 1, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).reads s8.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).writes s8.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, rsRmwEvent 1 0, .update f10⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0Fence)).reads s10.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0Fence)).writes s10.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .fence (.shmem .release), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.true))).reads s10b.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.true))).writes s10b.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.word (symmSignalAddr 0 0), .set, 1, .shmem .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1Wait)).reads s12.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1Wait)).writes s12.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .wait (.word (symmSignalAddr 1 1)) .eq 1 (.shmem .acquire), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).reads s14.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).writes s14.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.phase ⟨1, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).reads s16.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).writes s16.mem)] := by
    simp only [hh17, hh16, hh15, hh14, hh13, hh12, hh11, hh10b, hh10a, hh10, hh9, hh8, hh7, hh6, hh5, hh4b, hh4a, hh4, hh3, hh2, hh1,
      List.append_assoc, List.cons_append, List.nil_append]
    rfl
  obtain ⟨s18, hst18, hm18, hh18, hp18, hpc18, hoth18, hni18⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r1PhaseWait) (p' := .ring .r1ComputePub) hpc17 rfl (hp17.trans hp16) hni17
    (by intro k q m hk; simp [Event.accesses] at hk)
    (.wait (ringAgent 1 0) (.phase ⟨1, [0]⟩ 0) .ge 1 (.atomic .cta .acquire) 1
      (count_phase_of_noBump' (sp := negElectSpec) (keep := keep) (w := w) hhist17 hR.noBump
        (by simp [Counter.value, Occurrence.event?, readyWaitEvent, rsRmwEvent, Event.bump?, SignalOp.apply]))
      (Nat.le_refl 1))
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI1_comp : Inv keep (.ring 1 0) (.ring .r1ComputePub) (s18.mem.view (ringAgent 1 0)) := by
    rw [hm18]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .r1PhaseWait) hI1_pw hrun17 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  -- Step 19: ring 1 0 runs `.r1ComputePub` seg (READS `symm[1, 1]` at index `iR`) and STOPS!
  obtain ⟨s19, hst19, hrun19, hh19, hp19, hoth19, hni19⟩ := step_ring_seg_stop_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1ComputePub) rfl hpc18 hI1_comp hni18
  have hconf19 := ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r1ComputePub)).confined s18.mem s19.mem hrun19
  have hR_s11 : symmAddr 1 1 ∈ ((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s18.mem :=
    r1_reads_symm11_of_store ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r1ComputePub)) rfl
      (fun τ τ' hsame hrun' => std_r1_store_val (ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 1) hsame hI1_comp) hrun')
      ⟨s19.mem, hrun19⟩
  -- Phase C: NOW ring 0 0 runs ready, readyWait, and `.r0ComputePub` seg (WRITES `symm[1, 1]` at index `iW`)!
  have hsame10_00 : DistState.SameLocal (ringAgent 0 0) s0.mem s19.mem := by
    have h1 := hsame01_other 0 0 (by decide)
    have h2 := hconf7.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    have h3 : DistState.SameLocal (ringAgent 0 0) s7.mem s9.mem := hm8 ▸ hconf9.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    have h4 : DistState.SameLocal (ringAgent 0 0) s9.mem s10.mem := hm10 ▸ (negElectLaunch keep w).cells.local_frame _ _ _ _
    have h4a : DistState.SameLocal (ringAgent 0 0) s10.mem s10b.mem := hm10b ▸ hconf10a.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    have h5 := hconf11.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    have h6 : DistState.SameLocal (ringAgent 0 0) s11.mem s12.mem := by rw [hm12]; simp only [bumpMem]; exact (negElectLaunch keep w).cells.local_frame _ _ _ _
    have h7 := hconf13.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    have h8 : DistState.SameLocal (ringAgent 0 0) s13.mem s15.mem := hm14 ▸ hconf15.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    have h9 : DistState.SameLocal (ringAgent 0 0) s15.mem s17.mem := hm16 ▸ hconf17.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    have h10 : DistState.SameLocal (ringAgent 0 0) s17.mem s19.mem := hm18 ▸ hconf19.2 _ (hnw 1 0 0 0 (by decide)).1 (hnw 1 0 0 0 (by decide)).2
    exact sameLocal_trans h1 (sameLocal_trans h2 (sameLocal_trans h3
      (sameLocal_trans h4 (sameLocal_trans h4a (sameLocal_trans h5 (sameLocal_trans h6
      (sameLocal_trans h7 (sameLocal_trans h8 (sameLocal_trans h9 h10)))))))))
  have hreg00_19 : Inv keep (.ring 0 0) (.ring .ready) (s19.mem.view (Who.ring 0 0).agent) :=
    ringRegsAt_sameLocal (r := 0) (pid := 0) (seg := 1) hsame10_00 (hR.ringRegs 0 0)
  have hpc00_19 : s19.pc (ringAgent 0 0) = some (.ready (.ring .ready)) := by
    rw [hoth19 _ hne10_00.symm, hoth18 _ hne10_00.symm, hoth17 _ hne10_00.symm, hoth16 _ hne10_00.symm,
        hoth15 _ hne10_00.symm, hoth14 _ hne10_00.symm, hoth13 _ hne10_00.symm, hoth12 _ hne10_00.symm,
        hoth11 _ hne10_00.symm, hoth10b _ hne10_00.symm, hoth10a _ hne10_00.symm, hoth10 _ hne10_00.symm,
        hoth9 _ hne10_00.symm, hoth8 _ hne10_00.symm, hoth7 _ hne10_00.symm,
        hoth6 _ hne01_00.symm, hoth5 _ hne01_00.symm, hoth4b _ hne01_00.symm, hoth4a _ hne01_00.symm,
        hoth4 _ hne01_00.symm, hoth3 _ hne01_00.symm, hoth2 _ hne01_00.symm, hoth1 _ hne01_00.symm]
    exact hR.ringPC 0 0
  obtain ⟨s20, hst20, hrun20, hh20, hp20, hpc20, _, hni20⟩ := step_ring_seg_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 0) (pid := 0) (sr := .ready) rfl rfl hpc00_19 hreg00_19 hni19
  have hm20_rdy0 : (s20.mem.cell (readyAddr 0)).readAs .nat = some 1 := by
    rw [seg_keep hreg00_19 hrun20 (footW_ready (.ring 0 0) (.ring .ready) 0),
      seg_keep hI1_comp hrun19 (footW_ready (.ring 1 0) (.ring .r1ComputePub) 0), hm18,
      seg_keep hI1_pw hrun17 (footW_ready (.ring 1 0) (.ring .r1PhaseWait) 0), hm16,
      seg_keep hI1_pa hrun15 (footW_ready (.ring 1 0) (.ring .r1PhaseArr) 0), hm14,
      seg_keep hI1_w hrun13 (footW_ready (.ring 1 0) (.ring .r1Wait) 0), hm12]
    simp only [bumpMem]
    rw [(mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI1_br hrun11 (footW_ready (.ring 1 0) (.ring (.r0Branch Bool.true)) 0), hm10b,
      seg_keep hI1_f hrun10a (footW_ready (.ring 1 0) (.ring .r0Fence) 0), hm10,
      (mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI1_r0 hrun9 (footW_ready (.ring 1 0) (.ring .r0ComputePub) 0), hm8,
      seg_keep hreg10_6 hrun7 (footW_ready (.ring 1 0) (.ring .ready) 0), hm6]
    simp only [bumpMem]
    rw [(mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_br hrun5 (footW_ready (.ring 0 1) (.ring (.r0Branch Bool.true)) 0), hm4b,
      seg_keep hI01_f hrun4a (footW_ready (.ring 0 1) (.ring .r0Fence) 0), hm4,
      (mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_r0 hrun3 (footW_ready (.ring 0 1) (.ring .r0ComputePub) 0), hm2,
      seg_keep hI01_init hrun1 (footW_ready (.ring 0 1) (.ring .ready) 0)]
    exact hR.ready1 0
  obtain ⟨s21, hst21, hm21, hh21, _, hpc21, _, hni21⟩ := step_fire1_ex (sp := negElectSpec) (keep := keep) (w := w)
    (x := .ring 0 0) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc20 rfl (hp20.trans (hp19.trans hp18)) hni20
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 0 0) (.word (readyAddr 0)) .eq 1 (.atomic .gpu .acquire) 1 hm20_rdy0 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negElectSpec, negElectCont, ringCont])
    (fun _ => by simp)
  have hI00_r0 : Inv keep (.ring 0 0) (.ring .r0ComputePub) (s21.mem.view (ringAgent 0 0)) := by
    rw [hm21]
    have := inv_next (keep := keep) (x := .ring 0 0) (p := .ring .ready) hreg00_19 hrun20 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s22, hst22, hrun22, hh22, _, _, _⟩ := step_ring_seg_stop_ex (sp := negElectSpec) (keep := keep) (w := w)
    (r := 0) (pid := 0) (sr := .r0ComputePub) rfl hpc21 hI00_r0 hni21
  have hm21_s11 : s21.mem.cell (symmAddr 1 1) = .of .int 0 := by
    rw [hm21, seg_keep hreg00_19 hrun20 (by decide), seg_keep hI1_comp hrun19 (by decide), hm18,
      seg_keep hI1_pw hrun17 (by decide), hm16, seg_keep hI1_pa hrun15 (by decide), hm14,
      seg_keep hI1_w hrun13 (by decide), hm12]
    simp only [bumpMem]
    rw [(mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI1_br hrun11 (by decide), hm10b, seg_keep hI1_f hrun10a (by decide), hm10,
      (mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI1_r0 hrun9 (by decide), hm8, seg_keep hreg10_6 hrun7 (by decide), hm6]
    simp only [bumpMem]
    rw [(mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_br hrun5 (by decide), hm4b, seg_keep hI01_f hrun4a (by decide), hm4,
      (mkLaunch negElectSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_r0 hrun3 (by decide), hm2, seg_keep hI01_init hrun1 (by decide)]
    exact hR.symm11Int0
  have hW_s11 : symmAddr 1 1 ∈ ((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s21.mem :=
    r0_writes_symm11_of_int0 ((stagesOf_good keep (.ring 0 0)).footprints (.ring .r0ComputePub)) hrun22 hm21_s11
      (std_r0_store_val hI00_r0 hrun22)
  have hrun_full := run_append hrun0 (.cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst4a (.cons hst4b
    (.cons hst5 (.cons hst6 (.cons hst7 (.cons hst8 (.cons hst9 (.cons hst10 (.cons hst10a (.cons hst10b
    (.cons hst11 (.cons hst12 (.cons hst13 (.cons hst14 (.cons hst15 (.cons hst16 (.cons hst17 (.cons hst18
    (.cons hst19 (.cons hst20 (.cons hst21 (.cons hst22 (.nil _)))))))))))))))))))))))))))
  have hhist22 : s22.history = s0.history ++
      [.segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).reads s0.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).writes s0.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).writes s2.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, rsRmwEvent 0 1, .update f01⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).reads s4.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).writes s4.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .fence (.shmem .release), .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).reads s4b.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).writes s4b.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .bump ⟨.word (symmSignalAddr 1 1), .set, 1, .shmem .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).reads s6.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).writes s6.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, readyWaitEvent 1, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).reads s8.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).writes s8.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, rsRmwEvent 1 0, .update f10⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0Fence)).reads s10.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0Fence)).writes s10.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .fence (.shmem .release), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.true))).reads s10b.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.true))).writes s10b.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.word (symmSignalAddr 0 0), .set, 1, .shmem .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1Wait)).reads s12.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1Wait)).writes s12.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .wait (.word (symmSignalAddr 1 1)) .eq 1 (.shmem .acquire), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).reads s14.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).writes s14.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.phase ⟨1, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).reads s16.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).writes s16.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .wait (.phase ⟨1, [0]⟩ 0) .ge 1 (.atomic .cta .acquire), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s18.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).writes s18.mem),
       .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).reads s19.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).writes s19.mem),
       .issued (ringAgent 0 0) ⟨ringAgent 0 0, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s21.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s21.mem)] := by
    rw [hh22, hh21, hh20, hh19, hh18, hhist17]; simp only [List.append_assoc, List.cons_append, List.nil_append]; rfl
  apply hdrf _ _ hrun_full
  set iR := s0.history.length + 22
  set iW := s0.history.length + 25
  refine ⟨iR, iW,
    .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s18.mem)
      (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).writes s18.mem),
    .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s21.mem)
      (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s21.mem),
    symmAddr 1 1, .load, .store, .plain, .plain, by omega, ?_, ?_,
    hR_s11, hW_s11, Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  · rw [hhist22, List.getElem?_append_right (by omega)]; simp [iR, Nat.add_sub_cancel_left]
  · rw [hhist22, List.getElem?_append_right (by omega)]; simp [iW, Nat.add_sub_cancel_left]
  · have hR_get : s22.history[iR]? = some (.segment (ringAgent 1 0)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s18.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).writes s18.mem)) := by
      rw [hhist22, List.getElem?_append_right (by omega)]; simp [iR]
    exact not_hb_from_last_seg hR_get (by
      intro k hlt y hy
      rw [hhist22, List.getElem?_append_right (by omega)] at hy
      have hidx : k - s0.history.length = 23 ∨ k - s0.history.length = 24 ∨ k - s0.history.length = 25 := by
        obtain ⟨hlen, -⟩ := List.getElem?_eq_some_iff.mp hy; simp at hlen; omega
      rcases hidx with h | h | h <;> (rw [h] at hy; simp at hy; subst hy; simp [Occurrence.program?, hne10_00.symm]))

/-! ### Proof of Negative 1: `unrepaired_ring_counter_not_drf` -/

private theorem origR0_same_code_mem (r pid : Fin 2) (b : BlockState) :
    ((origR0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
      (fun c => c.evaluated.state) =
    ((r0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
      (fun c => c.evaluated.state) ∧
    ((origR0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
      (fun c => c.evaluated.code) =
    ((r0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
      (fun c => c.evaluated.code) := by
  have h1 := origR0Cursor_prepare_full r pid b
  have h2 := r0Cursor_prepare_full r pid b
  have ht : ((origR0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map
      (fun c => (c.evaluated.state, c.evaluated.code)) =
    ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map
      (fun c => (c.evaluated.state, c.evaluated.code)) := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  constructor
  · have a := congrArg (Option.map fun x => x.1) h1
    have b' := congrArg (Option.map fun x => x.1) h2
    have c := congrArg (Option.map fun x => x.1) ht
    simp only [Option.map_map] at a b' c
    exact a.trans (c.trans b'.symm)
  · have a := congrArg (Option.map fun x => x.2.1) h1
    have b' := congrArg (Option.map fun x => x.2.1) h2
    have c := congrArg (Option.map fun x => x.2) ht
    simp only [Option.map_map] at a b' c
    have c' : ((origR0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map (fun c => c.evaluated.code) =
        ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map (fun c => c.evaluated.code) := c
    have a' : ((origR0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
        (fun c => c.evaluated.code) =
      (((origR0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map (fun c => c.evaluated.code)).map
        (fun code => bodyCode (r0ComputeBody r pid) ++ [restoreNpidStmt] ++ code) := by
      simpa [Option.map_map] using a
    have b'' : ((r0Cursor r pid).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b)).map
        (fun c => c.evaluated.code) =
      (((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)).map (fun c => c.evaluated.code)).map
        (fun code => bodyCode (r0ComputeBody r pid) ++ [restoreNpidStmt] ++ code) := by
      simpa [Option.map_map] using b'
    rw [a', b'', c']

private theorem origR1_same_code_mem (r pid : Fin 2) (b : BlockState) :
    ((origR1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
      (fun c => c.evaluated.state) =
    ((r1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
      (fun c => c.evaluated.state) ∧
    ((origR1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
      (fun c => c.evaluated.code) =
    ((r1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
      (fun c => c.evaluated.code) := by
  have h1 := origR1Cursor_prepare_full r pid b
  have h2 := r1Cursor_prepare_full r pid b
  have ht : (origRingElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map
      (fun c => (c.evaluated.state, c.evaluated.code)) =
    (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map
      (fun c => (c.evaluated.state, c.evaluated.code)) := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  constructor
  · have a := congrArg (Option.map fun x => x.1) h1
    have b' := congrArg (Option.map fun x => x.1) h2
    have c := congrArg (Option.map fun x => x.1) ht
    simp only [Option.map_map] at a b' c
    exact a.trans (c.trans b'.symm)
  · have a := congrArg (Option.map fun x => x.2.1) h1
    have b' := congrArg (Option.map fun x => x.2.1) h2
    have c := congrArg (Option.map fun x => x.2) ht
    simp only [Option.map_map] at a b' c
    have c' : (origRingElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map (fun c => c.evaluated.code) =
        (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map (fun c => c.evaluated.code) := c
    have a' : ((origR1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
        (fun c => c.evaluated.code) =
      ((origRingElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map (fun c => c.evaluated.code)).map
        (fun code => bodyCode (r1ComputeBody r) ++ [restoreNpidStmt] ++ code) := by
      simpa [Option.map_map] using a
    have b'' : ((r1Cursor r).prepare (ringArgs r pid) (setRingRegs r pid r b)).map
        (fun c => c.evaluated.code) =
      ((ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b)).map (fun c => c.evaluated.code)).map
        (fun code => bodyCode (r1ComputeBody r) ++ [restoreNpidStmt] ++ code) := by
      simpa [Option.map_map] using b'
    rw [a', b'', c']

/-- Because `origR0Cursor`/`origR1Cursor` produce the exact same segment code and state as
`r0Cursor`/`r1Cursor` (differing ONLY in the emitted RMW order `.release` vs `.acqRel`),
their segment execution and read/write footprints on any state satisfying `ringGuard` are
identical to `RingConsumerSound.launch`! -/
private theorem negRel_seg_eq (keep : Bool) (r pid : Fin 2) (sr : RPC) (σ : DistState)
    (hI : ringGuard r pid sr (σ.view (ringAgent r pid))) :
    ((specStagesOf negRelSpec keep (.ring r pid)).program.segment (.ring sr)).run σ =
      ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run σ ∧
    ((specStagesOf negRelSpec keep (.ring r pid)).program.segment (.ring sr)).reads σ =
      ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads σ ∧
    ((specStagesOf negRelSpec keep (.ring r pid)).program.segment (.ring sr)).writes σ =
      ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes σ := by
  cases sr with
  | r0ComputePub =>
    have hI' : σ.view (ringAgent r pid) = setRingRegs r pid (peerOf r) (σ.view (ringAgent r pid)) := hI
    have hcm := origR0_same_code_mem r pid (σ.view (ringAgent r pid))
    have hc1 := orig_cut_r0ComputePub r pid (σ.view (ringAgent r pid))
    have hc2 := cut_r0ComputePub r pid (σ.view (ringAgent r pid))
    rw [← hI'] at hcm hc1 hc2
    obtain ⟨c1, hp1⟩ := Option.isSome_iff_exists.mp hc1.1
    obtain ⟨c2, hp2⟩ := Option.isSome_iff_exists.mp hc2.1
    change (r0Cursor r pid).prepare (ringArgs r pid) (σ.view (ringAgent r pid)) = some c2 at hp2
    have hcode : c1.evaluated.code = c2.evaluated.code := by
      have := hcm.2; rw [hp1, hp2] at this; exact Option.some.inj this
    obtain ⟨e1, he1⟩ := A2AConsumerGuards.enter_of_prepare hp1
    have hent : (origR0Cursor r pid).enter (σ.view (ringAgent r pid)) =
        (r0Cursor r pid).enter (σ.view (ringAgent r pid)) := by
      rw [hI']; fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
    have he2 : (r0Cursor r pid).enter (σ.view (ringAgent r pid)) = some e1 := hent.symm.trans he1
    have hpl1 : prepareLocal (ringArgs r pid) (origR0Cursor r pid) σ = some c1 := by
      simpa [prepareLocal] using hp1
    have hpl2 : prepareLocal (ringArgs r pid) (r0Cursor r pid) σ = some c2 := by
      simpa [prepareLocal] using hp2
    have hgd : ringGuard r pid .r0ComputePub (σ.view (ringArgs r pid).agent) := hI
    simp only [specStagesOf, specRingPC, stagesOf, ringPC, localStages, Stages.program, if_pos hgd,
      negRelSpec, negRelCursor, ringCursor, agentProgramLocal, hpl1, hpl2,
      enterDist_of_enter (args := ringArgs r pid) he1, enterDist_of_enter (args := ringArgs r pid) he2,
      Bind.bind, Option.bind, hcode]
    exact ⟨trivial, trivial, trivial⟩
  | r1ComputePub =>
    have hI' : σ.view (ringAgent r pid) = setRingRegs r pid r (σ.view (ringAgent r pid)) := hI
    have hcm := origR1_same_code_mem r pid (σ.view (ringAgent r pid))
    have hc1 := orig_cut_r1ComputePub r pid (σ.view (ringAgent r pid))
    have hc2 := cut_r1ComputePub r pid (σ.view (ringAgent r pid))
    rw [← hI'] at hcm hc1 hc2
    obtain ⟨c1, hp1⟩ := Option.isSome_iff_exists.mp hc1.1
    obtain ⟨c2, hp2⟩ := Option.isSome_iff_exists.mp hc2.1
    change (r1Cursor r).prepare (ringArgs r pid) (σ.view (ringAgent r pid)) = some c2 at hp2
    have hcode : c1.evaluated.code = c2.evaluated.code := by
      have := hcm.2; rw [hp1, hp2] at this; exact Option.some.inj this
    obtain ⟨e1, he1⟩ := A2AConsumerGuards.enter_of_prepare hp1
    have hent : (origR1Cursor r).enter (σ.view (ringAgent r pid)) =
        (r1Cursor r).enter (σ.view (ringAgent r pid)) := by
      rw [hI']; fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
    have he2 : (r1Cursor r).enter (σ.view (ringAgent r pid)) = some e1 := hent.symm.trans he1
    have hpl1 : prepareLocal (ringArgs r pid) (origR1Cursor r) σ = some c1 := by
      simpa [prepareLocal] using hp1
    have hpl2 : prepareLocal (ringArgs r pid) (r1Cursor r) σ = some c2 := by
      simpa [prepareLocal] using hp2
    have hgd : ringGuard r pid .r1ComputePub (σ.view (ringArgs r pid).agent) := hI
    simp only [specStagesOf, specRingPC, stagesOf, ringPC, localStages, Stages.program, if_pos hgd,
      negRelSpec, negRelCursor, ringCursor, agentProgramLocal, hpl1, hpl2,
      enterDist_of_enter (args := ringArgs r pid) he1, enterDist_of_enter (args := ringArgs r pid) he2,
      Bind.bind, Option.bind, hcode]
    exact ⟨trivial, trivial, trivial⟩
  | ready | r0Fence | r0Branch _ | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence | r1Branch _ | done | stuck =>
    simp only [specStagesOf, specRingPC, stagesOf, ringPC, localStages, Stages.program, negRelSpec, negRelCursor]
    exact ⟨rfl, rfl, rfl⟩

private theorem step_negRel_seg {keep : Bool} {w : CellWrites} {s : Config PC} {r pid : Fin 2} {sr : RPC}
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring sr)))
    (hI : Inv keep (.ring r pid) (.ring sr) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ mem, ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run s.mem = some mem ∧
      step (negRelLaunch keep w) s (.agent (ringAgent r pid))
        { mem := mem
          history := s.history ++ [.segment (ringAgent r pid)
            (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads s.mem)
            (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes s.mem)]
          pending := s.pending
          pc := Function.update s.pc (ringAgent r pid)
            (fixedNext ((specStagesOf negRelSpec keep (.ring r pid)).cont (.ring sr)) (negRelGroup r pid sr)).cursor } := by
  have hgd : ringGuard r pid sr (s.mem.view (ringAgent r pid)) := inv_guard hI
  have hprog : (negRelLaunch keep w).program (ringAgent r pid) = (specStagesOf negRelSpec keep (.ring r pid)).program := by
    change (mkLaunch negRelSpec keep w).program (Who.ring r pid).agent = _; rw [mkLaunch_program]
  have heq := negRel_seg_eq keep r pid sr s.mem hgd
  obtain ⟨mem, hrun⟩ := seg_run_some keep (.ring r pid) (.ring sr) s.mem hI
  have hnx : ((negRelLaunch keep w).program (ringAgent r pid)).next (.ring sr) s.mem =
      fixedNext ((specStagesOf negRelSpec keep (.ring r pid)).cont (.ring sr)) (negRelGroup r pid sr) := by
    rw [hprog]; exact (specStagesOf_good negRelSpec keep (.ring r pid)).next (.ring sr) s.mem hgd
  have hacc : ∀ q, q ∈ (((negRelLaunch keep w).program (ringAgent r pid)).segment (.ring sr)).reads s.mem ∪
      (((negRelLaunch keep w).program (ringAgent r pid)).segment (.ring sr)).writes s.mem →
      AccessibleAt (negRelLaunch keep w).symm (ringAgent r pid) q ∧ ¬ InFlight s.trace q := by
    rw [hprog, heq.2.1, heq.2.2]
    exact fun q hq => seg_access keep w (.ring r pid) (.ring sr) s hI hni q (by rw [launch_program]; exact hq)
  have hst : step (negRelLaunch keep w) s (.agent (ringAgent r pid))
      { mem := mem
        history := s.history ++ [.segment (ringAgent r pid)
          ((((negRelLaunch keep w).program (ringAgent r pid)).segment (.ring sr)).reads s.mem)
          ((((negRelLaunch keep w).program (ringAgent r pid)).segment (.ring sr)).writes s.mem)]
        pending := s.pending
        pc := Function.update s.pc (ringAgent r pid)
          (((negRelLaunch keep w).program (ringAgent r pid)).next (.ring sr) s.mem).cursor } :=
    .segment hpc rfl (by rw [hprog]; rfl) hacc (by rw [hprog, heq.1]; exact hrun)
  rw [hnx, hprog, heq.2.1, heq.2.2] at hst
  exact ⟨mem, hrun, hst⟩

private theorem step_negRel_seg_ex {keep : Bool} {w : CellWrites} {s : Config PC}
    {r pid : Fin 2} {sr : RPC} {h : Emission}
    (hgp : negRelGroup r pid sr = some (h, []))
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring sr)))
    (hI : Inv keep (.ring r pid) (.ring sr) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ s' : Config PC,
      step (negRelLaunch keep w) s (.agent (ringAgent r pid)) s' ∧
      ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run s.mem = some s'.mem ∧
      s'.history = s.history ++ [.segment (ringAgent r pid)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads s.mem)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes s.mem)] ∧
      s'.pending = s.pending ∧
      s'.pc (ringAgent r pid) = some (.waiting h [] ((specStagesOf negRelSpec keep (.ring r pid)).cont (.ring sr))) ∧
      (∀ a, a ≠ ringAgent r pid → s'.pc a = s.pc a) ∧
      (∀ o ∈ s'.history, ∀ a t, o.event? ≠ some (a, .initiate t)) := by
  obtain ⟨mem, hrun, hst⟩ := step_negRel_seg (keep := keep) (w := w) hpc hI hni
  exact ⟨_, hst, hrun, rfl, rfl,
    by simp only [Function.update_self]; exact fixedNext_cursor_of_some hgp,
    fun a hne => Function.update_of_ne hne _ _, noInit_seg hni⟩

private theorem step_negRel_seg_stop_ex {keep : Bool} {w : CellWrites} {s : Config PC}
    {r pid : Fin 2} {sr : RPC}
    (hpc : s.pc (ringAgent r pid) = some (.ready (.ring sr)))
    (hI : Inv keep (.ring r pid) (.ring sr) (s.mem.view (ringAgent r pid)))
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ s' : Config PC,
      step (negRelLaunch keep w) s (.agent (ringAgent r pid)) s' ∧
      ((stagesOf keep (.ring r pid)).program.segment (.ring sr)).run s.mem = some s'.mem ∧
      s'.history = s.history ++ [.segment (ringAgent r pid)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).reads s.mem)
        (((stagesOf keep (.ring r pid)).program.segment (.ring sr)).writes s.mem)] ∧
      s'.pending = s.pending ∧
      (∀ a, a ≠ ringAgent r pid → s'.pc a = s.pc a) ∧
      (∀ o ∈ s'.history, ∀ a t, o.event? ≠ some (a, .initiate t)) := by
  obtain ⟨mem, hrun, hst⟩ := step_negRel_seg (keep := keep) (w := w) hpc hI hni
  exact ⟨_, hst, hrun, rfl, rfl, fun a hne => Function.update_of_ne hne _ _, noInit_seg hni⟩

/-- **Negative 1 (`unrepaired_ring_counter_not_drf`):** with the original release-only
`rs_counter` RMW (`moe_reduce_rs.py:723`, `sys` `release` instead of `acq_rel`), `pid 0` on
rank 0 stores `symm[1, 1]` and fires `.sys .release` RMW (`old = 0`), `pid 1` on rank 0
arrives last (`old = 1`) and fires `signal_op`, and `pid 0` on rank 1 passes
`signal_wait_until` and loads `symm[1, 1]`. Because `.sys .release` is not acquiring, no
`HB` edge crosses from `pid 0` to `pid 1`, yielding a `DataRace` on `symm[1, 1]` and
proving `¬ DRF`. -/
theorem unrepaired_ring_counter_not_drf (keep : Bool) (w : CellWrites) :
    ¬ DRF (negRelLaunch keep w) (ringInstalled firstCall) := by
  intro hdrf
  obtain ⟨s0, hR⟩ := reach_ready_state negRelSpec keep w
  obtain ⟨sched0, hrun0⟩ := hR.run
  have hne00_01 : ringAgent 0 0 ≠ ringAgent 0 1 := by decide
  have hne00_10 : ringAgent 0 0 ≠ ringAgent 1 0 := by decide
  have hne01_10 : ringAgent 0 1 ≠ ringAgent 1 0 := by decide
  have hnw : ∀ (r1 p1 r2 p2 : Fin 2), (r1, p1) ≠ (r2, p2) →
      ¬ (ringAgent r2 p2).within (ringAgent r1 p1) ∧ ¬ (ringAgent r1 p1).within (ringAgent r2 p2) := by
    intro r1 p1 r2 p2 hne; fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;>
      first | exact (hne rfl).elim | exact ⟨by decide, by decide⟩
  have hI00_init : Inv keep (.ring 0 0) (.ring .ready) (s0.mem.view (Who.ring 0 0).agent) := hR.ringRegs 0 0
  -- Phase A: ring 0 0 runs ready, readyWait, r0ComputePub (WRITES symm[1,1] at iW),
  -- fires `.sys .release` RMW on `rs_counter[0, 1]` (old = 0, writes 1 at iW+1), and STOPS!
  obtain ⟨s1, hst1, hrun1, hh1, hp1, hpc1, hoth1, hni1⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 0) (pid := 0) (sr := .ready) rfl (hR.ringPC 0 0) hI00_init hR.noInit
  have hconf1 := ((stagesOf_good keep (.ring 0 0)).footprints (.ring .ready)).confined s0.mem s1.mem hrun1
  have hm1_rdy0 : (s1.mem.cell (readyAddr 0)).readAs .nat = some 1 := by
    rw [seg_keep hI00_init hrun1 (footW_ready (.ring 0 0) (.ring .ready) 0)]; exact hR.ready1 0
  obtain ⟨s2, hst2, hm2, hh2, hp2, hpc2, hoth2, hni2⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 0 0) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc1 rfl (hp1.trans hR.pend) hni1
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 0 0) (.word (readyAddr 0)) .eq 1 (.atomic .gpu .acquire) 1 hm1_rdy0 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  have hI00_r0 : Inv keep (.ring 0 0) (.ring .r0ComputePub) (s2.mem.view (ringAgent 0 0)) := by
    rw [hm2]
    have := inv_next (keep := keep) (x := .ring 0 0) (p := .ring .ready) hI00_init hrun1 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨f00, hf00, hf00_0, -⟩ := orig_rmw0_group 0 0
  obtain ⟨s3, hst3, hrun3, hh3, hp3, hpc3, hoth3, hni3⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 0) (pid := 0) (sr := .r0ComputePub) hf00 hpc2 hI00_r0 hni2
  have hconf3 := ((stagesOf_good keep (.ring 0 0)).footprints (.ring .r0ComputePub)).confined s2.mem s3.mem hrun3
  have hm2_s11 : s2.mem.cell (symmAddr 1 1) = .of .int 0 := by
    rw [hm2, seg_keep hI00_init hrun1 (by decide)]; exact hR.symm11Int0
  have hW_s11 : symmAddr 1 1 ∈ ((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem :=
    r0_writes_symm11_of_int0 ((stagesOf_good keep (.ring 0 0)).footprints (.ring .r0ComputePub)) hrun3 hm2_s11
      (std_r0_store_val hI00_r0 hrun3)
  have hm3_rs01 : s3.mem.cell (rsCounterAddr 0 1) = .of .nat 0 := by
    rw [seg_keep hI00_r0 hrun3 (footW_rsCounter (.ring 0 0) (.ring .r0ComputePub) 0 1), hm2,
      seg_keep hI00_init hrun1 (footW_rsCounter (.ring 0 0) (.ring .ready) 0 1)]
    exact hR.rsZero 0 1
  obtain ⟨s4, hst4, hm4, hh4, hp4, _, hoth4, hni4⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 0 0) (p := .ring .r0ComputePub) (p' := .ring (.r0Branch Bool.false)) hpc3 hf00 (hp3.trans hp2) hni3
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.update _ _ _ f00)
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont, peerOf, hm3_rs01, lastVal])
    (fun _ => by simp)
  have hm4_rs01 : s4.mem.cell (rsCounterAddr 0 1) = .of .nat 1 := by
    rw [hm4]; simp only [mkLaunch, Fin.val_zero, peerOf]; rw [w.read_same, hm3_rs01, hf00_0]
  -- Phase B: ring 0 1 runs ready, readyWait, r0ComputePub, `.sys .release` RMW (old = 1!), r0Branch true, sig0 (symm_signal[1,1] := 1)
  have hsame00_other : ∀ r' p' : Fin 2, (r', p') ≠ (0, 0) → DistState.SameLocal (ringAgent r' p') s0.mem s4.mem := fun r' p' hne =>
    sameLocal_trans (hconf1.2 _ (hnw 0 0 r' p' hne.symm).1 (hnw 0 0 r' p' hne.symm).2)
      (sameLocal_trans (hm2 ▸ hconf3.2 _ (hnw 0 0 r' p' hne.symm).1 (hnw 0 0 r' p' hne.symm).2)
        (hm4 ▸ (negRelLaunch keep w).cells.local_frame _ _ _ _))
  have hreg01_4 : Inv keep (.ring 0 1) (.ring .ready) (s4.mem.view (Who.ring 0 1).agent) :=
    ringRegsAt_sameLocal (r := 0) (pid := 1) (seg := 1) (hsame00_other 0 1 (by decide)) (hR.ringRegs 0 1)
  have hpc01_4 : s4.pc (ringAgent 0 1) = some (.ready (.ring .ready)) := by
    rw [hoth4 _ hne00_01.symm, hoth3 _ hne00_01.symm, hoth2 _ hne00_01.symm, hoth1 _ hne00_01.symm]
    exact hR.ringPC 0 1
  obtain ⟨s5, hst5, hrun5, hh5, hp5, hpc5, hoth5, hni5⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .ready) rfl hpc01_4 hreg01_4 hni4
  have hconf5 := ((stagesOf_good keep (.ring 0 1)).footprints (.ring .ready)).confined s4.mem s5.mem hrun5
  have hm5_rdy0 : (s5.mem.cell (readyAddr 0)).readAs .nat = some 1 := by
    rw [seg_keep hreg01_4 hrun5 (footW_ready (.ring 0 1) (.ring .ready) 0), hm4,
      (mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI00_r0 hrun3 (footW_ready (.ring 0 0) (.ring .r0ComputePub) 0), hm2]
    exact hm1_rdy0
  obtain ⟨s6, hst6, hm6, hh6, hp6, hpc6, hoth6, hni6⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc5 rfl (hp5.trans hp4) hni5
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 0 1) (.word (readyAddr 0)) .eq 1 (.atomic .gpu .acquire) 1 hm5_rdy0 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  have hI01_r0 : Inv keep (.ring 0 1) (.ring .r0ComputePub) (s6.mem.view (ringAgent 0 1)) := by
    rw [hm6]
    have := inv_next (keep := keep) (x := .ring 0 1) (p := .ring .ready) hreg01_4 hrun5 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨f01, hf01, -, -⟩ := orig_rmw0_group 0 1
  obtain ⟨s7, hst7, hrun7, hh7, hp7, hpc7, hoth7, hni7⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .r0ComputePub) hf01 hpc6 hI01_r0 hni6
  have hconf7 := ((stagesOf_good keep (.ring 0 1)).footprints (.ring .r0ComputePub)).confined s6.mem s7.mem hrun7
  have hm7_rs01 : s7.mem.cell (rsCounterAddr 0 1) = .of .nat 1 := by
    rw [seg_keep hI01_r0 hrun7 (footW_rsCounter (.ring 0 1) (.ring .r0ComputePub) 0 1), hm6,
      seg_keep hreg01_4 hrun5 (footW_rsCounter (.ring 0 1) (.ring .ready) 0 1)]
    exact hm4_rs01
  obtain ⟨s8, hst8, hm8, hh8, hp8, hpc8, hoth8, hni8⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring .r0ComputePub) (p' := .ring .r0Fence) hpc7 hf01 (hp7.trans hp6) hni7
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.update _ _ _ f01)
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont, peerOf, hm7_rs01, lastVal, of_nat_one_ne_zero])
    (fun _ => by simp)
  have hI01_f : Inv keep (.ring 0 1) (.ring .r0Fence) (s8.mem.view (ringAgent 0 1)) := by
    rw [hm8]
    have hfl := (negRelLaunch keep w).cells.local_frame s7.mem (rsCounterAddr 0 1) (f01 (s7.mem.cell (rsCounterAddr 0 1))) (ringAgent 0 1)
    exact ringRegsAt_sameLocal (r := 0) (pid := 1) (seg := 1) hfl (inv_r0_to_fence hI01_r0 hrun7)
  obtain ⟨s8a, hst8a, hrun8a, hh8a, hp8a, hpc8a, hoth8a, hni8a⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .r0Fence) rfl hpc8 hI01_f hni8
  have hconf8a := ((stagesOf_good keep (.ring 0 1)).footprints (.ring .r0Fence)).confined s8.mem s8a.mem hrun8a
  obtain ⟨s8b, hst8b, hm8b, hh8b, hp8b, hpc8b, hoth8b, hni8b⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring .r0Fence) (p' := .ring (.r0Branch Bool.true)) hpc8a rfl (hp8a.trans hp8) hni8a
    (by intro k q m hk; simp [Event.accesses] at hk)
    (.fence (ringAgent 0 1) (.shmem .release))
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  have hI01_br : Inv keep (.ring 0 1) (.ring (.r0Branch Bool.true)) (s8b.mem.view (ringAgent 0 1)) := by
    rw [hm8b]; exact inv_fence_to_br hI01_f hrun8a
  obtain ⟨s9, hst9, hrun9, hh9, hp9, hpc9, hoth9, hni9⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 0) (pid := 1) (sr := .r0Branch Bool.true) rfl hpc8b hI01_br hni8b
  have hconf9 := ((stagesOf_good keep (.ring 0 1)).footprints (.ring (.r0Branch Bool.true))).confined s8b.mem s9.mem hrun9
  obtain ⟨s10, hst10, hm10, hh10, hp10, _, hoth10, hni10⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 0 1) (p := .ring (.r0Branch Bool.true)) (p' := .ring .r1Wait) hpc9 rfl (hp9.trans hp8b) hni9
    (by intro k q m hk; simp [Event.accesses, Bump.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inr (by simp [mkLaunch, ringArgs])⟩)
    (.bump _ _ 0 (fun h => by cases h))
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  -- Phase C: ring 1 0 runs ready, readyWait, r0ComputePub, RMW (old = 0 -> r0Branch false), r0Branch false,
  -- fires r1Wait (symm_signal[1,1] == 1!), r1PhaseArr, r1PhaseWait, r1ComputePub seg (READS symm[1,1] at iR)!
  have hsame10 : DistState.SameLocal (ringAgent 1 0) s0.mem s10.mem := by
    have h1 := hsame00_other 1 0 (by decide)
    have h2 := hconf5.2 _ (hnw 0 1 1 0 (by decide)).1 (hnw 0 1 1 0 (by decide)).2
    have h3 : DistState.SameLocal (ringAgent 1 0) s5.mem s7.mem := hm6 ▸ hconf7.2 _ (hnw 0 1 1 0 (by decide)).1 (hnw 0 1 1 0 (by decide)).2
    have h4 : DistState.SameLocal (ringAgent 1 0) s7.mem s8.mem := hm8 ▸ (negRelLaunch keep w).cells.local_frame _ _ _ _
    have h4a : DistState.SameLocal (ringAgent 1 0) s8.mem s8b.mem := hm8b ▸ hconf8a.2 _ (hnw 0 1 1 0 (by decide)).1 (hnw 0 1 1 0 (by decide)).2
    have h5 := hconf9.2 _ (hnw 0 1 1 0 (by decide)).1 (hnw 0 1 1 0 (by decide)).2
    have h6 : DistState.SameLocal (ringAgent 1 0) s9.mem s10.mem := by rw [hm10]; simp only [bumpMem]; exact (negRelLaunch keep w).cells.local_frame _ _ _ _
    exact sameLocal_trans h1 (sameLocal_trans h2 (sameLocal_trans h3
      (sameLocal_trans h4 (sameLocal_trans h4a (sameLocal_trans h5 h6)))))
  have hreg10_10 : Inv keep (.ring 1 0) (.ring .ready) (s10.mem.view (Who.ring 1 0).agent) :=
    ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 0) hsame10 (hR.ringRegs 1 0)
  have hpc10_10 : s10.pc (ringAgent 1 0) = some (.ready (.ring .ready)) := by
    rw [hoth10 _ hne01_10.symm, hoth9 _ hne01_10.symm, hoth8b _ hne01_10.symm, hoth8a _ hne01_10.symm,
        hoth8 _ hne01_10.symm, hoth7 _ hne01_10.symm,
        hoth6 _ hne01_10.symm, hoth5 _ hne01_10.symm, hoth4 _ hne00_10.symm, hoth3 _ hne00_10.symm,
        hoth2 _ hne00_10.symm, hoth1 _ hne00_10.symm]
    exact hR.ringPC 1 0
  obtain ⟨s11, hst11, hrun11, hh11, hp11, hpc11, _, hni11⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .ready) rfl hpc10_10 hreg10_10 hni10
  have hm11_rdy1 : (s11.mem.cell (readyAddr 1)).readAs .nat = some 1 := by
    rw [seg_keep hreg10_10 hrun11 (footW_ready (.ring 1 0) (.ring .ready) 1), hm10]
    simp only [bumpMem]
    rw [(mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_br hrun9 (footW_ready (.ring 0 1) (.ring (.r0Branch Bool.true)) 1), hm8b,
      seg_keep hI01_f hrun8a (footW_ready (.ring 0 1) (.ring .r0Fence) 1), hm8,
      (mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_r0 hrun7 (footW_ready (.ring 0 1) (.ring .r0ComputePub) 1), hm6,
      seg_keep hreg01_4 hrun5 (footW_ready (.ring 0 1) (.ring .ready) 1), hm4,
      (mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI00_r0 hrun3 (footW_ready (.ring 0 0) (.ring .r0ComputePub) 1), hm2,
      seg_keep hI00_init hrun1 (footW_ready (.ring 0 0) (.ring .ready) 1)]
    exact hR.ready1 1
  obtain ⟨s12, hst12, hm12, hh12, hp12, hpc12, _, hni12⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .ready) (p' := .ring .r0ComputePub) hpc11 rfl (hp11.trans hp10) hni11
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.wait (ringAgent 1 0) (.word (readyAddr 1)) .eq 1 (.atomic .gpu .acquire) 1 hm11_rdy1 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  have hI10_r0 : Inv keep (.ring 1 0) (.ring .r0ComputePub) (s12.mem.view (ringAgent 1 0)) := by
    rw [hm12]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .ready) hreg10_10 hrun11 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨f10, hf10, -, -⟩ := orig_rmw0_group 1 0
  obtain ⟨s13, hst13, hrun13, hh13, hp13, hpc13, _, hni13⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r0ComputePub) hf10 hpc12 hI10_r0 hni12
  have hm13_rs10 : s13.mem.cell (rsCounterAddr 1 0) = .of .nat 0 := by
    rw [seg_keep hI10_r0 hrun13 (footW_rsCounter (.ring 1 0) (.ring .r0ComputePub) 1 0), hm12,
      seg_keep hreg10_10 hrun11 (footW_rsCounter (.ring 1 0) (.ring .ready) 1 0), hm10]
    simp only [bumpMem]
    rw [(mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_br hrun9 (footW_rsCounter (.ring 0 1) (.ring (.r0Branch Bool.true)) 1 0), hm8b,
      seg_keep hI01_f hrun8a (footW_rsCounter (.ring 0 1) (.ring .r0Fence) 1 0), hm8,
      (mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI01_r0 hrun7 (footW_rsCounter (.ring 0 1) (.ring .r0ComputePub) 1 0), hm6,
      seg_keep hreg01_4 hrun5 (footW_rsCounter (.ring 0 1) (.ring .ready) 1 0), hm4,
      (mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI00_r0 hrun3 (footW_rsCounter (.ring 0 0) (.ring .r0ComputePub) 1 0), hm2,
      seg_keep hI00_init hrun1 (footW_rsCounter (.ring 0 0) (.ring .ready) 1 0)]
    exact hR.rsZero 1 0
  obtain ⟨s14, hst14, hm14, hh14, hp14, hpc14, _, hni14⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r0ComputePub) (p' := .ring (.r0Branch Bool.false)) hpc13 hf10 (hp13.trans hp12) hni13
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inl rfl⟩)
    (.update _ _ _ f10)
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont, peerOf, hm13_rs10, lastVal])
    (fun _ => by simp)
  have hI10_br : Inv keep (.ring 1 0) (.ring (.r0Branch Bool.false)) (s14.mem.view (ringAgent 1 0)) := by
    rw [hm14]
    have hfl := (negRelLaunch keep w).cells.local_frame s13.mem (rsCounterAddr 1 0) (f10 (s13.mem.cell (rsCounterAddr 1 0))) (ringAgent 1 0)
    exact ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 0) hfl (inv_r0_to_br (b := Bool.false) hI10_r0 hrun13)
  obtain ⟨s15, hst15, hrun15, hh15, hp15, hpc15, _, hni15⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r0Branch Bool.false) rfl hpc14 hI10_br hni14
  have hm15_sig11 : (s15.mem.cell (symmSignalAddr 1 1)).readAs .nat = some 1 := by
    rw [seg_keep hI10_br hrun15 (footW_symmSignal (.ring 1 0) (.ring (.r0Branch Bool.false)) 1 1), hm14,
      (mkLaunch negRelSpec keep w).cells.read_other _ _ _ _ (by decide),
      seg_keep hI10_r0 hrun13 (footW_symmSignal (.ring 1 0) (.ring .r0ComputePub) 1 1), hm12,
      seg_keep hreg10_10 hrun11 (footW_symmSignal (.ring 1 0) (.ring .ready) 1 1), hm10]
    simp only [bumpMem, mkLaunch, Fin.val_zero, peerOf]
    rw [show ({ space := Space.global 1, region := { name := "symm_signal" }, offset := 1 } : Addr) = symmSignalAddr 1 1 from rfl,
      w.read_same]; rfl
  obtain ⟨s16, hst16, hm16, hh16, hp16, hpc16, _, hni16⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring (.r0Branch Bool.false)) (p' := .ring .r1PhaseArr) hpc15 rfl (hp15.trans hp14) hni15
    (by intro k q m hk; simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk; exact ⟨trivial, .inr (by simp [mkLaunch, ringArgs])⟩)
    (.wait (ringAgent 1 0) (.word (symmSignalAddr 1 1)) .eq 1 (.shmem .acquire) 1 hm15_sig11 rfl)
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  have hI10_pa : Inv keep (.ring 1 0) (.ring .r1PhaseArr) (s16.mem.view (ringAgent 1 0)) := by
    rw [hm16]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring (.r0Branch Bool.false)) hI10_br hrun15 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s17, hst17, hrun17, hh17, hp17, hpc17, _, hni17⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1PhaseArr) rfl hpc16 hI10_pa hni16
  obtain ⟨s18, hst18, hm18, hh18, hp18, hpc18, _, hni18⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r1PhaseArr) (p' := .ring .r1PhaseWait) hpc17 rfl (hp17.trans hp16) hni17
    (by intro k q m hk; simp [Event.accesses, Bump.accesses] at hk)
    (.bump _ _ _ (fun _ => rfl))
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  have hI10_pw : Inv keep (.ring 1 0) (.ring .r1PhaseWait) (s18.mem.view (ringAgent 1 0)) := by
    rw [hm18]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .r1PhaseArr) hI10_pa hrun17 rfl [none]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s19, hst19, hrun19, hh19, hp19, hpc19, _, hni19⟩ := step_negRel_seg_ex (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1PhaseWait) rfl hpc18 hI10_pw hni18
  have hhist19 : s19.history = s0.history ++
      [.segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).reads s0.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).writes s0.mem),
       .issued (ringAgent 0 0) ⟨ringAgent 0 0, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem),
       .issued (ringAgent 0 0) ⟨ringAgent 0 0, .access .update (rsCounterAddr 0 1) (.atomic .sys .release), .update f00⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).reads s4.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).writes s4.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).reads s6.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).writes s6.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .access .update (rsCounterAddr 0 1) (.atomic .sys .release), .update f01⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).reads s8.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).writes s8.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .fence (.shmem .release), .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).reads s8b.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).writes s8b.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .bump ⟨.word (symmSignalAddr 1 1), .set, 1, .shmem .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).reads s10.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).writes s10.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, readyWaitEvent 1, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).reads s12.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).writes s12.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .access .update (rsCounterAddr 1 0) (.atomic .sys .release), .update f10⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.false))).reads s14.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.false))).writes s14.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .wait (.word (symmSignalAddr 1 1)) .eq 1 (.shmem .acquire), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).reads s16.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).writes s16.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.phase ⟨1, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).reads s18.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).writes s18.mem)] := by
    simp only [hh19, hh18, hh17, hh16, hh15, hh14, hh13, hh12, hh11, hh10, hh9, hh8b, hh8a, hh8, hh7, hh6, hh5, hh4, hh3, hh2, hh1,
      List.append_assoc, List.cons_append, List.nil_append]
    rfl
  obtain ⟨s20, hst20, hm20, hh20, _, hpc20, _, hni20⟩ := step_fire1_ex (sp := negRelSpec) (keep := keep) (w := w)
    (x := .ring 1 0) (p := .ring .r1PhaseWait) (p' := .ring .r1ComputePub) hpc19 rfl (hp19.trans hp18) hni19
    (by intro k q m hk; simp [Event.accesses] at hk)
    (.wait (ringAgent 1 0) (.phase ⟨1, [0]⟩ 0) .ge 1 (.atomic .cta .acquire) 1
      (count_phase_of_noBump' (sp := negRelSpec) (keep := keep) (w := w) hhist19 hR.noBump
        (by simp [Counter.value, Occurrence.event?, readyWaitEvent, Event.bump?, SignalOp.apply]))
      (Nat.le_refl 1))
    (by simp [specStagesOf, specRingPC, localStages, negRelSpec, ringCont])
    (fun _ => by simp)
  have hI10_comp : Inv keep (.ring 1 0) (.ring .r1ComputePub) (s20.mem.view (ringAgent 1 0)) := by
    rw [hm20]
    have := inv_next (keep := keep) (x := .ring 1 0) (p := .ring .r1PhaseWait) hI10_pw hrun19 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ringPC, localStages, ringCont, IsStuck])
    simpa [stagesOf, ringPC, localStages, ringCont] using this
  obtain ⟨s21, hst21, hrun21, hh21, _, _, _⟩ := step_negRel_seg_stop_ex (keep := keep) (w := w)
    (r := 1) (pid := 0) (sr := .r1ComputePub) hpc20 hI10_comp hni20
  have hR_s11 : symmAddr 1 1 ∈ ((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s20.mem :=
    r1_reads_symm11_of_store ((stagesOf_good keep (.ring 1 0)).footprints (.ring .r1ComputePub)) rfl
      (fun τ τ' hsame hrun' => std_r1_store_val (ringRegsAt_sameLocal (r := 1) (pid := 0) (seg := 1) hsame hI10_comp) hrun')
      ⟨s21.mem, hrun21⟩
  have hrun_full := run_append hrun0 (.cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5
    (.cons hst6 (.cons hst7 (.cons hst8 (.cons hst8a (.cons hst8b (.cons hst9 (.cons hst10 (.cons hst11 (.cons hst12
    (.cons hst13 (.cons hst14 (.cons hst15 (.cons hst16 (.cons hst17 (.cons hst18
    (.cons hst19 (.cons hst20 (.cons hst21 (.nil _))))))))))))))))))))))))
  have hhist21 : s21.history = s0.history ++
      [.segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).reads s0.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .ready)).writes s0.mem),
       .issued (ringAgent 0 0) ⟨ringAgent 0 0, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem),
       .issued (ringAgent 0 0) ⟨ringAgent 0 0, .access .update (rsCounterAddr 0 1) (.atomic .sys .release), .update f00⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).reads s4.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .ready)).writes s4.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, readyWaitEvent 0, .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).reads s6.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0ComputePub)).writes s6.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .access .update (rsCounterAddr 0 1) (.atomic .sys .release), .update f01⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).reads s8.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring .r0Fence)).writes s8.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .fence (.shmem .release), .noValue⟩,
       .segment (ringAgent 0 1) (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).reads s8b.mem)
        (((stagesOf keep (.ring 0 1)).program.segment (.ring (.r0Branch Bool.true))).writes s8b.mem),
       .issued (ringAgent 0 1) ⟨ringAgent 0 1, .bump ⟨.word (symmSignalAddr 1 1), .set, 1, .shmem .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).reads s10.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .ready)).writes s10.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, readyWaitEvent 1, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).reads s12.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r0ComputePub)).writes s12.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .access .update (rsCounterAddr 1 0) (.atomic .sys .release), .update f10⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.false))).reads s14.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring (.r0Branch Bool.false))).writes s14.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .wait (.word (symmSignalAddr 1 1)) .eq 1 (.shmem .acquire), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).reads s16.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseArr)).writes s16.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .bump ⟨.phase ⟨1, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).reads s18.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1PhaseWait)).writes s18.mem),
       .issued (ringAgent 1 0) ⟨ringAgent 1 0, .wait (.phase ⟨1, [0]⟩ 0) .ge 1 (.atomic .cta .acquire), .noValue⟩,
       .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s20.mem)
        (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).writes s20.mem)] := by
    rw [hh21, hh20, hhist19]; simp only [List.append_assoc, List.cons_append, List.nil_append]; rfl
  apply hdrf _ _ hrun_full
  set iW := s0.history.length + 2
  set iR := s0.history.length + 22
  refine ⟨iW, iR,
    .segment (ringAgent 0 0) (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
      (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem),
    .segment (ringAgent 1 0) (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).reads s20.mem)
      (((stagesOf keep (.ring 1 0)).program.segment (.ring .r1ComputePub)).writes s20.mem),
    symmAddr 1 1, .store, .load, .plain, .plain, by omega, ?_, ?_,
    hW_s11, hR_s11, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  · rw [hhist21, List.getElem?_append_right (by omega)]; simp [iW, Nat.add_sub_cancel_left]
  · rw [hhist21, List.getElem?_append_right (by omega)]; simp [iR, Nat.add_sub_cancel_left]
  · have hW_get : s21.history[iW]? = some (.segment (ringAgent 0 0)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).reads s2.mem)
        (((stagesOf keep (.ring 0 0)).program.segment (.ring .r0ComputePub)).writes s2.mem)) := by
      rw [hhist21, List.getElem?_append_right (by omega)]; simp [iW]
    have hRel_get : s21.history[iW + 1]? = some (.issued (ringAgent 0 0)
        ⟨ringAgent 0 0, .access .update (rsCounterAddr 0 1) (.atomic .sys .release), .update f00⟩) := by
      rw [hhist21, List.getElem?_append_right (by omega)]
      have : s0.history.length + 2 + 1 - s0.history.length = 3 := by omega
      rw [this]; rfl
    exact not_hb_from_seg_and_rel hW_get hRel_get (by omega)
      (by
        intro k hlt y hy
        rw [hhist21, List.getElem?_append_right (by omega)] at hy
        have hidx : k - s0.history.length = 4 ∨ k - s0.history.length = 5 ∨ k - s0.history.length = 6 ∨
            k - s0.history.length = 7 ∨ k - s0.history.length = 8 ∨ k - s0.history.length = 9 ∨
            k - s0.history.length = 10 ∨ k - s0.history.length = 11 ∨ k - s0.history.length = 12 ∨
            k - s0.history.length = 13 ∨ k - s0.history.length = 14 ∨ k - s0.history.length = 15 ∨
            k - s0.history.length = 16 ∨ k - s0.history.length = 17 ∨ k - s0.history.length = 18 ∨
            k - s0.history.length = 19 ∨ k - s0.history.length = 20 ∨ k - s0.history.length = 21 ∨
            k - s0.history.length = 22 := by
          obtain ⟨hlen, -⟩ := List.getElem?_eq_some_iff.mp hy; simp at hlen; omega
        rcases hidx with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
          (rw [h] at hy; simp at hy; subst hy; simp [Occurrence.program?, hne00_01.symm, hne00_10.symm]))
      (by
        intro k hlt y b hy hyev hsync
        rw [hhist21, List.getElem?_append_right (by omega)] at hy
        have hidx : k - s0.history.length = 4 ∨ k - s0.history.length = 5 ∨ k - s0.history.length = 6 ∨
            k - s0.history.length = 7 ∨ k - s0.history.length = 8 ∨ k - s0.history.length = 9 ∨
            k - s0.history.length = 10 ∨ k - s0.history.length = 11 ∨ k - s0.history.length = 12 ∨
            k - s0.history.length = 13 ∨ k - s0.history.length = 14 ∨ k - s0.history.length = 15 ∨
            k - s0.history.length = 16 ∨ k - s0.history.length = 17 ∨ k - s0.history.length = 18 ∨
            k - s0.history.length = 19 ∨ k - s0.history.length = 20 ∨ k - s0.history.length = 21 ∨
            k - s0.history.length = 22 := by
          obtain ⟨hlen, -⟩ := List.getElem?_eq_some_iff.mp hy; simp at hlen; omega
        obtain ⟨c, m1', m2', hrel, hacq, hpair⟩ := hsync
        simp only [Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at hrel
        obtain ⟨rfl, rfl⟩ := hrel
        rcases hidx with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
          (rw [h] at hy; simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy;
           subst hy; simp [Occurrence.event?] at hyev)
        all_goals
          subst hyev
          simp only [Event.acquireOf?, readyWaitEvent, rsCounterAddr, readyAddr, symmSignalAddr, Option.some.injEq,
            Prod.mk.injEq, Option.bind, Bind.bind, AccessKind.reads, true_and, Bool.false_eq_true, false_and, reduceCtorEq] at hacq
        all_goals
          first
          | exact hacq.elim
          | (rcases hacq with rfl; simp [Mode.Pairs, MemOrder.acquires] at hpair)
          | (rcases hacq with ⟨h1, rfl⟩ <;>
             first
             | exact absurd h1 (by decide)
             | simp [Mode.Pairs, MemOrder.acquires] at hpair))

#axiomsClean mkLaunch_sound
#axiomsClean negRelLaunch_sound
#axiomsClean negNoWaitLaunch_sound
#axiomsClean negElectLaunch_sound
#axiomsClean negWait2Launch_sound
#axiomsClean unrepaired_ring_counter_not_drf
#axiomsClean dropped_ring_wait_not_drf
#axiomsClean broken_election_not_drf
#axiomsClean wrong_wait_not_can_complete
#print_trust_assumptions negRelLaunch_sound
#print_trust_assumptions unrepaired_ring_counter_not_drf
#print_trust_assumptions dropped_ring_wait_not_drf
#print_trust_assumptions broken_election_not_drf
#print_trust_assumptions wrong_wait_not_can_complete

end
end VeriTile.Bench.MoeReduceRS.RingConsumerNegative
