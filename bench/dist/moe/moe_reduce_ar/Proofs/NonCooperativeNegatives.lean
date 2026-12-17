import bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeModel
import bench.dist.moe.moe_reduce_ar.Proofs.Reference

/-! # Load-Bearing Must-Fail Negative Controls for D5 Non-Cooperative Model (`#1517` Part 8)

Four parametric (`2 ≤ P ≤ 2^31`) must-fail negative controls on `nonCoopLaunch` sitting beside
`NonCooperativeModel.lean`:

1. **`plain_poll_not_drf`**: reverting `pollMode` from `.atomic .gpu .acquire` to W1's `.plain`
   on the exact same `ValidNonCoopInit` causes a signed `DataRace` on `grid_barrier_ptr[0]`
   (`¬ DRF`, `¬ ImplementsAll`).
2. **`no_pre_barrier_not_drf`**: omitting the pre-publish non-cooperative barrier
   (`withPreBarrier := Bool.false`) on the exact same `ValidNonCoopInit` causes a signed `DataRace`
   on `symm_reduce_buffer[1]` (`¬ DRF`, `¬ ImplementsAll`).
3. **`relaxed_poll_not_drf`**: weakening `pollMode` from `.atomic .gpu .acquire` to
   `.atomic .gpu .relaxed` on the exact same `ValidNonCoopInit` keeps `grid_barrier_ptr` atomic
   yet breaks `DRF` on `symm_reduce_buffer[1]` (`¬ DRF`, `¬ ImplementsAll`), proving `.acquire`
   on the barrier poll is strictly load-bearing.
4. **`corrupted_barrier_init_not_drf`**: starting the exact positive `nonCoopAtomicLaunch` with
   a non-cleared `grid_barrier_ptr[0] = 2^31 - 1` (instead of `0`) causes premature Barrier-1
   exit by CTA `(0, 0)` and a signed `DataRace` on `symm_reduce_buffer[1]` (`¬ DRF`,
   `¬ ImplementsAll`), proving host zero-initialization of `grid_barrier_ptr` is load-bearing. -/

namespace VeriTile.Bench.MoeReduceAR.NonCooperative

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist (w4HighBit w4Polling)
open scoped BigOperators
open private writeLocalCell_cell viewName_address_reduce viewName_address_out
  program_cons start_cons isDirectEventM not_inFlight_of_directM agent_within_refl
  from bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeModel

/-! ### Shared execution & HB-exclusion helpers for `nonCoopLaunch` -/

private theorem run_append {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites}
    {a b c : Config NonCoopPC} {l1 l2 : Schedule}
    (h1 : Run (nonCoopLaunch P cfg inp w) a l1 b)
    (h2 : Run (nonCoopLaunch P cfg inp w) b l2 c) :
    Run (nonCoopLaunch P cfg inp w) a (l1 ++ l2) c := by
  induction h1 with
  | nil => exact h2
  | cons st _ ih => exact Run.cons st (ih h2)

private theorem trace_directM_append {h : History} {x : Occurrence}
    (hdir : ∀ ae ∈ h.filterMap Occurrence.event?, isDirectEventM ae.2 = Bool.true)
    (hx : ∀ ae ∈ x.event?, isDirectEventM ae.2 = Bool.true) :
    ∀ ae ∈ (h ++ [x]).filterMap Occurrence.event?, isDirectEventM ae.2 = Bool.true := by
  intro ae hae
  rw [List.filterMap_append] at hae
  rcases List.mem_append.mp hae with h1 | h2
  · exact hdir ae h1
  · simp only [List.filterMap_cons, List.filterMap_nil] at h2
    cases he : x.event? with
    | none => simp [he] at h2
    | some e =>
      simp only [he, List.mem_singleton] at h2
      subst h2
      exact hx ae he

private noncomputable abbrev skipCfg {P : Nat} (cfg : NonCoopCfg) (inp : NonCoopInputs P)
    (s : Config NonCoopPC) (r : Fin 2) (p : Fin P) (pc : NonCoopPC) : Config NonCoopPC :=
  { s with
    history := s.history ++ [.segment (consCta r p) ∅ ∅]
    pc := Function.update s.pc (consCta r p)
      (((nonCoopProgram cfg inp r p).next pc s.mem).cursor) }

private noncomputable abbrev localReduceCfg {P : Nat} (cfg : NonCoopCfg) (inp : NonCoopInputs P)
    (s : Config NonCoopPC) (r : Fin 2) (p : Fin P) : Config NonCoopPC :=
  { s with
    mem := writeLocalCell s.mem (consCta r p) "symm_reduce_buffer" p.val
      (MemCell.real (inp r 0 p + inp r 1 p))
    history := s.history ++ [.segment (consCta r p) ∅ {reduceCell r.val p.val}]
    pc := Function.update s.pc (consCta r p)
      (((nonCoopProgram cfg inp r p).next .localReduce s.mem).cursor) }

private noncomputable abbrev allreduceCfg {P : Nat} (s : Config NonCoopPC) (r : Fin 2) (p : Fin P) : Config NonCoopPC :=
  { s with
    mem := writeLocalCell s.mem (consCta r p) "symm_output_buffer" p.val
      (MemCell.real (readReal (s.mem.cell (reduceCell 0 p.val)) +
        readReal (s.mem.cell (reduceCell 1 p.val))))
    history := s.history ++ [.segment (consCta r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val}]
    pc := Function.update s.pc (consCta r p) none }

private abbrev fireCfg {P : Nat} (s : Config NonCoopPC) (r : Fin 2) (p : Fin P)
    (mem' : DistState) (x : Emission) (nextPc : NonCoopPC) : Config NonCoopPC :=
  { mem := mem'
    history := s.history ++ [.issued (consCta r p) x]
    pending := []
    pc := Function.update s.pc (consCta r p) (some (.ready nextPc)) }

private theorem step_skip {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites}
    {s : Config NonCoopPC} {r : Fin 2} {p : Fin P} {pc : NonCoopPC}
    (hpc : s.pc (consCta r p) = some (.ready pc))
    (hnot1 : pc ≠ .localReduce) (hnot2 : pc ≠ .allreduce) :
    step (nonCoopLaunch P cfg inp w) s (.agent (consCta r p)) (skipCfg cfg inp s r p pc) := by
  have hseg : ((nonCoopLaunch P cfg inp w).program (consCta r p)).segment pc = skipSeg (consCta r p) := by
    rw [program_cons]; cases pc <;> first | rfl | exact absurd rfl hnot1 | exact absurd rfl hnot2
  have h1 := step.segment (l := nonCoopLaunch P cfg inp w) (s := s) (a := consCta r p) (pc := pc)
    hpc rfl (by rw [hseg]; rfl) (by intro q hq; rw [hseg] at hq; simp [skipSeg] at hq)
    (by rw [hseg]; rfl)
  rw [hseg] at h1
  simpa only [skipSeg, program_cons] using h1

private theorem step_localReduce {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites}
    {s : Config NonCoopPC} {r : Fin 2} {p : Fin P}
    (hpc : s.pc (consCta r p) = some (.ready .localReduce))
    (hdir : ∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true) :
    step (nonCoopLaunch P cfg inp w) s (.agent (consCta r p)) (localReduceCfg cfg inp s r p) := by
  have h1 := step.segment (l := nonCoopLaunch P cfg inp w) (s := s) (a := consCta r p) (pc := .localReduce)
    hpc rfl (by rw [program_cons]; rfl)
    (by
      intro q hq
      rw [program_cons] at hq; simp [nonCoopProgram, localReduceSeg] at hq; subst hq
      exact ⟨by simp [nonCoopLaunch, AccessibleAt, Accessible, consCta, reduceCell, isSymm],
        not_inFlight_of_directM hdir _⟩)
    (by rw [program_cons]; rfl)
  simpa only [program_cons, nonCoopProgram, localReduceSeg] using h1

private theorem step_allreduce {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites}
    {s : Config NonCoopPC} {r : Fin 2} {p : Fin P}
    (hpc : s.pc (consCta r p) = some (.ready .allreduce))
    (hdir : ∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true) :
    step (nonCoopLaunch P cfg inp w) s (.agent (consCta r p)) (allreduceCfg s r p) := by
  have h1 := step.segment (l := nonCoopLaunch P cfg inp w) (s := s) (a := consCta r p) (pc := .allreduce)
    hpc rfl (by rw [program_cons]; rfl)
    (by
      intro q hq
      rw [program_cons] at hq; simp [nonCoopProgram, allreduceSeg] at hq
      rcases hq with hq | hq | hq <;> subst hq <;>
        exact ⟨by simp [nonCoopLaunch, AccessibleAt, Accessible, consCta, reduceCell, outCell, isSymm],
          not_inFlight_of_directM hdir _⟩)
    (by rw [program_cons]; rfl)
  simpa only [program_cons, nonCoopProgram, allreduceSeg, Next.cursor] using h1

private theorem step_fire {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites}
    {s : Config NonCoopPC} {r : Fin 2} {p : Fin P}
    {x : Emission} {k : List (Option MemCell) → NonCoopPC}
    {mem' : DistState} {val : Option MemCell}
    (hpc : s.pc (consCta r p) = some (.waiting x [] k))
    (hact : x.actor = consCta r p)
    (hacc : x.event.AccessibleBy isSymm (consCta r p))
    (hdir : ∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true)
    (hpend : s.pending = [])
    (hfire : Fire (nonCoopLaunch P cfg inp w) s.toMachine x mem' [] val) :
    step (nonCoopLaunch P cfg inp w) s (.agent (consCta r p)) (fireCfg s r p mem' x (k [val])) := by
  have hord : ¬ PendingFence s.toMachine x := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpend] at ho
  have hfg : FireGroup (nonCoopLaunch P cfg inp w) (consCta r p) s.toMachine [x]
      ⟨mem', s.history ++ [.issued (consCta r p) x], []⟩ [val] :=
    FireGroup.cons (by simpa [hact, nonCoopLaunch] using hacc)
      (fun _ q _ _ => not_inFlight_of_directM hdir q) hord hfire (FireGroup.nil _)
  exact step.fire hpc (by intro y hy; simp at hy; subst hy; rw [hact]; exact agent_within_refl _) hfg

private theorem acc_waitGemm {P : Nat} (r : Fin 2) (p : Fin P) :
    (emWaitGemm r p).event.AccessibleBy isSymm (consCta r p) := by
  intro _ q _ hq; simp [emWaitGemm, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
  simp [AccessibleAt, Accessible, consCta, gemmDoneCell, Agent.rankOf]

private theorem acc_barArrive {P : Nat} (r : Fin 2) (p : Fin P) :
    (emBarArrive r p).event.AccessibleBy isSymm (consCta r p) := by
  intro _ q _ hq; simp [emBarArrive, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
  simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]

private theorem acc_barPoll {P : Nat} (cfg : NonCoopCfg) (r : Fin 2) (p : Fin P) :
    (emBarPoll cfg r p).event.AccessibleBy isSymm (consCta r p) := by
  intro _ q _ hq; simp [emBarPoll, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
  simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]

private theorem acc_pubTopk {P : Nat} (r : Fin 2) (p : Fin P) :
    (emPubTopk r p).event.AccessibleBy isSymm (consCta r p) := by
  intro _ q _ hq; simp [emPubTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
  simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]

private theorem acc_pollTopk {P : Nat} (r peer : Fin 2) (p : Fin P) :
    (emPollTopk r peer p).event.AccessibleBy isSymm (consCta r p) := by
  intro _ q _ hq; simp [emPollTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
  simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]

private theorem list_sum_finRange_w4Addend {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit) :
    ((List.finRange P).map (fun q : Fin P => w4AddendVal P q.val)).sum = w4HighBit := by
  have h1 : ((List.finRange P).map (fun q : Fin P => w4AddendVal P q.val)).sum =
      ∑ q : Fin P, w4AddendVal P q.val := by
    rw [Fin.sum_univ_def]
  rw [h1]
  exact sum_w4AddendVal hP hPmax

/-- Advance one CTA `(r, p)` from `.ready .waitGemm` through `waitGemm`, `localReduce`, and
`bar1Arrive` (`cfg.withPreBarrier = Bool.true`). -/
private theorem run_cta_to_bar1Poll {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P}
    {w : CellWrites} (hpre : cfg.withPreBarrier = Bool.true)
    {s : Config NonCoopPC} {r : Fin 2} {p : Fin P} {gval : Nat}
    (hpend : s.pending = [])
    (hdir : ∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true)
    (hpc : s.pc (consCta r p) = some (.ready .waitGemm))
    (hgemm : s.mem.cell (gemmDoneCell r.val) = .of .nat 1)
    (hgrid : s.mem.cell (gridWord r.val) = .of .nat gval) :
    ∃ sched u,
      Run (nonCoopLaunch P cfg inp w) s sched u ∧
      u.pending = [] ∧
      (∀ ae ∈ u.trace, isDirectEventM ae.2 = Bool.true) ∧
      u.pc (consCta r p) = some (.ready (.bar1Poll gval)) ∧
      (∀ a, a ≠ consCta r p → u.pc a = s.pc a) ∧
      u.mem.cell (gridWord r.val) = .of .nat (gval + w4AddendVal P p.val) ∧
      (∀ q, q ≠ reduceCell r.val p.val → q ≠ gridWord r.val → u.mem.cell q = s.mem.cell q) ∧
      u.history = s.history ++
        [.segment (consCta r p) ∅ ∅,
         .issued (consCta r p) (emWaitGemm r p),
         .segment (consCta r p) ∅ {reduceCell r.val p.val},
         .issued (consCta r p) (emBarArrive r p)] := by
  let L := nonCoopLaunch P cfg inp w
  let s1 := skipCfg cfg inp s r p .waitGemm
  have hst1 : step L s (.agent (consCta r p)) s1 := step_skip hpc (by intro h; cases h) (by intro h; cases h)
  have hdir1 : ∀ ae ∈ s1.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir (by simp [Occurrence.event?])
  have hf2 : Fire L s1.toMachine (emWaitGemm r p) s1.mem [] (some (.of .nat 1)) := by
    have := Fire.wait (l := L) (s := s1.toMachine) (consCta r p) (.word (gemmDoneCell r.val))
      .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, s1, hgemm]) rfl
    simpa [s1, hpend, emWaitGemm] using this
  let s2 := fireCfg s1 r p s1.mem (emWaitGemm r p) .localReduce
  have hst2 : step L s1 (.agent (consCta r p)) s2 := step_fire (k := fun _ => .localReduce)
    (by simp [s1, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_waitGemm r p)
    hdir1 hpend hf2
  have hdir2 : ∀ ae ∈ s2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir1 (by simp [Occurrence.event?, emWaitGemm, isDirectEventM])
  let s3 := localReduceCfg cfg inp s2 r p
  have hst3 : step L s2 (.agent (consCta r p)) s3 :=
    step_localReduce (by simp [s2, Function.update_self]) hdir2
  have hdir3 : ∀ ae ∈ s3.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir2 (by simp [Occurrence.event?])
  have hcell3 : ∀ q, s3.mem.cell q =
      if q = reduceCell r.val p.val then MemCell.real (inp r 0 p + inp r 1 p) else s.mem.cell q :=
    fun q => writeLocalCell_cell s.mem ⟨r.val, [p.val]⟩ "symm_reduce_buffer" p.val _
      (viewName_address_reduce r.val p.val p.val) q
  have hgrid3 : s3.mem.cell (gridWord r.val) = .of .nat gval := by
    rw [hcell3, if_neg (by simp [gridWord, reduceCell])]; exact hgrid
  have hf4 : Fire L s3.toMachine (emBarArrive r p)
      (w.put s3.mem (gridWord r.val) (.of .nat (gval + w4AddendVal P p.val))) [] (some (.of .nat gval)) := by
    have := Fire.update (l := L) (s := s3.toMachine) (consCta r p) (gridWord r.val)
      (.atomic .gpu .release) (addNatCell (w4AddendVal P p.val))
    rw [hgrid3, addNatCell_nat] at this
    simpa [emBarArrive, L, nonCoopLaunch] using this
  let s4 := fireCfg s3 r p (w.put s3.mem (gridWord r.val) (.of .nat (gval + w4AddendVal P p.val)))
    (emBarArrive r p) (.bar1Poll gval)
  have hst4 : step L s3 (.agent (consCta r p)) s4 := step_fire (k := fun res => .bar1Poll (readNatRes res))
    (by simp [s3, Function.update_self, nonCoopProgram, hpre, Next.cursor]) rfl (acc_barArrive r p)
    hdir3 rfl hf4
  have hdir4 : ∀ ae ∈ s4.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir3 (by simp [Occurrence.event?, emBarArrive, isDirectEventM])
  refine ⟨_, s4, Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.cons hst4 (Run.nil _)))),
    rfl, hdir4, by simp [s4, Function.update_self], ?_, ?_, ?_, ?_⟩
  · intro a hne; simp [s4, s3, s2, s1, Function.update_of_ne hne]
  · simp [s4, w.read_same]
  · intro q hne1 hne2; simp only [s4, w.read_other _ _ _ _ hne2, hcell3, hne1, ↓reduceIte]
  · simp [s4, s3, s2, s1, List.append_assoc]

/-- Advance a list of distinct CTAs on rank `r` from `.ready .waitGemm` through `bar1Arrive`. -/
private theorem run_list_to_bar1Poll {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites} (hpre : cfg.withPreBarrier = Bool.true)
    (r : Fin 2) (ps : List (Fin P)) (hnd : ps.Nodup) :
    ∀ {s : Config NonCoopPC} {gval : Nat},
      s.pending = [] →
      (∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true) →
      (∀ p ∈ ps, s.pc (consCta r p) = some (.ready .waitGemm)) →
      s.mem.cell (gemmDoneCell r.val) = .of .nat 1 →
      s.mem.cell (gridWord r.val) = .of .nat gval →
      ∃ sched u,
        Run (nonCoopLaunch P cfg inp w) s sched u ∧
        u.pending = [] ∧
        (∀ ae ∈ u.trace, isDirectEventM ae.2 = Bool.true) ∧
        (∀ p ∈ ps, ∃ old, u.pc (consCta r p) = some (.ready (.bar1Poll old)) ∧
          gval ≤ old ∧ old < gval + (ps.map (fun q => w4AddendVal P q.val)).sum) ∧
        (∀ a, (∀ p ∈ ps, a ≠ consCta r p) → u.pc a = s.pc a) ∧
        u.mem.cell (gridWord r.val) = .of .nat (gval + (ps.map (fun q => w4AddendVal P q.val)).sum) ∧
        (∀ q, (∀ p ∈ ps, q ≠ reduceCell r.val p.val) → q ≠ gridWord r.val → u.mem.cell q = s.mem.cell q) ∧
        (∃ tail, u.history = s.history ++ tail ∧
          ∀ x ∈ tail, ∃ p ∈ ps, x.program? = some (consCta r p) ∧
            (∀ ae ∈ x.event?, ae.2 = (emWaitGemm r p).event ∨ ae.2 = (emBarArrive r p).event)) := by
  induction ps with
  | nil =>
    intro s gval hp hd _ _ hgr
    exact ⟨[], s, Run.nil _, hp, hd, by simp, fun _ _ => rfl, by simp [hgr], fun _ _ _ => rfl,
      ⟨[], by simp, by simp⟩⟩
  | cons p rest ih =>
    intro s gval hp hd hpc hgm hgr
    obtain ⟨hnotmem, hnd_rest⟩ := List.nodup_cons.mp hnd
    have hpos : 1 ≤ w4AddendVal P p.val := w4AddendVal_pos hP hPmax
    obtain ⟨sc1, u1, hr1, hp1, hd1, hpc1, hpc1_o, hgr1, hcell1, hhist1⟩ :=
      run_cta_to_bar1Poll hpre hp hd (hpc p List.mem_cons_self) hgm hgr
    have hpc_rest : ∀ q ∈ rest, u1.pc (consCta r q) = some (.ready .waitGemm) := by
      intro q hq
      have hne : consCta r q ≠ consCta r p := fun h => hnotmem ((consCta_inj h).2 ▸ hq)
      rw [hpc1_o _ hne]; exact hpc q (List.mem_cons_of_mem _ hq)
    have hgm1 : u1.mem.cell (gemmDoneCell r.val) = .of .nat 1 := by
      rw [hcell1 _ (by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord]), hgm]
    obtain ⟨sc2, u2, hr2, hp2, hd2, hpc2, hpc2_o, hgr2, hcell2, tail2, hhist2, htail2⟩ :=
      ih hnd_rest hp1 hd1 hpc_rest hgm1 hgr1
    refine ⟨sc1 ++ sc2, u2, run_append hr1 hr2, hp2, hd2, ?_, ?_, ?_, ?_, ?_⟩
    · intro q hq
      rcases List.mem_cons.mp hq with rfl | hq
      · have hne : ∀ q' ∈ rest, consCta r q ≠ consCta r q' := fun q' hq' h =>
          hnotmem ((consCta_inj h).2.symm ▸ hq')
        rw [hpc2_o _ hne, hpc1]
        exact ⟨gval, rfl, Nat.le_refl _, by simp; omega⟩
      · obtain ⟨old, hqpc, hlo, hhi⟩ := hpc2 q hq
        exact ⟨old, hqpc, by omega, by simp; omega⟩
    · intro a hne
      rw [hpc2_o a (fun q hq => hne q (List.mem_cons_of_mem _ hq)),
          hpc1_o a (hne p List.mem_cons_self)]
    · rw [hgr2]; simp [Nat.add_assoc]
    · intro q hne1 hne2
      rw [hcell2 q (fun q' hq' => hne1 q' (List.mem_cons_of_mem _ hq')) hne2,
          hcell1 q (hne1 p List.mem_cons_self) hne2]
    · refine ⟨[.segment (consCta r p) ∅ ∅, .issued (consCta r p) (emWaitGemm r p),
               .segment (consCta r p) ∅ {reduceCell r.val p.val}, .issued (consCta r p) (emBarArrive r p)] ++ tail2,
        by rw [hhist2, hhist1, List.append_assoc], ?_⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl
        · exact ⟨p, List.mem_cons_self, rfl, fun _ hae => by simp [Occurrence.event?] at hae⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun ae hae => by simp [Occurrence.event?] at hae; subst hae; exact Or.inl rfl⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun _ hae => by simp [Occurrence.event?] at hae⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun ae hae => by simp [Occurrence.event?] at hae; subst hae; exact Or.inr rfl⟩
      · obtain ⟨q, hq, hpr, hev⟩ := htail2 x hx
        exact ⟨q, List.mem_cons_of_mem _ hq, hpr, hev⟩

/-- Advance one CTA `(r, p)` from `.ready (.bar1Poll old)` through `bar1Poll` (when bit 31 flipped)
and `bar2Arrive` (for `p ≠ 0`). -/
private theorem run_worker_bar1Poll_to_bar2Poll {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P}
    {w : CellWrites} {s : Config NonCoopPC} {r : Fin 2} {p : Fin P} {old gval : Nat}
    (hpne : p.val ≠ 0) (hflip : w4Polling old gval = Bool.false)
    (hpend : s.pending = [])
    (hdir : ∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true)
    (hpc : s.pc (consCta r p) = some (.ready (.bar1Poll old)))
    (hgrid : s.mem.cell (gridWord r.val) = .of .nat gval) :
    ∃ sched u,
      Run (nonCoopLaunch P cfg inp w) s sched u ∧
      u.pending = [] ∧
      (∀ ae ∈ u.trace, isDirectEventM ae.2 = Bool.true) ∧
      u.pc (consCta r p) = some (.ready (.bar2Poll gval)) ∧
      (∀ a, a ≠ consCta r p → u.pc a = s.pc a) ∧
      u.mem.cell (gridWord r.val) = .of .nat (gval + w4AddendVal P p.val) ∧
      (∀ q, q ≠ gridWord r.val → u.mem.cell q = s.mem.cell q) ∧
      u.history = s.history ++
        [.segment (consCta r p) ∅ ∅,
         .issued (consCta r p) (emBarPoll cfg r p),
         .segment (consCta r p) ∅ ∅,
         .issued (consCta r p) (emBarArrive r p)] := by
  let L := nonCoopLaunch P cfg inp w
  let s1 := skipCfg cfg inp s r p (.bar1Poll old)
  have hst1 : step L s (.agent (consCta r p)) s1 := step_skip hpc (by intro h; cases h) (by intro h; cases h)
  have hdir1 : ∀ ae ∈ s1.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir (by simp [Occurrence.event?])
  have hf2 : Fire L s1.toMachine (emBarPoll cfg r p) s1.mem [] (some (.of .nat gval)) := by
    have := Fire.load (l := L) (s := s1.toMachine) (consCta r p) (gridWord r.val) cfg.pollMode
    simpa [s1, hpend, hgrid, emBarPoll] using this
  let kPoll1 : List (Option MemCell) → NonCoopPC := fun res =>
    if w4Polling old (readNatRes res) then .bar1Poll old
    else if p.val = 0 then .pubTopk else .bar2Arrive
  let s2 := fireCfg s1 r p s1.mem (emBarPoll cfg r p) (kPoll1 [some (.of .nat gval)])
  have hst2 : step L s1 (.agent (consCta r p)) s2 := step_fire (k := kPoll1)
    (by simp [s1, Function.update_self, nonCoopProgram, Next.cursor, kPoll1]) rfl (acc_barPoll cfg r p)
    hdir1 hpend hf2
  have hdir2 : ∀ ae ∈ s2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir1 (by simp [Occurrence.event?, emBarPoll, isDirectEventM])
  have hpc2 : s2.pc (consCta r p) = some (.ready .bar2Arrive) := by
    simp [s2, kPoll1, Function.update_self, hflip, hpne]
  let s3 := skipCfg cfg inp s2 r p .bar2Arrive
  have hst3 : step L s2 (.agent (consCta r p)) s3 := step_skip hpc2 (by intro h; cases h) (by intro h; cases h)
  have hdir3 : ∀ ae ∈ s3.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir2 (by simp [Occurrence.event?])
  have hf4 : Fire L s3.toMachine (emBarArrive r p)
      (w.put s3.mem (gridWord r.val) (.of .nat (gval + w4AddendVal P p.val))) [] (some (.of .nat gval)) := by
    have := Fire.update (l := L) (s := s3.toMachine) (consCta r p) (gridWord r.val)
      (.atomic .gpu .release) (addNatCell (w4AddendVal P p.val))
    simpa [s3, s2, s1, hgrid, addNatCell_nat, emBarArrive, L, nonCoopLaunch] using this
  let s4 := fireCfg s3 r p (w.put s3.mem (gridWord r.val) (.of .nat (gval + w4AddendVal P p.val)))
    (emBarArrive r p) (.bar2Poll gval)
  have hst4 : step L s3 (.agent (consCta r p)) s4 := step_fire (k := fun res => .bar2Poll (readNatRes res))
    (by simp [s3, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_barArrive r p)
    hdir3 rfl hf4
  have hdir4 : ∀ ae ∈ s4.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir3 (by simp [Occurrence.event?, emBarArrive, isDirectEventM])
  refine ⟨_, s4, Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.cons hst4 (Run.nil _)))),
    rfl, hdir4, by simp [s4, Function.update_self], ?_, ?_, ?_, ?_⟩
  · intro a hne; simp [s4, s3, s2, s1, Function.update_of_ne hne]
  · simp [s4, w.read_same]
  · intro q hne; simp [s4, s3, s2, s1, w.read_other _ _ _ _ hne]
  · simp [s4, s3, s2, s1, List.append_assoc]

/-- Advance a list of distinct worker CTAs (`p.val ≠ 0`) on rank `r` from `bar1Poll old` (with
`old < w4HighBit`) through `bar2Arrive`, starting from `gval ≥ w4HighBit` with
`gval + sum(rest) ≤ 2 * w4HighBit`. -/
private theorem run_workers_to_bar2Poll {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites}
    (r : Fin 2) (ps : List (Fin P)) (hnd : ps.Nodup) (hworkers : ∀ p ∈ ps, p.val ≠ 0) :
    ∀ {s : Config NonCoopPC} {gval : Nat},
      w4HighBit ≤ gval →
      gval + (ps.map (fun q => w4AddendVal P q.val)).sum ≤ 2 * w4HighBit →
      s.pending = [] →
      (∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true) →
      (∀ p ∈ ps, ∃ old < w4HighBit, s.pc (consCta r p) = some (.ready (.bar1Poll old))) →
      s.mem.cell (gridWord r.val) = .of .nat gval →
      ∃ sched u,
        Run (nonCoopLaunch P cfg inp w) s sched u ∧
        u.pending = [] ∧
        (∀ ae ∈ u.trace, isDirectEventM ae.2 = Bool.true) ∧
        (∀ p ∈ ps, ∃ old, u.pc (consCta r p) = some (.ready (.bar2Poll old)) ∧
          gval ≤ old ∧ old < gval + (ps.map (fun q => w4AddendVal P q.val)).sum) ∧
        (∀ a, (∀ p ∈ ps, a ≠ consCta r p) → u.pc a = s.pc a) ∧
        u.mem.cell (gridWord r.val) = .of .nat (gval + (ps.map (fun q => w4AddendVal P q.val)).sum) ∧
        (∀ q, q ≠ gridWord r.val → u.mem.cell q = s.mem.cell q) ∧
        (∃ tail, u.history = s.history ++ tail ∧
          ∀ x ∈ tail, ∃ p ∈ ps, x.program? = some (consCta r p) ∧
            (∀ ae ∈ x.event?, ae.2 = (emBarPoll cfg r p).event ∨ ae.2 = (emBarArrive r p).event)) := by
  induction ps with
  | nil =>
    intro s gval _ _ hp hd _ hgr
    exact ⟨[], s, Run.nil _, hp, hd, by simp, fun _ _ => rfl, by simp [hgr], fun _ _ => rfl,
      ⟨[], by simp, by simp⟩⟩
  | cons p rest ih =>
    intro s gval hlo hhi hp hd hpc hgr
    obtain ⟨hnotmem, hnd_rest⟩ := List.nodup_cons.mp hnd
    have hpos : 1 ≤ w4AddendVal P p.val := w4AddendVal_pos hP hPmax
    have hlt2 : gval < 2 * w4HighBit := by simp at hhi; omega
    obtain ⟨oldp, holdp, hpcp⟩ := hpc p List.mem_cons_self
    have hflip : w4Polling oldp gval = Bool.false := w4Polling_barrier1_done holdp hlo hlt2
    obtain ⟨sc1, u1, hr1, hp1, hd1, hpc1, hpc1_o, hgr1, hcell1, hhist1⟩ :=
      run_worker_bar1Poll_to_bar2Poll (hworkers p List.mem_cons_self) hflip hp hd hpcp hgr
    have hpc_rest : ∀ q ∈ rest, ∃ old < w4HighBit, u1.pc (consCta r q) = some (.ready (.bar1Poll old)) := by
      intro q hq
      obtain ⟨oldq, holdq, hpcq⟩ := hpc q (List.mem_cons_of_mem _ hq)
      have hne : consCta r q ≠ consCta r p := fun h => hnotmem ((consCta_inj h).2 ▸ hq)
      exact ⟨oldq, holdq, by rw [hpc1_o _ hne]; exact hpcq⟩
    obtain ⟨sc2, u2, hr2, hp2, hd2, hpc2, hpc2_o, hgr2, hcell2, tail2, hhist2, htail2⟩ :=
      ih hnd_rest (fun q hq => hworkers q (List.mem_cons_of_mem _ hq))
        (by omega) (by simp at hhi ⊢; omega) hp1 hd1 hpc_rest hgr1
    refine ⟨sc1 ++ sc2, u2, run_append hr1 hr2, hp2, hd2, ?_, ?_, ?_, ?_, ?_⟩
    · intro q hq
      rcases List.mem_cons.mp hq with rfl | hq
      · have hne : ∀ q' ∈ rest, consCta r q ≠ consCta r q' := fun q' hq' h =>
          hnotmem ((consCta_inj h).2.symm ▸ hq')
        rw [hpc2_o _ hne, hpc1]
        exact ⟨gval, rfl, Nat.le_refl _, by simp; omega⟩
      · obtain ⟨old, hqpc, hlo', hhi'⟩ := hpc2 q hq
        exact ⟨old, hqpc, by omega, by simp; omega⟩
    · intro a hne
      rw [hpc2_o a (fun q hq => hne q (List.mem_cons_of_mem _ hq)),
          hpc1_o a (hne p List.mem_cons_self)]
    · rw [hgr2]; simp [Nat.add_assoc]
    · intro q hne; rw [hcell2 q hne, hcell1 q hne]
    · refine ⟨[.segment (consCta r p) ∅ ∅, .issued (consCta r p) (emBarPoll cfg r p),
               .segment (consCta r p) ∅ ∅, .issued (consCta r p) (emBarArrive r p)] ++ tail2,
        by rw [hhist2, hhist1, List.append_assoc], ?_⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl
        · exact ⟨p, List.mem_cons_self, rfl, fun _ hae => by simp [Occurrence.event?] at hae⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun ae hae => by simp [Occurrence.event?] at hae; subst hae; exact Or.inl rfl⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun _ hae => by simp [Occurrence.event?] at hae⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun ae hae => by simp [Occurrence.event?] at hae; subst hae; exact Or.inr rfl⟩
      · obtain ⟨q, hq, hpr, hev⟩ := htail2 x hx
        exact ⟨q, List.mem_cons_of_mem _ hq, hpr, hev⟩

/-- Run ALL CTAs on rank `1` completely from initial `.ready .waitGemm` (assuming `topkDoneCell 0 = 1`,
`gemmDoneCell 1 = 1`, `gridWord 1 = 0`, `cfg.withPreBarrier = Bool.true`) through Barrier 1, `pubTopk`,
`pollTopk 0`, `pollTopk 1`, Barrier 2, and CTA `(1, 1)`'s `allreduce` (reading `reduceCell 0 1`!),
without touching any rank-`0` CTA! -/
private theorem run_rank1_to_allreduce1 {P : Nat} (hP : 2 ≤ P) (hPmax : P ≤ w4HighBit)
    {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites} (hpre : cfg.withPreBarrier = Bool.true)
    {s : Config NonCoopPC}
    (hpend : s.pending = [])
    (hdir : ∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true)
    (hpc1 : ∀ p : Fin P, s.pc (consCta 1 p) = some (.ready .waitGemm))
    (hgemm1 : s.mem.cell (gemmDoneCell 1) = .of .nat 1)
    (htopk0 : s.mem.cell (topkDoneCell 0) = .of .nat 1)
    (hgrid1 : s.mem.cell (gridWord 1) = .of .nat 0) :
    let p1 : Fin P := ⟨1, by omega⟩
    ∃ sched u,
      Run (nonCoopLaunch P cfg inp w) s sched u ∧
      u.pending = [] ∧
      (∀ ae ∈ u.trace, isDirectEventM ae.2 = Bool.true) ∧
      (∀ a, a.rankOf = 0 → u.pc a = s.pc a) ∧
      u.mem.cell (gemmDoneCell 0) = s.mem.cell (gemmDoneCell 0) ∧
      (∃ tail, u.history = s.history ++ tail ∧
        tail.getLast? = some (.segment (consCta 1 p1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}) ∧
        ∀ x ∈ tail, (∃ p : Fin P, x.program? = some (consCta 1 p)) ∧
          (∀ ae ∈ x.event?, ae.2.releaseOf?.map Prod.fst ≠ some (.word (gemmDoneCell 0)) ∧
            ae.2.bump?.map Bump.counter ≠ some (.word (gemmDoneCell 0)) ∧
            (∀ c m', ae.2.acquireOf? = some (c, m') → c ≠ .word (gridWord 0)))) := by
  intro p1
  have hP1 : 1 ≤ P := by omega
  let p0 : Fin P := ⟨0, hP1⟩
  let L := nonCoopLaunch P cfg inp w
  -- 1. All CTAs on rank 1 arrive at Barrier 1 (`gridWord 1`: `0 -> 2^31`)
  obtain ⟨sc1, u1, hr1, hp1, hd1, hpc_b1, hpc1_o, hgr1, hcell1, tail1, hhist1, htail1⟩ :=
    run_list_to_bar1Poll hP1 hPmax hpre 1 (List.finRange P) (List.nodup_finRange P)
      hpend hdir (fun p _ => hpc1 p) hgemm1 hgrid1
  rw [list_sum_finRange_w4Addend hP1 hPmax, Nat.zero_add] at hgr1
  -- 2. CTA (1, 0) exits bar1Poll -> pubTopk -> pollTopk0 -> pollTopk1 -> bar2Arrive (`gridWord 1`: `2^31 -> 2^31 + nb0`)
  obtain ⟨old0, hpc1_0, _, hold0_lt⟩ := hpc_b1 p0 (List.mem_finRange p0)
  rw [list_sum_finRange_w4Addend hP1 hPmax, Nat.zero_add] at hold0_lt
  have hflip0 : w4Polling old0 w4HighBit = Bool.false :=
    w4Polling_barrier1_done hold0_lt (Nat.le_refl _) (by unfold w4HighBit; omega)
  let u2a := skipCfg cfg inp u1 1 p0 (.bar1Poll old0)
  have hst_p1 : step L u1 (.agent (consCta 1 p0)) u2a := step_skip hpc1_0 (by intro h; cases h) (by intro h; cases h)
  have hd2a : ∀ ae ∈ u2a.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1 (by simp [Occurrence.event?])
  have hf_p1 : Fire L u2a.toMachine (emBarPoll cfg 1 p0) u2a.mem [] (some (.of .nat w4HighBit)) := by
    have := Fire.load (l := L) (s := u2a.toMachine) (consCta 1 p0) (gridWord 1) cfg.pollMode
    simp only [Fin.val_one] at hgr1
    simpa [u2a, hp1, hgr1, emBarPoll] using this
  let kPoll1_0 : List (Option MemCell) → NonCoopPC := fun res =>
    if w4Polling old0 (readNatRes res) then .bar1Poll old0
    else if p0.val = 0 then .pubTopk else .bar2Arrive
  let u2b := fireCfg u2a 1 p0 u2a.mem (emBarPoll cfg 1 p0) (kPoll1_0 [some (.of .nat w4HighBit)])
  have hst_p2 : step L u2a (.agent (consCta 1 p0)) u2b := step_fire (k := kPoll1_0)
    (by simp [u2a, Function.update_self, nonCoopProgram, Next.cursor, kPoll1_0]) rfl (acc_barPoll cfg 1 p0)
    hd2a hp1 hf_p1
  have hd2b : ∀ ae ∈ u2b.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2a (by simp [Occurrence.event?, emBarPoll, isDirectEventM])
  have hpc2b : u2b.pc (consCta 1 p0) = some (.ready .pubTopk) := by
    simp [u2b, kPoll1_0, Function.update_self, hflip0, p0]
  let u2c := skipCfg cfg inp u2b 1 p0 .pubTopk
  have hst_pub1 : step L u2b (.agent (consCta 1 p0)) u2c := step_skip hpc2b (by intro h; cases h) (by intro h; cases h)
  have hd2c : ∀ ae ∈ u2c.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2b (by simp [Occurrence.event?])
  have hf_pub : Fire L u2c.toMachine (emPubTopk 1 p0) (w.put u2c.mem (topkDoneCell 1) (.of .nat 1)) [] none := by
    simpa [u2c, emPubTopk, L, nonCoopLaunch] using
      Fire.store (l := L) (s := u2c.toMachine) (consCta 1 p0) (topkDoneCell 1) (.atomic .sys .release) (.of .nat 1)
  let u2d := fireCfg u2c 1 p0 (w.put u2c.mem (topkDoneCell 1) (.of .nat 1)) (emPubTopk 1 p0) .pollTopk0
  have hst_pub2 : step L u2c (.agent (consCta 1 p0)) u2d := step_fire (k := fun _ => .pollTopk0)
    (by simp [u2c, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_pubTopk 1 p0)
    hd2c rfl hf_pub
  have hd2d : ∀ ae ∈ u2d.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2c (by simp [Occurrence.event?, emPubTopk, isDirectEventM])
  -- Poll topkDoneCell 0 (= 1)
  let u2e := skipCfg cfg inp u2d 1 p0 .pollTopk0
  have hst_pt0a : step L u2d (.agent (consCta 1 p0)) u2e :=
    step_skip (by simp [u2d, Function.update_self]) (by intro h; cases h) (by intro h; cases h)
  have hd2e : ∀ ae ∈ u2e.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2d (by simp [Occurrence.event?])
  have htk0_e : u2e.mem.cell (topkDoneCell 0) = .of .nat 1 := by
    change (w.put u2c.mem (topkDoneCell 1) (.of .nat 1)).cell (topkDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [topkDoneCell])]
    exact (hcell1 _ (fun _ _ => by simp [topkDoneCell, reduceCell]) (by simp [topkDoneCell, gridWord])).trans htopk0
  have hf_pt0 : Fire L u2e.toMachine (emPollTopk 1 0 p0) u2e.mem [] (some (.of .nat 1)) := by
    simpa [u2e, emPollTopk] using
      Fire.wait (l := L) (s := u2e.toMachine) (consCta 1 p0) (.word (topkDoneCell 0))
        .eq 1 (.atomic .sys .acquire) 1 (by simp [Machine.count?, htk0_e]) rfl
  let u2f := fireCfg u2e 1 p0 u2e.mem (emPollTopk 1 0 p0) .pollTopk1
  have hst_pt0b : step L u2e (.agent (consCta 1 p0)) u2f := step_fire (k := fun _ => .pollTopk1)
    (by simp [u2e, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_pollTopk 1 0 p0)
    hd2e rfl hf_pt0
  have hd2f : ∀ ae ∈ u2f.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2e (by simp [Occurrence.event?, emPollTopk, isDirectEventM])
  -- Poll topkDoneCell 1 (= 1)
  let u2g := skipCfg cfg inp u2f 1 p0 .pollTopk1
  have hst_pt1a : step L u2f (.agent (consCta 1 p0)) u2g :=
    step_skip (by simp [u2f, Function.update_self]) (by intro h; cases h) (by intro h; cases h)
  have hd2g : ∀ ae ∈ u2g.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2f (by simp [Occurrence.event?])
  have htk1_g : u2g.mem.cell (topkDoneCell 1) = .of .nat 1 := by
    change (w.put u2c.mem (topkDoneCell 1) (.of .nat 1)).cell (topkDoneCell 1) = _
    rw [w.read_same]
  have hf_pt1 : Fire L u2g.toMachine (emPollTopk 1 1 p0) u2g.mem [] (some (.of .nat 1)) := by
    simpa [u2g, emPollTopk] using
      Fire.wait (l := L) (s := u2g.toMachine) (consCta 1 p0) (.word (topkDoneCell 1))
        .eq 1 (.atomic .sys .acquire) 1 (by simp [Machine.count?, htk1_g]) rfl
  let u2h := fireCfg u2g 1 p0 u2g.mem (emPollTopk 1 1 p0) .bar2Arrive
  have hst_pt1b : step L u2g (.agent (consCta 1 p0)) u2h := step_fire (k := fun _ => .bar2Arrive)
    (by simp [u2g, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_pollTopk 1 1 p0)
    hd2g rfl hf_pt1
  have hd2h : ∀ ae ∈ u2h.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2g (by simp [Occurrence.event?, emPollTopk, isDirectEventM])
  -- CTA (1, 0) bar2Arrive (`gridWord 1`: `2^31 -> 2^31 + w4AddendVal P 0`)
  let u2i := skipCfg cfg inp u2h 1 p0 .bar2Arrive
  have hst_b2a : step L u2h (.agent (consCta 1 p0)) u2i :=
    step_skip (by simp [u2h, Function.update_self]) (by intro h; cases h) (by intro h; cases h)
  have hd2i : ∀ ae ∈ u2i.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2h (by simp [Occurrence.event?])
  have hgr_i : u2i.mem.cell (gridWord 1) = .of .nat w4HighBit := by
    change (w.put u2c.mem (topkDoneCell 1) (.of .nat 1)).cell (gridWord 1) = _
    rw [w.read_other _ _ _ _ (by simp [gridWord, topkDoneCell])]; exact hgr1
  have hf_b2a : Fire L u2i.toMachine (emBarArrive 1 p0)
      (w.put u2i.mem (gridWord 1) (.of .nat (w4HighBit + w4AddendVal P 0))) [] (some (.of .nat w4HighBit)) := by
    have := Fire.update (l := L) (s := u2i.toMachine) (consCta 1 p0) (gridWord 1)
      (.atomic .gpu .release) (addNatCell (w4AddendVal P 0))
    rw [hgr_i, addNatCell_nat] at this
    simpa [emBarArrive, p0, L, nonCoopLaunch] using this
  let u2 := fireCfg u2i 1 p0 (w.put u2i.mem (gridWord 1) (.of .nat (w4HighBit + w4AddendVal P 0)))
    (emBarArrive 1 p0) (.bar2Poll w4HighBit)
  have hst_b2b : step L u2i (.agent (consCta 1 p0)) u2 := step_fire (k := fun res => .bar2Poll (readNatRes res))
    (by simp [u2i, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_barArrive 1 p0)
    hd2i rfl hf_b2a
  have hd2 : ∀ ae ∈ u2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2i (by simp [Occurrence.event?, emBarArrive, isDirectEventM])
  have hr2 : Run L u1 _ u2 :=
    Run.cons hst_p1 (Run.cons hst_p2 (Run.cons hst_pub1 (Run.cons hst_pub2
      (Run.cons hst_pt0a (Run.cons hst_pt0b (Run.cons hst_pt1a (Run.cons hst_pt1b
        (Run.cons hst_b2a (Run.cons hst_b2b (Run.nil _))))))))))
  -- 3. All worker CTAs `p ∈ (List.finRange P).tail` (`p.val ≠ 0`) exit bar1Poll and fire bar2Arrive!
  let workers : List (Fin P) := (List.finRange P).erase p0
  have hnd_w : workers.Nodup := (List.nodup_finRange P).erase p0
  have hmem_w : ∀ q : Fin P, q ∈ workers ↔ q ≠ p0 := by
    intro q; exact ⟨fun h => ((List.nodup_finRange P).mem_erase_iff).mp h |>.1,
      fun h => ((List.nodup_finRange P).mem_erase_iff).mpr ⟨h, List.mem_finRange q⟩⟩
  have hwork_nz : ∀ q ∈ workers, q.val ≠ 0 := by
    intro q hq hv; exact ((hmem_w q).mp hq) (Fin.ext hv)
  have hsum_w : w4AddendVal P 0 + (workers.map (fun q => w4AddendVal P q.val)).sum = w4HighBit := by
    have hperm : (p0 :: workers).Perm (List.finRange P) :=
      (List.perm_cons_erase (List.mem_finRange p0)).symm
    have hsum_eq := (hperm.map (fun q : Fin P => w4AddendVal P q.val)).sum_eq
    simpa [List.map_cons, p0, list_sum_finRange_w4Addend hP1 hPmax] using hsum_eq
  have hpc2_w : ∀ q ∈ workers, ∃ old < w4HighBit, u2.pc (consCta 1 q) = some (.ready (.bar1Poll old)) := by
    intro q hq
    obtain ⟨old, hpcq, _, hold_lt⟩ := hpc_b1 q (List.mem_finRange q)
    rw [list_sum_finRange_w4Addend hP1 hPmax, Nat.zero_add] at hold_lt
    have hne : consCta 1 q ≠ consCta 1 p0 := fun h => ((hmem_w q).mp hq) (consCta_inj h).2
    refine ⟨old, hold_lt, ?_⟩
    simp [u2, u2i, u2h, u2g, u2f, u2e, u2d, u2c, u2b, u2a, Function.update_of_ne hne, hpcq]
  have hgr2 : u2.mem.cell (gridWord 1) = .of .nat (w4HighBit + w4AddendVal P 0) := by
    simp [u2, w.read_same]
  obtain ⟨sc3, u3, hr3, hp3, hd3, hpc3_w, hpc3_o, hgr3, hcell3, tail3, hhist3, htail3⟩ :=
    run_workers_to_bar2Poll hP1 hPmax 1 workers hnd_w hwork_nz
      (by omega) (by rw [Nat.add_assoc, hsum_w]; omega) rfl hd2 hpc2_w hgr2
  have hgr3_2 : u3.mem.cell (gridWord 1) = .of .nat (2 * w4HighBit) := by
    simp only [Fin.val_one] at hgr3; rw [hgr3, Nat.add_assoc, hsum_w, ← Nat.two_mul]
  -- 4. CTA (1, 1) exits bar2Poll and runs `allreduce` (reading `reduceCell 0 1`!)
  have hp1_mem : p1 ∈ workers := (hmem_w p1).mpr (by intro h; have := congrArg Fin.val h; simp [p1, p0] at this)
  obtain ⟨old1, hpc3_1, ho1_lo, ho1_hi⟩ := hpc3_w p1 hp1_mem
  have hflip1 : w4Polling old1 (2 * w4HighBit) = Bool.false :=
    w4Polling_barrier2_done (by omega) (by omega)
  let u4a := skipCfg cfg inp u3 1 p1 (.bar2Poll old1)
  have hst_b2p1 : step L u3 (.agent (consCta 1 p1)) u4a := step_skip hpc3_1 (by intro h; cases h) (by intro h; cases h)
  have hd4a : ∀ ae ∈ u4a.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd3 (by simp [Occurrence.event?])
  have hf_b2p1 : Fire L u4a.toMachine (emBarPoll cfg 1 p1) u4a.mem [] (some (.of .nat (2 * w4HighBit))) := by
    have := Fire.load (l := L) (s := u4a.toMachine) (consCta 1 p1) (gridWord 1) cfg.pollMode
    simpa [u4a, hp3, hgr3_2, emBarPoll] using this
  let kPoll2_1 : List (Option MemCell) → NonCoopPC := fun res =>
    if w4Polling old1 (readNatRes res) then .bar2Poll old1 else .allreduce
  let u4b := fireCfg u4a 1 p1 u4a.mem (emBarPoll cfg 1 p1) (kPoll2_1 [some (.of .nat (2 * w4HighBit))])
  have hst_b2p2 : step L u4a (.agent (consCta 1 p1)) u4b := step_fire (k := kPoll2_1)
    (by simp [u4a, Function.update_self, nonCoopProgram, Next.cursor, kPoll2_1]) rfl (acc_barPoll cfg 1 p1)
    hd4a hp3 hf_b2p1
  have hd4b : ∀ ae ∈ u4b.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd4a (by simp [Occurrence.event?, emBarPoll, isDirectEventM])
  have hpc4b : u4b.pc (consCta 1 p1) = some (.ready .allreduce) := by
    simp [u4b, kPoll2_1, Function.update_self, hflip1]
  let u4 := allreduceCfg u4b 1 p1
  have hst_ar : step L u4b (.agent (consCta 1 p1)) u4 := step_allreduce hpc4b hd4b
  have hd4 : ∀ ae ∈ u4.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd4b (by simp [Occurrence.event?])
  have hr4 : Run L u3 _ u4 := Run.cons hst_b2p1 (Run.cons hst_b2p2 (Run.cons hst_ar (Run.nil _)))
  refine ⟨_, u4, run_append hr1 (run_append hr2 (run_append hr3 hr4)), rfl, hd4, ?_, ?_, ?_⟩
  · intro a hr0
    have hne_any : ∀ p : Fin P, a ≠ consCta 1 p := fun p h => by subst h; simp [consCta, Agent.rankOf] at hr0
    simp only [u4, u4b, u4a, Function.update_of_ne (hne_any p1)]
    rw [hpc3_o a (fun q _ => hne_any q)]
    simp only [u2, u2i, u2h, u2g, u2f, u2e, u2d, u2c, u2b, u2a, Function.update_of_ne (hne_any p0)]
    exact hpc1_o a (fun q _ => hne_any q)
  · change (writeLocalCell u4b.mem (Agent.cta ⟨1, [1]⟩) "symm_output_buffer" 1 _).cell (gemmDoneCell 0) = _
    rw [writeLocalCell_cell _ ⟨1, [1]⟩ _ _ _ (viewName_address_out 1 1 1)]
    simp only [show gemmDoneCell 0 ≠ ⟨.global 1, "symm_output_buffer", 1⟩ by simp [gemmDoneCell], ↓reduceIte]
    change u3.mem.cell (gemmDoneCell 0) = _
    rw [hcell3 _ (by simp [gemmDoneCell, gridWord])]
    change (w.put u2i.mem (gridWord 1) _).cell (gemmDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, gridWord])]
    change (w.put u2c.mem (topkDoneCell 1) _).cell (gemmDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    exact hcell1 _ (fun _ _ => by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord])
  · let mid2 : List Occurrence :=
      [.segment (consCta 1 p0) ∅ ∅, .issued (consCta 1 p0) (emBarPoll cfg 1 p0),
       .segment (consCta 1 p0) ∅ ∅, .issued (consCta 1 p0) (emPubTopk 1 p0),
       .segment (consCta 1 p0) ∅ ∅, .issued (consCta 1 p0) (emPollTopk 1 0 p0),
       .segment (consCta 1 p0) ∅ ∅, .issued (consCta 1 p0) (emPollTopk 1 1 p0),
       .segment (consCta 1 p0) ∅ ∅, .issued (consCta 1 p0) (emBarArrive 1 p0)]
    let end4 : List Occurrence :=
      [.segment (consCta 1 p1) ∅ ∅, .issued (consCta 1 p1) (emBarPoll cfg 1 p1),
       .segment (consCta 1 p1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}]
    refine ⟨tail1 ++ mid2 ++ tail3 ++ end4, ?_, ?_, ?_⟩
    · simp only [u4, u4b, u4a, hhist3, u2, u2i, u2h, u2g, u2f, u2e, u2d, u2c, u2b, u2a,
        hhist1, mid2, end4, List.append_assoc]
      rfl
    · simp [end4]
    · intro x hx
      simp only [List.mem_append] at hx
      rcases hx with ((hx | hx) | hx) | hx
      · obtain ⟨p, _, hpr, hev⟩ := htail1 x hx
        refine ⟨⟨p, hpr⟩, fun ae hae => ?_⟩
        rcases hev ae hae with h | h <;> rw [h]
        · exact ⟨by simp [emWaitGemm, Event.releaseOf?], by simp [emWaitGemm, Event.bump?],
            fun c _ hc => by simp [emWaitGemm, Event.acquireOf?] at hc; rcases hc with ⟨rfl, _⟩; simp [gemmDoneCell, gridWord]⟩
        · exact ⟨by simp [emBarArrive, Event.releaseOf?, gridWord, gemmDoneCell],
            by simp [emBarArrive, Event.bump?],
            fun c _ hc => by simp [emBarArrive, Event.acquireOf?] at hc; rcases hc with ⟨_, rfl, _⟩; simp [gridWord]⟩
      · simp only [mid2, List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          refine ⟨⟨p0, rfl⟩, fun ae hae => ?_⟩ <;>
          simp [Occurrence.event?] at hae <;> subst hae
        · exact ⟨by simp [emBarPoll, Event.releaseOf?, AccessKind.writes], by simp [emBarPoll, Event.bump?],
            fun c _ hc => by simp [emBarPoll, Event.acquireOf?] at hc; rcases hc with ⟨_, rfl, _⟩; simp [gridWord]⟩
        · exact ⟨by simp [emPubTopk, Event.releaseOf?, topkDoneCell, gemmDoneCell],
            by simp [emPubTopk, Event.bump?],
            fun c _ hc => by simp [emPubTopk, Event.acquireOf?, AccessKind.reads] at hc⟩
        · exact ⟨by simp [emPollTopk, Event.releaseOf?], by simp [emPollTopk, Event.bump?],
            fun c _ hc => by simp [emPollTopk, Event.acquireOf?] at hc; rcases hc with ⟨rfl, _⟩; simp [topkDoneCell, gridWord]⟩
        · exact ⟨by simp [emPollTopk, Event.releaseOf?], by simp [emPollTopk, Event.bump?],
            fun c _ hc => by simp [emPollTopk, Event.acquireOf?] at hc; rcases hc with ⟨rfl, _⟩; simp [topkDoneCell, gridWord]⟩
        · exact ⟨by simp [emBarArrive, Event.releaseOf?, gridWord, gemmDoneCell],
            by simp [emBarArrive, Event.bump?],
            fun c _ hc => by simp [emBarArrive, Event.acquireOf?] at hc; rcases hc with ⟨_, rfl, _⟩; simp [gridWord]⟩
      · obtain ⟨p, _, hpr, hev⟩ := htail3 x hx
        refine ⟨⟨p, hpr⟩, fun ae hae => ?_⟩
        rcases hev ae hae with h | h <;> rw [h]
        · exact ⟨by simp [emBarPoll, Event.releaseOf?, AccessKind.writes], by simp [emBarPoll, Event.bump?],
            fun c _ hc => by simp [emBarPoll, Event.acquireOf?] at hc; rcases hc with ⟨_, rfl, _⟩; simp [gridWord]⟩
        · exact ⟨by simp [emBarArrive, Event.releaseOf?, gridWord, gemmDoneCell],
            by simp [emBarArrive, Event.bump?],
            fun c _ hc => by simp [emBarArrive, Event.acquireOf?] at hc; rcases hc with ⟨_, rfl, _⟩; simp [gridWord]⟩
      · simp only [end4, List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl <;>
          refine ⟨⟨p1, rfl⟩, fun ae hae => ?_⟩ <;>
          simp [Occurrence.event?] at hae
        subst hae
        exact ⟨by simp [emBarPoll, Event.releaseOf?, AccessKind.writes], by simp [emBarPoll, Event.bump?],
          fun c _ hc => by simp [emBarPoll, Event.acquireOf?] at hc; rcases hc with ⟨_, rfl, _⟩; simp [gridWord]⟩

/-- Shared tail-race lemma: if `hpre` contains no occurrence of `consCta 0 p1`, no release/bump of
`gemmDoneCell 0`, and no `.delivered`, and ends with `allreduce` reading `reduceCell 0 1`, then
appending CTA `(0, 1)`'s `waitGemm` + `localReduce` (3 occurrences) yields a signed `DataRace` on
`reduceCell 0 1`! -/
private theorem race_after_tail_cta01 {P : Nat} (hP : 2 ≤ P)
    {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites}
    {s : Config NonCoopPC}
    (hpend : s.pending = [])
    (hdir : ∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true)
    (hpc01 : s.pc (consCta 0 (⟨1, by omega⟩ : Fin P)) = some (.ready .waitGemm))
    (hgemm0 : s.mem.cell (gemmDoneCell 0) = .of .nat 1)
    (hlast : s.history.getLast? = some (.segment (consCta 1 (⟨1, by omega⟩ : Fin P)) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}))
    (hpre_props : ∀ x ∈ s.history,
      x.program? ≠ some (consCta 0 (⟨1, by omega⟩ : Fin P)) ∧
      x.program?.isSome ∧
      (∀ ae ∈ x.event?, ae.2.releaseOf?.map Prod.fst ≠ some (.word (gemmDoneCell 0)) ∧
        ae.2.bump?.map Bump.counter ≠ some (.word (gemmDoneCell 0)))) :
    ∃ sched final,
      Run (nonCoopLaunch P cfg inp w) s sched final ∧
      DataRace (nonCoopLaunch P cfg inp w) final.history := by
  let L := nonCoopLaunch P cfg inp w
  let p1 : Fin P := ⟨1, by omega⟩
  let s1 := skipCfg cfg inp s 0 p1 .waitGemm
  have hst1 : step L s (.agent (consCta 0 p1)) s1 := step_skip hpc01 (by intro h; cases h) (by intro h; cases h)
  have hd1 : ∀ ae ∈ s1.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hdir (by simp [Occurrence.event?])
  have hf2 : Fire L s1.toMachine (emWaitGemm 0 p1) s1.mem [] (some (.of .nat 1)) := by
    have := Fire.wait (l := L) (s := s1.toMachine) (consCta 0 p1) (.word (gemmDoneCell 0))
      .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, s1, hgemm0]) rfl
    simpa [s1, hpend, emWaitGemm] using this
  let s2 := fireCfg s1 0 p1 s1.mem (emWaitGemm 0 p1) .localReduce
  have hst2 : step L s1 (.agent (consCta 0 p1)) s2 := step_fire (k := fun _ => .localReduce)
    (by simp [s1, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_waitGemm 0 p1)
    hd1 hpend hf2
  have hd2 : ∀ ae ∈ s2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1 (by simp [Occurrence.event?, emWaitGemm, isDirectEventM])
  let s3 := localReduceCfg cfg inp s2 0 p1
  have hst3 : step L s2 (.agent (consCta 0 p1)) s3 :=
    step_localReduce (by simp [s2, Function.update_self]) hd2
  have hlen_pos : 0 < s.history.length := by
    cases h : s.history with
    | nil => simp [h] at hlast
    | cons _ _ => simp
  let cut := s.history.length
  have hhist : s3.history = s.history ++
      [.segment (consCta 0 p1) ∅ ∅, .issued (consCta 0 p1) (emWaitGemm 0 p1),
       .segment (consCta 0 p1) ∅ {reduceCell 0 1}] := by
    simp [s3, s2, s1, List.append_assoc, p1]
  have hi : s3.history[cut - 1]? =
      some (.segment (consCta 1 p1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}) := by
    rw [hhist, List.getElem?_append_left (by omega)]
    rw [← List.getLast?_eq_getElem?]
    exact hlast
  have hj : s3.history[cut + 2]? = some (.segment (consCta 0 p1) ∅ {reduceCell 0 1}) := by
    rw [hhist, List.getElem?_append_right (by omega)]
    simp [cut]
  have hno_cross : ∀ a b, DirectHB L s3.history (reduceCell 0 1) a b → cut ≤ b → cut ≤ a := by
    intro a b hdir' hb
    obtain ⟨x, y, hx, hy, _, hkind⟩ := hdir'
    by_contra ha_lt; push Not at ha_lt
    have hx_mem : x ∈ s.history := by
      rw [hhist, List.getElem?_append_left ha_lt] at hx
      exact List.mem_of_getElem? hx
    obtain ⟨hx_prog, hx_some, hx_ev⟩ := hpre_props x hx_mem
    have hy_cases : y = .segment (consCta 0 p1) ∅ ∅ ∨
        y = .issued (consCta 0 p1) (emWaitGemm 0 p1) ∨
        y = .segment (consCta 0 p1) ∅ {reduceCell 0 1} := by
      rw [hhist, List.getElem?_append_right hb] at hy
      have hlt : b - cut < 3 := by
        have := (List.getElem?_eq_some_iff.mp hy).1; simpa [cut] using this
      have hidx : b - cut = 0 ∨ b - cut = 1 ∨ b - cut = 2 := by omega
      rcases hidx with h0 | h1 | h2
      · rw [h0] at hy; simp at hy; exact Or.inl hy.symm
      · rw [h1] at hy; simp at hy; exact Or.inr (Or.inl hy.symm)
      · rw [h2] at hy; simp at hy; exact Or.inr (Or.inr hy.symm)
    rcases hkind with ⟨ag, hpx, hpy⟩ | hround | ⟨_, _, _, hyd⟩ |
        ⟨ex, ey, c, m, hex, hey, hrel, _, hsync⟩ | hcnt | hm6 | hquiet
    · rcases hy_cases with rfl | rfl | rfl <;>
        (simp [Occurrence.program?] at hpy; subst hpy; exact hx_prog hpx)
    · obtain ⟨_, _, _, _, _, _, _, _, hros, _⟩ := hround; simp [L, nonCoopLaunch] at hros
    · rcases hy_cases with rfl | rfl | rfl <;> cases hyd
    · rcases hy_cases with rfl | rfl | rfl <;> simp [Occurrence.event?] at hey
      subst hey
      obtain ⟨c', _, _, hrel', hacq', _⟩ := hsync
      simp [emWaitGemm, Event.acquireOf?] at hacq'
      rcases hacq' with ⟨rfl, _⟩
      rw [hrel] at hrel'; injection hrel' with hcm; injection hcm with hc _
      subst hc
      exact (hx_ev ex hex).1 (by simp [hrel])
    · obtain ⟨a_src, e_src, _, c, _, _, _, _, _, _, hsrc, hbump, hwait, _⟩ := hcnt
      rw [hx] at hsrc; rw [hy] at hwait
      rcases hy_cases with rfl | rfl | rfl <;>
        simp [Occurrence.event?, emWaitGemm] at hwait
      obtain ⟨rfl, rfl, _, _, _⟩ := hwait
      exact (hx_ev (a_src, e_src) hsrc).2 (by simp [hbump])
    · obtain ⟨_, _, _, hd⟩ := hm6.delivered; rw [hx] at hd; cases hd; simp [Occurrence.program?] at hx_some
    · obtain ⟨_, _, _, hd⟩ := hquiet.delivered; rw [hx] at hd; cases hd; simp [Occurrence.program?] at hx_some
  have hno_hb : ¬ HB L s3.history (reduceCell 0 1) (cut - 1) (cut + 2) := by
    have hmono : ∀ a b, HB L s3.history (reduceCell 0 1) a b → cut ≤ b → cut ≤ a := by
      intro a b h; induction h with
      | single e => exact hno_cross _ _ e
      | tail _ e ih => intro hb; exact ih (hno_cross _ _ e hb)
    intro hhb; have := hmono (cut - 1) (cut + 2) hhb (by omega); omega
  refine ⟨_, s3, Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.nil _))),
    cut - 1, cut + 2, _, _, reduceCell 0 1, .load, .store, .plain, .plain,
    by omega, hi, hj, by simp [Occurrence.access], by simp [Occurrence.access],
    Or.inr rfl, by simp [Mode.AtomicFor], hno_hb⟩

/-! ### Negative Control 1: Reverting barrier poll to `.plain` → `¬ DRF` on `grid_barrier_ptr` -/

/-- **Negative Control 1 (`plain_poll_not_drf`, parametric `2 ≤ P ≤ 2^31`):**
reverting `pollMode` from `.atomic .gpu .acquire` to W1's `.plain` load on the exact same
`ValidNonCoopInit` causes a signed `DataRace` on `grid_barrier_ptr[0]` between CTA `(0, 0)`'s
plain poll load and CTA `(0, 1)`'s atomic `.gpu .release` barrier update. -/
theorem plain_poll_not_drf {P : Nat} (hP : 2 ≤ P) (_hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    ¬ DRF (nonCoopLaunch P { pollMode := .plain, withPreBarrier := Bool.true } inp w) init := by
  let cfg : NonCoopCfg := { pollMode := .plain, withPreBarrier := Bool.true }
  let L := nonCoopLaunch P cfg inp w
  let p0 : Fin P := ⟨0, by omega⟩
  let p1 : Fin P := ⟨1, by omega⟩
  let s0 := L.initial init
  intro hdrf
  -- CTA (0, 0) runs waitGemm -> localReduce -> bar1Arrive -> bar1Poll (`.plain` load at index 5!)
  obtain ⟨sc1, u1, hr1, hp1, hd1, hpc1, hpc1_o, hgr1, hcell1, hhist1⟩ :=
    run_cta_to_bar1Poll (cfg := cfg) (inp := inp) (w := w) rfl (s := s0) (r := 0) (p := p0) (gval := 0)
      rfl (by simp [s0, Launch.initial, Machine.trace])
      (by simp [s0, Launch.initial, L, start_cons]) (hinit.1 0) (hinit.2.2 0)
  let u2a := skipCfg cfg inp u1 0 p0 (.bar1Poll 0)
  have hst_p1 : step L u1 (.agent (consCta 0 p0)) u2a := step_skip hpc1 (by intro h; cases h) (by intro h; cases h)
  have hd2a : ∀ ae ∈ u2a.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1 (by simp [Occurrence.event?])
  have hf_p1 : Fire L u2a.toMachine (emBarPoll cfg 0 p0) u2a.mem [] (some (u2a.mem.cell (gridWord 0))) := by
    simpa [u2a, hp1, emBarPoll] using
      Fire.load (l := L) (s := u2a.toMachine) (consCta 0 p0) (gridWord 0) .plain
  let kPoll1_p : List (Option MemCell) → NonCoopPC := fun res =>
    if w4Polling 0 (readNatRes res) then .bar1Poll 0
    else if p0.val = 0 then .pubTopk else .bar2Arrive
  let u2 := fireCfg u2a 0 p0 u2a.mem (emBarPoll cfg 0 p0) (kPoll1_p [some (u2a.mem.cell (gridWord 0))])
  have hst_p2 : step L u2a (.agent (consCta 0 p0)) u2 := step_fire (k := kPoll1_p)
    (by simp [u2a, Function.update_self, nonCoopProgram, Next.cursor, kPoll1_p]) rfl (acc_barPoll cfg 0 p0)
    hd2a hp1 hf_p1
  have hd2 : ∀ ae ∈ u2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2a (by simp [Occurrence.event?, emBarPoll, isDirectEventM])
  -- CTA (0, 1) runs waitGemm -> localReduce -> bar1Arrive (`.atomic .gpu .release` update at index 9!)
  have hne01 : consCta 0 p1 ≠ consCta 0 p0 := by intro h; have := (consCta_inj h).2; simp [p0, p1] at this
  have hpc2_1 : u2.pc (consCta 0 p1) = some (.ready .waitGemm) := by
    simp only [u2, u2a, Function.update_of_ne hne01]
    rw [hpc1_o _ hne01]; simp [s0, Launch.initial, L, start_cons]
  have hgm2 : u2.mem.cell (gemmDoneCell 0) = .of .nat 1 := by
    change u1.mem.cell (gemmDoneCell 0) = _
    rw [hcell1 _ (by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord])]
    exact hinit.1 0
  obtain ⟨sc3, u3, hr3, _, _, _, _, _, _, hhist3⟩ :=
    run_cta_to_bar1Poll (cfg := cfg) (inp := inp) (w := w) rfl (s := u2) (r := 0) (p := p1)
      (gval := 0 + w4AddendVal P 0) rfl hd2 hpc2_1 hgm2 hgr1
  have hrun := run_append hr1 (run_append (Run.cons hst_p1 (Run.cons hst_p2 (Run.nil _))) hr3)
  have hhist : u3.history =
      [.segment (consCta 0 p0) ∅ ∅, .issued (consCta 0 p0) (emWaitGemm 0 p0),
       .segment (consCta 0 p0) ∅ {reduceCell 0 0}, .issued (consCta 0 p0) (emBarArrive 0 p0),
       .segment (consCta 0 p0) ∅ ∅, .issued (consCta 0 p0) (emBarPoll cfg 0 p0),
       .segment (consCta 0 p1) ∅ ∅, .issued (consCta 0 p1) (emWaitGemm 0 p1),
       .segment (consCta 0 p1) ∅ {reduceCell 0 1}, .issued (consCta 0 p1) (emBarArrive 0 p1)] := by
    simp [hhist3, u2, u2a, hhist1, s0, Launch.initial, p0, p1]
  have hno_cross : ∀ a b, DirectHB L u3.history (gridWord 0) a b → 6 ≤ b → 6 ≤ a := by
    intro a b hdir' hb
    obtain ⟨x, y, hx, hy, _, hkind⟩ := hdir'
    by_contra ha_lt; push Not at ha_lt
    have hx_cases :
        (x = .segment (consCta 0 p0) ∅ ∅ ∨ x = .issued (consCta 0 p0) (emWaitGemm 0 p0)) ∨
        (x = .segment (consCta 0 p0) ∅ {reduceCell 0 0} ∨
         x = .issued (consCta 0 p0) (emBarArrive 0 p0) ∨
         x = .issued (consCta 0 p0) (emBarPoll cfg 0 p0)) := by
      rw [hhist] at hx
      interval_cases a <;> simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx <;>
        subst hx
      · exact Or.inl (Or.inl rfl)
      · exact Or.inl (Or.inr rfl)
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inl (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inr rfl))
    have hy_cases : y = .segment (consCta 0 p1) ∅ ∅ ∨
        y = .issued (consCta 0 p1) (emWaitGemm 0 p1) ∨
        y = .segment (consCta 0 p1) ∅ {reduceCell 0 1} ∨
        y = .issued (consCta 0 p1) (emBarArrive 0 p1) := by
      rw [hhist] at hy
      have hlt : b < 10 := by have := (List.getElem?_eq_some_iff.mp hy).1; simpa using this
      interval_cases b <;> simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy <;>
        subst hy
      · exact Or.inl rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inr (Or.inr (Or.inr rfl))
    rcases hkind with ⟨ag, hpx, hpy⟩ | hround | ⟨_, _, _, hyd⟩ |
        ⟨ex, ey, c, m, hex, hey, hrel, _, hsync⟩ | hcnt | hm6 | hquiet
    · have hpx0 : x.program? = some (consCta 0 p0) := by
        rcases hx_cases with (rfl | rfl) | (rfl | rfl | rfl) <;> rfl
      have hpy1 : y.program? = some (consCta 0 p1) := by rcases hy_cases with rfl | rfl | rfl | rfl <;> rfl
      rw [hpx0] at hpx; rw [hpy1] at hpy; injection hpx with h1; injection hpy with h2
      exact hne01 (h2.trans h1.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, hros, _⟩ := hround; simp [L, nonCoopLaunch] at hros
    · rcases hy_cases with rfl | rfl | rfl | rfl <;> cases hyd
    · rcases hy_cases with rfl | rfl | rfl | rfl
      · simp [Occurrence.event?] at hey
      · simp [Occurrence.event?] at hey; subst hey
        obtain ⟨c', _, _, hrel', hacq', _⟩ := hsync
        simp [emWaitGemm, Event.acquireOf?] at hacq'; rcases hacq' with ⟨rfl, _⟩
        rw [hrel] at hrel'; injection hrel' with hcm; injection hcm with hc _; subst hc
        rcases hx_cases with (rfl | rfl) | (rfl | rfl | rfl) <;>
          simp [Occurrence.event?] at hex <;> subst hex <;>
          simp [emWaitGemm, emBarArrive, emBarPoll, Event.releaseOf?, gridWord, gemmDoneCell] at hrel
      · simp [Occurrence.event?] at hey
      · simp [Occurrence.event?] at hey; subst hey
        obtain ⟨_, m1, _, _, hacq', hpairs⟩ := hsync
        simp [emBarArrive, Event.acquireOf?] at hacq'; rcases hacq' with ⟨_, rfl, rfl⟩
        cases m1 <;> simp [Mode.Pairs, MemOrder.acquires] at hpairs
    · obtain ⟨_, _, _, c, _, _, _, _, _, _, hsrc, hbump, hwait, _⟩ := hcnt
      rw [hx] at hsrc; rw [hy] at hwait
      rcases hy_cases with rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, emWaitGemm, emBarArrive] at hwait
      rcases hx_cases with (rfl | rfl) | (rfl | rfl | rfl) <;>
        simp [Occurrence.event?] at hsrc
      · rcases hsrc with ⟨_, rfl⟩; simp [emWaitGemm, Event.bump?] at hbump
      · rcases hsrc with ⟨_, rfl⟩; simp [emBarArrive, Event.bump?] at hbump
      · rcases hsrc with ⟨_, rfl⟩; simp [emBarPoll, Event.bump?] at hbump
    · obtain ⟨_, _, _, hd⟩ := hm6.delivered; rw [hx] at hd
      rcases hx_cases with (rfl | rfl) | (rfl | rfl | rfl) <;> cases hd
    · obtain ⟨_, _, _, hd⟩ := hquiet.delivered; rw [hx] at hd
      rcases hx_cases with (rfl | rfl) | (rfl | rfl | rfl) <;> cases hd
  have hno_hb : ¬ HB L u3.history (gridWord 0) 5 9 := by
    have hmono : ∀ a b, HB L u3.history (gridWord 0) a b → 6 ≤ b → 6 ≤ a := by
      intro a b h; induction h with
      | single e => exact hno_cross _ _ e
      | tail _ e ih => intro hb; exact ih (hno_cross _ _ e hb)
    intro hhb; have := hmono 5 9 hhb (by omega); omega
  exact hdrf _ u3 hrun ⟨5, 9, _, _, gridWord 0, .load, .update, .plain, .atomic .gpu .release,
    by omega, by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access, emBarPoll, cfg, Event.accesses],
    by simp [Occurrence.access, emBarArrive, Event.accesses],
    Or.inr rfl, by simp [Mode.AtomicFor], hno_hb⟩

/-! ### Negative Control 2: Omitting pre-publish non-cooperative barrier → `¬ DRF` on `symm_reduce_buffer` -/

/-- Advance a list of distinct worker CTAs (`p.val ≠ 0`) on rank `1` directly from `waitGemm`
through `localReduce` and `bar2Arrive` when `cfg.withPreBarrier = Bool.false`. -/
private theorem run_workers_nopre_to_bar2Poll {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    {cfg : NonCoopCfg} {inp : NonCoopInputs P} {w : CellWrites} (hnopre : cfg.withPreBarrier = Bool.false)
    (ps : List (Fin P)) (hnd : ps.Nodup) (hworkers : ∀ p ∈ ps, p.val ≠ 0) :
    ∀ {s : Config NonCoopPC} {gval : Nat},
      s.pending = [] →
      (∀ ae ∈ s.trace, isDirectEventM ae.2 = Bool.true) →
      (∀ p ∈ ps, s.pc (consCta 1 p) = some (.ready .waitGemm)) →
      s.mem.cell (gemmDoneCell 1) = .of .nat 1 →
      s.mem.cell (gridWord 1) = .of .nat gval →
      ∃ sched u,
        Run (nonCoopLaunch P cfg inp w) s sched u ∧
        u.pending = [] ∧
        (∀ ae ∈ u.trace, isDirectEventM ae.2 = Bool.true) ∧
        (∀ p ∈ ps, ∃ old, u.pc (consCta 1 p) = some (.ready (.bar2Poll old)) ∧
          gval ≤ old ∧ old < gval + (ps.map (fun q => w4AddendVal P q.val)).sum) ∧
        (∀ a, (∀ p ∈ ps, a ≠ consCta 1 p) → u.pc a = s.pc a) ∧
        u.mem.cell (gridWord 1) = .of .nat (gval + (ps.map (fun q => w4AddendVal P q.val)).sum) ∧
        (∀ q, (∀ p ∈ ps, q ≠ reduceCell 1 p.val) → q ≠ gridWord 1 → u.mem.cell q = s.mem.cell q) ∧
        (∃ tail, u.history = s.history ++ tail ∧
          ∀ x ∈ tail, ∃ p ∈ ps, x.program? = some (consCta 1 p) ∧
            (∀ ae ∈ x.event?, ae.2 = (emWaitGemm 1 p).event ∨ ae.2 = (emBarArrive 1 p).event)) := by
  induction ps with
  | nil =>
    intro s gval hp hd _ _ hgr
    exact ⟨[], s, Run.nil _, hp, hd, by simp, fun _ _ => rfl, by simp [hgr], fun _ _ _ => rfl,
      ⟨[], by simp, by simp⟩⟩
  | cons p rest ih =>
    intro s gval hp hd hpc hgm hgr
    obtain ⟨hnotmem, hnd_rest⟩ := List.nodup_cons.mp hnd
    have hpos : 1 ≤ w4AddendVal P p.val := w4AddendVal_pos hP hPmax
    have hpnz : p.val ≠ 0 := hworkers p List.mem_cons_self
    let L := nonCoopLaunch P cfg inp w
    let u1a := skipCfg cfg inp s 1 p .waitGemm
    have hst1 : step L s (.agent (consCta 1 p)) u1a :=
      step_skip (hpc p List.mem_cons_self) (by intro h; cases h) (by intro h; cases h)
    have hd1a : ∀ ae ∈ u1a.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd (by simp [Occurrence.event?])
    have hf2 : Fire L u1a.toMachine (emWaitGemm 1 p) u1a.mem [] (some (.of .nat 1)) := by
      have := Fire.wait (l := L) (s := u1a.toMachine) (consCta 1 p) (.word (gemmDoneCell 1))
        .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, u1a, hgm]) rfl
      simpa [u1a, hp, emWaitGemm] using this
    let u1b := fireCfg u1a 1 p u1a.mem (emWaitGemm 1 p) .localReduce
    have hst2 : step L u1a (.agent (consCta 1 p)) u1b := step_fire (k := fun _ => .localReduce)
      (by simp [u1a, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_waitGemm 1 p)
      hd1a hp hf2
    have hd1b : ∀ ae ∈ u1b.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1a (by simp [Occurrence.event?, emWaitGemm, isDirectEventM])
    let u1c := localReduceCfg cfg inp u1b 1 p
    have hst3 : step L u1b (.agent (consCta 1 p)) u1c :=
      step_localReduce (by simp [u1b, Function.update_self]) hd1b
    have hd1c : ∀ ae ∈ u1c.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1b (by simp [Occurrence.event?])
    have hcell1c : ∀ q, u1c.mem.cell q =
        if q = reduceCell 1 p.val then MemCell.real (inp 1 0 p + inp 1 1 p) else s.mem.cell q :=
      fun q => writeLocalCell_cell s.mem ⟨1, [p.val]⟩ "symm_reduce_buffer" p.val _
        (viewName_address_reduce 1 p.val p.val) q
    have hgr1c : u1c.mem.cell (gridWord 1) = .of .nat gval := by
      rw [hcell1c, if_neg (by simp [gridWord, reduceCell])]; exact hgr
    have hf4 : Fire L u1c.toMachine (emBarArrive 1 p)
        (w.put u1c.mem (gridWord 1) (.of .nat (gval + w4AddendVal P p.val))) [] (some (.of .nat gval)) := by
      have := Fire.update (l := L) (s := u1c.toMachine) (consCta 1 p) (gridWord 1)
        (.atomic .gpu .release) (addNatCell (w4AddendVal P p.val))
      rw [hgr1c, addNatCell_nat] at this
      simpa [emBarArrive, L, nonCoopLaunch] using this
    let u1 := fireCfg u1c 1 p (w.put u1c.mem (gridWord 1) (.of .nat (gval + w4AddendVal P p.val)))
      (emBarArrive 1 p) (.bar2Poll gval)
    have hst4 : step L u1c (.agent (consCta 1 p)) u1 := step_fire (k := fun res => .bar2Poll (readNatRes res))
      (by simp [u1c, Function.update_self, nonCoopProgram, hnopre, hpnz, Next.cursor]) rfl (acc_barArrive 1 p)
      hd1c rfl hf4
    have hd1 : ∀ ae ∈ u1.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1c (by simp [Occurrence.event?, emBarArrive, isDirectEventM])
    have hr1 : Run L s _ u1 := Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.cons hst4 (Run.nil _))))
    have hpc1_o : ∀ a, a ≠ consCta 1 p → u1.pc a = s.pc a := fun a hne => by
      simp [u1, u1c, u1b, u1a, Function.update_of_ne hne]
    have hpc_rest : ∀ q ∈ rest, u1.pc (consCta 1 q) = some (.ready .waitGemm) := by
      intro q hq
      have hne : consCta 1 q ≠ consCta 1 p := fun h => hnotmem ((consCta_inj h).2 ▸ hq)
      rw [hpc1_o _ hne]; exact hpc q (List.mem_cons_of_mem _ hq)
    have hgm1 : u1.mem.cell (gemmDoneCell 1) = .of .nat 1 := by
      change (w.put u1c.mem (gridWord 1) _).cell (gemmDoneCell 1) = _
      rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, gridWord]), hcell1c,
        if_neg (by simp [gemmDoneCell, reduceCell])]
      exact hgm
    have hgr1 : u1.mem.cell (gridWord 1) = .of .nat (gval + w4AddendVal P p.val) := by
      change (w.put u1c.mem (gridWord 1) _).cell (gridWord 1) = _; rw [w.read_same]
    obtain ⟨sc2, u2, hr2, hp2, hd2, hpc2, hpc2_o, hgr2, hcell2, tail2, hhist2, htail2⟩ :=
      ih hnd_rest (fun q hq => hworkers q (List.mem_cons_of_mem _ hq))
        rfl hd1 hpc_rest hgm1 hgr1
    refine ⟨_, u2, run_append hr1 hr2, hp2, hd2, ?_, ?_, ?_, ?_, ?_⟩
    · intro q hq
      rcases List.mem_cons.mp hq with rfl | hq
      · have hne : ∀ q' ∈ rest, consCta 1 q ≠ consCta 1 q' := fun q' hq' h =>
          hnotmem ((consCta_inj h).2.symm ▸ hq')
        rw [hpc2_o _ hne]; simp only [u1, Function.update_self]
        exact ⟨gval, rfl, Nat.le_refl _, by simp; omega⟩
      · obtain ⟨old, hqpc, hlo, hhi⟩ := hpc2 q hq
        exact ⟨old, hqpc, by omega, by simp; omega⟩
    · intro a hne
      rw [hpc2_o a (fun q hq => hne q (List.mem_cons_of_mem _ hq)),
          hpc1_o a (hne p List.mem_cons_self)]
    · rw [hgr2]; congr 1; simp [Nat.add_assoc]
    · intro q hne1 hne2
      rw [hcell2 q (fun q' hq' => hne1 q' (List.mem_cons_of_mem _ hq')) hne2]
      simp only [u1, w.read_other _ _ _ _ hne2, hcell1c, hne1 p List.mem_cons_self, ↓reduceIte]
    · refine ⟨[.segment (consCta 1 p) ∅ ∅, .issued (consCta 1 p) (emWaitGemm 1 p),
               .segment (consCta 1 p) ∅ {reduceCell 1 p.val}, .issued (consCta 1 p) (emBarArrive 1 p)] ++ tail2,
        by rw [hhist2]; simp [u1, u1c, u1b, u1a, List.append_assoc], ?_⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl
        · exact ⟨p, List.mem_cons_self, rfl, fun _ hae => by simp [Occurrence.event?] at hae⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun ae hae => by simp [Occurrence.event?] at hae; subst hae; exact Or.inl rfl⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun _ hae => by simp [Occurrence.event?] at hae⟩
        · exact ⟨p, List.mem_cons_self, rfl, fun ae hae => by simp [Occurrence.event?] at hae; subst hae; exact Or.inr rfl⟩
      · obtain ⟨q, hq, hpr, hev⟩ := htail2 x hx
        exact ⟨q, List.mem_cons_of_mem _ hq, hpr, hev⟩

/-- **Negative Control 2 (`no_pre_barrier_not_drf`, parametric `2 ≤ P ≤ 2^31`):**
omitting the pre-publish non-cooperative barrier (`withPreBarrier := Bool.false`) on the exact same
`ValidNonCoopInit` allows CTA `(0, 0)` to publish `topk_done_ptr[0] = 1` before CTA `(0, 1)` writes
`symm_reduce_buffer[1]`, causing a signed `DataRace` on `symm_reduce_buffer[1]`. -/
theorem no_pre_barrier_not_drf {P : Nat} (hP : 2 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    ¬ DRF (nonCoopLaunch P { pollMode := .atomic .gpu .acquire, withPreBarrier := Bool.false } inp w) init := by
  have hP1 : 1 ≤ P := by omega
  let cfg : NonCoopCfg := { pollMode := .atomic .gpu .acquire, withPreBarrier := Bool.false }
  let L := nonCoopLaunch P cfg inp w
  let p0 : Fin P := ⟨0, hP1⟩
  let p1 : Fin P := ⟨1, by omega⟩
  let s0 := L.initial init
  intro hdrf
  -- 1. CTA (0, 0) runs waitGemm -> localReduce -> pubTopk (`topkDoneCell 0 := 1`, NO pre-barrier!)
  let s1 := skipCfg cfg inp s0 0 p0 .waitGemm
  have hst1 : step L s0 (.agent (consCta 0 p0)) s1 :=
    step_skip (by simp [s0, Launch.initial, L, start_cons]) (by intro h; cases h) (by intro h; cases h)
  have hd1 : ∀ ae ∈ s1.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append (by simp [s0, Launch.initial]) (by simp [Occurrence.event?])
  have hgm0_s1 : s1.mem.cell (gemmDoneCell 0) = .of .nat 1 := hinit.1 0
  have hf2 : Fire L s1.toMachine (emWaitGemm 0 p0) s1.mem [] (some (.of .nat 1)) := by
    simpa [s1, emWaitGemm] using Fire.wait (l := L) (s := s1.toMachine) (consCta 0 p0)
      (.word (gemmDoneCell 0)) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, hgm0_s1]) rfl
  let s2 := fireCfg s1 0 p0 s1.mem (emWaitGemm 0 p0) .localReduce
  have hst2 : step L s1 (.agent (consCta 0 p0)) s2 := step_fire (k := fun _ => .localReduce)
    (by simp [s1, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_waitGemm 0 p0) hd1 rfl hf2
  have hd2 : ∀ ae ∈ s2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1 (by simp [Occurrence.event?, emWaitGemm, isDirectEventM])
  let s3 := localReduceCfg cfg inp s2 0 p0
  have hst3 : step L s2 (.agent (consCta 0 p0)) s3 :=
    step_localReduce (by simp [s2, Function.update_self]) hd2
  have hd3 : ∀ ae ∈ s3.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2 (by simp [Occurrence.event?])
  have hf4 : Fire L s3.toMachine (emPubTopk 0 p0) (w.put s3.mem (topkDoneCell 0) (.of .nat 1)) [] none := by
    simpa [s3, emPubTopk, L, nonCoopLaunch] using
      Fire.store (l := L) (s := s3.toMachine) (consCta 0 p0) (topkDoneCell 0) (.atomic .sys .release) (.of .nat 1)
  let s4 := fireCfg s3 0 p0 (w.put s3.mem (topkDoneCell 0) (.of .nat 1)) (emPubTopk 0 p0) .pollTopk0
  have hst4 : step L s3 (.agent (consCta 0 p0)) s4 := step_fire (k := fun _ => .pollTopk0)
    (by simp [s3, Function.update_self, nonCoopProgram, cfg, p0, Next.cursor]) rfl (acc_pubTopk 0 p0) hd3 rfl hf4
  have hd4 : ∀ ae ∈ s4.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd3 (by simp [Occurrence.event?, emPubTopk, isDirectEventM])
  have hr_00 : Run L s0 _ s4 := Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.cons hst4 (Run.nil _))))
  -- 2. CTA (1, 0) runs waitGemm -> localReduce -> pubTopk -> pollTopk0 -> pollTopk1 -> bar2Arrive (`gridWord 1 := nb0`)
  have hne10_00 : consCta 1 p0 ≠ consCta 0 p0 := by simp [consCta]
  let s5 := skipCfg cfg inp s4 1 p0 .waitGemm
  have hst5 : step L s4 (.agent (consCta 1 p0)) s5 := step_skip
    (by simp [s4, s3, s2, s1, Function.update_of_ne hne10_00, s0, Launch.initial, L, start_cons])
    (by intro h; cases h) (by intro h; cases h)
  have hd5 : ∀ ae ∈ s5.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd4 (by simp [Occurrence.event?])
  have hgm1_5 : s5.mem.cell (gemmDoneCell 1) = .of .nat 1 := by
    change (w.put s3.mem (topkDoneCell 0) (.of .nat 1)).cell (gemmDoneCell 1) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    change (writeLocalCell s2.mem (Agent.cta ⟨0, [0]⟩) "symm_reduce_buffer" 0 _).cell (gemmDoneCell 1) = _
    rw [writeLocalCell_cell _ ⟨0, [0]⟩ _ _ _ (viewName_address_reduce 0 0 0),
      if_neg (by simp [gemmDoneCell])]
    exact hinit.1 1
  have hf6 : Fire L s5.toMachine (emWaitGemm 1 p0) s5.mem [] (some (.of .nat 1)) := by
    simpa [s5, emWaitGemm] using Fire.wait (l := L) (s := s5.toMachine) (consCta 1 p0)
      (.word (gemmDoneCell 1)) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, hgm1_5]) rfl
  let s6 := fireCfg s5 1 p0 s5.mem (emWaitGemm 1 p0) .localReduce
  have hst6 : step L s5 (.agent (consCta 1 p0)) s6 := step_fire (k := fun _ => .localReduce)
    (by simp [s5, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_waitGemm 1 p0) hd5 rfl hf6
  have hd6 : ∀ ae ∈ s6.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd5 (by simp [Occurrence.event?, emWaitGemm, isDirectEventM])
  let s7 := localReduceCfg cfg inp s6 1 p0
  have hst7 : step L s6 (.agent (consCta 1 p0)) s7 :=
    step_localReduce (by simp [s6, Function.update_self]) hd6
  have hd7 : ∀ ae ∈ s7.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd6 (by simp [Occurrence.event?])
  have hf8 : Fire L s7.toMachine (emPubTopk 1 p0) (w.put s7.mem (topkDoneCell 1) (.of .nat 1)) [] none := by
    simpa [s7, emPubTopk, L, nonCoopLaunch] using
      Fire.store (l := L) (s := s7.toMachine) (consCta 1 p0) (topkDoneCell 1) (.atomic .sys .release) (.of .nat 1)
  let s8 := fireCfg s7 1 p0 (w.put s7.mem (topkDoneCell 1) (.of .nat 1)) (emPubTopk 1 p0) .pollTopk0
  have hst8 : step L s7 (.agent (consCta 1 p0)) s8 := step_fire (k := fun _ => .pollTopk0)
    (by simp [s7, Function.update_self, nonCoopProgram, cfg, p0, Next.cursor]) rfl (acc_pubTopk 1 p0) hd7 rfl hf8
  have hd8 : ∀ ae ∈ s8.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd7 (by simp [Occurrence.event?, emPubTopk, isDirectEventM])
  let s9 := skipCfg cfg inp s8 1 p0 .pollTopk0
  have hst9 : step L s8 (.agent (consCta 1 p0)) s9 :=
    step_skip (by simp [s8, Function.update_self]) (by intro h; cases h) (by intro h; cases h)
  have hd9 : ∀ ae ∈ s9.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd8 (by simp [Occurrence.event?])
  have htk0_9 : s9.mem.cell (topkDoneCell 0) = .of .nat 1 := by
    change (w.put s7.mem (topkDoneCell 1) (.of .nat 1)).cell (topkDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [topkDoneCell])]
    change (writeLocalCell s6.mem (Agent.cta ⟨1, [0]⟩) "symm_reduce_buffer" 0 _).cell (topkDoneCell 0) = _
    rw [writeLocalCell_cell _ ⟨1, [0]⟩ _ _ _ (viewName_address_reduce 1 0 0)]
    simp [topkDoneCell, s6, s5, s4, w.read_same]
  have hf10 : Fire L s9.toMachine (emPollTopk 1 0 p0) s9.mem [] (some (.of .nat 1)) := by
    simpa [s9, emPollTopk] using Fire.wait (l := L) (s := s9.toMachine) (consCta 1 p0)
      (.word (topkDoneCell 0)) .eq 1 (.atomic .sys .acquire) 1 (by simp [Machine.count?, htk0_9]) rfl
  let s10 := fireCfg s9 1 p0 s9.mem (emPollTopk 1 0 p0) .pollTopk1
  have hst10 : step L s9 (.agent (consCta 1 p0)) s10 := step_fire (k := fun _ => .pollTopk1)
    (by simp [s9, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_pollTopk 1 0 p0) hd9 rfl hf10
  have hd10 : ∀ ae ∈ s10.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd9 (by simp [Occurrence.event?, emPollTopk, isDirectEventM])
  let s11 := skipCfg cfg inp s10 1 p0 .pollTopk1
  have hst11 : step L s10 (.agent (consCta 1 p0)) s11 :=
    step_skip (by simp [s10, Function.update_self]) (by intro h; cases h) (by intro h; cases h)
  have hd11 : ∀ ae ∈ s11.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd10 (by simp [Occurrence.event?])
  have htk1_11 : s11.mem.cell (topkDoneCell 1) = .of .nat 1 := by
    change (w.put s7.mem (topkDoneCell 1) (.of .nat 1)).cell (topkDoneCell 1) = _; rw [w.read_same]
  have hf12 : Fire L s11.toMachine (emPollTopk 1 1 p0) s11.mem [] (some (.of .nat 1)) := by
    simpa [s11, emPollTopk] using Fire.wait (l := L) (s := s11.toMachine) (consCta 1 p0)
      (.word (topkDoneCell 1)) .eq 1 (.atomic .sys .acquire) 1 (by simp [Machine.count?, htk1_11]) rfl
  let s12 := fireCfg s11 1 p0 s11.mem (emPollTopk 1 1 p0) .bar2Arrive
  have hst12 : step L s11 (.agent (consCta 1 p0)) s12 := step_fire (k := fun _ => .bar2Arrive)
    (by simp [s11, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_pollTopk 1 1 p0) hd11 rfl hf12
  have hd12 : ∀ ae ∈ s12.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd11 (by simp [Occurrence.event?, emPollTopk, isDirectEventM])
  let s13 := skipCfg cfg inp s12 1 p0 .bar2Arrive
  have hst13 : step L s12 (.agent (consCta 1 p0)) s13 :=
    step_skip (by simp [s12, Function.update_self]) (by intro h; cases h) (by intro h; cases h)
  have hd13 : ∀ ae ∈ s13.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd12 (by simp [Occurrence.event?])
  have hgr1_13 : s13.mem.cell (gridWord 1) = .of .nat 0 := by
    change (w.put s7.mem (topkDoneCell 1) _).cell (gridWord 1) = _
    rw [w.read_other _ _ _ _ (by simp [gridWord, topkDoneCell])]
    change (writeLocalCell s6.mem (Agent.cta ⟨1, [0]⟩) "symm_reduce_buffer" 0 _).cell (gridWord 1) = _
    rw [writeLocalCell_cell _ ⟨1, [0]⟩ _ _ _ (viewName_address_reduce 1 0 0)]
    simp only [show gridWord 1 ≠ ⟨.global 1, "symm_reduce_buffer", 0⟩ by simp [gridWord], ↓reduceIte]
    change (w.put s3.mem (topkDoneCell 0) _).cell (gridWord 1) = _
    rw [w.read_other _ _ _ _ (by simp [gridWord, topkDoneCell])]
    change (writeLocalCell s2.mem (Agent.cta ⟨0, [0]⟩) "symm_reduce_buffer" 0 _).cell (gridWord 1) = _
    rw [writeLocalCell_cell _ ⟨0, [0]⟩ _ _ _ (viewName_address_reduce 0 0 0),
      if_neg (by simp [gridWord])]
    exact hinit.2.2 1
  have hf14 : Fire L s13.toMachine (emBarArrive 1 p0)
      (w.put s13.mem (gridWord 1) (.of .nat (w4AddendVal P 0))) [] (some (.of .nat 0)) := by
    have := Fire.update (l := L) (s := s13.toMachine) (consCta 1 p0) (gridWord 1)
      (.atomic .gpu .release) (addNatCell (w4AddendVal P 0))
    rw [hgr1_13, addNatCell_nat, Nat.zero_add] at this
    simpa [emBarArrive, p0, L, nonCoopLaunch] using this
  let s14 := fireCfg s13 1 p0 (w.put s13.mem (gridWord 1) (.of .nat (w4AddendVal P 0)))
    (emBarArrive 1 p0) (.bar2Poll 0)
  have hst14 : step L s13 (.agent (consCta 1 p0)) s14 := step_fire (k := fun res => .bar2Poll (readNatRes res))
    (by simp [s13, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_barArrive 1 p0) hd13 rfl hf14
  have hd14 : ∀ ae ∈ s14.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd13 (by simp [Occurrence.event?, emBarArrive, isDirectEventM])
  have hr_10 : Run L s4 _ s14 :=
    Run.cons hst5 (Run.cons hst6 (Run.cons hst7 (Run.cons hst8 (Run.cons hst9
      (Run.cons hst10 (Run.cons hst11 (Run.cons hst12 (Run.cons hst13 (Run.cons hst14 (Run.nil _))))))))))
  -- 3. All worker CTAs on rank 1 arrive at bar2Arrive (`gridWord 1` reaches `2^31`!)
  let workers : List (Fin P) := (List.finRange P).erase p0
  have hnd_w : workers.Nodup := (List.nodup_finRange P).erase p0
  have hmem_w : ∀ q : Fin P, q ∈ workers ↔ q ≠ p0 := fun q =>
    ⟨fun h => ((List.nodup_finRange P).mem_erase_iff).mp h |>.1,
     fun h => ((List.nodup_finRange P).mem_erase_iff).mpr ⟨h, List.mem_finRange q⟩⟩
  have hwork_nz : ∀ q ∈ workers, q.val ≠ 0 := fun q hq hv => ((hmem_w q).mp hq) (Fin.ext hv)
  have hsum_w : w4AddendVal P 0 + (workers.map (fun q => w4AddendVal P q.val)).sum = w4HighBit := by
    have hperm : (p0 :: workers).Perm (List.finRange P) := (List.perm_cons_erase (List.mem_finRange p0)).symm
    simpa [List.map_cons, p0, list_sum_finRange_w4Addend hP1 hPmax] using
      (hperm.map (fun q : Fin P => w4AddendVal P q.val)).sum_eq
  have hpc14_w : ∀ q ∈ workers, s14.pc (consCta 1 q) = some (.ready .waitGemm) := by
    intro q hq
    have hne1 : consCta 1 q ≠ consCta 1 p0 := fun h => ((hmem_w q).mp hq) (consCta_inj h).2
    have hne0 : consCta 1 q ≠ consCta 0 p0 := by simp [consCta]
    simp [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
      Function.update_of_ne hne1, Function.update_of_ne hne0, s0, Launch.initial, L, start_cons]
  have hgm1_14 : s14.mem.cell (gemmDoneCell 1) = .of .nat 1 := by
    change (w.put s13.mem (gridWord 1) _).cell (gemmDoneCell 1) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, gridWord])]
    change (w.put s7.mem (topkDoneCell 1) _).cell (gemmDoneCell 1) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    change (writeLocalCell s6.mem (Agent.cta ⟨1, [0]⟩) "symm_reduce_buffer" 0 _).cell (gemmDoneCell 1) = _
    rw [writeLocalCell_cell _ ⟨1, [0]⟩ _ _ _ (viewName_address_reduce 1 0 0),
      if_neg (by simp [gemmDoneCell])]
    exact hgm1_5
  obtain ⟨sc_w, s15, hr_w, hp15, hd15, hpc15_w, hpc15_o, hgr15, hcell15, tail_w, hhist15, htail_w⟩ :=
    run_workers_nopre_to_bar2Poll hP1 hPmax (cfg := cfg) (inp := inp) (w := w) rfl workers hnd_w hwork_nz
      rfl hd14 hpc14_w hgm1_14 (by change (w.put s13.mem (gridWord 1) _).cell (gridWord 1) = _; rw [w.read_same])
  rw [hsum_w] at hgr15
  -- 4. CTA (1, 1) exits bar2Poll (`old1 < 2^31`, `cur = 2^31`, bit 31 flipped!) and runs `allreduce`!
  have hp1_mem : p1 ∈ workers := (hmem_w p1).mpr (by intro h; have := congrArg Fin.val h; simp [p1, p0] at this)
  obtain ⟨old1, hpc15_1, _, ho1_hi⟩ := hpc15_w p1 hp1_mem
  rw [hsum_w] at ho1_hi
  have hflip1 : w4Polling old1 w4HighBit = Bool.false :=
    w4Polling_barrier1_done ho1_hi (Nat.le_refl _) (by unfold w4HighBit; omega)
  let s16a := skipCfg cfg inp s15 1 p1 (.bar2Poll old1)
  have hst_p1 : step L s15 (.agent (consCta 1 p1)) s16a := step_skip hpc15_1 (by intro h; cases h) (by intro h; cases h)
  have hd16a : ∀ ae ∈ s16a.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd15 (by simp [Occurrence.event?])
  have hf_p1 : Fire L s16a.toMachine (emBarPoll cfg 1 p1) s16a.mem [] (some (.of .nat w4HighBit)) := by
    have := Fire.load (l := L) (s := s16a.toMachine) (consCta 1 p1) (gridWord 1) cfg.pollMode
    simpa [s16a, hp15, hgr15, emBarPoll] using this
  let kPoll2_16 : List (Option MemCell) → NonCoopPC := fun res =>
    if w4Polling old1 (readNatRes res) then .bar2Poll old1 else .allreduce
  let s16b := fireCfg s16a 1 p1 s16a.mem (emBarPoll cfg 1 p1) (kPoll2_16 [some (.of .nat w4HighBit)])
  have hst_p2 : step L s16a (.agent (consCta 1 p1)) s16b := step_fire (k := kPoll2_16)
    (by simp [s16a, Function.update_self, nonCoopProgram, Next.cursor, kPoll2_16]) rfl (acc_barPoll cfg 1 p1)
    hd16a hp15 hf_p1
  have hd16b : ∀ ae ∈ s16b.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd16a (by simp [Occurrence.event?, emBarPoll, isDirectEventM])
  let s16 := allreduceCfg s16b 1 p1
  have hst_ar : step L s16b (.agent (consCta 1 p1)) s16 :=
    step_allreduce (by simp [s16b, kPoll2_16, Function.update_self, hflip1]) hd16b
  have hd16 : ∀ ae ∈ s16.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd16b (by simp [Occurrence.event?])
  -- 5. Finish with CTA (0, 1) tail race!
  have hne01_00 : consCta 0 p1 ≠ consCta 0 p0 := by intro h; have := (consCta_inj h).2; simp [p0, p1] at this
  have hpc16_01 : s16.pc (consCta 0 p1) = some (.ready .waitGemm) := by
    simp only [s16, s16b, s16a, Function.update_of_ne (show consCta 0 p1 ≠ consCta 1 p1 by simp [consCta])]
    rw [hpc15_o _ (fun _ _ => by simp [consCta])]
    simp [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
      Function.update_of_ne (show consCta 0 p1 ≠ consCta 1 p0 by simp [consCta]),
      Function.update_of_ne hne01_00, s0, Launch.initial, L, start_cons]
  have hgm0_16 : s16.mem.cell (gemmDoneCell 0) = .of .nat 1 := by
    change (writeLocalCell s16b.mem (Agent.cta ⟨1, [1]⟩) "symm_output_buffer" 1 _).cell (gemmDoneCell 0) = _
    rw [writeLocalCell_cell _ ⟨1, [1]⟩ _ _ _ (viewName_address_out 1 1 1)]
    simp only [show gemmDoneCell 0 ≠ ⟨.global 1, "symm_output_buffer", 1⟩ by simp [gemmDoneCell], ↓reduceIte]
    change s15.mem.cell (gemmDoneCell 0) = _
    rw [hcell15 _ (fun _ _ => by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord])]
    change (w.put s13.mem (gridWord 1) _).cell (gemmDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, gridWord])]
    change (w.put s7.mem (topkDoneCell 1) _).cell (gemmDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    change (writeLocalCell s6.mem (Agent.cta ⟨1, [0]⟩) "symm_reduce_buffer" 0 _).cell (gemmDoneCell 0) = _
    rw [writeLocalCell_cell _ ⟨1, [0]⟩ _ _ _ (viewName_address_reduce 1 0 0)]
    simp only [show gemmDoneCell 0 ≠ ⟨.global 1, "symm_reduce_buffer", 0⟩ by simp [gemmDoneCell], ↓reduceIte]
    change (w.put s3.mem (topkDoneCell 0) _).cell (gemmDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    change (writeLocalCell s2.mem (Agent.cta ⟨0, [0]⟩) "symm_reduce_buffer" 0 _).cell (gemmDoneCell 0) = _
    rw [writeLocalCell_cell _ ⟨0, [0]⟩ _ _ _ (viewName_address_reduce 0 0 0),
      if_neg (by simp [gemmDoneCell])]
    exact hinit.1 0
  have hpre_props : ∀ x ∈ s16.history,
      x.program? ≠ some (consCta 0 p1) ∧ x.program?.isSome ∧
      (∀ ae ∈ x.event?, ae.2.releaseOf?.map Prod.fst ≠ some (.word (gemmDoneCell 0)) ∧
        ae.2.bump?.map Bump.counter ≠ some (.word (gemmDoneCell 0))) := by
    intro x hx
    simp only [s16, s16b, s16a, hhist15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
      s0, Launch.initial, List.nil_append, List.append_assoc, List.mem_append, List.mem_cons,
      List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        hx | rfl | rfl | rfl
    · refine ⟨by simp [Occurrence.program?, hne01_00.symm], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, hne01_00.symm], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emWaitGemm, Event.releaseOf?, Event.bump?]⟩
    · refine ⟨by simp [Occurrence.program?, hne01_00.symm], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, hne01_00.symm], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emPubTopk, Event.releaseOf?, Event.bump?, topkDoneCell, gemmDoneCell]⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emWaitGemm, Event.releaseOf?, Event.bump?]⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emPubTopk, Event.releaseOf?, Event.bump?, topkDoneCell, gemmDoneCell]⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emPollTopk, Event.releaseOf?, Event.bump?]⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emPollTopk, Event.releaseOf?, Event.bump?]⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emBarArrive, Event.releaseOf?, Event.bump?, gridWord, gemmDoneCell]⟩
    · obtain ⟨q, _, hpr, hev⟩ := htail_w x hx
      refine ⟨by rw [hpr]; simp [consCta], by rw [hpr]; rfl, fun ae hae => ?_⟩
      rcases hev ae hae with h | h <;> rw [h]
      · simp [emWaitGemm, Event.releaseOf?, Event.bump?]
      · simp [emBarArrive, Event.releaseOf?, Event.bump?, gridWord, gemmDoneCell]
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emBarPoll, Event.releaseOf?, Event.bump?, AccessKind.writes]⟩
    · refine ⟨by simp [Occurrence.program?, consCta], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
  obtain ⟨sc_tail, fin, hr_tail, hrace⟩ :=
    race_after_tail_cta01 hP rfl hd16 hpc16_01 hgm0_16 (by simp [s16, p1]) hpre_props
  exact hdrf _ fin (run_append hr_00 (run_append hr_10 (run_append hr_w
    (run_append (Run.cons hst_p1 (Run.cons hst_p2 (Run.cons hst_ar (Run.nil _)))) hr_tail)))) hrace

/-! ### Negative Control 3: Weakening poll load to `.atomic .gpu .relaxed` → `¬ DRF` on `symm_reduce_buffer` -/

/-- **Negative Control 3 (`relaxed_poll_not_drf`, parametric `2 ≤ P ≤ 2^31`):**
weakening `pollMode` from `.atomic .gpu .acquire` to `.atomic .gpu .relaxed` on the exact same
`ValidNonCoopInit` keeps `grid_barrier_ptr` atomic, yet breaks `DRF` on `symm_reduce_buffer[1]`
because CTA `(0, 1)`'s Barrier-1 `.release` update can form NO `SyncEdge` with any `.relaxed` poll! -/
theorem relaxed_poll_not_drf {P : Nat} (hP : 2 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    ¬ DRF (nonCoopLaunch P { pollMode := .atomic .gpu .relaxed, withPreBarrier := Bool.true } inp w) init := by
  have hP1 : 1 ≤ P := by omega
  let cfg : NonCoopCfg := { pollMode := .atomic .gpu .relaxed, withPreBarrier := Bool.true }
  let L := nonCoopLaunch P cfg inp w
  let p0 : Fin P := ⟨0, hP1⟩
  let p1 : Fin P := ⟨1, by omega⟩
  let s0 := L.initial init
  intro hdrf
  -- 1. All CTAs on rank 0 arrive at Barrier 1 (putting `p1` FIRST so its `localReduce` write is at index 2!)
  let rest0 : List (Fin P) := (List.finRange P).erase p1
  have hnd0 : (p1 :: rest0).Nodup := by
    rw [List.nodup_cons]
    exact ⟨(List.nodup_finRange P).not_mem_erase, (List.nodup_finRange P).erase p1⟩
  have hperm0 : (p1 :: rest0).Perm (List.finRange P) := (List.perm_cons_erase (List.mem_finRange p1)).symm
  have hsum0 : ((p1 :: rest0).map (fun q : Fin P => w4AddendVal P q.val)).sum = w4HighBit := by
    rw [(hperm0.map (fun q : Fin P => w4AddendVal P q.val)).sum_eq]
    exact list_sum_finRange_w4Addend hP1 hPmax
  obtain ⟨sc_p1, u0a, hr0a, hp0a, hd0a, hpc0a, hpc0a_o, hgr0a, hcell0a, hhist0a⟩ :=
    run_cta_to_bar1Poll (cfg := cfg) (inp := inp) (w := w) rfl (s := s0) (r := 0) (p := p1) (gval := 0)
      rfl (by simp [s0, Launch.initial, Machine.trace])
      (by simp [s0, Launch.initial, L, start_cons]) (hinit.1 0) (hinit.2.2 0)
  have hpc0a_rest : ∀ q ∈ rest0, u0a.pc (consCta 0 q) = some (.ready .waitGemm) := by
    intro q hq
    have hne : consCta 0 q ≠ consCta 0 p1 := fun h =>
      ((List.nodup_finRange P).mem_erase_iff).mp hq |>.1 (consCta_inj h).2
    rw [hpc0a_o _ hne]; simp [s0, Launch.initial, L, start_cons]
  have hgm0a : u0a.mem.cell (gemmDoneCell 0) = .of .nat 1 := by
    rw [hcell0a _ (by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord])]
    exact hinit.1 0
  obtain ⟨sc_r0, u1, hr1_r, hp1, hd1, hpc1_r, hpc1_o, hgr1, hcell1, tail1, hhist1, htail1⟩ :=
    run_list_to_bar1Poll hP1 hPmax (cfg := cfg) (inp := inp) (w := w) rfl 0 rest0
      ((List.nodup_finRange P).erase p1) hp0a hd0a hpc0a_rest hgm0a hgr0a
  have hsum_split : w4AddendVal P p1.val + (rest0.map (fun q => w4AddendVal P q.val)).sum = w4HighBit := by
    simpa [List.map_cons] using hsum0
  have hgr1_eq : u1.mem.cell (gridWord 0) = .of .nat w4HighBit := by
    simp only [Fin.val_zero, Nat.zero_add] at hgr1; rw [hgr1, hsum_split]
  -- 2. CTA (0, 0) exits bar1Poll (with `.relaxed`!) and publishes `topkDoneCell 0 := 1`!
  have hp0_mem : p0 ∈ rest0 := ((List.nodup_finRange P).mem_erase_iff).mpr
    ⟨by intro h; have := congrArg Fin.val h; simp [p0, p1] at this, List.mem_finRange p0⟩
  obtain ⟨old0, hpc1_0, _, hold0_lt⟩ := hpc1_r p0 hp0_mem
  have hflip0 : w4Polling old0 w4HighBit = Bool.false :=
    w4Polling_barrier1_done (by omega) (Nat.le_refl _) (by unfold w4HighBit; omega)
  let u2a := skipCfg cfg inp u1 0 p0 (.bar1Poll old0)
  have hst_p1 : step L u1 (.agent (consCta 0 p0)) u2a := step_skip hpc1_0 (by intro h; cases h) (by intro h; cases h)
  have hd2a : ∀ ae ∈ u2a.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1 (by simp [Occurrence.event?])
  have hf_p1 : Fire L u2a.toMachine (emBarPoll cfg 0 p0) u2a.mem [] (some (.of .nat w4HighBit)) := by
    have := Fire.load (l := L) (s := u2a.toMachine) (consCta 0 p0) (gridWord 0) cfg.pollMode
    simpa [u2a, hp1, hgr1_eq, emBarPoll] using this
  let kPoll1_r : List (Option MemCell) → NonCoopPC := fun res =>
    if w4Polling old0 (readNatRes res) then .bar1Poll old0
    else if p0.val = 0 then .pubTopk else .bar2Arrive
  let u2b := fireCfg u2a 0 p0 u2a.mem (emBarPoll cfg 0 p0) (kPoll1_r [some (.of .nat w4HighBit)])
  have hst_p2 : step L u2a (.agent (consCta 0 p0)) u2b := step_fire (k := kPoll1_r)
    (by simp [u2a, Function.update_self, nonCoopProgram, Next.cursor, kPoll1_r]) rfl (acc_barPoll cfg 0 p0)
    hd2a hp1 hf_p1
  have hd2b : ∀ ae ∈ u2b.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2a (by simp [Occurrence.event?, emBarPoll, isDirectEventM])
  let u2c := skipCfg cfg inp u2b 0 p0 .pubTopk
  have hst_pub1 : step L u2b (.agent (consCta 0 p0)) u2c :=
    step_skip (by simp [u2b, kPoll1_r, Function.update_self, hflip0, p0]) (by intro h; cases h) (by intro h; cases h)
  have hd2c : ∀ ae ∈ u2c.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2b (by simp [Occurrence.event?])
  have hf_pub : Fire L u2c.toMachine (emPubTopk 0 p0) (w.put u2c.mem (topkDoneCell 0) (.of .nat 1)) [] none := by
    simpa [u2c, emPubTopk, L, nonCoopLaunch] using
      Fire.store (l := L) (s := u2c.toMachine) (consCta 0 p0) (topkDoneCell 0) (.atomic .sys .release) (.of .nat 1)
  let u2 := fireCfg u2c 0 p0 (w.put u2c.mem (topkDoneCell 0) (.of .nat 1)) (emPubTopk 0 p0) .pollTopk0
  have hst_pub2 : step L u2c (.agent (consCta 0 p0)) u2 := step_fire (k := fun _ => .pollTopk0)
    (by simp [u2c, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_pubTopk 0 p0)
    hd2c rfl hf_pub
  have hd2 : ∀ ae ∈ u2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2c (by simp [Occurrence.event?, emPubTopk, isDirectEventM])
  have hr2 : Run L u1 _ u2 := Run.cons hst_p1 (Run.cons hst_p2 (Run.cons hst_pub1 (Run.cons hst_pub2 (Run.nil _))))
  -- 3. Run rank 1 completely to CTA (1, 1)'s `allreduce` reading `reduceCell 0 1`!
  have hpc2_r1 : ∀ p : Fin P, u2.pc (consCta 1 p) = some (.ready .waitGemm) := by
    intro p
    simp only [u2, u2c, u2b, u2a, Function.update_of_ne (show consCta 1 p ≠ consCta 0 p0 by simp [consCta])]
    rw [hpc1_o _ (fun _ _ => by simp [consCta]), hpc0a_o _ (by simp [consCta])]
    simp [s0, Launch.initial, L, start_cons]
  have hgm1_2 : u2.mem.cell (gemmDoneCell 1) = .of .nat 1 := by
    change (w.put u2c.mem (topkDoneCell 0) _).cell (gemmDoneCell 1) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    change u1.mem.cell (gemmDoneCell 1) = _
    rw [hcell1 _ (fun _ _ => by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord]),
        hcell0a _ (by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord])]
    exact hinit.1 1
  have hgr1_2 : u2.mem.cell (gridWord 1) = .of .nat 0 := by
    change (w.put u2c.mem (topkDoneCell 0) _).cell (gridWord 1) = _
    rw [w.read_other _ _ _ _ (by simp [gridWord, topkDoneCell])]
    change u1.mem.cell (gridWord 1) = _
    rw [hcell1 _ (fun _ _ => by simp [gridWord, reduceCell]) (by simp [gridWord]),
        hcell0a _ (by simp [gridWord, reduceCell]) (by simp [gridWord])]
    exact hinit.2.2 1
  obtain ⟨sc3, u3, hr3, _, _, _, _, tail3, hhist3, hlast3, htail3⟩ :=
    run_rank1_to_allreduce1 hP hPmax (cfg := cfg) (inp := inp) (w := w) rfl rfl hd2 hpc2_r1
      hgm1_2 (by simp [u2, w.read_same]) hgr1_2
  -- Index `2` is CTA (0, 1)'s `localReduce` write of `reduceCell 0 1`;
  -- Index `u3.history.length - 1` is CTA (1, 1)'s `allreduce` read of `reduceCell 0 1`!
  have hhist_full : u3.history =
      [.segment (consCta 0 p1) ∅ ∅, .issued (consCta 0 p1) (emWaitGemm 0 p1),
       .segment (consCta 0 p1) ∅ {reduceCell 0 1}, .issued (consCta 0 p1) (emBarArrive 0 p1)] ++
      (tail1 ++
       [.segment (consCta 0 p0) ∅ ∅, .issued (consCta 0 p0) (emBarPoll cfg 0 p0),
        .segment (consCta 0 p0) ∅ ∅, .issued (consCta 0 p0) (emPubTopk 0 p0)] ++ tail3) := by
    simp [hhist3, u2, u2c, u2b, u2a, hhist1, hhist0a, s0, Launch.initial, p1, List.append_assoc]
  -- Prove NO `DirectHB` edge EVER leaves `< 4` (CTA (0, 1)) into `≥ 4`!
  have hno_escape : ∀ a b, DirectHB L u3.history (reduceCell 0 1) a b → a < 4 → b < 4 := by
    intro a b hdir' ha
    obtain ⟨x, y, hx, hy, _, hkind⟩ := hdir'
    by_contra hb_ge; push Not at hb_ge
    have hx_cases : x = .segment (consCta 0 p1) ∅ ∅ ∨
        x = .issued (consCta 0 p1) (emWaitGemm 0 p1) ∨
        x = .segment (consCta 0 p1) ∅ {reduceCell 0 1} ∨
        x = .issued (consCta 0 p1) (emBarArrive 0 p1) := by
      rw [hhist_full, List.getElem?_append_left ha] at hx
      interval_cases a <;> simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx <;>
        subst hx
      · exact Or.inl rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inr (Or.inr (Or.inr rfl))
    have hy_mem : y ∈ tail1 ++
        [.segment (consCta 0 p0) ∅ ∅, .issued (consCta 0 p0) (emBarPoll cfg 0 p0),
         .segment (consCta 0 p0) ∅ ∅, .issued (consCta 0 p0) (emPubTopk 0 p0)] ++ tail3 := by
      rw [hhist_full, List.getElem?_append_right (by simpa using hb_ge)] at hy
      exact List.mem_of_getElem? hy
    -- Every occurrence `y` at index `≥ 4` has `program? ≠ some (consCta 0 p1)` and NO acquiring event on `gridWord 0`!
    have hy_props : y.program? ≠ some (consCta 0 p1) ∧ y.program?.isSome ∧
        (∀ ae ∈ y.event?, ∀ c m', ae.2.acquireOf? = some (c, m') → c = .word (gridWord 0) →
          m' = .atomic .gpu .relaxed ∨ m' = .atomic .gpu .release) ∧
        (∀ ae ∈ y.event?, ∀ cmp n m', ae.2 ≠ .wait (.word (gridWord 0)) cmp n m') := by
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hy_mem
      rcases hy_mem with (hy1 | (rfl | rfl | rfl | rfl)) | hy3
      · obtain ⟨q, hq, hpr, hev⟩ := htail1 y hy1
        have hne : q ≠ p1 := ((List.nodup_finRange P).mem_erase_iff).mp hq |>.1
        refine ⟨by rw [hpr]; intro h; exact hne (consCta_inj (Option.some.inj h)).2,
          by rw [hpr]; rfl, fun ae hae c m' hacq hc => ?_, fun ae hae cmp n m' hw => ?_⟩
        · rcases hev ae hae with h | h <;> rw [h] at hacq
          · simp [emWaitGemm, Event.acquireOf?] at hacq; rcases hacq with ⟨rfl, _⟩; simp [gemmDoneCell, gridWord] at hc
          · simp [emBarArrive, Event.acquireOf?] at hacq; rcases hacq with ⟨_, _, rfl⟩; exact Or.inr rfl
        · rcases hev ae hae with h | h <;> rw [h] at hw
          · simp [emWaitGemm, gemmDoneCell, gridWord] at hw
          · simp [emBarArrive] at hw
      · refine ⟨by simp [Occurrence.program?]; intro h; have := (consCta_inj h).2; simp [p0, p1] at this,
          rfl, fun _ h => by simp [Occurrence.event?] at h, fun _ h => by simp [Occurrence.event?] at h⟩
      · refine ⟨by simp [Occurrence.program?]; intro h; have := (consCta_inj h).2; simp [p0, p1] at this,
          rfl, fun ae hae c m' hacq _ => ?_, fun ae hae _ _ _ hw => ?_⟩
        · simp [Occurrence.event?] at hae; subst hae; simp [emBarPoll, cfg, Event.acquireOf?] at hacq
          rcases hacq with ⟨_, _, rfl⟩; exact Or.inl rfl
        · simp [Occurrence.event?] at hae; subst hae; simp [emBarPoll] at hw
      · refine ⟨by simp [Occurrence.program?]; intro h; have := (consCta_inj h).2; simp [p0, p1] at this,
          rfl, fun _ h => by simp [Occurrence.event?] at h, fun _ h => by simp [Occurrence.event?] at h⟩
      · refine ⟨by simp [Occurrence.program?]; intro h; have := (consCta_inj h).2; simp [p0, p1] at this,
          rfl, fun ae hae c m' hacq _ => ?_, fun ae hae _ _ _ hw => ?_⟩
        · simp [Occurrence.event?] at hae; subst hae; simp [emPubTopk, Event.acquireOf?, AccessKind.reads] at hacq
        · simp [Occurrence.event?] at hae; subst hae; simp [emPubTopk] at hw
      · obtain ⟨⟨q, hpr⟩, hev⟩ := htail3 y hy3
        refine ⟨by rw [hpr]; simp [consCta], by rw [hpr]; rfl,
          fun ae hae c m' hacq hc => False.elim ((hev ae hae).2.2 c m' hacq hc),
          fun ae hae cmp n m' hw => ?_⟩
        exact (hev ae hae).2.2 (.word (gridWord 0)) m' (by rw [hw]; rfl) rfl
    rcases hkind with ⟨ag, hpx, hpy⟩ | hround | ⟨_, _, _, hyd⟩ |
        ⟨ex, ey, c, m, hex, hey, hrel, _, hsync⟩ | hcnt | hm6 | hquiet
    · have hpx1 : x.program? = some (consCta 0 p1) := by rcases hx_cases with rfl | rfl | rfl | rfl <;> rfl
      rw [hpx1] at hpx; injection hpx with h1; subst h1; exact hy_props.1 hpy
    · obtain ⟨_, _, _, _, _, _, _, _, hros, _⟩ := hround; simp [L, nonCoopLaunch] at hros
    · cases hyd; simp [Occurrence.program?] at hy_props
    · rcases hx_cases with rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?] at hex <;> subst hex <;>
        simp [emWaitGemm, emBarArrive, Event.releaseOf?] at hrel
      rcases hrel with ⟨_, rfl, rfl⟩
      obtain ⟨c', m1, m2, hrel', hacq', hpairs⟩ := hsync
      simp [emBarArrive, Event.releaseOf?] at hrel'
      rcases hrel' with ⟨_, rfl, rfl⟩
      have hm2 := hy_props.2.2.1 ey hey (.word (gridWord 0)) m2 hacq' rfl
      rcases hm2 with rfl | rfl <;> simp [Mode.Pairs, MemOrder.acquires] at hpairs
    · obtain ⟨_, _, _, c, _, _, _, _, _, _, hsrc, hbump, hwait, _⟩ := hcnt
      rw [hx] at hsrc
      rcases hx_cases with rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?] at hsrc
      · rcases hsrc with ⟨_, rfl⟩; simp [emWaitGemm, Event.bump?] at hbump
      · rcases hsrc with ⟨_, rfl⟩; simp [emBarArrive, Event.bump?] at hbump
    · obtain ⟨_, _, _, hd⟩ := hm6.delivered; rw [hx] at hd
      rcases hx_cases with rfl | rfl | rfl | rfl <;> cases hd
    · obtain ⟨_, _, _, hd⟩ := hquiet.delivered; rw [hx] at hd
      rcases hx_cases with rfl | rfl | rfl | rfl <;> cases hd
  have hlen3 : 0 < tail3.length := by
    cases h : tail3 with
    | nil => simp [h] at hlast3
    | cons _ _ => simp
  have hlen_u3 : 4 < u3.history.length := by rw [hhist_full]; simp
  have hno_hb : ¬ HB L u3.history (reduceCell 0 1) 2 (u3.history.length - 1) := by
    have hmono : ∀ a b, HB L u3.history (reduceCell 0 1) a b → a < 4 → b < 4 := by
      intro a b h; induction h with
      | single e => exact hno_escape _ _ e
      | tail _ e ih => intro ha; exact hno_escape _ _ e (ih ha)
    intro hhb; have := hmono 2 (u3.history.length - 1) hhb (by omega); omega
  have hlast_u3 : u3.history[u3.history.length - 1]? =
      some (.segment (consCta 1 p1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}) := by
    rw [← List.getLast?_eq_getElem?, hhist3, List.getLast?_append_of_ne_nil _ (List.ne_nil_of_length_pos hlen3)]
    exact hlast3
  have h2 : u3.history[2]? = some (.segment (consCta 0 p1) ∅ {reduceCell 0 1}) := by
    rw [hhist_full]; rfl
  exact hdrf _ u3 (run_append hr0a (run_append hr1_r (run_append hr2 hr3)))
    ⟨2, u3.history.length - 1, _, _, reduceCell 0 1, .store, .load, .plain, .plain,
     by omega, h2, hlast_u3, by simp [Occurrence.access], by simp [Occurrence.access],
     Or.inl rfl, by simp [Mode.AtomicFor], hno_hb⟩

/-! ### Negative Control 4: Non-cleared `grid_barrier_ptr[0] = 2^31 - 1` → premature exit & `¬ DRF` -/

/-- Corrupted initial state identical to `ValidNonCoopInit` except `grid_barrier_ptr[0] = 2^31 - 1`
(not cleared to `0`). -/
def CorruptedGridBarInit (init : DistState) : Prop :=
  (∀ r : Fin 2, init.cell (gemmDoneCell r.val) = .of .nat 1) ∧
  (∀ r : Fin 2, init.cell (topkDoneCell r.val) = .of .nat 0) ∧
  init.cell (gridWord 0) = .of .nat (w4HighBit - 1) ∧
  init.cell (gridWord 1) = .of .nat 0

/-- **Negative Control 4 (`corrupted_barrier_init_not_drf`, parametric `2 ≤ P ≤ 2^31`):**
on the exact positive launch `nonCoopAtomicLaunch P inp w`, starting from a non-cleared
`grid_barrier_ptr[0] = 2^31 - 1` causes CTA `(0, 0)`'s single arrival to flip bit 31 immediately
(`(2^31 - 1) + (2^31 - (P - 1)) = 2^32 - P ∈ [2^31, 2^32)`), exiting Barrier 1 prematurely before
CTA `(0, 1)` writes `symm_reduce_buffer[1]`, and violating `DRF` on `symm_reduce_buffer[1]`. -/
theorem corrupted_barrier_init_not_drf {P : Nat} (hP : 2 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState}
    (hinit : CorruptedGridBarInit init) :
    ¬ DRF (nonCoopAtomicLaunch P inp w) init := by
  have hP1 : 1 ≤ P := by omega
  let cfg : NonCoopCfg := {}
  let L := nonCoopAtomicLaunch P inp w
  let p0 : Fin P := ⟨0, hP1⟩
  let p1 : Fin P := ⟨1, by omega⟩
  let s0 := L.initial init
  intro hdrf
  -- 1. CTA (0, 0) arrives at Barrier 1: old = 2^31 - 1, new = (2^31 - 1) + (2^31 - (P - 1))!
  obtain ⟨sc1, u1, hr1, hp1, hd1, hpc1, hpc1_o, hgr1, hcell1, hhist1⟩ :=
    run_cta_to_bar1Poll (cfg := cfg) (inp := inp) (w := w) rfl (s := s0) (r := 0) (p := p0)
      (gval := w4HighBit - 1) rfl (by simp [s0, Launch.initial, Machine.trace])
      (by simp [s0, Launch.initial, L, nonCoopAtomicLaunch, start_cons]) (hinit.1 0) hinit.2.2.1
  let cur0 := (w4HighBit - 1) + w4AddendVal P 0
  have hflip0 : w4Polling (w4HighBit - 1) cur0 = Bool.false := by
    apply w4Polling_barrier1_done (by unfold w4HighBit; omega)
    · simp only [cur0, w4AddendVal, ↓reduceIte]; unfold w4HighBit at hPmax ⊢; omega
    · simp only [cur0, w4AddendVal, ↓reduceIte]; unfold w4HighBit at hPmax ⊢; omega
  -- CTA (0, 0) PREMATURELY exits Barrier 1 and publishes `topkDoneCell 0 := 1`!
  let u2a := skipCfg cfg inp u1 0 p0 (.bar1Poll (w4HighBit - 1))
  have hst_p1 : step L u1 (.agent (consCta 0 p0)) u2a := step_skip hpc1 (by intro h; cases h) (by intro h; cases h)
  have hd2a : ∀ ae ∈ u2a.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd1 (by simp [Occurrence.event?])
  have hf_p1 : Fire L u2a.toMachine (emBarPoll cfg 0 p0) u2a.mem [] (some (.of .nat cur0)) := by
    have := Fire.load (l := L) (s := u2a.toMachine) (consCta 0 p0) (gridWord 0) cfg.pollMode
    simp only [Fin.val_zero] at hgr1
    simpa [u2a, hp1, hgr1, cur0, p0, emBarPoll] using this
  let kPoll1_c : List (Option MemCell) → NonCoopPC := fun res =>
    if w4Polling (w4HighBit - 1) (readNatRes res) then .bar1Poll (w4HighBit - 1)
    else if p0.val = 0 then .pubTopk else .bar2Arrive
  let u2b := fireCfg u2a 0 p0 u2a.mem (emBarPoll cfg 0 p0) (kPoll1_c [some (.of .nat cur0)])
  have hst_p2 : step L u2a (.agent (consCta 0 p0)) u2b := step_fire (k := kPoll1_c)
    (by simp [u2a, Function.update_self, nonCoopProgram, Next.cursor, kPoll1_c]) rfl (acc_barPoll cfg 0 p0)
    hd2a hp1 hf_p1
  have hd2b : ∀ ae ∈ u2b.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2a (by simp [Occurrence.event?, emBarPoll, isDirectEventM])
  let u2c := skipCfg cfg inp u2b 0 p0 .pubTopk
  have hst_pub1 : step L u2b (.agent (consCta 0 p0)) u2c :=
    step_skip (by simp [u2b, kPoll1_c, Function.update_self, hflip0, p0]) (by intro h; cases h) (by intro h; cases h)
  have hd2c : ∀ ae ∈ u2c.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2b (by simp [Occurrence.event?])
  have hf_pub : Fire L u2c.toMachine (emPubTopk 0 p0) (w.put u2c.mem (topkDoneCell 0) (.of .nat 1)) [] none := by
    simpa [u2c, emPubTopk, L, nonCoopAtomicLaunch, nonCoopLaunch] using
      Fire.store (l := L) (s := u2c.toMachine) (consCta 0 p0) (topkDoneCell 0) (.atomic .sys .release) (.of .nat 1)
  let u2 := fireCfg u2c 0 p0 (w.put u2c.mem (topkDoneCell 0) (.of .nat 1)) (emPubTopk 0 p0) .pollTopk0
  have hst_pub2 : step L u2c (.agent (consCta 0 p0)) u2 := step_fire (k := fun _ => .pollTopk0)
    (by simp [u2c, Function.update_self, nonCoopProgram, Next.cursor]) rfl (acc_pubTopk 0 p0)
    hd2c rfl hf_pub
  have hd2 : ∀ ae ∈ u2.trace, isDirectEventM ae.2 = Bool.true :=
    trace_directM_append hd2c (by simp [Occurrence.event?, emPubTopk, isDirectEventM])
  have hr2 : Run L u1 _ u2 := Run.cons hst_p1 (Run.cons hst_p2 (Run.cons hst_pub1 (Run.cons hst_pub2 (Run.nil _))))
  -- 2. Rank 1 runs completely to CTA (1, 1)'s `allreduce` reading `reduceCell 0 1`!
  have hpc2_r1 : ∀ p : Fin P, u2.pc (consCta 1 p) = some (.ready .waitGemm) := by
    intro p
    simp only [u2, u2c, u2b, u2a, Function.update_of_ne (show consCta 1 p ≠ consCta 0 p0 by simp [consCta])]
    rw [hpc1_o _ (by simp [consCta])]; simp [s0, Launch.initial, L, nonCoopAtomicLaunch, start_cons]
  have hgm1_2 : u2.mem.cell (gemmDoneCell 1) = .of .nat 1 := by
    change (w.put u2c.mem (topkDoneCell 0) _).cell (gemmDoneCell 1) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    change u1.mem.cell (gemmDoneCell 1) = _
    rw [hcell1 _ (by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord])]
    exact hinit.1 1
  have hgr1_2 : u2.mem.cell (gridWord 1) = .of .nat 0 := by
    change (w.put u2c.mem (topkDoneCell 0) _).cell (gridWord 1) = _
    rw [w.read_other _ _ _ _ (by simp [gridWord, topkDoneCell])]
    change u1.mem.cell (gridWord 1) = _
    rw [hcell1 _ (by simp [gridWord, reduceCell]) (by simp [gridWord])]
    exact hinit.2.2.2
  obtain ⟨sc3, u3, hr3, hp3, hd3, hpc3_r0, hgm0_3, tail3, hhist3, hlast3, htail3⟩ :=
    run_rank1_to_allreduce1 hP hPmax (cfg := cfg) (inp := inp) (w := w) rfl rfl hd2 hpc2_r1
      hgm1_2 (by simp [u2, w.read_same]) hgr1_2
  -- 3. Finish with CTA (0, 1) tail race!
  have hne01 : consCta 0 p1 ≠ consCta 0 p0 := by intro h; have := (consCta_inj h).2; simp [p0, p1] at this
  have hpc3_01 : u3.pc (consCta 0 p1) = some (.ready .waitGemm) := by
    rw [hpc3_r0 _ rfl]
    simp only [u2, u2c, u2b, u2a, Function.update_of_ne hne01]
    rw [hpc1_o _ hne01]; simp [s0, Launch.initial, L, nonCoopAtomicLaunch, start_cons]
  have hgm0_u3 : u3.mem.cell (gemmDoneCell 0) = .of .nat 1 := by
    rw [hgm0_3]
    change (w.put u2c.mem (topkDoneCell 0) _).cell (gemmDoneCell 0) = _
    rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
    change u1.mem.cell (gemmDoneCell 0) = _
    rw [hcell1 _ (by simp [gemmDoneCell, reduceCell]) (by simp [gemmDoneCell, gridWord])]
    exact hinit.1 0
  have hlen3 : 0 < tail3.length := by
    cases h : tail3 with
    | nil => simp [h] at hlast3
    | cons _ _ => simp
  have hlast_u3 : u3.history.getLast? =
      some (.segment (consCta 1 p1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}) := by
    rw [hhist3, List.getLast?_append_of_ne_nil _ (List.ne_nil_of_length_pos hlen3)]
    exact hlast3
  have hpre_props : ∀ x ∈ u3.history,
      x.program? ≠ some (consCta 0 p1) ∧ x.program?.isSome ∧
      (∀ ae ∈ x.event?, ae.2.releaseOf?.map Prod.fst ≠ some (.word (gemmDoneCell 0)) ∧
        ae.2.bump?.map Bump.counter ≠ some (.word (gemmDoneCell 0))) := by
    intro x hx
    simp only [hhist3, u2, u2c, u2b, u2a, hhist1, s0, Launch.initial, List.nil_append,
      List.cons_append, List.mem_cons] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hx
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emWaitGemm, Event.releaseOf?, Event.bump?]⟩
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emBarArrive, Event.releaseOf?, Event.bump?, gridWord, gemmDoneCell]⟩
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emBarPoll, Event.releaseOf?, Event.bump?, AccessKind.writes]⟩
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun _ h => by simp [Occurrence.event?] at h⟩
    · refine ⟨by simp [Occurrence.program?, hne01.symm], rfl, fun ae h => by
        simp [Occurrence.event?] at h; subst h; simp [emPubTopk, Event.releaseOf?, Event.bump?, topkDoneCell, gemmDoneCell]⟩
    · obtain ⟨⟨q, hpr⟩, hev⟩ := htail3 x hx
      exact ⟨by rw [hpr]; simp [consCta], by rw [hpr]; rfl,
        fun ae hae => ⟨(hev ae hae).1, (hev ae hae).2.1⟩⟩
  obtain ⟨sc_tail, fin, hr_tail, hrace⟩ :=
    race_after_tail_cta01 hP hp3 hd3 hpc3_01 hgm0_u3 hlast_u3 hpre_props
  exact hdrf _ fin (run_append hr1 (run_append hr2 (run_append hr3 hr_tail))) hrace

/-- `expectedNonCoopOutput` is definitionally equal to signed S7.3 `Reference.output`. -/
theorem expectedNonCoopOutput_eq_reference {P : Nat} (inp : NonCoopInputs P)
    (dst : Fin 2) (p : Fin P) :
    expectedNonCoopOutput inp dst p =
      Reference.output (nonCoopOrder P) (fun r _ k c => inp r k c) dst (0, p) := rfl

/-- **Software nearest-even BF16 coordinate exactness** for `nonCoopAtomicLaunch` under explicit
representability hypotheses (`Reference.exact_bf16_coordinate`; software reference only, no
hardware FP rounding claim). -/
theorem nonCoopAtomic_bf16_exact {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (vals : Fin 2 → Fin 2 → Fin P → Rat) (w : CellWrites) {init : DistState}
    (hinit : ValidNonCoopInit init)
    {sched : Schedule} {final : Config NonCoopPC}
    (hrun : Run (nonCoopAtomicLaunch P (fun r k p => (vals r k p : ℝ)) w)
      ((nonCoopAtomicLaunch P (fun r k p => (vals r k p : ℝ)) w).initial init) sched final)
    (hcomp : Complete final)
    (dst : Fin 2) (p : Fin P)
    (words : Fin 2 → Fin 2 → VeriTile.Bench.T05.BF16.Word)
    (hfin : ∀ q j, (words q j).toRat? = some (vals q j p))
    (hloc : ∀ q, VeriTile.Bench.T05.BF16.Representable (vals q 0 p + vals q 1 p))
    (htot : VeriTile.Bench.T05.BF16.Representable
      ((vals 0 0 p + vals 0 1 p) + (vals 1 0 p + vals 1 1 p))) :
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      final.mem.cell (outCell dst.val p.val) = MemCell.real (z : ℝ) := by
  have hpost := nonCoopAtomic_post hP hPmax (fun r k p => (vals r k p : ℝ)) w hinit hrun hcomp
  obtain ⟨z, hz_eq, hz_ref⟩ :=
    Reference.exact_bf16_coordinate (tokens := 1) (cols := P)
      (fun r _ k c => vals r k c) dst 0 p words hfin hloc htot
  refine ⟨z, hz_eq, ?_⟩
  rw [hpost.1 dst p, hz_ref]
  rfl

/-! ### Axiom and trust-assumption pins -/

#axiomsClean plain_poll_not_drf
#axiomsClean no_pre_barrier_not_drf
#axiomsClean relaxed_poll_not_drf
#axiomsClean corrupted_barrier_init_not_drf
#axiomsClean expectedNonCoopOutput_eq_reference
#axiomsClean nonCoopAtomic_bf16_exact

/--
info: Trust assumptions used by plain_poll_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions plain_poll_not_drf
/--
info: Trust assumptions used by no_pre_barrier_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions no_pre_barrier_not_drf
/--
info: Trust assumptions used by relaxed_poll_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions relaxed_poll_not_drf
/--
info: Trust assumptions used by corrupted_barrier_init_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions corrupted_barrier_init_not_drf
/--
info: Trust assumptions used by expectedNonCoopOutput_eq_reference:
  none
-/
#guard_msgs in #print_trust_assumptions expectedNonCoopOutput_eq_reference
/--
info: Trust assumptions used by nonCoopAtomic_bf16_exact:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_bf16_exact

end VeriTile.Bench.MoeReduceAR.NonCooperative
