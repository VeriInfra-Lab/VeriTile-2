import bench.dist.tutorials.T06.Proofs.FallbackBarrierNLaunch

/-! #1814: Symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) single-round K15/K16
fallback barrier happens-before proof (`k15CursorLaunchN_barrier_hb_aux`),
general `N`-rank 5-hop HB combiner (`k15_five_hop_hbN`), and symbolic-`N`
completion theorem (`k15CursorLaunchN_completes_aux`).

Sits **beside** the unchanged signed fixed-configuration (`N = 2`) rows in
`FallbackBarrier.lean`. -/

namespace VeriTile.Bench.T06.Proofs.FallbackBarrierN

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T06.Proofs.FallbackBarrier (stmtsAssignOnly cutsAssignOnly)
open private prepareLocal blockAgree_empty_of_sameLocal enterDist
  from VeriTile.Staging.Dist.TritonDistProgram
open private k15Body cuts from tests.lean.dist.TritonDistRegions
open private prepare_agree blockAgree_trans fireGroup_frame
  from tests.lean.dist.K15CursorLaunch
open private stmtsFoot_writes_empty_of_assignOnly
  from bench.dist.tutorials.T06.Proofs.FallbackBarrier
open private ViewName.spaceAt ViewName.tagOf ViewName.unpack ViewName.threadSpace
  from VeriTile.Dist.State
open private bumpMem from VeriTile.Dist.Exec

/-! ## 1. Arithmetic and `Finset.sum` helpers for `N`-lane CTA phase counters -/

/-- Number of CTA phase arrivals (`0`, `1`, or `2`) contributed by a lane with
`f` fired events in one K15 round. -/
def phaseContrib (f : Nat) : Nat :=
  if f ≤ 2 then 0 else if f ≤ 6 then 1 else 2

theorem phaseContrib_le_two (f : Nat) : phaseContrib f ≤ 2 := by
  unfold phaseContrib; split_ifs <;> omega

theorem phaseContrib_le_one {f : Nat} (hf : f ≤ 6) : phaseContrib f ≤ 1 := by
  unfold phaseContrib; split_ifs <;> omega

theorem sum_update_add {N : Nat} (g : Fin N → Nat) (u₀ : Fin N) (δ : Nat) :
    (∑ u : Fin N, if u = u₀ then g u + δ else g u) = (∑ u : Fin N, g u) + δ := by
  have h1 := Finset.add_sum_erase Finset.univ (fun u : Fin N => if u = u₀ then g u + δ else g u)
    (Finset.mem_univ u₀)
  have h2 := Finset.add_sum_erase Finset.univ g (Finset.mem_univ u₀)
  have heq : ∑ u ∈ Finset.univ.erase u₀, (if u = u₀ then g u + δ else g u) =
      ∑ u ∈ Finset.univ.erase u₀, g u := by
    apply Finset.sum_congr rfl
    intro u hu
    have hne : u ≠ u₀ := (Finset.mem_erase.mp hu).1
    simp [hne]
  rw [← h1, ← h2, heq]
  simp only [↓reduceIte]
  omega

theorem sum_update_same {N : Nat} (g : Fin N → Nat) (u₀ : Fin N) (v : Nat) (hv : v = g u₀) :
    (∑ u : Fin N, if u = u₀ then v else g u) = ∑ u : Fin N, g u := by
  apply Finset.sum_congr rfl
  intro u _
  by_cases h : u = u₀
  · subst h; simp [hv]
  · simp [h]

theorem eq_of_le_of_sum_ge {N c : Nat} {g : Fin N → Nat}
    (hle : ∀ u, g u ≤ c) (hsum : c * N ≤ ∑ u : Fin N, g u) (v : Fin N) :
    g v = c := by
  by_contra hne
  have hlt : g v < c := Nat.lt_of_le_of_ne (hle v) hne
  have hrest : ∑ u ∈ Finset.univ.erase v, g u ≤ ∑ _u ∈ Finset.univ.erase v, c :=
    Finset.sum_le_sum fun u _ => hle u
  have hcard : (Finset.univ.erase v : Finset (Fin N)).card = N - 1 := by
    simp [Finset.card_erase_of_mem]
  have htot := Finset.add_sum_erase Finset.univ g (Finset.mem_univ v)
  simp only [Finset.sum_const, smul_eq_mul, hcard] at hrest
  have hpos : 0 < N := Fin.pos v
  have hmul : (N - 1) * c + c = c * N := by
    cases N with
    | zero => omega
    | succ m => simp [Nat.mul_comm, Nat.mul_add]
  omega

/-! ## 2. General symbolic-`N` K15 round HB combiner (RoundEdge + SyncEdge + PO) -/

theorem po_hbN {P} {l : Launch P} {h : History} {p : Addr} {a : Agent} {i j : Nat}
    (hij : i < j)
    (hi : (h[i]? >>= Occurrence.program?) = some a)
    (hj : (h[j]? >>= Occurrence.program?) = some a) :
    HB l h p i j := by
  obtain ⟨x, hx, hpx⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, hpy⟩ := Option.bind_eq_some_iff.mp hj
  exact .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

theorem po_le_hbN {P} {l : Launch P} {h : History} {p : Addr} {a : Agent} {i j k : Nat}
    (hij : i ≤ j)
    (hi : (h[i]? >>= Occurrence.program?) = some a)
    (hj : (h[j]? >>= Occurrence.program?) = some a)
    (hjk : HB l h p j k) :
    HB l h p i k := by
  rcases Nat.eq_or_lt_of_le hij with rfl | hlt
  · exact hjk
  · exact (po_hbN hlt hi hj).trans hjk

theorem hb_po_leN {P} {l : Launch P} {h : History} {p : Addr} {a : Agent} {i j k : Nat}
    (hij : HB l h p i j)
    (hjk : j ≤ k)
    (hj : (h[j]? >>= Occurrence.program?) = some a)
    (hk : (h[k]? >>= Occurrence.program?) = some a) :
    HB l h p i k := by
  rcases Nat.eq_or_lt_of_le hjk with rfl | hlt
  · exact hij
  · exact hij.trans (po_hbN hlt hj hk)

/-- Count of arrivals of `who` on `phaseCounterN r epoch` in `h.take n`. -/
def phaseArrivalsN {N : Nat} (h : History) (r : Fin N) (epoch n : Nat) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧
      ae.2.bump? = some ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩))

private theorem k15_cta_round_hbN {P} {l : Launch P} {h : History} {p : Addr}
    {N : Nat} {r t₁ t₂ : Fin N} {epoch k i j : Nat}
    (hroster : l.roster (phaseCounterN r epoch) = some (k15CtaRosterN N r))
    (hinit : l.initialCount (phaseCounterN r epoch) = 0)
    (hk : 0 < k) (hij : i < j)
    (hi : (h[i]? >>= Occurrence.event?) =
      some (laneAgentN r t₁, .bump ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩))
    (hj : (h[j]? >>= Occurrence.event?) =
      some (laneAgentN r t₂, .wait (phaseCounterN r epoch) .ge (k * N) (.atomic .cta .acquire)))
    (honly : ∀ x ∈ h.take j, ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = phaseCounterN r epoch →
      ae.1 ∈ k15CtaRosterN N r ∧
      ae.2 = .bump ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩)
    (harrI : phaseArrivalsN h r epoch (i + 1) (laneAgentN r t₁) = k)
    (harrAll : ∀ u : Fin N, k ≤ phaseArrivalsN h r epoch j (laneAgentN r u)) :
    HB l h p i j := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp hj
  refine .single ⟨x, y, hx, hy, hij, Or.inr (Or.inl ?_)⟩
  refine ⟨phaseCounterN r epoch, laneAgentN r t₁, laneAgentN r t₂,
    .atomic .cta .release, .atomic .cta .acquire, k15CtaRosterN N r, k,
    trivial, hroster, k15CtaRosterN_nodup N r,
    mem_k15CtaRosterN_iff.mpr ⟨t₁, rfl⟩, mem_k15CtaRosterN_iff.mpr ⟨t₂, rfl⟩,
    hinit, hk, hij, hi, ?_, honly, ⟨harrI, ?_⟩, ?_⟩
  · simpa [k15CtaRosterN_length] using hj
  · intro who hmem
    obtain ⟨u, rfl⟩ := mem_k15CtaRosterN_iff.mp hmem
    exact harrAll u
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, Agent.cta?]

private theorem k15_flag_sync_hbN {P} {l : Launch P} {h : History} {p : Addr}
    {N : Nat} {r₁ r₂ : Fin N} {base target i j : Nat}
    (hij : i < j)
    (hi : (h[i]? >>= Occurrence.event?) =
      some (laneAgentN r₁ r₂, .access .store (flagAddrN r₂ (base + r₁.val)) (.atomic .sys .release)))
    (hj : (h[j]? >>= Occurrence.event?) =
      some (laneAgentN r₂ r₁, .wait (.word (flagAddrN r₂ (base + r₁.val))) .eq target (.atomic .sys .acquire)))
    (hnoWrite : ∀ m x, i < m → m < j → h[m]? = some x →
      x.extendsRelease (.word (flagAddrN r₂ (base + r₁.val)))) :
    HB l h p i j := by
  have hedge : SyncEdge l.reach p
      (laneAgentN r₁ r₂, .access .store (flagAddrN r₂ (base + r₁.val)) (.atomic .sys .release))
      (laneAgentN r₂ r₁, .wait (.word (flagAddrN r₂ (base + r₁.val))) .eq target (.atomic .sys .acquire)) :=
    ⟨.word (flagAddrN r₂ (base + r₁.val)), .atomic .sys .release, .atomic .sys .acquire,
      rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
  have hrf : ReadsFrom h i j (.word (flagAddrN r₂ (base + r₁.val))) :=
    ⟨hij, hnoWrite, by simp [Counter.IsBarrier]⟩
  exact SyncEdge.hb_of_readsFrom hedge hi hj rfl hrf

private theorem phaseArrivalsN_take_succ {N : Nat} {h : History} {r : Fin N} {epoch n : Nat}
    {who : Agent} {x : Occurrence} (hget : h[n]? = some x) :
    phaseArrivalsN h r epoch (n + 1) who =
      phaseArrivalsN h r epoch n who +
        (([x].filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧
            ae.2.bump? = some ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩))) := by
  unfold phaseArrivalsN
  rw [List.take_add_one, hget]
  simp

private theorem phaseArrivalsN_eq_of_indices {N : Nat} {h : History} {r l : Fin N} {epoch n : Nat}
    {idxs : List Nat}
    (hnodup : idxs.Nodup)
    (hbound : ∀ k ∈ idxs, k < h.length)
    (hmem : ∀ k < h.length,
      (∃ x, h[k]? = some x ∧ ∃ ae ∈ x.event?,
        ae.1 = laneAgentN r l ∧
        ae.2.bump? = some ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩) ↔
      k ∈ idxs) :
    phaseArrivalsN h r epoch n (laneAgentN r l) = (idxs.filter (fun k => decide (k < n))).length := by
  induction n with
  | zero => simp [phaseArrivalsN]
  | succ m ih =>
      by_cases hlt : m < h.length
      · have hx : h[m]? = some h[m] := List.getElem?_eq_getElem hlt
        rw [phaseArrivalsN_take_succ hx, ih]
        have hstep :
            (([h[m]].filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = laneAgentN r l ∧
                ae.2.bump? = some ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩))) =
            if m ∈ idxs then 1 else 0 := by
          cases hxev : h[m].event? with
          | none =>
              have hnot : m ∉ idxs := by
                intro hm
                obtain ⟨x', hx', ae, hae, _, _⟩ := (hmem m hlt).mpr hm
                rw [hx, Option.some.injEq] at hx'; subst hx'; simp [hxev] at hae
              simp [hxev, hnot]
          | some ae =>
              by_cases hmatch : ae.1 = laneAgentN r l ∧
                  ae.2.bump? = some ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩
              · have hin : m ∈ idxs := (hmem m hlt).mp ⟨h[m], hx, ae, by simp [hxev], hmatch.1, hmatch.2⟩
                simp [hxev, hmatch, hin]
              · have hnot : m ∉ idxs := by
                  intro hm
                  obtain ⟨x', hx', ae', hae', h1, h2⟩ := (hmem m hlt).mpr hm
                  rw [hx, Option.some.injEq] at hx'; subst hx'
                  simp only [hxev, Option.mem_def, Option.some.injEq] at hae'; subst hae'
                  exact hmatch ⟨h1, h2⟩
                simp [hxev, hmatch, hnot]
        rw [hstep]
        clear hstep ih hmem hx hlt hbound
        induction idxs with
        | nil => simp
        | cons a rest ihlist =>
            obtain ⟨haNotMem, hnodupRest⟩ := List.nodup_cons.mp hnodup
            have hih := ihlist hnodupRest
            by_cases hma : m = a
            · subst hma
              have h1 : decide (m < m + 1) = Bool.true := decide_eq_true (by omega)
              have h2 : decide (m < m) = Bool.false := decide_eq_false (by omega)
              simp only [List.filter_cons, h1, h2, ↓reduceIte, Bool.false_eq_true,
                List.length_cons, List.mem_cons, true_or, haNotMem] at hih ⊢
              omega
            · by_cases hal : a < m
              · have h1 : decide (a < m + 1) = Bool.true := decide_eq_true (by omega)
                have h2 : decide (a < m) = Bool.true := decide_eq_true hal
                simp only [List.filter_cons, h1, h2, ↓reduceIte, List.length_cons,
                  List.mem_cons, hma, false_or]
                omega
              · have h1 : decide (a < m + 1) = Bool.false := decide_eq_false (by omega)
                have h2 : decide (a < m) = Bool.false := decide_eq_false hal
                simp only [List.filter_cons, h1, h2, Bool.false_eq_true, ↓reduceIte,
                  List.mem_cons, hma, false_or]
                exact hih
      · have htake : h.take (m + 1) = h.take m := by
          rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
        unfold phaseArrivalsN at ih ⊢
        rw [htake, ih]
        have hfilt : idxs.filter (fun k => decide (k < m + 1)) = idxs.filter (fun k => decide (k < m)) := by
          apply List.filter_congr
          intro a ha
          have hal : a < h.length := hbound a ha
          simp [show a < m by omega, show a < m + 1 by omega]
        rw [hfilt]

theorem count_append_eventN {P} {l : Launch P} {s : Machine} {a : Agent} {e : Emission}
    {N : Nat} {r : Fin N} {epoch : Nat} :
    let m' : Machine := { s with history := s.history ++ [.issued a e] }
    (m'.count? l.initialCount (phaseCounterN r epoch)) =
      (s.count? l.initialCount (phaseCounterN r epoch)).map (fun n =>
        match e.event.bump? with
        | some b => if b.counter = phaseCounterN r epoch then b.op.apply n b.amount else n
        | none => n) := by
  dsimp only
  simp only [Machine.count?, Machine.trace, List.filterMap_append, List.filterMap_cons,
    List.filterMap_nil, Occurrence.event?, phaseCounterN, Counter.value, List.foldl_append,
    List.foldl_cons, List.foldl_nil, Option.map_some]
  cases hb : e.event.bump? with
  | none => simp
  | some b =>
      by_cases hcb : b.counter = Counter.phase ⟨r.val, [0]⟩ epoch <;> simp [hcb]

theorem count_append_segmentN {P} {l : Launch P} {s : Machine} {mem' : DistState} {a : Agent}
    {rd wr : Set Addr} {N : Nat} {r : Fin N} {epoch : Nat} :
    ({ mem := mem', history := s.history ++ [.segment a rd wr], pending := s.pending } : Machine).count?
      l.initialCount (phaseCounterN r epoch) =
    s.count? l.initialCount (phaseCounterN r epoch) := by
  simp [Machine.count?, Machine.trace, List.filterMap_append, Occurrence.event?, phaseCounterN]

theorem fireGroup_singleton_invN {P} {l : Launch P} {a : Agent} {s final : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (hfg : FireGroup l a s [e] final vs) :
    ∃ v, vs = [v] ∧ final.history = s.history ++ [.issued a e] ∧
      Fire l s e final.mem final.pending v := by
  cases hfg with
  | cons _ _ _ fire rest =>
      cases rest with
      | nil => exact ⟨_, rfl, rfl, fire⟩

theorem fire_store_cell_sameN {P} {l : Launch P} {s : Machine} {a : Agent} {p : Addr}
    {m : Mode} {v : MemCell} {mem : DistState} {pend : List Outstanding} {rv : Option MemCell}
    (hf : Fire l s ⟨a, .access .store p m, .store v⟩ mem pend rv) :
    mem.cell p = v := by
  cases hf with
  | store => exact l.cells.read_same s.mem p v

theorem fire_store_cell_otherN {P} {l : Launch P} {s : Machine} {a : Agent} {p p' : Addr}
    {m : Mode} {v : MemCell} {mem : DistState} {pend : List Outstanding} {rv : Option MemCell}
    (hf : Fire l s ⟨a, .access .store p m, .store v⟩ mem pend rv)
    (hne : p' ≠ p) :
    mem.cell p' = s.mem.cell p' := by
  cases hf with
  | store => exact l.cells.read_other s.mem p p' v hne

theorem fire_wait_memN {P} {l : Launch P} {s : Machine} {a : Agent} {c : Counter}
    {cmp : Cmp} {n : Nat} {m : Mode} {mem : DistState} {pend : List Outstanding} {rv : Option MemCell}
    (hf : Fire l s ⟨a, .wait c cmp n m, .noValue⟩ mem pend rv) :
    mem = s.mem ∧ pend = s.pending ∧ ∃ old, s.count? l.initialCount c = some old ∧ cmp.holds old n := by
  cases hf with
  | wait _ _ _ _ _ old hread hcmp => exact ⟨rfl, rfl, old, hread, hcmp⟩

theorem fire_phase_bump_memN {P} {l : Launch P} {s : Machine} {a : Agent} {cta : Cta} {epoch : Nat}
    {op : SignalOp} {n : Nat} {m : Mode} {mem : DistState} {pend : List Outstanding} {rv : Option MemCell}
    (hf : Fire l s ⟨a, .bump ⟨.phase cta epoch, op, n, m⟩, .noValue⟩ mem pend rv) :
    mem = s.mem ∧ pend = s.pending := by
  cases hf with
  | bump => exact ⟨by simp [bumpMem], rfl⟩

private theorem agentProgramLocal_finish_of_cuts0N {N : Nat} {r l : Fin N} {c : Cursor}
    {σ : DistState} {s₀ : BlockState}
    (hrf : c.ReadFree)
    (hagree : BlockAgree ∅ s₀ (σ.view (laneAgentN r l)))
    (hcuts : cuts (k15LaneArgsN N r l) c s₀ 0 = some [])
    (hassign : cutsAssignOnly (k15LaneArgsN N r l) c s₀ 0 = some Bool.true) :
    (∀ p, p ∈ ((agentProgramLocal (k15LaneArgsN N r l)).segment c).writes σ → False) ∧
    (∀ σ', ((agentProgramLocal (k15LaneArgsN N r l)).segment c).run σ = some σ' →
      (∀ p, σ'.cell p = σ.cell p) ∧
      (∀ (r' l' : Fin N), laneAgentN r' l' ≠ laneAgentN r l →
        DistState.SameLocal (laneAgentN r' l') σ σ')) ∧
    (agentProgramLocal (k15LaneArgsN N r l)).next c σ = .finish := by
  unfold cuts at hcuts
  obtain ⟨prep, hprep, hguard⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨_, hnone', _⟩ := Option.bind_eq_some_iff.mp hguard
  have hnone : prep.next = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone')
  unfold cutsAssignOnly at hassign
  simp only [Bind.bind, hprep, hnone', Option.bind_some, Pure.pure,
    Option.some.injEq] at hassign
  obtain ⟨prep', hprep', hnext', hcode', -, -⟩ :=
    prepare_agree (k15LaneArgsN_byteRangeRespects N r l) hrf hagree hprep
  have hpl : prepareLocal (k15LaneArgsN N r l) c σ = some prep' := hprep'
  have hent : enterDist (k15LaneArgsN N r l) c σ = some σ := by simp [enterDist, hrf.1]
  have hcodeA' : stmtsAssignOnly prep'.evaluated.code = Bool.true := hcode'.symm ▸ hassign
  have hwr : ((agentProgramLocal (k15LaneArgsN N r l)).segment c).writes σ = ∅ := by
    unfold agentProgramLocal; dsimp only
    rw [hpl, hent]
    ext p
    simp [Segment.ofStmts, stmtsFoot_writes_empty_of_assignOnly hcodeA']
  refine ⟨fun p hp => by rw [hwr] at hp; exact hp, fun σ' hrun => ?_, ?_⟩
  · have hsound := agentProgramLocal_segment_footprintSound_of_readFree
      (c := ⟨r.val, [0]⟩) rfl (k15LaneArgsN_byteRangeRespects N r l) hrf
    refine ⟨fun p => hsound.frame σ σ' hrun p (by rw [hwr]; exact id), fun r' l' hne => ?_⟩
    obtain ⟨-, conf⟩ := hsound.confined σ σ' hrun
    exact conf (laneAgentN r' l')
      (by simpa [agentProgramLocal, k15LaneArgsN, Agent.within] using hne)
      (by simpa [agentProgramLocal, k15LaneArgsN, Agent.within] using hne.symm)
  · unfold agentProgramLocal; dsimp only
    rw [hpl, Option.bind_some, hnext', hnone]

theorem fire_cell_eq_of_nonwritingN {P} {l : Launch P} {s : Machine} {e : Emission}
    {mem : DistState} {pend : List Outstanding} {rv : Option MemCell} {p : Addr}
    (hf : Fire l s e mem pend rv)
    (hno : ∀ m, e.event ≠ .access .store p m)
    (hnou : ∀ m, e.event ≠ .access .update p m)
    (hnoi : ∀ t, e.event ≠ .initiate t)
    (hnob : ∀ b, e.event ≠ .bump b) :
    mem.cell p = s.mem.cell p := by
  cases hf with
  | store _ p' _ _ =>
      by_cases hp : p = p'
      · subst hp; exact absurd rfl (hno _)
      · exact l.cells.read_other s.mem p' p _ hp
  | load => rfl
  | update _ p' _ _ =>
      by_cases hp : p = p'
      · subst hp; exact absurd rfl (hnou _)
      · exact l.cells.read_other s.mem p' p _ hp
  | wait => rfl
  | bump => exact absurd rfl (hnob _)
  | discardAdd => exact absurd rfl (hnob _)
  | initiate => exact absurd rfl (hnoi _)
  | fence => rfl

theorem k15EmN_extendsRelease {N epoch target : Nat} {r l : Fin N} {k : Fin 8} {p : Addr}
    (h0 : k.val = 0 → flagAddrN l (0 + r.val) ≠ p)
    (h4 : k.val = 4 → flagAddrN l (N + r.val) ≠ p) :
    (Occurrence.issued (laneAgentN r l) (k15RoundEmN N epoch target r l k)).extendsRelease (.word p) := by
  intro ak m hacc hw
  fin_cases k
  · have hne := h0 rfl
    simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses] at hacc
    exact absurd hacc.2.1.symm (by simpa [zero_add] using hne)
  · simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses] at hacc
    rcases hacc with ⟨rfl, _, _⟩
    simp [AccessKind.writes] at hw
  · simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses, phaseCounterN] at hacc
  · simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses, phaseCounterN] at hacc
  · have hne := h4 rfl
    simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses] at hacc
    exact absurd hacc.2.1.symm hne
  · simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses] at hacc
    rcases hacc with ⟨rfl, _, _⟩
    simp [AccessKind.writes] at hw
  · simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses, phaseCounterN] at hacc
  · simp [Occurrence.access, k15RoundEmN, k15RoundGroupsN, Event.accesses, phaseCounterN] at hacc

theorem segment_extendsReleaseN {a : Agent} {rd wr : Set Addr} {p : Addr} (h : p ∉ wr) :
    (Occurrence.segment a rd wr).extendsRelease (.word p) := by
  intro ak m hacc hw
  cases ak <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
  exact absurd hacc h

/-- General symbolic-`N` 5-hop K15 barrier HB combiner: given a completed K15 round
(epoch `epoch`, target `target`) on `N` ranks (`r, l : Fin N`), any occurrence of `(r₁, t₁)`
at or before `pos r₁ t₁ 2` happens-before any occurrence of `(r₂, t₂)` at or after `pos r₂ t₂ 7`
on every address `p : Addr`. -/
theorem k15_five_hop_hbN {P} {l : Launch P} {h : History} {p : Addr}
    {N epoch target : Nat}
    (hroster : ∀ r : Fin N, l.roster (phaseCounterN r epoch) = some (k15CtaRosterN N r))
    (hinit : ∀ r : Fin N, l.initialCount (phaseCounterN r epoch) = 0)
    (pos : Fin N → Fin N → Fin 8 → Nat)
    (hposLt : ∀ r la k, pos r la k < h.length)
    (hposMono : ∀ r la (k₁ k₂ : Fin 8), k₁.val < k₂.val → pos r la k₁ < pos r la k₂)
    (hposIss : ∀ r la k,
      h[pos r la k]? = some (.issued (laneAgentN r la) (k15RoundEmN N epoch target r la k)))
    (honlyBump : ∀ r : Fin N, ∀ idx < h.length, ∀ x, h[idx]? = some x →
      ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = phaseCounterN r epoch →
        ∃ la : Fin N, (idx = pos r la ⟨2, by omega⟩ ∨ idx = pos r la ⟨6, by omega⟩) ∧
          ae = (laneAgentN r la, .bump ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩))
    (hwait0 : ∀ r la t : Fin N, pos r t ⟨2, by omega⟩ < pos r la ⟨3, by omega⟩)
    (hwait1 : ∀ r la t : Fin N, pos r t ⟨6, by omega⟩ < pos r la ⟨7, by omega⟩)
    (hld1 : ∀ r la : Fin N, pos la r ⟨4, by omega⟩ < pos r la ⟨5, by omega⟩)
    (hnoWrite1 : ∀ ra rb : Fin N, ∀ m x,
      pos ra rb ⟨4, by omega⟩ < m → m < pos rb ra ⟨5, by omega⟩ → h[m]? = some x →
      x.extendsRelease (.word (flagAddrN rb (N + ra.val))))
    (r₁ t₁ r₂ t₂ : Fin N) {iBefore iAfter : Nat}
    (hiLe : iBefore ≤ pos r₁ t₁ ⟨2, by omega⟩)
    (hiProg : (h[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁))
    (hjGe : pos r₂ t₂ ⟨7, by omega⟩ ≤ iAfter)
    (hjProg : (h[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂)) :
    HB l h p iBefore iAfter := by
  have hArrCount : ∀ (r la : Fin N) (n : Nat),
      phaseArrivalsN h r epoch n (laneAgentN r la) =
        ([pos r la ⟨2, by omega⟩, pos r la ⟨6, by omega⟩].filter (fun k => decide (k < n))).length := by
    intro r la n
    refine phaseArrivalsN_eq_of_indices ?_ ?_ ?_
    · have hlt := hposMono r la ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
      exact List.nodup_cons.mpr ⟨by simp only [List.mem_singleton]; exact Nat.ne_of_lt hlt,
        List.nodup_singleton _⟩
    · intro k hk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
      rcases hk with rfl | rfl <;> exact hposLt r la _
    · intro k hk
      constructor
      · rintro ⟨x, hx, ae, hae, ha, hb⟩
        obtain ⟨l', hidx, haeEq⟩ := honlyBump r k hk x hx ae hae
          ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩ hb rfl
        have hlEq : l' = la := (laneAgentN_inj (congrArg Prod.fst haeEq |>.symm.trans ha)).2
        subst hlEq
        simp only [List.mem_cons, List.not_mem_nil, or_false]
        exact hidx
      · intro hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with rfl | rfl
        · exact ⟨_, hposIss r la ⟨2, by omega⟩,
            (laneAgentN r la, (k15RoundEmN N epoch target r la ⟨2, by omega⟩).event),
            (by simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN]), rfl,
            (by simp [k15RoundEmN, k15RoundGroupsN, Event.bump?])⟩
        · exact ⟨_, hposIss r la ⟨6, by omega⟩,
            (laneAgentN r la, (k15RoundEmN N epoch target r la ⟨6, by omega⟩).event),
            (by simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN]), rfl,
            (by simp [k15RoundEmN, k15RoundGroupsN, Event.bump?])⟩
  have hOnlyAt : ∀ (r : Fin N) (j : Nat),
      ∀ x ∈ h.take j, ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = phaseCounterN r epoch →
        ae.1 ∈ k15CtaRosterN N r ∧
        ae.2 = .bump ⟨phaseCounterN r epoch, .add, 1, .atomic .cta .release⟩ := by
    intro r j x hx ae hae b hb hc
    obtain ⟨idx, hidxLt, hidxEq⟩ := List.mem_iff_getElem.mp hx
    have hidxLtH : idx < h.length := lt_of_lt_of_le hidxLt (by rw [List.length_take]; exact Nat.min_le_right j h.length)
    have hget : h[idx]? = some x := by
      rw [List.getElem?_eq_getElem hidxLtH, ← hidxEq, List.getElem_take]
    obtain ⟨l', _, haeEq⟩ := honlyBump r idx hidxLtH x hget ae hae b hb hc
    rw [haeEq]
    exact ⟨mem_k15CtaRosterN_iff.mpr ⟨l', rfl⟩, rfl⟩
  -- Hop 1: CTA bank-0 barrier on rank r₁: pos r₁ t₁ 2 → pos r₁ r₂ 3
  have hop1 : HB l h p (pos r₁ t₁ ⟨2, by omega⟩) (pos r₁ r₂ ⟨3, by omega⟩) := by
    refine k15_cta_round_hbN (t₁ := t₁) (t₂ := r₂) (hroster r₁) (hinit r₁) (k := 1) (by omega)
      (hwait0 r₁ r₂ t₁) ?_ ?_ (hOnlyAt r₁ _) ?_ ?_
    · rw [hposIss r₁ t₁ ⟨2, by omega⟩]; simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN]
    · rw [hposIss r₁ r₂ ⟨3, by omega⟩]
      simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN]
    · rw [hArrCount r₁ t₁]
      have h26 : pos r₁ t₁ 2 < pos r₁ t₁ 6 := hposMono r₁ t₁ ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
      simp [h26]
    · intro u
      rw [hArrCount r₁ u]
      have h23 : pos r₁ u 2 < pos r₁ r₂ 3 := hwait0 r₁ r₂ u
      by_cases h63 : pos r₁ u 6 < pos r₁ r₂ 3 <;> simp [h23, h63]
  -- Hop 2: PO on (r₁, r₂): pos r₁ r₂ 3 → pos r₁ r₂ 4
  have hop2 : HB l h p (pos r₁ r₂ ⟨3, by omega⟩) (pos r₁ r₂ ⟨4, by omega⟩) :=
    po_hbN (hposMono r₁ r₂ ⟨3, by omega⟩ ⟨4, by omega⟩ (by dsimp; omega))
      (by rw [hposIss r₁ r₂ ⟨3, by omega⟩]; rfl)
      (by rw [hposIss r₁ r₂ ⟨4, by omega⟩]; rfl)
  -- Hop 3: Bank-1 sys release/acquire sync: pos r₁ r₂ 4 → pos r₂ r₁ 5
  have hop3 : HB l h p (pos r₁ r₂ ⟨4, by omega⟩) (pos r₂ r₁ ⟨5, by omega⟩) :=
    k15_flag_sync_hbN (base := N) (target := target) (hld1 r₂ r₁)
      (by rw [hposIss r₁ r₂ ⟨4, by omega⟩]; simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN])
      (by rw [hposIss r₂ r₁ ⟨5, by omega⟩]; simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN])
      (hnoWrite1 r₁ r₂)
  -- Hop 4: PO on (r₂, r₁): pos r₂ r₁ 5 → pos r₂ r₁ 6
  have hop4 : HB l h p (pos r₂ r₁ ⟨5, by omega⟩) (pos r₂ r₁ ⟨6, by omega⟩) :=
    po_hbN (hposMono r₂ r₁ ⟨5, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega))
      (by rw [hposIss r₂ r₁ ⟨5, by omega⟩]; rfl)
      (by rw [hposIss r₂ r₁ ⟨6, by omega⟩]; rfl)
  -- Hop 5: CTA bank-1 barrier on rank r₂: pos r₂ r₁ 6 → pos r₂ t₂ 7
  have hop5 : HB l h p (pos r₂ r₁ ⟨6, by omega⟩) (pos r₂ t₂ ⟨7, by omega⟩) := by
    refine k15_cta_round_hbN (t₁ := r₁) (t₂ := t₂) (hroster r₂) (hinit r₂) (k := 2) (by omega)
      (hwait1 r₂ t₂ r₁) ?_ ?_ (hOnlyAt r₂ _) ?_ ?_
    · rw [hposIss r₂ r₁ ⟨6, by omega⟩]; simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN]
    · rw [hposIss r₂ t₂ ⟨7, by omega⟩]
      simp [Occurrence.event?, k15RoundEmN, k15RoundGroupsN, Nat.mul_comm]
    · rw [hArrCount r₂ r₁]
      have h26 : pos r₂ r₁ 2 < pos r₂ r₁ 6 := hposMono r₂ r₁ ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
      have h26' : pos r₂ r₁ 2 ≤ pos r₂ r₁ 6 := Nat.le_of_lt h26
      simp [h26']
    · intro u
      rw [hArrCount r₂ u]
      have h67 : pos r₂ u 6 < pos r₂ t₂ 7 := hwait1 r₂ t₂ u
      have h26 : pos r₂ u 2 < pos r₂ u 6 := hposMono r₂ u ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
      have h27 : pos r₂ u 2 < pos r₂ t₂ 7 := Nat.lt_trans h26 h67
      simp [h27, h67]
  -- Combine with pre/post PO
  have hmid : HB l h p (pos r₁ t₁ ⟨2, by omega⟩) (pos r₂ t₂ ⟨7, by omega⟩) :=
    hop1.trans (hop2.trans (hop3.trans (hop4.trans hop5)))
  have hpre := po_le_hbN hiLe hiProg (by rw [hposIss r₁ t₁ ⟨2, by omega⟩]; rfl) hmid
  exact hb_po_leN hpre hjGe (by rw [hposIss r₂ t₂ ⟨7, by omega⟩]; rfl) hjProg

/-! ## 3. Single-round symbolic-`N` run invariant (`K15Run1InvN`) -/

private structure K15Run1InvN (N : Nat) (w : CellWrites) (c : Config (K15StateN N)) where
  pendingEmpty : c.pending = []
  liveOnly : ∀ a, (c.pc a).isSome → ∃ r l : Fin N, a = laneAgentN r l
  fired : Fin N → Fin N → Nat
  firedLe : ∀ r l, fired r l ≤ 8
  pos : ∀ r l, Fin (fired r l) → Nat
  posLt : ∀ r l k, pos r l k < c.history.length
  posMono : ∀ r l (k₁ k₂ : Fin (fired r l)), k₁.val < k₂.val → pos r l k₁ < pos r l k₂
  posIssued : ∀ r l (k : Fin (fired r l)),
    c.history[pos r l k]? =
      some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l ⟨k.val, by have := firedLe r l; omega⟩))
  histClassify : ∀ idx < c.history.length, ∀ x, c.history[idx]? = some x →
    (∃ (r l : Fin N), ∃ rd, x = .segment (laneAgentN r l) rd ∅) ∨
    (∃ (r l : Fin N) (k : Fin (fired r l)), idx = pos r l k ∧
      x = .issued (laneAgentN r l) (k15RoundEmN N 0 1 r l ⟨k.val, by have := firedLe r l; omega⟩))
  pcSync : ∀ r l, match c.pc (laneAgentN r l) with
    | none => fired r l = 8
    | some (.ready st) =>
        st.rank = r ∧ st.lane = l ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
          cuts (k15LaneArgsN N r l) st.cursor s₀ n = some ((k15RoundGroupsN N 0 1 r l).drop (fired r l)) ∧
          cutsAssignOnly (k15LaneArgsN N r l) st.cursor s₀ n = some Bool.true
    | some (.waiting h t cont) =>
        ∃ hlt : fired r l < 8, h = k15RoundEmN N 0 1 r l ⟨fired r l, hlt⟩ ∧ t = [] ∧
        ∀ vs : List (Option MemCell), vs.length = 1 →
          (cont vs).rank = r ∧ (cont vs).lane = l ∧
          ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
            cuts (k15LaneArgsN N r l) (cont vs).cursor s₀ n =
              some ((k15RoundGroupsN N 0 1 r l).drop (fired r l + 1)) ∧
            cutsAssignOnly (k15LaneArgsN N r l) (cont vs).cursor s₀ n = some Bool.true
  flag0Val : ∀ l r : Fin N,
    (c.mem.cell (flagAddrN r (0 + l.val))).readAs .nat = some (if fired l r = 0 then 0 else 1)
  flag1Val : ∀ l r : Fin N,
    (c.mem.cell (flagAddrN r (N + l.val))).readAs .nat = some (if fired l r ≤ 4 then 0 else 1)
  phaseVal : ∀ r : Fin N,
    c.toMachine.count? (k15CursorLaunchN N w).initialCount (phaseCounterN r 0) =
      some (∑ u : Fin N, phaseContrib (fired r u))
  wait0Order : ∀ r l, (h4 : 4 ≤ fired r l) →
    ∀ u : Fin N, ∃ h3 : 3 ≤ fired r u,
      pos r u ⟨2, by omega⟩ < pos r l ⟨3, by omega⟩
  wait1Order : ∀ r l, (h8 : 8 ≤ fired r l) →
    ∀ u : Fin N, ∃ h7 : 7 ≤ fired r u,
      pos r u ⟨6, by omega⟩ < pos r l ⟨7, by omega⟩
  ld1Order : ∀ r l, (h6 : 6 ≤ fired r l) →
    ∃ h5 : 5 ≤ fired l r, pos l r ⟨4, by omega⟩ < pos r l ⟨5, by omega⟩

private def k15Run1InvN_initial {N : Nat} {w : CellWrites} {init : DistState}
    (hzero : FlagsInitZeroN N init) :
    K15Run1InvN N w ((k15CursorLaunchN N w).initial init) where
  pendingEmpty := rfl
  liveOnly a ha := k15CursorLaunchN_start_lanes N w a (by simpa [Launch.initial] using ha)
  fired _ _ := 0
  firedLe _ _ := by omega
  pos _ _ k := absurd k.isLt (by omega)
  posLt _ _ k := absurd k.isLt (by omega)
  posMono _ _ k₁ _ _ := absurd k₁.isLt (by omega)
  posIssued _ _ k := absurd k.isLt (by omega)
  histClassify _ hlt := by simp [Launch.initial] at hlt
  pcSync r l := by
    have hst : ((k15CursorLaunchN N w).initial init).pc (laneAgentN r l) =
        some (.ready ⟨r, l, (k15Body "flag" r.val r.val N 1).start, .start⟩) := by
      simp [Launch.initial, k15CursorLaunchN_start_lane]
    rw [hst]
    obtain ⟨hcuts, hassign⟩ := k15CutsN_any_state N r l (Or.inl rfl) (init.view (laneAgentN r l))
    exact ⟨rfl, rfl, init.view (laneAgentN r l), 8, BlockState.AgreeOn.refl _ _, hcuts, hassign⟩
  flag0Val l r := by
    simpa [Launch.initial, zero_add] using hzero r ⟨l.val, by have := l.isLt; omega⟩
  flag1Val l r := by
    simpa [Launch.initial] using hzero r ⟨N + l.val, by have := l.isLt; omega⟩
  phaseVal r := by
    simp [Launch.initial, Machine.count?, Machine.trace, Counter.value,
      Launch.initialCount, k15CursorLaunchN, phaseCounterN, phaseContrib]
  wait0Order _ _ h := by omega
  wait1Order _ _ h := by omega
  ld1Order _ _ h := by omega

private theorem k15Run1InvN_step {N : Nat} {w : CellWrites}
    {c d : Config (K15StateN N)} {ch : Choice}
    (hinv : Nonempty (K15Run1InvN N w c)) (hs : step (k15CursorLaunchN N w) c ch d) :
    Nonempty (K15Run1InvN N w d) := by
  obtain ⟨inv⟩ := hinv
  cases hs with
  | @segment a st seg mem atPC code owner _ success =>
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hr₀, hl₀, s₀, n, agree, hcut, hassign⟩ := hpc₀
      rw [code, k15CursorLaunchN_segment] at success
      have hsegWr : seg.writes c.mem = ∅ := by
        rw [code, k15CursorLaunchN_segment]
        by_cases hf8 : inv.fired r₀ l₀ = 8
        · have hdrop : (k15RoundGroupsN N 0 1 r₀ l₀).drop (inv.fired r₀ l₀) = [] := by
            rw [hf8]; rfl
          rw [hdrop] at hcut
          cases n with
          | zero =>
              ext p
              exact ⟨(agentProgramLocal_finish_of_cuts0N st.cursor_readFree agree hcut hassign).1 p, False.elim⟩
          | succ n' =>
              unfold cuts at hcut
              obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
              obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
              obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
              obtain ⟨_, _, hnil⟩ := Option.bind_eq_some_iff.mp hcut
              cases hnil
        · have hfLt : inv.fired r₀ l₀ < 8 := by have := inv.firedLe r₀ l₀; omega
          have hdrop : (k15RoundGroupsN N 0 1 r₀ l₀).drop (inv.fired r₀ l₀) =
              (k15RoundEmN N 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩, []) ::
                (k15RoundGroupsN N 0 1 r₀ l₀).drop (inv.fired r₀ l₀ + 1) := by
            rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; exact hfLt)]
            congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩)
          rw [hdrop] at hcut
          ext p
          exact ⟨(agentProgramLocal_step_of_cutsN st.cursor_readFree agree hcut hassign).1 p, False.elim⟩
      have hsound := k15CursorLaunchN_footprints N w (laneAgentN r₀ l₀) st
      have hcellEq : ∀ p, mem.cell p = c.mem.cell p := fun p =>
        hsound.frame c.mem mem (by rw [k15CursorLaunchN_segment]; exact success) p
          (by rw [← code, hsegWr]; exact id)
      have hotherLocal : ∀ r l : Fin N, laneAgentN r l ≠ laneAgentN r₀ l₀ →
          DistState.SameLocal (laneAgentN r l) c.mem mem := by
        intro r l hne
        obtain ⟨-, conf⟩ := hsound.confined c.mem mem (by rw [k15CursorLaunchN_segment]; exact success)
        exact conf (laneAgentN r l)
          (by rw [← code, owner]; simpa [Agent.within] using hne)
          (by rw [← code, owner]; simpa [Agent.within] using hne.symm)
      refine ⟨{
        pendingEmpty := inv.pendingEmpty
        liveOnly := fun b hb => by
          by_cases hba : b = laneAgentN r₀ l₀
          · exact ⟨r₀, l₀, hba⟩
          · exact inv.liveOnly b (by simpa [Function.update_of_ne hba] using hb)
        fired := inv.fired
        firedLe := inv.firedLe
        pos := inv.pos
        posLt := fun r l k => by
          simp only [List.length_append, List.length_singleton]
          exact Nat.lt_trans (inv.posLt r l k) (Nat.lt_succ_self _)
        posMono := inv.posMono
        posIssued := fun r l k => by
          rw [List.getElem?_append_left (inv.posLt r l k)]
          exact inv.posIssued r l k
        histClassify := fun idx hlt x hx => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt0 : idx < c.history.length
          · rw [List.getElem?_append_left hlt0] at hx
            exact inv.histClassify idx hlt0 x hx
          · have heq : idx = c.history.length := by omega
            subst heq
            rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
              Option.some.injEq] at hx
            subst hx
            left
            exact ⟨r₀, l₀, seg.reads c.mem, by rw [hsegWr]⟩
        pcSync := fun r l => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
            simp only [Function.update_self]
            by_cases hf8 : inv.fired r l = 8
            · have hdrop : (k15RoundGroupsN N 0 1 r l).drop (inv.fired r l) = [] := by
                rw [hf8]; rfl
              rw [hdrop] at hcut
              cases n with
              | zero =>
                  obtain ⟨-, -, hfin⟩ := agentProgramLocal_finish_of_cuts0N st.cursor_readFree agree hcut hassign
                  rw [k15CursorLaunchN_next_finish N w r l st c.mem hr₀ hl₀ hfin]
                  simp [Next.cursor, hf8]
              | succ n' =>
                  unfold cuts at hcut
                  obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
                  obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
                  obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
                  obtain ⟨_, _, hnil⟩ := Option.bind_eq_some_iff.mp hcut
                  cases hnil
            · have hfLt : inv.fired r l < 8 := by have := inv.firedLe r l; omega
              have hdrop : (k15RoundGroupsN N 0 1 r l).drop (inv.fired r l) =
                  (k15RoundEmN N 0 1 r l ⟨inv.fired r l, hfLt⟩, []) ::
                    (k15RoundGroupsN N 0 1 r l).drop (inv.fired r l + 1) := by
                rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; exact hfLt)]
                congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r l ⟨inv.fired r l, hfLt⟩)
              rw [hdrop] at hcut
              obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN st.cursor_readFree agree hcut hassign
              obtain ⟨-, -, k, hnext, hcont⟩ := hstep mem success
              rw [k15CursorLaunchN_next_emit N w r l st c.mem hr₀ hl₀ _ _ k hnext]
              dsimp only [Next.cursor]
              refine ⟨hfLt, rfl, rfl, fun vs hlen => ?_⟩
              have hlen' : vs.length = ([] : List Emission).length + 1 := by simpa using hlen
              simp only [hlen', ↓reduceDIte]
              exact ⟨trivial, trivial, hcont vs⟩
          · simp only [Function.update_of_ne same]
            have hbg := blockAgree_empty_of_sameLocal (hotherLocal r l same)
            have hpc := inv.pcSync r l
            revert hpc
            cases c.pc (laneAgentN r l) with
            | none => exact id
            | some cur =>
                cases cur with
                | ready st' =>
                    exact fun ⟨hr, hl, s₁, m, ag, hc, ha⟩ =>
                      ⟨hr, hl, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | waiting h' t' cont' =>
                    exact fun ⟨hlt, hh, ht, hres⟩ =>
                      ⟨hlt, hh, ht, fun vs hl => by
                        obtain ⟨hr, hla, s₁, m, ag, hc, ha⟩ := hres vs hl
                        exact ⟨hr, hla, s₁, m, blockAgree_trans ag hbg, hc, ha⟩⟩
        flag0Val := fun l r => by rw [hcellEq]; exact inv.flag0Val l r
        flag1Val := fun l r => by rw [hcellEq]; exact inv.flag1Val l r
        phaseVal := fun r => by
          simpa [Config.toMachine, count_append_segmentN] using inv.phaseVal r
        wait0Order := inv.wait0Order
        wait1Order := inv.wait1Order
        ld1Order := inv.ld1Order }⟩
  | @fire a h t cont final values atPC _ hfg =>
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hfLt, rfl, rfl, hres⟩ := hpc₀
      obtain ⟨rv, rfl, hhist, hfire⟩ := fireGroup_singleton_invN hfg
      have hnotInit : ¬ ∃ tr, (k15RoundEmN N 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event = .initiate tr := by
        obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
        have hjl : j < 8 := by omega
        simp only [hj]; interval_cases j <;> simp [k15RoundEmN, k15RoundGroupsN]
      obtain ⟨_, hpend, hagree, _⟩ := fireGroup_frame hfg (by
        intro x hx tr heq; simp at hx; subst hx; exact hnotInit ⟨tr, heq⟩)
      let f0 := inv.fired r₀ l₀
      have hf0Eq : f0 = inv.fired r₀ l₀ := rfl
      have hfired' : ∀ r l : Fin N, (if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l) ≤ 8 := by
        intro r l; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩; omega
        · exact inv.firedLe r l
      let newPos : ∀ r l : Fin N,
          Fin (if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l) → Nat :=
        fun r l k =>
          if hrl : r = r₀ ∧ l = l₀ then
            if hlt : k.val < inv.fired r l then inv.pos r l ⟨k.val, hlt⟩ else c.history.length
          else inv.pos r l ⟨k.val, by have hk := k.isLt; simp only [hrl, ↓reduceIte] at hk; exact hk⟩
      have hnewPos_old : ∀ r l (k : Nat) (hk : k < inv.fired r l),
          newPos r l ⟨k, by split_ifs <;> omega⟩ = inv.pos r l ⟨k, hk⟩ := by
        intro r l k hk
        dsimp only [newPos]
        by_cases hrl : r = r₀ ∧ l = l₀
        · rw [dif_pos hrl, dif_pos hk]
        · rw [dif_neg hrl]
      have hnewPos_last : newPos r₀ l₀ ⟨inv.fired r₀ l₀, by simp⟩ = c.history.length := by
        simp [newPos]
      have hwait0New : inv.fired r₀ l₀ = 3 → ∀ u : Fin N, 3 ≤ inv.fired r₀ u := by
        intro hf3 u
        by_cases hex : ∃ v : Fin N, 4 ≤ inv.fired r₀ v
        · obtain ⟨v, hv⟩ := hex
          exact (inv.wait0Order r₀ v hv u).1
        · push Not at hex
          have hle1 : ∀ v : Fin N, phaseContrib (inv.fired r₀ v) ≤ 1 := fun v =>
            phaseContrib_le_one (by have := hex v; omega)
          have hph : c.toMachine.count? (k15CursorLaunchN N w).initialCount (phaseCounterN r₀ 0) =
              some (∑ v : Fin N, phaseContrib (inv.fired r₀ v)) := inv.phaseVal r₀
          have hge : 1 * N ≤ ∑ v : Fin N, phaseContrib (inv.fired r₀ v) := by
            have hf' := hfire
            simp only [hf3, k15RoundEmN, k15RoundGroupsN] at hf'
            obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
            rw [hph, Option.some.injEq] at hread; subst hread
            simpa [Cmp.holds, Nat.one_mul, Nat.mul_one] using hcmp
          have heq1 := eq_of_le_of_sum_ge hle1 hge u
          unfold phaseContrib at heq1
          split_ifs at heq1 <;> omega
      have hwait1New : inv.fired r₀ l₀ = 7 → ∀ u : Fin N, 7 ≤ inv.fired r₀ u := by
        intro hf7 u
        have hle2 : ∀ v : Fin N, phaseContrib (inv.fired r₀ v) ≤ 2 := fun v =>
          phaseContrib_le_two _
        have hph : c.toMachine.count? (k15CursorLaunchN N w).initialCount (phaseCounterN r₀ 0) =
            some (∑ v : Fin N, phaseContrib (inv.fired r₀ v)) := inv.phaseVal r₀
        have hge : 2 * N ≤ ∑ v : Fin N, phaseContrib (inv.fired r₀ v) := by
          have hf' := hfire
          simp only [hf7, k15RoundEmN, k15RoundGroupsN] at hf'
          obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
          rw [hph, Option.some.injEq] at hread; subst hread
          simpa [Cmp.holds, Nat.mul_comm] using hcmp
        have heq2 := eq_of_le_of_sum_ge hle2 hge u
        unfold phaseContrib at heq2
        split_ifs at heq2 <;> omega
      have hld1New : inv.fired r₀ l₀ = 5 → 5 ≤ inv.fired l₀ r₀ := by
        intro hf5
        have hf' := hfire
        simp only [hf5, k15RoundEmN, k15RoundGroupsN] at hf'
        obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
        have hfl := inv.flag1Val l₀ r₀
        simp only [Machine.count?] at hread
        rw [hfl, Option.some.injEq] at hread
        have h1 : old = 1 := hcmp
        rw [h1] at hread
        split_ifs at hread
        omega
      refine ⟨{
        pendingEmpty := hpend.trans inv.pendingEmpty
        liveOnly := fun b hb => by
          by_cases hba : b = laneAgentN r₀ l₀
          · exact ⟨r₀, l₀, hba⟩
          · exact inv.liveOnly b (by simpa [Function.update_of_ne hba] using hb)
        fired := fun r l => if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l
        firedLe := hfired'
        pos := newPos
        posLt := fun r l k => by
          rw [hhist, List.length_append, List.length_singleton]
          dsimp only [newPos]
          by_cases hrl : r = r₀ ∧ l = l₀
          · rw [dif_pos hrl]
            by_cases hlt : k.val < inv.fired r l
            · rw [dif_pos hlt]; exact Nat.lt_trans (inv.posLt r l ⟨k.val, hlt⟩) (Nat.lt_succ_self _)
            · rw [dif_neg hlt]; exact Nat.lt_succ_self _
          · rw [dif_neg hrl]; exact Nat.lt_trans (inv.posLt r l _) (Nat.lt_succ_self _)
        posMono := fun r l k₁ k₂ hlt => by
          dsimp only [newPos]
          by_cases hrl : r = r₀ ∧ l = l₀
          · rw [dif_pos hrl, dif_pos hrl]
            by_cases h1 : k₁.val < inv.fired r l
            · rw [dif_pos h1]
              by_cases h2 : k₂.val < inv.fired r l
              · rw [dif_pos h2]; exact inv.posMono r l ⟨k₁.val, h1⟩ ⟨k₂.val, h2⟩ hlt
              · rw [dif_neg h2]; exact inv.posLt r l ⟨k₁.val, h1⟩
            · rw [dif_neg h1]
              by_cases h2 : k₂.val < inv.fired r l
              · omega
              · rcases hrl with ⟨rfl, rfl⟩
                have hk1 := k₁.isLt; have hk2 := k₂.isLt
                simp only [and_self, ↓reduceIte] at hk1 hk2
                omega
          · rw [dif_neg hrl, dif_neg hrl]; exact inv.posMono r l _ _ hlt
        posIssued := fun r l k => by
          rw [hhist]
          dsimp only [newPos]
          by_cases hrl : r = r₀ ∧ l = l₀
          · rw [dif_pos hrl]
            by_cases hlt : k.val < inv.fired r l
            · rw [dif_pos hlt, List.getElem?_append_left (inv.posLt r l ⟨k.val, hlt⟩)]
              exact inv.posIssued r l ⟨k.val, hlt⟩
            · rw [dif_neg hlt]
              rcases hrl with ⟨rfl, rfl⟩
              have hk : k.val = inv.fired r l := by
                have hk' := k.isLt; simp only [and_self, ↓reduceIte] at hk'; omega
              rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero]
              simp only [hk]
          · rw [dif_neg hrl]
            have hk := k.isLt; simp only [hrl, ↓reduceIte] at hk
            rw [List.getElem?_append_left (inv.posLt r l ⟨k.val, hk⟩)]
            exact inv.posIssued r l ⟨k.val, hk⟩
        histClassify := fun idx hlt x hx => by
          rw [hhist] at hlt hx
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt0 : idx < c.history.length
          · rw [List.getElem?_append_left hlt0] at hx
            rcases inv.histClassify idx hlt0 x hx with hseg | ⟨r, l, k, hidx, hxEq⟩
            · exact Or.inl hseg
            · right
              refine ⟨r, l, ⟨k.val, by split_ifs <;> omega⟩, ?_, hxEq⟩
              rw [hnewPos_old r l k.val k.isLt]; exact hidx
          · have heq : idx = c.history.length := by omega
            subst heq
            rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
              Option.some.injEq] at hx
            subst hx
            right
            refine ⟨r₀, l₀, ⟨inv.fired r₀ l₀, by simp⟩, hnewPos_last.symm, rfl⟩
        pcSync := fun r l => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
            simp only [Function.update_self, and_self, ↓reduceIte]
            obtain ⟨hr, hl, s₁, m, ag, hc, ha⟩ := hres [rv] rfl
            exact ⟨hr, hl, s₁, m, blockAgree_trans ag (hagree (laneAgentN r l)), hc, ha⟩
          · have hne : ¬ (r = r₀ ∧ l = l₀) := fun h => same (by rcases h with ⟨rfl, rfl⟩; rfl)
            simp only [Function.update_of_ne same, hne, ↓reduceIte]
            have hbg := hagree (laneAgentN r l)
            have hpc := inv.pcSync r l
            revert hpc
            cases c.pc (laneAgentN r l) with
            | none => exact id
            | some cur =>
                cases cur with
                | ready st' =>
                    exact fun ⟨hr, hl, s₁, m, ag, hc, ha⟩ =>
                      ⟨hr, hl, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | waiting h' t' cont' =>
                    exact fun ⟨hlt, hh, ht, hres'⟩ =>
                      ⟨hlt, hh, ht, fun vs hl => by
                        obtain ⟨hr, hla, s₁, m, ag, hc, ha⟩ := hres' vs hl
                        exact ⟨hr, hla, s₁, m, blockAgree_trans ag hbg, hc, ha⟩⟩
        flag0Val := fun l r => by
          have hfl := inv.flag0Val l r
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 8 := by omega
          have hf' := hfire
          simp only [hj] at hf'
          by_cases hmatch : l = r₀ ∧ r = l₀
          · rcases hmatch with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte]
            interval_cases j
            · have hcell := fire_store_cell_sameN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
              rw [zero_add, hcell]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (0 + l.val))
                (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := l.isLt; omega)
              rw [hcell, hfl, hj]; simp
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
          · simp only [hmatch, ↓reduceIte]
            interval_cases j
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (0 + l.val))
                (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨hr', hl'⟩ := flagAddrN_inj heq
                    exact hmatch ⟨Fin.ext (by omega : l.val = r₀.val), hr'⟩)
              rw [hcell, hfl]
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (0 + l.val))
                (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hl'⟩ := flagAddrN_inj heq; have := l.isLt; omega)
              rw [hcell, hfl]
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
        flag1Val := fun l r => by
          have hfl := inv.flag1Val l r
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 8 := by omega
          have hf' := hfire
          simp only [hj] at hf'
          by_cases hmatch : l = r₀ ∧ r = l₀
          · rcases hmatch with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte]
            interval_cases j
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (N + l.val))
                (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hl'⟩ := flagAddrN_inj heq; have := l.isLt; omega)
              rw [hcell, hfl, hj]; simp
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hcell := fire_store_cell_sameN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
              rw [hcell, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; simp
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; simp
          · simp only [hmatch, ↓reduceIte]
            interval_cases j
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (N + l.val))
                (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hl'⟩ := flagAddrN_inj heq; have := r₀.isLt; omega)
              rw [hcell, hfl]
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (N + l.val))
                (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨hr', hl'⟩ := flagAddrN_inj heq
                    exact hmatch ⟨Fin.ext (by omega : l.val = r₀.val), hr'⟩)
              rw [hcell, hfl]
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem]; exact hfl
            · have hmem := (fire_wait_memN (by simpa [k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem]; exact hfl
        phaseVal := fun r => by
          have hph := inv.phaseVal r
          let e0 := k15RoundEmN N 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩
          have hstep := count_append_eventN (l := k15CursorLaunchN N w) (s := c.toMachine)
            (a := laneAgentN r₀ l₀) (e := e0) (r := r) (epoch := 0)
          have hcntEq :
              final.count? (k15CursorLaunchN N w).initialCount (phaseCounterN r 0) =
              ({ c.toMachine with history := c.history ++ [.issued (laneAgentN r₀ l₀) e0] } : Machine).count?
                (k15CursorLaunchN N w).initialCount (phaseCounterN r 0) := by
            simp [Machine.count?, Machine.trace, hhist, e0, phaseCounterN]
          change final.count? (k15CursorLaunchN N w).initialCount (phaseCounterN r 0) = _
          rw [hcntEq, hstep, hph]
          simp only [Option.map_some, Option.some.injEq]
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 8 := by omega
          have he0 : e0 = k15RoundEmN N 0 1 r₀ l₀ ⟨j, hjl⟩ := by
            dsimp only [e0]; congr 1; exact Fin.ext hj
          rw [he0]
          by_cases hrr : r = r₀
          · subst hrr
            have hsumEq : (∑ u : Fin N, phaseContrib (if r = r ∧ u = l₀ then inv.fired r u + 1 else inv.fired r u)) =
                ∑ u : Fin N, if u = l₀ then phaseContrib (inv.fired r u + 1) else phaseContrib (inv.fired r u) := by
              apply Finset.sum_congr rfl; intro u _; by_cases hu : u = l₀ <;> simp [hu]
            rw [hsumEq]
            interval_cases j
            all_goals
              simp only [k15RoundEmN, k15RoundGroupsN, List.cons_append, List.nil_append,
                List.getElem_cons_zero, List.getElem_cons_succ, Event.bump?, ↓reduceIte, SignalOp.apply]
            all_goals first
              | (apply Finset.sum_congr rfl; intro u _
                 by_cases hu : u = l₀
                 · subst hu; simp [hj, phaseContrib]
                 · simp [hu])
              | (have := sum_update_add (fun u => phaseContrib (inv.fired r u)) l₀ 1
                 rw [← this]; apply Finset.sum_congr rfl; intro u _
                 by_cases hu : u = l₀
                 · subst hu; simp [hj, phaseContrib]
                 · simp [hu])
          · have hsumEq : (∑ u : Fin N, phaseContrib (if r = r₀ ∧ u = l₀ then inv.fired r u + 1 else inv.fired r u)) =
                ∑ u : Fin N, phaseContrib (inv.fired r u) := by
              apply Finset.sum_congr rfl; intro u _; simp [hrr]
            rw [hsumEq]
            have hneC : phaseCounterN r₀ 0 ≠ phaseCounterN r 0 := by
              intro hc; unfold phaseCounterN at hc; injection hc with hcta; injection hcta with hrv
              exact hrr (Fin.ext hrv.symm)
            interval_cases j <;> simp [k15RoundEmN, k15RoundGroupsN, Event.bump?, hneC]
        wait0Order := fun r l h4 u => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte] at h4
            by_cases hf3 : inv.fired r l = 3
            · have h3u := hwait0New hf3 u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 2 (by omega)]
              have heq3 : (⟨3, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq3, hnewPos_last]
              exact inv.posLt r u ⟨2, by omega⟩
            · have h4old : 4 ≤ inv.fired r l := by omega
              obtain ⟨h3u, hlt⟩ := inv.wait0Order r l h4old u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 2 (by omega), hnewPos_old r l 3 (by omega)]
              exact hlt
          · simp only [hrl, ↓reduceIte] at h4
            obtain ⟨h3u, hlt⟩ := inv.wait0Order r l h4 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 2 (by omega), hnewPos_old r l 3 (by omega)]
            exact hlt
        wait1Order := fun r l h8 u => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte] at h8
            have hf7 : inv.fired r l = 7 := by omega
            have h7u := hwait1New hf7 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 6 (by omega)]
            have heq7 : (⟨7, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
            rw [heq7, hnewPos_last]
            exact inv.posLt r u ⟨6, by omega⟩
          · simp only [hrl, ↓reduceIte] at h8
            obtain ⟨h7u, hlt⟩ := inv.wait1Order r l h8 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 6 (by omega), hnewPos_old r l 7 (by omega)]
            exact hlt
        ld1Order := fun r l h6 => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte] at h6
            by_cases hf5 : inv.fired r l = 5
            · have h5lr := hld1New hf5
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 4 (by omega)]
              have heq5 : (⟨5, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq5, hnewPos_last]
              exact inv.posLt l r ⟨4, by omega⟩
            · have h6old : 6 ≤ inv.fired r l := by omega
              obtain ⟨h5lr, hlt⟩ := inv.ld1Order r l h6old
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 4 (by omega), hnewPos_old r l 5 (by omega)]
              exact hlt
          · simp only [hrl, ↓reduceIte] at h6
            obtain ⟨h5lr, hlt⟩ := inv.ld1Order r l h6
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old l r 4 (by omega), hnewPos_old r l 5 (by omega)]
            exact hlt }⟩
  | @deliver _ _ _ _ _ outstanding _ _ _ _ _ =>
      rw [inv.pendingEmpty] at outstanding; simp at outstanding

private theorem k15Run1InvN_run {N : Nat} {w : CellWrites} {init : DistState}
    (hzero : FlagsInitZeroN N init) {sched : Schedule} {final : Config (K15StateN N)}
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final) :
    Nonempty (K15Run1InvN N w final) := by
  have go : ∀ {c d : Config (K15StateN N)} {cs : Schedule},
      Nonempty (K15Run1InvN N w c) → Run (k15CursorLaunchN N w) c cs d →
      Nonempty (K15Run1InvN N w d) := by
    intro c d cs hc hr
    induction hr with
    | nil _ => exact hc
    | cons hs _ ih => exact ih (k15Run1InvN_step hc hs)
  exact go ⟨k15Run1InvN_initial hzero⟩ hrun

/-! ## 4. Single-round symbolic-`N` barrier HB theorem (`k15CursorLaunchN_barrier_hb_aux`) -/

theorem k15CursorLaunchN_barrier_hb_aux (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 1) ∧
    ∃ pos : Fin N → Fin N → Fin 8 → Nat,
      (∀ r l k, pos r l k < final.history.length ∧
        final.history[pos r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val → pos r l k₁ < pos r l k₂) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ p : Addr, ∀ iBefore iAfter : Nat,
        iBefore ≤ pos r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15CursorLaunchN N w) final.history p iBefore iAfter) := by
  obtain ⟨inv⟩ := k15Run1InvN_run hzero hrun
  have hall8 : ∀ r l : Fin N, inv.fired r l = 8 := by
    intro r l
    have hpc := inv.pcSync r l
    rw [hcomp.1 (laneAgentN r l)] at hpc
    exact hpc
  constructor
  · intro r k
    by_cases hlt : k.val < N
    · have h0 := inv.flag0Val ⟨k.val, hlt⟩ r
      simpa [hall8 ⟨k.val, hlt⟩ r, zero_add] using h0
    · have hlt' : k.val - N < N := by have := k.isLt; omega
      have h1 := inv.flag1Val ⟨k.val - N, hlt'⟩ r
      have heq : N + (k.val - N) = k.val := by omega
      rw [heq] at h1
      simpa [hall8 ⟨k.val - N, hlt'⟩ r] using h1
  · let pos : Fin N → Fin N → Fin 8 → Nat :=
      fun r l k => inv.pos r l ⟨k.val, by rw [hall8 r l]; exact k.isLt⟩
    refine ⟨pos, fun r l k => ⟨inv.posLt r l _, inv.posIssued r l _⟩,
      fun r l k₁ k₂ hlt => inv.posMono r l _ _ hlt, ?_⟩
    intro r₁ t₁ r₂ t₂ p iBefore iAfter hiLe hiProg hjGe hjProg
    refine k15_five_hop_hbN (epoch := 0) (target := 1)
      (fun r => k15CursorLaunchN_roster N w r)
      (fun r => by simp [k15CursorLaunchN, Launch.initialCount, phaseCounterN])
      pos (fun r l k => inv.posLt r l _) (fun r l k₁ k₂ hlt => inv.posMono r l _ _ hlt)
      (fun r l k => inv.posIssued r l _)
      ?honlyBump ?hwait0 ?hwait1 ?hld1 ?hnoWrite1
      r₁ t₁ r₂ t₂ hiLe hiProg hjGe hjProg
    case honlyBump =>
      intro r idx hlt x hx ae hae b hb hc
      rcases inv.histClassify idx hlt x hx with ⟨_, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
      · simp [Occurrence.event?] at hae
      · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
        have hkVal : k'.val < 8 := by rw [← hall8 r' l']; exact k'.isLt
        have hkfEq : ∀ kf : Fin 8, k'.val = kf.val →
            b ∈ (k15RoundEmN N 0 1 r' l' kf).event.bump? →
            ∃ l : Fin N, (idx = pos r l ⟨2, by omega⟩ ∨ idx = pos r l ⟨6, by omega⟩) ∧
              ((k15RoundEmN N 0 1 r' l' kf).actor, (k15RoundEmN N 0 1 r' l' kf).event) =
                (laneAgentN r l, .bump ⟨phaseCounterN r 0, .add, 1, .atomic .cta .release⟩) := by
          intro kf hkv hb'
          fin_cases kf
          all_goals first
            | (simp [k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; done)
            | (simp [k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; subst hb'
               have hrr : r' = r := by
                 unfold phaseCounterN at hc; injection hc with hcta; injection hcta with hrv; exact Fin.ext hrv
               subst hrr
               refine ⟨l', ?_, by simp [k15RoundEmN, k15RoundGroupsN]⟩
               first
               | (left; have heqk : k' = ⟨2, by rw [hall8 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx)
               | (right; have heqk : k' = ⟨6, by rw [hall8 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx))
        exact hkfEq ⟨k'.val, hkVal⟩ rfl hb
    case hwait0 =>
      intro r l t
      exact (inv.wait0Order r l (by rw [hall8 r l]; omega) t).2
    case hwait1 =>
      intro r l t
      exact (inv.wait1Order r l (by rw [hall8 r l]) t).2
    case hld1 =>
      intro r l
      exact (inv.ld1Order r l (by rw [hall8 r l]; omega)).2
    case hnoWrite1 =>
      intro ra rb m x hlo hhi hm
      have hmLt : m < final.history.length := (List.getElem?_eq_some_iff.mp hm).1
      rcases inv.histClassify m hmLt x hm with ⟨_, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
      · exact segment_extendsReleaseN (by simp)
      · apply k15EmN_extendsRelease
        · intro _ heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
        · intro hk4 heq
          obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
          have hrEq : ra = r' := Fin.ext (by omega)
          subst hrEq; subst hlEq
          have hkf : k' = ⟨4, by rw [hall8 ra l']; omega⟩ := Fin.ext hk4
          rw [hkf] at hidx
          exact absurd hidx (Nat.ne_of_gt hlo)

/-! ## 5. Symbolic-`N` single-round completion theorem (`k15CursorLaunchN_completes_aux`) -/

theorem run_appendN {P} {l : Launch P} {a b c : Config P} {s₁ s₂ : Schedule}
    (h₁ : Run l a s₁ b) (h₂ : Run l b s₂ c) : Run l a (s₁ ++ s₂) c := by
  induction h₁ with
  | nil => exact h₂
  | cons st _ ih => exact .cons st (ih h₂)

theorem not_inFlight_of_no_initN {tr : Dist.Trace}
    (hno : ∀ x ∈ tr, ∀ t, x.2 ≠ Event.initiate t) (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  have hz : tr.countP (fun x => decide (x.2 = Event.initiate t)) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by simp [hno x hx t])
  unfold Transfer.pending at hpos
  omega

theorem not_pendingFence_of_emptyN {s : Machine} {x : Emission}
    (hp : s.pending = []) : ¬ PendingFence s x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hp] at ho; simp at ho)

theorem accessibleAt_ofStmtsN {N : Nat} (r l : Fin N) (code : List Stmt) (σ : DistState) (p : Addr)
    (hp : p ∈ (Segment.ofStmts (laneAgentN r l) code).reads σ ∪
              (Segment.ofStmts (laneAgentN r l) code).writes σ) :
    AccessibleAt (fun _ => Bool.true) (laneAgentN r l) p := by
  rcases hp with ⟨reg, _, rfl⟩ | ⟨reg, _, rfl⟩
  all_goals
    unfold ViewName.address AccessibleAt
    rcases htag : (ViewName.unpack reg.1).1 with _ | _ | _ | _ | _ | _ | k
    all_goals simp [laneAgentN, ViewName.spaceAt, ViewName.threadSpace, Accessible,
      Agent.within, Agent.cta?, htag]

def issuedCountN (a : Agent) (h : History) : Nat :=
  h.countP (fun x => match x with
    | .issued a' _ => decide (a' = a)
    | _ => Bool.false)

theorem issuedCountN_append_segment (a b : Agent) (rd wr : Set Addr) (h : History) :
    issuedCountN a (h ++ [.segment b rd wr]) = issuedCountN a h := by
  simp [issuedCountN, List.countP_append]

theorem issuedCountN_append_issued (a b : Agent) (e : Emission) (h : History) :
    issuedCountN a (h ++ [.issued b e]) = issuedCountN a h + if b = a then 1 else 0 := by
  by_cases hba : b = a <;> simp [issuedCountN, List.countP_append, hba]

theorem issuedCountN_eq_of_pos {a : Agent} {h : History} {fired : Nat}
    {pos : Fin fired → Nat}
    (hposLt : ∀ k, pos k < h.length)
    (hposMono : ∀ k₁ k₂, k₁.val < k₂.val → pos k₁ < pos k₂)
    (hposMatch : ∀ k, ∃ e, h[pos k]? = some (.issued a e))
    (honly : ∀ idx < h.length, ∀ e, h[idx]? = some (.issued a e) → ∃ k, idx = pos k) :
    issuedCountN a h = fired := by
  let p : Occurrence → Bool := fun x => match x with
    | .issued a' _ => decide (a' = a)
    | _ => Bool.false
  have hgo : ∀ m, (h.take m).countP p =
      ((List.finRange fired).filter (fun k => decide (pos k < m))).length := by
    intro m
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
                have hstep : ∀ (l : List (Fin fired)), l.Nodup →
                    (l.filter (fun k => decide (pos k < m + 1))).length =
                    (l.filter (fun k => decide (pos k < m))).length + if k₀ ∈ l then 1 else 0 := by
                  intro l hnd
                  induction l with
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
  have hfull := hgo h.length
  rw [List.take_length] at hfull
  have hall : (List.finRange fired).filter (fun k => decide (pos k < h.length)) = List.finRange fired :=
    List.filter_eq_self.mpr (fun k _ => decide_eq_true (hposLt k))
  rw [hall, List.length_finRange] at hfull
  exact hfull

private theorem k15Run1InvN_fired_eq {N : Nat} {w : CellWrites} {c : Config (K15StateN N)}
    (inv : K15Run1InvN N w c) (r l : Fin N) :
    inv.fired r l = issuedCountN (laneAgentN r l) c.history := by
  symm
  refine issuedCountN_eq_of_pos (inv.posLt r l) (inv.posMono r l)
    (fun k => ⟨_, inv.posIssued r l k⟩) ?_
  intro idx hlt e hx
  rcases inv.histClassify idx hlt _ hx with ⟨_, _, _, h⟩ | ⟨r', l', k', hidx, h⟩
  · cases h
  · injection h with ha
    obtain ⟨rfl, rfl⟩ := laneAgentN_inj ha.symm
    exact ⟨k', hidx⟩

private theorem k15Run1InvN_not_inFlight {N : Nat} {w : CellWrites} {c : Config (K15StateN N)}
    (inv : K15Run1InvN N w c) (p : Addr) : ¬ InFlight c.trace p := by
  apply not_inFlight_of_no_initN
  intro x hx t heq
  change x ∈ c.toMachine.trace at hx
  simp only [Machine.trace, List.mem_filterMap] at hx
  obtain ⟨occ, hocc, hsome⟩ := hx
  obtain ⟨i, hi, heqi⟩ := List.mem_iff_getElem.mp hocc
  have hget : c.history[i]? = some occ := by rw [List.getElem?_eq_getElem hi, heqi]
  rcases inv.histClassify i hi occ hget with ⟨_, _, _, rfl⟩ | ⟨r', l', k', _, rfl⟩
  · simp [Occurrence.event?] at hsome
  · simp only [Occurrence.event?, Option.some.injEq] at hsome; subst hsome
    obtain ⟨j, hj⟩ : ∃ j, k'.val = j := ⟨_, rfl⟩
    have hjl : j < 8 := by have := inv.firedLe r' l'; have := k'.isLt; omega
    simp only [hj] at heq
    interval_cases j <;> simp [k15RoundEmN, k15RoundGroupsN] at heq

private theorem k15Run1N_seg_step {N : Nat} {w : CellWrites} {c : Config (K15StateN N)}
    (inv : K15Run1InvN N w c) (r l : Fin N) {st : K15StateN N}
    (atPC : c.pc (laneAgentN r l) = some (.ready st)) :
    ∃ d, step (k15CursorLaunchN N w) c (.agent (laneAgentN r l)) d ∧
      Nonempty (K15Run1InvN N w d) ∧
      (∀ a, a ≠ laneAgentN r l → d.pc a = c.pc a) ∧
      (inv.fired r l < 8 → ∃ h t cont, d.pc (laneAgentN r l) = some (.waiting h t cont)) ∧
      (inv.fired r l = 8 → d.pc (laneAgentN r l) = none) ∧
      (∀ (r' l' : Fin N), issuedCountN (laneAgentN r' l') d.history = issuedCountN (laneAgentN r' l') c.history) := by
  have hpc := inv.pcSync r l
  rw [atPC] at hpc
  obtain ⟨_, _, s₀, n, agree, hcut, _⟩ := hpc
  have hrf := st.cursor_readFree
  have hbr := k15LaneArgsN_byteRangeRespects N r l
  have hprepEx : ∃ prep, st.cursor.prepare (k15LaneArgsN N r l) s₀ = some prep := by
    cases n with
    | zero => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
    | succ n' => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
  obtain ⟨prep, hprep⟩ := hprepEx
  obtain ⟨prep', hprep', _, _, _, enter⟩ := prepare_agree hbr hrf agree hprep
  have hpl : prepareLocal (k15LaneArgsN N r l) st.cursor c.mem = some prep' := hprep'
  have hent : enterDist (k15LaneArgsN N r l) st.cursor c.mem = some c.mem := by simp [enterDist, hrf.1]
  have runs := Cursor.prepare_code_runs hprep' enter
  let seg := ((k15CursorLaunchN N w).program (laneAgentN r l)).segment st
  have hseg_agent : seg.agent = laneAgentN r l := by
    dsimp only [seg]; rw [k15CursorLaunchN_segment]; rfl
  have hseg_acc : ∀ p ∈ seg.reads c.mem ∪ seg.writes c.mem,
      AccessibleAt (k15CursorLaunchN N w).symm (laneAgentN r l) p := by
    intro p hp
    dsimp only [seg] at hp; rw [k15CursorLaunchN_segment] at hp
    dsimp only [agentProgramLocal] at hp; rw [hpl, hent] at hp
    exact accessibleAt_ofStmtsN r l _ c.mem p hp
  have hrun : seg.run c.mem = some (c.mem.setView (laneAgentN r l) prep'.evaluated.state) := by
    dsimp only [seg]; rw [k15CursorLaunchN_segment]
    dsimp only [agentProgramLocal]; rw [hpl, hent]
    simp [Segment.ofStmts, k15LaneArgsN, runs]
  have hst : step (k15CursorLaunchN N w) c (.agent (laneAgentN r l)) _ :=
    step.segment atPC rfl hseg_agent (fun p hp =>
      ⟨hseg_acc p hp, k15Run1InvN_not_inFlight inv p⟩) hrun
  obtain ⟨inv'⟩ := k15Run1InvN_step ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _, ?_, ?_,
    fun r' l' => issuedCountN_append_segment _ _ _ _ _⟩
  · intro hlt
    have hpc' := inv'.pcSync r l
    have hfeq : inv'.fired r l = inv.fired r l := by
      rw [k15Run1InvN_fired_eq inv', k15Run1InvN_fired_eq inv]; exact issuedCountN_append_segment _ _ _ _ _
    cases hcur : (((k15CursorLaunchN N w).program (laneAgentN r l)).next st c.mem).cursor with
    | none => simp only [Function.update_self, hcur] at hpc'; omega
    | some cur =>
        cases cur with
        | ready _ =>
            cases hnx : ((k15CursorLaunchN N w).program (laneAgentN r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont => exact ⟨h, t, cont, by simp⟩
  · intro h8
    have hpc' := inv'.pcSync r l
    have hfeq : inv'.fired r l = 8 := by
      rw [k15Run1InvN_fired_eq inv', issuedCountN_append_segment, ← k15Run1InvN_fired_eq inv, h8]
    cases hcur : (((k15CursorLaunchN N w).program (laneAgentN r l)).next st c.mem).cursor with
    | none => simp
    | some cur =>
        cases cur with
        | ready _ =>
            cases hnx : ((k15CursorLaunchN N w).program (laneAgentN r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont =>
            simp only [Function.update_self, hcur, hfeq] at hpc'
            obtain ⟨hlt, _⟩ := hpc'
            omega

private theorem k15Run1N_fire_step {N : Nat} {w : CellWrites} {c : Config (K15StateN N)}
    (inv : K15Run1InvN N w c) (r l : Fin N)
    {h : Emission} {t : List Emission} {cont : List (Option MemCell) → K15StateN N}
    (atPC : c.pc (laneAgentN r l) = some (.waiting h t cont))
    (hen1 : inv.fired r l = 1 → 1 ≤ inv.fired l r)
    (hen3 : inv.fired r l = 3 → ∀ u : Fin N, 3 ≤ inv.fired r u)
    (hen5 : inv.fired r l = 5 → 5 ≤ inv.fired l r)
    (hen7 : inv.fired r l = 7 → ∀ u : Fin N, 7 ≤ inv.fired r u) :
    ∃ d, step (k15CursorLaunchN N w) c (.agent (laneAgentN r l)) d ∧
      Nonempty (K15Run1InvN N w d) ∧
      (∀ a, a ≠ laneAgentN r l → d.pc a = c.pc a) ∧
      (∃ st', d.pc (laneAgentN r l) = some (.ready st')) ∧
      (∀ r' l', issuedCountN (laneAgentN r' l') d.history =
        issuedCountN (laneAgentN r' l') c.history + if r = r' ∧ l = l' then 1 else 0) := by
  have hpc := inv.pcSync r l
  rw [atPC] at hpc
  obtain ⟨hfLt, rfl, rfl, _⟩ := hpc
  have hacc : (k15RoundEmN N 0 1 r l ⟨inv.fired r l, hfLt⟩).event.AccessibleBy
      (k15CursorLaunchN N w).symm (laneAgentN r l) := by
    intro kind p mode hmem
    obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
    have hjl : j < 8 := by omega
    simp only [hj] at hmem
    interval_cases j <;> simp [k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses] at hmem
    all_goals (rcases hmem with ⟨_, hp, _⟩ <;> (rw [hp]; exact ⟨trivial, Or.inr rfl⟩))
  have hfireEx : ∃ mem pend rv, Fire (k15CursorLaunchN N w) c.toMachine
      (k15RoundEmN N 0 1 r l ⟨inv.fired r l, hfLt⟩) mem pend rv := by
    obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
    have hjl : j < 8 := by omega
    simp only [hj] at hen1 hen3 hen5 hen7 ⊢
    interval_cases j
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := inv.flag0Val l r
      have hge1 := hen1 rfl
      have hnz : inv.fired l r ≠ 0 := by omega
      simp only [hnz, ↓reduceIte] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddrN r (0 + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => inv.phaseVal r)⟩
    · have hph := inv.phaseVal r
      have hgeN : N * 1 ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
        calc N * 1 = ∑ _u : Fin N, 1 := by simp
          _ ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
              apply Finset.sum_le_sum; intro u _
              have hu := hen3 rfl u
              unfold phaseContrib; split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounterN r 0) .ge (N * 1) (.atomic .cta .acquire) _ hph hgeN⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := inv.flag1Val l r
      have hge5 := hen5 rfl
      have hgt4 : ¬ (inv.fired l r ≤ 4) := by omega
      simp only [hgt4, ↓reduceIte] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddrN r (N + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => inv.phaseVal r)⟩
    · have hph := inv.phaseVal r
      have hge2N : N * 2 ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
        calc N * 2 = ∑ _u : Fin N, 2 := by simp
          _ ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
              apply Finset.sum_le_sum; intro u _
              have hu := hen7 rfl u
              unfold phaseContrib; split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounterN r 0) .ge (N * 2) (.atomic .cta .acquire) _ hph hge2N⟩
  obtain ⟨mem, pend, rv, hfire⟩ := hfireEx
  have hact := k15RoundEmN_actor N 0 1 r l ⟨inv.fired r l, hfLt⟩
  have hfg : FireGroup (k15CursorLaunchN N w) (laneAgentN r l) c.toMachine
      [k15RoundEmN N 0 1 r l ⟨inv.fired r l, hfLt⟩]
      ⟨mem, c.history ++ [.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l ⟨inv.fired r l, hfLt⟩)], pend⟩ [rv] :=
    FireGroup.cons (by rw [hact]; exact hacc)
      (fun _ p _ _ => k15Run1InvN_not_inFlight inv p)
      (not_pendingFence_of_emptyN inv.pendingEmpty) hfire (FireGroup.nil _)
  have hst : step (k15CursorLaunchN N w) c (.agent (laneAgentN r l)) _ :=
    step.fire atPC (by intro x hx; simp at hx; subst hx; rw [hact]; simp [Agent.within]) hfg
  obtain ⟨inv'⟩ := k15Run1InvN_step ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _,
    ⟨cont [rv], Function.update_self _ _ _⟩, fun r' l' => ?_⟩
  rw [issuedCountN_append_issued]
  by_cases hrl : r = r' ∧ l = l'
  · rcases hrl with ⟨rfl, rfl⟩; simp
  · have hne : laneAgentN r l ≠ laneAgentN r' l' := fun h => hrl (laneAgentN_inj h)
    simp [hne, hrl]

/-- All `N * N` lane pairs `(r, l) : Fin N × Fin N` in deterministic order. -/
def allLanesN (N : Nat) : List (Fin N × Fin N) :=
  (List.finRange N).flatMap fun r => (List.finRange N).map fun l => (r, l)

theorem allLanesN_nodup (N : Nat) : (allLanesN N).Nodup := by
  unfold allLanesN
  rw [List.nodup_flatMap]
  refine ⟨fun r _ => (List.nodup_finRange N).map (fun a b h => by injection h), ?_⟩
  refine (List.nodup_finRange N).pairwise_of_forall_ne fun r₁ _ r₂ _ hne => ?_
  intro x hx₁ hx₂
  simp only [List.mem_map, List.mem_finRange, true_and] at hx₁ hx₂
  obtain ⟨_, rfl⟩ := hx₁
  obtain ⟨_, h2⟩ := hx₂
  injection h2 with hr
  exact hne hr.symm

theorem mem_allLanesN {N : Nat} (p : Fin N × Fin N) : p ∈ allLanesN N := by
  unfold allLanesN
  simp [List.mem_flatMap, List.mem_map, List.mem_finRange]

/-- Advance a list of distinct lanes through one wave `k < 8` (one `segment` + one `fire`
per lane in `todo`), assuming every lane already has `issuedCountN ≥ k`, lanes in `todo`
have `issuedCountN = k` and are `.ready`, and lanes not in `todo` have `issuedCountN = k + 1`
and are `.ready`. -/
private theorem k15Run1N_wave_list {N : Nat} {w : CellWrites} (k : Nat) (hk : k < 8)
    (todo : List (Fin N × Fin N)) (hnd : todo.Nodup)
    (c : Config (K15StateN N)) (inv : K15Run1InvN N w c)
    (hready : ∀ r l : Fin N, ∃ st, c.pc (laneAgentN r l) = some (.ready st))
    (hcnt : ∀ r l : Fin N, issuedCountN (laneAgentN r l) c.history =
      if (r, l) ∈ todo then k else k + 1) :
    ∃ sched d, Run (k15CursorLaunchN N w) c sched d ∧
      Nonempty (K15Run1InvN N w d) ∧
      (∀ r l : Fin N, ∃ st, d.pc (laneAgentN r l) = some (.ready st)) ∧
      (∀ r l : Fin N, issuedCountN (laneAgentN r l) d.history = k + 1) := by
  induction todo generalizing c with
  | nil =>
      refine ⟨[], c, .nil c, ⟨inv⟩, hready, fun r l => by simpa using hcnt r l⟩
  | cons hd tl ih =>
      obtain ⟨r, l⟩ := hd
      obtain ⟨hnotIn, hnd'⟩ := List.nodup_cons.mp hnd
      obtain ⟨st, hpc⟩ := hready r l
      have hfr : inv.fired r l = k := by
        rw [k15Run1InvN_fired_eq inv r l, hcnt r l]; simp
      obtain ⟨c₁, hs1, ⟨inv₁⟩, hpc1Other, hwait1, -, hcnt1⟩ := k15Run1N_seg_step inv r l hpc
      obtain ⟨h, t, cont, hpc1⟩ := hwait1 (by omega)
      have hfr1 : ∀ r' l' : Fin N, inv₁.fired r' l' =
          if (r', l') ∈ (r, l) :: tl then k else k + 1 := fun r' l' => by
        rw [k15Run1InvN_fired_eq inv₁ r' l', hcnt1 r' l', hcnt r' l']
      obtain ⟨c₂, hs2, ⟨inv₂⟩, hpc2Other, ⟨st2, hpc2⟩, hcnt2⟩ :=
        k15Run1N_fire_step inv₁ r l hpc1
          (fun h1 => by rw [hfr1 l r]; have : k = 1 := (by rw [hfr1 r l] at h1; simpa using h1); split_ifs <;> omega)
          (fun h3 u => by rw [hfr1 r u]; have : k = 3 := (by rw [hfr1 r l] at h3; simpa using h3); split_ifs <;> omega)
          (fun h5 => by rw [hfr1 l r]; have : k = 5 := (by rw [hfr1 r l] at h5; simpa using h5); split_ifs <;> omega)
          (fun h7 u => by rw [hfr1 r u]; have : k = 7 := (by rw [hfr1 r l] at h7; simpa using h7); split_ifs <;> omega)
      have hready2 : ∀ r' l' : Fin N, ∃ st', c₂.pc (laneAgentN r' l') = some (.ready st') := by
        intro r' l'
        by_cases hrl : r' = r ∧ l' = l
        · rcases hrl with ⟨rfl, rfl⟩; exact ⟨st2, hpc2⟩
        · have hne : laneAgentN r' l' ≠ laneAgentN r l := fun h => hrl (laneAgentN_inj h)
          rw [hpc2Other _ hne, hpc1Other _ hne]
          exact hready r' l'
      have hcnt2' : ∀ r' l' : Fin N, issuedCountN (laneAgentN r' l') c₂.history =
          if (r', l') ∈ tl then k else k + 1 := by
        intro r' l'
        rw [hcnt2 r' l', hcnt1 r' l', hcnt r' l']
        by_cases hrl : r = r' ∧ l = l'
        · rcases hrl with ⟨rfl, rfl⟩
          simp [hnotIn]
        · have hne : (r', l') ≠ (r, l) := fun heq => hrl (by injection heq with h1 h2; exact ⟨h1.symm, h2.symm⟩)
          simp [hrl, hne]
      obtain ⟨sched', d, hrun', hinv', hready', hcnt'⟩ := ih hnd' c₂ inv₂ hready2 hcnt2'
      exact ⟨.agent (laneAgentN r l) :: .agent (laneAgentN r l) :: sched', d,
        .cons hs1 (.cons hs2 hrun'), hinv', hready', hcnt'⟩

/-- Drain the final exit segment for every lane in `todo` once all 8 groups have fired. -/
private theorem k15Run1N_exit_list {N : Nat} {w : CellWrites}
    (todo : List (Fin N × Fin N)) (hnd : todo.Nodup)
    (c : Config (K15StateN N)) (inv : K15Run1InvN N w c)
    (hcnt : ∀ r l : Fin N, issuedCountN (laneAgentN r l) c.history = 8)
    (hpc : ∀ r l : Fin N, if (r, l) ∈ todo then ∃ st, c.pc (laneAgentN r l) = some (.ready st)
      else c.pc (laneAgentN r l) = none) :
    ∃ sched d, Run (k15CursorLaunchN N w) c sched d ∧
      Nonempty (K15Run1InvN N w d) ∧
      (∀ r l : Fin N, d.pc (laneAgentN r l) = none) := by
  induction todo generalizing c with
  | nil =>
      exact ⟨[], c, .nil c, ⟨inv⟩, fun r l => by simpa using hpc r l⟩
  | cons hd tl ih =>
      obtain ⟨r, l⟩ := hd
      obtain ⟨hnotIn, hnd'⟩ := List.nodup_cons.mp hnd
      have hst0 := hpc r l; simp only [List.mem_cons, true_or, ↓reduceIte] at hst0
      obtain ⟨st, hpcRL⟩ := hst0
      have hfr : inv.fired r l = 8 := by rw [k15Run1InvN_fired_eq inv r l, hcnt r l]
      obtain ⟨c₁, hs1, ⟨inv₁⟩, hpc1Other, -, hnone1, hcnt1⟩ := k15Run1N_seg_step inv r l hpcRL
      have hpc1 : ∀ r' l' : Fin N, if (r', l') ∈ tl then ∃ st', c₁.pc (laneAgentN r' l') = some (.ready st')
          else c₁.pc (laneAgentN r' l') = none := by
        intro r' l'
        by_cases hrl : r' = r ∧ l' = l
        · rcases hrl with ⟨rfl, rfl⟩
          simp only [hnotIn, ↓reduceIte]
          exact hnone1 hfr
        · have hne : laneAgentN r' l' ≠ laneAgentN r l := fun h => hrl (laneAgentN_inj h)
          have hnePair : (r', l') ≠ (r, l) := fun heq => hrl (by injection heq with h1 h2; exact ⟨h1, h2⟩)
          rw [hpc1Other _ hne]
          have := hpc r' l'
          simpa [hnePair] using this
      obtain ⟨sched', d, hrun', hinv', hnone'⟩ :=
        ih hnd' c₁ inv₁ (fun r' l' => (hcnt1 r' l').trans (hcnt r' l')) hpc1
      exact ⟨.agent (laneAgentN r l) :: sched', d, .cons hs1 hrun', hinv', hnone'⟩

/-- Symbolic-`N` single-round completion theorem: for every `N ≥ 2`, every `w : CellWrites`,
and every initial state satisfying `FlagsInitZeroN N init`, `k15CursorLaunchN N w` admits
a complete run (witnessing non-vacuity of `k15CursorLaunchN_barrier_hb` for all `N ≥ 2`). -/
theorem k15CursorLaunchN_completes_aux (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final ∧
      Complete final := by
  let c₀ := (k15CursorLaunchN N w).initial init
  have hwaves : ∀ m ≤ 8, ∃ sched c,
      Run (k15CursorLaunchN N w) c₀ sched c ∧
      Nonempty (K15Run1InvN N w c) ∧
      (∀ r l : Fin N, ∃ st, c.pc (laneAgentN r l) = some (.ready st)) ∧
      (∀ r l : Fin N, issuedCountN (laneAgentN r l) c.history = m) := by
    intro m hm
    induction m with
    | zero =>
        refine ⟨[], c₀, .nil c₀, ⟨k15Run1InvN_initial hzero⟩, fun r l => ?_, fun r l => by
          simp [c₀, Launch.initial, issuedCountN]⟩
        exact ⟨⟨r, l, (k15Body "flag" r.val r.val N 1).start, .start⟩,
          by simp [c₀, Launch.initial, k15CursorLaunchN_start_lane]⟩
    | succ k ih =>
        obtain ⟨s₁, c₁, hr₁, ⟨inv₁⟩, hready₁, hcnt₁⟩ := ih (by omega)
        obtain ⟨s₂, c₂, hr₂, hinv₂, hready₂, hcnt₂⟩ :=
          k15Run1N_wave_list k (by omega) (allLanesN N) (allLanesN_nodup N) c₁ inv₁ hready₁
            (fun r l => by simp [mem_allLanesN, hcnt₁ r l])
        exact ⟨s₁ ++ s₂, c₂, run_appendN hr₁ hr₂, hinv₂, hready₂, hcnt₂⟩
  obtain ⟨s₈, c₈, hr₈, ⟨inv₈⟩, hready₈, hcnt₈⟩ := hwaves 8 (le_refl _)
  obtain ⟨sE, f, hrE, ⟨invF⟩, hnoneF⟩ :=
    k15Run1N_exit_list (allLanesN N) (allLanesN_nodup N) c₈ inv₈ hcnt₈
      (fun r l => by simp [mem_allLanesN, hready₈ r l])
  refine ⟨s₈ ++ sE, f, run_appendN hr₈ hrE, ?_, fun o ho => by rw [invF.pendingEmpty] at ho; cases ho⟩
  intro a
  cases hpc : f.pc a with
  | none => rfl
  | some cur =>
      obtain ⟨r, l, rfl⟩ := invF.liveOnly a (by simp [hpc])
      rw [hnoneF r l] at hpc; cases hpc

end VeriTile.Bench.T06.Proofs.FallbackBarrierN
