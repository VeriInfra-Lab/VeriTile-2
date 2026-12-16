import bench.dist.tutorials.T06.Proofs.ShardBarrier
import bench.dist.tutorials.T06.Proofs.HostShardLaunch
import bench.dist.tutorials.T06.Proofs.FallbackBarrier
import VeriTile.Dist.FiniteRuns

/-! #1786. Separate finite scheduler bounds for arbitrary-shard T06
schedules and the two-rank fallback barrier. -/

namespace VeriTile.Bench.T06
open VeriTile.Dist

private theorem total_drop {P I : Type} [Fintype I] (actors : I → Agent)
    (cost : Option (Cursor P) → Nat) (pc : Agent → Option (Cursor P))
    {a : Agent} (i : I) (hi : actors i = a) (after : Option (Cursor P)) (owed : Nat)
    (drop : cost after + owed < cost (pc a)) :
    (∑ j, cost ((Function.update pc a after) (actors j))) + owed <
      ∑ j, cost (pc (actors j)) := by
  classical
  rw [show owed = ∑ j : I, if j = i then owed else 0 by simp, ← Finset.sum_add_distrib]
  apply Finset.sum_lt_sum
  · intro j _
    by_cases eq : actors j = a
    · simp only [eq, Function.update_apply, ↓reduceIte]
      split <;> omega
    · have ne : j ≠ i := fun e => eq (e ▸ hi)
      simp [eq, ne]
  · exact ⟨i, Finset.mem_univ _, by simpa [hi, Function.update_apply] using drop⟩

#axiomsClean total_drop
#print_trust_assumptions total_drop

/-- At most seven groups per actor. Reserve a segment, a firing and up
to two outstanding transfers per group, plus a finish segment. -/
private def scriptCost : Option (Cursor Nat) → Nat
  | none => 0
  | some (.ready pc) => 4 * (7 - pc) + 1
  | some (.waiting _ _ k) => 4 * (7 - k []) + 4

private def scriptOK : Option (Cursor Nat) → Prop
  | some (.waiting _ xs k) => xs.length ≤ 1 ∧ ∀ values, k values = k []
  | _ => True

private def shortNext (n : Nat) (out : Next Nat) :=
  out = .finish ∨ (n < 7 ∧ ∃ (h : Emission) (t : List Emission), t.length ≤ 1 ∧ out = .emitGroup h t (fun _ => n + 1))

private theorem list_next (a : Agent) (xs : List Event) (len : xs.length ≤ 7) (n : Nat) :
    shortNext n (match xs[n]? with
      | some e => .emitGroup ⟨a,e,.noValue⟩ [] (fun _ => n + 1)
      | none => .finish) := by
  cases get : xs[n]? with
  | none => exact .inl rfl
  | some e => exact .inr ⟨(List.getElem?_eq_some_iff.mp get).1.trans_le len, _, [], by decide, rfl⟩

#axiomsClean list_next
#print_trust_assumptions list_next

private theorem pending_le {P} {l : Launch P} {a m es f vs}
    (fire : FireGroup l a m es f vs) : f.pending.length ≤ m.pending.length + es.length := by
  induction fire with
  | nil => simp
  | @cons s x mem pending v xs final vs _ _ _ one _ ih =>
    have le : pending.length ≤ s.pending.length + 1 := by cases one <;> simp
    simp only [List.length_cons] at ih ⊢
    omega

#axiomsClean pending_le
#print_trust_assumptions pending_le

private theorem short_bound {I : Type} [Fintype I] (actors : I → Agent) (l : Launch Nat)
    (starts : ∀ a, (l.start a).isSome → ∃ i, actors i = a)
    (advance : ∀ a n mem, shortNext n ((l.program a).next n mem))
    (init : DistState) {cs f} (run : Run l (l.initial init) cs f) :
    cs.length ≤ Fintype.card I * 29 := by
  let budget (s : Config Nat) := (∑ i, scriptCost (s.pc (actors i))) + s.pending.length
  let valid (s : Config Nat) := ∀ a, scriptOK (s.pc a) ∧ ((s.pc a).isSome → ∃ i, actors i = a)
  apply le_trans (b := budget (l.initial init))
  · refine Run.length_le_of_decreasing (fun s k => valid s ∧ k = budget s) ?_ run ⟨?_, rfl⟩
    · rintro s k ch t ⟨ok, rfl⟩ move
      have update (a) (live : (s.pc a).isSome) (new) (legal : scriptOK new) (m : Machine)
          (pay : Nat) (due : m.pending.length ≤ s.pending.length + pay)
          (less : scriptCost new + pay < scriptCost (s.pc a)) :
          ∃ k < budget s, valid ⟨m, Function.update s.pc a new⟩ ∧
            k = budget ⟨m, Function.update s.pc a new⟩ := by
        obtain ⟨i, hi⟩ := (ok a).2 live
        refine ⟨_, ?_, ?_, rfl⟩
        · have h := total_drop actors scriptCost s.pc i hi new pay less
          unfold budget
          dsimp only
          omega
        · intro b
          by_cases eq : b = a
          · subst b
            exact ⟨by simpa [Function.update_apply] using legal, fun _ => ⟨_, hi⟩⟩
          · simpa [Function.update_of_ne eq] using ok b
      cases move with
      | @segment a pc seg mem atPC =>
        refine update a (by simp [atPC]) _ ?_ _ 0 le_rfl ?_
        · rcases advance a pc s.mem with fin | ⟨_, h, t, len, out⟩
          · rw [fin]; trivial
          · rw [out]; exact ⟨len, fun _ => rfl⟩
        · rw [atPC]
          rcases advance a pc s.mem with fin | ⟨lt, h, t, len, out⟩
          · rw [fin]; simp [scriptCost, Next.cursor]
          · rw [out]; simp only [scriptCost, Next.cursor]; omega
      | @fire a x xs k final vs atPC own events =>
        have legal := (ok a).1
        rw [atPC] at legal
        obtain ⟨len, fixed⟩ := legal
        refine update a (by simp [atPC]) (some (.ready (k vs))) trivial final _
          (pending_le events) ?_
        rw [atPC, fixed vs]
        simp only [scriptCost, List.length_cons]
        omega
      | @deliver pre post o b old pend =>
        refine ⟨_, ?_, ok, rfl⟩
        unfold budget
        apply Nat.add_lt_add_left
        rw [pend]
        simp
    · intro a
      refine ⟨?_, fun live => starts a (by simpa [Launch.initial] using live)⟩
      cases atStart : l.start a <;> simp [Launch.initial, atStart, scriptOK]
  · unfold budget
    rw [show (l.initial init).pending.length = 0 from rfl, Nat.add_zero]
    apply le_trans (b := ∑ _ : I, (29 : Nat))
    · apply Finset.sum_le_sum
      intro i _
      cases h : l.start (actors i) <;> simp [Launch.initial, h, scriptCost]
      omega
    · simp

#axiomsClean short_bound
#print_trust_assumptions short_bound

namespace ShardBarrier
open private active_cases from bench.dist.tutorials.T06.Proofs.ShardBarrier

/-- Arbitrary shard and selected final-reader PID on four ranks. Each rank
has at most three actors. PID zero can share the sender and reader. -/
theorem step_bound (tma : Bool) (rows cols pid : Nat) (w : CellWrites)
    (init : DistState) {cs f} (run : Run (launch tma rows cols pid w)
      ((launch tma rows cols pid w).initial init) cs f) :
    cs.length ≤ 348 := by
  let who : Fin 4 × Option Bool → Agent := fun i =>
    match i.2 with
    | none => Shard.sender i.1
    | some Bool.false => ShardReaders.actor i.1 pid
    | some Bool.true => proxy i.1.val pid
  apply short_bound who _ _ _ init run
  · intro a start
    have act : isActive pid a = Bool.true := by
      cases h : isActive pid a <;> simp [launch, h] at start ⊢
    rcases active_cases act with ⟨r, rfl⟩ | ⟨_, r, rfl⟩ | ⟨r, rfl⟩
    · exact ⟨(r, none), rfl⟩
    · exact ⟨(r, some Bool.false), rfl⟩
    · exact ⟨(r, some Bool.true), rfl⟩
  · intro a pc _
    apply list_next a (script rows cols pid a) _ pc
    simp only [script]
    split_ifs <;> simp [WorldBarrier.ranks]

#axiomsClean step_bound
#print_trust_assumptions step_bound

end ShardBarrier

private abbrev GridSlot (n : Nat) := Fin 4 × (Bool ⊕ Fin n)

private def gridAgent (tma : Bool) (rows cols : Nat) :
    GridSlot (WholeGrid.numReaders tma rows cols) → Agent := fun i =>
  match i.2 with
  | .inl Bool.false => Shard.sender i.1
  | .inl Bool.true => WholeGrid.proxy tma rows cols i.1.val
  | .inr pid => ShardReaders.actor i.1 pid.val

private theorem grid_cover {tma rows cols a}
    (h : WholeGrid.isActive tma rows cols a = Bool.true) :
    ∃ i, gridAgent tma rows cols i = a := by
  rcases WholeGrid.active_cases h with ⟨r, rfl⟩ | ⟨r, pid, _, lt, rfl⟩ | ⟨r, rfl⟩
  · exact ⟨(r, .inl Bool.false), rfl⟩
  · exact ⟨(r, .inr ⟨pid, lt⟩), rfl⟩
  · exact ⟨(r, .inl Bool.true), rfl⟩

#axiomsClean grid_cover
#print_trust_assumptions grid_cover

private theorem grid_next (tma : Bool) (rows cols : Nat) (w : CellWrites) (a : Agent)
    (pc : Nat) (mem : DistState) :
    shortNext pc (((WholeGrid.launch tma rows cols w).program a).next pc mem) := by
  apply list_next a (WholeGrid.script tma rows cols a) _ pc
  by_cases active : WholeGrid.isActive tma rows cols a = Bool.true
  · rcases WholeGrid.active_cases active with ⟨r, rfl⟩ | ⟨r, pid, pos, lt, rfl⟩ | ⟨r, rfl⟩
    · by_cases h : 0 < WholeGrid.numReaders tma rows cols
      · rw [WholeGrid.script_sender_pos tma rows cols h]; simp
      · rw [WholeGrid.script_sender_zero tma rows cols (by omega)]; simp
    · rw [WholeGrid.script_reader_pos tma rows cols r pos lt]; simp
    · rw [WholeGrid.script_proxy]; simp [WorldBarrier.ranks]
  · rw [WholeGrid.script_inactive tma rows cols a (Bool.eq_false_iff.mpr active)]; simp

#axiomsClean grid_next
#print_trust_assumptions grid_next

/-- All readers in the four-rank K12 → T06:398 → K13/K14 suffix,
including the case of no readers. The bound counts a separate sender
even when the PID-zero reader shares that actor. -/
theorem WholeGrid.step_bound (tma : Bool) (rows cols : Nat) (w : CellWrites)
    (init : DistState) {cs f} (run : Run (WholeGrid.launch tma rows cols w)
      ((WholeGrid.launch tma rows cols w).initial init) cs f) :
    cs.length ≤ 4 * (2 + WholeGrid.numReaders tma rows cols) * 29 := by
  have start (a) (on : ((WholeGrid.launch tma rows cols w).start a).isSome) :
      ∃ i, gridAgent tma rows cols i = a := by
    apply grid_cover
    cases h : WholeGrid.isActive tma rows cols a <;> simp [WholeGrid.launch, h] at on ⊢
  simpa [GridSlot, Fintype.card_prod, Fintype.card_sum] using
    short_bound _ _ start (grid_next tma rows cols w) init run

#axiomsClean WholeGrid.step_bound
#print_trust_assumptions WholeGrid.step_bound

namespace HostShard
open VeriTile.Tests.E2ReadsFromDetermined FullHost

private theorem native_next (w : CellWrites) (a : Agent) (pc : Nat) (mem : DistState) :
    shortNext pc (((lineLaunch native w).program a).next pc mem) := by
  let groups := (native a).getD []
  have sizes : groups.length ≤ 7 ∧ ∀ g ∈ groups, g.2.length ≤ 1 := by
    unfold groups native
    cases roleOf a with
    | none => simp
    | some role =>
      cases role with
      | k11 r e t =>
        simp only [Option.getD_some, k11BodyGroups]
        split <;> simp [k11Send, k11Recv, k11Arrive, k11Wait]
      | _ => simp
  change shortNext pc (lineNext groups pc)
  unfold lineNext
  cases get : groups[pc]? with
  | none => exact .inl rfl
  | some g =>
    exact .inr ⟨(List.getElem?_eq_some_iff.mp get).1.trans_le sizes.1, _, _,
      sizes.2 g (List.mem_of_getElem? get), rfl⟩

#axiomsClean native_next
#print_trust_assumptions native_next

/-- The aggregate-host arbitrary-shard schedule adds four rank sweeps
and four banks of 256 native K11 participants to the whole-grid suffix.
Each host sweep is one segment, regardless of shard size. -/
theorem Shape.step_bound (g : Shape) (init : DistState)
    {cs f} (run : Run g.launch (g.launch.initial init) cs f) :
    cs.length ≤ (4 + 1024 + 4 * (2 + WholeGrid.numReaders g.tma g.rows g.cols)) * 29 := by
  let who : (Fin 4 ⊕ ((Fin 2 × Fin 2) × NativeBank.Participant)) ⊕
      GridSlot (WholeGrid.numReaders g.tma g.rows g.cols) → Agent
    | .inl (.inl k) => .rank k.val
    | .inl (.inr ((n, e), u)) => (Bank.mk n e).who u
    | .inr i => gridAgent g.tma g.rows g.cols i
  have starts (a) (on : (g.launch.start a).isSome) : ∃ i, who i = a := by
    classical
    cases a with
    | rank k =>
      have lt : k < 4 := by simpa [Shape.launch] using on
      exact ⟨.inl (.inl ⟨k, lt⟩), rfl⟩
    | thread c grp t =>
      have inside : ¬ Shape.outside (.thread c grp t) := by
        intro bad; simp [Shape.launch, bad] at on
      unfold Shape.outside at inside
      push Not at inside
      obtain ⟨b, u, eq⟩ := inside
      exact ⟨.inl (.inr ((b.n, b.e), u)), eq⟩
    | group => simp [Shape.launch, Shape.suffix, WholeGrid.launch, WholeGrid.isActive] at on
    | cta c =>
      have cover : WholeGrid.isActive g.tma g.rows g.cols (.cta c) = Bool.true := by
        cases h : WholeGrid.isActive g.tma g.rows g.cols (.cta c) <;>
          simp [Shape.launch, Shape.suffix, WholeGrid.launch, h] at on ⊢
      obtain ⟨i, eq⟩ := grid_cover cover
      exact ⟨.inr i, eq⟩
  have prog (a pc mem) : shortNext pc ((g.launch.program a).next pc mem) := by
    cases a with
    | rank => exact .inl rfl
    | thread => exact native_next g.w _ pc mem
    | cta c => exact grid_next g.tma g.rows g.cols g.w (.cta c) pc mem
    | group c q => exact grid_next g.tma g.rows g.cols g.w (.group c q) pc mem
  simpa [Fintype.card_sum, Fintype.card_prod, NativeBank.Participant, GridSlot] using
    short_bound who g.launch starts prog init run

#axiomsClean Shape.step_bound
#print_trust_assumptions Shape.step_bound

end HostShard

private def issued : Occurrence → Bool
  | .issued .. => Bool.true
  | _ => Bool.false

/-- Every issuance in the history must occupy one of the slots recorded
by the fallback invariant. An injection between emissions themselves
would not suffice because the same instruction can fire twice. -/
private theorem issued_le {h : History} {I : Type} [Fintype I] (index : I → Nat)
    (cover : ∀ j : Fin h.length, issued (h.get j) → ∃ i, index i = j.val) :
    h.countP issued ≤ Fintype.card I := by
  let positions := (List.finRange h.length).filter (issued ∘ h.get)
  have distinct : (positions.map Fin.val).Nodup :=
    List.Nodup.map Fin.val_injective ((List.nodup_finRange _).filter _)
  have sub : positions.map Fin.val ⊆ Finset.univ.toList.map index := by
    intro x hx
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
    obtain ⟨i, hi⟩ := cover j (List.mem_filter.mp hj).2
    exact List.mem_map.mpr ⟨i, by simp, hi⟩
  have le := (distinct.subperm sub).length_le
  rw [← List.map_get_finRange h, List.countP_map, List.countP_eq_length_filter]
  simpa [positions] using le

#axiomsClean issued_le
#print_trust_assumptions issued_le

private def ready {P} : Option (Cursor P) → Nat
  | some (.ready _) => 1
  | _ => 0

private theorem fallback_bound {P I : Type} [Fintype I] (actors : I → Agent)
    (inj : Function.Injective actors) (l : Launch P) (init : DistState) (limit : Nat)
    (invariant : ∀ cs f, Run l (l.initial init) cs f →
      f.pending = [] ∧ f.history.countP issued ≤ limit ∧
      ∀ a, (f.pc a).isSome → ∃ i, actors i = a)
    {cs f} (run : Run l (l.initial init) cs f) :
    cs.length ≤ 2 * limit + Fintype.card I := by
  let available (pc : Agent → Option (Cursor P)) := ∑ i, ready (pc (actors i))
  let fuel (s : Config P) := 2 * (limit - s.history.countP issued) + available s.pc
  apply le_trans (b := fuel (l.initial init))
  · refine Run.length_le_of_decreasing (fun s k =>
      (∃ ds, Run l (l.initial init) ds s) ∧ k = fuel s) ?_ run ⟨⟨[], .nil _⟩, rfl⟩
    rintro s k ch u ⟨⟨ds, prev⟩, rfl⟩ mv
    have snoc {s t u : Config P} {xs ch}
        (pr : Run l s xs t) (st : step l t ch u) : Run l s (xs ++ [ch]) u := by
      induction pr with
      | nil => exact .cons st (.nil _)
      | cons first _ ih => exact .cons first (ih st)
    have after := snoc prev mv
    have le := (invariant _ _ after).2.1
    obtain ⟨empty, _, live⟩ := invariant _ _ prev
    refine ⟨_, ?_, ⟨_, after⟩, rfl⟩
    unfold fuel
    cases mv with
    | @segment a pc seg mem atPC =>
      obtain ⟨i, hi⟩ := live a (by simp [atPC])
      simp only [List.countP_append, List.countP_cons, issued, List.countP_nil,
        Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      apply Nat.add_lt_add_left
      apply lt_of_eq_of_lt (Nat.add_zero _).symm
      apply total_drop actors ready s.pc i hi
      rw [atPC]
      cases (l.program a).next pc s.mem <;> simp [Next.cursor, ready]
    | @fire a x t k final vs atPC own events =>
      obtain ⟨i, hi⟩ := live a (by simp [atPC])
      have one : s.history.countP issued < final.history.countP issued := by
        have history {a es m f values} (g : FireGroup l a m es f values) :
            f.history = m.history ++ es.map (.issued a) := by
          induction g with
          | nil => simp
          | cons _ _ _ _ _ ih => simp [ih]
        rw [history events]
        simp [List.countP_append, issued]
      have inc : available (Function.update s.pc a (some (.ready (k vs)))) ≤ available s.pc + 1 := by
        classical
        unfold available
        rw [show 1 = ∑ j : I, if j = i then (1 : Nat) else 0 by simp, ← Finset.sum_add_distrib]
        apply Finset.sum_le_sum
        intro j _
        by_cases eq : actors j = a
        · have ji := inj (eq.trans hi.symm)
          simp [ji, hi, Function.update_apply, ready]
        · simp [eq]
      dsimp only at le ⊢
      omega
    | deliver pend =>
      rw [empty] at pend
      simp at pend
  · unfold fuel
    apply Nat.add_le_add (Nat.mul_le_mul_left _ (Nat.sub_le _ _))
    apply le_trans (b := ∑ _ : I, (1 : Nat))
    · apply Finset.sum_le_sum
      intro i _
      unfold ready
      split <;> decide
    · simp

#axiomsClean fallback_bound
#print_trust_assumptions fallback_bound

private theorem slot_bound {h : History} (n : Nat) (count : Fin 2 → Fin 2 → Nat)
    (cap : ∀ r l, count r l ≤ n)
    (pos : ∀ r l, Fin (count r l) → Nat)
    (cover : ∀ j : Fin h.length, issued (h.get j) →
      ∃ r l k, j.val = pos r l k) :
    h.countP issued ≤ 4 * n := by
  let index (u : Fin 2 × Fin 2 × Fin n) :=
    if lt : u.2.2.val < count u.1 u.2.1 then pos u.1 u.2.1 ⟨u.2.2.val, lt⟩ else 0
  have hit (j : Fin h.length) (yes : issued (h.get j)) : ∃ i, index i = j.val := by
    obtain ⟨r, l, k, eq⟩ := cover j yes
    exact ⟨(r, l, ⟨k.val, k.isLt.trans_le (cap r l)⟩),
      by simpa [index, k.isLt] using eq.symm⟩
  simpa [Fintype.card_prod, ← mul_assoc] using issued_le index hit

#axiomsClean slot_bound
#print_trust_assumptions slot_bound

namespace Proofs.FallbackBarrier
open VeriTile.Tests.K15CursorLaunch
open private laneAgent_inj K15Run1Inv K15Run2Inv k15Run1Inv_run k15Run2Inv_run
  K15Run1Inv.pendingEmpty K15Run1Inv.liveOnly K15Run1Inv.fired K15Run1Inv.firedLe
  K15Run1Inv.pos K15Run1Inv.histClassify K15Run2Inv.pendingEmpty K15Run2Inv.liveOnly
  K15Run2Inv.fired K15Run2Inv.firedLe K15Run2Inv.pos K15Run2Inv.histClassify
  from bench.dist.tutorials.T06.Proofs.FallbackBarrier

private def thread (i : Fin 2 × Fin 2) := laneAgent i.1 i.2

private theorem thread_injective : Function.Injective thread := by
  intro i j eq
  obtain ⟨a, b⟩ := laneAgent_inj eq
  exact Prod.ext a b

#axiomsClean thread_injective
#print_trust_assumptions thread_injective

/-- The two-rank K15 cursor launch has four lanes issuing at most eight
events each, including both inlined K16 banks. This assumes zeroed words
in both banks and does not validate the pinned host allocation. -/
theorem k15_single_bound (w : CellWrites) (init : DistState) (zero : FlagsInitZero init)
    {cs f} (run : Run (k15CursorLaunch w) ((k15CursorLaunch w).initial init) cs f) :
    cs.length ≤ 68 := by
  apply fallback_bound thread thread_injective _ init (4 * 8) _ run
  intro ds s prefixRun
  obtain ⟨inv⟩ := k15Run1Inv_run zero prefixRun
  refine ⟨K15Run1Inv.pendingEmpty inv, ?_, ?_⟩
  · apply slot_bound 8 (K15Run1Inv.fired inv) (K15Run1Inv.firedLe inv) (K15Run1Inv.pos inv)
    intro j yes
    rcases K15Run1Inv.histClassify inv j.val j.isLt (s.history.get j)
      (List.getElem?_eq_getElem j.isLt) with ⟨r, l, rd, seg⟩ | ⟨r, l, k, eq, _⟩
    · rw [seg] at yes
      cases yes
    · exact ⟨r, l, k, eq⟩
  · intro a on
    obtain ⟨r, l, rfl⟩ := K15Run1Inv.liveOnly inv a on
    exact ⟨(r,l), rfl⟩

#axiomsClean k15_single_bound
#print_trust_assumptions k15_single_bound

/-- Two consecutive calls of the same fallback model with caller segments
permit at most sixteen issuances per lane under the same initialization.
Neither step bound asserts progress or rules out a blocked final cursor. -/
theorem k15_double_bound (w : CellWrites) (segs : K15CallerSegments)
    (init : DistState) (zero : FlagsInitZero init)
    {cs f} (run : Run (k15TwoRoundLaunch w segs)
      ((k15TwoRoundLaunch w segs).initial init) cs f) :
    cs.length ≤ 132 := by
  apply fallback_bound thread thread_injective _ init (4 * 16) _ run
  intro ds s prefixRun
  obtain ⟨inv⟩ := k15Run2Inv_run zero prefixRun
  refine ⟨K15Run2Inv.pendingEmpty inv, ?_, ?_⟩
  · apply slot_bound 16 (K15Run2Inv.fired inv) (K15Run2Inv.firedLe inv) (K15Run2Inv.pos inv)
    intro j yes
    rcases K15Run2Inv.histClassify inv j.val j.isLt (s.history.get j)
      (List.getElem?_eq_getElem j.isLt) with ⟨r, l, rd, wr, _, seg⟩ | ⟨r, l, k, eq, _⟩
    · rw [seg] at yes
      cases yes
    · exact ⟨r, l, k, eq⟩
  · intro a on
    obtain ⟨r, l, rfl⟩ := K15Run2Inv.liveOnly inv a on
    exact ⟨(r,l), rfl⟩

#axiomsClean k15_double_bound
#print_trust_assumptions k15_double_bound

end Proofs.FallbackBarrier

end VeriTile.Bench.T06
