import bench.dist.tutorials.T01.Contract
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T01.Fixed
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

/-- S6 full and empty phase bits represented by one monotone tutorial word.
At zero both bits are the opposite of the first full bit. -/
def phasePair (word : Nat) : Nat × Nat :=
  (((word + 1) / 2 + 1) % 2, (word / 2 + 1) % 2)

/-- The two concrete writes update just the corresponding abstract phase.
The following generation observes the retired empty bit. -/
theorem publish_retire_phases (g : Nat) :
    phasePair (2*g) = ((g+1)%2, (g+1)%2) ∧
    phasePair (2*g+1) = (g%2, (g+1)%2) ∧
    phasePair (2*g+2) = (g%2, g%2) := by
  simp only [phasePair, Prod.mk.injEq]
  omega

theorem reuse_same_slot (i : Nat) :
    slot (i + slots) = slot i ∧ emptyWord (i + slots) = fullWord i + 1 := by
  simp only [slot, generation, emptyWord, fullWord, slots]
  omega

def waitCmp : DL.WaitReading → Cmp
  | .eq => .eq
  | .ge => .ge

/-- The source cuts issue a system-scope acquire wait on the physical signal word. -/
def firstWait (reading : DL.WaitReading) (rank offset value : Nat) : Event :=
  .wait (.word ⟨.global rank, "signal", offset⟩) (waitCmp reading) value (.atomic .sys .acquire)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
/-- Both source cuts issue the specified waits. No scheduler step is assumed. -/
theorem same_word_at_source (reading : DL.WaitReading) :
    firstEvent reading 2 0 0 = some (firstWait reading 1 0 0) ∧
    firstEvent reading 2 1 16 = some (firstWait reading 1 0 1) := by
  cases reading <;> exact ⟨by rfl', by rfl'⟩

/-- The pinned host fills a signed int64 allocation. Passing that storage cell
straight to S4 cannot satisfy even a zero threshold. -/
theorem raw_signed_zero_cannot_fire_for_reading {P} (l : Launch P) (s : Machine) (p : Addr)
    (initial : s.mem.cell p = .of .int 0) (a : Agent) (n : Nat)
    (m : DistState) (pending : List Outstanding) (result : Option MemCell) (reading : DL.WaitReading) :
    ¬ Fire l s ⟨a, .wait (.word p) (waitCmp reading) n (.atomic .sys .acquire), .noValue⟩ m pending result := by
  intro h
  cases h with
  | wait _ _ _ _ _ old hw _ => simp [Machine.count?, initial, MemCell.readAs, MemCell.of] at hw

/-- Compatibility entry point for the original EQ client. The general statement
above takes the chosen reading explicitly. -/
theorem raw_signed_zero_cannot_fire {P} (l : Launch P) (s : Machine) (p : Addr)
    (initial : s.mem.cell p = .of .int 0) (a : Agent) (n : Nat)
    (m : DistState) (pending : List Outstanding) (result : Option MemCell) (reading : DL.WaitReading := .eq) :
    ¬ Fire l s ⟨a, .wait (.word p) (waitCmp reading) n (.atomic .sys .acquire), .noValue⟩ m pending result :=
  raw_signed_zero_cannot_fire_for_reading l s p initial a n m pending result reading

/-- One S4 firing with a projected natural zero as a premise. This statement
does not build the kernel's initialization or reach the source cursor in a run. -/
theorem projected_zero_fires_for_reading {P} (l : Launch P) (s : Machine) (p : Addr)
    (initial : s.mem.cell p = .of .nat 0) (a : Agent) (reading : DL.WaitReading) :
    Fire l s ⟨a, .wait (.word p) (waitCmp reading) 0 (.atomic .sys .acquire), .noValue⟩
      s.mem s.pending (some (.of .nat 0)) :=
  .wait _ _ _ _ _ 0 (by change (s.mem.cell p).readAs .nat = some 0; rw [initial]; rfl) (by cases reading <;> simp [waitCmp, Cmp.holds])

/-- Compatibility entry point for the original EQ client. The general statement
above takes the chosen reading explicitly. -/
theorem projected_zero_fires {P} (l : Launch P) (s : Machine) (p : Addr)
    (initial : s.mem.cell p = .of .nat 0) (a : Agent) (reading : DL.WaitReading := .eq) :
    Fire l s ⟨a, .wait (.word p) (waitCmp reading) 0 (.atomic .sys .acquire), .noValue⟩
      s.mem s.pending (some (.of .nat 0)) :=
  projected_zero_fires_for_reading l s p initial a reading

#axiomsClean publish_retire_phases
#axiomsClean reuse_same_slot
#axiomsClean same_word_at_source
#axiomsClean raw_signed_zero_cannot_fire_for_reading
#axiomsClean raw_signed_zero_cannot_fire
#axiomsClean projected_zero_fires_for_reading
#axiomsClean projected_zero_fires

/-- Quotient/remainder decomposition of an item index by the producer and
consumer strides. The arithmetic proof applies independently of the loop bound. -/
theorem item_owners (i : Fin inputItems) :
    (∃! pair : Fin producers × Nat, i.val = pair.1.val + pair.2 * producers) ∧
    (∃! pair : Fin consumers × Nat, i.val = pair.1.val + pair.2 * consumers) := by
  have partition (stride : Nat) (pos : 0 < stride) :
      ∃! pair : Fin stride × Nat, i.val = pair.1.val + pair.2 * stride := by
    refine ⟨(⟨i.val % stride,Nat.mod_lt _ pos⟩,i.val / stride), ?_, ?_⟩
    · simpa [Nat.mul_comm] using (Nat.mod_add_div i.val stride).symm
    · rintro ⟨p,t⟩ eqn
      apply Prod.ext
      · apply Fin.ext; change p.val = i.val % stride
        rw [eqn,Nat.add_mul_mod_self_right,Nat.mod_eq_of_lt p.isLt]
      · change t = i.val / stride
        rw [eqn,Nat.add_mul_div_right _ _ pos,Nat.div_eq_of_lt p.isLt,Nat.zero_add]
  exact ⟨partition _ (by decide), partition _ (by decide)⟩

/-- A scalar payload address decomposes uniquely into source item and tile
lane; a different item/lane cannot silently alias the final output cell. -/
theorem scalar_address_injective {a b : Fin inputItems} {u v : Fin tileWidth}
    (eqn : a.val * tileWidth + u.val = b.val * tileWidth + v.val) : a = b ∧ u = v := by
  have hu := u.isLt; have hv := v.isLt
  simp only [tileWidth] at eqn hu hv
  exact ⟨Fin.ext (by omega),Fin.ext (by omega)⟩

/-- Evaluating the physical-index formulas at 2024 gives slot 8 and generation
63. A truncated bound on producer iterations excludes that index arithmetically. -/
theorem final_item :
    2024 < inputItems ∧ 2024 = 8 + 126 * producers ∧
    2024 = 0 + 506 * consumers ∧ slot 2024 = 8 ∧ emptyWord 2024 = 126 ∧
    fullWord 2024 = 127 ∧ 2024 * tileWidth + 127 = 259199 ∧
    ¬ ∃ p : Fin producers, ∃ t < inputItems / producers, 2024 = p.val + t * producers := by
  refine ⟨by decide,by decide,by decide,by decide,by decide,by decide,by decide,?_⟩
  rintro ⟨p,t,ht,h⟩
  have hp := p.isLt; simp only [producers,inputItems] at ht hp h; omega

private def nextPE {n} (r : Fin n) : Fin n :=
  ⟨(r.val+1)%n, Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt)⟩
private theorem source_of_next {n} (r : Fin n) :
    ((nextPE r).val + n - 1) % n = r.val := by
  have hr := r.isLt
  by_cases wrap : r.val + 1 = n
  · simp only [nextPE, wrap, Nat.mod_self, Nat.zero_add]
    rw [Nat.mod_eq_of_lt (by omega)]; omega
  · have lt : r.val + 1 < n := by omega
    simp only [nextPE, Nat.mod_eq_of_lt lt]
    rw [show r.val+1+n-1 = r.val+n by omega,Nat.add_mod_right, Nat.mod_eq_of_lt hr]
private theorem next_surjective {n} (d : Fin n) : ∃ r, nextPE r = d := by
  have hd := d.isLt
  by_cases z : d.val = 0
  · refine ⟨⟨n-1,by omega⟩,Fin.ext ?_⟩; change ((n-1)+1)%n = d.val
    rw [show n-1+1=n by omega,Nat.mod_self,z]
  · refine ⟨⟨d.val-1,by omega⟩,Fin.ext ?_⟩; change ((d.val-1)+1)%n = d.val
    rw [show d.val-1+1=d.val by omega,Nat.mod_eq_of_lt hd]

/-- This gives a producer-indexed interface to the *existing* all-rank final
memory predicate, even for the wrap from the last PE to PE zero. -/
theorem outputMatches_iff_sent (n : Nat) (before after : DistState) :
    OutputMatches n before after ↔ ∀ r : Fin n, ∀ i : Fin inputItems, ∀ k : Fin tileWidth,
      after.cell ⟨.global ((r.val+1)%n),"output",i.val*tileWidth+k.val⟩ =
      before.cell ⟨.global r.val,"input",i.val*tileWidth+k.val⟩ := by
  constructor
  · intro matched r i k
    have h := matched (nextPE r) i k; rw [source_of_next] at h; exact h
  · intro sent d i k
    obtain ⟨r,rfl⟩ := next_surjective d
    rw [source_of_next]; exact sent r i k

/-- With two ranks a self-copy cannot implement the fixed host's rotated golden
when the two source values at the final scalar differ. -/
theorem wrong_self_copy (before after : DistState)
    (different : before.cell ⟨.global 0,"input",259199⟩ ≠ before.cell ⟨.global 1,"input",259199⟩)
    (copied : after.cell ⟨.global 1,"output",259199⟩ = before.cell ⟨.global 1,"input",259199⟩) :
    ¬ OutputMatches 2 before after := by
  intro h
  have v := (outputMatches_iff_sent _ _ _).mp h (0 : Fin 2) (⟨2024,by decide⟩ : Fin inputItems) (⟨127,by decide⟩ : Fin tileWidth)
  exact different (v.symm.trans copied)

/- Exercise both source branches at a wraparound rank, at real CTA ids with
nonzero offsets. The producer's signal is remote on PE 0; the consumer's is local. -/
set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem source_wrap_waits (reading : DL.WaitReading) :
    firstEvent reading 3 2 15 = some (firstWait reading 0 15 0) ∧
    firstEvent reading 3 0 19 = some (firstWait reading 0 3 1) := by
  cases reading <;> exact ⟨by rfl', by rfl'⟩

noncomputable def splitValues : DistState :=
  { (DistState.single default) with numRanks := 2, cell := fun p =>
      match p.space with
      | .global 0 => .of .fp32 (some (11 : ℝ))
      | _ => .of .fp32 (some (29 : ℝ)) }

/-- Even retaining every cell of a rank's input yields a wrong final state for
these two distinguishable, legal FP32 payloads. -/
theorem unchanged_rank_fails : ¬ OutputMatches 2 splitValues splitValues := by
  apply wrong_self_copy _ _ _ rfl
  intro h
  have eqn := congrArg (fun x : MemCell => x.readAs .fp32) h
  change (some (some (11 : ℝ)) : Option (WithBot ℝ)) = some (some (29 : ℝ)) at eqn
  have impossible : (11 : ℝ) = 29 := Option.some.inj (Option.some.inj eqn)
  norm_num at impossible

/-- At destination PE 0 the golden takes PE 2, so rotating the other way
and reading PE 1 is observable when the two inputs have distinct values. -/
theorem opposite_rotation_fails (before after : DistState)
    (distinctInputs : before.cell ⟨.global 2,"input",259199⟩ ≠
      before.cell ⟨.global 1,"input",259199⟩)
    (reversed : after.cell ⟨.global 0,"output",259199⟩ =
      before.cell ⟨.global 1,"input",259199⟩) : ¬ OutputMatches 3 before after := by
  intro h
  have forward := h ⟨0, by decide⟩ ⟨2024, by decide⟩ ⟨127, by decide⟩
  exact distinctInputs (forward.symm.trans reversed)

noncomputable def threeValues : DistState :=
  { splitValues with numRanks := 3, cell := fun p =>
      match p.space with
      | .global 2 => .of .fp32 (some (29 : ℝ))
      | _ => .of .fp32 (some (11 : ℝ)) }

/-- Every output scalar takes the input of the next rank rather than its predecessor. -/
noncomputable def reversedThree : DistState :=
  { threeValues with cell := fun p =>
      match p.space with
      | .global r => if p.region = "output" then
          threeValues.cell ⟨.global ((r + 1) % 3), "input", p.offset⟩ else threeValues.cell p
      | _ => threeValues.cell p }

/-- Read back the entire reversed output array, including both wraparound
and interior ranks, at every scalar offset. -/
theorem reversedThree_output (r : Fin 3) (offset : Nat) :
    reversedThree.cell ⟨.global r.val, "output", offset⟩ =
      threeValues.cell ⟨.global ((r.val + 1) % 3), "input", offset⟩ := by rfl

/-- PE 0 receives eleven from PE 1 in the reverse rotation. The host golden
requires twenty-nine from PE 2 at the same final scalar. -/
theorem wrong_three_rank_rotation : ¬ OutputMatches 3 threeValues reversedThree := by
  apply opposite_rotation_fails _ _ _ rfl
  intro cells
  have values := congrArg (fun x : MemCell => x.readAs .fp32) cells
  change (some (some (29 : ℝ)) : Option (WithBot ℝ)) = some (some (11 : ℝ)) at values
  have impossible : (29 : ℝ) = 11 := Option.some.inj (Option.some.inj values)
  norm_num at impossible

#axiomsClean reversedThree_output
#axiomsClean opposite_rotation_fails
#axiomsClean wrong_three_rank_rotation
#axiomsClean source_wrap_waits
#axiomsClean unchanged_rank_fails
#axiomsClean item_owners
#axiomsClean scalar_address_injective
#axiomsClean final_item
#axiomsClean outputMatches_iff_sent
#axiomsClean wrong_self_copy

end VeriTile.Bench.T01.Fixed
