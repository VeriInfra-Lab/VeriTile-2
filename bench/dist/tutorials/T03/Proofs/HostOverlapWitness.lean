import bench.dist.tutorials.T03.Proofs.HostOverlapOrder

/-! Unsigned #1433. Real overlapping launches. Delay the receive lane of one pair, maximize progress elsewhere, then let the lane catch up. Either K3 or K4, including a second-hop relay, and arbitrary geometric parameters. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}


local notation "L" => launch n l 2 k4 width threads reach w

/-- The old EQ is still pending when the newer SET to the same logical
pair is delivered. The two bank words have distinct, readable values at
that cut. The exhibited suffix finishes both calls and fires the old EQ. -/
theorem overlap (sound : SoundLaunch L) (cover : n*l ≤ threads)
    (zero : MarkerZero (n:=n) (l:=l) 2 m) (fresh : Fresh (n:=n) (l:=l) 2 m)
    (p : Pair n l) :
    ∃ cs f ds g, Run L ((L).initial m) cs f ∧
      published k4 width (0 : Fin 2) p f.history ∧
      published k4 width (1 : Fin 2) p f.history ∧
      (f.mem.cell (word (0 : Fin 2) p)).readAs .nat = some 12 ∧
      (f.mem.cell (word (1 : Fin 2) p)).readAs .nat = some 13 ∧
      ¬ polled (0 : Fin 2) p f.history ∧
      Run L f ds g ∧ Complete g ∧ polled (0 : Fin 2) p g.history := by
  let t : Fin threads := ⟨rank (src p),lt_of_lt_of_le (rank_lt _) cover⟩
  let laneId : Role n l 2 threads := .poll 0 (dst p) t
  let held := actor k4 laneId
  let keep := fun f : Config Nat => f.pc held = some (.ready 0)
  have initial : keep ((L).initial m) := by simp [keep,held,Launch.initial,launch]
  obtain ⟨cs,f,run,still,blocked⟩ := terminal_where keep initial
    (Run.nil (l:=L) ((L).initial m))
  have quiet (a : Agent) (other : a ≠ held) (u) : ¬ step L f (.agent a) u := by
    intro st
    apply blocked _ u _ st
    cases st with
    | segment | fire =>
      unfold keep
      simp only [Function.update_of_ne (Ne.symm other)]
      exact still
  have idle : f.pending = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro o mem
    obtain ⟨u,st⟩ := delivery_enabled run (by decide) mem
    generalize o.start = d at st
    apply blocked _ u _ st
    cases st; exact still
  have got (q : Fin 2) (b : Pair n l) (sent : issued k4 width q b f.history) :
      published k4 width q b f.history := by
    by_contra nd
    obtain ⟨_,mem,_⟩ := pending_of_issued run q b sent nd
    simp [idle] at mem
  have z : Drain.Ended n l 2 k4 width threads reach w m f :=
    ⟨⟨cs,run⟩,fun c => quiet (.cta c) (by simp [held,actor,laneId,lane]),
      no_fault run sound (by decide) zero fresh,idle,zero,sound.rosters _ _ _ run,
      fun q b sent => published_word run (by decide) q b (got q b sent)⟩
  have sends := Drain.send_twice z p (by
    intro r ne i
    apply quiet
    intro eq
    exact ne (cta_inj (Agent.thread.inj eq).1).2.1)
  have silent : actual held f.history = [] := by
    change f.pc (actor k4 laneId) = some (.ready 0) at still
    rcases actual_cursor run laneId with ⟨at_,_⟩|⟨j,_,hist,at_|⟨_,_,at_⟩⟩ <;> rw [still] at at_
    · cases at_
    · cases at_; simpa using hist
    · cases at_
  obtain ⟨ds,g,more,finished⟩ := can_complete sound (by decide) zero fresh cs f run
  refine ⟨cs,f,ds,g,run,got _ _ sends.1,got _ _ sends.2,?_,?_,?_,more,finished,?_⟩
  · rw [z.done_ _ _ sends.1]; simp [count]
  · rw [z.done_ _ _ sends.2]; simp [count]
  · change pollEv (0 : Fin 2) p ∉ (actual held f.history).map Emission.event
    simp [silent]
  · rcases actual_cursor (link run more) laneId with ⟨_,hist⟩|⟨_,_,_,bad|⟨_,_,bad⟩⟩
    · change pollEv (0 : Fin 2) p ∈ (actual (actor k4 laneId) g.history).map Emission.event
      rw [hist]
      simp [laneId,emits,t,lanePoll_of_pair]
    · rw [finished.1] at bad; cases bad
    · rw [finished.1] at bad; cases bad


#axiomsClean overlap
#print_trust_assumptions overlap

end
end VeriTile.Bench.T03.RoundOrder.Grid
