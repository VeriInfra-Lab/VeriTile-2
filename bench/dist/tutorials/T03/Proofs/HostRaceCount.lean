import bench.dist.tutorials.T03.Proofs.HostOverlapCursor

/-! #1433. Every point-to-point transfer descriptor includes its physical
word and round value. A single launch issues and delivers it at most once,
even across repeated use of one physical bank. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

/-- The packet contains enough information to recover its unique role. -/
theorem role_packet {u : Role n l rounds threads} {x : Emission} {q : Fin rounds} {p : Pair n l}
    (mem : x ∈ emits k4 width u) (eq : x.event = .initiate (packet k4 width q p)) :
    u = .put q p := by
  obtain ⟨t,b,hu,_,same⟩ := emits_contains_packet mem eq
  obtain ⟨rfl,rfl⟩ := packet_inj same
  exact hu

theorem initiated_once
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f) (q : Fin rounds) (p : Pair n l) :
    f.trace.countP (fun x => x.2 = .initiate (packet k4 width q p)) ≤ 1 := by
  let t := packet k4 width q p
  let a := sender k4 q p
  have count (h : History) (sub : ∀ o ∈ h, o ∈ f.history) :
      (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) =
        (actual a h).countP (fun x => x.event = .initiate t) := by
    induction h with
    | nil => rfl
    | cons x h ih =>
      have eq := ih (fun o ho => sub _ (.tail _ ho))
      unfold actual at eq ⊢
      cases x with
      | segment => exact eq
      | delivered => simpa [Occurrence.event?,List.countP_cons] using eq
      | issued b x =>
        by_cases ha : b = a
        · simpa [ha,Occurrence.event?,List.countP_cons] using eq
        have no : x.event ≠ .initiate t := by
          intro bad
          obtain ⟨u,act,hx⟩ := role_of_issued run (sub _ (.head _))
          have hu := role_packet hx bad
          subst u
          exact ha act.symm
        simpa [ha,Occurrence.event?,List.countP_cons,no] using eq
  change (f.history.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) ≤ 1
  rw [count _ (fun _ h => h)]
  obtain ⟨suffix,eq⟩ := actual_prefix run (.put q p)
  have total : ((actual a f.history) ++ suffix).countP (fun x => x.event = .initiate t) = 1 := by
    change ((actual (actor k4 (Role.put (threads:=threads) q p)) f.history) ++ suffix).countP _ = 1
    rw [eq]
    simp only [emits,gate,relay]
    split_ifs <;> simp [t,release,pollEv]
  rw [List.countP_append] at total
  omega

-- Generic packet balance, following the step proof in T06/CounterRuns.
private def balanced (m : Machine) (t : Transfer) : Prop :=
  m.trace.countP (fun x => x.2 = .initiate t) =
    m.trace.countP (fun x => x.2 = .complete t) + m.pending.countP (fun o => o.transfer = t)

private theorem issuedBalance {P} {l : Launch P} {m : Machine} {x : Emission} {mem os v}
    (fires : Fire l m x mem os v) (a : Agent) (t : Transfer) (h : balanced m t) :
    balanced ⟨mem, m.history ++ [.issued a x], os⟩ t := by
  cases fires <;> simp_all [balanced,Machine.trace,Occurrence.event?,List.countP_append,
    List.countP_cons,Nat.add_assoc,Nat.add_comm]

private theorem groupBalance {P} {l : Launch P} {m f : Machine} {a xs vs} (run : FireGroup l a m xs f vs)
    (t : Transfer) (h : balanced m t) : balanced f t := by
  induction run with
  | nil => exact h
  | cons _ _ _ fire _ ih => exact ih (issuedBalance fire a t h)

private theorem stepBalance {P} {l : Launch P} {s f : Config P} {choice} (one : step l s choice f)
    (t : Transfer) (h : balanced s.toMachine t) : balanced f.toMachine t := by
  cases one with
  | segment => simpa [balanced,Machine.trace,Occurrence.event?] using h
  | fire _ _ group => exact groupBalance group t h
  | deliver pending _ _ _ _ _ _ =>
    simp [balanced,Machine.trace,Occurrence.event?,List.countP_append,List.countP_cons,pending] at h ⊢
    split <;> simp_all
    omega

private theorem runBalance {P} {l : Launch P} {s f : Config P} {schedule} (steps : Run l s schedule f)
    (t : Transfer) (h : balanced s.toMachine t) : balanced f.toMachine t := by
  induction steps with
  | nil => exact h
  | cons one _ ih => exact ih (stepBalance one t h)

theorem packet_balance
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f) (t : Transfer) :
    f.trace.countP (fun x => x.2 = .initiate t) =
      f.trace.countP (fun x => x.2 = .complete t) +
      f.pending.countP (fun o => o.transfer = t) :=
  runBalance run t (by simp [balanced,Launch.initial,Machine.trace])

theorem completed_once
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f) (q : Fin rounds) (p : Pair n l) :
    f.trace.countP (fun x => x.2 = .complete (packet k4 width q p)) ≤ 1 := by
  have once := initiated_once run q p
  rw [packet_balance run] at once
  omega

#axiomsClean role_packet
#print_trust_assumptions role_packet
#axiomsClean initiated_once
#print_trust_assumptions initiated_once
#axiomsClean packet_balance
#print_trust_assumptions packet_balance
#axiomsClean completed_once
#print_trust_assumptions completed_once

end VeriTile.Bench.T03.RoundOrder.Grid
