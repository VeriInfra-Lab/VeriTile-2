import bench.dist.tutorials.T04.Proofs.Delivered
import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
import tests.lean.dist.FetchAddObservation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases

namespace VeriTile.Tests.Tutorial04Delivered
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04
open HostLayout Delivered
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def counts : Nat → Nat → Nat
  | 0,2 => 1 | 0,3 => 1 | 2,0 => 3 | 2,3 => 1 | _,_ => 0

private def splitWord (pe pos : Nat) : Int :=
  let peer := pos/3
  let field := pos%3
  if field<2 then counts pe (peer*2+field) else before (counts pe) (peer*2)

/-- Bank one has capacity four. Two BF16 words in the only delivered row
are distinct from every undelivered destination cell and from the padding. -/
private noncomputable def input : DistState :=
  {(DistState.single default) with
    numRanks := 3
    cell := fun p => match p.space, p.region with
      | .global rank,"splits_src" => .of .int (splitWord rank p.offset)
      | .global _,"splits_dst" => .of .int 99
      | .global rank,"src" =>
        if (rank=2 ∧ p.offset=6) ∨ (rank=1 ∧ p.offset=40) then .of .bf16 (some 29)
        else if (rank=2 ∧ p.offset=7) ∨ (rank=1 ∧ p.offset=41) then .of .bf16 (some 30)
        else .of .bf16 (some 11)
      | _,_ => .of .bf16 (some 7)}

private theorem staged : HeaderInput 3 2 counts input := by
  rintro ⟨src,dst⟩ j h
  fin_cases src <;> fin_cases dst <;> interval_cases j <;> rfl

private theorem cap (src dst : Fin 3) : rows 2 counts src dst ≤ 4 := by
  fin_cases src <;> fin_cases dst <;> decide

private def selectedRoute : Route 3 := (2,1)
private def returnedRoute : Route 3 := (1,2)
private def events : List (Sum (Route 3) (Route 3)) :=
  [.inr (1,1), .inl selectedRoute, .inr (0,1), .inl selectedRoute, .inr selectedRoute]

private theorem prefix_ : HeaderPrefix (events.filterMap Sum.getRight?) selectedRoute := by
  intro peer _
  fin_cases peer <;> decide

private noncomputable def sent := mixed (slotted 3 2 4 counts) 2 0 12 2 1 putCellWrites input events

/-- Independent address oracles and the slot-capacity negative. -/
example : (dest payload (slotted 3 2 4 counts) 2 12 selectedRoute 0).offset=40 ∧
    (source payload (slotted 3 2 4 counts) 2 0 selectedRoute 0).offset=6 ∧
    ¬ (rows 2 counts (0 : Fin 3) (1 : Fin 3) ≤ 1) := by decide

/-- A real interleaving has a duplicated data put, an initially absent early
header, and a zero-count middle sender. Both words come from the original
PE2 row 3 into PE1 compact row 2, physically bank-one row 20. -/
theorem dispatch_readback :
    hostPacked 2 4 1 (headerRead sent) (tensor (n:=3) sent "dst") 1 (2,(0 : Fin 2)) = 29 ∧
    hostPacked 2 4 1 (headerRead sent) (tensor (n:=3) sent "dst") 1 (2,(1 : Fin 2)) = 30 := by
  constructor
  all_goals
    first
      | exact dispatch_mixed (H:=2) (bank:=1) (by decide) counts cap putCellWrites input staged events selectedRoute
          (by decide) prefix_ 0 (by decide) 0
      | exact dispatch_mixed (H:=2) (bank:=1) (by decide) counts cap putCellWrites input staged events selectedRoute
          (by decide) prefix_ 0 (by decide) 1

private noncomputable def returned_ := replay payload (slotted 3 2 4 counts).transpose 2 12 0
  putCellWrites input [returnedRoute]

/-- Actual header trailer 3, rather than the compact source index 2 or
physical source slot 20, is the row written on PE2. -/
theorem combine_readback : tensor (n:=3) returned_ "dst" 2 (3,(0 : Fin 2)) = 29 ∧
    tensor (n:=3) returned_ "dst" 2 (3,(1 : Fin 2)) = 30 := by
  have pc := combine_partial (H:=2) (bank:=1) (by decide) (by decide) counts cap putCellWrites input
    staged [returnedRoute] (events.filterMap Sum.getRight?) returnedRoute (by decide) prefix_
  have hr := combine_fields (bank:=1) (by decide) counts putCellWrites staged (events.filterMap Sum.getRight?) returnedRoute prefix_
  obtain ⟨length_,src,dst⟩ := hr
  have valid : 0 < (combine 3 2 1 (headerRead (headerAfter 2 1 putCellWrites input
      (events.filterMap Sum.getRight?)))).count returnedRoute.1 returnedRoute.2 := by rw [length_]; decide
  have row (j : Fin 2) := pc.2 0 valid j
  have packed (j : Fin 2) := packed_after_headers (M:=4) (bank:=1) counts putCellWrites staged
    (events.filterMap Sum.getRight?) selectedRoute prefix_ 0 (by decide) j (tensor input "src")
  constructor
  · have h := row 0; rw [src,dst] at h; exact h.trans (packed 0)
  · have h := row 1; rw [src,dst] at h; exact h.trans (packed 1)

/-- An omitted *active* PE0→PE1 route retains destination 7 although its
sender holds 11. A missing early header retains poison 99 and fails the
host-prefix hypothesis. -/
theorem missing_stays_old :
    sent.cell ⟨.global 1,"dst",24⟩ = .of .bf16 (some 7) ∧
    input.cell ⟨.global 0,"src",0⟩ = .of .bf16 (some 11) ∧
    headerRead (headerAfter 2 1 putCellWrites input [selectedRoute]) 1 (headerWord 3 2 1 0 0) = 99 ∧
    ¬ HeaderPrefix [selectedRoute] selectedRoute := by
  refine ⟨?_,rfl,?_,?_⟩
  · have py := (mixed_ports (slotted 3 2 4 counts) 2 0 12 2 1 putCellWrites input events).1
    refine (py ⟨.global 1,"dst",24⟩ (Or.inr rfl)).trans ?_
    have non := physical_at payload (capacity 3 2 4 counts cap) (H:=2) (by decide) 0 12 putCellWrites
      input (events.filterMap Sum.getLeft?) (0,1) 0 (by decide)
    rw [if_neg (by decide)] at non
    exact non
  · unfold headerRead
    have m := header_field (e:=2) (bank:=1) putCellWrites input [selectedRoute] ((0,1) : Route 3) 0 (by decide)
    rw [if_neg (by decide)] at m
    exact congrArg (fun x : MemCell => ((x.readAs .int).getD 0).toNat) m
  · intro denied
    have := denied 0 (by decide); revert this; decide

open SignalBeforeDelivery
open private returned fenceTurn announceTurn waitTurn append deliverNext fired opening announced
  secondReturn secondArrival localStep fenced beforeFence snapshot firstReturn firstArrival
  from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery

private def twoRankLayout (d : Bool) : AllToAllLayout 2 :=
  ⟨fun _ _ => 1,fun _ _ => if d then 1 else 4,fun _ _ => if d then 0 else 3⟩

/-- Both repaired-source communication residuals supply a *real* nonempty
scheduler interval after the remote EQ2 and both CTA barrier waits. Ticket 5
delivers the data. The destination retained 7 at the poll and then reads 9. -/
theorem scheduled_nonempty (d : Bool) :
    ∃ cs mid last, Run (launch d putCellWrites) ((launch d putCellWrites).initial fixture) cs mid ∧
      mid.history.getLast? = some (.issued reader poll) ∧
      DeliveryInterval (launch d putCellWrites) (twoRankLayout d) 2 0 0 1 0 mid
        [.inl ((0,1) : Route 2)] last ∧
      mid.mem.cell (firstDst d)=bf16Cell 7 ∧ last.mem.cell (firstDst d)=bf16Cell 9 := by
  obtain ⟨_,barriers⟩ := fenceTurn d putCellWrites fixture
  have prefix_ := append barriers (append (announceTurn d putCellWrites fixture) (waitTurn d putCellWrites fixture))
  obtain ⟨f,step_,written⟩ := deliverNext d putCellWrites fixture
  have sel : Ticket payload (twoRankLayout d) 2 0 0 (returned d putCellWrites fixture).pending 5
      ((0,1) : Route 2) := by
    intro o mem id
    cases d
    · change o ∈ [⟨writer,dataPut Bool.false,5,none⟩] at mem
      simp only [List.mem_singleton] at mem
      subst o
      exact ⟨rfl,rfl,rfl⟩
    · change o ∈ [⟨writer,headerPut,7,none⟩,⟨writer,dataPut Bool.true,5,none⟩] at mem
      simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
      rcases mem with rfl|rfl
      · contradiction
      · exact ⟨rfl,rfl,rfl⟩
  refine ⟨_,_,f,prefix_,?_,.data step_ sel (.nil _),?_,?_⟩
  · simp [returned,fired]
  · cases d <;> exact putCellWrites.read_other _ _ _ _ (by decide)
  · rw [written]; cases d <;> rfl

example := scheduled_nonempty Bool.true
example := scheduled_nonempty Bool.false
#axiomsClean scheduled_nonempty

#axiomsClean dispatch_readback
#axiomsClean combine_readback
#axiomsClean missing_stays_old
end VeriTile.Tests.Tutorial04Delivered
