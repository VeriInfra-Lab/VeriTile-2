import bench.dist.tutorials.T06.Proofs.NativeWorld

namespace VeriTile.Tests.T06NativeWorld
open VeriTile.Dist VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.E2ReadsFromDetermined (fullLog filterA)

private def flags := (List.finRange 2).flatMap fun n =>
  (List.finRange 2).flatMap fun d => (List.finRange 2).map fun s => NativeWorld.flag n d s

private def payload (r : Fin 4) : Addr := ⟨.global r.val,"payload",0⟩
private def raw : DistState := {(DistState.single default) with numRanks := 4, cell := fun p =>
  match p.space with
  | .global r => if p.region = "payload" then .of .int (37+r) else .of .int 0
  | _ => .of .int 0}
private def init := flags.foldl (fun s p => s.putCell p (.of .nat 0)) raw

/-- Each of the eight symmetric int32 words is installed by the signed public
view; separate payload cells preserve a different signed value on each PE. -/
theorem install_world :
    flags.foldlM (fun s p => Frontend.SignalRegion.Reading.int32.install "flag" s p) raw = .ok init := by rfl

private theorem zero (n d s : Fin 2) : (init.cell (NativeWorld.flag n d s)).readAs .nat = some 0 := by
  fin_cases n <;> fin_cases d <;> fin_cases s <;> rfl

private noncomputable def release (node : Fin 2) : Option Event := do
  let groups ← @NativeBank.issuedGroups ⟨node⟩ 0 1
  let (_,tail) ← groups[0]?
  let publication ← tail[0]?
  return publication.event

/-- Actual local sender-zero, lane-one publications at offsets 0 and 2:
PE0 publishes to PE1, and PE2 to PE3. Both use physical array slot zero. -/
theorem different_transfers :
    release 0 = some (.bump ⟨.word ⟨.global 1,"flag",0⟩,.set,1,.atomic .sys .release⟩) ∧
    release 1 = some (.bump ⟨.word ⟨.global 3,"flag",0⟩,.set,1,.atomic .sys .release⟩) := by
  unfold release
  rw [@NativeBank.checked_lanes ⟨0⟩ 0 1,@NativeBank.checked_lanes ⟨1⟩ 0 1]
  exact ⟨rfl,rfl⟩

/-- At each offset, two complete signed S4 invocations return their GE128
waits on all 256 physical participants. The four words in each history
each have a matching release/acquire edge on an independent payload. -/
theorem signed_waits (n : Fin 2) :
    letI : NativeSite.Placement := ⟨n⟩
    let l := NativeBank.bankLaunch 1 putCellWrites
    ∃ cs f ds g, Run l (l.initial init) cs f ∧ Complete f ∧
      Run l (l.initial f.mem) ds g ∧ Complete g ∧
      (∀ r t, let gs := NativeBank.issuedGroups r t
              let a := NativeBank.actor r t
              gs.map (fullLog a) = some (filterA a f.history) ∧
              gs.map (fullLog a) = some (filterA a g.history)) ∧
      (∀ r t, DirectHB l f.history (payload 0) (NativeBank.publicationIndex r t) (NativeBank.acquireIndex r t) ∧
              DirectHB l g.history (payload 0) (NativeBank.publicationIndex r t) (NativeBank.acquireIndex r t)) := by
  letI : NativeSite.Placement := ⟨n⟩
  obtain ⟨cs,f,ds,g,rr,done_,rs,done',hf,hg,_,_⟩ := NativeBank.two_invocations putCellWrites init (zero n)
  refine ⟨cs,f,ds,g,rr,done_,rs,done',fun r t => ⟨NativeBank.every_control_fired rr done_ r t,
    NativeBank.every_control_fired rs done' r t⟩,fun r t => ?_⟩
  rw [hf,hg]
  exact ⟨NativeBank.matching_hb _ _ r t,NativeBank.matching_hb _ _ r t⟩

/-- Exercise both possible node orders. Each node completes two K11 calls.
The second node consumes the first node's exact returned physical memory.
All four distinct payloads and all eight reusable flag words are read back. -/
theorem four_ranks (first second : Fin 2) (ne : first ≠ second) :
    ∃ m₁ f₁ m₂ f₂,
      NativeWorld.Visit first putCellWrites init m₁ f₁ ∧
      NativeWorld.Visit second putCellWrites (f₁.invocation 1).mem m₂ f₂ ∧
      (∀ d s, ((m₁.invocation 1).mem.cell (NativeWorld.flag second d s)).readAs .nat = some 0) ∧
      (∀ d s, ((m₂.invocation 1).mem.cell (NativeWorld.flag first d s)).readAs .nat = some 0) ∧
      (∀ n d s, ((f₂.invocation 1).mem.cell (NativeWorld.flag n d s)).readAs .nat = some 0) ∧
      (∀ r, ((f₂.invocation 1).mem.cell (payload r)).readAs .int = some (37+r.val : Nat)) := by
  obtain ⟨m₁,f₁,m₂,f₂,h₁,h₂,bits,frame⟩ := NativeWorld.both_nodes first second ne putCellWrites init zero
  refine ⟨m₁,f₁,m₂,f₂,h₁,h₂,?_,?_,bits 1,fun r => ?_⟩
  · intro d s; rw [h₁.during 1 _ (fun i j => NativeWorld.disjoint ne i j d s)]; exact zero second d s
  · intro d s; rw [h₂.during 1 _ (fun i j => NativeWorld.disjoint (Ne.symm ne) i j d s)]; exact h₁.reset 1 d s
  · rw [frame 1 (payload r) (fun n d s eq =>
    (by decide : ("flag" : VeriTile.Triton.RegionName) ≠ "payload") (congrArg Addr.region eq))]
    fin_cases r <;> rfl

example := four_ranks 0 1 (by decide)
example := four_ranks 1 0 (by decide)
example (n r : Fin 2) (t : Fin 128) := @NativeBank.checked_lanes ⟨n⟩ r t
example (n r : Fin 2) := @NativeSite.roster ⟨n⟩ r
example (n r d s : Fin 2) := @NativeSite.typed_flags ⟨n⟩ r d s
example (n : Fin 2) := @NativeBank.Epochs.visible_counts ⟨n⟩

#axiomsClean install_world
#axiomsClean different_transfers
#axiomsClean signed_waits
#axiomsClean four_ranks
#print_trust_assumptions four_ranks
end VeriTile.Tests.T06NativeWorld
