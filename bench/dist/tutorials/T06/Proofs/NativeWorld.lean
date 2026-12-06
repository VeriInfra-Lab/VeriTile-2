import bench.dist.tutorials.T06.Proofs.NativeEpochs

/-! The two independent native K11 banks in T06's fixed four-PE world. -/
namespace VeriTile.Bench.T06.NativeWorld
open VeriTile.Dist NativeBank NativeSite

/-- The pinned flag bank lives on the destination PE. The local sender
selects one of its two persistent int32 array slots. -/
def flag (node dst src : Fin 2) := @NativeSite.word ⟨node⟩ dst src

theorem disjoint {n m : Fin 2} (ne : n ≠ m) (d s i j : Fin 2) :
    flag n d s ≠ flag m i j := by
  intro eq
  have ranks := congrArg Addr.space eq
  change Space.global (2*n.val+d.val) = Space.global (2*m.val+i.val) at ranks
  have id : 2*n.val+d.val = 2*m.val+i.val := Space.global.inj ranks
  have hd := d.isLt
  have hi := i.isLt
  exact ne (Fin.ext (by omega))

/-- Both admitted source invocations on one physical node include their
intra-node overlap and terminate. For any address on the other node, the
second invocation's memory is still exactly the incoming cell. -/
structure Visit (n : Fin 2) (w : CellWrites) (init : DistState) (mid f : Epochs.State) : Prop where
  prefix_ : @Epochs.RunCalls ⟨n⟩ w (@Epochs.initial ⟨n⟩ w init) Epochs.overlapPrefix mid
  suffix_ : @Epochs.RunCalls ⟨n⟩ w mid Epochs.overlapTail f
  oldLive : (mid.invocation 0).pc (@owner ⟨n⟩ (1,2)) = some (.ready 0)
  newRelease : (mid.invocation 1).pc (@owner ⟨n⟩ (0,1)) = some (.ready 1)
  published : ((mid.invocation 1).mem.cell (flag n 1 0)).readAs .nat = some 1
  done_ : ∀ e, Complete (f.invocation e)
  reset : ∀ e d s, ((f.invocation e).mem.cell (flag n d s)).readAs .nat = some 0
  during : ∀ e p, (∀ d s, flag n d s ≠ p) → (mid.invocation e).mem.cell p = init.cell p
  frame : ∀ e p, (∀ d s, flag n d s ≠ p) → (f.invocation e).mem.cell p = init.cell p

theorem visit (n : Fin 2) (w : CellWrites) (init : DistState)
    (zero : ∀ d s, (init.cell (flag n d s)).readAs .nat = some 0) :
    ∃ mid f, Visit n w init mid f := by
  obtain ⟨mid,f,pre,post,_,_,live_,released,_,pub,done_,reset,during,frame⟩ := @Epochs.overlap_framed ⟨n⟩ w init zero
  exact ⟨mid,f,pre,post,live_,released,pub,done_,reset,during,frame⟩

/-- The same pair of source-level native barrier invocations executes on each
of the two disjoint physical nodes, in either node order. The second node
starts at the exact returned memory of the first. All eight words are zero
at the end and every other physical cell is framed. Each node contains
an actual overlap between its local ranks. This is a composition of the
T06-local executions; the whole-world shared-scheduler embedding remains open on #721 under #160. -/
theorem both_nodes (first second : Fin 2) (ne : first ≠ second) (w : CellWrites) (init : DistState)
    (zero : ∀ n d s, (init.cell (flag n d s)).readAs .nat = some 0) :
    ∃ mid₁ f₁ mid₂ f₂,
      Visit first w init mid₁ f₁ ∧ Visit second w (f₁.invocation 1).mem mid₂ f₂ ∧
      (∀ e n d s, ((f₂.invocation e).mem.cell (flag n d s)).readAs .nat = some 0) ∧
      (∀ e p, (∀ n d s, flag n d s ≠ p) → (f₂.invocation e).mem.cell p = init.cell p) := by
  obtain ⟨mid₁,f₁,one⟩ := visit first w init (zero first)
  obtain ⟨mid₂,f₂,two⟩ := visit second w (f₁.invocation 1).mem (fun d s => by
    rw [one.frame 1 (flag second d s) (fun u v => disjoint ne u v d s)]
    exact zero second d s)
  refine ⟨mid₁,f₁,mid₂,f₂,one,two,?_,?_⟩
  · intro e n d s
    by_cases eq : n = second
    · subst n; exact two.reset e d s
    · have same : first = n := by apply Fin.ext; have neq := Fin.val_ne_of_ne ne; have neq' := Fin.val_ne_of_ne eq; omega
      subst first
      rw [two.frame e (flag n d s) (fun u v => disjoint (Ne.symm eq) u v d s)]
      exact one.reset 1 d s
  · intro e p outside
    exact (two.frame e p (outside second)).trans (one.frame 1 p (outside first))

#axiomsClean disjoint
#axiomsClean visit
#axiomsClean both_nodes
#print_trust_assumptions both_nodes
end VeriTile.Bench.T06.NativeWorld
