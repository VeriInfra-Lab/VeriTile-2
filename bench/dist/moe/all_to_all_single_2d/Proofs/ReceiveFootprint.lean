import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorker

/-! D1 #1472. Physical readback and footprints for a single compiled
receive worker. Only the compact output slice owned by its source may
change. Its split data is supplied by the fixed launch parameters. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {p : Params} {rows cols : Nat} {d s : Fin p.W}

private theorem install_cell {W : Nat} (d s : Fin W) (m : DistState) (buf : Buffer) (q : Addr) :
    (install d s m buf).cell q =
      if q = outAddr d q.offset then buf q.offset else m.cell q := by
  unfold install
  change (m.setSubView (worker d s) _).cell q = _
  split
  · next hit =>
    have out (i : Nat) : (install d s m buf).cell (outAddr d i) = buf i := by
      let a := worker d s
      let b := { m.view a with
        mem := fun reg off => if reg = "output" then buf off else (m.view a).mem reg off }
      change (m.setSubView a b).cell (ViewName.address a "output" i) = _
      rw [DistState.cell_setSubView_of_visible m (c := ⟨d.val,[3 + W + s.val]⟩) rfl _ _
        (ViewName.visible_address a "output" i), ViewName.name_address]
      rfl
    exact (congrArg (install d s m buf).cell hit).trans (out _)
  · next miss =>
    by_cases vis : ViewName.Visible (worker d s) q
    · rw [DistState.cell_setSubView_of_visible m rfl _ q vis]
      have ne : ViewName.name (worker d s) q vis ≠ "output" := by
        intro eq
        have addr := ViewName.address_name (worker d s) q vis
        rw [eq] at addr
        exact miss addr.symm
      dsimp only
      rw [if_neg ne]
      exact DistState.subView_mem_visible m rfl q vis
    · exact DistState.cell_setSubView_of_not_visible m _ _ q vis

private theorem install_local {W : Nat} (d s : Fin W) (m : DistState) (buf : Buffer)
    (a : Agent) : DistState.SameLocal a m (install d s m buf) := by
  have context : (install d s m buf).context = m.context := by
    change Function.update m.context (worker d s) (m.context (worker d s)) = m.context
    simp
  generalize install d s m buf = f at context ⊢
  cases m
  cases f
  dsimp only at context
  cases context
  cases a <;> rfl

/-- The compiled CTA runs to its end. Every live output cell reads back
the source slot through the kernel's actual element conversion. -/
theorem segment_result (safe : Shape p d s rows cols) (m : DistState) :
    ∃ f, (segment p rows cols d s).run m = some f ∧
      ∀ i j, i < p.count s d → j < p.H →
        f.cell (outAddr d (cell p.H (p.recvOffset d s) i j)) =
          CopyGrid.copied (m.cell (recvAddr d (cell p.H (s.val * p.M) i j))) := by
  obtain ⟨buf,run,result⟩ :=
    single safe (fun n => m.cell (recvAddr d n)) (fun n => m.cell (outAddr d n))
  refine ⟨install d s m buf, by simp [segment,run], ?_⟩
  intro i j hi hj
  rw [install_cell]
  simp only [outAddr, ↓reduceIte]
  exact result.read s (by simp) i j hi hj

/-- Frame, confinement and determinacy for the worker's own physical
input and output cells. No freshness assumption on the output is needed. -/
theorem segment_sound (safe : Shape p d s rows cols) :
    (segment p rows cols d s).FootprintSound where
  frame m f run q off := by
    obtain ⟨buf,ok,result⟩ :=
      single safe (fun n => m.cell (recvAddr d n)) (fun n => m.cell (outAddr d n))
    simp only [segment,ok,Option.map_some,Option.some.injEq] at run
    subst f
    rw [install_cell]
    split
    · next hit =>
      refine (result.frame q.offset ?_).trans (congrArg m.cell hit.symm)
      intro t mem
      obtain rfl := List.mem_singleton.mp mem
      rintro ⟨i,j,hi,hj,h⟩
      exact off ⟨i,j,hi,hj,hit.trans (congrArg (outAddr d) h)⟩
    · rfl
  confined m f run := by
    unfold segment at run
    obtain ⟨buf,_,rfl⟩ := Option.map_eq_some_iff.mp run
    exact ⟨⟨_,rfl⟩,fun a _ _ => install_local d s m buf a⟩
  reads_determine m n agree localEq := by
    refine ⟨rfl,rfl,fun f run => ?_⟩
    obtain ⟨f',first,read⟩ := segment_result safe m
    obtain ⟨g,second,read'⟩ := segment_result safe n
    have eq : f = f' := Option.some.inj (run.symm.trans first)
    subst f'
    refine ⟨g,second,?_,?_⟩
    · rintro _ ⟨i,j,hi,hj,rfl⟩
      rw [read i j hi hj, read' i j hi hj, agree _ ⟨i,j,hi,hj,rfl⟩]
    · unfold segment at run second
      obtain ⟨b,_,rfl⟩ := Option.map_eq_some_iff.mp run
      obtain ⟨c,_,rfl⟩ := Option.map_eq_some_iff.mp second
      have h1 := install_local d s m b (worker d s)
      have h2 := install_local d s n c (worker d s)
      let replace := fun x : BlockState => { x with mem := ((install d s n c).view (worker d s)).mem }
      unfold DistState.SameLocal at h1 h2 localEq ⊢
      exact (congrArg replace h1).symm.trans ((congrArg replace localEq).trans h2)

#axiomsClean install_cell
/--
info: Trust assumptions used by install_cell:
  none
-/
#guard_msgs in
#print_trust_assumptions install_cell

#axiomsClean install_local
/--
info: Trust assumptions used by install_local:
  none
-/
#guard_msgs in
#print_trust_assumptions install_local

#axiomsClean segment_result
/--
info: Trust assumptions used by segment_result:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_result

#axiomsClean segment_sound
/--
info: Trust assumptions used by segment_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_sound

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
