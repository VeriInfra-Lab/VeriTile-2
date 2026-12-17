import bench.dist.tutorials.T06.Proofs.Nodes.Inputs

/-! #1860. Outside stream markers and K12 destinations only a segment
can change a cell. The reader footprint bounds those writes by the actual
output coordinates, for every prefix of the N-node launch. -/

namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Tests.T05Pilot (Coordinate)
open VeriTile.Bench.T06.ShardReaders (offset)
open private run_append_dist run_step_one from bench.dist.tutorials.T06.Proofs.WholeGrid
open private bumpMem from VeriTile.Dist.Exec

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

/-- A step preserves any cell outside the marker and packet destinations
if its new segment, when present, does not write the cell. The address may
be an output coordinate written in a previous step. -/
theorem step_frame {s u : Config Nat} {ch}
    (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (mv : step (launch N L tma rows cols w) s ch u) (p : Addr)
    (noMarker : ∀ r : Fin (N*L), p ≠ marker r)
    (noDest : ∀ (r : Fin (N*L)) (off : Fin (N-1)) (j : Fin (rows*cols)), p ≠ Nodes.dest r off (rows*cols) j)
    (absent : ∀ a R W, u.history = s.history ++ [.segment a R W] → p ∉ W) :
    u.mem.cell p = s.mem.cell p := by
  cases mv with
  | @segment a pc seg mem _ code _ _ success =>
    subst seg
    apply ((whole_grid_sound N L tma rows cols w).footprints a pc).frame _ _ success p
    exact absent a _ _ rfl
  | @fire a h t k final values atPC _ events =>
    have pos := run_agentPos pre a
    rw [atPC] at pos
    obtain ⟨_, _, atCode, rfl, rfl, _, _⟩ := pos
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire with
      | bump _ b old _ =>
        rcases script_bump (List.mem_of_getElem? atCode) with team | ⟨r, rfl, rfl⟩
        · simp [bumpMem, team]
        · exact w.read_other _ _ _ _ (noMarker r)
      | _ => rfl
  | @deliver before after o b old pending bound _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [pending]; exact List.mem_append_right _ List.mem_cons_self
    obtain ⟨r, off, eq⟩ := (inputs_of_run pre).pending o ho
    have transfer : o.transfer = Nodes.packet r off (rows*cols) := congrArg Outstanding.transfer eq
    rw [transfer, packet_completion, Option.some.injEq] at bound
    subst b
    have cells := Nodes.delivery_cells w s.toMachine init r off (rows*cols) o.start old
    rw [← eq] at cells
    exact cells.2 p (noDest r off)

/-- Even an incomplete prefix leaves every other cell at its initial
value. The output exception covers only coordinates in the shard. -/
theorem frame_of_run
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (p : Addr) (noMarker : ∀ r : Fin (N*L), p ≠ marker r)
    (noDest : ∀ (r : Fin (N*L)) (off : Fin (N-1)) (j : Fin (rows*cols)), p ≠ Nodes.dest r off (rows*cols) j)
    (noOutput : ∀ (r : Fin (N*L)) (v : Coordinate rows cols), p ≠ Readers.output r (offset v)) :
    f.mem.cell p = init.cell p := by
  have go {s z : Config Nat} {ys ds}
      (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) ds s)
      (path : Run (launch N L tma rows cols w) s ys z) : z.mem.cell p = s.mem.cell p := by
    induction path generalizing ds with
    | nil => rfl
    | cons one _ ih =>
      have next := run_append_dist pre (run_step_one one)
      refine (ih next).trans (step_frame pre one p noMarker noDest ?_)
      intro a R W hist
      have mem := classify_segment next (a := a) (R := R) (W := W)
        (by rw [hist]; exact List.mem_append_right _ List.mem_cons_self)
      rcases mem with ⟨_, rfl⟩ | ⟨r, pid, _, _, _, rfl⟩
      · exact fun h => h
      · rintro ⟨v, _, eq⟩
        exact noOutput r v eq
  exact go (.nil _) run

end

#axiomsClean step_frame
/--
info: Trust assumptions used by step_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions step_frame

#axiomsClean frame_of_run
/--
info: Trust assumptions used by frame_of_run:
  none
-/
#guard_msgs in
#print_trust_assumptions frame_of_run

end VeriTile.Bench.T06.Nodes.Grid
