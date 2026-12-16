import bench.dist.tutorials.T06.Proofs.Symbolic.Handoff

/-! #1811. The issued K12 snapshot uses the initial source words. The
reader's local slice is unchanged and its remote slice equals the peer's
initial source after delivery. These properties hold at every prefix. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.T06.Symbolic.Readers (slot)
open private run_append_dist run_step_one from bench.dist.tutorials.T06.Proofs.WholeGrid
open private deliverMemory bumpMem from VeriTile.Dist.Exec

noncomputable section
variable {L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

structure Inputs (L size : Nat) (init : DistState) (s : Config Nat) : Prop where
  src : ∀ (r : Fin (2*L)) (j : Fin size),
    s.mem.cell (Symbolic.source r size j) = init.cell (Symbolic.source r size j)
  own : ∀ (r : Fin (2*L)) (j : Fin size),
    s.mem.cell (slot r (node r) size j) = init.cell (slot r (node r) size j)
  pending : ∀ o ∈ s.pending, ∃ q : Fin (2*L), o = Symbolic.outstanding q size o.start init
  dst : ∀ (r : Fin (2*L)) (ticket : Nat),
    Occurrence.delivered (Symbolic.sender r) (Symbolic.packet r size) ticket ∈ s.history →
    ∀ j : Fin size, s.mem.cell (Symbolic.dest r size j) = init.cell (Symbolic.source r size j)

def KeepsSlices (before after : DistState) : Prop :=
  ∀ p : Addr, p.region = "rs_per_node" ∨ p.region = "p2p" → after.cell p = before.cell p

theorem Inputs.preserve {s z : Config Nat} {size : Nat}
    (inv : Inputs L size init s) (frame : KeepsSlices s.mem z.mem)
    (queue : ∀ o ∈ z.pending, ∃ q : Fin (2*L), o = Symbolic.outstanding q size o.start init)
    (old : ∀ a t n, Occurrence.delivered a t n ∈ z.history → Occurrence.delivered a t n ∈ s.history) :
    Inputs L size init z where
  src r j := (frame _ (Or.inl rfl)).trans (inv.src r j)
  own r j := (frame _ (Or.inr rfl)).trans (inv.own r j)
  pending := queue
  dst r n h j := (frame _ (Or.inr rfl)).trans (inv.dst r n (old _ _ _ h) j)

theorem Inputs.advance {s z : Config Nat} {ch}
    (pre : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs s)
    (inv : Inputs L (rows * cols) init s) (mv : step (launch L tma rows cols w) s ch z) :
    Inputs L (rows * cols) init z := by
  have next := run_append_dist pre (run_step_one mv)
  cases mv with
  | @segment a pc seg mem atPC code _ _ success =>
    refine inv.preserve ?_ inv.pending (by intro b t i hi; simpa using hi)
    intro p hp
    subst seg
    apply ((whole_grid_sound L tma rows cols w).footprints a pc).frame _ _ success p
    have hx := classify_segment next (List.mem_append_right _ List.mem_cons_self)
    rcases hx with ⟨_,empty⟩ | ⟨q,pid,_,_,_,ws⟩
    · rw [empty]; exact fun h => h
    · rw [ws]
      rintro ⟨u,_,rfl⟩
      exact absurd hp (by decide : ¬ (("output" : RegionName) = "rs_per_node" ∨
        ("output" : RegionName) = "p2p"))
  | @fire a h t k final values atPC _ events =>
    have pos := run_agentPos pre a
    rw [atPC] at pos
    obtain ⟨pc,e,atCode,rfl,rfl,_,_⟩ := pos
    have mem := List.mem_of_getElem? atCode
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      apply inv.preserve
      · intro p hp
        cases fire with
        | bump _ b old read =>
          rcases script_bump mem with team | ⟨q,rfl,rfl⟩
          · simp [bumpMem, team]
          · apply w.read_other
            intro eq
            subst p
            exact absurd hp (by decide : ¬ (("T06.final.stream" : RegionName) = "rs_per_node" ∨
              ("T06.final.stream" : RegionName) = "p2p"))
        | _ => rfl
      · cases fire with
        | initiate _ d _ =>
          have act : isActive L tma rows cols a = Bool.true := by
            cases ha : isActive L tma rows cols a
            · rw [script_inactive tma rows cols a ha] at mem; contradiction
            · rfl
          obtain ⟨q,rfl,rfl⟩ := (script_transfers act mem).2.2 d rfl
          have snap : (Symbolic.packet q (rows * cols)).src.map s.mem.cell =
              (List.range (rows * cols)).map (fun j => init.cell (Symbolic.source q (rows * cols) j)) := by
            rw [packet_src, List.map_map]
            apply List.map_congr_left
            intro j hj
            exact inv.src q ⟨j,List.mem_range.mp hj⟩
          intro o ho
          rcases List.mem_cons.mp ho with rfl | prior
          · exact ⟨q, by simp [Symbolic.outstanding, packet_nbi, snap]⟩
          · exact inv.pending _ prior
        | _ => exact inv.pending
      · intro b t i hi
        simpa using hi
  | @deliver before after o b old pending bound _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [pending]; exact List.mem_append_right _ List.mem_cons_self
    obtain ⟨q,eq⟩ := inv.pending o ho
    have transfer : o.transfer = Symbolic.packet q (rows*cols) := congrArg Outstanding.transfer eq
    have actor : o.owner = Symbolic.sender q := congrArg Outstanding.owner eq
    rw [transfer, packet_completion, Option.some.injEq] at bound
    subst b
    have cells := Symbolic.delivery_cells w s.toMachine init q (rows * cols) o.start old
    rw [← eq] at cells
    refine ⟨?_,?_,?_,?_⟩
    · intro r j
      refine (cells.2 _ ?_).trans (inv.src r j)
      intro k he
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region he)
    · intro r j
      refine (cells.2 _ ?_).trans (inv.own r j)
      intro k he
      have same : r = peer q := Fin.ext (by simpa [slot, Symbolic.dest] using congrArg Addr.space he)
      subst r
      apply separate_own_dest (peer q) _ j k
      rwa [peer_peer]
    · intro v hv
      apply inv.pending
      rw [pending]
      rcases List.mem_append.mp hv with left | right
      · exact List.mem_append_left _ left
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ right)
    · intro r ticket hr j
      by_cases same : r = q
      · subst r; exact cells.1 j
      · refine (cells.2 _ (fun _ => dest_disjoint same)).trans (inv.dst r ticket ?_ j)
        rcases List.mem_append.mp hr with prior | last
        · exact prior
        · rw [List.mem_singleton, Occurrence.delivered.injEq] at last
          exact (same (sender_inj (last.1.trans actor))).elim

theorem inputs_of_run
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f) :
    Inputs L (rows * cols) init f := by
  have go {s z : Config Nat} {ys ds}
      (pre : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) ds s)
      (path : Run (launch L tma rows cols w) s ys z) (h : Inputs L (rows * cols) init s) :
      Inputs L (rows * cols) init z := by
    induction path generalizing ds with
    | nil => exact h
    | cons one _ ih => exact ih (run_append_dist pre (run_step_one one)) (h.advance pre one)
  exact go (.nil _) run ⟨fun _ _ => rfl, fun _ _ => rfl, by simp [Launch.initial], by simp [Launch.initial]⟩

end

#axiomsClean Inputs.preserve
/--
info: Trust assumptions used by Inputs.preserve:
  none
-/
#guard_msgs in
#print_trust_assumptions Inputs.preserve

#axiomsClean Inputs.advance
/--
info: Trust assumptions used by Inputs.advance:
  none
-/
#guard_msgs in
#print_trust_assumptions Inputs.advance

#axiomsClean inputs_of_run
/--
info: Trust assumptions used by inputs_of_run:
  none
-/
#guard_msgs in
#print_trust_assumptions inputs_of_run

end VeriTile.Bench.T06.Symbolic.Grid
