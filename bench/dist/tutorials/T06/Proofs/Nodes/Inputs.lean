import bench.dist.tutorials.T06.Proofs.Nodes.Handoff

/-! #1860. The issued K12 snapshot uses the initial source words. The
reader's local slice is unchanged and its remote slice equals the peer's
initial source after delivery. These properties hold at every prefix. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.T06.Nodes.Readers (slot)
open private run_append_dist run_step_one from bench.dist.tutorials.T06.Proofs.WholeGrid
open private deliverMemory bumpMem from VeriTile.Dist.Exec

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

structure Inputs (N L size : Nat) (init : DistState) (s : Config Nat) : Prop where
  src : ∀ (r : Fin (N*L)) (i : Fin (N-1)) (j : Fin size),
    s.mem.cell (Nodes.source r i size j) = init.cell (Nodes.source r i size j)
  own : ∀ (r : Fin (N*L)) (j : Fin size),
    s.mem.cell (slot r (node r) size j) = init.cell (slot r (node r) size j)
  pending : ∀ o ∈ s.pending, ∃ q : Fin (N*L), ∃ off, o = Nodes.outstanding q off size o.start init
  dst : ∀ (r : Fin (N*L)) (i : Fin (N-1)) (ticket : Nat),
    Occurrence.delivered (Nodes.sender r) (Nodes.packet r i size) ticket ∈ s.history →
    ∀ j : Fin size, s.mem.cell (Nodes.dest r i size j) = init.cell (Nodes.source r i size j)

def KeepsSlices (before after : DistState) : Prop :=
  ∀ p : Addr, p.region = "rs_per_node" ∨ p.region = "p2p" → after.cell p = before.cell p

theorem Inputs.preserve {s z : Config Nat} {size : Nat}
    (inv : Inputs N L size init s) (frame : KeepsSlices s.mem z.mem)
    (queue : ∀ o ∈ z.pending, ∃ q : Fin (N*L), ∃ off, o = Nodes.outstanding q off size o.start init)
    (old : ∀ a t n, Occurrence.delivered a t n ∈ z.history → Occurrence.delivered a t n ∈ s.history) :
    Inputs N L size init z where
  src r i j := (frame _ (Or.inl rfl)).trans (inv.src r i j)
  own r j := (frame _ (Or.inr rfl)).trans (inv.own r j)
  pending := queue
  dst r i n h j := (frame _ (Or.inr rfl)).trans (inv.dst r i n (old _ _ _ h) j)

theorem Inputs.advance {s z : Config Nat} {ch}
    (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (inv : Inputs N L (rows * cols) init s) (mv : step (launch N L tma rows cols w) s ch z) :
    Inputs N L (rows * cols) init z := by
  have next := run_append_dist pre (run_step_one mv)
  cases mv with
  | @segment a pc seg mem atPC code _ _ success =>
    refine inv.preserve ?_ inv.pending (by intro b t i hi; simpa using hi)
    intro p hp
    subst seg
    apply ((whole_grid_sound N L tma rows cols w).footprints a pc).frame _ _ success p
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
          have act : isActive N L tma rows cols a = Bool.true := by
            cases ha : isActive N L tma rows cols a
            · rw [script_inactive tma rows cols a ha] at mem; contradiction
            · rfl
          obtain ⟨q,off,rfl,rfl⟩ := (script_transfers act mem).2.2 d rfl
          have snap : (Nodes.packet q off (rows * cols)).src.map s.mem.cell =
              (List.range (rows * cols)).map (fun j => init.cell (Nodes.source q off (rows * cols) j)) := by
            rw [packet_src, List.map_map]
            apply List.map_congr_left
            intro j hj
            exact inv.src q off ⟨j,List.mem_range.mp hj⟩
          intro o ho
          rcases List.mem_cons.mp ho with rfl | prior
          · exact ⟨q, off, by simp [Nodes.outstanding, packet_nbi, snap]⟩
          · exact inv.pending _ prior
        | _ => exact inv.pending
      · intro b t i hi
        simpa using hi
  | @deliver before after o b old pending bound _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [pending]; exact List.mem_append_right _ List.mem_cons_self
    obtain ⟨q,off,eq⟩ := inv.pending o ho
    have transfer : o.transfer = Nodes.packet q off (rows*cols) := congrArg Outstanding.transfer eq
    have actor : o.owner = Nodes.sender q := congrArg Outstanding.owner eq
    rw [transfer, packet_completion, Option.some.injEq] at bound
    subst b
    have cells := Nodes.delivery_cells w s.toMachine init q off (rows * cols) o.start old
    rw [← eq] at cells
    refine ⟨?_,?_,?_,?_⟩
    · intro r i j
      refine (cells.2 _ ?_).trans (inv.src r i j)
      intro k he
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region he)
    · intro r j
      refine (cells.2 _ ?_).trans (inv.own r j)
      intro k he
      exact separate_own_dest r q off _ j k he
    · intro v hv
      apply inv.pending
      rw [pending]
      rcases List.mem_append.mp hv with left | right
      · exact List.mem_append_left _ left
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ right)
    · intro r i ticket hr j
      by_cases same : r = q ∧ i = off
      · obtain ⟨rfl,rfl⟩ := same; exact cells.1 j
      · refine (cells.2 _ ?_).trans (inv.dst r i ticket ?_ j)
        · intro k hk
          obtain ⟨a,b,_⟩ := dest_unique (i := j) (j := k) hk
          exact same ⟨a,b⟩
        · rcases List.mem_append.mp hr with prior | last
          · exact prior
          · rw [List.mem_singleton, Occurrence.delivered.injEq] at last
            exact (same (packet_inj (Nat.zero_lt_of_lt j.isLt) (last.2.1.trans transfer))).elim

theorem inputs_of_run
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f) :
    Inputs N L (rows * cols) init f := by
  have go {s z : Config Nat} {ys ds}
      (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) ds s)
      (path : Run (launch N L tma rows cols w) s ys z) (h : Inputs N L (rows * cols) init s) :
      Inputs N L (rows * cols) init z := by
    induction path generalizing ds with
    | nil => exact h
    | cons one _ ih => exact ih (run_append_dist pre (run_step_one one)) (h.advance pre one)
  exact go (.nil _) run ⟨fun _ _ _ => rfl, fun _ _ => rfl, by simp [Launch.initial], by simp [Launch.initial]⟩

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

end VeriTile.Bench.T06.Nodes.Grid
