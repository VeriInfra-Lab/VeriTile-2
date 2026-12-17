import bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers

/-! D1 (#1472). Memory preserved at every prefix of the strided grid.
Agent steps can write only compact outputs and stream markers. Packet
delivery can write only the slotted receive footprint. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open private singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private ordinary ordinary_fire marker_kind append_step
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

/-- Every queued group consists of one emission by its own program. The
only possible word bump is a mid-stream release for an actual team rank. -/
theorem waiting_kind
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {a : Agent} {h t k} (pc : f.pc a = some (.waiting h t k)) :
    h.actor = a ∧ h.data = .noValue ∧ t = [] ∧
      ((∃ tr, h.event = .initiate tr) ∨ (∃ c cmp n m, h.event = .wait c cmp n m) ∨
       (∃ b j, h.event = .bump b ∧ b.counter = .rendezvous j) ∨
       ∃ r : Fin p.W, a = midProxyOf r ∧ h.event = (midBook r).release) := by
  let l := launch p sms w
  have go {s u ys} (steps : Run l s ys u) : PendingInv l s → PendingInv l u := by
    induction steps with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (PendingInv.step inv st)
  have valid : PendingInv l f := go run ⟨by simp [Launch.initial], by
    intro b; simp [Launch.initial]⟩
  obtain ⟨i, mem, emit⟩ := valid.2 a h t k pc
  obtain ⟨data, kind⟩ := marker_kind emit
  obtain ⟨actor, tail⟩ := singleton emit
  refine ⟨actor, data, tail, ?_⟩
  rcases kind with basic | ⟨j, who, release⟩
  · cases he : h.event <;> rw [he] at basic <;> try contradiction
    · obtain ⟨n, eq⟩ := basic
      exact Or.inr (Or.inr (Or.inl ⟨_, n, rfl, eq⟩))
    · exact Or.inr (Or.inl ⟨_, _, _, _, rfl⟩)
    · exact Or.inl ⟨_, rfl⟩
  · have bound : a.rankOf < p.W := by
      rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
      · exact s.isLt
      · exact r.isLt
      · exact r.isLt
      · exact r.isLt
      · simp only [l, launch, withRoutes, program, hn, launch_program_dummy_of_role p w hn] at emit
        cases emit
    rw [who] at bound
    exact Or.inr (Or.inr (Or.inr ⟨⟨j, bound⟩, who, release⟩))

/-- A fired group preserves every cell outside the marker words. -/
theorem fire_frame
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {a : Agent} {h t k final vs} (pc : f.pc a = some (.waiting h t k))
    (grp : FireGroup (launch p sms w) a f.toMachine (h :: t) final vs)
    (q : Addr) (marks : ∀ r : Fin p.W, q ≠ midMarker r) :
    final.mem.cell q = f.mem.cell q := by
  obtain ⟨_, data, rfl, kind⟩ := waiting_kind run pc
  cases grp with
  | cons _ _ _ fire tail =>
    cases tail
    rcases kind with ⟨tr, eq⟩ | ⟨c, cmp, n, m, eq⟩ | ⟨b, j, eq, counter⟩ | ⟨r, _, eq⟩
    · have basic : ordinary h.event := by rw [eq]; trivial
      exact congrArg (fun mem => mem.cell q) (ordinary_fire fire basic 0).1
    · have basic : ordinary h.event := by rw [eq]; trivial
      exact congrArg (fun mem => mem.cell q) (ordinary_fire fire basic 0).1
    · have basic : ordinary h.event := by rw [eq]; exact ⟨j, counter⟩
      exact congrArg (fun mem => mem.cell q) (ordinary_fire fire basic 0).1
    · obtain ⟨actor, event, val⟩ := h
      dsimp only at data eq
      subst val event
      change Fire _ _ ⟨actor,.bump ⟨.word (midMarker r),.add,1,.atomic .gpu .release⟩,.noValue⟩
        _ _ _ at fire
      cases fire with
      | bump _ _ n _ =>
        exact w.read_other _ _ _ (.of .nat (n+1)) (marks r)

/-- Only a copy agent's data segment can write memory. Its writes are
confined to its compact output coordinates. -/
theorem segment_frame (width : 0 < p.H)
    {a : Agent} {pc : PC} {s m : DistState}
    (success : (((launch p sms w).program a).segment pc).run s = some m)
    (q : Addr)
    (out : ∀ d s : Fin p.W, ∀ i < p.count s d, ∀ j < p.H,
      q ≠ outAddr d ((p.recvOffset d s + i) * p.H + j)) :
    m.cell q = s.cell q := by
  simp only [launch, withRoutes, program] at success
  rcases roleOf_cases (W := p.W) a with ⟨src,i,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | hn
  · simp only [roleOf_send] at success
    unfold sender at success
    split at success <;> cases success <;> rfl
  · simp only [roleOf_mid] at success
    cases success
    rfl
  · simp only [roleOf_copy, launch_program_copy] at success
    cases pc <;> cases success <;> try rfl
    apply p.copyAllState_cell_frame width d plainRegion_output
    rintro ⟨src, i, hi, j, hj, eq⟩
    exact out d src i hi j hj eq
  · simp only [roleOf_trail] at success
    cases success
    rfl
  · simp only [hn, launch_program_dummy_of_role p w hn] at success
    cases success
    rfl

theorem agent_frame (width : 0 < p.H)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {a g} (mv : step (launch p sms w) f (.agent a) g)
    (q : Addr)
    (out : ∀ d s : Fin p.W, ∀ i < p.count s d, ∀ j < p.H,
      q ≠ outAddr d ((p.recvOffset d s + i) * p.H + j))
    (marks : ∀ r : Fin p.W, q ≠ midMarker r) :
    g.mem.cell q = f.mem.cell q := by
  cases mv with
  | segment _ code _ _ success =>
    rw [code] at success
    exact segment_frame width success q out
  | fire pc _ grp => exact fire_frame run pc grp q marks

/-- No agent step overwrites a slotted receive cell. -/
theorem agent_recv_frame (width : 0 < p.H)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {a g} (mv : step (launch p sms w) f (.agent a) g)
    (d : Fin p.W) (i : Nat) :
    g.mem.cell (recvAddr d i) = f.mem.cell (recvAddr d i) := by
  apply agent_frame width run mv
  · simp [recvAddr, outAddr]
  · simp [recvAddr, midMarker]

/-- The frame conjunct of the single-call postcondition already holds at
every reachable prefix. No capacity or fresh-marker premise is needed. -/
theorem frame (width : 0 < p.H)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (q : Addr)
    (recv : ∀ s d : Fin p.W, ∀ k < p.count s d * p.H, q ≠ p.recvCell s d k)
    (out : ∀ d s : Fin p.W, ∀ i < p.count s d, ∀ j < p.H,
      q ≠ outAddr d ((p.recvOffset d s + i) * p.H + j))
    (marks : ∀ r : Fin p.W, q ≠ midMarker r) :
    f.mem.cell q = init.cell q := by
  let l := launch p sms w
  have one {s g c xs} (pre : Run l (l.initial init) xs s) (mv : step l s c g) :
      g.mem.cell q = s.mem.cell q := by
    cases c with
    | agent a => exact agent_frame width pre mv q out marks
    | delivery tk =>
      cases mv with
      | @deliver front back o b old pend bound =>
        obtain ⟨src, pid, d, _, _, tr⟩ := pending_route pre o (by simp [pend])
        have vals := pending_values pre o (by simp [pend])
        rcases o with ⟨owner,t,ticket,values⟩
        dsimp only at tr vals bound
        subst t values
        cases bound
        exact deliverMemory_sendTransfer_frame p w s.toMachine src d ticket old (recv src d)
  have go {s g xs ys} (tail : Run l s ys g) (pre : Run l (l.initial init) xs s) :
      g.mem.cell q = s.mem.cell q := by
    induction tail generalizing xs with
    | nil => rfl
    | cons st _ ih => exact (ih (append_step pre st)).trans (one pre st)
  exact go run (.nil _)

/-- The NBI source buffer keeps its initial value even during a partial
send loop and while other packets are in flight. -/
theorem send_value (width : 0 < p.H)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s : Fin p.W) (i : Nat) :
    f.mem.cell (sendAddr s i) = init.cell (sendAddr s i) := by
  apply frame width run
  · simp [sendAddr, Params.recvCell, recvAddr]
  · simp [sendAddr, outAddr]
  · simp [sendAddr, midMarker]

#axiomsClean waiting_kind
/--
info: Trust assumptions used by waiting_kind:
  none
-/
#guard_msgs in
#print_trust_assumptions waiting_kind

#axiomsClean fire_frame
/--
info: Trust assumptions used by fire_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions fire_frame

#axiomsClean segment_frame
/--
info: Trust assumptions used by segment_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_frame

#axiomsClean agent_frame
/--
info: Trust assumptions used by agent_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions agent_frame

#axiomsClean agent_recv_frame
/--
info: Trust assumptions used by agent_recv_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions agent_recv_frame

#axiomsClean frame
/--
info: Trust assumptions used by frame:
  none
-/
#guard_msgs in
#print_trust_assumptions frame

#axiomsClean send_value
/--
info: Trust assumptions used by send_value:
  none
-/
#guard_msgs in
#print_trust_assumptions send_value

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
