import bench.dist.tutorials.T04.Proofs.Delivered

/-! Physical observations of a K6 interval restricted to selected transfer cells. -/
namespace VeriTile.Bench.T04.Delivered
open VeriTile.Dist VeriTile.Triton HostLayout
open private copy_hit copy_frame from bench.dist.tutorials.T04.Proofs.Delivered

/-- Relevant cells are exactly the source and destination lists from the signed
transfer. A header has the same representation, including its trailer. -/
def Observes {n} (L : AllToAllLayout n) (H a b e bank : Nat)
    (routes : List (Sum (Route n) (Route n))) (p : Addr) : Prop :=
  ∃ ev ∈ routes, let t := match ev with
    | .inl q => transfer payload L H a b q
    | .inr q => transfer headers (headerLayout n e) 1 0 (bank*(n*e+n)) q
    p ∈ t.src ∨ p ∈ t.dst

def AgreeOn (observe : Addr → Prop) (s t : DistState) : Prop :=
  ∀ p, observe p → s.cell p = t.cell p

/-- Real scheduler steps. A selected data or header delivery carries its exact
ticket. Other scheduler steps need preserve only the observed cells. -/
inductive CellInterval {P n} (l : Launch P) (L : AllToAllLayout n) (H a b e bank : Nat)
    (observe : Addr → Prop) : Config P → List (Sum (Route n) (Route n)) → Config P → Prop where
  | nil (s) : CellInterval l L H a b e bank observe s [] s
  | data {s t f id q events} (actual : step l s (.delivery id) t)
      (ticket : Ticket payload L H a b s.pending id q)
      (tail : CellInterval l L H a b e bank observe t events f) :
      CellInterval l L H a b e bank observe s (.inl q::events) f
  | header {s t f id q events} (actual : step l s (.delivery id) t)
      (ticket : Ticket headers (headerLayout n e) 1 0 (bank*(n*e+n)) s.pending id q)
      (tail : CellInterval l L H a b e bank observe t events f) :
      CellInterval l L H a b e bank observe s (.inr q::events) f
  | frame {s t f choice events} (actual : step l s choice t) (unchanged : AgreeOn observe t.mem s.mem)
      (tail : CellInterval l L H a b e bank observe t events f) :
      CellInterval l L H a b e bank observe s events f

private theorem copy_agrees {n} (buf : Buffers) (L : AllToAllLayout n) (H a b : Nat)
    (w : CellWrites) (q : Route n) {obs s t} (start : AgreeOn obs s t)
    (reads : ∀ k < L.count q.1 q.2 * H, obs (source buf L H a q k)) :
    AgreeOn obs (copy buf L H a b w s q) (copy buf L H a b w t q) := by
  intro p hp
  by_cases hit : ∃ k < L.count q.1 q.2 * H, p = dest buf L H b q k
  · obtain ⟨k,h,rfl⟩ := hit
    rw [copy_hit buf _ _ _ _ _ _ _ h,copy_hit buf _ _ _ _ _ _ _ h]
    exact start _ (reads k h)
  · have away : ∀ k < L.count q.1 q.2 * H, p ≠ dest buf L H b q k := fun k hk eq => hit ⟨k,hk,eq⟩
    rw [copy_frame buf _ _ _ _ _ _ _ _ away,copy_frame buf _ _ _ _ _ _ _ _ away]
    exact start _ hp

/-- Compare the final *actual* memory with the selected deliveries alone.
All selected sources must be observed, since a nonblocking put samples at
delivery. No port-wide frame is used. -/
theorem interval_cells {P n} {l : Launch P} {L : AllToAllLayout n} {H a b e bank obs s f events}
    (interval : @CellInterval P n l L H a b e bank obs s events f)
    (tracked : ∀ p, Observes L H a b e bank events p → obs p) :
    AgreeOn obs f.mem (mixed L H a b e bank l.cells s.mem events) := by
  suffices go : ∀ x, AgreeOn obs s.mem x →
      AgreeOn obs f.mem (mixed L H a b e bank l.cells x events) from go _ (fun _ _ => rfl)
  induction interval with
  | nil => exact fun _ h => h
  | @data s t f id q events actual ticket _ ih =>
    have tail (p) (h : Observes L H a b e bank events p) : obs p := by
      obtain ⟨ev,h,ports⟩ := h
      exact tracked p ⟨ev,List.mem_cons_of_mem _ h,ports⟩
    intro x eqn
    apply ih tail
    rw [scheduler_delivery payload actual L H a b q ticket]
    apply copy_agrees _ _ _ _ _ _ _ eqn
    intro k hk
    exact tracked _ ⟨.inl q,List.mem_cons_self,Or.inl (List.mem_map.mpr ⟨k,List.mem_range.mpr hk,rfl⟩)⟩
  | @header s t f id q events actual ticket _ ih =>
    have tail (p) (h : Observes L H a b e bank events p) : obs p := by
      obtain ⟨ev,h,ports⟩ := h
      exact tracked p ⟨ev,List.mem_cons_of_mem _ h,ports⟩
    intro x eqn
    apply ih tail
    rw [scheduler_delivery headers actual (headerLayout n e) 1 0 (bank*(n*e+n)) q ticket]
    apply copy_agrees _ _ _ _ _ _ _ eqn
    intro k hk
    exact tracked _ ⟨.inr q,List.mem_cons_self,Or.inl (List.mem_map.mpr ⟨k,List.mem_range.mpr hk,rfl⟩)⟩
  | frame _ unchanged _ ih =>
    intro x eqn
    exact ih tracked _ (fun p hp => (unchanged p hp).trans (eqn p hp))

/-- Per-cell form of the payload/header replay comparison. A frame can
change unselected words even inside these four symmetric buffers. -/
theorem interval_ports_on {P n} {l : Launch P} {L : AllToAllLayout n} {H a b e bank s f events}
    (path : @CellInterval P n l L H a b e bank (Observes L H a b e bank events) s events f) :
    ∀ p, Observes L H a b e bank events p →
      ((p.region = payload.src ∨ p.region = payload.dst) →
        f.mem.cell p = (replay payload L H a b l.cells s.mem (events.filterMap Sum.getLeft?)).cell p) ∧
      ((p.region = headers.src ∨ p.region = headers.dst) →
        f.mem.cell p = (headerAfter e bank l.cells s.mem (events.filterMap Sum.getRight?)).cell p) := by
  intro p seen
  have both := interval_cells path (fun _ h => h) p seen
  obtain ⟨py,hd⟩ := mixed_ports L H a b e bank l.cells s.mem events
  exact ⟨fun region => both.trans (py p region),fun region => both.trans (hd p region)⟩

/-- A selected, delivered BF16 word equals its original staged source despite
intervening work on disjoint cells. The signed layout and width ensure that
other selected routes cannot overwrite it. -/
theorem payload_cell {P n} {l : Launch P} {L : AllToAllLayout n} {H a b e bank s f events}
    (path : @CellInterval P n l L H a b e bank (Observes L H a b e bank events) s events f)
    (well : L.WellFormed) (width : 0 < H) (q : Route n) (selected : Sum.inl q ∈ events)
    (k : Nat) (valid : k < L.count q.1 q.2*H) :
    f.mem.cell (dest payload L H b q k) = s.mem.cell (source payload L H a q k) := by
  have seen : Observes L H a b e bank events (dest payload L H b q k) :=
    ⟨.inl q,selected,Or.inr (List.mem_map.mpr ⟨k,List.mem_range.mpr valid,rfl⟩)⟩
  have member : q ∈ events.filterMap Sum.getLeft? := List.mem_filterMap.mpr ⟨.inl q,selected,rfl⟩
  rw [(interval_ports_on path _ seen).1 (Or.inr rfl),
    physical_at payload well width a b l.cells s.mem _ q k valid,
    if_pos member]

/-- In particular, each required int32 split count or return trailer can be
read at its physical destination under the same per-cell rule. -/
theorem header_cell {P n} {l : Launch P} {L : AllToAllLayout n} {H a b e bank s f events}
    (path : @CellInterval P n l L H a b e bank (Observes L H a b e bank events) s events f)
    (q : Route n) (selected : Sum.inr q ∈ events) (j : Nat) (valid : j ≤ e) :
    f.mem.cell ⟨.global q.2,"splits_dst",headerWord n e bank q.1 j⟩ =
      s.mem.cell ⟨.global q.1,"splits_src",q.2.val*(e+1)+j⟩ := by
  have seen : Observes L H a b e bank events
      (dest headers (headerLayout n e) 1 (bank*(n*e+n)) q j) :=
    ⟨.inr q,selected,Or.inr (List.mem_map.mpr ⟨j,List.mem_range.mpr
      (by simpa [headerLayout,AllToAllLayout.fixedSize] using valid),rfl⟩)⟩
  have aligned : dest headers (headerLayout n e) 1 (bank*(n*e+n)) q j =
      ⟨.global q.2,"splits_dst",headerWord n e bank q.1 j⟩ := by
    simp [headers,dest,headerLayout,AllToAllLayout.fixedSize,headerWord]
  rw [aligned] at seen
  have member : q ∈ events.filterMap Sum.getRight? := List.mem_filterMap.mpr ⟨.inr q,selected,rfl⟩
  rw [(interval_ports_on path _ seen).2 (Or.inr rfl),header_field l.cells s.mem _ q j valid,
    if_pos member]

/-- The actual int32 destination fields returned by the prefix of selected headers. -/
theorem read_prefix {P n e bank H a b} {L : AllToAllLayout n} {s f : Config P}
    {l : Launch P} {events} (observed : CellInterval l L H a b e bank
      (Observes L H a b e bank events) s events f) {count}
    (input : HeaderInput n e count s.mem) (q : Route n)
    (got : HeaderPrefix (events.filterMap Sum.getRight?) q) :
    ReadPrefix e bank count (headerRead f.mem) q := by
  intro peer hp j hj
  obtain ⟨ev,mem,eqn⟩ := List.mem_filterMap.mp (got peer hp)
  cases ev with
  | inl => contradiction
  | inr r => obtain rfl := Option.some.inj eqn
             unfold headerRead
             rw [header_cell observed (peer,q.2) mem j hj,input (peer,q.2) j hj]
             split <;> rfl

/-- Read one compact occupied dispatch row from the final physical cells.
Only the selected transfer cells must survive intervening scheduler steps. -/
theorem scheduled_dispatch_on {P n e M H bank} (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) {l : Launch P} {s f : Config P}
    {events} (observed : CellInterval l (slotted n e M count) H 0 (bank*n*M) e bank
      (Observes (slotted n e M count) H 0 (bank*n*M) e bank events) s events f)
    (staged : HeaderInput n e count s.mem) (q : Route n) (got : .inl q ∈ events)
    (ready : HeaderPrefix (events.filterMap Sum.getRight?) q) (i : Nat) (hi : i<rows e count q.1 q.2) (j : Fin H) :
    hostPacked e M bank (headerRead f.mem) (tensor f.mem "dst") q.2
      ((compact n e count).recvOffset q.2 q.1+i,j) =
    tensor s.mem "src" q.1 ((compact n e count).sendOffset q.1 q.2+i,j) := by
  dsimp only [compact]
  rw [packed_at count _ q (read_prefix observed staged q ready) i hi j]
  have pos : i*H+j.val < rows e count q.1 q.2*H := by
    have hj := j.isLt
    have hh := Nat.mul_le_mul_right H (Nat.succ_le_of_lt hi)
    rw [Nat.succ_mul] at hh; omega
  have exact_ := payload_cell observed (capacity _ _ _ _ cap) width q got (i*H+j.val) pos
  unfold tensor
  convert congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0) exact_ using 1 <;>
    simp [source,dest,payload,slotted,compact,Nat.add_mul,Nat.add_assoc]

/-- Use the real dispatch header prefix to read one word returned by a second
scheduled combine interval. The two intervals may have different initial images. -/
theorem scheduled_combine_on {P Q n e M H bank} (ep : 0<e) (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) {dispatch : Launch P} {combineLaunch : Launch Q}
    {s f : Config P} {c g : Config Q} {sent back}
    (phase : CellInterval dispatch (slotted n e M count) H 0 (bank*n*M) e bank
      (Observes (slotted n e M count) H 0 (bank*n*M) e bank sent) s sent f)
    (return_ : CellInterval combineLaunch (slotted n e M count).transpose H (bank*n*M) 0 e bank
      (Observes (slotted n e M count).transpose H (bank*n*M) 0 e bank back) c back g)
    (staged : HeaderInput n e count s.mem) (q : Route n) (got : .inl q∈back)
    (ready : HeaderPrefix (sent.filterMap Sum.getRight?) (q.2,q.1)) :
    let L := combine n e bank (headerRead f.mem)
    (slotted n e M count).WellFormed ∧ ∀ i < L.count q.1 q.2, ∀ j : Fin H,
    tensor g.mem "dst" q.2 (L.recvOffset q.2 q.1+i,j) =
    hostPacked e M bank (headerRead f.mem) (tensor c.mem "src") q.1 (L.sendOffset q.1 q.2+i,j) := by
  dsimp only
  have fields := read_prefix phase staged (q.2,q.1) ready
  obtain ⟨size,src,dst⟩ := read_return ep count _ q fields
  refine ⟨capacity _ _ _ _ cap,?_⟩
  intro i hi j
  rw [size] at hi
  rw [src,dst,packed_at count _ (q.2,q.1) fields i hi j]
  have pos : i*H+j.val < rows e count q.2 q.1*H := by
    have hj := j.isLt
    have hh := Nat.mul_le_mul_right H (Nat.succ_le_of_lt hi)
    rw [Nat.succ_mul] at hh; omega
  have exact_ := payload_cell return_ (reverse_wellFormed n e M count) width q got (i*H+j.val) pos
  unfold tensor
  convert congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0) exact_ using 1 <;>
    simp [source,dest,payload,slotted,compact,AllToAllLayout.transpose,Nat.add_mul,Nat.add_assoc]

/-- Sample a route after its own staging, at the start of its delivery interval.
A suffix may change the source or stage other selected routes. It must preserve
only this returned word. This rule can be applied separately to each route. -/
theorem sampled_payload {P n} {l : Launch P} {L : AllToAllLayout n} {H a b e bank s m f events}
    (path : @CellInterval P n l L H a b e bank (Observes L H a b e bank events) s events m)
    (well : L.WellFormed) (width : 0 < H) (q : Route n) (selected : .inl q ∈ events)
    (k : Nat) (valid : k < L.count q.1 q.2*H)
    (suffix_ : CellInterval l L H a b e bank (fun p => p=dest payload L H b q k) m [] f) :
    f.mem.cell (dest payload L H b q k) = s.mem.cell (source payload L H a q k) := by
  have retained := interval_cells suffix_ (by rintro _ ⟨_,h,_⟩; cases h) _ rfl
  exact retained.trans (payload_cell path well width q selected k valid)

#axiomsClean read_prefix
#axiomsClean scheduled_dispatch_on
#axiomsClean scheduled_combine_on
#axiomsClean sampled_payload
#print_trust_assumptions scheduled_dispatch_on
#print_trust_assumptions scheduled_combine_on
#axiomsClean interval_ports_on
#axiomsClean payload_cell
#axiomsClean header_cell
#axiomsClean interval_cells
#print_trust_assumptions interval_cells
end VeriTile.Bench.T04.Delivered
