import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOutputSweep

/-! D2 #1530. A single compiled scan schedule from post-exchange
entry to termination, with both CTA barriers and final stores. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open OffsetLayout
open AlignedLaunch (lane cta)
open AlignedFire (Clean)

private theorem remains_idle {l : Launch Cursor} {s f : Config Cursor} {cs : Schedule} {a : Agent}
    (run : Run l s cs f) (idle : s.pc a = none) : f.pc a = none := by
  induction run with
  | nil => exact idle
  | cons st _ ih =>
    apply ih
    cases st with
    | @segment b _ _ _ pc | @fire b _ _ _ _ _ pc =>
      by_cases eq : a = b
      · rw [← eq, idle] at pc
        contradiction
      · exact (Function.update_of_ne eq _ _).trans idle
    | deliver => exact idle

private theorem retired {A : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cw : CellWrites} {m : DistState} {cs} {f : Config Cursor}
    (run : Run (kernel A x cw) ((kernel A x cw).initial m) cs f)
    (cl : Clean (kernel A x cw) f 2048) (stopped : ∀ t < 1024, f.pc (lane t) = none) :
    Complete f := by
  refine ⟨?_,by simp [cl.1]⟩
  intro a
  by_cases live : ∃ t < 1024, a = lane t
  · obtain ⟨t,ht,rfl⟩ := live
    exact stopped t ht
  apply remains_idle run
  simp only [Launch.initial, kernel, AlignedLaunch.launch]
  split
  · rename_i c t
    rw [if_neg]
    · rfl
    rintro ⟨rfl,ht⟩
    exact live ⟨t,ht,rfl⟩
  · rfl

/-- Memory at each cut relative to entry. Only the 32 rank-zero
partials may change before output, followed by the local offset table. -/
structure ScanFrame (n : Nat) (m : DistState) (s u f : Config Cursor) : Prop where
  first : SlotFrame m s.mem
  second : SlotFrame m u.mem
  last : ∀ q, (∀ i : Fin 32, q ≠ slotAddr i) →
    (∀ k < n, q ≠ ⟨.global 0,"loc",k⟩) → f.mem.cell q = m.cell q

/-- Both waits and the terminal state belong to one schedule. No
hardware or arbitrary interleaving property is asserted. -/
theorem complete_scan_framed {A : Nat} (ha : 1 < A) {m : DistState} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {width : Nat} {counts : Nat → Nat}
    (cells : CellWrites) (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts) (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs s ds u es f, ScanFrame (32 * width) m s u f ∧
      Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧
      Complete f ∧ Clean l f 2048 ∧ Inputs width x f.mem ∧
      (∀ i : Fin 32, f.mem.cell (slotAddr i) =
        .of .int (Route.rowStart A width counts (i.val + 1) : Int)) ∧
      ∀ w i : Fin 32, i.val < width → f.mem.cell (outputAddr width w i) =
        .of .int (Route.alignedScan A width counts (w.val * width + i.val) : Int) := by
  obtain ⟨cs,s,ds,u,⟨pre,mid⟩,first,one,_,second,cu,input,slots,regs,two⟩ :=
    second_barrier_framed ha cells h mc head init
  obtain ⟨es,f,last,cf,stopped,stored,frame⟩ :=
    output_sweep ha h mc head cu slots (fun t ht => (two t ht).2) regs
  have done := retired (append first (append second last)) cf stopped
  refine ⟨cs,s,ds,u,es,f,⟨pre,mid,?_⟩,first,one,second,fun t ht => (two t ht).1,
    last,done,cf,?_,?_,stored⟩
  · intro q scratch outside
    refine (frame q ?_).trans (mid q scratch)
    intro w i hi
    apply outside (w.val * width + i.val)
    calc
      w.val * width + i.val < (w.val + 1) * width := by rw [Nat.succ_mul]; omega
      _ ≤ 32 * width := Nat.mul_le_mul_right width w.isLt
  · intro w i hi
    rw [frame _ (by intros; simp [source,outputAddr])]
    exact input w i hi
  · intro i
    rw [frame _ (by intros; simp [slotAddr,outputAddr])]
    exact slots i

theorem complete_scan {A : Nat} (ha : 1 < A) {m : DistState} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {width : Nat} {counts : Nat → Nat}
    (cells : CellWrites) (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts) (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs s ds u es f, Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧
      Complete f ∧ Clean l f 2048 ∧ Inputs width x f.mem ∧
      (∀ i : Fin 32, f.mem.cell (slotAddr i) =
        .of .int (Route.rowStart A width counts (i.val + 1) : Int)) ∧
      ∀ w i : Fin 32, i.val < width → f.mem.cell (outputAddr width w i) =
        .of .int (Route.alignedScan A width counts (w.val * width + i.val) : Int) := by
  obtain ⟨cs,s,ds,u,es,f,_,rest⟩ := complete_scan_framed ha cells h mc head init
  exact ⟨cs,s,ds,u,es,f,rest⟩

/-- Composition for a receiver whose output counts match the batch.
The scan is local to rank zero in a two-rank launch. The layout
parameters describe the input table, independently of this launch. -/
theorem complete_offsets_with_waits_framed {A : Nat} (ha : 1 < A) (p : Route) (input : Nat → Nat → Nat) (d : Nat)
    {m : DistState} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] (cells : CellWrites) (h : Domain p.M x)
    (hn : p.nsplits = 32 * p.M) (mc : Represents p.M (p.outSplits input d) x)
    (head : AlignedBounds.Headroom A p.M (p.outSplits input d)) (init : Entry p.M x m) :
    let l := kernel A x cells
    ∃ cs s ds u es f, ScanFrame p.nsplits m s u f ∧
      Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      ∀ k < p.nsplits, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec A input d k : Int) := by
  obtain ⟨cs,s,ds,u,es,f,frame,a,one,b,two,c,done,_,_,_,stored⟩ :=
    complete_scan_framed ha cells h mc head init
  refine ⟨cs,s,ds,u,es,f,hn.symm ▸ frame,a,one,b,two,c,done,?_⟩
  intro k hk
  rw [hn] at hk
  have pos : 0 < p.M := lt_of_lt_of_le (by decide : 0 < 16) h.range.1
  let w : Fin 32 := ⟨k / p.M,(Nat.div_lt_iff_lt_mul pos).mpr hk⟩
  let i : Fin 32 := ⟨k % p.M,lt_of_lt_of_le (Nat.mod_lt k pos) h.range.2⟩
  have eq : w.val * p.M + i.val = k := by
    simpa [w,i,Nat.mul_comm] using Nat.div_add_mod k p.M
  have result := stored w i (Nat.mod_lt k pos)
  unfold outputAddr at result
  rw [eq] at result
  simpa only [Route.localOffSpec, if_neg (not_le.mpr ha)] using result

theorem complete_offsets_with_waits {A : Nat} (ha : 1 < A) (p : Route) (input : Nat → Nat → Nat) (d : Nat)
    {m : DistState} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] (cells : CellWrites) (h : Domain p.M x)
    (hn : p.nsplits = 32 * p.M) (mc : Represents p.M (p.outSplits input d) x)
    (head : AlignedBounds.Headroom A p.M (p.outSplits input d)) (init : Entry p.M x m) :
    let l := kernel A x cells
    ∃ cs s ds u es f, Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      ∀ k < p.nsplits, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec A input d k : Int) := by
  obtain ⟨cs,s,ds,u,es,f,_,rest⟩ := complete_offsets_with_waits_framed ha p input d cells h hn mc head init
  exact ⟨cs,s,ds,u,es,f,rest⟩

theorem complete_offsets {A : Nat} (ha : 1 < A) (p : Route) (input : Nat → Nat → Nat) (d : Nat)
    {m : DistState} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] (cells : CellWrites) (h : Domain p.M x)
    (hn : p.nsplits = 32 * p.M) (mc : Represents p.M (p.outSplits input d) x)
    (head : AlignedBounds.Headroom A p.M (p.outSplits input d)) (init : Entry p.M x m) :
    let l := kernel A x cells
    ∃ cs f, Run l (l.initial m) cs f ∧ Complete f ∧
      ∀ k < p.nsplits, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec A input d k : Int) := by
  obtain ⟨_,_,_,_,_,f,a,_,b,_,c,done,result⟩ :=
    complete_offsets_with_waits ha p input d cells h hn mc head init
  exact ⟨_,f,append a (append b c),done,result⟩

#axiomsClean complete_offsets_with_waits_framed
/--
info: Trust assumptions used by complete_offsets_with_waits_framed:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_offsets_with_waits_framed

#axiomsClean complete_offsets_with_waits
/--
info: Trust assumptions used by complete_offsets_with_waits:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_offsets_with_waits

#axiomsClean remains_idle
/--
info: Trust assumptions used by remains_idle:
  none
-/
#guard_msgs in
#print_trust_assumptions remains_idle

#axiomsClean retired
/--
info: Trust assumptions used by retired:
  none
-/
#guard_msgs in
#print_trust_assumptions retired

#axiomsClean complete_scan_framed
/--
info: Trust assumptions used by complete_scan_framed:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_scan_framed

#axiomsClean complete_scan
/--
info: Trust assumptions used by complete_scan:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_scan

#axiomsClean complete_offsets
/--
info: Trust assumptions used by complete_offsets:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_offsets

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
