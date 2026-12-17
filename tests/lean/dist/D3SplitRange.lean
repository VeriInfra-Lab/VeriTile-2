import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedLoweredSim
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D3 split and offset ranges (#1792, owner list 44 item 13)

P11 for the signed two-node, two-local-rank, one-expert geometry. Split
counts in the model are natural numbers. The remaining capacity checks
are exactly one send total and one output allocation per rank. The host
contracts alone bound the signed token arithmetic, including the last
prefix additions. Element bounds below are mathematical bounds, with no
claim about int64 byte arithmetic, aliasing (P10), source lowering (R5)
or runtime validation of incoming metadata.
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.SplitRange
open VeriTile.Dist VeriTile.Triton
open ForwardingModel RepairedSourceLaunch RepairedLoweredSim SourceExactLaunch

/-- Number of elements allocated in the separate output tensor on each rank. -/
abbrev OutputSize := Fin 4 → Nat

/-- Check the ends of the last intervals only, including empty trailing splits. -/
def TotalsFit (p : Params) (out : OutputSize) : Prop :=
  (∀ s, p.sendOffset s 3 + p.count s 3 ≤ p.maxNumToken) ∧
  (∀ d, (p.recvOffset d 3 + p.count 3 d) * p.H ≤ out d)

/-- The forwarding slot at fixed.py:297 and :337 is local-rank major.
In particular, this is not the abstract model's recvDataCell index. -/
def forwardSlot (s : Fin 4) : Nat :=
  (localRankOf s).val * 2 + (nodeOf s).val

/-- The start, length and exclusive end all fit signed int32. -/
def Span32 (start count : Nat) : Prop :=
  0 ≤ (start : Int) ∧ 0 ≤ (count : Int) ∧ (start : Int) + (count : Int) < 2^31

/-- Reading either word as signed int32 and adding them (including
the totals at fixed.py:280–285) preserves the mathematical values. -/
theorem span_words {start count : Nat} (span : Span32 start count) :
    0 ≤ (Int32.ofNat count).toInt ∧
    (Int32.ofNat count).toInt = (count : Int) ∧
    (Int32.ofNat start).toInt = (start : Int) ∧
    (Int32.ofNat start + Int32.ofNat count).toInt = ((start + count : Nat) : Int) := by
  unfold Span32 at span
  have count_eq := Int32.toInt_ofNat_of_lt (n := count) (by omega)
  refine ⟨by rw [count_eq]; omega,count_eq,Int32.toInt_ofNat_of_lt (by omega),?_⟩
  rw [← Int32.ofNat_add]
  exact Int32.toInt_ofNat_of_lt (by omega)

/-- Each arithmetic bound applies before the cast to int64. The forward
base is computed separately from the relative offset in that buffer. -/
structure TokenBounds (p : Params) : Prop where
  forwardBase : (2 + 1) * p.maxNumToken < 2^31
  send : ∀ s d, Span32 (p.sendOffset s d) (p.count s d)
  relay : ∀ s d, Span32 ((nodeOf s).val * p.maxNumToken + p.perNodeOffset s d) (p.count s d)
  forward : ∀ s d, Span32 (forwardSlot s * p.maxNumToken + p.perNodeOffset s d) (p.count s d)
  receive : ∀ s d, Span32 (p.recvOffset d s) (p.count s d)

/-- The source multiplies the slot number by the capacity and adds
the per-node offset in int32 before the int64 cast (L229/297/298/337). -/
theorem slot_words {slot cap off count : Nat} (h : Span32 (slot * cap + off) count) :
    (Int32.ofNat slot * Int32.ofNat cap).toInt = ((slot * cap : Nat) : Int) ∧
    (Int32.ofNat slot * Int32.ofNat cap + Int32.ofNat off).toInt =
      ((slot * cap + off : Nat) : Int) := by
  have exactStart := (span_words h).2.2.1
  rw [← Int32.ofNat_mul, ← Int32.ofNat_add]
  unfold Span32 at h
  exact ⟨Int32.toInt_ofNat_of_lt (by omega),exactStart⟩

/-- The absolute element interval [start, start + size) fits a slice
[lo, hi) of an allocation of total elements. -/
def Inside (lo hi total start size : Nat) : Prop :=
  lo ≤ start ∧ start + size ≤ hi ∧ hi ≤ total

theorem element_inside {lo hi total start size k : Nat} (fit : Inside lo hi total start size)
    (active : k < size) : lo ≤ start + k ∧ start + k < hi ∧ start + k < total := by
  unfold Inside at fit
  omega

/-- Physical slices in data_meta_buf (fixed.py:415–420). The first two
slots are the transfer buffer, slot 2 is send_data, and the final four
slots form fwd_buffer. The output has its own caller-supplied size. -/
structure Buffers (p : Params) (dm : Nat) (out : OutputSize) : Prop where
  send : ∀ s d, p.sendOffset s d + p.count s d ≤ p.maxNumToken
  perNode : ∀ s d, p.perNodeOffset s d + p.count s d ≤ p.maxNumToken
  input : ∀ s d, Inside (2 * (p.maxNumToken * p.H)) (3 * (p.maxNumToken * p.H)) dm
    ((2 * p.maxNumToken + p.sendOffset s d) * p.H) (p.count s d * p.H)
  transfer : ∀ s d, let n := (nodeOf s).val
    Inside (n * (p.maxNumToken * p.H)) ((n + 1) * (p.maxNumToken * p.H)) dm
      ((n * p.maxNumToken + p.perNodeOffset s d) * p.H) (p.count s d * p.H)
  forward : ∀ s d, let n := forwardSlot s
    Inside ((3 + n) * (p.maxNumToken * p.H)) ((3 + n + 1) * (p.maxNumToken * p.H)) dm
      (3 * (p.maxNumToken * p.H) + (n * p.maxNumToken + p.perNodeOffset s d) * p.H)
      (p.count s d * p.H)
  output : ∀ s d, (p.recvOffset d s + p.count s d) * p.H ≤ out d

private theorem prefix_bound (f : Fin 4 → Nat) (i : Fin 4) (cap : Nat) (fit : ∀ j, f j ≤ cap) :
    let acc := prefixSum (fun j => if h : j < 4 then f ⟨j,h⟩ else 0)
    acc i.val + f i ≤ acc 3 + f 3 ∧ acc 3 + f 3 ≤ 4 * cap := by
  let g := fun j => if h : j < 4 then f ⟨j,h⟩ else 0
  have next (j : Fin 4) : prefixSum g j.val + f j = prefixSum g (j.val + 1) := by
    rw [prefixSum]
    simp [g,j.isLt]
  change prefixSum g i.val + f i ≤ prefixSum g 3 + f 3 ∧ prefixSum g 3 + f 3 ≤ 4 * cap
  constructor
  · exact (next i).le.trans ((prefixSum_mono g (show i.val + 1 ≤ (3 : Fin 4).val + 1 from
      i.isLt)).trans (next 3).symm.le)
  · change 0 + f 0 + f 1 + f 2 + f 3 ≤ 4 * cap
    have := fit 0
    have := fit 1
    have := fit 2
    have := fit 3
    omega

private theorem slot_end {base cap off n slots : Nat}
    (index : base < slots) (fit : off + n ≤ cap) :
    base * cap + off + n ≤ slots * cap := by
  rw [Nat.add_assoc]
  exact (Nat.add_le_add_left fit _).trans (by
    rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right cap index)

private theorem slot_inside {cap off n dm : Nat} (base H : Nat)
    (index : base < 7) (fit : off + n ≤ cap) (alloc : 7 * (cap * H) ≤ dm) :
    Inside (base * (cap * H)) ((base + 1) * (cap * H)) dm
      ((base * cap + off) * H) (n * H) := by
  refine ⟨?_,?_,(Nat.mul_le_mul_right _ index).trans alloc⟩
  · rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right H (Nat.le_add_right _ _)
  · rw [← Nat.add_mul, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right H (slot_end (Nat.lt_succ_self _) fit)

variable {p : Params} {sm sb dm : Nat} {init : DistState}

private theorem slot_lt (s : Fin 4) : forwardSlot s < 4 := by
  unfold forwardSlot
  omega

/-- Both host contracts supply these hypotheses. There is no capacity
premise on the whole send or output table in this arithmetic lemma. -/
theorem token_bounds (relay : p.FitsRelay) (limit : max (2 + 1) 4 * p.maxNumToken ≤ 2^31 - 1) :
    TokenBounds p := by
  change 4 * p.maxNumToken ≤ 2^31 - 1 at limit
  have span {a b : Nat} (h : a + b ≤ 4 * p.maxNumToken) : Span32 a b := by
    unfold Span32
    omega
  refine ⟨by omega,?_,?_,?_,?_⟩
  · intro s d
    have h := prefix_bound (p.count s) d _ (p.count_le_maxNumToken relay s)
    exact span (h.1.trans h.2)
  · intro s d
    exact span (slot_end (by omega : (nodeOf s).val < 4) (p.perNodeOffset_add_le relay s d))
  · intro s d
    exact span (slot_end (slot_lt s) (p.perNodeOffset_add_le relay s d))
  · intro s d
    have h := prefix_bound (fun r => p.count r d) s _ (fun r => p.count_le_maxNumToken relay r d)
    exact span (h.1.trans h.2)

/-- Exactly the extra capacity checks needed for P11 at this geometry. -/
theorem buffers_iff (relay : p.FitsRelay) (alloc : 7 * (p.maxNumToken * p.H) ≤ dm)
    (out : OutputSize) : Buffers p dm out ↔ TotalsFit p out := by
  constructor
  · exact fun h => ⟨fun s => h.send s 3,fun d => h.output 3 d⟩
  rintro ⟨send,recv⟩
  have src (s d : Fin 4) : p.sendOffset s d + p.count s d ≤ p.maxNumToken :=
    (prefix_bound (p.count s) d _ (p.count_le_maxNumToken relay s)).1.trans (send s)
  refine ⟨src,p.perNodeOffset_add_le relay,?_,?_,?_,?_⟩
  · exact fun s d => slot_inside 2 p.H (by decide) (src s d) alloc
  · intro s d
    exact slot_inside (nodeOf s).val p.H (by omega) (p.perNodeOffset_add_le relay s d) alloc
  · intro s d
    have idx := slot_lt s
    have inside := slot_inside (3 + forwardSlot s) p.H (by omega)
      (p.perNodeOffset_add_le relay s d) alloc
    rw [Nat.add_mul 3 (forwardSlot s) p.maxNumToken,
      Nat.add_assoc (3 * p.maxNumToken), Nat.add_mul _ _ p.H,
      Nat.mul_assoc 3 p.maxNumToken] at inside
    exact inside
  · intro s d
    have h := prefix_bound (fun r => p.count r d) s _ (fun r => p.count_le_maxNumToken relay r d)
    exact (Nat.mul_le_mul_right p.H h.1).trans (recv d)

/-- Compare the actual metadata segment cells with the offsets used in
the range proof. The output words here are conditional on the received
counts, with no assumption on initial output contents. -/
structure Metadata (p : Params) (init : DistState) (build : Fin 4 → DistState → DistState) : Prop where
  split : ∀ s d, init.cell (inSplitsCell s d) = .of .nat (p.count s d)
  send : ∀ s d, (build s init).cell (inOffCell s d) = .of .nat (p.sendOffset s d)
  perNode : ∀ s d, (build s init).cell (perNodeOffCell s d) = .of .nat (p.perNodeOffset s d)
  receive : ∀ d (m : DistState), (∀ k, m.cell (exactRecvSplitsCell 0 d k) = .of .nat (p.count k d)) →
    ∀ s, (exactComputeOutMetaState 0 d m).cell (outSplitsCell d s) = .of .nat (p.count s d) ∧
      (exactComputeOutMetaState 0 d m).cell (outOffCell d s) = .of .nat (p.recvOffset d s)

/-- R1–R4 scan route, where scan 2 sets the sender offsets. -/
theorem scan_ranges (host : D3HostLaunch2x2 p sm sb dm) (valid : ValidInit p init)
    (out : OutputSize) :
    Metadata p init buildMetaState ∧ TokenBounds p ∧ (Buffers p dm out ↔ TotalsFit p out) :=
  ⟨⟨valid,fun s d => buildMetaState_inOff p s d init (valid s),
    fun s d => buildMetaState_perNodeOff p s d init (valid s),fun d m h s =>
      ⟨exactComputeOutMetaState_outSplits 0 p d s m h,exactComputeOutMetaState_outOff 0 p d s m h⟩⟩,
    token_bounds host.fitsRelay host.host.offsetsFitI32,
    buffers_iff host.fitsRelay host.host.dataMetaBound out⟩

/-- Caller route. The signed prefix premise is necessary here because
the model uses its static sendOffset even when the caller's words differ. -/
theorem caller_ranges (host : D3HostLaunch2x2Caller p sm sb dm) (valid : ValidInit p init)
    (given : CallerInOffsetsExclusivePrefix p init) (out : OutputSize) :
    Metadata p init callerBuildMetaState ∧ TokenBounds p ∧ (Buffers p dm out ↔ TotalsFit p out) := by
  refine ⟨⟨valid,?_,?_,fun d m h s =>
      ⟨exactComputeOutMetaState_outSplits 0 p d s m h,exactComputeOutMetaState_outOff 0 p d s m h⟩⟩,
    token_bounds host.fitsRelay host.offsetsFitI32,
    buffers_iff host.fitsRelay host.dataMetaBound out⟩
  · intro s d
    rw [callerBuildMetaState_cell]
    simpa [inOffCell] using given s d
  · intro s d
    refine (callerBuildMetaState_agreeOff s (σ₁ := init) (σ₂ := init) (fun _ _ => rfl)
      (perNodeOffCell s d) (not_inOffCells_of_region
        (by decide : ("per_node_offsets" : RegionName) ≠ "in_offsets"))).trans ?_
    exact buildMetaState_perNodeOff p s d init (valid s)

#axiomsClean span_words
/-- info: Trust assumptions used by span_words:
  none -/
#guard_msgs in
#print_trust_assumptions span_words

#axiomsClean slot_words
/-- info: Trust assumptions used by slot_words:
  none -/
#guard_msgs in
#print_trust_assumptions slot_words

#axiomsClean element_inside
/-- info: Trust assumptions used by element_inside:
  none -/
#guard_msgs in
#print_trust_assumptions element_inside

#axiomsClean prefix_bound
/-- info: Trust assumptions used by prefix_bound:
  none -/
#guard_msgs in
#print_trust_assumptions prefix_bound

#axiomsClean slot_end
/-- info: Trust assumptions used by slot_end:
  none -/
#guard_msgs in
#print_trust_assumptions slot_end

#axiomsClean slot_inside
/-- info: Trust assumptions used by slot_inside:
  none -/
#guard_msgs in
#print_trust_assumptions slot_inside

#axiomsClean slot_lt
/-- info: Trust assumptions used by slot_lt:
  none -/
#guard_msgs in
#print_trust_assumptions slot_lt

#axiomsClean token_bounds
/-- info: Trust assumptions used by token_bounds:
  none -/
#guard_msgs in
#print_trust_assumptions token_bounds

#axiomsClean buffers_iff
/-- info: Trust assumptions used by buffers_iff:
  none -/
#guard_msgs in
#print_trust_assumptions buffers_iff

#axiomsClean scan_ranges
/-- info: Trust assumptions used by scan_ranges:
  none -/
#guard_msgs in
#print_trust_assumptions scan_ranges

#axiomsClean caller_ranges
/-- info: Trust assumptions used by caller_ranges:
  none -/
#guard_msgs in
#print_trust_assumptions caller_ranges

end VeriTile.Bench.MoeAllToAllInterNode.SplitRange
