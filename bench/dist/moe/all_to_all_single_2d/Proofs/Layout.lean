import VeriTile.Dist.Exec
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Variable-length all-to-all layout, physical address geometry, NBI transfer
definitions, and footprint-sound local copy segments for MoE D1
(`all_to_all_single_2d.py` / `all_to_all_single_2d_fixed.py`, `#182`).

Relates the two-stage D1 data flow:
1. Slotted NBI puts (`all_to_all_single_2d_kernel`, `D1:43-72`): rank `s` puts
   `count s d` rows from `send_buf[sendOffset s d .. sendOffset s d + count s d)`
   to peer `d`'s `recv_buf[s * M .. s * M + count s d)`.
2. Compact local unpack (`cp_from_recv_buf` with `IS_INTRA_NODE = False`,
   `D1:95-112`): rank `d` copies each source slot `s`'s `count s d` rows from
   `recv_buf[s * M .. s * M + count s d)` to
   `output[recvOffset d s .. recvOffset d s + count s d)`.

Both layouts are proved `WellFormed` via signed S7 `AllToAllLayout.slotted_wellFormed`
and `AllToAllLayout.prefix_wellFormed`. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Dist VeriTile.Triton

/-! ## Cumulative prefix sums -/

/-- Exclusive prefix sum `∑_{k < n} f k`. Matches `D1:60-62` and `D1:99-101`
(`0` when `idx = 0`, `cumsum[idx - 1]` when `idx > 0`). -/
def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => prefixSum f n + f n

theorem prefixSum_zero (f : Nat → Nat) : prefixSum f 0 = 0 := rfl

theorem prefixSum_succ (f : Nat → Nat) (n : Nat) :
    prefixSum f (n + 1) = prefixSum f n + f n := rfl

theorem prefixSum_mono (f : Nat → Nat) : Monotone (prefixSum f) := by
  intro a b hab
  induction hab with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_add_right _ _)

theorem prefixSum_add_le {f : Nat → Nat} {a b : Nat} (hab : a < b) :
    prefixSum f a + f a ≤ prefixSum f b := by
  rw [← prefixSum_succ]
  exact prefixSum_mono f hab

/-! ## Parameters and S7 layouts -/

/-- Geometry and variable-length split matrix for one D1 all-to-all call.
`count s d` is the number of rows rank `s` sends to rank `d`
(`input_splits[s][d] = output_splits[d][s]`). -/
structure Params where
  W : Nat
  M : Nat
  H : Nat
  count : Fin W → Fin W → Nat

/-- Each per-peer chunk fits inside the symmetric receive slot capacity `MAX_M`. -/
def Params.FitsCapacity (p : Params) : Prop :=
  ∀ s d : Fin p.W, p.count s d ≤ p.M

/-- Exclusive row offset of rank `s`'s outgoing chunk for peer `d` in `send_buf`. -/
def Params.sendOffset (p : Params) (s d : Fin p.W) : Nat :=
  prefixSum (fun k => if h : k < p.W then p.count s ⟨k, h⟩ else 0) d.val

/-- Total rows sent by rank `s` across all peers. -/
def Params.totalSend (p : Params) (s : Fin p.W) : Nat :=
  prefixSum (fun k => if h : k < p.W then p.count s ⟨k, h⟩ else 0) p.W

/-- Exclusive row offset of source `s`'s unpacked chunk in rank `d`'s compact `output`. -/
def Params.recvOffset (p : Params) (d s : Fin p.W) : Nat :=
  prefixSum (fun k => if h : k < p.W then p.count ⟨k, h⟩ d else 0) s.val

/-- Total rows received by rank `d` across all sources. -/
def Params.totalRecv (p : Params) (d : Fin p.W) : Nat :=
  prefixSum (fun k => if h : k < p.W then p.count ⟨k, h⟩ d else 0) p.W

theorem Params.sendOffset_add_le_totalSend (p : Params) (s d : Fin p.W) :
    p.sendOffset s d + p.count s d ≤ p.totalSend s := by
  unfold sendOffset totalSend
  have h := prefixSum_add_le
    (f := fun k => if h : k < p.W then p.count s ⟨k, h⟩ else 0) d.isLt
  simpa [d.isLt] using h

theorem Params.recvOffset_add_le_totalRecv (p : Params) (d s : Fin p.W) :
    p.recvOffset d s + p.count s d ≤ p.totalRecv d := by
  unfold recvOffset totalRecv
  have h := prefixSum_add_le
    (f := fun k => if h : k < p.W then p.count ⟨k, h⟩ d else 0) s.isLt
  simpa [s.isLt] using h

/-- Signed S7 `AllToAllLayout` for the intermediate slotted `recv_buf`
(source `s` lands at row `s * MAX_M`). -/
def Params.slottedLayout (p : Params) : AllToAllLayout p.W where
  count := p.count
  sendOffset := p.sendOffset
  recvOffset := fun _ s => s.val * p.M

/-- Signed S7 `AllToAllLayout` for the final compact `output` tensor
(source `s` lands at row `recvOffset d s`). -/
def Params.compactLayout (p : Params) : AllToAllLayout p.W where
  count := p.count
  sendOffset := p.sendOffset
  recvOffset := p.recvOffset

theorem Params.slottedLayout_wellFormed (p : Params) (cap : p.FitsCapacity) :
    p.slottedLayout.WellFormed :=
  AllToAllLayout.slotted_wellFormed p.slottedLayout p.M (fun _ _ => rfl) cap

theorem Params.compactLayout_wellFormed (p : Params) :
    p.compactLayout.WellFormed := by
  let boundary : Fin p.W → Fin (p.W + 1) → Nat := fun d k =>
    prefixSum (fun i => if h : i < p.W then p.count ⟨i, h⟩ d else 0) k.val
  refine AllToAllLayout.prefix_wellFormed p.compactLayout boundary ?_ ?_ ?_
  · intro d a b hab
    exact prefixSum_mono _ (Fin.le_iff_val_le_val.mp hab)
  · intro d s
    rfl
  · intro s d
    change p.count s d ≤
      prefixSum (fun i => if h : i < p.W then p.count ⟨i, h⟩ d else 0) (s.val + 1) -
      prefixSum (fun i => if h : i < p.W then p.count ⟨i, h⟩ d else 0) s.val
    rw [prefixSum_succ, dif_pos s.isLt]
    exact Nat.le_of_eq (Nat.add_sub_cancel_left _ _).symm

/-! ## Agents, addresses, symmetric heap, and transfers -/

/-- The single per-rank stream agent (1-D CTA `[0]` on rank `r`). -/
def rankAgent {W : Nat} (r : Fin W) : Agent := .cta ⟨r.val, [0]⟩

theorem rankAgent_inj {W : Nat} {r₁ r₂ : Fin W} (h : rankAgent r₁ = rankAgent r₂) : r₁ = r₂ := by
  simp only [rankAgent, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

theorem rankAgent_rankOf {W : Nat} (r : Fin W) : (rankAgent r).rankOf = r.val := rfl

/-- Symmetric regions allocated by `AllToAllSingle2DContext.__init__` (`D1:129-131`).
Local PyTorch tensors (`output`, `output1`, `output2`, `input2`, split vectors) are non-symmetric. -/
def isSymm : RegionName → Bool
  | "send_buf" | "recv_buf" | "intra_node_sync_buf" => Bool.true
  | _ => Bool.false

def sendAddr {W : Nat} (r : Fin W) (idx : Nat) : Addr := ⟨.global r.val, "send_buf", idx⟩
def recvAddr {W : Nat} (r : Fin W) (idx : Nat) : Addr := ⟨.global r.val, "recv_buf", idx⟩
def regAddr {W : Nat} (r : Fin W) (reg : RegionName) (idx : Nat) : Addr := ⟨.global r.val, reg, idx⟩
def outAddr {W : Nat} (r : Fin W) (idx : Nat) : Addr := ⟨.global r.val, "output", idx⟩

/-- Source cell `(i, j)` of rank `s`'s chunk destined for rank `d` in `send_buf`. -/
def Params.sendCell (p : Params) (s d : Fin p.W) (k : Nat) : Addr :=
  sendAddr s (p.sendOffset s d * p.H + k)

/-- Destination cell `(i, j)` of rank `s`'s chunk in rank `d`'s slotted `recv_buf`. -/
def Params.recvCell (p : Params) (s d : Fin p.W) (k : Nat) : Addr :=
  recvAddr d (s.val * p.M * p.H + k)

/-- Non-blocking `putmem_nbi_block` transfer issued by `rankAgent s` to target rank `d`
(`D1:67-72`), bound to `s`'s M1 delivery counter. -/
def Params.putTransfer (p : Params) (s d : Fin p.W) : Transfer :=
  let keys := List.range (p.count s d * p.H)
  ⟨keys.map (p.sendCell s d), keys.map (p.recvCell s d), Bool.true,
   some ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩⟩

theorem Params.putTransfer_lengths (p : Params) (s d : Fin p.W) :
    (p.putTransfer s d).src.length = (p.putTransfer s d).dst.length := by
  simp [putTransfer]

theorem Params.putTransfer_accessible (p : Params) (s d : Fin p.W) :
    (Event.complete (p.putTransfer s d)).AccessibleBy isSymm (rankAgent s) := by
  intro k q m hmem
  simp only [Event.accesses, putTransfer, List.mem_append, List.mem_map, List.mem_range] at hmem
  rcases hmem with (⟨_, ⟨idx, _, rfl⟩, hq⟩ | hsrc) | hbump
  · cases hq
    simp [AccessibleAt, Accessible, isSymm, recvCell, recvAddr, rankAgent]
  · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
    rcases hsrc with ⟨_, ⟨idx, _, rfl⟩, hq⟩
    cases hq
    simp [AccessibleAt, Accessible, isSymm, sendCell, sendAddr, rankAgent]
  · simp [Bump.accesses] at hbump

/-- Distinct senders write disjoint `recv_buf` cells on every destination rank `d`. -/
theorem Params.recvCell_disjoint (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    {s₁ s₂ d₁ d₂ : Fin p.W} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : p.recvCell s₁ d₁ k₁ = p.recvCell s₂ d₂ k₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  have hd : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
  subst hd
  have hoff := congrArg Addr.offset heq
  dsimp only [recvCell, recvAddr] at hoff
  have hdiv : (s₁.val * p.M * p.H + k₁) / p.H = (s₂.val * p.M * p.H + k₂) / p.H :=
    congrArg (fun x => x / p.H) hoff
  rw [Nat.mul_comm (s₁.val * p.M) p.H, Nat.mul_comm (s₂.val * p.M) p.H,
      Nat.mul_add_div width, Nat.mul_add_div width] at hdiv
  have hq₁ : k₁ / p.H < p.count s₁ d₁ := (Nat.div_lt_iff_lt_mul width).mpr hk₁
  have hq₂ : k₂ / p.H < p.count s₂ d₁ := (Nat.div_lt_iff_lt_mul width).mpr hk₂
  have hrec₁ : p.slottedLayout.Receives d₁ s₁ (s₁.val * p.M + k₁ / p.H) :=
    ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hq₁ _⟩
  have hrec₂ : p.slottedLayout.Receives d₁ s₂ (s₁.val * p.M + k₁ / p.H) := by
    rw [hdiv]; exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hq₂ _⟩
  have hs : s₁ = s₂ := p.slottedLayout_wellFormed cap d₁ s₁ s₂ _ hrec₁ hrec₂
  subst hs
  exact ⟨rfl, rfl, Nat.add_left_cancel hoff⟩

theorem Params.putTransfer_dst_disjoint (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin p.W} (hne : (s₁, d₁) ≠ (s₂, d₂)) {q : Addr}
    (h₁ : q ∈ (p.putTransfer s₁ d₁).dst) (h₂ : q ∈ (p.putTransfer s₂ d₂).dst) : False := by
  simp only [putTransfer, List.mem_map, List.mem_range] at h₁ h₂
  obtain ⟨k₁, hk₁, rfl⟩ := h₁
  obtain ⟨k₂, hk₂, heq⟩ := h₂
  obtain ⟨rfl, rfl, _⟩ := p.recvCell_disjoint cap width hk₁ hk₂ heq.symm
  exact hne rfl

theorem Params.putTransfer_src_ne_dst (p : Params) {s₁ d₁ s₂ d₂ : Fin p.W} {q : Addr}
    (h₁ : q ∈ (p.putTransfer s₁ d₁).src) (h₂ : q ∈ (p.putTransfer s₂ d₂).dst) : False := by
  simp only [putTransfer, List.mem_map, List.mem_range] at h₁ h₂
  obtain ⟨_, _, rfl⟩ := h₁
  obtain ⟨_, _, heq⟩ := h₂
  have hreg := congrArg Addr.region heq
  simp [sendCell, recvCell, sendAddr, recvAddr] at hreg

/-! ## S7 real-valued BF16 tensor observation -/

/-- Observe rank `r`'s 2-D BF16 tensor `(row, col)` in region `reg` as a signed S7
`RankTensor W (Nat × Fin H)` (dtype-erased real projection, matching `T04.Delivered.tensor`). -/
noncomputable def tensor {W H : Nat} (σ : DistState) (reg : RegionName) :
    RankTensor W (Nat × Fin H) :=
  fun r pos => ((σ.cell ⟨.global r.val, reg, pos.1 * H + pos.2.val⟩).readAs .bf16).join.getD 0

/-! ## Local unpack (`cp_from_recv_buf`, `IS_INTRA_NODE = False`) and host send staging -/

/-- Computable inverse lookup into rank `d`'s compact receive layout: given a compact
output row `row`, returns the unique `(s, i)` with `i < count s d` and
`row = recvOffset d s + i`, or `none` if `row` is uncovered. -/
def Params.findRecvSource (p : Params) (d : Fin p.W) (row : Nat) : Option (Fin p.W × Nat) :=
  (List.finRange p.W).findSome? fun s =>
    if p.recvOffset d s ≤ row ∧ row < p.recvOffset d s + p.count s d then
      some (s, row - p.recvOffset d s)
    else none

theorem Params.findRecvSource_eq_some_iff (p : Params) (d : Fin p.W) (row : Nat)
    (s : Fin p.W) (i : Nat) :
    p.findRecvSource d row = some (s, i) ↔ i < p.count s d ∧ row = p.recvOffset d s + i := by
  constructor
  · intro h
    obtain ⟨s', _, hs'⟩ := List.exists_of_findSome?_eq_some h
    split_ifs at hs' with hrec
    · simp only [Option.some.injEq, Prod.mk.injEq] at hs'
      obtain ⟨rfl, rfl⟩ := hs'
      exact ⟨by omega, by omega⟩
  · rintro ⟨hi, rfl⟩
    have hrec : p.compactLayout.Receives d s (p.recvOffset d s + i) :=
      ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hi _⟩
    cases hf : p.findRecvSource d (p.recvOffset d s + i) with
    | none =>
      have hnone := List.findSome?_eq_none_iff.mp hf s (List.mem_finRange s)
      have hcond : p.recvOffset d s ≤ p.recvOffset d s + i ∧
          p.recvOffset d s + i < p.recvOffset d s + p.count s d := hrec
      simp [hcond] at hnone
    | some pair =>
      obtain ⟨s', _, hs'⟩ := List.exists_of_findSome?_eq_some hf
      split_ifs at hs' with hrec'
      · cases hs'
        have hsEq : s' = s := p.compactLayout_wellFormed d s' s _ hrec' hrec
        subst hsEq
        simp

theorem Params.findRecvSource_eq_none_iff (p : Params) (d : Fin p.W) (row : Nat) :
    p.findRecvSource d row = none ↔
      ∀ s : Fin p.W, ∀ i < p.count s d, row ≠ p.recvOffset d s + i := by
  constructor
  · intro h s i hi heq
    have hs := (p.findRecvSource_eq_some_iff d row s i).mpr ⟨hi, heq⟩
    rw [h] at hs; cases hs
  · intro h
    cases hf : p.findRecvSource d row with
    | none => rfl
    | some pair =>
      obtain ⟨hi, heq⟩ := (p.findRecvSource_eq_some_iff d row pair.1 pair.2).mp hf
      exact absurd heq (h pair.1 pair.2 hi)

/-- A plain region name decodes to the executing CTA's home global space. -/
def PlainRegion (reg : RegionName) : Prop :=
  ∀ r off, ViewName.address (.cta ⟨r, [0]⟩) reg off = ⟨.global r, reg, off⟩

theorem PlainRegion.addr {W : Nat} (r : Fin W) {reg : RegionName} (hp : PlainRegion reg) (off : Nat) :
    ViewName.address (rankAgent r) reg off = ⟨.global r.val, reg, off⟩ :=
  hp r.val off

theorem plainRegion_output : PlainRegion "output" := fun _ _ => rfl
theorem plainRegion_output1 : PlainRegion "output1" := fun _ _ => rfl
theorem plainRegion_output2 : PlainRegion "output2" := fun _ _ => rfl
theorem plainRegion_recv_buf : PlainRegion "recv_buf" := fun _ _ => rfl
theorem plainRegion_send_buf : PlainRegion "send_buf" := fun _ _ => rfl
theorem plainRegion_input2 : PlainRegion "input2" := fun _ _ => rfl

private theorem visible_global_self {W : Nat} (r : Fin W) {reg : RegionName}
    (hp : PlainRegion reg) (off : Nat) :
    ViewName.Visible (rankAgent r) ⟨.global r.val, reg, off⟩ := by
  rw [← hp.addr r off]
  exact ViewName.visible_address (rankAgent r) reg off

private theorem name_eq_plain_iff {W : Nat} (r : Fin W) {reg : RegionName} (hp : PlainRegion reg)
    (q : Addr) (hvis : ViewName.Visible (rankAgent r) q) :
    ViewName.name (rankAgent r) q hvis = reg ↔ q.space = .global r.val ∧ q.region = reg := by
  constructor
  · intro hn
    have h1 := ViewName.address_name (rankAgent r) q hvis
    rw [hn, hp.addr r q.offset] at h1
    exact ⟨congrArg Addr.space h1.symm, congrArg Addr.region h1.symm⟩
  · rintro ⟨hsp, hreg⟩
    cases q with | mk sp rn off =>
    dsimp only at hsp hreg
    subst hsp; cases hreg
    have hEq : (⟨.global r.val, reg, off⟩ : Addr) = ViewName.address (rankAgent r) reg off :=
      (hp.addr r off).symm
    have hna := ViewName.name_address (rankAgent r) reg off (ViewName.visible_address (rankAgent r) reg off)
    have hdep : ∀ (q' : Addr) (hv' : ViewName.Visible (rankAgent r) q'),
        q' = ViewName.address (rankAgent r) reg off → ViewName.name (rankAgent r) q' hv' = reg := by
      intro q' hv' heq; subst heq; exact hna
    exact hdep _ hvis hEq

private theorem write_cell_plain {W : Nat} (σ : DistState) (r : Fin W)
    {dstReg : RegionName} (hdst : PlainRegion dstReg) (f : Nat → MemCell) (q : Addr) :
    (σ.setView (rankAgent r) { σ.view (rankAgent r) with
        mem := fun reg off => if reg = dstReg then f off else (σ.view (rankAgent r)).mem reg off }).cell q =
      if q.space = .global r.val ∧ q.region = dstReg then f q.offset else σ.cell q := by
  change (σ.setSubView (rankAgent r) _).cell q = _
  by_cases hvis : ViewName.Visible (rankAgent r) q
  · rw [DistState.cell_setSubView_of_visible σ rfl _ q hvis]
    dsimp only
    by_cases hcond : q.space = .global r.val ∧ q.region = dstReg
    · rw [if_pos ((name_eq_plain_iff r hdst q hvis).mpr hcond), if_pos hcond]
    · rw [if_neg (mt (name_eq_plain_iff r hdst q hvis).mp hcond), if_neg hcond]
      exact DistState.subView_mem_visible σ rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (rankAgent r) _ q hvis]
    have hnot : ¬ (q.space = .global r.val ∧ q.region = dstReg) := by
      rintro ⟨hsp, hreg⟩
      apply hvis
      cases q; dsimp only at hsp hreg; subst hsp; subst hreg
      exact visible_global_self r hdst _
    simp [hnot]

private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

private theorem setView_mem_sameLocal_self {W : Nat} (σ : DistState) (r : Fin W)
    (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (rankAgent r) σ
      (σ.setView (rankAgent r) { σ.view (rankAgent r) with mem := m }) := by
  let b : BlockState := { σ.view (rankAgent r) with mem := m }
  change { σ.subView (rankAgent r) with mem := ((σ.setSubView (rankAgent r) b).subView (rankAgent r)).mem } =
    (σ.setSubView (rankAgent r) b).subView (rankAgent r)
  rw [DistState.subView_setSubView σ (a := rankAgent r) (c := ⟨r.val, [0]⟩) rfl b]
  have hpids : (σ.subView (rankAgent r)).pids = DistState.programIds [0] :=
    DistState.subView_pids σ (a := rankAgent r) (c := ⟨r.val, [0]⟩) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem setView_mem_sameLocal_other {W : Nat} (σ : DistState) (r : Fin W)
    (m : RegionName → Nat → MemCell) (a : Agent) (hne : a ≠ rankAgent r) :
    DistState.SameLocal a σ
      (σ.setView (rankAgent r) { σ.view (rankAgent r) with mem := m }) := by
  let b : BlockState := { σ.view (rankAgent r) with mem := m }
  have hctx : (σ.setSubView (rankAgent r) b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := rankAgent r) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c =>
    change { σ.subView (.cta c) with mem := ((σ.setSubView (rankAgent r) b).subView (.cta c)).mem } =
      (σ.setSubView (rankAgent r) b).subView (.cta c)
    have hp1 := DistState.subView_pids σ (a := .cta c) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (rankAgent r) b) (a := .cta c) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c g =>
    change { σ.subView (.group c g) with mem := ((σ.setSubView (rankAgent r) b).subView (.group c g)).mem } =
      (σ.setSubView (rankAgent r) b).subView (.group c g)
    have hp1 := DistState.subView_pids σ (a := .group c g) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (rankAgent r) b) (a := .group c g) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c g t =>
    change { σ.subView (.thread c g t) with mem := ((σ.setSubView (rankAgent r) b).subView (.thread c g t)).mem } =
      (σ.setSubView (rankAgent r) b).subView (.thread c g t)
    have hp1 := DistState.subView_pids σ (a := .thread c g t) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (rankAgent r) b) (a := .thread c g t) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

/-- Local unpack segment for `cp_from_recv_buf` (`IS_INTRA_NODE = False`) on rank `d`,
copying all `W` source slots from `recv_buf` into compact `outReg`. -/
noncomputable def Params.copyAllState (p : Params) (d : Fin p.W) (outReg : RegionName)
    (σ : DistState) : DistState :=
  σ.setView (rankAgent d) { σ.view (rankAgent d) with
    mem := fun reg off =>
      if reg = outReg then
        if p.H = 0 then (σ.view (rankAgent d)).mem outReg off
        else
          match p.findRecvSource d (off / p.H) with
          | some (s, i) =>
            (σ.view (rankAgent d)).mem "recv_buf" ((s.val * p.M + i) * p.H + off % p.H)
          | none => (σ.view (rankAgent d)).mem outReg off
      else (σ.view (rankAgent d)).mem reg off }

def Params.copyAllReads (p : Params) (d : Fin p.W) : Set Addr :=
  { q | ∃ s : Fin p.W, ∃ i < p.count s d, ∃ j < p.H,
      q = recvAddr d ((s.val * p.M + i) * p.H + j) }

def Params.copyAllWrites (p : Params) (d : Fin p.W) (outReg : RegionName) : Set Addr :=
  { q | ∃ s : Fin p.W, ∃ i < p.count s d, ∃ j < p.H,
      q = regAddr d outReg ((p.recvOffset d s + i) * p.H + j) }

noncomputable def Params.copyAllSeg (p : Params) (d : Fin p.W) (outReg : RegionName) : Segment where
  agent := rankAgent d
  run σ := some (p.copyAllState d outReg σ)
  reads _ := p.copyAllReads d
  writes _ := p.copyAllWrites d outReg

theorem Params.copyAllState_cell_hit (p : Params) (width : 0 < p.H) (d : Fin p.W)
    {outReg : RegionName} (hout : PlainRegion outReg) (σ : DistState)
    (s : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Nat) (hj : j < p.H) :
    (p.copyAllState d outReg σ).cell (regAddr d outReg ((p.recvOffset d s + i) * p.H + j)) =
      σ.cell (recvAddr d ((s.val * p.M + i) * p.H + j)) := by
  unfold copyAllState
  rw [write_cell_plain σ d hout]
  have hne0 : p.H ≠ 0 := Nat.ne_of_gt width
  have hdiv : ((p.recvOffset d s + i) * p.H + j) / p.H = p.recvOffset d s + i := by
    rw [Nat.mul_comm _ p.H, Nat.mul_add_div width, Nat.div_eq_of_lt hj, Nat.add_zero]
  have hmod : ((p.recvOffset d s + i) * p.H + j) % p.H = j := by
    rw [Nat.mul_comm _ p.H, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  have hfind : p.findRecvSource d (p.recvOffset d s + i) = some (s, i) :=
    (p.findRecvSource_eq_some_iff d _ s i).mpr ⟨hi, rfl⟩
  simp only [regAddr, true_and, ↓reduceIte, hne0, hdiv, hmod, hfind]
  change σ.cell (ViewName.address (rankAgent d) "recv_buf" ((s.val * p.M + i) * p.H + j)) = _
  rw [plainRegion_recv_buf.addr d]
  rfl

theorem Params.copyAllState_cell_frame (p : Params) (width : 0 < p.H) (d : Fin p.W)
    {outReg : RegionName} (hout : PlainRegion outReg) (σ : DistState)
    {q : Addr} (hq : q ∉ p.copyAllWrites d outReg) :
    (p.copyAllState d outReg σ).cell q = σ.cell q := by
  unfold copyAllState
  rw [write_cell_plain σ d hout]
  split_ifs with hcond h0
  · change σ.cell (ViewName.address (rankAgent d) outReg q.offset) = σ.cell q
    rw [hout.addr d]; cases q; simp_all
  · have hnone : p.findRecvSource d (q.offset / p.H) = none := by
      rw [p.findRecvSource_eq_none_iff]
      intro s i hi heq
      apply hq
      refine ⟨s, i, hi, q.offset % p.H, Nat.mod_lt _ width, ?_⟩
      cases q with | mk sp reg off =>
      dsimp only [regAddr] at hcond heq ⊢
      obtain ⟨rfl, rfl⟩ := hcond
      congr 1
      have hdm := Nat.div_add_mod off p.H
      rw [heq, Nat.mul_comm] at hdm
      exact hdm.symm
    rw [hnone]
    change σ.cell (ViewName.address (rankAgent d) outReg q.offset) = σ.cell q
    rw [hout.addr d]; cases q; simp_all
  · rfl

theorem Params.copyAllSeg_footprintSound (p : Params) (width : 0 < p.H) (d : Fin p.W)
    {outReg : RegionName} (hout : PlainRegion outReg) :
    (p.copyAllSeg d outReg).FootprintSound where
  frame σ σ' hrun q hq := by
    cases hrun
    exact p.copyAllState_cell_frame width d hout σ hq
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    have hne : a ≠ rankAgent d := by
      intro heq; subst heq; exact hna (show (rankAgent d).within (rankAgent d) from rfl)
    exact setView_mem_sameLocal_other σ d _ a hne
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨p.copyAllState d outReg σ₂, rfl, ?_, ?_⟩
    · intro q hq
      obtain ⟨s, i, hi, j, hj, rfl⟩ := hq
      rw [p.copyAllState_cell_hit width d hout σ₁ s i hi j hj,
          p.copyAllState_cell_hit width d hout σ₂ s i hi j hj]
      exact hag _ ⟨s, i, hi, j, hj, rfl⟩
    · have h1 := setView_mem_sameLocal_self σ₁ d
        (fun reg off => if reg = outReg then
          if p.H = 0 then (σ₁.view (rankAgent d)).mem outReg off
          else match p.findRecvSource d (off / p.H) with
            | some (s, i) => (σ₁.view (rankAgent d)).mem "recv_buf" ((s.val * p.M + i) * p.H + off % p.H)
            | none => (σ₁.view (rankAgent d)).mem outReg off
          else (σ₁.view (rankAgent d)).mem reg off)
      have h2 := setView_mem_sameLocal_self σ₂ d
        (fun reg off => if reg = outReg then
          if p.H = 0 then (σ₂.view (rankAgent d)).mem outReg off
          else match p.findRecvSource d (off / p.H) with
            | some (s, i) => (σ₂.view (rankAgent d)).mem "recv_buf" ((s.val * p.M + i) * p.H + off % p.H)
            | none => (σ₂.view (rankAgent d)).mem outReg off
          else (σ₂.view (rankAgent d)).mem reg off)
      unfold DistState.SameLocal at h1 h2 hloc ⊢
      have h1' := congrArg (fun b => { b with mem := ((p.copyAllState d outReg σ₂).view (rankAgent d)).mem }) h1
      have hloc' := congrArg (fun b => { b with mem := ((p.copyAllState d outReg σ₂).view (rankAgent d)).mem }) hloc
      dsimp only at h1' hloc'
      exact h1'.symm.trans (hloc'.trans h2)

/-- Host staging segment for `ctx.send_buf[:total_rows].data.copy_(input_tensor)` (`D1:177`)
on rank `s`, copying `totalSend s * H` cells from `inReg` to `"send_buf"`. -/
noncomputable def Params.stageSendState (p : Params) (s : Fin p.W) (inReg : RegionName)
    (σ : DistState) : DistState :=
  σ.setView (rankAgent s) { σ.view (rankAgent s) with
    mem := fun reg off =>
      if reg = "send_buf" then
        if off < p.totalSend s * p.H then (σ.view (rankAgent s)).mem inReg off
        else (σ.view (rankAgent s)).mem "send_buf" off
      else (σ.view (rankAgent s)).mem reg off }

def Params.stageSendReads (p : Params) (s : Fin p.W) (inReg : RegionName) : Set Addr :=
  { q | ∃ off < p.totalSend s * p.H, q = regAddr s inReg off }

def Params.stageSendWrites (p : Params) (s : Fin p.W) : Set Addr :=
  { q | ∃ off < p.totalSend s * p.H, q = sendAddr s off }

noncomputable def Params.stageSendSeg (p : Params) (s : Fin p.W) (inReg : RegionName) : Segment where
  agent := rankAgent s
  run σ := some (p.stageSendState s inReg σ)
  reads _ := p.stageSendReads s inReg
  writes _ := p.stageSendWrites s

theorem Params.stageSendState_cell_hit (p : Params) (s : Fin p.W)
    {inReg : RegionName} (hin : PlainRegion inReg) (σ : DistState)
    {off : Nat} (hoff : off < p.totalSend s * p.H) :
    (p.stageSendState s inReg σ).cell (sendAddr s off) = σ.cell (regAddr s inReg off) := by
  unfold stageSendState
  rw [write_cell_plain σ s plainRegion_send_buf]
  simp only [sendAddr, true_and, ↓reduceIte, hoff]
  change σ.cell (ViewName.address (rankAgent s) inReg off) = _
  rw [hin.addr s]
  rfl

theorem Params.stageSendState_cell_frame (p : Params) (s : Fin p.W)
    (inReg : RegionName) (σ : DistState)
    {q : Addr} (hq : q ∉ p.stageSendWrites s) :
    (p.stageSendState s inReg σ).cell q = σ.cell q := by
  unfold stageSendState
  rw [write_cell_plain σ s plainRegion_send_buf]
  split_ifs with hcond hlt
  · exfalso; apply hq
    refine ⟨q.offset, hlt, ?_⟩
    cases q; dsimp only [sendAddr] at hcond ⊢; obtain ⟨rfl, rfl⟩ := hcond; rfl
  · change σ.cell (ViewName.address (rankAgent s) "send_buf" q.offset) = σ.cell q
    rw [plainRegion_send_buf.addr s]; cases q; simp_all
  · rfl

theorem Params.stageSendSeg_footprintSound (p : Params) (s : Fin p.W)
    {inReg : RegionName} (hin : PlainRegion inReg) :
    (p.stageSendSeg s inReg).FootprintSound where
  frame σ σ' hrun q hq := by
    cases hrun
    exact p.stageSendState_cell_frame s inReg σ hq
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    have hne : a ≠ rankAgent s := by
      intro heq; subst heq; exact hna (show (rankAgent s).within (rankAgent s) from rfl)
    exact setView_mem_sameLocal_other σ s _ a hne
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨p.stageSendState s inReg σ₂, rfl, ?_, ?_⟩
    · intro q hq
      obtain ⟨off, hoff, rfl⟩ := hq
      rw [p.stageSendState_cell_hit s hin σ₁ hoff, p.stageSendState_cell_hit s hin σ₂ hoff]
      exact hag _ ⟨off, hoff, rfl⟩
    · have h1 := setView_mem_sameLocal_self σ₁ s
        (fun reg off => if reg = "send_buf" then
          if off < p.totalSend s * p.H then (σ₁.view (rankAgent s)).mem inReg off
          else (σ₁.view (rankAgent s)).mem "send_buf" off
          else (σ₁.view (rankAgent s)).mem reg off)
      have h2 := setView_mem_sameLocal_self σ₂ s
        (fun reg off => if reg = "send_buf" then
          if off < p.totalSend s * p.H then (σ₂.view (rankAgent s)).mem inReg off
          else (σ₂.view (rankAgent s)).mem "send_buf" off
          else (σ₂.view (rankAgent s)).mem reg off)
      unfold DistState.SameLocal at h1 h2 hloc ⊢
      have h1' := congrArg (fun b => { b with mem := ((p.stageSendState s inReg σ₂).view (rankAgent s)).mem }) h1
      have hloc' := congrArg (fun b => { b with mem := ((p.stageSendState s inReg σ₂).view (rankAgent s)).mem }) hloc
      dsimp only at h1' hloc'
      exact h1'.symm.trans (hloc'.trans h2)

/-- Idle segment on `a` (reads and writes nothing, preserves state). -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ σ' h := by
    cases h
    refine ⟨⟨σ.view a, ?_⟩, fun b _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (DistState.setBlock_block σ c.rank c.pid).symm
    | group c g =>
      change σ = σ.setSubView (.group c g) (σ.subView (.group c g))
      exact (DistState.setSubView_subView σ (.group c g)).symm
    | thread c g t =>
      change σ = σ.setSubView (.thread c g t) (σ.subView (.thread c g t))
      exact (DistState.setSubView_subView σ (.thread c g t)).symm
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' h => by cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩

#axiomsClean Params.slottedLayout_wellFormed
#axiomsClean Params.compactLayout_wellFormed
#axiomsClean Params.putTransfer_accessible
#axiomsClean Params.recvCell_disjoint
#axiomsClean Params.copyAllSeg_footprintSound
#axiomsClean Params.stageSendSeg_footprintSound
#axiomsClean idleSeg_footprintSound
#print_trust_assumptions Params.slottedLayout_wellFormed
#print_trust_assumptions Params.compactLayout_wellFormed
#print_trust_assumptions Params.copyAllSeg_footprintSound

end VeriTile.Bench.MoeAllToAllSingle2D.Layout
