import VeriTile.Dist.Spec.AllToAll
import Mathlib.Data.List.Nodup
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Data-level two-hop routing of MoE D3 (`all_to_all_v_2d_inter_node_kernel`, #185).

This module checks the address arithmetic of the inter-node all-to-all, independent of
synchronization. It does not depend on D2 (#184) or on the `quiet` mapping row (#1411).

* **Push** (`D3:203-221`): rank `s` puts its `count s d e` rows for expert `e` of rank `d`
  from `input[in_offsets(s; d, e) ..]` to the relay `relay s d = local s + node d * lws`
  (`tgt_relay`, `D3:206`), at row `node s * max_num_token + per_node_offsets(s; d, e)` of
  the relay's `transfer_buffer` (`D3:216-217`).
* **Pull** (`D3:280-304`): rank `d` reads `out_splits(d; s, e)` rows from the relay
  `local s + node d * lws` (`tgt_transfer_rank`, `D3:285`), at row
  `node s * max_num_token + recv_offsets(d; s, e)`, into
  `output[out_source_offset(d; s, e) ..]` (`D3:299-304`).

Each phase is a set of block copies applied in **any** order: a duplicate-free
enumeration of all keys stands for any completion order of the NBI puts and of the
blocking gets. The headline `twoHop_allToAllV` proves, for every expert `e`, the signed S7
`AllToAllV` relation from `input` to `output`, under explicit premises:
relay regions fit (`RegionFits`), per-node segments are packed (`NodePacked`), output
segments are packed (`OutPacked`), and the reader's received metadata equals the
sender's tables (`OffsetsAgree`, `CountsAgree`). `prefix_premises` discharges all of them
for exclusive prefix-sum tables (`MAJOR_ALIGN = 1`) given the per-node capacity bound.
`reader_offset_off_by_one_fails` is the K-M.5 negative: an off-by-one `recv_offsets`
entry gives a wrong output on a concrete 2-node, 2-rank-per-node launch.

**Phase separation is assumed, not derived.** `run` applies every push before any pull. The
original source does not establish this order: the push has no completion edge before the
signal (`D3:203-231`), the remote-source wait is a plain `ld_acquire` (`D3:291`), and the
same-node path does not wait at all. These results therefore describe the data path that the
repaired protocol (#185 parts P4/P5) must deliver. They are not evidence that the original
kernel is correct.

**Loop coverage is assumed, not derived.** The `Nodup` and completeness hypotheses on `push`
and `pull` stand for the CTA loops issuing each `(s, d, e)` exactly once; the push loop
`range(pid - 1, splits_per_node, num_pid - 1)` needs at least 2 CTAs (REPORT inference).

**Not claimed here:** any event-level property (ordering, completion, data-race freedom),
the metadata exchange itself (premises `OffsetsAgree`/`CountsAgree`), the numeric result
of the scan helper (the prefix-sum tables are a model of `single_block_prefix_sum_kernel_scan_scan`,
whose shuffle values are unspecified under W3/M7), `MAJOR_ALIGN > 1`, and any source-level
connection. Rows are dtype-erased real values (signed S7 `RankTensor`). -/

namespace VeriTile.Bench.MoeAllToAllInterNode.Routing
open VeriTile.Dist

/-! ## Block copies in any completion order -/

/-- One block copy: row `row + i` of rank `dst` receives `val i`, for `i < len`. -/
structure Seg (R ι : Type) where
  dst : R
  row : Nat
  len : Nat
  val : Nat → ι → ℝ

variable {R ι K : Type} [DecidableEq R]

/-- Apply one block copy to a buffer family. -/
def Seg.write (a : Seg R ι) (b : R → Nat × ι → ℝ) : R → Nat × ι → ℝ :=
  fun r q => if r = a.dst ∧ a.row ≤ q.1 ∧ q.1 < a.row + a.len then a.val (q.1 - a.row) q.2
    else b r q

/-- Apply block copies in list order. -/
def applyAll : List (Seg R ι) → (R → Nat × ι → ℝ) → R → Nat × ι → ℝ
  | [], b => b
  | a :: t, b => applyAll t (a.write b)

/-- Two copies write disjoint cells. -/
def Seg.Disjoint (a c : Seg R ι) : Prop :=
  a.dst ≠ c.dst ∨ a.row + a.len ≤ c.row ∨ c.row + c.len ≤ a.row

theorem applyAll_outside (segs : List (Seg R ι)) (b : R → Nat × ι → ℝ) (r : R) (q : Nat) (j : ι)
    (h : ∀ a ∈ segs, ¬ (r = a.dst ∧ a.row ≤ q ∧ q < a.row + a.len)) :
    applyAll segs b r (q, j) = b r (q, j) := by
  induction segs generalizing b with
  | nil => rfl
  | cons a t ih =>
    show applyAll t (a.write b) r (q, j) = b r (q, j)
    rw [ih (a.write b) (fun c hc => h c (List.mem_cons_of_mem _ hc))]
    exact if_neg (h a List.mem_cons_self)

theorem applyAll_inside {segs : List (Seg R ι)} (hp : segs.Pairwise Seg.Disjoint)
    {a : Seg R ι} (ha : a ∈ segs) {i : Nat} (hi : i < a.len) (b : R → Nat × ι → ℝ) (j : ι) :
    applyAll segs b a.dst (a.row + i, j) = a.val i j := by
  induction segs generalizing b with
  | nil => cases ha
  | cons c t ih =>
    rw [List.pairwise_cons] at hp
    show applyAll t (c.write b) a.dst (a.row + i, j) = a.val i j
    by_cases hat : a ∈ t
    · exact ih hp.2 hat _
    · have hac : a = c := by
        rcases List.mem_cons.mp ha with h | h
        · exact h
        · exact absurd h hat
      subst hac
      rw [applyAll_outside]
      · simp [Seg.write, hi]
      · intro x hx hcov
        rcases hp.1 x hx with h | h | h
        · exact h hcov.1
        · omega
        · omega

/-- Any duplicate-free enumeration of all keys (any completion order) lands every copy,
provided distinct keys write disjoint cells. -/
theorem applyAll_map_inside {seg : K → Seg R ι}
    (hd : ∀ k₁ k₂, k₁ ≠ k₂ → (seg k₁).Disjoint (seg k₂))
    {ks : List K} (hnd : ks.Nodup) (hall : ∀ k, k ∈ ks) (k : K) {i : Nat} (hi : i < (seg k).len)
    (b : R → Nat × ι → ℝ) (j : ι) :
    applyAll (ks.map seg) b (seg k).dst ((seg k).row + i, j) = (seg k).val i j :=
  applyAll_inside (List.pairwise_map.mpr (hnd.pairwise_of_forall_ne fun a _ c _ h => hd a c h))
    (List.mem_map.mpr ⟨k, hall k, rfl⟩) hi b j

/-! ## Rank geometry and the kernel's tables -/

/-- Launch geometry and the per-rank split/offset tables, indexed by rank numbers. -/
structure Params where
  nnodes : Nat
  /-- `local_world_size` -/
  lws : Nat
  /-- `num_expert_per_rank` -/
  E : Nat
  /-- `max_num_token`: rows per source-node region of a relay's `transfer_buffer`. -/
  maxTok : Nat
  /-- `count s d e`: rows rank `s` sends to expert `e` of rank `d` (`in_splits`). -/
  count : Nat → Nat → Nat → Nat
  /-- `inOff s d e`: first row in `s`'s `input` (`in_offsets`). -/
  inOff : Nat → Nat → Nat → Nat
  /-- `pnOff s d e`: `s`'s `per_node_offsets` for `(d, e)`, relative to node `node d`'s region. -/
  pnOff : Nat → Nat → Nat → Nat
  /-- `outOff d s e`: `d`'s `out_source_offset` for `(s, e)`. -/
  outOff : Nat → Nat → Nat → Nat
  /-- `rdPn d s e`: `d`'s `recv_offsets` for `(s, e)`, received in the metadata exchange. -/
  rdPn : Nat → Nat → Nat → Nat
  /-- `rdCount d s e`: `d`'s `out_splits` for `(s, e)`, received in the metadata exchange. -/
  rdCount : Nat → Nat → Nat → Nat

namespace Params

abbrev W (p : Params) : Nat := p.nnodes * p.lws

def node (p : Params) (r : Nat) : Nat := r / p.lws
def loc (p : Params) (r : Nat) : Nat := r % p.lws

/-- `tgt_relay` (`D3:206`) and `tgt_transfer_rank` (`D3:285`): the rank on `d`'s node with
`s`'s local rank. -/
def relay (p : Params) (s d : Nat) : Nat := p.loc s + p.node d * p.lws

/-- One `(source, destination, expert)` split. -/
abbrev Key (p : Params) := Fin p.W × Fin p.W × Fin p.E

/-- The `putmem_nbi_block` of `D3:215-221` for split `(s, d, e)`. -/
def pushSeg (p : Params) {ι : Type} (input : RankTensor p.W (Nat × ι)) (k : p.Key) : Seg Nat ι where
  dst := p.relay k.1 k.2.1
  row := p.node k.1 * p.maxTok + p.pnOff k.1 k.2.1 k.2.2
  len := p.count k.1 k.2.1 k.2.2
  val := fun i j => input k.1 (p.inOff k.1 k.2.1 k.2.2 + i, j)

/-- The `getmem_block` of `D3:299-304` issued by `d = k.2.1` for split `(s, d, e)`. -/
def pullSeg (p : Params) {ι : Type} (transfer : Nat → Nat × ι → ℝ) (k : p.Key) : Seg (Fin p.W) ι where
  dst := k.2.1
  row := p.outOff k.2.1 k.1 k.2.2
  len := p.rdCount k.2.1 k.1 k.2.2
  val := fun i j => transfer (p.relay k.1 k.2.1) (p.node k.1 * p.maxTok + p.rdPn k.2.1 k.1 k.2.2 + i, j)

/-- Relay buffers after all pushes, completed in the order `push`. -/
def relayed (p : Params) {ι : Type} (input : RankTensor p.W (Nat × ι))
    (transfer₀ : Nat → Nat × ι → ℝ) (push : List p.Key) : Nat → Nat × ι → ℝ :=
  applyAll (push.map (p.pushSeg input)) transfer₀

/-- Outputs after all pushes (order `push`) and then all pulls (order `pull`). -/
def run (p : Params) {ι : Type} (input : RankTensor p.W (Nat × ι))
    (transfer₀ : Nat → Nat × ι → ℝ) (output₀ : RankTensor p.W (Nat × ι))
    (push pull : List p.Key) : RankTensor p.W (Nat × ι) :=
  applyAll (pull.map (p.pullSeg (p.relayed input transfer₀ push))) output₀

/-- Signed S7 layout for expert `e`: `s`'s rows for `(d, e)` land at `d`'s `out_source_offset`. -/
def layout (p : Params) (e : Fin p.E) : AllToAllLayout p.W where
  count := fun s d => p.count s d e
  sendOffset := fun s d => p.inOff s d e
  recvOffset := fun d s => p.outOff d s e

/-- Interval disjointness of two row segments. -/
def SegDisj (o₁ c₁ o₂ c₂ : Nat) : Prop := o₁ + c₁ ≤ o₂ ∨ o₂ + c₂ ≤ o₁

/-- Each split fits in its source node's `max_num_token` region (source inference in REPORT). -/
def RegionFits (p : Params) : Prop :=
  ∀ (s d : Fin p.W) (e : Fin p.E), p.pnOff s d e + p.count s d e ≤ p.maxTok

/-- A source's segments for one destination node do not overlap. -/
def NodePacked (p : Params) : Prop :=
  ∀ (s d₁ d₂ : Fin p.W) (e₁ e₂ : Fin p.E), p.node d₁ = p.node d₂ → (d₁, e₁) ≠ (d₂, e₂) →
    SegDisj (p.pnOff s d₁ e₁) (p.count s d₁ e₁) (p.pnOff s d₂ e₂) (p.count s d₂ e₂)

/-- A destination's output segments do not overlap. -/
def OutPacked (p : Params) : Prop :=
  ∀ (d s₁ s₂ : Fin p.W) (e₁ e₂ : Fin p.E), (s₁, e₁) ≠ (s₂, e₂) →
    SegDisj (p.outOff d s₁ e₁) (p.count s₁ d e₁) (p.outOff d s₂ e₂) (p.count s₂ d e₂)

/-- The reader's received `recv_offsets` equal the sender's `per_node_offsets`
(the obligation of the metadata exchange, `D3:183-202`, `D3:236`). -/
def OffsetsAgree (p : Params) : Prop :=
  ∀ (s d : Fin p.W) (e : Fin p.E), p.rdPn d s e = p.pnOff s d e

/-- The reader's `out_splits` equal the sender's `in_splits` (same obligation). -/
def CountsAgree (p : Params) : Prop :=
  ∀ (s d : Fin p.W) (e : Fin p.E), p.rdCount d s e = p.count s d e

theorem lws_pos (p : Params) (r : Fin p.W) : 0 < p.lws := by
  rcases Nat.eq_zero_or_pos p.lws with h | h
  · exact absurd r.isLt (by simp [W, h])
  · exact h

theorem relay_loc (p : Params) (_hl : 0 < p.lws) (s d : Nat) : p.relay s d % p.lws = p.loc s := by
  simp only [relay, loc, Nat.add_mul_mod_self_right, Nat.mod_mod]

theorem relay_node (p : Params) (hl : 0 < p.lws) (s d : Nat) : p.relay s d / p.lws = p.node d := by
  simp only [relay, loc, node, Nat.add_mul_div_right _ _ hl, Nat.div_eq_of_lt (Nat.mod_lt _ hl),
    Nat.zero_add]

theorem eq_of_node_loc (p : Params) {a b : Nat} (hn : p.node a = p.node b) (hl : p.loc a = p.loc b) :
    a = b := by
  rw [← Nat.div_add_mod a p.lws, ← Nat.div_add_mod b p.lws]
  exact congrArg₂ (fun x y => p.lws * x + y) hn hl

/-- Distinct splits put to disjoint relay cells. -/
theorem push_disjoint (p : Params) (hfit : p.RegionFits) (hnode : p.NodePacked) {ι : Type}
    (input : RankTensor p.W (Nat × ι)) (k₁ k₂ : p.Key) (hne : k₁ ≠ k₂) :
    (p.pushSeg input k₁).Disjoint (p.pushSeg input k₂) := by
  obtain ⟨s₁, d₁, e₁⟩ := k₁
  obtain ⟨s₂, d₂, e₂⟩ := k₂
  simp only [Seg.Disjoint, pushSeg]
  by_cases hr : p.relay s₁ d₁ = p.relay s₂ d₂
  · right
    have hl := p.lws_pos s₁
    have hloc : p.loc s₁ = p.loc s₂ := by
      rw [← p.relay_loc hl s₁ d₁, ← p.relay_loc hl s₂ d₂, hr]
    have hnd : p.node d₁ = p.node d₂ := by
      rw [← p.relay_node hl s₁ d₁, ← p.relay_node hl s₂ d₂, hr]
    have f₁ := hfit s₁ d₁ e₁
    have f₂ := hfit s₂ d₂ e₂
    rcases Nat.lt_trichotomy (p.node s₁) (p.node s₂) with h | h | h
    · left
      have := Nat.mul_le_mul_right p.maxTok (Nat.succ_le_of_lt h)
      rw [Nat.succ_mul] at this
      omega
    · have hs : s₁ = s₂ := Fin.ext (p.eq_of_node_loc h hloc)
      subst hs
      have hde : (d₁, e₁) ≠ (d₂, e₂) := fun h' => hne (by simp_all)
      rcases hnode s₁ d₁ d₂ e₁ e₂ hnd hde with h' | h'
      · left; omega
      · right; omega
    · right
      have := Nat.mul_le_mul_right p.maxTok (Nat.succ_le_of_lt h)
      rw [Nat.succ_mul] at this
      omega
  · exact Or.inl hr

/-- Distinct splits get to disjoint output cells. -/
theorem pull_disjoint (p : Params) (hout : p.OutPacked) (hcnt : p.CountsAgree) {ι : Type}
    (transfer : Nat → Nat × ι → ℝ) (k₁ k₂ : p.Key) (hne : k₁ ≠ k₂) :
    (p.pullSeg transfer k₁).Disjoint (p.pullSeg transfer k₂) := by
  obtain ⟨s₁, d₁, e₁⟩ := k₁
  obtain ⟨s₂, d₂, e₂⟩ := k₂
  simp only [Seg.Disjoint, pullSeg]
  by_cases hd : d₁ = d₂
  · subst hd
    right
    rw [hcnt s₁ d₁ e₁, hcnt s₂ d₁ e₂]
    exact hout d₁ s₁ s₂ e₁ e₂ (fun h' => hne (by simp_all))
  · exact Or.inl hd

/-- **Producer to relay.** Whatever order the puts complete in, the relay `relay s d` holds
`s`'s rows for `(d, e)` at `node s * max_num_token + per_node_offsets(s; d, e)`. -/
theorem push_lands (p : Params) (hfit : p.RegionFits) (hnode : p.NodePacked) {ι : Type}
    (input : RankTensor p.W (Nat × ι)) (transfer₀ : Nat → Nat × ι → ℝ)
    (push : List p.Key) (hnd : push.Nodup) (hall : ∀ k, k ∈ push)
    (s d : Fin p.W) (e : Fin p.E) (i : Nat) (hi : i < p.count s d e) (j : ι) :
    p.relayed input transfer₀ push (p.relay s d) (p.node s * p.maxTok + p.pnOff s d e + i, j) =
      input s (p.inOff s d e + i, j) :=
  applyAll_map_inside (seg := p.pushSeg input) (p.push_disjoint hfit hnode input) hnd hall
    (s, d, e) hi transfer₀ j

/-- Every pull lands, in any order, given its relay contents. -/
theorem pull_lands (p : Params) (hout : p.OutPacked) (hcnt : p.CountsAgree) {ι : Type}
    (transfer : Nat → Nat × ι → ℝ) (output₀ : RankTensor p.W (Nat × ι))
    (pull : List p.Key) (hnd : pull.Nodup) (hall : ∀ k, k ∈ pull)
    (s d : Fin p.W) (e : Fin p.E) (i : Nat) (hi : i < p.count s d e) (j : ι) :
    applyAll (pull.map (p.pullSeg transfer)) output₀ d (p.outOff d s e + i, j) =
      transfer (p.relay s d) (p.node s * p.maxTok + p.rdPn d s e + i, j) :=
  applyAll_map_inside (seg := p.pullSeg transfer) (p.pull_disjoint hout hcnt transfer) hnd hall
    (s, d, e) (by show i < p.rdCount d s e; rw [hcnt]; exact hi) output₀ j

/-- **Headline.** For any completion order of the pushes and of the pulls, every expert's
rows satisfy the signed S7 `AllToAllV` relation from `input` to `output`. -/
theorem twoHop_allToAllV (p : Params) (hfit : p.RegionFits) (hnode : p.NodePacked)
    (hout : p.OutPacked) (hoff : p.OffsetsAgree) (hcnt : p.CountsAgree) {ι : Type}
    (input : RankTensor p.W (Nat × ι)) (transfer₀ : Nat → Nat × ι → ℝ)
    (output₀ : RankTensor p.W (Nat × ι)) (push pull : List p.Key)
    (hpush : push.Nodup) (hpushAll : ∀ k, k ∈ push)
    (hpull : pull.Nodup) (hpullAll : ∀ k, k ∈ pull) (e : Fin p.E) :
    AllToAllV (p.layout e) input (p.run input transfer₀ output₀ push pull) := by
  intro s d i hi j
  change applyAll _ output₀ d (p.outOff d s e + i, j) = input s (p.inOff s d e + i, j)
  rw [p.pull_lands hout hcnt _ output₀ pull hpull hpullAll s d e i hi j, hoff s d e]
  exact p.push_lands hfit hnode input transfer₀ push hpush hpushAll s d e i hi j

/-- The output layout of every expert is well formed. -/
theorem layout_wellFormed (p : Params) (hout : p.OutPacked) (e : Fin p.E) :
    (p.layout e).WellFormed := by
  intro d s₁ s₂ q h₁ h₂
  by_contra hne
  rcases hout d s₁ s₂ e e (fun h => hne (congrArg Prod.fst h)) with h | h <;>
    simp only [AllToAllLayout.Receives, layout] at h₁ h₂ <;> omega

end Params

/-! ## Exclusive prefix-sum tables (`MAJOR_ALIGN = 1`) -/

/-- Exclusive prefix sum `∑_{k < n} f k`. -/
def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => prefixSum f n + f n

theorem prefixSum_mono (f : Nat → Nat) : Monotone (prefixSum f) := by
  intro a b hab
  induction hab with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_add_right _ _)

theorem prefixSum_add_le (f : Nat → Nat) {a b : Nat} (hab : a < b) :
    prefixSum f a + f a ≤ prefixSum f b :=
  prefixSum_mono f hab

theorem prefixSum_segDisj (f : Nat → Nat) {a b : Nat} (hab : a ≠ b) :
    Params.SegDisj (prefixSum f a) (f a) (prefixSum f b) (f b) := by
  rcases Nat.lt_or_gt_of_ne hab with h | h
  · exact Or.inl (prefixSum_add_le f h)
  · exact Or.inr (prefixSum_add_le f h)

theorem flat_div {x y N : Nat} (hy : y < N) : (x * N + y) / N = x := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hy, Nat.zero_add]

theorem flat_mod {x y N : Nat} (hy : y < N) : (x * N + y) % N = y := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hy]

theorem flat_inj {x₁ y₁ x₂ y₂ N : Nat} (h₁ : y₁ < N) (h₂ : y₂ < N)
    (h : x₁ * N + y₁ = x₂ * N + y₂) : x₁ = x₂ ∧ y₁ = y₂ :=
  ⟨by rw [← flat_div (x := x₁) h₁, h, flat_div h₂], by rw [← flat_mod (x := x₁) h₁, h, flat_mod h₂]⟩

/-- The tables the kernel computes when the scans are exclusive prefix sums with
`MAJOR_ALIGN = 1` and the metadata exchange delivers the sender's tables.
`expertMajor = true` is the `rank_in_row` output order (`split_id = e * W + s`, `D3:286`);
`false` is the rank-major order (`s * E + e`). `per_node_offsets` scans node `n`'s
`lws × E` rank-major splits (`D3:154-162`). -/
def ofPrefix (nnodes lws E maxTok : Nat) (count inOff : Nat → Nat → Nat → Nat)
    (expertMajor : Bool) : Params :=
  let pn := fun s d e => prefixSum (fun k => count s (d / lws * lws + k / E) (k % E)) (d % lws * E + e)
  let out := fun d s e => if expertMajor then
      prefixSum (fun k => count (k % (nnodes * lws)) d (k / (nnodes * lws))) (e * (nnodes * lws) + s)
    else prefixSum (fun k => count (k / E) d (k % E)) (s * E + e)
  { nnodes, lws, E, maxTok, count, inOff, pnOff := pn, outOff := out,
    rdPn := fun d s e => pn s d e, rdCount := fun d s e => count s d e }

/-- Rows rank `s` sends to node `n` (the length of its relay region's content). -/
def nodeTotal (lws E : Nat) (count : Nat → Nat → Nat → Nat) (s n : Nat) : Nat :=
  prefixSum (fun k => count s (n * lws + k / E) (k % E)) (lws * E)

/-- The prefix-sum tables meet every premise of `twoHop_allToAllV`, given that each source's
rows for each node fit in `max_num_token`. -/
theorem prefix_premises (nnodes lws E maxTok : Nat) (count inOff : Nat → Nat → Nat → Nat)
    (expertMajor : Bool)
    (hcap : ∀ s n, s < nnodes * lws → n < nnodes → nodeTotal lws E count s n ≤ maxTok) :
    let p := ofPrefix nnodes lws E maxTok count inOff expertMajor
    p.RegionFits ∧ p.NodePacked ∧ p.OutPacked ∧ p.OffsetsAgree ∧ p.CountsAgree := by
  intro p
  have hcd : ∀ (s d : Nat) (e : Fin E),
      count s (d / lws * lws + (d % lws * E + e) / E) ((d % lws * E + e) % E) = count s d e := by
    intro s d e
    rw [flat_div e.isLt, flat_mod e.isLt, Nat.mul_comm, Nat.div_add_mod]
  refine ⟨?_, ?_, ?_, fun _ _ _ => rfl, fun _ _ _ => rfl⟩
  · intro s d e
    have hsl : s.val < nnodes * lws := s.isLt
    have hl : 0 < lws := Nat.pos_of_ne_zero (fun h => by subst h; simp at hsl)
    have he : e.val < E := e.isLt
    have hlt : d.val % lws * E + e < lws * E := by
      have := Nat.mul_le_mul_right E (Nat.succ_le_of_lt (Nat.mod_lt d.val hl))
      rw [Nat.succ_mul] at this
      omega
    have hn : d.val / lws < nnodes :=
      Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact (d.isLt : d.val < nnodes * lws))
    have h1 := prefixSum_add_le (fun k => count s (d / lws * lws + k / E) (k % E)) hlt
    have h2 := hcap s (d.val / lws) s.isLt hn
    simp only [hcd] at h1
    simp only [p, ofPrefix] at h1 ⊢
    unfold nodeTotal at h2
    omega
  · intro s d₁ d₂ e₁ e₂ hnd hde
    simp only [p, ofPrefix, Params.node] at hnd ⊢
    have hne : d₁.val % lws * E + e₁ ≠ d₂.val % lws * E + e₂ := by
      intro h
      obtain ⟨hl, he⟩ := flat_inj e₁.isLt e₂.isLt h
      exact hde (by
        rw [Prod.mk.injEq]
        exact ⟨Fin.ext (Params.eq_of_node_loc p hnd hl), Fin.ext he⟩)
    have := prefixSum_segDisj (fun k => count s (d₁ / lws * lws + k / E) (k % E)) hne
    have h2 : count s (d₁ / lws * lws + (d₂ % lws * E + e₂) / E) ((d₂ % lws * E + e₂) % E) =
        count s d₂ e₂ := by rw [hnd]; exact hcd s d₂ e₂
    beta_reduce at this
    rw [hcd, h2] at this
    rw [← hnd]
    exact this
  · intro d s₁ s₂ e₁ e₂ hse
    cases expertMajor
    · have he₁ : e₁.val < E := e₁.isLt
      have he₂ : e₂.val < E := e₂.isLt
      have hne : s₁.val * E + e₁ ≠ s₂.val * E + e₂ := by
        intro h
        obtain ⟨hs, he⟩ := flat_inj he₁ he₂ h
        exact hse (by rw [Prod.mk.injEq]; exact ⟨Fin.ext hs, Fin.ext he⟩)
      have := prefixSum_segDisj (fun k => count (k / E) d (k % E)) hne
      simp only [flat_div he₁, flat_mod he₁, flat_div he₂, flat_mod he₂] at this
      simpa [p, ofPrefix] using this
    · have hs₁ : s₁.val < nnodes * lws := s₁.isLt
      have hs₂ : s₂.val < nnodes * lws := s₂.isLt
      have hne : e₁.val * (nnodes * lws) + s₁ ≠ e₂.val * (nnodes * lws) + s₂ := by
        intro h
        obtain ⟨he, hs⟩ := flat_inj hs₁ hs₂ h
        exact hse (by rw [Prod.mk.injEq]; exact ⟨Fin.ext hs, Fin.ext he⟩)
      have := prefixSum_segDisj (fun k => count (k % (nnodes * lws)) d (k / (nnodes * lws))) hne
      simp only [flat_div hs₁, flat_mod hs₁, flat_div hs₂, flat_mod hs₂] at this
      simpa [p, ofPrefix] using this

/-- **Prefix-sum corollary.** With exclusive prefix-sum tables, correctly delivered
metadata and per-node rows within `max_num_token`, every completion order of pushes and
pulls gives the signed S7 `AllToAllV` for every expert, in either output order. -/
theorem prefix_twoHop_allToAllV (nnodes lws E maxTok : Nat) (count inOff : Nat → Nat → Nat → Nat)
    (expertMajor : Bool)
    (hcap : ∀ s n, s < nnodes * lws → n < nnodes → nodeTotal lws E count s n ≤ maxTok)
    {ι : Type} (input : RankTensor (nnodes * lws) (Nat × ι)) (transfer₀ : Nat → Nat × ι → ℝ)
    (output₀ : RankTensor (nnodes * lws) (Nat × ι))
    (push pull : List (ofPrefix nnodes lws E maxTok count inOff expertMajor).Key)
    (hpush : push.Nodup) (hpushAll : ∀ k, k ∈ push)
    (hpull : pull.Nodup) (hpullAll : ∀ k, k ∈ pull) (e : Fin E) :
    AllToAllV ((ofPrefix nnodes lws E maxTok count inOff expertMajor).layout e) input
      ((ofPrefix nnodes lws E maxTok count inOff expertMajor).run input transfer₀ output₀
        push pull) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := prefix_premises nnodes lws E maxTok count inOff expertMajor hcap
  exact Params.twoHop_allToAllV _ h1 h2 h3 h4 h5 input transfer₀ output₀ push pull
    hpush hpushAll hpull hpullAll e

/-! ## Concrete launch: 2 nodes × 2 ranks, 1 expert, one row per split -/

/-- `W = 4`: ranks 0, 1 on node 0 and ranks 2, 3 on node 1. Each rank sends one row to
every rank; rank `s` reads row `d` for destination `d`. -/
def ex : Params := ofPrefix 2 2 1 2 (fun _ _ _ => 1) (fun _ d _ => d) false

/-- Every key, in one completion order. -/
def allKeys (p : Params) : List p.Key :=
  (List.finRange p.W).flatMap fun s => (List.finRange p.W).flatMap fun d =>
    (List.finRange p.E).map fun e => (s, d, e)

theorem allKeys_nodup (p : Params) : (allKeys p).Nodup := by
  unfold allKeys
  refine List.nodup_flatMap.mpr ⟨fun s _ => ?_, ?_⟩
  · refine List.nodup_flatMap.mpr ⟨fun d _ => ?_, ?_⟩
    · exact (List.nodup_finRange _).map (fun a b h => by simpa using h)
    · exact (List.nodup_finRange _).pairwise_of_forall_ne fun a _ b _ hab =>
        List.disjoint_left.mpr fun x hx hy => by
          simp only [List.mem_map] at hx hy
          obtain ⟨_, _, rfl⟩ := hx
          obtain ⟨_, _, h⟩ := hy
          exact hab (congrArg (fun k : p.Key => k.2.1) h).symm
  · exact (List.nodup_finRange _).pairwise_of_forall_ne fun a _ b _ hab =>
      List.disjoint_left.mpr fun x hx hy => by
        simp only [List.mem_flatMap, List.mem_map] at hx hy
        obtain ⟨_, _, _, _, rfl⟩ := hx
        obtain ⟨_, _, _, _, h⟩ := hy
        exact hab (congrArg (fun k : p.Key => k.1) h).symm

theorem mem_allKeys (p : Params) (k : p.Key) : k ∈ allKeys p := by
  obtain ⟨s, d, e⟩ := k
  simp [allKeys]

/-- Non-vacuity: rank 0 (node 0) sends one row to rank 3 (node 1) through rank 2, a third
rank, and the capacity premise holds. -/
theorem ex_cross_node_relay :
    ex.relay 0 3 = 2 ∧ ex.count 0 3 0 = 1 ∧
      ∀ s n, s < 2 * 2 → n < 2 → nodeTotal 2 1 (fun _ _ _ => 1) s n ≤ 2 := by
  refine ⟨rfl, rfl, ?_⟩
  intro s n _ _
  rfl

/-- The headline on the concrete launch, for every input and both pull orders. -/
theorem ex_allToAllV {ι : Type} (input : RankTensor ex.W (Nat × ι))
    (transfer₀ : Nat → Nat × ι → ℝ) (output₀ : RankTensor ex.W (Nat × ι)) (e : Fin ex.E) :
    AllToAllV (ex.layout e) input (ex.run input transfer₀ output₀ (allKeys ex) (allKeys ex)) ∧
      AllToAllV (ex.layout e) input
        (ex.run input transfer₀ output₀ (allKeys ex) (allKeys ex).reverse) :=
  ⟨prefix_twoHop_allToAllV 2 2 1 2 _ _ false ex_cross_node_relay.2.2 input transfer₀
      output₀ _ _ (allKeys_nodup ex) (mem_allKeys ex) (allKeys_nodup ex) (mem_allKeys ex) e,
   prefix_twoHop_allToAllV 2 2 1 2 _ _ false ex_cross_node_relay.2.2 input transfer₀
      output₀ _ _ (allKeys_nodup ex) (mem_allKeys ex) (List.nodup_reverse.mpr (allKeys_nodup ex))
      (fun k => List.mem_reverse.mpr (mem_allKeys ex k)) e⟩

/-! ## Negative: an off-by-one offset table fails (K-M.5 acceptance) -/

/-- `ex` with rank 3's received offset for source 0 one row too high. -/
def exOffByOne : Params :=
  { ex with rdPn := fun d s e => if d = 3 ∧ s = 0 then ex.pnOff s d e + 1 else ex.pnOff s d e }

/-- Every rank's input rows hold its rank number. -/
def rankInput : RankTensor exOffByOne.W (Nat × Unit) := fun s _ => (s.val : ℝ)

/-- With the off-by-one entry, rank 3 receives rank 2's row where rank 0's belongs, so the
signed S7 `AllToAllV` fails, for every initial buffer and every completion order. -/
theorem reader_offset_off_by_one_fails (transfer₀ : Nat → Nat × Unit → ℝ)
    (output₀ : RankTensor exOffByOne.W (Nat × Unit)) (push pull : List exOffByOne.Key)
    (hpush : push.Nodup) (hpushAll : ∀ k, k ∈ push)
    (hpull : pull.Nodup) (hpullAll : ∀ k, k ∈ pull) :
    ¬ AllToAllV (exOffByOne.layout ⟨0, by decide⟩) rankInput
      (exOffByOne.run rankInput transfer₀ output₀ push pull) := by
  intro h
  have hcap := ex_cross_node_relay.2.2
  obtain ⟨hfit, hnode, hout, -, hcnt⟩ := prefix_premises 2 2 1 2 (fun _ _ _ => 1) (fun _ d _ => d)
    false hcap
  have hpre : (exOffByOne.RegionFits ∧ exOffByOne.NodePacked) ∧ exOffByOne.OutPacked ∧
      exOffByOne.CountsAgree := ⟨⟨hfit, hnode⟩, hout, hcnt⟩
  have hgood := h ⟨0, by decide⟩ ⟨3, by decide⟩ 0 (by decide) ()
  have hpl := exOffByOne.pull_lands hpre.2.1 hpre.2.2
    (exOffByOne.relayed rankInput transfer₀ push) output₀ pull hpull hpullAll
    ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ()
  have hps := exOffByOne.push_lands hpre.1.1 hpre.1.2 rankInput transfer₀ push hpush hpushAll
    ⟨2, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ()
  -- rank 3 reads relay 2's row 2 (off by one); that row holds rank 2's push, not rank 0's
  have hwrong := (hgood.symm.trans hpl).trans hps
  simp [rankInput] at hwrong

/-! ## Audits -/

#axiomsClean Params.push_lands
#axiomsClean Params.pull_lands
#axiomsClean Params.twoHop_allToAllV
#axiomsClean Params.layout_wellFormed
#axiomsClean prefix_premises
#axiomsClean prefix_twoHop_allToAllV
#axiomsClean ex_cross_node_relay
#axiomsClean ex_allToAllV
#axiomsClean reader_offset_off_by_one_fails
#print_trust_assumptions Params.twoHop_allToAllV
#print_trust_assumptions prefix_twoHop_allToAllV
#print_trust_assumptions reader_offset_off_by_one_fails

end VeriTile.Bench.MoeAllToAllInterNode.Routing
