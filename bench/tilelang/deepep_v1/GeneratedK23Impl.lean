import bench.tilelang.deepep_v1.GeneratedK23Chan
import bench.tilelang.deepep_v1_combine.MemoryRoutedK23K25

/-! # #2597 K23 round 89E: the simulation maps onto `repairedK23Launch`, and gap G1

UNSIGNED, CANDIDATE, NO CLAIM. Item 10 of the "K23 remaining" list of #2918: the part of the
K23 row's `ImplementsAll` that relates the generated launch `genK23Launch` to the hand model
`NotifyRepairContract.repairedK23Launch` (plan `documents/deepep-simulation-plan/K23-K24-K27.md`,
§2–§5), and gap G1 (plan §3: the hand K23 post has no `channel_prefix_matrix`). It follows the
shape of the K24 package (#2834: `handPC`, `natOfIntCell`, `ctrlNat`, `genK24P_post_mapped`,
`k24Wrap_implementsAll_candidate`). No signed statement, frozen definition, ledger value or
limits state changes. Every name of this module starts with `k23I`, `K23I` or `genK23I`.

**The maps.**
- *Agents* (`k23IAgent`, plan §2): the 128 threads of CTA `bx = 0` on rank `r` go to the hand CTA
  agent `notifyAgent r` (many to one); the threads of the CTAs `bx ≥ 1` have no hand image, and
  their steps are stutters.
- *Events and the counter* (plan §3, §4 row 6): the generated `DD:70` and `DD:99` arrivals are
  the hand arrival events exactly (`BlocksCut.counter 0 = notifyBarrierCounter`). The generated
  returns wait for `128 * (n + N)` where the hand waits for `n` (`k23IThr`): each hand arrival
  is `128` thread arrivals, and the `DD:61` `T.sync_blocks` adds `128 * N` arrivals first. The
  generated return is a plain wait; the hand's acquire is the fold of patched `73`/`106` and
  `74`/`107` (plan §6), which this module does not prove.
- *Program counters* (`k23IHandPC`, plan §4 row 9): the hand image of one CTA 0 thread is read
  off its own trace entries. `genK23I_handPC_order` shows the stages are reached in the hand's
  order in every run, and that a thread `tx < N` is past `.sendCount` only after its `DD:66`
  store, the hand's `.sendCount tx` step, is in the trace.
- *Addresses* (`k23IAddr`, plan §4 rows 1–3, 7, 8): hand address ↦ generated row-major address.
  It agrees with the chain map `MemoryRoutedK23K25.deepepChainAddrMap` (main) on
  `rank_prefix_matrix`, `channel_prefix_matrix` and `is_token_in_rank`; on the four channel
  words it is the identity, because the hand K23 has one channel and its offset `s` is the
  generated `[0, s]`. It is injective on the hand addresses (`k23IAddr_injOn`).
- *Values* (`k23INat`, plan §4): the generated int32 cell of a non-negative number ↦ the hand
  `nat` cell of the same number (the K24 `natOfIntCell` of #2834, copied under a fresh name).
  `k23IView φ m` reads every address `p` at `φ p` in `m` through `k23INat`.

**Gap G1.** The generated launch writes `channel_prefix_matrix` (`DD:113`, `DD:116`–`DD:118`), the
hand K23 does not. The downstream model that reads it is main's memory-routed K25
(`MemoryRoutedK23K25.AfterNotifyExtDispatchWithChPrefix.chPrefix`, from `MemK23Post`). G1 is
closed at the level of the maps: `K23IChanPost` is the generated `channel_prefix_matrix` post
(the inclusive per-channel count of `is_token_in_rank[t, d]` over the `DD:104`–`DD:106` token
ranges), and `genK23I_g1_memK23` and `genK23I_g1_k25` carry it through `deepepChainAddrMap` and
`k23INat` to the H-layer post that K25 consumes. That the generated launch establishes
`K23IChanPost` on every complete run is the named premise `K23IChanOut` (the `bx ≥ 1` outputs:
"K23 remaining" items 4, 5, 6 and 11 plus the value of each segment); it is not proved here.

**The `ImplementsAll` shape** (`k23Wrap_implementsAll_mapped`): `ImplementsAll` for the wrapper
`k23WrapLaunch` with the hand post read through the maps and the G1 post, from the open `Safe`
obligations of `k23Wrap_implementsAll` (`hros`, `hd`, `hf`: items 5, 6, 8, 9) and the two named
output premises `K23ICta0Out` and `K23IChanOut`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The agent map (plan §2) -/

/-- The hand image of a generated agent. Thread `tx < 128` of CTA `0` on rank `r < N` maps to
the hand CTA agent of rank `r`; every other agent, in particular every thread of a CTA `bx ≥ 1`,
has none (its steps are stutters). -/
def k23IAgent (N : Nat) : Agent → Option Agent
  | .thread ⟨r, [0]⟩ _ tx => if r < N ∧ tx < 128 then some (.cta ⟨r, [0]⟩) else none
  | _ => none

theorem k23IAgent_cta0 {N r tx : Nat} (hr : r < N) (htx : tx < 128) :
    k23IAgent N (genAgent r 0 tx) = some (NotifyRepairContract.notifyAgent (⟨r, hr⟩ : Fin N)) := by
  simp [k23IAgent, genAgent, NotifyRepairContract.notifyAgent, hr, htx]

theorem k23IAgent_ctaB {N r bx tx : Nat} (hb : bx ≠ 0) : k23IAgent N (genAgent r bx tx) = none := by
  cases bx with
  | zero => exact absurd rfl hb
  | succ b => rfl

/-- The generated thread lies within its hand image. -/
theorem k23IAgent_within {N r tx : Nat} (hr : r < N) :
    (genAgent r 0 tx).within (NotifyRepairContract.notifyAgent (⟨r, hr⟩ : Fin N)) := by
  simp [genAgent, NotifyRepairContract.notifyAgent, Agent.within, Agent.cta?]

/-- The map is many to one: threads `0` and `1` of CTA `0` are different agents with one image. -/
theorem k23IAgent_not_injective {N r : Nat} (hr : r < N) :
    genAgent r 0 0 ≠ genAgent r 0 1 ∧ k23IAgent N (genAgent r 0 0) = k23IAgent N (genAgent r 0 1) :=
  ⟨by simp [genAgent], by rw [k23IAgent_cta0 hr (by decide), k23IAgent_cta0 hr (by decide)]⟩

/-! ## 2. Events and the barrier counter (plan §3, §4 row 6) -/

/-- The generated return threshold of a hand threshold `n`: `128` thread arrivals per hand
arrival, after the `128 * N` arrivals of the `DD:61` `T.sync_blocks`. -/
def k23IThr (N n : Nat) : Nat := 128 * (n + N)

/-- The `DD:70` arrival of every CTA 0 thread is the hand `.barrier1Arrive` event. -/
theorem k23I_arrive70_event (N : Nat) :
    BlocksCut.half Bool.true 0 (128 * N) 2 =
      .bump ⟨NotifyRepairContract.notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ := rfl

/-- The `DD:99` arrival is the same event (the hand `.barrier2Arrive`). -/
theorem k23I_arrive99_event (N : Nat) :
    BlocksCut.half Bool.true 0 (128 * N) 4 = BlocksCut.half Bool.true 0 (128 * N) 2 := rfl

/-- The hand `.barrier1Arrive` step emits that event. -/
theorem k23I_hand_arrive1 (N T : Nat) (R : MoERouting N T) (v : NotifyRepairContract.NotifyVariant)
    (r : Fin N) :
    NotifyRepairContract.k23Next N T R v r .barrier1Arrive =
      .emitGroup ⟨NotifyRepairContract.notifyAgent r, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ []
        (fun _ => .barrier1Wait) := rfl

/-- The hand `.barrier2Arrive` step emits the same event. -/
theorem k23I_hand_arrive2 (N T : Nat) (R : MoERouting N T) (v : NotifyRepairContract.NotifyVariant)
    (r : Fin N) :
    NotifyRepairContract.k23Next N T R v r .barrier2Arrive =
      .emitGroup ⟨NotifyRepairContract.notifyAgent r, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩ []
        (fun _ => .barrier2Wait) := rfl

/-- The `DD:70` return waits for the mapped hand threshold `1 * N`, as a plain wait. -/
theorem k23I_return70_event (N : Nat) :
    BlocksCut.half Bool.true 0 (128 * N) 3 =
      .wait NotifyRepairContract.notifyBarrierCounter .ge (k23IThr N (1 * N)) .plain := by
  simp only [BlocksCut.half, BlocksCut.counter, NotifyRepairContract.notifyBarrierCounter, k23IThr]
  norm_num; ring

/-- The `DD:99` return waits for the mapped hand threshold `2 * N`, as a plain wait. -/
theorem k23I_return99_event (N : Nat) :
    BlocksCut.half Bool.true 0 (128 * N) 5 =
      .wait NotifyRepairContract.notifyBarrierCounter .ge (k23IThr N (2 * N)) .plain := by
  simp only [BlocksCut.half, BlocksCut.counter, NotifyRepairContract.notifyBarrierCounter, k23IThr]
  norm_num; ring

/-- The hand waits are acquire waits for `1 * N` and `2 * N` under the repaired variant. -/
theorem k23I_hand_waits (N T : Nat) (R : MoERouting N T) (r : Fin N) :
    NotifyRepairContract.k23Next N T R NotifyRepairContract.repairedNotifyVariant r .barrier1Wait =
      .emitGroup ⟨NotifyRepairContract.notifyAgent r,
        .wait NotifyRepairContract.notifyBarrierCounter .ge (1 * N) (.atomic .sys .acquire), .noValue⟩ []
        (fun _ => .readPrefix 0 0) ∧
    NotifyRepairContract.k23Next N T R NotifyRepairContract.repairedNotifyVariant r .barrier2Wait =
      .emitGroup ⟨NotifyRepairContract.notifyAgent r,
        .wait NotifyRepairContract.notifyBarrierCounter .ge (2 * N) (.atomic .sys .acquire), .noValue⟩ []
        (fun _ => .done) := ⟨rfl, rfl⟩

/-- The `DD:61` halves (no hand image) bump and wait on the same counter: the offset in
`k23IThr`. -/
theorem k23I_dd61_events (N : Nat) :
    BlocksCut.half Bool.false 0 (128 * N) 0 =
      .bump ⟨NotifyRepairContract.notifyBarrierCounter, .add, 1, .plain⟩ ∧
    BlocksCut.half Bool.false 0 (128 * N) 1 =
      .wait NotifyRepairContract.notifyBarrierCounter .ge (128 * N) .plain := by
  refine ⟨rfl, ?_⟩
  simp only [BlocksCut.half, BlocksCut.counter, NotifyRepairContract.notifyBarrierCounter]
  norm_num

/-! ## 3. The address map (plan §4 rows 1–3, 7, 8) -/

/-- The four channel control regions. -/
def k23ICtrlRegs : List String :=
  ["channel_start_offset", "channel_end_offset", "channel_head_idx", "channel_tail_idx"]

/-- **The address map** from hand (H-layer) addresses to generated row-major addresses:
`per_rank_buffer` offset `s` on rank `d` ↦ `[s, d]` (offset `s * N + d`); the channel control
words unchanged (the hand K23's offset `s` is the generated `[0, s]`); every other address as
main's chain map `deepepChainAddrMap N C` (`rank_prefix_matrix`, `channel_prefix_matrix`,
`is_token_in_rank`, and the identity on `num_tokens_per_rank`). -/
def k23IAddr (N C : Nat) (p : Addr) : Addr :=
  match p.space with
  | .global r =>
    if p.region.name = "per_rank_buffer" then ⟨.global r, p.region, p.offset * N + r⟩
    else if p.region.name ∈ k23ICtrlRegs then p
    else MemoryRoutedK23K25.deepepChainAddrMap N C p
  | _ => p

/-- Its left inverse on the hand addresses. -/
def k23IAddrInv (N C : Nat) (q : Addr) : Addr :=
  match q.space with
  | .global r =>
    if q.region.name = "per_rank_buffer" then ⟨.global r, q.region, q.offset / N⟩
    else if q.region.name ∈ k23ICtrlRegs then q
    else MemoryRoutedK23K25.deepepChainAddrMapInv N C q
  | _ => q

/-- The generated address of a channel control word: `reg[c, s]` on rank `d`. -/
def k23ICtrlG (N : Nat) (reg : String) (d c s : Nat) : Addr := ⟨.global d, ⟨reg⟩, c * N + s⟩

/-- The region of hand control slot `slot`. -/
def k23ISlotReg : Fin 4 → String
  | ⟨0, _⟩ => "channel_start_offset"
  | ⟨1, _⟩ => "channel_end_offset"
  | ⟨2, _⟩ => "channel_head_idx"
  | ⟨3, _⟩ => "channel_tail_idx"

theorem k23ISlotReg_mem (slot : Fin 4) : k23ISlotReg slot ∈ k23ICtrlRegs := by
  fin_cases slot <;> simp [k23ISlotReg, k23ICtrlRegs]

theorem k23I_ctrlAddr_eq (s d : Nat) (slot : Fin 4) :
    NotifyRepairContract.ctrlAddr s d slot = ⟨.global d, ⟨k23ISlotReg slot⟩, s⟩ := by
  fin_cases slot <;> rfl

/-- Row 1: `per_rank_buffer[s, d]` on rank `d`, the address of the `DD:66` store of thread `d`
of rank `s` (`k23Mid`). -/
theorem k23IAddr_perRankBuf (N C s d : Nat) :
    k23IAddr N C (NotifyRepairContract.perRankBufAddr s d) =
      ⟨.global d, ⟨"per_rank_buffer"⟩, s * N + d⟩ := by
  simp [k23IAddr, NotifyRepairContract.perRankBufAddr]

/-- Row 2: `rank_prefix_matrix[s, d]` on rank `d`, as the chain map. -/
theorem k23IAddr_rankPrefix (N C s d : Nat) :
    k23IAddr N C (NotifyRepairContract.rankPrefixAddr s d) =
      MemoryRoutedK23K25.rowMajorRankPrefixAddr N s d := by
  simp [k23IAddr, NotifyRepairContract.rankPrefixAddr, MemoryRoutedK23K25.deepepChainAddrMap,
    MemoryRoutedK23K25.rowMajorRankPrefixAddr, k23ICtrlRegs]

/-- Row 3: the hand control word of slot `slot` is the generated `[0, s]`. -/
theorem k23IAddr_ctrl (N C s d : Nat) (slot : Fin 4) :
    k23IAddr N C (NotifyRepairContract.ctrlAddr s d slot) = k23ICtrlG N (k23ISlotReg slot) d 0 s := by
  rw [k23I_ctrlAddr_eq]
  have h := k23ISlotReg_mem slot
  have hne : k23ISlotReg slot ≠ "per_rank_buffer" := by
    intro he; rw [he] at h; simp [k23ICtrlRegs] at h
  simp [k23IAddr, k23ICtrlG, hne, h]

/-- G1: `channel_prefix_matrix[d, c]` on rank `s` (`cpmA`, the `DD:113` store address). -/
theorem k23IAddr_chPrefix (N C s d c : Nat) :
    k23IAddr N C (MemoryRoutedK23K25.chPrefixAddr s d c) = cpmA C s d c := by
  simp [k23IAddr, MemoryRoutedK23K25.chPrefixAddr, MemoryRoutedK23K25.deepepChainAddrMap, cpmA,
    k23ICtrlRegs, Nat.unpair_pair]

/-- Row 7: the input `num_tokens_per_rank` is not moved. -/
theorem k23IAddr_numTokensPerRank (N C s d : Nat) :
    k23IAddr N C (Layout.numTokensPerRankAddr s d) = Layout.numTokensPerRankAddr s d := by
  simp [k23IAddr, Layout.numTokensPerRankAddr, MemoryRoutedK23K25.deepepChainAddrMap, k23ICtrlRegs]

/-- The `is_token_in_rank[t, d]` input on rank `s`. -/
theorem k23IAddr_isTokenInRank (N C s t d : Nat) :
    k23IAddr N C (Layout.isTokenInRankAddr s t d) = MemoryRoutedK23K25.rowMajorIsTokenInRankAddr N s t d := by
  simp [k23IAddr, Layout.isTokenInRankAddr, MemoryRoutedK23K25.deepepChainAddrMap,
    MemoryRoutedK23K25.rowMajorIsTokenInRankAddr, k23ICtrlRegs, Nat.unpair_pair]

/-- Off `per_rank_buffer` and the control words the map is main's chain map. -/
theorem k23IAddr_eq_chain {N C : Nat} {p : Addr} (h1 : p.region.name ≠ "per_rank_buffer")
    (h2 : p.region.name ∉ k23ICtrlRegs) :
    k23IAddr N C p = MemoryRoutedK23K25.deepepChainAddrMap N C p := by
  rcases p with ⟨sp, reg, off⟩
  cases sp <;> simp_all [k23IAddr, MemoryRoutedK23K25.deepepChainAddrMap]

/-- The hand addresses of K23 and of its G1 extension, in range. -/
def K23IHandDom (N C T : Nat) (p : Addr) : Prop :=
  (∃ s d, s < N ∧ d < N ∧ (p = NotifyRepairContract.perRankBufAddr s d ∨
      p = NotifyRepairContract.rankPrefixAddr s d ∨ ∃ slot, p = NotifyRepairContract.ctrlAddr s d slot)) ∨
  (∃ s d c, d < N ∧ c < C ∧ p = MemoryRoutedK23K25.chPrefixAddr s d c) ∨
  (∃ s t d, t < T ∧ d < N ∧ p = Layout.isTokenInRankAddr s t d)

theorem k23I_divmod {a b N : Nat} (hb : b < N) : (a * N + b) / N = a ∧ (a * N + b) % N = b := by
  have hN : 0 < N := by omega
  refine ⟨?_, ?_⟩
  · rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hb, Nat.add_zero]
  · rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]

/-- `k23IAddrInv` is a left inverse of `k23IAddr` on the hand addresses. -/
theorem k23IAddr_leftInv {N C T : Nat} {p : Addr} (hp : K23IHandDom N C T p) :
    k23IAddrInv N C (k23IAddr N C p) = p := by
  rcases hp with ⟨s, d, hs, hd, h | h | ⟨slot, h⟩⟩ | ⟨s, d, c, hd, hc, h⟩ | ⟨s, t, d, ht, hd, h⟩ <;>
    subst h
  · rw [k23IAddr_perRankBuf]
    simp [k23IAddrInv, NotifyRepairContract.perRankBufAddr, (k23I_divmod (a := s) hd).1]
  · rw [k23IAddr_rankPrefix]
    simp [k23IAddrInv, NotifyRepairContract.rankPrefixAddr, MemoryRoutedK23K25.rowMajorRankPrefixAddr,
      MemoryRoutedK23K25.deepepChainAddrMapInv, k23ICtrlRegs, (k23I_divmod (a := s) hd).1]
  · rw [k23IAddr_ctrl, k23I_ctrlAddr_eq]
    have h := k23ISlotReg_mem slot
    have hne : k23ISlotReg slot ≠ "per_rank_buffer" := by
      intro he; rw [he] at h; simp [k23ICtrlRegs] at h
    simp [k23IAddrInv, k23ICtrlG, hne, h]
  · rw [k23IAddr_chPrefix]
    simp [k23IAddrInv, cpmA, MemoryRoutedK23K25.chPrefixAddr, MemoryRoutedK23K25.deepepChainAddrMapInv,
      k23ICtrlRegs, (k23I_divmod (a := d) hc).1, (k23I_divmod (a := d) hc).2]
  · rw [k23IAddr_isTokenInRank]
    simp [k23IAddrInv, Layout.isTokenInRankAddr, MemoryRoutedK23K25.rowMajorIsTokenInRankAddr,
      MemoryRoutedK23K25.deepepChainAddrMapInv, k23ICtrlRegs, (k23I_divmod (a := t) hd).1,
      (k23I_divmod (a := t) hd).2]

/-- **The address map is injective on the hand addresses.** -/
theorem k23IAddr_injOn (N C T : Nat) : Set.InjOn (k23IAddr N C) {p | K23IHandDom N C T p} := by
  intro p₁ h₁ p₂ h₂ he
  rw [← k23IAddr_leftInv h₁, ← k23IAddr_leftInv h₂, he]

/-! ## 4. The value map and the mapped views -/

/-- **The value map** (the K24 `natOfIntCell` of #2834, `GeneratedK24Sim`, copied under a fresh
name): a non-negative int32 cell goes to the `nat` cell of the same number; every other cell is
unchanged. -/
def k23INat : VeriTile.Triton.MemCell → VeriTile.Triton.MemCell
  | ⟨.int, z⟩ => if 0 ≤ (z : Int) then .of .nat (z : Int).toNat else ⟨.int, z⟩
  | c => c

theorem k23INat_ofNat (n : Nat) : k23INat (.of .int (n : Int)) = .of .nat n := by
  simp [k23INat, VeriTile.Triton.MemCell.of]

/-- The int32 zero that the generated `T.clear` writes. -/
def k23IZero : VeriTile.Triton.MemCell :=
  VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int)

theorem k23INat_zero : k23INat k23IZero = .of .nat 0 := rfl

theorem k23INat_bool (b : Bool) : k23INat (.of .bool b) = .of .bool b := rfl

/-- The map keeps the boolean reading of a cell. -/
theorem k23INat_readBool (c : VeriTile.Triton.MemCell) :
    EndToEndK22Extended.readBoolCell (k23INat c) = EndToEndK22Extended.readBoolCell c := by
  rcases c with ⟨dt, v⟩
  cases dt <;> try rfl
  simp only [k23INat]
  split_ifs <;> rfl

/-- **The mapped view**: address `p` read at `φ p`, through `k23INat`. -/
def k23IView (φ : Addr → Addr) (m : DistState) : DistState :=
  { m with cell := fun p => k23INat (m.cell (φ p)) }

theorem k23IView_cell (φ : Addr → Addr) (m : DistState) (p : Addr) :
    (k23IView φ m).cell p = k23INat (m.cell (φ p)) := rfl

theorem k23IView_numRanks (φ : Addr → Addr) (m : DistState) : (k23IView φ m).numRanks = m.numRanks := rfl

/-- The stored value of the hand `.sendCount d` step through the maps: thread `d` of rank `s`
stores the int32 of `count`, which reads as the hand `nat` cell. -/
theorem k23I_send_value (n : Nat) : k23INat (.of .int (n : Int)) = .of .nat n := k23INat_ofNat n

/-- The hand `.sendCount d` step stores `count R r d` at `perRankBufAddr r d`; the generated thread
`d` of rank `r` stores at its image under the address map (a `k23Mid` entry). -/
theorem k23I_hand_send (N T C E : Nat) (R : MoERouting N T) (v : NotifyRepairContract.NotifyVariant)
    (r : Fin N) {d : Nat} (hd : d < N) :
    (∃ k, NotifyRepairContract.k23Next N T R v r (.sendCount d) =
      .emitGroup ⟨NotifyRepairContract.notifyAgent r,
        .access .store (NotifyRepairContract.perRankBufAddr r.val d) .plain,
        .store (.of .nat (NotifyRepairContract.count R r ⟨d, hd⟩))⟩ [] k) ∧
    (genAgent r.val 0 d, Event.access .store (k23IAddr N C (NotifyRepairContract.perRankBufAddr r.val d)) .plain) ∈
      k23Mid N E r.val d := by
  refine ⟨⟨fun _ => if d + 1 < N then .sendCount (d + 1) else .barrier1Arrive,
    by simp [NotifyRepairContract.k23Next, hd]⟩, ?_⟩
  rw [k23IAddr_perRankBuf]
  simp [k23Mid, hd]

/-! ## 5. The CTA 0 post through the maps -/

/-- Input (plan §4 row 7): `num_tokens_per_rank[d]` on rank `s` holds the int32 of `n s d`. -/
def K23IInput (N : Nat) (n : Nat → Nat → Nat) (σ : DistState) : Prop :=
  ∀ s d, s < N → d < N → σ.cell (Layout.numTokensPerRankAddr s d) = .of .int ((n s d : Nat) : Int)

/-- The hand counts as a function of two numbers. -/
def k23ICount {N T : Nat} (R : MoERouting N T) (s d : Nat) : Nat :=
  if h : s < N ∧ d < N then NotifyRepairContract.count R ⟨s, h.1⟩ ⟨d, h.2⟩ else 0

/-- **The generated CTA 0 post**, in the generated layout: the number of ranks; on rank `d`,
`rank_prefix_matrix[s, d]` holds the int32 of the inclusive prefix sum of the input column
`n · d` (`DD:66`, `DD:74`–`DD:75`, `DD:91`); and every channel control word `[c, s]` (`c < C`)
holds the int32 zero (`DD:94`–`DD:97`). -/
def K23ICta0Post (N C : Nat) (n : Nat → Nat → Nat) (m : DistState) : Prop :=
  m.numRanks = N ∧
  (∀ s d, s < N → d < N → m.cell (MemoryRoutedK23K25.rowMajorRankPrefixAddr N s d) =
    .of .int (((∑ s' ∈ Finset.range (s + 1), n s' d : Nat)) : Int)) ∧
  (∀ reg ∈ k23ICtrlRegs, ∀ c s d, c < C → s < N → d < N → m.cell (k23ICtrlG N reg d c s) = k23IZero)

/-- The hand prefix `endOffset` as a sum over `range`. -/
theorem k23I_endOffset_range {N T : Nat} (R : MoERouting N T) (s d : Fin N) :
    NotifyRepairContract.endOffset R s d = ∑ s' ∈ Finset.range (s.val + 1), k23ICount R s' d.val := by
  unfold NotifyRepairContract.endOffset
  calc _ = ∑ i : Fin N, (if i.val ≤ s.val then k23ICount R i.val d.val else 0) := by
          rw [Finset.sum_filter]
          exact Finset.sum_congr rfl fun i _ => by simp [k23ICount, i.isLt, d.isLt]
    _ = ∑ i ∈ Finset.range N, (if i ≤ s.val then k23ICount R i d.val else 0) :=
          Fin.sum_univ_eq_sum_range (fun i => if i ≤ s.val then k23ICount R i d.val else 0) N
    _ = ∑ i ∈ (Finset.range N).filter (· ≤ s.val), k23ICount R i d.val := (Finset.sum_filter _ _).symm
    _ = _ := by
          congr 1
          ext i; simp only [Finset.mem_filter, Finset.mem_range]; have := s.isLt; omega

/-- **The hand K23 post through the maps** (`genK23I_post_mapped`): a memory meeting the generated
CTA 0 post for the hand counts, read through `k23IAddr` and `k23INat`, meets the hand post
`AfterNotifyDispatchState`. -/
theorem genK23I_post_mapped {N C T : Nat} (R : MoERouting N T) (hC : 0 < C) {m : DistState}
    (h : K23ICta0Post N C (k23ICount R) m) :
    NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) m) := by
  obtain ⟨h1, h2, h3⟩ := h
  have hz : ∀ (s d : Fin N) (slot : Fin 4),
      (k23IView (k23IAddr N C) m).cell (NotifyRepairContract.ctrlAddr s.val d.val slot) = .of .nat 0 := by
    intro s d slot
    rw [k23IView_cell, k23IAddr_ctrl, h3 _ (k23ISlotReg_mem slot) 0 s d hC s.isLt d.isLt]; rfl
  refine ⟨h1, fun s d => ⟨hz s d 0, hz s d 1, hz s d 2, hz s d 3⟩, fun s d => ?_⟩
  rw [k23IView_cell, k23IAddr_rankPrefix, h2 s d s.isLt d.isLt, k23INat_ofNat, k23I_endOffset_range]

/-- A memory meeting the generated CTA 0 post (non-vacuity of `K23ICta0Post`). -/
def k23IPostMem (N : Nat) (n : Nat → Nat → Nat) (σ : DistState) : DistState :=
  { σ with
    numRanks := N
    cell := fun p =>
      if p.region.name = "rank_prefix_matrix" then
        match p.space with
        | .global d => .of .int (((∑ s' ∈ Finset.range (p.offset / N + 1), n s' d : Nat)) : Int)
        | _ => σ.cell p
      else if p.region.name ∈ k23ICtrlRegs then k23IZero else σ.cell p }

theorem k23IPostMem_post (N C : Nat) (n : Nat → Nat → Nat) (σ : DistState) :
    K23ICta0Post N C n (k23IPostMem N n σ) := by
  refine ⟨rfl, fun s d _ hd => ?_, fun reg hreg c s d _ _ _ => ?_⟩
  · simp [k23IPostMem, MemoryRoutedK23K25.rowMajorRankPrefixAddr, (k23I_divmod (a := s) hd).1]
  · have hne : reg ≠ "rank_prefix_matrix" := by
      intro he; rw [he] at hreg; simp [k23ICtrlRegs] at hreg
    simp [k23IPostMem, k23ICtrlG, hne, hreg]

/-- The hand post is reached through the maps at that memory. -/
theorem genK23I_post_witness {N C T : Nat} (R : MoERouting N T) (hC : 0 < C) (σ : DistState) :
    NotifyRepairContract.AfterNotifyDispatchState N T R
      (k23IView (k23IAddr N C) (k23IPostMem N (k23ICount R) σ)) :=
  genK23I_post_mapped R hC (k23IPostMem_post N C _ σ)

/-! ## 6. Gap G1: `channel_prefix_matrix` -/

/-- The generated count of channel `c` (`DD:104`–`DD:111`): the tokens `t` of the channel's range
with `is_token_in_rank[t, d]` true on rank `s`, in the generated layout. -/
def k23IChCount (N C T : Nat) (σ : DistState) (s d c : Nat) : Nat :=
  ∑ t ∈ Finset.Ico (MemoryRoutedK23K25.k23TokenStart C T c) (MemoryRoutedK23K25.k23TokenEnd C T c),
    if EndToEndK22Extended.readBoolCell (σ.cell (MemoryRoutedK23K25.rowMajorIsTokenInRankAddr N s t d))
    then 1 else 0

/-- The inclusive prefix over channels (`DD:116`–`DD:118`). -/
def k23IChPrefix (N C T : Nat) (σ : DistState) (s d c : Nat) : Nat :=
  ∑ c' ∈ Finset.range (c + 1), k23IChCount N C T σ s d c'

/-- **The generated G1 post**: on rank `s`, `channel_prefix_matrix[d, c]` holds the int32 of the
inclusive per-channel count read from the initial memory `σI`. -/
def K23IChanPost (N C T : Nat) (σI m : DistState) : Prop :=
  ∀ s d c, s < N → d < N → c < C → m.cell (cpmA C s d c) = .of .int ((k23IChPrefix N C T σI s d c : Nat) : Int)

/-- The H-layer counts of main's memory-routed K23, at the chain-map view of `σI`, are the
generated counts. -/
theorem k23I_chPrefix_view (N C T : Nat) (σI : DistState) (s d c : Nat) :
    MemoryRoutedK23K25.memK23ChPrefixSum (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s d c =
      k23IChPrefix N C T σI s d c := by
  unfold MemoryRoutedK23K25.memK23ChPrefixSum k23IChPrefix MemoryRoutedK23K25.memK23ChCount
    MemoryRoutedK23K25.memK23RangeCount k23IChCount
  refine Finset.sum_congr rfl fun c' _ => Finset.sum_congr rfl fun t _ => ?_
  rw [k23IView_cell, MemoryRoutedK23K25.deepepChainAddrMap_isTokenInRank, k23INat_readBool]

/-- **G1 closed through the maps, against main's memory-routed K23** (`MemK23Post`, its
`channel_prefix_matrix` conjunct): the generated G1 post, read through `deepepChainAddrMap` and
`k23INat`, is the H-layer post at the H-layer view of the initial memory. -/
theorem genK23I_g1_memK23 {N C T : Nat} {σI m : DistState} (h : K23IChanPost N C T σI m) :
    ∀ (c : Fin C) (s d : Fin N),
      (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) m).cell
          (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
        .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
          (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val) := by
  intro c s d
  rw [k23IView_cell, MemoryRoutedK23K25.deepepChainAddrMap_chPrefix, k23I_chPrefix_view]
  exact (congrArg k23INat (h s d c s.isLt d.isLt c.isLt)).trans (k23INat_ofNat _)

/-- **G1 closed for the K25 precondition**: if the initial memory holds K22's routing in the
generated layout, the generated G1 post gives the `chPrefix` field of
`AfterNotifyExtDispatchWithChPrefix E` at the H-layer view. -/
theorem genK23I_g1_k25 (E : ParametricLink.ExtendedDispatchParams) {σI m : DistState}
    (hTok : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σI.cell (MemoryRoutedK23K25.rowMajorIsTokenInRankAddr E.numRanks s.val t.val d.val) =
        .of .bool (E.toDispatchParams.tokenToRank s t d))
    (h : K23IChanPost E.numRanks E.numChannels E.numTokens σI m) :
    ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      (k23IView (MemoryRoutedK23K25.deepepChainAddrMap E.numRanks E.numChannels) m).cell
          (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) = .of .nat (E.chEndOffset c s d) := by
  intro c s d
  rw [genK23I_g1_memK23 h c s d, MemoryRoutedK23K25.memK23ChPrefixSum_eq_chEndOffset E _ ?_ c s d]
  intro s t d
  rw [k23IView_cell, MemoryRoutedK23K25.deepepChainAddrMap_isTokenInRank, hTok]; rfl

/-! ## 7. The program-counter map (plan §4 row 9) -/

/-- The `DD:70` (and `DD:99`) arrival entry of CTA 0 thread `tx` of rank `r`. -/
def k23IArr (N r tx : Nat) : Agent × Event := (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2)
/-- Its `DD:70` return entry. -/
def k23IRet1 (N r tx : Nat) : Agent × Event := (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3)
/-- Its `DD:99` return entry. -/
def k23IRet2 (N r tx : Nat) : Agent × Event := (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5)
/-- Its `DD:66` store entry, the hand `.sendCount tx` step of rank `r` (for `tx < N`). -/
def k23ISend (N C r tx : Nat) : Agent × Event :=
  (genAgent r 0 tx, .access .store (k23IAddr N C (NotifyRepairContract.perRankBufAddr r tx)) .plain)

open Classical in
/-- **The hand image of one CTA 0 thread**, read off the trace: `.sendCount 0` (the hand stage
`.sendCount`/`.barrier1Arrive`) before its `DD:70` arrival; `.barrier1Wait` from that arrival to
the `DD:70` return; `.readPrefix 0 0` (the hand stage from `.readPrefix` to `.barrier2Arrive`)
from that return to its second arrival, at `DD:99` (the two arrivals are the same event, so the
second is told by the count); `.barrier2Wait` from there to the `DD:99` return; `.done` after
it; `none` once the thread has no cursor. -/
noncomputable def k23IHandPC (N : Nat) (f : Config (Except String Cursor)) (r tx : Nat) :
    Option NotifyRepairContract.K23PC :=
  if f.pc (genAgent r 0 tx) = none then none
  else if k23IRet2 N r tx ∈ f.trace then some .done
  else if 2 ≤ f.trace.count (k23IArr N r tx) then some .barrier2Wait
  else if k23IRet1 N r tx ∈ f.trace then some (.readPrefix 0 0)
  else if k23IArr N r tx ∈ f.trace then some .barrier1Wait
  else some (.sendCount 0)

theorem k23I_prefix_ge {α : Type} {l A B : List α} {x : α} (hp : l <+: A ++ x :: B) (hx : x ∈ l)
    (hxA : x ∉ A) : A <+: l := by
  by_cases hle : l.length ≤ A.length
  · exact absurd ((List.prefix_of_prefix_length_le hp (List.prefix_append A (x :: B)) hle).subset hx) hxA
  · exact List.prefix_of_prefix_length_le (List.prefix_append A (x :: B)) hp (by omega)

theorem k23I_prefix_lt {α : Type} {l A B : List α} {x : α} (hp : l <+: A ++ x :: B) (hx : x ∉ l) :
    l <+: A := by
  by_cases hle : l.length ≤ A.length
  · exact List.prefix_of_prefix_length_le hp (List.prefix_append A (x :: B)) hle
  · have h : A ++ [x] <+: A ++ x :: B := by
      rw [show A ++ x :: B = (A ++ [x]) ++ B by simp]; exact List.prefix_append _ _
    exact absurd ((List.prefix_of_prefix_length_le h hp (by simp; omega)).subset (by simp)) hx

theorem k23I_mem_own {a : Agent} {y : Agent × Event} {tr : Trace} (hy : y.1 = a) :
    y ∈ ownOf a tr ↔ y ∈ tr := by
  simp [ownOf, List.mem_filter, hy]

theorem k23I_count_filter {p : Agent × Event → Bool} {y : Agent × Event} (hy : p y = Bool.true)
    (l : List (Agent × Event)) : (l.filter p).count y = l.count y := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    by_cases hx : p x = Bool.true
    · by_cases e : x = y
      · subst e; simp [hx, ih]
      · simp [hx, ih, e]
    · have e : x ≠ y := fun e => hx (e ▸ hy)
      simp [hx, ih, e]

/-- The counted entries of `k23Own5` (copied from the proof of `k23Own5_disc`,
`GeneratedK23LaunchP2`). -/
theorem k23I_own5_filter (N E r tx : Nat) :
    (k23Own5 N E r tx).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1), k23IArr N r tx] ++
      k23IRet1 N r tx ::
      ([(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1),
        (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3),
        k23IArr N r tx] ++ k23IRet2 N r tx ::
        [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)]) := by
  rw [k23Own5, k23Own4, k23Own3, k23Own]
  simp only [List.filter_append]
  rw [show (k23Mid N E r tx).filter k23Count = [] from
      List.filter_eq_nil_iff.2 (fun y hy => by simp [k23Mid_quiet N E r tx y hy])]
  unfold k23Sync3 k23Seg87 k23Seg99
  by_cases h : tx < N <;> simp only [h, ↓reduceIte] <;> rfl

theorem k23I_own5_eq (N E r tx : Nat) :
    k23Own5 N E r tx =
      ([(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
        (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1)] ++ k23Mid N E r tx) ++
        k23IArr N r tx :: (k23IRet1 N r tx :: (k23Sync3 N r tx ++ k23Seg87 r tx ++ k23Seg99 N r tx)) := by
  simp [k23Own5, k23Own4, k23Own3, k23Own, k23IArr, k23IRet1]

theorem k23I_mid_not {N E r tx : Nat} {y : Agent × Event} (hy : k23Count y = Bool.true) :
    y ∉ k23Mid N E r tx := fun h => by rw [k23Mid_quiet N E r tx y h] at hy; cases hy

theorem k23I_half_count (N r tx k : Nat) :
    k23Count (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) k) = Bool.true := by
  unfold BlocksCut.half; split_ifs <;> simp [k23Count, BlocksCut.counter, barrierB, Event.bump?]

/-- **The stages of the PC map come in the hand's order**, for any trace whose CTA 0 thread
entries are a prefix of the walked trace `k23Own5` (the link `genK23_cta0_link5`). -/
theorem k23I_order_of_link {N E C r tx : Nat} (hr : r < N) {tr : Trace}
    (hl : ownOf (genAgent r 0 tx) tr <+: k23Own5 N E r tx) :
    (k23IRet1 N r tx ∈ tr → k23IArr N r tx ∈ tr) ∧
    (2 ≤ tr.count (k23IArr N r tx) → k23IRet1 N r tx ∈ tr) ∧
    (k23IRet2 N r tx ∈ tr → 2 ≤ tr.count (k23IArr N r tx)) ∧
    (tx < N → k23IArr N r tx ∈ tr → k23ISend N C r tx ∈ tr) := by
  have hN : 0 < N := by omega
  have hf := hl.filter k23Count
  rw [k23I_own5_filter] at hf
  have hmem : ∀ y : Agent × Event, y.1 = genAgent r 0 tx → k23Count y = Bool.true →
      (y ∈ (ownOf (genAgent r 0 tx) tr).filter k23Count ↔ y ∈ tr) := fun y h1 h2 => by
    rw [List.mem_filter, k23I_mem_own h1]; simp [h2]
  have hcnt : ((ownOf (genAgent r 0 tx) tr).filter k23Count).count (k23IArr N r tx) =
      tr.count (k23IArr N r tx) := by
    refine (k23I_count_filter (k23I_half_count N r tx 2) _).trans ?_
    unfold ownOf; exact k23I_count_filter (by simp) tr
  have hR1 := hmem (k23IRet1 N r tx) rfl (k23I_half_count N r tx 3)
  have hA := hmem (k23IArr N r tx) rfl (k23I_half_count N r tx 2)
  have hR2 := hmem (k23IRet2 N r tx) rfl (k23I_half_count N r tx 5)
  have hx1 : k23IRet1 N r tx ∉ [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1), k23IArr N r tx] := by
    simp [k23IRet1, k23IArr, BlocksCut.half, BlocksCut.arrivalMode]; omega
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun htN h => ?_⟩
  · exact hA.1 ((k23I_prefix_ge hf (hR1.2 h) hx1).subset (by simp))
  · by_contra hn
    have hc := (k23I_prefix_lt hf (fun h' => hn (hR1.1 h'))).sublist.count_le (k23IArr N r tx)
    rw [hcnt] at hc
    have h1 : [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
        (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1), k23IArr N r tx].count
          (k23IArr N r tx) = 1 := by
      simp [k23IArr, BlocksCut.half, BlocksCut.arrivalMode]
    omega
  · have hf2 : (ownOf (genAgent r 0 tx) tr).filter k23Count <+:
        ([(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
          (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1), k23IArr N r tx, k23IRet1 N r tx,
          (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1),
          (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3),
          k23IArr N r tx]) ++ k23IRet2 N r tx ::
          [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)] := by
      simpa using hf
    have hx : k23IRet2 N r tx ∉ [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
          (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1), k23IArr N r tx, k23IRet1 N r tx,
          (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1),
          (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3),
          k23IArr N r tx] := by
      simp [k23IRet2, k23IRet1, k23IArr, BlocksCut.half, BlocksCut.arrivalMode, BlocksCut.counter,
        SyncCut.half, SyncCut.phaseObject]
      omega
    have hc := (k23I_prefix_ge hf2 (hR2.2 h) hx).sublist.count_le (k23IArr N r tx)
    rw [hcnt] at hc
    refine le_trans ?_ hc
    simp [k23IArr, k23IRet1, BlocksCut.half, BlocksCut.arrivalMode, BlocksCut.counter,
      SyncCut.half, SyncCut.phaseObject]
  · have hl0 := hl
    rw [k23I_own5_eq] at hl0
    have hArrA : k23IArr N r tx ∉ [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
        (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1)] ++ k23Mid N E r tx := by
      simp only [List.mem_append, not_or]
      exact ⟨by simp [k23IArr, BlocksCut.half, BlocksCut.arrivalMode], k23I_mid_not (k23I_half_count N r tx 2)⟩
    have hP := k23I_prefix_ge hl0 ((k23I_mem_own rfl).2 h) hArrA
    refine (k23I_mem_own rfl).1 (hP.subset ?_)
    simp only [List.mem_append]
    exact .inr (by simp [k23ISend, k23IAddr_perRankBuf, k23Mid, htN])

/-- **The PC map in every run** (`genK23I_handPC_order`), under the premises of the link
`genK23_cta0_link5`: the stages of `k23IHandPC` are reached in the hand's order, and a thread
`tx < N` whose hand image has left `.sendCount` has its `DD:66` store, the hand step
`.sendCount tx`, in the trace. -/
theorem genK23I_handPC_order (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    (k23IRet1 N r tx ∈ f.trace → k23IArr N r tx ∈ f.trace) ∧
    (2 ≤ f.trace.count (k23IArr N r tx) → k23IRet1 N r tx ∈ f.trace) ∧
    (k23IRet2 N r tx ∈ f.trace → 2 ≤ f.trace.count (k23IArr N r tx)) ∧
    (tx < N → k23IArr N r tx ∈ f.trace → k23ISend N C r tx ∈ f.trace) :=
  k23I_order_of_link hr (genK23_cta0_link5 plan env σ₀ hS hP hr htx hNE hG run)

/-- A thread `tx < N` whose hand image is past `.sendCount` has made the hand's `.sendCount tx`
store (plan §5 E1, the data side). -/
theorem genK23I_handPC_send (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (htN : tx < N) {p : NotifyRepairContract.K23PC} (hpc : k23IHandPC N f r tx = some p)
    (hp : p ≠ .sendCount 0) : k23ISend N C r tx ∈ f.trace := by
  obtain ⟨h1, h2, h3, h4⟩ := genK23I_handPC_order (C := C) plan env σ₀ hS hP hr htx hNE hG run
  apply h4 htN
  unfold k23IHandPC at hpc
  split_ifs at hpc with a b c d e
  · exact h1 (h2 (h3 b))
  · exact h1 (h2 c)
  · exact h1 d
  · exact e
  · exact absurd (Option.some.inj hpc).symm hp

/-! ## 8. The `ImplementsAll` shape for the wrapper -/

/-- **Named premise (CTA 0 outputs; open).** From an initial memory holding the counts `n`, every
complete run of the generated launch ends in a memory meeting the generated CTA 0 post. It needs
the value of every CTA 0 segment (`DD:66`, `DD:74`–`DD:75`, `DD:91`, `DD:94`–`DD:97`) and that no
later write changes those cells. -/
def K23ICta0Out (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (n : Nat → Nat → Nat) (σI : DistState) : Prop :=
  K23IInput N n σI → ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
    ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f → Complete f → K23ICta0Post N C n f.mem

/-- **Named premise G1 (the `bx ≥ 1` outputs; open).** Every complete run of the generated launch
ends in a memory meeting the generated G1 post `K23IChanPost` for its initial memory. It needs
"K23 remaining" items 4, 5, 6 and 11 and the value of each `bx ≥ 1` segment. -/
def K23IChanOut (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (σI : DistState) : Prop :=
  ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
    ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f → Complete f → K23IChanPost N C T σI f.mem

/-- CANDIDATE, NO CLAIM. **`ImplementsAll` for the K23 wrapper through the maps**: the hand post
`AfterNotifyDispatchState` read through `k23IAddr`/`k23INat`, and the G1 post read through
`deepepChainAddrMap`/`k23INat` (the `channel_prefix_matrix` conjunct of main's `MemK23Post`).
Premises: the open `Safe` obligations of `k23Wrap_implementsAll` (`hros`, `hd`, `hf`), the input
counts `hin`, and the two named output premises. -/
theorem k23Wrap_implementsAll_mapped (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState} (hg : K23GridRank env N)
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    (hd : DRF (genK23Launch plan env σ₀ N E C A T) σI)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f)
    (hin : K23IInput N (k23ICount R) σI)
    (hout : K23ICta0Out plan env σ₀ N E C A T (k23ICount R) σI)
    (hch : K23IChanOut plan env σ₀ N E C A T σI) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) :=
  k23Wrap_implementsAll (spec := fun m =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) m.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) m.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val))
    plan env σ₀ hg (genK23_footReach_all plan env σ₀ N E C A T) (genK23_casReach_all plan env σ₀ N E C A T)
    (genK23_ownActor_all plan env σ₀ N E C A T) hros hd hf
    (fun sched f run hc => ⟨genK23I_post_mapped R hC (hout hin sched f run hc),
      genK23I_g1_memK23 (hch sched f run hc)⟩)

/-! ## Axioms -/

#axiomsClean k23IAgent_cta0
#axiomsClean k23IAgent_ctaB
#axiomsClean k23IAgent_within
#axiomsClean k23IAgent_not_injective
#axiomsClean k23I_arrive70_event
#axiomsClean k23I_arrive99_event
#axiomsClean k23I_hand_arrive1
#axiomsClean k23I_hand_arrive2
#axiomsClean k23I_return70_event
#axiomsClean k23I_return99_event
#axiomsClean k23I_hand_waits
#axiomsClean k23I_dd61_events
#axiomsClean k23ISlotReg_mem
#axiomsClean k23I_ctrlAddr_eq
#axiomsClean k23IAddr_perRankBuf
#axiomsClean k23IAddr_rankPrefix
#axiomsClean k23IAddr_ctrl
#axiomsClean k23IAddr_chPrefix
#axiomsClean k23IAddr_numTokensPerRank
#axiomsClean k23IAddr_isTokenInRank
#axiomsClean k23IAddr_eq_chain
#axiomsClean k23I_divmod
#axiomsClean k23IAddr_leftInv
#axiomsClean k23IAddr_injOn
#axiomsClean k23INat_ofNat
#axiomsClean k23INat_zero
#axiomsClean k23INat_bool
#axiomsClean k23INat_readBool
#axiomsClean k23IView_cell
#axiomsClean k23IView_numRanks
#axiomsClean k23I_send_value
#axiomsClean k23I_hand_send
#axiomsClean k23I_endOffset_range
#axiomsClean genK23I_post_mapped
#axiomsClean k23IPostMem_post
#axiomsClean genK23I_post_witness
#axiomsClean k23I_chPrefix_view
#axiomsClean genK23I_g1_memK23
#axiomsClean genK23I_g1_k25
#axiomsClean k23I_prefix_ge
#axiomsClean k23I_prefix_lt
#axiomsClean k23I_mem_own
#axiomsClean k23I_count_filter
#axiomsClean k23I_own5_filter
#axiomsClean k23I_own5_eq
#axiomsClean k23I_mid_not
#axiomsClean k23I_half_count
#axiomsClean k23I_order_of_link
#axiomsClean genK23I_handPC_order
#axiomsClean genK23I_handPC_send
#axiomsClean k23Wrap_implementsAll_mapped
#print axioms genK23I_post_mapped
#print axioms genK23I_g1_memK23
#print axioms genK23I_g1_k25
#print axioms genK23I_handPC_order
#print axioms genK23I_handPC_send
#print axioms k23Wrap_implementsAll_mapped
#print axioms k23IAddr_injOn

end VeriTile.Bench.DeepEP.GeneratedK23
