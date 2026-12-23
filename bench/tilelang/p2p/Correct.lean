import bench.tilelang.p2p.References
import VeriTile.Dist.Protocol.Basic
import VeriTile.Dist.FiniteRuns
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.FinCases

/-! #2683 Step 2B. Symbolic S4 correctness proof, block-partition bijectivity,
AST-to-§5.5 lowering link, single-change negative controls, and non-vacuity witness
for the TileScale `71e71457` P2P counterpart `_kernel_get_block`
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`testing/python/distributed/primitives/comm/test_put_get.py:35-49`).

### Public theorems (`#axiomsClean`, `#print_trust_assumptions: none`, zero `CountingEdge`s)
1. **Block-partition bijectivity** (`ceildiv_mul_exact`, `blockIndex_inj`,
   `blockPartition_unique`, `blockPartitionEquiv`): for arbitrary `numBlocks` and
   `block_M > 0`, `bx * block_M + off` partitions `Fin (numBlocks * block_M)` disjointly
   and exhaustively across `Fin numBlocks × Fin block_M`, matching `T.ceildiv(M, block_M)`.
2. **AST-to-§5.5-to-S4 lowering link** (`stepNext_matches_program_lowering`): directly links
   the two statement-level calls in `References.P2PGetBlock.program` (`T.get_block`,
   `T.fence_sys`) through `Rows.TileScale.«get_block»` (W1) and `Rows.TileScale.«fence_sys»`
   (W6) to the exact S4 events emitted by `launch`.
3. **Symbolic S4 correctness bundle** (`tilescale_p2p_get_block_correct`): for arbitrary
   `numBlocks`, `block_M > 0`, `M = numBlocks * block_M`, arbitrary `w : CellWrites`, and
   arbitrary initial buffers `init : DistState`, proves for the simultaneous two-rank launch
   (`pe : Fin 2`, peer `pe ^ 1`, `reach := .global`):
   - `SoundLaunch`, `DRF`, `NoFault`, `Safe`,
   - `CanCompleteFromEveryPrefix`, `Completes`,
   - `ImplementsAll` (after completion, for every `pe : Fin 2` and `i < M`,
     `final.mem.cell (dstAddr pe i) = init.cell (srcAddr (peer pe) i)`, and every untouched
     cell keeps its initial value),
   - closed-form step bound `sched.length ≤ 2 * numBlocks * (4 * block_M + 3)`,
   - schedule-independent determinism (`launch_complete_cell_eq`).
4. **Single-change negative controls**:
   - Dropping one CTA (`numBlocks - 1`): `droppedCta_fails_implementsAll` (symbolic) and
     `droppedCta_concrete_stale` (concrete `M = 4, block_M = 2`): tail elements remain
     uncopied and `¬ ImplementsAll`.
   - Misaligned `M` (`block_M ∤ M`): `misaligned_ceildiv_overwrites_oob` (unclamped
     `ceildiv` grid overwrites out-of-range offset `M`, breaking frame preservation) and
     `misaligned_floordiv_misses_tail` (`M / block_M` grid leaves tail offset `M - 1`
     uncovered, breaking payload delivery).
5. **Concrete non-vacuity witness** (`concrete_nonvacuity_witness`): concrete 2-rank,
   `M = 4, block_M = 2` execution on `Examples.writes` exercising all hypotheses and
   verifying exact final `dst` values on both ranks.

### Honest scope, assumptions, and boundaries (matching #2683 Step 1 inventory)
- **Pinned source**: `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
  `testing/python/distributed/primitives/comm/test_put_get.py:35-49` (`_kernel_get_block`).
- **Scope differences vs Triton-distributed `p2p.py`**: intra-node P2P `T.get_block` +
  `T.fence_sys` rather than NVSHMEM `getmem_block`; hardcoded 2-rank `rank[0] ^ 1` peer
  rather than runtime `src_pe`; separate `dst`/`src` tensors rather than in-place `src_ptr`;
  fixed `block_M` chunks without tail clamping (`block_M ∣ M` required); primitive-test scope
  without `p2p.py`'s signal/wait/put-signal/remote-to-local layer entrypoints or host barriers.
- **Hand-written S4 transcription**: `launchCfg` is a hand-written S4 `Launch` reviewed
  against `_kernel_get_block` and linked event-for-event to `References.P2PGetBlock.program`
  via §5.5 rows (`T.fence_sys` stops the frozen `tilescale { ... }` parser per `#2580`/`#2582`).
- **Single-node symmetric visibility (E-TS1)**: `reach := .global`; both `"src"` and `"dst"`
  are symmetric regions; `src` is read-only during the kernel (stable peer buffers, matching
  `test_put_get.py`'s surrounding `dist.barrier` calls).
- **CTA-level abstraction (A5(a)) & dtype-erased cell copy**: each CTA models its `T.get_block`
  as sequential per-element plain load/store lanes followed by `.fence .plain`; intra-CTA
  thread interleavings and floating-point arithmetic are outside scope. -/

namespace VeriTile.Bench.TileScaleP2P
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Bench.TileScaleP2P.References.P2PGetBlock

/-! ## 1. Multi-CTA block partition bijectivity and peer indexing -/

/-- Ceiling division matching `T.ceildiv(M, block_M)`. -/
def ceildiv (M block_M : Nat) : Nat := (M + block_M - 1) / block_M

/-- Exact grid size when `M = numBlocks * block_M` and `0 < block_M`. -/
theorem ceildiv_mul_exact {numBlocks block_M : Nat} (hb : 0 < block_M) :
    ceildiv (numBlocks * block_M) block_M = numBlocks := by
  unfold ceildiv
  have h1 : numBlocks * block_M + block_M - 1 = numBlocks * block_M + (block_M - 1) := by omega
  rw [h1, Nat.mul_comm numBlocks block_M, Nat.mul_add_div hb,
    Nat.div_eq_of_lt (by omega : block_M - 1 < block_M), Nat.add_zero]

/-- Element offset accessed by CTA `bx` at lane offset `off`: `bx * block_M + off`. -/
def blockIndex (block_M bx off : Nat) : Nat := bx * block_M + off

/-- Disjointness / injectivity of `bx * block_M + off` for `off < block_M`. -/
theorem blockIndex_inj {block_M bx₁ bx₂ off₁ off₂ : Nat}
    (h1 : off₁ < block_M) (h2 : off₂ < block_M)
    (heq : blockIndex block_M bx₁ off₁ = blockIndex block_M bx₂ off₂) :
    bx₁ = bx₂ ∧ off₁ = off₂ := by
  unfold blockIndex at heq
  have hb : 0 < block_M := Nat.lt_of_le_of_lt (Nat.zero_le _) h1
  have hdiv : bx₁ = bx₂ := by
    have hq := congrArg (· / block_M) heq
    dsimp only at hq
    rw [Nat.mul_comm bx₁ block_M, Nat.mul_comm bx₂ block_M,
      Nat.mul_add_div hb, Nat.mul_add_div hb,
      Nat.div_eq_of_lt h1, Nat.div_eq_of_lt h2] at hq
    simpa using hq
  subst hdiv
  exact ⟨rfl, Nat.add_left_cancel heq⟩

/-- Every index `i < numBlocks * block_M` belongs to a unique CTA `bx < numBlocks`. -/
theorem blockPartition_unique {numBlocks block_M i : Nat} (hb : 0 < block_M)
    (hi : i < numBlocks * block_M) :
    ∃! bx, bx < numBlocks ∧ bx * block_M ≤ i ∧ i < (bx + 1) * block_M := by
  refine ⟨i / block_M, ?_, ?_⟩
  · refine ⟨(Nat.div_lt_iff_lt_mul hb).mpr hi, Nat.div_mul_le_self i block_M, ?_⟩
    have hlt := (Nat.div_lt_iff_lt_mul hb).mp (Nat.lt_succ_self (i / block_M))
    simpa [Nat.succ_mul] using hlt
  · rintro bx ⟨_, hlo, hhi⟩
    have h1 : bx ≤ i / block_M := (Nat.le_div_iff_mul_le hb).mpr hlo
    have h2 : i / block_M < bx + 1 := (Nat.div_lt_iff_lt_mul hb).mpr hhi
    omega

/-- Explicit bijection between `Fin numBlocks × Fin block_M` and `Fin (numBlocks * block_M)`. -/
def blockPartitionEquiv {numBlocks block_M : Nat} (hb : 0 < block_M) :
    Fin numBlocks × Fin block_M ≃ Fin (numBlocks * block_M) where
  toFun p := ⟨blockIndex block_M p.1.val p.2.val, by
    unfold blockIndex
    have h1 : (p.1.val + 1) * block_M ≤ numBlocks * block_M :=
      Nat.mul_le_mul_right block_M p.1.isLt
    have h2 : p.1.val * block_M + p.2.val < (p.1.val + 1) * block_M := by
      rw [Nat.add_mul, Nat.one_mul]; exact Nat.add_lt_add_left p.2.isLt _
    exact Nat.lt_of_lt_of_le h2 h1⟩
  invFun i := (⟨i.val / block_M, (Nat.div_lt_iff_lt_mul hb).mpr i.isLt⟩,
    ⟨i.val % block_M, Nat.mod_lt i.val hb⟩)
  left_inv p := by
    apply Prod.ext <;> apply Fin.ext
    · dsimp [blockIndex]
      rw [Nat.mul_comm p.1.val block_M, Nat.mul_add_div hb,
        Nat.div_eq_of_lt p.2.isLt, Nat.add_zero]
    · dsimp [blockIndex]
      rw [Nat.mul_comm p.1.val block_M, Nat.mul_add_mod, Nat.mod_eq_of_lt p.2.isLt]
  right_inv i := by
    apply Fin.ext
    dsimp [blockIndex]
    rw [Nat.mul_comm (i.val / block_M) block_M]
    exact Nat.div_add_mod i.val block_M

/-- Two-rank partner `pe ^ 1` matching `src_pe = rank[0] ^ 1`. -/
def peer (pe : Fin 2) : Fin 2 := ⟨1 - pe.val, by omega⟩

theorem peer_val_eq_xor (pe : Fin 2) : (peer pe).val = pe.val ^^^ 1 := by
  fin_cases pe <;> decide

theorem peer_ne (pe : Fin 2) : peer pe ≠ pe := by
  fin_cases pe <;> decide

theorem peer_involutive (pe : Fin 2) : peer (peer pe) = pe := by
  fin_cases pe <;> decide

/-! ## 2. Address layout and hand-written S4 launch for `_kernel_get_block` -/

/-- Symmetric regions for `_kernel_get_block`: both `src` and `dst` are allocated on
the TileScale symmetric heap (`tilelang.tensor(..., allocator=allocator)`). -/
def isSymm : RegionName → Bool
  | "src" | "dst" => Bool.true
  | _ => Bool.false

def srcAddr (pe : Fin 2) (idx : Nat) : Addr := ⟨.global pe.val, "src", idx⟩
def dstAddr (pe : Fin 2) (idx : Nat) : Addr := ⟨.global pe.val, "dst", idx⟩

theorem srcAddr_ne_dstAddr (pe₁ pe₂ : Fin 2) (i j : Nat) :
    srcAddr pe₁ i ≠ dstAddr pe₂ j := by
  intro h
  have := congrArg Addr.region h
  simp [srcAddr, dstAddr] at this

theorem dstAddr_inj {pe₁ pe₂ : Fin 2} {i j : Nat}
    (h : dstAddr pe₁ i = dstAddr pe₂ j) : pe₁ = pe₂ ∧ i = j := by
  simp only [dstAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, h.2.2⟩

/-- CTA `bx` running on rank `pe`. -/
def ctaAgent (pe : Fin 2) (bx : Nat) : Agent := .cta ⟨pe.val, [bx]⟩

theorem ctaAgent_inj {pe₁ pe₂ : Fin 2} {bx₁ bx₂ : Nat}
    (h : ctaAgent pe₁ bx₁ = ctaAgent pe₂ bx₂) : pe₁ = pe₂ ∧ bx₁ = bx₂ := by
  simp only [ctaAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, h.2⟩

/-- Program counter for one CTA `(pe, bx)` executing `_kernel_get_block`.
Each lane `off < block_M` performs the W1 plain load from `src[bx * block_M + off]` on
`peer pe` and plain store to `dst[bx * block_M + off]` on `pe`, followed by the W6
`.fence .plain` from `T.fence_sys()`. -/
inductive PC where
  | load (pe : Fin 2) (bx off : Nat)
  | store (pe : Fin 2) (bx off : Nat) (val : MemCell)
  | fence (pe : Fin 2) (bx : Nat)
  | done

/-- Next-event transition for one CTA of `_kernel_get_block` with chunk size `block_M`. -/
def stepNext (block_M : Nat) (a : Agent) : PC → Next PC
  | .load pe bx off =>
    if off < block_M then
      .emitGroup ⟨a, .access .load (srcAddr (peer pe) (blockIndex block_M bx off)) .plain,
        .noValue⟩ [] fun vs =>
        match vs with
        | [some v] => .store pe bx off v
        | _ => .done
    else
      .emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .done
  | .store pe bx off val =>
    .emitGroup ⟨a, .access .store (dstAddr pe (blockIndex block_M bx off)) .plain,
      .store val⟩ [] fun _ =>
      if off + 1 < block_M then .load pe bx (off + 1) else .fence pe bx
  | .fence _ _ =>
    .emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .done
  | .done => .finish

/-- Starting PC for CTA `(pe, bx)` when `pe < 2` and `bx < numBlocks`. -/
def startPC (numBlocks block_M : Nat) : Agent → Option PC
  | .cta ⟨r, [bx]⟩ =>
    if hr : r < 2 then
      if bx < numBlocks then
        let pe : Fin 2 := ⟨r, hr⟩
        some (if 0 < block_M then .load pe bx 0 else .fence pe bx)
      else none
    else none
  | _ => none

/-- Parameterized S4 `Launch` for TileScale `_kernel_get_block` with `numBlocks` CTAs
per rank and chunk size `block_M`. Uses `reach := .global` (TileScale E-TS1 single-node
CUDA IPC/VMM mappings, zero NVSHMEM transfers). -/
def launchCfg (numBlocks block_M : Nat) (w : CellWrites) : Launch PC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => stepNext block_M a pc⟩
  start := startPC numBlocks block_M
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Exact S4 launch for `M = numBlocks * block_M` (`T.ceildiv(M, block_M) = numBlocks`). -/
abbrev launch (numBlocks block_M : Nat) (w : CellWrites) : Launch PC :=
  launchCfg numBlocks block_M w

/-! ## 3. Direct AST-to-§5.5-to-S4 lowering link -/

/-- Source and destination address lists for CTA `(pe, bx)`'s `T.get_block` call. -/
def ctaSrcList (pe : Fin 2) (bx block_M : Nat) : List Addr :=
  (List.range block_M).map fun off => srcAddr (peer pe) (blockIndex block_M bx off)

def ctaDstList (pe : Fin 2) (bx block_M : Nat) : List Addr :=
  (List.range block_M).map fun off => dstAddr pe (blockIndex block_M bx off)

/-- Direct link from `References.P2PGetBlock.program` AST invocations (`T.get_block`,
`T.fence_sys`) through PrimitiveSources §5.5 lowering to the exact S4 events emitted
by `stepNext` on every CTA `(pe, bx)` and lane `off < block_M`. -/
theorem stepNext_matches_program_lowering (pe : Fin 2) (bx block_M off : Nat)
    (hoff : off < block_M) (val : MemCell) :
    let a := ctaAgent pe bx
    let args : Args := {
      issuer := a
      cells := []
      src := ctaSrcList pe bx block_M
      dst := ctaDstList pe bx block_M
      word := dstAddr pe (blockIndex block_M bx off)
      value := 0
    }
    ∃ loadEv storeEv fenceEv,
      (programInvokes program).map (fun c => lowerParsedCall c.1 args) =
        [some (.lanes ((args.src.zip args.dst).map fun (s, d) =>
            [.access .load s .plain, .access .store d .plain])),
         some (.events [fenceEv])] ∧
      (((args.src.zip args.dst).map fun (s, d) =>
          [.access .load s .plain, .access .store d .plain])[off]? = some [loadEv, storeEv]) ∧
      (∃ kL, stepNext block_M a (.load pe bx off) =
        .emitGroup ⟨a, loadEv, .noValue⟩ [] kL) ∧
      (∃ kS, stepNext block_M a (.store pe bx off val) =
        .emitGroup ⟨a, storeEv, .store val⟩ [] kS) ∧
      (∃ kF, stepNext block_M a (.fence pe bx) =
        .emitGroup ⟨a, fenceEv, .noValue⟩ [] kF) := by
  intro a args
  have hlen : args.src.length = args.dst.length := by
    simp [args, ctaSrcList, ctaDstList]
  refine ⟨.access .load (srcAddr (peer pe) (blockIndex block_M bx off)) .plain,
    .access .store (dstAddr pe (blockIndex block_M bx off)) .plain,
    .fence .plain,
    program_lower_calls args hlen, ?_, ?_, ?_, ?_⟩
  · have hlen1 : off < args.src.length := by simp [args, ctaSrcList, hoff]
    have hlen2 : off < args.dst.length := by simp [args, ctaDstList, hoff]
    have hlenZ : off < (args.src.zip args.dst).length := by simp [List.length_zip, hlen1, hlen2]
    have hzip : (args.src.zip args.dst)[off]? =
        some (srcAddr (peer pe) (blockIndex block_M bx off),
              dstAddr pe (blockIndex block_M bx off)) := by
      rw [List.getElem?_eq_getElem hlenZ]
      simp [args, ctaSrcList, ctaDstList]
    rw [List.getElem?_map, hzip]
    rfl
  · exact ⟨fun vs => match vs with | [some v] => .store pe bx off v | _ => .done,
      by simp only [stepNext, hoff, ite_true]⟩
  · exact ⟨_, rfl⟩
  · exact ⟨_, rfl⟩

/-! ## 4. `SoundLaunch` for all `launchCfg` instances -/

private theorem idleSegment_sound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h _ _; cases h; rfl
  · intro s s' h; cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ hloc; refine ⟨rfl, rfl, fun u hu => ?_⟩
    cases hu; exact ⟨t, rfl, fun _ hp => False.elim hp, hloc⟩

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem stepNext_singleton {block_M : Nat} {a : Agent} {pc : PC}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (heq : stepNext block_M a pc = .emitGroup h t k) :
    h.actor = a ∧ t = [] ∧
    (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
    (∀ tr, h.event ≠ .initiate tr) := by
  cases pc with
  | load pe bx off =>
    simp only [stepNext] at heq
    split at heq <;> cases heq <;>
      exact ⟨rfl, rfl, fun _ hb => (by simp [Event.bump?] at hb),
        fun _ _ _ _ hw => (by cases hw), fun _ hi => (by cases hi)⟩
  | store pe bx off val =>
    cases heq
    exact ⟨rfl, rfl, fun _ hb => (by simp [Event.bump?] at hb),
      fun _ _ _ _ hw => (by cases hw), fun _ hi => (by cases hi)⟩
  | fence pe bx =>
    cases heq
    exact ⟨rfl, rfl, fun _ hb => (by simp [Event.bump?] at hb),
      fun _ _ _ _ hw => (by cases hw), fun _ hi => (by cases hi)⟩
  | done => cases heq

private def SoundInv (_numBlocks _block_M : Nat) (s : Config PC) : Prop :=
  (∀ a h t k, s.pc a = some (.waiting h t k) →
    h.actor = a ∧ t = [] ∧
    (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
    (∀ tr, h.event ≠ .initiate tr)) ∧
  (∀ x ∈ s.history, ∀ a, x.program? = some a → x.owner = a) ∧
  (∀ x ∈ s.history, ∀ e, x.event? = some e →
    (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, e.2 = .wait c cmp n m → ¬ c.IsBarrier)) ∧
  s.pending = [] ∧
  (∀ x ∈ s.history, ∀ a, x.program? = some a → ∃ c, a = .cta c) ∧
  (∀ a, (s.pc a).isSome → ∃ c, a = .cta c)

private theorem SoundInv.init (numBlocks block_M : Nat) (w : CellWrites) (s : DistState) :
    SoundInv numBlocks block_M ((launchCfg numBlocks block_M w).initial s) := by
  refine ⟨fun a h t k hp => ?_, by simp [Launch.initial], by simp [Launch.initial],
    rfl, by simp [Launch.initial], fun a ha => ?_⟩
  · simp only [Launch.initial, launchCfg] at hp
    cases hs : startPC numBlocks block_M a <;> simp [hs] at hp
  · simp only [Launch.initial, launchCfg] at ha
    cases a with
    | cta c => exact ⟨c, rfl⟩
    | _ => simp [startPC] at ha

private theorem SoundInv.step {numBlocks block_M : Nat} {w : CellWrites}
    {s u : Config PC} {c : Choice}
    (inv : SoundInv numBlocks block_M s)
    (mv : VeriTile.Dist.step (launchCfg numBlocks block_M w) s c u) :
    SoundInv numBlocks block_M u := by
  rcases inv with ⟨hwait, hown, hnobar, hpend, hhistCta, hcta⟩
  cases mv with
  | @deliver _ _ _ _ _ outstanding =>
    rw [hpend] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC segEq =>
    have hactCta : ∃ k, a = .cta k := hcta a (by simp [atPC])
    refine ⟨fun b h t k hp => ?_, fun x hx b hpb => ?_, fun x hx e he => ?_,
      hpend, fun x hx b hpb => ?_, fun b hb => ?_⟩
    · by_cases hba : b = a
      · subst hba
        simp only [Function.update_self] at hp
        cases hnx : stepNext block_M b pc <;> simp [launchCfg, hnx, Next.cursor] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩
        exact stepNext_singleton hnx
      · simp only [Function.update_of_ne hba] at hp
        exact hwait b h t k hp
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hown x hx b hpb
      · simp only [launchCfg, idleSegment] at segEq
        subst segEq
        simp only [Occurrence.program?, Option.some.injEq] at hpb
        subst hpb; rfl
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hnobar x hx e he
      · simp [Occurrence.event?] at he
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hhistCta x hx b hpb
      · simp only [launchCfg, idleSegment] at segEq
        subst segEq
        simp only [Occurrence.program?, Option.some.injEq] at hpb
        subst hpb; exact hactCta
    · by_cases hba : b = a
      · subst hba; exact hactCta
      · simp only [Function.update_of_ne hba] at hb
        exact hcta b hb
  | @fire a h t k mFinal values atPC owned events =>
    have hactCta : ∃ k, a = .cta k := hcta a (by simp [atPC])
    obtain ⟨hact, rfl, hnb1, hnb2, hni⟩ := hwait a h t k atPC
    cases events with
    | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
      cases rest with
      | nil =>
        have hpend' : pend' = [] := by
          cases fire with
          | initiate _ tr _ => exact (hni tr rfl).elim
          | _ => exact hpend
        refine ⟨fun b h' t' k' hp => ?_, fun x hx b hpb => ?_, fun x hx e he => ?_,
          hpend', fun x hx b hpb => ?_, fun b hb => ?_⟩
        · by_cases hba : b = a
          · subst hba; simp at hp
          · simp only [Function.update_of_ne hba] at hp
            exact hwait b h' t' k' hp
        · simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hown x hx b hpb
          · simp only [Occurrence.program?, Option.some.injEq] at hpb
            subst hpb; exact hact
        · simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hnobar x hx e he
          · simp only [Occurrence.event?, Option.some.injEq] at he
            subst he; exact ⟨hnb1, hnb2⟩
        · simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hhistCta x hx b hpb
          · simp only [Occurrence.program?, Option.some.injEq] at hpb
            subst hpb; exact hactCta
        · by_cases hba : b = a
          · subst hba; exact hactCta
          · simp only [Function.update_of_ne hba] at hb
            exact hcta b hb

private theorem SoundInv.run {numBlocks block_M : Nat} {w : CellWrites} {s : DistState}
    {sched : Schedule} {f : Config PC}
    (r : Run (launchCfg numBlocks block_M w) ((launchCfg numBlocks block_M w).initial s) sched f) :
    SoundInv numBlocks block_M f := by
  have go : ∀ {c u : Config PC} {cs},
      Run (launchCfg numBlocks block_M w) c cs u →
      SoundInv numBlocks block_M c → SoundInv numBlocks block_M u := by
    intro c u cs hrun
    induction hrun with
    | nil => exact id
    | cons mv _ ih => exact fun hi => ih (hi.step mv)
  exact go r (SoundInv.init numBlocks block_M w s)

/-- Every `launchCfg numBlocks block_M w` is a `SoundLaunch`. -/
theorem launchCfg_sound (numBlocks block_M : Nat) (w : CellWrites) :
    SoundLaunch (launchCfg numBlocks block_M w) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := idleSegment_sound a
  pidLength a c hst hcta := by
    cases a with
    | cta k =>
      simp only [Agent.cta?, Option.some.injEq] at hcta
      subst hcta
      rcases k with ⟨r, pids⟩
      cases pids with
      | nil => simp [launchCfg, startPC] at hst
      | cons x xs =>
        cases xs with
        | nil => rfl
        | cons _ _ => simp [launchCfg, startPC] at hst
    | _ => simp [launchCfg, startPC] at hst
  groups a pc _ h t k heq := by
    obtain ⟨hact, rfl, _, _, _⟩ := stepNext_singleton heq
    refine ⟨Or.inl rfl, ?_⟩
    intro x hx
    simp only [List.mem_singleton] at hx
    subst hx; rw [hact]; exact agent_within_self a
  nestedPath s sched f r x hx y hy a hpx hpy := by
    have inv := SoundInv.run r
    rw [inv.2.1 x hx a hpx, inv.2.1 y hy a hpy]
    exact Or.inl (agent_within_self a)
  uniqueThreadPath s sched f r x hx _ _ c g t hox _ a _ hpx _ := by
    have inv := SoundInv.run r
    obtain ⟨k, hcta⟩ := inv.2.2.2.2.1 x hx a hpx
    rw [inv.2.1 x hx a hpx, hcta] at hox
    cases hox
  rosters s sched f r := by
    have inv := SoundInv.run r
    intro pre x post heq c hbar
    have hx : x ∈ f.trace := by rw [heq]; simp
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
    obtain ⟨hnb1, hnb2⟩ := inv.2.2.1 occ hocc x hev
    exact ⟨fun b hb hbc => (hnb1 b hb (hbc ▸ hbar)).elim,
      fun cmp n m _ hw _ => (hnb2 c cmp n m hw hbar).elim⟩

/-! ## 5. Full execution invariant: DRF, fault freedom, step bound, and exact postcondition -/

/-- Exact abstract phase of CTA `(pe, bx)` in `launchCfg numBlocks block_M w`. -/
inductive CtaPhase (block_M : Nat) (pe : Fin 2) (bx : Nat) (init : DistState) :
    Option (Cursor PC) → Prop where
  | readyLoad (off : Nat) (hoff : off < block_M) :
      CtaPhase block_M pe bx init (some (.ready (.load pe bx off)))
  | waitLoad (off : Nat) (hoff : off < block_M) :
      CtaPhase block_M pe bx init (some (.waiting
        ⟨ctaAgent pe bx, .access .load (srcAddr (peer pe) (blockIndex block_M bx off)) .plain,
         .noValue⟩ []
        fun vs => match vs with | [some v] => .store pe bx off v | _ => .done))
  | readyStore (off : Nat) (hoff : off < block_M) :
      CtaPhase block_M pe bx init (some (.ready
        (.store pe bx off (init.cell (srcAddr (peer pe) (blockIndex block_M bx off))))))
  | waitStore (off : Nat) (hoff : off < block_M) :
      CtaPhase block_M pe bx init (some (.waiting
        ⟨ctaAgent pe bx, .access .store (dstAddr pe (blockIndex block_M bx off)) .plain,
         .store (init.cell (srcAddr (peer pe) (blockIndex block_M bx off)))⟩ []
        fun _ => if off + 1 < block_M then .load pe bx (off + 1) else .fence pe bx))
  | readyFence :
      CtaPhase block_M pe bx init (some (.ready (.fence pe bx)))
  | waitFence :
      CtaPhase block_M pe bx init (some (.waiting
        ⟨ctaAgent pe bx, .fence .plain, .noValue⟩ [] fun _ => .done))
  | readyDone :
      CtaPhase block_M pe bx init (some (.ready .done))
  | finished :
      CtaPhase block_M pe bx init none

/-- Number of elements already stored by CTA `(pe, bx)`. -/
def writtenCount (block_M bx : Nat) : Option (Cursor PC) → Nat
  | some (.ready (.load _ _ off)) => off
  | some (.ready (.store _ _ off _)) => off
  | some (.waiting ⟨_, .access .load addr _, _⟩ [] _) => addr.offset - bx * block_M
  | some (.waiting ⟨_, .access .store addr _, _⟩ [] _) => addr.offset - bx * block_M
  | _ => block_M

/-- Remaining S4 step budget for one CTA `(pe, bx)` (strictly decreases by 1 per step). -/
def ctaBudget (block_M bx : Nat) : Option (Cursor PC) → Nat
  | some (.ready (.load _ _ off)) => 4 * (block_M - off) + 3
  | some (.waiting ⟨_, .access .load addr _, _⟩ [] _) =>
      4 * (block_M - (addr.offset - bx * block_M)) + 2
  | some (.ready (.store _ _ off _)) => 4 * (block_M - off) + 1
  | some (.waiting ⟨_, .access .store addr _, _⟩ [] _) =>
      4 * (block_M - (addr.offset - bx * block_M))
  | some (.ready (.fence _ _)) => 3
  | some (.waiting ⟨_, .fence _, _⟩ [] _) => 2
  | some (.ready .done) => 1
  | _ => 0

/-- Total remaining step budget across all `2 * numBlocks` CTAs. -/
def totalBudget (numBlocks block_M : Nat) (c : Config PC) : Nat :=
  Finset.univ.sum fun pe : Fin 2 =>
    Finset.univ.sum fun bx : Fin numBlocks =>
      ctaBudget block_M bx.val (c.pc (ctaAgent pe bx.val))

/-- Addresses written by `launchCfg numBlocks block_M w`: exactly `dst[0 .. numBlocks * block_M)`
on both ranks `pe : Fin 2`. -/
def IsTouched (numBlocks block_M : Nat) (addr : Addr) : Prop :=
  ∃ pe : Fin 2, ∃ bx < numBlocks, ∃ off < block_M,
    addr = dstAddr pe (blockIndex block_M bx off)

theorem srcAddr_not_touched (numBlocks block_M : Nat) (pe : Fin 2) (idx : Nat) :
    ¬ IsTouched numBlocks block_M (srcAddr pe idx) := by
  rintro ⟨pe', _, _, _, _, h⟩
  exact srcAddr_ne_dstAddr pe pe' idx _ h

/-- Every access recorded in `c.history` is either a read of `"src"` or a write of
`dst[bx * block_M + off]` by its unique owning CTA `ctaAgent pe bx`. -/
def HistoryAccessValid (numBlocks block_M : Nat) (h : History) : Prop :=
  ∀ occ ∈ h, ∀ p k m, occ.access p k m →
    (k = .load ∧ ∃ pe : Fin 2, ∃ idx, p = srcAddr pe idx) ∨
    (k = .store ∧ ∃ pe : Fin 2, ∃ bx < numBlocks, ∃ off < block_M,
      p = dstAddr pe (blockIndex block_M bx off) ∧ occ.program? = some (ctaAgent pe bx))

/-- Inductive invariant on every reachable configuration of `launchCfg numBlocks block_M w`. -/
private structure ExecInv (numBlocks block_M : Nat) (init : DistState) (c : Config PC) : Prop where
  pending_empty : c.pending = []
  no_initiate : ∀ occ ∈ c.history, ∀ a tr, occ.event? ≠ some (a, .initiate tr)
  cta_pc : ∀ pe : Fin 2, ∀ bx : Fin numBlocks,
    CtaPhase block_M pe bx.val init (c.pc (ctaAgent pe bx.val))
  other_none : ∀ a, (∀ pe : Fin 2, ∀ bx : Fin numBlocks, a ≠ ctaAgent pe bx.val) → c.pc a = none
  hist_valid : HistoryAccessValid numBlocks block_M c.history
  written_eq : ∀ pe : Fin 2, ∀ bx : Fin numBlocks, ∀ off < block_M,
    off < writtenCount block_M bx.val (c.pc (ctaAgent pe bx.val)) →
    c.mem.cell (dstAddr pe (blockIndex block_M bx.val off)) =
      init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off))
  unwritten_eq : ∀ pe : Fin 2, ∀ bx : Fin numBlocks, ∀ off < block_M,
    writtenCount block_M bx.val (c.pc (ctaAgent pe bx.val)) ≤ off →
    c.mem.cell (dstAddr pe (blockIndex block_M bx.val off)) =
      init.cell (dstAddr pe (blockIndex block_M bx.val off))
  frame_eq : ∀ addr, ¬ IsTouched numBlocks block_M addr → c.mem.cell addr = init.cell addr

private theorem ExecInv.init (numBlocks block_M : Nat) (w : CellWrites) (init : DistState) :
    ExecInv numBlocks block_M init ((launchCfg numBlocks block_M w).initial init) where
  pending_empty := rfl
  no_initiate := by simp [Launch.initial]
  cta_pc pe bx := by
    simp only [Launch.initial, launchCfg, startPC, ctaAgent, pe.isLt, bx.isLt, dite_true, ite_true]
    split
    · rename_i hpos; exact .readyLoad 0 hpos
    · exact .readyFence
  other_none a hother := by
    simp only [Launch.initial, launchCfg, startPC]
    cases a with
    | cta k =>
      rcases k with ⟨r, pids⟩
      cases pids with
      | nil => rfl
      | cons bx xs =>
        cases xs with
        | cons _ _ => rfl
        | nil =>
          by_cases hr : r < 2
          · by_cases hbx : bx < numBlocks
            · exact (hother ⟨r, hr⟩ ⟨bx, hbx⟩ rfl).elim
            · simp [hr, hbx]
          · simp [hr]
    | _ => rfl
  hist_valid := by simp [HistoryAccessValid, Launch.initial]
  written_eq pe bx off hoff hlt := by
    simp only [Launch.initial, launchCfg, startPC, ctaAgent, pe.isLt, bx.isLt, dite_true,
      ite_true] at hlt
    split at hlt
    · simp [writtenCount] at hlt
    · omega
  unwritten_eq _ _ _ _ _ := rfl
  frame_eq _ _ := rfl

private theorem ExecInv.agent_cases {numBlocks block_M : Nat} {init : DistState} {c : Config PC}
    (inv : ExecInv numBlocks block_M init c) {a : Agent} {cur : Cursor PC}
    (hpc : c.pc a = some cur) :
    ∃ pe : Fin 2, ∃ bx : Fin numBlocks, a = ctaAgent pe bx.val := by
  by_contra h
  push Not at h
  have hnone := inv.other_none a h
  rw [hnone] at hpc
  cases hpc

private theorem ExecInv.no_inFlight {numBlocks block_M : Nat} {init : DistState} {c : Config PC}
    (inv : ExecInv numBlocks block_M init c) (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, hpos, _⟩
  have hzero : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro heq
    rcases x with ⟨a, ev⟩
    simp only at heq
    subst heq
    exact inv.no_initiate occ hocc a t hev
  simp only [Transfer.pending, hzero, Nat.zero_sub] at hpos
  omega

private theorem sum_update_lt {N : Nat} (f g : Fin 2 → Fin N → Nat) (a : Fin 2) (b : Fin N)
    (hother : ∀ i j, (i ≠ a ∨ j ≠ b) → g i j = f i j) (hlt : g a b < f a b) :
    (Finset.univ.sum fun i => Finset.univ.sum fun j => g i j) <
    (Finset.univ.sum fun i => Finset.univ.sum fun j => f i j) := by
  apply Finset.sum_lt_sum
  · intro i _
    apply Finset.sum_le_sum
    intro j _
    by_cases h : i = a ∧ j = b
    · rcases h with ⟨rfl, rfl⟩; exact Nat.le_of_lt hlt
    · rw [hother i j (by tauto)]
  · refine ⟨a, Finset.mem_univ a, ?_⟩
    apply Finset.sum_lt_sum
    · intro j _
      by_cases hj : j = b
      · subst hj; exact Nat.le_of_lt hlt
      · rw [hother a j (Or.inr hj)]
    · exact ⟨b, Finset.mem_univ b, hlt⟩

private theorem totalBudget_update_lt {numBlocks block_M : Nat} {c u : Config PC}
    {pe : Fin 2} {bx : Fin numBlocks} {v : Option (Cursor PC)}
    (hu : u.pc = Function.update c.pc (ctaAgent pe bx.val) v)
    (hlt : ctaBudget block_M bx.val v < ctaBudget block_M bx.val (c.pc (ctaAgent pe bx.val))) :
    totalBudget numBlocks block_M u < totalBudget numBlocks block_M c := by
  unfold totalBudget
  rw [hu]
  apply sum_update_lt _ _ pe bx
  · intro pe' bx' hne
    have hne' : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
      obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq
      exact hne.elim (fun h => h rfl) (fun h => h (Fin.ext hbx))
    rw [Function.update_of_ne hne']
  · simp only [Function.update_self]; exact hlt

private theorem ExecInv.step {numBlocks block_M : Nat} {w : CellWrites} {init : DistState}
    {c u : Config PC} {ch : Choice}
    (inv : ExecInv numBlocks block_M init c)
    (mv : VeriTile.Dist.step (launchCfg numBlocks block_M w) c ch u) :
    ExecInv numBlocks block_M init u ∧
    totalBudget numBlocks block_M u < totalBudget numBlocks block_M c := by
  cases mv with
  | @deliver _ _ _ _ _ outstanding =>
    rw [inv.pending_empty] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC segEq _ _ hrun =>
    simp only [launchCfg, idleSegment] at segEq
    subst segEq
    simp only [Option.some.injEq] at hrun
    subst hrun
    obtain ⟨pe, bx, rfl⟩ := inv.agent_cases atPC
    have hph := inv.cta_pc pe bx
    rw [atPC] at hph
    have hnoInit : ∀ occ ∈ c.history ++ [.segment (ctaAgent pe bx.val) ∅ ∅],
        ∀ a tr, occ.event? ≠ some (a, .initiate tr) := by
      intro occ hocc a tr
      simp only [List.mem_append, List.mem_singleton] at hocc
      rcases hocc with h | rfl
      · exact inv.no_initiate occ h a tr
      · simp [Occurrence.event?]
    have hhist : HistoryAccessValid numBlocks block_M
        (c.history ++ [.segment (ctaAgent pe bx.val) ∅ ∅]) := by
      intro occ hocc p k m hacc
      simp only [List.mem_append, List.mem_singleton] at hocc
      rcases hocc with h | rfl
      · exact inv.hist_valid occ h p k m hacc
      · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    have mkInv : ∀ {v : Option (Cursor PC)},
        (stepNext block_M (ctaAgent pe bx.val) pc).cursor = v →
        CtaPhase block_M pe bx.val init v →
        writtenCount block_M bx.val v = writtenCount block_M bx.val (c.pc (ctaAgent pe bx.val)) →
        ctaBudget block_M bx.val v < ctaBudget block_M bx.val (c.pc (ctaAgent pe bx.val)) →
        ExecInv numBlocks block_M init
          { c with history := c.history ++ [.segment (ctaAgent pe bx.val) ∅ ∅],
                   pc := Function.update c.pc (ctaAgent pe bx.val) v } ∧
        totalBudget numBlocks block_M
          { c with history := c.history ++ [.segment (ctaAgent pe bx.val) ∅ ∅],
                   pc := Function.update c.pc (ctaAgent pe bx.val) v } <
          totalBudget numBlocks block_M c := by
      intro v _ hph' hwc hbdg
      refine ⟨⟨inv.pending_empty, hnoInit, ?_, ?_, hhist, ?_, ?_, inv.frame_eq⟩,
        totalBudget_update_lt rfl hbdg⟩
      · intro pe' bx'
        by_cases h : pe' = pe ∧ bx' = bx
        · rcases h with ⟨rfl, rfl⟩; simp only [Function.update_self]; exact hph'
        · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
            obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
          simp only [Function.update_of_ne hne]; exact inv.cta_pc pe' bx'
      · intro b hb
        simp only [Function.update_of_ne (hb pe bx)]; exact inv.other_none b hb
      · intro pe' bx' off hoff hlt
        by_cases h : pe' = pe ∧ bx' = bx
        · rcases h with ⟨rfl, rfl⟩
          simp only [Function.update_self, hwc] at hlt
          exact inv.written_eq pe' bx' off hoff hlt
        · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
            obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
          simp only [Function.update_of_ne hne] at hlt
          exact inv.written_eq pe' bx' off hoff hlt
      · intro pe' bx' off hoff hle
        by_cases h : pe' = pe ∧ bx' = bx
        · rcases h with ⟨rfl, rfl⟩
          simp only [Function.update_self, hwc] at hle
          exact inv.unwritten_eq pe' bx' off hoff hle
        · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
            obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
          simp only [Function.update_of_ne hne] at hle
          exact inv.unwritten_eq pe' bx' off hoff hle
    cases hph with
    | readyLoad off hoff =>
      have hcur : (stepNext block_M (ctaAgent pe bx.val) (.load pe bx.val off)).cursor =
          some (.waiting
            ⟨ctaAgent pe bx.val, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
             .noValue⟩ []
            fun vs => match vs with | [some v] => .store pe bx.val off v | _ => .done) := by
        simp [stepNext, hoff, Next.cursor]
      have hres := mkInv hcur (.waitLoad off hoff)
        (by rw [atPC]; simp [writtenCount, srcAddr, blockIndex])
        (by rw [atPC]; simp [ctaBudget, srcAddr, blockIndex])
      simpa [launchCfg, hcur] using hres
    | readyStore off hoff =>
      have hcur : (stepNext block_M (ctaAgent pe bx.val)
            (.store pe bx.val off (init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off))))).cursor =
          some (.waiting
            ⟨ctaAgent pe bx.val, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
             .store (init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off)))⟩ []
            fun _ => if off + 1 < block_M then .load pe bx.val (off + 1) else .fence pe bx.val) := by
        simp [stepNext, Next.cursor]
      have hres := mkInv hcur (.waitStore off hoff)
        (by rw [atPC]; simp [writtenCount, dstAddr, blockIndex])
        (by rw [atPC]; simp [ctaBudget, dstAddr, blockIndex])
      simpa [launchCfg, hcur] using hres
    | readyFence =>
      have hcur : (stepNext block_M (ctaAgent pe bx.val) (.fence pe bx.val)).cursor =
          some (.waiting ⟨ctaAgent pe bx.val, .fence .plain, .noValue⟩ [] fun _ => .done) := rfl
      have hres := mkInv hcur .waitFence
        (by rw [atPC]; simp [writtenCount])
        (by rw [atPC]; simp [ctaBudget])
      simpa [launchCfg, hcur] using hres
    | readyDone =>
      have hcur : (stepNext block_M (ctaAgent pe bx.val) .done).cursor = none := rfl
      have hres := mkInv hcur .finished
        (by rw [atPC]; simp [writtenCount])
        (by rw [atPC]; simp [ctaBudget])
      simpa [launchCfg, hcur] using hres
  | @fire a h t k mFinal values atPC _ events =>
    obtain ⟨pe, bx, rfl⟩ := inv.agent_cases atPC
    have hph := inv.cta_pc pe bx
    rw [atPC] at hph
    cases hph with
    | waitLoad off hoff =>
      cases events with
      | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
        cases rest with
        | nil =>
          cases fire with
          | load =>
            have hsrcEq : c.mem.cell (srcAddr (peer pe) (blockIndex block_M bx.val off)) =
                init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off)) :=
              inv.frame_eq _ (srcAddr_not_touched numBlocks block_M _ _)
            have hbdg : ctaBudget block_M bx.val (some (.ready
                  (.store pe bx.val off (c.mem.cell (srcAddr (peer pe) (blockIndex block_M bx.val off)))))) <
                ctaBudget block_M bx.val (c.pc (ctaAgent pe bx.val)) := by
              rw [atPC]; simp [ctaBudget, srcAddr, blockIndex]
            refine ⟨⟨inv.pending_empty, ?_, ?_, ?_, ?_, ?_, ?_, inv.frame_eq⟩,
              totalBudget_update_lt rfl hbdg⟩
            · intro occ hocc a tr
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h | rfl
              · exact inv.no_initiate occ h a tr
              · simp [Occurrence.event?]
            · intro pe' bx'
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self, hsrcEq]
                exact .readyStore off hoff
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne]; exact inv.cta_pc pe' bx'
            · intro b hb
              simp only [Function.update_of_ne (hb pe bx)]; exact inv.other_none b hb
            · intro occ hocc p k m hacc
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h | rfl
              · exact inv.hist_valid occ h p k m hacc
              · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rcases hacc with ⟨rfl, rfl, rfl⟩
                exact Or.inl ⟨rfl, peer pe, blockIndex block_M bx.val off, rfl⟩
            · intro pe' bx' off' hoff' hlt
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self, writtenCount] at hlt
                exact inv.written_eq pe' bx' off' hoff' (by rw [atPC]; simpa [writtenCount, srcAddr, blockIndex] using hlt)
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne] at hlt
                exact inv.written_eq pe' bx' off' hoff' hlt
            · intro pe' bx' off' hoff' hle
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self, writtenCount] at hle
                exact inv.unwritten_eq pe' bx' off' hoff' (by rw [atPC]; simpa [writtenCount, srcAddr, blockIndex] using hle)
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne] at hle
                exact inv.unwritten_eq pe' bx' off' hoff' hle
    | waitStore off hoff =>
      cases events with
      | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
        cases rest with
        | nil =>
          cases fire with
          | store =>
            let nextPC : PC := if off + 1 < block_M then .load pe bx.val (off + 1) else .fence pe bx.val
            have hwcNext : writtenCount block_M bx.val (some (.ready nextPC)) = off + 1 := by
              dsimp only [nextPC]
              split
              · simp [writtenCount]
              · simp [writtenCount]; omega
            have hbdg : ctaBudget block_M bx.val (some (.ready nextPC)) <
                ctaBudget block_M bx.val (c.pc (ctaAgent pe bx.val)) := by
              rw [atPC]; dsimp only [nextPC]; split <;> simp [ctaBudget, dstAddr, blockIndex] <;> omega
            refine ⟨⟨inv.pending_empty, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩,
              totalBudget_update_lt rfl hbdg⟩
            · intro occ hocc a tr
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h | rfl
              · exact inv.no_initiate occ h a tr
              · simp [Occurrence.event?]
            · intro pe' bx'
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self]
                split
                · rename_i hlt'; exact .readyLoad (off + 1) hlt'
                · exact .readyFence
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne]; exact inv.cta_pc pe' bx'
            · intro b hb
              simp only [Function.update_of_ne (hb pe bx)]; exact inv.other_none b hb
            · intro occ hocc p k m hacc
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h | rfl
              · exact inv.hist_valid occ h p k m hacc
              · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rcases hacc with ⟨rfl, rfl, rfl⟩
                exact Or.inr ⟨rfl, pe, bx.val, bx.isLt, off, hoff, rfl, rfl⟩
            · intro pe' bx' off' hoff' hlt
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self] at hlt
                have hlt' : off' < off + 1 := by
                  have : writtenCount block_M bx'.val (some (.ready nextPC)) = off + 1 := hwcNext
                  exact this ▸ hlt
                by_cases heqOff : off' = off
                · subst heqOff; exact w.read_same _ _ _
                · have hneAddr : dstAddr pe' (blockIndex block_M bx'.val off') ≠
                      dstAddr pe' (blockIndex block_M bx'.val off) := by
                    intro hEq
                    obtain ⟨_, hidx⟩ := dstAddr_inj hEq
                    exact heqOff (blockIndex_inj hoff' hoff hidx).2
                  rw [show (launchCfg numBlocks block_M w).cells = w from rfl,
                    w.read_other _ _ _ _ hneAddr]
                  exact inv.written_eq pe' bx' off' hoff'
                    (by rw [atPC]; simp [writtenCount, dstAddr, blockIndex]; omega)
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne] at hlt
                have hneAddr : dstAddr pe' (blockIndex block_M bx'.val off') ≠
                    dstAddr pe (blockIndex block_M bx.val off) := by
                  intro hEq
                  obtain ⟨rfl, hidx⟩ := dstAddr_inj hEq
                  obtain ⟨hbxEq, _⟩ := blockIndex_inj hoff' hoff hidx
                  exact h ⟨rfl, Fin.ext hbxEq⟩
                rw [show (launchCfg numBlocks block_M w).cells = w from rfl,
                  w.read_other _ _ _ _ hneAddr]
                exact inv.written_eq pe' bx' off' hoff' hlt
            · intro pe' bx' off' hoff' hle
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self] at hle
                have hle' : off + 1 ≤ off' := by
                  have : writtenCount block_M bx'.val (some (.ready nextPC)) = off + 1 := hwcNext
                  exact this ▸ hle
                have hneAddr : dstAddr pe' (blockIndex block_M bx'.val off') ≠
                    dstAddr pe' (blockIndex block_M bx'.val off) := by
                  intro hEq
                  obtain ⟨_, hidx⟩ := dstAddr_inj hEq
                  have := (blockIndex_inj hoff' hoff hidx).2
                  omega
                rw [show (launchCfg numBlocks block_M w).cells = w from rfl,
                  w.read_other _ _ _ _ hneAddr]
                exact inv.unwritten_eq pe' bx' off' hoff'
                  (by rw [atPC]; simp [writtenCount, dstAddr, blockIndex]; omega)
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne] at hle
                have hneAddr : dstAddr pe' (blockIndex block_M bx'.val off') ≠
                    dstAddr pe (blockIndex block_M bx.val off) := by
                  intro hEq
                  obtain ⟨rfl, hidx⟩ := dstAddr_inj hEq
                  obtain ⟨hbxEq, _⟩ := blockIndex_inj hoff' hoff hidx
                  exact h ⟨rfl, Fin.ext hbxEq⟩
                rw [show (launchCfg numBlocks block_M w).cells = w from rfl,
                  w.read_other _ _ _ _ hneAddr]
                exact inv.unwritten_eq pe' bx' off' hoff' hle
            · intro addr hnot
              have hneAddr : addr ≠ dstAddr pe (blockIndex block_M bx.val off) := fun hEq =>
                hnot ⟨pe, bx.val, bx.isLt, off, hoff, hEq⟩
              rw [show (launchCfg numBlocks block_M w).cells = w from rfl,
                w.read_other _ _ _ _ hneAddr]
              exact inv.frame_eq addr hnot
    | waitFence =>
      cases events with
      | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
        cases rest with
        | nil =>
          cases fire with
          | fence =>
            have hbdg : ctaBudget block_M bx.val (some (.ready .done)) <
                ctaBudget block_M bx.val (c.pc (ctaAgent pe bx.val)) := by
              rw [atPC]; simp [ctaBudget]
            refine ⟨⟨inv.pending_empty, ?_, ?_, ?_, ?_, ?_, ?_, inv.frame_eq⟩,
              totalBudget_update_lt rfl hbdg⟩
            · intro occ hocc a tr
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h | rfl
              · exact inv.no_initiate occ h a tr
              · simp [Occurrence.event?]
            · intro pe' bx'
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩; simp only [Function.update_self]; exact .readyDone
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne]; exact inv.cta_pc pe' bx'
            · intro b hb
              simp only [Function.update_of_ne (hb pe bx)]; exact inv.other_none b hb
            · intro occ hocc p k m hacc
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h | rfl
              · exact inv.hist_valid occ h p k m hacc
              · simp [Occurrence.access, Event.accesses] at hacc
            · intro pe' bx' off' hoff' hlt
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self, writtenCount] at hlt
                exact inv.written_eq pe' bx' off' hoff' (by rw [atPC]; simpa [writtenCount] using hlt)
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne] at hlt
                exact inv.written_eq pe' bx' off' hoff' hlt
            · intro pe' bx' off' hoff' hle
              by_cases h : pe' = pe ∧ bx' = bx
              · rcases h with ⟨rfl, rfl⟩
                simp only [Function.update_self, writtenCount] at hle
                omega
              · have hne : ctaAgent pe' bx'.val ≠ ctaAgent pe bx.val := fun heq => by
                  obtain ⟨rfl, hbx⟩ := ctaAgent_inj heq; exact h ⟨rfl, Fin.ext hbx⟩
                simp only [Function.update_of_ne hne] at hle
                exact inv.unwritten_eq pe' bx' off' hoff' hle

private theorem ExecInv.run {numBlocks block_M : Nat} {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config PC}
    (r : Run (launchCfg numBlocks block_M w) ((launchCfg numBlocks block_M w).initial init) sched f) :
    ExecInv numBlocks block_M init f := by
  have go : ∀ {c u : Config PC} {cs},
      Run (launchCfg numBlocks block_M w) c cs u →
      ExecInv numBlocks block_M init c → ExecInv numBlocks block_M init u := by
    intro c u cs hrun
    induction hrun with
    | nil => exact id
    | cons mv _ ih => exact fun hi => ih (hi.step mv).1
  exact go r (ExecInv.init numBlocks block_M w init)

/-- Every active CTA in an `ExecInv` configuration can take an S4 step (no faults, no deadlocks). -/
private theorem ExecInv.can_step {numBlocks block_M : Nat} {w : CellWrites} {init : DistState}
    {c : Config PC} (inv : ExecInv numBlocks block_M init c) {a : Agent} {cur : Cursor PC}
    (hpc : c.pc a = some cur) :
    ∃ next, VeriTile.Dist.step (launchCfg numBlocks block_M w) c (.agent a) next := by
  obtain ⟨pe, bx, rfl⟩ := inv.agent_cases hpc
  have hph := inv.cta_pc pe bx
  rw [hpc] at hph
  have hnoPend : ∀ x : Emission, ¬ PendingFence c.toMachine x := by
    rintro x (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
      (rw [inv.pending_empty] at hold; cases hold)
  cases hph with
  | readyLoad off _ =>
    exact ⟨_, .segment hpc rfl rfl (by simp [launchCfg, idleSegment]) rfl⟩
  | readyStore off _ =>
    exact ⟨_, .segment hpc rfl rfl (by simp [launchCfg, idleSegment]) rfl⟩
  | readyFence =>
    exact ⟨_, .segment hpc rfl rfl (by simp [launchCfg, idleSegment]) rfl⟩
  | readyDone =>
    exact ⟨_, .segment hpc rfl rfl (by simp [launchCfg, idleSegment]) rfl⟩
  | waitLoad off _ =>
    refine ⟨_, .fire hpc (by intro x hx; simp at hx; subst hx; exact agent_within_self _)
      (.cons ?_ ?_ (hnoPend _) (.load _ _ _) (.nil _))⟩
    · intro k p m hp
      simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨trivial, Or.inr rfl⟩
    · intro k p m _; exact inv.no_inFlight p
  | waitStore off _ =>
    refine ⟨_, .fire hpc (by intro x hx; simp at hx; subst hx; exact agent_within_self _)
      (.cons ?_ ?_ (hnoPend _) (.store _ _ _ _) (.nil _))⟩
    · intro k p m hp
      simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨trivial, Or.inr rfl⟩
    · intro k p m _; exact inv.no_inFlight p
  | waitFence =>
    refine ⟨_, .fire hpc (by intro x hx; simp at hx; subst hx; exact agent_within_self _)
      (.cons (by intro k p m hp; simp [Event.accesses] at hp)
        (by intro k p m hp; simp [Event.accesses] at hp)
        (hnoPend _) (.fence _ _) (.nil _))⟩

/-- Closed-form polynomial step bound for every finite S4 run of `launchCfg`. -/
theorem run_length_le_closed (numBlocks block_M : Nat) (w : CellWrites) (init : DistState)
    {sched : Schedule} {f : Config PC}
    (r : Run (launchCfg numBlocks block_M w) ((launchCfg numBlocks block_M w).initial init) sched f) :
    sched.length ≤ 2 * numBlocks * (4 * block_M + 3) := by
  have hbdg : sched.length ≤ totalBudget numBlocks block_M ((launchCfg numBlocks block_M w).initial init) :=
    Run.length_le_of_decreasing
      (fun s n => ExecInv numBlocks block_M init s ∧ totalBudget numBlocks block_M s = n)
      (fun {s n c t} hI hst => by
        obtain ⟨hinv', hlt⟩ := hI.1.step hst
        exact ⟨totalBudget numBlocks block_M t, hI.2 ▸ hlt, hinv', rfl⟩)
      r ⟨ExecInv.init numBlocks block_M w init, rfl⟩
  have hinit : totalBudget numBlocks block_M ((launchCfg numBlocks block_M w).initial init) ≤
      2 * numBlocks * (4 * block_M + 3) := by
    have hcell : ∀ pe : Fin 2, ∀ bx : Fin numBlocks,
        ctaBudget block_M bx.val (((launchCfg numBlocks block_M w).initial init).pc (ctaAgent pe bx.val)) ≤
          4 * block_M + 3 := by
      intro pe bx
      simp only [Launch.initial, launchCfg, startPC, ctaAgent, pe.isLt, bx.isLt, dite_true, ite_true]
      split <;> simp [ctaBudget]
    calc totalBudget numBlocks block_M ((launchCfg numBlocks block_M w).initial init)
        ≤ Finset.univ.sum fun _ : Fin 2 => Finset.univ.sum fun _ : Fin numBlocks =>
            4 * block_M + 3 :=
          Finset.sum_le_sum fun pe _ => Finset.sum_le_sum fun bx _ => hcell pe bx
      _ = 2 * numBlocks * (4 * block_M + 3) := by simp [Nat.mul_assoc]
  exact Nat.le_trans hbdg hinit

/-- Zero-race theorem: every reachable execution of `launchCfg` is data-race-free
(zero `CountingEdge`s, pure disjointness + intra-CTA program order). -/
theorem launchCfg_drf (numBlocks block_M : Nat) (w : CellWrites) (init : DistState) :
    DRF (launchCfg numBlocks block_M w) init := by
  intro sched f r
  have inv := ExecInv.run r
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, hax, hay, hwr, _, hnohb⟩
  have hxMem : x ∈ f.history := List.mem_of_getElem? hx
  have hyMem : y ∈ f.history := List.mem_of_getElem? hy
  rcases inv.hist_valid x hxMem p k m hax with
    ⟨rfl, pe₁, idx₁, rfl⟩ | ⟨rfl, pe₁, bx₁, hbx₁, off₁, hoff₁, rfl, hpx⟩
  · rcases inv.hist_valid y hyMem _ k' m' hay with
      ⟨rfl, _, _, _⟩ | ⟨rfl, pe₂, bx₂, _, off₂, _, hEq, _⟩
    · simp [AccessKind.writes] at hwr
    · exact srcAddr_ne_dstAddr pe₁ pe₂ idx₁ _ hEq
  · rcases inv.hist_valid y hyMem _ k' m' hay with
      ⟨rfl, pe₂, idx₂, hEq⟩ | ⟨rfl, pe₂, bx₂, _, off₂, hoff₂, hEq, hpy⟩
    · exact srcAddr_ne_dstAddr pe₂ pe₁ idx₂ _ hEq.symm
    · obtain ⟨rfl, hidx⟩ := dstAddr_inj hEq
      obtain ⟨rfl, _⟩ := blockIndex_inj hoff₁ hoff₂ hidx
      exact hnohb (.single ⟨x, y, hx, hy, hij, Or.inl ⟨ctaAgent pe₁ bx₁, hpx, hpy⟩⟩)

/-- Fault freedom for every reachable configuration of `launchCfg`. -/
theorem launchCfg_noFault (numBlocks block_M : Nat) (w : CellWrites) (init : DistState) :
    ∀ sched f, Run (launchCfg numBlocks block_M w)
      ((launchCfg numBlocks block_M w).initial init) sched f →
      ¬ Fault (launchCfg numBlocks block_M w) f := by
  intro sched f r
  have inv := ExecInv.run r
  rintro (⟨a, cur, hpc, hnostep, _⟩ | ⟨o, ho, _⟩)
  · exact hnostep (inv.can_step hpc)
  · rw [inv.pending_empty] at ho; cases ho

/-- Progress from every reachable prefix for `launchCfg`. -/
theorem launchCfg_canCompleteFromEveryPrefix (numBlocks block_M : Nat) (w : CellWrites)
    (init : DistState) :
    CanCompleteFromEveryPrefix (launchCfg numBlocks block_M w) init := by
  refine canComplete_of_bounded (2 * numBlocks * (4 * block_M + 3))
    (fun _ _ r => run_length_le_closed numBlocks block_M w init r) ?_
  intro sched f r hterm
  have inv := ExecInv.run r
  refine ⟨?_, ?_⟩
  · intro a
    cases hpc : f.pc a with
    | none => rfl
    | some cur =>
      obtain ⟨next, hst⟩ := inv.can_step hpc
      exact (hterm (.agent a) next hst).elim
  · intro o ho
    rw [inv.pending_empty] at ho; cases ho

/-- Existential completion witness for `launchCfg`. -/
theorem launchCfg_completes (numBlocks block_M : Nat) (w : CellWrites) (init : DistState) :
    Completes (launchCfg numBlocks block_M w) init := by
  obtain ⟨sched, final, hrun, hdone⟩ :=
    launchCfg_canCompleteFromEveryPrefix numBlocks block_M w init [] _ (.nil _)
  exact ⟨sched, final, hrun, hdone, launchCfg_drf numBlocks block_M w init sched final hrun⟩

/-- Functional postcondition for an `M`-element two-rank P2P pull:
every `dst[i]` (`i < M`) on rank `pe : Fin 2` equals `src[i]` from peer `pe ^ 1`,
and every cell outside `{dst[i] | pe : Fin 2, i < M}` retains its initial value. -/
def Post (M : Nat) (init : DistState) (final : Config PC) : Prop :=
  (∀ pe : Fin 2, ∀ i < M,
    final.mem.cell (dstAddr pe i) = init.cell (srcAddr (peer pe) i)) ∧
  (∀ addr, (∀ pe : Fin 2, ∀ i < M, addr ≠ dstAddr pe i) →
    final.mem.cell addr = init.cell addr)

/-- Headline universal S4 correctness bundle for TileScale `_kernel_get_block`.
Parametric in arbitrary `M`, `numBlocks`, `block_M > 0` with `M = numBlocks * block_M`,
arbitrary `w : CellWrites`, and arbitrary initial buffers `init : DistState`. -/
theorem tilescale_p2p_get_block_correct (M numBlocks block_M : Nat)
    (hb : 0 < block_M) (hM : M = numBlocks * block_M)
    (w : CellWrites) (init : DistState) :
    let l := launch numBlocks block_M w
    ceildiv M block_M = numBlocks ∧
    l.reach = .global ∧
    SoundLaunch l ∧
    DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    Safe l init ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init ∧
    ImplementsAll l init (Post M init) ∧
    (∀ sched f, Run l (l.initial init) sched f →
      sched.length ≤ 2 * numBlocks * (4 * block_M + 3)) := by
  intro l
  have hSound := launchCfg_sound numBlocks block_M w
  have hDRF := launchCfg_drf numBlocks block_M w init
  have hNoFault := launchCfg_noFault numBlocks block_M w init
  have hSafe : Safe l init := ⟨hSound, hDRF, hNoFault⟩
  have hImpl : ImplementsAll l init (Post M init) := by
    refine ⟨hSafe, fun sched final hrun hdone => ?_⟩
    have inv := ExecInv.run hrun
    constructor
    · intro pe i hi
      rw [hM] at hi
      let bx : Fin numBlocks := ⟨i / block_M, (Nat.div_lt_iff_lt_mul hb).mpr hi⟩
      let off : Nat := i % block_M
      have hoff : off < block_M := Nat.mod_lt i hb
      have hidx : blockIndex block_M bx.val off = i := by
        dsimp only [blockIndex, bx, off]
        rw [Nat.mul_comm (i / block_M) block_M]
        exact Nat.div_add_mod i block_M
      rw [← hidx]
      have hnone : final.pc (ctaAgent pe bx.val) = none := hdone.1 (ctaAgent pe bx.val)
      exact inv.written_eq pe bx off hoff (by rw [hnone]; exact hoff)
    · intro addr hnot
      apply inv.frame_eq addr
      rintro ⟨pe, bx, hbx, off, hoff, rfl⟩
      have hlt : blockIndex block_M bx off < M := by
        rw [hM]
        have h1 : (bx + 1) * block_M ≤ numBlocks * block_M := Nat.mul_le_mul_right block_M hbx
        have h2 : bx * block_M + off < (bx + 1) * block_M := by
          rw [Nat.add_mul, Nat.one_mul]; exact Nat.add_lt_add_left hoff _
        exact Nat.lt_of_lt_of_le h2 h1
      exact hnot pe (blockIndex block_M bx off) hlt rfl
  exact ⟨hM ▸ ceildiv_mul_exact hb, rfl, hSound, hDRF, hNoFault, hSafe,
    launchCfg_canCompleteFromEveryPrefix numBlocks block_M w init,
    launchCfg_completes numBlocks block_M w init,
    hImpl, fun _ _ r => run_length_le_closed numBlocks block_M w init r⟩

/-- Schedule-independent determinism: every completed run of `launch` produces the exact
same physical `MemCell` at every address. -/
theorem launch_complete_cell_eq (M numBlocks block_M : Nat)
    (hb : 0 < block_M) (hM : M = numBlocks * block_M)
    (w : CellWrites) (init : DistState)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config PC}
    (hrun₁ : Run (launch numBlocks block_M w) ((launch numBlocks block_M w).initial init) sched₁ f₁)
    (hdone₁ : Complete f₁)
    (hrun₂ : Run (launch numBlocks block_M w) ((launch numBlocks block_M w).initial init) sched₂ f₂)
    (hdone₂ : Complete f₂) :
    f₁.mem.cell = f₂.mem.cell := by
  have hImpl := (tilescale_p2p_get_block_correct M numBlocks block_M hb hM w init).2.2.2.2.2.2.2.2.1
  obtain ⟨hCopy₁, hFrame₁⟩ := hImpl.2 sched₁ f₁ hrun₁ hdone₁
  obtain ⟨hCopy₂, hFrame₂⟩ := hImpl.2 sched₂ f₂ hrun₂ hdone₂
  funext addr
  by_cases h : ∃ pe : Fin 2, ∃ i < M, addr = dstAddr pe i
  · rcases h with ⟨pe, i, hi, rfl⟩
    rw [hCopy₁ pe i hi, hCopy₂ pe i hi]
  · push Not at h
    rw [hFrame₁ addr h, hFrame₂ addr h]

/-! ## 6. Single-change negative controls -/

/-- Negative control 1 (symbolic): dropping one CTA (`numBlocks - 1` instead of `numBlocks`)
preserves `SoundLaunch` and `Completes`, yet leaves the entire tail block
`[(numBlocks - 1) * block_M, numBlocks * block_M)` uncopied, breaking `ImplementsAll`
whenever the tail block differs from the peer's `src`. -/
theorem droppedCta_fails_implementsAll (numBlocks block_M : Nat)
    (hn : 0 < numBlocks) (hb : 0 < block_M) (w : CellWrites) (init : DistState)
    (pe : Fin 2)
    (hdiff : init.cell (dstAddr pe ((numBlocks - 1) * block_M)) ≠
             init.cell (srcAddr (peer pe) ((numBlocks - 1) * block_M))) :
    let lBad := launchCfg (numBlocks - 1) block_M w
    SoundLaunch lBad ∧
    Completes lBad init ∧
    (∀ sched final, Run lBad (lBad.initial init) sched final → Complete final →
      final.mem.cell (dstAddr pe ((numBlocks - 1) * block_M)) =
        init.cell (dstAddr pe ((numBlocks - 1) * block_M)) ∧
      ¬ Post (numBlocks * block_M) init final) ∧
    ¬ ImplementsAll lBad init (Post (numBlocks * block_M) init) := by
  intro lBad
  have hSound := launchCfg_sound (numBlocks - 1) block_M w
  have hComp := launchCfg_completes (numBlocks - 1) block_M w init
  have htailLt : (numBlocks - 1) * block_M < numBlocks * block_M :=
    Nat.mul_lt_mul_of_pos_right (by omega) hb
  have hnotTouched : ¬ IsTouched (numBlocks - 1) block_M (dstAddr pe ((numBlocks - 1) * block_M)) := by
    rintro ⟨pe', bx, hbx, off, hoff, hEq⟩
    obtain ⟨_, hidx⟩ := dstAddr_inj hEq
    have hidx' : blockIndex block_M (numBlocks - 1) 0 = blockIndex block_M bx off := by
      simpa [blockIndex] using hidx
    have hbxEq := (blockIndex_inj hb hoff hidx').1
    omega
  have hall : ∀ sched final, Run lBad (lBad.initial init) sched final → Complete final →
      final.mem.cell (dstAddr pe ((numBlocks - 1) * block_M)) =
        init.cell (dstAddr pe ((numBlocks - 1) * block_M)) ∧
      ¬ Post (numBlocks * block_M) init final := by
    intro sched final hrun _
    have inv := ExecInv.run hrun
    have hstale := inv.frame_eq _ hnotTouched
    refine ⟨hstale, fun hPost => ?_⟩
    have hcopied := hPost.1 pe ((numBlocks - 1) * block_M) htailLt
    exact hdiff (hstale.symm.trans hcopied)
  refine ⟨hSound, hComp, hall, fun hImpl => ?_⟩
  obtain ⟨sched, final, hrun, hdone, _⟩ := hComp
  exact (hall sched final hrun hdone).2 (hImpl.2 sched final hrun hdone)

/-- Negative control 2a (symbolic): when `block_M ∤ M` (`M % block_M ≠ 0`), launching
`ceildiv M block_M` CTAs with unclamped `size = block_M` (matching `_kernel_get_block`)
overwrites out-of-range cell `dst[M]`, violating the `M`-element frame condition in `Post M`
and breaking `ImplementsAll` whenever `init.dst[M] ≠ init.src[M]`. -/
theorem misaligned_ceildiv_overwrites_oob (M block_M : Nat)
    (hb : 0 < block_M) (hmod : M % block_M ≠ 0) (w : CellWrites) (init : DistState)
    (pe : Fin 2)
    (hdiff : init.cell (dstAddr pe M) ≠ init.cell (srcAddr (peer pe) M)) :
    let grid := ceildiv M block_M
    let lBad := launchCfg grid block_M w
    M < grid * block_M ∧
    SoundLaunch lBad ∧
    Completes lBad init ∧
    (∀ sched final, Run lBad (lBad.initial init) sched final → Complete final →
      final.mem.cell (dstAddr pe M) = init.cell (srcAddr (peer pe) M) ∧
      ¬ Post M init final) ∧
    ¬ ImplementsAll lBad init (Post M init) := by
  intro grid lBad
  have hMlt : M < grid * block_M := by
    have hrem : 0 < M % block_M := Nat.pos_of_ne_zero hmod
    have hremLt : M % block_M < block_M := Nat.mod_lt M hb
    have hdm := Nat.div_add_mod M block_M
    have hceildiv : grid = M / block_M + 1 := by
      dsimp only [grid, ceildiv]
      have h1 : M + block_M - 1 = block_M * (M / block_M) + (M % block_M + block_M - 1) := by omega
      rw [h1, Nat.mul_add_div hb]
      have h2 : (M % block_M + block_M - 1) / block_M = 1 := by
        have ha : M % block_M + block_M - 1 = block_M * 1 + (M % block_M - 1) := by omega
        rw [ha, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega : M % block_M - 1 < block_M)]
      omega
    rw [hceildiv, Nat.add_mul, Nat.one_mul, Nat.mul_comm (M / block_M) block_M]
    omega
  have hComp := launchCfg_completes grid block_M w init
  have hall : ∀ sched final, Run lBad (lBad.initial init) sched final → Complete final →
      final.mem.cell (dstAddr pe M) = init.cell (srcAddr (peer pe) M) ∧
      ¬ Post M init final := by
    intro sched final hrun hdone
    have hImplFull := (tilescale_p2p_get_block_correct (grid * block_M) grid block_M hb rfl w init).2.2.2.2.2.2.2.2.1
    have hOob : final.mem.cell (dstAddr pe M) = init.cell (srcAddr (peer pe) M) :=
      (hImplFull.2 sched final hrun hdone).1 pe M hMlt
    refine ⟨hOob, fun hPost => ?_⟩
    have hFrame : final.mem.cell (dstAddr pe M) = init.cell (dstAddr pe M) :=
      hPost.2 (dstAddr pe M) (fun pe' i hi hEq => by
        obtain ⟨_, hidx⟩ := dstAddr_inj hEq; omega)
    exact hdiff (hFrame.symm.trans hOob)
  refine ⟨hMlt, launchCfg_sound grid block_M w, hComp, hall, fun hImpl => ?_⟩
  obtain ⟨sched, final, hrun, hdone, _⟩ := hComp
  exact (hall sched final hrun hdone).2 (hImpl.2 sched final hrun hdone)

/-- Negative control 2b (symbolic): when `block_M ∤ M` (`M % block_M ≠ 0`), truncating
the grid to `M / block_M` CTAs leaves tail element `M - 1` uncovered and stale, breaking
`ImplementsAll` whenever `init.dst[M - 1] ≠ init.src[M - 1]`. -/
theorem misaligned_floordiv_misses_tail (M block_M : Nat)
    (_hb : 0 < block_M) (hmod : M % block_M ≠ 0) (w : CellWrites) (init : DistState)
    (pe : Fin 2)
    (hdiff : init.cell (dstAddr pe (M - 1)) ≠ init.cell (srcAddr (peer pe) (M - 1))) :
    let grid := M / block_M
    let lBad := launchCfg grid block_M w
    grid * block_M < M ∧
    SoundLaunch lBad ∧
    Completes lBad init ∧
    (∀ sched final, Run lBad (lBad.initial init) sched final → Complete final →
      final.mem.cell (dstAddr pe (M - 1)) = init.cell (dstAddr pe (M - 1)) ∧
      ¬ Post M init final) ∧
    ¬ ImplementsAll lBad init (Post M init) := by
  intro grid lBad
  have hMpos : 0 < M := by
    by_contra h0
    have hMeq : M = 0 := by omega
    rw [hMeq, Nat.zero_mod] at hmod
    exact hmod rfl
  have hlt : grid * block_M < M := by
    have hdm := Nat.div_add_mod M block_M
    have hrem : 0 < M % block_M := Nat.pos_of_ne_zero hmod
    dsimp only [grid]; rw [Nat.mul_comm]; omega
  have hComp := launchCfg_completes grid block_M w init
  have hnotTouched : ¬ IsTouched grid block_M (dstAddr pe (M - 1)) := by
    rintro ⟨pe', bx, hbx, off, hoff, hEq⟩
    obtain ⟨_, hidx⟩ := dstAddr_inj hEq
    have h1 : (bx + 1) * block_M ≤ grid * block_M := Nat.mul_le_mul_right block_M hbx
    have h2 : blockIndex block_M bx off < (bx + 1) * block_M := by
      unfold blockIndex; rw [Nat.add_mul, Nat.one_mul]; exact Nat.add_lt_add_left hoff _
    omega
  have hall : ∀ sched final, Run lBad (lBad.initial init) sched final → Complete final →
      final.mem.cell (dstAddr pe (M - 1)) = init.cell (dstAddr pe (M - 1)) ∧
      ¬ Post M init final := by
    intro sched final hrun _
    have inv := ExecInv.run hrun
    have hstale := inv.frame_eq _ hnotTouched
    refine ⟨hstale, fun hPost => ?_⟩
    have hcopied := hPost.1 pe (M - 1) (by omega)
    exact hdiff (hstale.symm.trans hcopied)
  refine ⟨hlt, launchCfg_sound grid block_M w, hComp, hall, fun hImpl => ?_⟩
  obtain ⟨sched, final, hrun, hdone, _⟩ := hComp
  exact (hall sched final hrun hdone).2 (hImpl.2 sched final hrun hdone)

/-! ## 7. Concrete non-vacuity witness (`M = 4`, `block_M = 2`, 2 ranks) -/

/-- Concrete initial two-rank memory with distinct values in rank 0 `src`, rank 1 `src`,
and zeroed `dst` buffers on both ranks. -/
def witnessInit : DistState where
  numRanks := 2
  cell addr :=
    if addr.region = "src" then
      match addr.space with
      | .global 0 => .of .nat (100 + addr.offset)
      | .global 1 => .of .nat (200 + addr.offset)
      | _ => .of .nat 0
    else .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Concrete non-vacuity witness: instantiates `tilescale_p2p_get_block_correct` at
`M = 4, numBlocks = 2, block_M = 2` on `Examples.writes` and `witnessInit`, exhibiting
a completed run where rank 0 receives `[200, 201, 202, 203]`, rank 1 receives
`[100, 101, 102, 103]`, and `dst[4]` stays `0`, while dropping CTA 1 leaves `dst[2]`
at `0` and breaks `ImplementsAll`. -/
theorem concrete_nonvacuity_witness :
    let l := launch 2 2 Examples.writes
    (∃ sched final, Run l (l.initial witnessInit) sched final ∧ Complete final ∧
      final.mem.cell (dstAddr ⟨0, by decide⟩ 0) = .of .nat 200 ∧
      final.mem.cell (dstAddr ⟨0, by decide⟩ 3) = .of .nat 203 ∧
      final.mem.cell (dstAddr ⟨1, by decide⟩ 0) = .of .nat 100 ∧
      final.mem.cell (dstAddr ⟨1, by decide⟩ 3) = .of .nat 103 ∧
      final.mem.cell (dstAddr ⟨0, by decide⟩ 4) = .of .nat 0) ∧
    ¬ ImplementsAll (launchCfg 1 2 Examples.writes) witnessInit (Post 4 witnessInit) ∧
    ¬ ImplementsAll (launchCfg (ceildiv 5 2) 2 Examples.writes) witnessInit (Post 5 witnessInit) := by
  intro l
  have hMain := tilescale_p2p_get_block_correct 4 2 2 (by decide) rfl Examples.writes witnessInit
  obtain ⟨_, _, _, _, _, _, _, hComp, hImpl, _⟩ := hMain
  obtain ⟨sched, final, hrun, hdone, _⟩ := hComp
  obtain ⟨hCopy, hFrame⟩ := hImpl.2 sched final hrun hdone
  refine ⟨⟨sched, final, hrun, hdone, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · simpa [witnessInit, srcAddr, peer] using hCopy ⟨0, by decide⟩ 0 (by decide)
  · simpa [witnessInit, srcAddr, peer] using hCopy ⟨0, by decide⟩ 3 (by decide)
  · simpa [witnessInit, srcAddr, peer] using hCopy ⟨1, by decide⟩ 0 (by decide)
  · simpa [witnessInit, srcAddr, peer] using hCopy ⟨1, by decide⟩ 3 (by decide)
  · have hf := hFrame (dstAddr ⟨0, by decide⟩ 4) (fun pe i hi hEq => by
      obtain ⟨_, hidx⟩ := dstAddr_inj hEq; omega)
    simpa [witnessInit, dstAddr] using hf
  · exact (droppedCta_fails_implementsAll 2 2 (by decide) (by decide) Examples.writes witnessInit
      ⟨0, by decide⟩ (by
        intro h; have := congrArg (·.readAs .nat) h
        simp [witnessInit, dstAddr, srcAddr, peer, MemCell.readAs, MemCell.of] at this)).2.2.2
  · exact (misaligned_ceildiv_overwrites_oob 5 2 (by decide) (by decide) Examples.writes witnessInit
      ⟨0, by decide⟩ (by
        intro h; have := congrArg (·.readAs .nat) h
        simp [witnessInit, dstAddr, srcAddr, peer, MemCell.readAs, MemCell.of] at this)).2.2.2.2

/-! ## 8. Axiom and trust-assumption audits -/

#axiomsClean ceildiv_mul_exact
#axiomsClean blockIndex_inj
#axiomsClean blockPartition_unique
#axiomsClean peer_val_eq_xor
#axiomsClean stepNext_matches_program_lowering
#axiomsClean launchCfg_sound
#axiomsClean run_length_le_closed
#axiomsClean launchCfg_drf
#axiomsClean launchCfg_noFault
#axiomsClean launchCfg_canCompleteFromEveryPrefix
#axiomsClean launchCfg_completes
#axiomsClean tilescale_p2p_get_block_correct
#axiomsClean launch_complete_cell_eq
#axiomsClean droppedCta_fails_implementsAll
#axiomsClean misaligned_ceildiv_overwrites_oob
#axiomsClean misaligned_floordiv_misses_tail
#axiomsClean concrete_nonvacuity_witness

/--
info: Trust assumptions used by tilescale_p2p_get_block_correct:
  none
-/
#guard_msgs in #print_trust_assumptions tilescale_p2p_get_block_correct

/--
info: Trust assumptions used by stepNext_matches_program_lowering:
  none
-/
#guard_msgs in #print_trust_assumptions stepNext_matches_program_lowering

/--
info: Trust assumptions used by droppedCta_fails_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions droppedCta_fails_implementsAll

/--
info: Trust assumptions used by misaligned_ceildiv_overwrites_oob:
  none
-/
#guard_msgs in #print_trust_assumptions misaligned_ceildiv_overwrites_oob

/--
info: Trust assumptions used by concrete_nonvacuity_witness:
  none
-/
#guard_msgs in #print_trust_assumptions concrete_nonvacuity_witness

end VeriTile.Bench.TileScaleP2P
