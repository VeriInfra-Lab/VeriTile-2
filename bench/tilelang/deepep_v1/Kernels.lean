import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Spec.MoE
import VeriTile.Triton.Float.BitValue
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # DeepEP v1 Intranode Dispatch Path (TileScale `9ba8a605`, Part 1 — `#179`)

Hand-written Lean transcription and S2 primitive-lowering proofs for the DeepEP v1
intranode normal-mode dispatch path pinned at
`tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`,
`examples/distributed/deepseek_deepep/intranode/dispatch.py` (abbreviated `DD`):
- K23 `notify_dispatch_main` (`DD:37-120`)
- K24 `cached_notify_dispatch_main` (`DD:192-210`)
- K25 `dispatch_main` (`DD:270-516`)
- K26 `cached_dispatch_main` (`DD:547-747`)

## Transcription & Pin Disclosure
- **TileScale admission (`#1606`) landed on 2026-12-20 via #2375 (`71e71457` surface), but there
  is no lowering from an admitted program to a `Dist.Launch`**, so this module is a hand-written
  Lean transcription checked against the pinned `9ba8a605` source metadata and line
  citations (`documents/dist/DeepEPInventory.md`, `documents/dist/EventControlFlow.md`,
  `documents/dist/TileScaleSubset.md`, `experiments/interp_gpu/deepep_v1/DispatchVariant.md`,
  `experiments/interp_gpu/deepep_v1/dispatch-release.patch`, and
  `experiments/interp_gpu/deepep_v1/source-sha256.json`).
- **Pinned digests (`source-sha256.json`):**
  - Original `intranode/dispatch.py`:
    `39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb`
  - Patched `intranode/dispatch.py` (`dispatch-release.patch`, `deepep-v1-variant-intranode-001`):
    `702ab6eea39a1888f34bee2134641e4dbf3fe659a710820634c62361b7897cd4`
- **Source-reading bridge (`A6` / `A10`):** The `9ba8a605` waits take no
  `scope`/`semantics`; the lemmas use the A6 reading (`"sys"`, `"acquire"`) and the
  `71e7145` rows, which rests on A10 (`deepep_v1_calls_read_by_main_rows`) in prose
  only. A10 is not a Lean hypothesis here, so `#print_trust_assumptions` does not
  list it.

## Stated Boundary: `T.barrier_blocks` Missing Exit Acquire (E-TS8 / E-TS19)
- Per owner list 46 item 5 (`#2134`), K22–K28 are stated boundaries.
- **No proof in this package depends on an exit acquire on `T.barrier_blocks`
  (`DD:70`, `DD:99`, `DD:208`).** Below, `notify_barrier_blocks_no_exit_acquire`
  proves that `Rows.TileScale.«barrier_blocks»` lowers its exit wait to `.plain`
  and therefore forms no `SyncEdge` on exit; `notify_barrier_blocks_in_noCounterpart`
  records its membership in `Scale.Comm.noCounterpart`.

## Arbitrary-Address Scope Note
All `*_lower` lemmas in this module hold for arbitrary resolved addresses `p : Addr`
(and arbitrary `args : Primitive.Args`). Concrete address wiring for the two-rank
dispatch witness lives in `bench/tilelang/deepep_v1/DispatchContract.lean`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1

open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang.Scale
open VeriTile.Triton

/-! ## 1. Pinned Source Constants -/

/-- Pinned TileScale commit for the DeepEP v1 intranode port. -/
def tileScalePinCommit : String :=
  "9ba8a605d347f600a95d0275e2639cb00122c084"

/-- SHA-256 of unmodified `intranode/dispatch.py` at `9ba8a605`. -/
def dispatchOriginalSha256 : String :=
  "39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb"

/-- SHA-256 of patched `intranode/dispatch.py` (`dispatch-release.patch`). -/
def dispatchRepairedSha256 : String :=
  "702ab6eea39a1888f34bee2134641e4dbf3fe659a710820634c62361b7897cd4"

/-! ## 2. K23 / K24 Notify Boundary (`DD:37-120`, `DD:192-210`) -/

/-- `T.sync_blocks(barrier_signal)` at K23 `DD:61` and K24 `DD:201` lowers to a
rendezvous with `.plain` arrival and `.plain` exit (no memory ordering in either
direction, E-TS7/E-TS8). -/
theorem notify_sync_blocks_lower (args : Args) (he : 0 < args.epoch) (hc : 0 < args.count) :
    Rows.TileScale.«sync_blocks».instantiate args =
      some (.barrier
        (.bump ⟨.rendezvous (4 * args.key + 2), .add, 1, .plain⟩)
        (.wait (.rendezvous (4 * args.key + 2)) .ge (args.epoch * args.count) .plain)
        Bool.false) := by
  obtain ⟨e, he'⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt he)
  obtain ⟨c, hc'⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hc)
  cases args
  simp only at he' hc'
  subst he'
  subst hc'
  rfl

/-- `T.barrier_blocks(barrier_signal)` at K23 `DD:70, 99` and K24 `DD:208` lowers to a
rendezvous with `.atomic .sys .release` on entry and **`.plain`** (no acquire) on exit
(E-TS7, E-TS8, E-TS19). -/
theorem notify_barrier_blocks_lower (args : Args) (he : 0 < args.epoch) (hc : 0 < args.count) :
    Rows.TileScale.«barrier_blocks».instantiate args =
      some (.barrier
        (.bump ⟨.rendezvous (4 * args.key + 2), .add, 1, .atomic .sys .release⟩)
        (.wait (.rendezvous (4 * args.key + 2)) .ge (args.epoch * args.count) .plain)
        Bool.false) := by
  obtain ⟨e, he'⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt he)
  obtain ⟨c, hc'⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hc)
  cases args
  simp only at he' hc'
  subst he'
  subst hc'
  rfl

/-- Stated boundary: both `T.sync_blocks` and `T.barrier_blocks` lie in
`Scale.Comm.noCounterpart` (no Triton-distributed / SHMEM barrier counterpart). -/
theorem notify_barrier_blocks_in_noCounterpart :
    Rows.TileScale.«sync_blocks» ∈ Comm.noCounterpart ∧
    Rows.TileScale.«barrier_blocks» ∈ Comm.noCounterpart := by
  simp [Comm.noCounterpart]

/-- **Negative control (E-TS8 / E-TS19 stated boundary):** the exit event of
`T.barrier_blocks` (`DD:70`, `DD:99`, `DD:208`) has `.plain` mode and therefore
forms **no `SyncEdge`** with any releasing event, for any reach, cell, or agents.
No proof in this package assumes or relies on an exit acquire on `T.barrier_blocks`. -/
theorem notify_barrier_blocks_no_exit_acquire (reach : ShmemReach) (q : Addr)
    (key epoch count : Nat) (x : Agent × Event) (b : Agent) :
    ¬ SyncEdge reach q x
        (b, .wait (.rendezvous (4 * key + 2)) .ge (epoch * count) .plain) :=
  not_syncEdge_of_plain (c := .rendezvous (4 * key + 2)) (Or.inr rfl)

/-- **Negative control (E-TS8):** `T.sync_blocks` (`DD:61`, `DD:201`) forms no
`SyncEdge` on arrival or exit. -/
theorem notify_sync_blocks_no_syncEdge (reach : ShmemReach) (q : Addr)
    (key epoch count : Nat) (a b : Agent) (x y : Agent × Event) :
    ¬ SyncEdge reach q (a, .bump ⟨.rendezvous (4 * key + 2), .add, 1, .plain⟩) y ∧
    ¬ SyncEdge reach q x (b, .wait (.rendezvous (4 * key + 2)) .ge (epoch * count) .plain) :=
  ⟨not_syncEdge_of_plain (c := .rendezvous (4 * key + 2)) (Or.inl rfl),
   not_syncEdge_of_plain (c := .rendezvous (4 * key + 2)) (Or.inr rfl)⟩

/-! ## 3. K25 / K26 Offset Handshake (`DD:314, 316, 431–434` and `DD:584, 586, 673–676`) -/

/-- Sender offset store (`DD:314, 316` in K25; `DD:584, 586` in K26):
`T.st(channel_{start,end}_offset[...], ..., scope="sys", sem="relaxed", dst_pe=...)`
lowers to `.access .store p (.atomic .sys .relaxed)` for arbitrary address `p`. -/
theorem dispatch_offset_store_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed" { args with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .relaxed)]]) :=
  rfl

/-- Receiver offset wait (`DD:431, 433` in K25; `DD:673, 675` in K26):
`T.wait_ne(channel_{start,end}_offset[...], 0)` under A6 (`scope="sys"`, `semantics="acquire"`)
lowers to `.wait (.word p) .ne 0 (.atomic .sys .acquire)` for arbitrary address `p`. -/
theorem dispatch_offset_wait_ne_lower (args : Args) (p : Addr) :
    Comm.lowerWait .ne "sys" "acquire" { args with word := p, value := 0 } =
      some (.events [.wait (.word p) .ne 0 (.atomic .sys .acquire)]) :=
  Comm.lowerWait_eq (scope := "sys") (semantics := "acquire") (m := .atomic .sys .acquire) rfl .ne _

/-- `T.wait_ne` has no `dl.wait` counterpart (`Scale.Comm.wait_other_no_dl`). -/
theorem dispatch_offset_wait_ne_no_dl (args : Args) (p : Addr) (w : Frontend.TritonDist.DL.Wait)
    (reading : Frontend.TritonDist.DL.WaitReading) (i : Fin w.count) :
    Comm.lowerWait .ne "sys" "acquire" { args with word := p, value := 0 } ≠
      some (.events [w.event reading i]) :=
  Comm.wait_other_no_dl (rel := .ne) rfl "sys" "acquire" { args with word := p, value := 0 } w reading i

/-- Unmodified receiver volatile offset load (`DD:432, 434` in K25; `DD:674, 676` in K26):
at `9ba8a605`, omitting `scope` defaults to `scope="gpu"`, so under A7
`T.ld(..., sem="volatile")` lowers to `.access .load p (.atomic .gpu .relaxed)` for arbitrary `p`. -/
theorem dispatch_offset_ld_unmodified_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile" { args with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .gpu .relaxed)]]) :=
  rfl

/-- Repaired receiver volatile offset load (`dispatch-release.patch` at `DD:432, 434, 674, 676`):
explicit `scope="sys"` lowers `T.ld(..., sem="volatile", scope="sys")` to
`.access .load p (.atomic .sys .relaxed)` for arbitrary address `p`. -/
theorem dispatch_offset_ld_repaired_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile" { args with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .sys .relaxed)]]) :=
  rfl

/-- **Negative control (a) — unmodified `scope="gpu"` offset load:**
Across distinct ranks (`a.rankOf ≠ b.rankOf`), the unmodified `scope="gpu"` volatile load
(`DD:432, 434, 674, 676`) conflicts with the sender's `scope="sys"` offset store
(`DD:314, 316, 584, 586`) under the A7 source model (ML2 notes the PTX template lowers both
scopes to `ld.volatile.global`), AND forms **no cross-rank `SyncEdge`** with any event. -/
theorem dispatch_offset_ld_unmodified_cross_rank_negative
    (reach : ShmemReach) (p q : Addr) (a b : Agent) (hne : a.rankOf ≠ b.rankOf) (x : Agent × Event) :
    Conflict (a, .access .store p (.atomic .sys .relaxed))
             (b, .access .load p (.atomic .gpu .relaxed)) ∧
    ¬ SyncEdge reach q x (b, .access .load p (.atomic .gpu .relaxed)) := by
  refine ⟨?_, ?_⟩
  · refine ⟨.store, .load, p, .atomic .sys .relaxed, .atomic .gpu .relaxed,
      by simp [Event.accesses], by simp [Event.accesses], Or.inl rfl, ?_⟩
    simp [Mode.AtomicFor, Scope.covers, hne]
  · intro hs
    obtain ⟨_, m, m', _, ha, hp⟩ := hs
    simp [Event.acquireOf?, AccessKind.reads] at ha
    obtain ⟨_, rfl⟩ := ha
    cases m <;> simp [Mode.Pairs, MemOrder.acquires] at hp

/-- **Positive control — repaired `scope="sys"` offset load:**
With `scope="sys"` (`dispatch-release.patch` at `DD:432, 434, 674, 676`), the sender's
`sys`-relaxed offset store and receiver's `sys`-relaxed volatile offset load are mutually
atomic across ranks (`Mode.AtomicFor`), removing the A7 source-model conflict. -/
theorem dispatch_offset_ld_repaired_atomic_cross_rank (a b : Agent) :
    Mode.AtomicFor a b (.atomic .sys .relaxed) (.atomic .sys .relaxed) := by
  simp [Mode.AtomicFor, Scope.covers]

/-! ## 4. K25 / K26 Ring Buffer Copy & Tail Publication (`DD:363–418, 453–478` / `DD:632–719`) -/

/-- `T.put_warp` (`DD:363, 471, 632, 712`) lowers to plain per-cell loads and stores (W1),
with no standalone synchronization edge. -/
theorem dispatch_put_warp_lower (args : Args) (h : args.src.length = args.dst.length) :
    Rows.TileScale.«put_warp».instantiate args =
      some (.lanes ((args.src.zip args.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st _ (by simp [Comm.copyRows]) args h).1

/-- Sender channel tail publish (`DD:412–418` in K25; `DD:654–660` in K26):
`T.st(channel_tail_idx[...], ..., scope="sys", sem="release", dst_pe=...)`
lowers to `.access .store p (.atomic .sys .release)` for arbitrary address `p`. -/
theorem dispatch_tail_release_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release" { args with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .release)]]) :=
  rfl

/-- Receiver channel tail poll (`DD:453` in K25; `DD:695` in K26):
`T.ld(channel_tail_idx[...], sem="acquire", scope="sys")`
lowers to `.access .load p (.atomic .sys .acquire)` for arbitrary address `p`. -/
theorem dispatch_tail_acquire_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "acquire" { args with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .sys .acquire)]]) :=
  rfl

/-- **Positive `SyncEdge` (channel tail publish → acquire):**
The sender's `sys`-release store to `channel_tail_idx` (`DD:412–418, 654–660`) forms a
valid cross-rank `SyncEdge` with the receiver's `sys`-acquire load (`DD:453, 695`)
for arbitrary address `p`, observed cell `q`, reach, and agents. -/
theorem dispatch_tail_syncEdge (reach : ShmemReach) (p q : Addr) (a b : Agent) :
    SyncEdge reach q
      (a, .access .store p (.atomic .sys .release))
      (b, .access .load p (.atomic .sys .acquire)) :=
  ⟨.word p, .atomic .sys .release, .atomic .sys .acquire,
   rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- **Positive `SyncEdge` (channel tail publish → blocking acquire wait):**
The same `sys`-release tail store forms a valid cross-rank `SyncEdge` with the
blocking exit observation `.wait (.word p) .ge n (.atomic .sys .acquire)` used in
the finite-fuel S4 explorer model of the `DD:452–458` / `DD:694–700` spin loop. -/
theorem dispatch_tail_wait_syncEdge (reach : ShmemReach) (p q : Addr) (n : Nat) (a b : Agent) :
    SyncEdge reach q
      (a, .access .store p (.atomic .sys .release))
      (b, .wait (.word p) .ge n (.atomic .sys .acquire)) :=
  ⟨.word p, .atomic .sys .release, .atomic .sys .acquire,
   rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-! ## 5. K25 / K26 Room Wait & G2(a) Head-Pointer Store (`DD:334–338, 511` / `DD:603–607, 740`) -/

/-- Sender room wait (`DD:334–338` in K25; `DD:603–607` in K26):
`T.wait_ge(channel_head_idx[...], threshold, peer=...)` under A6 (`scope="sys"`,
`semantics="acquire"`) lowers to `.wait (.word p) .ge n (.atomic .sys .acquire)`
for arbitrary address `p` and threshold `n`. -/
theorem dispatch_head_wait_ge_lower (args : Args) (p : Addr) (n : Nat) :
    Comm.lowerWait .ge "sys" "acquire" { args with word := p, value := n } =
      some (.events [.wait (.word p) .ge n (.atomic .sys .acquire)]) :=
  Comm.lowerWait_eq (scope := "sys") (semantics := "acquire") (m := .atomic .sys .acquire) rfl .ge _

/-- Unrepaired receiver head store (`DD:511` in K25; `DD:740` in K26 at `9ba8a605`):
`T.st(channel_head_idx[...], ..., scope="sys", sem="relaxed")` lowers to
`.access .store p (.atomic .sys .relaxed)`. -/
theorem dispatch_head_store_unrepaired_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed" { args with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .relaxed)]]) :=
  rfl

/-- **Negative control (c) — unrepaired `sem="relaxed"` head-pointer store (G2):**
At `9ba8a605`, the `sem="relaxed"` store at `DD:511` / `DD:740` has no release side
and therefore forms **no `SyncEdge`** with any acquirer (including `DD:334` `T.wait_ge`). -/
theorem dispatch_head_store_unrepaired_no_syncEdge
    (reach : ShmemReach) (p q : Addr) (a : Agent) (y : Agent × Event) :
    ¬ SyncEdge reach q (a, .access .store p (.atomic .sys .relaxed)) y := by
  intro hs
  obtain ⟨_, m, m', hr, _, hp⟩ := hs
  simp [Event.releaseOf?, AccessKind.writes] at hr
  obtain ⟨_, rfl⟩ := hr
  cases m' <;> simp [Mode.Pairs, MemOrder.releases] at hp

/-- Repaired G2(a) receiver head store (`dispatch-release.patch` at `DD:511` and `DD:740`):
`T.st(channel_head_idx[...], ..., scope="sys", sem="release")` lowers to
`.access .store p (.atomic .sys .release)` for arbitrary address `p`. -/
theorem dispatch_head_store_repaired_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release" { args with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .release)]]) :=
  rfl

/-- **Positive `SyncEdge` (G2(a) repaired head-pointer release → sender room wait):**
With `sem="release"` (`dispatch-release.patch` at `DD:511, 740`), the receiver's head
publication forms a valid cross-rank `SyncEdge` with the sender's `T.wait_ge` room wait
(`DD:334–338, 603–607`), ordering prior ring-slot reads before reuse writes. -/
theorem dispatch_head_repaired_syncEdge (reach : ShmemReach) (p q : Addr) (n : Nat) (a b : Agent) :
    SyncEdge reach q
      (a, .access .store p (.atomic .sys .release))
      (b, .wait (.word p) .ge n (.atomic .sys .acquire)) :=
  ⟨.word p, .atomic .sys .release, .atomic .sys .acquire,
   rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-! ## 6. Concrete Two-Rank Fixture: Frozen `MoEDispatch` Agreement & BF16 Exactness

Concrete asymmetric two-rank intranode fixture (`WORLD_SIZE = 2`, 2 tokens per rank,
4 experts with `{0,1}` on rank 0 and `{2,3}` on rank 1, `top_k = 2`):
- Rank 0, token 0 (payload `11`): experts `[0, 2]` → routed to `{0, 1}`
- Rank 0, token 1 (payload `13`): experts `[2, 3]` → routed to `{1}`
- Rank 1, token 0 (payload `21`): experts `[0, 1]` → routed to `{0}`
- Rank 1, token 1 (payload `23`): experts `[1, 3]` → routed to `{0, 1}`

Deterministic DeepEP v1 receive layout (grouped by source rank, then token index):
- Rank 0 receives 3 rows: `row 0 = (0,0) → 11`, `row 1 = (1,0) → 21`, `row 2 = (1,1) → 23`
- Rank 1 receives 3 rows: `row 0 = (0,0) → 11`, `row 1 = (0,1) → 13`, `row 2 = (1,1) → 23` -/

/-- Exact integer payloads for the two-rank fixture (all exact in IEEE BF16). -/
def fixtureTokenVal (s t : Fin 2) : Nat :=
  match s.val, t.val with
  | 0, 0 => 11
  | 0, 1 => 13
  | 1, 0 => 21
  | _, _ => 23

/-- Asymmetric two-rank routing table (`MoERouting 2 2`). -/
noncomputable def twoRankRouting : MoERouting 2 2 where
  dest s t :=
    match s.val, t.val with
    | 0, 0 => {0, 1}
    | 0, 1 => {1}
    | 1, 0 => {0}
    | _, _ => {0, 1}
  weight _ _ _ := 1

/-- DeepEP v1 deterministic source-rank-then-token-index row assignment (`MoERows 2 2`). -/
def twoRankRows : MoERows 2 2
  | ⟨0, _⟩, 0 => some (0, 0)
  | ⟨0, _⟩, 1 => some (1, 0)
  | ⟨0, _⟩, 2 => some (1, 1)
  | ⟨1, _⟩, 0 => some (0, 0)
  | ⟨1, _⟩, 1 => some (0, 1)
  | ⟨1, _⟩, 2 => some (1, 1)
  | _, _ => none

/-- Real-valued token tensor for the two-rank fixture. -/
noncomputable def twoRankTokens : RankTensor 2 (Fin 2 × Unit) :=
  fun s i => (fixtureTokenVal s i.1 : ℝ)

/-- Real-valued expected receive tensor for the two-rank fixture. -/
noncomputable def twoRankExpectedRecv : RankTensor 2 (Nat × Unit) :=
  fun d i =>
    match d.val, i.1 with
    | 0, 0 => 11
    | 0, 1 => 21
    | 0, 2 => 23
    | 1, 0 => 11
    | 1, 1 => 13
    | 1, 2 => 23
    | _, _ => 0

/-- The two-rank concrete fixture satisfies the repository's frozen `MoEDispatch`
specification (`VeriTile.Dist.MoEDispatch`). -/
theorem twoRankFixture_meets_moeDispatch :
    MoEDispatch twoRankRouting twoRankRows twoRankTokens twoRankExpectedRecv := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro s t d hd
    fin_cases s <;> fin_cases t <;> fin_cases d
    · refine ⟨0, rfl, ?_⟩
      intro p hp
      match p with
      | 0 => rfl
      | 1 | 2 | _ + 3 => simp [twoRankRows] at hp
    · refine ⟨0, rfl, ?_⟩
      intro p hp
      match p with
      | 0 => rfl
      | 1 | 2 | _ + 3 => simp [twoRankRows] at hp
    · simp [twoRankRouting] at hd
    · refine ⟨1, rfl, ?_⟩
      intro p hp
      match p with
      | 1 => rfl
      | 0 | 2 | _ + 3 => simp [twoRankRows] at hp
    · refine ⟨1, rfl, ?_⟩
      intro p hp
      match p with
      | 1 => rfl
      | 0 | 2 | _ + 3 => simp [twoRankRows] at hp
    · simp [twoRankRouting] at hd
    · refine ⟨2, rfl, ?_⟩
      intro p hp
      match p with
      | 2 => rfl
      | 0 | 1 | _ + 3 => simp [twoRankRows] at hp
    · refine ⟨2, rfl, ?_⟩
      intro p hp
      match p with
      | 2 => rfl
      | 0 | 1 | _ + 3 => simp [twoRankRows] at hp
  · intro d p s t hp
    fin_cases d <;> fin_cases s <;> fin_cases t
    all_goals
      match p with
      | 0 | 1 | 2 | _ + 3 =>
        simp [twoRankRows, twoRankRouting] at hp ⊢
  · intro d p s t hp _
    fin_cases d <;> fin_cases s <;> fin_cases t
    all_goals
      match p with
      | 0 | 1 | 2 | _ + 3 =>
        simp [twoRankRows, twoRankExpectedRecv, twoRankTokens, fixtureTokenVal] at hp ⊢

/-- Every concrete payload value in the two-rank fixture (`11, 13, 21, 23`, plus `0`)
has an exact IEEE-754 `bfloat16` bit encoding (`FP.Value.ofBits .bf16`) whose exact
rational decoding (`toRat?`) equals that integer. -/
theorem twoRankPayloads_bf16_exact :
    (FP.Value.ofBits .bf16 0x0000).toRat? = some (Rat.ofInt 0) ∧
    (FP.Value.ofBits .bf16 0x4130).toRat? = some (Rat.ofInt 11) ∧
    (FP.Value.ofBits .bf16 0x4150).toRat? = some (Rat.ofInt 13) ∧
    (FP.Value.ofBits .bf16 0x41A8).toRat? = some (Rat.ofInt 21) ∧
    (FP.Value.ofBits .bf16 0x41B8).toRat? = some (Rat.ofInt 23) := by
  refine ⟨?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
  simp [FP.Value.toRat?, FP.Value.decode, FP.Value.ofBits, FP.Value.exponent,
    FP.Value.fraction, FP.Value.sign, FP.Value.raw, FP.Format.fractionBits]

#axiomsClean notify_sync_blocks_lower
#axiomsClean notify_barrier_blocks_lower
#axiomsClean notify_barrier_blocks_in_noCounterpart
#axiomsClean notify_barrier_blocks_no_exit_acquire
#axiomsClean notify_sync_blocks_no_syncEdge
#axiomsClean dispatch_offset_store_lower
#axiomsClean dispatch_offset_wait_ne_lower
#axiomsClean dispatch_offset_wait_ne_no_dl
#axiomsClean dispatch_offset_ld_unmodified_lower
#axiomsClean dispatch_offset_ld_repaired_lower
#axiomsClean dispatch_offset_ld_unmodified_cross_rank_negative
#axiomsClean dispatch_offset_ld_repaired_atomic_cross_rank
#axiomsClean dispatch_put_warp_lower
#axiomsClean dispatch_tail_release_lower
#axiomsClean dispatch_tail_acquire_lower
#axiomsClean dispatch_tail_syncEdge
#axiomsClean dispatch_tail_wait_syncEdge
#axiomsClean dispatch_head_wait_ge_lower
#axiomsClean dispatch_head_store_unrepaired_lower
#axiomsClean dispatch_head_store_unrepaired_no_syncEdge
#axiomsClean dispatch_head_store_repaired_lower
#axiomsClean dispatch_head_repaired_syncEdge
#axiomsClean twoRankFixture_meets_moeDispatch
#axiomsClean twoRankPayloads_bf16_exact

end VeriTile.Bench.TileScaleDeepEPV1
