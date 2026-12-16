import bench.dist.tutorials.T06.Proofs.ShardReaders
import bench.dist.tutorials.T06.Proofs.ShardEmission
import bench.dist.tutorials.T06.Proofs.FinalOutput
import bench.dist.tutorials.T06.Contract
import bench.dist.tutorials.T05.Correct
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Dist.Roster
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Whole-grid K12 → T06:398 §5.9 `HostBarrier` → K13/K14 single-scheduler launch
and S7 composition over arbitrary shard dimensions (`#1435`, Option A).

For any dispatch `tma : Bool`, any runtime shard dimensions `rows cols : Nat`
(`size = rows * cols`), and any signed `CellWrites`, `WholeGrid.launch tma rows cols w`
places the entire inter-node suffix into ONE `Dist.Launch Nat` under strict `.ownRank` reach:
- All 4 K12 sender CTAs (`Shard.sender r = .cta ⟨r, [0]⟩`), emitting `Shard.packet r size`
  matching `Shard.emitted_general` at the pinned K12 source cut.
- All 4 §5.9 `HostBarrier` proxy CTAs (`proxy tma rows cols r.val = .cta ⟨r, [proxyPid tma rows cols]⟩`)
  with `proxyPid tma rows cols := max 16 (numReaders tma rows cols)` (disjoint from every sender
  and every reader CTA), executing `HostBarrier.Call.plan` for `T06:398` (`GE1` on each
  `.delivered (Shard.sender k)`, M2 rendezvous `arrive`/`GE4` on `.rendezvous 1`) followed by
  the B3(b) same-rank stream marker release.
- ALL reader CTAs in the whole grid on all 4 ranks simultaneously:
  `numReaders tma rows cols := if tma then Whole.tiles rows cols else 16`
  (every K13 tile CTA when `tma = true`, and all 16 K14 CTAs including idle CTAs owning 0
  coordinates when `tma = false`), each executing the B3(b) stream marker acquire and
  `ShardReaders.segment tma r rows cols pid`.

The intra-node stages are NOT folded into this schedule (Option A); instead, `whole_grid_s7`
composes this whole-grid suffix with the verbatim postcondition `VeriTile.Bench.T05.BF16.WordOutput`
of the signed intra-node theorem `VeriTile.Bench.T05.BF16.source_ordered_launch`. The signed K11
barrier theorems (`VeriTile.Bench.T05.BarrierSpec.k11BarrierLaunch_correct` and
`VeriTile.Bench.T06.FullHost.k11_matches_source`) are not consumed by `whole_grid_s7`.

All cross-agent happens-before edges in the DRF, safety, and unconditional delivery-to-reader
HB theorems use signed `SyncEdge.hb_of_readsFrom` and `RoundEdge` (zero new `CountingEdge`s,
zero `open private`, `Trust assumptions: none`). -/

namespace VeriTile.Bench.T06.WholeGrid
open VeriTile VeriTile.Interp VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound tileIndex tileIndex_lt_grid
  outputSlot finiteCell senders)
open VeriTile.Tests.T05Pilot.Whole (tiles)
open VeriTile.Dist.HostBarrier VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.WorldBarrier (ranks waitFor arrive waitAll issued round)
open VeriTile.Bench.T06.ShardReaders (node other peer slot output offset index owner)
open VeriTile.Tests.T06Order (order sourceFold)

noncomputable section
set_option maxHeartbeats 1600000

/-! ## 1. Whole-grid launch, roles, §5.9 host-barrier calls, and B3(b) bookkeeping -/

/-- Number of final-reader CTAs per rank in the whole grid:
all `Whole.tiles rows cols` K13 tile CTAs when `tma = true`, and all 16 K14 CTAs when `tma = false`. -/
def numReaders (tma : Bool) (rows cols : Nat) : Nat :=
  if tma then tiles rows cols else 16

/-- Proxy CTA PID: keeps PID 16 whenever `numReaders ≤ 16` (all K14 grids and K13 grids with
≤ 16 tiles) and avoids collision with both `Shard.sender` (`pid = 0`) and every reader CTA. -/
def proxyPid (tma : Bool) (rows cols : Nat) : Nat :=
  max 16 (numReaders tma rows cols)

def proxy (tma : Bool) (rows cols : Nat) (r : Rank) : Agent :=
  .cta ⟨r, [proxyPid tma rows cols]⟩

theorem proxyPid_ge_16 (tma : Bool) (rows cols : Nat) :
    16 ≤ proxyPid tma rows cols :=
  Nat.le_max_left 16 _

theorem proxyPid_ge_numReaders (tma : Bool) (rows cols : Nat) :
    numReaders tma rows cols ≤ proxyPid tma rows cols :=
  Nat.le_max_right 16 _

theorem proxyPid_ne_zero (tma : Bool) (rows cols : Nat) :
    proxyPid tma rows cols ≠ 0 := by
  have := proxyPid_ge_16 tma rows cols; omega

theorem proxyPid_ne_reader {tma : Bool} {rows cols pid : Nat} (h : pid < numReaders tma rows cols) :
    proxyPid tma rows cols ≠ pid := by
  have := proxyPid_ge_numReaders tma rows cols; omega

theorem proxy_ne_sender (tma : Bool) (rows cols : Nat) (r q : Fin 4) :
    proxy tma rows cols r.val ≠ Shard.sender q := by
  intro h
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [proxy, Shard.sender, Agent.cta?] at hp
  exact proxyPid_ne_zero tma rows cols hp

theorem proxy_ne_reader (tma : Bool) (rows cols : Nat) (r q : Fin 4) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    proxy tma rows cols r.val ≠ ShardReaders.actor q pid := by
  intro h
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [proxy, ShardReaders.actor, Agent.cta?] at hp
  exact proxyPid_ne_reader hpid hp

theorem owner_lt_numReaders (tma : Bool) {rows cols : Nat} (u : Coordinate rows cols) :
    owner tma u < numReaders tma rows cols := by
  cases tma
  · simp only [owner, numReaders, Bool.false_eq_true, ↓reduceIte]
    exact Nat.mod_lt _ (by decide)
  · simp only [owner, numReaders, ↓reduceIte]
    exact tileIndex_lt_grid u

theorem offset_inj {rows cols : Nat} {u v : Coordinate rows cols}
    (h : offset u = offset v) : u = v := by
  rcases u with ⟨⟨r₁, hr₁⟩, ⟨c₁, hc₁⟩⟩
  rcases v with ⟨⟨r₂, hr₂⟩, ⟨c₂, hc₂⟩⟩
  simp only [offset] at h
  have hcol : c₁ = c₂ := by
    have hm := congrArg (· % cols) h
    simp only [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hc₁, Nat.mod_eq_of_lt hc₂] at hm
    exact hm
  subst hcol
  have hrow : r₁ = r₂ := by
    have hmul : r₁ * cols = r₂ * cols := Nat.add_right_cancel h
    have hpos : 0 < cols := Nat.lt_of_le_of_lt (Nat.zero_le _) hc₁
    exact Nat.eq_of_mul_eq_mul_right hpos hmul
  subst hrow
  rfl

/-- Distinct reader CTAs (different ranks or different PIDs) have pairwise disjoint output write sets. -/
theorem reader_writes_disjoint (tma : Bool) (rows cols : Nat)
    {r₁ r₂ : Fin 4} {pid₁ pid₂ : Nat} {p : Addr}
    (h₁ : p ∈ ShardReaders.writes tma r₁ rows cols pid₁)
    (h₂ : p ∈ ShardReaders.writes tma r₂ rows cols pid₂) :
    r₁ = r₂ ∧ pid₁ = pid₂ := by
  obtain ⟨u₁, ho₁, rfl⟩ := h₁
  obtain ⟨u₂, ho₂, heq⟩ := h₂
  have hr : r₁ = r₂ := Fin.ext (by simpa [output] using congrArg Addr.space heq)
  subst hr
  have hoff : offset u₁ = offset u₂ := by simpa [output] using congrArg Addr.offset heq
  have hu : u₁ = u₂ := offset_inj hoff
  subst hu
  exact ⟨rfl, ho₁.symm.trans ho₂⟩

def marker (r : Fin 4) : Addr := ⟨.global r.val, "T06.final.stream", 0⟩

def book (tma : Bool) (rows cols : Nat) (r : Fin 4) : CurrentStreamOrder.Bookkeeping :=
  ⟨marker r, {p | p.region ≠ (marker r).region}, [proxy tma rows cols r.val]⟩

def release (tma : Bool) (rows cols : Nat) (r : Fin 4) : Emission :=
  ⟨proxy tma rows cols r.val, (book tma rows cols r).release, .noValue⟩

def acquire (tma : Bool) (rows cols : Nat) (r : Fin 4) (pid : Nat) : Emission :=
  ⟨ShardReaders.actor r pid, (book tma rows cols r).acquire, .noValue⟩

/-- B3(b) current-stream handoff `T06:398 → 405–406` from rank `r`'s barrier proxy
to final K13/K14 reader CTA `pid`. -/
def barrierToReduceUse (tma : Bool) (rows cols : Nat) (r : Fin 4) (pid : Nat) :
    CurrentStreamOrder.Use where
  stream := ⟨r.val, 0⟩
  first := ⟨proxy tma rows cols r.val, "T06:398", 0⟩
  second := ⟨ShardReaders.actor r pid, "T06:405-406", 0⟩
  submission := 15
  later := .queued ⟨r.val, 0⟩ 16

theorem barrierToReduceUse_admitted (tma : Bool) (rows cols : Nat) (r : Fin 4) (pid : Nat) :
    (barrierToReduceUse tma rows cols r pid).Admitted :=
  ⟨rfl, rfl, by simp [barrierToReduceUse], rfl, by simp [barrierToReduceUse]⟩

theorem book_valid (tma : Bool) (rows cols : Nat) (r : Fin 4) (pid : Nat) :
    (book tma rows cols r).Valid (barrierToReduceUse tma rows cols r pid) :=
  ⟨rfl, fun h => h rfl, by simp [book], by simp [book],
   by simp [book, proxy, Agent.rankOf, barrierToReduceUse]⟩

/-- §5.9 host-barrier call on rank `r` with proxy `proxy tma rows cols r`. -/
def call (tma : Bool) (rows cols : Nat) (r : Rank) : HostBarrier.Call :=
  { WorldBarrier.call Bool.true r with proxy := proxy tma rows cols r }

def world (tma : Bool) (rows cols : Nat) : List HostBarrier.Call :=
  ranks.map (call tma rows cols)

theorem call_plan (tma : Bool) (rows cols : Nat) (r : Fin 4) :
    (call tma rows cols r.val).plan (world tma rows cols) issued round =
      ranks.map waitFor ++ [arrive, waitAll] := by
  have hwaits : ∀ q : Rank, (call tma rows cols q).waits issued = (WorldBarrier.call Bool.true q).waits issued :=
    fun _ => rfl
  have hflat : (world tma rows cols).flatMap (·.waits issued) =
      (WorldBarrier.world Bool.true).flatMap (·.waits issued) := by
    simp only [world, WorldBarrier.world, List.flatMap_map, hwaits]
  have hev : (⟨(call tma rows cols r.val).proxy, round, (world tma rows cols).length⟩ :
        Frontend.TritonDist.Shmem.Barrier).events =
      (⟨(WorldBarrier.call Bool.true r.val).proxy, round, (WorldBarrier.world Bool.true).length⟩ :
        Frontend.TritonDist.Shmem.Barrier).events := by
    simp [Frontend.TritonDist.Shmem.Barrier.events, Frontend.TritonDist.Shmem.Barrier.counter,
      world, WorldBarrier.world]
  calc (call tma rows cols r.val).plan (world tma rows cols) issued round
      = (WorldBarrier.call Bool.true r.val).plan (WorldBarrier.world Bool.true) issued round := by
          unfold HostBarrier.Call.plan; rw [hflat, hev]
    _ = ranks.map waitFor ++ [arrive, waitAll] := (WorldBarrier.plans r).1

theorem team_admitted (tma : Bool) (rows cols : Nat) (r : Fin 4)
    (joins : ∀ k ∈ world tma rows cols, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call tma rows cols r.val).TeamAdmitted (world tma rows cols) issued := by
  have joinsBase : ∀ k ∈ WorldBarrier.world Bool.true, ∀ u ∈ k.joins,
      Assumption.same_rank_stream_join_order u := by
    intro k hk u hu
    simp only [WorldBarrier.world, ranks, List.map_cons, List.map_nil, List.mem_cons,
      List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl | rfl
    · exact joins (call tma rows cols 0) (by simp [world, ranks]) u hu
    · exact joins (call tma rows cols 1) (by simp [world, ranks]) u hu
    · exact joins (call tma rows cols 2) (by simp [world, ranks]) u hu
    · exact joins (call tma rows cols 3) (by simp [world, ranks]) u hu
  have base := WorldBarrier.admitted r joinsBase
  have localCall (q : Fin 4) : (call tma rows cols q.val).Admitted issued := by
    have bq := base.admitted (WorldBarrier.call Bool.true q.val)
      (by fin_cases q <;> simp [WorldBarrier.world, ranks])
    refine ⟨bq.streamRank, ⟨[proxyPid tma rows cols], rfl⟩, bq.submitted, bq.joins, bq.localIssuers, ?_⟩
    intro x hx e he eq
    have hiss : e.1 ∈ (WorldBarrier.call Bool.true q.val).issuers issued := by
      unfold HostBarrier.Call.issuers
      exact List.mem_dedup.mpr (List.mem_map.mpr ⟨e, List.mem_flatMap.mpr ⟨x, hx, he⟩, rfl⟩)
    have hrost := (WorldBarrier.roster q).2.1
    rw [hrost, List.mem_singleton] at hiss
    have : Shard.sender q = proxy tma rows cols q.val := hiss.symm.trans eq
    exact proxy_ne_sender tma rows cols q q this.symm
  refine ⟨by fin_cases r <;> simp [world, ranks], ?_, ?_⟩
  · have : (world tma rows cols).map (·.rank) = ranks := by
      change [(WorldBarrier.call Bool.true 0).rank, (WorldBarrier.call Bool.true 1).rank,
              (WorldBarrier.call Bool.true 2).rank, (WorldBarrier.call Bool.true 3).rank] = ranks
      decide
    rw [this]; decide
  · intro k hk
    simp only [world, ranks, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl | rfl
    exacts [localCall 0, localCall 1, localCall 2, localCall 3]

/-- Idle empty segment owned by `a`. -/
def idle (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

/-- Active agents of `WholeGrid.launch`: on every rank `0..3`, the K12 sender (`pid = 0`),
the §5.9 barrier proxy (`pid = proxyPid tma rows cols`), and all `numReaders tma rows cols`
reader CTAs (`pid < numReaders tma rows cols`). -/
def isActive (tma : Bool) (rows cols : Nat) : Agent → Bool
  | .cta ⟨rk, [pid]⟩ =>
    decide (rk < 4 ∧ (pid = 0 ∨ pid = proxyPid tma rows cols ∨ pid < numReaders tma rows cols))
  | _ => Bool.false

/-- Static ordered event script for every agent in the whole-grid launch. -/
def script (tma : Bool) (rows cols : Nat) : Agent → List Event
  | .cta ⟨rk, [pid]⟩ =>
    if h : rk < 4 then
      let r : Fin 4 := ⟨rk, h⟩
      if pid = 0 then
        if 0 < numReaders tma rows cols then
          [.initiate (Shard.packet r (rows * cols)), (book tma rows cols r).acquire]
        else
          [.initiate (Shard.packet r (rows * cols))]
      else if pid < numReaders tma rows cols then
        [(book tma rows cols r).acquire]
      else if pid = proxyPid tma rows cols then
        ranks.map waitFor ++ [arrive, waitAll, (book tma rows cols r).release]
      else []
    else []
  | _ => []

/-- Single-scheduler whole-grid launch combining all 4 K12 senders, all 4 §5.9 host-barrier
proxies, and ALL `numReaders tma rows cols` final K13/K14 reader CTAs on all 4 ranks
simultaneously under `.ownRank` reach. -/
def launch (tma : Bool) (rows cols : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun pc =>
      match a with
      | .cta ⟨rk, [pid]⟩ =>
        if h : rk < 4 then
          if pid < numReaders tma rows cols ∧ pc = (script tma rows cols a).length then
            ShardReaders.segment tma ⟨rk, h⟩ rows cols pid
          else idle a
        else idle a
      | _ => idle a,
     fun pc _ => match (script tma rows cols a)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if isActive tma rows cols a then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .rendezvous 1 then some (ranks.map (proxy tma rows cols)) else none
  cells := w

/-- Initial-state contract for an arbitrary `rows × cols` shard:
fresh zero B3(b) stream markers on all 4 ranks, and decodable BF16 words in
each rank's outbound `rs_per_node` slice and local `p2p` slice. -/
structure ValidInit (rows cols : Nat) (init : DistState)
    (srcWords ownWords : Fin 4 → Fin (rows * cols) → Word) : Prop where
  fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0
  srcAt : ∀ (r : Fin 4) (j : Fin (rows * cols)),
    readBF16 (init.cell (Shard.source r (rows * cols) j)) = some (srcWords r j)
  ownAt : ∀ (r : Fin 4) (j : Fin (rows * cols)),
    readBF16 (init.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j)

def readerOcc (tma : Bool) (rows cols pid : Nat) (r : Fin 4) : Occurrence :=
  .segment (ShardReaders.actor r pid) (ShardReaders.reads r (rows * cols))
    (ShardReaders.writes tma r rows cols pid)

/-! ## 2. Basic helpers on packets, peers, scripts, and zero-`open private` reader execution -/

theorem peer_peer (r : Fin 4) : peer (peer r) = r := by fin_cases r <;> decide
theorem peer_ne (r : Fin 4) : peer r ≠ r := by fin_cases r <;> decide
theorem peer_inj {r q : Fin 4} (h : peer r = peer q) : r = q := by
  have := congrArg peer h; rwa [peer_peer, peer_peer] at this

theorem dest_space (r : Fin 4) (size j : Nat) :
    (Shard.dest r size j).space = .global (peer r).val := by
  fin_cases r <;> rfl

theorem packet_completion (r : Fin 4) (size : Nat) :
    (Shard.packet r size).completion = some (Shard.finished r) := by
  simp [Shard.packet, Tests.T06Put.k12, Shard.finished, Shard.sender]

theorem packet_src (r : Fin 4) (size : Nat) :
    (Shard.packet r size).src = (List.range size).map (Shard.source r size) := by
  simp [Shard.packet, Tests.T06Put.k12, Shard.source]

theorem packet_dst (r : Fin 4) (size : Nat) :
    (Shard.packet r size).dst = (List.range size).map (Shard.dest r size) := by
  simp [Shard.packet, Tests.T06Put.k12, Shard.dest]

theorem packet_nbi (r : Fin 4) (size : Nat) :
    (Shard.packet r size).nbi = Bool.false := by
  simp [Shard.packet, Tests.T06Put.k12]

theorem initiate_accesses_iff (r : Fin 4) (size : Nat) (k : AccessKind) (p : Addr) (m : Mode) :
    (k, p, m) ∈ (Event.initiate (Shard.packet r size)).accesses ↔
      k = .load ∧ m = .plain ∧ ∃ j : Fin size, p = Shard.source r size j := by
  simp only [Event.accesses, packet_nbi, packet_src, Bool.false_eq_true, ↓reduceIte,
    List.map_map, Function.comp_def, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨j, hj, heq⟩
    simp only [Prod.mk.injEq] at heq
    exact ⟨heq.1.symm, heq.2.2.symm, ⟨j, hj⟩, heq.2.1.symm⟩
  · rintro ⟨rfl, rfl, j, rfl⟩
    exact ⟨j.val, j.isLt, rfl⟩

theorem complete_accesses_iff (r : Fin 4) (size : Nat) (k : AccessKind) (p : Addr) (m : Mode) :
    (k, p, m) ∈ (Event.complete (Shard.packet r size)).accesses ↔
      k = .store ∧ m = .plain ∧ ∃ j : Fin size, p = Shard.dest r size j := by
  simp only [Event.accesses, packet_nbi, packet_dst, packet_completion, Shard.finished, Bump.accesses,
    Bool.false_eq_true, ↓reduceIte, Option.map_some, Option.getD_some, List.append_nil,
    List.map_map, Function.comp_def, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨j, hj, heq⟩
    simp only [Prod.mk.injEq] at heq
    exact ⟨heq.1.symm, heq.2.2.symm, ⟨j, hj⟩, heq.2.1.symm⟩
  · rintro ⟨rfl, rfl, j, rfl⟩
    exact ⟨j.val, j.isLt, rfl⟩

theorem packet_inj {r q : Fin 4} {size : Nat}
    (h : Shard.packet r size = Shard.packet q size) : r = q := by
  have hc := congrArg Transfer.completion h
  rw [packet_completion, packet_completion] at hc
  simp [Shard.finished, Shard.sender] at hc
  exact Fin.ext hc

theorem sender_inj {r q : Fin 4} (h : Shard.sender r = Shard.sender q) : r = q :=
  Fin.ext (by simpa [Shard.sender] using congrArg Agent.rankOf h)

theorem actor_inj {r q : Fin 4} {pid₁ pid₂ : Nat}
    (h : ShardReaders.actor r pid₁ = ShardReaders.actor q pid₂) : r = q ∧ pid₁ = pid₂ := by
  have hr : r = q := Fin.ext (by simpa [ShardReaders.actor] using congrArg Agent.rankOf h)
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [ShardReaders.actor, Agent.cta?] at hp
  exact ⟨hr, hp⟩

theorem proxy_inj {tma rows cols} {r q : Fin 4}
    (h : proxy tma rows cols r.val = proxy tma rows cols q.val) : r = q :=
  Fin.ext (by simpa [proxy] using congrArg Agent.rankOf h)

theorem marker_inj {r q : Fin 4} (h : marker r = marker q) : r = q :=
  Fin.ext (by simpa [marker] using congrArg Addr.space h)

theorem active_cases {tma rows cols a} (h : isActive tma rows cols a = Bool.true) :
    (∃ r : Fin 4, a = Shard.sender r) ∨
    (∃ r : Fin 4, ∃ pid : Nat, 0 < pid ∧ pid < numReaders tma rows cols ∧ a = ShardReaders.actor r pid) ∨
    (∃ r : Fin 4, a = proxy tma rows cols r.val) := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    cases pids with
    | nil => simp [isActive] at h
    | cons pid rest =>
      cases rest with
      | nil =>
        simp only [isActive, decide_eq_true_eq] at h
        obtain ⟨hrk, h0 | hp | hlt⟩ := h
        · exact Or.inl ⟨⟨rk, hrk⟩, by subst h0; rfl⟩
        · exact Or.inr (Or.inr ⟨⟨rk, hrk⟩, by subst hp; rfl⟩)
        · by_cases hz : pid = 0
          · exact Or.inl ⟨⟨rk, hrk⟩, by subst hz; rfl⟩
          · exact Or.inr (Or.inl ⟨⟨rk, hrk⟩, pid, Nat.pos_of_ne_zero hz, hlt, rfl⟩)
      | cons _ _ => simp [isActive] at h
  | rank _ => simp [isActive] at h
  | group _ _ => simp [isActive] at h
  | thread _ _ _ => simp [isActive] at h

theorem isActive_sender (tma : Bool) (rows cols : Nat) (r : Fin 4) :
    isActive tma rows cols (Shard.sender r) = Bool.true := by
  simp [isActive, Shard.sender, r.isLt]

theorem isActive_proxy (tma : Bool) (rows cols : Nat) (r : Fin 4) :
    isActive tma rows cols (proxy tma rows cols r.val) = Bool.true := by
  simp [isActive, proxy, r.isLt]

theorem isActive_reader (tma : Bool) (rows cols : Nat) (r : Fin 4) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    isActive tma rows cols (ShardReaders.actor r pid) = Bool.true := by
  simp [isActive, ShardReaders.actor, r.isLt, hpid]

theorem script_sender_pos (tma : Bool) (rows cols : Nat) (h : 0 < numReaders tma rows cols) (r : Fin 4) :
    script tma rows cols (Shard.sender r) =
      [.initiate (Shard.packet r (rows * cols)), (book tma rows cols r).acquire] := by
  simp [script, Shard.sender, r.isLt, h]

theorem script_sender_zero (tma : Bool) (rows cols : Nat) (h : numReaders tma rows cols = 0) (r : Fin 4) :
    script tma rows cols (Shard.sender r) = [.initiate (Shard.packet r (rows * cols))] := by
  simp [script, Shard.sender, r.isLt, h]

/-- Directly connects `Shard.emitted_general` to the first event of `Shard.sender r` in `WholeGrid.launch`. -/
theorem sender_script_head (tma : Bool) (rows cols : Nat) (r : Fin 4) :
    (script tma rows cols (Shard.sender r))[0]? = some (.initiate (Shard.packet r (rows * cols))) := by
  by_cases h : 0 < numReaders tma rows cols
  · rw [script_sender_pos tma rows cols h r]; rfl
  · rw [script_sender_zero tma rows cols (by omega) r]; rfl

theorem script_reader_pos (tma : Bool) (rows cols : Nat) (r : Fin 4) {pid : Nat}
    (hpos : 0 < pid) (hlt : pid < numReaders tma rows cols) :
    script tma rows cols (ShardReaders.actor r pid) = [(book tma rows cols r).acquire] := by
  have hne : pid ≠ 0 := by omega
  simp [script, ShardReaders.actor, r.isLt, hne, hlt]

theorem script_proxy (tma : Bool) (rows cols : Nat) (r : Fin 4) :
    script tma rows cols (proxy tma rows cols r.val) =
      ranks.map waitFor ++ [arrive, waitAll, (book tma rows cols r).release] := by
  have hne0 : proxyPid tma rows cols ≠ 0 := proxyPid_ne_zero tma rows cols
  have hge : ¬ proxyPid tma rows cols < numReaders tma rows cols :=
    Nat.not_lt.mpr (proxyPid_ge_numReaders tma rows cols)
  simp [script, proxy, r.isLt, hne0, hge]

theorem script_inactive (tma : Bool) (rows cols : Nat) (a : Agent)
    (h : isActive tma rows cols a = Bool.false) :
    script tma rows cols a = [] := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    cases pids with
    | nil => rfl
    | cons pid rest =>
      cases rest with
      | nil =>
        simp only [isActive, decide_eq_false_iff_not, not_and, not_or] at h
        unfold script
        by_cases hrk : rk < 4
        · obtain ⟨h0, hp, hlt⟩ := h hrk
          simp [hrk, h0, hp, hlt]
        · simp [hrk]
      | cons _ _ => rfl
  | rank _ => rfl
  | group _ _ => rfl
  | thread _ _ _ => rfl

theorem reader_script_len (tma : Bool) (rows cols : Nat) (r : Fin 4) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    (script tma rows cols (ShardReaders.actor r pid)).length = if pid = 0 then 2 else 1 := by
  by_cases hz : pid = 0
  · subst hz
    have hpos : 0 < numReaders tma rows cols := hpid
    change (script tma rows cols (Shard.sender r)).length = _
    rw [script_sender_pos tma rows cols hpos r]; rfl
  · rw [script_reader_pos tma rows cols r (Nat.pos_of_ne_zero hz) hpid]; simp [hz]

theorem reader_acquire_at (tma : Bool) (rows cols : Nat) (r : Fin 4) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    (script tma rows cols (ShardReaders.actor r pid))[if pid = 0 then 1 else 0]? =
      some (book tma rows cols r).acquire := by
  by_cases hz : pid = 0
  · subst hz
    change (script tma rows cols (Shard.sender r))[1]? = _
    rw [script_sender_pos tma rows cols hpid r]; rfl
  · rw [script_reader_pos tma rows cols r (Nat.pos_of_ne_zero hz) hpid]; simp [hz]

theorem actor_segment_eq (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin 4) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    ((launch tma rows cols w).program (ShardReaders.actor r pid)).segment
      (script tma rows cols (ShardReaders.actor r pid)).length =
      ShardReaders.segment tma r rows cols pid := by
  simp [launch, ShardReaders.actor, r.isLt, hpid]

theorem proxy_segment_idle (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin 4) (pc : Nat) :
    ((launch tma rows cols w).program (proxy tma rows cols r.val)).segment pc =
      idle (proxy tma rows cols r.val) := by
  have hge : ¬ proxyPid tma rows cols < numReaders tma rows cols :=
    Nat.not_lt.mpr (proxyPid_ge_numReaders tma rows cols)
  simp [launch, proxy, r.isLt, hge]

theorem writes_ne_marker (tma : Bool) (r q : Fin 4) (rows cols pid : Nat) :
    marker q ∉ ShardReaders.writes tma r rows cols pid := by
  rintro ⟨_, _, eq⟩
  exact (by decide : ("T06.final.stream" : RegionName) ≠ "output") (congrArg Addr.region eq)

theorem separate_own_dest (r : Fin 4) (size : Nat) (i j : Fin size) :
    slot r (node r) size i ≠ Shard.dest (peer r) size j := by
  intro eqn
  have eqv := congrArg Addr.offset eqn
  rw [ShardReaders.peer_dest] at eqv
  have hit : (node r).val * size + i.val = (other (node r)).val * size + j.val := eqv
  generalize hn : node r = n at hit
  fin_cases n <;> simp [other] at hit <;> omega

theorem dest_disjoint {r q : Fin 4} {size : Nat} {i j : Fin size} (hne : r ≠ q) :
    Shard.dest r size i ≠ Shard.dest q size j := by
  intro eq
  have hsp := congrArg Addr.space eq
  rw [dest_space, dest_space] at hsp
  exact hne (peer_inj (Fin.ext (by simpa using hsp)))

theorem mem_reads_iff (r : Fin 4) (size : Nat) (p : Addr) :
    p ∈ ShardReaders.reads r size ↔
      (∃ j : Fin size, p = slot r (node r) size j) ∨
      (∃ j : Fin size, p = Shard.dest (peer r) size j) := by
  constructor
  · rintro ⟨hsp, hreg, hoff⟩
    rcases p with ⟨sp, reg, off⟩
    simp only at hsp hreg hoff
    subst hsp; subst hreg
    by_cases hlt : off < size
    · have h0 : (⟨.global r.val, "p2p", off⟩ : Addr) = slot r 0 size off := by simp [slot]
      by_cases hn : node r = 0
      · left; exact ⟨⟨off, hlt⟩, by rw [hn]; exact h0⟩
      · right
        have ho : other (node r) = 0 := by generalize h : node r = n at hn ⊢; fin_cases n <;> simp_all [other]
        exact ⟨⟨off, hlt⟩, by rw [ShardReaders.peer_dest, ho]; exact h0⟩
    · have hlt2 : off - size < size := by omega
      have h1 : (⟨.global r.val, "p2p", off⟩ : Addr) = slot r 1 size (off - size) := by
        simp only [slot, Addr.mk.injEq, true_and]; omega
      by_cases hn : node r = 1
      · left; exact ⟨⟨off - size, hlt2⟩, by rw [hn]; exact h1⟩
      · right
        have ho : other (node r) = 1 := by generalize h : node r = n at hn ⊢; fin_cases n <;> simp_all [other]
        exact ⟨⟨off - size, hlt2⟩, by rw [ShardReaders.peer_dest, ho]; exact h1⟩
  · rintro (⟨j, rfl⟩ | ⟨j, rfl⟩)
    · refine ⟨rfl, rfl, ?_⟩
      change (node r).val * size + j.val < 2 * size
      have hn := (node r).isLt; have hj := j.isLt
      have : (node r).val * size + j.val < ((node r).val + 1) * size := by rw [Nat.succ_mul]; omega
      exact Nat.lt_of_lt_of_le this (Nat.mul_le_mul_right size hn)
    · rw [ShardReaders.peer_dest]
      refine ⟨rfl, rfl, ?_⟩
      change (other (node r)).val * size + j.val < 2 * size
      have hn := (other (node r)).isLt; have hj := j.isLt
      have : (other (node r)).val * size + j.val < ((other (node r)).val + 1) * size := by rw [Nat.succ_mul]; omega
      exact Nat.lt_of_lt_of_le this (Nat.mul_le_mul_right size hn)

/-! ### Zero-`open private` characterization of `ShardReaders.segment` (active AND idle K14 CTAs) -/

/-- Exact public mirror of the `values` function inside `ShardReaders.segment`. -/
def readerValues (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (s : DistState) :
    Option (Addr → MemCell) := do
  let f ← ShardReaders.execute tma r rows cols pid s
  guard ((((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b)))).all fun u =>
    decide (owner tma u ≠ pid) || ((f.read "output" (offset u)).read .bf16).isSome)
  return fun p => bf16Payload (((f.read "output" p.offset).read .bf16).getD (FP.Value.zero .bf16))

/-- Exact public mirror of `paint` inside `tileAction`. -/
def paintState (s : DistState) (w : Set Addr) (v : Addr → MemCell) : DistState :=
  open Classical in { s with cell := fun p => if p ∈ w then v p else s.cell p }

theorem segment_run_eq (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (s : DistState) :
    (ShardReaders.segment tma r rows cols pid).run s =
      (readerValues tma r rows cols pid s).map (paintState s (ShardReaders.writes tma r rows cols pid)) :=
  rfl

private def rawSourceState (tma : Bool) (r : Fin 4) (rows cols pid : Nat)
    (get : RegionName → Nat → Option Word) : State (Option Word) :=
  let init : State (Option Word) := {
    init := fun region k => .mk .bf16 (get region k)
    pids := fun _ => pid
    numPids := fun _ => if tma then tiles rows cols else 16
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (init.setReg "elems_per_rank" .int [] (fun _ => (rows * cols : Nat))).setReg "begin_idx" .int []
    (fun _ => ((node r).val : Int))

theorem readerValues_congr {tma r rows cols pid} {s t : DistState}
    (hagree : DistState.AgreesOn (ShardReaders.reads r (rows * cols)) s t) :
    readerValues tma r rows cols pid s = readerValues tma r rows cols pid t := by
  have hfun :
      (fun (region : RegionName) (k : Nat) =>
        if region = "p2p" ∧ k < 2 * (rows * cols) then readBF16 (s.cell ⟨.global r, region, k⟩) else none) =
      (fun (region : RegionName) (k : Nat) =>
        if region = "p2p" ∧ k < 2 * (rows * cols) then readBF16 (t.cell ⟨.global r, region, k⟩) else none) := by
    funext reg k
    split
    next h => rw [hagree _ ⟨rfl, h⟩]
    next => rfl
  have hst : ShardReaders.sourceState tma r rows cols pid s = ShardReaders.sourceState tma r rows cols pid t :=
    congrArg (rawSourceState tma r rows cols pid) hfun
  simp only [readerValues, ShardReaders.execute, hst]

private theorem interp_run_append {V : Type} [Inhabited V] (M : CAlgebra V) (xs ys : List QStmt) (s : State V) :
    Interp.run M (xs ++ ys) s = (Interp.run M xs s).bind (Interp.run M ys) := by
  induction xs generalizing s with
  | nil => simp [Interp.run]
  | cons x xs ih =>
    simp only [List.cons_append, Interp.run]
    cases Interp.step M x s <;> simp [ih]

private theorem state_getReg_same {V : Type} (s : State V) (name : RegName) (d : TileDType) (sh : TileShape)
    (v : FP.Structural.Values V d sh) :
    (s.setReg name d sh v).getReg d sh name = some v := by
  simp [State.setReg, State.getReg]

private theorem state_getReg_other {V : Type} (s : State V) (a b : RegName) (d₁ d₂ : TileDType)
    (sh₁ sh₂ : TileShape) (v : FP.Structural.Values V d₁ sh₁) (hne : a ≠ b) :
    (s.setReg a d₁ sh₁ v).getReg d₂ sh₂ b = s.getReg d₂ sh₂ b := by
  simp [State.setReg, State.getReg, Std.HashMap.getElem?_insert, hne]

/-- Direct proof (zero `open private`) that an idle K14 CTA (`count (rows * cols) ≤ pid`)
terminates cleanly in zero `rangeInt` iterations. -/
theorem k14_idle_execute (r : Fin 4) (rows cols pid : Nat) (s : DistState)
    (hidle : (rows * cols + 32767) / 32768 ≤ pid) :
    ∃ f, ShardReaders.execute Bool.false r rows cols pid s = some f := by
  let st := ShardReaders.sourceState Bool.false r rows cols pid s
  have hpid : st.pids 0 = pid := rfl
  have hgrid : st.numPids 0 = 16 := rfl
  have hel : st.getReg .int [] "elems_per_rank" = some (fun _ => ((rows * cols : Nat) : Int)) := by
    change (((State.setReg _ "elems_per_rank" .int [] (fun _ => ((rows * cols : Nat) : Int))).setReg
      "begin_idx" .int [] (fun _ => ((node r).val : Int))).getReg .int [] "elems_per_rank") = _
    rw [state_getReg_other _ _ _ _ _ _ _ _ (by decide), state_getReg_same]
  let count := (rows * cols + 32767) / 32768
  let t := ((st.setReg "num_blocks" .int [] (fun _ => (count : Int))).setReg
    "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => 16)
  refine ⟨t, ?_⟩
  unfold ShardReaders.execute
  dsimp only [Bool.false_eq_true, ↓reduceIte]
  let stmts := let .mk _ _ code := FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768; code
  have h1 : Interp.run (FPValue.partialAlgebra .bf16) (stmts.take 3) st = some t := by
    simp [stmts, FinalRead.kernel_ring_reduce_non_tma.mirror, Interp.run, Interp.step,
      Interp.evalExpr, Interp.evalOp, Interp.numeric, Interp.numericLt,
      hpid, hgrid, hel, t, count, State.setReg]
    congr 4
  have hsplit : stmts = stmts.take 3 ++ [stmts[3]'(by decide)] := by rfl
  change Interp.run (FPValue.partialAlgebra .bf16) stmts st = some t
  rw [hsplit, interp_run_append, h1, Option.bind_some]
  have hstep : Interp.step (FPValue.partialAlgebra .bf16) (stmts[3]'(by decide)) t = some t := by
    have hnotlt : ¬ (pid : Int) < (count : Int) := by omega
    have hrange : Interp.rangeInt (FPValue.partialAlgebra .bf16) "n" (pid : Int) (count : Int) 16
        (match stmts[3]'(by decide) with | .forRangeInt _ _ _ _ b => b | _ => []) t = some t := by
      rw [Interp.rangeInt]; simp [hnotlt]
    simpa [stmts, FinalRead.kernel_ring_reduce_non_tma.mirror, Interp.step, Interp.evalOp,
      t, state_getReg_same, state_getReg_other] using hrange
  simp [Interp.run, hstep]

/-- Every reader CTA `pid < numReaders tma rows cols` either owns at least one valid coordinate
or is an idle K14 CTA (`count (rows * cols) ≤ pid`, owning zero coordinates). -/
theorem reader_active_or_idle (tma : Bool) (rows cols pid : Nat)
    (hpid : pid < numReaders tma rows cols) :
    (∃ u : Coordinate rows cols, owner tma u = pid) ∨
    (tma = Bool.false ∧ (rows * cols + 32767) / 32768 ≤ pid ∧
      ∀ v : Coordinate rows cols, owner Bool.false v ≠ pid) := by
  cases tma with
  | «true» =>
    left
    simp only [numReaders, tiles, ↓reduceIte] at hpid
    set rT := (rows + 255) / 256
    set cT := (cols + 63) / 64
    have hcT_pos : 0 < cT := by
      by_contra h0; simp only [Nat.not_lt, Nat.le_zero] at h0; rw [h0, Nat.mul_zero] at hpid; omega
    have htr : pid / cT < rT := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have htc : pid % cT < cT := Nat.mod_lt pid hcT_pos
    have hrow : 256 * (pid / cT) < rows := by
      have : pid / cT < (rows + 255) / 256 := htr; omega
    have hcol : 64 * (pid % cT) < cols := by
      have : pid % cT < (cols + 63) / 64 := htc; omega
    refine ⟨(⟨256 * (pid / cT), hrow⟩, ⟨64 * (pid % cT), hcol⟩), ?_⟩
    simp only [owner, ↓reduceIte, tileIndex]
    have hd1 : 256 * (pid / cT) / 256 = pid / cT := by omega
    have hd2 : 64 * (pid % cT) / 64 = pid % cT := by omega
    rw [hd1, hd2]
    change (pid / cT) * cT + pid % cT = pid
    rw [Nat.mul_comm]; exact Nat.div_add_mod pid cT
  | «false» =>
    simp only [numReaders, Bool.false_eq_true, ↓reduceIte] at hpid
    by_cases hlt : pid < (rows * cols + 32767) / 32768
    · left
      have hidx : 32768 * pid < rows * cols := by omega
      have hcols_pos : 0 < cols := by
        by_contra h0; simp only [Nat.not_lt, Nat.le_zero] at h0; rw [h0, Nat.mul_zero] at hidx; omega
      have hrow : (32768 * pid) / cols < rows :=
        Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hidx (Nat.mul_comm rows cols))
      have hcol : (32768 * pid) % cols < cols := Nat.mod_lt _ hcols_pos
      refine ⟨(⟨(32768 * pid) / cols, hrow⟩, ⟨(32768 * pid) % cols, hcol⟩), ?_⟩
      simp only [owner, Bool.false_eq_true, ↓reduceIte, offset]
      have hdiv : (32768 * pid) / cols * cols + (32768 * pid) % cols = 32768 * pid := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod (32768 * pid) cols
      rw [hdiv]
      omega
    · right
      have hge : (rows * cols + 32767) / 32768 ≤ pid := Nat.not_lt.mp hlt
      refine ⟨rfl, hge, fun v => ?_⟩
      have hv := (index v).isLt
      change offset v < rows * cols at hv
      simp only [owner, Bool.false_eq_true, ↓reduceIte]
      omega

/-- Unified reader evaluation for every CTA `pid < numReaders tma rows cols` (both active CTAs
and idle K14 CTAs): whenever both rank-`r` slices in `p2p` decode to `srcWords (peer r)` and
`ownWords r`, `readerValues` succeeds and produces `addWords [srcWords (peer r) (index v), ownWords r (index v)]`
at every coordinate `v` owned by `pid`. -/
theorem readerValues_of_slices {tma rows cols pid} (hpid : pid < numReaders tma rows cols)
    (r : Fin 4) (s : DistState) (srcWords ownWords : Fin 4 → Fin (rows * cols) → Word)
    (hsrc : ∀ j : Fin (rows * cols),
      readBF16 (s.cell (Shard.dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j))
    (hown : ∀ j : Fin (rows * cols),
      readBF16 (s.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j)) :
    ∃ val, readerValues tma r rows cols pid s = some val ∧
      ∀ v : Coordinate rows cols, owner tma v = pid →
        val (output r (offset v)) =
          bf16Payload (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
  let words (q : Fin 2) : Fin (rows * cols) → Word :=
    if q = node r then ownWords r else srcWords (peer r)
  have hdiff (q : Fin 2) : other q ≠ q := by fin_cases q <;> decide
  have hatS (q : Fin 2) (j : Fin (rows * cols)) :
      readBF16 (s.cell (slot r q (rows * cols) j)) = some (words q j) := by
    by_cases hq : q = node r
    · subst q; simpa [words] using hown j
    · have ho : q = other (node r) := by
        have eqv (a b : Fin 2) (h : a ≠ b) : a = other b := by fin_cases a <;> fin_cases b <;> trivial
        exact eqv q (node r) hq
      rw [ho, ← ShardReaders.peer_dest]; simpa [words, hdiff] using hsrc j
  have hcoord (v : Coordinate rows cols) :
      ∃ f, ShardReaders.execute tma r rows cols (owner tma v) s = some f ∧
        (f.read "output" (offset v)).read .bf16 =
          some (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
    have hsum : addWords [words (other (node r)) (index v), words (node r) (index v)] =
        addWords [srcWords (peer r) (index v), ownWords r (index v)] := by
      simp [words, hdiff]
    rw [← hsum]
    cases tma
    · exact ShardReaders.k14_output r v s (fun q => words q (index v)) (fun q => hatS q (index v))
    · exact ShardReaders.k13_output r v s (fun q => words q (index v)) (fun q => hatS q (index v))
  rcases reader_active_or_idle tma rows cols pid hpid with ⟨u, hu⟩ | ⟨htma, hidle, hnoOwner⟩
  · obtain ⟨f, hran, _⟩ := hcoord u
    rw [hu] at hran
    have hout (v : Coordinate rows cols) (hv : owner tma v = pid) :
        (f.read "output" (offset v)).read .bf16 =
          some (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
      obtain ⟨g, hrg, hval⟩ := hcoord v
      rw [hv, hran] at hrg; cases hrg; exact hval
    have hvalid :
        (((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b))).all fun v =>
          decide (owner tma v ≠ pid) || ((f.read "output" (offset v)).read .bf16).isSome) = Bool.true := by
      apply List.all_eq_true.mpr
      intro v _
      by_cases hv : owner tma v = pid
      · simp [hv, hout v hv]
      · simp [hv]
    unfold readerValues
    rw [hran]
    change ∃ val, (guard _ >>= fun _ : Unit => some _) = some val ∧ _
    rw [show guard _ = (some () : Option Unit) from by unfold guard; exact if_pos hvalid]
    refine ⟨_, rfl, fun v hv => ?_⟩
    simp [output, hout v hv]
  · subst htma
    obtain ⟨f, hran⟩ := k14_idle_execute r rows cols pid s hidle
    have hvalid :
        (((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b))).all fun v =>
          decide (owner Bool.false v ≠ pid) || ((f.read "output" (offset v)).read .bf16).isSome) = Bool.true := by
      apply List.all_eq_true.mpr
      intro v _
      simp [hnoOwner v]
    unfold readerValues
    rw [hran]
    change ∃ val, (guard _ >>= fun _ : Unit => some _) = some val ∧ _
    rw [show guard _ = (some () : Option Unit) from by unfold guard; exact if_pos hvalid]
    exact ⟨_, rfl, fun v hv => (hnoOwner v hv).elim⟩

private def agentEvents (a : Agent) (h : History) : List Event :=
  h.filterMap fun
    | .issued b x => if b = a then some x.event else none
    | _ => none

private theorem fireHistory {l : Launch Nat} {a : Agent} {m f : Machine} {xs : List Emission} {vs}
    (g : FireGroup l a m xs f vs) :
    f.history = m.history ++ xs.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp [List.append_assoc]

/-- Local copy of transfer balance (zero `open private` from `CounterRuns`). -/
private def transferBalanced (m : Machine) (t : Transfer) : Prop :=
  m.trace.countP (fun x => x.2 = .initiate t) =
    m.trace.countP (fun x => x.2 = .complete t) + m.pending.countP (fun o => o.transfer = t)

private theorem issued_transferBalanced {P} {l : Launch P} {m : Machine} {x : Emission} {mem os v}
    (fires : Fire l m x mem os v) (a : Agent) (t : Transfer) (h : transferBalanced m t) :
    transferBalanced ⟨mem, m.history ++ [.issued a x], os⟩ t := by
  cases fires <;> simp_all [transferBalanced, Machine.trace, Occurrence.event?, List.countP_append,
    List.countP_cons, Nat.add_assoc, Nat.add_comm]

private theorem group_transferBalanced {P} {l : Launch P} {m f : Machine} {a xs vs}
    (run : FireGroup l a m xs f vs) (t : Transfer) (h : transferBalanced m t) :
    transferBalanced f t := by
  induction run with
  | nil => exact h
  | cons _ _ _ fire _ ih => exact ih (issued_transferBalanced fire a t h)

private theorem step_transferBalanced {P} {l : Launch P} {s f : Config P} {choice}
    (one : step l s choice f) (t : Transfer) (h : transferBalanced s.toMachine t) :
    transferBalanced f.toMachine t := by
  cases one with
  | segment => simpa [transferBalanced, Machine.trace, Occurrence.event?] using h
  | fire _ _ group => exact group_transferBalanced group t h
  | deliver pending _ _ _ _ _ _ =>
    simp [transferBalanced, Machine.trace, Occurrence.event?, List.countP_append,
      List.countP_cons, pending] at h ⊢
    split <;> simp_all
    omega

private theorem run_transferBalanced {P} {l : Launch P} {s f : Config P} {schedule}
    (steps : Run l s schedule f) (t : Transfer) (h : transferBalanced s.toMachine t) :
    transferBalanced f.toMachine t := by
  induction steps with
  | nil => exact h
  | cons one _ ih => exact ih (step_transferBalanced one t h)

theorem not_inFlight_of_pending_nil {P} {l : Launch P} {init : DistState} {cs s}
    (run : Run l (l.initial init) cs s) (hp : s.pending = []) (p : Addr) :
    ¬ InFlight s.trace p := by
  rintro ⟨tr, hlive, _⟩
  have hbal := run_transferBalanced run tr (by simp [transferBalanced, Launch.initial, Machine.trace])
  unfold transferBalanced at hbal; unfold Transfer.pending at hlive
  rw [hp] at hbal; simp at hbal; omega

/-! ## 3. Unconditional script position, `SoundLaunch`, and §5.9 `Call.RunAdmitted` -/

private def AgentPos (evs : List Event) (a : Agent) (seen : List Event) : Option (Cursor Nat) → Prop
  | none => seen = evs
  | some (.ready pc) => pc ≤ evs.length ∧ seen = evs.take pc
  | some (.waiting x xs k) =>
      ∃ pc e, evs[pc]? = some e ∧ x = ⟨a, e, .noValue⟩ ∧ xs = [] ∧
        (∀ vs, k vs = pc + 1) ∧ seen = evs.take pc

private theorem agentEvents_append (a : Agent) (h₁ h₂ : History) :
    agentEvents a (h₁ ++ h₂) = agentEvents a h₁ ++ agentEvents a h₂ := by
  simp [agentEvents, List.filterMap_append]

private theorem agentEvents_segment (a b : Agent) (R W : Set Addr) :
    agentEvents a [.segment b R W] = [] := rfl

private theorem agentEvents_delivered (a b : Agent) (t : Transfer) (n : Nat) :
    agentEvents a [.delivered b t n] = [] := rfl

private theorem agentEvents_issued_self (a : Agent) (x : Emission) :
    agentEvents a [.issued a x] = [x.event] := by
  simp [agentEvents]

private theorem agentEvents_issued_ne {a b : Agent} (hne : b ≠ a) (x : Emission) :
    agentEvents a [.issued b x] = [] := by
  simp [agentEvents, hne]

private theorem keepAgentPos {tma rows cols w} {a : Agent} {s f : Config Nat} {ch}
    (prev : AgentPos (script tma rows cols a) a (agentEvents a s.history) (s.pc a))
    (one : step (launch tma rows cols w) s ch f) :
    AgentPos (script tma rows cols a) a (agentEvents a f.history) (f.pc a) := by
  cases one with
  | @segment actor pc seg mem atPC _ _ _ _ =>
    by_cases eq : a = actor
    · subst eq
      rw [atPC] at prev
      obtain ⟨_, seen⟩ := prev
      change AgentPos _ _ (agentEvents a (s.history ++ [.segment a _ _])) (Function.update s.pc a _ a)
      rw [Function.update_self, agentEvents_append, agentEvents_segment, List.append_nil]
      simp only [launch]
      cases h : (script tma rows cols a)[pc]? with
      | some e => exact ⟨pc, e, h, rfl, rfl, fun _ => rfl, seen⟩
      | none =>
        have hge : (script tma rows cols a).length ≤ pc := List.getElem?_eq_none_iff.mp h
        exact seen.trans (List.take_of_length_le hge)
    · change AgentPos _ _ (agentEvents a (s.history ++ [.segment actor _ _])) (Function.update s.pc actor _ a)
      rw [Function.update_of_ne eq, agentEvents_append, agentEvents_segment, List.append_nil]
      exact prev
  | @fire actor x xs k final vs atPC _ grp =>
    change AgentPos _ _ (agentEvents a final.history) (Function.update s.pc actor _ a)
    rw [fireHistory grp, agentEvents_append]
    by_cases eq : a = actor
    · subst eq
      rw [atPC] at prev
      obtain ⟨pc, e, atCode, rfl, rfl, hk, seen⟩ := prev
      rw [Function.update_self, hk vs]
      simp only [List.map_cons, List.map_nil, agentEvents_issued_self]
      have hlt := (List.getElem?_eq_some_iff.mp atCode).1
      have hget := (List.getElem?_eq_some_iff.mp atCode).2
      exact ⟨Nat.succ_le_of_lt hlt, by rw [seen, List.take_succ_eq_append_getElem hlt, hget]⟩
    · rw [Function.update_of_ne eq]
      have hnil : agentEvents a ((x :: xs).map (.issued actor)) = [] := by
        induction (x :: xs) with
        | nil => rfl
        | cons y ys ih =>
          rw [List.map_cons, show Occurrence.issued actor y :: ys.map (.issued actor) =
            [.issued actor y] ++ ys.map (.issued actor) from rfl, agentEvents_append,
            agentEvents_issued_ne (Ne.symm eq), List.nil_append, ih]
      rw [hnil, List.append_nil]
      exact prev
  | deliver =>
    change AgentPos _ _ (agentEvents a (s.history ++ [.delivered _ _ _])) (s.pc a)
    rw [agentEvents_append, agentEvents_delivered, List.append_nil]
    exact prev

private theorem run_agentPos {tma rows cols w init cs f}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) (a : Agent) :
    AgentPos (script tma rows cols a) a (agentEvents a f.history) (f.pc a) := by
  have go {s z : Config Nat} {ys} (r : Run (launch tma rows cols w) s ys z)
      (h : AgentPos (script tma rows cols a) a (agentEvents a s.history) (s.pc a)) :
      AgentPos (script tma rows cols a) a (agentEvents a z.history) (z.pc a) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepAgentPos h one)
  apply go run
  simp only [Launch.initial, launch, agentEvents, List.filterMap_nil]
  cases ha : isActive tma rows cols a
  · exact (script_inactive tma rows cols a ha).symm
  · exact ⟨Nat.zero_le _, rfl⟩

private theorem agentEvents_prefix {tma rows cols w init cs f}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) (a : Agent) :
    agentEvents a f.history <+: script tma rows cols a := by
  have pos := run_agentPos run a
  cases hpc : f.pc a with
  | none => rw [hpc] at pos; rw [pos]
  | some cur =>
    rw [hpc] at pos
    cases cur with
    | ready pc => rw [pos.2]; exact List.take_prefix _ _
    | waiting x xs k => obtain ⟨pc, _, _, _, _, _, seen⟩ := pos; rw [seen]; exact List.take_prefix _ _

private theorem run_ownership {tma rows cols w init cs f}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) :
    ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a := by
  let P (s : Config Nat) :=
    (∀ a x xs k, s.pc a = some (.waiting x xs k) → x.actor = a ∧ xs = []) ∧
    (∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a)
  have stepP {s z : Config Nat} {ch} (hp : P s) (one : step (launch tma rows cols w) s ch z) : P z := by
    cases one with
    | @segment a pc _ _ _ _ _ _ _ =>
      refine ⟨fun b x xs k hpc => ?_, fun o ho b hprog => ?_⟩
      · by_cases eq : b = a
        · subst eq; simp only [Function.update_self, launch] at hpc
          cases hs : (script tma rows cols b)[pc]? with
          | none => simp [hs, Next.cursor] at hpc
          | some e =>
            simp only [hs, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, _⟩ := hpc; exact ⟨rfl, rfl⟩
        · simp only [Function.update_of_ne eq] at hpc; exact hp.1 b x xs k hpc
      · rcases List.mem_append.mp ho with ho | ho
        · exact hp.2 o ho b hprog
        · simp only [List.mem_singleton] at ho; subst ho; exact Option.some.inj hprog
    | @fire a x xs k final vs atPC _ grp =>
      obtain ⟨hact, rfl⟩ := hp.1 a x xs k atPC
      refine ⟨fun b x' xs' k' hpc => ?_, fun o ho b hprog => ?_⟩
      · by_cases eq : b = a
        · subst eq; simp only [Function.update_self] at hpc; cases hpc
        · simp only [Function.update_of_ne eq] at hpc; exact hp.1 b x' xs' k' hpc
      · rw [fireHistory grp] at ho
        rcases List.mem_append.mp ho with ho | ho
        · exact hp.2 o ho b hprog
        · simp only [List.map_cons, List.map_nil, List.mem_singleton] at ho
          subst ho; exact hact.trans (Option.some.inj hprog)
    | deliver =>
      refine ⟨hp.1, fun o ho b hprog => ?_⟩
      rcases List.mem_append.mp ho with ho | ho
      · exact hp.2 o ho b hprog
      · simp only [List.mem_singleton] at ho; subst ho; cases hprog
  have go {s z : Config Nat} {ys} (r : Run (launch tma rows cols w) s ys z) (hp : P s) : P z := by
    induction r with
    | nil => exact hp
    | cons one _ ih => exact ih (stepP hp one)
  exact (go run ⟨(fun a _ _ _ h => by simp only [Launch.initial, launch] at h; split_ifs at h <;> cases h),
    (fun _ h => by simp [Launch.initial] at h)⟩).2

private theorem run_proxy_empty_segments {tma rows cols w init cs f}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) (r : Fin 4) :
    ∀ R W, Occurrence.segment (proxy tma rows cols r.val) R W ∈ f.history → R = ∅ ∧ W = ∅ := by
  let P (s : Config Nat) := ∀ R W, Occurrence.segment (proxy tma rows cols r.val) R W ∈ s.history → R = ∅ ∧ W = ∅
  have go {s z : Config Nat} {ys} (rr : Run (launch tma rows cols w) s ys z) (hp : P s) : P z := by
    induction rr with
    | nil => exact hp
    | cons one _ ih =>
      apply ih; intro R W hmem
      cases one with
      | @segment a pc seg mem _ code _ _ _ =>
        rcases List.mem_append.mp hmem with hmem | hmem
        · exact hp R W hmem
        · simp only [List.mem_singleton, Occurrence.segment.injEq] at hmem
          obtain ⟨rfl, rfl, rfl⟩ := hmem
          rw [code, proxy_segment_idle]; exact ⟨rfl, rfl⟩
      | fire _ _ grp =>
        rw [fireHistory grp] at hmem
        rcases List.mem_append.mp hmem with hmem | hmem
        · exact hp R W hmem
        · obtain ⟨_, _, eq⟩ := List.mem_map.mp hmem; cases eq
      | deliver =>
        rcases List.mem_append.mp hmem with hmem | hmem
        · exact hp R W hmem
        · simp at hmem
  exact go run (fun _ _ h => by simp [Launch.initial] at h)

private theorem closed_active (tma : Bool) (rows cols : Nat) (w : CellWrites) :
    (launch tma rows cols w).Closed (fun a _ => isActive tma rows cols a = Bool.true) := by
  refine ⟨fun a pc h => ?_, fun _ _ _ _ _ _ act _ _ => act⟩
  simp only [launch] at h
  cases ha : isActive tma rows cols a
  · simp [ha] at h
  · exact ha

private theorem emits_within_mem {tma rows cols w x}
    (hx : (launch tma rows cols w).EmitsWithin (fun a _ => isActive tma rows cols a = Bool.true) x) :
    isActive tma rows cols x.actor = Bool.true ∧ x.event ∈ script tma rows cols x.actor := by
  obtain ⟨a, pc, σ, h, t, k, act, nx, hmem⟩ := hx
  simp only [launch] at nx
  cases he : (script tma rows cols a)[pc]? with
  | none => simp [he] at nx
  | some e =>
    simp only [he, Next.emitGroup.injEq] at nx
    obtain ⟨rfl, rfl, _⟩ := nx
    rw [List.mem_singleton] at hmem; subst hmem
    exact ⟨act, List.mem_of_getElem? he⟩

private theorem non_proxy_quiet {tma rows cols w init cs f}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f)
    {y : Agent × Event} (hy : y ∈ f.trace) (np : ∀ r : Fin 4, y.1 ≠ proxy tma rows cols r.val) :
    (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier := by
  have event_cases {x : Emission}
      (hx : (launch tma rows cols w).EmitsWithin (fun a _ => isActive tma rows cols a = Bool.true) x)
      (nx : ∀ r : Fin 4, x.actor ≠ proxy tma rows cols r.val) :
      (∃ r : Fin 4, x.event = .initiate (Shard.packet r (rows * cols))) ∨
      (∃ r : Fin 4, x.event = (book tma rows cols r).acquire) := by
    obtain ⟨act, hmem⟩ := emits_within_mem hx
    rcases active_cases act with ⟨r, hr⟩ | ⟨r, pid, hpos, hlt, hr⟩ | ⟨r, hr⟩
    · rw [hr] at hmem
      by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn r] at hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with h | h
        · exact Or.inl ⟨r, h⟩
        · exact Or.inr ⟨r, h⟩
      · rw [script_sender_zero tma rows cols (by omega) r, List.mem_singleton] at hmem
        exact Or.inl ⟨r, hmem⟩
    · rw [hr, script_reader_pos tma rows cols r hpos hlt, List.mem_singleton] at hmem
      exact Or.inr ⟨r, hmem⟩
    · exact (nx r hr).elim
  rcases Run.sources_within (closed_active tma rows cols w) run y hy with
    ⟨x, hx, rfl⟩ | ⟨x, t, hx, hinit, rfl⟩
  · rcases event_cases hx np with ⟨r, he⟩ | ⟨r, he⟩
    · rw [he]; exact ⟨fun _ h => by simp [Event.bump?] at h, fun _ _ _ _ h => by cases h⟩
    · rw [he]
      exact ⟨fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at h,
        fun c cmp n m h => by
          simp only [book, CurrentStreamOrder.Bookkeeping.acquire, Event.wait.injEq] at h
          obtain ⟨rfl, -⟩ := h; simp [Counter.IsBarrier]⟩
  · rcases event_cases hx np with ⟨r, he⟩ | ⟨r, he⟩
    · rw [he, Event.initiate.injEq] at hinit; subst hinit
      refine ⟨fun b hb => ?_, fun _ _ _ _ h => by cases h⟩
      simp only [Event.bump?, packet_completion, Option.some.injEq] at hb
      subst hb; simp [Shard.finished, Counter.IsBarrier]
    · rw [he] at hinit; simp [book, CurrentStreamOrder.Bookkeeping.acquire] at hinit

private theorem trace_filter_proxy {tma rows cols w init cs f}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) (r : Fin 4) :
    f.trace.filter (fun y => decide (y.1 = proxy tma rows cols r.val)) =
      (agentEvents (proxy tma rows cols r.val) f.history).map (proxy tma rows cols r.val, ·) := by
  have hown := run_ownership run
  have hnodel : ∀ a t st, Occurrence.delivered a t st ∈ f.history → a ≠ proxy tma rows cols r.val := by
    intro a t st hmem eq; subst eq
    have ht : (proxy tma rows cols r.val, Event.complete t) ∈ f.trace :=
      List.mem_filterMap.mpr ⟨_, hmem, rfl⟩
    rcases Run.sources_within (closed_active tma rows cols w) run _ ht with
      ⟨x, hx, heq⟩ | ⟨x, t', hx, hinit, heq⟩
    · obtain ⟨hact_eq, hev⟩ := Prod.mk.inj heq
      obtain ⟨_, hmem'⟩ := emits_within_mem hx
      rw [← hact_eq, script_proxy] at hmem'
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem'
      rcases hmem' with h | h | h | h | h | h | h <;> rw [← hev] at h <;> cases h
    · obtain ⟨hact_eq, hev⟩ := Prod.mk.inj heq
      obtain ⟨_, hmem'⟩ := emits_within_mem hx
      rw [← hact_eq, script_proxy] at hmem'
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem'
      rcases hmem' with h | h | h | h | h | h | h <;> rw [hinit] at h <;> cases h
  have go : ∀ h : History,
      (∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a) →
      (∀ a t st, Occurrence.delivered a t st ∈ h → a ≠ proxy tma rows cols r.val) →
      (h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = proxy tma rows cols r.val)) =
        (agentEvents (proxy tma rows cols r.val) h).map (proxy tma rows cols r.val, ·) := by
    intro h
    induction h with
    | nil => intros; rfl
    | cons o rest ih =>
      intro own del
      have ih' := ih (fun o' ho => own o' (.tail _ ho)) (fun a t st ho => del a t st (.tail _ ho))
      cases o with
      | segment => simpa [agentEvents, Occurrence.event?] using ih'
      | issued b x =>
        have hx : x.actor = b := own _ (.head _) b rfl
        subst hx
        by_cases hb : x.actor = proxy tma rows cols r.val
        · simp [agentEvents, Occurrence.event?, hb]; exact ih'
        · simpa [agentEvents, Occurrence.event?, hb] using ih'
      | delivered a t st =>
        simpa [agentEvents, Occurrence.event?, del a t st (.head _)] using ih'
  exact go f.history hown hnodel

private theorem proxy_plan_roster (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin 4) :
    RosterDiscipline (launch tma rows cols w)
      ((ranks.map waitFor ++ [arrive, waitAll]).map (proxy tma rows cols r.val, ·)) := by
  have hmem : proxy tma rows cols r.val ∈ ranks.map (proxy tma rows cols) := by fin_cases r <;> simp [ranks]
  have hrost : (launch tma rows cols w).roster (.rendezvous 1) = some (ranks.map (proxy tma rows cols)) := by
    simp [launch]
  have hnodup : (ranks.map (proxy tma rows cols)).Nodup := by
    simp [ranks, proxy]
  refine RosterDiscipline.of_entries fun i hi c barrier => ?_
  simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
    List.length_cons, List.length_nil] at hi
  rcases i with _ | _ | _ | _ | _ | _ | i
  all_goals first
    | omega
    | simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
        List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons, List.take_zero]
  all_goals refine ⟨fun b hb hc => ?_, fun cmp n m ms hw hr => ?_⟩
  all_goals first
    | (simp [waitFor, waitAll, Event.bump?] at hb; done)
    | (simp only [arrive, Event.bump?, Option.some.injEq] at hb
       subst hb; subst hc
       exact ⟨_, _, hrost, hnodup, rfl, hmem, rfl, .inl (by simp [Trace.arrivals, waitFor, Event.bump?])⟩)
    | (simp [arrive] at hw; done)
    | (simp only [waitFor, Event.wait.injEq] at hw
       obtain ⟨rfl, -⟩ := hw
       simp [Counter.IsBarrier] at barrier; done)
    | (simp only [waitAll, Event.wait.injEq] at hw
       obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
       rw [hrost, Option.some.injEq] at hr
       subst hr
       refine ⟨hmem, rfl, ?_, ?_⟩ <;>
         simp [Trace.arrivals, waitFor, arrive, Event.bump?, ranks])

/-- Unconditional M2 `RosterDiscipline` on every reachable run of `WholeGrid.launch`. -/
theorem whole_grid_rosters {tma rows cols w init cs f}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) :
    RosterDiscipline (launch tma rows cols w) f.trace := by
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases px : ∃ r : Fin 4, x = proxy tma rows cols r.val
  · obtain ⟨r, rfl⟩ := px
    rw [trace_filter_proxy run r]
    have hpre : agentEvents (proxy tma rows cols r.val) f.history <+:
        (ranks.map waitFor ++ [arrive, waitAll]) ++ [(book tma rows cols r).release] := by
      have h := agentEvents_prefix run (proxy tma rows cols r.val)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    refine RosterDiscipline.of_prefix ?_ (hpre.map _)
    rw [List.map_append]
    exact (proxy_plan_roster tma rows cols w r).append_quiet fun y hy => by
      simp only [List.map_cons, List.map_nil, List.mem_singleton] at hy
      subst hy
      exact ⟨fun b hb => by
        simp only [book, CurrentStreamOrder.Bookkeeping.release, Event.bump?, Option.some.injEq] at hb
        subst hb; simp [Counter.IsBarrier],
        fun _ _ _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.release] at h⟩
  · refine RosterDiscipline.of_quiet fun y hy => ?_
    obtain ⟨hy, hx⟩ := List.mem_filter.mp hy
    have hx : y.1 = x := of_decide_eq_true hx
    exact non_proxy_quiet run hy fun r e => px ⟨r, hx.symm.trans e⟩

/-- Unconditional signed `SoundLaunch` for the whole-grid K12 → §5.9 barrier → K13/K14 launch. -/
theorem whole_grid_sound (tma : Bool) (rows cols : Nat) (w : CellWrites) :
    SoundLaunch (launch tma rows cols w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := by
    intro a pc
    simp only [launch]
    cases a with
    | cta c =>
      rcases c with ⟨rk, pids⟩
      cases pids with
      | nil => exact Tests.FetchAddObservation.emptySound _
      | cons pid rest =>
        cases rest with
        | nil =>
          dsimp only
          split_ifs with h1 h2
          · exact ShardReaders.footprint tma ⟨rk, h1⟩ rows cols pid
          · exact Tests.FetchAddObservation.emptySound _
          · exact Tests.FetchAddObservation.emptySound _
        | cons _ _ => exact Tests.FetchAddObservation.emptySound _
    | rank _ => exact Tests.FetchAddObservation.emptySound _
    | group _ _ => exact Tests.FetchAddObservation.emptySound _
    | thread _ _ _ => exact Tests.FetchAddObservation.emptySound _
  pidLength := by
    intro a c hstart hca
    simp only [launch] at hstart
    cases ha : isActive tma rows cols a
    · simp [ha] at hstart
    · rcases active_cases ha with ⟨r, rfl⟩ | ⟨r, pid, _, _, rfl⟩ | ⟨r, rfl⟩ <;>
        cases hca <;> rfl
  groups := by
    intro a pc s h t k hnext
    simp only [launch] at hnext
    cases he : (script tma rows cols a)[pc]? with
    | none => simp [he] at hnext
    | some e =>
      simp only [he, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      exact ⟨Or.inl rfl, by simpa using Tests.FetchAddObservation.own a⟩
  nestedPath := by
    intro s cs f run x hx y hy a px py
    rw [run_ownership run x hx a px, run_ownership run y hy a py]
    exact Or.inl (Tests.FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s cs f run x hx y hy c g t ox oy a b px py
    exact (run_ownership run x hx a px).symm.trans (ox.trans (oy.symm.trans (run_ownership run y hy b py)))
  rosters := fun _ _ _ run => whole_grid_rosters run

#axiomsClean whole_grid_sound
#print_trust_assumptions whole_grid_sound

private theorem next_agentEvent {h : History} {i : Nat} {a : Agent} {x : Emission}
    (atI : h[i]? = some (.issued a x)) :
    (agentEvents a h)[(agentEvents a (h.take i)).length]? = some x.event := by
  obtain ⟨lt, hi⟩ := List.getElem?_eq_some_iff.mp atI
  have eqn := List.take_append_drop i h
  rw [List.drop_eq_getElem_cons lt, hi] at eqn
  conv_lhs => arg 1; rw [← eqn]
  simp [agentEvents]

private def arrivalPred (y : Agent × Event) : Bool :=
  match y.2.bump?.map (·.counter) with
  | some (Counter.phase ..) | some (Counter.rendezvous ..) => Bool.true
  | _ => Bool.false

/-- §5.9 `HostBarrier.Call.RunAdmitted` holds on every reachable history of the whole-grid
launch under the registered same-rank stream-join assumption (`same_rank_stream_join_order`). -/
theorem whole_grid_reachable_admission {tma rows cols w init cs f} (r : Fin 4)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f)
    (joins : ∀ k ∈ world tma rows cols, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call tma rows cols r.val).RunAdmitted (world tma rows cols) issued round
      (launch tma rows cols w) f.history := by
  have hown := run_ownership run
  have hmemWorld : ∀ k ∈ world tma rows cols, ∃ q : Fin 4, k = call tma rows cols q.val := by
    intro k hk
    simp only [world, ranks, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl | rfl
    exacts [⟨0, rfl⟩, ⟨1, rfl⟩, ⟨2, rfl⟩, ⟨3, rfl⟩]
  refine ⟨team_admitted tma rows cols r joins, ?_, rfl, ?_, ?_⟩
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : agentEvents (proxy tma rows cols q.val) f.history <+:
        (call tma rows cols q.val).plan (world tma rows cols) issued round ++ [(book tma rows cols q).release] := by
      rw [call_plan tma rows cols q]
      have h := agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    constructor
    · intro i a e hit act
      have ho := hown (.issued a e) (List.mem_of_getElem? hit) a rfl
      exact ho.symm.trans act
    · intro i x hit prog bound
      change x.program? = some (proxy tma rows cols q.val) at prog
      cases x with
      | delivered => trivial
      | segment a R W =>
        cases Option.some.inj prog
        exact run_proxy_empty_segments run q R W (List.mem_of_getElem? hit)
      | issued a e =>
        cases Option.some.inj prog
        have ho := hown (.issued (proxy tma rows cols q.val) e) (List.mem_of_getElem? hit)
          (proxy tma rows cols q.val) rfl
        refine ⟨ho, ?_⟩
        have h := next_agentEvent hit
        obtain ⟨more, eqn⟩ := hpre
        have hlt := (List.getElem?_eq_some_iff.mp h).1
        change (agentEvents (proxy tma rows cols q.val) (f.history.take i)).length + 1 <
          ((call tma rows cols q.val).plan (world tma rows cols) issued round).length at bound
        change ((call tma rows cols q.val).plan (world tma rows cols) issued round)[
          (agentEvents (proxy tma rows cols q.val) (f.history.take i)).length]? = some e.event
        rw [← List.getElem?_append_left (l₂ := [(book tma rows cols q).release]) (by omega),
          ← eqn, List.getElem?_append_left hlt]
        exact h
  · simp [launch, HostBarrier.counter, WorldBarrier.round, world, call]
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : f.trace.filter (fun y => decide (y.1 = proxy tma rows cols q.val)) <+:
        ((ranks.map waitFor ++ [arrive, waitAll] ++ [(book tma rows cols q).release]).map
          (proxy tma rows cols q.val, ·)) := by
      rw [trace_filter_proxy run q]
      have h := agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      exact (by simpa [List.append_assoc] using h : _ <+: _).map _
    have hcnt := List.IsPrefix.countP_le (p := arrivalPred) hpre
    have hquiet : ([(book tma rows cols q).release].map (proxy tma rows cols q.val, ·)).countP arrivalPred = 0 := by
      simp [arrivalPred, book, CurrentStreamOrder.Bookkeeping.release, Event.bump?]
    have hone : ((ranks.map waitFor ++ [arrive, waitAll] ++ [(book tma rows cols q).release]).map
        (proxy tma rows cols q.val, ·)).countP arrivalPred = 1 := by
      rw [List.map_append, List.countP_append, hquiet]
      simp [ranks, waitFor, arrive, waitAll, arrivalPred, Event.bump?]
    rw [hone, List.countP_filter] at hcnt
    simpa only [barrierArrivals, Machine.trace, arrivalPred, Bool.and_comm] using hcnt

#axiomsClean whole_grid_reachable_admission
#print_trust_assumptions whole_grid_reachable_admission

/-! ## 4. Reachable invariant for causal ordering, transfer accounting, and whole-grid memory -/

private def proxyCount (tma : Bool) (rows cols : Nat) (h : History) (r : Fin 4) : Nat :=
  (agentEvents (proxy tma rows cols r.val) h).length

private abbrev k12Issued (h : History) (r : Fin 4) : Prop :=
  1 ≤ (agentEvents (Shard.sender r) h).length

private def delCount (rows cols : Nat) (h : History) (r : Fin 4) : Nat :=
  (h.filterMap Occurrence.event?).countP (fun ae => decide (ae.2 = .complete (Shard.packet r (rows * cols))))

private def pendingOf (rows cols : Nat) (s : Config Nat) (r : Fin 4) : Nat :=
  s.pending.countP (fun o => decide (o.transfer = Shard.packet r (rows * cols)))

private inductive HistOcc (tma : Bool) (rows cols : Nat) : Occurrence → Prop where
  | idle (a : Agent) (act : isActive tma rows cols a = Bool.true) :
      HistOcc tma rows cols (.segment a ∅ ∅)
  | reader (r : Fin 4) (pid : Nat) (hpid : pid < numReaders tma rows cols) :
      HistOcc tma rows cols (readerOcc tma rows cols pid r)
  | issued (a : Agent) (e : Event) (act : isActive tma rows cols a = Bool.true)
      (mem : e ∈ script tma rows cols a) :
      HistOcc tma rows cols (.issued a ⟨a, e, .noValue⟩)
  | delivered (r : Fin 4) (start : Nat) :
      HistOcc tma rows cols (.delivered (Shard.sender r) (Shard.packet r (rows * cols)) start)

private structure GridInv (tma : Bool) (rows cols : Nat) (w : CellWrites) (init : DistState)
    (s : Config Nat) : Prop where
  pos : ∀ a, AgentPos (script tma rows cols a) a (agentEvents a s.history) (s.pc a)
  inactive : ∀ a, isActive tma rows cols a = Bool.false → s.pc a = none
  histClass : ∀ o ∈ s.history, HistOcc tma rows cols o
  pendingClass : ∀ o ∈ s.pending, ∃ r : Fin 4, o = Shard.outstanding r (rows * cols) o.start init
  balance : ∀ r : Fin 4,
    pendingOf rows cols s r + delCount rows cols s.history r =
      if k12Issued s.history r then 1 else 0
  delCntEq : ∀ r : Fin 4,
    Counter.value (launch tma rows cols w).initialCount s.trace (.delivered (Shard.sender r)) =
      delCount rows cols s.history r
  rendCntEq :
    Counter.value (launch tma rows cols w).initialCount s.trace (.rendezvous 1) =
      (if 5 ≤ proxyCount tma rows cols s.history 0 then 1 else 0) +
      (if 5 ≤ proxyCount tma rows cols s.history 1 then 1 else 0) +
      (if 5 ≤ proxyCount tma rows cols s.history 2 then 1 else 0) +
      (if 5 ≤ proxyCount tma rows cols s.history 3 then 1 else 0)
  memMarker : ∀ r : Fin 4,
    (s.mem.cell (marker r)).readAs .nat =
      some (if 7 ≤ proxyCount tma rows cols s.history r then 1 else 0)
  memSrc : ∀ (r : Fin 4) (j : Fin (rows * cols)),
    s.mem.cell (Shard.source r (rows * cols) j) = init.cell (Shard.source r (rows * cols) j)
  memOwn : ∀ (r : Fin 4) (j : Fin (rows * cols)),
    s.mem.cell (slot r (node r) (rows * cols) j) = init.cell (slot r (node r) (rows * cols) j)
  memDst : ∀ (r : Fin 4) (j : Fin (rows * cols)),
    s.mem.cell (Shard.dest r (rows * cols) j) =
      if delCount rows cols s.history r = 1 then init.cell (Shard.source r (rows * cols) j)
      else init.cell (Shard.dest r (rows * cols) j)
  memFrame : ∀ p,
    (∀ r : Fin 4, p ≠ marker r) →
    (∀ (r : Fin 4) (j : Fin (rows * cols)), p ≠ Shard.dest r (rows * cols) j) →
    (∀ (r : Fin 4) (u : Coordinate rows cols), p ≠ output r (offset u)) →
    s.mem.cell p = init.cell p
  memOut : ∀ (r : Fin 4) (pid : Nat), pid < numReaders tma rows cols →
    s.pc (ShardReaders.actor r pid) = none →
    ∀ (σ : DistState) (val : Addr → MemCell),
      (∀ j : Fin (rows * cols), σ.cell (Shard.dest (peer r) (rows * cols) j) =
        init.cell (Shard.source (peer r) (rows * cols) j)) →
      (∀ j : Fin (rows * cols), σ.cell (slot r (node r) (rows * cols) j) =
        init.cell (slot r (node r) (rows * cols) j)) →
      readerValues tma r rows cols pid σ = some val →
      ∀ p ∈ ShardReaders.writes tma r rows cols pid, s.mem.cell p = val p
  uniqDel : ∀ (r : Fin 4) (i j si sj : Nat),
    s.history[i]? = some (.delivered (Shard.sender r) (Shard.packet r (rows * cols)) si) →
    s.history[j]? = some (.delivered (Shard.sender r) (Shard.packet r (rows * cols)) sj) →
    i = j
  uniqIssued : ∀ (a : Agent) (e : Event) (i j : Nat),
    s.history[i]? = some (.issued a ⟨a, e, .noValue⟩) →
    s.history[j]? = some (.issued a ⟨a, e, .noValue⟩) →
    i = j
  nonemptySeg : ∀ (i : Nat) (a : Agent) (R W : Set Addr),
    s.history[i]? = some (.segment a R W) → (R ≠ ∅ ∨ W ≠ ∅) →
    ∃ (r : Fin 4) (pid : Nat), pid < numReaders tma rows cols ∧
      a = ShardReaders.actor r pid ∧
      R = ShardReaders.reads r (rows * cols) ∧ W = ShardReaders.writes tma r rows cols pid ∧
      s.pc (ShardReaders.actor r pid) = none ∧
      (∀ j, s.history[j]? = some (.segment a R W) → j = i) ∧
      ∃ i_acq, i_acq < i ∧
        s.history[i_acq]? = some (.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid))
  delBeforeWait : ∀ (r k : Fin 4) (i_w : Nat),
    s.history[i_w]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, waitFor k.val, .noValue⟩) →
    ∃ i_d start, i_d < i_w ∧
      s.history[i_d]? = some (.delivered (Shard.sender k) (Shard.packet k (rows * cols)) start)
  waitBeforeArr : ∀ (r k : Fin 4) (i_a : Nat),
    s.history[i_a]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, arrive, .noValue⟩) →
    ∃ i_w, i_w < i_a ∧
      s.history[i_w]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, waitFor k.val, .noValue⟩)
  arrBeforeGe4 : ∀ (r : Fin 4) (i_g : Nat),
    s.history[i_g]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, waitAll, .noValue⟩) →
    ∀ k : Fin 4, ∃ i_a, i_a < i_g ∧
      s.history[i_a]? = some (.issued (proxy tma rows cols k.val)
        ⟨proxy tma rows cols k.val, arrive, .noValue⟩)
  ge4BeforeRel : ∀ (r : Fin 4) (i_rel : Nat),
    s.history[i_rel]? = some (.issued (proxy tma rows cols r.val) (release tma rows cols r)) →
    ∃ i_g, i_g < i_rel ∧
      s.history[i_g]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, waitAll, .noValue⟩)
  relBeforeAcq : ∀ (r : Fin 4) (pid : Nat), pid < numReaders tma rows cols →
    ∀ (i_acq : Nat),
    s.history[i_acq]? = some (.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid)) →
    ∃ i_rel, i_rel < i_acq ∧
      s.history[i_rel]? = some (.issued (proxy tma rows cols r.val) (release tma rows cols r))

/-! ### Helper lemmas for preserving `Inv` -/

private theorem script_nodup (tma : Bool) (rows cols : Nat) (a : Agent) :
    (script tma rows cols a).Nodup := by
  by_cases ha : isActive tma rows cols a = Bool.true
  · rcases active_cases ha with ⟨r, rfl⟩ | ⟨r, pid, hpos, hlt, rfl⟩ | ⟨r, rfl⟩
    · by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn r]
        simp [book, CurrentStreamOrder.Bookkeeping.acquire]
      · rw [script_sender_zero tma rows cols (by omega) r]; simp
    · rw [script_reader_pos tma rows cols r hpos hlt]; simp
    · rw [script_proxy]
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release,
        WorldBarrier.issuer]
  · rw [script_inactive tma rows cols a (by cases h : isActive tma rows cols a <;> simp_all)]
    simp

private theorem agentEvents_mem_iff {a : Agent} {e : Event} {h : History}
    (hcls : ∀ o ∈ h, ∀ b x, o = .issued b x → x = ⟨b, x.event, .noValue⟩) :
    e ∈ agentEvents a h ↔ ∃ i : Nat, h[i]? = some (Occurrence.issued a ⟨a, e, .noValue⟩) := by
  constructor
  · intro hm
    obtain ⟨o, ho, hmap⟩ := List.mem_filterMap.mp hm
    cases o with
    | segment => simp at hmap
    | delivered => simp at hmap
    | issued b x =>
      simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hmap
      obtain ⟨rfl, rfl⟩ := hmap
      have hx := hcls _ ho b x rfl
      obtain ⟨i, hi, hget⟩ := List.mem_iff_getElem.mp ho
      exact ⟨i, by rw [List.getElem?_eq_getElem hi, hget, hx]⟩
  · rintro ⟨i, hi⟩
    exact List.mem_filterMap.mpr ⟨Occurrence.issued a ⟨a, e, .noValue⟩, List.mem_of_getElem? hi, by simp⟩

private theorem histClass_issued_shape {tma rows cols} {o : Occurrence}
    (h : HistOcc tma rows cols o) {b : Agent} {x : Emission} (heq : o = .issued b x) :
    x = ⟨b, x.event, .noValue⟩ := by
  cases h with
  | idle => cases heq
  | reader => cases heq
  | delivered => cases heq
  | issued a e _ _ =>
    cases heq; rfl

private theorem agentEvents_take_has {tma rows cols w init s} (inv : GridInv tma rows cols w init s)
    {a : Agent} {idx : Nat} {e : Event}
    (hget : (script tma rows cols a)[idx]? = some e)
    (hlen : idx < (agentEvents a s.history).length) :
    ∃ i : Nat, s.history[i]? = some (Occurrence.issued a ⟨a, e, .noValue⟩) := by
  have hpre : agentEvents a s.history <+: script tma rows cols a := by
    have hp := inv.pos a
    cases hpc : s.pc a with
    | none => rw [hpc] at hp; rw [hp]
    | some cur =>
      rw [hpc] at hp
      cases cur with
      | ready pc => rw [hp.2]; exact List.take_prefix _ _
      | waiting _ _ _ => obtain ⟨_, _, _, _, _, _, seen⟩ := hp; rw [seen]; exact List.take_prefix _ _
  obtain ⟨rest, hrest⟩ := hpre
  have hmem : e ∈ agentEvents a s.history := by
    have h1 : (agentEvents a s.history)[idx]? = some e := by
      rw [← hget, ← hrest, List.getElem?_append_left hlen]
    exact List.mem_of_getElem? h1
  exact (agentEvents_mem_iff (fun o ho _ _ heq => histClass_issued_shape (inv.histClass o ho) heq)).mp hmem

private theorem delCount_append (rows cols : Nat) (h₁ h₂ : History) (r : Fin 4) :
    delCount rows cols (h₁ ++ h₂) r = delCount rows cols h₁ r + delCount rows cols h₂ r := by
  simp [delCount, List.filterMap_append, List.countP_append]

private theorem delCount_segment (rows cols : Nat) (a : Agent) (R W : Set Addr) (r : Fin 4) :
    delCount rows cols [.segment a R W] r = 0 := rfl

private theorem delCount_issued (rows cols : Nat) (a : Agent) (x : Emission) (r : Fin 4)
    (hnotc : ∀ t, x.event ≠ .complete t) :
    delCount rows cols [.issued a x] r = 0 := by
  simp [delCount, Occurrence.event?, hnotc]

private theorem delCount_delivered_self (rows cols : Nat) (r : Fin 4) (start : Nat) :
    delCount rows cols [.delivered (Shard.sender r) (Shard.packet r (rows * cols)) start] r = 1 := by
  simp [delCount, Occurrence.event?]

private theorem delCount_delivered_ne (rows cols : Nat) {q r : Fin 4} (hne : q ≠ r) (start : Nat) :
    delCount rows cols [.delivered (Shard.sender q) (Shard.packet q (rows * cols)) start] r = 0 := by
  have hnp : Shard.packet q (rows * cols) ≠ Shard.packet r (rows * cols) :=
    fun h => hne (packet_inj h)
  simp [delCount, Occurrence.event?, hnp]

private theorem delCount_pos_iff {tma rows cols w init s} (inv : GridInv tma rows cols w init s) (r : Fin 4) :
    0 < delCount rows cols s.history r ↔
      ∃ (i : Nat) (start : Nat), s.history[i]? = some (Occurrence.delivered (Shard.sender r) (Shard.packet r (rows * cols)) start) := by
  constructor
  · intro hpos
    obtain ⟨ae, hae, hdec⟩ := List.countP_pos_iff.mp hpos
    have hcomp : ae.2 = .complete (Shard.packet r (rows * cols)) := of_decide_eq_true hdec
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hae
    cases inv.histClass o ho with
    | idle => simp [Occurrence.event?] at hoe
    | reader => simp [readerOcc, Occurrence.event?] at hoe
    | issued a e act mem =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe
      rw [← hoe] at hcomp
      rcases active_cases act with ⟨q, rfl⟩ | ⟨q, pid, hpos', hlt', rfl⟩ | ⟨q, rfl⟩
      · by_cases hn : 0 < numReaders tma rows cols
        · rw [script_sender_pos tma rows cols hn q] at mem
          simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
          rcases mem with rfl | rfl <;> cases hcomp
        · rw [script_sender_zero tma rows cols (by omega) q, List.mem_singleton] at mem
          subst mem; cases hcomp
      · rw [script_reader_pos tma rows cols q hpos' hlt', List.mem_singleton] at mem
        subst mem; simp [book, CurrentStreamOrder.Bookkeeping.acquire] at hcomp
      · rw [script_proxy] at mem
        simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
        rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> cases hcomp
    | delivered q start =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe
      rw [← hoe] at hcomp
      have hqr : q = r := packet_inj (Event.complete.inj hcomp)
      subst hqr
      obtain ⟨i, hi, hget⟩ := List.mem_iff_getElem.mp ho
      exact ⟨i, start, by rw [List.getElem?_eq_getElem hi, hget]⟩
  · rintro ⟨i, start, hi⟩
    apply List.countP_pos_iff.mpr
    exact ⟨(Shard.sender r, .complete (Shard.packet r (rows * cols))),
      List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, rfl⟩, by simp⟩

private theorem inv_del_of_reader_acq {tma rows cols w init s} (inv : GridInv tma rows cols w init s)
    (r : Fin 4) {pid : Nat} (hpid : pid < numReaders tma rows cols)
    {i_acq : Nat} (hi : s.history[i_acq]? = some (.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid))) :
    delCount rows cols s.history (peer r) = 1 := by
  obtain ⟨i_rel, _, hi_rel⟩ := inv.relBeforeAcq r pid hpid i_acq hi
  obtain ⟨i_g, _, hi_g⟩ := inv.ge4BeforeRel r i_rel hi_rel
  obtain ⟨i_a, _, hi_a⟩ := inv.arrBeforeGe4 r i_g hi_g r
  obtain ⟨i_w, _, hi_w⟩ := inv.waitBeforeArr r (peer r) i_a hi_a
  obtain ⟨i_d, start, _, hi_d⟩ := inv.delBeforeWait r (peer r) i_w hi_w
  have hpos : 0 < delCount rows cols s.history (peer r) :=
    (delCount_pos_iff inv (peer r)).mpr ⟨i_d, start, hi_d⟩
  have hbal := inv.balance (peer r)
  split_ifs at hbal <;> omega

private theorem trace_append_one (s : Machine) (o : Occurrence) :
    ({ s with history := s.history ++ [o] } : Machine).trace =
      s.trace ++ ([o].filterMap Occurrence.event?) := by
  simp [Machine.trace, List.filterMap_append]

private theorem counter_append_one (init : Counter → Nat) (tr : Trace) (ae : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [ae]) c =
      match ae.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases ae.2.bump? <;> rfl

private theorem mem_append_getElem?_iff {α} {xs : List α} {y : α} {i : Nat} {z : α} :
    (xs ++ [y])[i]? = some z ↔ (i < xs.length ∧ xs[i]? = some z) ∨ (i = xs.length ∧ y = z) := by
  by_cases hlt : i < xs.length
  · rw [List.getElem?_append_left hlt]
    constructor
    · intro h; exact Or.inl ⟨hlt, h⟩
    · rintro (⟨_, h⟩ | ⟨heq, _⟩)
      · exact h
      · omega
  · by_cases heq : i = xs.length
    · subst heq
      rw [List.getElem?_append_right (Nat.le_refl _)]
      simp
    · have hgt : xs.length + 1 ≤ i := by omega
      rw [List.getElem?_eq_none (by simp; omega)]
      simp [hlt, heq]

private theorem rendSum_congr {f g : Fin 4 → Nat} (h : ∀ q, f q = g q) :
    f 0 + f 1 + f 2 + f 3 = g 0 + g 1 + g 2 + g 3 := by
  rw [h 0, h 1, h 2, h 3]

private theorem rendSum_inc {f g : Fin 4 → Nat} (r : Fin 4) (hr : g r = f r + 1)
    (ho : ∀ q, q ≠ r → g q = f q) :
    f 0 + f 1 + f 2 + f 3 + 1 = g 0 + g 1 + g 2 + g 3 := by
  have ne0 : ∀ {a b : Fin 4}, a.val ≠ b.val → a ≠ b := fun h eq => h (congrArg Fin.val eq)
  match r with
  | ⟨0, _⟩ => rw [show g 0 = f 0 + 1 from hr, ho 1 (ne0 (by simp)), ho 2 (ne0 (by simp)), ho 3 (ne0 (by simp))]; omega
  | ⟨1, _⟩ => rw [ho 0 (ne0 (by simp)), show g 1 = f 1 + 1 from hr, ho 2 (ne0 (by simp)), ho 3 (ne0 (by simp))]; omega
  | ⟨2, _⟩ => rw [ho 0 (ne0 (by simp)), ho 1 (ne0 (by simp)), show g 2 = f 2 + 1 from hr, ho 3 (ne0 (by simp))]; omega
  | ⟨3, _⟩ => rw [ho 0 (ne0 (by simp)), ho 1 (ne0 (by simp)), ho 2 (ne0 (by simp)), show g 3 = f 3 + 1 from hr]; omega

private theorem inv_init {tma rows cols w init}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0) :
    GridInv tma rows cols w init ((launch tma rows cols w).initial init) where
  pos a := by
    simp only [Launch.initial, launch, agentEvents, List.filterMap_nil]
    cases ha : isActive tma rows cols a
    · exact (script_inactive tma rows cols a ha).symm
    · exact ⟨Nat.zero_le _, rfl⟩
  inactive a ha := by simp [Launch.initial, launch, ha]
  histClass o ho := by simp [Launch.initial] at ho
  pendingClass o ho := by simp [Launch.initial] at ho
  balance r := by simp [Launch.initial, pendingOf, delCount, k12Issued, agentEvents]
  delCntEq r := by simp [Launch.initial, launch, Machine.trace, Counter.value, Launch.initialCount, delCount]
  rendCntEq := by
    simp [Launch.initial, launch, Machine.trace, Counter.value, Launch.initialCount, proxyCount, agentEvents]
  memMarker r := by
    simpa [Launch.initial, proxyCount, agentEvents] using fresh r
  memSrc _ _ := rfl
  memOwn _ _ := rfl
  memDst r j := by simp [Launch.initial, delCount]
  memFrame _ _ _ _ := rfl
  memOut r pid hpid hnone := by
    simp [Launch.initial, launch, isActive_reader tma rows cols r hpid] at hnone
  uniqDel _ _ _ _ _ hi := by simp [Launch.initial] at hi
  uniqIssued _ _ _ _ hi := by simp [Launch.initial] at hi
  nonemptySeg _ _ _ _ hi := by simp [Launch.initial] at hi
  delBeforeWait _ _ _ hi := by simp [Launch.initial] at hi
  waitBeforeArr _ _ _ hi := by simp [Launch.initial] at hi
  arrBeforeGe4 _ _ hi := by simp [Launch.initial] at hi
  ge4BeforeRel _ _ hi := by simp [Launch.initial] at hi
  relBeforeAcq _ _ _ _ hi := by simp [Launch.initial] at hi

private theorem inv_step {tma rows cols w init s t ch}
    (inv : GridInv tma rows cols w init s)
    (one : step (launch tma rows cols w) s ch t) :
    GridInv tma rows cols w init t := by
  have hpos' : ∀ a, AgentPos (script tma rows cols a) a (agentEvents a t.history) (t.pc a) :=
    fun a => keepAgentPos (inv.pos a) one
  cases one with
  | @segment a pc seg mem atPC code _ _ ran =>
    have hact : isActive tma rows cols a = Bool.true := by
      cases ha : isActive tma rows cols a
      · rw [inv.inactive a ha] at atPC; cases atPC
      · rfl
    have hinactive' : ∀ b, isActive tma rows cols b = Bool.false →
        Function.update s.pc a (((launch tma rows cols w).program a).next pc s.mem).cursor b = none := by
      intro b hb
      have hba : b ≠ a := fun eq => by rw [eq, hact] at hb; cases hb
      rw [Function.update_of_ne hba]; exact inv.inactive b hb
    have hagent_eq : ∀ b, agentEvents b (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]) =
        agentEvents b s.history := by
      intro b; rw [agentEvents_append, agentEvents_segment, List.append_nil]
    have hdel_eq : ∀ q, delCount rows cols (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]) q =
        delCount rows cols s.history q := by
      intro q; rw [delCount_append, delCount_segment, Nat.add_zero]
    have htrace_eq : ({ s with mem := mem, history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)] } : Machine).trace =
        s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hpc_pos := inv.pos a
    rw [atPC] at hpc_pos
    by_cases hread : ∃ (r : Fin 4) (pid : Nat), pid < numReaders tma rows cols ∧
        a = ShardReaders.actor r pid ∧ pc = (script tma rows cols a).length
    · obtain ⟨r, pid, hpid, rfl, rfl⟩ := hread
      have hseg : seg = ShardReaders.segment tma r rows cols pid := by
        rw [code]; exact actor_segment_eq tma rows cols w r hpid
      subst hseg
      rw [segment_run_eq] at ran
      cases hval : readerValues tma r rows cols pid s.mem with
      | none => rw [hval] at ran; simp at ran
      | some val =>
        rw [hval] at ran
        simp only [Option.map_some, Option.some.injEq] at ran
        have hmem_eq : mem = paintState s.mem (ShardReaders.writes tma r rows cols pid) val := ran.symm
        have hcell_out : ∀ p ∉ ShardReaders.writes tma r rows cols pid, mem.cell p = s.mem.cell p := by
          intro p hp; rw [hmem_eq]; simp [paintState, hp]
        have hcell_in : ∀ p ∈ ShardReaders.writes tma r rows cols pid, mem.cell p = val p := by
          intro p hp; rw [hmem_eq]; simp [paintState, hp]
        have hnext_none : ((launch tma rows cols w).program (ShardReaders.actor r pid)).next
            (script tma rows cols (ShardReaders.actor r pid)).length s.mem = .finish := by
          simp [launch]
        have hpc_none : Function.update s.pc (ShardReaders.actor r pid)
            (((launch tma rows cols w).program (ShardReaders.actor r pid)).next
              (script tma rows cols (ShardReaders.actor r pid)).length s.mem).cursor
            (ShardReaders.actor r pid) = none := by
          rw [Function.update_self, hnext_none]; rfl
        have hacq_idx : ∃ i_acq : Nat, s.history[i_acq]? =
            some (Occurrence.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid)) := by
          have hlen_eq : (agentEvents (ShardReaders.actor r pid) s.history).length =
              (script tma rows cols (ShardReaders.actor r pid)).length := by
            rw [hpc_pos.2, List.take_length]
          have hlt_acq : (if pid = 0 then 1 else 0) < (agentEvents (ShardReaders.actor r pid) s.history).length := by
            rw [hlen_eq, reader_script_len tma rows cols r hpid]; split_ifs <;> omega
          exact agentEvents_take_has inv (reader_acquire_at tma rows cols r hpid) hlt_acq
        obtain ⟨i_acq, hi_acq⟩ := hacq_idx
        have hi_acq_lt : i_acq < s.history.length := (List.getElem?_eq_some_iff.mp hi_acq).1
        have hdel_peer : delCount rows cols s.history (peer r) = 1 :=
          inv_del_of_reader_acq inv r hpid hi_acq
        have hhistClass' : ∀ o ∈ s.history ++ [readerOcc tma rows cols pid r], HistOcc tma rows cols o := by
          intro o ho
          rcases List.mem_append.mp ho with ho | ho
          · exact inv.histClass o ho
          · rw [List.mem_singleton] at ho; subst ho; exact .reader r pid hpid
        refine
          { pos := hpos'
            inactive := hinactive'
            histClass := hhistClass'
            pendingClass := inv.pendingClass
            balance := fun q => by simpa [pendingOf, k12Issued, hagent_eq, hdel_eq] using inv.balance q
            delCntEq := fun q => by simpa [htrace_eq, hdel_eq] using inv.delCntEq q
            rendCntEq := by simpa [htrace_eq, proxyCount, hagent_eq] using inv.rendCntEq
            memMarker := fun q => by
              rw [hcell_out _ (writes_ne_marker tma r q rows cols pid)]
              simpa [proxyCount, hagent_eq] using inv.memMarker q
            memSrc := fun q j => by
              rw [hcell_out _ (fun hm => by obtain ⟨_, _, eq⟩ := hm; exact (by decide : ("rs_per_node" : RegionName) ≠ "output") (congrArg Addr.region eq))]
              exact inv.memSrc q j
            memOwn := fun q j => by
              rw [hcell_out _ (fun hm => by obtain ⟨_, _, eq⟩ := hm; exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq))]
              exact inv.memOwn q j
            memDst := fun q j => by
              rw [hcell_out _ (fun hm => by obtain ⟨_, _, eq⟩ := hm; exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)), hdel_eq]
              exact inv.memDst q j
            memFrame := fun p hm hd ho => by
              rw [hcell_out _ (fun hm' => by obtain ⟨u, _, rfl⟩ := hm'; exact ho r u rfl)]
              exact inv.memFrame p hm hd ho
            memOut := fun q pid' hpid' hpcq σ val' hσd hσo hval' p hp => by
              by_cases hsame : q = r ∧ pid' = pid
              · obtain ⟨rfl, rfl⟩ := hsame
                have hagree : DistState.AgreesOn (ShardReaders.reads q (rows * cols)) s.mem σ := by
                  intro x hx
                  rcases (mem_reads_iff q (rows * cols) x).mp hx with ⟨j, rfl⟩ | ⟨j, rfl⟩
                  · rw [inv.memOwn q j, hσo j]
                  · rw [inv.memDst (peer q) j, if_pos hdel_peer, hσd j]
                rw [readerValues_congr hagree, hval'] at hval
                cases Option.some.inj hval
                exact hcell_in p hp
              · have hne_act : ShardReaders.actor q pid' ≠ ShardReaders.actor r pid :=
                  fun eq => hsame (actor_inj eq)
                have hpcq' : s.pc (ShardReaders.actor q pid') = none := by
                  simpa [Function.update_of_ne hne_act] using hpcq
                have hp_not : p ∉ ShardReaders.writes tma r rows cols pid :=
                  fun hp' => hsame (reader_writes_disjoint tma rows cols hp hp')
                rw [hcell_out p hp_not]
                exact inv.memOut q pid' hpid' hpcq' σ val' hσd hσo hval' p hp
            uniqDel := fun q i j si sj hi hj => by
              rcases mem_append_getElem?_iff.mp hi with ⟨_, hi⟩ | ⟨_, hc⟩
              · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj⟩ | ⟨_, hc⟩
                · exact inv.uniqDel q i j si sj hi hj
                · cases hc
              · cases hc
            uniqIssued := fun b e i j hi hj => by
              rcases mem_append_getElem?_iff.mp hi with ⟨_, hi⟩ | ⟨_, hc⟩
              · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj⟩ | ⟨_, hc⟩
                · exact inv.uniqIssued b e i j hi hj
                · cases hc
              · cases hc
            nonemptySeg := fun i b R W hi hne => by
              rcases mem_append_getElem?_iff.mp hi with ⟨hi_lt, hi_old⟩ | ⟨rfl, hseg_eq⟩
              · obtain ⟨q, pid', hpid', rfl, rfl, rfl, hpcq, huniq, ia, hia_lt, hia⟩ :=
                  inv.nonemptySeg i b R W hi_old hne
                have hne_act : ShardReaders.actor q pid' ≠ ShardReaders.actor r pid := by
                  intro eq; rw [eq, atPC] at hpcq; cases hpcq
                refine ⟨q, pid', hpid', rfl, rfl, rfl, by simpa [Function.update_of_ne hne_act] using hpcq,
                  fun j hj => ?_, ia, hia_lt, by rw [List.getElem?_append_left (Nat.lt_trans hia_lt hi_lt)]; exact hia⟩
                rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨_, heq⟩
                · exact huniq j hj_old
                · exact (hne_act (Occurrence.segment.inj heq).1.symm).elim
              · cases hseg_eq
                refine ⟨r, pid, hpid, rfl, rfl, rfl, hpc_none, fun j hj => ?_, i_acq, hi_acq_lt,
                  by rw [List.getElem?_append_left hi_acq_lt]; exact hi_acq⟩
                rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨rfl, _⟩
                · obtain ⟨q, pid', _, hact_eq, _, _, hpcq, _, _, _, _⟩ := inv.nonemptySeg j _ _ _ hj_old hne
                  rw [← hact_eq, atPC] at hpcq; cases hpcq
                · rfl
            delBeforeWait := fun q k iw hiw => by
              rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
              · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k iw hiw_old
                exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
              · cases hc
            waitBeforeArr := fun q k ia hia => by
              rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
              · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k ia hia_old
                exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
              · cases hc
            arrBeforeGe4 := fun q ig hig k => by
              rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
              · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k
                exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
              · cases hc
            ge4BeforeRel := fun q ir hir => by
              rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
              · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
              · cases hc
            relBeforeAcq := fun q pid' hpid' ia hia => by
              rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
              · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
              · cases hc }
    · have hseg_idle : seg = idle a := by
        rw [code]
        simp only [launch]
        cases a with
        | cta c =>
          rcases c with ⟨rk, pids⟩
          cases pids with
          | nil => rfl
          | cons pid rest =>
            cases rest with
            | nil =>
              dsimp only
              split_ifs with h1 h2
              · exfalso; exact hread ⟨⟨rk, h1⟩, pid, h2.1, rfl, h2.2⟩
              · rfl
              · rfl
            | cons _ _ => rfl
        | rank _ => rfl
        | group _ _ => rfl
        | thread _ _ _ => rfl
      subst hseg_idle
      have hmem_eq : mem = s.mem := (Option.some.inj ran).symm
      subst hmem_eq
      have hnot_reader_done : ∀ (q : Fin 4) (pid' : Nat), pid' < numReaders tma rows cols →
          a = ShardReaders.actor q pid' →
          (((launch tma rows cols w).program a).next pc s.mem).cursor ≠ none := by
        intro q pid' hpid' hq
        subst hq
        have hlt : pc < (script tma rows cols (ShardReaders.actor q pid')).length := by
          have hle := hpc_pos.1
          have hne : pc ≠ (script tma rows cols (ShardReaders.actor q pid')).length :=
            fun heq => hread ⟨q, pid', hpid', rfl, heq⟩
          omega
        simp [launch, List.getElem?_eq_getElem hlt, Next.cursor]
      have hhistClass' : ∀ o ∈ s.history ++ [.segment a ∅ ∅], HistOcc tma rows cols o := by
        intro o ho
        rcases List.mem_append.mp ho with ho | ho
        · exact inv.histClass o ho
        · rw [List.mem_singleton] at ho; subst ho; exact .idle a hact
      refine
        { pos := hpos'
          inactive := hinactive'
          histClass := hhistClass'
          pendingClass := inv.pendingClass
          balance := fun q => by simpa [pendingOf, k12Issued, hagent_eq, hdel_eq] using inv.balance q
          delCntEq := fun q => by simpa [htrace_eq, hdel_eq] using inv.delCntEq q
          rendCntEq := by simpa [htrace_eq, proxyCount, hagent_eq] using inv.rendCntEq
          memMarker := fun q => by simpa [proxyCount, hagent_eq] using inv.memMarker q
          memSrc := inv.memSrc
          memOwn := inv.memOwn
          memDst := fun q j => by simpa [hdel_eq] using inv.memDst q j
          memFrame := inv.memFrame
          memOut := fun q pid' hpid' hpcq => by
            by_cases hqa : ShardReaders.actor q pid' = a
            · rw [hqa] at hpcq
              simp only [Function.update_self] at hpcq
              exact (hnot_reader_done q pid' hpid' hqa.symm hpcq).elim
            · have hpcq' : s.pc (ShardReaders.actor q pid') = none := by
                simpa [Function.update_of_ne hqa] using hpcq
              exact inv.memOut q pid' hpid' hpcq'
          uniqDel := fun q i j si sj hi hj => by
            rcases mem_append_getElem?_iff.mp hi with ⟨_, hi⟩ | ⟨_, hc⟩
            · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj⟩ | ⟨_, hc⟩
              · exact inv.uniqDel q i j si sj hi hj
              · cases hc
            · cases hc
          uniqIssued := fun b e i j hi hj => by
            rcases mem_append_getElem?_iff.mp hi with ⟨_, hi⟩ | ⟨_, hc⟩
            · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj⟩ | ⟨_, hc⟩
              · exact inv.uniqIssued b e i j hi hj
              · cases hc
            · cases hc
          nonemptySeg := fun i b R W hi hne => by
            rcases mem_append_getElem?_iff.mp hi with ⟨hi_lt, hi_old⟩ | ⟨_, hseg_eq⟩
            · obtain ⟨q, pid', hpid', rfl, rfl, rfl, hpcq, huniq, ia, hia_lt, hia⟩ :=
                inv.nonemptySeg i b R W hi_old hne
              have hne_act : ShardReaders.actor q pid' ≠ a := by
                intro eq; rw [eq, atPC] at hpcq; cases hpcq
              refine ⟨q, pid', hpid', rfl, rfl, rfl, by simpa [Function.update_of_ne hne_act] using hpcq,
                fun j hj => ?_, ia, hia_lt, by rw [List.getElem?_append_left (Nat.lt_trans hia_lt hi_lt)]; exact hia⟩
              rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨_, hseg_eq⟩
              · exact huniq j hj_old
              · exact (hne_act (Occurrence.segment.inj hseg_eq).1.symm).elim
            · cases hseg_eq; simp [idle] at hne
          delBeforeWait := fun q k iw hiw => by
            rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
            · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k iw hiw_old
              exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
            · cases hc
          waitBeforeArr := fun q k ia hia => by
            rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
            · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k ia hia_old
              exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
            · cases hc
          arrBeforeGe4 := fun q ig hig k => by
            rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
            · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k
              exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
            · cases hc
          ge4BeforeRel := fun q ir hir => by
            rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
            · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
              exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
            · cases hc
          relBeforeAcq := fun q pid' hpid' ia hia => by
            rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
            · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
              exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
            · cases hc }
  | @fire a x xs k final vs atPC _ grp =>
    have hact : isActive tma rows cols a = Bool.true := by
      cases ha : isActive tma rows cols a
      · rw [inv.inactive a ha] at atPC; cases atPC
      · rfl
    have hpc_pos := inv.pos a
    rw [atPC] at hpc_pos
    obtain ⟨pc, e, he_at, rfl, rfl, hk, hseen⟩ := hpc_pos
    cases grp with
    | @cons _ _ mem' pend' v' _ _ _ _ _ _ hfire hrest =>
      cases hrest with
      | nil =>
        have he_mem : e ∈ script tma rows cols a := List.mem_of_getElem? he_at
        have hpc_lt : pc < (script tma rows cols a).length := (List.getElem?_eq_some_iff.mp he_at).1
        have he_not_seen : e ∉ agentEvents a s.history := by
          rw [hseen]
          intro hmem
          obtain ⟨j, hj_lt, hj_eq⟩ := List.mem_iff_getElem.mp hmem
          have htake_len : (List.take pc (script tma rows cols a)).length = pc :=
            List.length_take_of_le (Nat.le_of_lt hpc_lt)
          have hjp : j < pc := by omega
          have hget_j : (script tma rows cols a)[j]? = some e := by
            rw [← hj_eq, List.getElem_take]; exact List.getElem?_eq_getElem (Nat.lt_trans hjp hpc_lt)
          have hnodup := script_nodup tma rows cols a
          have heq_idx := (List.Nodup.getElem_inj_iff hnodup).mp
            (Option.some.inj ((List.getElem?_eq_getElem (Nat.lt_trans hjp hpc_lt)).symm.trans
              (hget_j.trans (he_at.symm.trans (List.getElem?_eq_getElem hpc_lt)))))
          omega
        have hinactive' : ∀ b, isActive tma rows cols b = Bool.false →
            Function.update s.pc a (some (.ready (k [v']))) b = none := by
          intro b hb
          have hba : b ≠ a := fun eq => by rw [eq, hact] at hb; cases hb
          rw [Function.update_of_ne hba]; exact inv.inactive b hb
        have hhist_eq : (⟨mem', s.history ++ [.issued a ⟨a, e, .noValue⟩], pend'⟩ : Machine).history =
            s.history ++ [.issued a ⟨a, e, .noValue⟩] := rfl
        have hhistClass' : ∀ o ∈ s.history ++ [.issued a ⟨a, e, .noValue⟩], HistOcc tma rows cols o := by
          intro o ho
          rcases List.mem_append.mp ho with ho | ho
          · exact inv.histClass o ho
          · rw [List.mem_singleton] at ho; subst ho; exact .issued a e hact he_mem
        have huniqIssued' : ∀ (b : Agent) (ev : Event) (i j : Nat),
            (s.history ++ [.issued a ⟨a, e, .noValue⟩])[i]? = some (.issued b ⟨b, ev, .noValue⟩) →
            (s.history ++ [.issued a ⟨a, e, .noValue⟩])[j]? = some (.issued b ⟨b, ev, .noValue⟩) →
            i = j := by
          intro b ev i j hi hj
          rcases mem_append_getElem?_iff.mp hi with ⟨_, hi_old⟩ | ⟨rfl, hi_new⟩
          · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨rfl, hj_new⟩
            · exact inv.uniqIssued b ev i j hi_old hj_old
            · cases hj_new
              exfalso; exact he_not_seen
                ((agentEvents_mem_iff (fun o ho _ _ eq => histClass_issued_shape (inv.histClass o ho) eq)).mpr ⟨i, hi_old⟩)
          · cases hi_new
            rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨rfl, _⟩
            · exfalso; exact he_not_seen
                ((agentEvents_mem_iff (fun o ho _ _ eq => histClass_issued_shape (inv.histClass o ho) eq)).mpr ⟨j, hj_old⟩)
            · rfl
        have hagent_self : agentEvents a (s.history ++ [.issued a ⟨a, e, .noValue⟩]) =
            agentEvents a s.history ++ [e] := by
          rw [agentEvents_append, agentEvents_issued_self]
        have hagent_ne : ∀ b, b ≠ a → agentEvents b (s.history ++ [.issued a ⟨a, e, .noValue⟩]) =
            agentEvents b s.history := by
          intro b hba; rw [agentEvents_append, agentEvents_issued_ne (Ne.symm hba), List.append_nil]
        have hnot_comp : ∀ tr, e ≠ .complete tr := by
          cases hfire <;> intro tr h <;> cases h
        have hdel_eq : ∀ q, delCount rows cols (s.history ++ [.issued a ⟨a, e, .noValue⟩]) q =
            delCount rows cols s.history q := by
          intro q; rw [delCount_append, delCount_issued rows cols a _ q hnot_comp, Nat.add_zero]
        have hnonempty' : ∀ (i : Nat) (b : Agent) (R W : Set Addr),
            (s.history ++ [.issued a ⟨a, e, .noValue⟩])[i]? = some (.segment b R W) → (R ≠ ∅ ∨ W ≠ ∅) →
            ∃ (r : Fin 4) (pid : Nat), pid < numReaders tma rows cols ∧
              b = ShardReaders.actor r pid ∧
              R = ShardReaders.reads r (rows * cols) ∧ W = ShardReaders.writes tma r rows cols pid ∧
              Function.update s.pc a (some (.ready (k [v']))) (ShardReaders.actor r pid) = none ∧
              (∀ j, (s.history ++ [.issued a ⟨a, e, .noValue⟩])[j]? = some (.segment b R W) → j = i) ∧
              ∃ i_acq, i_acq < i ∧
                (s.history ++ [.issued a ⟨a, e, .noValue⟩])[i_acq]? =
                  some (.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid)) := by
          intro i b R W hi hne
          rcases mem_append_getElem?_iff.mp hi with ⟨hi_lt, hi_old⟩ | ⟨_, hc⟩
          · obtain ⟨r, pid, hpid, rfl, rfl, rfl, hpcq, huniq, ia, hia_lt, hia⟩ :=
              inv.nonemptySeg i b R W hi_old hne
            have hne_act : ShardReaders.actor r pid ≠ a := by
              intro eq; rw [eq, atPC] at hpcq; cases hpcq
            refine ⟨r, pid, hpid, rfl, rfl, rfl, by simpa [Function.update_of_ne hne_act] using hpcq,
              fun j hj => ?_, ia, hia_lt, by rw [List.getElem?_append_left (Nat.lt_trans hia_lt hi_lt)]; exact hia⟩
            rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨_, hc⟩
            · exact huniq j hj_old
            · cases hc
          · cases hc
        have huniqDel' : ∀ (q : Fin 4) (i j si sj : Nat),
            (s.history ++ [.issued a ⟨a, e, .noValue⟩])[i]? =
              some (.delivered (Shard.sender q) (Shard.packet q (rows * cols)) si) →
            (s.history ++ [.issued a ⟨a, e, .noValue⟩])[j]? =
              some (.delivered (Shard.sender q) (Shard.packet q (rows * cols)) sj) →
            i = j := by
          intro q i j si sj hi hj
          rcases mem_append_getElem?_iff.mp hi with ⟨_, hi_old⟩ | ⟨_, hc⟩
          · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨_, hc⟩
            · exact inv.uniqDel q i j si sj hi_old hj_old
            · cases hc
          · cases hc
        -- Case split on the emitted event `e`
        rcases active_cases hact with ⟨r, rfl⟩ | ⟨r, pid, hpos, hlt, rfl⟩ | ⟨r, rfl⟩
        · -- Case A: `Shard.sender r` (`pid = 0`): either `.initiate` (pc = 0) or `.acquire` (pc = 1)
          by_cases hpc0 : pc = 0
          · subst hpc0
            have he_eq : e = .initiate (Shard.packet r (rows * cols)) := by
              rw [sender_script_head] at he_at; exact (Option.some.inj he_at).symm
            subst he_eq
            cases hfire with
            | initiate _ _ _ =>
              have hsnap : (Shard.packet r (rows * cols)).src.map s.mem.cell =
                  (List.range (rows * cols)).map (fun j => init.cell (Shard.source r (rows * cols) j)) := by
                rw [packet_src, List.map_map]
                apply List.map_congr_left
                intro j hj
                exact inv.memSrc r ⟨j, List.mem_range.mp hj⟩
              have hnot_iss : ¬ k12Issued s.history r := by
                unfold k12Issued; rw [hseen]; simp
              have hki_new : k12Issued (s.history ++ [.issued (Shard.sender r) ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩]) r := by
                unfold k12Issued; rw [hagent_self]; simp
              have htrace_step : (⟨s.mem, s.history ++ [.issued (Shard.sender r) ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩],
                  ⟨Shard.sender r, Shard.packet r (rows * cols), s.history.length,
                    if (Shard.packet r (rows * cols)).nbi then none else some ((Shard.packet r (rows * cols)).src.map s.mem.cell)⟩ :: s.pending⟩ : Machine).trace =
                  s.trace ++ [(Shard.sender r, .initiate (Shard.packet r (rows * cols)))] := by
                simp [Machine.trace, List.filterMap_append, Occurrence.event?]
              refine
                { pos := hpos'
                  inactive := hinactive'
                  histClass := hhistClass'
                  pendingClass := fun o ho => by
                    rcases List.mem_cons.mp ho with rfl | ho
                    · exact ⟨r, by simp [Shard.outstanding, packet_nbi, hsnap]⟩
                    · exact inv.pendingClass o ho
                  balance := fun q => by
                    rw [hdel_eq]
                    by_cases hqr : q = r
                    · subst hqr
                      have hb := inv.balance q
                      rw [if_neg hnot_iss] at hb
                      rw [if_pos hki_new]
                      unfold pendingOf
                      simp only [List.countP_cons, decide_true, ↓reduceIte]
                      change pendingOf rows cols s q + 1 + delCount rows cols s.history q = 1
                      omega
                    · have hne_s : Shard.sender q ≠ Shard.sender r := fun h => hqr (sender_inj h)
                      have hnp : Shard.packet r (rows * cols) ≠ Shard.packet q (rows * cols) :=
                        fun h => hqr (packet_inj h).symm
                      unfold pendingOf k12Issued
                      simp only [List.countP_cons, decide_eq_false hnp, Bool.false_eq_true, ↓reduceIte]
                      change pendingOf rows cols s q + delCount rows cols s.history q = _
                      rw [hagent_ne _ hne_s]
                      exact inv.balance q
                  delCntEq := fun q => by
                    rw [htrace_step, counter_append_one, hdel_eq]
                    simpa [Event.bump?] using inv.delCntEq q
                  rendCntEq := by
                    rw [htrace_step, counter_append_one]
                    have hne_p : ∀ q : Fin 4, proxy tma rows cols q.val ≠ Shard.sender r :=
                      fun q => proxy_ne_sender tma rows cols q r
                    simp only [Event.bump?, proxyCount, hagent_ne _ (hne_p _)]
                    exact inv.rendCntEq
                  memMarker := fun q => by
                    have hne_p := proxy_ne_sender tma rows cols q r
                    simpa [proxyCount, hagent_ne _ hne_p] using inv.memMarker q
                  memSrc := inv.memSrc
                  memOwn := inv.memOwn
                  memDst := fun q j => by simpa [hdel_eq] using inv.memDst q j
                  memFrame := inv.memFrame
                  memOut := fun q pid' hpid' hpcq => by
                    have hne_act : ShardReaders.actor q pid' ≠ Shard.sender r := by
                      intro eq; rw [eq] at hpcq; simp only [Function.update_self] at hpcq; cases hpcq
                    exact inv.memOut q pid' hpid' (by simpa [Function.update_of_ne hne_act] using hpcq)
                  uniqDel := huniqDel'
                  uniqIssued := huniqIssued'
                  nonemptySeg := hnonempty'
                  delBeforeWait := fun q k' iw hiw => by
                    rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
                    · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
                      exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  waitBeforeArr := fun q k' ia hia => by
                    rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                    · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
                      exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  arrBeforeGe4 := fun q ig hig k' => by
                    rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
                      exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  ge4BeforeRel := fun q ir hir => by
                    rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                      exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  relBeforeAcq := fun q pid' hpid' ia hia => by
                    rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                      exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
                    · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                      simp [acquire, book, CurrentStreamOrder.Bookkeeping.acquire] at hev }
          · -- pc ≠ 0 on `Shard.sender r`: must be `0 < numReaders`, `pc = 1`, `e = (book ... r).acquire`
            have hn_pos : 0 < numReaders tma rows cols := by
              by_contra h0
              rw [script_sender_zero tma rows cols (by omega) r] at hpc_lt
              simp at hpc_lt; omega
            rw [script_sender_pos tma rows cols hn_pos r] at he_at hpc_lt
            have hpc1 : pc = 1 := by simp at hpc_lt; omega
            subst hpc1
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
            subst he_at
            cases hfire with
            | wait _ _ _ _ _ old hread hen =>
              have hmr := inv.memMarker r
              change (s.mem.cell (marker r)).readAs .nat = some old at hread
              rw [hmr, Option.some.injEq] at hread
              have hge7 : 7 ≤ proxyCount tma rows cols s.history r := by
                by_cases h7 : 7 ≤ proxyCount tma rows cols s.history r
                · exact h7
                · rw [if_neg h7] at hread
                  have hold0 : old = 0 := hread.symm
                  subst hold0
                  exact absurd hen (Nat.not_succ_le_zero 0)
              have hrel_ex : ∃ i_rel : Nat, s.history[i_rel]? =
                  some (Occurrence.issued (proxy tma rows cols r.val) (release tma rows cols r)) := by
                apply agentEvents_take_has inv (a := proxy tma rows cols r.val) (idx := 6)
                · rw [script_proxy]; rfl
                · unfold proxyCount at hge7; omega
              have htrace_step : (⟨s.mem, s.history ++ [.issued (Shard.sender r) ⟨Shard.sender r, (book tma rows cols r).acquire, .noValue⟩], s.pending⟩ : Machine).trace =
                  s.trace ++ [(Shard.sender r, (book tma rows cols r).acquire)] := by
                simp [Machine.trace, List.filterMap_append, Occurrence.event?]
              refine
                { pos := hpos'
                  inactive := hinactive'
                  histClass := hhistClass'
                  pendingClass := inv.pendingClass
                  balance := fun q => by
                    rw [hdel_eq]
                    by_cases hqr : q = r
                    · subst hqr
                      have hki_old : k12Issued s.history q := by
                        unfold k12Issued; rw [hseen, script_sender_pos tma rows cols hn_pos q]; simp
                      have hki_new : k12Issued (s.history ++ [.issued (Shard.sender q) ⟨Shard.sender q, (book tma rows cols q).acquire, .noValue⟩]) q := by
                        unfold k12Issued; rw [hagent_self]; simp
                      simpa [pendingOf, hki_old, hki_new] using inv.balance q
                    · have hne_s : Shard.sender q ≠ Shard.sender r := fun h => hqr (sender_inj h)
                      simpa [pendingOf, k12Issued, hagent_ne _ hne_s] using inv.balance q
                  delCntEq := fun q => by
                    rw [htrace_step, counter_append_one, hdel_eq]
                    simpa [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] using inv.delCntEq q
                  rendCntEq := by
                    rw [htrace_step, counter_append_one]
                    have hne_p : ∀ q : Fin 4, proxy tma rows cols q.val ≠ Shard.sender r :=
                      fun q => proxy_ne_sender tma rows cols q r
                    have hp : ∀ q : Fin 4, proxyCount tma rows cols
                        (s.history ++ [.issued (Shard.sender r) ⟨Shard.sender r, (book tma rows cols r).acquire, .noValue⟩]) q =
                        proxyCount tma rows cols s.history q :=
                      fun q => by unfold proxyCount; rw [hagent_ne _ (hne_p q)]
                    simp only [hp]
                    simp only [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?]
                    exact inv.rendCntEq
                  memMarker := fun q => by
                    have hne_p := proxy_ne_sender tma rows cols q r
                    simpa [proxyCount, hagent_ne _ hne_p] using inv.memMarker q
                  memSrc := inv.memSrc
                  memOwn := inv.memOwn
                  memDst := fun q j => by simpa [hdel_eq] using inv.memDst q j
                  memFrame := inv.memFrame
                  memOut := fun q pid' hpid' hpcq => by
                    have hne_act : ShardReaders.actor q pid' ≠ Shard.sender r := by
                      intro eq; rw [eq] at hpcq; simp only [Function.update_self] at hpcq; cases hpcq
                    exact inv.memOut q pid' hpid' (by simpa [Function.update_of_ne hne_act] using hpcq)
                  uniqDel := huniqDel'
                  uniqIssued := huniqIssued'
                  nonemptySeg := hnonempty'
                  delBeforeWait := fun q k' iw hiw => by
                    rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
                    · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
                      exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  waitBeforeArr := fun q k' ia hia => by
                    rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                    · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
                      exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  arrBeforeGe4 := fun q ig hig k' => by
                    rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
                      exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  ge4BeforeRel := fun q ir hir => by
                    rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                      exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
                    · exact (proxy_ne_sender tma rows cols q r (Occurrence.issued.inj hc).1.symm).elim
                  relBeforeAcq := fun q pid' hpid' ia hia => by
                    rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨rfl, hnew⟩
                    · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                      exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
                    · have hqr : q = r := (actor_inj (Occurrence.issued.inj hnew).1).1.symm
                      subst hqr
                      obtain ⟨ir, hir⟩ := hrel_ex
                      have hir_lt : ir < s.history.length := (List.getElem?_eq_some_iff.mp hir).1
                      exact ⟨ir, hir_lt, by rw [List.getElem?_append_left hir_lt]; exact hir⟩ }
        · -- Case B: Reader CTA `ShardReaders.actor r pid` with `0 < pid < numReaders`
          rw [script_reader_pos tma rows cols r hpos hlt] at he_at hpc_lt
          have hpc0 : pc = 0 := by simp at hpc_lt; omega
          subst hpc0
          simp only [List.getElem?_cons_zero, Option.some.injEq] at he_at
          subst he_at
          have hne_s : ∀ q : Fin 4, Shard.sender q ≠ ShardReaders.actor r pid := by
            intro q eq
            have hp := congrArg (fun a => a.cta?.map (·.pid)) eq
            simp [Shard.sender, ShardReaders.actor, Agent.cta?] at hp; omega
          have hne_p : ∀ q : Fin 4, proxy tma rows cols q.val ≠ ShardReaders.actor r pid :=
            fun q => proxy_ne_reader tma rows cols q r hlt
          cases hfire with
          | wait _ _ _ _ _ old hread hen =>
            have hmr := inv.memMarker r
            change (s.mem.cell (marker r)).readAs .nat = some old at hread
            rw [hmr, Option.some.injEq] at hread
            have hge7 : 7 ≤ proxyCount tma rows cols s.history r := by
              by_cases h7 : 7 ≤ proxyCount tma rows cols s.history r
              · exact h7
              · rw [if_neg h7] at hread
                have hold0 : old = 0 := hread.symm
                subst hold0
                exact absurd hen (Nat.not_succ_le_zero 0)
            have hrel_ex : ∃ i_rel : Nat, s.history[i_rel]? =
                some (Occurrence.issued (proxy tma rows cols r.val) (release tma rows cols r)) := by
              apply agentEvents_take_has inv (a := proxy tma rows cols r.val) (idx := 6)
              · rw [script_proxy]; rfl
              · unfold proxyCount at hge7; omega
            have htrace_step : (⟨s.mem, s.history ++ [.issued (ShardReaders.actor r pid) ⟨ShardReaders.actor r pid, (book tma rows cols r).acquire, .noValue⟩], s.pending⟩ : Machine).trace =
                s.trace ++ [(ShardReaders.actor r pid, (book tma rows cols r).acquire)] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            refine
              { pos := hpos'
                inactive := hinactive'
                histClass := hhistClass'
                pendingClass := inv.pendingClass
                balance := fun q => by
                  simpa [pendingOf, k12Issued, hdel_eq, hagent_ne _ (hne_s q)] using inv.balance q
                delCntEq := fun q => by
                  rw [htrace_step, counter_append_one, hdel_eq]
                  simpa [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] using inv.delCntEq q
                rendCntEq := by
                  rw [htrace_step, counter_append_one]
                  have hp : ∀ q : Fin 4, proxyCount tma rows cols
                      (s.history ++ [.issued (ShardReaders.actor r pid) ⟨ShardReaders.actor r pid, (book tma rows cols r).acquire, .noValue⟩]) q =
                      proxyCount tma rows cols s.history q :=
                    fun q => by unfold proxyCount; rw [hagent_ne _ (hne_p q)]
                  simp only [hp]
                  simp only [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?]
                  exact inv.rendCntEq
                memMarker := fun q => by
                  simpa [proxyCount, hagent_ne _ (hne_p q)] using inv.memMarker q
                memSrc := inv.memSrc
                memOwn := inv.memOwn
                memDst := fun q j => by simpa [hdel_eq] using inv.memDst q j
                memFrame := inv.memFrame
                memOut := fun q pid' hpid' hpcq => by
                  have hne_act : ShardReaders.actor q pid' ≠ ShardReaders.actor r pid := by
                    intro eq; rw [eq] at hpcq; simp only [Function.update_self] at hpcq; cases hpcq
                  exact inv.memOut q pid' hpid' (by simpa [Function.update_of_ne hne_act] using hpcq)
                uniqDel := huniqDel'
                uniqIssued := huniqIssued'
                nonemptySeg := hnonempty'
                delBeforeWait := fun q k' iw hiw => by
                  rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
                  · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
                    exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
                  · exact (hne_p q (Occurrence.issued.inj hc).1.symm).elim
                waitBeforeArr := fun q k' ia hia => by
                  rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                  · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
                    exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
                  · exact (hne_p q (Occurrence.issued.inj hc).1.symm).elim
                arrBeforeGe4 := fun q ig hig k' => by
                  rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
                  · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
                    exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
                  · exact (hne_p q (Occurrence.issued.inj hc).1.symm).elim
                ge4BeforeRel := fun q ir hir => by
                  rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
                  · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                    exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
                  · exact (hne_p q (Occurrence.issued.inj hc).1.symm).elim
                relBeforeAcq := fun q pid' hpid' ia hia => by
                  rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨rfl, hnew⟩
                  · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                    exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
                  · have hqr : q = r := (actor_inj (Occurrence.issued.inj hnew).1).1.symm
                    subst hqr
                    obtain ⟨ir, hir⟩ := hrel_ex
                    have hir_lt : ir < s.history.length := (List.getElem?_eq_some_iff.mp hir).1
                    exact ⟨ir, hir_lt, by rw [List.getElem?_append_left hir_lt]; exact hir⟩ }
        · -- Case C: Proxy CTA `proxy tma rows cols r.val`, `pc ∈ 0..6`
          have hne_s : ∀ q : Fin 4, Shard.sender q ≠ proxy tma rows cols r.val :=
            fun q => (proxy_ne_sender tma rows cols r q).symm
          have hne_rd : ∀ (q : Fin 4) (pid' : Nat), pid' < numReaders tma rows cols →
              ShardReaders.actor q pid' ≠ proxy tma rows cols r.val :=
            fun q _ hpid' => (proxy_ne_reader tma rows cols r q hpid').symm
          have hpc_len : (agentEvents (proxy tma rows cols r.val) s.history).length = pc := by
            rw [hseen, List.length_take_of_le (Nat.le_of_lt hpc_lt)]
          have hpc_new : proxyCount tma rows cols
              (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, e, .noValue⟩]) r =
              pc + 1 := by
            unfold proxyCount; rw [hagent_self, List.length_append, hpc_len]; rfl
          have hpc_other : ∀ q : Fin 4, q ≠ r →
              proxyCount tma rows cols
                (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, e, .noValue⟩]) q =
              proxyCount tma rows cols s.history q := by
            intro q hqr; unfold proxyCount
            rw [hagent_ne _ (fun eq => hqr (proxy_inj eq))]
          rw [script_proxy] at he_at hpc_lt
          simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
            List.length_cons, List.length_nil] at hpc_lt
          have htrace_step : (⟨mem', s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, e, .noValue⟩], pend'⟩ : Machine).trace =
              s.trace ++ [(proxy tma rows cols r.val, e)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          -- Split `pc < 7` into `waitFor` (0..3), `arrive` (4), `waitAll` (5), `release` (6)
          by_cases hpc4 : pc < 4
          · -- `waitFor k` for `k = ⟨pc, hpc4⟩`
            let k0 : Fin 4 := ⟨pc, hpc4⟩
            have he_eq : e = waitFor k0.val := by
              have : pc = 0 ∨ pc = 1 ∨ pc = 2 ∨ pc = 3 := by omega
              rcases this with rfl | rfl | rfl | rfl <;>
                (simp [ranks] at he_at; exact he_at.symm)
            subst he_eq
            cases hfire with
            | wait _ _ _ _ _ old hread hen =>
              have hdel_cnt := inv.delCntEq k0
              change some (Counter.value (launch tma rows cols w).initialCount s.trace (.delivered (Shard.sender k0))) = some old at hread
              have hold : delCount rows cols s.history k0 = old := hdel_cnt.symm.trans (Option.some.inj hread)
              have hdel_pos : 0 < delCount rows cols s.history k0 := by
                change 1 ≤ old at hen; omega
              obtain ⟨id0, st0, hid0⟩ := (delCount_pos_iff inv k0).mp hdel_pos
              have hid0_lt : id0 < s.history.length := (List.getElem?_eq_some_iff.mp hid0).1
              have hr_lt5 : ¬ 5 ≤ proxyCount tma rows cols s.history r := by
                unfold proxyCount; omega
              have hr_lt5' : ¬ 5 ≤ proxyCount tma rows cols
                  (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, waitFor k0.val, .noValue⟩]) r := by
                rw [hpc_new]; omega
              have hr_lt7 : ¬ 7 ≤ proxyCount tma rows cols s.history r := by
                unfold proxyCount; omega
              have hr_lt7' : ¬ 7 ≤ proxyCount tma rows cols
                  (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, waitFor k0.val, .noValue⟩]) r := by
                rw [hpc_new]; omega
              refine
                { pos := hpos'
                  inactive := hinactive'
                  histClass := hhistClass'
                  pendingClass := inv.pendingClass
                  balance := fun q => by simpa [pendingOf, k12Issued, hdel_eq, hagent_ne _ (hne_s q)] using inv.balance q
                  delCntEq := fun q => by
                    rw [htrace_step, counter_append_one, hdel_eq]
                    simpa [waitFor, Event.bump?] using inv.delCntEq q
                  rendCntEq := by
                    rw [htrace_step, counter_append_one]
                    simp only [waitFor, Event.bump?]
                    rw [inv.rendCntEq]
                    exact rendSum_congr
                      (f := fun q => if 5 ≤ proxyCount tma rows cols s.history q then 1 else 0)
                      (g := fun q => if 5 ≤ proxyCount tma rows cols
                        (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, waitFor k0.val, .noValue⟩]) q then 1 else 0)
                      (fun q => by
                        dsimp only
                        by_cases hqr : q = r
                        · subst hqr; rw [if_neg hr_lt5, if_neg hr_lt5']
                        · rw [hpc_other q hqr])
                  memMarker := fun q => by
                    by_cases hqr : q = r
                    · subst hqr; rw [if_neg hr_lt7']; simpa [if_neg hr_lt7] using inv.memMarker q
                    · rw [hpc_other q hqr]; exact inv.memMarker q
                  memSrc := inv.memSrc
                  memOwn := inv.memOwn
                  memDst := fun q j => by simpa [hdel_eq] using inv.memDst q j
                  memFrame := inv.memFrame
                  memOut := fun q pid' hpid' hpcq => by
                    exact inv.memOut q pid' hpid' (by simpa [Function.update_of_ne (hne_rd q pid' hpid')] using hpcq)
                  uniqDel := huniqDel'
                  uniqIssued := huniqIssued'
                  nonemptySeg := hnonempty'
                  delBeforeWait := fun q k' iw hiw => by
                    rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨rfl, hnew⟩
                    · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
                      exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
                    · have hqr : q = r := (proxy_inj (Occurrence.issued.inj hnew).1).symm
                      have hw : waitFor k0.val = waitFor k'.val := congrArg Emission.event (Occurrence.issued.inj hnew).2
                      simp [waitFor, WorldBarrier.issuer] at hw
                      have hkk : k' = k0 := Fin.ext hw.symm
                      subst hqr; subst hkk
                      exact ⟨id0, st0, hid0_lt, by rw [List.getElem?_append_left hid0_lt]; exact hid0⟩
                  waitBeforeArr := fun q k' ia hia => by
                    rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                    · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
                      exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
                    · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                      simp [waitFor, arrive] at hev
                  arrBeforeGe4 := fun q ig hig k' => by
                    rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
                      exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
                    · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                      simp [waitFor, waitAll] at hev
                  ge4BeforeRel := fun q ir hir => by
                    rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                      exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
                    · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                      simp [waitFor, release, book, CurrentStreamOrder.Bookkeeping.release] at hev
                  relBeforeAcq := fun q pid' hpid' ia hia => by
                    rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                    · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                      exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
                    · exact (hne_rd q pid' hpid' (Occurrence.issued.inj hc).1.symm).elim }
          · by_cases hpc_eq4 : pc = 4
            · -- `arrive` (`pc = 4`)
              subst hpc_eq4
              simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
                List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
              subst he_at
              cases hfire with
              | bump _ _ old _ =>
                have hwaits : ∀ k' : Fin 4, ∃ iw : Nat, s.history[iw]? =
                    some (Occurrence.issued (proxy tma rows cols r.val)
                      ⟨proxy tma rows cols r.val, waitFor k'.val, .noValue⟩) := by
                  intro k'
                  apply agentEvents_take_has inv (a := proxy tma rows cols r.val) (idx := k'.val)
                  · rw [script_proxy]; fin_cases k' <;> rfl
                  · omega
                have hr_lt5 : ¬ 5 ≤ proxyCount tma rows cols s.history r := by
                  unfold proxyCount; omega
                have hr_ge5' : 5 ≤ proxyCount tma rows cols
                    (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, arrive, .noValue⟩]) r :=
                  Nat.le_of_eq hpc_new.symm
                have hr_lt7 : ¬ 7 ≤ proxyCount tma rows cols s.history r := by
                  unfold proxyCount; omega
                have hr_lt7' : ¬ 7 ≤ proxyCount tma rows cols
                    (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, arrive, .noValue⟩]) r := by
                  rw [hpc_new]; omega
                refine
                  { pos := hpos'
                    inactive := hinactive'
                    histClass := hhistClass'
                    pendingClass := inv.pendingClass
                    balance := fun q => by simpa [pendingOf, k12Issued, hdel_eq, hagent_ne _ (hne_s q)] using inv.balance q
                    delCntEq := fun q => by
                      rw [htrace_step, counter_append_one, hdel_eq]
                      simpa [arrive, Event.bump?] using inv.delCntEq q
                    rendCntEq := by
                      rw [htrace_step, counter_append_one]
                      simp only [arrive, Event.bump?, ↓reduceIte, SignalOp.apply]
                      rw [inv.rendCntEq]
                      exact rendSum_inc
                        (f := fun q => if 5 ≤ proxyCount tma rows cols s.history q then 1 else 0)
                        (g := fun q => if 5 ≤ proxyCount tma rows cols
                          (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, arrive, .noValue⟩]) q then 1 else 0)
                        r (by dsimp only; rw [if_neg hr_lt5, if_pos hr_ge5'])
                        (fun q hqr => by dsimp only; rw [hpc_other q hqr])
                    memMarker := fun q => by
                      by_cases hqr : q = r
                      · subst hqr; rw [if_neg hr_lt7']; simpa [if_neg hr_lt7] using inv.memMarker q
                      · rw [hpc_other q hqr]; exact inv.memMarker q
                    memSrc := inv.memSrc
                    memOwn := inv.memOwn
                    memDst := fun q j => by simpa [hdel_eq] using inv.memDst q j
                    memFrame := inv.memFrame
                    memOut := fun q pid' hpid' hpcq => by
                      exact inv.memOut q pid' hpid' (by simpa [Function.update_of_ne (hne_rd q pid' hpid')] using hpcq)
                    uniqDel := huniqDel'
                    uniqIssued := huniqIssued'
                    nonemptySeg := hnonempty'
                    delBeforeWait := fun q k' iw hiw => by
                      rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
                      · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
                        exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
                      · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                        simp [arrive, waitFor] at hev
                    waitBeforeArr := fun q k' ia hia => by
                      rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨rfl, hnew⟩
                      · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
                        exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
                      · have hqr : q = r := (proxy_inj (Occurrence.issued.inj hnew).1).symm
                        subst hqr
                        obtain ⟨iw, hiw⟩ := hwaits k'
                        have hiw_lt : iw < s.history.length := (List.getElem?_eq_some_iff.mp hiw).1
                        exact ⟨iw, hiw_lt, by rw [List.getElem?_append_left hiw_lt]; exact hiw⟩
                    arrBeforeGe4 := fun q ig hig k' => by
                      rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
                      · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
                        exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
                      · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                        simp [arrive, waitAll] at hev
                    ge4BeforeRel := fun q ir hir => by
                      rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
                      · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                        exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
                      · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                        simp [arrive, release, book, CurrentStreamOrder.Bookkeeping.release] at hev
                    relBeforeAcq := fun q pid' hpid' ia hia => by
                      rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                      · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                        exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
                      · exact (hne_rd q pid' hpid' (Occurrence.issued.inj hc).1.symm).elim }
            · by_cases hpc_eq5 : pc = 5
              · -- `waitAll` (`pc = 5`)
                subst hpc_eq5
                simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
                  List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
                subst he_at
                cases hfire with
                | wait _ _ _ _ _ old hread hen =>
                  have hrend := inv.rendCntEq
                  change some (Counter.value (launch tma rows cols w).initialCount s.trace (.rendezvous 1)) = some old at hread
                  have hold : Counter.value (launch tma rows cols w).initialCount s.trace (.rendezvous 1) = old :=
                    Option.some.inj hread
                  have hge4 : 4 ≤ old := hen
                  rw [hold] at hrend
                  have hall5 : ∀ k' : Fin 4, 5 ≤ proxyCount tma rows cols s.history k' := by
                    intro k'
                    fin_cases k'
                    · by_contra hlt; have h0 : ¬ 5 ≤ proxyCount tma rows cols s.history 0 := hlt; rw [if_neg h0] at hrend; split_ifs at hrend <;> omega
                    · by_contra hlt; have h1 : ¬ 5 ≤ proxyCount tma rows cols s.history 1 := hlt; rw [if_neg h1] at hrend; split_ifs at hrend <;> omega
                    · by_contra hlt; have h2 : ¬ 5 ≤ proxyCount tma rows cols s.history 2 := hlt; rw [if_neg h2] at hrend; split_ifs at hrend <;> omega
                    · by_contra hlt; have h3 : ¬ 5 ≤ proxyCount tma rows cols s.history 3 := hlt; rw [if_neg h3] at hrend; split_ifs at hrend <;> omega
                  have harrs : ∀ k' : Fin 4, ∃ ia : Nat, s.history[ia]? =
                      some (Occurrence.issued (proxy tma rows cols k'.val)
                        ⟨proxy tma rows cols k'.val, arrive, .noValue⟩) := by
                    intro k'
                    apply agentEvents_take_has inv (a := proxy tma rows cols k'.val) (idx := 4)
                    · rw [script_proxy]; rfl
                    · have := hall5 k'; unfold proxyCount at this; omega
                  have hr_ge5 : 5 ≤ proxyCount tma rows cols s.history r := by unfold proxyCount; omega
                  have hr_ge5' : 5 ≤ proxyCount tma rows cols
                      (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, waitAll, .noValue⟩]) r := by
                    rw [hpc_new]; omega
                  have hr_lt7 : ¬ 7 ≤ proxyCount tma rows cols s.history r := by unfold proxyCount; omega
                  have hr_lt7' : ¬ 7 ≤ proxyCount tma rows cols
                      (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, waitAll, .noValue⟩]) r := by
                    rw [hpc_new]; omega
                  refine
                    { pos := hpos'
                      inactive := hinactive'
                      histClass := hhistClass'
                      pendingClass := inv.pendingClass
                      balance := fun q => by simpa [pendingOf, k12Issued, hdel_eq, hagent_ne _ (hne_s q)] using inv.balance q
                      delCntEq := fun q => by
                        rw [htrace_step, counter_append_one, hdel_eq]
                        simpa [waitAll, Event.bump?] using inv.delCntEq q
                      rendCntEq := by
                        rw [htrace_step, counter_append_one]
                        simp only [waitAll, Event.bump?]
                        rw [inv.rendCntEq]
                        exact rendSum_congr
                          (f := fun q => if 5 ≤ proxyCount tma rows cols s.history q then 1 else 0)
                          (g := fun q => if 5 ≤ proxyCount tma rows cols
                            (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, waitAll, .noValue⟩]) q then 1 else 0)
                          (fun q => by
                            dsimp only
                            by_cases hqr : q = r
                            · subst hqr; rw [if_pos hr_ge5, if_pos hr_ge5']
                            · rw [hpc_other q hqr])
                      memMarker := fun q => by
                        by_cases hqr : q = r
                        · subst hqr; rw [if_neg hr_lt7']; simpa [if_neg hr_lt7] using inv.memMarker q
                        · rw [hpc_other q hqr]; exact inv.memMarker q
                      memSrc := inv.memSrc
                      memOwn := inv.memOwn
                      memDst := fun q j => by simpa [hdel_eq] using inv.memDst q j
                      memFrame := inv.memFrame
                      memOut := fun q pid' hpid' hpcq => by
                        exact inv.memOut q pid' hpid' (by simpa [Function.update_of_ne (hne_rd q pid' hpid')] using hpcq)
                      uniqDel := huniqDel'
                      uniqIssued := huniqIssued'
                      nonemptySeg := hnonempty'
                      delBeforeWait := fun q k' iw hiw => by
                        rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
                        · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
                          exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
                        · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                          simp [waitAll, waitFor] at hev
                      waitBeforeArr := fun q k' ia hia => by
                        rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                        · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
                          exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
                        · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                          simp [waitAll, arrive] at hev
                      arrBeforeGe4 := fun q ig hig k' => by
                        rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨rfl, _⟩
                        · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
                          exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
                        · obtain ⟨ia, hia⟩ := harrs k'
                          have hia_lt : ia < s.history.length := (List.getElem?_eq_some_iff.mp hia).1
                          exact ⟨ia, hia_lt, by rw [List.getElem?_append_left hia_lt]; exact hia⟩
                      ge4BeforeRel := fun q ir hir => by
                        rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
                        · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                          exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
                        · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                          simp [waitAll, release, book, CurrentStreamOrder.Bookkeeping.release] at hev
                      relBeforeAcq := fun q pid' hpid' ia hia => by
                        rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                        · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                          exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
                        · exact (hne_rd q pid' hpid' (Occurrence.issued.inj hc).1.symm).elim }
              · -- `release` (`pc = 6`)
                have hpc_eq6 : pc = 6 := by omega
                subst hpc_eq6
                simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
                  List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
                subst he_at
                cases hfire with
                | bump _ _ old hread =>
                  have hmr := inv.memMarker r
                  have hlt7 : ¬ 7 ≤ proxyCount tma rows cols s.history r := by unfold proxyCount; omega
                  rw [if_neg hlt7] at hmr
                  have hread0 : (s.mem.cell (marker r)).readAs .nat = some old := hread rfl
                  rw [hmr, Option.some.injEq] at hread0
                  have hold0 : old = 0 := hread0.symm
                  subst hold0
                  have hge4_ex : ∃ ig : Nat, s.history[ig]? =
                      some (Occurrence.issued (proxy tma rows cols r.val)
                        ⟨proxy tma rows cols r.val, waitAll, .noValue⟩) := by
                    apply agentEvents_take_has inv (a := proxy tma rows cols r.val) (idx := 5)
                    · rw [script_proxy]; rfl
                    · omega
                  have hr_ge5 : 5 ≤ proxyCount tma rows cols s.history r := by unfold proxyCount; omega
                  have hr_ge5' : 5 ≤ proxyCount tma rows cols
                      (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, (book tma rows cols r).release, .noValue⟩]) r := by
                    rw [hpc_new]; omega
                  have hr_ge7' : 7 ≤ proxyCount tma rows cols
                      (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, (book tma rows cols r).release, .noValue⟩]) r :=
                    Nat.le_of_eq hpc_new.symm
                  refine
                    { pos := hpos'
                      inactive := hinactive'
                      histClass := hhistClass'
                      pendingClass := inv.pendingClass
                      balance := fun q => by simpa [pendingOf, k12Issued, hdel_eq, hagent_ne _ (hne_s q)] using inv.balance q
                      delCntEq := fun q => by
                        rw [htrace_step, counter_append_one, hdel_eq]
                        simpa [book, CurrentStreamOrder.Bookkeeping.release, Event.bump?] using inv.delCntEq q
                      rendCntEq := by
                        rw [htrace_step, counter_append_one]
                        simp only [book, CurrentStreamOrder.Bookkeeping.release, Event.bump?, reduceCtorEq, ↓reduceIte]
                        rw [inv.rendCntEq]
                        exact rendSum_congr
                          (f := fun q => if 5 ≤ proxyCount tma rows cols s.history q then 1 else 0)
                          (g := fun q => if 5 ≤ proxyCount tma rows cols
                            (s.history ++ [.issued (proxy tma rows cols r.val) ⟨proxy tma rows cols r.val, (book tma rows cols r).release, .noValue⟩]) q then 1 else 0)
                          (fun q => by
                            dsimp only
                            by_cases hqr : q = r
                            · subst hqr; rw [if_pos hr_ge5, if_pos hr_ge5']
                            · rw [hpc_other q hqr])
                      memMarker := fun q => by
                        change ((w.put s.mem (marker r) (.of .nat 1)).cell (marker q)).readAs .nat = _
                        by_cases hqr : q = r
                        · subst hqr
                          rw [w.read_same, if_pos hr_ge7']; rfl
                        · have hne_m : marker q ≠ marker r := fun h => hqr (marker_inj h)
                          rw [w.read_other _ _ _ _ hne_m, hpc_other q hqr]
                          exact inv.memMarker q
                      memSrc := fun q j => by
                        change (w.put s.mem (marker r) (.of .nat 1)).cell _ = _
                        rw [w.read_other _ _ _ _ (fun h =>
                          (by decide : ("rs_per_node" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region h))]
                        exact inv.memSrc q j
                      memOwn := fun q j => by
                        change (w.put s.mem (marker r) (.of .nat 1)).cell _ = _
                        rw [w.read_other _ _ _ _ (fun h =>
                          (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region h))]
                        exact inv.memOwn q j
                      memDst := fun q j => by
                        change (w.put s.mem (marker r) (.of .nat 1)).cell _ = _
                        rw [w.read_other _ _ _ _ (fun h =>
                          (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region h)), hdel_eq]
                        exact inv.memDst q j
                      memFrame := fun p hm hd ho => by
                        change (w.put s.mem (marker r) (.of .nat 1)).cell p = _
                        rw [w.read_other _ _ _ _ (hm r)]
                        exact inv.memFrame p hm hd ho
                      memOut := fun q pid' hpid' hpcq σ val' hσd hσo hval' p hp => by
                        change (w.put s.mem (marker r) (.of .nat 1)).cell p = _
                        rw [w.read_other _ _ _ _ (fun eq => writes_ne_marker tma q r rows cols pid' (by rw [← eq]; exact hp))]
                        exact inv.memOut q pid' hpid'
                          (by simpa [Function.update_of_ne (hne_rd q pid' hpid')] using hpcq)
                          σ val' hσd hσo hval' p hp
                      uniqDel := huniqDel'
                      uniqIssued := huniqIssued'
                      nonemptySeg := hnonempty'
                      delBeforeWait := fun q k' iw hiw => by
                        rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
                        · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
                          exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
                        · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                          simp [waitFor, book, CurrentStreamOrder.Bookkeeping.release] at hev
                      waitBeforeArr := fun q k' ia hia => by
                        rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                        · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
                          exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
                        · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                          simp [arrive, book, CurrentStreamOrder.Bookkeeping.release] at hev
                      arrBeforeGe4 := fun q ig hig k' => by
                        rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
                        · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
                          exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
                        · have hev := congrArg Emission.event (Occurrence.issued.inj hc).2
                          simp [waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hev
                      ge4BeforeRel := fun q ir hir => by
                        rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨rfl, hnew⟩
                        · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
                          exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
                        · have hqr : q = r := (proxy_inj (Occurrence.issued.inj hnew).1).symm
                          subst hqr
                          obtain ⟨ig, hig⟩ := hge4_ex
                          have hig_lt : ig < s.history.length := (List.getElem?_eq_some_iff.mp hig).1
                          exact ⟨ig, hig_lt, by rw [List.getElem?_append_left hig_lt]; exact hig⟩
                      relBeforeAcq := fun q pid' hpid' ia hia => by
                        rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
                        · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
                          exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
                        · exact (hne_rd q pid' hpid' (Occurrence.issued.inj hc).1.symm).elim }
  | @deliver pre post o b old hpend hbound _ _ _ _ _ =>
    obtain ⟨r, ho_eq⟩ := inv.pendingClass o (by rw [hpend]; simp)
    have htr : o.transfer = Shard.packet r (rows * cols) := by rw [ho_eq]; rfl
    have hown_o : o.owner = Shard.sender r := by rw [ho_eq]; rfl
    have hb_eq : b = Shard.finished r := by
      rw [htr, packet_completion] at hbound; exact (Option.some.inj hbound).symm
    subst hb_eq
    have hdel_cells := Shard.delivery_cells w s.toMachine init r (rows * cols) o.start old
    rw [← ho_eq] at hdel_cells
    have hmem_hit := hdel_cells.1
    have hmem_miss := hdel_cells.2
    have hagent_eq : ∀ a, agentEvents a (s.history ++ [.delivered o.owner o.transfer o.start]) =
        agentEvents a s.history := by
      intro a; rw [agentEvents_append, agentEvents_delivered, List.append_nil]
    have hdel_r : delCount rows cols (s.history ++ [.delivered o.owner o.transfer o.start]) r =
        delCount rows cols s.history r + 1 := by
      rw [hown_o, htr, delCount_append, delCount_delivered_self]
    have hdel_ne : ∀ q, q ≠ r →
        delCount rows cols (s.history ++ [.delivered o.owner o.transfer o.start]) q =
          delCount rows cols s.history q := by
      intro q hqr; rw [hown_o, htr, delCount_append, delCount_delivered_ne rows cols (Ne.symm hqr), Nat.add_zero]
    have hpend_pos : 1 ≤ pendingOf rows cols s r := by
      unfold pendingOf; rw [hpend, List.countP_append, List.countP_cons, htr]; simp; omega
    have hbal_r := inv.balance r
    have hdel_was0 : delCount rows cols s.history r = 0 := by split_ifs at hbal_r <;> omega
    have hdel_now1 : delCount rows cols (s.history ++ [.delivered o.owner o.transfer o.start]) r = 1 := by
      omega
    have htrace_step : ∀ m', (⟨m', s.history ++ [.delivered o.owner o.transfer o.start], pre ++ post⟩ : Machine).trace =
        s.trace ++ [(Shard.sender r, .complete (Shard.packet r (rows * cols)))] := by
      intro m'; rw [hown_o, htr]; simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hhistClass' : ∀ x ∈ s.history ++ [.delivered o.owner o.transfer o.start], HistOcc tma rows cols x := by
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histClass x hx
      · rw [List.mem_singleton] at hx; subst hx; rw [hown_o, htr]; exact .delivered r o.start
    refine
      { pos := hpos'
        inactive := inv.inactive
        histClass := hhistClass'
        pendingClass := fun x hx => inv.pendingClass x (by
          rw [hpend]; rcases List.mem_append.mp hx with hx | hx
          · exact List.mem_append_left _ hx
          · exact List.mem_append_right _ (.tail _ hx))
        balance := fun q => by
          by_cases hqr : q = r
          · subst hqr
            have hpd : pendingOf rows cols s q =
                (pre ++ post).countP (fun x => decide (x.transfer = Shard.packet q (rows * cols))) + 1 := by
              unfold pendingOf; rw [hpend, List.countP_append, List.countP_cons, List.countP_append, htr]
              simp; omega
            change (pre ++ post).countP (fun x => decide (x.transfer = Shard.packet q (rows * cols))) +
              delCount rows cols (s.history ++ [.delivered o.owner o.transfer o.start]) q = _
            unfold k12Issued at hbal_r ⊢
            rw [hdel_r, hagent_eq]; omega
          · have hnp : Shard.packet r (rows * cols) ≠ Shard.packet q (rows * cols) :=
              fun h => hqr (packet_inj h).symm
            have hpd : pendingOf rows cols s q =
                (pre ++ post).countP (fun x => decide (x.transfer = Shard.packet q (rows * cols))) := by
              unfold pendingOf; rw [hpend, List.countP_append, List.countP_cons, List.countP_append, htr]
              simp [hnp]
            change (pre ++ post).countP (fun x => decide (x.transfer = Shard.packet q (rows * cols))) +
              delCount rows cols (s.history ++ [.delivered o.owner o.transfer o.start]) q = _
            unfold k12Issued
            rw [hdel_ne q hqr, hagent_eq, ← hpd]; exact inv.balance q
        delCntEq := fun q => by
          rw [htrace_step, counter_append_one]
          simp only [Event.bump?, packet_completion, Shard.finished]
          by_cases hqr : q = r
          · subst hqr; simp only [↓reduceIte, SignalOp.apply, hdel_r, inv.delCntEq q]
          · have hne_s : Shard.sender r ≠ Shard.sender q := fun h => hqr (sender_inj h).symm
            simp only [Counter.delivered.injEq, hne_s, ↓reduceIte, hdel_ne q hqr, inv.delCntEq q]
        rendCntEq := by
          rw [htrace_step, counter_append_one]
          simp only [Event.bump?, packet_completion, Shard.finished, reduceCtorEq, ↓reduceIte,
            proxyCount, hagent_eq]
          exact inv.rendCntEq
        memMarker := fun q => by
          dsimp only [launch]
          rw [hmem_miss _ (fun j eq => (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
          simpa [proxyCount, hagent_eq] using inv.memMarker q
        memSrc := fun q j => by
          dsimp only [launch]
          rw [hmem_miss _ (fun k eq => (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
          exact inv.memSrc q j
        memOwn := fun q j => by
          dsimp only [launch]
          rw [hmem_miss _ (fun k eq => by
            by_cases hqr : peer q = r
            · subst hqr; exact separate_own_dest q (rows * cols) j k eq
            · have hsp := congrArg Addr.space eq
              rw [dest_space] at hsp
              have hqpr : q = peer r := Fin.ext (by simpa [slot] using hsp)
              exact hqr (by rw [hqpr, peer_peer]))]
          exact inv.memOwn q j
        memDst := fun q j => by
          dsimp only [launch]
          by_cases hqr : q = r
          · subst hqr; rw [if_pos hdel_now1]; exact hmem_hit j
          · rw [hmem_miss _ (fun k eq => dest_disjoint hqr eq), hdel_ne q hqr]
            exact inv.memDst q j
        memFrame := fun p hm hd ho => by
          dsimp only [launch]
          rw [hmem_miss p (hd r)]
          exact inv.memFrame p hm hd ho
        memOut := fun q pid' hpid' hpcq σ val' hσd hσo hval' p hp => by
          dsimp only [launch]
          rw [hmem_miss p (fun j eq => by
            obtain ⟨_, _, rfl⟩ := hp
            exact (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
          exact inv.memOut q pid' hpid' hpcq σ val' hσd hσo hval' p hp
        uniqDel := fun q i j si sj hi hj => by
          rcases mem_append_getElem?_iff.mp hi with ⟨_, hi_old⟩ | ⟨rfl, hi_new⟩
          · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨rfl, hj_new⟩
            · exact inv.uniqDel q i j si sj hi_old hj_old
            · rw [hown_o, htr] at hj_new
              have hqr : q = r := (sender_inj (Occurrence.delivered.inj hj_new).1).symm
              subst hqr
              have hpos := (delCount_pos_iff inv q).mpr ⟨i, si, hi_old⟩
              omega
          · rw [hown_o, htr] at hi_new
            rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨rfl, _⟩
            · have hqr : q = r := (sender_inj (Occurrence.delivered.inj hi_new).1).symm
              subst hqr
              have hpos := (delCount_pos_iff inv q).mpr ⟨j, sj, hj_old⟩
              omega
            · rfl
        uniqIssued := fun b e i j hi hj => by
          rcases mem_append_getElem?_iff.mp hi with ⟨_, hi_old⟩ | ⟨_, hc⟩
          · rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨_, hc⟩
            · exact inv.uniqIssued b e i j hi_old hj_old
            · cases hc
          · cases hc
        nonemptySeg := fun i b R W hi hne => by
          rcases mem_append_getElem?_iff.mp hi with ⟨hi_lt, hi_old⟩ | ⟨_, hc⟩
          · obtain ⟨q, pid', hpid', rfl, rfl, rfl, hpcq, huniq, ia, hia_lt, hia⟩ :=
              inv.nonemptySeg i b R W hi_old hne
            refine ⟨q, pid', hpid', rfl, rfl, rfl, hpcq, fun j hj => ?_, ia, hia_lt,
              by rw [List.getElem?_append_left (Nat.lt_trans hia_lt hi_lt)]; exact hia⟩
            rcases mem_append_getElem?_iff.mp hj with ⟨_, hj_old⟩ | ⟨_, hc⟩
            · exact huniq j hj_old
            · cases hc
          · cases hc
        delBeforeWait := fun q k' iw hiw => by
          rcases mem_append_getElem?_iff.mp hiw with ⟨hiw_lt, hiw_old⟩ | ⟨_, hc⟩
          · obtain ⟨id, st, hlt, hid⟩ := inv.delBeforeWait q k' iw hiw_old
            exact ⟨id, st, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hiw_lt)]; exact hid⟩
          · cases hc
        waitBeforeArr := fun q k' ia hia => by
          rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
          · obtain ⟨iw, hlt, hiw⟩ := inv.waitBeforeArr q k' ia hia_old
            exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hiw⟩
          · cases hc
        arrBeforeGe4 := fun q ig hig k' => by
          rcases mem_append_getElem?_iff.mp hig with ⟨hig_lt, hig_old⟩ | ⟨_, hc⟩
          · obtain ⟨ia, hlt, hia⟩ := inv.arrBeforeGe4 q ig hig_old k'
            exact ⟨ia, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hig_lt)]; exact hia⟩
          · cases hc
        ge4BeforeRel := fun q ir hir => by
          rcases mem_append_getElem?_iff.mp hir with ⟨hir_lt, hir_old⟩ | ⟨_, hc⟩
          · obtain ⟨ig, hlt, hig⟩ := inv.ge4BeforeRel q ir hir_old
            exact ⟨ig, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hir_lt)]; exact hig⟩
          · cases hc
        relBeforeAcq := fun q pid' hpid' ia hia => by
          rcases mem_append_getElem?_iff.mp hia with ⟨hia_lt, hia_old⟩ | ⟨_, hc⟩
          · obtain ⟨ir, hlt, hir⟩ := inv.relBeforeAcq q pid' hpid' ia hia_old
            exact ⟨ir, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hia_lt)]; exact hir⟩
          · cases hc }

private theorem inv_run {tma rows cols w init cs f}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) :
    GridInv tma rows cols w init f := by
  have go {s z : Config Nat} {ys} (r : Run (launch tma rows cols w) s ys z)
      (h : GridInv tma rows cols w init s) : GridInv tma rows cols w init z := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (inv_step h one)
  exact go run (inv_init fresh)

/-! ## 5. Unconditional delivery-to-reader happens-before (zero new `CountingEdge`s) -/

private theorem hb_po {tma rows cols w} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (lt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB (launch tma rows cols w) h p i j :=
  .single ⟨x, y, hi, hj, lt, Or.inl ⟨a, hx, hy⟩⟩

private theorem histOcc_extends_marker {tma rows cols} {o : Occurrence}
    (h : HistOcc tma rows cols o) (r : Fin 4) :
    o.extendsRelease (.word (marker r)) := by
  cases h with
  | idle a _ =>
    intro k m hacc _
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | reader q pid _ =>
    intro k m hacc hwr
    cases k <;> cases m <;> simp [readerOcc, Occurrence.access, AccessKind.writes] at hacc hwr
    exact (writes_ne_marker tma q r rows cols pid hacc).elim
  | delivered q _ =>
    intro k m hacc _
    obtain ⟨_, _, j, hp⟩ := (complete_accesses_iff q (rows * cols) k (marker r) m).mp hacc
    exact ((by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region hp)).elim
  | issued a e act mem =>
    intro k m hacc hwr
    rcases active_cases act with ⟨q, rfl⟩ | ⟨q, pid, hpos, hlt, rfl⟩ | ⟨q, rfl⟩
    · by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn q] at mem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
        rcases mem with rfl | rfl
        · obtain ⟨_, _, j, hp⟩ := (initiate_accesses_iff q (rows * cols) k (marker r) m).mp hacc
          exact ((by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp)).elim
        · simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨rfl, _, _⟩ := hacc; cases hwr
      · rw [script_sender_zero tma rows cols (by omega) q, List.mem_singleton] at mem
        subst mem
        obtain ⟨_, _, j, hp⟩ := (initiate_accesses_iff q (rows * cols) k (marker r) m).mp hacc
        exact ((by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp)).elim
    · rw [script_reader_pos tma rows cols q hpos hlt, List.mem_singleton] at mem
      subst mem
      simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; cases hwr
    · rw [script_proxy] at mem
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
      rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals try (simp [Occurrence.access, Event.accesses, Bump.accesses] at hacc; done)
      simp [Occurrence.access, Event.accesses, Bump.accesses] at hacc
      obtain ⟨rfl, _, rfl⟩ := hacc
      exact ⟨rfl, .gpu, .release, rfl⟩

private theorem hb_del_wait {tma rows cols w init s}
    (inv : GridInv tma rows cols w init s)
    {r : Fin 4} {p : Addr} {i_d i_w start : Nat}
    (hp : p.space = .global r.val) (lt : i_d < i_w)
    (hid : s.history[i_d]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start))
    (hiw : s.history[i_w]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, waitFor (peer r).val, .noValue⟩)) :
    HB (launch tma rows cols w) s.history p i_d i_w := by
  refine SyncEdge.hb_of_readsFrom
    (rel := (Shard.sender (peer r), Event.complete (Shard.packet (peer r) (rows * cols))))
    (acq := (proxy tma rows cols r.val, waitFor (peer r).val))
    (c := .delivered (Shard.sender (peer r))) (m := .shmem .release) ?_ ?_ ?_ ?_ ?_
  · refine ⟨.delivered (Shard.sender (peer r)), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
    · simp [Event.releaseOf?, packet_completion, Shard.finished]
    · simp [Event.acquireOf?, waitFor, WorldBarrier.issuer, Shard.sender]
    · exact ⟨rfl, rfl, Or.inr hp⟩
  · simp [hid, Occurrence.event?]
  · simp [hiw, Occurrence.event?]
  · simp [Event.releaseOf?, packet_completion, Shard.finished]
  · refine ⟨lt, fun k o hik _ hko => ?_, by simp [Counter.IsBarrier]⟩
    intro ae hae b hb hcnt
    cases inv.histClass o (List.mem_of_getElem? hko) with
    | idle => simp [Occurrence.event?] at hae
    | reader => simp [readerOcc, Occurrence.event?] at hae
    | issued a e act mem =>
      simp only [Occurrence.event?, Option.some.injEq] at hae
      rw [← hae] at hb
      rcases active_cases act with ⟨q, rfl⟩ | ⟨q, pid, hpos, hlt, rfl⟩ | ⟨q, rfl⟩
      · by_cases hn : 0 < numReaders tma rows cols
        · rw [script_sender_pos tma rows cols hn q] at mem
          simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
          rcases mem with rfl | rfl <;> simp [Event.bump?] at hb
        · rw [script_sender_zero tma rows cols (by omega) q, List.mem_singleton] at mem
          subst mem; simp [Event.bump?] at hb
      · rw [script_reader_pos tma rows cols q hpos hlt, List.mem_singleton] at mem
        subst mem; simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb
      · rw [script_proxy] at mem
        simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
        rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals simp [Event.bump?] at hb
        all_goals (subst hb; cases hcnt)
    | delivered q st' =>
      simp only [Occurrence.event?, Option.some.injEq] at hae
      rw [← hae] at hb
      simp only [Event.bump?, packet_completion] at hb
      cases hb
      simp only [Shard.finished, Counter.delivered.injEq] at hcnt
      have hqp : q = peer r := sender_inj hcnt
      subst hqp
      have heq : k = i_d := inv.uniqDel (peer r) k i_d st' start hko hid
      omega

private theorem hb_marker_uncond {tma rows cols w init s}
    (inv : GridInv tma rows cols w init s)
    {r : Fin 4} {pid : Nat} {p : Addr} {i_rel i_acq : Nat}
    (lt : i_rel < i_acq)
    (hir : s.history[i_rel]? = some (.issued (proxy tma rows cols r.val) (release tma rows cols r)))
    (hia : s.history[i_acq]? = some (.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid))) :
    HB (launch tma rows cols w) s.history p i_rel i_acq := by
  refine SyncEdge.hb_of_readsFrom
    (rel := (proxy tma rows cols r.val, (book tma rows cols r).release))
    (acq := (ShardReaders.actor r pid, (book tma rows cols r).acquire))
    (c := .word (marker r)) (m := .atomic .gpu .release) ?_ ?_ ?_ rfl ?_
  · exact ⟨.word (marker r), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
      ⟨rfl, rfl, rfl, rfl⟩⟩
  · simp [hir, Occurrence.event?, release]
  · simp [hia, Occurrence.event?, acquire]
  · exact ⟨lt, fun k o _ _ hko => histOcc_extends_marker (inv.histClass o (List.mem_of_getElem? hko)) r,
      by simp [Counter.IsBarrier]⟩

private theorem roundEdge_arrive_ge4 {tma rows cols w init s}
    (inv : GridInv tma rows cols w init s)
    {r k : Fin 4} {p : Addr} {i_a i_g : Nat}
    (hp : p.space = .global r.val) (lt : i_a < i_g)
    (hia : s.history[i_a]? = some (.issued (proxy tma rows cols k.val)
      ⟨proxy tma rows cols k.val, arrive, .noValue⟩))
    (hig : s.history[i_g]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, waitAll, .noValue⟩)) :
    RoundEdge (launch tma rows cols w) s.history p i_a i_g := by
  let members := ranks.map (proxy tma rows cols)
  let arr := fun (n : Nat) (who : Agent) =>
    ((s.history.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩))
  have hnodup : members.Nodup := by simp [members, ranks, proxy]
  have hmem_k : proxy tma rows cols k.val ∈ members := by fin_cases k <;> simp [members, ranks]
  have hmem_r : proxy tma rows cols r.val ∈ members := by fin_cases r <;> simp [members, ranks]
  have honly_arr : ∀ o ∈ s.history, ∀ ae ∈ o.event?, ∀ b ∈ ae.2.bump?, b.counter = .rendezvous 1 →
      ∃ q : Fin 4, o = .issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩ ∧
        ae = (proxy tma rows cols q.val, arrive) := by
    intro o ho ae hae b hb hc
    cases inv.histClass o ho with
    | idle => simp [Occurrence.event?] at hae
    | reader => simp [readerOcc, Occurrence.event?] at hae
    | delivered q _ =>
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
      simp only [Event.bump?, packet_completion, Option.mem_def, Option.some.injEq] at hb; subst hb
      simp [Shard.finished] at hc
    | issued a e act mem =>
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
      rcases active_cases act with ⟨q, rfl⟩ | ⟨q, pid, hpos, hlt, rfl⟩ | ⟨q, rfl⟩
      · by_cases hn : 0 < numReaders tma rows cols
        · rw [script_sender_pos tma rows cols hn q] at mem
          simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
          rcases mem with rfl | rfl <;> simp [Event.bump?] at hb
        · rw [script_sender_zero tma rows cols (by omega) q, List.mem_singleton] at mem
          subst mem; simp [Event.bump?] at hb
      · rw [script_reader_pos tma rows cols q hpos hlt, List.mem_singleton] at mem
        subst mem; simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb
      · rw [script_proxy] at mem
        simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
        rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals simp [Event.bump?] at hb
        · exact ⟨q, rfl, rfl⟩
        · subst hb; cases hc
  have harr_ge1 : ∀ (q : Fin 4) (n idx : Nat), idx < n →
      s.history[idx]? = some (.issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩) →
      1 ≤ arr n (proxy tma rows cols q.val) := by
    intro q n idx hlt hidx
    apply List.countP_pos_iff.mpr
    refine ⟨(proxy tma rows cols q.val, arrive),
      List.mem_filterMap.mpr ⟨Occurrence.issued (proxy tma rows cols q.val)
        ⟨proxy tma rows cols q.val, arrive, .noValue⟩, ?_, rfl⟩,
      by simp [arrive, Event.bump?]⟩
    exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt hlt]; exact hidx)
  have harr_le1 : ∀ (q : Fin 4) (n : Nat), arr n (proxy tma rows cols q.val) ≤ 1 := by
    intro q n
    have hstep : ∀ (xs : History),
        (∀ o ∈ xs, HistOcc tma rows cols o) →
        (∀ (i j : Nat),
          xs[i]? = some (Occurrence.issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩) →
          xs[j]? = some (Occurrence.issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩) →
          i = j) →
        ((xs.filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = proxy tma rows cols q.val ∧
            ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩))) ≤ 1 := by
      intro xs
      induction xs with
      | nil => intros; simp
      | cons hd tl ih =>
        intro hcls huniq
        have htl := ih (fun o ho => hcls o (.tail _ ho)) (fun i j hi hj => by
          have := huniq (i + 1) (j + 1) hi hj; omega)
        cases hhd : hd.event? with
        | none => simp only [List.filterMap_cons, hhd]; exact htl
        | some ae =>
          simp only [List.filterMap_cons, hhd, List.countP_cons]
          by_cases hhit : ae.1 = proxy tma rows cols q.val ∧
              ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩
          · simp only [hhit, and_self, decide_true, ↓reduceIte]
            have hhd_eq : hd = .issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩ := by
              cases hcls hd List.mem_cons_self with
              | idle => simp [Occurrence.event?] at hhd
              | reader => simp [readerOcc, Occurrence.event?] at hhd
              | delivered =>
                simp only [Occurrence.event?, Option.some.injEq] at hhd; subst hhd
                have := hhit.2; simp [Event.bump?, packet_completion, Shard.finished] at this
              | issued a e act mem =>
                simp only [Occurrence.event?, Option.some.injEq] at hhd; subst hhd
                have ha_eq : a = proxy tma rows cols q.val := hhit.1
                subst ha_eq; rw [script_proxy] at mem
                simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
                rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
                all_goals try (have := hhit.2; simp [Event.bump?] at this)
                rfl
            have hzero : (tl.filterMap Occurrence.event?).countP
                (fun ae => decide (ae.1 = proxy tma rows cols q.val ∧
                  ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩)) = 0 := by
              apply List.countP_eq_zero.mpr
              intro y hy hdec
              have hy' := of_decide_eq_true hdec
              obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hy
              obtain ⟨j, hjlt, hjget⟩ := List.mem_iff_getElem.mp ho
              have ho_eq : o = .issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩ := by
                cases hcls o (.tail _ ho) with
                | idle => simp [Occurrence.event?] at hoe
                | reader => simp [readerOcc, Occurrence.event?] at hoe
                | delivered =>
                  simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
                  have := hy'.2; simp [Event.bump?, packet_completion, Shard.finished] at this
                | issued a e act mem =>
                  simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
                  have ha_eq : a = proxy tma rows cols q.val := hy'.1
                  subst ha_eq; rw [script_proxy] at mem
                  simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
                  rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
                  all_goals try (have := hy'.2; simp [Event.bump?] at this)
                  rfl
              have heq := huniq 0 (j + 1) (by simp [hhd_eq]) (by
                show (hd :: tl)[j + 1]? = some _
                simp only [List.getElem?_cons_succ]
                rw [List.getElem?_eq_getElem hjlt, hjget, ho_eq])
              omega
            omega
          · simp only [decide_eq_false hhit, Bool.false_eq_true, ↓reduceIte]; exact htl
    apply hstep (s.history.take n)
    · intro o ho; exact inv.histClass o (List.mem_of_mem_take ho)
    · intro i j hi hj
      have hi' : s.history[i]? = some (.issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩) := by
        have hlt := (List.getElem?_eq_some_iff.mp hi).1
        simp only [List.length_take] at hlt
        rwa [List.getElem?_take_of_lt (by omega)] at hi
      have hj' : s.history[j]? = some (.issued (proxy tma rows cols q.val) ⟨proxy tma rows cols q.val, arrive, .noValue⟩) := by
        have hlt := (List.getElem?_eq_some_iff.mp hj).1
        simp only [List.length_take] at hlt
        rwa [List.getElem?_take_of_lt (by omega)] at hj
      exact inv.uniqIssued _ _ i j hi' hj'
  refine ⟨.rendezvous 1, proxy tma rows cols k.val, proxy tma rows cols r.val,
    .shmem .release, .shmem .acquire, members, 1,
    trivial, by simp [launch, members], hnodup, hmem_k, hmem_r, rfl, by omega, lt,
    by simp [hia, Occurrence.event?, arrive], by simp [hig, Occurrence.event?, waitAll, members, ranks],
    ?_, ⟨?_, ?_⟩, ⟨rfl, rfl, Or.inr hp⟩⟩
  · intro x hx ae hae b hb hc
    obtain ⟨q, _, hqae⟩ := honly_arr x (List.mem_of_mem_take hx) ae hae b hb hc
    rw [hqae]
    exact ⟨by fin_cases q <;> simp [members, ranks], rfl⟩
  · exact Nat.le_antisymm (harr_le1 k (i_a + 1)) (harr_ge1 k (i_a + 1) i_a (by omega) hia)
  · intro who hwho
    simp only [members, ranks, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hwho
    rcases hwho with rfl | rfl | rfl | rfl
    · obtain ⟨ia0, lt0, hia0⟩ := inv.arrBeforeGe4 r i_g hig 0; exact harr_ge1 0 i_g ia0 lt0 hia0
    · obtain ⟨ia1, lt1, hia1⟩ := inv.arrBeforeGe4 r i_g hig 1; exact harr_ge1 1 i_g ia1 lt1 hia1
    · obtain ⟨ia2, lt2, hia2⟩ := inv.arrBeforeGe4 r i_g hig 2; exact harr_ge1 2 i_g ia2 lt2 hia2
    · obtain ⟨ia3, lt3, hia3⟩ := inv.arrBeforeGe4 r i_g hig 3; exact harr_ge1 3 i_g ia3 lt3 hia3

/-- Unconditional delivery-to-reader happens-before in `WholeGrid.launch` for ANY reader CTA
`pid < numReaders tma rows cols` on ANY rank `r : Fin 4` (`Trust assumptions: none`,
zero new `CountingEdge`s). As in `ShardBarrier.delivery_hb_reader_unconditional`, the same-rank
host stream order `T06:398 → 405–406` is encoded in the launch via the B3(b) stream marker
(neither assuming nor proving `Call.RunAdmitted`; `whole_grid_reachable_admission` proves
`Call.RunAdmitted` separately under `same_rank_stream_join_order`). -/
theorem whole_grid_delivery_hb_reader {tma rows cols w init cs f}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f)
    (r : Fin 4) {pid readIdx : Nat} {p : Addr}
    (hp : p.space = .global r.val)
    (hread : f.history[readIdx]? = some (readerOcc tma rows cols pid r))
    (hne : ShardReaders.reads r (rows * cols) ≠ ∅ ∨ ShardReaders.writes tma r rows cols pid ≠ ∅) :
    ∃ delIdx start waitIdx arrIdx ge4Idx relIdx acqIdx,
      delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < ge4Idx ∧ ge4Idx < relIdx ∧
      relIdx < acqIdx ∧ acqIdx < readIdx ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start) ∧
      f.history[waitIdx]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, waitFor (peer r).val, .noValue⟩) ∧
      f.history[arrIdx]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, arrive, .noValue⟩) ∧
      f.history[ge4Idx]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, waitAll, .noValue⟩) ∧
      f.history[relIdx]? = some (.issued (proxy tma rows cols r.val) (release tma rows cols r)) ∧
      f.history[acqIdx]? = some (.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid)) ∧
      (∀ k : Fin 4, ∃ arrK, RoundEdge (launch tma rows cols w) f.history p arrK ge4Idx ∧
        f.history[arrK]? = some (.issued (proxy tma rows cols k.val)
          ⟨proxy tma rows cols k.val, arrive, .noValue⟩)) ∧
      HB (launch tma rows cols w) f.history p delIdx readIdx := by
  have inv := inv_run fresh run
  obtain ⟨q, pid', hpid', hact_q, _, _, _, _, acqIdx, hacq_lt, hi_acq⟩ :=
    inv.nonemptySeg readIdx _ _ _ hread hne
  obtain ⟨hqr, hpp⟩ := actor_inj hact_q
  subst hqr; subst hpp
  obtain ⟨relIdx, hrel_lt, hi_rel⟩ := inv.relBeforeAcq r pid hpid' acqIdx hi_acq
  obtain ⟨ge4Idx, hge4_lt, hi_ge4⟩ := inv.ge4BeforeRel r relIdx hi_rel
  obtain ⟨arrIdx, harr_lt, hi_arr⟩ := inv.arrBeforeGe4 r ge4Idx hi_ge4 r
  obtain ⟨waitIdx, hwait_lt, hi_wait⟩ := inv.waitBeforeArr r (peer r) arrIdx hi_arr
  obtain ⟨delIdx, start, hdel_lt, hi_del⟩ := inv.delBeforeWait r (peer r) waitIdx hi_wait
  have h1 : HB (launch tma rows cols w) f.history p delIdx waitIdx :=
    hb_del_wait inv hp hdel_lt hi_del hi_wait
  have h2 : HB (launch tma rows cols w) f.history p waitIdx arrIdx :=
    hb_po hwait_lt hi_wait hi_arr rfl rfl
  have h3 : HB (launch tma rows cols w) f.history p arrIdx ge4Idx :=
    .single ⟨_, _, hi_arr, hi_ge4, harr_lt, Or.inr (Or.inl (roundEdge_arrive_ge4 inv hp harr_lt hi_arr hi_ge4))⟩
  have h4 : HB (launch tma rows cols w) f.history p ge4Idx relIdx :=
    hb_po hge4_lt hi_ge4 hi_rel rfl rfl
  have h5 : HB (launch tma rows cols w) f.history p relIdx acqIdx :=
    hb_marker_uncond inv hrel_lt hi_rel hi_acq
  have h6 : HB (launch tma rows cols w) f.history p acqIdx readIdx :=
    hb_po hacq_lt hi_acq hread rfl rfl
  refine ⟨delIdx, start, waitIdx, arrIdx, ge4Idx, relIdx, acqIdx,
    hdel_lt, hwait_lt, harr_lt, hge4_lt, hrel_lt, hacq_lt,
    hi_del, hi_wait, hi_arr, hi_ge4, hi_rel, hi_acq, ?_,
    ((((h1.trans h2).trans h3).trans h4).trans h5).trans h6⟩
  intro k
  obtain ⟨arrK, hk_lt, hi_arrK⟩ := inv.arrBeforeGe4 r ge4Idx hi_ge4 k
  exact ⟨arrK, roundEdge_arrive_ge4 inv hp hk_lt hi_arrK hi_ge4, hi_arrK⟩

#axiomsClean whole_grid_delivery_hb_reader
#print_trust_assumptions whole_grid_delivery_hb_reader

/-! ## 6. Whole-grid S4 judgments: DRF, NoFault, CanCompleteFromEveryPrefix, Completes, ImplementsAll -/

private inductive AccessClass (tma : Bool) (rows cols : Nat)
    (o : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop where
  | marker (r : Fin 4) (hp : p = marker r) (hown : o.owner.rankOf = r.val)
      (ord : MemOrder) (hm : m = .atomic .gpu ord)
  | srcRd (r : Fin 4) (j : Fin (rows * cols)) (hp : p = Shard.source r (rows * cols) j) (hk : k = .load)
  | delWr (r : Fin 4) (start : Nat) (j : Fin (rows * cols))
      (ho : o = .delivered (Shard.sender r) (Shard.packet r (rows * cols)) start)
      (hp : p = Shard.dest r (rows * cols) j)
  | rdP2p (r : Fin 4) (pid : Nat) (hpid : pid < numReaders tma rows cols)
      (ho : o = readerOcc tma rows cols pid r) (hp : p ∈ ShardReaders.reads r (rows * cols))
      (hk : k = .load)
  | wrOut (r : Fin 4) (pid : Nat) (hpid : pid < numReaders tma rows cols)
      (ho : o = readerOcc tma rows cols pid r) (hp : p ∈ ShardReaders.writes tma r rows cols pid)

private theorem classify_access {tma rows cols o p k m}
    (hc : HistOcc tma rows cols o) (hacc : o.access p k m) :
    AccessClass tma rows cols o p k m := by
  cases hc with
  | idle => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | reader r pid hpid =>
    cases k <;> cases m <;> simp [readerOcc, Occurrence.access] at hacc
    · exact .rdP2p r pid hpid rfl hacc rfl
    · exact .wrOut r pid hpid rfl hacc
  | delivered r start =>
    obtain ⟨_, _, j, hp⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hacc
    exact .delWr r start j rfl hp
  | issued a e act mem =>
    rcases active_cases act with ⟨r, rfl⟩ | ⟨r, pid, hpos, hlt, rfl⟩ | ⟨r, rfl⟩
    · by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn r] at mem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
        rcases mem with rfl | rfl
        · obtain ⟨hk, _, j, hp⟩ := (initiate_accesses_iff r (rows * cols) k p m).mp hacc
          exact .srcRd r j hp hk
        · simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨rfl, rfl, rfl⟩ := hacc
          exact .marker r rfl rfl .acquire rfl
      · rw [script_sender_zero tma rows cols (by omega) r, List.mem_singleton] at mem
        subst mem
        obtain ⟨hk, _, j, hp⟩ := (initiate_accesses_iff r (rows * cols) k p m).mp hacc
        exact .srcRd r j hp hk
    · rw [script_reader_pos tma rows cols r hpos hlt, List.mem_singleton] at mem
      subst mem
      simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc
      exact .marker r rfl rfl .acquire rfl
    · rw [script_proxy] at mem
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
      rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals try (simp [Occurrence.access, Event.accesses, Bump.accesses] at hacc; done)
      simp [Occurrence.access, Event.accesses, Bump.accesses] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc
      exact .marker r rfl rfl .release rfl

/-- All-interleavings signed `DRF` for the whole-grid launch across arbitrary `tma`, `rows`, `cols`,
and `w`, requiring only initially zero private stream markers (`Trust assumptions: none`,
zero new `CountingEdge`s). -/
theorem whole_grid_drf {tma rows cols w init}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0) :
    DRF (launch tma rows cols w) init := by
  intro cs f run
  have inv := inv_run fresh run
  rintro ⟨i, j, x, y, p, k₁, k₂, m₁, m₂, hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩
  have cx := classify_access (inv.histClass x (List.mem_of_getElem? hi)) hax
  have cy := classify_access (inv.histClass y (List.mem_of_getElem? hj)) hay
  cases cx with
  | marker r₁ hp₁ hown₁ _ hm₁ =>
    subst hp₁; subst hm₁
    cases cy with
    | marker r₂ hp₂ hown₂ _ hm₂ =>
      subst hm₂
      have heq : r₁ = r₂ := marker_inj hp₂
      subst heq
      exact hnotAt ⟨hown₁.trans hown₂.symm, hown₁.trans hown₂.symm⟩
    | srcRd _ _ hp₂ _ =>
      exact (by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp₂)
    | delWr _ _ _ _ hp₂ =>
      exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region hp₂)
    | rdP2p _ _ _ _ hp₂ _ =>
      exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") hp₂.2.1
    | wrOut q pid _ _ hp₂ =>
      exact writes_ne_marker tma q r₁ rows cols pid hp₂
  | srcRd r₁ j₁ hp₁ hk₁ =>
    subst hp₁; subst hk₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region hp₂)
    | srcRd _ _ _ hk₂ => subst hk₂; simp [AccessKind.writes] at hwr
    | delWr _ _ _ _ hp₂ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region hp₂)
    | rdP2p _ _ _ _ hp₂ _ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") hp₂.2.1
    | wrOut _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₂
      exact (by decide : ("rs_per_node" : RegionName) ≠ "output") (congrArg Addr.region eq)
  | delWr r₁ st₁ j₁ ho₁ hp₁ =>
    subst ho₁; subst hp₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region hp₂)
    | srcRd _ _ hp₂ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp₂)
    | delWr r₂ st₂ j₂ ho₂ hp₂ =>
      subst ho₂
      have hr : r₁ = r₂ := by
        by_contra hne; exact dest_disjoint hne hp₂
      subst hr
      have hij := inv.uniqDel r₁ i j st₁ st₂ hi hj
      omega
    | rdP2p r₂ pid₂ _ ho₂ hp₂ _ =>
      subst ho₂
      have hr : r₁ = peer r₂ := by
        have hsp := congrArg Addr.space (show Shard.dest r₁ (rows * cols) j₁ = Shard.dest r₁ (rows * cols) j₁ from rfl)
        have hsp2 := hp₂.1
        rw [dest_space] at hsp2
        have hp_eq : peer r₁ = r₂ := Fin.ext (by simpa using hsp2)
        rw [← hp_eq, peer_peer]
      subst hr
      have hsp_p : (Shard.dest (peer r₂) (rows * cols) j₁).space = .global r₂.val := by
        rw [dest_space, peer_peer]
      have hne : ShardReaders.reads r₂ (rows * cols) ≠ ∅ ∨ ShardReaders.writes tma r₂ rows cols pid₂ ≠ ∅ :=
        Or.inl (Set.nonempty_iff_ne_empty.mp ⟨_, hp₂⟩)
      obtain ⟨delIdx, st', _, _, _, _, _, _, _, _, _, _, _, hdel', _, _, _, _, _, _, hhb⟩ :=
        whole_grid_delivery_hb_reader fresh run r₂ hsp_p hj hne
      have heq_idx : delIdx = i := inv.uniqDel (peer r₂) delIdx i st' st₁ hdel' hi
      subst heq_idx
      exact hnotHB hhb
    | wrOut _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₂
      exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)
  | rdP2p r₁ pid₁ _ ho₁ hp₁ hk₁ =>
    subst ho₁; subst hk₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (hp₁.2.1.symm.trans (congrArg Addr.region hp₂))
    | srcRd _ _ hp₂ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "rs_per_node") (hp₁.2.1.symm.trans (congrArg Addr.region hp₂))
    | delWr r₂ st₂ j₂ ho₂ hp₂ =>
      subst ho₂; subst hp₂
      have hr : r₂ = peer r₁ := by
        have hsp := hp₁.1
        rw [dest_space] at hsp
        have hp_eq : peer r₂ = r₁ := Fin.ext (by simpa using hsp)
        rw [← hp_eq, peer_peer]
      subst hr
      have hsp_p : (Shard.dest (peer r₁) (rows * cols) j₂).space = .global r₁.val := by
        rw [dest_space, peer_peer]
      have hne : ShardReaders.reads r₁ (rows * cols) ≠ ∅ ∨ ShardReaders.writes tma r₁ rows cols pid₁ ≠ ∅ :=
        Or.inl (Set.nonempty_iff_ne_empty.mp ⟨_, hp₁⟩)
      obtain ⟨delIdx, st', _, _, _, _, _, h1, h2, h3, h4, h5, h6, hdel', _, _, _, _, _, _, _⟩ :=
        whole_grid_delivery_hb_reader fresh run r₁ hsp_p hi hne
      have heq_idx : delIdx = j := inv.uniqDel (peer r₁) delIdx j st' st₂ hdel' hj
      omega
    | rdP2p _ _ _ _ _ hk₂ => subst hk₂; simp [AccessKind.writes] at hwr
    | wrOut _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₂
      exact (by decide : ("p2p" : RegionName) ≠ "output") (hp₁.2.1.symm.trans (congrArg Addr.region eq))
  | wrOut r₁ pid₁ _ ho₁ hp₁ =>
    subst ho₁
    cases cy with
    | marker q hp₂ _ _ _ =>
      exact writes_ne_marker tma r₁ q rows cols pid₁ (hp₂ ▸ hp₁)
    | srcRd _ _ hp₂ _ =>
      obtain ⟨_, _, eq⟩ := hp₁
      exact (by decide : ("output" : RegionName) ≠ "rs_per_node") ((congrArg Addr.region eq).symm.trans (congrArg Addr.region hp₂))
    | delWr _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₁
      exact (by decide : ("output" : RegionName) ≠ "p2p") ((congrArg Addr.region eq).symm.trans (congrArg Addr.region hp₂))
    | rdP2p _ _ _ _ hp₂ _ =>
      obtain ⟨_, _, eq⟩ := hp₁
      exact (by decide : ("output" : RegionName) ≠ "p2p") ((congrArg Addr.region eq).symm.trans hp₂.2.1)
    | wrOut r₂ pid₂ _ ho₂ hp₂ =>
      subst ho₂
      obtain ⟨rfl, rfl⟩ := reader_writes_disjoint tma rows cols hp₁ hp₂
      have hne : ShardReaders.reads r₁ (rows * cols) ≠ ∅ ∨ ShardReaders.writes tma r₁ rows cols pid₁ ≠ ∅ :=
        Or.inr (Set.nonempty_iff_ne_empty.mp ⟨p, hp₁⟩)
      obtain ⟨_, _, _, _, _, _, _, huniq, _, _, _⟩ := inv.nonemptySeg i _ _ _ hi hne
      have hji := huniq j hj
      omega

#axiomsClean whole_grid_drf
#print_trust_assumptions whole_grid_drf

/-! ### Fault freedom (`whole_grid_no_fault`) -/

private theorem inv_not_inFlight_of_del {tma rows cols w init cs s}
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s)
    (inv : GridInv tma rows cols w init s) {p : Addr}
    (hnoPend : ∀ r : Fin 4, pendingOf rows cols s r = 1 → ∀ j : Fin (rows * cols), p ≠ Shard.dest r (rows * cols) j) :
    ¬ InFlight s.trace p := by
  rintro ⟨tr, hlive, hdst⟩
  have hbal := run_transferBalanced run tr (by simp [transferBalanced, Launch.initial, Machine.trace])
  unfold transferBalanced at hbal; unfold Transfer.pending at hlive
  have hpos : 0 < s.pending.countP (fun o => o.transfer = tr) := by omega
  obtain ⟨o, ho_mem, ho_tr⟩ := List.countP_pos_iff.mp hpos
  have htr_eq : o.transfer = tr := of_decide_eq_true ho_tr
  obtain ⟨r, ho_r⟩ := inv.pendingClass o ho_mem
  have htr_r : tr = Shard.packet r (rows * cols) := by rw [← htr_eq, ho_r]; rfl
  subst htr_r
  have hpend_pos : 0 < pendingOf rows cols s r :=
    List.countP_pos_iff.mpr ⟨o, ho_mem, by rw [ho_r]; simp [Shard.outstanding]⟩
  have hbr := inv.balance r
  have hpend1 : pendingOf rows cols s r = 1 := by split_ifs at hbr <;> omega
  rw [packet_dst] at hdst
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hdst
  exact hnoPend r hpend1 ⟨j, List.mem_range.mp hj⟩ rfl

/-- Reachable fault-freedom (`NoFault`) for every active sender, proxy, and reader CTA
(including idle K14 CTAs) in `WholeGrid.launch` (`Trust assumptions: none`). -/
theorem whole_grid_no_fault {tma rows cols w init srcWords ownWords cs f}
    (valid : ValidInit rows cols init srcWords ownWords)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs f) :
    ¬ Fault (launch tma rows cols w) f := by
  have inv := inv_run valid.fresh run
  let l := launch tma rows cols w
  rintro (⟨a, cur, atPC, hnoStep, hnotBlocked⟩ | ⟨o, ho, hpf⟩)
  swap
  · obtain ⟨r, ho_r⟩ := inv.pendingClass o ho
    have htr : o.transfer = Shard.packet r (rows * cols) := by rw [ho_r]; rfl
    have hown_o : o.owner = Shard.sender r := by rw [ho_r]; rfl
    rcases hpf with hacc | ⟨k, p, m, hm, hdead⟩ | ⟨b, hb, _, hnone⟩ | ⟨b, p, hb, hcnt, _⟩
    · apply hacc
      intro k p m hm
      rw [htr] at hm; rw [hown_o]
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hm
      exact ⟨trivial, Or.inr rfl⟩
    · rw [htr] at hm
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hm
      rw [dest_space] at hdead
      exact hdead trivial
    · rw [htr, packet_completion, Option.some.injEq] at hb
      subst hb
      simp [Machine.count?, Shard.finished] at hnone
    · rw [htr, packet_completion, Option.some.injEq] at hb
      subst hb
      simp [Shard.finished] at hcnt
  have hact : isActive tma rows cols a = Bool.true := by
    cases ha : isActive tma rows cols a
    · rw [inv.inactive a ha] at atPC; cases atPC
    · rfl
  have hpos := inv.pos a
  rw [atPC] at hpos
  cases cur with
  | ready pc =>
    by_cases hread : ∃ (r : Fin 4) (pid : Nat), pid < numReaders tma rows cols ∧
        a = ShardReaders.actor r pid ∧ pc = (script tma rows cols a).length
    · obtain ⟨r, pid, hpid, rfl, rfl⟩ := hread
      have hlen_eq : (agentEvents (ShardReaders.actor r pid) f.history).length =
          (script tma rows cols (ShardReaders.actor r pid)).length := by
        rw [hpos.2, List.take_length]
      have hlt_acq : (if pid = 0 then 1 else 0) < (agentEvents (ShardReaders.actor r pid) f.history).length := by
        rw [hlen_eq, reader_script_len tma rows cols r hpid]; split_ifs <;> omega
      obtain ⟨i_acq, hi_acq⟩ := agentEvents_take_has inv (reader_acquire_at tma rows cols r hpid) hlt_acq
      have hdel_peer : delCount rows cols f.history (peer r) = 1 :=
        inv_del_of_reader_acq inv r hpid hi_acq
      have hpend_peer : pendingOf rows cols f (peer r) = 0 := by
        have hb := inv.balance (peer r); split_ifs at hb <;> omega
      have hsrc : ∀ j : Fin (rows * cols),
          readBF16 (f.mem.cell (Shard.dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j) := by
        intro j; rw [inv.memDst (peer r) j, if_pos hdel_peer]; exact valid.srcAt (peer r) j
      have hown : ∀ j : Fin (rows * cols),
          readBF16 (f.mem.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j) := by
        intro j; rw [inv.memOwn r j]; exact valid.ownAt r j
      obtain ⟨val, hval, _⟩ := readerValues_of_slices hpid r f.mem srcWords ownWords hsrc hown
      apply hnoStep
      refine ⟨_, @step.segment Nat l f (ShardReaders.actor r pid)
        (script tma rows cols (ShardReaders.actor r pid)).length
        (ShardReaders.segment tma r rows cols pid)
        (paintState f.mem (ShardReaders.writes tma r rows cols pid) val)
        atPC (actor_segment_eq tma rows cols w r hpid).symm rfl ?_ ?_⟩
      · intro p hp
        refine ⟨?_, inv_not_inFlight_of_del run inv (fun q hq j eq => ?_)⟩
        · rcases hp with hr | hw
          · exact by simp [AccessibleAt, Accessible, hr.1, ShardReaders.actor, Agent.rankOf]
          · obtain ⟨_, _, rfl⟩ := hw
            exact by simp [AccessibleAt, Accessible, output, ShardReaders.actor, Agent.rankOf]
        · rcases hp with hr | hw
          · have hqpr : q = peer r := by
              have hsp := hr.1; rw [eq, dest_space] at hsp
              have hp_eq : peer q = r := Fin.ext (by simpa using hsp)
              rw [← hp_eq, peer_peer]
            subst hqpr; omega
          · obtain ⟨_, _, rfl⟩ := hw
            exact (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region eq)
      · rw [segment_run_eq, hval]; rfl
    · have hseg_idle : (l.program a).segment pc = idle a := by
        simp only [l, launch]
        cases a with
        | cta c =>
          rcases c with ⟨rk, pids⟩
          cases pids with
          | nil => rfl
          | cons pid rest =>
            cases rest with
            | nil =>
              dsimp only
              split_ifs with h1 h2
              · exfalso; exact hread ⟨⟨rk, h1⟩, pid, h2.1, rfl, h2.2⟩
              · rfl
              · rfl
            | cons _ _ => rfl
        | rank _ => rfl
        | group _ _ => rfl
        | thread _ _ _ => rfl
      apply hnoStep
      exact ⟨_, @step.segment Nat l f a pc (idle a) f.mem atPC hseg_idle.symm rfl
        (fun _ hp => by simp [idle] at hp) rfl⟩
  | waiting x xs k =>
    obtain ⟨pc, e, he_at, rfl, rfl, _, hseen⟩ := hpos
    have hpc_lt : pc < (script tma rows cols a).length := (List.getElem?_eq_some_iff.mp he_at).1
    have hown_em : ∀ y ∈ [(⟨a, e, .noValue⟩ : Emission)], y.actor.within a := by
      intro y hy; rw [List.mem_singleton] at hy; subst hy; exact Tests.FetchAddObservation.own a
    have hnoFence_nonArr : ∀ (e' : Event), (∀ n o, e' ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) →
        (∀ b, e' = .bump b → ∀ p ord, ¬ (b.counter = .word p ∧ b.mode = .shmem ord)) →
        ¬ PendingFence f.toMachine ⟨a, e', .noValue⟩ := by
      intro e' hna hnb
      rintro (⟨_, _, _, _, b, p, _, _, _, _, _, heq, hcnt, ⟨ord, hmod⟩, _⟩ | ⟨⟨n, o, heq⟩, _⟩)
      · exact hnb b heq p ord ⟨hcnt, hmod⟩
      · exact hna n o heq
    rcases active_cases hact with ⟨r, rfl⟩ | ⟨r, pid, hpos_p, hlt_p, rfl⟩ | ⟨r, rfl⟩
    · by_cases hpc0 : pc = 0
      · subst hpc0
        have he_eq : e = .initiate (Shard.packet r (rows * cols)) := by
          rw [sender_script_head] at he_at; exact (Option.some.inj he_at).symm
        subst he_eq
        apply hnoStep
        refine ⟨_, @step.fire Nat l f (Shard.sender r) ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩
          [] k _ [none] atPC hown_em (.cons ?_ ?_ ?_ (Shard.snapshot l f.toMachine r (rows * cols)) (.nil _))⟩
        · intro kind p mode h
          obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
          exact ⟨trivial, Or.inl rfl⟩
        · intro kind p mode h
          obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
          exact inv_not_inFlight_of_del run inv (fun _ _ _ eq =>
            (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
        · exact hnoFence_nonArr _ (fun _ _ h => by cases h) (fun _ h => by cases h)
      · have hn_pos : 0 < numReaders tma rows cols := by
          by_contra h0
          rw [script_sender_zero tma rows cols (by omega) r] at hpc_lt; simp at hpc_lt; omega
        rw [script_sender_pos tma rows cols hn_pos r] at he_at hpc_lt
        have hpc1 : pc = 1 := by simp at hpc_lt; omega
        subst hpc1
        simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
        subst he_at
        have hmr := inv.memMarker r
        by_cases hge7 : 7 ≤ proxyCount tma rows cols f.history r
        · rw [if_pos hge7] at hmr
          apply hnoStep
          refine ⟨_, @step.fire Nat l f (Shard.sender r) ⟨Shard.sender r, (book tma rows cols r).acquire, .noValue⟩
            [] k ⟨f.mem, f.history ++ [.issued (Shard.sender r) ⟨Shard.sender r, (book tma rows cols r).acquire, .noValue⟩], f.pending⟩
            [some (.of .nat 1)] atPC hown_em (.cons ?_ ?_ ?_ ?_ (.nil _))⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            exact ⟨trivial, Or.inl rfl⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            exact inv_not_inFlight_of_del run inv (fun _ _ _ eq =>
              (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
          · exact hnoFence_nonArr _ (fun _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
              (fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
          · exact .wait (Shard.sender r) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hmr (Nat.le_refl 1)
        · rw [if_neg hge7] at hmr
          apply hnotBlocked
          refine ⟨hown_em, [], ⟨Shard.sender r, (book tma rows cols r).acquire, .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            exact inv_not_inFlight_of_del run inv (fun _ _ _ eq =>
              (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
          · exact Or.inr ⟨.word (marker r), .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl, hmr, by intro h; change 1 ≤ 0 at h; omega⟩
    · rw [script_reader_pos tma rows cols r hpos_p hlt_p] at he_at hpc_lt
      have hpc0 : pc = 0 := by simp at hpc_lt; omega
      subst hpc0
      simp only [List.getElem?_cons_zero, Option.some.injEq] at he_at
      subst he_at
      have hmr := inv.memMarker r
      by_cases hge7 : 7 ≤ proxyCount tma rows cols f.history r
      · rw [if_pos hge7] at hmr
        apply hnoStep
        refine ⟨_, @step.fire Nat l f (ShardReaders.actor r pid) ⟨ShardReaders.actor r pid, (book tma rows cols r).acquire, .noValue⟩
          [] k ⟨f.mem, f.history ++ [.issued (ShardReaders.actor r pid) ⟨ShardReaders.actor r pid, (book tma rows cols r).acquire, .noValue⟩], f.pending⟩
          [some (.of .nat 1)] atPC hown_em (.cons ?_ ?_ ?_ ?_ (.nil _))⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          exact inv_not_inFlight_of_del run inv (fun _ _ _ eq =>
            (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
        · exact hnoFence_nonArr _ (fun _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
            (fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
        · exact .wait (ShardReaders.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hmr (Nat.le_refl 1)
      · rw [if_neg hge7] at hmr
        apply hnotBlocked
        refine ⟨hown_em, [], ⟨ShardReaders.actor r pid, (book tma rows cols r).acquire, .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          exact inv_not_inFlight_of_del run inv (fun _ _ _ eq =>
            (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
        · exact Or.inr ⟨.word (marker r), .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl, hmr, by intro h; change 1 ≤ 0 at h; omega⟩
    · rw [script_proxy] at he_at hpc_lt
      simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
        List.length_cons, List.length_nil] at hpc_lt
      by_cases hpc4 : pc < 4
      · let k0 : Fin 4 := ⟨pc, hpc4⟩
        have he_eq : e = waitFor k0.val := by
          have : pc = 0 ∨ pc = 1 ∨ pc = 2 ∨ pc = 3 := by omega
          rcases this with rfl | rfl | rfl | rfl <;> (simp [ranks] at he_at; exact he_at.symm)
        subst he_eq
        have hcnt := inv.delCntEq k0
        have hread_c : f.toMachine.count? l.initialCount (.delivered (Shard.sender k0)) =
            some (delCount rows cols f.history k0) := by
          change some (Counter.value l.initialCount f.trace (.delivered (Shard.sender k0))) = _
          rw [hcnt]
        by_cases hge1 : 1 ≤ delCount rows cols f.history k0
        · apply hnoStep
          refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val)
            ⟨proxy tma rows cols r.val, waitFor k0.val, .noValue⟩ [] k _ [none] atPC hown_em
            (.cons (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
                   (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
                   (hnoFence_nonArr _ (fun _ _ h => by simp [waitFor] at h) (fun _ h => by simp [waitFor] at h))
                   (.wait _ _ _ _ _ _ hread_c hge1) (.nil _))⟩
        · apply hnotBlocked
          refine ⟨hown_em, [], ⟨proxy tma rows cols r.val, waitFor k0.val, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            (fun _ _ _ h => by simp [waitFor, Event.accesses] at h),
            (fun _ _ _ h => by simp [waitFor, Event.accesses] at h),
            Or.inr ⟨.delivered (Shard.sender k0), .ge, 1, .shmem .acquire, delCount rows cols f.history k0,
              rfl, rfl, hread_c, by change ¬ 1 ≤ _; omega⟩⟩
      · by_cases hpc_eq4 : pc = 4
        · subst hpc_eq4
          simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
            List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
          subst he_at
          apply hnoStep
          have hnoPA : ¬ PendingFence f.toMachine ⟨proxy tma rows cols r.val, arrive, .noValue⟩ := by
            rintro (⟨_, _, _, _, b, p, _, _, _, _, _, heq, hcnt, _⟩ | ⟨_, o, ho, hown_o, _⟩)
            · simp [arrive] at heq; subst heq; simp at hcnt
            · obtain ⟨q, ho_q⟩ := inv.pendingClass o ho
              have hown_q : o.owner = Shard.sender q := by rw [ho_q]; rfl
              exact proxy_ne_sender tma rows cols r q (hown_o.symm.trans hown_q)
          refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val)
            ⟨proxy tma rows cols r.val, arrive, .noValue⟩ [] k _ [none] atPC hown_em
            (.cons (fun _ _ _ h => by simp [arrive, Event.accesses, Bump.accesses] at h)
                   (fun _ _ _ h => by simp [arrive, Event.accesses, Bump.accesses] at h)
                   hnoPA
                   (.bump _ _ (Counter.value l.initialCount f.trace (.rendezvous 1)) (fun _ => rfl)) (.nil _))⟩
        · by_cases hpc_eq5 : pc = 5
          · subst hpc_eq5
            simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
              List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
            subst he_at
            let rv := Counter.value l.initialCount f.trace (.rendezvous 1)
            by_cases hge4 : 4 ≤ rv
            · apply hnoStep
              refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val)
                ⟨proxy tma rows cols r.val, waitAll, .noValue⟩ [] k _ [none] atPC hown_em
                (.cons (fun _ _ _ h => by simp [waitAll, Event.accesses] at h)
                       (fun _ _ _ h => by simp [waitAll, Event.accesses] at h)
                       (hnoFence_nonArr _ (fun _ _ h => by simp [waitAll] at h) (fun _ h => by simp [waitAll] at h))
                       (.wait _ _ _ _ _ rv rfl hge4) (.nil _))⟩
            · apply hnotBlocked
              refine ⟨hown_em, [], ⟨proxy tma rows cols r.val, waitAll, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
                (fun _ _ _ h => by simp [waitAll, Event.accesses] at h),
                (fun _ _ _ h => by simp [waitAll, Event.accesses] at h),
                Or.inr ⟨.rendezvous 1, .ge, 4, .shmem .acquire, rv, rfl, rfl, rfl, by change ¬ 4 ≤ rv; omega⟩⟩
          · have hpc_eq6 : pc = 6 := by omega
            subst hpc_eq6
            simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
              List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
            subst he_at
            have hmr := inv.memMarker r
            have hlt7 : ¬ 7 ≤ proxyCount tma rows cols f.history r := by
              unfold proxyCount; rw [hseen, List.length_take_of_le (by rw [script_proxy]; simp [ranks])]; omega
            rw [if_neg hlt7] at hmr
            apply hnoStep
            refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val) (release tma rows cols r) [] k
              ⟨w.put f.mem (marker r) (.of .nat 1),
                f.history ++ [.issued (proxy tma rows cols r.val) (release tma rows cols r)], f.pending⟩
              [some (.of .nat 0)] atPC hown_em (.cons ?_ ?_ ?_ ?_ (.nil _))⟩
            · intro kind p mode h
              simp [release, book, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
              obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
            · intro kind p mode h
              simp [release, book, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
              obtain ⟨rfl, rfl, rfl⟩ := h
              exact inv_not_inFlight_of_del run inv (fun _ _ _ eq =>
                (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
            · exact hnoFence_nonArr _
                (fun _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.release] at h)
                (fun b hb _ _ h => by
                  simp only [book, CurrentStreamOrder.Bookkeeping.release, Event.bump.injEq] at hb
                  subst hb; cases h.2)
            · exact .bump _ _ 0 (fun _ => hmr)

#axiomsClean whole_grid_no_fault
#print_trust_assumptions whole_grid_no_fault

/-! ### Deadlock freedom (`CanCompleteFromEveryPrefix`), `Completes`, and `ImplementsAll` -/

private theorem run_append_dist {P} {l : Launch P} {a b c : Config P} {xs ys}
    (r1 : Run l a xs b) (r2 : Run l b ys c) : Run l a (xs ++ ys) c := by
  induction r1 with
  | nil => exact r2
  | cons h _ ih => exact .cons h (ih r2)

private theorem run_step_one {P} {l : Launch P} {a b : Config P} {c : Choice}
    (h : step l a c b) : Run l a [c] b :=
  .cons h (.nil _)

private theorem step_idle_seg {tma rows cols w} {s : Config Nat} {a : Agent} {pc : Nat}
    (atPC : s.pc a = some (.ready pc))
    (hidle : ((launch tma rows cols w).program a).segment pc = idle a) :
    step (launch tma rows cols w) s (.agent a)
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a (((launch tma rows cols w).program a).next pc s.mem).cursor } :=
  @step.segment Nat (launch tma rows cols w) s a pc (idle a) s.mem atPC hidle.symm rfl
    (fun _ hp => by simp [idle] at hp) rfl

private theorem sender_step_issue {tma rows cols w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s)
    (r : Fin 4) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧
      k12Issued t.history r ∧
      (∀ q : Fin 4, k12Issued s.history q → k12Issued t.history q) ∧
      (s.pc (Shard.sender r) = some (.ready 0) → t.pc (Shard.sender r) = some (.ready 1)) ∧
      (∀ b, b ≠ Shard.sender r → t.pc b = s.pc b) ∧
      (∀ c ∈ ys, c = .agent (Shard.sender r)) := by
  have inv := inv_run fresh run
  have hpos := inv.pos (Shard.sender r)
  by_cases hki : k12Issued s.history r
  · refine ⟨[], s, .nil _, hki, fun _ h => h, ?_, fun _ _ => rfl, fun _ h => by cases h⟩
    intro h0; rw [h0] at hpos; unfold k12Issued at hki; rw [hpos.2] at hki; simp at hki
  · have hlen0 : (agentEvents (Shard.sender r) s.history).length = 0 := by unfold k12Issued at hki; omega
    have hhead := sender_script_head tma rows cols r
    have hlen_pos : 0 < (script tma rows cols (Shard.sender r)).length :=
      (List.getElem?_eq_some_iff.mp hhead).1
    have hno_inFlight_src : ∀ {cs' s'} (r' : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs' s')
        (kind : AccessKind) (p : Addr) (mode : Mode),
        (kind, p, mode) ∈ (Event.initiate (Shard.packet r (rows * cols))).accesses →
        ¬ InFlight s'.trace p := by
      intro cs' s' r' kind p mode h
      obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
      exact inv_not_inFlight_of_del r' (inv_run fresh r') (fun _ _ _ eq =>
        (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
    have hfire_from : ∀ {cs' s' k} (r' : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs' s'),
        s'.pc (Shard.sender r) = some (.waiting ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] k) →
        ∃ t, step (launch tma rows cols w) s' (.agent (Shard.sender r)) t ∧
          k12Issued t.history r ∧
          (∀ q : Fin 4, k12Issued s'.history q → k12Issued t.history q) ∧
          t.pc (Shard.sender r) = some (.ready (k [none])) ∧
          (∀ b, b ≠ Shard.sender r → t.pc b = s'.pc b) := by
      intro cs' s' k r' hwait
      refine ⟨_, @step.fire Nat (launch tma rows cols w) s' (Shard.sender r)
        ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] k _ [none] hwait
        (fun y hy => by rw [List.mem_singleton] at hy; subst hy; exact Tests.FetchAddObservation.own _)
        (.cons (fun kind p mode h => by
            obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
            exact ⟨trivial, Or.inl rfl⟩)
          (hno_inFlight_src r')
          (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hc, _⟩ | ⟨⟨_, _, hc⟩, _⟩) <;> cases hc)
          (Shard.snapshot _ _ r (rows * cols)) (.nil _)), ?_, ?_, by simp [Function.update_self], ?_⟩
      · unfold k12Issued; rw [agentEvents_append, agentEvents_issued_self]; simp
      · intro q hq; unfold k12Issued at hq ⊢; rw [agentEvents_append]; simp; omega
      · intro b hb; exact Function.update_of_ne hb _ _
    cases hpc : s.pc (Shard.sender r) with
    | none =>
      rw [hpc] at hpos; rw [hpos] at hlen0; omega
    | some cur =>
      rw [hpc] at hpos
      cases cur with
      | ready pc =>
        have hpc0 : pc = 0 := by
          have htake := congrArg List.length hpos.2
          rw [hlen0, List.length_take_of_le hpos.1] at htake
          exact htake.symm
        subst hpc0
        have hidle : ((launch tma rows cols w).program (Shard.sender r)).segment 0 = idle (Shard.sender r) := by
          simp only [launch, Shard.sender, r.isLt, ↓reduceDIte]
          rw [if_neg (by intro h; have := h.2; change 0 = (script tma rows cols (Shard.sender r)).length at this; omega)]
        have hs1 := step_idle_seg hpc hidle
        have hpc1 : ({ s with
            history := s.history ++ [.segment (Shard.sender r) ∅ ∅]
            pc := Function.update s.pc (Shard.sender r)
              (((launch tma rows cols w).program (Shard.sender r)).next 0 s.mem).cursor } : Config Nat).pc (Shard.sender r) =
            some (.waiting ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] (fun _ => 1)) := by
          simp [Function.update_self, launch, hhead, Next.cursor]
        obtain ⟨t, hs2, hki', hkeep', ht_pc1, hpc_other⟩ :=
          hfire_from (run_append_dist run (run_step_one hs1)) hpc1
        refine ⟨[.agent (Shard.sender r), .agent (Shard.sender r)], t,
          .cons hs1 (.cons hs2 (.nil _)), hki', fun q hq => hkeep' q (by simpa [k12Issued, agentEvents_append, agentEvents_segment] using hq),
          fun _ => ht_pc1,
          fun b hb => (hpc_other b hb).trans (Function.update_of_ne hb _ _), fun c hc => by simp at hc; exact hc⟩
      | waiting x xs k =>
        obtain ⟨pc, e, he_at, rfl, rfl, _, hseen⟩ := hpos
        have hpc0 : pc = 0 := by
          have hlt_pc := (List.getElem?_eq_some_iff.mp he_at).1
          have htake := congrArg List.length hseen
          rw [hlen0, List.length_take_of_le (Nat.le_of_lt hlt_pc)] at htake
          exact htake.symm
        subst hpc0
        have he_eq : e = .initiate (Shard.packet r (rows * cols)) := by
          rw [hhead] at he_at; exact (Option.some.inj he_at).symm
        subst he_eq
        obtain ⟨t, hs1, hki', hkeep', _, hpc_other⟩ := hfire_from run hpc
        exact ⟨[.agent (Shard.sender r)], t, .cons hs1 (.nil _), hki', hkeep',
          (fun h0 => by cases h0), hpc_other,
          fun c hc => by simp at hc; exact hc⟩

private theorem drain_pending_run {tma rows cols w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧ t.pending = [] ∧
      t.pc = s.pc ∧ (∀ a, agentEvents a t.history = agentEvents a s.history) ∧
      (∀ c ∈ ys, ∃ tk, c = .delivery tk) := by
  suffices go : ∀ n cs s, Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s →
      s.pending.length = n →
      ∃ ys t, Run (launch tma rows cols w) s ys t ∧ t.pending = [] ∧
        t.pc = s.pc ∧ (∀ a, agentEvents a t.history = agentEvents a s.history) ∧
        (∀ c ∈ ys, ∃ tk, c = .delivery tk) from
    go s.pending.length cs s run rfl
  intro n
  induction n with
  | zero =>
    intro cs s _ hlen
    exact ⟨[], s, .nil _, List.eq_nil_of_length_eq_zero hlen, rfl, fun _ => rfl, fun _ h => by cases h⟩
  | succ n ih =>
    intro cs s r_cur hlen
    have inv := inv_run fresh r_cur
    cases hp : s.pending with
    | nil => rw [hp] at hlen; simp at hlen
    | cons o rest =>
      obtain ⟨r, ho_r⟩ := inv.pendingClass o (by rw [hp]; simp)
      have htr : o.transfer = Shard.packet r (rows * cols) := by rw [ho_r]; rfl
      have hown_o : o.owner = Shard.sender r := by rw [ho_r]; rfl
      have hrest_ne : ∀ o' ∈ rest, ∃ q : Fin 4, q ≠ r ∧ o' = Shard.outstanding q (rows * cols) o'.start init := by
        intro o' ho'
        obtain ⟨q, ho_q⟩ := inv.pendingClass o' (by rw [hp]; exact .tail _ ho')
        refine ⟨q, ?_, ho_q⟩
        intro hqr; subst hqr
        have hbal := inv.balance q
        have hpd : 2 ≤ pendingOf rows cols s q := by
          unfold pendingOf; rw [hp, List.countP_cons, htr]
          have hpos : 0 < rest.countP (fun x => decide (x.transfer = Shard.packet q (rows * cols))) :=
            List.countP_pos_iff.mpr ⟨o', ho', by rw [ho_q]; simp [Shard.outstanding]⟩
          simp only [decide_true, ↓reduceIte]; omega
        split_ifs at hbal <;> omega
      have hnoFence : ∀ prior ∈ ([] ++ rest), ¬ FencedBefore s.toMachine prior o := by
        intro prior _ ⟨_, _, ⟨caller, idx, mode, _, _, _, _, hf⟩, _⟩
        obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hf
        cases inv.histClass x (List.mem_of_getElem? hx) with
        | idle => simp [Occurrence.event?] at hxe
        | reader => simp [readerOcc, Occurrence.event?] at hxe
        | delivered => simp [Occurrence.event?] at hxe
        | issued a e act mem =>
          simp only [Occurrence.event?, Option.some.injEq] at hxe
          have he : e = .fence (.shmem mode) := (Prod.mk.inj hxe).2
          subst he
          rcases active_cases act with ⟨q, rfl⟩ | ⟨q, pid, hpos, hlt, rfl⟩ | ⟨q, rfl⟩
          · by_cases hn : 0 < numReaders tma rows cols
            · rw [script_sender_pos tma rows cols hn q] at mem
              simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
            · rw [script_sender_zero tma rows cols (by omega) q, List.mem_singleton] at mem; cases mem
          · rw [script_reader_pos tma rows cols q hpos hlt, List.mem_singleton] at mem
            simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
          · rw [script_proxy] at mem
            simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
      have hstep : ∃ u, step (launch tma rows cols w) s (.delivery o.start) u ∧
          u.pending = rest ∧ u.pc = s.pc ∧
          u.history = s.history ++ [.delivered o.owner o.transfer o.start] :=
        ⟨_, @step.deliver Nat (launch tma rows cols w) s [] rest o (Shard.finished r)
          (Counter.value (launch tma rows cols w).initialCount s.trace (.delivered (Shard.sender r)))
          hp (by rw [htr, packet_completion]) (fun _ => rfl) hnoFence
          (fun _ h => by simp [Shard.finished] at h)
          (fun kind p mode h => by
            rw [htr] at h; rw [hown_o]
            obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) kind p mode).mp h
            exact ⟨trivial, Or.inr rfl⟩)
          (fun kind p mode h o' ho' => by
            rw [htr] at h
            obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) kind p mode).mp h
            obtain ⟨q, hqr, ho_q⟩ := hrest_ne o' ho'
            have htr' : o'.transfer = Shard.packet q (rows * cols) := by rw [ho_q]; rfl
            rw [htr', packet_dst]
            intro hmem
            obtain ⟨k, hk, heq⟩ := List.mem_map.mp hmem
            exact dest_disjoint (i := ⟨k, List.mem_range.mp hk⟩) (j := j) hqr heq),
         rfl, rfl, rfl⟩
      obtain ⟨u, hsu, hup, hupc, huhist⟩ := hstep
      have hulen : u.pending.length = n := by rw [hup]; rw [hp] at hlen; simp at hlen; exact hlen
      obtain ⟨ys, t, hrun_u, ht_pend, ht_pc, ht_ev, ht_ch⟩ :=
        ih (cs ++ [.delivery o.start]) u (run_append_dist r_cur (run_step_one hsu)) hulen
      refine ⟨.delivery o.start :: ys, t, .cons hsu hrun_u, ht_pend, ht_pc.trans hupc, fun a => ?_, fun c hc => ?_⟩
      · rw [ht_ev a, huhist, agentEvents_append, agentEvents_delivered, List.append_nil]
      · rcases List.mem_cons.mp hc with rfl | hc
        · exact ⟨o.start, rfl⟩
        · exact ht_ch c hc

private theorem proxy_step_one {tma rows cols w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s)
    (r : Fin 4) {pc : Nat} (hlt : pc < 7)
    (hdel : ∀ q : Fin 4, delCount rows cols s.history q = 1)
    (hrend : pc = 5 → Counter.value (launch tma rows cols w).initialCount s.trace (.rendezvous 1) = 4)
    (hcur : s.pc (proxy tma rows cols r.val) = some (.ready pc) ∨
      ∃ e, (script tma rows cols (proxy tma rows cols r.val))[pc]? = some e ∧
        s.pc (proxy tma rows cols r.val) = some (.waiting ⟨proxy tma rows cols r.val, e, .noValue⟩ [] (fun _ => pc + 1))) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧
      t.pc (proxy tma rows cols r.val) = some (.ready (pc + 1)) ∧
      t.pending = s.pending ∧
      (∀ b, b ≠ proxy tma rows cols r.val → t.pc b = s.pc b) ∧
      (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
      (∀ c ∈ ys, c = .agent (proxy tma rows cols r.val)) := by
  let l := launch tma rows cols w
  let px := proxy tma rows cols r.val
  have hscr_len : (script tma rows cols px).length = 7 := by
    rw [script_proxy]; simp [ranks]
  have he_ex : ∃ e, (script tma rows cols px)[pc]? = some e :=
    ⟨(script tma rows cols px)[pc]'(by omega), List.getElem?_eq_getElem (by omega)⟩
  obtain ⟨e, he_at⟩ := he_ex
  have hfire_from : ∀ {cs' s'} (r' : Run l (l.initial init) cs' s'),
      s'.pending = s.pending →
      (∀ q : Fin 4, delCount rows cols s'.history q = 1) →
      (pc = 5 → Counter.value l.initialCount s'.trace (.rendezvous 1) = 4) →
      s'.pc px = some (.waiting ⟨px, e, .noValue⟩ [] (fun _ => pc + 1)) →
      ∃ t, step l s' (.agent px) t ∧
        t.pc px = some (.ready (pc + 1)) ∧
        t.pending = s'.pending ∧
        (∀ b, b ≠ px → t.pc b = s'.pc b) ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) := by
    intro cs' s' r' hp' hdel' hrend' hwait
    have inv' := inv_run fresh r'
    have hown_em : ∀ y ∈ [(⟨px, e, .noValue⟩ : Emission)], y.actor.within px := by
      intro y hy; rw [List.mem_singleton] at hy; subst hy; exact Tests.FetchAddObservation.own px
    have hpos' := inv'.pos px; rw [hwait] at hpos'
    obtain ⟨pc', e', he_at', he_eq, _, _, hseen'⟩ := hpos'
    have hpc_eq : pc' = pc := by
      have h1 : (script tma rows cols px)[pc]? = some e := he_at
      have he_eq' : e' = e := congrArg Emission.event he_eq |>.symm
      subst he_eq'
      have hlt' := (List.getElem?_eq_some_iff.mp he_at').1
      have hnodup := script_nodup tma rows cols px
      exact (List.Nodup.getElem_inj_iff hnodup).mp
        (Option.some.inj ((List.getElem?_eq_getElem hlt').symm.trans (he_at'.trans (he_at.symm.trans (List.getElem?_eq_getElem (by omega))))))
    subst pc'
    have hfire_ev : ∃ mem' v',
        FireGroup l px s'.toMachine [⟨px, e, .noValue⟩] ⟨mem', s'.history ++ [.issued px ⟨px, e, .noValue⟩], s'.pending⟩ [v'] ∧
        (∀ tr, e ≠ .complete tr) := by
      have hscr := he_at; rw [script_proxy] at hscr
      by_cases hpc4 : pc < 4
      · let k0 : Fin 4 := ⟨pc, hpc4⟩
        have hee : e = waitFor k0.val := by
          have : pc = 0 ∨ pc = 1 ∨ pc = 2 ∨ pc = 3 := by omega
          rcases this with rfl | rfl | rfl | rfl <;> (simp [ranks] at hscr; exact hscr.symm)
        subst hee
        have hrc : s'.toMachine.count? l.initialCount (.delivered (Shard.sender k0)) = some 1 := by
          change some (Counter.value l.initialCount s'.trace (.delivered (Shard.sender k0))) = some 1
          rw [inv'.delCntEq k0, hdel' k0]
        refine ⟨s'.mem, none, .cons (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
          (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
          (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hc, _⟩ | ⟨⟨_, _, hc⟩, _⟩) <;> simp [waitFor] at hc)
          (.wait _ _ _ _ _ 1 hrc (Nat.le_refl 1)) (.nil _), fun _ h => by cases h⟩
      · by_cases hpc_eq4 : pc = 4
        · subst hpc_eq4
          simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
            List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hscr
          subst hscr
          have hnoPA : ¬ PendingFence s'.toMachine ⟨px, arrive, .noValue⟩ := by
            rintro (⟨_, _, _, _, b, p, _, _, _, _, _, heq, hcnt, _⟩ | ⟨_, o, ho, hown_o, _⟩)
            · simp [arrive] at heq; subst heq; simp at hcnt
            · obtain ⟨q, ho_q⟩ := inv'.pendingClass o ho
              have hown_q : o.owner = Shard.sender q := by rw [ho_q]; rfl
              exact proxy_ne_sender tma rows cols r q (hown_o.symm.trans hown_q)
          refine ⟨s'.mem, none, .cons (fun _ _ _ h => by simp [arrive, Event.accesses, Bump.accesses] at h)
            (fun _ _ _ h => by simp [arrive, Event.accesses, Bump.accesses] at h)
            hnoPA (.bump _ _ (Counter.value l.initialCount s'.trace (.rendezvous 1)) (fun _ => rfl)) (.nil _),
            fun _ h => by cases h⟩
        · by_cases hpc_eq5 : pc = 5
          · subst hpc_eq5
            simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
              List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hscr
            subst hscr
            have hrc : s'.toMachine.count? l.initialCount (.rendezvous 1) = some 4 := by
              change some (Counter.value l.initialCount s'.trace (.rendezvous 1)) = some 4
              rw [hrend' rfl]
            refine ⟨s'.mem, none, .cons (fun _ _ _ h => by simp [waitAll, Event.accesses] at h)
              (fun _ _ _ h => by simp [waitAll, Event.accesses] at h)
              (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hc, _⟩ | ⟨⟨_, _, hc⟩, _⟩) <;> simp [waitAll] at hc)
              (.wait _ _ _ _ _ 4 hrc (Nat.le_refl 4)) (.nil _), fun _ h => by cases h⟩
          · have hpc_eq6 : pc = 6 := by omega
            subst hpc_eq6
            simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
              List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hscr
            subst hscr
            have hmr := inv'.memMarker r
            have hlt7 : ¬ 7 ≤ proxyCount tma rows cols s'.history r := by
              unfold proxyCount; rw [hseen', List.length_take_of_le (by omega)]; omega
            rw [if_neg hlt7] at hmr
            refine ⟨w.put s'.mem (marker r) (.of .nat 1), some (.of .nat 0), .cons ?_ ?_ ?_ (.bump _ _ 0 (fun _ => hmr)) (.nil _),
              fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.release] at h⟩
            · intro kind p mode h
              simp [book, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
              obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
            · intro kind p mode h
              simp [book, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
              obtain ⟨rfl, rfl, rfl⟩ := h
              exact inv_not_inFlight_of_del r' inv' (fun _ _ _ eq =>
                (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
            · rintro (⟨_, _, _, _, b, _, _, _, _, _, _, heq, _, ⟨_, hm⟩, _⟩ | ⟨⟨_, _, heq⟩, _⟩)
              · simp [book, CurrentStreamOrder.Bookkeeping.release] at heq; subst heq; cases hm
              · simp [book, CurrentStreamOrder.Bookkeeping.release] at heq
    obtain ⟨mem', v', hfg, hnotc⟩ := hfire_ev
    refine ⟨_, @step.fire Nat l s' px ⟨px, e, .noValue⟩ [] (fun _ => pc + 1) _ [v'] hwait hown_em hfg,
      by simp [Function.update_self], rfl, fun b hb => Function.update_of_ne hb _ _, fun q => ?_⟩
    rw [delCount_append, delCount_issued rows cols px ⟨px, e, .noValue⟩ q hnotc, Nat.add_zero]
    exact hdel' q
  rcases hcur with hready | ⟨e', he_at', hwait⟩
  · have hs1 := step_idle_seg hready (proxy_segment_idle tma rows cols w r pc)
    have hpc1 : ({ s with
        history := s.history ++ [.segment px ∅ ∅]
        pc := Function.update s.pc px ((l.program px).next pc s.mem).cursor } : Config Nat).pc px =
        some (.waiting ⟨px, e, .noValue⟩ [] (fun _ => pc + 1)) := by
      simp [Function.update_self, l, launch, he_at, Next.cursor]
    have hdel1 : ∀ q, delCount rows cols (s.history ++ [.segment px ∅ ∅]) q = 1 :=
      fun q => by rw [delCount_append, delCount_segment, Nat.add_zero]; exact hdel q
    have hrend1 : pc = 5 → Counter.value l.initialCount
        ({ s with
           history := s.history ++ [.segment px ∅ ∅]
           pc := Function.update s.pc px ((l.program px).next pc s.mem).cursor } : Config Nat).trace (.rendezvous 1) = 4 := by
      intro h5; simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hrend h5
    obtain ⟨t, hs2, ht_pc, ht_pend, ht_other, ht_del⟩ :=
      hfire_from (run_append_dist run (run_step_one hs1)) rfl hdel1 hrend1 hpc1
    exact ⟨[.agent px, .agent px], t, .cons hs1 (.cons hs2 (.nil _)), ht_pc, ht_pend,
      fun b hb => (ht_other b hb).trans (Function.update_of_ne hb _ _), ht_del,
      fun c hc => by simp at hc; exact hc⟩
  · have heq : e' = e := Option.some.inj (he_at'.symm.trans he_at)
    subst heq
    obtain ⟨t, hs1, ht_pc, ht_pend, ht_other, ht_del⟩ := hfire_from run rfl hdel hrend hwait
    exact ⟨[.agent px], t, .cons hs1 (.nil _), ht_pc, ht_pend, ht_other, ht_del,
      fun c hc => by simp at hc; exact hc⟩

private theorem proxy_advance_to_5 {tma rows cols w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s)
    (r : Fin 4) (hdel : ∀ q : Fin 4, delCount rows cols s.history q = 1) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧
      5 ≤ proxyCount tma rows cols t.history r ∧
      (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols s.history q → 5 ≤ proxyCount tma rows cols t.history q) ∧
      t.pending = s.pending ∧
      (∀ b, b ≠ proxy tma rows cols r.val → t.pc b = s.pc b) ∧
      (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
      (∀ c ∈ ys, c = .agent (proxy tma rows cols r.val)) := by
  suffices go : ∀ n cs s, Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s →
      (∀ q : Fin 4, delCount rows cols s.history q = 1) →
      5 - proxyCount tma rows cols s.history r = n →
      ∃ ys t, Run (launch tma rows cols w) s ys t ∧
        5 ≤ proxyCount tma rows cols t.history r ∧
        (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols s.history q → 5 ≤ proxyCount tma rows cols t.history q) ∧
        t.pending = s.pending ∧
        (∀ b, b ≠ proxy tma rows cols r.val → t.pc b = s.pc b) ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
        (∀ c ∈ ys, c = .agent (proxy tma rows cols r.val)) from
    go (5 - proxyCount tma rows cols s.history r) cs s run hdel rfl
  intro n
  induction n with
  | zero =>
    intro cs s _ hdel' h0
    exact ⟨[], s, .nil _, by omega, fun _ h => h, rfl, fun _ _ => rfl, hdel', fun _ h => by cases h⟩
  | succ n ih =>
    intro cs s r_cur hdel' hn
    have inv := inv_run fresh r_cur
    let px := proxy tma rows cols r.val
    have hscr_len : (script tma rows cols px).length = 7 := by rw [script_proxy]; simp [ranks]
    have hpos := inv.pos px
    have hpc_lt5 : proxyCount tma rows cols s.history r < 5 := by omega
    have hcur : ∃ pc, pc = proxyCount tma rows cols s.history r ∧ pc < 5 ∧
        (s.pc px = some (.ready pc) ∨
          ∃ e, (script tma rows cols px)[pc]? = some e ∧
            s.pc px = some (.waiting ⟨px, e, .noValue⟩ [] (fun _ => pc + 1))) := by
      cases hpc : s.pc px with
      | none =>
        rw [hpc] at hpos; unfold proxyCount at hpc_lt5; rw [hpos, hscr_len] at hpc_lt5; omega
      | some cur =>
        rw [hpc] at hpos
        cases cur with
        | ready pc =>
          have hlen : proxyCount tma rows cols s.history r = pc := by
            unfold proxyCount; rw [hpos.2, List.length_take_of_le hpos.1]
          exact ⟨pc, hlen.symm, by omega, Or.inl rfl⟩
        | waiting x xs k =>
          obtain ⟨pc, e, he_at, rfl, rfl, hk, hseen⟩ := hpos
          have hlt := (List.getElem?_eq_some_iff.mp he_at).1
          have hlen : proxyCount tma rows cols s.history r = pc := by
            unfold proxyCount; rw [hseen, List.length_take_of_le (Nat.le_of_lt hlt)]
          have hkeq : k = fun _ => pc + 1 := funext hk
          subst hkeq
          exact ⟨pc, hlen.symm, by omega, Or.inr ⟨e, he_at, rfl⟩⟩
    obtain ⟨pc, hpc_eq, hpc5, hcur'⟩ := hcur
    obtain ⟨ys1, mid, hrun1, hmid_pc, hmid_pend, hmid_other, hmid_del, hys1⟩ :=
      proxy_step_one fresh r_cur r (by omega) hdel' (fun h => by omega) hcur'
    have hmid_cnt : proxyCount tma rows cols mid.history r = pc + 1 := by
      have inv_m := inv_run fresh (run_append_dist r_cur hrun1)
      have hpm := inv_m.pos px; rw [hmid_pc] at hpm
      unfold proxyCount; rw [hpm.2, List.length_take_of_le hpm.1]
    have hkeep_q : ∀ q : Fin 4, 5 ≤ proxyCount tma rows cols s.history q → 5 ≤ proxyCount tma rows cols mid.history q := by
      intro q hq
      have hmono : ∀ {a b ys}, Run (launch tma rows cols w) a ys b →
          proxyCount tma rows cols a.history q ≤ proxyCount tma rows cols b.history q := by
        intro a b ys hr
        induction hr with
        | nil => exact Nat.le_refl _
        | cons st _ ih' =>
          refine Nat.le_trans ?_ ih'
          cases st with
          | segment => simp [proxyCount, agentEvents_append, agentEvents_segment]
          | fire _ _ grp => unfold proxyCount; rw [fireHistory grp, agentEvents_append, List.length_append]; omega
          | deliver => simp [proxyCount, agentEvents_append, agentEvents_delivered]
      exact Nat.le_trans hq (hmono hrun1)
    obtain ⟨ys2, t, hrun2, ht5, ht_keep, ht_pend, ht_other, ht_del, hys2⟩ :=
      ih (cs ++ ys1) mid (run_append_dist r_cur hrun1) hmid_del (by omega)
    exact ⟨ys1 ++ ys2, t, run_append_dist hrun1 hrun2, ht5, fun q hq => ht_keep q (hkeep_q q hq),
      ht_pend.trans hmid_pend, fun b hb => (ht_other b hb).trans (hmid_other b hb), ht_del,
      fun c hc => by rcases List.mem_append.mp hc with h | h; exact hys1 c h; exact hys2 c h⟩

private theorem proxy_finish_from_5 {tma rows cols w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s)
    (r : Fin 4) (hdel : ∀ q : Fin 4, delCount rows cols s.history q = 1)
    (hall5 : ∀ q : Fin 4, 5 ≤ proxyCount tma rows cols s.history q) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧
      t.pc (proxy tma rows cols r.val) = none ∧
      t.pending = s.pending ∧
      (∀ b, b ≠ proxy tma rows cols r.val → t.pc b = s.pc b) ∧
      (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
      (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols t.history q) ∧
      (∀ c ∈ ys, c = .agent (proxy tma rows cols r.val)) := by
  let l := launch tma rows cols w
  let px := proxy tma rows cols r.val
  have hscr_len : (script tma rows cols px).length = 7 := by rw [script_proxy]; simp [ranks]
  have hrend_of : ∀ {cs' s'} (r' : Run l (l.initial init) cs' s'),
      (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols s'.history q) →
      Counter.value l.initialCount s'.trace (.rendezvous 1) = 4 := by
    intro cs' s' r' h5
    have inv' := inv_run fresh r'
    rw [inv'.rendCntEq, if_pos (h5 0), if_pos (h5 1), if_pos (h5 2), if_pos (h5 3)]
  have hmono5 : ∀ {a b ys}, Run l a ys b →
      (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols a.history q) →
      ∀ q : Fin 4, 5 ≤ proxyCount tma rows cols b.history q := by
    intro a b ys hr ha q
    have hle : proxyCount tma rows cols a.history q ≤ proxyCount tma rows cols b.history q := by
      clear ha
      induction hr with
      | nil => exact Nat.le_refl _
      | cons st _ ih' =>
        refine Nat.le_trans ?_ ih'
        cases st with
        | segment => simp [proxyCount, agentEvents_append, agentEvents_segment]
        | fire _ _ grp => unfold proxyCount; rw [fireHistory grp, agentEvents_append, List.length_append]; omega
        | deliver => simp [proxyCount, agentEvents_append, agentEvents_delivered]
    exact Nat.le_trans (ha q) hle
  -- From any state with pc = some (.ready 7), one idle segment reaches `none`
  have finish_at_7 : ∀ {cs' s'} (r' : Run l (l.initial init) cs' s'),
      s'.pc px = some (.ready 7) →
      (∀ q : Fin 4, delCount rows cols s'.history q = 1) →
      (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols s'.history q) →
      ∃ ys t, Run l s' ys t ∧ t.pc px = none ∧ t.pending = s'.pending ∧
        (∀ b, b ≠ px → t.pc b = s'.pc b) ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
        (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols t.history q) ∧
        (∀ c ∈ ys, c = .agent px) := by
    intro cs' s' _ h7 hdel' h5'
    have hs1 := step_idle_seg h7 (proxy_segment_idle tma rows cols w r 7)
    have hnone : (l.program px).next 7 s'.mem = .finish := by
      simp [l, launch, List.getElem?_eq_none (by omega : (script tma rows cols px).length ≤ 7)]
    refine ⟨[.agent px], _, run_step_one hs1, by dsimp only; rw [Function.update_self, hnone]; rfl, rfl,
      fun b hb => Function.update_of_ne hb _ _,
      fun q => by rw [delCount_append, delCount_segment, Nat.add_zero]; exact hdel' q,
      hmono5 (run_step_one hs1) h5', fun c hc => by simp at hc; exact hc⟩
  -- From ready/waiting at pc = 6, step to 7 then finish
  have finish_at_6 : ∀ {cs' s'} (r' : Run l (l.initial init) cs' s'),
      (s'.pc px = some (.ready 6) ∨
        ∃ e, (script tma rows cols px)[6]? = some e ∧
          s'.pc px = some (.waiting ⟨px, e, .noValue⟩ [] (fun _ => 7))) →
      (∀ q : Fin 4, delCount rows cols s'.history q = 1) →
      (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols s'.history q) →
      ∃ ys t, Run l s' ys t ∧ t.pc px = none ∧ t.pending = s'.pending ∧
        (∀ b, b ≠ px → t.pc b = s'.pc b) ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
        (∀ q : Fin 4, 5 ≤ proxyCount tma rows cols t.history q) ∧
        (∀ c ∈ ys, c = .agent px) := by
    intro cs' s' r' h6 hdel' h5'
    obtain ⟨ys1, mid, hrun1, h7, hpend1, hother1, hdel1, hch1⟩ :=
      proxy_step_one fresh r' r (by omega) hdel' (fun h => by omega) h6
    have h5m := hmono5 hrun1 h5'
    obtain ⟨ys2, t, hrun2, hnone, hpend2, hother2, hdel2, h5t, hch2⟩ :=
      finish_at_7 (run_append_dist r' hrun1) h7 hdel1 h5m
    exact ⟨ys1 ++ ys2, t, run_append_dist hrun1 hrun2, hnone, hpend2.trans hpend1,
      fun b hb => (hother2 b hb).trans (hother1 b hb), hdel2, h5t,
      fun c hc => by rcases List.mem_append.mp hc with h | h; exact hch1 c h; exact hch2 c h⟩
  have inv := inv_run fresh run
  have hpos := inv.pos px
  cases hpc : s.pc px with
  | none => exact ⟨[], s, .nil _, hpc, rfl, fun _ _ => rfl, hdel, hall5, fun _ h => by cases h⟩
  | some cur =>
    rw [hpc] at hpos
    cases cur with
    | ready pc =>
      have hpc_ge5 : 5 ≤ pc := by
        have hlen := congrArg List.length hpos.2
        rw [List.length_take_of_le hpos.1] at hlen
        have h5r := hall5 r; unfold proxyCount at h5r
        change 5 ≤ (agentEvents px s.history).length at h5r; omega
      have hpc_le7 : pc ≤ 7 := by have := hpos.1; rw [hscr_len] at this; exact this
      have hpc_cases : pc = 5 ∨ pc = 6 ∨ pc = 7 := by omega
      rcases hpc_cases with rfl | rfl | rfl
      · obtain ⟨ys1, mid, hrun1, h6, hpend1, hother1, hdel1, hch1⟩ :=
          proxy_step_one fresh run r (by omega) hdel (fun _ => hrend_of run hall5) (Or.inl hpc)
        have h5m := hmono5 hrun1 hall5
        obtain ⟨ys2, t, hrun2, hnone, hpend2, hother2, hdel2, h5t, hch2⟩ :=
          finish_at_6 (run_append_dist run hrun1) (Or.inl h6) hdel1 h5m
        exact ⟨ys1 ++ ys2, t, run_append_dist hrun1 hrun2, hnone, hpend2.trans hpend1,
          fun b hb => (hother2 b hb).trans (hother1 b hb), hdel2, h5t,
          fun c hc => by rcases List.mem_append.mp hc with h | h; exact hch1 c h; exact hch2 c h⟩
      · exact finish_at_6 run (Or.inl hpc) hdel hall5
      · exact finish_at_7 run hpc hdel hall5
    | waiting x xs k =>
      obtain ⟨pc, e, he_at, rfl, rfl, hk, hseen⟩ := hpos
      have hlt := (List.getElem?_eq_some_iff.mp he_at).1
      have hpc_ge5 : 5 ≤ pc := by
        have hlen := congrArg List.length hseen
        rw [List.length_take_of_le (Nat.le_of_lt hlt)] at hlen
        have h5r := hall5 r; unfold proxyCount at h5r
        change 5 ≤ (agentEvents px s.history).length at h5r; omega
      have hpc_lt7 : pc < 7 := by rw [hscr_len] at hlt; exact hlt
      have hkeq : k = fun _ => pc + 1 := funext hk; subst hkeq
      have hpc_cases : pc = 5 ∨ pc = 6 := by omega
      rcases hpc_cases with rfl | rfl
      · obtain ⟨ys1, mid, hrun1, h6, hpend1, hother1, hdel1, hch1⟩ :=
          proxy_step_one fresh run r (by omega) hdel (fun _ => hrend_of run hall5) (Or.inr ⟨e, he_at, hpc⟩)
        have h5m := hmono5 hrun1 hall5
        obtain ⟨ys2, t, hrun2, hnone, hpend2, hother2, hdel2, h5t, hch2⟩ :=
          finish_at_6 (run_append_dist run hrun1) (Or.inl h6) hdel1 h5m
        exact ⟨ys1 ++ ys2, t, run_append_dist hrun1 hrun2, hnone, hpend2.trans hpend1,
          fun b hb => (hother2 b hb).trans (hother1 b hb), hdel2, h5t,
          fun c hc => by rcases List.mem_append.mp hc with h | h; exact hch1 c h; exact hch2 c h⟩
      · exact finish_at_6 run (Or.inr ⟨e, he_at, hpc⟩) hdel hall5

/-- Phases 1–4 from any reachable prefix: all 4 K12 senders issue, all 4 deliveries complete
(`pending = []`), and all 4 §5.9 barrier proxies finish (releasing all 4 stream markers),
without stepping any reader CTA past its initial pre-acquire state. -/
private theorem advance_phases_1_to_4 {tma rows cols w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧
      t.pending = [] ∧
      (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
      (∀ q : Fin 4, t.pc (proxy tma rows cols q.val) = none) ∧
      (∀ q : Fin 4, (t.mem.cell (marker q)).readAs .nat = some 1) ∧
      (∀ q : Fin 4, s.pc (Shard.sender q) = some (.ready 0) → t.pc (Shard.sender q) = some (.ready 1)) ∧
      (∀ b, (∀ q : Fin 4, b ≠ Shard.sender q ∧ b ≠ proxy tma rows cols q.val) → t.pc b = s.pc b) ∧
      (∀ c ∈ ys, (∃ q : Fin 4, c = .agent (Shard.sender q) ∨ c = .agent (proxy tma rows cols q.val)) ∨
        ∃ tk, c = .delivery tk) := by
  -- Phase 1: all 4 senders issue K12
  obtain ⟨y0, s0, hr0, hk0, _, hs0_1, hpc0, hch0⟩ := sender_step_issue fresh run 0
  have r0 := run_append_dist run hr0
  obtain ⟨y1, s1, hr1, hk1, hkp1, hs1_1, hpc1, hch1⟩ := sender_step_issue fresh r0 1
  have r1 := run_append_dist r0 hr1
  obtain ⟨y2, s2, hr2, hk2, hkp2, hs2_1, hpc2, hch2⟩ := sender_step_issue fresh r1 2
  have r2 := run_append_dist r1 hr2
  obtain ⟨y3, s3, hr3, hk3, hkp3, hs3_1, hpc3, hch3⟩ := sender_step_issue fresh r2 3
  have r3 := run_append_dist r2 hr3
  have hall_ki : ∀ q : Fin 4, k12Issued s3.history q := fun q => by
    fin_cases q
    · exact hkp3 0 (hkp2 0 (hkp1 0 hk0))
    · exact hkp3 1 (hkp2 1 hk1)
    · exact hkp3 2 hk2
    · exact hk3
  have hs3_senders : ∀ q : Fin 4, s.pc (Shard.sender q) = some (.ready 0) → s3.pc (Shard.sender q) = some (.ready 1) := by
    intro q hq
    fin_cases q
    · rw [hpc3 _ (fun h => by cases sender_inj h), hpc2 _ (fun h => by cases sender_inj h),
          hpc1 _ (fun h => by cases sender_inj h)]
      exact hs0_1 hq
    · rw [hpc3 _ (fun h => by cases sender_inj h), hpc2 _ (fun h => by cases sender_inj h)]
      exact hs1_1 (by rw [hpc0 _ (fun h => by cases sender_inj h)]; exact hq)
    · rw [hpc3 _ (fun h => by cases sender_inj h)]
      exact hs2_1 (by rw [hpc1 _ (fun h => by cases sender_inj h), hpc0 _ (fun h => by cases sender_inj h)]; exact hq)
    · exact hs3_1 (by rw [hpc2 _ (fun h => by cases sender_inj h), hpc1 _ (fun h => by cases sender_inj h),
        hpc0 _ (fun h => by cases sender_inj h)]; exact hq)
  -- Phase 2: drain all pending deliveries
  obtain ⟨yd, sd, hrd, hdpend, hdpc, hdev, hchd⟩ := drain_pending_run fresh r3
  have rd := run_append_dist r3 hrd
  have inv_d := inv_run fresh rd
  have hdel_d : ∀ q : Fin 4, delCount rows cols sd.history q = 1 := fun q => by
    have hb := inv_d.balance q
    have hp0 : pendingOf rows cols sd q = 0 := by simp [pendingOf, hdpend]
    have hki : k12Issued sd.history q := by unfold k12Issued; rw [hdev]; exact hall_ki q
    rw [hp0, if_pos hki] at hb; omega
  -- Phase 3: all 4 proxies advance to pc ≥ 5 (arrived)
  obtain ⟨p0, u0, hru0, ha0, _, up0_p, up0, udel0, hcpu0⟩ := proxy_advance_to_5 fresh rd 0 hdel_d
  have ru0 := run_append_dist rd hru0
  obtain ⟨p1, u1, hru1, ha1, hak1, up1_p, up1, udel1, hcpu1⟩ := proxy_advance_to_5 fresh ru0 1 udel0
  have ru1 := run_append_dist ru0 hru1
  obtain ⟨p2, u2, hru2, ha2, hak2, up2_p, up2, udel2, hcpu2⟩ := proxy_advance_to_5 fresh ru1 2 udel1
  have ru2 := run_append_dist ru1 hru2
  obtain ⟨p3, u3, hru3, ha3, hak3, up3_p, up3, udel3, hcpu3⟩ := proxy_advance_to_5 fresh ru2 3 udel2
  have ru3 := run_append_dist ru2 hru3
  have hall5 : ∀ q : Fin 4, 5 ≤ proxyCount tma rows cols u3.history q := fun q => by
    fin_cases q
    · exact hak3 0 (hak2 0 (hak1 0 ha0))
    · exact hak3 1 (hak2 1 ha1)
    · exact hak3 2 ha2
    · exact ha3
  have hu3_pend : u3.pending = [] := by rw [up3_p, up2_p, up1_p, up0_p, hdpend]
  -- Phase 4: all 4 proxies finish (waitAll, release, final idle)
  obtain ⟨f0, v0, hrv0, hv0, vpend0, vpc0, vdel0, v5_0, hcpv0⟩ := proxy_finish_from_5 fresh ru3 0 udel3 hall5
  have rv0 := run_append_dist ru3 hrv0
  obtain ⟨f1, v1, hrv1, hv1, vpend1, vpc1, vdel1, v5_1, hcpv1⟩ := proxy_finish_from_5 fresh rv0 1 vdel0 v5_0
  have rv1 := run_append_dist rv0 hrv1
  obtain ⟨f2, v2, hrv2, hv2, vpend2, vpc2, vdel2, v5_2, hcpv2⟩ := proxy_finish_from_5 fresh rv1 2 vdel1 v5_1
  have rv2 := run_append_dist rv1 hrv2
  obtain ⟨f3, v3, hrv3, hv3, vpend3, vpc3, vdel3, _, hcpv3⟩ := proxy_finish_from_5 fresh rv2 3 vdel2 v5_2
  have rv3 := run_append_dist rv2 hrv3
  have inv_v3 := inv_run fresh rv3
  have hpx_none : ∀ q : Fin 4, v3.pc (proxy tma rows cols q.val) = none := fun q => by
    fin_cases q
    · rw [vpc3 _ (fun h => by cases proxy_inj h), vpc2 _ (fun h => by cases proxy_inj h),
          vpc1 _ (fun h => by cases proxy_inj h)]; exact hv0
    · rw [vpc3 _ (fun h => by cases proxy_inj h), vpc2 _ (fun h => by cases proxy_inj h)]; exact hv1
    · rw [vpc3 _ (fun h => by cases proxy_inj h)]; exact hv2
    · exact hv3
  have hmarkers : ∀ q : Fin 4, (v3.mem.cell (marker q)).readAs .nat = some 1 := fun q => by
    have hpos_q := inv_v3.pos (proxy tma rows cols q.val)
    rw [hpx_none q] at hpos_q
    have h7 : 7 ≤ proxyCount tma rows cols v3.history q := by
      unfold proxyCount; rw [hpos_q, script_proxy]; simp [ranks]
    simpa [if_pos h7] using inv_v3.memMarker q
  have hrun_all : Run (launch tma rows cols w) s
      (y0 ++ y1 ++ y2 ++ y3 ++ yd ++ p0 ++ p1 ++ p2 ++ p3 ++ f0 ++ f1 ++ f2 ++ f3) v3 :=
    run_append_dist (run_append_dist (run_append_dist (run_append_dist (run_append_dist
      (run_append_dist (run_append_dist (run_append_dist (run_append_dist (run_append_dist
        (run_append_dist (run_append_dist hr0 hr1) hr2) hr3) hrd) hru0) hru1) hru2) hru3) hrv0) hrv1) hrv2) hrv3
  refine ⟨_, v3, hrun_all, by rw [vpend3, vpend2, vpend1, vpend0, hu3_pend], vdel3, hpx_none, hmarkers, ?_, ?_, ?_⟩
  · intro q hq
    rw [vpc3 _ (proxy_ne_sender tma rows cols 3 q).symm,
        vpc2 _ (proxy_ne_sender tma rows cols 2 q).symm,
        vpc1 _ (proxy_ne_sender tma rows cols 1 q).symm,
        vpc0 _ (proxy_ne_sender tma rows cols 0 q).symm,
        up3 _ (proxy_ne_sender tma rows cols 3 q).symm,
        up2 _ (proxy_ne_sender tma rows cols 2 q).symm,
        up1 _ (proxy_ne_sender tma rows cols 1 q).symm,
        up0 _ (proxy_ne_sender tma rows cols 0 q).symm,
        hdpc]
    exact hs3_senders q hq
  · intro b hb
    rw [vpc3 b (hb 3).2, vpc2 b (hb 2).2, vpc1 b (hb 1).2, vpc0 b (hb 0).2,
        up3 b (hb 3).2, up2 b (hb 2).2, up1 b (hb 1).2, up0 b (hb 0).2,
        hdpc, hpc3 b (hb 3).1, hpc2 b (hb 2).1, hpc1 b (hb 1).1, hpc0 b (hb 0).1]
  · intro c hc
    simp only [List.mem_append] at hc
    rcases hc with (((((((((((h | h) | h) | h) | h) | h) | h) | h) | h) | h) | h) | h) | h
    · exact Or.inl ⟨0, Or.inl (hch0 c h)⟩
    · exact Or.inl ⟨1, Or.inl (hch1 c h)⟩
    · exact Or.inl ⟨2, Or.inl (hch2 c h)⟩
    · exact Or.inl ⟨3, Or.inl (hch3 c h)⟩
    · exact Or.inr (hchd c h)
    · exact Or.inl ⟨0, Or.inr (hcpu0 c h)⟩
    · exact Or.inl ⟨1, Or.inr (hcpu1 c h)⟩
    · exact Or.inl ⟨2, Or.inr (hcpu2 c h)⟩
    · exact Or.inl ⟨3, Or.inr (hcpu3 c h)⟩
    · exact Or.inl ⟨0, Or.inr (hcpv0 c h)⟩
    · exact Or.inl ⟨1, Or.inr (hcpv1 c h)⟩
    · exact Or.inl ⟨2, Or.inr (hcpv2 c h)⟩
    · exact Or.inl ⟨3, Or.inr (hcpv3 c h)⟩

/-- Public phase-4 reachability lemma: from `ValidInit`, `WholeGrid.launch` reaches a post-barrier
state `s4` (using ONLY sender K12-initiate steps, deliveries, and proxy steps, NEVER running any
reader's `acquire` or final `ShardReaders.segment`) where `pending = []`, all 4 deliveries are
complete, all 4 proxies have finished, all 4 stream markers equal `1`, `p2p` holds both slices,
and every reader CTA `pid < numReaders` is still at its pre-acquire `pc`. -/
theorem phase_four_ready {tma rows cols w init srcWords ownWords}
    (valid : ValidInit rows cols init srcWords ownWords) :
    ∃ ys s4,
      Run (launch tma rows cols w) ((launch tma rows cols w).initial init) ys s4 ∧
      s4.pending = [] ∧
      (∀ q : Fin 4, (s4.mem.cell (marker q)).readAs .nat = some 1) ∧
      (∀ (q : Fin 4) (j : Fin (rows * cols)),
        readBF16 (s4.mem.cell (Shard.dest (peer q) (rows * cols) j)) = some (srcWords (peer q) j)) ∧
      (∀ (q : Fin 4) (j : Fin (rows * cols)),
        readBF16 (s4.mem.cell (slot q (node q) (rows * cols) j)) = some (ownWords q j)) ∧
      (∀ (q : Fin 4) (pid : Nat), pid < numReaders tma rows cols →
        s4.pc (ShardReaders.actor q pid) = some (.ready (if pid = 0 then 1 else 0))) ∧
      (∀ c ∈ ys, (∃ q : Fin 4, c = .agent (Shard.sender q) ∨ c = .agent (proxy tma rows cols q.val)) ∨
        ∃ tk, c = .delivery tk) := by
  let l := launch tma rows cols w
  obtain ⟨ys, s4, hrun, hpend, hdel, _, hmark, hsend1, hpc_other, hch⟩ :=
    advance_phases_1_to_4 valid.fresh (Run.nil (l.initial init))
  have inv4 := inv_run valid.fresh hrun
  refine ⟨ys, s4, hrun, hpend, hmark, ?_, ?_, ?_, hch⟩
  · intro q j; rw [inv4.memDst (peer q) j, if_pos (hdel (peer q))]; exact valid.srcAt (peer q) j
  · intro q j; rw [inv4.memOwn q j]; exact valid.ownAt q j
  · intro q pid hpid
    by_cases hz : pid = 0
    · subst hz
      simp only [↓reduceIte]
      exact hsend1 q (by simp [Launch.initial, l, launch, isActive_sender])
    · simp only [hz, ↓reduceIte]
      have hne_s : ∀ q' : Fin 4, ShardReaders.actor q pid ≠ Shard.sender q' := fun q' eq => by
        have hp := congrArg (fun a => a.cta?.map (·.pid)) eq
        simp [ShardReaders.actor, Shard.sender, Agent.cta?] at hp; exact hz hp
      have hne_p : ∀ q' : Fin 4, ShardReaders.actor q pid ≠ proxy tma rows cols q'.val :=
        fun q' eq => proxy_ne_reader tma rows cols q' q hpid eq.symm
      rw [hpc_other _ (fun q' => ⟨hne_s q', hne_p q'⟩)]
      simp [Launch.initial, l, launch, isActive_reader tma rows cols q hpid]

/-- Phase 5 (one reader CTA): once `pending = []`, all 4 deliveries are done, and `marker r = 1`,
any reader CTA `pid < numReaders tma rows cols` on rank `r` completes to `pc = none`, leaving all
other agents' `pc`, `pending = []`, `delCount`, and `marker` unchanged. -/
private theorem reader_step_finish {tma rows cols w init srcWords ownWords cs s}
    (valid : ValidInit rows cols init srcWords ownWords)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s)
    (r : Fin 4) {pid : Nat} (hpid : pid < numReaders tma rows cols)
    (hpend : s.pending = [])
    (hdel : ∀ q : Fin 4, delCount rows cols s.history q = 1)
    (hmark : ∀ q : Fin 4, (s.mem.cell (marker q)).readAs .nat = some 1) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧
      t.pc (ShardReaders.actor r pid) = none ∧
      t.pending = [] ∧
      (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
      (∀ q : Fin 4, (t.mem.cell (marker q)).readAs .nat = some 1) ∧
      (∀ b, b ≠ ShardReaders.actor r pid → t.pc b = s.pc b) := by
  let l := launch tma rows cols w
  let a := ShardReaders.actor r pid
  let len := (script tma rows cols a).length
  have hlen_val : len = if pid = 0 then 2 else 1 := reader_script_len tma rows cols r hpid
  -- Final reader segment step from `pc = some (.ready len)`
  have finish_final : ∀ {cs' s'} (r' : Run l (l.initial init) cs' s'),
      s'.pc a = some (.ready len) → s'.pending = [] →
      (∀ q : Fin 4, delCount rows cols s'.history q = 1) →
      (∀ q : Fin 4, (s'.mem.cell (marker q)).readAs .nat = some 1) →
      ∃ ys t, Run l s' ys t ∧ t.pc a = none ∧ t.pending = [] ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
        (∀ q : Fin 4, (t.mem.cell (marker q)).readAs .nat = some 1) ∧
        (∀ b, b ≠ a → t.pc b = s'.pc b) := by
    intro cs' s' r' hpc_len hp' hdel' hmark'
    have inv' := inv_run valid.fresh r'
    have hsrc : ∀ j : Fin (rows * cols),
        readBF16 (s'.mem.cell (Shard.dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j) := by
      intro j; rw [inv'.memDst (peer r) j, if_pos (hdel' (peer r))]; exact valid.srcAt (peer r) j
    have hown : ∀ j : Fin (rows * cols),
        readBF16 (s'.mem.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j) := by
      intro j; rw [inv'.memOwn r j]; exact valid.ownAt r j
    obtain ⟨val, hval, _⟩ := readerValues_of_slices hpid r s'.mem srcWords ownWords hsrc hown
    have hst : step l s' (.agent a)
        { s' with
          mem := paintState s'.mem (ShardReaders.writes tma r rows cols pid) val
          history := s'.history ++ [readerOcc tma rows cols pid r]
          pc := Function.update s'.pc a ((l.program a).next len s'.mem).cursor } :=
      @step.segment Nat l s' a len (ShardReaders.segment tma r rows cols pid)
        (paintState s'.mem (ShardReaders.writes tma r rows cols pid) val)
        hpc_len (actor_segment_eq tma rows cols w r hpid).symm rfl
        (fun p hp => ⟨by
            rcases hp with hr | hw
            · simp [AccessibleAt, Accessible, hr.1, a, ShardReaders.actor, Agent.rankOf]
            · obtain ⟨_, _, rfl⟩ := hw
              simp [AccessibleAt, Accessible, output, a, ShardReaders.actor, Agent.rankOf],
          not_inFlight_of_pending_nil r' hp' p⟩)
        (by rw [segment_run_eq, hval]; rfl)
    have hnone : (l.program a).next len s'.mem = .finish := by
      simp [l, launch, List.getElem?_eq_none (Nat.le_refl len)]
    refine ⟨[.agent a], _, run_step_one hst, by dsimp only; rw [Function.update_self, hnone]; rfl, hp',
      fun q => by unfold readerOcc; rw [delCount_append, delCount_segment, Nat.add_zero]; exact hdel' q,
      fun q => by
        change ((paintState s'.mem (ShardReaders.writes tma r rows cols pid) val).cell (marker q)).readAs .nat = _
        simp [paintState, writes_ne_marker tma r q rows cols pid, hmark' q],
      fun b hb => Function.update_of_ne hb _ _⟩
  -- Fire `acquire` from waiting at `pc_acq = if pid = 0 then 1 else 0`, then `finish_final`
  let pc_acq := if pid = 0 then 1 else 0
  have hpc_acq_succ : pc_acq + 1 = len := by dsimp only [pc_acq]; rw [hlen_val]; split_ifs <;> rfl
  have finish_waiting_acq : ∀ {cs' s'} (r' : Run l (l.initial init) cs' s'),
      s'.pc a = some (.waiting (acquire tma rows cols r pid) [] (fun _ => len)) →
      s'.pending = [] →
      (∀ q : Fin 4, delCount rows cols s'.history q = 1) →
      (∀ q : Fin 4, (s'.mem.cell (marker q)).readAs .nat = some 1) →
      ∃ ys t, Run l s' ys t ∧ t.pc a = none ∧ t.pending = [] ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
        (∀ q : Fin 4, (t.mem.cell (marker q)).readAs .nat = some 1) ∧
        (∀ b, b ≠ a → t.pc b = s'.pc b) := by
    intro cs' s' r' hwait hp' hdel' hmark'
    have hown_em : ∀ y ∈ [acquire tma rows cols r pid], y.actor.within a := by
      intro y hy; rw [List.mem_singleton] at hy; subst hy; exact Tests.FetchAddObservation.own a
    have hst : step l s' (.agent a)
        { mem := s'.mem
          history := s'.history ++ [.issued a (acquire tma rows cols r pid)]
          pending := s'.pending
          pc := Function.update s'.pc a (some (.ready len)) } :=
      @step.fire Nat l s' a (acquire tma rows cols r pid) [] (fun _ => len) _ [some (.of .nat 1)] hwait hown_em
        (.cons (fun kind p mode h => by
            simp [acquire, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
          (fun kind p mode h => not_inFlight_of_pending_nil r' hp' p)
          (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hc, _⟩ | ⟨⟨_, _, hc⟩, _⟩) <;>
                simp [acquire, book, CurrentStreamOrder.Bookkeeping.acquire] at hc)
          (.wait a (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 (hmark' r) (Nat.le_refl 1)) (.nil _))
    have hdel1 : ∀ q, delCount rows cols (s'.history ++ [.issued a (acquire tma rows cols r pid)]) q = 1 :=
      fun q => by
        rw [delCount_append, delCount_issued rows cols a _ q
          (fun _ h => by simp [acquire, book, CurrentStreamOrder.Bookkeeping.acquire] at h), Nat.add_zero]
        exact hdel' q
    obtain ⟨ys2, t, hrun2, ht_none, ht_pend, ht_del, ht_mark, ht_other⟩ :=
      finish_final (run_append_dist r' (run_step_one hst)) (by simp [Function.update_self]) hp' hdel1 hmark'
    exact ⟨.agent a :: ys2, t, .cons hst hrun2, ht_none, ht_pend, ht_del, ht_mark,
      fun b hb => (ht_other b hb).trans (Function.update_of_ne hb _ _)⟩
  -- Ready at `pc_acq`, idle segment → waiting acquire → finish
  have finish_ready_acq : ∀ {cs' s'} (r' : Run l (l.initial init) cs' s'),
      s'.pc a = some (.ready pc_acq) →
      s'.pending = [] →
      (∀ q : Fin 4, delCount rows cols s'.history q = 1) →
      (∀ q : Fin 4, (s'.mem.cell (marker q)).readAs .nat = some 1) →
      ∃ ys t, Run l s' ys t ∧ t.pc a = none ∧ t.pending = [] ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
        (∀ q : Fin 4, (t.mem.cell (marker q)).readAs .nat = some 1) ∧
        (∀ b, b ≠ a → t.pc b = s'.pc b) := by
    intro cs' s' r' hready hp' hdel' hmark'
    have hidle : (l.program a).segment pc_acq = idle a := by
      simp only [l, launch, a, ShardReaders.actor, r.isLt, hpid, ↓reduceDIte, true_and]
      have hne : pc_acq ≠ len := by dsimp only [pc_acq]; rw [hlen_val]; split_ifs <;> omega
      exact if_neg hne
    have hs1 := step_idle_seg hready hidle
    have hwait1 : ({ s' with
        history := s'.history ++ [.segment a ∅ ∅]
        pc := Function.update s'.pc a ((l.program a).next pc_acq s'.mem).cursor } : Config Nat).pc a =
        some (.waiting (acquire tma rows cols r pid) [] (fun _ => len)) := by
      have hat := reader_acquire_at tma rows cols r hpid
      dsimp only [l, launch]
      rw [Function.update_self, hat, Next.cursor, hpc_acq_succ]
      rfl
    have hdel1 : ∀ q, delCount rows cols (s'.history ++ [.segment a ∅ ∅]) q = 1 :=
      fun q => by rw [delCount_append, delCount_segment, Nat.add_zero]; exact hdel' q
    obtain ⟨ys2, t, hrun2, ht_none, ht_pend, ht_del, ht_mark, ht_other⟩ :=
      finish_waiting_acq (run_append_dist r' (run_step_one hs1)) hwait1 hp' hdel1 hmark'
    exact ⟨.agent a :: ys2, t, .cons hs1 hrun2, ht_none, ht_pend, ht_del, ht_mark,
      fun b hb => (ht_other b hb).trans (Function.update_of_ne hb _ _)⟩
  -- Inspect current `s.pc a`
  have inv := inv_run valid.fresh run
  have hpos := inv.pos a
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, hpc, hpend, hdel, hmark, fun _ _ => rfl⟩
  | some cur =>
    rw [hpc] at hpos
    have hki_if_0 : pid = 0 → k12Issued s.history r := by
      intro hz; subst hz
      have hb := inv.balance r
      have hp0 : pendingOf rows cols s r = 0 := by simp [pendingOf, hpend]
      rw [hp0, hdel r] at hb
      by_cases hk : k12Issued s.history r
      · exact hk
      · rw [if_neg hk] at hb; omega
    cases cur with
    | ready pc =>
      have hpc_ge : pc_acq ≤ pc := by
        by_cases hz : pid = 0
        · subst hz
          have hki := hki_if_0 rfl
          unfold k12Issued at hki
          have hlen_t := congrArg List.length hpos.2
          rw [List.length_take_of_le hpos.1] at hlen_t
          change (agentEvents (Shard.sender r) s.history).length = pc at hlen_t
          change 1 ≤ pc; omega
        · simp [pc_acq, hz]
      have hpc_le : pc ≤ len := hpos.1
      have hpc_cases : pc = pc_acq ∨ pc = len := by omega
      rcases hpc_cases with rfl | rfl
      · exact finish_ready_acq run hpc hpend hdel hmark
      · exact finish_final run hpc hpend hdel hmark
    | waiting x xs k =>
      obtain ⟨pc, e, he_at, rfl, rfl, hk, hseen⟩ := hpos
      have hlt := (List.getElem?_eq_some_iff.mp he_at).1
      have hpc_ge : pc_acq ≤ pc := by
        by_cases hz : pid = 0
        · subst hz
          have hki := hki_if_0 rfl
          unfold k12Issued at hki
          have hlen_t := congrArg List.length hseen
          rw [List.length_take_of_le (Nat.le_of_lt hlt)] at hlen_t
          change (agentEvents (Shard.sender r) s.history).length = pc at hlen_t
          change 1 ≤ pc; omega
        · simp [pc_acq, hz]
      have hpc_eq : pc = pc_acq := by omega
      subst hpc_eq
      have he_eq : e = (book tma rows cols r).acquire := by
        rw [reader_acquire_at tma rows cols r hpid] at he_at
        exact (Option.some.inj he_at).symm
      subst he_eq
      have hk_eq : k = fun _ => len := funext (fun vs => (hk vs).trans hpc_acq_succ)
      subst hk_eq
      exact finish_waiting_acq run hpc hpend hdel hmark

private theorem all_readers_on_rank_finish {tma rows cols w init srcWords ownWords}
    (valid : ValidInit rows cols init srcWords ownWords) (r : Fin 4) :
    ∀ (k : Nat), k ≤ numReaders tma rows cols →
    ∀ {cs s}, Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s →
      s.pending = [] →
      (∀ q : Fin 4, delCount rows cols s.history q = 1) →
      (∀ q : Fin 4, (s.mem.cell (marker q)).readAs .nat = some 1) →
      ∃ ys t, Run (launch tma rows cols w) s ys t ∧
        (∀ pid < k, t.pc (ShardReaders.actor r pid) = none) ∧
        t.pending = [] ∧
        (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
        (∀ q : Fin 4, (t.mem.cell (marker q)).readAs .nat = some 1) ∧
        (∀ b, (∀ pid < k, b ≠ ShardReaders.actor r pid) → t.pc b = s.pc b) := by
  intro k
  induction k with
  | zero =>
    intro _ cs s _ hpend hdel hmark
    exact ⟨[], s, .nil _, fun _ h => by omega, hpend, hdel, hmark, fun _ _ => rfl⟩
  | succ k ih =>
    intro hle cs s run hpend hdel hmark
    obtain ⟨ys1, mid, hrun1, hmid_k, hmid_pend, hmid_del, hmid_mark, hmid_other⟩ :=
      ih (Nat.le_of_succ_le hle) run hpend hdel hmark
    obtain ⟨ys2, t, hrun2, ht_k, ht_pend, ht_del, ht_mark, ht_other⟩ :=
      reader_step_finish valid (run_append_dist run hrun1) r hle hmid_pend hmid_del hmid_mark
    refine ⟨ys1 ++ ys2, t, run_append_dist hrun1 hrun2, fun pid hpid => ?_, ht_pend, ht_del, ht_mark,
      fun b hb => (ht_other b (hb k (Nat.lt_succ_self k))).trans
        (hmid_other b (fun pid hpid => hb pid (Nat.lt_succ_of_lt hpid)))⟩
    by_cases hpk : pid = k
    · subst hpk; exact ht_k
    · have hlt : pid < k := by omega
      rw [ht_other _ (fun eq => hpk (actor_inj eq).2)]
      exact hmid_k pid hlt

private theorem sender_finish_when_no_readers {tma rows cols w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols w) ((launch tma rows cols w).initial init) cs s)
    (hzero : numReaders tma rows cols = 0)
    (hpend : s.pending = [])
    (hdel : ∀ q : Fin 4, delCount rows cols s.history q = 1)
    (r : Fin 4) :
    ∃ ys t, Run (launch tma rows cols w) s ys t ∧
      t.pc (Shard.sender r) = none ∧
      t.pending = [] ∧
      (∀ q : Fin 4, delCount rows cols t.history q = 1) ∧
      (∀ b, b ≠ Shard.sender r → t.pc b = s.pc b) := by
  let l := launch tma rows cols w
  have inv := inv_run fresh run
  have hpos := inv.pos (Shard.sender r)
  have hki : k12Issued s.history r := by
    have hb := inv.balance r
    have hp0 : pendingOf rows cols s r = 0 := by simp [pendingOf, hpend]
    rw [hp0, hdel r] at hb
    by_cases hk : k12Issued s.history r
    · exact hk
    · rw [if_neg hk] at hb; omega
  have hscr : script tma rows cols (Shard.sender r) = [.initiate (Shard.packet r (rows * cols))] :=
    script_sender_zero tma rows cols hzero r
  cases hpc : s.pc (Shard.sender r) with
  | none => exact ⟨[], s, .nil _, hpc, hpend, hdel, fun _ _ => rfl⟩
  | some cur =>
    rw [hpc] at hpos
    cases cur with
    | ready pc =>
      have hpc1 : pc = 1 := by
        have h1 := hpos.1; rw [hscr] at h1
        have hlen := congrArg List.length hpos.2
        rw [List.length_take_of_le hpos.1] at hlen
        unfold k12Issued at hki; simp at h1; omega
      subst hpc1
      have hidle : (l.program (Shard.sender r)).segment 1 = idle (Shard.sender r) := by
        simp [l, launch, Shard.sender, hzero]
      have hs1 := step_idle_seg hpc hidle
      have hnone : (l.program (Shard.sender r)).next 1 s.mem = .finish := by
        simp [l, launch, hscr]
      exact ⟨[.agent (Shard.sender r)], _, run_step_one hs1, by dsimp only; rw [Function.update_self, hnone]; rfl,
        hpend, fun q => by rw [delCount_append, delCount_segment, Nat.add_zero]; exact hdel q,
        fun b hb => Function.update_of_ne hb _ _⟩
    | waiting x xs k =>
      obtain ⟨pc, e, he_at, _, _, _, hseen⟩ := hpos
      have hlt := (List.getElem?_eq_some_iff.mp he_at).1
      rw [hscr] at hlt; simp at hlt
      have hlen := congrArg List.length hseen
      rw [List.length_take_of_le (Nat.le_of_lt (by rw [hscr]; simp; omega))] at hlen
      unfold k12Issued at hki; omega

/-- Deadlock freedom (`CanCompleteFromEveryPrefix`) for the whole-grid launch across arbitrary
`tma`, `rows`, `cols`, and `w` (`Trust assumptions: none`). -/
theorem whole_grid_can_complete {tma rows cols w init srcWords ownWords}
    (valid : ValidInit rows cols init srcWords ownWords) :
    CanCompleteFromEveryPrefix (launch tma rows cols w) init := by
  intro cs s run
  let l := launch tma rows cols w
  obtain ⟨ys1, v, hrun1, hv_pend, hv_del, hv_px, hv_mark, _, _, _⟩ :=
    advance_phases_1_to_4 valid.fresh run
  have rv := run_append_dist run hrun1
  obtain ⟨r0, w0, hrw0, hw0_done, hw0_pend, hw0_del, hw0_mark, hw0_other⟩ :=
    all_readers_on_rank_finish valid 0 (numReaders tma rows cols) (Nat.le_refl _) rv hv_pend hv_del hv_mark
  have rw0 := run_append_dist rv hrw0
  obtain ⟨r1, w1, hrw1, hw1_done, hw1_pend, hw1_del, hw1_mark, hw1_other⟩ :=
    all_readers_on_rank_finish valid 1 (numReaders tma rows cols) (Nat.le_refl _) rw0 hw0_pend hw0_del hw0_mark
  have rw1 := run_append_dist rw0 hrw1
  obtain ⟨r2, w2, hrw2, hw2_done, hw2_pend, hw2_del, hw2_mark, hw2_other⟩ :=
    all_readers_on_rank_finish valid 2 (numReaders tma rows cols) (Nat.le_refl _) rw1 hw1_pend hw1_del hw1_mark
  have rw2 := run_append_dist rw1 hrw2
  obtain ⟨r3, w3, hrw3, hw3_done, hw3_pend, hw3_del, _, hw3_other⟩ :=
    all_readers_on_rank_finish valid 3 (numReaders tma rows cols) (Nat.le_refl _) rw2 hw2_pend hw2_del hw2_mark
  have rw3 := run_append_dist rw2 hrw3
  have hrun_readers : Run l s (ys1 ++ r0 ++ r1 ++ r2 ++ r3) w3 :=
    run_append_dist (run_append_dist (run_append_dist (run_append_dist hrun1 hrw0) hrw1) hrw2) hrw3
  have hpx_w3 : ∀ q : Fin 4, w3.pc (proxy tma rows cols q.val) = none := fun q => by
    rw [hw3_other _ (fun pid hpid => proxy_ne_reader tma rows cols q 3 hpid),
        hw2_other _ (fun pid hpid => proxy_ne_reader tma rows cols q 2 hpid),
        hw1_other _ (fun pid hpid => proxy_ne_reader tma rows cols q 1 hpid),
        hw0_other _ (fun pid hpid => proxy_ne_reader tma rows cols q 0 hpid)]
    exact hv_px q
  have hrd_w3 : ∀ (q : Fin 4) (pid : Nat), pid < numReaders tma rows cols →
      w3.pc (ShardReaders.actor q pid) = none := fun q pid hpid => by
    fin_cases q
    · rw [hw3_other _ (fun _ _ eq => by cases (actor_inj eq).1),
          hw2_other _ (fun _ _ eq => by cases (actor_inj eq).1),
          hw1_other _ (fun _ _ eq => by cases (actor_inj eq).1)]
      exact hw0_done pid hpid
    · rw [hw3_other _ (fun _ _ eq => by cases (actor_inj eq).1),
          hw2_other _ (fun _ _ eq => by cases (actor_inj eq).1)]
      exact hw1_done pid hpid
    · rw [hw3_other _ (fun _ _ eq => by cases (actor_inj eq).1)]
      exact hw2_done pid hpid
    · exact hw3_done pid hpid
  by_cases hn : 0 < numReaders tma rows cols
  · refine ⟨_, w3, hrun_readers, fun a => ?_, fun o ho => by rw [hw3_pend] at ho; cases ho⟩
    by_cases ha : isActive tma rows cols a = Bool.true
    · rcases active_cases ha with ⟨q, rfl⟩ | ⟨q, pid, _, hlt, rfl⟩ | ⟨q, rfl⟩
      · exact hrd_w3 q 0 hn
      · exact hrd_w3 q pid hlt
      · exact hpx_w3 q
    · exact (inv_run valid.fresh rw3).inactive a (by cases h : isActive tma rows cols a <;> simp_all)
  · have hzero : numReaders tma rows cols = 0 := by omega
    obtain ⟨z0, f0, hfz0, hf0, hf0_pend, hf0_del, hf0_other⟩ :=
      sender_finish_when_no_readers valid.fresh rw3 hzero hw3_pend hw3_del 0
    have rf0 := run_append_dist rw3 hfz0
    obtain ⟨z1, f1, hfz1, hf1, hf1_pend, hf1_del, hf1_other⟩ :=
      sender_finish_when_no_readers valid.fresh rf0 hzero hf0_pend hf0_del 1
    have rf1 := run_append_dist rf0 hfz1
    obtain ⟨z2, f2, hfz2, hf2, hf2_pend, hf2_del, hf2_other⟩ :=
      sender_finish_when_no_readers valid.fresh rf1 hzero hf1_pend hf1_del 2
    have rf2 := run_append_dist rf1 hfz2
    obtain ⟨z3, f3, hfz3, hf3, hf3_pend, _, hf3_other⟩ :=
      sender_finish_when_no_readers valid.fresh rf2 hzero hf2_pend hf2_del 3
    have rf3 := run_append_dist rf2 hfz3
    refine ⟨_, f3, run_append_dist (run_append_dist (run_append_dist (run_append_dist hrun_readers hfz0) hfz1) hfz2) hfz3,
      fun a => ?_, fun o ho => by rw [hf3_pend] at ho; cases ho⟩
    by_cases ha : isActive tma rows cols a = Bool.true
    · rcases active_cases ha with ⟨q, rfl⟩ | ⟨_, _, _, hlt, _⟩ | ⟨q, rfl⟩
      · fin_cases q
        · rw [hf3_other _ (fun h => by cases sender_inj h),
              hf2_other _ (fun h => by cases sender_inj h),
              hf1_other _ (fun h => by cases sender_inj h)]; exact hf0
        · rw [hf3_other _ (fun h => by cases sender_inj h),
              hf2_other _ (fun h => by cases sender_inj h)]; exact hf1
        · rw [hf3_other _ (fun h => by cases sender_inj h)]; exact hf2
        · exact hf3
      · omega
      · rw [hf3_other _ (proxy_ne_sender tma rows cols q 3),
            hf2_other _ (proxy_ne_sender tma rows cols q 2),
            hf1_other _ (proxy_ne_sender tma rows cols q 1),
            hf0_other _ (proxy_ne_sender tma rows cols q 0)]
        exact hpx_w3 q
    · exact (inv_run valid.fresh rf3).inactive a (by cases h : isActive tma rows cols a <;> simp_all)

#axiomsClean whole_grid_can_complete
#print_trust_assumptions whole_grid_can_complete

/-- `Completes` for the whole-grid launch (`Trust assumptions: none`). -/
theorem whole_grid_completes {tma rows cols w init srcWords ownWords}
    (valid : ValidInit rows cols init srcWords ownWords) :
    Completes (launch tma rows cols w) init := by
  obtain ⟨cs, f, run, hdone⟩ := whole_grid_can_complete valid [] _ (.nil _)
  exact ⟨cs, f, run, hdone, whole_grid_drf valid.fresh cs f run⟩

#axiomsClean whole_grid_completes
#print_trust_assumptions whole_grid_completes

/-- Headline S4 judgment for the whole K13/K14 grid on an arbitrary `rows × cols` shard:
on EVERY completed schedule of `WholeGrid.launch tma rows cols w`, EVERY coordinate
`v : Coordinate rows cols` on EVERY rank `r : Fin 4` holds the ordered BF16 sum
`addWords [srcWords (peer r) (index v), ownWords r (index v)]` at `output r (offset v)`,
and all non-written cells are framed (`Trust assumptions: none`). -/
theorem whole_grid_implements_all {tma rows cols w init srcWords ownWords}
    (valid : ValidInit rows cols init srcWords ownWords) :
    let l := launch tma rows cols w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin 4) (v : Coordinate rows cols),
        readBF16 (f.mem.cell (output r (offset v))) =
          some (addWords [srcWords (peer r) (index v), ownWords r (index v)])) ∧
      (∀ p, (∀ r : Fin 4, p ≠ marker r) →
            (∀ (r : Fin 4) (j : Fin (rows * cols)), p ≠ Shard.dest r (rows * cols) j) →
            (∀ (r : Fin 4) (v : Coordinate rows cols), p ≠ output r (offset v)) →
            f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init := by
  dsimp only
  refine ⟨⟨⟨whole_grid_sound tma rows cols w,
            whole_grid_drf valid.fresh,
            fun _ _ run => whole_grid_no_fault valid run⟩, ?_⟩,
          whole_grid_can_complete valid,
          whole_grid_completes valid⟩
  intro cs f run hdone
  have inv := inv_run valid.fresh run
  refine ⟨fun r v => ?_, inv.memFrame⟩
  let pid := owner tma v
  have hpid : pid < numReaders tma rows cols := owner_lt_numReaders tma v
  have hpc_none : f.pc (ShardReaders.actor r pid) = none := hdone.1 _
  have hdel_peer : delCount rows cols f.history (peer r) = 1 := by
    have hbal := inv.balance (peer r)
    have hpend_nil : f.pending = [] := by
      cases hp : f.pending with
      | nil => rfl
      | cons o os =>
        have hnone := hdone.2 o (by rw [hp]; exact List.mem_cons_self)
        obtain ⟨q, hoq⟩ := inv.pendingClass o (by rw [hp]; exact List.mem_cons_self)
        have htr : o.transfer = Shard.packet q (rows * cols) := by rw [hoq]; rfl
        rw [htr, packet_completion] at hnone; cases hnone
    have hpend0 : pendingOf rows cols f (peer r) = 0 := by simp [pendingOf, hpend_nil]
    have hpos_s := inv.pos (Shard.sender (peer r))
    rw [hdone.1 (Shard.sender (peer r))] at hpos_s
    have hki : k12Issued f.history (peer r) := by
      unfold k12Issued; rw [hpos_s]
      have hhead := sender_script_head tma rows cols (peer r)
      exact (List.getElem?_eq_some_iff.mp hhead).1
    rw [hpend0, if_pos hki] at hbal; omega
  have hsrc : ∀ j : Fin (rows * cols),
      readBF16 (f.mem.cell (Shard.dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j) := by
    intro j; rw [inv.memDst (peer r) j, if_pos hdel_peer]; exact valid.srcAt (peer r) j
  have hown : ∀ j : Fin (rows * cols),
      readBF16 (f.mem.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j) := by
    intro j; rw [inv.memOwn r j]; exact valid.ownAt r j
  obtain ⟨val, hval, hsel⟩ := readerValues_of_slices hpid r f.mem srcWords ownWords hsrc hown
  have hmem_v := inv.memOut r pid hpid hpc_none f.mem val
    (fun j => by rw [inv.memDst (peer r) j, if_pos hdel_peer])
    (fun j => inv.memOwn r j)
    hval (output r (offset v)) ⟨v, rfl, rfl⟩
  rw [hmem_v, hsel v rfl, read_written_word]

#axiomsClean whole_grid_implements_all
#print_trust_assumptions whole_grid_implements_all

/-! ## 7. S7 composition over the whole K13/K14 grid via signed intra-node postconditions -/

/-- Four-rank global input words over an arbitrary `rows × cols` shard:
`x sender dst u` is `sender`'s input BF16 word destined for `dst` at shard coordinate `u`. -/
abbrev GlobalWords (rows cols : Nat) := Fin 4 → Fin 4 → Coordinate rows cols → Word

/-- Four-rank global rational input values over an arbitrary `rows × cols` shard. -/
abbrev GlobalValues (rows cols : Nat) := Fin 4 → Fin 4 → Coordinate rows cols → Rat

def localRank (r : Fin 4) : Fin 2 := ((@finProdFinEquiv 2 2).symm r).2

/-- Slice of the 4-rank global inputs consumed by the 2-rank intra-node `T05` reduction on node `n`
for target node `t`. Matches the verbatim input signature of signed
`VeriTile.Bench.T05.BF16.source_ordered_launch` (`FrozenStatements.tsv` row 166). -/
def intraNodeSlice {rows cols : Nat} (x : GlobalWords rows cols) (n t : Fin 2) :
    Fin 2 → Fin (2 * rows) × Fin cols → Word :=
  fun srcLocal ij =>
    let (dstLocal, row) := (@finProdFinEquiv 2 rows).symm ij.1
    x (finProdFinEquiv (n, srcLocal)) (finProdFinEquiv (t, dstLocal)) (row, ij.2)

/-- S7 rank tensor over an arbitrary `rows × cols` shard. -/
def tensor {rows cols : Nat} (value : GlobalValues rows cols) :
    RankTensor 4 (Fin (4 * rows) × Fin cols) :=
  fun sender ij =>
    let (dst, row) := (@finProdFinEquiv 4 rows).symm ij.1
    (value sender dst (row, ij.2) : ℝ)

/-- Physical BF16 observation decoded to `ℝ` at rank `r`, coordinate `u`. -/
def observation {rows cols : Nat} (f : Config Nat) (r : Fin 4) (u : Coordinate rows cols) : Option ℝ :=
  ((readBF16 (f.mem.cell (output r (offset u)))).bind FP.Value.toRat?).map (fun q : Rat => (q : ℝ))

/-- Signed S7 hierarchical reduce-scatter reference value at rank `r`, coordinate `u`. -/
def reference {rows cols : Nat} (value : GlobalValues rows cols)
    (r : Fin 4) (u : Coordinate rows cols) : ℝ :=
  reduceScatter (fun q _ => order (nodes := 2) (locals := 2) q) (tensor value) r u

/-- Per-node exact BF16 prefix premise (same shape as `FullHost.full_s7`, lifted to `(d, u, n)`). -/
def LocalExact {rows cols : Nat} (value : GlobalValues rows cols) : Prop :=
  ∀ (d : Fin 4) (u : Coordinate rows cols) (n : Fin 2),
    ExactOrder ((senders ((@finProdFinEquiv 2 2).symm d).2).map fun l =>
      value (finProdFinEquiv (n, l)) d u)

/-- Inter-node exact BF16 prefix premise (same shape as `FullHost.full_s7`, lifted to `(d, u)`). -/
def NodeExact {rows cols : Nat} (value : GlobalValues rows cols) : Prop :=
  ∀ (d : Fin 4) (u : Coordinate rows cols),
    ExactOrder ((senders ((@finProdFinEquiv 2 2).symm d).1).map
      (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => value q d u) d))

/-- Verbatim postcondition handoff from the signed intra-node reduce-scatter into `WholeGrid.launch`
(Option A: intra-node stages are composed through signed `source_ordered_launch`'s postcondition,
not folded into this schedule):
- `intraMem n t` is the completed intra-node state for node `n` targeting node `t`, carrying the
  verbatim postcondition `VeriTile.Bench.T05.BF16.WordOutput (intraNodeSlice x n t) (intraMem n t)`
  of signed `VeriTile.Bench.T05.BF16.source_ordered_launch` (the signed K11 barrier theorems are
  not premises of `ComposedIntraNode` and are not consumed by `whole_grid_s7`).
- `srcFromIntra` and `ownFromIntra` connect the BF16 words staged in `init` (`ValidInit`) to the
  `outputSlot` cells of `intraMem`. -/
structure ComposedIntraNode (rows cols : Nat) (x : GlobalWords rows cols) (init : DistState)
    (srcWords ownWords : Fin 4 → Fin (rows * cols) → Word) where
  valid : ValidInit rows cols init srcWords ownWords
  intraMem : Fin 2 → Fin 2 → DistState
  intraPost : ∀ n t : Fin 2, WordOutput (intraNodeSlice x n t) (intraMem n t)
  srcFromIntra : ∀ (r : Fin 4) (u : Coordinate rows cols),
    (srcWords r (index u)).toRat?.map (fun (v : Rat) => finiteCell (v : ℝ)) =
      some ((intraMem (node r) (other (node r))).cell (outputSlot (localRank r) u.1 u.2))
  ownFromIntra : ∀ (r : Fin 4) (u : Coordinate rows cols),
    (ownWords r (index u)).toRat?.map (fun (v : Rat) => finiteCell (v : ℝ)) =
      some ((intraMem (node r) (node r)).cell (outputSlot (localRank r) u.1 u.2))

private theorem finiteCell_inj {x y : ℝ} (h : finiteCell x = finiteCell y) : x = y := by
  have h1 : (finiteCell x).readAs .real = (finiteCell y).readAs .real := congrArg (fun c => c.readAs .real) h
  change some (x : WithBot ℝ) = some (y : WithBot ℝ) at h1
  exact WithBot.coe_injective (Option.some.inj h1)

private theorem node_eq_fst (r : Fin 4) : node r = ((@finProdFinEquiv 2 2).symm r).1 := by
  fin_cases r <;> rfl

private theorem finProd_node_local (r : Fin 4) :
    finProdFinEquiv (node r, localRank r) = r := by
  fin_cases r <;> rfl

private theorem finProd_other_local (r : Fin 4) :
    finProdFinEquiv (other (node r), localRank r) = peer r := by
  fin_cases r <;> rfl

private theorem peer_node (r : Fin 4) : node (peer r) = other (node r) := by
  fin_cases r <;> rfl

private theorem peer_other_node (r : Fin 4) : other (node (peer r)) = node r := by
  fin_cases r <;> rfl

private theorem peer_localRank (r : Fin 4) : localRank (peer r) = localRank r := by
  fin_cases r <;> rfl

private theorem cast_reduceOrder {α : Type} (tree : ReduceOrder α) (v : α → Rat) :
    ((tree.eval v : Rat) : ℝ) = tree.eval (fun r => (v r : ℝ)) := by
  induction tree with
  | zero => simp [ReduceOrder.eval]
  | input => rfl
  | add a b ha hb => simp [ReduceOrder.eval, ha, hb]

private theorem intraNode_word_toRat {rows cols : Nat}
    {x : GlobalWords rows cols} {value : GlobalValues rows cols}
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    {w : Word} {mem : DistState} {n t : Fin 2} {d : Fin 4} {u : Coordinate rows cols}
    (ht : node d = t)
    (hpost : WordOutput (intraNodeSlice x n t) mem)
    (hcell : w.toRat?.map (fun (v : Rat) => finiteCell (v : ℝ)) =
      some (mem.cell (outputSlot (localRank d) u.1 u.2))) :
    w.toRat? = some (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => value q d u) d n) := by
  have hwo := hpost (localRank d) u
  have hslice : (senders (localRank d)).map (fun srcLocal =>
      intraNodeSlice x n t srcLocal (finProdFinEquiv (localRank d, u.1), u.2)) =
      (senders (localRank d)).map (fun srcLocal => x (finProdFinEquiv (n, srcLocal)) d u) := by
    apply List.map_congr_left
    intro srcLocal _
    have hinv : (@finProdFinEquiv 2 rows).symm (finProdFinEquiv (localRank d, u.1)) = (localRank d, u.1) :=
      Equiv.symm_apply_apply _ _
    change x (finProdFinEquiv (n, srcLocal))
      (finProdFinEquiv (t, ((@finProdFinEquiv 2 rows).symm (finProdFinEquiv (localRank d, u.1))).1))
      (((@finProdFinEquiv 2 rows).symm (finProdFinEquiv (localRank d, u.1))).2, u.2) = _
    rw [hinv]
    subst ht
    rw [finProd_node_local d]
  rw [hslice] at hwo
  have hexact := words_exact
      (fun l => x (finProdFinEquiv (n, l)) d u)
      (fun l => value (finProdFinEquiv (n, l)) d u)
      (senders (localRank d))
      (fun l => finite (finProdFinEquiv (n, l)) d u)
      (localExact d u n)
  rw [hexact, Option.map_some] at hwo
  rw [← hwo] at hcell
  cases hq : w.toRat? with
  | none => rw [hq] at hcell; simp at hcell
  | some q =>
    rw [hq, Option.map_some, Option.some.injEq] at hcell
    have hreal := finiteCell_inj hcell
    exact congrArg some (Rat.cast_injective hreal)

/-- Headline S7 judgment over the whole K13/K14 grid on an arbitrary `rows × cols` shard
(`Trust assumptions: none`, holding because `WordOutput` is a premise; discharging it via signed
`VeriTile.Bench.T05.BF16.source_ordered_launch` brings in that theorem's four trust assumptions).
Composes `whole_grid_implements_all` with the verbatim intra-node postcondition
`VeriTile.Bench.T05.BF16.WordOutput` of signed `VeriTile.Bench.T05.BF16.source_ordered_launch`
(the signed K11 barrier theorems are not consumed by `whole_grid_s7`): under finite inputs and
exact local/inter-node BF16 prefixes, every completed schedule of `WholeGrid.launch tma rows cols w`
writes the exact signed S7 reduce-scatter tensor at every rank `r : Fin 4` and every coordinate
`u : Coordinate rows cols`, and frames all non-written cells. -/
theorem whole_grid_s7 {tma rows cols w init srcWords ownWords}
    (x : GlobalWords rows cols) (value : GlobalValues rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (nodeExact : NodeExact value)
    (composed : ComposedIntraNode rows cols x init srcWords ownWords) :
    let l := launch tma rows cols w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin 4) (u : Coordinate rows cols), observation f r u = some (reference value r u)) ∧
      (∀ p, (∀ r : Fin 4, p ≠ marker r) →
            (∀ (r : Fin 4) (j : Fin (rows * cols)), p ≠ Shard.dest r (rows * cols) j) →
            (∀ (r : Fin 4) (u : Coordinate rows cols), p ≠ output r (offset u)) →
            f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init := by
  dsimp only
  obtain ⟨⟨hsafe, hpost⟩, hcan, hcomp⟩ := whole_grid_implements_all (tma := tma) (w := w) composed.valid
  refine ⟨⟨hsafe, fun cs f run hdone => ?_⟩, hcan, hcomp⟩
  obtain ⟨hvals, hframe⟩ := hpost cs f run hdone
  refine ⟨fun r u => ?_, hframe⟩
  have hremote : (srcWords (peer r) (index u)).toRat? =
      some (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => value q r u) r (other (node r))) := by
    have hcell := composed.srcFromIntra (peer r) u
    rw [peer_other_node, peer_node, peer_localRank] at hcell
    exact intraNode_word_toRat finite localExact rfl (composed.intraPost (other (node r)) (node r)) hcell
  have hlocal : (ownWords r (index u)).toRat? =
      some (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => value q r u) r (node r)) :=
    intraNode_word_toRat finite localExact rfl (composed.intraPost (node r) (node r)) (composed.ownFromIntra r u)
  let nodeWordAt (n : Fin 2) : Word := if n = node r then ownWords r (index u) else srcWords (peer r) (index u)
  have hdiff : other (node r) ≠ node r := by generalize node r = n; fin_cases n <;> decide
  have hsend : (senders (node r)).map nodeWordAt = [srcWords (peer r) (index u), ownWords r (index u)] := by
    fin_cases r <;> rfl
  have hnode_finite : ∀ n : Fin 2, (nodeWordAt n).toRat? =
      some (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => value q r u) r n) := by
    intro n
    by_cases hn : n = node r
    · subst hn; simpa [nodeWordAt] using hlocal
    · have ho : n = other (node r) := by
        generalize node r = m at hn ⊢; fin_cases n <;> fin_cases m <;> simp_all [other]
      subst ho; simpa [nodeWordAt, hdiff] using hremote
  have houter : (addWords [srcWords (peer r) (index u), ownWords r (index u)]).toRat? =
      some ((order (nodes := 2) (locals := 2) r).eval (fun q => value q r u)) := by
    rw [← hsend, VeriTile.Tests.T06Order.sourceFold (nodes := 2) (locals := 2) r (fun q => value q r u)]
    have hne := nodeExact r u
    rw [← node_eq_fst r] at hne ⊢
    exact words_exact nodeWordAt
      (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => value q r u) r)
      (senders (node r)) hnode_finite hne
  unfold observation
  rw [hvals r u, Option.bind_some, houter, Option.map_some]
  congr 1
  unfold reference reduceScatter
  rw [cast_reduceOrder]
  congr 1
  funext s
  simp [tensor, Equiv.symm_apply_apply]

#axiomsClean whole_grid_s7
#print_trust_assumptions whole_grid_s7

end
end VeriTile.Bench.T06.WholeGrid

#stmtSurfaceSubset VeriTile.Bench.T06.WholeGrid.whole_grid_implements_all ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T05.BF16.addWords, VeriTile.Bench.T06.Shard.dest,
   VeriTile.Bench.T06.ShardReaders.index, VeriTile.Bench.T06.ShardReaders.offset,
   VeriTile.Bench.T06.ShardReaders.output, VeriTile.Bench.T06.ShardReaders.peer,
   VeriTile.Bench.T06.WholeGrid.ValidInit, VeriTile.Bench.T06.WholeGrid.launch,
   VeriTile.Bench.T06.WholeGrid.marker, VeriTile.Bench.T06.readBF16, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.T06.WholeGrid.whole_grid_s7 ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.Shard.dest,
   VeriTile.Bench.T06.ShardReaders.offset, VeriTile.Bench.T06.ShardReaders.output,
   VeriTile.Bench.T06.WholeGrid.ComposedIntraNode, VeriTile.Bench.T06.WholeGrid.GlobalValues,
   VeriTile.Bench.T06.WholeGrid.GlobalWords, VeriTile.Bench.T06.WholeGrid.LocalExact,
   VeriTile.Bench.T06.WholeGrid.NodeExact, VeriTile.Bench.T06.WholeGrid.launch,
   VeriTile.Bench.T06.WholeGrid.marker, VeriTile.Bench.T06.WholeGrid.observation,
   VeriTile.Bench.T06.WholeGrid.reference, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Triton.FP.Format.bf16,
   VeriTile.Triton.FP.Value.toRat?, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.T06.WholeGrid.whole_grid_delivery_hb_reader ⊆
  [VeriTile.Bench.T06.Shard.packet, VeriTile.Bench.T06.Shard.sender,
   VeriTile.Bench.T06.ShardReaders.actor, VeriTile.Bench.T06.ShardReaders.peer,
   VeriTile.Bench.T06.ShardReaders.reads, VeriTile.Bench.T06.ShardReaders.writes,
   VeriTile.Bench.T06.WholeGrid.acquire, VeriTile.Bench.T06.WholeGrid.launch,
   VeriTile.Bench.T06.WholeGrid.marker, VeriTile.Bench.T06.WholeGrid.proxy,
   VeriTile.Bench.T06.WholeGrid.readerOcc, VeriTile.Bench.T06.WholeGrid.release,
   VeriTile.Bench.T06.WorldBarrier.arrive, VeriTile.Bench.T06.WorldBarrier.waitAll,
   VeriTile.Bench.T06.WorldBarrier.waitFor, VeriTile.Dist.AccessValue.noValue, VeriTile.Dist.Addr,
   VeriTile.Dist.Addr.space, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Emission.mk, VeriTile.Dist.HB, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.delivered,
   VeriTile.Dist.Occurrence.issued, VeriTile.Dist.RoundEdge, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Dist.Space, VeriTile.Dist.Space.global,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]
