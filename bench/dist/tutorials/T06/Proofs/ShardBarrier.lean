import bench.dist.tutorials.T06.Proofs.ShardReaders
import bench.dist.tutorials.T06.Proofs.ShardEmission
import bench.dist.tutorials.T06.Contract
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Dist.Roster
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Arbitrary-shard K12 → T06:398 §5.9 `HostBarrier` → K13/K14 handoff in one
single-scheduler `Dist.Launch` (`#160`, moved in from `#1093`).

For any dispatch `tma : Bool`, any runtime shard dimensions `rows cols : Nat`
(`size = rows * cols`), any selected final-reader CTA PID `pid : Nat` (e.g.,
`ShardReaders.owner tma u` for any valid coordinate `u : Coordinate rows cols`),
and any signed `CellWrites`:
- All 4 K12 sender CTAs (`Shard.sender r = .cta ⟨r, [0]⟩`) issue `Shard.packet r size`
  (matching `Shard.emitted_general` at the pinned K12 source cut).
- All 4 §5.9 `HostBarrier` proxy CTAs (`proxy r pid`) execute `HostBarrier.Call.plan`
  for T06:398 (`GE1` on each `.delivered (Shard.sender k)` + M2 rendezvous `arrive`/`GE4`
  on `.rendezvous 1`), followed by the B3(b) same-rank current-stream marker release.
- One chosen final K13/K14 reader CTA per rank (`ShardReaders.actor r pid`, the same `pid`
  on all four ranks; the rest of the K13 tile grid and the K14 16-CTA grid are not in
  the launch) acquires its rank's
  private marker and executes `ShardReaders.segment tma r rows cols pid` (`ShardReaders.execute`).
- The launch uses strict `.ownRank` reach (matching §5.9 `Call.RunAdmitted`).

All cross-agent happens-before edges in the DRF and safety proofs use signed
`SyncEdge.hb_of_readsFrom` and `RoundEdge` (zero new `CountingEdge`s); the
source-facing `delivery_hb_reader` theorem additionally routes the same-rank
`T06:398 → 405–406` handoff through the library's `CurrentStreamOrder.sourceCompletion`. -/

namespace VeriTile.Bench.T06.ShardBarrier
open VeriTile VeriTile.Interp VeriTile.Dist
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Tests.T05Pilot (Coordinate tileAction)
open VeriTile.Dist.HostBarrier VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.WorldBarrier (ranks waitFor arrive waitAll issued round)
open VeriTile.Bench.T06.ShardReaders (node other peer slot output offset index owner)
open private values checked_values sum separate from bench.dist.tutorials.T06.Proofs.ShardReaders
open private paint from tests.lean.dist.Tutorial05K10
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

noncomputable section
set_option maxHeartbeats 1200000

/-! ## 1. Launch, roles, §5.9 host-barrier calls, and B3(b) current-stream bookkeeping -/

/-- Proxy CTA PID: keeps PID 16 whenever `pid < 16` (matching `WorldBarrier.proxy`
for all K14 PIDs and small K13 grids) and avoids collision with any larger TMA PID. -/
def proxyPid (pid : Nat) : Nat := if pid < 16 then 16 else pid + 1

def proxy (r : Rank) (pid : Nat) : Agent := .cta ⟨r, [proxyPid pid]⟩

theorem proxyPid_ge_16 (pid : Nat) : 16 ≤ proxyPid pid := by
  unfold proxyPid; split_ifs <;> omega

theorem proxyPid_ne_zero (pid : Nat) : proxyPid pid ≠ 0 := by
  have := proxyPid_ge_16 pid; omega

theorem proxyPid_ne_pid (pid : Nat) : proxyPid pid ≠ pid := by
  unfold proxyPid; split_ifs <;> omega

theorem proxy_ne_sender (r q : Fin 4) (pid : Nat) : proxy r.val pid ≠ Shard.sender q := by
  intro h
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [proxy, Shard.sender, Agent.cta?] at hp
  exact proxyPid_ne_zero pid hp

theorem proxy_ne_actor (r q : Fin 4) (pid : Nat) : proxy r.val pid ≠ ShardReaders.actor q pid := by
  intro h
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [proxy, ShardReaders.actor, Agent.cta?] at hp
  exact proxyPid_ne_pid pid hp

theorem sender_eq_actor_iff (r : Fin 4) (pid : Nat) :
    Shard.sender r = ShardReaders.actor r pid ↔ pid = 0 := by
  constructor
  · intro h
    have hp := congrArg (fun a => a.cta?.map (·.pid)) h
    simp [Shard.sender, ShardReaders.actor, Agent.cta?] at hp
    exact hp.symm
  · rintro rfl; rfl

theorem sender_ne_actor_of_ne (r q : Fin 4) (pid : Nat) (h : r ≠ q ∨ pid ≠ 0) :
    Shard.sender r ≠ ShardReaders.actor q pid := by
  intro eq
  have hr : r = q := Fin.ext (by simpa [Shard.sender, ShardReaders.actor] using congrArg Agent.rankOf eq)
  subst hr
  rcases h with h | h
  · exact h rfl
  · exact h ((sender_eq_actor_iff r pid).mp eq)

def marker (r : Fin 4) : Addr := ⟨.global r.val, "T06.final.stream", 0⟩

def book (r : Fin 4) (pid : Nat) : CurrentStreamOrder.Bookkeeping :=
  ⟨marker r, {p | p.region ≠ (marker r).region}, [proxy r.val pid]⟩

def release (r : Fin 4) (pid : Nat) : Emission := ⟨proxy r.val pid, (book r pid).release, .noValue⟩
def acquire (r : Fin 4) (pid : Nat) : Emission := ⟨ShardReaders.actor r pid, (book r pid).acquire, .noValue⟩

/-- B3(b) current-stream handoff `T06:398 → 405–406` from rank `r`'s barrier proxy
to its final K13/K14 reader CTA. -/
def barrierToReduceUse (r : Fin 4) (pid : Nat) : CurrentStreamOrder.Use where
  stream := ⟨r.val, 0⟩
  first := ⟨proxy r.val pid, "T06:398", 0⟩
  second := ⟨ShardReaders.actor r pid, "T06:405-406", 0⟩
  submission := 15
  later := .queued ⟨r.val, 0⟩ 16

theorem barrierToReduceUse_admitted (r : Fin 4) (pid : Nat) :
    (barrierToReduceUse r pid).Admitted := by
  refine ⟨rfl, rfl, ?_, rfl, by simp [barrierToReduceUse]⟩
  simp [barrierToReduceUse]

theorem book_valid (r : Fin 4) (pid : Nat) :
    (book r pid).Valid (barrierToReduceUse r pid) :=
  ⟨rfl, fun h => h rfl, by simp [book], by simp [book], by simp [book, proxy, Agent.rankOf, barrierToReduceUse]⟩

/-- §5.9 host-barrier call on rank `r` with proxy `proxy r pid` (identical to
`WorldBarrier.call Bool.true r` for all `pid < 16`). -/
def call (pid : Nat) (r : Rank) : HostBarrier.Call :=
  { WorldBarrier.call Bool.true r with proxy := proxy r pid }

def world (pid : Nat) : List HostBarrier.Call := ranks.map (call pid)

theorem call_plan (pid : Nat) (r : Fin 4) :
    (call pid r.val).plan (world pid) issued round = ranks.map waitFor ++ [arrive, waitAll] := by
  have hwaits : ∀ q : Rank, (call pid q).waits issued = (WorldBarrier.call Bool.true q).waits issued := by
    intro q; rfl
  have hflat : (world pid).flatMap (·.waits issued) =
      (WorldBarrier.world Bool.true).flatMap (·.waits issued) := by
    simp only [world, WorldBarrier.world, List.flatMap_map, hwaits]
  have hev : (⟨(call pid r.val).proxy, round, (world pid).length⟩ :
        Frontend.TritonDist.Shmem.Barrier).events =
      (⟨(WorldBarrier.call Bool.true r.val).proxy, round, (WorldBarrier.world Bool.true).length⟩ :
        Frontend.TritonDist.Shmem.Barrier).events := by
    simp [Frontend.TritonDist.Shmem.Barrier.events, Frontend.TritonDist.Shmem.Barrier.counter, world, WorldBarrier.world]
  calc (call pid r.val).plan (world pid) issued round
      = (WorldBarrier.call Bool.true r.val).plan (WorldBarrier.world Bool.true) issued round := by
          unfold HostBarrier.Call.plan; rw [hflat, hev]
    _ = ranks.map waitFor ++ [arrive, waitAll] := (WorldBarrier.plans r).1

theorem team_admitted (pid : Nat) (r : Fin 4)
    (joins : ∀ k ∈ world pid, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call pid r.val).TeamAdmitted (world pid) issued := by
  have joinsBase : ∀ k ∈ WorldBarrier.world Bool.true, ∀ u ∈ k.joins,
      Assumption.same_rank_stream_join_order u := by
    intro k hk u hu
    simp only [WorldBarrier.world, ranks, List.map_cons, List.map_nil, List.mem_cons,
      List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl | rfl
    · exact joins (call pid 0) (by simp [world, ranks]) u hu
    · exact joins (call pid 1) (by simp [world, ranks]) u hu
    · exact joins (call pid 2) (by simp [world, ranks]) u hu
    · exact joins (call pid 3) (by simp [world, ranks]) u hu
  have base := WorldBarrier.admitted r joinsBase
  have localCall (q : Fin 4) : (call pid q.val).Admitted issued := by
    have bq := base.admitted (WorldBarrier.call Bool.true q.val) (by fin_cases q <;> simp [WorldBarrier.world, ranks])
    refine ⟨bq.streamRank, ⟨[proxyPid pid], rfl⟩, bq.submitted, bq.joins, bq.localIssuers, ?_⟩
    intro x hx e he eq
    have hiss : e.1 ∈ (WorldBarrier.call Bool.true q.val).issuers issued := by
      unfold HostBarrier.Call.issuers
      exact List.mem_dedup.mpr (List.mem_map.mpr ⟨e, List.mem_flatMap.mpr ⟨x, hx, he⟩, rfl⟩)
    have hrost := (WorldBarrier.roster q).2.1
    rw [hrost, List.mem_singleton] at hiss
    have : Shard.sender q = proxy q.val pid := hiss.symm.trans eq
    exact proxy_ne_sender q q pid this.symm
  refine ⟨by fin_cases r <;> simp [world, ranks], ?_, ?_⟩
  · have : (world pid).map (·.rank) = ranks := by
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

/-- Whether `a` is an active participant in the arbitrary-shard launch. -/
def isActive (pid : Nat) (a : Agent) : Bool :=
  if h : a.rankOf < 4 then
    let r : Fin 4 := ⟨a.rankOf, h⟩
    decide (a = Shard.sender r ∨ a = ShardReaders.actor r pid ∨ a = proxy r.val pid)
  else Bool.false

/-- Static ordered event script for every agent in the arbitrary-shard launch. -/
def script (rows cols pid : Nat) (a : Agent) : List Event :=
  if h : a.rankOf < 4 then
    let r : Fin 4 := ⟨a.rankOf, h⟩
    if a = Shard.sender r then
      if pid = 0 then [.initiate (Shard.packet r (rows * cols)), (book r 0).acquire]
      else [.initiate (Shard.packet r (rows * cols))]
    else if a = ShardReaders.actor r pid then
      [(book r pid).acquire]
    else if a = proxy r.val pid then
      ranks.map waitFor ++ [arrive, waitAll, (book r pid).release]
    else []
  else []

/-- Single-scheduler arbitrary-shard launch combining all 4 K12 senders, all 4 §5.9
host-barrier proxies, and one selected K13/K14 final reader CTA per rank (same `pid`) under `.ownRank` reach. -/
def launch (tma : Bool) (rows cols pid : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun pc =>
      if h : a.rankOf < 4 then
        let r : Fin 4 := ⟨a.rankOf, h⟩
        if a = ShardReaders.actor r pid ∧ pc = (script rows cols pid a).length then
          ShardReaders.segment tma r rows cols pid
        else idle a
      else idle a,
     fun pc _ => match (script rows cols pid a)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if isActive pid a then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .rendezvous 1 then some (ranks.map (proxy · pid)) else none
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

/-! ## 2. Basic helpers on packets, peers, scripts, and runs -/

private theorem peer_peer (r : Fin 4) : peer (peer r) = r := by fin_cases r <;> decide
private theorem peer_ne (r : Fin 4) : peer r ≠ r := by fin_cases r <;> decide
private theorem peer_inj {r q : Fin 4} (h : peer r = peer q) : r = q := by
  have := congrArg peer h; rwa [peer_peer, peer_peer] at this

private theorem dest_space (r : Fin 4) (size j : Nat) :
    (Shard.dest r size j).space = .global (peer r).val := by
  fin_cases r <;> rfl

private theorem packet_completion (r : Fin 4) (size : Nat) :
    (Shard.packet r size).completion = some (Shard.finished r) := by
  simp [Shard.packet, Tests.T06Put.k12, Shard.finished, Shard.sender]

private theorem packet_src (r : Fin 4) (size : Nat) :
    (Shard.packet r size).src = (List.range size).map (Shard.source r size) := by
  simp [Shard.packet, Tests.T06Put.k12, Shard.source]

private theorem packet_dst (r : Fin 4) (size : Nat) :
    (Shard.packet r size).dst = (List.range size).map (Shard.dest r size) := by
  simp [Shard.packet, Tests.T06Put.k12, Shard.dest]

private theorem packet_nbi (r : Fin 4) (size : Nat) :
    (Shard.packet r size).nbi = Bool.false := by
  simp [Shard.packet, Tests.T06Put.k12]

private theorem initiate_accesses_iff (r : Fin 4) (size : Nat) (k : AccessKind) (p : Addr) (m : Mode) :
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

private theorem complete_accesses_iff (r : Fin 4) (size : Nat) (k : AccessKind) (p : Addr) (m : Mode) :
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

private theorem packet_inj {r q : Fin 4} {size : Nat}
    (h : Shard.packet r size = Shard.packet q size) : r = q := by
  have hc := congrArg Transfer.completion h
  rw [packet_completion, packet_completion] at hc
  simp [Shard.finished, Shard.sender] at hc
  exact Fin.ext hc

private theorem sender_inj {r q : Fin 4} (h : Shard.sender r = Shard.sender q) : r = q :=
  Fin.ext (by simpa [Shard.sender] using congrArg Agent.rankOf h)

private theorem actor_inj {r q : Fin 4} {pid : Nat}
    (h : ShardReaders.actor r pid = ShardReaders.actor q pid) : r = q :=
  Fin.ext (by simpa [ShardReaders.actor] using congrArg Agent.rankOf h)

private theorem proxy_inj {r q : Fin 4} {pid : Nat}
    (h : proxy r.val pid = proxy q.val pid) : r = q :=
  Fin.ext (by simpa [proxy] using congrArg Agent.rankOf h)

private theorem marker_inj {r q : Fin 4} (h : marker r = marker q) : r = q :=
  Fin.ext (by simpa [marker] using congrArg Addr.space h)

private theorem script_sender_zero (rows cols : Nat) (r : Fin 4) :
    script rows cols 0 (Shard.sender r) = [.initiate (Shard.packet r (rows * cols)), (book r 0).acquire] := by
  simp [script, Shard.sender, Agent.rankOf, r.isLt]

private theorem script_sender_pos (rows cols pid : Nat) (hpid : pid ≠ 0) (r : Fin 4) :
    script rows cols pid (Shard.sender r) = [.initiate (Shard.packet r (rows * cols))] := by
  simp [script, Shard.sender, Agent.rankOf, r.isLt, hpid]

/-- For every rank `r : Fin 4` and arbitrary shape `rows × cols`, the first event
emitted by `Shard.sender r` in `ShardBarrier.launch` is `.initiate (Shard.packet r (rows * cols))`,
matching `Shard.emitted_general`. -/
theorem sender_script_head (rows cols pid : Nat) (r : Fin 4) :
    (script rows cols pid (Shard.sender r))[0]? = some (.initiate (Shard.packet r (rows * cols))) := by
  by_cases hpid : pid = 0
  · subst hpid; rw [script_sender_zero]; rfl
  · rw [script_sender_pos rows cols pid hpid r]; rfl

private theorem script_actor_pos (rows cols pid : Nat) (hpid : pid ≠ 0) (r : Fin 4) :
    script rows cols pid (ShardReaders.actor r pid) = [(book r pid).acquire] := by
  have hne : ShardReaders.actor r pid ≠ Shard.sender r := (sender_ne_actor_of_ne r r pid (Or.inr hpid)).symm
  unfold script
  rw [dif_pos (show (ShardReaders.actor r pid).rankOf < 4 from r.isLt)]
  change (if ShardReaders.actor r pid = Shard.sender r then _
    else if ShardReaders.actor r pid = ShardReaders.actor r pid then [(book r pid).acquire] else _) = _
  rw [if_neg hne, if_pos rfl]

private theorem script_proxy (rows cols pid : Nat) (r : Fin 4) :
    script rows cols pid (proxy r.val pid) =
      ranks.map waitFor ++ [arrive, waitAll, (book r pid).release] := by
  have h1 : proxy r.val pid ≠ Shard.sender r := proxy_ne_sender r r pid
  have h2 : proxy r.val pid ≠ ShardReaders.actor r pid := proxy_ne_actor r r pid
  unfold script
  rw [dif_pos (show (proxy r.val pid).rankOf < 4 from r.isLt)]
  change (if proxy r.val pid = Shard.sender r then _
    else if proxy r.val pid = ShardReaders.actor r pid then _
    else if proxy r.val pid = proxy r.val pid then
      ranks.map waitFor ++ [arrive, waitAll, (book r pid).release] else _) = _
  rw [if_neg h1, if_neg h2, if_pos rfl]

private theorem script_inactive (rows cols pid : Nat) (a : Agent) (h : isActive pid a = Bool.false) :
    script rows cols pid a = [] := by
  unfold isActive at h
  unfold script
  split_ifs at h ⊢ <;> simp_all

private theorem active_cases {pid : Nat} {a : Agent} (h : isActive pid a = Bool.true) :
    (∃ r : Fin 4, a = Shard.sender r) ∨
    (pid ≠ 0 ∧ ∃ r : Fin 4, a = ShardReaders.actor r pid) ∨
    (∃ r : Fin 4, a = proxy r.val pid) := by
  unfold isActive at h
  split_ifs at h with hr
  · simp only [decide_eq_true_eq] at h
    rcases h with hs | ha | hp
    · exact Or.inl ⟨⟨a.rankOf, hr⟩, hs⟩
    · by_cases hpid : pid = 0
      · subst hpid; exact Or.inl ⟨⟨a.rankOf, hr⟩, ha⟩
      · exact Or.inr (Or.inl ⟨hpid, ⟨a.rankOf, hr⟩, ha⟩)
    · exact Or.inr (Or.inr ⟨⟨a.rankOf, hr⟩, hp⟩)

private theorem active_sender (pid : Nat) (r : Fin 4) : isActive pid (Shard.sender r) = Bool.true := by
  simp [isActive, Shard.sender, Agent.rankOf, r.isLt]

private theorem active_actor (pid : Nat) (r : Fin 4) : isActive pid (ShardReaders.actor r pid) = Bool.true := by
  simp [isActive, ShardReaders.actor, Agent.rankOf, r.isLt]

private theorem active_proxy (pid : Nat) (r : Fin 4) : isActive pid (proxy r.val pid) = Bool.true := by
  simp [isActive, proxy, Agent.rankOf, r.isLt]

private theorem proxy_segment_idle (tma : Bool) (rows cols pid : Nat) (w : CellWrites) (r : Fin 4) (pc : Nat) :
    ((launch tma rows cols pid w).program (proxy r.val pid)).segment pc = idle (proxy r.val pid) := by
  have hne : proxy r.val pid ≠ ShardReaders.actor r pid := proxy_ne_actor r r pid
  dsimp only [launch]
  have hr : (proxy r.val pid).rankOf < 4 := r.isLt
  rw [dif_pos hr]
  have hfin : (⟨(proxy r.val pid).rankOf, hr⟩ : Fin 4) = r := Fin.ext rfl
  simp only [hfin, hne, false_and, ↓reduceIte]

private theorem sender_pos_segment_idle (tma : Bool) (rows cols pid : Nat) (hpid : pid ≠ 0) (w : CellWrites)
    (r : Fin 4) (pc : Nat) :
    ((launch tma rows cols pid w).program (Shard.sender r)).segment pc = idle (Shard.sender r) := by
  have hne : Shard.sender r ≠ ShardReaders.actor r pid := sender_ne_actor_of_ne r r pid (Or.inr hpid)
  dsimp only [launch]
  have hr : (Shard.sender r).rankOf < 4 := r.isLt
  rw [dif_pos hr]
  have hfin : (⟨(Shard.sender r).rankOf, hr⟩ : Fin 4) = r := Fin.ext rfl
  simp only [hfin, hne, false_and, ↓reduceIte]

private theorem actor_segment_eq (tma : Bool) (rows cols pid : Nat) (w : CellWrites) (r : Fin 4) (pc : Nat) :
    ((launch tma rows cols pid w).program (ShardReaders.actor r pid)).segment pc =
      if pc = (script rows cols pid (ShardReaders.actor r pid)).length then
        ShardReaders.segment tma r rows cols pid
      else idle (ShardReaders.actor r pid) := by
  simp [launch, ShardReaders.actor, Agent.rankOf, r.isLt]

private theorem actor_script_len (rows cols pid : Nat) (r : Fin 4) :
    (script rows cols pid (ShardReaders.actor r pid)).length = if pid = 0 then 2 else 1 := by
  by_cases hpid : pid = 0
  · subst hpid
    have : ShardReaders.actor r 0 = Shard.sender r := rfl
    rw [this, script_sender_zero]; simp
  · rw [script_actor_pos rows cols pid hpid r]; simp [hpid]

private theorem fireHistory {P} {l : Launch P} {a : Agent} {s final : Machine} {es vs}
    (g : FireGroup l a s es final vs) :
    final.history = s.history ++ es.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih, List.append_assoc]

private theorem appendRun {P} {l : Launch P} {s t u : Config P} {cs ds}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons h _ ih => exact .cons h (ih r2)

private theorem transRun {P} {l : Launch P} {s t u : Config P}
    (r1 : ∃ cs, Run l s cs t) (r2 : ∃ ds, Run l t ds u) : ∃ es, Run l s es u :=
  let ⟨cs, h1⟩ := r1; let ⟨ds, h2⟩ := r2; ⟨cs ++ ds, appendRun h1 h2⟩

/-! ## 3. Unconditional script position, `SoundLaunch`, and §5.9 `Call.RunAdmitted` -/

/-- Exact position of an agent `a` along its static event list `evs`. -/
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

private theorem keepAgentPos {tma rows cols pid w} {a : Agent} {s f : Config Nat} {ch}
    (prev : AgentPos (script rows cols pid a) a (agentEvents a s.history) (s.pc a))
    (one : step (launch tma rows cols pid w) s ch f) :
    AgentPos (script rows cols pid a) a (agentEvents a f.history) (f.pc a) := by
  cases one with
  | @segment actor pc seg mem atPC _ _ _ _ =>
    by_cases eq : a = actor
    · subst eq
      rw [atPC] at prev
      obtain ⟨_, seen⟩ := prev
      change AgentPos _ _ (agentEvents a (s.history ++ [.segment a _ _])) (Function.update s.pc a _ a)
      rw [Function.update_self, agentEvents_append, agentEvents_segment, List.append_nil]
      simp only [launch]
      cases h : (script rows cols pid a)[pc]? with
      | some e => exact ⟨pc, e, h, rfl, rfl, fun _ => rfl, seen⟩
      | none =>
        have hge : (script rows cols pid a).length ≤ pc := List.getElem?_eq_none_iff.mp h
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

private theorem run_agentPos {tma rows cols pid w init cs f}
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f) (a : Agent) :
    AgentPos (script rows cols pid a) a (agentEvents a f.history) (f.pc a) := by
  have go {s z : Config Nat} {ys} (r : Run (launch tma rows cols pid w) s ys z)
      (h : AgentPos (script rows cols pid a) a (agentEvents a s.history) (s.pc a)) :
      AgentPos (script rows cols pid a) a (agentEvents a z.history) (z.pc a) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepAgentPos h one)
  apply go run
  simp only [Launch.initial, launch, agentEvents, List.filterMap_nil]
  cases ha : isActive pid a
  · exact (script_inactive rows cols pid a ha).symm
  · exact ⟨Nat.zero_le _, rfl⟩

private theorem agentEvents_prefix {tma rows cols pid w init cs f}
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f) (a : Agent) :
    agentEvents a f.history <+: script rows cols pid a := by
  have pos := run_agentPos run a
  cases hpc : f.pc a with
  | none => rw [hpc] at pos; rw [pos]
  | some cur =>
    rw [hpc] at pos
    cases cur with
    | ready pc => rw [pos.2]; exact List.take_prefix _ _
    | waiting x xs k => obtain ⟨pc, _, _, _, _, _, seen⟩ := pos; rw [seen]; exact List.take_prefix _ _

private theorem run_ownership {tma rows cols pid w init cs f}
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f) :
    ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a := by
  let P (s : Config Nat) :=
    (∀ a x xs k, s.pc a = some (.waiting x xs k) → x.actor = a ∧ xs = []) ∧
    (∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a)
  have stepP {s z : Config Nat} {ch} (hp : P s) (one : step (launch tma rows cols pid w) s ch z) : P z := by
    cases one with
    | @segment a pc _ _ _ _ _ _ _ =>
      refine ⟨fun b x xs k hpc => ?_, fun o ho b hprog => ?_⟩
      · by_cases eq : b = a
        · subst eq; simp only [Function.update_self, launch] at hpc
          cases hs : (script rows cols pid b)[pc]? with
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
  have go {s z : Config Nat} {ys} (r : Run (launch tma rows cols pid w) s ys z) (hp : P s) : P z := by
    induction r with
    | nil => exact hp
    | cons one _ ih => exact ih (stepP hp one)
  exact (go run ⟨(fun a _ _ _ h => by simp only [Launch.initial, launch] at h; split_ifs at h <;> cases h),
    (fun _ h => by simp [Launch.initial] at h)⟩).2

private theorem run_proxy_empty_segments {tma rows cols pid w init cs f}
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f) (r : Fin 4) :
    ∀ R W, Occurrence.segment (proxy r.val pid) R W ∈ f.history → R = ∅ ∧ W = ∅ := by
  let P (s : Config Nat) := ∀ R W, Occurrence.segment (proxy r.val pid) R W ∈ s.history → R = ∅ ∧ W = ∅
  have go {s z : Config Nat} {ys} (rr : Run (launch tma rows cols pid w) s ys z) (hp : P s) : P z := by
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

private theorem closed_active (tma : Bool) (rows cols pid : Nat) (w : CellWrites) :
    (launch tma rows cols pid w).Closed (fun a _ => isActive pid a = Bool.true) := by
  refine ⟨fun a pc h => ?_, fun _ _ _ _ _ _ act _ _ => act⟩
  simp only [launch] at h
  cases ha : isActive pid a <;> simp [ha] at h
  rfl

private theorem emits_within_mem {tma rows cols pid w x}
    (hx : (launch tma rows cols pid w).EmitsWithin (fun a _ => isActive pid a = Bool.true) x) :
    isActive pid x.actor = Bool.true ∧ x.event ∈ script rows cols pid x.actor := by
  obtain ⟨a, pc, σ, h, t, k, act, nx, hmem⟩ := hx
  simp only [launch] at nx
  cases he : (script rows cols pid a)[pc]? with
  | none => simp [he] at nx
  | some e =>
    simp only [he, Next.emitGroup.injEq] at nx
    obtain ⟨rfl, rfl, _⟩ := nx
    rw [List.mem_singleton] at hmem; subst hmem
    exact ⟨act, List.mem_of_getElem? he⟩

private theorem non_proxy_quiet {tma rows cols pid w init cs f}
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f)
    {y : Agent × Event} (hy : y ∈ f.trace) (np : ∀ r : Fin 4, y.1 ≠ proxy r.val pid) :
    (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier := by
  have event_cases {x : Emission}
      (hx : (launch tma rows cols pid w).EmitsWithin (fun a _ => isActive pid a = Bool.true) x)
      (nx : ∀ r : Fin 4, x.actor ≠ proxy r.val pid) :
      (∃ r : Fin 4, x.event = .initiate (Shard.packet r (rows * cols))) ∨
      (∃ r : Fin 4, x.event = (book r pid).acquire) := by
    obtain ⟨act, hmem⟩ := emits_within_mem hx
    rcases active_cases act with ⟨r, hr⟩ | ⟨hpid, r, hr⟩ | ⟨r, hr⟩
    · rw [hr] at hmem
      by_cases hpid : pid = 0
      · subst hpid; rw [script_sender_zero] at hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with h | h
        · exact Or.inl ⟨r, h⟩
        · exact Or.inr ⟨r, h⟩
      · rw [script_sender_pos rows cols pid hpid r] at hmem
        rw [List.mem_singleton] at hmem
        exact Or.inl ⟨r, hmem⟩
    · rw [hr, script_actor_pos rows cols pid hpid r, List.mem_singleton] at hmem
      exact Or.inr ⟨r, hmem⟩
    · exact (nx r hr).elim
  rcases Run.sources_within (closed_active tma rows cols pid w) run y hy with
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

private theorem trace_filter_proxy {tma rows cols pid w init cs f}
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f) (r : Fin 4) :
    f.trace.filter (fun y => decide (y.1 = proxy r.val pid)) =
      (agentEvents (proxy r.val pid) f.history).map (proxy r.val pid, ·) := by
  have hown := run_ownership run
  have hnodel : ∀ a t st, Occurrence.delivered a t st ∈ f.history → a ≠ proxy r.val pid := by
    intro a t st hmem eq; subst eq
    have ht : (proxy r.val pid, Event.complete t) ∈ f.trace :=
      List.mem_filterMap.mpr ⟨_, hmem, rfl⟩
    rcases Run.sources_within (closed_active tma rows cols pid w) run _ ht with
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
      (∀ a t st, Occurrence.delivered a t st ∈ h → a ≠ proxy r.val pid) →
      (h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = proxy r.val pid)) =
        (agentEvents (proxy r.val pid) h).map (proxy r.val pid, ·) := by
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
        by_cases hb : x.actor = proxy r.val pid
        · simp [agentEvents, Occurrence.event?, hb]; exact ih'
        · simpa [agentEvents, Occurrence.event?, hb] using ih'
      | delivered a t st =>
        simpa [agentEvents, Occurrence.event?, del a t st (.head _)] using ih'
  exact go f.history hown hnodel

private theorem proxy_plan_roster (tma : Bool) (rows cols pid : Nat) (w : CellWrites) (r : Fin 4) :
    RosterDiscipline (launch tma rows cols pid w)
      ((ranks.map waitFor ++ [arrive, waitAll]).map (proxy r.val pid, ·)) := by
  have hmem : proxy r.val pid ∈ ranks.map (proxy · pid) := by fin_cases r <;> simp [ranks]
  have hrost : (launch tma rows cols pid w).roster (.rendezvous 1) = some (ranks.map (proxy · pid)) := by
    simp [launch]
  have hnodup : (ranks.map (proxy · pid)).Nodup := by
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

/-- Unconditional M2 `RosterDiscipline` on every reachable run of `ShardBarrier.launch`. -/
theorem shard_rosters {tma rows cols pid w init cs f}
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f) :
    RosterDiscipline (launch tma rows cols pid w) f.trace := by
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases px : ∃ r : Fin 4, x = proxy r.val pid
  · obtain ⟨r, rfl⟩ := px
    rw [trace_filter_proxy run r]
    have hpre : agentEvents (proxy r.val pid) f.history <+:
        (ranks.map waitFor ++ [arrive, waitAll]) ++ [(book r pid).release] := by
      have h := agentEvents_prefix run (proxy r.val pid)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    refine RosterDiscipline.of_prefix ?_ (hpre.map _)
    rw [List.map_append]
    exact (proxy_plan_roster tma rows cols pid w r).append_quiet fun y hy => by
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

/-- Unconditional signed `SoundLaunch` for the arbitrary-shard K12 → §5.9 barrier → K13/K14 launch. -/
theorem shard_sound (tma : Bool) (rows cols pid : Nat) (w : CellWrites) :
    SoundLaunch (launch tma rows cols pid w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := by
    intro a pc
    simp only [launch]
    split_ifs with h1 h2
    · exact ShardReaders.footprint tma ⟨a.rankOf, h1⟩ rows cols pid
    · exact Tests.FetchAddObservation.emptySound a
    · exact Tests.FetchAddObservation.emptySound a
  pidLength := by
    intro a c hstart hca
    simp only [launch] at hstart
    cases ha : isActive pid a
    · simp [ha] at hstart
    · rcases active_cases ha with ⟨r, rfl⟩ | ⟨_, r, rfl⟩ | ⟨r, rfl⟩ <;>
        cases hca <;> rfl
  groups := by
    intro a pc s h t k hnext
    simp only [launch] at hnext
    cases he : (script rows cols pid a)[pc]? with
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
  rosters := fun _ _ _ run => shard_rosters run

#axiomsClean shard_sound
#print_trust_assumptions shard_sound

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

/-- §5.9 `HostBarrier.Call.RunAdmitted` holds on every reachable history of the
arbitrary-shard K12 → T06:398 → K13/K14 launch under the registered same-rank
stream-join assumption (`same_rank_stream_join_order`). -/
theorem reachable_admission {tma rows cols pid w init cs f} (r : Fin 4)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f)
    (joins : ∀ k ∈ world pid, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call pid r.val).RunAdmitted (world pid) issued round (launch tma rows cols pid w) f.history := by
  have hown := run_ownership run
  have hmemWorld : ∀ k ∈ world pid, ∃ q : Fin 4, k = call pid q.val := by
    intro k hk
    simp only [world, ranks, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl | rfl
    exacts [⟨0, rfl⟩, ⟨1, rfl⟩, ⟨2, rfl⟩, ⟨3, rfl⟩]
  refine ⟨team_admitted pid r joins, ?_, rfl, ?_, ?_⟩
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : agentEvents (proxy q.val pid) f.history <+:
        (call pid q.val).plan (world pid) issued round ++ [(book q pid).release] := by
      rw [call_plan pid q]
      have h := agentEvents_prefix run (proxy q.val pid)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    constructor
    · intro i a e hit act
      have ho := hown (.issued a e) (List.mem_of_getElem? hit) a rfl
      exact ho.symm.trans act
    · intro i x hit prog bound
      change x.program? = some (proxy q.val pid) at prog
      cases x with
      | delivered => trivial
      | segment a R W =>
        cases Option.some.inj prog
        exact run_proxy_empty_segments run q R W (List.mem_of_getElem? hit)
      | issued a e =>
        cases Option.some.inj prog
        have ho := hown (.issued (proxy q.val pid) e) (List.mem_of_getElem? hit) (proxy q.val pid) rfl
        refine ⟨ho, ?_⟩
        have h := next_agentEvent hit
        obtain ⟨more, eqn⟩ := hpre
        have hlt := (List.getElem?_eq_some_iff.mp h).1
        change (agentEvents (proxy q.val pid) (f.history.take i)).length + 1 <
          ((call pid q.val).plan (world pid) issued round).length at bound
        change ((call pid q.val).plan (world pid) issued round)[(agentEvents (proxy q.val pid) (f.history.take i)).length]? = some e.event
        rw [← List.getElem?_append_left (l₂ := [(book q pid).release]) (by omega),
          ← eqn, List.getElem?_append_left hlt]
        exact h
  · simp [launch, HostBarrier.counter, WorldBarrier.round, world, call]
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : f.trace.filter (fun y => decide (y.1 = proxy q.val pid)) <+:
        ((ranks.map waitFor ++ [arrive, waitAll] ++ [(book q pid).release]).map (proxy q.val pid, ·)) := by
      rw [trace_filter_proxy run q]
      have h := agentEvents_prefix run (proxy q.val pid)
      rw [script_proxy] at h
      exact (by simpa [List.append_assoc] using h : _ <+: _).map _
    have hcnt := List.IsPrefix.countP_le (p := arrivalPred) hpre
    have hquiet : ([(book q pid).release].map (proxy q.val pid, ·)).countP arrivalPred = 0 := by
      simp [arrivalPred, book, CurrentStreamOrder.Bookkeeping.release, Event.bump?]
    have hone : ((ranks.map waitFor ++ [arrive, waitAll] ++ [(book q pid).release]).map (proxy q.val pid, ·)).countP arrivalPred = 1 := by
      rw [List.map_append, List.countP_append, hquiet]
      simp [ranks, waitFor, arrive, waitAll, arrivalPred, Event.bump?]
    rw [hone, List.countP_filter] at hcnt
    simpa only [barrierArrivals, Machine.trace, arrivalPred, Bool.and_comm] using hcnt

#axiomsClean reachable_admission
#print_trust_assumptions reachable_admission

/-! ## 4. Reachable invariant for causal ordering, transfer accounting, and memory -/

private def proxyCount (pid : Nat) (h : History) (r : Fin 4) : Nat :=
  (agentEvents (proxy r.val pid) h).length

private abbrev k12Issued (h : History) (r : Fin 4) : Prop :=
  1 ≤ (agentEvents (Shard.sender r) h).length

private def delCount (rows cols : Nat) (h : History) (r : Fin 4) : Nat :=
  (h.filterMap Occurrence.event?).countP (fun ae => decide (ae.2 = .complete (Shard.packet r (rows * cols))))

private def pendingOf (rows cols : Nat) (s : Config Nat) (r : Fin 4) : Nat :=
  s.pending.countP (fun o => decide (o.transfer = Shard.packet r (rows * cols)))

def readerOcc (tma : Bool) (rows cols pid : Nat) (r : Fin 4) : Occurrence :=
  .segment (ShardReaders.actor r pid) (ShardReaders.reads r (rows * cols))
    (ShardReaders.writes tma r rows cols pid)

/-- Classification of every occurrence in a reachable history of `ShardBarrier.launch`. -/
private inductive HistOcc (tma : Bool) (rows cols pid : Nat) : Occurrence → Prop where
  | idle (a : Agent) (act : isActive pid a = Bool.true) : HistOcc tma rows cols pid (.segment a ∅ ∅)
  | reader (r : Fin 4) : HistOcc tma rows cols pid (readerOcc tma rows cols pid r)
  | issued (a : Agent) (e : Event) (act : isActive pid a = Bool.true) (mem : e ∈ script rows cols pid a) :
      HistOcc tma rows cols pid (.issued a ⟨a, e, .noValue⟩)
  | delivered (r : Fin 4) (start : Nat) :
      HistOcc tma rows cols pid (.delivered (Shard.sender r) (Shard.packet r (rows * cols)) start)

/-- Full reachable invariant from an initial state with zeroed private stream markers. -/
private structure Inv (tma : Bool) (rows cols pid : Nat) (w : CellWrites) (init : DistState)
    (s : Config Nat) : Prop where
  pos : ∀ a, AgentPos (script rows cols pid a) a (agentEvents a s.history) (s.pc a)
  inactive : ∀ a, isActive pid a = Bool.false → s.pc a = none
  histClass : ∀ o ∈ s.history, HistOcc tma rows cols pid o
  pendingClass : ∀ o ∈ s.pending, ∃ r : Fin 4, o = Shard.outstanding r (rows * cols) o.start init
  balance : ∀ r : Fin 4,
    pendingOf rows cols s r + delCount rows cols s.history r =
      if k12Issued s.history r then 1 else 0
  delCntEq : ∀ r : Fin 4,
    Counter.value (launch tma rows cols pid w).initialCount s.trace (.delivered (Shard.sender r)) =
      delCount rows cols s.history r
  rendCntEq :
    Counter.value (launch tma rows cols pid w).initialCount s.trace (.rendezvous 1) =
      (if 5 ≤ proxyCount pid s.history 0 then 1 else 0) +
      (if 5 ≤ proxyCount pid s.history 1 then 1 else 0) +
      (if 5 ≤ proxyCount pid s.history 2 then 1 else 0) +
      (if 5 ≤ proxyCount pid s.history 3 then 1 else 0)
  memMarker : ∀ r : Fin 4,
    (s.mem.cell (marker r)).readAs .nat = some (if 7 ≤ proxyCount pid s.history r then 1 else 0)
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
    (∀ r : Fin 4, p ∉ ShardReaders.writes tma r rows cols pid) →
    s.mem.cell p = init.cell p
  memOut : ∀ r : Fin 4, s.pc (ShardReaders.actor r pid) = none →
    ∀ (σ : DistState) (val : Addr → MemCell),
      (∀ j : Fin (rows * cols), σ.cell (Shard.dest (peer r) (rows * cols) j) = init.cell (Shard.source (peer r) (rows * cols) j)) →
      (∀ j : Fin (rows * cols), σ.cell (slot r (node r) (rows * cols) j) = init.cell (slot r (node r) (rows * cols) j)) →
      values tma r rows cols pid σ = some val →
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
    ∃ r : Fin 4, a = ShardReaders.actor r pid ∧
      R = ShardReaders.reads r (rows * cols) ∧ W = ShardReaders.writes tma r rows cols pid ∧
      s.pc (ShardReaders.actor r pid) = none ∧
      (∀ j, s.history[j]? = some (.segment a R W) → j = i) ∧
      ∃ i_acq, i_acq < i ∧
        s.history[i_acq]? = some (.issued (ShardReaders.actor r pid) (acquire r pid))
  delBeforeWait : ∀ (r k : Fin 4) (i_w : Nat),
    s.history[i_w]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitFor k.val, .noValue⟩) →
    ∃ i_d start, i_d < i_w ∧
      s.history[i_d]? = some (.delivered (Shard.sender k) (Shard.packet k (rows * cols)) start)
  waitBeforeArr : ∀ (r k : Fin 4) (i_a : Nat),
    s.history[i_a]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, arrive, .noValue⟩) →
    ∃ i_w, i_w < i_a ∧
      s.history[i_w]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitFor k.val, .noValue⟩)
  arrBeforeGe4 : ∀ (r : Fin 4) (i_g : Nat),
    s.history[i_g]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitAll, .noValue⟩) →
    ∀ k : Fin 4, ∃ i_a, i_a < i_g ∧
      s.history[i_a]? = some (.issued (proxy k.val pid) ⟨proxy k.val pid, arrive, .noValue⟩)
  ge4BeforeRel : ∀ (r : Fin 4) (i_rel : Nat),
    s.history[i_rel]? = some (.issued (proxy r.val pid) (release r pid)) →
    ∃ i_g, i_g < i_rel ∧
      s.history[i_g]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitAll, .noValue⟩)
  relBeforeAcq : ∀ (r : Fin 4) (i_acq : Nat),
    s.history[i_acq]? = some (.issued (ShardReaders.actor r pid) (acquire r pid)) →
    ∃ i_rel, i_rel < i_acq ∧
      s.history[i_rel]? = some (.issued (proxy r.val pid) (release r pid))

/-! ### Helper lemmas for preserving `Inv` -/

private theorem script_nodup (rows cols pid : Nat) (a : Agent) :
    (script rows cols pid a).Nodup := by
  by_cases ha : isActive pid a = Bool.true
  · rcases active_cases ha with ⟨r, rfl⟩ | ⟨hpid, r, rfl⟩ | ⟨r, rfl⟩
    · by_cases hpid : pid = 0
      · subst hpid; rw [script_sender_zero]
        simp [book, CurrentStreamOrder.Bookkeeping.acquire]
      · rw [script_sender_pos rows cols pid hpid r]; simp
    · rw [script_actor_pos rows cols pid hpid r]; simp
    · rw [script_proxy]
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release,
        WorldBarrier.issuer, Agent.cta.injEq, Cta.mk.injEq]
  · rw [script_inactive rows cols pid a (Bool.eq_false_iff.mpr ha)]; simp

private theorem issued_mem_of_agentEvents {tma rows cols pid} {a : Agent} {e : Event} {h : History}
    (hcls : ∀ o ∈ h, HistOcc tma rows cols pid o)
    (hm : e ∈ agentEvents a h) :
    ∃ (i : Nat), h[i]? = some (Occurrence.issued a ⟨a, e, .noValue⟩) := by
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hm
  cases hcls o ho with
  | idle => simp at he
  | reader => simp [readerOcc] at he
  | delivered => simp at he
  | issued b ev _ _ =>
    simp only at he
    split_ifs at he with hba
    · subst hba
      simp only [Option.some.injEq] at he; subst he
      obtain ⟨i, hlt, hget⟩ := List.mem_iff_getElem.mp ho
      exact ⟨i, List.getElem?_eq_some_iff.mpr ⟨hlt, hget⟩⟩

private theorem agentEvents_mem_of_issued {a : Agent} {e : Event} {h : History} {i : Nat}
    (hi : h[i]? = some (Occurrence.issued a ⟨a, e, .noValue⟩)) :
    e ∈ agentEvents a h :=
  List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, by simp⟩

private theorem del_exists_of_delCount_pos {tma rows cols pid} {h : History} {r : Fin 4}
    (hcls : ∀ o ∈ h, HistOcc tma rows cols pid o)
    (hpos : 0 < delCount rows cols h r) :
    ∃ (i start : Nat), h[i]? = some (Occurrence.delivered (Shard.sender r) (Shard.packet r (rows * cols)) start) := by
  obtain ⟨ae, hae, hdec⟩ := List.countP_pos_iff.mp hpos
  have hev : ae.2 = .complete (Shard.packet r (rows * cols)) := of_decide_eq_true hdec
  obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hae
  cases hcls o ho with
  | idle => simp [Occurrence.event?] at hoe
  | reader => simp [readerOcc, Occurrence.event?] at hoe
  | issued b ev act mem =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe
    rw [← hoe] at hev
    rcases active_cases act with ⟨q, rfl⟩ | ⟨hpid, q, rfl⟩ | ⟨q, rfl⟩
    · by_cases hpid : pid = 0
      · subst hpid; rw [script_sender_zero] at mem
        simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
        rcases mem with h | h <;> rw [h] at hev <;> cases hev
      · rw [script_sender_pos rows cols pid hpid q] at mem
        rw [List.mem_singleton] at mem; rw [mem] at hev; cases hev
    · rw [script_actor_pos rows cols pid hpid q, List.mem_singleton] at mem
      rw [mem] at hev; simp [book, CurrentStreamOrder.Bookkeeping.acquire] at hev
    · rw [script_proxy] at mem
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
      rcases mem with h | h | h | h | h | h | h <;> rw [h] at hev <;> cases hev
  | delivered q start =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe
    rw [← hoe] at hev
    have hq : q = r := packet_inj (Event.complete.inj hev)
    subst hq
    obtain ⟨i, hlt, hget⟩ := List.mem_iff_getElem.mp ho
    exact ⟨i, start, List.getElem?_eq_some_iff.mpr ⟨hlt, hget⟩⟩

private theorem delCount_append_non_del {rows cols} (h : History) (o : Occurrence) (r : Fin 4)
    (hnd : ∀ a, o.event? ≠ some (a, .complete (Shard.packet r (rows * cols)))) :
    delCount rows cols (h ++ [o]) r = delCount rows cols h r := by
  unfold delCount
  rw [List.filterMap_append, List.countP_append]
  cases ho : o.event? with
  | none => simp [ho]
  | some ae =>
    have hne : ae.2 ≠ .complete (Shard.packet r (rows * cols)) := by
      intro eq; exact hnd ae.1 (by rw [ho, ← eq])
    simp [ho, hne]

private theorem delCount_append_del_self {rows cols} (h : History) (r : Fin 4) (start : Nat) :
    delCount rows cols (h ++ [.delivered (Shard.sender r) (Shard.packet r (rows * cols)) start]) r =
      delCount rows cols h r + 1 := by
  unfold delCount
  rw [List.filterMap_append, List.countP_append]
  simp [Occurrence.event?]

private theorem delCount_append_del_other {rows cols} (h : History) {r q : Fin 4} (hne : q ≠ r) (start : Nat) :
    delCount rows cols (h ++ [.delivered (Shard.sender q) (Shard.packet q (rows * cols)) start]) r =
      delCount rows cols h r := by
  apply delCount_append_non_del
  intro a eq
  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.complete.injEq] at eq
  exact hne (packet_inj eq.2)

private theorem counter_val_append_non_bump {tma rows cols pid w} (h : History) (o : Occurrence) (c : Counter)
    (hnb : ∀ ae, o.event? = some ae → ∀ b, ae.2.bump? = some b → b.counter ≠ c) :
    Counter.value (launch tma rows cols pid w).initialCount ((h ++ [o]).filterMap Occurrence.event?) c =
      Counter.value (launch tma rows cols pid w).initialCount (h.filterMap Occurrence.event?) c := by
  simp only [Counter.value, List.filterMap_append, List.foldl_append]
  cases ho : o.event? with
  | none => simp [ho]
  | some ae =>
    simp only [List.filterMap_cons, List.filterMap_nil, ho, List.foldl_cons, List.foldl_nil]
    cases hb : ae.2.bump? with
    | none => rfl
    | some b => simp [hnb ae ho b hb]

private theorem mem_reads_iff (r : Fin 4) (size : Nat) (p : Addr) :
    p ∈ ShardReaders.reads r size ↔
      (∃ j : Fin size, p = slot r (node r) size j) ∨
      (∃ j : Fin size, p = Shard.dest (peer r) size j) := by
  constructor
  · rintro ⟨hsp, hreg, hoff⟩
    cases p with | mk sp reg off =>
      simp only at hsp hreg hoff; subst hsp; subst hreg
      by_cases hlt : off < size
      · by_cases hn : (node r).val = 0
        · left; refine ⟨⟨off, hlt⟩, ?_⟩; simp [slot, hn]
        · have hn1 : (node r).val = 1 := by have := (node r).isLt; omega
          have ho0 : (other (node r)).val = 0 := by simp [other, hn1]
          right; refine ⟨⟨off, hlt⟩, ?_⟩; rw [ShardReaders.peer_dest]; simp [slot, ho0]
      · have hlt' : off - size < size := by omega
        by_cases hn : (node r).val = 0
        · have ho1 : (other (node r)).val = 1 := by simp [other, hn]
          right; refine ⟨⟨off - size, hlt'⟩, ?_⟩
          rw [ShardReaders.peer_dest]; simp [slot, ho1]; omega
        · have hn1 : (node r).val = 1 := by have := (node r).isLt; omega
          left; refine ⟨⟨off - size, hlt'⟩, ?_⟩; simp [slot, hn1]; omega
  · rintro (⟨j, rfl⟩ | ⟨j, rfl⟩)
    · refine ⟨rfl, rfl, ?_⟩
      change (node r).val * size + j.val < 2 * size
      have := (node r).isLt; have := j.isLt
      calc (node r).val * size + j.val
          < (node r).val * size + size := Nat.add_lt_add_left j.isLt _
        _ = ((node r).val + 1) * size := by rw [Nat.succ_mul]
        _ ≤ 2 * size := Nat.mul_le_mul_right size (by omega)
    · rw [ShardReaders.peer_dest]
      refine ⟨rfl, rfl, ?_⟩
      change (other (node r)).val * size + j.val < 2 * size
      have := (other (node r)).isLt; have := j.isLt
      calc (other (node r)).val * size + j.val
          < (other (node r)).val * size + size := Nat.add_lt_add_left j.isLt _
        _ = ((other (node r)).val + 1) * size := by rw [Nat.succ_mul]
        _ ≤ 2 * size := Nat.mul_le_mul_right size (by omega)

private theorem bound_values_eq {tma r rows cols pid} {s t : DistState}
    (agree : DistState.AgreesOn (ShardReaders.reads r (rows * cols)) s t) :
    values tma r rows cols pid s = values tma r rows cols pid t := by
  have hst : ShardReaders.sourceState tma r rows cols pid s =
      ShardReaders.sourceState tma r rows cols pid t := by
    unfold ShardReaders.sourceState
    congr 1
    funext reg k
    split
    next h => rw [agree _ ⟨rfl, h⟩]
    next => rfl
  simp [values, ShardReaders.execute, hst]

private theorem writes_ne_marker (tma : Bool) (r q : Fin 4) (rows cols pid : Nat) :
    marker q ∉ ShardReaders.writes tma r rows cols pid := by
  rintro ⟨_, _, h⟩
  exact (by decide : ("T06.final.stream" : RegionName) ≠ "output") (congrArg Addr.region h)

private theorem writes_ne_source (tma : Bool) (r q : Fin 4) (rows cols pid : Nat) (j : Nat) :
    Shard.source q (rows * cols) j ∉ ShardReaders.writes tma r rows cols pid := by
  rintro ⟨_, _, h⟩
  exact (by decide : ("rs_per_node" : RegionName) ≠ "output") (congrArg Addr.region h)

private theorem writes_ne_slot (tma : Bool) (r q : Fin 4) (n : Fin 2) (rows cols pid : Nat) (j : Nat) :
    slot q n (rows * cols) j ∉ ShardReaders.writes tma r rows cols pid := by
  rintro ⟨_, _, h⟩
  exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region h)

private theorem writes_ne_dest (tma : Bool) (r q : Fin 4) (rows cols pid : Nat) (j : Nat) :
    Shard.dest q (rows * cols) j ∉ ShardReaders.writes tma r rows cols pid := by
  rintro ⟨_, _, h⟩
  exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region h)

private theorem writes_disjoint_rank (tma : Bool) {r q : Fin 4} (hne : r ≠ q) (rows cols pid : Nat)
    {p : Addr} (hp : p ∈ ShardReaders.writes tma q rows cols pid) :
    p ∉ ShardReaders.writes tma r rows cols pid := by
  obtain ⟨_, _, rfl⟩ := hp
  rintro ⟨_, _, h⟩
  exact hne (Fin.ext (Space.global.inj (congrArg Addr.space h)).symm)

private theorem proxy_events_before {tma rows cols pid w init s}
    (inv : Inv tma rows cols pid w init s) (r : Fin 4) {idx : Nat}
    (hge : idx + 1 ≤ proxyCount pid s.history r) :
    ∃ (i : Nat), s.history[i]? = some (Occurrence.issued (proxy r.val pid)
      ⟨proxy r.val pid, (ranks.map waitFor ++ [arrive, waitAll, (book r pid).release])[idx]?.getD arrive, .noValue⟩) := by
  have hpre : agentEvents (proxy r.val pid) s.history <+:
      ranks.map waitFor ++ [arrive, waitAll, (book r pid).release] := by
    have pos := inv.pos (proxy r.val pid)
    rw [script_proxy] at pos
    cases hpc : s.pc (proxy r.val pid) with
    | none => rw [hpc] at pos; rw [pos]
    | some cur =>
      rw [hpc] at pos
      cases cur with
      | ready pc => rw [pos.2]; exact List.take_prefix _ _
      | waiting x xs k => obtain ⟨pc, _, _, _, _, _, seen⟩ := pos; rw [seen]; exact List.take_prefix _ _
  obtain ⟨tail, heq⟩ := hpre
  have hlt : idx < (agentEvents (proxy r.val pid) s.history).length := hge
  have hget : (ranks.map waitFor ++ [arrive, waitAll, (book r pid).release])[idx]? =
      some (agentEvents (proxy r.val pid) s.history)[idx] := by
    rw [← heq, List.getElem?_append_left hlt, List.getElem?_eq_getElem hlt]
  rw [hget, Option.getD_some]
  exact issued_mem_of_agentEvents inv.histClass (List.getElem_mem hlt)

private theorem append_getElem?_cases {α} {xs : List α} {x y : α} {i : Nat}
    (h : (xs ++ [x])[i]? = some y) :
    (i < xs.length ∧ xs[i]? = some y) ∨ (i = xs.length ∧ x = y) := by
  by_cases hlt : i < xs.length
  · rw [List.getElem?_append_left hlt] at h; exact Or.inl ⟨hlt, h⟩
  · have hbd := (List.getElem?_eq_some_iff.mp h).1
    simp only [List.length_append, List.length_cons, List.length_nil] at hbd
    have heq : i = xs.length := by omega
    subst heq
    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at h
    exact Or.inr ⟨rfl, Option.some.inj h⟩

private theorem getElem?_append_old {α} {xs : List α} {x y : α} {i : Nat}
    (h : xs[i]? = some y) : (xs ++ [x])[i]? = some y := by
  rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp h).1]; exact h

private theorem inv_initial (tma : Bool) (rows cols pid : Nat) (w : CellWrites) (init : DistState)
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0) :
    Inv tma rows cols pid w init ((launch tma rows cols pid w).initial init) where
  pos a := by
    simp only [Launch.initial, launch, agentEvents, List.filterMap_nil]
    cases ha : isActive pid a
    · exact (script_inactive rows cols pid a ha).symm
    · exact ⟨Nat.zero_le _, rfl⟩
  inactive a ha := by simp [Launch.initial, launch, ha]
  histClass _ h := by simp [Launch.initial] at h
  pendingClass _ h := by simp [Launch.initial] at h
  balance r := by simp [pendingOf, delCount, k12Issued, Launch.initial, agentEvents]
  delCntEq r := by simp [delCount, Launch.initial, Launch.initialCount, Machine.trace, Counter.value, launch]
  rendCntEq := by simp [proxyCount, Launch.initial, Launch.initialCount, Machine.trace, Counter.value, launch, agentEvents]
  memMarker r := by simp [proxyCount, Launch.initial, agentEvents, fresh r]
  memSrc _ _ := rfl
  memOwn _ _ := rfl
  memDst r j := by simp [delCount, Launch.initial]
  memFrame _ _ _ _ := rfl
  memOut r hpc := by simp [Launch.initial, launch, active_actor] at hpc
  uniqDel _ _ _ _ _ hi := by simp [Launch.initial] at hi
  uniqIssued _ _ _ _ hi := by simp [Launch.initial] at hi
  nonemptySeg _ _ _ _ hi := by simp [Launch.initial] at hi
  delBeforeWait _ _ _ hi := by simp [Launch.initial] at hi
  waitBeforeArr _ _ _ hi := by simp [Launch.initial] at hi
  arrBeforeGe4 _ _ hi := by simp [Launch.initial] at hi
  ge4BeforeRel _ _ hi := by simp [Launch.initial] at hi
  relBeforeAcq _ _ hi := by simp [Launch.initial] at hi

private theorem inv_step {tma rows cols pid w init s f ch}
    (inv : Inv tma rows cols pid w init s)
    (one : step (launch tma rows cols pid w) s ch f) :
    Inv tma rows cols pid w init f := by
  have hpos' : ∀ a, AgentPos (script rows cols pid a) a (agentEvents a f.history) (f.pc a) :=
    fun a => keepAgentPos (inv.pos a) one
  have hinact' : ∀ a, isActive pid a = Bool.false → f.pc a = none := by
    intro a ha
    cases one with
    | @segment b _ _ _ atPC _ _ _ _ =>
      by_cases eq : a = b
      · subst eq; rw [inv.inactive a ha] at atPC; cases atPC
      · exact (Function.update_of_ne eq _ _).trans (inv.inactive a ha)
    | @fire b _ _ _ _ _ atPC _ _ =>
      by_cases eq : a = b
      · subst eq; rw [inv.inactive a ha] at atPC; cases atPC
      · exact (Function.update_of_ne eq _ _).trans (inv.inactive a ha)
    | deliver => exact inv.inactive a ha
  cases one with
  | @segment a pc seg mem atPC code own access ran =>
    let f : Config Nat := { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((launch tma rows cols pid w).program a).next pc s.mem).cursor }
    have hact : isActive pid a = Bool.true := by
      cases ha : isActive pid a
      · rw [inv.inactive a ha] at atPC; cases atPC
      · rfl
    have hhist_eq : f.history = s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)] := rfl
    have hpc_eq : f.pc = Function.update s.pc a (((launch tma rows cols pid w).program a).next pc s.mem).cursor := rfl
    have hae_eq : ∀ b, agentEvents b f.history = agentEvents b s.history := fun b => by
      rw [hhist_eq, agentEvents_append, agentEvents_segment, List.append_nil]
    have hdel_eq : ∀ r, delCount rows cols f.history r = delCount rows cols s.history r := fun r =>
      delCount_append_non_del s.history _ r (fun _ h => by simp [Occurrence.event?] at h)
    have htr_eq : f.trace = s.trace := by
      change (s.history ++ [Occurrence.segment a _ _]).filterMap Occurrence.event? = s.history.filterMap Occurrence.event?
      simp [Occurrence.event?]
    by_cases hread : ∃ r : Fin 4, a = ShardReaders.actor r pid ∧
        pc = (script rows cols pid (ShardReaders.actor r pid)).length
    · obtain ⟨r, rfl, rfl⟩ := hread
      have hseg : seg = ShardReaders.segment tma r rows cols pid := by
        rw [code, actor_segment_eq, if_pos rfl]
      subst hseg
      have hfin : ((launch tma rows cols pid w).program (ShardReaders.actor r pid)).next
          (script rows cols pid (ShardReaders.actor r pid)).length s.mem = .finish := by
        simp [launch]
      have hpc_r : f.pc (ShardReaders.actor r pid) = none := by
        rw [hpc_eq, Function.update_self, hfin]; rfl
      have hpc_ne : ∀ b, b ≠ ShardReaders.actor r pid → f.pc b = s.pc b := fun b hne => by
        rw [hpc_eq, Function.update_of_ne hne]
      have hacq_mem : (book r pid).acquire ∈ agentEvents (ShardReaders.actor r pid) s.history := by
        have hp := inv.pos (ShardReaders.actor r pid)
        rw [atPC] at hp
        rw [hp.2, List.take_length]
        by_cases hpid : pid = 0
        · subst hpid
          have : ShardReaders.actor r 0 = Shard.sender r := rfl
          rw [this, script_sender_zero]; simp
        · rw [script_actor_pos rows cols pid hpid r]; simp
      obtain ⟨i_acq, hi_acq⟩ := issued_mem_of_agentEvents inv.histClass hacq_mem
      have hdel_peer : delCount rows cols s.history (peer r) = 1 := by
        obtain ⟨i_rel, _, hi_rel⟩ := inv.relBeforeAcq r i_acq hi_acq
        obtain ⟨i_g, _, hi_g⟩ := inv.ge4BeforeRel r i_rel hi_rel
        obtain ⟨i_a, _, hi_a⟩ := inv.arrBeforeGe4 r i_g hi_g r
        obtain ⟨i_w, _, hi_w⟩ := inv.waitBeforeArr r (peer r) i_a hi_a
        obtain ⟨i_d, start, _, hi_d⟩ := inv.delBeforeWait r (peer r) i_w hi_w
        have hpos_d : 0 < delCount rows cols s.history (peer r) :=
          List.countP_pos_iff.mpr ⟨_, List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi_d, rfl⟩, by simp⟩
        have hle := inv.balance (peer r)
        split_ifs at hle <;> omega
      simp only [ShardReaders.segment, tileAction] at ran
      cases hval : values tma r rows cols pid s.mem with
      | none => simp [hval] at ran
      | some val =>
        simp only [hval, Option.map_some, Option.some.injEq] at ran
        have hmem_eq : mem = paint s.mem (ShardReaders.writes tma r rows cols pid) val := ran.symm
        have hcell_out : ∀ p ∈ ShardReaders.writes tma r rows cols pid, mem.cell p = val p := by
          intro p hp; rw [hmem_eq]; simp [paint, hp]
        have hcell_away : ∀ p, p ∉ ShardReaders.writes tma r rows cols pid → mem.cell p = s.mem.cell p := by
          intro p hp; rw [hmem_eq]; simp [paint, hp]
        have hno_old_ne : ∀ (i : Nat) R W, (R ≠ ∅ ∨ W ≠ ∅) →
            s.history[i]? ≠ some (Occurrence.segment (ShardReaders.actor r pid) R W) := by
          intro i R W hne hi
          obtain ⟨q, hact_q, _, _, hdone, _, _⟩ := inv.nonemptySeg i _ R W hi hne
          have hqr : r = q := actor_inj hact_q
          subst hqr; rw [atPC] at hdone; cases hdone
        refine ⟨hpos', hinact', ?_, inv.pendingClass, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
          ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro o ho
          rcases List.mem_append.mp ho with ho | ho
          · exact inv.histClass o ho
          · rw [List.mem_singleton] at ho; subst ho; exact .reader r
        · intro q
          change pendingOf rows cols s q + delCount rows cols _ q = if k12Issued _ q then 1 else 0
          rw [delCount_append_non_del s.history _ q (fun _ h => by simp [Occurrence.event?] at h)]
          unfold k12Issued
          rw [agentEvents_append, agentEvents_segment, List.append_nil]
          exact inv.balance q
        · intro q; rw [htr_eq, hdel_eq]; exact inv.delCntEq q
        · rw [htr_eq]
          simp only [proxyCount, agentEvents_append, agentEvents_segment, List.append_nil]
          exact inv.rendCntEq
        · intro q
          change (mem.cell (marker q)).readAs .nat = _
          rw [hcell_away _ (writes_ne_marker tma r q rows cols pid)]
          simp only [proxyCount, agentEvents_append, agentEvents_segment, List.append_nil]
          exact inv.memMarker q
        · intro q j
          change mem.cell _ = _
          rw [hcell_away _ (writes_ne_source tma r q rows cols pid _)]
          exact inv.memSrc q j
        · intro q j
          change mem.cell _ = _
          rw [hcell_away _ (writes_ne_slot tma r q (node q) rows cols pid _)]
          exact inv.memOwn q j
        · intro q j
          change mem.cell _ = _
          rw [hcell_away _ (writes_ne_dest tma r q rows cols pid _), hdel_eq]
          exact inv.memDst q j
        · intro p hm hd hw
          change mem.cell p = _
          rw [hcell_away p (hw r)]
          exact inv.memFrame p hm hd hw
        · intro q hq σ val' hdst hown hval' p hp
          by_cases hqr : q = r
          · subst hqr
            have hagree : DistState.AgreesOn (ShardReaders.reads q (rows * cols)) s.mem σ := by
              intro addr haddr
              rcases (mem_reads_iff q (rows * cols) addr).mp haddr with ⟨j, rfl⟩ | ⟨j, rfl⟩
              · rw [inv.memOwn q j, hown j]
              · rw [inv.memDst (peer q) j, if_pos hdel_peer, hdst j]
            rw [bound_values_eq hagree, hval'] at hval
            cases hval
            exact hcell_out p hp
          · have hpc_q : s.pc (ShardReaders.actor q pid) = none := by
              rw [hpc_ne _ (fun eq => hqr (actor_inj eq))] at hq; exact hq
            change mem.cell p = val' p
            rw [hcell_away p (writes_disjoint_rank tma (Ne.symm hqr) rows cols pid hp)]
            exact inv.memOut q hpc_q σ val' hdst hown hval' p hp
        · intro q i j si sj hi hj
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
          · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
            · exact inv.uniqDel q i j si sj hi hj
            · cases hbad
          · cases hbad
        · intro b e i j hi hj
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
          · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
            · exact inv.uniqIssued b e i j hi hj
            · cases hbad
          · cases hbad
        · intro i b R W hi hne
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
          · obtain ⟨q, rfl, rfl, rfl, hdone, huniq, ia, lt, hia⟩ := inv.nonemptySeg i b R W hi hne
            have hqr : q ≠ r := by rintro rfl; rw [atPC] at hdone; cases hdone
            refine ⟨q, rfl, rfl, rfl, by rw [hpc_ne _ (fun eq => hqr (actor_inj eq))]; exact hdone, ?_,
              ia, lt, getElem?_append_old hia⟩
            intro j hj
            rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
            · exact huniq j hj
            · simp only [Occurrence.segment.injEq] at hbad
              exact (hqr (actor_inj hbad.1).symm).elim
          · simp only [Occurrence.segment.injEq] at hnew
            obtain ⟨rfl, rfl, rfl⟩ := hnew
            refine ⟨r, rfl, rfl, rfl, hpc_r, ?_, i_acq, (List.getElem?_eq_some_iff.mp hi_acq).1,
              getElem?_append_old hi_acq⟩
            intro j hj
            rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨rfl, _⟩
            · exact (hno_old_ne j _ _ hne hj).elim
            · rfl
        · intro q k i hi
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
          · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k i hi
            exact ⟨id, st, lt, getElem?_append_old hid⟩
          · cases hbad
        · intro q k i hi
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
          · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k i hi
            exact ⟨iw, lt, getElem?_append_old hiw⟩
          · cases hbad
        · intro q i hi k
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
          · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k
            exact ⟨ia, lt, getElem?_append_old hia⟩
          · cases hbad
        · intro q i hi
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
          · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi
            exact ⟨ig, lt, getElem?_append_old hig⟩
          · cases hbad
        · intro q i hi
          rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
          · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi
            exact ⟨ir, lt, getElem?_append_old hir⟩
          · cases hbad
    · -- Idle segment
      have hseg : seg = idle a := by
        rw [code]; simp only [launch]
        split_ifs with hr hmatch
        · exact (hread ⟨⟨a.rankOf, hr⟩, hmatch.1, by rw [← hmatch.1]; exact hmatch.2⟩).elim
        · rfl
        · rfl
      subst hseg
      have hmem : mem = s.mem := Option.some.inj ran.symm
      subst hmem
      have hnot_actor_finish : ∀ q : Fin 4, f.pc (ShardReaders.actor q pid) = none →
          s.pc (ShardReaders.actor q pid) = none := by
        intro q hq
        by_cases hqa : ShardReaders.actor q pid = a
        · subst hqa
          rw [hpc_eq, Function.update_self] at hq
          have hpos_a := inv.pos (ShardReaders.actor q pid)
          rw [atPC] at hpos_a
          simp only [launch] at hq
          cases he : (script rows cols pid (ShardReaders.actor q pid))[pc]? with
          | some e => simp [he, Next.cursor] at hq
          | none =>
            have hge := List.getElem?_eq_none_iff.mp he
            exact (hread ⟨q, rfl, Nat.le_antisymm hpos_a.1 hge⟩).elim
        · rw [hpc_eq, Function.update_of_ne hqa] at hq; exact hq
      have hkeep_none : ∀ q : Fin 4, s.pc (ShardReaders.actor q pid) = none →
          f.pc (ShardReaders.actor q pid) = none := by
        intro q hq
        by_cases hqa : ShardReaders.actor q pid = a
        · subst hqa; rw [hq] at atPC; cases atPC
        · rw [hpc_eq, Function.update_of_ne hqa]; exact hq
      have hhist_idle : f.history = s.history ++ [.segment a ∅ ∅] := rfl
      refine ⟨hpos', hinact', ?_, inv.pendingClass, ?_, ?_, ?_, ?_, inv.memSrc, inv.memOwn, ?_,
        inv.memFrame, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro o ho
        rcases List.mem_append.mp ho with ho | ho
        · exact inv.histClass o ho
        · rw [List.mem_singleton] at ho; subst ho; exact .idle a hact
      · intro q
        change pendingOf rows cols s q + delCount rows cols f.history q = if k12Issued f.history q then 1 else 0
        rw [hdel_eq]
        have hki : k12Issued f.history q ↔ k12Issued s.history q := by unfold k12Issued; rw [hae_eq]
        by_cases h : k12Issued s.history q
        · rw [if_pos (hki.mpr h)]; have hb := inv.balance q; rw [if_pos h] at hb; exact hb
        · rw [if_neg (fun hh => h (hki.mp hh))]; have hb := inv.balance q; rw [if_neg h] at hb; exact hb
      · intro q; rw [htr_eq, hdel_eq]; exact inv.delCntEq q
      · change Counter.value _ f.trace _ = _
        rw [htr_eq]
        have hpe : ∀ q, proxyCount pid f.history q = proxyCount pid s.history q := fun q => by
          unfold proxyCount; rw [hae_eq]
        change Counter.value _ s.trace _ =
          (if 5 ≤ proxyCount pid f.history 0 then 1 else 0) +
          (if 5 ≤ proxyCount pid f.history 1 then 1 else 0) +
          (if 5 ≤ proxyCount pid f.history 2 then 1 else 0) +
          (if 5 ≤ proxyCount pid f.history 3 then 1 else 0)
        simp only [hpe]; exact inv.rendCntEq
      · intro q
        change (s.mem.cell (marker q)).readAs .nat = some (if 7 ≤ proxyCount pid f.history q then 1 else 0)
        simp only [proxyCount, hae_eq]; exact inv.memMarker q
      · intro q j; rw [hdel_eq]; exact inv.memDst q j
      · intro q hq; exact inv.memOut q (hnot_actor_finish q hq)
      · intro q i j si sj hi hj
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
          · exact inv.uniqDel q i j si sj hi hj
          · cases hbad
        · cases hbad
      · intro b e i j hi hj
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
          · exact inv.uniqIssued b e i j hi hj
          · cases hbad
        · cases hbad
      · intro i b R W hi hne
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hnew⟩
        · obtain ⟨q, rfl, rfl, rfl, hdone, huniq, ia, lt, hia⟩ := inv.nonemptySeg i b R W hi hne
          refine ⟨q, rfl, rfl, rfl, hkeep_none q hdone, ?_, ia, lt, getElem?_append_old hia⟩
          intro j hj
          rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
          · exact huniq j hj
          · simp only [Occurrence.segment.injEq] at hbad
            obtain ⟨_, hR, hW⟩ := hbad
            rcases hne with hne | hne
            · exact (hne hR.symm).elim
            · exact (hne hW.symm).elim
        · simp only [Occurrence.segment.injEq] at hnew
          obtain ⟨_, hR, hW⟩ := hnew
          rcases hne with hne | hne
          · exact (hne hR.symm).elim
          · exact (hne hW.symm).elim
      · intro q k i hi
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k i hi
          exact ⟨id, st, lt, getElem?_append_old hid⟩
        · cases hbad
      · intro q k i hi
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k i hi
          exact ⟨iw, lt, getElem?_append_old hiw⟩
        · cases hbad
      · intro q i hi k
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k
          exact ⟨ia, lt, getElem?_append_old hia⟩
        · cases hbad
      · intro q i hi
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi
          exact ⟨ig, lt, getElem?_append_old hig⟩
        · cases hbad
      · intro q i hi
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi
          exact ⟨ir, lt, getElem?_append_old hir⟩
        · cases hbad
  | @fire a x xs k final vs atPC own grp =>
    let f : Config Nat := { toMachine := final, pc := Function.update s.pc a (some (.ready (k vs))) }
    have hact : isActive pid a = Bool.true := by
      cases ha : isActive pid a
      · rw [inv.inactive a ha] at atPC; cases atPC
      · rfl
    have hpos_a := inv.pos a
    rw [atPC] at hpos_a
    obtain ⟨pc, e, atCode, rfl, rfl, hk, hseen⟩ := hpos_a
    cases grp with
    | cons acc free ord fire1 tail =>
      cases tail
      have hhist_eq : f.history = s.history ++ [.issued a ⟨a, e, .noValue⟩] := by
        change (s.history ++ [.issued a ⟨a, e, .noValue⟩]) = _; rfl
      have hpc_eq : f.pc = Function.update s.pc a (some (.ready (pc + 1))) := by
        change Function.update s.pc a (some (.ready (k _))) = _
        rw [hk]
      have hkeep_actor_none : ∀ q : Fin 4, f.pc (ShardReaders.actor q pid) = none ↔
          s.pc (ShardReaders.actor q pid) = none := by
        intro q
        by_cases eq : ShardReaders.actor q pid = a
        · subst eq; rw [hpc_eq, Function.update_self, atPC]; simp
        · rw [hpc_eq, Function.update_of_ne eq]
      have hae_self : agentEvents a f.history = agentEvents a s.history ++ [e] := by
        rw [hhist_eq, agentEvents_append, agentEvents_issued_self]
      have hae_other : ∀ b, b ≠ a → agentEvents b f.history = agentEvents b s.history := fun b hne => by
        rw [hhist_eq, agentEvents_append, agentEvents_issued_ne (Ne.symm hne), List.append_nil]
      have hnot_seen : e ∉ agentEvents a s.history := by
        rw [hseen]
        have hnd := script_nodup rows cols pid a
        have hlt := (List.getElem?_eq_some_iff.mp atCode).1
        have hget := (List.getElem?_eq_some_iff.mp atCode).2
        intro hmem
        obtain ⟨j, hjlt, hjget⟩ := List.mem_iff_getElem.mp hmem
        simp only [List.length_take] at hjlt
        have hjlt' : j < pc := by omega
        rw [List.getElem_take] at hjget
        have hjeq := (List.nodup_iff_injective_getElem.mp hnd) (a₁ := ⟨j, by omega⟩) (a₂ := ⟨pc, hlt⟩)
          (hjget.trans hget.symm)
        have : j = pc := congrArg Fin.val hjeq
        omega
      have huniqIss' : ∀ (b : Agent) (ev : Event) (i j : Nat),
          f.history[i]? = some (Occurrence.issued b ⟨b, ev, .noValue⟩) →
          f.history[j]? = some (Occurrence.issued b ⟨b, ev, .noValue⟩) → i = j := by
        intro b ev i j hi hj
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
        · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨rfl, hnew⟩
          · exact inv.uniqIssued b ev i j hi hj
          · simp only [Occurrence.issued.injEq, Emission.mk.injEq] at hnew
            obtain ⟨rfl, _, rfl, _⟩ := hnew
            exact (hnot_seen (agentEvents_mem_of_issued hi)).elim
        · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨rfl, _⟩
          · simp only [Occurrence.issued.injEq, Emission.mk.injEq] at hnew
            obtain ⟨rfl, _, rfl, _⟩ := hnew
            exact (hnot_seen (agentEvents_mem_of_issued hj)).elim
          · rfl
      have hhistClass' : ∀ o ∈ f.history, HistOcc tma rows cols pid o := by
        intro o ho
        rcases List.mem_append.mp ho with ho | ho
        · exact inv.histClass o ho
        · rw [List.mem_singleton] at ho; subst ho
          exact .issued a e hact (List.mem_of_getElem? atCode)
      have huniqDel' : ∀ (q : Fin 4) (i j si sj : Nat),
          f.history[i]? = some (Occurrence.delivered (Shard.sender q) (Shard.packet q (rows * cols)) si) →
          f.history[j]? = some (Occurrence.delivered (Shard.sender q) (Shard.packet q (rows * cols)) sj) → i = j := by
        intro q i j si sj hi hj
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
          · exact inv.uniqDel q i j si sj hi hj
          · cases hbad
        · cases hbad
      have hnonempty' : ∀ (i : Nat) b R W,
          f.history[i]? = some (Occurrence.segment b R W) → (R ≠ ∅ ∨ W ≠ ∅) →
          ∃ q : Fin 4, b = ShardReaders.actor q pid ∧
            R = ShardReaders.reads q (rows * cols) ∧ W = ShardReaders.writes tma q rows cols pid ∧
            f.pc (ShardReaders.actor q pid) = none ∧
            (∀ j, f.history[j]? = some (.segment b R W) → j = i) ∧
            ∃ i_acq, i_acq < i ∧
              f.history[i_acq]? = some (.issued (ShardReaders.actor q pid) (acquire q pid)) := by
        intro i b R W hi hne
        rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
        · obtain ⟨q, rfl, rfl, rfl, hdone, huniq, ia, lt, hia⟩ := inv.nonemptySeg i b R W hi hne
          refine ⟨q, rfl, rfl, rfl, (hkeep_actor_none q).mpr hdone, ?_, ia, lt, getElem?_append_old hia⟩
          intro j hj
          rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
          · exact huniq j hj
          · cases hbad
        · cases hbad
      -- Helper to lift existing causal orders when the new event isn't of that kind
      -- Now split on `active_cases hact` and `pc`.
      rcases active_cases hact with ⟨r, rfl⟩ | ⟨hpid, r, rfl⟩ | ⟨r, rfl⟩
      · -- `a = Shard.sender r`
        by_cases hpc0 : pc = 0
        · -- K12 initiation at pc 0
          subst hpc0
          have he : e = .initiate (Shard.packet r (rows * cols)) := by
            by_cases hpid : pid = 0
            · subst hpid; rw [script_sender_zero] at atCode; exact Option.some.inj atCode.symm
            · rw [script_sender_pos rows cols pid hpid r] at atCode; exact Option.some.inj atCode.symm
          subst he
          cases fire1 with
          | initiate =>
            have hdel_eq : ∀ q, delCount rows cols f.history q = delCount rows cols s.history q := fun q =>
              delCount_append_non_del s.history _ q (fun _ h => by simp [Occurrence.event?] at h)
            have hpc_proxy : ∀ q, proxyCount pid f.history q = proxyCount pid s.history q := fun q => by
              unfold proxyCount; rw [hae_other _ (proxy_ne_sender q r pid)]
            have hnew_pend : (⟨Shard.sender r, Shard.packet r (rows * cols), s.history.length,
                some ((Shard.packet r (rows * cols)).src.map s.mem.cell)⟩ : Outstanding) =
                Shard.outstanding r (rows * cols) s.history.length init := by
              simp only [Shard.outstanding, packet_src, List.map_map, Function.comp_def]
              congr 2
              apply List.map_congr_left
              intro j hj
              exact inv.memSrc r ⟨j, List.mem_range.mp hj⟩
            refine ⟨hpos', hinact', hhistClass', ?_, ?_, ?_, ?_, ?_, inv.memSrc, inv.memOwn, ?_,
              inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · intro o ho
              rcases List.mem_cons.mp ho with rfl | ho
              · exact ⟨r, hnew_pend⟩
              · exact inv.pendingClass o ho
            · intro q
              have hbal := inv.balance q
              by_cases hqr : q = r
              · subst hqr
                have hnot_old : ¬ k12Issued s.history q := by
                  unfold k12Issued; rw [hseen]; simp
                have hnow : k12Issued f.history q := by
                  unfold k12Issued; rw [hae_self, hseen]; simp
                have hpend' : pendingOf rows cols f q = pendingOf rows cols s q + 1 := by
                  change (List.countP _ (_ :: s.pending)) = _
                  simp [pendingOf]
                rw [hpend', hdel_eq q, if_pos hnow]
                rw [if_neg hnot_old] at hbal; omega
              · have hpend' : pendingOf rows cols f q = pendingOf rows cols s q := by
                  change (List.countP _ (_ :: s.pending)) = _
                  have hne : Shard.packet r (rows * cols) ≠ Shard.packet q (rows * cols) :=
                    fun eq => hqr (packet_inj eq).symm
                  simp [pendingOf, hne]
                have hki' : k12Issued f.history q ↔ k12Issued s.history q := by
                  unfold k12Issued; rw [hae_other _ (fun eq => hqr (sender_inj eq))]
                rw [hpend', hdel_eq q]
                by_cases h : k12Issued s.history q
                · rw [if_pos (hki'.mpr h)]; rw [if_pos h] at hbal; exact hbal
                · rw [if_neg (mt hki'.mp h)]; rw [if_neg h] at hbal; exact hbal
            · intro q
              rw [hdel_eq q]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
                simp [Event.bump?] at hb)]
              exact inv.delCntEq q
            · dsimp only [f] at hpc_proxy
              simp only [hpc_proxy]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
                simp [Event.bump?] at hb)]
              exact inv.rendCntEq
            · intro q; dsimp only [f] at hpc_proxy; simp only [hpc_proxy]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k' i hi
                exact ⟨id, st, lt, getElem?_append_old hid⟩
              · exact (proxy_ne_sender q r pid (Occurrence.issued.inj hbad).1.symm).elim
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi
                exact ⟨iw, lt, getElem?_append_old hiw⟩
              · exact (proxy_ne_sender q r pid (Occurrence.issued.inj hbad).1.symm).elim
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'
                exact ⟨ia, lt, getElem?_append_old hia⟩
              · exact (proxy_ne_sender q r pid (Occurrence.issued.inj hbad).1.symm).elim
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi
                exact ⟨ig, lt, getElem?_append_old hig⟩
              · exact (proxy_ne_sender q r pid (Occurrence.issued.inj hbad).1.symm).elim
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi
                exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [acquire, book, CurrentStreamOrder.Bookkeeping.acquire] at hbad
        · -- `pc ≠ 0` on `Shard.sender r`: must be `pid = 0, pc = 1, e = acquire`
          have hpid0 : pid = 0 := by
            by_contra hne
            rw [script_sender_pos rows cols pid hne r] at atCode
            rcases pc with _ | pc <;> simp at hpc0 atCode
          subst hpid0
          rw [script_sender_zero] at atCode
          have hpc1 : pc = 1 := by rcases pc with _ | _ | pc <;> simp at hpc0 atCode; rfl
          subst hpc1
          have he : e = (book r 0).acquire := Option.some.inj atCode.symm
          subst he
          cases fire1 with
          | wait _ _ _ _ _ old hread hen =>
            have hmark := inv.memMarker r
            change (s.mem.cell (marker r)).readAs .nat = some old at hread
            rw [hmark] at hread
            have hold : old = if 7 ≤ proxyCount 0 s.history r then 1 else 0 := (Option.some.inj hread).symm
            have hge7 : 7 ≤ proxyCount 0 s.history r := by
              change 1 ≤ old at hen; split_ifs at hold <;> omega
            obtain ⟨i_rel, hi_rel⟩ := proxy_events_before inv r (idx := 6) hge7
            have hi_rel' : s.history[i_rel]? = some (.issued (proxy r.val 0) (release r 0)) := by
              simpa [ranks, release] using hi_rel
            have hdel_eq : ∀ q, delCount rows cols f.history q = delCount rows cols s.history q := fun q =>
              delCount_append_non_del s.history _ q (fun _ h => by
                simp [Occurrence.event?, book, CurrentStreamOrder.Bookkeeping.acquire] at h)
            have hpc_proxy : ∀ q, proxyCount 0 f.history q = proxyCount 0 s.history q := fun q => by
              unfold proxyCount; rw [hae_other _ (proxy_ne_sender q r 0)]
            refine ⟨hpos', hinact', hhistClass', inv.pendingClass, ?_, ?_, ?_, ?_, inv.memSrc,
              inv.memOwn, ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · intro q
              have hbal := inv.balance q
              by_cases hqr : q = r
              · subst hqr
                have hold_i : k12Issued s.history q := by
                  unfold k12Issued; rw [hseen, script_sender_zero]; simp
                have hnow_i : k12Issued f.history q := by
                  unfold k12Issued; rw [hae_self, hseen, script_sender_zero]; simp
                rw [hdel_eq q, if_pos hnow_i]; rw [if_pos hold_i] at hbal; exact hbal
              · have hki' : k12Issued f.history q ↔ k12Issued s.history q := by
                  unfold k12Issued; rw [hae_other _ (fun eq => hqr (sender_inj eq))]
                rw [hdel_eq q]
                by_cases h : k12Issued s.history q
                · rw [if_pos (hki'.mpr h)]; rw [if_pos h] at hbal; exact hbal
                · rw [if_neg (mt hki'.mp h)]; rw [if_neg h] at hbal; exact hbal
            · intro q
              rw [hdel_eq q]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
                simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb)]
              exact inv.delCntEq q
            · dsimp only [f] at hpc_proxy
              simp only [hpc_proxy]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
                simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb)]
              exact inv.rendCntEq
            · intro q; dsimp only [f] at hpc_proxy; simp only [hpc_proxy]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k' i hi
                exact ⟨id, st, lt, getElem?_append_old hid⟩
              · exact (proxy_ne_sender q r 0 (Occurrence.issued.inj hbad).1.symm).elim
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi
                exact ⟨iw, lt, getElem?_append_old hiw⟩
              · exact (proxy_ne_sender q r 0 (Occurrence.issued.inj hbad).1.symm).elim
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'
                exact ⟨ia, lt, getElem?_append_old hia⟩
              · exact (proxy_ne_sender q r 0 (Occurrence.issued.inj hbad).1.symm).elim
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi
                exact ⟨ig, lt, getElem?_append_old hig⟩
              · exact (proxy_ne_sender q r 0 (Occurrence.issued.inj hbad).1.symm).elim
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi
                exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp only [Occurrence.issued.injEq] at hnew
                have hqr : r = q := actor_inj hnew.1
                subst hqr
                exact ⟨i_rel, (List.getElem?_eq_some_iff.mp hi_rel').1, getElem?_append_old hi_rel'⟩
      · -- `a = ShardReaders.actor r pid` with `pid ≠ 0`: must be `pc = 0, e = acquire`
        rw [script_actor_pos rows cols pid hpid r] at atCode
        have hpc0 : pc = 0 := by rcases pc with _ | pc <;> simp at atCode; rfl
        subst hpc0
        have he : e = (book r pid).acquire := Option.some.inj atCode.symm
        subst he
        cases fire1 with
        | wait _ _ _ _ _ old hread hen =>
          have hmark := inv.memMarker r
          change (s.mem.cell (marker r)).readAs .nat = some old at hread
          rw [hmark] at hread
          have hold : old = if 7 ≤ proxyCount pid s.history r then 1 else 0 := (Option.some.inj hread).symm
          have hge7 : 7 ≤ proxyCount pid s.history r := by
            change 1 ≤ old at hen; split_ifs at hold <;> omega
          obtain ⟨i_rel, hi_rel⟩ := proxy_events_before inv r (idx := 6) hge7
          have hi_rel' : s.history[i_rel]? = some (.issued (proxy r.val pid) (release r pid)) := by
            simpa [ranks, release] using hi_rel
          have hdel_eq : ∀ q, delCount rows cols f.history q = delCount rows cols s.history q := fun q =>
            delCount_append_non_del s.history _ q (fun _ h => by
              simp [Occurrence.event?, book, CurrentStreamOrder.Bookkeeping.acquire] at h)
          have hpc_proxy : ∀ q, proxyCount pid f.history q = proxyCount pid s.history q := fun q => by
            unfold proxyCount; rw [hae_other _ (proxy_ne_actor q r pid)]
          have hki_eq : ∀ q, k12Issued f.history q ↔ k12Issued s.history q := fun q => by
            unfold k12Issued; rw [hae_other _ (sender_ne_actor_of_ne q r pid (Or.inr hpid))]
          refine ⟨hpos', hinact', hhistClass', inv.pendingClass, ?_, ?_, ?_, ?_, inv.memSrc,
            inv.memOwn, ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
          · intro q
            have hbal := inv.balance q
            rw [hdel_eq q]
            by_cases h : k12Issued s.history q
            · rw [if_pos ((hki_eq q).mpr h)]; rw [if_pos h] at hbal; exact hbal
            · rw [if_neg (mt (hki_eq q).mp h)]; rw [if_neg h] at hbal; exact hbal
          · intro q
            rw [hdel_eq q]
            change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
            rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
              simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb)]
            exact inv.delCntEq q
          · dsimp only [f] at hpc_proxy
            simp only [hpc_proxy]
            change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
            rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
              simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb)]
            exact inv.rendCntEq
          · intro q; dsimp only [f] at hpc_proxy; simp only [hpc_proxy]; exact inv.memMarker q
          · intro q j; rw [hdel_eq q]; exact inv.memDst q j
          · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
          · intro q k' i hi
            rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
            · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k' i hi
              exact ⟨id, st, lt, getElem?_append_old hid⟩
            · exact (proxy_ne_actor q r pid (Occurrence.issued.inj hbad).1.symm).elim
          · intro q k' i hi
            rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
            · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi
              exact ⟨iw, lt, getElem?_append_old hiw⟩
            · exact (proxy_ne_actor q r pid (Occurrence.issued.inj hbad).1.symm).elim
          · intro q i hi k'
            rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
            · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'
              exact ⟨ia, lt, getElem?_append_old hia⟩
            · exact (proxy_ne_actor q r pid (Occurrence.issued.inj hbad).1.symm).elim
          · intro q i hi
            rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
            · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi
              exact ⟨ig, lt, getElem?_append_old hig⟩
            · exact (proxy_ne_actor q r pid (Occurrence.issued.inj hbad).1.symm).elim
          · intro q i hi
            rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
            · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi
              exact ⟨ir, lt, getElem?_append_old hir⟩
            · simp only [Occurrence.issued.injEq] at hnew
              have hqr : r = q := actor_inj hnew.1
              subst hqr
              exact ⟨i_rel, (List.getElem?_eq_some_iff.mp hi_rel').1, getElem?_append_old hi_rel'⟩
      · -- `a = proxy r.val pid`: 7 cases (`pc = 0..6`)
        rw [script_proxy] at atCode hseen
        have hlen_s : proxyCount pid s.history r = pc := by
          unfold proxyCount; rw [hseen, List.length_take]
          have hlt := (List.getElem?_eq_some_iff.mp atCode).1
          omega
        have hlen_f : proxyCount pid f.history r = pc + 1 := by
          unfold proxyCount; rw [hae_self, List.length_append, List.length_singleton]; exact congrArg (· + 1) hlen_s
        have hpc_other : ∀ q, q ≠ r → proxyCount pid f.history q = proxyCount pid s.history q := fun q hne => by
          unfold proxyCount; rw [hae_other _ (fun eq => hne (proxy_inj eq))]
        have hki_eq : ∀ q, k12Issued f.history q ↔ k12Issued s.history q := fun q => by
          unfold k12Issued; rw [hae_other _ (proxy_ne_sender r q pid).symm]
        have hdel_eq : ∀ q, delCount rows cols f.history q = delCount rows cols s.history q := fun q => by
          apply delCount_append_non_del; intro b hb
          simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hb
          have hmem := List.mem_of_getElem? atCode
          simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem
          rcases hmem with h | h | h | h | h | h | h <;> rw [h] at hb <;> cases hb.2
        have hdelCnt' : ∀ q,
            Counter.value (launch tma rows cols pid w).initialCount f.trace (.delivered (Shard.sender q)) =
              delCount rows cols f.history q := fun q => by
          rw [hdel_eq q]
          change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
          rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
            simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
            have hmem := List.mem_of_getElem? atCode
            simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem
            rcases hmem with h | h | h | h | h | h | h <;> rw [h] at hb <;>
              simp [Event.bump?] at hb
            all_goals (subst hb; simp))]
          exact inv.delCntEq q
        have hbal' : ∀ q, pendingOf rows cols f q + delCount rows cols f.history q =
            if k12Issued f.history q then 1 else 0 := by
          intro q
          have hbal := inv.balance q
          have hp : pendingOf rows cols f q = pendingOf rows cols s q := by
            cases fire1 with
            | initiate =>
              have hmem := List.mem_of_getElem? atCode
              simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem
            | _ => rfl
          rw [hp, hdel_eq q]
          by_cases h : k12Issued s.history q <;> simp [hki_eq q, h] at hbal ⊢ <;> exact hbal
        have hpend' : ∀ o ∈ f.pending, ∃ q : Fin 4, o = Shard.outstanding q (rows * cols) o.start init := by
          cases fire1 with
          | initiate =>
            have hmem := List.mem_of_getElem? atCode
            simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem
          | _ => exact inv.pendingClass
        rcases pc with _ | _ | _ | _ | _ | _ | _ | pc
        -- pc = 0, 1, 2, 3: `waitFor k`
        · -- pc = 0 (`waitFor 0`)
          have he : e = waitFor 0 := Option.some.inj atCode.symm; subst he
          cases fire1 with
          | wait _ _ _ _ _ old hread hen =>
            have hcnt : delCount rows cols s.history 0 = old := by
              rw [← inv.delCntEq 0]; exact Option.some.inj hread
            have hpos : 0 < delCount rows cols s.history 0 := by rw [hcnt]; exact hen
            obtain ⟨i_d, st, hi_d⟩ := del_exists_of_delCount_pos inv.histClass hpos
            refine ⟨hpos', hinact', hhistClass', hpend', hbal', hdelCnt', ?_, ?_, inv.memSrc, inv.memOwn,
              ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · have hpc5 : ∀ q, (5 ≤ proxyCount pid f.history q) ↔ (5 ≤ proxyCount pid s.history q) := fun q => by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc5; simp only [hpc5]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb; simp [waitFor, Event.bump?] at hb)]
              exact inv.rendCntEq
            · intro q
              have hpc7 : (7 ≤ proxyCount pid f.history q) ↔ (7 ≤ proxyCount pid s.history q) := by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc7; simp only [hpc7]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨id, st', lt, hid⟩ := inv.delBeforeWait q k' i hi
                exact ⟨id, st', lt, getElem?_append_old hid⟩
              · simp only [Occurrence.issued.injEq, Emission.mk.injEq, waitFor, Event.wait.injEq,
                  Counter.delivered.injEq, WorldBarrier.issuer, Agent.cta.injEq, Cta.mk.injEq] at hnew
                have hk0 : k' = 0 := Fin.ext hnew.2.2.1.1.1.symm
                subst hk0
                exact ⟨i_d, st, (List.getElem?_eq_some_iff.mp hi_d).1, getElem?_append_old hi_d⟩
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi; exact ⟨iw, lt, getElem?_append_old hiw⟩
              · simp [waitFor, arrive] at hbad
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'; exact ⟨ia, lt, getElem?_append_old hia⟩
              · simp [waitFor, waitAll] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi; exact ⟨ig, lt, getElem?_append_old hig⟩
              · simp [waitFor, release, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi; exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [proxy_ne_actor] at hbad
        · -- pc = 1 (`waitFor 1`)
          have he : e = waitFor 1 := Option.some.inj atCode.symm; subst he
          cases fire1 with
          | wait _ _ _ _ _ old hread hen =>
            have hcnt : delCount rows cols s.history 1 = old := by
              rw [← inv.delCntEq 1]; exact Option.some.inj hread
            have hpos : 0 < delCount rows cols s.history 1 := by rw [hcnt]; exact hen
            obtain ⟨i_d, st, hi_d⟩ := del_exists_of_delCount_pos inv.histClass hpos
            refine ⟨hpos', hinact', hhistClass', hpend', hbal', hdelCnt', ?_, ?_, inv.memSrc, inv.memOwn,
              ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · have hpc5 : ∀ q, (5 ≤ proxyCount pid f.history q) ↔ (5 ≤ proxyCount pid s.history q) := fun q => by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc5; simp only [hpc5]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb; simp [waitFor, Event.bump?] at hb)]
              exact inv.rendCntEq
            · intro q
              have hpc7 : (7 ≤ proxyCount pid f.history q) ↔ (7 ≤ proxyCount pid s.history q) := by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc7; simp only [hpc7]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨id, st', lt, hid⟩ := inv.delBeforeWait q k' i hi
                exact ⟨id, st', lt, getElem?_append_old hid⟩
              · simp only [Occurrence.issued.injEq, Emission.mk.injEq, waitFor, Event.wait.injEq,
                  Counter.delivered.injEq, WorldBarrier.issuer, Agent.cta.injEq, Cta.mk.injEq] at hnew
                have hk1 : k' = 1 := Fin.ext hnew.2.2.1.1.1.symm
                subst hk1
                exact ⟨i_d, st, (List.getElem?_eq_some_iff.mp hi_d).1, getElem?_append_old hi_d⟩
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi; exact ⟨iw, lt, getElem?_append_old hiw⟩
              · simp [waitFor, arrive] at hbad
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'; exact ⟨ia, lt, getElem?_append_old hia⟩
              · simp [waitFor, waitAll] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi; exact ⟨ig, lt, getElem?_append_old hig⟩
              · simp [waitFor, release, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi; exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [proxy_ne_actor] at hbad
        · -- pc = 2 (`waitFor 2`)
          have he : e = waitFor 2 := Option.some.inj atCode.symm; subst he
          cases fire1 with
          | wait _ _ _ _ _ old hread hen =>
            have hcnt : delCount rows cols s.history 2 = old := by
              rw [← inv.delCntEq 2]; exact Option.some.inj hread
            have hpos : 0 < delCount rows cols s.history 2 := by rw [hcnt]; exact hen
            obtain ⟨i_d, st, hi_d⟩ := del_exists_of_delCount_pos inv.histClass hpos
            refine ⟨hpos', hinact', hhistClass', hpend', hbal', hdelCnt', ?_, ?_, inv.memSrc, inv.memOwn,
              ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · have hpc5 : ∀ q, (5 ≤ proxyCount pid f.history q) ↔ (5 ≤ proxyCount pid s.history q) := fun q => by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc5; simp only [hpc5]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb; simp [waitFor, Event.bump?] at hb)]
              exact inv.rendCntEq
            · intro q
              have hpc7 : (7 ≤ proxyCount pid f.history q) ↔ (7 ≤ proxyCount pid s.history q) := by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc7; simp only [hpc7]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨id, st', lt, hid⟩ := inv.delBeforeWait q k' i hi
                exact ⟨id, st', lt, getElem?_append_old hid⟩
              · simp only [Occurrence.issued.injEq, Emission.mk.injEq, waitFor, Event.wait.injEq,
                  Counter.delivered.injEq, WorldBarrier.issuer, Agent.cta.injEq, Cta.mk.injEq] at hnew
                have hk2 : k' = 2 := Fin.ext hnew.2.2.1.1.1.symm
                subst hk2
                exact ⟨i_d, st, (List.getElem?_eq_some_iff.mp hi_d).1, getElem?_append_old hi_d⟩
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi; exact ⟨iw, lt, getElem?_append_old hiw⟩
              · simp [waitFor, arrive] at hbad
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'; exact ⟨ia, lt, getElem?_append_old hia⟩
              · simp [waitFor, waitAll] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi; exact ⟨ig, lt, getElem?_append_old hig⟩
              · simp [waitFor, release, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi; exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [proxy_ne_actor] at hbad
        · -- pc = 3 (`waitFor 3`)
          have he : e = waitFor 3 := Option.some.inj atCode.symm; subst he
          cases fire1 with
          | wait _ _ _ _ _ old hread hen =>
            have hcnt : delCount rows cols s.history 3 = old := by
              rw [← inv.delCntEq 3]; exact Option.some.inj hread
            have hpos : 0 < delCount rows cols s.history 3 := by rw [hcnt]; exact hen
            obtain ⟨i_d, st, hi_d⟩ := del_exists_of_delCount_pos inv.histClass hpos
            refine ⟨hpos', hinact', hhistClass', hpend', hbal', hdelCnt', ?_, ?_, inv.memSrc, inv.memOwn,
              ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · have hpc5 : ∀ q, (5 ≤ proxyCount pid f.history q) ↔ (5 ≤ proxyCount pid s.history q) := fun q => by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc5; simp only [hpc5]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb; simp [waitFor, Event.bump?] at hb)]
              exact inv.rendCntEq
            · intro q
              have hpc7 : (7 ≤ proxyCount pid f.history q) ↔ (7 ≤ proxyCount pid s.history q) := by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc7; simp only [hpc7]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨id, st', lt, hid⟩ := inv.delBeforeWait q k' i hi
                exact ⟨id, st', lt, getElem?_append_old hid⟩
              · simp only [Occurrence.issued.injEq, Emission.mk.injEq, waitFor, Event.wait.injEq,
                  Counter.delivered.injEq, WorldBarrier.issuer, Agent.cta.injEq, Cta.mk.injEq] at hnew
                have hk3 : k' = 3 := Fin.ext hnew.2.2.1.1.1.symm
                subst hk3
                exact ⟨i_d, st, (List.getElem?_eq_some_iff.mp hi_d).1, getElem?_append_old hi_d⟩
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi; exact ⟨iw, lt, getElem?_append_old hiw⟩
              · simp [waitFor, arrive] at hbad
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'; exact ⟨ia, lt, getElem?_append_old hia⟩
              · simp [waitFor, waitAll] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi; exact ⟨ig, lt, getElem?_append_old hig⟩
              · simp [waitFor, release, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi; exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [proxy_ne_actor] at hbad
        · -- pc = 4 (`arrive`)
          have he : e = arrive := Option.some.inj atCode.symm; subst he
          cases fire1 with
          | bump _ _ _ _ =>
            have hmem_eq : bumpMem w s.mem ⟨.rendezvous 1, .add, 1, .shmem .release⟩ 0 = s.mem := rfl
            have hrend_inc : Counter.value (launch tma rows cols pid w).initialCount f.trace (.rendezvous 1) =
                Counter.value (launch tma rows cols pid w).initialCount s.trace (.rendezvous 1) + 1 := by
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              simp only [Counter.value, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.foldl_append, List.foldl_cons, List.foldl_nil, arrive, Event.bump?,
                ↓reduceIte, SignalOp.apply]
              rfl
            refine ⟨hpos', hinact', hhistClass', hpend', hbal', hdelCnt', ?_, ?_, inv.memSrc, inv.memOwn,
              ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · change Counter.value _ f.trace (.rendezvous 1) = _
              rw [hrend_inc, inv.rendCntEq]
              have hself5 : 5 ≤ proxyCount pid f.history r := by omega
              have hold5 : ¬ 5 ≤ proxyCount pid s.history r := by omega
              have hsum_step : ∀ q : Fin 4,
                  (if 5 ≤ proxyCount pid f.history q then 1 else 0) =
                  (if 5 ≤ proxyCount pid s.history q then 1 else 0) + (if q = r then 1 else 0) := by
                intro q
                by_cases hqr : q = r
                · subst hqr; rw [if_pos rfl, if_pos hself5, if_neg hold5]
                · rw [if_neg hqr, hpc_other q hqr, Nat.add_zero]
              have h0 := hsum_step 0; have h1 := hsum_step 1; have h2 := hsum_step 2; have h3 := hsum_step 3
              dsimp only [f] at h0 h1 h2 h3 ⊢
              have hsum1 : (if (0 : Fin 4) = r then 1 else 0) + (if (1 : Fin 4) = r then 1 else 0) +
                  (if (2 : Fin 4) = r then 1 else 0) + (if (3 : Fin 4) = r then 1 else 0) = 1 := by
                fin_cases r <;> rfl
              omega
            · intro q
              have hpc7 : (7 ≤ proxyCount pid f.history q) ↔ (7 ≤ proxyCount pid s.history q) := by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc7; simp only [hpc7]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k' i hi; exact ⟨id, st, lt, getElem?_append_old hid⟩
              · simp [waitFor, arrive] at hbad
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi; exact ⟨iw, lt, getElem?_append_old hiw⟩
              · simp only [Occurrence.issued.injEq] at hnew
                have hqr : r = q := proxy_inj hnew.1
                subst hqr
                have hwm : waitFor k'.val ∈ agentEvents (proxy r.val pid) s.history := by
                  rw [hseen]; fin_cases k' <;> simp [ranks]
                obtain ⟨i_w, hi_w⟩ := issued_mem_of_agentEvents inv.histClass hwm
                exact ⟨i_w, (List.getElem?_eq_some_iff.mp hi_w).1, getElem?_append_old hi_w⟩
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'; exact ⟨ia, lt, getElem?_append_old hia⟩
              · simp [arrive, waitAll] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi; exact ⟨ig, lt, getElem?_append_old hig⟩
              · simp [arrive, release, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi; exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [proxy_ne_actor] at hbad
        · -- pc = 5 (`waitAll`)
          have he : e = waitAll := Option.some.inj atCode.symm; subst he
          cases fire1 with
          | wait _ _ _ _ _ old hread hen =>
            have hcnt : Counter.value (launch tma rows cols pid w).initialCount s.trace (.rendezvous 1) = old :=
              Option.some.inj hread
            have hge4 : 4 ≤ (if 5 ≤ proxyCount pid s.history 0 then 1 else 0) +
                (if 5 ≤ proxyCount pid s.history 1 then 1 else 0) +
                (if 5 ≤ proxyCount pid s.history 2 then 1 else 0) +
                (if 5 ≤ proxyCount pid s.history 3 then 1 else 0) := by
              rw [← inv.rendCntEq, hcnt]; exact hen
            have hall5 : ∀ k' : Fin 4, 5 ≤ proxyCount pid s.history k' := by
              intro k'
              have h0 : (if 5 ≤ proxyCount pid s.history 0 then 1 else 0) ≤ 1 := by split_ifs <;> omega
              have h1 : (if 5 ≤ proxyCount pid s.history 1 then 1 else 0) ≤ 1 := by split_ifs <;> omega
              have h2 : (if 5 ≤ proxyCount pid s.history 2 then 1 else 0) ≤ 1 := by split_ifs <;> omega
              have h3 : (if 5 ≤ proxyCount pid s.history 3 then 1 else 0) ≤ 1 := by split_ifs <;> omega
              have hk_cases : k' = 0 ∨ k' = 1 ∨ k' = 2 ∨ k' = 3 := by fin_cases k' <;> simp
              rcases hk_cases with rfl | rfl | rfl | rfl
              · by_contra hlt; rw [if_neg hlt] at hge4; omega
              · by_contra hlt; rw [if_neg hlt] at hge4; omega
              · by_contra hlt; rw [if_neg hlt] at hge4; omega
              · by_contra hlt; rw [if_neg hlt] at hge4; omega
            refine ⟨hpos', hinact', hhistClass', hpend', hbal', hdelCnt', ?_, ?_, inv.memSrc, inv.memOwn,
              ?_, inv.memFrame, ?_, huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · have hpc5 : ∀ q, (5 ≤ proxyCount pid f.history q) ↔ (5 ≤ proxyCount pid s.history q) := fun q => by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc5; simp only [hpc5]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb; simp [waitAll, Event.bump?] at hb)]
              exact inv.rendCntEq
            · intro q
              have hpc7 : (7 ≤ proxyCount pid f.history q) ↔ (7 ≤ proxyCount pid s.history q) := by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc7; simp only [hpc7]; exact inv.memMarker q
            · intro q j; rw [hdel_eq q]; exact inv.memDst q j
            · intro q hq; exact inv.memOut q ((hkeep_actor_none q).mp hq)
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k' i hi; exact ⟨id, st, lt, getElem?_append_old hid⟩
              · simp [waitFor, waitAll] at hbad
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi; exact ⟨iw, lt, getElem?_append_old hiw⟩
              · simp [arrive, waitAll] at hbad
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'; exact ⟨ia, lt, getElem?_append_old hia⟩
              · obtain ⟨i_a, hi_a⟩ := proxy_events_before inv k' (idx := 4) (hall5 k')
                have hi_a' : s.history[i_a]? = some (.issued (proxy k'.val pid) ⟨proxy k'.val pid, arrive, .noValue⟩) := by
                  simpa [ranks] using hi_a
                exact ⟨i_a, (List.getElem?_eq_some_iff.mp hi_a').1, getElem?_append_old hi_a'⟩
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi; exact ⟨ig, lt, getElem?_append_old hig⟩
              · simp [waitAll, release, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi; exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [proxy_ne_actor] at hbad
        · -- pc = 6 (`release r pid`)
          have he : e = (book r pid).release := Option.some.inj atCode.symm; subst he
          cases fire1 with
          | bump _ _ old hread =>
            have hmark := inv.memMarker r
            have hread0 : (s.mem.cell (marker r)).readAs .nat = some old := hread rfl
            rw [hmark, if_neg (by omega : ¬ 7 ≤ proxyCount pid s.history r)] at hread0
            have hold0 : old = 0 := (Option.some.inj hread0).symm
            subst hold0
            have hmem_f : f.mem = w.put s.mem (marker r) (.of .nat 1) := rfl
            refine ⟨hpos', hinact', hhistClass', hpend', hbal', hdelCnt', ?_, ?_, ?_, ?_, ?_, ?_, ?_,
              huniqDel', huniqIss', hnonempty', ?_, ?_, ?_, ?_, ?_⟩
            · have hpc5 : ∀ q, (5 ≤ proxyCount pid f.history q) ↔ (5 ≤ proxyCount pid s.history q) := fun q => by
                by_cases hqr : q = r
                · subst hqr; omega
                · rw [hpc_other q hqr]
              dsimp only [f] at hpc5; simp only [hpc5]
              change Counter.value _ ((s.history ++ [_]).filterMap _) _ = _
              rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
                simp [book, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hb
                subst hb; simp)]
              exact inv.rendCntEq
            · intro q
              rw [hmem_f]
              by_cases hqr : q = r
              · subst hqr
                rw [if_pos (by omega : 7 ≤ proxyCount pid f.history q), w.read_same]; rfl
              · rw [hpc_other q hqr, w.read_other _ _ _ _ (fun eq => hqr (marker_inj eq))]
                exact inv.memMarker q
            · intro q j
              rw [hmem_f, w.read_other _ _ _ _ (fun eq =>
                (by decide : ("rs_per_node" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))]
              exact inv.memSrc q j
            · intro q j
              rw [hmem_f, w.read_other _ _ _ _ (fun eq =>
                (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))]
              exact inv.memOwn q j
            · intro q j
              rw [hmem_f, hdel_eq q, w.read_other _ _ _ _ (fun eq =>
                (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))]
              exact inv.memDst q j
            · intro p hm hd hw
              rw [hmem_f, w.read_other _ _ _ _ (hm r)]
              exact inv.memFrame p hm hd hw
            · intro q hq σ val hdst hown hval p hp
              rw [hmem_f, w.read_other _ _ _ _ (fun eq => writes_ne_marker tma q r rows cols pid (by rwa [← eq]))]
              exact inv.memOut q ((hkeep_actor_none q).mp hq) σ val hdst hown hval p hp
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k' i hi; exact ⟨id, st, lt, getElem?_append_old hid⟩
              · simp [waitFor, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q k' i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi; exact ⟨iw, lt, getElem?_append_old hiw⟩
              · simp [arrive, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi k'
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'; exact ⟨ia, lt, getElem?_append_old hia⟩
              · simp [waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hbad
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
              · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi; exact ⟨ig, lt, getElem?_append_old hig⟩
              · simp only [Occurrence.issued.injEq] at hnew
                have hqr : r = q := proxy_inj hnew.1
                subst hqr
                have hgm : waitAll ∈ agentEvents (proxy r.val pid) s.history := by
                  rw [hseen]; simp [ranks]
                obtain ⟨i_g, hi_g⟩ := issued_mem_of_agentEvents inv.histClass hgm
                exact ⟨i_g, (List.getElem?_eq_some_iff.mp hi_g).1, getElem?_append_old hi_g⟩
            · intro q i hi
              rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
              · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi; exact ⟨ir, lt, getElem?_append_old hir⟩
              · simp [proxy_ne_actor] at hbad
        · -- `pc ≥ 7`: impossible
          simp [ranks] at atCode
  | @deliver pre post o b old hpend hcomp hcnt hord hdisj hacc hfree =>
    let f : Config Nat := { s with
      mem := deliverMemory (launch tma rows cols pid w).cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }
    have ho_mem : o ∈ s.pending := by rw [hpend]; simp
    obtain ⟨r, ho_eq⟩ := inv.pendingClass o ho_mem
    have hb_eq : b = Shard.finished r := by
      have hc : o.transfer.completion = some (Shard.finished r) := by
        rw [ho_eq]; exact packet_completion r (rows * cols)
      rw [hc] at hcomp; exact (Option.some.inj hcomp).symm
    subst hb_eq
    have hae_eq : ∀ a, agentEvents a f.history = agentEvents a s.history := fun a => by
      change agentEvents a (s.history ++ [.delivered _ _ _]) = _
      rw [agentEvents_append, agentEvents_delivered, List.append_nil]
    have hown_eq : o.owner = Shard.sender r := by rw [ho_eq]; rfl
    have htr_eq : o.transfer = Shard.packet r (rows * cols) := by rw [ho_eq]; rfl
    have hhist_eq : f.history = s.history ++ [.delivered (Shard.sender r) (Shard.packet r (rows * cols)) o.start] := by
      change s.history ++ [.delivered o.owner o.transfer o.start] = _
      rw [hown_eq, htr_eq]
    have hpend_r : pendingOf rows cols s r = pendingOf rows cols f r + 1 := by
      unfold pendingOf
      rw [hpend]
      change (pre ++ o :: post).countP _ = (pre ++ post).countP _ + 1
      simp only [List.countP_append, List.countP_cons, htr_eq, decide_true, ↓reduceIte]
      omega
    have hpend_other : ∀ q, q ≠ r → pendingOf rows cols f q = pendingOf rows cols s q := fun q hne => by
      unfold pendingOf
      rw [hpend]
      change (pre ++ post).countP _ = (pre ++ o :: post).countP _
      have hneq : Shard.packet r (rows * cols) ≠ Shard.packet q (rows * cols) :=
        fun eq => hne (packet_inj eq).symm
      simp only [List.countP_append, List.countP_cons, htr_eq, decide_eq_false hneq]
      simp
    have hdel_r_0 : delCount rows cols s.history r = 0 := by
      have hbal := inv.balance r
      split_ifs at hbal <;> omega
    have hdel_r_1 : delCount rows cols f.history r = 1 := by
      rw [hhist_eq, delCount_append_del_self, hdel_r_0]
    have hdel_other : ∀ q, q ≠ r → delCount rows cols f.history q = delCount rows cols s.history q := fun q hne => by
      rw [hhist_eq, delCount_append_del_other _ hne.symm]
    have hcells := Shard.delivery_cells w s.toMachine init r (rows * cols) o.start old
    have hmem_f : f.mem = deliverMemory w s.toMachine (Shard.outstanding r (rows * cols) o.start init) (Shard.finished r) old := by
      change deliverMemory w s.toMachine o (Shard.finished r) old = _
      rw [← ho_eq]
    have hcell_hit : ∀ j : Fin (rows * cols), f.mem.cell (Shard.dest r (rows * cols) j) =
        init.cell (Shard.source r (rows * cols) j) := fun j => by rw [hmem_f]; exact hcells.1 j
    have hcell_away : ∀ p, (∀ j : Fin (rows * cols), p ≠ Shard.dest r (rows * cols) j) →
        f.mem.cell p = s.mem.cell p := fun p hp => by rw [hmem_f]; exact hcells.2 p hp
    have hno_old_del : ∀ (i si : Nat), s.history[i]? ≠ some (Occurrence.delivered (Shard.sender r) (Shard.packet r (rows * cols)) si) := by
      intro i si hi
      have hpos_d : 0 < delCount rows cols s.history r :=
        List.countP_pos_iff.mpr ⟨_, List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, rfl⟩, by simp⟩
      omega
    refine ⟨hpos', hinact', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      rw [hhist_eq] at hx
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histClass x hx
      · rw [List.mem_singleton] at hx; subst hx; exact .delivered r o.start
    · intro x hx
      apply inv.pendingClass x
      rw [hpend]
      rcases List.mem_append.mp hx with hx | hx
      · exact List.mem_append_left _ hx
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ hx)
    · intro q
      have hbal := inv.balance q
      have hki : k12Issued f.history q ↔ k12Issued s.history q := by
        unfold k12Issued; rw [hae_eq]
      change pendingOf rows cols f q + delCount rows cols f.history q = if k12Issued f.history q then 1 else 0
      by_cases hqr : q = r
      · subst hqr; rw [hdel_r_1]
        by_cases h : k12Issued s.history q
        · rw [if_pos (hki.mpr h)]; rw [if_pos h] at hbal; omega
        · rw [if_neg (fun hh => h (hki.mp hh))]; rw [if_neg h] at hbal; omega
      · rw [hpend_other q hqr, hdel_other q hqr]
        by_cases h : k12Issued s.history q
        · rw [if_pos (hki.mpr h)]; rw [if_pos h] at hbal; exact hbal
        · rw [if_neg (fun hh => h (hki.mp hh))]; rw [if_neg h] at hbal; exact hbal
    · intro q
      change Counter.value _ (f.history.filterMap _) _ = delCount rows cols f.history q
      by_cases hqr : q = r
      · subst hqr
        rw [hdel_r_1, hhist_eq]
        have hinc : Counter.value (launch tma rows cols pid w).initialCount
            ((s.history ++ [Occurrence.delivered (Shard.sender q) (Shard.packet q (rows * cols)) o.start]).filterMap Occurrence.event?)
            (.delivered (Shard.sender q)) =
            Counter.value (launch tma rows cols pid w).initialCount s.trace (.delivered (Shard.sender q)) + 1 := by
          simp only [Counter.value, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
            Occurrence.event?, List.foldl_append, List.foldl_cons, List.foldl_nil, Event.bump?,
            packet_completion, Shard.finished, ↓reduceIte, SignalOp.apply]
          rfl
        rw [hinc, inv.delCntEq q, hdel_r_0]
      · rw [hdel_other q hqr, hhist_eq]
        rw [counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
          simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
          simp only [Event.bump?, packet_completion] at hb; cases hb
          intro eq; simp only [Shard.finished, Counter.delivered.injEq] at eq
          exact hqr (sender_inj eq).symm)]
        exact inv.delCntEq q
    · change Counter.value _ (f.history.filterMap _) _ = _
      rw [hhist_eq, counter_val_append_non_bump s.history _ _ (fun ae hae b hb => by
        simp only [Occurrence.event?, Option.some.injEq] at hae; rw [← hae] at hb
        simp only [Event.bump?, packet_completion] at hb; cases hb
        simp [Shard.finished])]
      simp only [proxyCount, show ∀ a, agentEvents a (s.history ++ [Occurrence.delivered (Shard.sender r) (Shard.packet r (rows * cols)) o.start]) = agentEvents a s.history from fun a => by
        rw [agentEvents_append, agentEvents_delivered, List.append_nil]]
      exact inv.rendCntEq
    · intro q
      change (f.mem.cell (marker q)).readAs .nat = some (if 7 ≤ proxyCount pid f.history q then 1 else 0)
      simp only [proxyCount, hae_eq]
      rw [hcell_away _ (fun j eq => (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
      exact inv.memMarker q
    · intro q j
      rw [hcell_away _ (fun j' eq => (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
      exact inv.memSrc q j
    · intro q j
      rw [hcell_away _ (fun j' eq => by
        by_cases hqp : q = peer r
        · subst hqp; rw [← peer_peer r] at eq; exact separate (peer r) (rows * cols) j j' (by simpa [peer_peer] using eq)
        · have hsp := congrArg Addr.space eq
          rw [dest_space] at hsp
          exact hqp (Fin.ext (Space.global.inj hsp)))]
      exact inv.memOwn q j
    · intro q j
      by_cases hqr : q = r
      · subst hqr; rw [if_pos hdel_r_1]; exact hcell_hit j
      · rw [hdel_other q hqr, hcell_away _ (fun j' eq => by
          have hsp := congrArg Addr.space eq
          rw [dest_space, dest_space] at hsp
          exact hqr (peer_inj (Fin.ext (Space.global.inj hsp))))]
        exact inv.memDst q j
    · intro p hm hd hw
      rw [hcell_away p (hd r)]; exact inv.memFrame p hm hd hw
    · intro q hq σ val hdst hown hval p hp
      rw [hcell_away p (fun j eq => writes_ne_dest tma q r rows cols pid j (eq ▸ hp))]
      exact inv.memOut q hq σ val hdst hown hval p hp
    · intro q i j si sj hi hj
      rw [hhist_eq] at hi hj
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨rfl, hnew⟩
      · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨rfl, hnew⟩
        · exact inv.uniqDel q i j si sj hi hj
        · simp only [Occurrence.delivered.injEq] at hnew
          have hqr : r = q := sender_inj hnew.1
          subst hqr; exact (hno_old_del i si hi).elim
      · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨rfl, _⟩
        · simp only [Occurrence.delivered.injEq] at hnew
          have hqr : r = q := sender_inj hnew.1
          subst hqr; exact (hno_old_del j sj hj).elim
        · rfl
    · intro a ev i j hi hj
      rw [hhist_eq] at hi hj
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
      · rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
        · exact inv.uniqIssued a ev i j hi hj
        · cases hbad
      · cases hbad
    · intro i a R W hi hne
      rw [hhist_eq] at hi
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
      · obtain ⟨q, rfl, rfl, rfl, hdone, huniq, ia, lt, hia⟩ := inv.nonemptySeg i a R W hi hne
        refine ⟨q, rfl, rfl, rfl, hdone, ?_, ia, lt, by rw [hhist_eq]; exact getElem?_append_old hia⟩
        intro j hj
        rw [hhist_eq] at hj
        rcases append_getElem?_cases hj with ⟨_, hj⟩ | ⟨_, hbad⟩
        · exact huniq j hj
        · cases hbad
      · cases hbad
    · intro q k' i hi
      rw [hhist_eq] at hi
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
      · obtain ⟨id, st, lt, hid⟩ := inv.delBeforeWait q k' i hi
        exact ⟨id, st, lt, by rw [hhist_eq]; exact getElem?_append_old hid⟩
      · cases hbad
    · intro q k' i hi
      rw [hhist_eq] at hi
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
      · obtain ⟨iw, lt, hiw⟩ := inv.waitBeforeArr q k' i hi
        exact ⟨iw, lt, by rw [hhist_eq]; exact getElem?_append_old hiw⟩
      · cases hbad
    · intro q i hi k'
      rw [hhist_eq] at hi
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
      · obtain ⟨ia, lt, hia⟩ := inv.arrBeforeGe4 q i hi k'
        exact ⟨ia, lt, by rw [hhist_eq]; exact getElem?_append_old hia⟩
      · cases hbad
    · intro q i hi
      rw [hhist_eq] at hi
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
      · obtain ⟨ig, lt, hig⟩ := inv.ge4BeforeRel q i hi
        exact ⟨ig, lt, by rw [hhist_eq]; exact getElem?_append_old hig⟩
      · cases hbad
    · intro q i hi
      rw [hhist_eq] at hi
      rcases append_getElem?_cases hi with ⟨_, hi⟩ | ⟨_, hbad⟩
      · obtain ⟨ir, lt, hir⟩ := inv.relBeforeAcq q i hi
        exact ⟨ir, lt, by rw [hhist_eq]; exact getElem?_append_old hir⟩
      · cases hbad

private theorem inv_run {tma rows cols pid w init cs f}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f) :
    Inv tma rows cols pid w init f := by
  have go {s z : Config Nat} {ys} (r : Run (launch tma rows cols pid w) s ys z)
      (h : Inv tma rows cols pid w init s) : Inv tma rows cols pid w init z := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (inv_step h one)
  exact go run (inv_initial tma rows cols pid w init fresh)

/-! ## 5. Happens-before through §5.9 `HostBarrier` + `CurrentStreamOrder.sourceCompletion` (zero new `CountingEdge`s) -/

private theorem hb_po {tma rows cols pid w} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (lt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB (launch tma rows cols pid w) h p i j :=
  .single ⟨x, y, hi, hj, lt, Or.inl ⟨a, hx, hy⟩⟩

private theorem histOcc_extends_marker {tma rows cols pid} {o : Occurrence}
    (h : HistOcc tma rows cols pid o) (r : Fin 4) :
    o.extendsRelease (.word (marker r)) := by
  cases h with
  | idle a _ =>
    intro k m hacc _
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | reader q =>
    intro k m hacc hwr
    cases k <;> cases m <;> simp [readerOcc, Occurrence.access, AccessKind.writes] at hacc hwr
    exact (writes_ne_marker tma q r rows cols pid hacc).elim
  | delivered q _ =>
    intro k m hacc _
    obtain ⟨_, _, j, hp⟩ := (complete_accesses_iff q (rows * cols) k (marker r) m).mp hacc
    exact ((by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region hp)).elim
  | issued a e act mem =>
    intro k m hacc hwr
    rcases active_cases act with ⟨q, rfl⟩ | ⟨hpid, q, rfl⟩ | ⟨q, rfl⟩
    · by_cases hpid : pid = 0
      · subst hpid; rw [script_sender_zero] at mem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
        rcases mem with rfl | rfl
        · obtain ⟨_, _, j, hp⟩ := (initiate_accesses_iff q (rows * cols) k (marker r) m).mp hacc
          exact ((by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp)).elim
        · simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨rfl, _, _⟩ := hacc; cases hwr
      · rw [script_sender_pos rows cols pid hpid q, List.mem_singleton] at mem
        subst mem
        obtain ⟨_, _, j, hp⟩ := (initiate_accesses_iff q (rows * cols) k (marker r) m).mp hacc
        exact ((by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp)).elim
    · rw [script_actor_pos rows cols pid hpid q, List.mem_singleton] at mem
      subst mem
      simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; cases hwr
    · rw [script_proxy] at mem
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
      rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · simp [Occurrence.access, Event.accesses] at hacc
      · simp [Occurrence.access, Event.accesses] at hacc
      · simp [Occurrence.access, Event.accesses] at hacc
      · simp [Occurrence.access, Event.accesses] at hacc
      · simp [Occurrence.access, Event.accesses, Bump.accesses] at hacc
      · simp [Occurrence.access, Event.accesses] at hacc
      · simp [Occurrence.access, Event.accesses, Bump.accesses] at hacc
        obtain ⟨rfl, _, rfl⟩ := hacc
        exact ⟨rfl, .gpu, .release, rfl⟩

private theorem histOcc_onlyAdds_marker {tma rows cols pid} {o : Occurrence}
    (h : HistOcc tma rows cols pid o) (r : Fin 4) :
    o.onlyAddsTo (.word (marker r)) := by
  cases h with
  | idle => intro q _; exact Set.notMem_empty q
  | reader q =>
    intro p hp
    cases Counter.word.inj hp
    exact writes_ne_marker tma q r rows cols pid
  | delivered q _ =>
    refine ⟨fun b hb => ?_, fun p hp => ?_⟩
    · simp only [packet_completion, Option.mem_def, Option.some.injEq] at hb
      subst hb; simp [Shard.finished]
    · rw [packet_dst] at hp
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp hp
      intro eq; exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region (Counter.word.inj eq))
  | issued a e act mem =>
    rcases active_cases act with ⟨q, rfl⟩ | ⟨hpid, q, rfl⟩ | ⟨q, rfl⟩
    · by_cases hpid : pid = 0
      · subst hpid; rw [script_sender_zero] at mem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
        rcases mem with rfl | rfl <;> trivial
      · rw [script_sender_pos rows cols pid hpid q, List.mem_singleton] at mem; subst mem; trivial
    · rw [script_actor_pos rows cols pid hpid q, List.mem_singleton] at mem; subst mem; trivial
    · rw [script_proxy] at mem
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
      rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals try trivial
      · intro h; simp at h
      · intro _; exact ⟨rfl, by intro h; cases h⟩

private theorem hb_del_wait {tma rows cols pid w init s}
    (inv : Inv tma rows cols pid w init s)
    {r : Fin 4} {p : Addr} {i_d i_w start : Nat}
    (hp : p.space = .global r.val) (lt : i_d < i_w)
    (hid : s.history[i_d]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start))
    (hiw : s.history[i_w]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitFor (peer r).val, .noValue⟩)) :
    HB (launch tma rows cols pid w) s.history p i_d i_w := by
  refine SyncEdge.hb_of_readsFrom
    (rel := (Shard.sender (peer r), Event.complete (Shard.packet (peer r) (rows * cols))))
    (acq := (proxy r.val pid, waitFor (peer r).val))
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
      rcases active_cases act with ⟨q, rfl⟩ | ⟨hpid, q, rfl⟩ | ⟨q, rfl⟩
      · by_cases hpid : pid = 0
        · subst hpid; rw [script_sender_zero] at mem
          simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
          rcases mem with rfl | rfl <;> simp [Event.bump?] at hb
        · rw [script_sender_pos rows cols pid hpid q, List.mem_singleton] at mem
          subst mem; simp [Event.bump?] at hb
      · rw [script_actor_pos rows cols pid hpid q, List.mem_singleton] at mem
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

private theorem hb_marker_uncond {tma rows cols pid w init s}
    (inv : Inv tma rows cols pid w init s)
    {r : Fin 4} {p : Addr} {i_rel i_acq : Nat}
    (lt : i_rel < i_acq)
    (hir : s.history[i_rel]? = some (.issued (proxy r.val pid) (release r pid)))
    (hia : s.history[i_acq]? = some (.issued (ShardReaders.actor r pid) (acquire r pid))) :
    HB (launch tma rows cols pid w) s.history p i_rel i_acq := by
  refine SyncEdge.hb_of_readsFrom
    (rel := (proxy r.val pid, (book r pid).release))
    (acq := (ShardReaders.actor r pid, (book r pid).acquire))
    (c := .word (marker r)) (m := .atomic .gpu .release) ?_ ?_ ?_ rfl ?_
  · exact ⟨.word (marker r), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
      ⟨rfl, rfl, rfl, rfl⟩⟩
  · simp [hir, Occurrence.event?, release]
  · simp [hia, Occurrence.event?, acquire]
  · exact ⟨lt, fun k o _ _ hko => histOcc_extends_marker (inv.histClass o (List.mem_of_getElem? hko)) r,
      by simp [Counter.IsBarrier]⟩

private theorem roundEdge_arrive_ge4 {tma rows cols pid w init s}
    (inv : Inv tma rows cols pid w init s)
    {r k : Fin 4} {p : Addr} {i_a i_g : Nat}
    (hp : p.space = .global r.val) (lt : i_a < i_g)
    (hia : s.history[i_a]? = some (.issued (proxy k.val pid) ⟨proxy k.val pid, arrive, .noValue⟩))
    (hig : s.history[i_g]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitAll, .noValue⟩)) :
    RoundEdge (launch tma rows cols pid w) s.history p i_a i_g := by
  let members := ranks.map (proxy · pid)
  let arr := fun (n : Nat) (who : Agent) =>
    ((s.history.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩))
  have hnodup : members.Nodup := by
    simp [members, ranks, proxy]
  have hmem_k : proxy k.val pid ∈ members := by fin_cases k <;> simp [members, ranks]
  have hmem_r : proxy r.val pid ∈ members := by fin_cases r <;> simp [members, ranks]
  have honly_arr : ∀ o ∈ s.history, ∀ ae ∈ o.event?, ∀ b ∈ ae.2.bump?, b.counter = .rendezvous 1 →
      ∃ q : Fin 4, o = .issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩ ∧
        ae = (proxy q.val pid, arrive) := by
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
      rcases active_cases act with ⟨q, rfl⟩ | ⟨hpid, q, rfl⟩ | ⟨q, rfl⟩
      · by_cases hpid : pid = 0
        · subst hpid; rw [script_sender_zero] at mem
          simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
          rcases mem with rfl | rfl <;> simp [Event.bump?] at hb
        · rw [script_sender_pos rows cols pid hpid q, List.mem_singleton] at mem
          subst mem; simp [Event.bump?] at hb
      · rw [script_actor_pos rows cols pid hpid q, List.mem_singleton] at mem
        subst mem; simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb
      · rw [script_proxy] at mem
        simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
        rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals simp [Event.bump?] at hb
        · exact ⟨q, rfl, rfl⟩
        · subst hb; cases hc
  have harr_ge1 : ∀ (q : Fin 4) (n idx : Nat), idx < n →
      s.history[idx]? = some (.issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩) →
      1 ≤ arr n (proxy q.val pid) := by
    intro q n idx hlt hidx
    apply List.countP_pos_iff.mpr
    refine ⟨(proxy q.val pid, arrive),
      List.mem_filterMap.mpr ⟨Occurrence.issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩, ?_, rfl⟩,
      by simp [arrive, Event.bump?]⟩
    have htake : (s.history.take n)[idx]? = some (Occurrence.issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩) := by
      rw [List.getElem?_take_of_lt hlt]; exact hidx
    exact List.mem_of_getElem? htake
  have harr_le1 : ∀ (q : Fin 4) (n : Nat), arr n (proxy q.val pid) ≤ 1 := by
    intro q n
    have hstep : ∀ (xs : History),
        (∀ o ∈ xs, HistOcc tma rows cols pid o) →
        (∀ (i j : Nat), xs[i]? = some (Occurrence.issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩) →
          xs[j]? = some (Occurrence.issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩) → i = j) →
        ((xs.filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = proxy q.val pid ∧ ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩))) ≤ 1 := by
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
          by_cases hhit : ae.1 = proxy q.val pid ∧ ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩
          · simp only [hhit, and_self, decide_true, ↓reduceIte]
            have hhd_eq : hd = .issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩ := by
              have hmem : hd ∈ hd :: tl := List.mem_cons_self
              cases hcls hd hmem with
              | idle => simp [Occurrence.event?] at hhd
              | reader => simp [readerOcc, Occurrence.event?] at hhd
              | delivered =>
                simp only [Occurrence.event?, Option.some.injEq] at hhd; subst hhd
                have := hhit.2; simp [Event.bump?, packet_completion, Shard.finished] at this
              | issued a e act mem =>
                simp only [Occurrence.event?, Option.some.injEq] at hhd; subst hhd
                have ha_eq : a = proxy q.val pid := hhit.1
                subst ha_eq
                rw [script_proxy] at mem
                simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
                rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
                all_goals try (have := hhit.2; simp [Event.bump?] at this)
                rfl
            have hzero : (tl.filterMap Occurrence.event?).countP
                (fun ae => decide (ae.1 = proxy q.val pid ∧ ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩)) = 0 := by
              apply List.countP_eq_zero.mpr
              intro y hy hdec
              have hy' := of_decide_eq_true hdec
              obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hy
              obtain ⟨j, hjlt, hjget⟩ := List.mem_iff_getElem.mp ho
              have ho_eq : o = .issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩ := by
                cases hcls o (.tail _ ho) with
                | idle => simp [Occurrence.event?] at hoe
                | reader => simp [readerOcc, Occurrence.event?] at hoe
                | delivered =>
                  simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
                  have := hy'.2; simp [Event.bump?, packet_completion, Shard.finished] at this
                | issued a e act mem =>
                  simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
                  have ha_eq : a = proxy q.val pid := hy'.1
                  subst ha_eq
                  rw [script_proxy] at mem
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
      have hi' : s.history[i]? = some (.issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩) := by
        have hlt := (List.getElem?_eq_some_iff.mp hi).1
        simp only [List.length_take] at hlt
        rwa [List.getElem?_take_of_lt (by omega)] at hi
      have hj' : s.history[j]? = some (.issued (proxy q.val pid) ⟨proxy q.val pid, arrive, .noValue⟩) := by
        have hlt := (List.getElem?_eq_some_iff.mp hj).1
        simp only [List.length_take] at hlt
        rwa [List.getElem?_take_of_lt (by omega)] at hj
      exact inv.uniqIssued _ _ i j hi' hj'
  refine ⟨.rendezvous 1, proxy k.val pid, proxy r.val pid, .shmem .release, .shmem .acquire, members, 1,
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

/-- Signed (K-T06.2, #160). Unconditional delivery-to-reader HB within one launch from the peer's K12 delivery to the destination's
K13/K14 reader segment (`Trust assumptions: none`, zero new `CountingEdge`s). It neither assumes nor proves the
§5.9 `Call.RunAdmitted`; the host stream order T06:398 → 405–406 is encoded in the launch (release/acquire on the
synthetic stream cell), not derived from a registered B3(b) use. The row with `RunAdmitted` is #1434. -/
theorem delivery_hb_reader_unconditional {tma rows cols pid w init cs f}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f)
    (r : Fin 4) {readIdx : Nat} {p : Addr}
    (hp : p.space = .global r.val)
    (hread : f.history[readIdx]? = some (readerOcc tma rows cols pid r))
    (hne : ShardReaders.reads r (rows * cols) ≠ ∅ ∨ ShardReaders.writes tma r rows cols pid ≠ ∅) :
    ∃ delIdx start waitIdx arrIdx ge4Idx relIdx acqIdx,
      delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < ge4Idx ∧ ge4Idx < relIdx ∧
      relIdx < acqIdx ∧ acqIdx < readIdx ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start) ∧
      f.history[waitIdx]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitFor (peer r).val, .noValue⟩) ∧
      f.history[arrIdx]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, arrive, .noValue⟩) ∧
      f.history[ge4Idx]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitAll, .noValue⟩) ∧
      f.history[relIdx]? = some (.issued (proxy r.val pid) (release r pid)) ∧
      f.history[acqIdx]? = some (.issued (ShardReaders.actor r pid) (acquire r pid)) ∧
      (∀ k : Fin 4, ∃ arrK, RoundEdge (launch tma rows cols pid w) f.history p arrK ge4Idx ∧
        f.history[arrK]? = some (.issued (proxy k.val pid) ⟨proxy k.val pid, arrive, .noValue⟩)) ∧
      HB (launch tma rows cols pid w) f.history p delIdx readIdx := by
  have inv := inv_run fresh run
  obtain ⟨q, hact_q, _, _, _, _, acqIdx, hacq_lt, hi_acq⟩ := inv.nonemptySeg readIdx _ _ _ hread hne
  have hqr : q = r := (actor_inj hact_q).symm
  subst hqr
  obtain ⟨relIdx, hrel_lt, hi_rel⟩ := inv.relBeforeAcq q acqIdx hi_acq
  obtain ⟨ge4Idx, hge4_lt, hi_ge4⟩ := inv.ge4BeforeRel q relIdx hi_rel
  obtain ⟨arrIdx, harr_lt, hi_arr⟩ := inv.arrBeforeGe4 q ge4Idx hi_ge4 q
  obtain ⟨waitIdx, hwait_lt, hi_wait⟩ := inv.waitBeforeArr q (peer q) arrIdx hi_arr
  obtain ⟨delIdx, start, hdel_lt, hi_del⟩ := inv.delBeforeWait q (peer q) waitIdx hi_wait
  have h1 : HB (launch tma rows cols pid w) f.history p delIdx waitIdx :=
    hb_del_wait inv hp hdel_lt hi_del hi_wait
  have h2 : HB (launch tma rows cols pid w) f.history p waitIdx arrIdx :=
    hb_po hwait_lt hi_wait hi_arr rfl rfl
  have h3 : HB (launch tma rows cols pid w) f.history p arrIdx ge4Idx :=
    .single ⟨_, _, hi_arr, hi_ge4, harr_lt, Or.inr (Or.inl (roundEdge_arrive_ge4 inv hp harr_lt hi_arr hi_ge4))⟩
  have h4 : HB (launch tma rows cols pid w) f.history p ge4Idx relIdx :=
    hb_po hge4_lt hi_ge4 hi_rel rfl rfl
  have h5 : HB (launch tma rows cols pid w) f.history p relIdx acqIdx :=
    hb_marker_uncond inv hrel_lt hi_rel hi_acq
  have h6 : HB (launch tma rows cols pid w) f.history p acqIdx readIdx :=
    hb_po hacq_lt hi_acq hread rfl rfl
  refine ⟨delIdx, start, waitIdx, arrIdx, ge4Idx, relIdx, acqIdx,
    hdel_lt, hwait_lt, harr_lt, hge4_lt, hrel_lt, hacq_lt,
    hi_del, hi_wait, hi_arr, hi_ge4, hi_rel, hi_acq, ?_,
    ((((h1.trans h2).trans h3).trans h4).trans h5).trans h6⟩
  intro k
  obtain ⟨arrK, hk_lt, hi_arrK⟩ := inv.arrBeforeGe4 q ge4Idx hi_ge4 k
  exact ⟨arrK, roundEdge_arrive_ge4 inv hp hk_lt hi_arrK hi_ge4, hi_arrK⟩

#axiomsClean delivery_hb_reader_unconditional
#print_trust_assumptions delivery_hb_reader_unconditional

/-- Source-facing delivery-to-reader HB within one launch through the §5.9 `HostBarrier` (`GE1` → M2
`RoundEdge` rendezvous → `GE4`) + same-rank B3(b) `CurrentStreamOrder.sourceCompletion`
for `T06:398 → 405–406`, paired with §5.9 `Call.RunAdmitted` (zero new `CountingEdge`s). -/
theorem delivery_hb_reader {tma rows cols pid w init cs f}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs f)
    (r : Fin 4) {readIdx : Nat} {p : Addr}
    (hp : p.space = .global r.val)
    (hread : f.history[readIdx]? = some (readerOcc tma rows cols pid r))
    (hne : ShardReaders.reads r (rows * cols) ≠ ∅ ∨ ShardReaders.writes tma r rows cols pid ≠ ∅)
    (joins : ∀ k ∈ world pid, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u)
    (streamOrder : Assumption.same_rank_current_stream_order (barrierToReduceUse r pid)) :
    (call pid r.val).RunAdmitted (world pid) issued round (launch tma rows cols pid w) f.history ∧
    ∃ delIdx start waitIdx arrIdx ge4Idx relIdx acqIdx,
      delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < ge4Idx ∧ ge4Idx < relIdx ∧
      relIdx < acqIdx ∧ acqIdx < readIdx ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start) ∧
      f.history[waitIdx]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitFor (peer r).val, .noValue⟩) ∧
      f.history[arrIdx]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, arrive, .noValue⟩) ∧
      f.history[ge4Idx]? = some (.issued (proxy r.val pid) ⟨proxy r.val pid, waitAll, .noValue⟩) ∧
      f.history[relIdx]? = some (.issued (proxy r.val pid) (release r pid)) ∧
      f.history[acqIdx]? = some (.issued (ShardReaders.actor r pid) (acquire r pid)) ∧
      (∀ k : Fin 4, ∃ arrK, RoundEdge (launch tma rows cols pid w) f.history p arrK ge4Idx ∧
        f.history[arrK]? = some (.issued (proxy k.val pid) ⟨proxy k.val pid, arrive, .noValue⟩)) ∧
      HB (launch tma rows cols pid w) f.history p ge4Idx acqIdx ∧
      HB (launch tma rows cols pid w) f.history p delIdx readIdx := by
  have inv := inv_run fresh run
  have hadm := reachable_admission r run joins
  obtain ⟨delIdx, start, waitIdx, arrIdx, ge4Idx, relIdx, acqIdx,
    hdel_lt, hwait_lt, harr_lt, hge4_lt, hrel_lt, hacq_lt,
    hi_del, hi_wait, hi_arr, hi_ge4, hi_rel, hi_acq, hrounds, _⟩ :=
    delivery_hb_reader_unconditional fresh run r hp hread hne
  let g : CurrentStreamOrder.GuardedHistory (launch tma rows cols pid w)
      (barrierToReduceUse r pid) (book r pid) ((book r pid).plan (barrierToReduceUse r pid)) f acqIdx :=
    { source := .pinned streamOrder (book_valid r pid)
      initial := init
      schedule := cs
      run := run
      initialZero := fresh r
      completionAt := fun _ => ge4Idx
      releaseAt := fun _ => relIdx
      beforeRelease := fun entry he => by
        simp [book, CurrentStreamOrder.Bookkeeping.plan] at he; subst he; exact hge4_lt
      atCompletion := fun entry he => by
        simp [book, CurrentStreamOrder.Bookkeeping.plan] at he; subst he
        exact ⟨_, hi_ge4, rfl⟩
      beforeWait := fun entry he => by
        simp [book, CurrentStreamOrder.Bookkeeping.plan] at he; subst he; exact hrel_lt
      atRelease := fun entry he => by
        simp [book, CurrentStreamOrder.Bookkeeping.plan] at he; subst he
        exact hi_rel
      atWait := hi_acq }
  have hstream : HB (launch tma rows cols pid w) f.history p ge4Idx acqIdx :=
    CurrentStreamOrder.sourceCompletion (barrierToReduceUse r pid) (book r pid) _ g
      (fun x hx => histOcc_onlyAdds_marker (inv.histClass x (List.mem_of_mem_take hx)) r)
      p (proxy r.val pid) (by simp [book])
  have h1 : HB (launch tma rows cols pid w) f.history p delIdx waitIdx :=
    hb_del_wait inv hp hdel_lt hi_del hi_wait
  have h2 : HB (launch tma rows cols pid w) f.history p waitIdx arrIdx :=
    hb_po hwait_lt hi_wait hi_arr rfl rfl
  have h3 : HB (launch tma rows cols pid w) f.history p arrIdx ge4Idx :=
    .single ⟨_, _, hi_arr, hi_ge4, harr_lt, Or.inr (Or.inl (roundEdge_arrive_ge4 inv hp harr_lt hi_arr hi_ge4))⟩
  have h6 : HB (launch tma rows cols pid w) f.history p acqIdx readIdx :=
    hb_po hacq_lt hi_acq hread rfl rfl
  exact ⟨hadm, delIdx, start, waitIdx, arrIdx, ge4Idx, relIdx, acqIdx,
    hdel_lt, hwait_lt, harr_lt, hge4_lt, hrel_lt, hacq_lt,
    hi_del, hi_wait, hi_arr, hi_ge4, hi_rel, hi_acq, hrounds, hstream,
    (((h1.trans h2).trans h3).trans hstream).trans h6⟩

#axiomsClean delivery_hb_reader
#print_trust_assumptions delivery_hb_reader

/-! ## 6. Unsigned theorems over the signed S4 predicates: DRF, NoFault, CanCompleteFromEveryPrefix, Completes, and ImplementsAll -/

private inductive AccessClass (tma : Bool) (rows cols pid : Nat)
    (o : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop where
  | marker (r : Fin 4) (hp : p = marker r) (hown : o.owner.rankOf = r.val)
      (ord : MemOrder) (hm : m = .atomic .gpu ord)
  | srcRd (r : Fin 4) (j : Fin (rows * cols)) (hp : p = Shard.source r (rows * cols) j) (hk : k = .load)
  | delWr (r : Fin 4) (start : Nat) (j : Fin (rows * cols))
      (ho : o = .delivered (Shard.sender r) (Shard.packet r (rows * cols)) start)
      (hp : p = Shard.dest r (rows * cols) j)
  | rdP2p (r : Fin 4) (ho : o = readerOcc tma rows cols pid r)
      (hp : p ∈ ShardReaders.reads r (rows * cols))
  | wrOut (r : Fin 4) (ho : o = readerOcc tma rows cols pid r)
      (hp : p ∈ ShardReaders.writes tma r rows cols pid)

private theorem classify_access {tma rows cols pid o p k m}
    (hc : HistOcc tma rows cols pid o) (hacc : o.access p k m) :
    AccessClass tma rows cols pid o p k m := by
  cases hc with
  | idle => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | reader r =>
    cases k <;> cases m <;> simp [readerOcc, Occurrence.access] at hacc
    · exact .rdP2p r rfl hacc
    · exact .wrOut r rfl hacc
  | delivered r start =>
    obtain ⟨_, _, j, hp⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hacc
    exact .delWr r start j rfl hp
  | issued a e act mem =>
    rcases active_cases act with ⟨r, rfl⟩ | ⟨hpid, r, rfl⟩ | ⟨r, rfl⟩
    · by_cases hpid : pid = 0
      · subst hpid; rw [script_sender_zero] at mem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
        rcases mem with rfl | rfl
        · obtain ⟨hk, _, j, hp⟩ := (initiate_accesses_iff r (rows * cols) k p m).mp hacc
          exact .srcRd r j hp hk
        · simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨rfl, rfl, rfl⟩ := hacc
          exact .marker r rfl rfl .acquire rfl
      · rw [script_sender_pos rows cols pid hpid r, List.mem_singleton] at mem
        subst mem
        obtain ⟨hk, _, j, hp⟩ := (initiate_accesses_iff r (rows * cols) k p m).mp hacc
        exact .srcRd r j hp hk
    · rw [script_actor_pos rows cols pid hpid r, List.mem_singleton] at mem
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

/-- All-interleavings signed `DRF` for arbitrary `tma`, `rows`, `cols`, `pid`, `w`,
requiring only initially zero private stream markers (`Trust assumptions: none`,
zero new `CountingEdge`s). -/
theorem shard_drf {tma rows cols pid w init}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0) :
    DRF (launch tma rows cols pid w) init := by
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
    | rdP2p _ _ hp₂ =>
      exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") hp₂.2.1
    | wrOut r₂ _ hp₂ =>
      exact writes_ne_marker tma r₂ r₁ rows cols pid hp₂
  | srcRd r₁ j₁ hp₁ hk₁ =>
    subst hp₁; subst hk₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region hp₂)
    | srcRd _ _ _ hk₂ =>
      subst hk₂; simp [AccessKind.writes] at hwr
    | delWr _ _ _ _ hp₂ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region hp₂)
    | rdP2p _ _ hp₂ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") hp₂.2.1
    | wrOut r₂ _ hp₂ =>
      exact writes_ne_source tma r₂ r₁ rows cols pid j₁ hp₂
  | delWr r₁ st₁ j₁ hx₁ hp₁ =>
    subst hx₁; subst hp₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region hp₂)
    | srcRd _ _ hp₂ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp₂)
    | delWr r₂ st₂ _ hy₂ hp₂ =>
      subst hy₂
      have hsp := congrArg Addr.space hp₂
      rw [dest_space, dest_space] at hsp
      have hrr : r₁ = r₂ := peer_inj (Fin.ext (Space.global.inj hsp))
      subst hrr
      have hij : i = j := inv.uniqDel r₁ i j st₁ st₂ hi hj
      omega
    | rdP2p r₂ hy₂ hp₂ =>
      subst hy₂
      have hsp : (Shard.dest r₁ (rows * cols) j₁).space = .global r₂.val := hp₂.1
      rw [dest_space] at hsp
      have hr2 : r₂ = peer r₁ := Fin.ext (Space.global.inj hsp).symm
      subst hr2
      have hne : ShardReaders.reads (peer r₁) (rows * cols) ≠ ∅ ∨
          ShardReaders.writes tma (peer r₁) rows cols pid ≠ ∅ :=
        Or.inl (Set.nonempty_iff_ne_empty.mp ⟨_, hp₂⟩)
      obtain ⟨delIdx, start, _, _, _, _, _, _, _, _, _, _, _, hdel, _, _, _, _, _, _, hhb⟩ :=
        delivery_hb_reader_unconditional fresh run (peer r₁) (dest_space r₁ _ _) hj hne
      rw [peer_peer] at hdel
      have heq : i = delIdx := inv.uniqDel r₁ i delIdx st₁ start hi hdel
      subst heq
      exact hnotHB hhb
    | wrOut r₂ _ hp₂ =>
      exact writes_ne_dest tma r₂ r₁ rows cols pid j₁ hp₂
  | rdP2p r₁ hx₁ hp₁ =>
    subst hx₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (hp₁.2.1.symm.trans (congrArg Addr.region hp₂))
    | srcRd _ _ hp₂ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "rs_per_node") (hp₁.2.1.symm.trans (congrArg Addr.region hp₂))
    | delWr r₂ st₂ j₂ hy₂ hp₂ =>
      subst hy₂; subst hp₂
      have hsp : (Shard.dest r₂ (rows * cols) j₂).space = .global r₁.val := hp₁.1
      rw [dest_space] at hsp
      have hr1 : r₁ = peer r₂ := Fin.ext (Space.global.inj hsp).symm
      subst hr1
      have hne : ShardReaders.reads (peer r₂) (rows * cols) ≠ ∅ ∨
          ShardReaders.writes tma (peer r₂) rows cols pid ≠ ∅ :=
        Or.inl (Set.nonempty_iff_ne_empty.mp ⟨_, hp₁⟩)
      obtain ⟨delIdx, start, _, _, _, _, _, h1, h2, h3, h4, h5, h6, hdel, _, _, _, _, _, _, _⟩ :=
        delivery_hb_reader_unconditional fresh run (peer r₂) (p := Shard.dest r₂ (rows * cols) j₂)
          (dest_space r₂ (rows * cols) j₂) hi hne
      rw [peer_peer] at hdel
      have heq : j = delIdx := inv.uniqDel r₂ j delIdx st₂ start hj hdel
      omega
    | rdP2p _ hy₂ _ =>
      subst hy₂
      cases k₁ <;> cases m₁ <;> simp [readerOcc, Occurrence.access] at hax
      · cases k₂ <;> cases m₂ <;> simp [readerOcc, Occurrence.access] at hay
        · simp [AccessKind.writes] at hwr
        · obtain ⟨_, _, h⟩ := hay
          exact (by decide : ("p2p" : RegionName) ≠ "output") (hp₁.2.1.symm.trans (congrArg Addr.region h))
      · obtain ⟨_, _, h⟩ := hax
        exact (by decide : ("p2p" : RegionName) ≠ "output") (hp₁.2.1.symm.trans (congrArg Addr.region h))
    | wrOut _ _ hp₂ =>
      obtain ⟨_, _, h⟩ := hp₂
      exact (by decide : ("p2p" : RegionName) ≠ "output") (hp₁.2.1.symm.trans (congrArg Addr.region h))
  | wrOut r₁ hx₁ hp₁ =>
    subst hx₁
    cases cy with
    | marker r₂ hp₂ _ _ _ =>
      subst hp₂; exact writes_ne_marker tma r₁ r₂ rows cols pid hp₁
    | srcRd r₂ j₂ hp₂ _ =>
      subst hp₂; exact writes_ne_source tma r₁ r₂ rows cols pid j₂ hp₁
    | delWr r₂ _ j₂ _ hp₂ =>
      subst hp₂; exact writes_ne_dest tma r₁ r₂ rows cols pid j₂ hp₁
    | rdP2p _ _ hp₂ =>
      obtain ⟨_, _, h⟩ := hp₁
      exact (by decide : ("output" : RegionName) ≠ "p2p") ((congrArg Addr.region h).symm.trans hp₂.2.1)
    | wrOut r₂ hy₂ hp₂ =>
      subst hy₂
      have hne : ShardReaders.reads r₁ (rows * cols) ≠ ∅ ∨
          ShardReaders.writes tma r₁ rows cols pid ≠ ∅ :=
        Or.inr (Set.nonempty_iff_ne_empty.mp ⟨_, hp₁⟩)
      obtain ⟨_, _, h1⟩ := hp₁
      obtain ⟨_, _, h2⟩ := hp₂
      have hrr : r₁ = r₂ := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
      subst hrr
      obtain ⟨_, _, _, _, _, huniq, _⟩ := inv.nonemptySeg i _ _ _ hi hne
      have heq := huniq j hj
      omega

#axiomsClean shard_drf
#print_trust_assumptions shard_drf

private theorem valid_values_of_delivered {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords)
    {s : Config Nat} (inv : Inv tma rows cols (owner tma u) w init s)
    (r : Fin 4) (hdel : delCount rows cols s.history (peer r) = 1) :
    ∃ val, values tma r rows cols (owner tma u) s.mem = some val ∧
      ∀ v : Coordinate rows cols, owner tma v = owner tma u →
        val (output r (offset v)) =
          bf16Payload (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
  let words (q : Fin 2) : Fin (rows * cols) → Word :=
    if q = node r then ownWords r else srcWords (peer r)
  have hdiff (q : Fin 2) : other q ≠ q := by fin_cases q <;> decide
  have hatS (q : Fin 2) (j : Fin (rows * cols)) :
      readBF16 (s.mem.cell (slot r q (rows * cols) j)) = some (words q j) := by
    by_cases hq : q = node r
    · subst q; rw [inv.memOwn r j]; simpa [words] using valid.ownAt r j
    · have ho : q = other (node r) := by
        have eqv (a b : Fin 2) (h : a ≠ b) : a = other b := by fin_cases a <;> fin_cases b <;> trivial
        exact eqv q (node r) hq
      rw [ho, ← ShardReaders.peer_dest, inv.memDst (peer r) j, if_pos hdel]
      simpa [words, hdiff] using valid.srcAt (peer r) j
  have hproof (v : Coordinate rows cols) :
      ∃ f, ShardReaders.execute tma r rows cols (owner tma v) s.mem = some f ∧
        (f.read "output" (offset v)).read .bf16 = some (sum r words v) := by
    cases tma
    · exact ShardReaders.k14_output r v s.mem (fun q => words q (index v)) (fun q => hatS q (index v))
    · exact ShardReaders.k13_output r v s.mem (fun q => words q (index v)) (fun q => hatS q (index v))
  obtain ⟨val, hval, hsel⟩ := checked_values tma r u s.mem words hproof
  refine ⟨val, hval, fun v hv => ?_⟩
  simpa [sum, words, hdiff] using hsel v hv

private theorem inFlight_implies_pending_dst {tma rows cols pid w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s)
    {p : Addr} (hf : InFlight s.trace p) :
    ∃ r : Fin 4, 0 < pendingOf rows cols s r ∧ p ∈ (Shard.packet r (rows * cols)).dst := by
  have inv := inv_run fresh run
  obtain ⟨tr, hlive, hp⟩ := hf
  have hbal := runBalance run tr (by simp [balanced, Launch.initial, Machine.trace])
  unfold balanced at hbal
  unfold Transfer.pending at hlive
  have hpos : 0 < s.pending.countP (fun o => decide (o.transfer = tr)) := by omega
  obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hpos
  have htr : o.transfer = tr := of_decide_eq_true heq
  obtain ⟨r, ho_eq⟩ := inv.pendingClass o ho
  have htr_r : tr = Shard.packet r (rows * cols) := by rw [← htr, ho_eq]; rfl
  subst htr_r
  exact ⟨r, hpos, hp⟩

private theorem not_inFlight_non_p2p {tma rows cols pid w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s)
    {p : Addr} (hreg : p.region ≠ "p2p") : ¬ InFlight s.trace p := by
  intro hf
  obtain ⟨r, _, hp⟩ := inFlight_implies_pending_dst fresh run hf
  rw [packet_dst] at hp
  obtain ⟨j, _, rfl⟩ := List.mem_map.mp hp
  exact hreg rfl

private theorem owns_single (a : Agent) {x : Emission} (h : x.actor = a) :
    ∀ y ∈ [x], y.actor.within a := by simpa [h] using Tests.FetchAddObservation.own a

private theorem fire_enabled_or_blocked_wait {l : Launch Nat} {s : Config Nat} {a k}
    (c : Counter) (n : Nat) (mode : Mode)
    (hpc : s.pc a = some (.waiting ⟨a, .wait c .ge n mode, .noValue⟩ [] k))
    (hacc : (Event.wait c .ge n mode).AccessibleBy l.symm a)
    (hfree : ∀ k' p m', (k', p, m') ∈ (Event.wait c .ge n mode).accesses → ¬ InFlight s.trace p)
    {actual : Nat} (hcnt : s.count? l.initialCount c = some actual) :
    (∃ z, step l s (.agent a) z) ∨
    ((∀ y ∈ ([⟨a, .wait c .ge n mode, .noValue⟩] : List Emission), y.actor.within a) ∧
      BlockedGroup l a s.toMachine [⟨a, .wait c .ge n mode, .noValue⟩]) := by
  by_cases hpf : PendingFence s.toMachine ⟨a, .wait c .ge n mode, .noValue⟩
  · exact Or.inr ⟨owns_single a rfl, [], _, [], s.toMachine, [], rfl, .nil _, hacc, hfree, Or.inl hpf⟩
  by_cases hen : n ≤ actual
  · exact Or.inl ⟨_, .fire hpc (owns_single a rfl) (.cons hacc hfree hpf (.wait _ _ _ _ _ actual hcnt hen) (.nil _))⟩
  · exact Or.inr ⟨owns_single a rfl, [], _, [], s.toMachine, [], rfl, .nil _, hacc, hfree,
      Or.inr ⟨c, .ge, n, mode, actual, rfl, rfl, hcnt, hen⟩⟩

/-- All-interleavings signed fault freedom on any arbitrary `rows × cols` shard
for any valid coordinate `u : Coordinate rows cols` (`Trust assumptions: none`). -/
theorem shard_no_fault {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords)
    {cs f} (run : Run (launch tma rows cols (owner tma u) w)
      ((launch tma rows cols (owner tma u) w).initial init) cs f) :
    ¬ Fault (launch tma rows cols (owner tma u) w) f := by
  let pid := owner tma u
  let l := launch tma rows cols pid w
  have inv := inv_run valid.fresh run
  rintro (⟨a, cursor, atPC, disabled, unblocked⟩ | ⟨o, ho, bad⟩)
  swap
  · obtain ⟨r, ho_eq⟩ := inv.pendingClass o ho
    have htr : o.transfer = Shard.packet r (rows * cols) := by rw [ho_eq]; rfl
    rcases bad with bad | ⟨k, p, m, hp, hdead⟩ | ⟨b, hb, _, hnone⟩ | ⟨b, p, hb, hw, _⟩
    · apply bad
      rw [htr]; intro k p m hp
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hp
      exact ⟨trivial, Or.inr rfl⟩
    · rw [htr] at hp
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hp
      exact hdead (by rw [dest_space]; exact Space.live_of_lifetime_kernel rfl)
    · rw [htr, packet_completion] at hb; cases hb; simp [Machine.count?, Shard.finished] at hnone
    · rw [htr, packet_completion] at hb; cases hb; cases hw
  have hact : isActive pid a = Bool.true := by
    cases ha : isActive pid a
    · rw [inv.inactive a ha] at atPC; cases atPC
    · rfl
  cases cursor with
  | ready pc =>
    by_cases hread : ∃ r : Fin 4, a = ShardReaders.actor r pid ∧
        pc = (script rows cols pid (ShardReaders.actor r pid)).length
    · obtain ⟨r, rfl, rfl⟩ := hread
      have hacq_mem : (book r pid).acquire ∈ agentEvents (ShardReaders.actor r pid) f.history := by
        have hp := inv.pos (ShardReaders.actor r pid)
        rw [atPC] at hp; rw [hp.2, List.take_length]
        by_cases hpid : pid = 0
        · have heq : ShardReaders.actor r pid = Shard.sender r := by rw [hpid]; rfl
          rw [heq, hpid, script_sender_zero]; simp
        · rw [script_actor_pos rows cols pid hpid r]; simp
      obtain ⟨i_acq, hi_acq⟩ := issued_mem_of_agentEvents inv.histClass hacq_mem
      obtain ⟨i_rel, _, hi_rel⟩ := inv.relBeforeAcq r i_acq hi_acq
      obtain ⟨i_g, _, hi_g⟩ := inv.ge4BeforeRel r i_rel hi_rel
      obtain ⟨i_a, _, hi_a⟩ := inv.arrBeforeGe4 r i_g hi_g r
      obtain ⟨i_w, _, hi_w⟩ := inv.waitBeforeArr r (peer r) i_a hi_a
      obtain ⟨i_d, _, _, hi_d⟩ := inv.delBeforeWait r (peer r) i_w hi_w
      have hdel_peer : delCount rows cols f.history (peer r) = 1 := by
        have hpos_d : 0 < delCount rows cols f.history (peer r) :=
          List.countP_pos_iff.mpr ⟨_, List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi_d, rfl⟩, by simp⟩
        have hle := inv.balance (peer r)
        split_ifs at hle <;> omega
      have hpend_peer : pendingOf rows cols f (peer r) = 0 := by
        have hle := inv.balance (peer r); split_ifs at hle <;> omega
      obtain ⟨val, hval, _⟩ := valid_values_of_delivered u valid inv r hdel_peer
      apply disabled
      refine ⟨_, @step.segment _ l f (ShardReaders.actor r pid) _ (ShardReaders.segment tma r rows cols pid)
        (paint f.mem (ShardReaders.writes tma r rows cols pid) val) atPC
        (by simp [l, actor_segment_eq]) rfl ?_ (by show (values tma r rows cols pid f.mem).map _ = _; rw [hval]; rfl)⟩
      intro p hp
      have hsp : p.space = .global r.val := by
        rcases hp with hr | hw
        · exact hr.1
        · obtain ⟨_, _, rfl⟩ := hw; rfl
      refine ⟨by simp [AccessibleAt, Accessible, hsp, ShardReaders.actor, Agent.rankOf], ?_⟩
      intro hinf
      obtain ⟨q, hqpos, hqp⟩ := inFlight_implies_pending_dst valid.fresh run hinf
      rw [packet_dst] at hqp
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp hqp
      rw [dest_space] at hsp
      have hqp' : q = peer r := by
        rw [← peer_peer r] at hsp
        exact peer_inj (Fin.ext (Space.global.inj hsp))
      subst hqp'; omega
    · have hseg : (l.program a).segment pc = idle a := by
        simp only [l, launch]
        split_ifs with hr hmatch
        · exact (hread ⟨⟨a.rankOf, hr⟩, hmatch.1, by rw [← hmatch.1]; exact hmatch.2⟩).elim
        · rfl
        · rfl
      exact disabled ⟨_, .segment atPC hseg.symm rfl (by simp [idle]) rfl⟩
  | waiting x xs k =>
    have hpos := inv.pos a
    rw [atPC] at hpos
    obtain ⟨pc, e, atCode, rfl, rfl, _, _⟩ := hpos
    have hmem := List.mem_of_getElem? atCode
    rcases active_cases hact with ⟨r, rfl⟩ | ⟨hpid, r, rfl⟩ | ⟨r, rfl⟩
    · have he_cases : e = .initiate (Shard.packet r (rows * cols)) ∨ e = (book r pid).acquire := by
        change e ∈ script rows cols pid (Shard.sender r) at hmem
        by_cases hpid : pid = 0
        · rw [hpid, script_sender_zero] at hmem
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
          rcases hmem with rfl | rfl
          · exact Or.inl rfl
          · exact Or.inr (by simp [hpid])
        · rw [script_sender_pos rows cols pid hpid r, List.mem_singleton] at hmem
          exact Or.inl hmem
      rcases he_cases with rfl | rfl
      · apply disabled
        refine ⟨_, .fire atPC (owns_single _ rfl) (.cons ?_ ?_ (by simp [PendingFence])
          (.initiate _ _ (by simp [packet_src, packet_dst])) (.nil _))⟩
        · intro k' p m' hp
          obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) k' p m').mp hp
          exact ⟨trivial, Or.inl rfl⟩
        · intro k' p m' hp
          obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) k' p m').mp hp
          exact not_inFlight_non_p2p valid.fresh run (by simp [Shard.source])
      · exact (fire_enabled_or_blocked_wait (.word (marker r)) 1 (.atomic .gpu .acquire) atPC
          (by intro k' p m' hp; simp [Event.accesses] at hp
              obtain ⟨rfl, rfl, rfl⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
          (by intro k' p m' hp; simp [Event.accesses] at hp
              obtain ⟨rfl, rfl, rfl⟩ := hp; exact not_inFlight_non_p2p valid.fresh run (by simp [marker]))
          (inv.memMarker r)).elim disabled unblocked
    · rw [script_actor_pos rows cols pid hpid r, List.mem_singleton] at hmem
      subst hmem
      exact (fire_enabled_or_blocked_wait (.word (marker r)) 1 (.atomic .gpu .acquire) atPC
        (by intro k' p m' hp; simp [Event.accesses] at hp
            obtain ⟨rfl, rfl, rfl⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
        (by intro k' p m' hp; simp [Event.accesses] at hp
            obtain ⟨rfl, rfl, rfl⟩ := hp; exact not_inFlight_non_p2p valid.fresh run (by simp [marker]))
        (inv.memMarker r)).elim disabled unblocked
    · rw [script_proxy] at hmem
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · exact (fire_enabled_or_blocked_wait (.delivered (WorldBarrier.issuer 0)) 1 (.shmem .acquire) atPC
          (fun _ _ _ h => by simp [Event.accesses] at h) (fun _ _ _ h => by simp [Event.accesses] at h) rfl).elim disabled unblocked
      · exact (fire_enabled_or_blocked_wait (.delivered (WorldBarrier.issuer 1)) 1 (.shmem .acquire) atPC
          (fun _ _ _ h => by simp [Event.accesses] at h) (fun _ _ _ h => by simp [Event.accesses] at h) rfl).elim disabled unblocked
      · exact (fire_enabled_or_blocked_wait (.delivered (WorldBarrier.issuer 2)) 1 (.shmem .acquire) atPC
          (fun _ _ _ h => by simp [Event.accesses] at h) (fun _ _ _ h => by simp [Event.accesses] at h) rfl).elim disabled unblocked
      · exact (fire_enabled_or_blocked_wait (.delivered (WorldBarrier.issuer 3)) 1 (.shmem .acquire) atPC
          (fun _ _ _ h => by simp [Event.accesses] at h) (fun _ _ _ h => by simp [Event.accesses] at h) rfl).elim disabled unblocked
      · by_cases hpf : PendingFence f.toMachine ⟨proxy r.val pid, arrive, .noValue⟩
        · exact unblocked ⟨owns_single _ rfl, [], _, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ h => by simp [Event.accesses, Bump.accesses] at h,
            fun _ _ _ h => by simp [Event.accesses, Bump.accesses] at h, Or.inl hpf⟩
        · exact disabled ⟨_, .fire atPC (owns_single _ rfl) (.cons
            (fun _ _ _ h => by simp [Event.accesses, Bump.accesses] at h)
            (fun _ _ _ h => by simp [Event.accesses, Bump.accesses] at h)
            hpf (.bump _ _ (Counter.value l.initialCount f.trace (.rendezvous 1)) (fun _ => rfl)) (.nil _))⟩
      · exact (fire_enabled_or_blocked_wait (.rendezvous 1) 4 (.shmem .acquire) atPC
          (fun _ _ _ h => by simp [Event.accesses] at h) (fun _ _ _ h => by simp [Event.accesses] at h) rfl).elim disabled unblocked
      · apply disabled
        refine ⟨_, .fire atPC (owns_single _ rfl) (.cons ?_ ?_ (by simp [PendingFence])
          (.bump _ _ (if 7 ≤ proxyCount pid f.history r then 1 else 0) (fun _ => inv.memMarker r)) (.nil _))⟩
        · intro k' p m' hp; simp [Event.accesses, Bump.accesses] at hp
          obtain ⟨rfl, rfl, rfl⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
        · intro k' p m' hp; simp [Event.accesses, Bump.accesses] at hp
          obtain ⟨rfl, rfl, rfl⟩ := hp; exact not_inFlight_non_p2p valid.fresh run (by simp [marker])

#axiomsClean shard_no_fault
#print_trust_assumptions shard_no_fault

/-! ### Deadlock freedom (`CanCompleteFromEveryPrefix`), `Completes`, and `ImplementsAll` -/

private theorem pending_deliver_one {tma rows cols pid w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s)
    {o : Outstanding} {rest : List Outstanding} (hp : s.pending = o :: rest) :
    ∃ z, step (launch tma rows cols pid w) s (.delivery o.start) z ∧ z.pending = rest ∧
      (∀ a, z.pc a = s.pc a) ∧
      (∀ a, agentEvents a z.history = agentEvents a s.history) := by
  have inv := inv_run fresh run
  obtain ⟨r, ho_eq⟩ := inv.pendingClass o (by rw [hp]; simp)
  have htr : o.transfer = Shard.packet r (rows * cols) := by rw [ho_eq]; rfl
  have hrest_ne : ∀ other ∈ rest, ∃ q : Fin 4, q ≠ r ∧ other.transfer = Shard.packet q (rows * cols) := by
    intro other hmem
    obtain ⟨q, hq_eq⟩ := inv.pendingClass other (by rw [hp]; exact List.mem_cons_of_mem _ hmem)
    have hq_tr : other.transfer = Shard.packet q (rows * cols) := by rw [hq_eq]; rfl
    refine ⟨q, ?_, hq_tr⟩
    intro hqr; subst q
    have hbal := inv.balance r
    have hge2 : 2 ≤ pendingOf rows cols s r := by
      have hpos : 0 < rest.countP (fun x => decide (x.transfer = Shard.packet r (rows * cols))) :=
        List.countP_pos_iff.mpr ⟨other, hmem, by simp [hq_tr]⟩
      unfold pendingOf
      rw [hp, List.countP_cons_of_pos (by simp [htr])]
      omega
    split_ifs at hbal <;> omega
  refine ⟨_, step.deliver (pre := []) (post := rest) (o := o) (b := Shard.finished r)
    (old := Counter.value (launch tma rows cols pid w).initialCount s.trace (.delivered (Shard.sender r)))
    hp (by rw [htr]; exact packet_completion r (rows * cols)) (fun _ => rfl)
    (fun prior hmem hfb => by
      obtain ⟨q, hne, hq_tr⟩ := hrest_ne prior hmem
      obtain ⟨_, _, _, px, hpx, py, hpy, rk, hpxs, hpys⟩ := hfb
      rw [hq_tr, packet_dst] at hpx
      rw [htr, packet_dst] at hpy
      obtain ⟨jx, _, rfl⟩ := List.mem_map.mp hpx
      obtain ⟨jy, _, rfl⟩ := List.mem_map.mp hpy
      rw [dest_space] at hpxs hpys
      exact hne (peer_inj (Fin.ext ((Space.global.inj hpxs).trans (Space.global.inj hpys).symm))))
    (fun _ h => by cases h) ?_ (fun k p m hm other hmem hpother => by
      rw [htr] at hm
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hm
      obtain ⟨q, hne, hq_tr⟩ := hrest_ne other hmem
      rw [hq_tr, packet_dst] at hpother
      obtain ⟨j', _, heq⟩ := List.mem_map.mp hpother
      have hsp := congrArg Addr.space heq
      rw [dest_space, dest_space] at hsp
      exact hne (peer_inj (Fin.ext (Space.global.inj hsp)))),
    rfl, fun _ => rfl, fun a => by
      change agentEvents a (s.history ++ [Occurrence.delivered _ _ _]) = _
      rw [agentEvents_append, agentEvents_delivered, List.append_nil]⟩
  rw [htr]; intro k p m hm
  obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hm
  exact ⟨trivial, Or.inr rfl⟩

private theorem drain_pending {tma rows cols pid w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s) :
    ∃ ds z, Run (launch tma rows cols pid w) s ds z ∧ z.pending = [] ∧
      (∀ a, z.pc a = s.pc a) ∧
      (∀ a, agentEvents a z.history = agentEvents a s.history) ∧
      (∀ r : Fin 4, k12Issued z.history r → delCount rows cols z.history r = 1) := by
  suffices h : ∀ n (cs : Schedule) (s : Config Nat),
      s.pending.length = n →
      Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s →
      ∃ ds z, Run (launch tma rows cols pid w) s ds z ∧ z.pending = [] ∧
        (∀ a, z.pc a = s.pc a) ∧ (∀ a, agentEvents a z.history = agentEvents a s.history) by
    obtain ⟨ds, z, hz, hemp, hpc, hae⟩ := h s.pending.length cs s rfl run
    refine ⟨ds, z, hz, hemp, hpc, hae, fun r hki => ?_⟩
    have invz := inv_run fresh (appendRun run hz)
    have hbal := invz.balance r
    rw [if_pos hki] at hbal
    have hp0 : pendingOf rows cols z r = 0 := by simp [pendingOf, hemp]
    omega
  intro n
  induction n with
  | zero =>
    intro cs s hlen _
    exact ⟨[], s, .nil _, List.eq_nil_of_length_eq_zero hlen, fun _ => rfl, fun _ => rfl⟩
  | succ n ih =>
    intro cs s hlen hrun
    cases hp : s.pending with
    | nil => simp [hp] at hlen
    | cons o rest =>
      obtain ⟨z1, hst, hz1p, hpc1, hae1⟩ := pending_deliver_one fresh hrun hp
      have hlen1 : z1.pending.length = n := by rw [hz1p]; simp [hp] at hlen; exact hlen
      obtain ⟨ds, z, hz, hemp, hpc, hae⟩ := ih (cs ++ [.delivery o.start]) z1 hlen1 (appendRun hrun (.cons hst (.nil _)))
      exact ⟨.delivery o.start :: ds, z, .cons hst hz, hemp,
        fun a => (hpc a).trans (hpc1 a), fun a => (hae a).trans (hae1 a)⟩

private theorem finish_k12_issue {tma rows cols pid w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s)
    (r : Fin 4) :
    ∃ ds z, Run (launch tma rows cols pid w) s ds z ∧ k12Issued z.history r ∧
      (∀ q : Fin 4, k12Issued s.history q → k12Issued z.history q) := by
  have inv := inv_run fresh run
  by_cases hki : k12Issued s.history r
  · exact ⟨[], s, .nil _, hki, fun _ h => h⟩
  · have hpos := inv.pos (Shard.sender r)
    have hpc0_or_wait : s.pc (Shard.sender r) = some (.ready 0) ∨
        ∃ k, s.pc (Shard.sender r) = some (.waiting ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] k) := by
      have hlen0 : (agentEvents (Shard.sender r) s.history).length = 0 := by unfold k12Issued at hki; omega
      have hscr0 : (script rows cols pid (Shard.sender r))[0]? = some (.initiate (Shard.packet r (rows * cols))) := by
        by_cases hpid : pid = 0
        · subst hpid; rw [script_sender_zero]; rfl
        · rw [script_sender_pos rows cols pid hpid r]; rfl
      have hscrlen : 0 < (script rows cols pid (Shard.sender r)).length := by
        by_cases hpid : pid = 0
        · subst hpid; rw [script_sender_zero]; simp
        · rw [script_sender_pos rows cols pid hpid r]; simp
      cases hpc : s.pc (Shard.sender r) with
      | none => rw [hpc] at hpos; rw [hpos] at hlen0; omega
      | some cur =>
        rw [hpc] at hpos
        cases cur with
        | ready pc =>
          obtain ⟨hle, hseen⟩ := hpos
          rw [hseen, List.length_take] at hlen0
          have : pc = 0 := by omega
          subst this; exact Or.inl rfl
        | waiting x xs k =>
          obtain ⟨pc, e, atC, rfl, rfl, _, hseen⟩ := hpos
          rw [hseen, List.length_take] at hlen0
          have hlt := (List.getElem?_eq_some_iff.mp atC).1
          have : pc = 0 := by omega
          subst this; rw [hscr0] at atC; cases atC
          exact Or.inr ⟨k, rfl⟩
    have fireFromWait {cs' s' k}
        (hrun' : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs' s')
        (hw : s'.pc (Shard.sender r) = some (.waiting ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] k)) :
        ∃ z, step (launch tma rows cols pid w) s' (.agent (Shard.sender r)) z ∧
          k12Issued z.history r ∧ (∀ q : Fin 4, k12Issued s'.history q → k12Issued z.history q) := by
      have hst : step (launch tma rows cols pid w) s' (.agent (Shard.sender r)) _ :=
        step.fire hw (owns_single _ rfl) (.cons
          (fun _ _ _ hp => by
            obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) _ _ _).mp hp
            exact ⟨trivial, Or.inl rfl⟩)
          (fun _ _ _ hp => by
            obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) _ _ _).mp hp
            exact not_inFlight_non_p2p fresh hrun' (by simp [Shard.source]))
          (by simp [PendingFence]) (.initiate _ _ (by simp [packet_src, packet_dst])) (.nil _))
      refine ⟨_, hst, ?_, fun q hq => ?_⟩
      · unfold k12Issued
        change 1 ≤ (agentEvents (Shard.sender r) (s'.history ++ [.issued (Shard.sender r) _])).length
        rw [agentEvents_append, agentEvents_issued_self]; simp
      · unfold k12Issued at hq ⊢
        change 1 ≤ (agentEvents (Shard.sender q) (s'.history ++ [.issued (Shard.sender r) _])).length
        rw [agentEvents_append, List.length_append]; omega
    rcases hpc0_or_wait with hr0 | ⟨k, hw⟩
    · have hidle : ((launch tma rows cols pid w).program (Shard.sender r)).segment 0 = idle (Shard.sender r) := by
        by_cases hpid : pid = 0
        · subst hpid
          have heq : Shard.sender r = ShardReaders.actor r 0 := rfl
          rw [heq, actor_segment_eq, actor_script_len]; simp
        · exact sender_pos_segment_idle tma rows cols pid hpid w r 0
      have hst1 : step (launch tma rows cols pid w) s (.agent (Shard.sender r)) _ :=
        .segment hr0 hidle.symm rfl (by simp [idle]) rfl
      have hw1 : (Function.update s.pc (Shard.sender r)
          (((launch tma rows cols pid w).program (Shard.sender r)).next 0 s.mem).cursor) (Shard.sender r) =
          some (.waiting ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] (fun _ => 1)) := by
        rw [Function.update_self]; simp only [launch]
        by_cases hpid : pid = 0
        · subst hpid; rw [script_sender_zero]; rfl
        · rw [script_sender_pos rows cols pid hpid r]; rfl
      obtain ⟨z, hst2, hkiz, hkeep⟩ := fireFromWait (appendRun run (.cons hst1 (.nil _))) hw1
      refine ⟨[.agent (Shard.sender r), .agent (Shard.sender r)], z, .cons hst1 (.cons hst2 (.nil _)), hkiz, fun q hq => ?_⟩
      apply hkeep q
      change 1 ≤ (agentEvents (Shard.sender q) (s.history ++ [.segment _ _ _])).length
      rw [agentEvents_append, agentEvents_segment, List.append_nil]; exact hq
    · obtain ⟨z, hst, hkiz, hkeep⟩ := fireFromWait run hw
      exact ⟨[.agent (Shard.sender r)], z, .cons hst (.nil _), hkiz, hkeep⟩

private theorem advance_proxy_to {tma rows cols pid w init}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (r : Fin 4) (target : Nat) (htarg : target ≤ 7) :
    ∀ n cs s,
      Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s →
      s.pending = [] →
      (∀ q : Fin 4, delCount rows cols s.history q = 1) →
      (target ≤ 5 ∨ 4 ≤ Counter.value (launch tma rows cols pid w).initialCount s.trace (.rendezvous 1)) →
      target - proxyCount pid s.history r = n →
      ∃ ds z, Run (launch tma rows cols pid w) s ds z ∧
        z.pending = [] ∧
        target ≤ proxyCount pid z.history r ∧
        (∀ q : Fin 4, proxyCount pid s.history q ≤ proxyCount pid z.history q) ∧
        (∀ q : Fin 4, delCount rows cols z.history q = 1) := by
  intro n
  induction n with
  | zero =>
    intro cs s _ hp hd _ hdiff
    exact ⟨[], s, .nil _, hp, by omega, fun _ => Nat.le_refl _, hd⟩
  | succ n ih =>
    intro cs s hrun hp hd hcond hdiff
    have inv := inv_run fresh hrun
    have hlt : proxyCount pid s.history r < target := by omega
    have hlt7 : proxyCount pid s.history r < 7 := by omega
    have hpos := inv.pos (proxy r.val pid)
    rw [script_proxy] at hpos
    have hscrlen : (ranks.map waitFor ++ [arrive, waitAll, (book r pid).release]).length = 7 := by simp [ranks]
    have hpc_cases : s.pc (proxy r.val pid) = some (.ready (proxyCount pid s.history r)) ∨
        ∃ e, (ranks.map waitFor ++ [arrive, waitAll, (book r pid).release])[proxyCount pid s.history r]? = some e ∧
          s.pc (proxy r.val pid) = some (.waiting ⟨proxy r.val pid, e, .noValue⟩ [] (fun _ => proxyCount pid s.history r + 1)) := by
      cases hpc : s.pc (proxy r.val pid) with
      | none =>
        rw [hpc] at hpos; unfold proxyCount at hlt7; rw [hpos, hscrlen] at hlt7; omega
      | some cur =>
        rw [hpc] at hpos
        cases cur with
        | ready pc =>
          obtain ⟨hle, hseen⟩ := hpos
          have heq : proxyCount pid s.history r = pc := by
            unfold proxyCount; rw [hseen, List.length_take]; omega
          rw [heq]; exact Or.inl rfl
        | waiting x xs k =>
          obtain ⟨pc, e, atC, rfl, rfl, hk, hseen⟩ := hpos
          have hltpc := (List.getElem?_eq_some_iff.mp atC).1
          have heq : proxyCount pid s.history r = pc := by
            unfold proxyCount; rw [hseen, List.length_take]; omega
          rw [heq]; refine Or.inr ⟨e, atC, ?_⟩
          have hk' : k = fun _ => pc + 1 := funext hk
          rw [hk']
    have fireOne {cs' s' e}
        (hrun' : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs' s')
        (hp' : s'.pending = [])
        (hd' : ∀ q : Fin 4, delCount rows cols s'.history q = 1)
        (hcond' : target ≤ 5 ∨ 4 ≤ Counter.value (launch tma rows cols pid w).initialCount s'.trace (.rendezvous 1))
        (hpc' : proxyCount pid s'.history r = proxyCount pid s.history r)
        (atC : (ranks.map waitFor ++ [arrive, waitAll, (book r pid).release])[proxyCount pid s'.history r]? = some e)
        (hw : s'.pc (proxy r.val pid) = some (.waiting ⟨proxy r.val pid, e, .noValue⟩ [] (fun _ => proxyCount pid s'.history r + 1))) :
        ∃ z, step (launch tma rows cols pid w) s' (.agent (proxy r.val pid)) z ∧
          z.pending = [] ∧
          proxyCount pid z.history r = proxyCount pid s'.history r + 1 ∧
          (∀ q : Fin 4, proxyCount pid s'.history q ≤ proxyCount pid z.history q) ∧
          (∀ q : Fin 4, delCount rows cols z.history q = 1) ∧
          (target ≤ 5 ∨ 4 ≤ Counter.value (launch tma rows cols pid w).initialCount z.trace (.rendezvous 1)) := by
      have inv' := inv_run fresh hrun'
      have hpf : ¬ PendingFence s'.toMachine ⟨proxy r.val pid, e, .noValue⟩ := by
        rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (change o ∈ s'.pending at ho; rw [hp'] at ho; cases ho)
      have hfree : ∀ k' p m', (k', p, m') ∈ e.accesses → ¬ InFlight s'.trace p := by
        intro k' p m' _ hinf
        obtain ⟨q, hqpos, _⟩ := inFlight_implies_pending_dst fresh hrun' hinf
        simp [pendingOf, hp'] at hqpos
      have mkFire {mem' v}
          (hacc : e.AccessibleBy (launch tma rows cols pid w).symm (proxy r.val pid))
          (hf : Fire (launch tma rows cols pid w) s'.toMachine ⟨proxy r.val pid, e, .noValue⟩ mem' s'.pending v) :
          ∃ z, step (launch tma rows cols pid w) s' (.agent (proxy r.val pid)) z ∧
            z.pending = [] ∧
            proxyCount pid z.history r = proxyCount pid s'.history r + 1 ∧
            (∀ q : Fin 4, proxyCount pid s'.history q ≤ proxyCount pid z.history q) ∧
            (∀ q : Fin 4, delCount rows cols z.history q = 1) ∧
            (target ≤ 5 ∨ 4 ≤ Counter.value (launch tma rows cols pid w).initialCount z.trace (.rendezvous 1)) := by
        have hst : step (launch tma rows cols pid w) s' (.agent (proxy r.val pid)) _ :=
          .fire hw (owns_single _ rfl) (.cons hacc hfree hpf hf (.nil _))
        have invZ := inv_step inv' hst
        refine ⟨_, hst, hp', ?_, ?_, ?_, ?_⟩
        · unfold proxyCount
          change (agentEvents (proxy r.val pid) (s'.history ++ [.issued (proxy r.val pid) _])).length = _
          rw [agentEvents_append, agentEvents_issued_self, List.length_append, List.length_singleton]
        · intro q
          unfold proxyCount
          change _ ≤ (agentEvents (proxy q.val pid) (s'.history ++ [.issued (proxy r.val pid) _])).length
          rw [agentEvents_append, List.length_append]; omega
        · intro q
          have hbal := invZ.balance q
          have hbal' := inv'.balance q
          have hpz : pendingOf rows cols
              { mem := mem', history := s'.history ++ [.issued (proxy r.val pid) ⟨proxy r.val pid, e, .noValue⟩],
                pending := s'.pending, pc := Function.update s'.pc (proxy r.val pid) (some (.ready (proxyCount pid s'.history r + 1))) } q = 0 := by
            simp [pendingOf, hp']
          have hps : pendingOf rows cols s' q = 0 := by simp [pendingOf, hp']
          have hki : k12Issued (s'.history ++ [.issued (proxy r.val pid) ⟨proxy r.val pid, e, .noValue⟩]) q ↔
              k12Issued s'.history q := by
            unfold k12Issued
            rw [agentEvents_append, agentEvents_issued_ne (proxy_ne_sender r q pid), List.append_nil]
          have hdq := hd' q
          by_cases hk : k12Issued s'.history q <;> (simp [hki, hk, hpz, hps, hdq] at hbal hbal' ⊢; try omega)
        · rcases hcond' with ht5 | hrend4
          · exact Or.inl ht5
          · right
            have hrendZ := invZ.rendCntEq
            rw [inv'.rendCntEq] at hrend4
            have hmono_if : ∀ q : Fin 4,
                (if 5 ≤ proxyCount pid s'.history q then 1 else 0) ≤
                (if 5 ≤ proxyCount pid (s'.history ++ [Occurrence.issued (proxy r.val pid) ⟨proxy r.val pid, e, .noValue⟩]) q then 1 else 0) := by
              intro q
              have hm : proxyCount pid s'.history q ≤
                  proxyCount pid (s'.history ++ [Occurrence.issued (proxy r.val pid) ⟨proxy r.val pid, e, .noValue⟩]) q := by
                unfold proxyCount; rw [agentEvents_append, List.length_append]; omega
              split_ifs <;> omega
            have h0 := hmono_if 0; have h1 := hmono_if 1; have h2 := hmono_if 2; have h3 := hmono_if 3
            change 4 ≤ Counter.value _ ((s'.history ++ [Occurrence.issued (proxy r.val pid) ⟨proxy r.val pid, e, .noValue⟩]).filterMap _) _
            change Counter.value _ ((s'.history ++ [Occurrence.issued (proxy r.val pid) ⟨proxy r.val pid, e, .noValue⟩]).filterMap _) _ = _ at hrendZ
            rw [hrendZ]
            dsimp only
            omega
      have hpc_lt : proxyCount pid s'.history r < 7 := by
        have hlt := (List.getElem?_eq_some_iff.mp atC).1
        simp [ranks] at hlt; exact hlt
      have hcases : proxyCount pid s'.history r = 0 ∨ proxyCount pid s'.history r = 1 ∨
          proxyCount pid s'.history r = 2 ∨ proxyCount pid s'.history r = 3 ∨
          proxyCount pid s'.history r = 4 ∨ proxyCount pid s'.history r = 5 ∨
          proxyCount pid s'.history r = 6 := by omega
      rcases hcases with hc | hc | hc | hc | hc | hc | hc
      · rw [hc] at atC; have he : e = waitFor 0 := Option.some.inj atC.symm; subst he
        exact mkFire (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
          (Fire.wait (proxy r.val pid) (.delivered (Shard.sender 0)) .ge 1 (.shmem .acquire) 1
            (by change some (Counter.value _ _ (.delivered (Shard.sender 0))) = _; rw [inv'.delCntEq 0, hd' 0]) (le_refl 1))
      · rw [hc] at atC; have he : e = waitFor 1 := Option.some.inj atC.symm; subst he
        exact mkFire (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
          (Fire.wait (proxy r.val pid) (.delivered (Shard.sender 1)) .ge 1 (.shmem .acquire) 1
            (by change some (Counter.value _ _ (.delivered (Shard.sender 1))) = _; rw [inv'.delCntEq 1, hd' 1]) (le_refl 1))
      · rw [hc] at atC; have he : e = waitFor 2 := Option.some.inj atC.symm; subst he
        exact mkFire (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
          (Fire.wait (proxy r.val pid) (.delivered (Shard.sender 2)) .ge 1 (.shmem .acquire) 1
            (by change some (Counter.value _ _ (.delivered (Shard.sender 2))) = _; rw [inv'.delCntEq 2, hd' 2]) (le_refl 1))
      · rw [hc] at atC; have he : e = waitFor 3 := Option.some.inj atC.symm; subst he
        exact mkFire (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
          (Fire.wait (proxy r.val pid) (.delivered (Shard.sender 3)) .ge 1 (.shmem .acquire) 1
            (by change some (Counter.value _ _ (.delivered (Shard.sender 3))) = _; rw [inv'.delCntEq 3, hd' 3]) (le_refl 1))
      · rw [hc] at atC; have he : e = arrive := Option.some.inj atC.symm; subst he
        exact mkFire (fun _ _ _ h => by simp [arrive, Event.accesses, Bump.accesses] at h)
          (Fire.bump (proxy r.val pid) ⟨.rendezvous 1, .add, 1, .shmem .release⟩
            (Counter.value (launch tma rows cols pid w).initialCount s'.trace (.rendezvous 1)) (fun _ => rfl))
      · rw [hc] at atC; have he : e = waitAll := Option.some.inj atC.symm; subst he
        have hge4 : 4 ≤ Counter.value (launch tma rows cols pid w).initialCount s'.trace (.rendezvous 1) := by
          rcases hcond' with ht5 | hrend4
          · omega
          · exact hrend4
        exact mkFire (fun _ _ _ h => by simp [waitAll, Event.accesses] at h)
          (Fire.wait (proxy r.val pid) (.rendezvous 1) .ge 4 (.shmem .acquire)
            (Counter.value (launch tma rows cols pid w).initialCount s'.trace (.rendezvous 1)) rfl hge4)
      · rw [hc] at atC; have he : e = (book r pid).release := Option.some.inj atC.symm; subst he
        exact mkFire
          (fun _ _ _ h => by
            simp [book, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
          (Fire.bump (proxy r.val pid) ⟨.word (marker r), .add, 1, .atomic .gpu .release⟩
            (if 7 ≤ proxyCount pid s'.history r then 1 else 0) (fun _ => inv'.memMarker r))
    rcases hpc_cases with hready | ⟨e, atC, hw⟩
    · have he_ex : ∃ e, (ranks.map waitFor ++ [arrive, waitAll, (book r pid).release])[proxyCount pid s.history r]? = some e := by
        exact ⟨_, List.getElem?_eq_getElem (by omega)⟩
      obtain ⟨e, atC⟩ := he_ex
      let s1 : Config Nat := { s with
        history := s.history ++ [.segment (proxy r.val pid) ∅ ∅]
        pc := Function.update s.pc (proxy r.val pid)
          (some (.waiting ⟨proxy r.val pid, e, .noValue⟩ [] (fun _ => proxyCount pid s.history r + 1))) }
      have hst1_raw : step (launch tma rows cols pid w) s (.agent (proxy r.val pid)) _ :=
        .segment hready (proxy_segment_idle tma rows cols pid w r _).symm rfl (by simp [idle]) rfl
      have hst1 : step (launch tma rows cols pid w) s (.agent (proxy r.val pid)) s1 := by
        simpa [s1, launch, script_proxy, atC, idle, Next.cursor] using hst1_raw
      have hrun1 : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init)
          (cs ++ [.agent (proxy r.val pid)]) s1 := appendRun hrun (.cons hst1 (.nil _))
      have hpc1 : proxyCount pid s1.history r = proxyCount pid s.history r := by
        unfold proxyCount; change (agentEvents _ (s.history ++ _)).length = _
        rw [agentEvents_append, agentEvents_segment, List.append_nil]
      have hw1 : s1.pc (proxy r.val pid) =
          some (.waiting ⟨proxy r.val pid, e, .noValue⟩ [] (fun _ => proxyCount pid s1.history r + 1)) := by
        simp [s1, hpc1]
      have hd1 : ∀ q, delCount rows cols s1.history q = 1 := fun q => by
        change delCount rows cols (s.history ++ _) q = 1
        rw [delCount_append_non_del s.history _ q (fun _ h => by simp [Occurrence.event?] at h)]; exact hd q
      have hcond1 : target ≤ 5 ∨ 4 ≤ Counter.value (launch tma rows cols pid w).initialCount s1.trace (.rendezvous 1) := by
        simpa [s1, Machine.trace, Config.toMachine, Occurrence.event?] using hcond
      obtain ⟨z1, hst2, hpz1, hpc_inc, hmono1, hd_z1, hcond_z1⟩ :=
        fireOne hrun1 hp hd1 hcond1 hpc1 (by rw [hpc1]; exact atC) hw1
      have hrun2 : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init)
          ((cs ++ [.agent (proxy r.val pid)]) ++ [.agent (proxy r.val pid)]) z1 :=
        appendRun hrun1 (.cons hst2 (.nil _))
      obtain ⟨ds, z, hrest, hpz, hge, hmono2, hdz⟩ :=
        ih _ z1 hrun2 hpz1 hd_z1 hcond_z1 (by omega)
      refine ⟨.agent (proxy r.val pid) :: .agent (proxy r.val pid) :: ds, z,
        .cons hst1 (.cons hst2 hrest), hpz, hge, fun q => ?_, hdz⟩
      have hq1 : proxyCount pid s1.history q = proxyCount pid s.history q := by
        unfold proxyCount; change (agentEvents _ (s.history ++ _)).length = _
        rw [agentEvents_append, agentEvents_segment, List.append_nil]
      exact (hq1 ▸ hmono1 q).trans (hmono2 q)
    · obtain ⟨z1, hst, hpz1, hpc_inc, hmono1, hd_z1, hcond_z1⟩ :=
        fireOne hrun hp hd hcond rfl atC hw
      obtain ⟨ds, z, hrest, hpz, hge, hmono2, hdz⟩ :=
        ih (cs ++ [.agent (proxy r.val pid)]) z1 (appendRun hrun (.cons hst (.nil _)))
          hpz1 hd_z1 hcond_z1 (by omega)
      exact ⟨.agent (proxy r.val pid) :: ds, z, .cons hst hrest, hpz, hge,
        fun q => (hmono1 q).trans (hmono2 q), hdz⟩

private theorem finish_proxy {tma rows cols pid w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s)
    (r : Fin 4) (hge7 : 7 ≤ proxyCount pid s.history r) :
    ∃ ds z, Run (launch tma rows cols pid w) s ds z ∧
      z.pending = s.pending ∧ z.pc (proxy r.val pid) = none ∧
      (∀ a, a ≠ proxy r.val pid → z.pc a = s.pc a) ∧
      (∀ a, agentEvents a z.history = agentEvents a s.history) := by
  have inv := inv_run fresh run
  have hpos := inv.pos (proxy r.val pid)
  rw [script_proxy] at hpos
  have hscrlen : (ranks.map waitFor ++ [arrive, waitAll, (book r pid).release]).length = 7 := by simp [ranks]
  cases hpc : s.pc (proxy r.val pid) with
  | none => exact ⟨[], s, .nil _, rfl, hpc, fun _ _ => rfl, fun _ => rfl⟩
  | some cur =>
    rw [hpc] at hpos
    cases cur with
    | ready pc =>
      obtain ⟨hle, hseen⟩ := hpos
      unfold proxyCount at hge7
      rw [hseen, List.length_take] at hge7
      have hpc7 : pc = 7 := by omega
      subst hpc7
      have hst : step (launch tma rows cols pid w) s (.agent (proxy r.val pid)) _ :=
        .segment hpc (proxy_segment_idle tma rows cols pid w r 7).symm rfl (by simp [idle]) rfl
      refine ⟨[.agent (proxy r.val pid)], _, .cons hst (.nil _), rfl, ?_,
        fun a hne => Function.update_of_ne hne _ _,
        fun a => by change agentEvents a (s.history ++ [.segment _ _ _]) = _; rw [agentEvents_append, agentEvents_segment, List.append_nil]⟩
      simp [Function.update_self, launch, script_proxy, ranks, Next.cursor]
    | waiting x xs k =>
      obtain ⟨pc, _, atC, _, _, _, hseen⟩ := hpos
      have hlt := (List.getElem?_eq_some_iff.mp atC).1
      unfold proxyCount at hge7
      rw [hseen, List.length_take] at hge7
      omega

private theorem finish_sender_pos {tma rows cols pid w init cs s}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch tma rows cols pid w) ((launch tma rows cols pid w).initial init) cs s)
    (hpid : pid ≠ 0) (r : Fin 4) (hki : k12Issued s.history r) :
    ∃ ds z, Run (launch tma rows cols pid w) s ds z ∧
      z.pending = s.pending ∧ z.pc (Shard.sender r) = none ∧
      (∀ a, a ≠ Shard.sender r → z.pc a = s.pc a) ∧
      (∀ a, agentEvents a z.history = agentEvents a s.history) := by
  have inv := inv_run fresh run
  have hpos := inv.pos (Shard.sender r)
  rw [script_sender_pos rows cols pid hpid r] at hpos
  cases hpc : s.pc (Shard.sender r) with
  | none => exact ⟨[], s, .nil _, rfl, hpc, fun _ _ => rfl, fun _ => rfl⟩
  | some cur =>
    rw [hpc] at hpos
    cases cur with
    | ready pc =>
      obtain ⟨hle, hseen⟩ := hpos
      unfold k12Issued at hki
      rw [hseen, List.length_take] at hki
      have hpc1 : pc = 1 := by simp at hle hki; omega
      subst hpc1
      have hst : step (launch tma rows cols pid w) s (.agent (Shard.sender r)) _ :=
        .segment hpc (sender_pos_segment_idle tma rows cols pid hpid w r 1).symm rfl (by simp [idle]) rfl
      refine ⟨[.agent (Shard.sender r)], _, .cons hst (.nil _), rfl, ?_,
        fun a hne => Function.update_of_ne hne _ _,
        fun a => by change agentEvents a (s.history ++ [.segment _ _ _]) = _; rw [agentEvents_append, agentEvents_segment, List.append_nil]⟩
      simp [Function.update_self, launch, script_sender_pos rows cols pid hpid r, Next.cursor]
    | waiting x xs k =>
      obtain ⟨pc, _, atC, _, _, _, hseen⟩ := hpos
      have hlt := (List.getElem?_eq_some_iff.mp atC).1
      unfold k12Issued at hki
      rw [hseen, List.length_take] at hki
      simp at hlt hki; omega

private theorem finish_reader {tma rows cols w init srcWords ownWords cs s}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords)
    (run : Run (launch tma rows cols (owner tma u) w)
      ((launch tma rows cols (owner tma u) w).initial init) cs s)
    (hp : s.pending = [])
    (hdel : ∀ q : Fin 4, delCount rows cols s.history q = 1)
    (hge7 : ∀ q : Fin 4, 7 ≤ proxyCount (owner tma u) s.history q)
    (r : Fin 4) :
    ∃ ds z, Run (launch tma rows cols (owner tma u) w) s ds z ∧
      z.pending = [] ∧ z.pc (ShardReaders.actor r (owner tma u)) = none ∧
      (∀ a, a ≠ ShardReaders.actor r (owner tma u) → z.pc a = s.pc a) ∧
      (∀ q : Fin 4, delCount rows cols z.history q = 1) ∧
      (∀ q : Fin 4, 7 ≤ proxyCount (owner tma u) z.history q) := by
  let pid := owner tma u
  let l := launch tma rows cols pid w
  have inv := inv_run valid.fresh run
  have hrunReader : ∀ {cs' s'},
      Run l (l.initial init) cs' s' → s'.pending = [] →
      (∀ q, delCount rows cols s'.history q = 1) →
      (∀ q, 7 ≤ proxyCount pid s'.history q) →
      s'.pc (ShardReaders.actor r pid) = some (.ready (script rows cols pid (ShardReaders.actor r pid)).length) →
      ∃ z, step l s' (.agent (ShardReaders.actor r pid)) z ∧
        z.pending = [] ∧ z.pc (ShardReaders.actor r pid) = none ∧
        (∀ a, a ≠ ShardReaders.actor r pid → z.pc a = s'.pc a) ∧
        (∀ q, delCount rows cols z.history q = 1) ∧
        (∀ q, 7 ≤ proxyCount pid z.history q) := by
    intro cs' s' hrun' hp' hd' h7' hpc'
    have inv' := inv_run valid.fresh hrun'
    obtain ⟨val, hval, _⟩ := valid_values_of_delivered u valid inv' r (hd' (peer r))
    have hst : step l s' (.agent (ShardReaders.actor r pid)) _ :=
      @step.segment _ l s' (ShardReaders.actor r pid) _ (ShardReaders.segment tma r rows cols pid)
        (paint s'.mem (ShardReaders.writes tma r rows cols pid) val) hpc'
        (by rw [actor_segment_eq, if_pos rfl]) rfl
        (fun p hacc => by
          have hsp : p.space = .global r.val := by
            rcases hacc with hr | hw
            · exact hr.1
            · obtain ⟨_, _, rfl⟩ := hw; rfl
          refine ⟨by simp [AccessibleAt, Accessible, hsp, ShardReaders.actor, Agent.rankOf], ?_⟩
          intro hinf
          obtain ⟨q, hqpos, _⟩ := inFlight_implies_pending_dst valid.fresh hrun' hinf
          simp [pendingOf, hp'] at hqpos)
        (by show (values tma r rows cols pid s'.mem).map _ = _; rw [hval]; rfl)
    refine ⟨_, hst, hp', ?_, fun a hne => Function.update_of_ne hne _ _, fun q => ?_, fun q => ?_⟩
    · simp [Function.update_self, l, launch, Next.cursor]
    · rw [delCount_append_non_del s'.history _ q (fun _ h => by simp [Occurrence.event?] at h)]; exact hd' q
    · unfold proxyCount; rw [agentEvents_append, agentEvents_segment, List.append_nil]; exact h7' q
  have hfireAcq : ∀ {cs' s' k},
      Run l (l.initial init) cs' s' → s'.pending = [] →
      (∀ q, delCount rows cols s'.history q = 1) →
      (∀ q, 7 ≤ proxyCount pid s'.history q) →
      s'.pc (ShardReaders.actor r pid) = some (.waiting (acquire r pid) [] k) →
      (∀ vs, k vs = (script rows cols pid (ShardReaders.actor r pid)).length) →
      ∃ z, step l s' (.agent (ShardReaders.actor r pid)) z ∧
        z.pending = [] ∧
        z.pc (ShardReaders.actor r pid) = some (.ready (script rows cols pid (ShardReaders.actor r pid)).length) ∧
        (∀ a, a ≠ ShardReaders.actor r pid → z.pc a = s'.pc a) ∧
        (∀ q, delCount rows cols z.history q = 1) ∧
        (∀ q, 7 ≤ proxyCount pid z.history q) := by
    intro cs' s' k hrun' hp' hd' h7' hw' hk'
    have inv' := inv_run valid.fresh hrun'
    have hmark := inv'.memMarker r
    rw [if_pos (h7' r)] at hmark
    have hst : step l s' (.agent (ShardReaders.actor r pid)) _ :=
      .fire hw' (owns_single _ rfl) (.cons
        (fun _ _ _ h => by
          simp [acquire, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
        (fun _ _ _ h => by
          simp [acquire, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact not_inFlight_non_p2p valid.fresh hrun' (by simp [marker]))
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (change o ∈ s'.pending at ho; rw [hp'] at ho; cases ho))
        (Fire.wait (ShardReaders.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hmark (le_refl 1)) (.nil _))
    refine ⟨_, hst, hp', ?_, fun a hne => Function.update_of_ne hne _ _, fun q => ?_, fun q => ?_⟩
    · simp [Function.update_self, hk']
    · rw [delCount_append_non_del s'.history _ q (fun _ h => by
        simp [Occurrence.event?, acquire, book, CurrentStreamOrder.Bookkeeping.acquire] at h)]
      exact hd' q
    · unfold proxyCount
      rw [agentEvents_append, agentEvents_issued_ne (proxy_ne_actor q r pid).symm, List.append_nil]
      exact h7' q
  have hpos := inv.pos (ShardReaders.actor r pid)
  cases hpc : s.pc (ShardReaders.actor r pid) with
  | none => exact ⟨[], s, .nil _, hp, hpc, fun _ _ => rfl, hdel, hge7⟩
  | some cur =>
    rw [hpc] at hpos
    have hacqIdx : (script rows cols pid (ShardReaders.actor r pid)).length = (if pid = 0 then 2 else 1) :=
      actor_script_len rows cols pid r
    cases cur with
    | ready pc =>
      obtain ⟨hle, hseen⟩ := hpos
      by_cases hlast : pc = (script rows cols pid (ShardReaders.actor r pid)).length
      · subst hlast
        obtain ⟨z, hst, hpz, hpcz, hoth, hdz, h7z⟩ := hrunReader run hp hdel hge7 hpc
        exact ⟨[.agent (ShardReaders.actor r pid)], z, .cons hst (.nil _), hpz, hpcz, hoth, hdz, h7z⟩
      · have hpc_acq : pc + 1 = (script rows cols pid (ShardReaders.actor r pid)).length ∧
            (script rows cols pid (ShardReaders.actor r pid))[pc]? = some (book r pid).acquire := by
          by_cases hpid : pid = 0
          · have hki : k12Issued s.history r := by
              have hbal := inv.balance r
              have hdr := hdel r
              split_ifs at hbal with h
              · exact h
              · omega
            have hpid' : owner tma u = 0 := hpid
            have heq : ShardReaders.actor r pid = Shard.sender r := by rw [hpid]; rfl
            unfold k12Issued at hki
            rw [← heq, hseen, List.length_take] at hki
            change pc ≤ (script rows cols pid (ShardReaders.actor r pid)).length at hle
            change pc ≠ (script rows cols pid (ShardReaders.actor r pid)).length at hlast
            rw [heq] at hle hlast ⊢
            rw [hpid', heq] at hki
            rw [script_sender_zero] at hki
            rw [hpid, script_sender_zero] at hle hlast ⊢
            simp only [List.length_cons, List.length_nil] at hle hlast hki
            have hpc1 : pc = 1 := by omega
            subst hpc1; simp
          · change pc ≤ (script rows cols pid (ShardReaders.actor r pid)).length at hle
            change pc ≠ (script rows cols pid (ShardReaders.actor r pid)).length at hlast
            rw [script_actor_pos rows cols pid hpid r] at hle hlast ⊢
            simp only [List.length_cons, List.length_nil] at hle hlast
            have hpc0 : pc = 0 := by omega
            subst hpc0; simp
        have hst1 : step l s (.agent (ShardReaders.actor r pid)) _ :=
          .segment hpc (by rw [actor_segment_eq, if_neg hlast]) rfl (by simp [idle]) rfl
        have hrun1 := appendRun run (.cons hst1 (.nil _))
        have hw1 : (Function.update s.pc (ShardReaders.actor r pid)
            ((l.program (ShardReaders.actor r pid)).next pc s.mem).cursor) (ShardReaders.actor r pid) =
            some (.waiting (acquire r pid) [] (fun _ => pc + 1)) := by
          rw [Function.update_self]; simp [l, launch, hpc_acq.2, acquire, Next.cursor]
        have hd1 : ∀ q, delCount rows cols (s.history ++ [.segment (ShardReaders.actor r pid) ∅ ∅]) q = 1 := fun q => by
          rw [delCount_append_non_del s.history _ q (fun _ h => by simp [Occurrence.event?] at h)]; exact hdel q
        have h71 : ∀ q, 7 ≤ proxyCount pid (s.history ++ [.segment (ShardReaders.actor r pid) ∅ ∅]) q := fun q => by
          unfold proxyCount; rw [agentEvents_append, agentEvents_segment, List.append_nil]; exact hge7 q
        obtain ⟨z1, hst2, hp1, hpc1, hoth1, hd1', h71'⟩ :=
          hfireAcq hrun1 hp hd1 h71 hw1 (fun _ => hpc_acq.1)
        obtain ⟨z2, hst3, hp2, hpc2, hoth2, hd2, h72⟩ :=
          hrunReader (appendRun hrun1 (.cons hst2 (.nil _))) hp1 hd1' h71' hpc1
        refine ⟨[.agent (ShardReaders.actor r pid), .agent (ShardReaders.actor r pid), .agent (ShardReaders.actor r pid)],
          z2, .cons hst1 (.cons hst2 (.cons hst3 (.nil _))), hp2, hpc2, fun a hne => ?_, hd2, h72⟩
        rw [hoth2 a hne, hoth1 a hne]; exact Function.update_of_ne hne _ _
    | waiting x xs k =>
      obtain ⟨pc, e, atC, rfl, rfl, hk, hseen⟩ := hpos
      have hpc_acq : pc + 1 = (script rows cols pid (ShardReaders.actor r pid)).length ∧
          e = (book r pid).acquire := by
        by_cases hpid : pid = 0
        · have hki : k12Issued s.history r := by
            have hbal := inv.balance r
            have hdr := hdel r
            split_ifs at hbal with h
            · exact h
            · omega
          have hpid' : owner tma u = 0 := hpid
          have heq : ShardReaders.actor r pid = Shard.sender r := by rw [hpid]; rfl
          unfold k12Issued at hki
          rw [← heq, hseen, List.length_take] at hki
          change (script rows cols pid (ShardReaders.actor r pid))[pc]? = some e at atC
          rw [heq] at atC ⊢
          rw [hpid', heq] at hki
          rw [script_sender_zero] at hki
          rw [hpid, script_sender_zero] at atC ⊢
          have hlt := (List.getElem?_eq_some_iff.mp atC).1
          simp only [List.length_cons, List.length_nil] at hlt hki
          have hpc1 : pc = 1 := by omega
          subst hpc1; simp at atC ⊢; exact atC.symm
        · change (script rows cols pid (ShardReaders.actor r pid))[pc]? = some e at atC
          rw [script_actor_pos rows cols pid hpid r] at atC ⊢
          have hlt := (List.getElem?_eq_some_iff.mp atC).1
          simp only [List.length_cons, List.length_nil] at hlt
          have hpc0 : pc = 0 := by omega
          subst hpc0; simp at atC ⊢; exact atC.symm
      obtain ⟨hlen1, rfl⟩ := hpc_acq
      obtain ⟨z1, hst1, hp1, hpc1, hoth1, hd1, h71⟩ :=
        hfireAcq run hp hdel hge7 hpc (fun vs => (hk vs).trans hlen1)
      obtain ⟨z2, hst2, hp2, hpc2, hoth2, hd2, h72⟩ :=
        hrunReader (appendRun run (.cons hst1 (.nil _))) hp1 hd1 h71 hpc1
      exact ⟨[.agent (ShardReaders.actor r pid), .agent (ShardReaders.actor r pid)], z2,
        .cons hst1 (.cons hst2 (.nil _)), hp2, hpc2, fun a hne => (hoth2 a hne).trans (hoth1 a hne), hd2, h72⟩

/-- Deadlock freedom (signed predicate `CanCompleteFromEveryPrefix`; unsigned theorem): every reachable prefix
of the arbitrary-shard launch extends to a complete run (`Trust assumptions: none`). -/
theorem shard_can_complete {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords) :
    CanCompleteFromEveryPrefix (launch tma rows cols (owner tma u) w) init := by
  let pid := owner tma u
  let l := launch tma rows cols pid w
  intro cs f run
  -- Phase 1: finish all 4 K12 initiations
  obtain ⟨d0, s0, r0, ki0, _⟩ := finish_k12_issue valid.fresh run 0
  obtain ⟨cs0, run0⟩ := transRun ⟨cs, run⟩ ⟨d0, r0⟩
  obtain ⟨d1, s1, r1, ki1, k1p⟩ := finish_k12_issue valid.fresh run0 1
  obtain ⟨cs1, run1⟩ := transRun ⟨cs0, run0⟩ ⟨d1, r1⟩
  obtain ⟨d2, s2, r2, ki2, k2p⟩ := finish_k12_issue valid.fresh run1 2
  obtain ⟨cs2, run2⟩ := transRun ⟨cs1, run1⟩ ⟨d2, r2⟩
  obtain ⟨d3, s3, r3, ki3, k3p⟩ := finish_k12_issue valid.fresh run2 3
  obtain ⟨cs3, run3⟩ := transRun ⟨cs2, run2⟩ ⟨d3, r3⟩
  have allKi : ∀ r : Fin 4, k12Issued s3.history r := by
    intro r; fin_cases r
    · exact k3p 0 (k2p 0 (k1p 0 ki0))
    · exact k3p 1 (k2p 1 ki1)
    · exact k3p 2 ki2
    · exact ki3
  -- Phase 2: drain all pending transfers
  obtain ⟨dd, sd, rd, hpd, _, haed, hdeld⟩ := drain_pending valid.fresh run3
  obtain ⟨csd, rund⟩ := transRun ⟨cs3, run3⟩ ⟨dd, rd⟩
  have allDel : ∀ r : Fin 4, delCount rows cols sd.history r = 1 := fun r =>
    hdeld r (by unfold k12Issued; rw [haed]; exact allKi r)
  -- Phase 3: advance all 4 proxies to pc 5 (through waitFor 0..3 and arrive)
  obtain ⟨p0, t0, rt0, hpt0, ge5_0, _, hdt0⟩ :=
    advance_proxy_to valid.fresh 0 5 (by omega) _ _ sd rund hpd allDel (Or.inl (le_refl 5)) rfl
  obtain ⟨cst0, runt0⟩ := transRun ⟨csd, rund⟩ ⟨p0, rt0⟩
  obtain ⟨p1, t1, rt1, hpt1, ge5_1, m1, hdt1⟩ :=
    advance_proxy_to valid.fresh 1 5 (by omega) _ _ t0 runt0 hpt0 hdt0 (Or.inl (le_refl 5)) rfl
  obtain ⟨cst1, runt1⟩ := transRun ⟨cst0, runt0⟩ ⟨p1, rt1⟩
  obtain ⟨p2, t2, rt2, hpt2, ge5_2, m2, hdt2⟩ :=
    advance_proxy_to valid.fresh 2 5 (by omega) _ _ t1 runt1 hpt1 hdt1 (Or.inl (le_refl 5)) rfl
  obtain ⟨cst2, runt2⟩ := transRun ⟨cst1, runt1⟩ ⟨p2, rt2⟩
  obtain ⟨p3, t3, rt3, hpt3, ge5_3, m3, hdt3⟩ :=
    advance_proxy_to valid.fresh 3 5 (by omega) _ _ t2 runt2 hpt2 hdt2 (Or.inl (le_refl 5)) rfl
  obtain ⟨cst3, runt3⟩ := transRun ⟨cst2, runt2⟩ ⟨p3, rt3⟩
  have all5 : ∀ r : Fin 4, 5 ≤ proxyCount pid t3.history r := by
    intro r; fin_cases r
    · exact ge5_0.trans ((m1 0).trans ((m2 0).trans (m3 0)))
    · exact ge5_1.trans ((m2 1).trans (m3 1))
    · exact ge5_2.trans (m3 2)
    · exact ge5_3
  have hrend4 : 4 ≤ Counter.value l.initialCount t3.trace (.rendezvous 1) := by
    rw [(inv_run valid.fresh runt3).rendCntEq]
    rw [if_pos (all5 0), if_pos (all5 1), if_pos (all5 2), if_pos (all5 3)]
  -- Phase 4: advance all 4 proxies to pc 7 (through waitAll and release)
  obtain ⟨q0, u0, ru0, hpu0, ge7_0, n0, hdu0⟩ :=
    advance_proxy_to valid.fresh 0 7 (by omega) _ _ t3 runt3 hpt3 hdt3 (Or.inr hrend4) rfl
  obtain ⟨csu0, runu0⟩ := transRun ⟨cst3, runt3⟩ ⟨q0, ru0⟩
  have hrend4_0 : 4 ≤ Counter.value l.initialCount u0.trace (.rendezvous 1) := by
    rw [(inv_run valid.fresh runu0).rendCntEq]
    rw [if_pos ((all5 0).trans (n0 0)), if_pos ((all5 1).trans (n0 1)),
      if_pos ((all5 2).trans (n0 2)), if_pos ((all5 3).trans (n0 3))]
  obtain ⟨q1, u1, ru1, hpu1, ge7_1, n1, hdu1⟩ :=
    advance_proxy_to valid.fresh 1 7 (by omega) _ _ u0 runu0 hpu0 hdu0 (Or.inr hrend4_0) rfl
  obtain ⟨csu1, runu1⟩ := transRun ⟨csu0, runu0⟩ ⟨q1, ru1⟩
  have hrend4_1 : 4 ≤ Counter.value l.initialCount u1.trace (.rendezvous 1) := by
    rw [(inv_run valid.fresh runu1).rendCntEq]
    rw [if_pos (((all5 0).trans (n0 0)).trans (n1 0)), if_pos (((all5 1).trans (n0 1)).trans (n1 1)),
      if_pos (((all5 2).trans (n0 2)).trans (n1 2)), if_pos (((all5 3).trans (n0 3)).trans (n1 3))]
  obtain ⟨q2, u2, ru2, hpu2, ge7_2, n2, hdu2⟩ :=
    advance_proxy_to valid.fresh 2 7 (by omega) _ _ u1 runu1 hpu1 hdu1 (Or.inr hrend4_1) rfl
  obtain ⟨csu2, runu2⟩ := transRun ⟨csu1, runu1⟩ ⟨q2, ru2⟩
  have hrend4_2 : 4 ≤ Counter.value l.initialCount u2.trace (.rendezvous 1) := by
    rw [(inv_run valid.fresh runu2).rendCntEq]
    rw [if_pos ((((all5 0).trans (n0 0)).trans (n1 0)).trans (n2 0)),
      if_pos ((((all5 1).trans (n0 1)).trans (n1 1)).trans (n2 1)),
      if_pos ((((all5 2).trans (n0 2)).trans (n1 2)).trans (n2 2)),
      if_pos ((((all5 3).trans (n0 3)).trans (n1 3)).trans (n2 3))]
  obtain ⟨q3, u3, ru3, hpu3, ge7_3, n3, hdu3⟩ :=
    advance_proxy_to valid.fresh 3 7 (by omega) _ _ u2 runu2 hpu2 hdu2 (Or.inr hrend4_2) rfl
  obtain ⟨csu3, runu3⟩ := transRun ⟨csu2, runu2⟩ ⟨q3, ru3⟩
  have all7 : ∀ r : Fin 4, 7 ≤ proxyCount pid u3.history r := by
    intro r; fin_cases r
    · exact ge7_0.trans ((n1 0).trans ((n2 0).trans (n3 0)))
    · exact ge7_1.trans ((n2 1).trans (n3 1))
    · exact ge7_2.trans (n3 2)
    · exact ge7_3
  -- Phase 5: retire all 4 proxies (idle final segment)
  obtain ⟨f0, v0, rv0, hpv0, pcv0, o0, ae0⟩ := finish_proxy valid.fresh runu3 0 (all7 0)
  obtain ⟨csv0, runv0⟩ := transRun ⟨csu3, runu3⟩ ⟨f0, rv0⟩
  obtain ⟨f1, v1, rv1, hpv1, pcv1, o1, ae1⟩ := finish_proxy valid.fresh runv0 1 (by unfold proxyCount; rw [ae0]; exact all7 1)
  obtain ⟨csv1, runv1⟩ := transRun ⟨csv0, runv0⟩ ⟨f1, rv1⟩
  obtain ⟨f2, v2, rv2, hpv2, pcv2, o2, ae2⟩ := finish_proxy valid.fresh runv1 2 (by unfold proxyCount; rw [ae1, ae0]; exact all7 2)
  obtain ⟨csv2, runv2⟩ := transRun ⟨csv1, runv1⟩ ⟨f2, rv2⟩
  obtain ⟨f3, v3, rv3, hpv3, pcv3, o3, ae3⟩ := finish_proxy valid.fresh runv2 3 (by unfold proxyCount; rw [ae2, ae1, ae0]; exact all7 3)
  obtain ⟨csv3, runv3⟩ := transRun ⟨csv2, runv2⟩ ⟨f3, rv3⟩
  have hpv3' : v3.pending = [] := hpv3.trans (hpv2.trans (hpv1.trans (hpv0.trans hpu3)))
  have aev3 : ∀ a, agentEvents a v3.history = agentEvents a u3.history := fun a =>
    (ae3 a).trans ((ae2 a).trans ((ae1 a).trans (ae0 a)))
  have all7v : ∀ r : Fin 4, 7 ≤ proxyCount pid v3.history r := fun r => by
    unfold proxyCount; rw [aev3]; exact all7 r
  have allDelv : ∀ r : Fin 4, delCount rows cols v3.history r = 1 := by
    intro r
    have hbal := (inv_run valid.fresh runv3).balance r
    have hbalu := (inv_run valid.fresh runu3).balance r
    have hpv : pendingOf rows cols v3 r = 0 := by simp [pendingOf, hpv3']
    have hpu : pendingOf rows cols u3 r = 0 := by simp [pendingOf, hpu3]
    have hki : k12Issued v3.history r ↔ k12Issued u3.history r := by unfold k12Issued; rw [aev3]
    have hdu := hdu3 r
    by_cases hk : k12Issued u3.history r <;> (simp [hki, hk, hpv, hpu, hdu] at hbal hbalu ⊢; try omega)
  have proxyDoneV : ∀ r : Fin 4, v3.pc (proxy r.val pid) = none := by
    intro r; fin_cases r
    · rw [o3 _ (fun h => by have := proxy_inj h; contradiction),
        o2 _ (fun h => by have := proxy_inj h; contradiction),
        o1 _ (fun h => by have := proxy_inj h; contradiction)]; exact pcv0
    · rw [o3 _ (fun h => by have := proxy_inj h; contradiction),
        o2 _ (fun h => by have := proxy_inj h; contradiction)]; exact pcv1
    · rw [o3 _ (fun h => by have := proxy_inj h; contradiction)]; exact pcv2
    · exact pcv3
  -- Phase 6: finish all 4 readers
  obtain ⟨g0, w0, rw0, hpw0, pcw0, ow0, hdw0, h7w0⟩ := finish_reader u valid runv3 hpv3' allDelv all7v 0
  obtain ⟨csw0, runw0⟩ := transRun ⟨csv3, runv3⟩ ⟨g0, rw0⟩
  obtain ⟨g1, w1, rw1, hpw1, pcw1, ow1, hdw1, h7w1⟩ := finish_reader u valid runw0 hpw0 hdw0 h7w0 1
  obtain ⟨csw1, runw1⟩ := transRun ⟨csw0, runw0⟩ ⟨g1, rw1⟩
  obtain ⟨g2, w2, rw2, hpw2, pcw2, ow2, hdw2, h7w2⟩ := finish_reader u valid runw1 hpw1 hdw1 h7w1 2
  obtain ⟨csw2, runw2⟩ := transRun ⟨csw1, runw1⟩ ⟨g2, rw2⟩
  obtain ⟨g3, w3, rw3, hpw3, pcw3, ow3, hdw3, h7w3⟩ := finish_reader u valid runw2 hpw2 hdw2 h7w2 3
  obtain ⟨csw3, runw3⟩ := transRun ⟨csw2, runw2⟩ ⟨g3, rw3⟩
  have proxyDoneW : ∀ r : Fin 4, w3.pc (proxy r.val pid) = none := fun r => by
    rw [ow3 _ (proxy_ne_actor r 3 pid), ow2 _ (proxy_ne_actor r 2 pid),
      ow1 _ (proxy_ne_actor r 1 pid), ow0 _ (proxy_ne_actor r 0 pid)]
    exact proxyDoneV r
  have actorDoneW : ∀ r : Fin 4, w3.pc (ShardReaders.actor r pid) = none := by
    intro r; fin_cases r
    · rw [ow3 _ (fun h => by have := actor_inj h; contradiction),
        ow2 _ (fun h => by have := actor_inj h; contradiction),
        ow1 _ (fun h => by have := actor_inj h; contradiction)]; exact pcw0
    · rw [ow3 _ (fun h => by have := actor_inj h; contradiction),
        ow2 _ (fun h => by have := actor_inj h; contradiction)]; exact pcw1
    · rw [ow3 _ (fun h => by have := actor_inj h; contradiction)]; exact pcw2
    · exact pcw3
  obtain ⟨csW3, runUpToW3⟩ : ∃ csW3, Run l f csW3 w3 := by
    have hP1 : ∃ c, Run l f c s3 := transRun (transRun (transRun ⟨_, r0⟩ ⟨_, r1⟩) ⟨_, r2⟩) ⟨_, r3⟩
    have hP2 : ∃ c, Run l f c sd := transRun hP1 ⟨_, rd⟩
    have hP3 : ∃ c, Run l f c t3 := transRun (transRun (transRun (transRun hP2 ⟨_, rt0⟩) ⟨_, rt1⟩) ⟨_, rt2⟩) ⟨_, rt3⟩
    have hP4 : ∃ c, Run l f c u3 := transRun (transRun (transRun (transRun hP3 ⟨_, ru0⟩) ⟨_, ru1⟩) ⟨_, ru2⟩) ⟨_, ru3⟩
    have hP5 : ∃ c, Run l f c v3 := transRun (transRun (transRun (transRun hP4 ⟨_, rv0⟩) ⟨_, rv1⟩) ⟨_, rv2⟩) ⟨_, rv3⟩
    exact transRun (transRun (transRun (transRun hP5 ⟨_, rw0⟩) ⟨_, rw1⟩) ⟨_, rw2⟩) ⟨_, rw3⟩
  -- Phase 7: if pid ≠ 0, retire the 4 senders too
  by_cases hpid : pid = 0
  · refine ⟨csW3, w3, runUpToW3, ?_, fun o ho => by rw [hpw3] at ho; cases ho⟩
    intro a
    by_cases ha : isActive pid a = Bool.true
    · rcases active_cases ha with ⟨r, rfl⟩ | ⟨hne, _, _⟩ | ⟨r, rfl⟩
      · have heq : Shard.sender r = ShardReaders.actor r pid := by rw [hpid]; rfl
        rw [heq]; exact actorDoneW r
      · exact (hne hpid).elim
      · exact proxyDoneW r
    · exact (inv_run valid.fresh runw3).inactive a (Bool.eq_false_iff.mpr ha)
  · have allKiw3 : ∀ r : Fin 4, k12Issued w3.history r := by
      intro r
      have hbal := (inv_run valid.fresh runw3).balance r
      have hd := hdw3 r
      split_ifs at hbal with h
      · exact h
      · omega
    obtain ⟨e0, z0, rz0, hpz0, pcz0, oz0, aez0⟩ := finish_sender_pos valid.fresh runw3 hpid 0 (allKiw3 0)
    obtain ⟨csz0, runz0⟩ := transRun ⟨csw3, runw3⟩ ⟨e0, rz0⟩
    obtain ⟨e1, z1, rz1, hpz1, pcz1, oz1, aez1⟩ := finish_sender_pos valid.fresh runz0 hpid 1 (by unfold k12Issued; rw [aez0]; exact allKiw3 1)
    obtain ⟨csz1, runz1⟩ := transRun ⟨csz0, runz0⟩ ⟨e1, rz1⟩
    obtain ⟨e2, z2, rz2, hpz2, pcz2, oz2, aez2⟩ := finish_sender_pos valid.fresh runz1 hpid 2 (by unfold k12Issued; rw [aez1, aez0]; exact allKiw3 2)
    obtain ⟨csz2, runz2⟩ := transRun ⟨csz1, runz1⟩ ⟨e2, rz2⟩
    obtain ⟨e3, z3, rz3, hpz3, pcz3, oz3, _⟩ := finish_sender_pos valid.fresh runz2 hpid 3 (by unfold k12Issued; rw [aez2, aez1, aez0]; exact allKiw3 3)
    obtain ⟨csz3, runz3⟩ := transRun ⟨csz2, runz2⟩ ⟨e3, rz3⟩
    obtain ⟨csZ3, runUpToZ3⟩ : ∃ csZ3, Run l f csZ3 z3 :=
      transRun (transRun (transRun (transRun ⟨csW3, runUpToW3⟩ ⟨_, rz0⟩) ⟨_, rz1⟩) ⟨_, rz2⟩) ⟨_, rz3⟩
    have hpz3' : z3.pending = [] := hpz3.trans (hpz2.trans (hpz1.trans (hpz0.trans hpw3)))
    refine ⟨csZ3, z3, runUpToZ3, ?_, fun o ho => by rw [hpz3'] at ho; cases ho⟩
    intro a
    by_cases ha : isActive pid a = Bool.true
    · rcases active_cases ha with ⟨r, rfl⟩ | ⟨_, r, rfl⟩ | ⟨r, rfl⟩
      · fin_cases r
        · rw [oz3 _ (fun h => by have := sender_inj h; contradiction),
            oz2 _ (fun h => by have := sender_inj h; contradiction),
            oz1 _ (fun h => by have := sender_inj h; contradiction)]; exact pcz0
        · rw [oz3 _ (fun h => by have := sender_inj h; contradiction),
            oz2 _ (fun h => by have := sender_inj h; contradiction)]; exact pcz1
        · rw [oz3 _ (fun h => by have := sender_inj h; contradiction)]; exact pcz2
        · exact pcz3
      · rw [oz3 _ (sender_ne_actor_of_ne 3 r pid (Or.inr hpid)).symm,
          oz2 _ (sender_ne_actor_of_ne 2 r pid (Or.inr hpid)).symm,
          oz1 _ (sender_ne_actor_of_ne 1 r pid (Or.inr hpid)).symm,
          oz0 _ (sender_ne_actor_of_ne 0 r pid (Or.inr hpid)).symm]
        exact actorDoneW r
      · rw [oz3 _ (proxy_ne_sender r 3 pid), oz2 _ (proxy_ne_sender r 2 pid),
          oz1 _ (proxy_ne_sender r 1 pid), oz0 _ (proxy_ne_sender r 0 pid)]
        exact proxyDoneW r
    · exact (inv_run valid.fresh runz3).inactive a (Bool.eq_false_iff.mpr ha)

#axiomsClean shard_can_complete
#print_trust_assumptions shard_can_complete

/-- `Completes` (signed predicate; unsigned theorem) for the arbitrary-shard launch (`Trust assumptions: none`). -/
theorem shard_completes {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords) :
    Completes (launch tma rows cols (owner tma u) w) init := by
  obtain ⟨cs, f, run, hdone⟩ := shard_can_complete u valid [] _ (.nil _)
  exact ⟨cs, f, run, hdone, shard_drf valid.fresh cs f run⟩

#axiomsClean shard_completes
#print_trust_assumptions shard_completes

/-- Signed (K-T06.2, #160). Complete S4 judgment over the signed S4 predicates (`ImplementsAll ∧ CanCompleteFromEveryPrefix ∧ Completes`)
for the arbitrary-shard K12 → §5.9 `HostBarrier` → K13/K14 launch: for every dispatch `tma`,
every runtime shape `rows × cols`, every valid coordinate `u : Coordinate rows cols`, and
every completed schedule, every coordinate `v` owned by `owner tma u` on every rank `r : Fin 4`
holds the BF16 sum `addWords [srcWords (peer r) (index v), ownWords r (index v)]` at
`output r (offset v)`, and all non-written cells are framed (`Trust assumptions: none`). -/
theorem shard_implements_all {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords) :
    let pid := owner tma u
    let l := launch tma rows cols pid w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin 4) (v : Coordinate rows cols), owner tma v = pid →
        readBF16 (f.mem.cell (output r (offset v))) =
          some (addWords [srcWords (peer r) (index v), ownWords r (index v)])) ∧
      (∀ p, (∀ r : Fin 4, p ≠ marker r) →
            (∀ (r : Fin 4) (j : Fin (rows * cols)), p ≠ Shard.dest r (rows * cols) j) →
            (∀ r : Fin 4, p ∉ ShardReaders.writes tma r rows cols pid) →
            f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init := by
  dsimp only
  refine ⟨⟨⟨shard_sound tma rows cols (owner tma u) w,
            shard_drf valid.fresh,
            fun _ _ run => shard_no_fault u valid run⟩, ?_⟩,
          shard_can_complete u valid,
          shard_completes u valid⟩
  intro cs f run hdone
  have inv := inv_run valid.fresh run
  refine ⟨fun r v hv => ?_, inv.memFrame⟩
  have hpc_none : f.pc (ShardReaders.actor r (owner tma u)) = none := hdone.1 _
  have hdel_peer : delCount rows cols f.history (peer r) = 1 := by
    have hbal := inv.balance (peer r)
    have hpend_nil : f.pending = [] := by
      cases hp : f.pending with
      | nil => rfl
      | cons o os =>
        have hnone := hdone.2 o (by rw [hp]; exact List.mem_cons_self ..)
        obtain ⟨q, hoq⟩ := inv.pendingClass o (by rw [hp]; exact List.mem_cons_self ..)
        have htr : o.transfer = Shard.packet q (rows * cols) := by rw [hoq]; rfl
        rw [htr, packet_completion] at hnone; cases hnone
    have hpend0 : pendingOf rows cols f (peer r) = 0 := by simp [pendingOf, hpend_nil]
    have hpos_s := inv.pos (Shard.sender (peer r))
    rw [hdone.1 (Shard.sender (peer r))] at hpos_s
    have hki : k12Issued f.history (peer r) := by
      unfold k12Issued; rw [hpos_s]
      by_cases hpid : owner tma u = 0
      · rw [hpid, script_sender_zero]; simp
      · rw [script_sender_pos rows cols _ hpid]; simp
    rw [hpend0, if_pos hki] at hbal; omega
  obtain ⟨val, hval, hsel⟩ := valid_values_of_delivered u valid inv r hdel_peer
  have hmem_v := inv.memOut r hpc_none f.mem val
    (fun j => by rw [inv.memDst (peer r) j, if_pos hdel_peer])
    (fun j => inv.memOwn r j)
    hval (output r (offset v)) ⟨v, hv, rfl⟩
  rw [hmem_v, hsel v hv, read_written_word]

#axiomsClean shard_implements_all
#print_trust_assumptions shard_implements_all

/-! ## 7. Negative control: deleting T06:398 (§5.9 world barrier) admits an arbitrary-shard `DataRace` -/

/-- Event script obtained from `ShardBarrier.script` by deleting ONLY the §5.9 world
barrier (`T06:398`: `waitFor 0..3`, `arrive`, `waitAll`) from `proxy r pid`.
All 4 K12 senders, the chosen K13/K14 final reader CTA on each rank, and the B3(b) same-rank marker
handoff (`release` / `acquire`) remain identical to `ShardBarrier.launch`. -/
def erasedScript (rows cols pid : Nat) (a : Agent) : List Event :=
  if h : a.rankOf < 4 then
    let r : Fin 4 := ⟨a.rankOf, h⟩
    if a = Shard.sender r then
      if pid = 0 then [.initiate (Shard.packet r (rows * cols)), (book r 0).acquire]
      else [.initiate (Shard.packet r (rows * cols))]
    else if a = ShardReaders.actor r pid then
      [(book r pid).acquire]
    else if a = proxy r.val pid then
      [(book r pid).release]
    else []
  else []

/-- The exact same arbitrary-shard launch with ONLY the §5.9 world barrier (`T06:398`) deleted. -/
def erasedLaunch (tma : Bool) (rows cols pid : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun pc =>
      if h : a.rankOf < 4 then
        let r : Fin 4 := ⟨a.rankOf, h⟩
        if a = ShardReaders.actor r pid ∧ pc = (erasedScript rows cols pid a).length then
          ShardReaders.segment tma r rows cols pid
        else idle a
      else idle a,
     fun pc _ => match (erasedScript rows cols pid a)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if isActive pid a then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .rendezvous 1 then some (ranks.map (proxy · pid)) else none
  cells := w

private theorem adjacent_delivery_reader_race {l : Launch Nat} {tma rows cols pid}
    {h : History} {delIdx start : Nat} (r : Fin 4) (u : Coordinate rows cols)
    (hdel : h[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start))
    (hread : h[delIdx + 1]? = some (readerOcc tma rows cols pid r)) :
    DataRace l h := by
  let p := Shard.dest (peer r) (rows * cols) (index u)
  have hnoHB : ¬ HB l h p delIdx (delIdx + 1) := by
    intro hhb
    cases hhb with
    | tail first last =>
      have h1 := HB.lt first
      have h2 := HB.lt (Relation.TransGen.single last)
      omega
    | single edge =>
      obtain ⟨x, y, hx, hy, _, po | rd | del | sync | cnt | m6 | quiet⟩ := edge
      all_goals rw [hdel] at hx; cases hx
      all_goals rw [hread] at hy; cases hy
      · simp [Occurrence.program?] at po
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := rd
        simp [hread, readerOcc, Occurrence.event?] at dst
      · obtain ⟨_, _, _, bad⟩ := del; cases bad
      · obtain ⟨_, _, _, _, _, bad, _⟩ := sync; cases bad
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := cnt
        simp [hread, readerOcc, Occurrence.event?] at dst
      · obtain ⟨_, _, _, _, _, _, _, _, _, rd⟩ := m6
        obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := rd
        simp [hread, readerOcc, Occurrence.event?] at dst
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, iq, qj, _⟩ := quiet.counted
        omega
  refine ⟨delIdx, delIdx + 1, _, _, p, .store, .load, .plain, .plain, by omega, hdel, hread, ?_, ?_, Or.inl rfl, id, hnoHB⟩
  · exact (complete_accesses_iff (peer r) (rows * cols) .store p .plain).mpr ⟨rfl, rfl, index u, rfl⟩
  · simp only [readerOcc, Occurrence.access]
    exact (mem_reads_iff r (rows * cols) p).mpr (Or.inr ⟨index u, rfl⟩)

private theorem erasedScript_proxy (rows cols pid : Nat) (r : Fin 4) :
    erasedScript rows cols pid (proxy r.val pid) = [(book r pid).release] := by
  have h1 : proxy r.val pid ≠ Shard.sender r := proxy_ne_sender r r pid
  have h2 : proxy r.val pid ≠ ShardReaders.actor r pid := proxy_ne_actor r r pid
  unfold erasedScript
  rw [dif_pos (show (proxy r.val pid).rankOf < 4 from r.isLt)]
  change (if proxy r.val pid = Shard.sender r then _
    else if proxy r.val pid = ShardReaders.actor r pid then _
    else if proxy r.val pid = proxy r.val pid then [(book r pid).release] else _) = _
  rw [if_neg h1, if_neg h2, if_pos rfl]

private theorem erasedScript_sender_zero (rows cols : Nat) (r : Fin 4) :
    erasedScript rows cols 0 (Shard.sender r) = [.initiate (Shard.packet r (rows * cols)), (book r 0).acquire] := by
  simp [erasedScript, Shard.sender, Agent.rankOf, r.isLt]

private theorem erasedScript_sender_pos (rows cols pid : Nat) (hpid : pid ≠ 0) (r : Fin 4) :
    erasedScript rows cols pid (Shard.sender r) = [.initiate (Shard.packet r (rows * cols))] := by
  simp [erasedScript, Shard.sender, Agent.rankOf, r.isLt, hpid]

private theorem erasedScript_actor_pos (rows cols pid : Nat) (hpid : pid ≠ 0) (r : Fin 4) :
    erasedScript rows cols pid (ShardReaders.actor r pid) = [(book r pid).acquire] := by
  have hne : ShardReaders.actor r pid ≠ Shard.sender r := (sender_ne_actor_of_ne r r pid (Or.inr hpid)).symm
  unfold erasedScript
  rw [dif_pos (show (ShardReaders.actor r pid).rankOf < 4 from r.isLt)]
  change (if ShardReaders.actor r pid = Shard.sender r then _
    else if ShardReaders.actor r pid = ShardReaders.actor r pid then [(book r pid).acquire] else _) = _
  rw [if_neg hne, if_pos rfl]

private theorem not_inFlight_of_pending_nil {P} {l : Launch P} {init : DistState} {cs s}
    (run : Run l (l.initial init) cs s) (hp : s.pending = []) (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨tr, hlive, _⟩
  have hbal := runBalance run tr (by simp [balanced, Launch.initial, Machine.trace])
  unfold balanced at hbal; unfold Transfer.pending at hlive
  rw [hp] at hbal; simp at hbal; omega

private theorem values_of_slices {tma rows cols} (u : Coordinate rows cols)
    (r : Fin 4) (s : DistState) (srcWords ownWords : Fin 4 → Fin (rows * cols) → Word)
    (hsrc : ∀ j : Fin (rows * cols), readBF16 (s.cell (Shard.dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j))
    (hown : ∀ j : Fin (rows * cols), readBF16 (s.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j)) :
    ∃ val, values tma r rows cols (owner tma u) s = some val := by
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
  have hproof (v : Coordinate rows cols) :
      ∃ f, ShardReaders.execute tma r rows cols (owner tma v) s = some f ∧
        (f.read "output" (offset v)).read .bf16 = some (sum r words v) := by
    cases tma
    · exact ShardReaders.k14_output r v s (fun q => words q (index v)) (fun q => hatS q (index v))
    · exact ShardReaders.k13_output r v s (fun q => words q (index v)) (fun q => hatS q (index v))
  obtain ⟨val, hval, _⟩ := checked_values tma r u s words hproof
  exact ⟨val, hval⟩

/-- Negative control on the exact same arbitrary-shard launch: deleting ONLY the
§5.9 world barrier (`T06:398`) admits a reachable `DataRace` between the peer's
K12 delivery and the destination's K13/K14 reader for EVERY `tma`, EVERY
`rows cols`, EVERY valid coordinate `u : Coordinate rows cols`, and EVERY rank `r : Fin 4`. -/
theorem erased_world_barrier_race {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords) (r : Fin 4) :
    let pid := owner tma u
    let el := erasedLaunch tma rows cols pid w
    ∃ cs f delIdx start,
      Run el (el.initial init) cs f ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start) ∧
      f.history[delIdx + 1]? = some (readerOcc tma rows cols pid r) ∧
      DataRace el f.history := by
  let pid := owner tma u
  let el := erasedLaunch tma rows cols pid w
  let q := peer r
  have hqr : q ≠ r := peer_ne r
  have hproxy_idle : (el.program (proxy r.val pid)).segment 0 = idle (proxy r.val pid) := by
    have hne : proxy r.val pid ≠ ShardReaders.actor r pid := proxy_ne_actor r r pid
    change (if h : (proxy r.val pid).rankOf < 4 then _ else _) = _
    rw [dif_pos (show (proxy r.val pid).rankOf < 4 from r.isLt)]
    change (if proxy r.val pid = ShardReaders.actor r pid ∧ _ then _ else _) = _
    rw [if_neg (fun hm => hne hm.1)]
  have hpeer_idle : (el.program (Shard.sender q)).segment 0 = idle (Shard.sender q) := by
    change (if h : (Shard.sender q).rankOf < 4 then _ else _) = _
    rw [dif_pos (show (Shard.sender q).rankOf < 4 from q.isLt)]
    change (if Shard.sender q = ShardReaders.actor q pid ∧ 0 = (erasedScript rows cols pid (Shard.sender q)).length then _ else _) = _
    split_ifs with hm
    · exfalso
      have hlen : (erasedScript rows cols pid (Shard.sender q)).length > 0 := by
        by_cases hpid : pid = 0
        · simp only [hpid, erasedScript_sender_zero]; simp
        · rw [erasedScript_sender_pos rows cols pid hpid q]; simp
      have h0 := hm.2; omega
    · rfl
  -- Step 1: proxy r fires its B3(b) release (marker r := 1)
  have st_p0 : step el (el.initial init) (.agent (proxy r.val pid)) _ :=
    .segment (by simp [Launch.initial, el, erasedLaunch, active_proxy]) hproxy_idle.symm rfl (by simp [idle]) rfl
  let s0a : Config Nat := { el.initial init with
    history := (el.initial init).history ++ [.segment (proxy r.val pid) ∅ ∅]
    pc := Function.update (el.initial init).pc (proxy r.val pid)
      (some (.waiting (release r pid) [] (fun _ => 1))) }
  have st_p0' : step el (el.initial init) (.agent (proxy r.val pid)) s0a := by
    simpa [s0a, el, erasedLaunch, erasedScript_proxy, release, idle, Next.cursor] using st_p0
  have st_p1 : step el s0a (.agent (proxy r.val pid)) _ :=
    .fire (by simp [s0a, release, book, CurrentStreamOrder.Bookkeeping.release]; rfl) (owns_single _ rfl) (.cons
      (fun _ _ _ h => by
        simp [Event.accesses, Bump.accesses] at h
        obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
      (fun _ _ _ h => by
        simp [Event.accesses, Bump.accesses] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        exact not_inFlight_of_pending_nil (.cons st_p0' (.nil _)) rfl _)
      (by simp [PendingFence, s0a, Launch.initial])
      (Fire.bump (proxy r.val pid) ⟨.word (marker r), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => valid.fresh r)) (.nil _))
  let s1 : Config Nat := { s0a with
    mem := w.put init (marker r) (.of .nat 1)
    history := s0a.history ++ [.issued (proxy r.val pid) (release r pid)]
    pc := Function.update s0a.pc (proxy r.val pid) (some (.ready 1)) }
  have run1 : Run el (el.initial init) [.agent (proxy r.val pid), .agent (proxy r.val pid)] s1 :=
    .cons st_p0' (.cons st_p1 (.nil _))
  -- Step 2: advance `ShardReaders.actor r pid` to ready at its reader segment
  have hstep2 : ∃ cs2 s2, Run el (el.initial init) cs2 s2 ∧ s2.pending = [] ∧
      s2.pc (ShardReaders.actor r pid) = some (.ready (erasedScript rows cols pid (ShardReaders.actor r pid)).length) ∧
      s2.pc (Shard.sender q) = some (.ready 0) ∧
      (∀ j : Fin (rows * cols), s2.mem.cell (Shard.source q (rows * cols) j) = init.cell (Shard.source q (rows * cols) j)) ∧
      (∀ j : Fin (rows * cols), s2.mem.cell (slot r (node r) (rows * cols) j) = init.cell (slot r (node r) (rows * cols) j)) := by
    have hpc_q1 : s1.pc (Shard.sender q) = some (.ready 0) := by
      simp [s1, s0a, Function.update_of_ne (proxy_ne_sender r q pid).symm, Launch.initial, el, erasedLaunch, active_sender]
    have hpc_a1 : s1.pc (ShardReaders.actor r pid) = some (.ready 0) := by
      simp [s1, s0a, Function.update_of_ne (proxy_ne_actor r r pid).symm, Launch.initial, el, erasedLaunch, active_actor]
    have hmark1 : (s1.mem.cell (marker r)).readAs .nat = some 1 := by
      change ((w.put init (marker r) (.of .nat 1)).cell (marker r)).readAs .nat = some 1
      rw [w.read_same]; rfl
    have hsrc1 : ∀ j : Fin (rows * cols), s1.mem.cell (Shard.source q (rows * cols) j) = init.cell (Shard.source q (rows * cols) j) :=
      fun j => w.read_other _ _ _ _ (fun eq => (by decide : ("rs_per_node" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
    have hown1 : ∀ j : Fin (rows * cols), s1.mem.cell (slot r (node r) (rows * cols) j) = init.cell (slot r (node r) (rows * cols) j) :=
      fun j => w.read_other _ _ _ _ (fun eq => (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
    by_cases hpid : pid = 0
    · -- pid = 0: sender r = actor r 0 runs K12 initiate + deliver, then acquire
      have heq_a : ShardReaders.actor r pid = Shard.sender r := by rw [hpid]; rfl
      have hlen2 : (erasedScript rows cols pid (ShardReaders.actor r pid)).length = 2 := by
        rw [heq_a, hpid, erasedScript_sender_zero]; rfl
      have hne_rq : Shard.sender r ≠ Shard.sender q := fun h => hqr (sender_inj h).symm
      have hidle0 : (el.program (Shard.sender r)).segment 0 = idle (Shard.sender r) := by
        change (if h : (Shard.sender r).rankOf < 4 then _ else _) = _
        rw [dif_pos (show (Shard.sender r).rankOf < 4 from r.isLt)]
        change (if Shard.sender r = ShardReaders.actor r pid ∧ 0 = (erasedScript rows cols pid (Shard.sender r)).length then _ else _) = _
        rw [if_neg (by intro hm; rw [heq_a] at hlen2; have := hm.2; omega)]
      have st_a0 : step el s1 (.agent (Shard.sender r)) _ :=
        .segment (heq_a ▸ hpc_a1) hidle0.symm rfl (by simp [idle]) rfl
      let s1a : Config Nat := { s1 with
        history := s1.history ++ [.segment (Shard.sender r) ∅ ∅]
        pc := Function.update s1.pc (Shard.sender r)
          (some (.waiting ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] (fun _ => 1))) }
      have st_a0' : step el s1 (.agent (Shard.sender r)) s1a := by
        simpa [s1a, el, erasedLaunch, hpid, erasedScript_sender_zero, idle, Next.cursor] using st_a0
      have run1a := appendRun run1 (.cons st_a0' (.nil _))
      have st_a1 : step el s1a (.agent (Shard.sender r)) _ :=
        .fire (by simp [s1a]; rfl) (owns_single _ rfl) (.cons
          (fun _ _ _ h => by
            obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) _ _ _).mp h
            exact ⟨trivial, Or.inl rfl⟩)
          (fun _ _ _ _ => not_inFlight_of_pending_nil run1a rfl _)
          (by simp [PendingFence, s1a, s1, s0a, Launch.initial])
          (Fire.initiate (Shard.sender r) (Shard.packet r (rows * cols)) (by simp [packet_src, packet_dst])) (.nil _))
      let o_r : Outstanding := ⟨Shard.sender r, Shard.packet r (rows * cols), s1a.history.length,
        some ((Shard.packet r (rows * cols)).src.map s1.mem.cell)⟩
      let s1b : Config Nat := { s1a with
        pending := [o_r]
        history := s1a.history ++ [.issued (Shard.sender r) ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩]
        pc := Function.update s1a.pc (Shard.sender r) (some (.ready 1)) }
      have run1b := appendRun run1a (.cons st_a1 (.nil _))
      have st_del : step el s1b (.delivery o_r.start) _ :=
        step.deliver (pre := []) (post := []) (o := o_r) (b := Shard.finished r)
          (old := Counter.value el.initialCount s1b.trace (.delivered (Shard.sender r)))
          rfl (packet_completion r (rows * cols)) (fun _ => rfl) (by simp) (fun _ h => by cases h)
          (fun _ _ _ h => by
            obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) _ _ _).mp h
            exact ⟨trivial, Or.inr rfl⟩) (by simp)
      let s1c : Config Nat := { s1b with
        mem := deliverMemory w s1b.toMachine o_r (Shard.finished r)
          (Counter.value el.initialCount s1b.trace (.delivered (Shard.sender r)))
        pending := []
        history := s1b.history ++ [.delivered (Shard.sender r) (Shard.packet r (rows * cols)) o_r.start] }
      have run1c := appendRun run1b (.cons st_del (.nil _))
      have ho_r_eq : o_r = Shard.outstanding r (rows * cols) s1a.history.length s1.mem := by
        simp [o_r, Shard.outstanding, packet_src, List.map_map, Function.comp_def]
      have hcells_r := Shard.delivery_cells w s1b.toMachine s1.mem r (rows * cols) s1a.history.length
        (Counter.value el.initialCount s1b.trace (.delivered (Shard.sender r)))
      have haway_r : ∀ p, (∀ j : Fin (rows * cols), p ≠ Shard.dest r (rows * cols) j) → s1c.mem.cell p = s1.mem.cell p := by
        intro p hp; change (deliverMemory w s1b.toMachine o_r _ _).cell p = _
        rw [ho_r_eq]; exact hcells_r.2 p hp
      have hidle1 : (el.program (Shard.sender r)).segment 1 = idle (Shard.sender r) := by
        change (if h : (Shard.sender r).rankOf < 4 then _ else _) = _
        rw [dif_pos (show (Shard.sender r).rankOf < 4 from r.isLt)]
        change (if Shard.sender r = ShardReaders.actor r pid ∧ 1 = (erasedScript rows cols pid (Shard.sender r)).length then _ else _) = _
        rw [if_neg (by intro hm; rw [heq_a] at hlen2; have := hm.2; omega)]
      have st_a2 : step el s1c (.agent (Shard.sender r)) _ :=
        .segment (by simp [s1c, s1b]) hidle1.symm rfl (by simp [idle]) rfl
      let s1d : Config Nat := { s1c with
        history := s1c.history ++ [.segment (Shard.sender r) ∅ ∅]
        pc := Function.update s1c.pc (Shard.sender r) (some (.waiting (acquire r pid) [] (fun _ => 2))) }
      have st_a2' : step el s1c (.agent (Shard.sender r)) s1d := by
        simpa [s1d, el, erasedLaunch, hpid, erasedScript_sender_zero, acquire, heq_a, idle, Next.cursor] using st_a2
      have run1d := appendRun run1c (.cons st_a2' (.nil _))
      have hmark1d : (s1d.mem.cell (marker r)).readAs .nat = some 1 := by
        change (s1c.mem.cell (marker r)).readAs .nat = some 1
        rw [haway_r _ (fun j eq => (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
        exact hmark1
      have st_a3 : step el s1d (.agent (Shard.sender r)) _ :=
        .fire (by simp [s1d, acquire, book, CurrentStreamOrder.Bookkeeping.acquire]; rfl) (owns_single _ (by simp [heq_a])) (.cons
          (fun _ _ _ h => by
            simp [Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
          (fun _ _ _ _ => not_inFlight_of_pending_nil run1d rfl _)
          (by simp [PendingFence, s1d, s1c])
          (Fire.wait (ShardReaders.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hmark1d (le_refl 1)) (.nil _))
      let s2 : Config Nat := { s1d with
        history := s1d.history ++ [.issued (Shard.sender r) (acquire r pid)]
        pc := Function.update s1d.pc (Shard.sender r) (some (.ready 2)) }
      refine ⟨_, s2, appendRun run1d (.cons st_a3 (.nil _)), rfl, by rw [hlen2, heq_a]; simp [s2], ?_, ?_, ?_⟩
      · simp [s2, s1d, s1c, s1b, s1a, Function.update_of_ne hne_rq.symm, hpc_q1]
      · intro j
        change s1c.mem.cell _ = _
        rw [haway_r _ (fun j' eq => (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
        exact hsrc1 j
      · intro j
        change s1c.mem.cell _ = _
        rw [haway_r _ (fun j' eq => by
          have hsp := congrArg Addr.space eq; rw [dest_space] at hsp
          exact hqr (Fin.ext (Space.global.inj hsp)).symm)]
        exact hown1 j
    · -- pid ≠ 0: actor r pid runs acquire directly
      have hlen1 : (erasedScript rows cols pid (ShardReaders.actor r pid)).length = 1 := by
        rw [erasedScript_actor_pos rows cols pid hpid r]; rfl
      have hne_aq : ShardReaders.actor r pid ≠ Shard.sender q :=
        (sender_ne_actor_of_ne q r pid (Or.inl hqr)).symm
      have hidle0 : (el.program (ShardReaders.actor r pid)).segment 0 = idle (ShardReaders.actor r pid) := by
        change (if h : (ShardReaders.actor r pid).rankOf < 4 then _ else _) = _
        rw [dif_pos (show (ShardReaders.actor r pid).rankOf < 4 from r.isLt)]
        change (if ShardReaders.actor r pid = ShardReaders.actor r pid ∧ 0 = (erasedScript rows cols pid (ShardReaders.actor r pid)).length then _ else _) = _
        rw [if_neg (by intro hm; have := hm.2; omega)]
      have st_a0 : step el s1 (.agent (ShardReaders.actor r pid)) _ :=
        .segment hpc_a1 hidle0.symm rfl (by simp [idle]) rfl
      let s1a : Config Nat := { s1 with
        history := s1.history ++ [.segment (ShardReaders.actor r pid) ∅ ∅]
        pc := Function.update s1.pc (ShardReaders.actor r pid) (some (.waiting (acquire r pid) [] (fun _ => 1))) }
      have st_a0' : step el s1 (.agent (ShardReaders.actor r pid)) s1a := by
        simpa [s1a, el, erasedLaunch, erasedScript_actor_pos rows cols pid hpid r, acquire, idle, Next.cursor] using st_a0
      have run1a := appendRun run1 (.cons st_a0' (.nil _))
      have st_a1 : step el s1a (.agent (ShardReaders.actor r pid)) _ :=
        .fire (by simp [s1a, acquire, book, CurrentStreamOrder.Bookkeeping.acquire]; rfl) (owns_single _ rfl) (.cons
          (fun _ _ _ h => by
            simp [Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
          (fun _ _ _ _ => not_inFlight_of_pending_nil run1a rfl _)
          (by simp [PendingFence, s1a, s1, s0a, Launch.initial])
          (Fire.wait (ShardReaders.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hmark1 (le_refl 1)) (.nil _))
      let s2 : Config Nat := { s1a with
        history := s1a.history ++ [.issued (ShardReaders.actor r pid) (acquire r pid)]
        pc := Function.update s1a.pc (ShardReaders.actor r pid) (some (.ready 1)) }
      refine ⟨_, s2, appendRun run1a (.cons st_a1 (.nil _)), rfl, by rw [hlen1]; simp [s2], ?_, hsrc1, hown1⟩
      simp [s2, s1a, Function.update_of_ne hne_aq.symm, hpc_q1]
  -- Step 3: peer q initiates K12 and engine delivers to rank r's p2p
  obtain ⟨cs2, s2, run2, hp2, hpc_a2, hpc_q2, hsrc2, hown2⟩ := hstep2
  have hne_qa : Shard.sender q ≠ ShardReaders.actor r pid := sender_ne_actor_of_ne q r pid (Or.inl hqr)
  have st_q0 : step el s2 (.agent (Shard.sender q)) _ :=
    .segment hpc_q2 hpeer_idle.symm rfl (by simp [idle]) rfl
  let s2a : Config Nat := { s2 with
    history := s2.history ++ [.segment (Shard.sender q) ∅ ∅]
    pc := Function.update s2.pc (Shard.sender q)
      (some (.waiting ⟨Shard.sender q, .initiate (Shard.packet q (rows * cols)), .noValue⟩ [] (fun _ => 1))) }
  have st_q0' : step el s2 (.agent (Shard.sender q)) s2a := by
    have hsc0 : (erasedScript rows cols pid (Shard.sender q))[0]? = some (.initiate (Shard.packet q (rows * cols))) := by
      by_cases hpid : pid = 0
      · rw [hpid, erasedScript_sender_zero]; rfl
      · rw [erasedScript_sender_pos rows cols pid hpid q]; rfl
    simpa [s2a, el, erasedLaunch, hsc0, idle, Next.cursor] using st_q0
  have run2a := appendRun run2 (.cons st_q0' (.nil _))
  have st_q1 : step el s2a (.agent (Shard.sender q)) _ :=
    .fire (by simp [s2a]; rfl) (owns_single _ rfl) (.cons
      (fun _ _ _ h => by
        obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff q (rows * cols) _ _ _).mp h
        exact ⟨trivial, Or.inl rfl⟩)
      (fun _ _ _ _ => not_inFlight_of_pending_nil run2a hp2 _)
      (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (change o ∈ s2.pending at ho; rw [hp2] at ho; cases ho))
      (Fire.initiate (Shard.sender q) (Shard.packet q (rows * cols)) (by simp [packet_src, packet_dst])) (.nil _))
  let o_q : Outstanding := ⟨Shard.sender q, Shard.packet q (rows * cols), s2a.history.length,
    some ((Shard.packet q (rows * cols)).src.map s2.mem.cell)⟩
  let s2b : Config Nat := { s2a with
    pending := o_q :: s2.pending
    history := s2a.history ++ [.issued (Shard.sender q) ⟨Shard.sender q, .initiate (Shard.packet q (rows * cols)), .noValue⟩]
    pc := Function.update s2a.pc (Shard.sender q) (some (.ready 1)) }
  have run2b := appendRun run2a (.cons st_q1 (.nil _))
  have st_delq : step el s2b (.delivery o_q.start) _ :=
    step.deliver (pre := []) (post := []) (o := o_q) (b := Shard.finished q)
      (old := Counter.value el.initialCount s2b.trace (.delivered (Shard.sender q)))
      (by simp [s2b, hp2]) (packet_completion q (rows * cols)) (fun _ => rfl) (by simp) (fun _ h => by cases h)
      (fun _ _ _ h => by
        obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff q (rows * cols) _ _ _).mp h
        exact ⟨trivial, Or.inr rfl⟩) (by simp)
  let s3 : Config Nat := { s2b with
    mem := deliverMemory w s2b.toMachine o_q (Shard.finished q)
      (Counter.value el.initialCount s2b.trace (.delivered (Shard.sender q)))
    pending := []
    history := s2b.history ++ [.delivered (Shard.sender q) (Shard.packet q (rows * cols)) o_q.start] }
  have run3 := appendRun run2b (.cons st_delq (.nil _))
  have ho_q_eq : o_q = Shard.outstanding q (rows * cols) s2a.history.length init := by
    simp only [o_q, Shard.outstanding, packet_src, List.map_map, Function.comp_def]
    congr 2; apply List.map_congr_left; intro j hj; exact hsrc2 ⟨j, List.mem_range.mp hj⟩
  have hcells_q := Shard.delivery_cells w s2b.toMachine init q (rows * cols) s2a.history.length
    (Counter.value el.initialCount s2b.trace (.delivered (Shard.sender q)))
  have hsrc3 : ∀ j : Fin (rows * cols), readBF16 (s3.mem.cell (Shard.dest q (rows * cols) j)) = some (srcWords q j) := by
    intro j; change readBF16 ((deliverMemory w s2b.toMachine o_q _ _).cell _) = _
    rw [ho_q_eq, hcells_q.1 j]; exact valid.srcAt q j
  have hown3 : ∀ j : Fin (rows * cols), readBF16 (s3.mem.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j) := by
    intro j; change readBF16 ((deliverMemory w s2b.toMachine o_q _ _).cell _) = _
    rw [ho_q_eq, hcells_q.2 _ (separate r (rows * cols) j), hown2 j]; exact valid.ownAt r j
  -- Step 4: reader r runs its K13/K14 segment immediately after delivery
  obtain ⟨val, hval⟩ := values_of_slices u r s3.mem srcWords ownWords hsrc3 hown3
  have hpc_a3 : s3.pc (ShardReaders.actor r pid) =
      some (.ready (erasedScript rows cols pid (ShardReaders.actor r pid)).length) := by
    simp [s3, s2b, s2a, Function.update_of_ne hne_qa.symm, hpc_a2]
  have st_rd : step el s3 (.agent (ShardReaders.actor r pid)) _ :=
    @step.segment _ el s3 (ShardReaders.actor r pid) _ (ShardReaders.segment tma r rows cols pid)
      (paint s3.mem (ShardReaders.writes tma r rows cols pid) val) hpc_a3
      (by simp [el, erasedLaunch, ShardReaders.actor, Agent.rankOf, r.isLt]) rfl
      (fun p hacc => by
        have hsp : p.space = .global r.val := by
          rcases hacc with hr | hw
          · exact hr.1
          · obtain ⟨_, _, rfl⟩ := hw; rfl
        exact ⟨by simp [AccessibleAt, Accessible, hsp, ShardReaders.actor, Agent.rankOf],
          not_inFlight_of_pending_nil run3 rfl p⟩)
      (by show (values tma r rows cols pid s3.mem).map _ = _; rw [hval]; rfl)
  let s4 : Config Nat := { s3 with
    mem := paint s3.mem (ShardReaders.writes tma r rows cols pid) val
    history := s3.history ++ [readerOcc tma rows cols pid r]
    pc := Function.update s3.pc (ShardReaders.actor r pid) none }
  have st_rd' : step el s3 (.agent (ShardReaders.actor r pid)) s4 := by
    simpa [s4, el, erasedLaunch, ShardReaders.segment, tileAction, readerOcc, Next.cursor] using st_rd
  have run4 := appendRun run3 (.cons st_rd' (.nil _))
  let delIdx := s2b.history.length
  have hdel_at : s4.history[delIdx]? = some (.delivered (Shard.sender q) (Shard.packet q (rows * cols)) o_q.start) := by
    simp [s4, s3, delIdx]
  have hread_at : s4.history[delIdx + 1]? = some (readerOcc tma rows cols pid r) := by
    have hlen3 : s3.history.length = delIdx + 1 := by simp [s3, delIdx]
    simp [s4, ← hlen3]
  exact ⟨_, s4, delIdx, o_q.start, run4, hdel_at, hread_at,
    adjacent_delivery_reader_race r u hdel_at hread_at⟩

#axiomsClean erased_world_barrier_race
#print_trust_assumptions erased_world_barrier_race

/-- Signed (K-T06.2, #160). Deleting T06:398 refutes signed `DRF` on the arbitrary-shard launch for every
valid coordinate `u : Coordinate rows cols`. -/
theorem erased_not_drf {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords) (r : Fin 4) :
    ¬ DRF (erasedLaunch tma rows cols (owner tma u) w) init := by
  intro hdrf
  obtain ⟨cs, f, _, _, run, _, _, hrace⟩ := erased_world_barrier_race u valid r
  exact hdrf cs f run hrace

#axiomsClean erased_not_drf
#print_trust_assumptions erased_not_drf

/-- Conversely, no schedule of intact `ShardBarrier.launch` can produce a history
with adjacent peer K12 delivery and K13/K14 reader segment. -/
theorem intact_excludes_erased_race {tma rows cols pid w init}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (r : Fin 4) (u : Coordinate rows cols) :
    let l := launch tma rows cols pid w
    ¬ ∃ cs f delIdx start, Run l (l.initial init) cs f ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start) ∧
      f.history[delIdx + 1]? = some (readerOcc tma rows cols pid r) := by
  dsimp only
  rintro ⟨cs, f, delIdx, start, run, hdel, hread⟩
  exact shard_drf fresh cs f run (adjacent_delivery_reader_race r u hdel hread)

#axiomsClean intact_excludes_erased_race
#print_trust_assumptions intact_excludes_erased_race

end
end VeriTile.Bench.T06.ShardBarrier

#stmtSurfaceSubset VeriTile.Bench.T06.ShardBarrier.shard_implements_all ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T05.BF16.addWords, VeriTile.Bench.T06.Shard.dest,
   VeriTile.Bench.T06.ShardBarrier.ValidInit, VeriTile.Bench.T06.ShardBarrier.launch,
   VeriTile.Bench.T06.ShardBarrier.marker, VeriTile.Bench.T06.ShardReaders.index,
   VeriTile.Bench.T06.ShardReaders.offset, VeriTile.Bench.T06.ShardReaders.output,
   VeriTile.Bench.T06.ShardReaders.owner, VeriTile.Bench.T06.ShardReaders.peer,
   VeriTile.Bench.T06.ShardReaders.writes, VeriTile.Bench.T06.readBF16, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.T06.ShardBarrier.delivery_hb_reader_unconditional ⊆
  [VeriTile.Bench.T06.Shard.packet, VeriTile.Bench.T06.Shard.sender,
   VeriTile.Bench.T06.ShardBarrier.acquire, VeriTile.Bench.T06.ShardBarrier.launch,
   VeriTile.Bench.T06.ShardBarrier.marker, VeriTile.Bench.T06.ShardBarrier.proxy,
   VeriTile.Bench.T06.ShardBarrier.readerOcc, VeriTile.Bench.T06.ShardBarrier.release,
   VeriTile.Bench.T06.ShardReaders.actor, VeriTile.Bench.T06.ShardReaders.peer,
   VeriTile.Bench.T06.ShardReaders.reads, VeriTile.Bench.T06.ShardReaders.writes,
   VeriTile.Bench.T06.WorldBarrier.arrive, VeriTile.Bench.T06.WorldBarrier.waitAll,
   VeriTile.Bench.T06.WorldBarrier.waitFor, VeriTile.Dist.AccessValue.noValue, VeriTile.Dist.Addr,
   VeriTile.Dist.Addr.space, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Emission.mk, VeriTile.Dist.HB, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.delivered,
   VeriTile.Dist.Occurrence.issued, VeriTile.Dist.RoundEdge, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Dist.Space, VeriTile.Dist.Space.global,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T06.ShardBarrier.erased_not_drf ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.ShardBarrier.ValidInit,
   VeriTile.Bench.T06.ShardBarrier.erasedLaunch, VeriTile.Bench.T06.ShardReaders.owner,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DRF, VeriTile.Dist.DistState,
   VeriTile.Tests.T05Pilot.Coordinate]
