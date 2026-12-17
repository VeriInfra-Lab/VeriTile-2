import bench.dist.tutorials.T06.Proofs.Nodes.Barrier
import bench.dist.tutorials.T06.Proofs.Nodes.Packet
import bench.dist.tutorials.T06.Proofs.Nodes.ReadersSource

/-! #1860. One exchange between N nodes with L ranks each. Each proxy waits for all senders, then the team, before releasing its local readers. -/

namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Interp VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound tileIndex tileIndex_lt_grid
  outputSlot finiteCell senders)
open VeriTile.Tests.T05Pilot.Whole (tiles)
open VeriTile.Dist.HostBarrier VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.WorldBarrier (arrive round)
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.WholeGrid (numReaders paintState proxyPid proxy
  proxyPid_ge_16 proxyPid_ge_numReaders proxyPid_ne_zero proxyPid_ne_reader
  owner_lt_numReaders offset_inj idle)
open VeriTile.Bench.T06.Nodes.Readers
open VeriTile.Tests.T06Order (order sourceFold)

noncomputable section
set_option maxHeartbeats 1600000
variable {N L : Nat}

theorem proxy_ne_sender (tma : Bool) (rows cols : Nat) (r q : Fin (N*L)) :
    proxy tma rows cols r.val ≠ Nodes.sender q := by
  intro h
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [proxy, Nodes.sender, Agent.cta?] at hp
  exact proxyPid_ne_zero tma rows cols hp

theorem proxy_ne_reader (tma : Bool) (rows cols : Nat) (r q : Fin (N*L)) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    proxy tma rows cols r.val ≠ Readers.actor q pid := by
  intro h
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [proxy, Readers.actor, Agent.cta?] at hp
  exact proxyPid_ne_reader hpid hp

/-- Distinct reader CTAs (different ranks or different PIDs) have pairwise disjoint output write sets. -/
theorem reader_writes_disjoint (tma : Bool) (rows cols : Nat)
    {r₁ r₂ : Fin (N*L)} {pid₁ pid₂ : Nat} {p : Addr}
    (h₁ : p ∈ Readers.writes tma r₁ rows cols pid₁)
    (h₂ : p ∈ Readers.writes tma r₂ rows cols pid₂) :
    r₁ = r₂ ∧ pid₁ = pid₂ := by
  obtain ⟨u₁, ho₁, rfl⟩ := h₁
  obtain ⟨u₂, ho₂, heq⟩ := h₂
  have hr : r₁ = r₂ := Fin.ext (by simpa [output] using congrArg Addr.space heq)
  subst hr
  have hoff : offset u₁ = offset u₂ := by simpa [output] using congrArg Addr.offset heq
  have hu : u₁ = u₂ := offset_inj hoff
  subst hu
  exact ⟨rfl, ho₁.symm.trans ho₂⟩

def marker (r : Fin (N*L)) : Addr := ⟨.global r.val, "T06.final.stream", 0⟩

def book (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) : CurrentStreamOrder.Bookkeeping :=
  ⟨marker r, {p | p.region ≠ (marker r).region}, [proxy tma rows cols r.val]⟩

def release (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) : Emission :=
  ⟨proxy tma rows cols r.val, (book tma rows cols r).release, .noValue⟩

def acquire (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) (pid : Nat) : Emission :=
  ⟨Readers.actor r pid, (book tma rows cols r).acquire, .noValue⟩

/-- B3(b) current-stream handoff `T06:398 → 405–406` from rank `r`'s barrier proxy
to final K13/K14 reader CTA `pid`. -/
def barrierToReduceUse (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) (pid : Nat) :
    CurrentStreamOrder.Use where
  stream := ⟨r.val, 0⟩
  first := ⟨proxy tma rows cols r.val, "T06:398", 0⟩
  second := ⟨Readers.actor r pid, "T06:405-406", 0⟩
  submission := 5 * N + 5
  later := .queued ⟨r.val, 0⟩ (5 * N + 6)

theorem barrierToReduceUse_admitted (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) (pid : Nat) :
    (barrierToReduceUse tma rows cols r pid).Admitted :=
  ⟨rfl, rfl, by simp [barrierToReduceUse], rfl, by simp [barrierToReduceUse]⟩

theorem book_valid (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) (pid : Nat) :
    (book tma rows cols r).Valid (barrierToReduceUse tma rows cols r pid) :=
  ⟨rfl, fun h => h rfl, by simp [book], by simp [book],
   by simp [book, proxy, Agent.rankOf, barrierToReduceUse]⟩

/-- Active agents of `launch` on every rank, the K12 sender (`pid = 0`),
the §5.9 barrier proxy (`pid = proxyPid tma rows cols`), and all `numReaders tma rows cols`
reader CTAs (`pid < numReaders tma rows cols`). -/
def isActive (N L : Nat) (tma : Bool) (rows cols : Nat) : Agent → Bool
  | .cta ⟨rk, [pid]⟩ =>
    decide (rk < N*L ∧ (pid = 0 ∨ pid = proxyPid tma rows cols ∨ pid < numReaders tma rows cols))
  | _ => Bool.false

def packets (r : Fin (N*L)) (size : Nat) : List Transfer :=
  (List.finRange (N-1)).map fun i => Nodes.packet r i size

def issues (r : Fin (N*L)) (size : Nat) : List Event :=
  (packets r size).map Event.initiate

theorem issues_len (r : Fin (N*L)) (size : Nat) : (issues r size).length = N-1 := by
  simp [issues, packets]

theorem issue_iff (r : Fin (N*L)) (size : Nat) (e : Event) :
    e ∈ issues r size ↔ ∃ i, e = .initiate (Nodes.packet r i size) := by
  simp [issues, packets, eq_comm]

/-- Static ordered event script for every agent in the whole-grid launch. -/
def script (N L : Nat) (tma : Bool) (rows cols : Nat) : Agent → List Event
  | .cta ⟨rk, [pid]⟩ =>
    if h : rk < N*L then
      let r : Fin (N*L) := ⟨rk, h⟩
      if pid = 0 then
        if 0 < numReaders tma rows cols then
          issues r (rows * cols) ++ [(book tma rows cols r).acquire]
        else
          issues r (rows * cols)
      else if pid < numReaders tma rows cols then
        [(book tma rows cols r).acquire]
      else if pid = proxyPid tma rows cols then
        (ranks N L).map (waitFor N) ++ [arrive, waitAll N L, (book tma rows cols r).release]
      else []
    else []
  | _ => []

/-- Single-scheduler whole-grid launch combining all K12 senders, all §5.9 host-barrier
proxies, and ALL `numReaders tma rows cols` final K13/K14 reader CTAs on all ranks
simultaneously under `.ownRank` reach. -/
def launch (N L : Nat) (tma : Bool) (rows cols : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun pc =>
      match a with
      | .cta ⟨rk, [pid]⟩ =>
        if h : rk < N*L then
          if pid < numReaders tma rows cols ∧ pc = (script N L tma rows cols a).length then
            Readers.segment tma ⟨rk, h⟩ rows cols pid
          else idle a
        else idle a
      | _ => idle a,
     fun pc _ => match (script N L tma rows cols a)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if isActive N L tma rows cols a then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .rendezvous 1 then some ((ranks N L).map (proxy tma rows cols)) else none
  cells := w

/-- Initial-state contract for an arbitrary `rows × cols` shard:
fresh zero B3(b) stream markers on all ranks, and decodable BF16 words in
each rank's outbound `rs_per_node` slice and local `p2p` slice. -/
structure ValidInit (rows cols : Nat) (init : DistState)
    (words : Fin (N*L) → Fin N → Fin (rows*cols) → Word) : Prop where
  fresh : ∀ r : Fin (N*L), (init.cell (marker r)).readAs .nat = some 0
  srcAt : ∀ (r : Fin (N*L)) (i : Fin (N-1)) (j : Fin (rows * cols)),
    readBF16 (init.cell (Nodes.source r i (rows * cols) j)) =
      some (words (peer r i) (node r) j)
  ownAt : ∀ (r : Fin (N*L)) (j : Fin (rows * cols)),
    readBF16 (init.cell (slot r (node r) (rows * cols) j)) = some (words r (node r) j)

def readerOcc (tma : Bool) (rows cols pid : Nat) (r : Fin (N*L)) : Occurrence :=
  .segment (Readers.actor r pid) (Readers.reads r (rows * cols))
    (Readers.writes tma r rows cols pid)

theorem dest_space (r : Fin (N*L)) (i : Fin (N-1)) (size j : Nat) :
    (Nodes.dest r i size j).space = .global (peer r i).val := by
  rfl

theorem packet_completion (r : Fin (N*L)) (i : Fin (N-1)) (size : Nat) :
    (Nodes.packet r i size).completion = some (Nodes.finished r) := by
  rfl

theorem packet_src (r : Fin (N*L)) (i : Fin (N-1)) (size : Nat) :
    (Nodes.packet r i size).src = (List.range size).map (Nodes.source r i size) := by
  rfl

theorem packet_dst (r : Fin (N*L)) (i : Fin (N-1)) (size : Nat) :
    (Nodes.packet r i size).dst = (List.range size).map (Nodes.dest r i size) := by
  rfl

theorem packet_nbi (r : Fin (N*L)) (i : Fin (N-1)) (size : Nat) :
    (Nodes.packet r i size).nbi = Bool.false := by
  rfl

theorem initiate_accesses_iff (r : Fin (N*L)) (i : Fin (N-1)) (size : Nat) (k : AccessKind) (p : Addr) (m : Mode) :
    (k, p, m) ∈ (Event.initiate (Nodes.packet r i size)).accesses ↔
      k = .load ∧ m = .plain ∧ ∃ j : Fin size, p = Nodes.source r i size j := by
  simp only [Event.accesses, packet_nbi, packet_src, Bool.false_eq_true, ↓reduceIte,
    List.map_map, Function.comp_def, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨j, hj, heq⟩
    simp only [Prod.mk.injEq] at heq
    exact ⟨heq.1.symm, heq.2.2.symm, ⟨j, hj⟩, heq.2.1.symm⟩
  · rintro ⟨rfl, rfl, j, rfl⟩
    exact ⟨j.val, j.isLt, rfl⟩

theorem complete_accesses_iff (r : Fin (N*L)) (i : Fin (N-1)) (size : Nat) (k : AccessKind) (p : Addr) (m : Mode) :
    (k, p, m) ∈ (Event.complete (Nodes.packet r i size)).accesses ↔
      k = .store ∧ m = .plain ∧ ∃ j : Fin size, p = Nodes.dest r i size j := by
  simp only [Event.accesses, packet_nbi, packet_dst, packet_completion, Nodes.finished, Bump.accesses,
    Bool.false_eq_true, ↓reduceIte, Option.map_some, Option.getD_some, List.append_nil,
    List.map_map, Function.comp_def, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨j, hj, heq⟩
    simp only [Prod.mk.injEq] at heq
    exact ⟨heq.1.symm, heq.2.2.symm, ⟨j, hj⟩, heq.2.1.symm⟩
  · rintro ⟨rfl, rfl, j, rfl⟩
    exact ⟨j.val, j.isLt, rfl⟩

theorem sender_inj {r q : Fin (N*L)} (h : Nodes.sender r = Nodes.sender q) : r = q :=
  Fin.ext (by simpa [Nodes.sender] using congrArg Agent.rankOf h)

theorem actor_inj {r q : Fin (N*L)} {pid₁ pid₂ : Nat}
    (h : Readers.actor r pid₁ = Readers.actor q pid₂) : r = q ∧ pid₁ = pid₂ := by
  have hr : r = q := Fin.ext (by simpa [Readers.actor] using congrArg Agent.rankOf h)
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [Readers.actor, Agent.cta?] at hp
  exact ⟨hr, hp⟩

theorem proxy_inj {tma rows cols} {r q : Fin (N*L)}
    (h : proxy tma rows cols r.val = proxy tma rows cols q.val) : r = q :=
  Fin.ext (by simpa [proxy] using congrArg Agent.rankOf h)

theorem marker_inj {r q : Fin (N*L)} (h : marker r = marker q) : r = q :=
  Fin.ext (by simpa [marker] using congrArg Addr.space h)

theorem active_cases {tma rows cols a} (h : isActive N L tma rows cols a = Bool.true) :
    (∃ r : Fin (N*L), a = Nodes.sender r) ∨
    (∃ r : Fin (N*L), ∃ pid : Nat, 0 < pid ∧ pid < numReaders tma rows cols ∧ a = Readers.actor r pid) ∨
    (∃ r : Fin (N*L), a = proxy tma rows cols r.val) := by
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

theorem isActive_sender (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) :
    isActive N L tma rows cols (Nodes.sender r) = Bool.true := by
  simp [isActive, Nodes.sender, r.isLt]

theorem isActive_proxy (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) :
    isActive N L tma rows cols (proxy tma rows cols r.val) = Bool.true := by
  simp [isActive, proxy, r.isLt]

theorem isActive_reader (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    isActive N L tma rows cols (Readers.actor r pid) = Bool.true := by
  simp [isActive, Readers.actor, r.isLt, hpid]

theorem script_sender_pos (tma : Bool) (rows cols : Nat) (h : 0 < numReaders tma rows cols) (r : Fin (N*L)) :
    script N L tma rows cols (Nodes.sender r) =
      issues r (rows * cols) ++ [(book tma rows cols r).acquire] := by
  simp [script, Nodes.sender, r.isLt, h]

theorem script_sender_zero (tma : Bool) (rows cols : Nat) (h : numReaders tma rows cols = 0) (r : Fin (N*L)) :
    script N L tma rows cols (Nodes.sender r) = issues r (rows * cols) := by
  simp [script, Nodes.sender, r.isLt, h]

theorem sender_script_at (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) (i : Fin (N-1)) :
    (script N L tma rows cols (Nodes.sender r))[i.val]? =
      some (.initiate (Nodes.packet r i (rows * cols))) := by
  have atIssue : (issues r (rows * cols))[i.val]? =
      some (.initiate (Nodes.packet r i (rows * cols))) := by
    rw [List.getElem?_eq_getElem (by simpa [issues_len] using i.isLt)]
    simp [issues, packets]
  by_cases h : 0 < numReaders tma rows cols
  · rw [script_sender_pos tma rows cols h r, List.getElem?_append_left (by simpa [issues_len] using i.isLt)]
    exact atIssue
  · rw [script_sender_zero tma rows cols (by omega) r]
    exact atIssue

theorem script_reader_pos (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) {pid : Nat}
    (hpos : 0 < pid) (hlt : pid < numReaders tma rows cols) :
    script N L tma rows cols (Readers.actor r pid) = [(book tma rows cols r).acquire] := by
  have hne : pid ≠ 0 := by omega
  simp [script, Readers.actor, r.isLt, hne, hlt]

theorem script_proxy (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) :
    script N L tma rows cols (proxy tma rows cols r.val) =
      (ranks N L).map (waitFor N) ++ [arrive, waitAll N L, (book tma rows cols r).release] := by
  have hne0 : proxyPid tma rows cols ≠ 0 := proxyPid_ne_zero tma rows cols
  have hge : ¬ proxyPid tma rows cols < numReaders tma rows cols :=
    Nat.not_lt.mpr (proxyPid_ge_numReaders tma rows cols)
  simp [script, proxy, r.isLt, hne0, hge]

theorem script_inactive (tma : Bool) (rows cols : Nat) (a : Agent)
    (h : isActive N L tma rows cols a = Bool.false) :
    script N L tma rows cols a = [] := by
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
        by_cases hrk : rk < N*L
        · obtain ⟨h0, hp, hlt⟩ := h hrk
          simp [hrk, h0, hp, hlt]
        · simp [hrk]
      | cons _ _ => rfl
  | rank _ => rfl
  | group _ _ => rfl
  | thread _ _ _ => rfl

theorem reader_script_len (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    (script N L tma rows cols (Readers.actor r pid)).length = if pid = 0 then (N-1)+1 else 1 := by
  by_cases hz : pid = 0
  · subst hz
    have hpos : 0 < numReaders tma rows cols := hpid
    change (script N L tma rows cols (Nodes.sender r)).length = _
    simp [script_sender_pos tma rows cols hpos r, issues_len]
  · rw [script_reader_pos tma rows cols r (Nat.pos_of_ne_zero hz) hpid]; simp [hz]

theorem reader_acquire_at (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    (script N L tma rows cols (Readers.actor r pid))[if pid = 0 then N-1 else 0]? =
      some (book tma rows cols r).acquire := by
  by_cases hz : pid = 0
  · subst hz
    change (script N L tma rows cols (Nodes.sender r))[N-1]? = _
    rw [script_sender_pos tma rows cols hpid r, List.getElem?_append_right (by rw [issues_len]), issues_len, Nat.sub_self]; rfl
  · rw [script_reader_pos tma rows cols r (Nat.pos_of_ne_zero hz) hpid]; simp [hz]

theorem actor_segment_eq (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin (N*L)) {pid : Nat}
    (hpid : pid < numReaders tma rows cols) :
    ((launch N L tma rows cols w).program (Readers.actor r pid)).segment
      (script N L tma rows cols (Readers.actor r pid)).length =
      Readers.segment tma r rows cols pid := by
  simp [launch, Readers.actor, r.isLt, hpid]

theorem proxy_segment_idle (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin (N*L)) (pc : Nat) :
    ((launch N L tma rows cols w).program (proxy tma rows cols r.val)).segment pc =
      idle (proxy tma rows cols r.val) := by
  have hge : ¬ proxyPid tma rows cols < numReaders tma rows cols :=
    Nat.not_lt.mpr (proxyPid_ge_numReaders tma rows cols)
  simp [launch, proxy, r.isLt, hge]

theorem writes_ne_marker (tma : Bool) (r q : Fin (N*L)) (rows cols pid : Nat) :
    marker q ∉ Readers.writes tma r rows cols pid := by
  rintro ⟨_, _, eq⟩
  exact (by decide : ("T06.final.stream" : RegionName) ≠ "output") (congrArg Addr.region eq)

theorem slot_unique {r q : Fin (N*L)} {n m : Fin N} {size : Nat} {i j : Fin size}
    (eq : slot r n size i = slot q m size j) : r = q ∧ n = m ∧ i = j := by
  have rank : r = q := Fin.ext (by simpa [slot] using congrArg Addr.space eq)
  have off : n.val * size + i.val = m.val * size + j.val := congrArg Addr.offset eq
  have same : n = m := by
    rcases lt_trichotomy n.val m.val with lt | e | gt
    · have := Nat.mul_le_mul_right size lt
      rw [Nat.succ_mul] at this
      omega
    · exact Fin.ext e
    · have := Nat.mul_le_mul_right size gt
      rw [Nat.succ_mul] at this
      omega
  subst m
  exact ⟨rank,rfl,Fin.ext (Nat.add_left_cancel off)⟩

theorem dest_unique {r q : Fin (N*L)} {a b : Fin (N-1)} {size : Nat} {i j : Fin size}
    (eq : Nodes.dest r a size i = Nodes.dest q b size j) : r = q ∧ a = b ∧ i = j := by
  have slotEq : slot (peer r a) (node r) size i = slot (peer q b) (node q) size j := eq
  obtain ⟨same, sn, hj⟩ := slot_unique slotEq
  exact ⟨(route_inj same sn).1, (route_inj same sn).2, hj⟩

theorem separate_own_dest (r q : Fin (N*L)) (a : Fin (N-1)) (size : Nat) (i j : Fin size) :
    slot r (node r) size i ≠ Nodes.dest q a size j := by
  intro eq
  have slotEq : slot r (node r) size i = slot (peer q a) (node q) size j := eq
  obtain ⟨same, sn, _⟩ := slot_unique slotEq
  rw [same, peer_node] at sn
  exact remote_ne _ _ sn

theorem packet_inj {r q : Fin (N*L)} {a b : Fin (N-1)} {size : Nat} (pos : 0 < size)
    (h : Nodes.packet r a size = Nodes.packet q b size) : r = q ∧ a = b := by
  have eq := congrArg Transfer.dst h
  rw [packet_dst,packet_dst] at eq
  have first := congrArg (fun xs => xs[0]?) eq
  simp only [List.getElem?_map, List.getElem?_eq_getElem (show 0 < (List.range size).length by simpa),
    List.getElem_range, Option.map_some, Option.some.injEq] at first
  obtain ⟨hr,ha,_⟩ := dest_unique (i := ⟨0,pos⟩) (j := ⟨0,pos⟩) first
  exact ⟨hr,ha⟩

end

#axiomsClean proxy_ne_sender
/--
info: Trust assumptions used by proxy_ne_sender:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_ne_sender

#axiomsClean proxy_ne_reader
/--
info: Trust assumptions used by proxy_ne_reader:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_ne_reader

#axiomsClean reader_writes_disjoint
/--
info: Trust assumptions used by reader_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions reader_writes_disjoint

#axiomsClean barrierToReduceUse_admitted
/--
info: Trust assumptions used by barrierToReduceUse_admitted:
  none
-/
#guard_msgs in
#print_trust_assumptions barrierToReduceUse_admitted

#axiomsClean book_valid
/--
info: Trust assumptions used by book_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions book_valid

#axiomsClean issues_len
/--
info: Trust assumptions used by issues_len:
  none
-/
#guard_msgs in
#print_trust_assumptions issues_len

#axiomsClean issue_iff
/--
info: Trust assumptions used by issue_iff:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_iff

#axiomsClean dest_space
/--
info: Trust assumptions used by dest_space:
  none
-/
#guard_msgs in
#print_trust_assumptions dest_space

#axiomsClean packet_completion
/--
info: Trust assumptions used by packet_completion:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_completion

#axiomsClean packet_src
/--
info: Trust assumptions used by packet_src:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_src

#axiomsClean packet_dst
/--
info: Trust assumptions used by packet_dst:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_dst

#axiomsClean packet_nbi
/--
info: Trust assumptions used by packet_nbi:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_nbi

#axiomsClean initiate_accesses_iff
/--
info: Trust assumptions used by initiate_accesses_iff:
  none
-/
#guard_msgs in
#print_trust_assumptions initiate_accesses_iff

#axiomsClean complete_accesses_iff
/--
info: Trust assumptions used by complete_accesses_iff:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_accesses_iff

#axiomsClean sender_inj
/--
info: Trust assumptions used by sender_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_inj

#axiomsClean actor_inj
/--
info: Trust assumptions used by actor_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions actor_inj

#axiomsClean proxy_inj
/--
info: Trust assumptions used by proxy_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_inj

#axiomsClean marker_inj
/--
info: Trust assumptions used by marker_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_inj

#axiomsClean active_cases
/--
info: Trust assumptions used by active_cases:
  none
-/
#guard_msgs in
#print_trust_assumptions active_cases

#axiomsClean isActive_sender
/--
info: Trust assumptions used by isActive_sender:
  none
-/
#guard_msgs in
#print_trust_assumptions isActive_sender

#axiomsClean isActive_proxy
/--
info: Trust assumptions used by isActive_proxy:
  none
-/
#guard_msgs in
#print_trust_assumptions isActive_proxy

#axiomsClean isActive_reader
/--
info: Trust assumptions used by isActive_reader:
  none
-/
#guard_msgs in
#print_trust_assumptions isActive_reader

#axiomsClean script_sender_pos
/--
info: Trust assumptions used by script_sender_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions script_sender_pos

#axiomsClean script_sender_zero
/--
info: Trust assumptions used by script_sender_zero:
  none
-/
#guard_msgs in
#print_trust_assumptions script_sender_zero

#axiomsClean sender_script_at
/--
info: Trust assumptions used by sender_script_at:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_script_at

#axiomsClean script_reader_pos
/--
info: Trust assumptions used by script_reader_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions script_reader_pos

#axiomsClean script_proxy
/--
info: Trust assumptions used by script_proxy:
  none
-/
#guard_msgs in
#print_trust_assumptions script_proxy

#axiomsClean script_inactive
/--
info: Trust assumptions used by script_inactive:
  none
-/
#guard_msgs in
#print_trust_assumptions script_inactive

#axiomsClean reader_script_len
/--
info: Trust assumptions used by reader_script_len:
  none
-/
#guard_msgs in
#print_trust_assumptions reader_script_len

#axiomsClean reader_acquire_at
/--
info: Trust assumptions used by reader_acquire_at:
  none
-/
#guard_msgs in
#print_trust_assumptions reader_acquire_at

#axiomsClean actor_segment_eq
/--
info: Trust assumptions used by actor_segment_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions actor_segment_eq

#axiomsClean proxy_segment_idle
/--
info: Trust assumptions used by proxy_segment_idle:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_segment_idle

#axiomsClean writes_ne_marker
/--
info: Trust assumptions used by writes_ne_marker:
  none
-/
#guard_msgs in
#print_trust_assumptions writes_ne_marker

#axiomsClean slot_unique
/--
info: Trust assumptions used by slot_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions slot_unique

#axiomsClean dest_unique
/--
info: Trust assumptions used by dest_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions dest_unique

#axiomsClean separate_own_dest
/--
info: Trust assumptions used by separate_own_dest:
  none
-/
#guard_msgs in
#print_trust_assumptions separate_own_dest

#axiomsClean packet_inj
/--
info: Trust assumptions used by packet_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_inj

end VeriTile.Bench.T06.Nodes.Grid
