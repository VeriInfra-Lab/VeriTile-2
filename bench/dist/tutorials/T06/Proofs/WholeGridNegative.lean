import bench.dist.tutorials.T06.Proofs.WholeGrid

/-! Two must-fail negative controls for the whole-grid K12 → T06:398 §5.9 `HostBarrier` →
K13/K14 launch (`#1435`, Option A, zero `open private`, `Trust assumptions: none`):

1. **World-barrier deletion (`erasedLaunch`):** Deletes ONLY `T06:398` (`waitFor 0..3`, `arrive`,
   `waitAll`) from the 4 barrier proxies while keeping all 4 K12 senders, all `numReaders` reader
   CTAs per rank, and the B3(b) same-rank stream marker handoff intact. Proves a concrete reachable
   `DataRace` (`erased_world_barrier_race`) and `¬ DRF` (`erased_not_drf`) for every `tma`, every
   `rows cols`, every valid coordinate `u : Coordinate rows cols`, and every rank `r : Fin 4`;
   and proves `intact_excludes_erased_race` showing intact `WholeGrid.launch` forbids that
   adjacent peer-delivery / reader race.

2. **Overlapping `owner` sets (`overlapLaunch`):** Keeps the entire intact §5.9 world barrier and
   B3(b) marker handoff of `WholeGrid.launch`, but gives two distinct reader CTAs on rank `r`
   (`pid₁ = owner tma u` and a distinct `pid₂ < numReaders tma rows cols`, `pid₂ ≠ pid₁`)
   overlapping write footprints both containing `output r (offset u)`. Proves
   `overlap_sound : SoundLaunch`, a concrete reachable post-barrier `DataRace` on
   `output r (offset u)` (`overlap_owner_race`), and `¬ DRF` (`overlap_owner_not_drf`). -/

namespace VeriTile.Bench.T06.WholeGridNegative
open VeriTile VeriTile.Interp VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound)
open VeriTile.Bench.T06.WorldBarrier (ranks waitFor arrive waitAll)
open VeriTile.Bench.T06.ShardReaders (node other peer slot output offset index owner)
open VeriTile.Bench.T06.WholeGrid

noncomputable section
set_option maxHeartbeats 1600000

/-! ## 1. Shared helpers: adjacent-segment non-HB and zero-`open private` step wrappers -/

private theorem run_append {P} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (r₁ : Run l s cs₁ t) (r₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction r₁ with
  | nil _ => exact r₂
  | cons hs _ ih => exact .cons hs (ih r₂)

private theorem run_one {P} {l : Launch P} {s t : Config P} {c : Choice}
    (hs : step l s c t) : Run l s [c] t :=
  .cons hs (.nil _)

private theorem directHB_lt {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (d : DirectHB l h p i j) : i < j :=
  d.choose_spec.choose_spec.2.2.1

private theorem hb_adjacent_direct {P} {l : Launch P} {h : History} {p : Addr} {i : Nat}
    (hb : HB l h p i (i + 1)) : DirectHB l h p i (i + 1) := by
  cases hb with
  | single d => exact d
  | tail prev last =>
    have h1 := HB.lt prev
    have h2 := directHB_lt last
    omega

/-- No `HB` edge can connect adjacent history positions `i` and `i + 1` when position `i + 1` is a
`.segment b R W` and position `i` is not a program-order event of the same agent `b`. -/
private theorem not_hb_adjacent_segment {P} {l : Launch P} {h : History} {p : Addr} {i : Nat}
    {x : Occurrence} {b : Agent} {R W : Set Addr}
    (hx : h[i]? = some x) (hy : h[i + 1]? = some (.segment b R W))
    (hpo : x.program? ≠ some b) :
    ¬ HB l h p i (i + 1) := by
  intro hb
  have d := hb_adjacent_direct hb
  obtain ⟨x', y', hx', hy', _, body⟩ := d
  rw [hx] at hx'; cases Option.some.inj hx'
  rw [hy] at hy'; cases Option.some.inj hy'
  rcases body with ⟨a, hxa, hya⟩ | hround | ⟨a, t, _, hdel⟩ | ⟨_, _, _, _, _, hyev, _, _, _⟩ |
    hcnt | hbar | hquiet
  · simp only [Occurrence.program?, Option.some.injEq] at hya
    subst hya
    exact hpo hxa
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
    rw [hy] at hdst; simp [Occurrence.event?] at hdst
  · cases hdel
  · simp [Occurrence.event?] at hyev
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hcnt
    rw [hy] at hdst; simp [Occurrence.event?] at hdst
  · obtain ⟨_, _, _, _, hdst, _⟩ := hbar.target
    rw [hy] at hdst; simp [Occurrence.event?] at hdst
  · obtain ⟨_, _, _, _, hdst, _, _⟩ := hquiet.target
    rw [hy] at hdst; simp [Occurrence.event?] at hdst

/-- Adjacent peer K12 delivery and destination reader segment form a signed `DataRace` on
`Shard.dest (peer r) (rows * cols) (index u)` for ANY launch `l`. -/
theorem adjacent_delivery_reader_race {l : Launch Nat} {h : History} {tma : Bool} {rows cols : Nat}
    (r : Fin 4) (u : Coordinate rows cols) {delIdx start : Nat}
    (hdel : h[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start))
    (hread : h[delIdx + 1]? = some (readerOcc tma rows cols (owner tma u) r)) :
    DataRace l h := by
  let p := Shard.dest (peer r) (rows * cols) (index u)
  refine ⟨delIdx, delIdx + 1, _, _, p, .store, .load, .plain, .plain, Nat.lt_succ_self delIdx,
    hdel, hread, ?_, ?_, Or.inl rfl, ?_, ?_⟩
  · change (.store, p, .plain) ∈ Event.accesses (.complete (Shard.packet (peer r) (rows * cols)))
    exact (complete_accesses_iff (peer r) (rows * cols) .store p .plain).mpr ⟨rfl, rfl, index u, rfl⟩
  · change p ∈ ShardReaders.reads r (rows * cols)
    exact (mem_reads_iff r (rows * cols) p).mpr (Or.inr ⟨index u, rfl⟩)
  · simp [Mode.AtomicFor]
  · exact not_hb_adjacent_segment hdel hread (by simp [Occurrence.program?])

/-- Adjacent reader segments by two distinct CTAs `pid₁ ≠ pid₂` on rank `r` both writing
`output r (offset u)` form a signed `DataRace` for ANY launch `l`. -/
theorem adjacent_overlap_segment_race {l : Launch Nat} {h : History} {rows cols : Nat}
    (r : Fin 4) (u : Coordinate rows cols) {pid₁ pid₂ : Nat} (hne : pid₁ ≠ pid₂)
    {R₁ W₁ R₂ W₂ : Set Addr} {idx : Nat}
    (h₁ : h[idx]? = some (.segment (ShardReaders.actor r pid₁) R₁ W₁))
    (h₂ : h[idx + 1]? = some (.segment (ShardReaders.actor r pid₂) R₂ W₂))
    (hw₁ : output r (offset u) ∈ W₁) (hw₂ : output r (offset u) ∈ W₂) :
    DataRace l h := by
  let p := output r (offset u)
  refine ⟨idx, idx + 1, _, _, p, .store, .store, .plain, .plain, Nat.lt_succ_self idx,
    h₁, h₂, hw₁, hw₂, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  exact not_hb_adjacent_segment h₁ h₂ (by
    simp only [Occurrence.program?, ne_eq, Option.some.injEq]
    intro eq
    exact hne (actor_inj eq).2)

private theorem owns_single {a : Agent} {x : Emission} (h : x.actor = a) :
    ∀ e ∈ [x], e.actor.within a := by
  intro e he
  rw [List.mem_singleton] at he
  subst he; rw [h]; exact Tests.FetchAddObservation.own a

private theorem step_deliver_single {l : Launch Nat} {s : Config Nat}
    {r : Fin 4} {rows cols start : Nat} {srcMem : DistState}
    (hpend : s.pending = [Shard.outstanding r (rows * cols) start srcMem])
    (hsym : l.symm = fun _ => Bool.true) :
    ∃ mem,
      step l s (.delivery start)
        { s with
          mem := mem
          pending := []
          history := s.history ++ [.delivered (Shard.sender r) (Shard.packet r (rows * cols)) start] } ∧
      (∀ j : Fin (rows * cols), mem.cell (Shard.dest r (rows * cols) j) = srcMem.cell (Shard.source r (rows * cols) j)) ∧
      (∀ p, (∀ j : Fin (rows * cols), p ≠ Shard.dest r (rows * cols) j) → mem.cell p = s.mem.cell p) := by
  have hstep := step.deliver (l := l) (s := s) (pre := []) (post := [])
    (o := Shard.outstanding r (rows * cols) start srcMem) (b := Shard.finished r)
    (old := Counter.value l.initialCount s.trace (.delivered (Shard.sender r)))
    (by simpa using hpend) (packet_completion r (rows * cols)) (fun _ => rfl) (by simp)
    (fun _ h => by cases h)
    (fun k p m h => by
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp h
      have hsp := dest_space r (rows * cols) j.val
      exact ⟨by simp [Accessible, hsp], Or.inr (by simp [hsym])⟩)
    (by simp)
  have hcells := Shard.delivery_cells l.cells s.toMachine srcMem r (rows * cols) start
    (Counter.value l.initialCount s.trace (.delivered (Shard.sender r)))
  exact ⟨_, hstep, hcells.1, hcells.2⟩

/-! ## 2. Negative 1: Deleting ONLY `T06:398` (§5.9 world barrier) breaks `DRF` -/

/-- Event script identical to `WholeGrid.script` except `T06:398` (`waitFor 0..3`, `arrive`, `waitAll`)
is deleted from every barrier proxy, preserving all 4 K12 senders, all `numReaders` reader CTAs
per rank, and the B3(b) stream marker release/acquire. -/
def erasedScript (tma : Bool) (rows cols : Nat) : Agent → List Event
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
        [(book tma rows cols r).release]
      else []
    else []
  | _ => []

/-- Whole-grid launch with ONLY `T06:398` deleted. -/
def erasedLaunch (tma : Bool) (rows cols : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun pc =>
      match a with
      | .cta ⟨rk, [pid]⟩ =>
        if h : rk < 4 then
          if pid < numReaders tma rows cols ∧ pc = (erasedScript tma rows cols a).length then
            ShardReaders.segment tma ⟨rk, h⟩ rows cols pid
          else idle a
        else idle a
      | _ => idle a,
     fun pc _ => match (erasedScript tma rows cols a)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if isActive tma rows cols a then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .rendezvous 1 then some (ranks.map (proxy tma rows cols)) else none
  cells := w

private theorem erasedScript_proxy (tma : Bool) (rows cols : Nat) (r : Fin 4) :
    erasedScript tma rows cols (proxy tma rows cols r.val) = [(book tma rows cols r).release] := by
  have hne0 := proxyPid_ne_zero tma rows cols
  have hge : ¬ proxyPid tma rows cols < numReaders tma rows cols :=
    Nat.not_lt.mpr (proxyPid_ge_numReaders tma rows cols)
  simp [erasedScript, proxy, r.isLt, hne0, hge]

private theorem erasedScript_sender_pos (tma : Bool) (rows cols : Nat)
    (hpos : 0 < numReaders tma rows cols) (r : Fin 4) :
    erasedScript tma rows cols (Shard.sender r) =
      [.initiate (Shard.packet r (rows * cols)), (book tma rows cols r).acquire] := by
  simp [erasedScript, Shard.sender, r.isLt, hpos]

private theorem erasedScript_reader_pos (tma : Bool) (rows cols : Nat) (r : Fin 4) {pid : Nat}
    (hpos : 0 < pid) (hlt : pid < numReaders tma rows cols) :
    erasedScript tma rows cols (ShardReaders.actor r pid) = [(book tma rows cols r).acquire] := by
  have hne0 : pid ≠ 0 := Nat.ne_of_gt hpos
  simp [erasedScript, ShardReaders.actor, r.isLt, hne0, hlt]

private theorem erased_proxy_idle (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin 4) (pc : Nat) :
    ((erasedLaunch tma rows cols w).program (proxy tma rows cols r.val)).segment pc =
      idle (proxy tma rows cols r.val) := by
  have hge : ¬ proxyPid tma rows cols < numReaders tma rows cols :=
    Nat.not_lt.mpr (proxyPid_ge_numReaders tma rows cols)
  simp [erasedLaunch, proxy, r.isLt, hge]

private theorem erased_sender_idle (tma : Bool) (rows cols : Nat) (w : CellWrites)
    (hpos : 0 < numReaders tma rows cols) (r : Fin 4) {pc : Nat} (hlt : pc < 2) :
    ((erasedLaunch tma rows cols w).program (Shard.sender r)).segment pc = idle (Shard.sender r) := by
  have hlen : (erasedScript tma rows cols (Shard.sender r)).length = 2 := by
    rw [erasedScript_sender_pos tma rows cols hpos r]; rfl
  have hne : pc ≠ (erasedScript tma rows cols (Shard.sender r)).length := by omega
  change (if h : r.val < 4 then
    if 0 < numReaders tma rows cols ∧ pc = (erasedScript tma rows cols (Shard.sender r)).length then _ else _ else _) = _
  rw [dif_pos r.isLt, if_neg (fun hm => hne hm.2)]

private theorem erased_reader_idle_zero (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin 4)
    {pid : Nat} (hpos : 0 < pid) (hlt : pid < numReaders tma rows cols) :
    ((erasedLaunch tma rows cols w).program (ShardReaders.actor r pid)).segment 0 =
      idle (ShardReaders.actor r pid) := by
  have hlen : (erasedScript tma rows cols (ShardReaders.actor r pid)).length = 1 := by
    rw [erasedScript_reader_pos tma rows cols r hpos hlt]; rfl
  have hne : (0 : Nat) ≠ (erasedScript tma rows cols (ShardReaders.actor r pid)).length := by omega
  change (if h : r.val < 4 then
    if pid < numReaders tma rows cols ∧ 0 = (erasedScript tma rows cols (ShardReaders.actor r pid)).length then _ else _ else _) = _
  rw [dif_pos r.isLt, if_neg (fun hm => hne hm.2)]

/-- Negative 1: Deleting ONLY `T06:398` (§5.9 world barrier) admits a reachable `DataRace` between
the peer's K12 delivery and the destination's K13/K14 reader for EVERY `tma`, EVERY `rows cols`,
EVERY valid coordinate `u : Coordinate rows cols`, and EVERY rank `r : Fin 4`. -/
theorem erased_world_barrier_race {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords) (r : Fin 4) :
    let pid := owner tma u
    let el := erasedLaunch tma rows cols w
    ∃ cs f delIdx start,
      Run el (el.initial init) cs f ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start) ∧
      f.history[delIdx + 1]? = some (readerOcc tma rows cols pid r) ∧
      DataRace el f.history := by
  let pid := owner tma u
  have hpid : pid < numReaders tma rows cols := owner_lt_numReaders tma u
  have hn_pos : 0 < numReaders tma rows cols := Nat.lt_of_le_of_lt (Nat.zero_le _) hpid
  let el := erasedLaunch tma rows cols w
  let q := peer r
  have hqr : q ≠ r := peer_ne r
  -- Step 1: proxy r fires its B3(b) release (`marker r := 1`) with zero world-barrier waits
  have st_p0 : step el (el.initial init) (.agent (proxy tma rows cols r.val)) _ :=
    .segment (by simp [Launch.initial, el, erasedLaunch, isActive_proxy])
      (erased_proxy_idle tma rows cols w r 0).symm rfl (by simp [idle]) rfl
  let s0a : Config Nat := { el.initial init with
    history := (el.initial init).history ++ [.segment (proxy tma rows cols r.val) ∅ ∅]
    pc := Function.update (el.initial init).pc (proxy tma rows cols r.val)
      (some (.waiting (release tma rows cols r) [] (fun _ => 1))) }
  have st_p0' : step el (el.initial init) (.agent (proxy tma rows cols r.val)) s0a := by
    simpa [s0a, el, erasedLaunch, erasedScript_proxy, release, idle, Next.cursor] using st_p0
  have st_p1 : step el s0a (.agent (proxy tma rows cols r.val)) _ :=
    .fire (by simp [s0a, release, book, CurrentStreamOrder.Bookkeeping.release]; rfl) (owns_single rfl) (.cons
      (fun _ _ _ h => by
        simp [Event.accesses, Bump.accesses] at h
        obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
      (fun _ _ _ h => by
        simp [Event.accesses, Bump.accesses] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        exact not_inFlight_of_pending_nil (run_one st_p0') rfl _)
      (by simp [PendingFence, s0a, Launch.initial])
      (Fire.bump (proxy tma rows cols r.val) ⟨.word (marker r), .add, 1, .atomic .gpu .release⟩ 0
        (fun _ => valid.fresh r)) (.nil _))
  let s1 : Config Nat := { s0a with
    mem := w.put init (marker r) (.of .nat 1)
    history := s0a.history ++ [.issued (proxy tma rows cols r.val) (release tma rows cols r)]
    pc := Function.update s0a.pc (proxy tma rows cols r.val) (some (.ready 1)) }
  have run1 : Run el (el.initial init)
      [.agent (proxy tma rows cols r.val), .agent (proxy tma rows cols r.val)] s1 :=
    .cons st_p0' (.cons st_p1 (.nil _))
  -- Step 2: advance `ShardReaders.actor r pid` to ready at its final reader segment
  have hstep2 : ∃ cs2 s2, Run el (el.initial init) cs2 s2 ∧ s2.pending = [] ∧
      s2.pc (ShardReaders.actor r pid) = some (.ready (erasedScript tma rows cols (ShardReaders.actor r pid)).length) ∧
      s2.pc (Shard.sender q) = some (.ready 0) ∧
      (∀ j : Fin (rows * cols), s2.mem.cell (Shard.source q (rows * cols) j) = init.cell (Shard.source q (rows * cols) j)) ∧
      (∀ j : Fin (rows * cols), s2.mem.cell (slot r (node r) (rows * cols) j) = init.cell (slot r (node r) (rows * cols) j)) := by
    have hpc_q1 : s1.pc (Shard.sender q) = some (.ready 0) := by
      simp [s1, s0a, Function.update_of_ne (proxy_ne_sender tma rows cols r q).symm,
        Launch.initial, el, erasedLaunch, isActive_sender]
    have hpc_a1 : s1.pc (ShardReaders.actor r pid) = some (.ready 0) := by
      simp [s1, s0a, Function.update_of_ne (proxy_ne_reader tma rows cols r r hpid).symm,
        Launch.initial, el, erasedLaunch, isActive_reader tma rows cols r hpid]
    have hmark1 : (s1.mem.cell (marker r)).readAs .nat = some 1 := by
      change ((w.put init (marker r) (.of .nat 1)).cell (marker r)).readAs .nat = some 1
      rw [w.read_same]; rfl
    have hsrc1 : ∀ j : Fin (rows * cols), s1.mem.cell (Shard.source q (rows * cols) j) = init.cell (Shard.source q (rows * cols) j) :=
      fun j => w.read_other _ _ _ _ (fun eq => (by decide : ("rs_per_node" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
    have hown1 : ∀ j : Fin (rows * cols), s1.mem.cell (slot r (node r) (rows * cols) j) = init.cell (slot r (node r) (rows * cols) j) :=
      fun j => w.read_other _ _ _ _ (fun eq => (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
    by_cases hpid0 : pid = 0
    · -- pid = 0: `Shard.sender r = ShardReaders.actor r 0` initiates + delivers its own K12, then acquires
      have heq_a : ShardReaders.actor r pid = Shard.sender r := by rw [hpid0]; rfl
      have hlen2 : (erasedScript tma rows cols (ShardReaders.actor r pid)).length = 2 := by
        rw [heq_a, erasedScript_sender_pos tma rows cols hn_pos r]; rfl
      have hne_rq : Shard.sender r ≠ Shard.sender q := fun h => hqr (sender_inj h).symm
      have st_a0 : step el s1 (.agent (Shard.sender r)) _ :=
        .segment (heq_a ▸ hpc_a1) (erased_sender_idle tma rows cols w hn_pos r (by decide)).symm rfl (by simp [idle]) rfl
      let s1a : Config Nat := { s1 with
        history := s1.history ++ [.segment (Shard.sender r) ∅ ∅]
        pc := Function.update s1.pc (Shard.sender r)
          (some (.waiting ⟨Shard.sender r, .initiate (Shard.packet r (rows * cols)), .noValue⟩ [] (fun _ => 1))) }
      have st_a0' : step el s1 (.agent (Shard.sender r)) s1a := by
        simpa [s1a, el, erasedLaunch, erasedScript_sender_pos tma rows cols hn_pos r, idle, Next.cursor] using st_a0
      have run1a := run_append run1 (run_one st_a0')
      have st_a1 : step el s1a (.agent (Shard.sender r)) _ :=
        .fire (by simp [s1a]; rfl) (owns_single rfl) (.cons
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
      have run1b := run_append run1a (run_one st_a1)
      have ho_r_eq : o_r = Shard.outstanding r (rows * cols) s1a.history.length s1.mem := by
        simp [o_r, Shard.outstanding, packet_src, List.map_map, Function.comp_def]
      obtain ⟨mem1c, st_del, _, haway_r⟩ :=
        step_deliver_single (l := el) (s := s1b) (r := r) (rows := rows) (cols := cols)
          (start := s1a.history.length) (srcMem := s1.mem) (by simp [s1b, ho_r_eq]) rfl
      let s1c : Config Nat := { s1b with
        mem := mem1c
        pending := []
        history := s1b.history ++ [.delivered (Shard.sender r) (Shard.packet r (rows * cols)) s1a.history.length] }
      have run1c := run_append run1b (run_one st_del)
      have st_a2 : step el s1c (.agent (Shard.sender r)) _ :=
        .segment (by simp [s1c, s1b]) (erased_sender_idle tma rows cols w hn_pos r (pc := 1) (by decide)).symm rfl (by simp [idle]) rfl
      let s1d : Config Nat := { s1c with
        history := s1c.history ++ [.segment (Shard.sender r) ∅ ∅]
        pc := Function.update s1c.pc (Shard.sender r) (some (.waiting (acquire tma rows cols r pid) [] (fun _ => 2))) }
      have st_a2' : step el s1c (.agent (Shard.sender r)) s1d := by
        simpa [s1d, el, erasedLaunch, erasedScript_sender_pos tma rows cols hn_pos r, acquire, heq_a, idle, Next.cursor] using st_a2
      have run1d := run_append run1c (run_one st_a2')
      have hmark1d : (s1d.mem.cell (marker r)).readAs .nat = some 1 := by
        change (mem1c.cell (marker r)).readAs .nat = some 1
        rw [haway_r _ (fun j eq => (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
        exact hmark1
      have st_a3 : step el s1d (.agent (Shard.sender r)) _ :=
        .fire (by simp [s1d, acquire, book, CurrentStreamOrder.Bookkeeping.acquire]; rfl) (owns_single (by simp [heq_a])) (.cons
          (fun _ _ _ h => by
            simp [Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
          (fun _ _ _ _ => not_inFlight_of_pending_nil run1d rfl _)
          (by simp [PendingFence, s1d, s1c])
          (Fire.wait (ShardReaders.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hmark1d (Nat.le_refl 1)) (.nil _))
      let s2 : Config Nat := { s1d with
        history := s1d.history ++ [.issued (Shard.sender r) (acquire tma rows cols r pid)]
        pc := Function.update s1d.pc (Shard.sender r) (some (.ready 2)) }
      refine ⟨_, s2, run_append run1d (run_one st_a3), rfl, by rw [hlen2, heq_a]; simp [s2], ?_, ?_, ?_⟩
      · simp [s2, s1d, s1c, s1b, s1a, Function.update_of_ne hne_rq.symm, hpc_q1]
      · intro j
        change mem1c.cell _ = _
        rw [haway_r _ (fun j' eq => (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
        exact hsrc1 j
      · intro j
        change mem1c.cell _ = _
        rw [haway_r _ (fun j' eq => by
          have hsp := congrArg Addr.space eq; rw [dest_space] at hsp
          exact hqr (Fin.ext (Space.global.inj hsp)).symm)]
        exact hown1 j
    · -- pid ≠ 0: `ShardReaders.actor r pid` runs `acquire` directly
      have hpos : 0 < pid := Nat.pos_of_ne_zero hpid0
      have hlen1 : (erasedScript tma rows cols (ShardReaders.actor r pid)).length = 1 := by
        rw [erasedScript_reader_pos tma rows cols r hpos hpid]; rfl
      have hne_aq : ShardReaders.actor r pid ≠ Shard.sender q := by
        intro eq
        exact hqr (actor_inj (eq.trans (show Shard.sender q = ShardReaders.actor q 0 from rfl))).1.symm
      have st_a0 : step el s1 (.agent (ShardReaders.actor r pid)) _ :=
        .segment hpc_a1 (erased_reader_idle_zero tma rows cols w r hpos hpid).symm rfl (by simp [idle]) rfl
      let s1a : Config Nat := { s1 with
        history := s1.history ++ [.segment (ShardReaders.actor r pid) ∅ ∅]
        pc := Function.update s1.pc (ShardReaders.actor r pid) (some (.waiting (acquire tma rows cols r pid) [] (fun _ => 1))) }
      have st_a0' : step el s1 (.agent (ShardReaders.actor r pid)) s1a := by
        simpa [s1a, el, erasedLaunch, erasedScript_reader_pos tma rows cols r hpos hpid, acquire, idle, Next.cursor] using st_a0
      have run1a := run_append run1 (run_one st_a0')
      have st_a1 : step el s1a (.agent (ShardReaders.actor r pid)) _ :=
        .fire (by simp [s1a, acquire, book, CurrentStreamOrder.Bookkeeping.acquire]; rfl) (owns_single rfl) (.cons
          (fun _ _ _ h => by
            simp [Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
          (fun _ _ _ _ => not_inFlight_of_pending_nil run1a rfl _)
          (by simp [PendingFence, s1a, s1, s0a, Launch.initial])
          (Fire.wait (ShardReaders.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hmark1 (Nat.le_refl 1)) (.nil _))
      let s2 : Config Nat := { s1a with
        history := s1a.history ++ [.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid)]
        pc := Function.update s1a.pc (ShardReaders.actor r pid) (some (.ready 1)) }
      refine ⟨_, s2, run_append run1a (run_one st_a1), rfl, by rw [hlen1]; simp [s2], ?_, hsrc1, hown1⟩
      simp [s2, s1a, Function.update_of_ne hne_aq.symm, hpc_q1]
  -- Step 3: peer q initiates K12 and engine delivers to rank r's p2p
  obtain ⟨cs2, s2, run2, hp2, hpc_a2, hpc_q2, hsrc2, hown2⟩ := hstep2
  have hne_qa : Shard.sender q ≠ ShardReaders.actor r pid := by
    intro eq
    exact hqr (actor_inj ((show ShardReaders.actor q 0 = Shard.sender q from rfl).trans eq)).1
  have st_q0 : step el s2 (.agent (Shard.sender q)) _ :=
    .segment hpc_q2 (erased_sender_idle tma rows cols w hn_pos q (by decide)).symm rfl (by simp [idle]) rfl
  let s2a : Config Nat := { s2 with
    history := s2.history ++ [.segment (Shard.sender q) ∅ ∅]
    pc := Function.update s2.pc (Shard.sender q)
      (some (.waiting ⟨Shard.sender q, .initiate (Shard.packet q (rows * cols)), .noValue⟩ [] (fun _ => 1))) }
  have st_q0' : step el s2 (.agent (Shard.sender q)) s2a := by
    simpa [s2a, el, erasedLaunch, erasedScript_sender_pos tma rows cols hn_pos q, idle, Next.cursor] using st_q0
  have run2a := run_append run2 (run_one st_q0')
  have st_q1 : step el s2a (.agent (Shard.sender q)) _ :=
    .fire (by simp [s2a]; rfl) (owns_single rfl) (.cons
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
  have run2b := run_append run2a (run_one st_q1)
  have ho_q_eq : o_q = Shard.outstanding q (rows * cols) s2a.history.length init := by
    simp only [o_q, Shard.outstanding, packet_src, List.map_map, Function.comp_def]
    congr 2; apply List.map_congr_left; intro j hj; exact hsrc2 ⟨j, List.mem_range.mp hj⟩
  obtain ⟨mem3, st_delq, hcells_q1, hcells_q2⟩ :=
    step_deliver_single (l := el) (s := s2b) (r := q) (rows := rows) (cols := cols)
      (start := s2a.history.length) (srcMem := init) (by simp [s2b, hp2, ho_q_eq]) rfl
  let s3 : Config Nat := { s2b with
    mem := mem3
    pending := []
    history := s2b.history ++ [.delivered (Shard.sender q) (Shard.packet q (rows * cols)) s2a.history.length] }
  have run3 := run_append run2b (run_one st_delq)
  have hsrc3 : ∀ j : Fin (rows * cols), readBF16 (s3.mem.cell (Shard.dest q (rows * cols) j)) = some (srcWords q j) := by
    intro j; change readBF16 (mem3.cell _) = _
    rw [hcells_q1 j]; exact valid.srcAt q j
  have hown3 : ∀ j : Fin (rows * cols), readBF16 (s3.mem.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j) := by
    intro j; change readBF16 (mem3.cell _) = _
    rw [hcells_q2 _ (fun j' => separate_own_dest r (rows * cols) j j'), hown2 j]; exact valid.ownAt r j
  -- Step 4: reader r runs its K13/K14 segment immediately after peer delivery (adjacent index!)
  obtain ⟨val, hval, _⟩ := readerValues_of_slices hpid r s3.mem srcWords ownWords hsrc3 hown3
  have hpc_a3 : s3.pc (ShardReaders.actor r pid) =
      some (.ready (erasedScript tma rows cols (ShardReaders.actor r pid)).length) := by
    simp [s3, s2b, s2a, Function.update_of_ne hne_qa.symm, hpc_a2]
  have st_rd : step el s3 (.agent (ShardReaders.actor r pid)) _ :=
    @step.segment _ el s3 (ShardReaders.actor r pid) _ (ShardReaders.segment tma r rows cols pid)
      (paintState s3.mem (ShardReaders.writes tma r rows cols pid) val) hpc_a3
      (by simp [el, erasedLaunch, ShardReaders.actor, r.isLt, hpid]) rfl
      (fun p hacc => by
        have hsp : p.space = .global r.val := by
          rcases hacc with hr | hw
          · exact hr.1
          · obtain ⟨_, _, rfl⟩ := hw; rfl
        exact ⟨by simp [AccessibleAt, Accessible, el, erasedLaunch, hsp, ShardReaders.actor, Agent.rankOf],
          not_inFlight_of_pending_nil run3 rfl p⟩)
      (by rw [segment_run_eq, hval]; rfl)
  let s4 : Config Nat := { s3 with
    mem := paintState s3.mem (ShardReaders.writes tma r rows cols pid) val
    history := s3.history ++ [readerOcc tma rows cols pid r]
    pc := Function.update s3.pc (ShardReaders.actor r pid) none }
  have st_rd' : step el s3 (.agent (ShardReaders.actor r pid)) s4 := by
    simpa [s4, el, erasedLaunch, ShardReaders.segment, tileAction, readerOcc, Next.cursor] using st_rd
  have run4 := run_append run3 (run_one st_rd')
  let delIdx := s2b.history.length
  have hdel_at : s4.history[delIdx]? = some (.delivered (Shard.sender q) (Shard.packet q (rows * cols)) s2a.history.length) := by
    simp [s4, s3, delIdx]
  have hread_at : s4.history[delIdx + 1]? = some (readerOcc tma rows cols pid r) := by
    have hlen3 : s3.history.length = delIdx + 1 := by simp [s3, delIdx]
    simp [s4, ← hlen3]
  exact ⟨_, s4, delIdx, s2a.history.length, run4, hdel_at, hread_at,
    adjacent_delivery_reader_race r u hdel_at hread_at⟩

#axiomsClean erased_world_barrier_race
#print_trust_assumptions erased_world_barrier_race

/-- Negative 1 headline (`Trust assumptions: none`): deleting ONLY `T06:398` refutes signed `DRF`
on the whole-grid launch for every valid coordinate `u : Coordinate rows cols`. -/
theorem erased_not_drf {tma rows cols w init srcWords ownWords}
    (u : Coordinate rows cols)
    (valid : ValidInit rows cols init srcWords ownWords) (r : Fin 4) :
    ¬ DRF (erasedLaunch tma rows cols w) init := by
  intro hdrf
  obtain ⟨cs, f, _, _, run, _, _, hrace⟩ := erased_world_barrier_race (tma := tma) (w := w) u valid r
  exact hdrf cs f run hrace

#axiomsClean erased_not_drf
#print_trust_assumptions erased_not_drf

/-- Conversely, intact `WholeGrid.launch` forbids any history with adjacent peer K12 delivery and
destination K13/K14 reader segment. -/
theorem intact_excludes_erased_race {tma rows cols w init}
    (fresh : ∀ r : Fin 4, (init.cell (marker r)).readAs .nat = some 0)
    (r : Fin 4) (u : Coordinate rows cols) :
    let l := WholeGrid.launch tma rows cols w
    ¬ ∃ cs f delIdx start, Run l (l.initial init) cs f ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start) ∧
      f.history[delIdx + 1]? = some (readerOcc tma rows cols (owner tma u) r) := by
  dsimp only
  rintro ⟨cs, f, delIdx, start, run, hdel, hread⟩
  exact whole_grid_drf fresh cs f run (adjacent_delivery_reader_race r u hdel hread)

#axiomsClean intact_excludes_erased_race
#print_trust_assumptions intact_excludes_erased_race

/-! ## 3. Negative 2: Overlapping `owner` sets breaks `DRF` even with intact §5.9 barrier -/

/-- Overlapped write footprint for reader CTA `pid₂` on rank `r`: its normal `ShardReaders.writes`
augmented with `output r (offset u)` (which is already owned by `owner tma u`). -/
def overlapWrites (tma : Bool) (r : Fin 4) (rows cols : Nat)
    (u : Coordinate rows cols) (pid₂ : Nat) : Set Addr :=
  ShardReaders.writes tma r rows cols pid₂ ∪ {output r (offset u)}

/-- Overlapped reader segment for CTA `pid₂` on rank `r`: same read footprint and values as
`ShardReaders.segment`, with write footprint `overlapWrites` so both `owner tma u` and `pid₂`
write `output r (offset u)`. -/
def overlapSegment (tma : Bool) (r : Fin 4) (rows cols : Nat)
    (u : Coordinate rows cols) (pid₂ : Nat) : Segment :=
  tileAction ⟨r.val, [pid₂]⟩ (ShardReaders.reads r (rows * cols))
    (overlapWrites tma r rows cols u pid₂) (readerValues tma r rows cols pid₂)

theorem overlapSegment_sound (tma : Bool) (r : Fin 4) (rows cols : Nat)
    (u : Coordinate rows cols) (pid₂ : Nat) :
    (overlapSegment tma r rows cols u pid₂).FootprintSound := by
  apply tileAction_sound
  · rintro p (⟨_, _, rfl⟩ | rfl) <;> exact ViewName.visible_global _ _ _ _
  · intro _ _ agree; exact readerValues_congr agree

/-- Whole-grid launch identical to `WholeGrid.launch` (keeping the intact §5.9 world barrier and
B3(b) marker handoff) except that reader CTA `pid₂` on rank `r` uses `overlapSegment` whose write
footprint overlaps `owner tma u` at `output r (offset u)`. -/
def overlapLaunch (tma : Bool) (rows cols : Nat) (r : Fin 4)
    (u : Coordinate rows cols) (pid₂ : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun pc =>
      match a with
      | .cta ⟨rk, [pid]⟩ =>
        if h : rk < 4 then
          if pid < numReaders tma rows cols ∧ pc = (script tma rows cols a).length then
            if rk = r.val ∧ pid = pid₂ then
              overlapSegment tma r rows cols u pid₂
            else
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

def overlapOcc (tma : Bool) (rows cols : Nat) (r : Fin 4)
    (u : Coordinate rows cols) (pid₂ : Nat) : Occurrence :=
  .segment (ShardReaders.actor r pid₂) (ShardReaders.reads r (rows * cols))
    (overlapWrites tma r rows cols u pid₂)

private theorem run_pc_none_preserved {P} {l : Launch P} {s t : Config P} {cs : Schedule} {a : Agent}
    (run : Run l s cs t) (hnone : s.pc a = none) : t.pc a = none := by
  induction run with
  | nil _ => exact hnone
  | cons hs _ ih =>
    apply ih
    cases hs with
    | @segment b _ _ _ atPC _ _ _ _ =>
      by_cases hba : b = a
      · subst hba; rw [atPC] at hnone; cases hnone
      · exact (Function.update_of_ne (Ne.symm hba) _ _).trans hnone
    | @fire b _ _ _ _ _ atPC _ _ =>
      by_cases hba : b = a
      · subst hba; rw [atPC] at hnone; cases hnone
      · exact (Function.update_of_ne (Ne.symm hba) _ _).trans hnone
    | deliver _ _ _ _ _ _ _ => exact hnone

private theorem fireGroup_transfer_overlap {tma rows cols r u pid₂ w}
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup (WholeGrid.launch tma rows cols w) a s es final vs) :
    FireGroup (overlapLaunch tma rows cols r u pid₂ w) a s es final vs := by
  induction fg with
  | nil _ => exact .nil _
  | cons hacc hfree hord hfire _ ih =>
    refine .cons hacc hfree hord ?_ ih
    cases hfire with
    | load a p m => exact .load a p m
    | store a p m v => exact .store a p m v
    | update a p m next => exact .update a p m next
    | discardAdd a p old delta m hread => exact .discardAdd a p old delta m hread
    | initiate a t hlen => exact .initiate a t hlen
    | bump a b old hread => exact .bump a b old hread
    | wait a c cmp n m val hread hen => exact .wait a c cmp n m val hread hen
    | fence a m => exact .fence a m

private theorem step_transfer_overlap {tma rows cols r u pid₂ w} {s t : Config Nat} {c : Choice}
    (hs : step (WholeGrid.launch tma rows cols w) s c t)
    (hnotFin : t.pc (ShardReaders.actor r pid₂) ≠ none) :
    step (overlapLaunch tma rows cols r u pid₂ w) s c t := by
  let l₁ := WholeGrid.launch tma rows cols w
  let l₂ := overlapLaunch tma rows cols r u pid₂ w
  cases hs with
  | @segment b pc seg mem atPC code own hacc ran =>
    have hseg_eq : (l₂.program b).segment pc = (l₁.program b).segment pc := by
      cases b with
      | cta id =>
        rcases id with ⟨rk, pids⟩
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            dsimp only [l₁, l₂, WholeGrid.launch, overlapLaunch]
            split_ifs with h1 h2 h3
            · exfalso
              have hbeq : Agent.cta ⟨rk, [pid]⟩ = ShardReaders.actor r pid₂ := by
                rcases h3 with ⟨rfl, rfl⟩; rfl
              have hfin : (l₁.program (ShardReaders.actor r pid₂)).next pc s.mem = .finish := by
                have hlen := h2.2
                rw [hbeq] at hlen
                simp [l₁, WholeGrid.launch, hlen]
              apply hnotFin
              dsimp only
              rw [← hbeq, Function.update_self, hbeq, hfin]; rfl
            · rfl
            · rfl
            · rfl
          | cons _ _ => rfl
      | rank _ => rfl
      | group _ _ => rfl
      | thread _ _ _ => rfl
    exact step.segment (l := l₂) atPC (code.trans hseg_eq.symm) own hacc ran
  | @fire b x xs k final vs atPC own fg =>
    exact step.fire (l := l₂) atPC own (fireGroup_transfer_overlap fg)
  | @deliver pre o post b old hpend hcomp hread hnbi hfree hacc hord =>
    exact step.deliver (l := l₂) hpend hcomp hread hnbi hfree hacc hord

/-- Any run of `WholeGrid.launch` that has not yet finished `ShardReaders.actor r pid₂` transfers
verbatim to `overlapLaunch`, since the two launches differ ONLY at `(actor r pid₂, script.length)`. -/
private theorem run_transfer_overlap {tma rows cols r u pid₂ w} {s t : Config Nat} {cs : Schedule}
    (run : Run (WholeGrid.launch tma rows cols w) s cs t)
    (hnotFin : t.pc (ShardReaders.actor r pid₂) ≠ none) :
    Run (overlapLaunch tma rows cols r u pid₂ w) s cs t := by
  induction run with
  | nil _ => exact .nil _
  | cons hs rest ih =>
    have hmid : _ ≠ none := fun hnone => hnotFin (run_pc_none_preserved rest hnone)
    exact .cons (step_transfer_overlap hs hmid) (ih hnotFin)

private def olAgentEvents (a : Agent) (h : History) : List Event :=
  h.filterMap fun
    | .issued b x => if b = a then some x.event else none
    | _ => none

private theorem olFireHistory {P} {l : Launch P} {a : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a s es final vs) :
    final.history = s.history ++ es.map (Occurrence.issued a) := by
  induction fg with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih, List.append_assoc]

private theorem ol_agentEvents_prefix {tma rows cols r u pid₂ w init cs f}
    (run : Run (overlapLaunch tma rows cols r u pid₂ w)
      ((overlapLaunch tma rows cols r u pid₂ w).initial init) cs f)
    (a : Agent) :
    olAgentEvents a f.history <+: script tma rows cols a := by
  let l := overlapLaunch tma rows cols r u pid₂ w
  let sc := script tma rows cols a
  let P (s : Config Nat) : Prop :=
    match s.pc a with
    | none => olAgentEvents a s.history = sc
    | some (.ready pc) => pc ≤ sc.length ∧ olAgentEvents a s.history = sc.take pc
    | some (.waiting x xs k) =>
        ∃ pc e, sc[pc]? = some e ∧ x = ⟨a, e, .noValue⟩ ∧ xs = [] ∧
          (∀ vs, k vs = pc + 1) ∧ olAgentEvents a s.history = sc.take pc
  have hstep : ∀ {s t c}, P s → step l s c t → P t := by
    intro s t c hp hs
    cases hs with
    | @segment b pc seg mem atPC _ _ _ _ =>
      have hae : olAgentEvents a (s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)]) = olAgentEvents a s.history := by
        simp [olAgentEvents, List.filterMap_append]
      by_cases hba : b = a
      · subst hba
        dsimp only [P] at hp ⊢
        rw [atPC] at hp
        rw [Function.update_self, hae]
        dsimp only [l, overlapLaunch]
        cases he : (script tma rows cols b)[pc]? with
        | none =>
          have hge : (script tma rows cols b).length ≤ pc := List.getElem?_eq_none_iff.mp he
          have heq : pc = (script tma rows cols b).length := Nat.le_antisymm hp.1 hge
          simp only [Next.cursor]
          change olAgentEvents b s.history = script tma rows cols b
          rw [hp.2, heq, List.take_length]
        | some e =>
          dsimp only [Next.cursor]
          exact ⟨pc, e, he, rfl, rfl, fun _ => rfl, hp.2⟩
      · dsimp only [P] at hp ⊢
        rw [Function.update_of_ne (Ne.symm hba), hae]
        exact hp
    | @fire b x xs k final vs atPC _ fg =>
      by_cases hba : b = a
      · subst hba
        dsimp only [P] at hp ⊢
        rw [atPC] at hp
        obtain ⟨pc, e, he, rfl, rfl, hk, hseen⟩ := hp
        rw [Function.update_self, hk vs, olFireHistory fg]
        have hlt : pc < sc.length := (List.getElem?_eq_some_iff.mp he).1
        refine ⟨hlt, ?_⟩
        simp only [olAgentEvents, List.filterMap_append, List.map_cons, List.map_nil,
          List.filterMap_cons, ↓reduceIte, List.filterMap_nil]
        change olAgentEvents b s.history ++ [e] = sc.take (pc + 1)
        rw [hseen, List.take_add_one, he]; simp
      · dsimp only [P] at hp ⊢
        rw [Function.update_of_ne (Ne.symm hba), olFireHistory fg]
        have hae : olAgentEvents a (s.history ++ (x :: xs).map (Occurrence.issued b)) = olAgentEvents a s.history := by
          simp [olAgentEvents, List.filterMap_append, hba]
        rw [hae]; exact hp
    | deliver =>
      dsimp only [P] at hp ⊢
      simpa [olAgentEvents, List.filterMap_append] using hp
  have hinit : P (l.initial init) := by
    dsimp only [P, Launch.initial, l, overlapLaunch, olAgentEvents]
    simp only [List.filterMap_nil]
    cases ha : isActive tma rows cols a
    · exact (script_inactive tma rows cols a ha).symm
    · exact ⟨Nat.zero_le _, rfl⟩
  have go : ∀ {s t ys}, Run l s ys t → P s → P t := by
    intro s t ys hr hp
    induction hr with
    | nil _ => exact hp
    | cons hs _ ih => exact ih (hstep hp hs)
  have hf := go run hinit
  dsimp only [P] at hf
  cases hpc : f.pc a with
  | none => rw [hpc] at hf; rw [hf]
  | some cur =>
    rw [hpc] at hf
    cases cur with
    | ready pc => rw [hf.2]; exact List.take_prefix _ _
    | waiting _ _ _ => obtain ⟨_, _, _, _, _, _, seen⟩ := hf; rw [seen]; exact List.take_prefix _ _

private theorem ol_run_ownership {tma rows cols r u pid₂ w init cs f}
    (run : Run (overlapLaunch tma rows cols r u pid₂ w)
      ((overlapLaunch tma rows cols r u pid₂ w).initial init) cs f) :
    ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a := by
  let l := overlapLaunch tma rows cols r u pid₂ w
  let P (s : Config Nat) :=
    (∀ a x xs k, s.pc a = some (.waiting x xs k) → x.actor = a ∧ xs = []) ∧
    (∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a)
  have stepP {s z : Config Nat} {ch} (hp : P s) (one : step l s ch z) : P z := by
    cases one with
    | @segment a pc _ _ _ _ _ _ _ =>
      refine ⟨fun b x xs k hpc => ?_, fun o ho b hprog => ?_⟩
      · by_cases eq : b = a
        · subst eq; simp only [Function.update_self, l, overlapLaunch] at hpc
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
      · rw [olFireHistory grp] at ho
        rcases List.mem_append.mp ho with ho | ho
        · exact hp.2 o ho b hprog
        · simp only [List.map_cons, List.map_nil, List.mem_singleton] at ho
          subst ho; exact hact.trans (Option.some.inj hprog)
    | deliver =>
      refine ⟨hp.1, fun o ho b hprog => ?_⟩
      rcases List.mem_append.mp ho with ho | ho
      · exact hp.2 o ho b hprog
      · simp only [List.mem_singleton] at ho; subst ho; cases hprog
  have go {s z : Config Nat} {ys} (hr : Run l s ys z) (hp : P s) : P z := by
    induction hr with
    | nil => exact hp
    | cons one _ ih => exact ih (stepP hp one)
  exact (go run ⟨(fun a _ _ _ h => by simp only [Launch.initial, overlapLaunch] at h; split_ifs at h <;> cases h),
    (fun _ h => by simp [Launch.initial] at h)⟩).2

private theorem ol_closed_active (tma : Bool) (rows cols : Nat) (r : Fin 4)
    (u : Coordinate rows cols) (pid₂ : Nat) (w : CellWrites) :
    (overlapLaunch tma rows cols r u pid₂ w).Closed (fun a _ => isActive tma rows cols a = Bool.true) := by
  refine ⟨fun a pc h => ?_, fun _ _ _ _ _ _ act _ _ => act⟩
  simp only [overlapLaunch] at h
  cases ha : isActive tma rows cols a
  · simp [ha] at h
  · exact ha

private theorem ol_emits_within_mem {tma rows cols r u pid₂ w x}
    (hx : (overlapLaunch tma rows cols r u pid₂ w).EmitsWithin (fun a _ => isActive tma rows cols a = Bool.true) x) :
    isActive tma rows cols x.actor = Bool.true ∧ x.event ∈ script tma rows cols x.actor := by
  obtain ⟨a, pc, σ, h, t, k, act, nx, hmem⟩ := hx
  simp only [overlapLaunch] at nx
  cases he : (script tma rows cols a)[pc]? with
  | none => simp [he] at nx
  | some e =>
    simp only [he, Next.emitGroup.injEq] at nx
    obtain ⟨rfl, rfl, _⟩ := nx
    rw [List.mem_singleton] at hmem; subst hmem
    exact ⟨act, List.mem_of_getElem? he⟩

private theorem ol_rosters {tma rows cols r u pid₂ w init cs f}
    (run : Run (overlapLaunch tma rows cols r u pid₂ w)
      ((overlapLaunch tma rows cols r u pid₂ w).initial init) cs f) :
    RosterDiscipline (overlapLaunch tma rows cols r u pid₂ w) f.trace := by
  let l := overlapLaunch tma rows cols r u pid₂ w
  have event_cases {x : Emission}
      (hx : l.EmitsWithin (fun a _ => isActive tma rows cols a = Bool.true) x)
      (nx : ∀ q : Fin 4, x.actor ≠ proxy tma rows cols q.val) :
      (∃ q : Fin 4, x.event = .initiate (Shard.packet q (rows * cols))) ∨
      (∃ q : Fin 4, x.event = (book tma rows cols q).acquire) := by
    obtain ⟨act, hmem⟩ := ol_emits_within_mem hx
    rcases active_cases act with ⟨q, hq⟩ | ⟨q, pid, hpos, hlt, hq⟩ | ⟨q, hq⟩
    · rw [hq] at hmem
      by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn q] at hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with h | h
        · exact Or.inl ⟨q, h⟩
        · exact Or.inr ⟨q, h⟩
      · rw [script_sender_zero tma rows cols (by omega) q, List.mem_singleton] at hmem
        exact Or.inl ⟨q, hmem⟩
    · rw [hq, script_reader_pos tma rows cols q hpos hlt, List.mem_singleton] at hmem
      exact Or.inr ⟨q, hmem⟩
    · exact (nx q hq).elim
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases px : ∃ q : Fin 4, x = proxy tma rows cols q.val
  · obtain ⟨q, rfl⟩ := px
    have hown := ol_run_ownership run
    have hnodel : ∀ a t st, Occurrence.delivered a t st ∈ f.history → a ≠ proxy tma rows cols q.val := by
      intro a t st hmem eq; subst eq
      have ht : (proxy tma rows cols q.val, Event.complete t) ∈ f.trace :=
        List.mem_filterMap.mpr ⟨_, hmem, rfl⟩
      rcases Run.sources_within (ol_closed_active tma rows cols r u pid₂ w) run _ ht with
        ⟨x, hx, heq⟩ | ⟨x, t', hx, hinit, heq⟩
      · obtain ⟨hact_eq, hev⟩ := Prod.mk.inj heq
        obtain ⟨_, hmem'⟩ := ol_emits_within_mem hx
        rw [← hact_eq, script_proxy] at hmem'
        simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem'
        rcases hmem' with h | h | h | h | h | h | h <;> rw [← hev] at h <;> cases h
      · obtain ⟨hact_eq, _⟩ := Prod.mk.inj heq
        obtain ⟨_, hmem'⟩ := ol_emits_within_mem hx
        rw [← hact_eq, script_proxy] at hmem'
        simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem'
        rcases hmem' with h | h | h | h | h | h | h <;> rw [hinit] at h <;> cases h
    have hfilt : f.trace.filter (fun y => decide (y.1 = proxy tma rows cols q.val)) =
        (olAgentEvents (proxy tma rows cols q.val) f.history).map (proxy tma rows cols q.val, ·) := by
      have go : ∀ h : History,
          (∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a) →
          (∀ a t st, Occurrence.delivered a t st ∈ h → a ≠ proxy tma rows cols q.val) →
          (h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = proxy tma rows cols q.val)) =
            (olAgentEvents (proxy tma rows cols q.val) h).map (proxy tma rows cols q.val, ·) := by
        intro h
        induction h with
        | nil => intros; rfl
        | cons o rest ih =>
          intro own del
          have ih' := ih (fun o' ho => own o' (.tail _ ho)) (fun a t st ho => del a t st (.tail _ ho))
          cases o with
          | segment => simpa [olAgentEvents, Occurrence.event?] using ih'
          | issued b y =>
            have hy : y.actor = b := own _ (.head _) b rfl
            subst hy
            by_cases hb : y.actor = proxy tma rows cols q.val
            · simp [olAgentEvents, Occurrence.event?, hb]; exact ih'
            · simpa [olAgentEvents, Occurrence.event?, hb] using ih'
          | delivered a t st =>
            simpa [olAgentEvents, Occurrence.event?, del a t st (.head _)] using ih'
      exact go f.history hown hnodel
    rw [hfilt]
    have hpre : olAgentEvents (proxy tma rows cols q.val) f.history <+:
        (ranks.map waitFor ++ [arrive, waitAll]) ++ [(book tma rows cols q).release] := by
      have h := ol_agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    refine RosterDiscipline.of_prefix ?_ (hpre.map _)
    rw [List.map_append]
    have hplan : RosterDiscipline l ((ranks.map waitFor ++ [arrive, waitAll]).map (proxy tma rows cols q.val, ·)) := by
      have hmem : proxy tma rows cols q.val ∈ ranks.map (proxy tma rows cols) := by fin_cases q <;> simp [ranks]
      have hrost : l.roster (.rendezvous 1) = some (ranks.map (proxy tma rows cols)) := by simp [l, overlapLaunch]
      have hnodup : (ranks.map (proxy tma rows cols)).Nodup := by simp [ranks, proxy]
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
    exact hplan.append_quiet fun y hy => by
      simp only [List.map_cons, List.map_nil, List.mem_singleton] at hy
      subst hy
      exact ⟨fun b hb => by
        simp only [book, CurrentStreamOrder.Bookkeeping.release, Event.bump?, Option.some.injEq] at hb
        subst hb; simp [Counter.IsBarrier],
        fun _ _ _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.release] at h⟩
  · refine RosterDiscipline.of_quiet fun y hy => ?_
    obtain ⟨hy, hx⟩ := List.mem_filter.mp hy
    have hx : y.1 = x := of_decide_eq_true hx
    have np : ∀ q : Fin 4, y.1 ≠ proxy tma rows cols q.val := fun q e => px ⟨q, hx.symm.trans e⟩
    rcases Run.sources_within (ol_closed_active tma rows cols r u pid₂ w) run y hy with
      ⟨z, hz, rfl⟩ | ⟨z, t, hz, hinit, rfl⟩
    · rcases event_cases hz np with ⟨q, he⟩ | ⟨q, he⟩
      · rw [he]; exact ⟨fun _ h => by simp [Event.bump?] at h, fun _ _ _ _ h => by cases h⟩
      · rw [he]
        exact ⟨fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at h,
          fun c cmp n m h => by
            simp only [book, CurrentStreamOrder.Bookkeeping.acquire, Event.wait.injEq] at h
            obtain ⟨rfl, -⟩ := h; simp [Counter.IsBarrier]⟩
    · rcases event_cases hz np with ⟨q, he⟩ | ⟨q, he⟩
      · rw [he, Event.initiate.injEq] at hinit; subst hinit
        refine ⟨fun b hb => ?_, fun _ _ _ _ h => by cases h⟩
        simp only [Event.bump?, packet_completion, Option.some.injEq] at hb
        subst hb; simp [Shard.finished, Counter.IsBarrier]
      · rw [he] at hinit; simp [book, CurrentStreamOrder.Bookkeeping.acquire] at hinit

/-- Negative 2 soundness (`Trust assumptions: none`): `overlapLaunch` satisfies `SoundLaunch`
(every segment including `overlapSegment` is `FootprintSound`, ownership holds, and rendezvous
roster discipline holds identically to `WholeGrid.launch`). -/
theorem overlap_sound (tma : Bool) (rows cols : Nat) (r : Fin 4)
    (u : Coordinate rows cols) (pid₂ : Nat) (w : CellWrites) :
    SoundLaunch (overlapLaunch tma rows cols r u pid₂ w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := by
    intro a pc
    simp only [overlapLaunch]
    cases a with
    | cta c =>
      rcases c with ⟨rk, pids⟩
      cases pids with
      | nil => exact Tests.FetchAddObservation.emptySound _
      | cons pid rest =>
        cases rest with
        | nil =>
          dsimp only
          split_ifs with h1 h2 h3
          · exact overlapSegment_sound tma r rows cols u pid₂
          · exact ShardReaders.footprint tma ⟨rk, h1⟩ rows cols pid
          · exact Tests.FetchAddObservation.emptySound _
          · exact Tests.FetchAddObservation.emptySound _
        | cons _ _ => exact Tests.FetchAddObservation.emptySound _
    | rank _ => exact Tests.FetchAddObservation.emptySound _
    | group _ _ => exact Tests.FetchAddObservation.emptySound _
    | thread _ _ _ => exact Tests.FetchAddObservation.emptySound _
  pidLength := by
    intro a c hstart hca
    simp only [overlapLaunch] at hstart
    cases ha : isActive tma rows cols a
    · simp [ha] at hstart
    · rcases active_cases ha with ⟨q, rfl⟩ | ⟨q, pid, _, _, rfl⟩ | ⟨q, rfl⟩ <;>
        cases hca <;> rfl
  groups := by
    intro a pc s h t k hnext
    simp only [overlapLaunch] at hnext
    cases he : (script tma rows cols a)[pc]? with
    | none => simp [he] at hnext
    | some e =>
      simp only [he, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      exact ⟨Or.inl rfl, by simpa using Tests.FetchAddObservation.own a⟩
  nestedPath := by
    intro s cs f run x hx y hy a px py
    rw [ol_run_ownership run x hx a px, ol_run_ownership run y hy a py]
    exact Or.inl (Tests.FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s cs f run x hx y hy c g t ox oy a b px py
    exact (ol_run_ownership run x hx a px).symm.trans (ox.trans (oy.symm.trans (ol_run_ownership run y hy b py)))
  rosters := fun _ _ _ run => ol_rosters run

#axiomsClean overlap_sound
#print_trust_assumptions overlap_sound

/-- Negative 2: Keeping the intact §5.9 world barrier and B3(b) stream marker handoff, giving two
distinct active reader CTAs (`pid₁ = owner tma u` and `pid₂ < numReaders tma rows cols`, `pid₂ ≠ pid₁`)
overlapping write footprints at `output r (offset u)` admits a concrete reachable post-barrier
`DataRace` on `output r (offset u)`. -/
theorem overlap_owner_race {tma rows cols w init srcWords ownWords}
    (r : Fin 4) (u : Coordinate rows cols) (pid₂ : Nat)
    (hpid₂ : pid₂ < numReaders tma rows cols) (hne : pid₂ ≠ owner tma u)
    (valid : ValidInit rows cols init srcWords ownWords) :
    let ol := overlapLaunch tma rows cols r u pid₂ w
    ∃ cs f idx,
      Run ol (ol.initial init) cs f ∧
      f.history[idx]? = some (readerOcc tma rows cols (owner tma u) r) ∧
      f.history[idx + 1]? = some (overlapOcc tma rows cols r u pid₂) ∧
      DataRace ol f.history := by
  let pid₁ := owner tma u
  have hpid₁ : pid₁ < numReaders tma rows cols := owner_lt_numReaders tma u
  have hne₁₂ : pid₁ ≠ pid₂ := hne.symm
  have hact_ne : ShardReaders.actor r pid₁ ≠ ShardReaders.actor r pid₂ :=
    fun eq => hne₁₂ (actor_inj eq).2
  let l := WholeGrid.launch tma rows cols w
  let ol := overlapLaunch tma rows cols r u pid₂ w
  -- Step 0: Reach post-barrier state `s4` via `WholeGrid.phase_four_ready` and transfer to `ol`
  obtain ⟨ys, s4, hrun4_l, hpend4, hmark4, hsrc4, hown4, hrpc4, _⟩ :=
    phase_four_ready (tma := tma) (w := w) valid
  have hrun4 : Run ol (ol.initial init) ys s4 := by
    have hnotFin : s4.pc (ShardReaders.actor r pid₂) ≠ none := by
      rw [hrpc4 r pid₂ hpid₂]; simp
    exact run_transfer_overlap hrun4_l hnotFin
  -- Helper: advance any reader CTA `pid < numReaders` from its post-barrier pre-acquire pc to ready at `script.length`
  have advance_acquire : ∀ (pid : Nat) (hpid : pid < numReaders tma rows cols)
      (cs_in : Schedule) (s : Config Nat),
      Run ol (ol.initial init) cs_in s →
      s.pending = [] →
      (s.mem.cell (marker r)).readAs .nat = some 1 →
      s.pc (ShardReaders.actor r pid) = some (.ready (if pid = 0 then 1 else 0)) →
      ∃ ys_a t, Run ol s ys_a t ∧
        t.mem = s.mem ∧ t.pending = [] ∧
        t.pc = Function.update s.pc (ShardReaders.actor r pid)
          (some (.ready (script tma rows cols (ShardReaders.actor r pid)).length)) := by
    intro pid hpid cs_in s hrun_s hp_s hm_s hpc_s
    let pc₀ := if pid = 0 then 1 else 0
    have hlen : (script tma rows cols (ShardReaders.actor r pid)).length = pc₀ + 1 := by
      rw [reader_script_len tma rows cols r hpid]; by_cases hz : pid = 0 <;> simp [pc₀, hz]
    have hne_len : pc₀ ≠ (script tma rows cols (ShardReaders.actor r pid)).length := by omega
    have hidle : (ol.program (ShardReaders.actor r pid)).segment pc₀ = idle (ShardReaders.actor r pid) := by
      change (if h : r.val < 4 then
        if pid < numReaders tma rows cols ∧ pc₀ = (script tma rows cols (ShardReaders.actor r pid)).length then _ else _ else _) = _
      rw [dif_pos r.isLt, if_neg (fun hm => hne_len hm.2)]
    have st0 : step ol s (.agent (ShardReaders.actor r pid)) _ :=
      .segment hpc_s hidle.symm rfl (by simp [idle]) rfl
    let sa : Config Nat := { s with
      history := s.history ++ [.segment (ShardReaders.actor r pid) ∅ ∅]
      pc := Function.update s.pc (ShardReaders.actor r pid)
        (some (.waiting (acquire tma rows cols r pid) [] (fun _ => pc₀ + 1))) }
    have st0' : step ol s (.agent (ShardReaders.actor r pid)) sa := by
      simpa [sa, ol, overlapLaunch, reader_acquire_at tma rows cols r hpid, pc₀, acquire, idle, Next.cursor] using st0
    have hrun_sa := run_append hrun_s (run_one st0')
    have st1 : step ol sa (.agent (ShardReaders.actor r pid)) _ :=
      .fire (by simp [sa, acquire, book, CurrentStreamOrder.Bookkeeping.acquire]; rfl) (owns_single rfl) (.cons
        (fun _ _ _ h => by
          simp [Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
        (fun _ _ _ _ => not_inFlight_of_pending_nil hrun_sa hp_s _)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (change o ∈ s.pending at ho; rw [hp_s] at ho; cases ho))
        (Fire.wait (ShardReaders.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 hm_s (Nat.le_refl 1)) (.nil _))
    let sb : Config Nat := { sa with
      history := sa.history ++ [.issued (ShardReaders.actor r pid) (acquire tma rows cols r pid)]
      pc := Function.update sa.pc (ShardReaders.actor r pid) (some (.ready (pc₀ + 1))) }
    refine ⟨_, sb, .cons st0' (.cons st1 (.nil _)), rfl, hp_s, ?_⟩
    rw [hlen]
    funext b
    by_cases hb : b = ShardReaders.actor r pid
    · subst hb; simp [sb, sa]
    · simp [sb, sa, Function.update_of_ne hb]
  -- Step 1: `actor r pid₁` acquires
  obtain ⟨ys5, s5, hrun45, hmem5, hpend5, hpc5⟩ :=
    advance_acquire pid₁ hpid₁ ys s4 hrun4 hpend4 (hmark4 r) (hrpc4 r pid₁ hpid₁)
  have hrun5 := run_append hrun4 hrun45
  -- Step 2: `actor r pid₂` acquires
  have hpc5_2 : s5.pc (ShardReaders.actor r pid₂) = some (.ready (if pid₂ = 0 then 1 else 0)) := by
    rw [hpc5, Function.update_of_ne hact_ne.symm]; exact hrpc4 r pid₂ hpid₂
  obtain ⟨ys6, s6, hrun56, hmem6, hpend6, hpc6⟩ :=
    advance_acquire pid₂ hpid₂ _ s5 hrun5 hpend5 (hmem5 ▸ hmark4 r) hpc5_2
  have hrun6 := run_append hrun5 hrun56
  have hmem6_eq : s6.mem = s4.mem := hmem6.trans hmem5
  -- Step 3: `actor r pid₁` executes `ShardReaders.segment` at `idx = s6.history.length`
  obtain ⟨val₁, hval₁, _⟩ := readerValues_of_slices hpid₁ r s6.mem srcWords ownWords
    (hmem6_eq ▸ hsrc4 r) (hmem6_eq ▸ hown4 r)
  have hpc6_1 : s6.pc (ShardReaders.actor r pid₁) =
      some (.ready (script tma rows cols (ShardReaders.actor r pid₁)).length) := by
    rw [hpc6, Function.update_of_ne hact_ne, hpc5, Function.update_self]
  have hseg1 : (ol.program (ShardReaders.actor r pid₁)).segment
      (script tma rows cols (ShardReaders.actor r pid₁)).length =
      ShardReaders.segment tma r rows cols pid₁ := by
    simp [ol, overlapLaunch, ShardReaders.actor, r.isLt, hpid₁, hne₁₂]
  have st_rd1 : step ol s6 (.agent (ShardReaders.actor r pid₁)) _ :=
    @step.segment _ ol s6 (ShardReaders.actor r pid₁) _ (ShardReaders.segment tma r rows cols pid₁)
      (paintState s6.mem (ShardReaders.writes tma r rows cols pid₁) val₁) hpc6_1 hseg1.symm rfl
      (fun p hacc => by
        have hsp : p.space = .global r.val := by
          rcases hacc with hr | hw
          · exact hr.1
          · obtain ⟨_, _, rfl⟩ := hw; rfl
        exact ⟨by simp [AccessibleAt, Accessible, ol, overlapLaunch, hsp, ShardReaders.actor, Agent.rankOf],
          not_inFlight_of_pending_nil hrun6 hpend6 p⟩)
      (by rw [segment_run_eq, hval₁]; rfl)
  let s7 : Config Nat := { s6 with
    mem := paintState s6.mem (ShardReaders.writes tma r rows cols pid₁) val₁
    history := s6.history ++ [readerOcc tma rows cols pid₁ r]
    pc := Function.update s6.pc (ShardReaders.actor r pid₁) none }
  have st_rd1' : step ol s6 (.agent (ShardReaders.actor r pid₁)) s7 := by
    simpa [s7, ol, overlapLaunch, ShardReaders.segment, tileAction, readerOcc, Next.cursor] using st_rd1
  have hrun7 := run_append hrun6 (run_one st_rd1')
  -- `s7.mem` preserves `p2p` slices because `ShardReaders.writes` only touches `"output"`
  have hsrc7 : ∀ j : Fin (rows * cols),
      readBF16 (s7.mem.cell (Shard.dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j) := by
    intro j
    have hnot : Shard.dest (peer r) (rows * cols) j ∉ ShardReaders.writes tma r rows cols pid₁ := by
      rintro ⟨_, _, eq⟩
      exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)
    change readBF16 ((paintState s6.mem _ val₁).cell _) = _
    simp [paintState, hnot, hmem6_eq, hsrc4 r j]
  have hown7 : ∀ j : Fin (rows * cols),
      readBF16 (s7.mem.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j) := by
    intro j
    have hnot : slot r (node r) (rows * cols) j ∉ ShardReaders.writes tma r rows cols pid₁ := by
      rintro ⟨_, _, eq⟩
      exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)
    change readBF16 ((paintState s6.mem _ val₁).cell _) = _
    simp [paintState, hnot, hmem6_eq, hown4 r j]
  -- Step 4: `actor r pid₂` executes `overlapSegment` IMMEDIATELY at `idx + 1`!
  obtain ⟨val₂, hval₂, _⟩ := readerValues_of_slices hpid₂ r s7.mem srcWords ownWords hsrc7 hown7
  have hpc7_2 : s7.pc (ShardReaders.actor r pid₂) =
      some (.ready (script tma rows cols (ShardReaders.actor r pid₂)).length) := by
    simp [s7, Function.update_of_ne hact_ne.symm, hpc6]
  have hseg2 : (ol.program (ShardReaders.actor r pid₂)).segment
      (script tma rows cols (ShardReaders.actor r pid₂)).length =
      overlapSegment tma r rows cols u pid₂ := by
    simp [ol, overlapLaunch, ShardReaders.actor, r.isLt, hpid₂]
  have st_rd2 : step ol s7 (.agent (ShardReaders.actor r pid₂)) _ :=
    @step.segment _ ol s7 (ShardReaders.actor r pid₂) _ (overlapSegment tma r rows cols u pid₂)
      (paintState s7.mem (overlapWrites tma r rows cols u pid₂) val₂) hpc7_2 hseg2.symm rfl
      (fun p hacc => by
        have hsp : p.space = .global r.val := by
          rcases hacc with hr | hw
          · exact hr.1
          · rcases hw with ⟨_, _, rfl⟩ | rfl <;> rfl
        exact ⟨by simp [AccessibleAt, Accessible, ol, overlapLaunch, hsp, ShardReaders.actor, Agent.rankOf],
          not_inFlight_of_pending_nil hrun7 hpend6 p⟩)
      (by
        change (readerValues tma r rows cols pid₂ s7.mem).map _ = _
        rw [hval₂]; rfl)
  let s8 : Config Nat := { s7 with
    mem := paintState s7.mem (overlapWrites tma r rows cols u pid₂) val₂
    history := s7.history ++ [overlapOcc tma rows cols r u pid₂]
    pc := Function.update s7.pc (ShardReaders.actor r pid₂) none }
  have st_rd2' : step ol s7 (.agent (ShardReaders.actor r pid₂)) s8 := by
    simpa [s8, ol, overlapLaunch, overlapSegment, tileAction, overlapOcc, Next.cursor] using st_rd2
  have hrun8 := run_append hrun7 (run_one st_rd2')
  let idx := s6.history.length
  have h1_at : s8.history[idx]? = some (readerOcc tma rows cols pid₁ r) := by
    simp [s8, s7, idx]
  have h2_at : s8.history[idx + 1]? = some (overlapOcc tma rows cols r u pid₂) := by
    have hlen7 : s7.history.length = idx + 1 := by simp [s7, idx]
    simp [s8, ← hlen7]
  refine ⟨_, s8, idx, hrun8, h1_at, h2_at, ?_⟩
  exact adjacent_overlap_segment_race r u hne₁₂ h1_at h2_at
    ⟨u, rfl, rfl⟩ (Or.inr rfl)

#axiomsClean overlap_owner_race
#print_trust_assumptions overlap_owner_race

/-- Negative 2 headline (`Trust assumptions: none`): overlapping `owner` write sets at
`output r (offset u)` refutes signed `DRF` even when the §5.9 world barrier and B3(b) stream marker
handoff remain completely intact. -/
theorem overlap_owner_not_drf {tma rows cols w init srcWords ownWords}
    (r : Fin 4) (u : Coordinate rows cols) (pid₂ : Nat)
    (hpid₂ : pid₂ < numReaders tma rows cols) (hne : pid₂ ≠ owner tma u)
    (valid : ValidInit rows cols init srcWords ownWords) :
    ¬ DRF (overlapLaunch tma rows cols r u pid₂ w) init := by
  intro hdrf
  obtain ⟨cs, f, _, run, _, _, hrace⟩ := overlap_owner_race r u pid₂ hpid₂ hne valid
  exact hdrf cs f run hrace

#axiomsClean overlap_owner_not_drf
#print_trust_assumptions overlap_owner_not_drf

end
end VeriTile.Bench.T06.WholeGridNegative

#stmtSurfaceSubset VeriTile.Bench.T06.WholeGridNegative.erased_not_drf ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.WholeGrid.ValidInit,
   VeriTile.Bench.T06.WholeGridNegative.erasedLaunch, VeriTile.Dist.CellWrites, VeriTile.Dist.DRF,
   VeriTile.Dist.DistState, VeriTile.Tests.T05Pilot.Coordinate]

#stmtSurfaceSubset VeriTile.Bench.T06.WholeGridNegative.overlap_owner_not_drf ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.ShardReaders.owner,
   VeriTile.Bench.T06.WholeGrid.ValidInit, VeriTile.Bench.T06.WholeGrid.numReaders,
   VeriTile.Bench.T06.WholeGridNegative.overlapLaunch, VeriTile.Dist.CellWrites, VeriTile.Dist.DRF,
   VeriTile.Dist.DistState, VeriTile.Tests.T05Pilot.Coordinate]
