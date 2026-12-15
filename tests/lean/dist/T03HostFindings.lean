import bench.dist.tutorials.T03.Proofs.HostFindings
import tests.lean.dist.T03Overlap
import tests.lean.dist.Tutorial03K3Grid
import tests.lean.dist.Tutorial03K4Grid
import tests.lean.dist.FetchAddObservation

/-! # Tutorial 03 (`K3` / `K4`) — Public Client for Findings N1 and N5 (Step 3 of #1709 / DL-60)

Zero-`open private` client exercising the two counterexample / finding families proved in
`bench/dist/tutorials/T03/Proofs/HostFindings.lean`:

- **N1** (`T03:277` `(1,)` host signal buffer is out of bounds for `WORLD_SIZE` words):
  1. Source connection: verbatim `SourceCases` bodies emit OOB events against hand-bound `hostSignalAllocWords = 1` (`WORLD_SIZE = 2` and `4`; classed 1b overall);
  2. Class 1b `WORLD_SIZE = 2` concrete completing run witness on `RoundOrder.Grid.launch`
     (both K3 `1 × 2` and K4 `2 × 1`) + positive contrast under `(2,)` allocation;
  3. Class 1b signed 4-rank `K3Grid.k3Launch` and `K4Grid.k4Launch` (all `1 ≤ src < 4` accesses
     and K4 relay accesses fail `checkedSignalEvent 1` and pass `checkedSignalEvent 4`, paired
     with `k3_completes` and `k4_completes` for non-vacuity).
- **N5** (`WORLD_SIZE > threads`, under-threaded waiting CTA):
  1. Source connection: verbatim `SourceCases` off-roster sends & skipped waits at scaled-down `WORLD_SIZE = 3, threads = 2` (classed 1b overall)
     paired with `#1643`'s `T03Overlap.off_roster` at `129/128` (K3) and `1025/1024` (K4);
  2. **N5a** (Class 1b, `rounds = 1`, `WORLD_SIZE = 3, threads = 2`): concrete non-vacuous run on
     `RoundOrder.Grid.launch` (both K3 and K4) where PE 0's kernel retires with stale sentinel
     `-1 ≠ 42` for PE 2's slice (`¬ RoundOrder.Grid.Result 1 x f`);
  3. **N5b** (Class 1b, `rounds = 3`, double-buffered `flag0`/`flag1`, `WORLD_SIZE = 3, threads = 2`):
     concrete reachable configuration where PE 0 laps PE 2 and overwrites `word 0 p02` (`flag0[0]`)
     with `14` while PE 2's Call 0 waiting lane 0 is parked at `EQ 12`, proving permanent
     stuckness and `¬ CanCompleteFromEveryPrefix`;
  4. **N5c** (Positive contrast, `threads = 3 ≥ WORLD_SIZE`, `rounds = 2`): restores
     `ImplementsAll`, `CanCompleteFromEveryPrefix`, `Completes`, and PE 0 polling PE 2 on
     every complete run. -/

namespace VeriTile.Tests.T03HostFindings
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonExt
open VeriTile.Bench.T03 VeriTile.Bench.T03.RoundOrder VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Bench.T03.HostFindings
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

private abbrev k34Writer : CellWrites := VeriTile.Bench.T02.RouteB.Example.writer

/-- Concrete 2-byte-per-rank fixture for `RoundOrder.Grid.launch` with `n * l` ranks:
- each rank's own slice in `buf0` / `buf1` holds byte `42` at offset `rank * 2 + i`;
- every remote slice starts at stale sentinel `-1` (`≠ 42`);
- `flag0` starts at `0`, `flag1` starts at `11` (fresh for `rounds ≤ 3`, since counts are `12, 13, 14`);
- all control markers (`hostWord`, `perCta.entry`, `perCta.exit`) start at `0`. -/
def gridFixture (n l : Nat) : DistState where
  numRanks := n * l
  context := (DistState.single default).context
  cell a :=
    if a.region.name = "buf0" ∨ a.region.name = "buf1" then
      if a.space = .global (a.offset / 2) then
        byteCell ⟨42, by decide⟩
      else
        .of .int (-1)
    else if a.region.name = "flag1" then
      .of .nat 11
    else
      .of .nat 0

/-- Concrete source tensor where every rank owns byte `42` on every bank and offset. -/
def constSource (n l : Nat) : Source n l 2 :=
  fun _ _ _ => ⟨42, by decide⟩

theorem gridFixture_markers (n l rounds : Nat) :
    MarkerZero (n := n) (l := l) rounds (gridFixture n l) := by
  intro m
  cases m <;> rfl

theorem gridFixture_fresh (n l rounds : Nat) (hsmall : rounds ≤ 3) :
    Fresh (n := n) (l := l) rounds (gridFixture n l) := by
  intro q p
  have hlt : q.val < 3 := lt_of_lt_of_le q.isLt hsmall
  have hcases : q.val = 0 ∨ q.val = 1 ∨ q.val = 2 := by omega
  rcases hcases with hq | hq | hq
  · refine ⟨0, ?_, by simp [count, hq]⟩
    have hc : (gridFixture n l).cell (word q p) = .of .nat 0 := by
      simp [gridFixture, word, bankName, count, hq]
    rw [hc]; rfl
  · refine ⟨11, ?_, by simp [count, hq]⟩
    have hc : (gridFixture n l).cell (word q p) = .of .nat 11 := by
      simp [gridFixture, word, bankName, count, hq]
    rw [hc]; rfl
  · refine ⟨0, ?_, by simp [count, hq]⟩
    have hc : (gridFixture n l).cell (word q p) = .of .nat 0 := by
      simp [gridFixture, word, bankName, count, hq]
    rw [hc]; rfl

theorem gridFixture_sources (n l rounds : Nat) :
    Sources rounds (constSource n l) (gridFixture n l) := by
  intro q s i
  have hdiv : (rank s * 2 + i.val) / 2 = rank s := by omega
  by_cases h : (11 + q.val) % 2 = 0
  · simp [gridFixture, addr, bankName, constSource, h, hdiv]
  · simp [gridFixture, addr, bankName, constSource, h, hdiv]

/-! ## 1. N1 — K3/K4 host `(1,)` signal buffer (`T03:277`) is out of bounds -/

/-- **N1 client (style of `k15_host_n_word_allocation_oob`)**:
under the pinned T03 host's `(1,)` signal buffer (`hostSignalAllocWords = 1`, `T03:277`):
1. Source connection (1b overall, hand-bound `hostSignalAllocWords = 1`): verbatim `SourceCases` K3 and K4 bodies emit OOB accesses at `WORLD_SIZE = 2`
   (exact boundary offset `1` → `"pointer view: access outside allocation"`) and `WORLD_SIZE = 4`
   (offset `2` → `"pointer view: pointer outside allocation"`, including K4's relay CTA), all
   accepted under the repaired `(WORLD_SIZE,)` allocation;
2. Class 1b (`WORLD_SIZE = 2`): for both K3 (`1 × 2`) and K4 (`2 × 1`) on `RoundOrder.Grid.launch`,
   there exists a race-free completing run whose history contains both a sender put-signal and a
   waiting-lane poll at offset `1 = hostSignalAllocWords` failing `checkedSignalEvent 1` with
   `"pointer view: access outside allocation"` and passing `checkedSignalEvent 2`;
3. Class 1b (signed 4-rank `K3Grid.k3Launch` and `K4Grid.k4Launch`): concrete completing runs
   exist (`k3_completes`, `k4_completes`), and on EVERY complete run all `1 ≤ src < 4` accesses
   (plus K4's relay accesses at `otherNode r ≥ 2`) fail `checkedSignalEvent 1` and pass
   `checkedSignalEvent 4`. -/
theorem t03_n1_host_1word_allocation_oob :
    -- 1. Source connection: verbatim SourceCases OOB against hand-bound 1-word alloc (K3 + K4, WORLD_SIZE = 2 and 4)
    ((∀ k4 : Bool,
        (∃ evs,
          sourceCtaEvents k4 2 2 (if k4 then 1024 else 128) 1 0 = some evs ∧
          checkedSourceAt hostSignalAllocWords evs 0 =
            some (.error "pointer view: access outside allocation") ∧
          (checkedSourceAt 2 evs 0).map Except.isOk = some Bool.true) ∧
        (∃ evs,
          sourceLaneEvents k4 2 2 (if k4 then 1024 else 128) 0 1 = some evs ∧
          checkedSourceAt hostSignalAllocWords evs 1 =
            some (.error "pointer view: access outside allocation") ∧
          (checkedSourceAt 2 evs 1).map Except.isOk = some Bool.true)) ∧
      (∀ k4 : Bool,
        (∃ evs,
          sourceCtaEvents k4 2 4 (if k4 then 1024 else 128) 2 0 = some evs ∧
          checkedSourceAt hostSignalAllocWords evs 0 =
            some (.error "pointer view: pointer outside allocation") ∧
          (checkedSourceAt 4 evs 0).map Except.isOk = some Bool.true) ∧
        (∃ evs,
          sourceLaneEvents k4 2 4 (if k4 then 1024 else 128) 0 2 = some evs ∧
          checkedSourceAt hostSignalAllocWords evs 1 =
            some (.error "pointer view: pointer outside allocation") ∧
          (checkedSourceAt 4 evs 1).map Except.isOk = some Bool.true)) ∧
      (∃ evs,
        sourceCtaEvents Bool.true 2 4 1024 0 3 = some evs ∧
        checkedSourceAt hostSignalAllocWords evs 0 =
          some (.error "pointer view: pointer outside allocation") ∧
        checkedSourceAt hostSignalAllocWords evs 3 =
          some (.error "pointer view: pointer outside allocation") ∧
        (checkedSourceAt 4 evs 0).map Except.isOk = some Bool.true ∧
        (checkedSourceAt 4 evs 3).map Except.isOk = some Bool.true)) ∧
    -- 2. Class 1b WORLD_SIZE = 2 completing witness on RoundOrder.Grid.launch (K3 and K4)
    (∀ k4 : Bool,
      let n := if k4 then 2 else 1
      let l := if k4 then 1 else 2
      let L := launch n l 1 k4 2 2 .global putCellWrites
      ∃ cs f,
        Run L (L.initial (gridFixture n l)) cs f ∧ Complete f ∧ ¬ DataRace L f.history ∧
        ∃ p : Pair n l, rank (src p) = 1 ∧
          ∃ idxSend idxWait : Nat,
            f.history[idxSend]? = some (.issued (sender k4 (0 : Fin 1) p)
              ⟨sender k4 (0 : Fin 1) p, .initiate (packet k4 2 (0 : Fin 1) p), .noValue⟩) ∧
            f.history[idxWait]? = some (.issued (lane (0 : Fin 1) (dst p) 1)
              ⟨lane (0 : Fin 1) (dst p) 1, pollEv (0 : Fin 1) p, .noValue⟩) ∧
            checkedSignalEvent hostSignalAllocWords (.initiate (packet k4 2 (0 : Fin 1) p)) =
              .error "pointer view: access outside allocation" ∧
            checkedSignalEvent hostSignalAllocWords (pollEv (0 : Fin 1) p) =
              .error "pointer view: access outside allocation" ∧
            (checkedSignalEvent 2 (.initiate (packet k4 2 (0 : Fin 1) p))).isOk = Bool.true ∧
            (checkedSignalEvent 2 (pollEv (0 : Fin 1) p)).isOk = Bool.true) ∧
    -- 3. Class 1b signed 4-rank K3Grid.k3Launch (non-vacuity + every complete run hits OOB)
    (Completes (K3Grid.k3Launch 4 .global k34Writer) Tutorial03K3Grid.fixtureMem ∧
      ∀ sched f,
        Run (K3Grid.k3Launch 4 .global k34Writer)
          ((K3Grid.k3Launch 4 .global k34Writer).initial Tutorial03K3Grid.fixtureMem) sched f →
        Complete f →
        ∀ (dst src : Fin 4), src ≠ dst → 1 ≤ src.val →
          ∃ iDeliv iPoll start : Nat,
            f.history[iDeliv]? = some (.delivered (K3Grid.senderCta src dst) (K3Grid.k3Put src dst) start) ∧
            f.history[iPoll]? = some (.issued (K3Grid.waitLane dst src.val)
              ⟨K3Grid.waitLane dst src.val, K3Grid.k3Poll dst src, .noValue⟩) ∧
            (checkedSignalEvent hostSignalAllocWords (.initiate (K3Grid.k3Put src dst))).isOk = Bool.false ∧
            (checkedSignalEvent hostSignalAllocWords (K3Grid.k3Poll dst src)).isOk = Bool.false ∧
            (checkedSignalEvent 4 (.initiate (K3Grid.k3Put src dst))).isOk = Bool.true ∧
            (checkedSignalEvent 4 (K3Grid.k3Poll dst src)).isOk = Bool.true) ∧
    -- 4. Class 1b signed 4-rank K4Grid.k4Launch (non-vacuity + every complete run hits OOB incl. relay)
    (Completes (K4Grid.k4Launch 4 .global k34Writer) Tutorial03K4Grid.fixtureMem ∧
      ∀ sched f,
        Run (K4Grid.k4Launch 4 .global k34Writer)
          ((K4Grid.k4Launch 4 .global k34Writer).initial Tutorial03K4Grid.fixtureMem) sched f →
        Complete f →
        (∀ (dst src : Fin 4), src ≠ dst → 1 ≤ src.val →
          let job := K4Grid.jobOfPair dst src
          ∃ iInit iPoll : Nat,
            f.history[iInit]? = some (.issued job.owner ⟨job.owner, .initiate job.transfer, .noValue⟩) ∧
            f.history[iPoll]? = some (.issued (K4Grid.waitLane dst src.val)
              ⟨K4Grid.waitLane dst src.val, K4Grid.k4Poll dst src, .noValue⟩) ∧
            (checkedSignalEvent hostSignalAllocWords (.initiate job.transfer)).isOk = Bool.false ∧
            (checkedSignalEvent hostSignalAllocWords (K4Grid.k4Poll dst src)).isOk = Bool.false ∧
            (checkedSignalEvent 4 (.initiate job.transfer)).isOk = Bool.true ∧
            (checkedSignalEvent 4 (K4Grid.k4Poll dst src)).isOk = Bool.true) ∧
        (∀ r : Fin 4, 2 ≤ (K4Grid.otherNode r).val →
          ∃ iRelayWait iRelayInit : Nat,
            f.history[iRelayWait]? = some (.issued (K4Grid.relayCta r)
              ⟨K4Grid.relayThread0 r, K4Grid.k4Poll r (K4Grid.otherNode r), .noValue⟩) ∧
            f.history[iRelayInit]? = some (.issued (K4Grid.relayCta r)
              ⟨K4Grid.relayCta r, .initiate (K4Grid.k4RelayPut r), .noValue⟩) ∧
            checkedSignalEvent hostSignalAllocWords (K4Grid.k4Poll r (K4Grid.otherNode r)) =
              .error "pointer view: pointer outside allocation" ∧
            checkedSignalEvent hostSignalAllocWords (.initiate (K4Grid.k4RelayPut r)) =
              .error "pointer view: pointer outside allocation" ∧
            (checkedSignalEvent 4 (K4Grid.k4Poll r (K4Grid.otherNode r))).isOk = Bool.true ∧
            (checkedSignalEvent 4 (.initiate (K4Grid.k4RelayPut r))).isOk = Bool.true)) := by
  refine ⟨t03_source_host_signal_oob, ?_, ?_, ?_⟩
  · intro k4
    cases k4
    · simpa using t03_grid_host_signal_oob_witness (n := 1) (l := 2) (width := 2) (threads := 2)
        (by decide) (by decide) Bool.false .global putCellWrites (gridFixture 1 2)
        (gridFixture_markers 1 2 1) (gridFixture_fresh 1 2 1 (by decide))
    · simpa using t03_grid_host_signal_oob_witness (n := 2) (l := 1) (width := 2) (threads := 2)
        (by decide) (by decide) Bool.true .global putCellWrites (gridFixture 2 1)
        (gridFixture_markers 2 1 1) (gridFixture_fresh 2 1 1 (by decide))
  · refine ⟨K3Grid.k3_completes 4 (by decide) .global k34Writer Tutorial03K3Grid.fixtureMem
      Tutorial03K3Grid.fixture_initK3, ?_⟩
    intro sched f run done_
    exact (k3_host_signal_oob 4 (by decide) .global k34Writer Tutorial03K3Grid.fixtureMem
      Tutorial03K3Grid.fixture_initK3 Tutorial03K3Grid.fixtureValues Tutorial03K3Grid.fixture_inputs
      run done_).1
  · refine ⟨K4Grid.k4_completes 4 (by decide) .global k34Writer Tutorial03K4Grid.fixtureMem
      Tutorial03K4Grid.fixture_initK4, ?_⟩
    intro sched f run done_
    exact k4_host_signal_oob 4 (by decide) .global k34Writer Tutorial03K4Grid.fixtureMem
      Tutorial03K4Grid.fixture_initK4 Tutorial03K4Grid.fixtureValues Tutorial03K4Grid.fixture_inputs
      run done_

/-! ## 2. N5 — Under-threaded waiting CTA (`WORLD_SIZE > threads`) -/

/-- **N5 source connection client (`model counterexample` (1b))**: pairs our scaled-down `WORLD_SIZE = 3, threads = 2` verbatim
`SourceCases` extraction (`t03_source_underthreaded_pe0`: PE 2 publishes `flag[2] = 11` to
PE 0 while PE 0's lanes `0, 1` never wait on `flag[2]`) with `#1643`'s pinned-width
coverage failure (`T03Overlap.off_roster` at `129/128` for K3 and `1025/1024` for K4). -/
theorem t03_n5_source_off_roster_and_pe0 :
    (let cta0 : Cta := ⟨0, [0]⟩
     ∀ k4 : Bool,
       let nodes := if k4 then 3 else 1
       sourceLaneEvents k4 nodes 3 2 0 0 = some
         [Frontend.RegionHandoff.threadEntry Frontend.RegionHandoff.perCta cta0 1,
          Frontend.RegionHandoff.threadExit Frontend.RegionHandoff.perCta cta0] ∧
       sourceLaneEvents k4 nodes 3 2 0 1 = some
         [Frontend.RegionHandoff.threadEntry Frontend.RegionHandoff.perCta cta0 1,
          .wait (.word (signalAt 0 1)) .eq 11 (.shmem .acquire),
          Frontend.RegionHandoff.threadExit Frontend.RegionHandoff.perCta cta0] ∧
       sourceCtaEvents k4 nodes 3 2 2 0 = some
         [.initiate ⟨[byteAt 2 4, byteAt 2 5], [byteAt 0 4, byteAt 0 5], k4,
           some ⟨.word (signalAt 0 2), .set, 11, .shmem .release⟩⟩]) ∧
    (¬ T03Overlap.WaitCoverage 129 128 ∧ ¬ T03Overlap.WaitCoverage 1025 1024) :=
  ⟨t03_source_underthreaded_pe0, (T03Overlap.off_roster Bool.false).1, (T03Overlap.off_roster Bool.true).1⟩

/-- **N5a client (Class 1b, `rounds = 1`, `WORLD_SIZE = 3, threads = 2`)**:
concrete non-vacuous witness for both K3 (`1 × 3`) and K4 (`3 × 1`) on `RoundOrder.Grid.launch`
where PE 0's entire Call 0 kernel completes and retires (`pc = none`, `hostWord 0 pe0 = 3`)
without ever polling PE 2 (`¬ polled 0 p20`), leaving PE 0's slice for PE 2 at stale sentinel
`-1 ≠ 42` and falsifying `RoundOrder.Grid.Result 1 (constSource n l) f`. -/
theorem t03_n5a_underthreaded_pe0_early_return_stale (k4 : Bool) :
    let n := if k4 then 3 else 1
    let l := if k4 then 1 else 3
    let L := launch n l 1 k4 2 2 .global putCellWrites
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by cases k4 <;> decide⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by cases k4 <;> decide⟩
    let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
      have h : rank pe2 = rank pe0 := congrArg rank e
      simp only [pe0, pe2, rank, Equiv.apply_symm_apply] at h
      omega⟩
    ∃ cs f,
      Run L (L.initial (gridFixture n l)) cs f ∧
      f.pending = [] ∧
      f.pc (parent (0 : Fin 1) pe0) = none ∧
      f.pc (lane (0 : Fin 1) pe0 0) = none ∧
      f.pc (lane (0 : Fin 1) pe0 1) = none ∧
      (∀ p : Pair n l, src p = pe0 → f.pc (sender k4 (0 : Fin 1) p) = none) ∧
      (f.mem.cell (hostWord (0 : Fin 1) pe0)).readAs .nat = some 3 ∧
      ¬ polled (0 : Fin 1) p20 f.history ∧
      ¬ published k4 2 (0 : Fin 1) p20 f.history ∧
      f.mem.cell (addr 2 (0 : Fin 1) pe0 pe2 0) = .of .int (-1) ∧
      ¬ RoundOrder.Grid.Result 1 (constSource n l) f := by
  have build : ∀ (n l : Nat) (hW : n * l = 3)
      (h : (if k4 then 3 else 1) = n ∧ (if k4 then 1 else 3) = l),
      let L := launch n l 1 k4 2 2 .global putCellWrites
      let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
      let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by omega⟩
      let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
        have h' : rank pe2 = rank pe0 := congrArg rank e
        simp only [pe0, pe2, rank, Equiv.apply_symm_apply] at h'
        omega⟩
      ∃ cs f,
        Run L (L.initial (gridFixture n l)) cs f ∧
        f.pending = [] ∧
        f.pc (parent (0 : Fin 1) pe0) = none ∧
        f.pc (lane (0 : Fin 1) pe0 0) = none ∧
        f.pc (lane (0 : Fin 1) pe0 1) = none ∧
        (∀ p : Pair n l, src p = pe0 → f.pc (sender k4 (0 : Fin 1) p) = none) ∧
        (f.mem.cell (hostWord (0 : Fin 1) pe0)).readAs .nat = some 3 ∧
        ¬ polled (0 : Fin 1) p20 f.history ∧
        ¬ published k4 2 (0 : Fin 1) p20 f.history ∧
        f.mem.cell (addr 2 (0 : Fin 1) pe0 pe2 0) = .of .int (-1) ∧
        ¬ RoundOrder.Grid.Result 1 (constSource n l) f := by
    intro n l hW ⟨hn, hl⟩
    subst hn hl
    obtain ⟨cs, f, hrun, hp, hpar, hl0, hl1, hsend, hH0, hnpoll, hnpub, hstale, hnotres⟩ :=
      t03_underthreaded_pe0_early_return k4 2 .global putCellWrites
        (gridFixture (if k4 then 3 else 1) (if k4 then 1 else 3))
        (gridFixture_markers _ _ 1) (gridFixture_fresh _ _ 1 (by decide))
    let pe0' : PE (if k4 then 3 else 1) (if k4 then 1 else 3) :=
      finProdFinEquiv.symm ⟨0, by omega⟩
    let pe2' : PE (if k4 then 3 else 1) (if k4 then 1 else 3) :=
      finProdFinEquiv.symm ⟨2, by omega⟩
    have hr0 : rank pe0' = 0 := by simp only [pe0', rank, Equiv.apply_symm_apply]
    have hr2 : rank pe2' = 2 := by simp only [pe2', rank, Equiv.apply_symm_apply]
    have hinitCell : (gridFixture (if k4 then 3 else 1) (if k4 then 1 else 3)).cell
        (addr 2 (0 : Fin 1) pe0' pe2' 0) = .of .int (-1) := by
      simp [gridFixture, addr, bankName, hr0, hr2]
    refine ⟨cs, f, hrun, hp, hpar, hl0, hl1, hsend, hH0, hnpoll, hnpub,
      (hstale ⟨0, by decide⟩).trans hinitCell, ?_⟩
    apply hnotres (constSource _ _) ⟨0, by decide⟩
    rw [hinitCell]
    simp [constSource, signedByte, MemCell.readAs, MemCell.of]
  cases k4
  · exact build 1 3 (by decide) ⟨rfl, rfl⟩
  · exact build 3 1 (by decide) ⟨rfl, rfl⟩

/-- **N5b client (Class 1b, `rounds = 3`, double-buffered, `WORLD_SIZE = 3, threads = 2`)**:
concrete non-vacuous permanently stuck run + `¬ CanCompleteFromEveryPrefix` for BOTH
K3 (`1 × 3`) and K4 (`3 × 1`) on `RoundOrder.Grid.launch`. Because PE 0 and PE 1 retire
Calls 0 and 1 without waiting for PE 2 (`2 ≥ threads`), PE 0 enters Call 2 and overwrites
PE 2's `flag0[0]` slot (`word 0 p02`) with `14` while PE 2's Call 0 lane 0 is parked at
`EQ 12`, leaving lane 0 permanently blocked and every continuation incomplete. -/
theorem t03_n5b_underthreaded_doublebuf_permanent_stuck (k4 : Bool) :
    let n := if k4 then 3 else 1
    let l := if k4 then 1 else 3
    let L := launch n l 3 k4 2 2 .global putCellWrites
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by cases k4 <;> decide⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by cases k4 <;> decide⟩
    let p02 : Pair n l := ⟨(pe0, pe2), fun e => by
      have h : rank pe0 = rank pe2 := congrArg rank e
      simp only [pe0, pe2, rank, Equiv.apply_symm_apply] at h
      omega⟩
    let lane0 : Agent := lane (0 : Fin 3) pe2 0
    (∃ cs stuck,
      Run L (L.initial (gridFixture n l)) cs stuck ∧
      stuck.mem.cell (word (0 : Fin 3) p02) = .of .nat 14 ∧
      stuck.pc lane0 = some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2)) ∧
      ∀ ds g, Run L stuck ds g →
        g.mem.cell (word (0 : Fin 3) p02) = .of .nat 14 ∧
        g.pc lane0 = some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2)) ∧
        (∀ u, ¬ step L g (.agent lane0) u) ∧
        ¬ Complete g) ∧
    ¬ CanCompleteFromEveryPrefix L (gridFixture n l) := by
  refine ⟨?_, t03_underthreaded_not_canCompleteFromEveryPrefix k4 2 .global putCellWrites
    (gridFixture _ _) (gridFixture_markers _ _ 3) (gridFixture_fresh _ _ 3 (by decide))⟩
  exact t03_underthreaded_doublebuf_stuck k4 2 .global putCellWrites
    (gridFixture _ _) (gridFixture_markers _ _ 3) (gridFixture_fresh _ _ 3 (by decide))

/-- **N5c positive contrast (`threads = 3 ≥ WORLD_SIZE = 3`, `rounds = 2`)**:
on the same 3-PE fixture, increasing CTA threads from `2` to `3` restores `ImplementsAll`,
`CanCompleteFromEveryPrefix`, `Completes`, and guarantees PE 0 polls PE 2 on every complete run. -/
theorem t03_n5c_covered_threads_positive (k4 : Bool) :
    let n := if k4 then 3 else 1
    let l := if k4 then 1 else 3
    let L := launch n l 2 k4 2 3 .global putCellWrites
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by cases k4 <;> decide⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by cases k4 <;> decide⟩
    let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
      have h : rank pe2 = rank pe0 := congrArg rank e
      simp only [pe0, pe2, rank, Equiv.apply_symm_apply] at h
      omega⟩
    ImplementsAll L (gridFixture n l) (RoundOrder.Grid.Result 2 (constSource n l)) ∧
    CanCompleteFromEveryPrefix L (gridFixture n l) ∧
    Completes L (gridFixture n l) ∧
    ∀ cs f, Run L (L.initial (gridFixture n l)) cs f → Complete f →
      polled (0 : Fin 2) p20 f.history :=
  t03_covered_threads_positive k4 2 2 (by decide) (by decide) .global putCellWrites
    (gridFixture _ _) (constSource _ _) (gridFixture_sources _ _ 2)
    (gridFixture_markers _ _ 2) (gridFixture_fresh _ _ 2 (by decide))

/-! ## 3. Axiom and trust audits -/

#axiomsClean t03_n1_host_1word_allocation_oob
#axiomsClean t03_n5_source_off_roster_and_pe0
#axiomsClean t03_n5a_underthreaded_pe0_early_return_stale
#axiomsClean t03_n5b_underthreaded_doublebuf_permanent_stuck
#axiomsClean t03_n5c_covered_threads_positive

/--
info: Trust assumptions used by t03_n1_host_1word_allocation_oob:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_n1_host_1word_allocation_oob

/--
info: Trust assumptions used by t03_n5_source_off_roster_and_pe0:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_n5_source_off_roster_and_pe0

/--
info: Trust assumptions used by t03_n5a_underthreaded_pe0_early_return_stale:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_n5a_underthreaded_pe0_early_return_stale

/--
info: Trust assumptions used by t03_n5b_underthreaded_doublebuf_permanent_stuck:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_n5b_underthreaded_doublebuf_permanent_stuck

/--
info: Trust assumptions used by t03_n5c_covered_threads_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_n5c_covered_threads_positive

end
end VeriTile.Tests.T03HostFindings
