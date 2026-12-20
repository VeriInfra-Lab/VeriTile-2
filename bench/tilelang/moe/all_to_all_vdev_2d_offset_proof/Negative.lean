import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Correctness

/-!
# K-M.20 (#285): TileScale `all_to_all_vdev_2d_offset` — Negative Controls ("Offset Table Read Before Wait Fails")

Constructs a concrete 2-rank, 2-expert asymmetric fixture (`fixtureParams`, `fixtureInit`) and
proves both required failure modes when a CTA reads an offset table before its synchronizing wait:

1. **Same-rank grid wait omitted (`skipGridWait0Cfg` — CTA 1 reads `local_split_offset` before
   `grid_barrier[0]` wait):**
   - `skipGridWait0_dataRace`: reachable prefix exhibits a `DataRace` on `localOffCell 0 1`
     between CTA `(0, 0)`'s plain scan store and CTA `(0, 1)`'s plain pull load → `¬ DRF`, `¬ Safe`.
   - `skipGridWait0_stale_wrong_output`: reachable **complete** run where CTA `(0, 1)` reads stale
     `local_split_offset[0, 1] = 0` and writes to `recv_data[0, 0]` (later overwritten by CTA 0),
     leaving `recv_data[0, 1] = 0 ≠ 11 = send_data[0, 1]` → refutes `Delivered`, signed S7
     `AllToAllV`, `TSPost`, and `ImplementsAll`.

2. **Cross-rank metadata wait omitted (`skipMetaWaitCfg` — CTA 0 reads `out_splits` before
   `meta_flags` wait):**
   - `skipMetaWait_dataRace`: reachable prefix exhibits a cross-rank `DataRace` on
     `outSplitsCell 0 2` between CTA `(1, 0)`'s plain exchange store and CTA `(0, 0)`'s plain scan
     load → `¬ DRF`, `¬ Safe`.
   - `skipMetaWait_stale_wrong_output`: reachable **complete** run where CTA `(0, 0)` reads stale
     `out_splits[0, 2] = 0`, skipping rank 1's row `send_data[1, 0] = 20`, leaving
     `recv_data[0, 2] = 0 ≠ 20` → refutes `Delivered`, signed S7 `AllToAllV`, `TSPost`, and
     `ImplementsAll`.

All theorems hold for arbitrary `w : CellWrites`, use pure kernel reduction (zero `native_decide`),
and pin `#axiomsClean` and `#print_trust_assumptions`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart

/-! ## 1. Concrete 2-rank × 2-expert asymmetric fixture (reused in `bench/equiv/`) -/

/-- Asymmetric 2-rank, 2-expert (`nsplits = 4`) parameters with `rankInRow = false`.
Under `rankInRow = false`, `sendIdx d e = e * W + d` and `out_splits[d, s * E + e] = inSplits s (e * W + d)`:
- Rank 0 sends `[1, 0, 1, 1]` at offsets `[0, 1, 1, 2]` (3 rows: `10, 11, 12`).
- Rank 1 sends `[1, 1, 0, 0]` at offsets `[0, 1, 2, 2]` (2 rows: `20, 21`).
So receiver 0 gets `out_splits = [1, 1, 1, 0]`, `local_split_offset = [0, 1, 2, 3]`,
`recv_data = [10, 11, 20]`, and receiver 1 gets `out_splits = [0, 1, 1, 0]`,
`local_split_offset = [0, 0, 1, 2]`, `recv_data = [12, 21]`. -/
def fixtureParams : Params 2 where
  E := 2
  rankInRow := Bool.false
  inSplits s j :=
    match s, j with
    | 0, 0 => 1 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 1
    | 1, 0 => 1 | 1, 1 => 1 | 1, 2 => 0 | 1, 3 => 0
    | _, _ => 0
  inOff s j :=
    match s, j with
    | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 1 | 0, 3 => 2
    | 1, 0 => 0 | 1, 1 => 1 | 1, 2 => 2 | 1, 3 => 2
    | _, _ => 0

/-- Misrouted variant (`rankInRow = true`) on the same `inSplits`/`inOff` tables (used by
`bench/equiv/moe_vdev_2d_offset/Negative.lean` as a safe/DRF non-equivalent control). -/
def fixtureParamsMisrouted : Params 2 :=
  { fixtureParams with rankInRow := Bool.true }

/-- Natural-number initial memory map for `fixtureInit`: populates `in_splits`, `in_offset`,
and distinct `send_data` payloads (`10, 11, 12` on rank 0; `20, 21` on rank 1), with all output
and synchronization cells (`recv_data`, `out_splits`, `source_offset`, `local_split_offset`,
`meta_flags`, `comp_flags`, `grid_barrier`, `signal_pad`, `simt_region_handoff`) initialized to `0`. -/
def fixtureInitNat (q : Addr) : Nat :=
  match q.space, q.region.name, q.offset with
  | .global r, "in_splits", j => fixtureParams.inSplits r j
  | .global r, "in_offset", j => fixtureParams.inOff r j
  | .global 0, "send_data", 0 => 10
  | .global 0, "send_data", 1 => 11
  | .global 0, "send_data", 2 => 12
  | .global 1, "send_data", 0 => 20
  | .global 1, "send_data", 1 => 21
  | _, _, _ => 0

/-- Initial `DistState` for the 2-rank asymmetric fixture. -/
def fixtureInit : DistState where
  numRanks := 2
  cell q := .of .nat (fixtureInitNat q)
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 2 }

theorem fixture_tsPre : TSPre fixtureParams fixtureInit := by
  refine ⟨fun s j _ => ⟨?_, ?_⟩, ⟨fun d s => ⟨?_, ?_⟩, fun r => ⟨?_, ?_⟩⟩⟩
  all_goals simp [ReadsNat, fixtureInit, fixtureInitNat, inSplitsCell, inOffCell,
    metaFlagCell, compFlagCell, gridBarCell]

theorem fixture_misrouted_tsPre : TSPre fixtureParamsMisrouted fixtureInit := by
  refine ⟨fun s j _ => ⟨?_, ?_⟩, ⟨fun d s => ⟨?_, ?_⟩, fun r => ⟨?_, ?_⟩⟩⟩
  all_goals simp [ReadsNat, fixtureInit, fixtureInitNat, fixtureParamsMisrouted,
    inSplitsCell, inOffCell, metaFlagCell, compFlagCell, gridBarCell]

theorem fixture_d2Pre : D2Pre fixtureParams fixtureInit := by
  refine ⟨fun s j => ⟨?_, ?_⟩, fun s j => ?_, fun r j => ?_⟩
  all_goals simp [ReadsNat, fixtureInit, fixtureInitNat]

/-! ## 2. Universal no-HB lemma from a last plain access of a CTA -/

private theorem transGen_head {α : Type _} {R : α → α → Prop} {a b : α}
    (h : Relation.TransGen R a b) : ∃ c, R a c := by
  induction h with
  | single h1 => exact ⟨_, h1⟩
  | tail _ _ ih => exact ih

/-- If position `i` is a plain access issued by `a`, and no later position `k > i` in `h` has
`program? = some a`, then `i` has no outgoing `DirectHB` edge and therefore no `HB` edge to any
position `j`. -/
theorem no_hb_from_last_plain {P : Type} {l : Launch P} {h : History} {p addr : Addr}
    {a : Agent} {ak : AccessKind} {d : AccessValue} {i j : Nat}
    (hi : h[i]? = some (.issued a ⟨a, .access ak addr .plain, d⟩))
    (hlast : ∀ k occ, i < k → h[k]? = some occ → occ.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hhb
  obtain ⟨_, hd⟩ := transGen_head hhb
  obtain ⟨x, y, hx, hy, hlt, hdisj⟩ := hd
  rw [hi] at hx; cases hx
  rcases hdisj with
    ⟨a', hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨rel, acq, c, m, hev, _, hrel, _, hsync⟩ |
    hcnt | hbar | hquiet
  · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
    exact hlast _ y hlt hy hpy
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
    rw [hi] at hsrc; simp [Occurrence.event?] at hsrc
  · simp [Occurrence.event?] at hev
  · simp only [Occurrence.event?, Option.some.injEq] at hev; cases hev
    obtain ⟨_, _, _, hrel', _, hpairs⟩ := hsync
    simp only [Event.releaseOf?, Option.ite_none_right_eq_some, Option.some.injEq, Prod.mk.injEq] at hrel'
    obtain ⟨_, _, rfl⟩ := hrel'
    cases hpairs
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := hcnt
    rw [hi] at hsrc
    simp [Occurrence.event?] at hsrc
    obtain ⟨_, he⟩ := hsrc; subst he
    cases hbump
  · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
    rw [hi] at hdel; cases hdel
  · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
    rw [hi] at hdel; cases hdel

/-! ## 3. Verified computable step simulator for `tsLaunchCfg` -/

/-- Computable occurrence tag recorded by the concrete trace simulator. -/
inductive SimEv (W : Nat) where
  | seg (r : Fin W) (pid : Fin 2)
  | issued (r : Fin W) (pid : Fin 2) (e : Emission)

def SimEv.toOcc {W : Nat} : SimEv W → Occurrence
  | .seg r pid => .segment (cta r pid) ∅ ∅
  | .issued r pid e => .issued (cta r pid) e

def SimEv.actor {W : Nat} : SimEv W → Fin W × Fin 2
  | .seg r pid => (r, pid)
  | .issued r pid _ => (r, pid)

theorem SimEv.toOcc_program? {W : Nat} (ev : SimEv W) :
    ev.toOcc.program? = some (cta ev.actor.1 ev.actor.2) := by
  cases ev <;> rfl

/-- Association-list lookup over a natural-number base memory. -/
def simLookup (base : Addr → Nat) : List (Addr × Nat) → Addr → Nat
  | [], q => base q
  | (p, v) :: rest, q => if q = p then v else simLookup base rest q

/-- Computable simulation state for `tsLaunchCfg P cfg w`. -/
structure SimState (W : Nat) where
  updates : List (Addr × Nat)
  pc : Fin W → Fin 2 → Option (TSPC × Bool)
  revLog : List (SimEv W)

def simInit {W : Nat} (P : Params W) : SimState W where
  updates := []
  pc r pid := some (tsStartPC P r pid, Bool.false)
  revLog := []

def ghostCursorCfg {W : Nat} (P : Params W) (cfg : TSSyncConfig) (r : Fin W) (pid : Fin 2) :
    Option (TSPC × Bool) → Option (Cursor TSPC)
  | none => none
  | some (pc, Bool.false) => some (.ready pc)
  | some (pc, Bool.true) => (tsStepNext P cfg r pid pc).cursor

/-- Execute one S4 step (`segment` or `fire`) of CTA `(r, pid)` under `cfg`. -/
def simStep {W : Nat} (P : Params W) (cfg : TSSyncConfig) (base : Addr → Nat)
    (r : Fin W) (pid : Fin 2) (s : SimState W) : Option (SimState W) :=
  match s.pc r pid with
  | none => none
  | some (pc, Bool.false) =>
    match tsStepNext P cfg r pid pc with
    | .finish =>
      some { s with pc := updateGhost s.pc r pid none, revLog := .seg r pid :: s.revLog }
    | .emitGroup _ _ _ =>
      some { s with pc := updateGhost s.pc r pid (some (pc, Bool.true)),
                    revLog := .seg r pid :: s.revLog }
  | some (pc, Bool.true) =>
    match pc with
    | .done => none
    | .exLoadSplit idx =>
      let p := inSplitsCell r.val (P.route.exLd r.val idx)
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      some { s with pc := updateGhost s.pc r pid (some (.exLoadOff idx v, Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .exLoadOff idx sVal =>
      let p := inOffCell r.val (P.route.exLd r.val idx)
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      some { s with pc := updateGhost s.pc r pid (some (.exStoreSplit idx sVal v, Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .exStoreSplit idx sVal oVal =>
      let p := outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)
      let e : Emission := ⟨cta r pid, .access .store p .plain, .store (.of .nat sVal)⟩
      some { updates := (p, sVal) :: s.updates,
             pc := updateGhost s.pc r pid (some (.exStoreOff idx oVal, Bool.false)),
             revLog := .issued r pid e :: s.revLog }
    | .exStoreOff idx oVal =>
      let p := srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)
      let e : Emission := ⟨cta r pid, .access .store p .plain, .store (.of .nat oVal)⟩
      let nextPC := if idx + 1 < P.nsplits then .exLoadSplit (idx + 1) else .metaRel 0
      some { updates := (p, oVal) :: s.updates,
             pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
             revLog := .issued r pid e :: s.revLog }
    | .metaRel peer =>
      let p := metaFlagCell peer r.val
      let e : Emission := ⟨cta r pid, .access .store p (.atomic .sys .release), .store (.of .nat 1)⟩
      let nextPC := if peer + 1 < W then .metaRel (peer + 1)
                    else if cfg.metaWait then .metaWait 0 else afterMetaPhase P
      some { updates := (p, 1) :: s.updates,
             pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
             revLog := .issued r pid e :: s.revLog }
    | .metaWait peer =>
      let p := metaFlagCell r.val peer
      if simLookup base s.updates p = 1 then
        let e : Emission := ⟨cta r pid, .wait (.word p) .eq 1 (.atomic .sys .acquire), .noValue⟩
        let nextPC := if peer + 1 < W then .metaWait (peer + 1) else afterMetaPhase P
        some { s with pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
                      revLog := .issued r pid e :: s.revLog }
      else none
    | .scanLoad k acc =>
      let p := outSplitsCell r.val k
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      some { s with pc := updateGhost s.pc r pid (some (.scanStore k acc (acc + v), Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .scanStore k acc nextAcc =>
      let p := localOffCell r.val k
      let e : Emission := ⟨cta r pid, .access .store p .plain, .store (.of .nat acc)⟩
      let nextPC := if k + 1 < P.nsplits then .scanLoad (k + 1) nextAcc else .gridArr0
      some { updates := (p, acc) :: s.updates,
             pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
             revLog := .issued r pid e :: s.revLog }
    | .gridArr0 =>
      let p := gridBarCell r.val 0
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .update p (.atomic .gpu .release), .update addOne⟩
      let nextPC := if pid.val = 0 ∨ cfg.gridWait0 = Bool.true then .gridWait0 else afterPullTask P r pid 0
      some { updates := (p, v + 1) :: s.updates,
             pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
             revLog := .issued r pid e :: s.revLog }
    | .gridWait0 =>
      let p := gridBarCell r.val 0
      if simLookup base s.updates p = 2 then
        let e : Emission := ⟨cta r pid, .wait (.word p) .eq 2 (.atomic .gpu .acquire), .noValue⟩
        some { s with pc := updateGhost s.pc r pid (some (afterPullTask P r pid 0, Bool.false)),
                      revLog := .issued r pid e :: s.revLog }
      else none
    | .pullLoadSplit tIdx =>
      let k := (P.tasks r pid).getD tIdx 0
      let p := outSplitsCell r.val k
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      some { s with pc := updateGhost s.pc r pid (some (.pullLoadSrcOff tIdx v, Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .pullLoadSrcOff tIdx cnt =>
      let k := (P.tasks r pid).getD tIdx 0
      let p := srcOffCell r.val k
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      some { s with pc := updateGhost s.pc r pid (some (.pullLoadLocalOff tIdx cnt v, Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .pullLoadLocalOff tIdx cnt srcOff =>
      let k := (P.tasks r pid).getD tIdx 0
      let p := localOffCell r.val k
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      let nextPC := if 0 < cnt then .pullRowLoad tIdx cnt srcOff v 0 else afterPullTask P r pid (tIdx + 1)
      some { s with pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .pullRowLoad tIdx cnt srcOff localOff i =>
      let k := (P.tasks r pid).getD tIdx 0
      let p := sendCell (P.route.taskPeer k) (srcOff + i)
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      some { s with pc := updateGhost s.pc r pid (some (.pullRowStore tIdx cnt srcOff localOff i (.of .nat v), Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .pullRowStore tIdx cnt srcOff localOff i val =>
      match val.readAs .nat with
      | none => none
      | some v =>
        let p := recvCell r.val (localOff + i)
        let e : Emission := ⟨cta r pid, .access .store p .plain, .store val⟩
        let nextPC := if i + 1 < cnt then .pullRowLoad tIdx cnt srcOff localOff (i + 1)
                      else afterPullTask P r pid (tIdx + 1)
        some { updates := (p, v) :: s.updates,
               pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
               revLog := .issued r pid e :: s.revLog }
    | .gridArr1 =>
      let p := gridBarCell r.val 1
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .update p (.atomic .gpu .release), .update addOne⟩
      some { updates := (p, v + 1) :: s.updates,
             pc := updateGhost s.pc r pid (some (.gridWait1, Bool.false)),
             revLog := .issued r pid e :: s.revLog }
    | .gridWait1 =>
      let p := gridBarCell r.val 1
      if simLookup base s.updates p = 2 then
        let e : Emission := ⟨cta r pid, .wait (.word p) .eq 2 (.atomic .gpu .acquire), .noValue⟩
        some { s with pc := updateGhost s.pc r pid (some (afterWbTask P r pid 0, Bool.false)),
                      revLog := .issued r pid e :: s.revLog }
      else none
    | .wbLoad tIdx =>
      let k := (P.tasks r pid).getD tIdx 0
      let p := localOffCell r.val k
      let v := simLookup base s.updates p
      let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
      some { s with pc := updateGhost s.pc r pid (some (.wbStore tIdx (.of .nat v), Bool.false)),
                    revLog := .issued r pid e :: s.revLog }
    | .wbStore tIdx val =>
      match val.readAs .nat with
      | none => none
      | some v =>
        let k := (P.tasks r pid).getD tIdx 0
        let p := srcOffCell r.val k
        let e : Emission := ⟨cta r pid, .access .store p .plain, .store val⟩
        some { updates := (p, v) :: s.updates,
               pc := updateGhost s.pc r pid (some (afterWbTask P r pid (tIdx + 1), Bool.false)),
               revLog := .issued r pid e :: s.revLog }
    | .compRel peer =>
      let p := compFlagCell peer r.val
      let e : Emission := ⟨cta r pid, .access .store p (.atomic .sys .release), .store (.of .nat 1)⟩
      let nextPC := if peer + 1 < W then .compRel (peer + 1) else .compWait 0
      some { updates := (p, 1) :: s.updates,
             pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
             revLog := .issued r pid e :: s.revLog }
    | .compWait peer =>
      let p := compFlagCell r.val peer
      if simLookup base s.updates p = 1 then
        let e : Emission := ⟨cta r pid, .wait (.word p) .eq 1 (.atomic .sys .acquire), .noValue⟩
        let nextPC := if peer + 1 < W then .compWait (peer + 1) else .done
        some { s with pc := updateGhost s.pc r pid (some (nextPC, Bool.false)),
                      revLog := .issued r pid e :: s.revLog }
      else none

/-- Execute a finite list of CTA choices. -/
def simExec {W : Nat} (P : Params W) (cfg : TSSyncConfig) (base : Addr → Nat) :
    List (Fin W × Fin 2) → SimState W → Option (SimState W)
  | [], s => some s
  | (r, pid) :: rest, s =>
    match simStep P cfg base r pid s with
    | some s' => simExec P cfg base rest s'
    | none => none

/-- Repeat one CTA's steps `n` times. -/
def rep {W : Nat} (r : Fin W) (pid : Fin 2) (n : Nat) : List (Fin W × Fin 2) :=
  List.replicate n (r, pid)

/-- Soundness relation between a simulated state `s` and an S4 `Config TSPC`. -/
structure SimMatches {W : Nat} (P : Params W) (cfg : TSSyncConfig) (base : Addr → Nat)
    (s : SimState W) (c : Config TSPC) : Prop where
  pending_empty : c.pending = []
  no_init : NoInitiates c.history
  mem_eq : ∀ q, c.mem.cell q = .of .nat (simLookup base s.updates q)
  hist_eq : c.history = s.revLog.reverse.map SimEv.toOcc
  pc_cta : ∀ r pid, c.pc (cta r pid) = ghostCursorCfg P cfg r pid (s.pc r pid)
  pc_other : ∀ a, ctaOf W a = none → c.pc a = none

private theorem tsStepNext_accessible_cfg {W : Nat} (P : Params W) (cfg : TSSyncConfig)
    (r : Fin W) (pid : Fin 2) (pc : TSPC) {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext P cfg r pid pc = .emitGroup h t k) :
    h.event.AccessibleBy tsSymm h.actor := by
  intro ak p m hm
  cases pc <;> simp [tsStepNext] at hnext
  all_goals obtain ⟨rfl, rfl, _⟩ := hnext
  all_goals simp [Event.accesses] at hm
  all_goals obtain ⟨_, rfl, _⟩ := hm
  all_goals solve
    | (apply accessibleAt_local (cta r pid); simp [inSplitsCell, inOffCell, outSplitsCell, srcOffCell, localOffCell, recvCell, gridBarCell, cta, Agent.rankOf])
    | (apply accessibleAt_symm (cta r pid); exact ⟨_, rfl⟩; simp [tsSymm, outSplitsCell, srcOffCell, metaFlagCell, sendCell, compFlagCell])

private theorem not_inFlight_sim {h : History} (hni : NoInitiates h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro heq
    rcases x with ⟨a, ev⟩; simp at heq; subst heq
    exact hni occ hocc a t hev
  simp only [Transfer.pending] at hpos
  omega

private theorem not_pendingFence_sim {c : Config TSPC} (he : c.pending = []) (x : Emission) :
    ¬ PendingFence c.toMachine x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [he] at ho; cases ho)

private theorem noInit_append_sim {h : History} (hni : NoInitiates h) {a : Agent} {e : Emission}
    (hnot : ∀ t, e.event ≠ .initiate t) : NoInitiates (h ++ [.issued a e]) := by
  intro x hx b t hev
  rcases List.mem_append.mp hx with hx | hx
  · exact hni x hx b t hev
  · rw [List.mem_singleton.mp hx] at hev
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
    exact hnot t hev.2

private theorem mem_put_matches {w : CellWrites} {base : Addr → Nat} {u : List (Addr × Nat)}
    {mem : DistState} (hm : ∀ q, mem.cell q = .of .nat (simLookup base u q)) (p : Addr) (v : Nat) :
    ∀ q, (w.put mem p (.of .nat v)).cell q = .of .nat (simLookup base ((p, v) :: u) q) := by
  intro q
  by_cases hq : q = p
  · subst hq; simp [w.read_same, simLookup]
  · simp [w.read_other _ _ _ _ hq, simLookup, hq, hm q]

private theorem simStep_sound {W : Nat} (P : Params W) (cfg : TSSyncConfig) (w : CellWrites)
    (base : Addr → Nat) {r : Fin W} {pid : Fin 2} {s s' : SimState W} {c : Config TSPC}
    (hm : SimMatches P cfg base s c) (hstep : simStep P cfg base r pid s = some s') :
    ∃ c', step (tsLaunchCfg P cfg w) c (.agent (cta r pid)) c' ∧ SimMatches P cfg base s' c' := by
  unfold simStep at hstep
  cases hpc : s.pc r pid with
  | none => rw [hpc] at hstep; cases hstep
  | some pb =>
    rw [hpc] at hstep
    rcases pb with ⟨pc, b⟩
    cases b
    · -- Segment step (`b = false`)
      have atPC : c.pc (cta r pid) = some (.ready pc) := by rw [hm.pc_cta r pid, hpc]; rfl
      have hst : step (tsLaunchCfg P cfg w) c (.agent (cta r pid))
          { c with
            history := c.history ++ [.segment (cta r pid) ∅ ∅]
            pc := Function.update c.pc (cta r pid) ((tsStepNext P cfg r pid pc).cursor) } := by
        simpa [tsLaunchCfg, ctaOf_cta, idleSegment] using
          step.segment (l := tsLaunchCfg P cfg w) (seg := idleSegment (cta r pid)) atPC
            (by simp [tsLaunchCfg, ctaOf_cta]) rfl
            (fun p hp => by simp [idleSegment] at hp) rfl
      dsimp only at hstep
      cases hne : tsStepNext P cfg r pid pc with
      | finish =>
        rw [hne] at hstep; cases hstep
        refine ⟨_, hst, hm.pending_empty, ?_, hm.mem_eq, ?_, ?_, ?_⟩
        · intro x hx a t hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hm.no_init x hx a t hev
          · rw [List.mem_singleton.mp hx] at hev; simp [Occurrence.event?] at hev
        · simp [hm.hist_eq, SimEv.toOcc]
        · intro r' pid'
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [hne, Next.cursor, ghostCursorCfg]
          · have hneA : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
            simp only [Function.update_of_ne hneA, updateGhost, h, ↓reduceIte]; exact hm.pc_cta r' pid'
        · intro a hnone
          have hneA : a ≠ cta r pid := by intro heq; subst heq; simp at hnone
          simp only [Function.update_of_ne hneA]; exact hm.pc_other a hnone
      | emitGroup eh et ek =>
        rw [hne] at hstep; cases hstep
        refine ⟨_, hst, hm.pending_empty, ?_, hm.mem_eq, ?_, ?_, ?_⟩
        · intro x hx a t hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hm.no_init x hx a t hev
          · rw [List.mem_singleton.mp hx] at hev; simp [Occurrence.event?] at hev
        · simp [hm.hist_eq, SimEv.toOcc]
        · intro r' pid'
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [hne, ghostCursorCfg]
          · have hneA : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
            simp only [Function.update_of_ne hneA, updateGhost, h, ↓reduceIte]; exact hm.pc_cta r' pid'
        · intro a hnone
          have hneA : a ≠ cta r pid := by intro heq; subst heq; simp at hnone
          simp only [Function.update_of_ne hneA]; exact hm.pc_other a hnone
    · -- Fire step (`b = true`)
      have hcur : c.pc (cta r pid) = (tsStepNext P cfg r pid pc).cursor := by
        rw [hm.pc_cta r pid, hpc]; rfl
      have hmkFire : ∀ (e : Emission) (cont : List (Option MemCell) → TSPC)
          (mem' : DistState) (v : Option MemCell) (u' : List (Addr × Nat)),
          tsStepNext P cfg r pid pc = .emitGroup e [] cont →
          Fire (tsLaunchCfg P cfg w) c.toMachine e mem' c.pending v →
          (∀ t, e.event ≠ .initiate t) →
          (∀ q, mem'.cell q = .of .nat (simLookup base u' q)) →
          ∃ c', step (tsLaunchCfg P cfg w) c (.agent (cta r pid)) c' ∧
            SimMatches P cfg base
              { updates := u',
                pc := updateGhost s.pc r pid (some (cont [v], Bool.false)),
                revLog := .issued r pid e :: s.revLog } c' := by
        intro e cont mem' v u' hne hfire hnoInit hmem'
        have atPC : c.pc (cta r pid) = some (.waiting e [] cont) := by rw [hcur, hne]; rfl
        have hacc := tsStepNext_accessible_cfg P cfg r pid pc hne
        have hact := (tsStepNext_emits_self P cfg r pid pc hne).2.1
        have hown : ∀ x ∈ [e], x.actor.within (cta r pid) := by
          intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_self _
        have havail : ∀ ak p m, (ak, p, m) ∈ e.event.accesses → ¬ InFlight c.toMachine.trace p :=
          fun _ p _ _ => not_inFlight_sim hm.no_init p
        have hord : ¬ PendingFence c.toMachine e := not_pendingFence_sim hm.pending_empty e
        refine ⟨_, .fire atPC hown (.cons hacc havail hord hfire (.nil _)),
          hm.pending_empty, noInit_append_sim hm.no_init hnoInit, hmem',
          by simp [hm.hist_eq, SimEv.toOcc], ?_, ?_⟩
        · intro r' pid'
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [ghostCursorCfg]
          · have hneA : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
            simp only [Function.update_of_ne hneA, updateGhost, h, ↓reduceIte]; exact hm.pc_cta r' pid'
        · intro a hnone
          have hneA : a ≠ cta r pid := by intro heq; subst heq; simp at hnone
          simp only [Function.update_of_ne hneA]; exact hm.pc_other a hnone
      dsimp only at hstep
      cases pc with
      | done => cases hstep
      | exLoadSplit idx | exLoadOff idx _ | scanLoad _ _ | pullLoadSplit _ | pullLoadSrcOff _ _
      | pullLoadLocalOff _ _ _ | pullRowLoad _ _ _ _ _ | wbLoad _ =>
        simp only [Option.some.injEq] at hstep; subst hstep
        simpa [hm.mem_eq, decodeNatRes_of_nat, decodeCellRes_some] using
          hmkFire _ _ c.mem (some (c.mem.cell _)) s.updates rfl (.load _ _ _) (fun _ h => by cases h) hm.mem_eq
      | exStoreSplit _ _ _ | exStoreOff _ _ | metaRel _ | scanStore _ _ _ | compRel _ =>
        simp only [Option.some.injEq] at hstep; subst hstep
        exact hmkFire _ _ (w.put c.mem _ _) none _ rfl (.store _ _ _ _) (fun _ h => by cases h)
          (mem_put_matches hm.mem_eq _ _)
      | gridArr0 =>
        simp only [Option.some.injEq] at hstep; subst hstep
        have hm' := mem_put_matches (w := w) hm.mem_eq (gridBarCell r.val 0) (simLookup base s.updates (gridBarCell r.val 0) + 1)
        have hadd : addOne (c.mem.cell (gridBarCell r.val 0)) =
            .of .nat (simLookup base s.updates (gridBarCell r.val 0) + 1) := by
          rw [hm.mem_eq]; rfl
        exact hmkFire _ _ (w.put c.mem _ (addOne (c.mem.cell _))) (some (c.mem.cell _)) _ rfl
          (.update _ _ _ _) (fun _ h => by cases h) (by rw [hadd]; exact hm')
      | gridArr1 =>
        simp only [Option.some.injEq] at hstep; subst hstep
        have hm' := mem_put_matches (w := w) hm.mem_eq (gridBarCell r.val 1) (simLookup base s.updates (gridBarCell r.val 1) + 1)
        have hadd : addOne (c.mem.cell (gridBarCell r.val 1)) =
            .of .nat (simLookup base s.updates (gridBarCell r.val 1) + 1) := by
          rw [hm.mem_eq]; rfl
        exact hmkFire _ _ (w.put c.mem _ (addOne (c.mem.cell _))) (some (c.mem.cell _)) _ rfl
          (.update _ _ _ _) (fun _ h => by cases h) (by rw [hadd]; exact hm')
      | metaWait peer =>
        dsimp only at hstep
        by_cases hval : simLookup base s.updates (metaFlagCell r.val peer) = 1
        · simp only [hval, ↓reduceIte, Option.some.injEq] at hstep; subst hstep
          have hcnt : c.toMachine.count? (tsLaunchCfg P cfg w).initialCount (.word (metaFlagCell r.val peer)) = some 1 := by
            simp [Machine.count?, hm.mem_eq, hval]
          exact hmkFire _ _ c.mem (some (.of .nat 1)) s.updates rfl
            (.wait _ _ _ _ _ 1 hcnt rfl) (fun _ h => by cases h) hm.mem_eq
        · simp only [hval, ↓reduceIte] at hstep; cases hstep
      | gridWait0 =>
        dsimp only at hstep
        by_cases hval : simLookup base s.updates (gridBarCell r.val 0) = 2
        · simp only [hval, ↓reduceIte, Option.some.injEq] at hstep; subst hstep
          have hcnt : c.toMachine.count? (tsLaunchCfg P cfg w).initialCount (.word (gridBarCell r.val 0)) = some 2 := by
            simp [Machine.count?, hm.mem_eq, hval]
          exact hmkFire _ _ c.mem (some (.of .nat 2)) s.updates rfl
            (.wait _ _ _ _ _ 2 hcnt rfl) (fun _ h => by cases h) hm.mem_eq
        · simp only [hval, ↓reduceIte] at hstep; cases hstep
      | gridWait1 =>
        dsimp only at hstep
        by_cases hval : simLookup base s.updates (gridBarCell r.val 1) = 2
        · simp only [hval, ↓reduceIte, Option.some.injEq] at hstep; subst hstep
          have hcnt : c.toMachine.count? (tsLaunchCfg P cfg w).initialCount (.word (gridBarCell r.val 1)) = some 2 := by
            simp [Machine.count?, hm.mem_eq, hval]
          exact hmkFire _ _ c.mem (some (.of .nat 2)) s.updates rfl
            (.wait _ _ _ _ _ 2 hcnt rfl) (fun _ h => by cases h) hm.mem_eq
        · simp only [hval, ↓reduceIte] at hstep; cases hstep
      | compWait peer =>
        dsimp only at hstep
        by_cases hval : simLookup base s.updates (compFlagCell r.val peer) = 1
        · simp only [hval, ↓reduceIte, Option.some.injEq] at hstep; subst hstep
          have hcnt : c.toMachine.count? (tsLaunchCfg P cfg w).initialCount (.word (compFlagCell r.val peer)) = some 1 := by
            simp [Machine.count?, hm.mem_eq, hval]
          exact hmkFire _ _ c.mem (some (.of .nat 1)) s.updates rfl
            (.wait _ _ _ _ _ 1 hcnt rfl) (fun _ h => by cases h) hm.mem_eq
        · simp only [hval, ↓reduceIte] at hstep; cases hstep
      | pullRowStore tIdx cnt srcOff localOff i val =>
        cases hread : val.readAs .nat with
        | none => simp [hread] at hstep
        | some v =>
          simp only [hread, Option.some.injEq] at hstep; subst hstep
          have hvalEq : val = .of .nat v := eq_of_readAs_nat hread
          subst hvalEq
          exact hmkFire _ _ (w.put c.mem _ _) none _ rfl (.store _ _ _ _) (fun _ h => by cases h)
            (mem_put_matches hm.mem_eq _ _)
      | wbStore tIdx val =>
        cases hread : val.readAs .nat with
        | none => simp [hread] at hstep
        | some v =>
          simp only [hread, Option.some.injEq] at hstep; subst hstep
          have hvalEq : val = .of .nat v := eq_of_readAs_nat hread
          subst hvalEq
          exact hmkFire _ _ (w.put c.mem _ _) none _ rfl (.store _ _ _ _) (fun _ h => by cases h)
            (mem_put_matches hm.mem_eq _ _)

/-- Multi-step soundness of `simExec` for arbitrary `w : CellWrites`. -/
theorem simExec_sound {W : Nat} (P : Params W) (cfg : TSSyncConfig) (w : CellWrites)
    (base : Addr → Nat) (init : DistState) (hinit : ∀ q, init.cell q = .of .nat (base q))
    {choices : List (Fin W × Fin 2)} {sFinal : SimState W}
    (hexec : simExec P cfg base choices (simInit P) = some sFinal) :
    ∃ sched final,
      Run (tsLaunchCfg P cfg w) ((tsLaunchCfg P cfg w).initial init) sched final ∧
      SimMatches P cfg base sFinal final := by
  have hInitMatch : SimMatches P cfg base (simInit P) ((tsLaunchCfg P cfg w).initial init) := {
    pending_empty := rfl
    no_init := by simp [NoInitiates, Launch.initial]
    mem_eq := hinit
    hist_eq := rfl
    pc_cta := fun r pid => by simp [Launch.initial, tsLaunchCfg, simInit, ghostCursorCfg]
    pc_other := fun a hnone => by simp [Launch.initial, tsLaunchCfg, hnone]
  }
  have go : ∀ (cs : List (Fin W × Fin 2)) (s : SimState W) (c : Config TSPC),
      SimMatches P cfg base s c → simExec P cfg base cs s = some sFinal →
      ∃ sched final, Run (tsLaunchCfg P cfg w) c sched final ∧ SimMatches P cfg base sFinal final := by
    intro cs
    induction cs with
    | nil =>
      intro s c hm h
      simp only [simExec, Option.some.injEq] at h; subst h
      exact ⟨[], c, .nil c, hm⟩
    | cons hd tl ih =>
      intro s c hm h
      rcases hd with ⟨r, pid⟩
      simp only [simExec] at h
      cases hs1 : simStep P cfg base r pid s with
      | none => rw [hs1] at h; cases h
      | some s1 =>
        rw [hs1] at h
        obtain ⟨c1, st1, hm1⟩ := simStep_sound P cfg w base hm hs1
        obtain ⟨sched', final, run', hm'⟩ := ih s1 c1 hm1 h
        exact ⟨.agent (cta r pid) :: sched', final, .cons st1 run', hm'⟩
  exact go choices (simInit P) _ hInitMatch hexec

private theorem all_none_complete {W : Nat} {P : Params W} {cfg : TSSyncConfig} {base : Addr → Nat}
    {s : SimState W} {c : Config TSPC} (hm : SimMatches P cfg base s c)
    (hall : ∀ r : Fin W, ∀ pid : Fin 2, s.pc r pid = none) :
    Complete c := by
  refine ⟨fun a => ?_, fun o ho => by rw [hm.pending_empty] at ho; cases ho⟩
  cases hc : ctaOf W a with
  | none => exact hm.pc_other a hc
  | some rp =>
    have haEq := ctaOf_eq_some hc; subst haEq
    rw [hm.pc_cta rp.1 rp.2, hall rp.1 rp.2]; rfl

/-! ## 4. Negative Control 1: `skipGridWait0Cfg` (CTA 1 reads `local_split_offset` before `grid_barrier[0]` wait) -/

/-- Race prefix for `skipGridWait0Cfg`:
- Rank 1 CTA 0 completes exchange (`4*4*2 = 32` steps) + `metaRel` (`2*2 = 4` steps) = 36 steps.
- Rank 0 CTA 0 completes exchange (32) + `metaRel` (4) + `metaWait` (4) + `scanLoad 0`/`scanStore 0` (4)
  + `scanLoad 1`/`scanStore 1` (4) = 48 steps, stopping IMMEDIATELY after writing `localOffCell 0 1 := 1`!
- Rank 0 CTA 1 (`gridWait0 = false`) runs `gridArr0` (2) + `pullLoadSplit 0` (2) + `pullLoadSrcOff 0` (2)
  + `pullLoadLocalOff 0` (2) = 8 steps, reading `localOffCell 0 1` with no synchronizing wait! -/
def skipGridWait0RaceSched : List (Fin 2 × Fin 2) :=
  rep 1 0 36 ++ rep 0 0 48 ++ rep 0 1 8

/-- Complete schedule for `skipGridWait0Cfg` producing stale-offset corruption:
- Rank 1 CTA 0 runs exchange (32) + `metaRel` (4) = 36 steps.
- Rank 0 CTA 0 runs exchange (32) + `metaRel` (4) + `metaWait` (4) = 40 steps (BEFORE scan!).
- Rank 0 CTA 1 (`gridWait0 = false`) runs `gridArr0` (2) + task 0 (`k = 1`, `cnt = 1`: reads STALE
  `local_split_offset[0, 1] = 0`, writes `send_data[0, 1] = 11` into `recv_data[0, 0]`!) (10)
  + task 1 (`k = 3`, `cnt = 0`) (6) + `gridArr1` (2) = 20 steps!
- Rank 0 CTA 0 resumes and runs scan (16) + `gridArr0` (2) + `gridWait0` (2) + task 0 (`k = 0`, `cnt = 1`:
  OVERWRITES `recv_data[0, 0] := 10`!) (10) + task 1 (`k = 2`, `cnt = 1`: writes `recv_data[0, 2] := 20`) (10)
  + `gridArr1` (2) + `gridWait1` (2) + `wb` (8) + `compRel` (4) = 56 steps!
- Rank 0 CTA 1 finishes `gridWait1` (2) + `wb` (8) + `done` (1) = 11 steps.
- Rank 1 CTA 0 runs `metaWait` (4) + scan (16) + `gridArr0` (2) = 22 steps.
- Rank 1 CTA 1 runs `gridArr0` (2) + task 0 (`k = 1`, `cnt = 1`) (10) + task 1 (`k = 3`, `cnt = 0`) (6)
  + `gridArr1` (2) = 20 steps.
- Rank 1 CTA 0 finishes `gridWait0` (2) + task 0 (`k = 0`, `cnt = 0`) (6) + task 1 (`k = 2`, `cnt = 1`) (10)
  + `gridArr1` (2) + `gridWait1` (2) + `wb` (8) + `compRel` (4) + `compWait` (4) + `done` (1) = 39 steps.
- Rank 1 CTA 1 finishes `gridWait1` (2) + `wb` (8) + `done` (1) = 11 steps.
- Rank 0 CTA 0 finishes `compWait` (4) + `done` (1) = 5 steps. -/
def skipGridWait0CompleteSched : List (Fin 2 × Fin 2) :=
  rep 1 0 36 ++ rep 0 0 40 ++ rep 0 1 20 ++ rep 0 0 56 ++ rep 0 1 11 ++
  rep 1 0 22 ++ rep 1 1 20 ++ rep 1 0 39 ++ rep 1 1 11 ++ rep 0 0 5

private def isPlainStoreNat (r p : Fin 2) (q : Addr) (v : Nat) : SimEv 2 → Bool
  | .issued a b ⟨act, .access .store addr .plain, .store c⟩ =>
    decide (a = r ∧ b = p ∧ act = cta (W := 2) r p ∧ addr = q ∧ c.readAs .nat = some v)
  | _ => Bool.false

private def isPlainLoad (r p : Fin 2) (q : Addr) : SimEv 2 → Bool
  | .issued a b ⟨act, .access .load addr .plain, .noValue⟩ =>
    decide (a = r ∧ b = p ∧ act = cta (W := 2) r p ∧ addr = q)
  | _ => Bool.false

private theorem eq_of_isPlainStoreNat {r p : Fin 2} {q : Addr} {v : Nat} {ev : SimEv 2}
    (h : isPlainStoreNat r p q v ev = Bool.true) :
    ev = .issued r p ⟨cta (W := 2) r p, .access .store q .plain, .store (.of .nat v)⟩ := by
  cases ev with
  | seg _ _ => simp [isPlainStoreNat] at h
  | issued a b em =>
    rcases em with ⟨act, evk, d⟩
    cases evk <;> try (simp [isPlainStoreNat] at h; done)
    rename_i ak addr m
    cases ak <;> cases m <;> try (simp [isPlainStoreNat] at h; done)
    cases d <;> try (simp [isPlainStoreNat] at h; done)
    rename_i c
    simp only [isPlainStoreNat, decide_eq_true_eq] at h
    obtain ⟨rfl, rfl, rfl, rfl, hread⟩ := h
    rw [eq_of_readAs_nat hread]

private theorem eq_of_isPlainLoad {r p : Fin 2} {q : Addr} {ev : SimEv 2}
    (h : isPlainLoad r p q ev = Bool.true) :
    ev = .issued r p ⟨cta (W := 2) r p, .access .load q .plain, .noValue⟩ := by
  cases ev with
  | seg _ _ => simp [isPlainLoad] at h
  | issued a b em =>
    rcases em with ⟨act, evk, d⟩
    cases evk <;> try (simp [isPlainLoad] at h; done)
    rename_i ak addr m
    cases ak <;> cases m <;> try (simp [isPlainLoad] at h; done)
    cases d <;> try (simp [isPlainLoad] at h; done)
    simp only [isPlainLoad, decide_eq_true_eq] at h
    obtain ⟨rfl, rfl, rfl, rfl⟩ := h
    rfl

private def checkRaceLog (cfg : TSSyncConfig) (sched : List (Fin 2 × Fin 2))
    (i1 i2 : Nat) (r1 p1 r2 p2 : Fin 2) (q : Addr) (v : Nat) : Bool :=
  match simExec fixtureParams cfg fixtureInitNat sched (simInit fixtureParams) with
  | none => Bool.false
  | some sR =>
    let log := sR.revLog.reverse
    match log[i1]?, log[i2]? with
    | some ev1, some ev2 =>
      isPlainStoreNat r1 p1 q v ev1 && isPlainLoad r2 p2 q ev2 &&
        (log.drop (i1 + 1)).all (fun ev => decide (ev.actor ≠ (r1, p1)))
    | _, _ => Bool.false

private theorem of_checkRaceLog {cfg : TSSyncConfig} {sched : List (Fin 2 × Fin 2)}
    {i1 i2 : Nat} {r1 p1 r2 p2 : Fin 2} {q : Addr} {v : Nat}
    (h : checkRaceLog cfg sched i1 i2 r1 p1 r2 p2 q v = Bool.true) :
    ∃ sR, simExec fixtureParams cfg fixtureInitNat sched (simInit fixtureParams) = some sR ∧
      sR.revLog.reverse[i1]? = some (.issued r1 p1 ⟨cta (W := 2) r1 p1, .access .store q .plain, .store (.of .nat v)⟩) ∧
      sR.revLog.reverse[i2]? = some (.issued r2 p2 ⟨cta (W := 2) r2 p2, .access .load q .plain, .noValue⟩) ∧
      (sR.revLog.reverse.drop (i1 + 1)).all (fun ev => decide (ev.actor ≠ (r1, p1))) = Bool.true := by
  unfold checkRaceLog at h
  cases hex : simExec fixtureParams cfg fixtureInitNat sched (simInit fixtureParams) with
  | none => rw [hex] at h; cases h
  | some sR =>
    rw [hex] at h; dsimp only at h
    cases h1 : sR.revLog.reverse[i1]? with
    | none => rw [h1] at h; cases h
    | some ev1 =>
      rw [h1] at h
      cases h2 : sR.revLog.reverse[i2]? with
      | none => rw [h2] at h; cases h
      | some ev2 =>
        rw [h2] at h
        simp only [Bool.and_eq_true] at h
        obtain ⟨⟨h1b, h2b⟩, hdrop⟩ := h
        rw [eq_of_isPlainStoreNat h1b] at h1
        rw [eq_of_isPlainLoad h2b] at h2
        exact ⟨sR, rfl, h1, h2, hdrop⟩

private def checkCompleteVal (cfg : TSSyncConfig) (sched : List (Fin 2 × Fin 2))
    (q : Addr) (v : Nat) : Bool :=
  match simExec fixtureParams cfg fixtureInitNat sched (simInit fixtureParams) with
  | none => Bool.false
  | some sF =>
    decide (sF.pc 0 0 = none ∧ sF.pc 0 1 = none ∧ sF.pc 1 0 = none ∧ sF.pc 1 1 = none ∧
      simLookup fixtureInitNat sF.updates q = v)

private theorem of_checkCompleteVal {cfg : TSSyncConfig} {sched : List (Fin 2 × Fin 2)}
    {q : Addr} {v : Nat} (h : checkCompleteVal cfg sched q v = Bool.true) :
    ∃ sF, simExec fixtureParams cfg fixtureInitNat sched (simInit fixtureParams) = some sF ∧
      (∀ r : Fin 2, ∀ pid : Fin 2, sF.pc r pid = none) ∧
      simLookup fixtureInitNat sF.updates q = v := by
  unfold checkCompleteVal at h
  cases hex : simExec fixtureParams cfg fixtureInitNat sched (simInit fixtureParams) with
  | none => rw [hex] at h; cases h
  | some sF =>
    rw [hex] at h; simp only [decide_eq_true_eq] at h
    obtain ⟨h00, h01, h10, h11, hv⟩ := h
    refine ⟨sF, rfl, fun r pid => ?_, hv⟩
    fin_cases r <;> fin_cases pid
    · exact h00
    · exact h01
    · exact h10
    · exact h11

private theorem simExec_skipGridWait0Race_some :
    ∃ sR, simExec fixtureParams skipGridWait0Cfg fixtureInitNat skipGridWait0RaceSched (simInit fixtureParams) = some sR ∧
      sR.revLog.reverse[83]? = some (.issued 0 0 ⟨cta (W := 2) 0 0, .access .store (localOffCell 0 1) .plain, .store (.of .nat 1)⟩) ∧
      sR.revLog.reverse[91]? = some (.issued 0 1 ⟨cta (W := 2) 0 1, .access .load (localOffCell 0 1) .plain, .noValue⟩) ∧
      (sR.revLog.reverse.drop 84).all (fun ev => decide (ev.actor ≠ (0, 0))) = Bool.true :=
  of_checkRaceLog (by set_option maxRecDepth 4096 in rfl)

/-- Reading `local_split_offset` before `grid_barrier[0]` wait produces a concrete `DataRace` on
`localOffCell 0 1` (`¬ DRF`, `¬ Safe`), for every `w : CellWrites`. -/
theorem skipGridWait0_dataRace (w : CellWrites) :
    ∃ sched final,
      Run (tsLaunchCfg fixtureParams skipGridWait0Cfg w)
          ((tsLaunchCfg fixtureParams skipGridWait0Cfg w).initial fixtureInit) sched final ∧
      DataRace (tsLaunchCfg fixtureParams skipGridWait0Cfg w) final.history := by
  obtain ⟨sR, hexec, h83, h91, hdrop⟩ := simExec_skipGridWait0Race_some
  obtain ⟨sched, final, run, hm⟩ :=
    simExec_sound fixtureParams skipGridWait0Cfg w fixtureInitNat fixtureInit (fun _ => rfl) hexec
  refine ⟨sched, final, run, 83, 91,
    .issued (cta (W := 2) 0 0) ⟨cta (W := 2) 0 0, .access .store (localOffCell 0 1) .plain, .store (.of .nat 1)⟩,
    .issued (cta (W := 2) 0 1) ⟨cta (W := 2) 0 1, .access .load (localOffCell 0 1) .plain, .noValue⟩,
    localOffCell 0 1, .store, .load, .plain, .plain, by omega, ?_, ?_, ?_, ?_, Or.inl rfl,
    by simp [Mode.AtomicFor], ?_⟩
  · rw [hm.hist_eq, List.getElem?_map, h83]; rfl
  · rw [hm.hist_eq, List.getElem?_map, h91]; rfl
  · simp [Occurrence.access, Event.accesses]
  · simp [Occurrence.access, Event.accesses]
  · apply no_hb_from_last_plain (by rw [hm.hist_eq, List.getElem?_map, h83]; rfl)
    intro k occ hk hget hprog
    rw [hm.hist_eq, List.getElem?_map] at hget
    cases hrev : sR.revLog.reverse[k]? with
    | none => rw [hrev] at hget; cases hget
    | some ev =>
      rw [hrev] at hget; simp only [Option.map_some, Option.some.injEq] at hget; subst hget
      have hmem : ev ∈ sR.revLog.reverse.drop 84 := by
        rw [List.mem_iff_getElem?]
        refine ⟨k - 84, ?_⟩
        rw [List.getElem?_drop]; have : 84 + (k - 84) = k := by omega
        rw [this]; exact hrev
      have hne := List.all_eq_true.mp hdrop ev hmem
      simp only [decide_eq_true_eq] at hne
      rw [SimEv.toOcc_program?] at hprog
      simp only [Option.some.injEq] at hprog
      obtain ⟨h1, h2⟩ := cta_inj hprog
      exact hne (Prod.ext h1 h2)

theorem skipGridWait0_not_drf (w : CellWrites) :
    ¬ DRF (tsLaunchCfg fixtureParams skipGridWait0Cfg w) fixtureInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := skipGridWait0_dataRace w
  exact hdrf sched final run hrace

theorem skipGridWait0_not_safe (w : CellWrites) :
    ¬ Safe (tsLaunchCfg fixtureParams skipGridWait0Cfg w) fixtureInit :=
  fun hsafe => skipGridWait0_not_drf w hsafe.2.1

private theorem simExec_skipGridWait0Complete_some :
    ∃ sF, simExec fixtureParams skipGridWait0Cfg fixtureInitNat skipGridWait0CompleteSched (simInit fixtureParams) = some sF ∧
      (∀ r : Fin 2, ∀ pid : Fin 2, sF.pc r pid = none) ∧
      simLookup fixtureInitNat sF.updates (recvCell 0 1) = 0 :=
  of_checkCompleteVal (by set_option maxRecDepth 4096 in rfl)

/-- Reading `local_split_offset` before `grid_barrier[0]` wait also admits a **complete** run that
writes the wrong output (`recv_data[0, 1] = 0 ≠ 11 = send_data[0, 1]`), refuting `Delivered`,
signed S7 `AllToAllV`, `TSPost`, and `ImplementsAll`. -/
theorem skipGridWait0_stale_wrong_output (w : CellWrites) :
    ∃ sched final,
      Run (tsLaunchCfg fixtureParams skipGridWait0Cfg w)
          ((tsLaunchCfg fixtureParams skipGridWait0Cfg w).initial fixtureInit) sched final ∧
      Complete final ∧
      final.mem.cell (recvCell 0 1) = .of .nat 0 ∧
      fixtureInit.cell (sendCell 0 1) = .of .nat 11 ∧
      ¬ Delivered fixtureParams fixtureInit final.mem ∧
      ¬ AllToAllV (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 1)
          (view 2 (fun c => (c.readAs .nat).getD 0) fixtureInit "send_data")
          (view 2 (fun c => (c.readAs .nat).getD 0) final.mem "recv_data") ∧
      ¬ TSPost fixtureParams fixtureInit final := by
  obtain ⟨sF, hexec, hdone, hval0⟩ := simExec_skipGridWait0Complete_some
  obtain ⟨sched, final, run, hm⟩ :=
    simExec_sound fixtureParams skipGridWait0Cfg w fixtureInitNat fixtureInit (fun _ => rfl) hexec
  have hcomp : Complete final := all_none_complete hm hdone
  have hrecv0 : final.mem.cell (recvCell 0 1) = .of .nat 0 := by rw [hm.mem_eq, hval0]
  have hsend11 : fixtureInit.cell (sendCell 0 1) = .of .nat 11 := rfl
  have hnotDeliv : ¬ Delivered fixtureParams fixtureInit final.mem := by
    intro hd
    have hEq := hd 0 1 (by decide) 0 (by decide)
    simp only [Fin.val_zero, Nat.add_zero] at hEq
    have hloc : fixtureParams.localOff 0 1 = 1 := by decide
    have hsrc : fixtureParams.route.srcOff fixtureParams.inOff 0 1 = 1 := by decide
    have htp : fixtureParams.route.taskPeer 1 = 0 := by decide
    rw [hloc, hsrc, htp, hrecv0, hsend11] at hEq
    have := congrArg (fun c : MemCell => c.readAs .nat) hEq
    simp at this
  have hnotS7 : ¬ AllToAllV
      (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 1)
      (view 2 (fun c => (c.readAs .nat).getD 0) fixtureInit "send_data")
      (view 2 (fun c => (c.readAs .nat).getD 0) final.mem "recv_data") := by
    intro hall
    have hEq := hall ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ()
    have hro : (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 1).recvOffset
        ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by decide
    have hso : (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 1).sendOffset
        ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by decide
    simp only [view, hro, hso] at hEq
    have hrecv0' : final.mem.cell ⟨.global 0, "recv_data", 1⟩ = .of .nat 0 := hrecv0
    have hsend11' : fixtureInit.cell ⟨.global 0, "send_data", 1⟩ = .of .nat 11 := hsend11
    simp [hrecv0', hsend11'] at hEq
  exact ⟨sched, final, run, hcomp, hrecv0, hsend11, hnotDeliv, hnotS7, fun hp => hnotDeliv hp.1⟩

theorem skipGridWait0_not_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (tsLaunchCfg fixtureParams skipGridWait0Cfg w) fixtureInit
        (TSPost fixtureParams fixtureInit) := by
  intro himpl
  obtain ⟨sched, final, run, hcomp, _, _, _, _, hnotPost⟩ := skipGridWait0_stale_wrong_output w
  exact hnotPost (himpl.2 sched final run hcomp)

/-! ## 5. Negative Control 2: `skipMetaWaitCfg` (CTA 0 reads `out_splits` before `meta_flags` wait) -/

/-- Race prefix for `skipMetaWaitCfg`:
- Under `rankInRow = false, W = 2, E = 2`, rank 1 CTA 0 visits `idx = 0` (`exPeer 1 0 = 0`,
  `exDst 1 0 = 2`, `exLd 1 0 = 0`), running `exLoadSplit 0` (2) + `exLoadOff 0` (2) +
  `exStoreSplit 0` (2) = 6 steps total, stopping IMMEDIATELY after writing
  `outSplitsCell 0 2 := 1` (at index 5).
- Rank 0 CTA 0 (`metaWait = false`) runs exchange (32) + `metaRel` (4) + `scanLoad 0`/`scanStore 0` (4)
  + `scanLoad 1`/`scanStore 1` (4) + `scanLoad 2` (2) = 46 steps, reading `outSplitsCell 0 2` (at
  index 51) with no `metaWait`! -/
def skipMetaWaitRaceSched : List (Fin 2 × Fin 2) :=
  rep 1 0 6 ++ rep 0 0 46

/-- Complete schedule for `skipMetaWaitCfg` producing stale-offset corruption (missed tokens):
- Rank 0 CTA 0 (`metaWait = false`, while rank 1 has not started!) runs exchange (32) + `metaRel` (4)
  + scan (16, reading stale `out_splits[0, 2] = 0`!) + `gridArr0` (2) = 54 steps.
- Rank 0 CTA 1 runs `gridArr0` (2) + `gridWait0` (2) + task 0 (`k = 1`, `cnt = 1`) (10)
  + task 1 (`k = 3`, `cnt = 0`) (6) + `gridArr1` (2) = 22 steps.
- Rank 0 CTA 0 runs `gridWait0` (2) + task 0 (`k = 0`, `cnt = 1`) (10) + task 1 (`k = 2`, STALE `cnt = 0`!) (6)
  + `gridArr1` (2) + `gridWait1` (2) + `wb` (8) + `compRel` (4) = 34 steps!
- Rank 0 CTA 1 finishes `gridWait1` (2) + `wb` (8) + `done` (1) = 11 steps.
- Rank 1 CTA 0 now runs exchange (32) + `metaRel` (4) + scan (16) + `gridArr0` (2) = 54 steps.
- Rank 1 CTA 1 runs `gridArr0` (2) + `gridWait0` (2) + task 0 (`k = 1`, `cnt = 1`) (10)
  + task 1 (`k = 3`, `cnt = 0`) (6) + `gridArr1` (2) = 22 steps.
- Rank 1 CTA 0 runs `gridWait0` (2) + task 0 (`k = 0`, `cnt = 0`) (6) + task 1 (`k = 2`, `cnt = 1`) (10)
  + `gridArr1` (2) + `gridWait1` (2) + `wb` (8) + `compRel` (4) + `compWait` (4) + `done` (1) = 39 steps.
- Rank 1 CTA 1 finishes `gridWait1` (2) + `wb` (8) + `done` (1) = 11 steps.
- Rank 0 CTA 0 finishes `compWait` (4) + `done` (1) = 5 steps. -/
def skipMetaWaitCompleteSched : List (Fin 2 × Fin 2) :=
  rep 0 0 54 ++ rep 0 1 22 ++ rep 0 0 34 ++ rep 0 1 11 ++
  rep 1 0 54 ++ rep 1 1 22 ++ rep 1 0 39 ++ rep 1 1 11 ++ rep 0 0 5

private theorem simExec_skipMetaWaitRace_some :
    ∃ sR, simExec fixtureParams skipMetaWaitCfg fixtureInitNat skipMetaWaitRaceSched (simInit fixtureParams) = some sR ∧
      sR.revLog.reverse[5]? = some (.issued 1 0 ⟨cta (W := 2) 1 0, .access .store (outSplitsCell 0 2) .plain, .store (.of .nat 1)⟩) ∧
      sR.revLog.reverse[51]? = some (.issued 0 0 ⟨cta (W := 2) 0 0, .access .load (outSplitsCell 0 2) .plain, .noValue⟩) ∧
      (sR.revLog.reverse.drop 6).all (fun ev => decide (ev.actor ≠ (1, 0))) = Bool.true :=
  of_checkRaceLog (by set_option maxRecDepth 4096 in rfl)

/-- Reading `out_splits` before `meta_flags` wait produces a concrete cross-rank `DataRace` on
`outSplitsCell 0 2` (`¬ DRF`, `¬ Safe`), for every `w : CellWrites`. -/
theorem skipMetaWait_dataRace (w : CellWrites) :
    ∃ sched final,
      Run (tsLaunchCfg fixtureParams skipMetaWaitCfg w)
          ((tsLaunchCfg fixtureParams skipMetaWaitCfg w).initial fixtureInit) sched final ∧
      DataRace (tsLaunchCfg fixtureParams skipMetaWaitCfg w) final.history := by
  obtain ⟨sR, hexec, h5, h51, hdrop⟩ := simExec_skipMetaWaitRace_some
  obtain ⟨sched, final, run, hm⟩ :=
    simExec_sound fixtureParams skipMetaWaitCfg w fixtureInitNat fixtureInit (fun _ => rfl) hexec
  refine ⟨sched, final, run, 5, 51,
    .issued (cta (W := 2) 1 0) ⟨cta (W := 2) 1 0, .access .store (outSplitsCell 0 2) .plain, .store (.of .nat 1)⟩,
    .issued (cta (W := 2) 0 0) ⟨cta (W := 2) 0 0, .access .load (outSplitsCell 0 2) .plain, .noValue⟩,
    outSplitsCell 0 2, .store, .load, .plain, .plain, by omega, ?_, ?_, ?_, ?_, Or.inl rfl,
    by simp [Mode.AtomicFor], ?_⟩
  · rw [hm.hist_eq, List.getElem?_map, h5]; rfl
  · rw [hm.hist_eq, List.getElem?_map, h51]; rfl
  · simp [Occurrence.access, Event.accesses]
  · simp [Occurrence.access, Event.accesses]
  · apply no_hb_from_last_plain (by rw [hm.hist_eq, List.getElem?_map, h5]; rfl)
    intro k occ hk hget hprog
    rw [hm.hist_eq, List.getElem?_map] at hget
    cases hrev : sR.revLog.reverse[k]? with
    | none => rw [hrev] at hget; cases hget
    | some ev =>
      rw [hrev] at hget; simp only [Option.map_some, Option.some.injEq] at hget; subst hget
      have hmem : ev ∈ sR.revLog.reverse.drop 6 := by
        rw [List.mem_iff_getElem?]
        refine ⟨k - 6, ?_⟩
        rw [List.getElem?_drop]; have : 6 + (k - 6) = k := by omega
        rw [this]; exact hrev
      have hne := List.all_eq_true.mp hdrop ev hmem
      simp only [decide_eq_true_eq] at hne
      rw [SimEv.toOcc_program?] at hprog
      simp only [Option.some.injEq] at hprog
      obtain ⟨h1, h2⟩ := cta_inj hprog
      exact hne (Prod.ext h1 h2)

theorem skipMetaWait_not_drf (w : CellWrites) :
    ¬ DRF (tsLaunchCfg fixtureParams skipMetaWaitCfg w) fixtureInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := skipMetaWait_dataRace w
  exact hdrf sched final run hrace

theorem skipMetaWait_not_safe (w : CellWrites) :
    ¬ Safe (tsLaunchCfg fixtureParams skipMetaWaitCfg w) fixtureInit :=
  fun hsafe => skipMetaWait_not_drf w hsafe.2.1

private theorem simExec_skipMetaWaitComplete_some :
    ∃ sF, simExec fixtureParams skipMetaWaitCfg fixtureInitNat skipMetaWaitCompleteSched (simInit fixtureParams) = some sF ∧
      (∀ r : Fin 2, ∀ pid : Fin 2, sF.pc r pid = none) ∧
      simLookup fixtureInitNat sF.updates (recvCell 0 2) = 0 :=
  of_checkCompleteVal (by set_option maxRecDepth 4096 in rfl)

/-- Reading `out_splits` before `meta_flags` wait also admits a **complete** run that misses
rank 1's token (`recv_data[0, 2] = 0 ≠ 20 = send_data[1, 0]`), refuting `Delivered`, signed S7
`AllToAllV`, `TSPost`, and `ImplementsAll`. -/
theorem skipMetaWait_stale_wrong_output (w : CellWrites) :
    ∃ sched final,
      Run (tsLaunchCfg fixtureParams skipMetaWaitCfg w)
          ((tsLaunchCfg fixtureParams skipMetaWaitCfg w).initial fixtureInit) sched final ∧
      Complete final ∧
      final.mem.cell (recvCell 0 2) = .of .nat 0 ∧
      fixtureInit.cell (sendCell 1 0) = .of .nat 20 ∧
      ¬ Delivered fixtureParams fixtureInit final.mem ∧
      ¬ AllToAllV (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 0)
          (view 2 (fun c => (c.readAs .nat).getD 0) fixtureInit "send_data")
          (view 2 (fun c => (c.readAs .nat).getD 0) final.mem "recv_data") ∧
      ¬ TSPost fixtureParams fixtureInit final := by
  obtain ⟨sF, hexec, hdone, hval0⟩ := simExec_skipMetaWaitComplete_some
  obtain ⟨sched, final, run, hm⟩ :=
    simExec_sound fixtureParams skipMetaWaitCfg w fixtureInitNat fixtureInit (fun _ => rfl) hexec
  have hcomp : Complete final := all_none_complete hm hdone
  have hrecv0 : final.mem.cell (recvCell 0 2) = .of .nat 0 := by rw [hm.mem_eq, hval0]
  have hsend20 : fixtureInit.cell (sendCell 1 0) = .of .nat 20 := rfl
  have hnotDeliv : ¬ Delivered fixtureParams fixtureInit final.mem := by
    intro hd
    have hEq := hd 0 2 (by decide) 0 (by decide)
    simp only [Fin.val_zero, Nat.add_zero] at hEq
    have hloc : fixtureParams.localOff 0 2 = 2 := by decide
    have hsrc : fixtureParams.route.srcOff fixtureParams.inOff 0 2 = 0 := by decide
    have htp : fixtureParams.route.taskPeer 2 = 1 := by decide
    rw [hloc, hsrc, htp, hrecv0, hsend20] at hEq
    have := congrArg (fun c : MemCell => c.readAs .nat) hEq
    simp at this
  have hnotS7 : ¬ AllToAllV
      (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 0)
      (view 2 (fun c => (c.readAs .nat).getD 0) fixtureInit "send_data")
      (view 2 (fun c => (c.readAs .nat).getD 0) final.mem "recv_data") := by
    intro hall
    have hEq := hall ⟨1, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ()
    have hro : (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 0).recvOffset
        ⟨0, by decide⟩ ⟨1, by decide⟩ = 2 := by decide
    have hso : (fixtureParams.route.layout fixtureParams.inSplits fixtureParams.inOff fixtureParams.localOff 0).sendOffset
        ⟨1, by decide⟩ ⟨0, by decide⟩ = 0 := by decide
    simp only [view, hro, hso] at hEq
    have hrecv0' : final.mem.cell ⟨.global 0, "recv_data", 2⟩ = .of .nat 0 := hrecv0
    have hsend20' : fixtureInit.cell ⟨.global 1, "send_data", 0⟩ = .of .nat 20 := hsend20
    simp [hrecv0', hsend20'] at hEq
  exact ⟨sched, final, run, hcomp, hrecv0, hsend20, hnotDeliv, hnotS7, fun hp => hnotDeliv hp.1⟩

theorem skipMetaWait_not_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (tsLaunchCfg fixtureParams skipMetaWaitCfg w) fixtureInit
        (TSPost fixtureParams fixtureInit) := by
  intro himpl
  obtain ⟨sched, final, run, hcomp, _, _, _, _, hnotPost⟩ := skipMetaWait_stale_wrong_output w
  exact hnotPost (himpl.2 sched final run hcomp)

/-! ## 6. Axiom and trust-assumption pins -/

#axiomsClean skipGridWait0_dataRace
/--
info: Trust assumptions used by skipGridWait0_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_dataRace

#axiomsClean skipGridWait0_not_drf
/--
info: Trust assumptions used by skipGridWait0_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_not_drf

#axiomsClean skipGridWait0_not_safe
/--
info: Trust assumptions used by skipGridWait0_not_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_not_safe

#axiomsClean skipGridWait0_stale_wrong_output
/--
info: Trust assumptions used by skipGridWait0_stale_wrong_output:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_stale_wrong_output

#axiomsClean skipGridWait0_not_implementsAll
/--
info: Trust assumptions used by skipGridWait0_not_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_not_implementsAll

#axiomsClean skipMetaWait_dataRace
/--
info: Trust assumptions used by skipMetaWait_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_dataRace

#axiomsClean skipMetaWait_not_drf
/--
info: Trust assumptions used by skipMetaWait_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_not_drf

#axiomsClean skipMetaWait_not_safe
/--
info: Trust assumptions used by skipMetaWait_not_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_not_safe

#axiomsClean skipMetaWait_stale_wrong_output
/--
info: Trust assumptions used by skipMetaWait_stale_wrong_output:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_stale_wrong_output

#axiomsClean skipMetaWait_not_implementsAll
/--
info: Trust assumptions used by skipMetaWait_not_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_not_implementsAll

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof
