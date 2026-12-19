import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Correctness

/-!
# K-M.21 (#286): TileScale `all_to_all_vdev_2d_offset_inter_node` — Concrete Fixtures & Negative Controls

Defines:
1. **`fixtureParams` / `fixtureInit` / `fixtureInitZeroInOff`**: concrete 2-node × 2-local-rank
   asymmetric fixture (`maxNumToken = 3, H = 2`) matching `INTER_NODE_2X2_FIXTURE` in
   `all_to_all_vdev_2d_offset_inter_node.py` (used for positive witnesses in `Check.lean` and
   equivalence witnesses in `bench/equiv/moe_vdev_2d_offset_inter_node/`), plus
   `fixtureParamsWrongH` (safe/DRF non-equivalent control for `bench/equiv/`).
2. **`negParams` / `negInit`**: minimal 2-node × 2-local-rank cross-node fixture (`maxNumToken = 1,
   H = 1`, routes `0 → 3` via relay 2, `1 → 0` via relay 1, `2 → 0` via relay 0) with a verified
   kernel-reducible step simulator (`simExec_sound`, zero `native_decide`).
3. **Four negative controls** (all proved for arbitrary `w : CellWrites`, zero `native_decide`,
   `#axiomsClean`, `#print_trust_assumptions: none`):
   - **Control 1 (`skipMetaWaitCfg`, offset-read-before-wait / missing inter-node metadata wait):**
     `skipMetaWait_dataRace` (`¬ DRF`, `¬ Safe`) on `exactRecvSplitsCell 0 0 2` AND
     `skipMetaWait_stale_wrong_output` (`¬ ImplementsAll`: complete run leaves `out_splits[0, 2] = 0`
     and `output[0, 1] = 0 ≠ 30`).
   - **Control 2 (`skipFwdWaitCfg`, missing Hop-2 forward signal wait):**
     `skipFwdWait_dataRace` (`¬ DRF`, `¬ Safe`) on `p.recvDataCell 0 0 3 0` AND
     `skipFwdWait_stale_wrong_output` (`¬ ImplementsAll`: complete run leaves `output[3, 0] = 0 ≠ 14`).
   - **Control 3 (`skipGridWait1Cfg`, missing intra-rank GR2 barrier):**
     `skipGridWait1_dataRace` (`¬ DRF`, `¬ Safe`) on `outSplitsCell 0 1` AND
     `skipGridWait1_stale_wrong_output` (`¬ ImplementsAll`: complete run leaves `output[0, 0] = 0 ≠ 20`).
   - **Control 4 (`gpuScopeCfg`, weakened `.sys → .gpu` cross-rank scope — W6 model counterexample):**
     `gpuScope_dataRace` (`¬ DRF`, `¬ Safe`, `¬ ImplementsAll`) on `exactRecvSplitsCell 0 0 2` even
     when rank 2's `.gpu`-release completes before rank 0's `.gpu`-acquire, because `.gpu` scope
     does not cover distinct ranks (`2 ≠ 0`). Explicitly a **model counterexample** (not a hardware
     observation).
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch

/-! ## 1. Concrete 2-node × 2-local-rank fixtures -/

/-- Concrete asymmetric 2-node × 2-local-rank fixture (`maxNumToken = 3, H = 2`), matching
`INTER_NODE_2X2_FIXTURE` in `all_to_all_vdev_2d_offset_inter_node.py`. -/
def fixtureParams : Params where
  maxNumToken := 3
  H := 2
  count s d :=
    match s.val, d.val with
    | 0, 0 => 1 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 1
    | 1, 0 => 0 | 1, 1 => 1 | 1, 2 => 1 | 1, 3 => 0
    | 2, 0 => 1 | 2, 1 => 1 | 2, 2 => 0 | 2, 3 => 1
    | 3, 0 => 1 | 3, 1 => 0 | 3, 2 => 1 | 3, 3 => 1
    | _, _ => 0

theorem fixtureParams_fitsRelay : fixtureParams.FitsRelay := by
  intro s tn; fin_cases s <;> fin_cases tn <;> decide

theorem fixtureParams_H_pos : 0 < fixtureParams.H := by decide

/-- Safe/DRF non-equivalent variant of `fixtureParams` with `H := 1` (same `count` table, so
`TSPre false fixtureParamsWrongH fixtureInit` holds, yet `outputCell 0 1` receives `30 ≠ 11`). -/
def fixtureParamsWrongH : Params :=
  { fixtureParams with H := 1 }

theorem fixtureParamsWrongH_fitsRelay : fixtureParamsWrongH.FitsRelay := by
  intro s tn; fin_cases s <;> fin_cases tn <;> decide

theorem fixtureParamsWrongH_H_pos : 0 < fixtureParamsWrongH.H := by decide

/-- Natural-number initial memory map for `fixtureInit` (with caller-supplied `in_offsets` so it
satisfies BOTH `TSPre false` and `TSPre true`). -/
def fixtureInitNat (withInOff : Bool) (q : Addr) : Nat :=
  match q.space, q.region.name, q.offset with
  | .global r, "in_splits", d =>
    if hr : r < 4 then if hd : d < 4 then fixtureParams.count ⟨r, hr⟩ ⟨d, hd⟩ else 0 else 0
  | .global r, "in_offsets", d =>
    if withInOff then
      if hr : r < 4 then if hd : d < 4 then fixtureParams.sendOffset ⟨r, hr⟩ ⟨d, hd⟩ else 0 else 0
    else 0
  | .global 0, "input", k => if k < 6 then 10 + k else 0
  | .global 1, "input", k => if k < 4 then 20 + k else 0
  | .global 2, "input", k => if k < 6 then 30 + k else 0
  | .global 3, "input", k => if k < 6 then 40 + k else 0
  | _, _, _ => 0

def fixtureInit : DistState where
  numRanks := 4
  cell q := .of .nat (fixtureInitNat Bool.true q)
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 2 }

def fixtureInitZeroInOff : DistState where
  numRanks := 4
  cell q := .of .nat (fixtureInitNat Bool.false q)
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 2 }

theorem fixtureInit_tsPre (hasInputOff : Bool) : TSPre hasInputOff fixtureParams fixtureInit := by
  refine ⟨fun r d => ?_, fun _ r d => ?_, ⟨fun d s => ⟨?_, ?_⟩, fun rl sn => ?_, fun d lr => ?_, fun r ph _ pid => ?_⟩⟩
  · fin_cases r <;> fin_cases d <;> rfl
  · fin_cases r <;> fin_cases d <;> rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl

theorem fixtureInitZeroInOff_tsPre_false : TSPre Bool.false fixtureParams fixtureInitZeroInOff := by
  refine ⟨fun r d => ?_, (fun h => by cases h), ⟨fun d s => ⟨rfl, rfl⟩, fun rl sn => rfl, fun d lr => rfl, fun r ph _ pid => rfl⟩⟩
  fin_cases r <;> fin_cases d <;> rfl

theorem fixtureInit_wrongH_tsPre_false : TSPre Bool.false fixtureParamsWrongH fixtureInit := by
  refine ⟨fun r d => ?_, (fun h => by cases h), ⟨fun d s => ⟨rfl, rfl⟩, fun rl sn => rfl, fun d lr => rfl, fun r ph _ pid => rfl⟩⟩
  fin_cases r <;> fin_cases d <;> rfl

/-- Minimal 2-node × 2-local-rank cross-node fixture (`maxNumToken = 1, H = 1`) for fast
kernel-reducible negative-control witnesses:
- `0 → 3` (1 token `14`, cross-node via relay 2, pulled by CTA `(3, 0)`),
- `1 → 0` (1 token `20`, intra-node via relay 1, pulled by CTA `(0, 1)`),
- `2 → 0` (1 token `30`, cross-node via relay 0, pulled by CTA `(0, 0)`). -/
def negParams : Params where
  maxNumToken := 1
  H := 1
  count s d :=
    match s.val, d.val with
    | 0, 3 => 1
    | 1, 0 => 1
    | 2, 0 => 1
    | _, _ => 0

theorem negParams_fitsRelay : negParams.FitsRelay := by
  intro s tn; fin_cases s <;> fin_cases tn <;> decide

theorem negParams_H_pos : 0 < negParams.H := by decide

def negInitNat (q : Addr) : Nat :=
  match q.space, q.region.name, q.offset with
  | .global r, "in_splits", d =>
    if hr : r < 4 then if hd : d < 4 then negParams.count ⟨r, hr⟩ ⟨d, hd⟩ else 0 else 0
  | .global r, "in_offsets", d =>
    if hr : r < 4 then if hd : d < 4 then negParams.sendOffset ⟨r, hr⟩ ⟨d, hd⟩ else 0 else 0
  | .global 0, "input", 0 => 14
  | .global 1, "input", 0 => 20
  | .global 2, "input", 0 => 30
  | _, _, _ => 0

def negInit : DistState where
  numRanks := 4
  cell q := .of .nat (negInitNat q)
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 2 }

theorem negInit_tsPre (hasInputOff : Bool) : TSPre hasInputOff negParams negInit := by
  refine ⟨fun r d => ?_, fun _ r d => ?_, ⟨fun d s => ⟨rfl, rfl⟩, fun rl sn => rfl, fun d lr => rfl, fun r ph _ pid => rfl⟩⟩
  · fin_cases r <;> fin_cases d <;> rfl
  · fin_cases r <;> fin_cases d <;> rfl

/-! ## 2. Universal no-HB lemmas (`no_hb_from_last_plain` & `no_crossRank_hb_under_gpuScope`) -/

private theorem transGen_head {α : Type _} {R : α → α → Prop} {a b : α}
    (h : Relation.TransGen R a b) : ∃ c, R a c := by
  induction h with
  | single h1 => exact ⟨_, h1⟩
  | tail _ _ ih => exact ih

/-- If position `i` is a plain access issued by `a`, and no later position `k > i` in `h` has
`program? = some a`, then `i` has no outgoing `DirectHB` edge and therefore no `HB` edge to `j`. -/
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
    rw [hi] at hsrc; simp [Occurrence.event?] at hsrc
    obtain ⟨_, he⟩ := hsrc; subst he; cases hbump
  · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar; rw [hi] at hdel; cases hdel
  · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet; rw [hi] at hdel; cases hdel

private theorem directHB_preserves_rank_of_gpuOnly {P : Type} {l : Launch P} {h : History} {p : Addr}
    (hgpu : ∀ (k : Nat) (occ : Occurrence), h[k]? = some occ →
      (∃ a rs ws, occ = Occurrence.segment a rs ws) ∨
      (∃ (a : Agent) (e : Emission), occ = Occurrence.issued a e ∧ e.actor = a ∧
        ((∃ ak addr, e.event = Event.access ak addr .plain) ∨
         (∃ ak addr ord, e.event = Event.access ak addr (.atomic .gpu ord)) ∨
         (∃ c cmp n ord, e.event = Event.wait c cmp n (.atomic .gpu ord)))))
    {i j : Nat} {x y : Occurrence}
    (hd : DirectHB l h p i j) (hx : h[i]? = some x) (hy : h[j]? = some y) :
    x.owner.rankOf = y.owner.rankOf := by
  obtain ⟨x', y', hx', hy', _, hdisj⟩ := hd
  rw [hx] at hx'; cases hx'
  rw [hy] at hy'; cases hy'
  have hownEq : ∀ (k : Nat) (occ : Occurrence) a, h[k]? = some occ → occ.program? = some a → occ.owner = a := by
    intro k occ a hk hprog
    rcases hgpu k occ hk with ⟨a0, _, _, rfl⟩ | ⟨a0, e0, rfl, hact, _⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hprog; subst hprog; rfl
    · simp only [Occurrence.program?, Option.some.injEq] at hprog; subst hprog; exact hact
  rcases hdisj with
    ⟨a', hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨rel, acq, c, m, hev, hev2, hrel, _, hsync⟩ |
    hcnt | hbar | hquiet
  · rw [hownEq _ x a' hx hpx, hownEq _ y a' hy hpy]
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
    rw [hx] at hsrc
    rcases hgpu _ x hx with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl, _, hcases⟩
    · simp [Occurrence.event?] at hsrc
    · rcases hcases with ⟨_, _, h1⟩ | ⟨_, _, _, h1⟩ | ⟨_, _, _, _, h1⟩ <;> simp [Occurrence.event?, h1] at hsrc
  · rcases hgpu _ x hx with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl, _, hcases⟩
    · simp [Occurrence.event?] at hev
    · rcases hcases with ⟨_, _, h1⟩ | ⟨_, _, _, h1⟩ | ⟨_, _, _, _, h1⟩ <;> simp [Occurrence.event?, h1] at hev
  · rcases hgpu _ x hx with ⟨_, _, _, rfl⟩ | ⟨a1, e1, rfl, _, hcases1⟩
    · simp [Occurrence.event?] at hev
    · rcases hgpu _ y hy with ⟨_, _, _, rfl⟩ | ⟨a2, e2, rfl, _, hcases2⟩
      · simp [Occurrence.event?] at hev2
      · simp only [Occurrence.event?, Option.some.injEq] at hev hev2
        cases hev; cases hev2
        obtain ⟨_, m1, m2, hrel', _, hpairs⟩ := hsync
        rcases hcases1 with ⟨_, _, h1⟩ | ⟨_, _, _, h1⟩ | ⟨_, _, _, _, h1⟩
        · simp [h1, Event.releaseOf?] at hrel'
          obtain ⟨_, _, rfl⟩ := hrel'; cases hpairs
        · simp [h1, Event.releaseOf?] at hrel'
          obtain ⟨_, _, rfl⟩ := hrel'
          cases m2 with
          | plain | shmem _ => cases hpairs
          | atomic sc2 ord2 =>
            simp only [Mode.Pairs, Scope.covers] at hpairs
            exact hpairs.2.2.1
        · simp [h1, Event.releaseOf?] at hrel'
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := hcnt
    rw [hx] at hsrc
    rcases hgpu _ x hx with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl, _, hcases⟩
    · simp [Occurrence.event?] at hsrc
    · rcases hcases with ⟨_, _, h1⟩ | ⟨_, _, _, h1⟩ | ⟨_, _, _, _, h1⟩ <;>
        (simp [Occurrence.event?, h1] at hsrc; obtain ⟨_, he⟩ := hsrc; subst he; cases hbump)
  · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
    rw [hx] at hdel
    rcases hgpu _ x hx with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl, _, _⟩ <;> cases hdel
  · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
    rw [hx] at hdel
    rcases hgpu _ x hx with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl, _, _⟩ <;> cases hdel

/-- **W6 model-counterexample lemma:** if every occurrence in `h` is either `.segment` or `.issued`
with actor = owner and emits only `.plain` or `.atomic .gpu` events (zero `.sys` atomics, zero
transfers/barriers/bumps), then `HB l h p i j` implies `x.owner.rankOf = y.owner.rankOf`.
In particular, no `HB` edge can ever cross between two distinct ranks under `gpuScopeCfg`! -/
theorem hb_preserves_rank_of_gpuOnly {P : Type} {l : Launch P} {h : History} {p : Addr}
    (hgpu : ∀ (k : Nat) (occ : Occurrence), h[k]? = some occ →
      (∃ a rs ws, occ = Occurrence.segment a rs ws) ∨
      (∃ (a : Agent) (e : Emission), occ = Occurrence.issued a e ∧ e.actor = a ∧
        ((∃ ak addr, e.event = Event.access ak addr .plain) ∨
         (∃ ak addr ord, e.event = Event.access ak addr (.atomic .gpu ord)) ∨
         (∃ c cmp n ord, e.event = Event.wait c cmp n (.atomic .gpu ord))))) :
    ∀ {i j : Nat} {x y : Occurrence},
      HB l h p i j → h[i]? = some x → h[j]? = some y →
      x.owner.rankOf = y.owner.rankOf := by
  intro i j x y hhb
  induction hhb generalizing x y with
  | single hd => exact fun hx hy => directHB_preserves_rank_of_gpuOnly hgpu hd hx hy
  | tail _ hstep ih =>
    intro hx hy
    have ⟨z, _, hz, _, _, _⟩ := hstep
    exact (ih hx hz).trans (directHB_preserves_rank_of_gpuOnly hgpu hstep hz hy)

/-! ## 3. Verified computable step simulator for `tsLaunchCfg` (arbitrary `cfg`, `w`) -/

inductive SimEv where
  | seg (r : Fin 4) (pid : Fin 2)
  | issued (r : Fin 4) (pid : Fin 2) (e : Emission)

def SimEv.toOcc : SimEv → Occurrence
  | .seg r pid => .segment (tsCta r pid) ∅ ∅
  | .issued r pid e => .issued (tsCta r pid) e

def SimEv.actor : SimEv → Fin 4 × Fin 2
  | .seg r pid => (r, pid)
  | .issued r pid _ => (r, pid)

theorem SimEv.toOcc_program? (ev : SimEv) :
    ev.toOcc.program? = some (tsCta ev.actor.1 ev.actor.2) := by
  cases ev <;> rfl

def simLookup (base : Addr → Nat) : List (Addr × Nat) → Addr → Nat
  | [], q => base q
  | (p, v) :: rest, q => if q = p then v else simLookup base rest q

/-- Flat 8-slot CTA PC table (O(1) lookup and update, avoiding closure nesting during kernel
reduction). -/
structure SimPCs where
  p00 : Option (TSPC × Bool)
  p01 : Option (TSPC × Bool)
  p10 : Option (TSPC × Bool)
  p11 : Option (TSPC × Bool)
  p20 : Option (TSPC × Bool)
  p21 : Option (TSPC × Bool)
  p30 : Option (TSPC × Bool)
  p31 : Option (TSPC × Bool)

def SimPCs.get (t : SimPCs) (r : Fin 4) (pid : Fin 2) : Option (TSPC × Bool) :=
  match r.val, pid.val with
  | 0, 0 => t.p00 | 0, 1 => t.p01
  | 1, 0 => t.p10 | 1, 1 => t.p11
  | 2, 0 => t.p20 | 2, 1 => t.p21
  | 3, 0 => t.p30 | _, _ => t.p31

def SimPCs.set (t : SimPCs) (r : Fin 4) (pid : Fin 2) (v : Option (TSPC × Bool)) : SimPCs :=
  match r.val, pid.val with
  | 0, 0 => { t with p00 := v } | 0, 1 => { t with p01 := v }
  | 1, 0 => { t with p10 := v } | 1, 1 => { t with p11 := v }
  | 2, 0 => { t with p20 := v } | 2, 1 => { t with p21 := v }
  | 3, 0 => { t with p30 := v } | _, _ => { t with p31 := v }

private theorem SimPCs.get_set_self (t : SimPCs) (r : Fin 4) (pid : Fin 2) (v : Option (TSPC × Bool)) :
    (t.set r pid v).get r pid = v := by
  fin_cases r <;> fin_cases pid <;> rfl

private theorem SimPCs.get_set_ne (t : SimPCs) {r r' : Fin 4} {pid pid' : Fin 2}
    (v : Option (TSPC × Bool)) (hne : r' ≠ r ∨ pid' ≠ pid) :
    (t.set r pid v).get r' pid' = t.get r' pid' := by
  fin_cases r <;> fin_cases pid <;> fin_cases r' <;> fin_cases pid' <;>
    first | rfl | (exfalso; rcases hne with h | h <;> exact h rfl)

structure SimState where
  updates : List (Addr × Nat)
  pc : SimPCs
  revLog : List SimEv

def simInit : SimState where
  updates := []
  pc :=
    { p00 := some (tsStartPC 0, Bool.false), p01 := some (tsStartPC 1, Bool.false),
      p10 := some (tsStartPC 0, Bool.false), p11 := some (tsStartPC 1, Bool.false),
      p20 := some (tsStartPC 0, Bool.false), p21 := some (tsStartPC 1, Bool.false),
      p30 := some (tsStartPC 0, Bool.false), p31 := some (tsStartPC 1, Bool.false) }
  revLog := []

def ghostCursorCfg (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (r : Fin 4) (pid : Fin 2) :
    Option (TSPC × Bool) → Option (Cursor TSPC)
  | none => none
  | some (pc, Bool.false) => some (.ready pc)
  | some (pc, Bool.true) => (tsStepNext hasInputOff cfg p r pid pc).cursor

/-- One computable S4 step of CTA `(r, pid)` under arbitrary `(hasInputOff, cfg, p)`. -/
def simStep (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (base : Addr → Nat)
    (r : Fin 4) (pid : Fin 2) (s : SimState) : Option SimState :=
  match s.pc.get r pid with
  | none => none
  | some (pc, Bool.false) =>
    match tsStepNext hasInputOff cfg p r pid pc with
    | .finish =>
      some { s with pc := s.pc.set r pid none, revLog := .seg r pid :: s.revLog }
    | .emitGroup _ _ _ =>
      some { s with pc := s.pc.set r pid (some (pc, Bool.true)),
                    revLog := .seg r pid :: s.revLog }
  | some (pc, Bool.true) =>
    match tsStepNext hasInputOff cfg p r pid pc with
    | .finish => none
    | .emitGroup e es k =>
      if es.isEmpty then
        match e.event, e.data with
        | .access .load addr _, .noValue =>
          let v := simLookup base s.updates addr
          let nextPC := k [some (.of .nat v)]
          some { s with pc := s.pc.set r pid (some (nextPC, Bool.false)),
                        revLog := .issued r pid e :: s.revLog }
        | .access .store addr _, .store val =>
          match val.readAs .nat with
          | none => none
          | some v =>
            let nextPC := k [none]
            some { updates := (addr, v) :: s.updates,
                   pc := s.pc.set r pid (some (nextPC, Bool.false)),
                   revLog := .issued r pid e :: s.revLog }
        | .wait (.word addr) .eq 1 _, .noValue =>
          if simLookup base s.updates addr = 1 then
            let nextPC := k [some (.of .nat 1)]
            some { s with pc := s.pc.set r pid (some (nextPC, Bool.false)),
                          revLog := .issued r pid e :: s.revLog }
          else none
        | _, _ => none
      else none

def simRunRepeat (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (base : Addr → Nat)
    (r : Fin 4) (pid : Fin 2) : Nat → SimState → Option SimState
  | 0, s => some s
  | n + 1, s =>
    match simStep hasInputOff cfg p base r pid s with
    | none => none
    | some s' => simRunRepeat hasInputOff cfg p base r pid n s'

def simRunBlocks (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (base : Addr → Nat) :
    List (Fin 4 × Fin 2 × Nat) → SimState → Option SimState
  | [], s => some s
  | (r, pid, n) :: rest, s =>
    match simRunRepeat hasInputOff cfg p base r pid n s with
    | none => none
    | some s' => simRunBlocks hasInputOff cfg p base rest s'

def simAllDone (s : SimState) : Bool :=
  s.pc.p00.isNone && s.pc.p01.isNone && s.pc.p10.isNone && s.pc.p11.isNone &&
  s.pc.p20.isNone && s.pc.p21.isNone && s.pc.p30.isNone && s.pc.p31.isNone

def simEvGpuOnly : SimEv → Bool
  | .seg _ _ => Bool.true
  | .issued r pid e =>
    decide (e.actor = tsCta r pid) &&
    match e.event with
    | .access _ _ .plain => Bool.true
    | .access _ _ (.atomic .gpu _) => Bool.true
    | .wait _ _ _ (.atomic .gpu _) => Bool.true
    | _ => Bool.false

private theorem tsStepNext_accessible_cfg (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params)
    (r : Fin 4) (pid : Fin 2) {pc : TSPC} {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff cfg p r pid pc = .emitGroup e [] k) :
    e.event.AccessibleBy tsSymm (tsCta r pid) := by
  cases pc with
  | done => simp [tsStepNext] at hnext
  | _ =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, _⟩ := hnext
    intro ak addr m hacc
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    first
    | exact accessibleAt_local (tsCta r pid) _ (by rw [tsCta_rankOf]; rfl)
    | exact accessibleAt_symm (tsCta r pid) _ ⟨_, rfl⟩ rfl

/-- Matching relation between a computable `SimState` and an S4 `Config TSPC`. -/
def SimMatches (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (base : Addr → Nat)
    (s : SimState) (c : Config TSPC) : Prop :=
  c.pending = [] ∧
  (∀ q, c.mem.cell q = .of .nat (simLookup base s.updates q)) ∧
  (∀ a, c.pc a = match tsCtaOf a with
    | some (r, pid) => ghostCursorCfg hasInputOff cfg p r pid (s.pc.get r pid)
    | none => none) ∧
  c.history = s.revLog.reverse.map SimEv.toOcc ∧
  (∀ occ ∈ c.history, ∀ a t, occ.event? ≠ some (a, Event.initiate t))

private theorem simMatches_init (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params)
    (w : CellWrites) (base : Addr → Nat) (init : DistState)
    (hinit : ∀ q, init.cell q = .of .nat (base q)) :
    SimMatches hasInputOff cfg p base simInit ((tsLaunchCfg hasInputOff cfg p w).initial init) := by
  refine ⟨rfl, fun q => hinit q, fun a => ?_, rfl, fun _ hm => by simp [Launch.initial] at hm⟩
  simp only [Launch.initial, tsLaunchCfg]
  cases hc : tsCtaOf a with
  | none => rfl
  | some rp => rcases rp with ⟨r, pid⟩; fin_cases r <;> fin_cases pid <;> rfl

private theorem not_inFlight_of_sim {h : History}
    (hni : ∀ occ ∈ h, ∀ a t, occ.event? ≠ some (a, Event.initiate t)) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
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

private theorem not_pendingFence_of_nil {P : Type} {c : Config P}
    (hpend : c.pending = []) (e : Emission) : ¬ PendingFence c.toMachine e := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho)

private theorem simStep_sound (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params)
    (w : CellWrites) (base : Addr → Nat) {r : Fin 4} {pid : Fin 2} {s s' : SimState}
    {c : Config TSPC}
    (hm : SimMatches hasInputOff cfg p base s c)
    (hstep : simStep hasInputOff cfg p base r pid s = some s') :
    ∃ c', step (tsLaunchCfg hasInputOff cfg p w) c (.agent (tsCta r pid)) c' ∧
          SimMatches hasInputOff cfg p base s' c' := by
  obtain ⟨hpend, hmem, hpcs, hhist, hni⟩ := hm
  unfold simStep at hstep
  cases hpc : s.pc.get r pid with
  | none => rw [hpc] at hstep; cases hstep
  | some pb =>
    rcases pb with ⟨pc, b⟩
    rw [hpc] at hstep
    have hpcA := hpcs (tsCta r pid)
    simp only [tsCtaOf_tsCta, hpc] at hpcA
    cases b
    · -- Segment step
      simp only [ghostCursorCfg] at hpcA
      have hst : step (tsLaunchCfg hasInputOff cfg p w) c (.agent (tsCta r pid))
          { c with
            mem := c.mem
            history := c.history ++ [.segment (tsCta r pid) ∅ ∅]
            pc := Function.update c.pc (tsCta r pid)
              (tsStepNext hasInputOff cfg p r pid pc).cursor } := by
        simpa [idleSegment, tsLaunchCfg, tsCtaOf_tsCta] using
          step.segment (l := tsLaunchCfg hasInputOff cfg p w) (seg := idleSegment (tsCta r pid)) hpcA
            (by simp [tsLaunchCfg, tsCtaOf_tsCta]) rfl
            (fun _ hm => by simp [idleSegment] at hm) rfl
      dsimp only at hstep
      cases hne : tsStepNext hasInputOff cfg p r pid pc with
      | finish =>
        rw [hne] at hstep; cases hstep
        refine ⟨_, hst, hpend, hmem, fun a' => ?_, ?_, ?_⟩
        · by_cases ha : a' = tsCta r pid
          · subst ha; simp [Function.update_self, tsCtaOf_tsCta, hne, Next.cursor, ghostCursorCfg, SimPCs.get_set_self]
          · simp only [Function.update_of_ne ha]; rw [hpcs a']
            cases hc' : tsCtaOf a' with
            | none => rfl
            | some rp' =>
              have hne' : rp'.1 ≠ r ∨ rp'.2 ≠ pid := by
                by_contra hall; push Not at hall
                have h1 := tsCtaOf_eq_some hc'; rw [hall.1, hall.2] at h1; exact ha h1
              simp [SimPCs.get_set_ne s.pc _ hne']
        · simp [hhist, SimEv.toOcc]
        · intro occ hm' a t hev
          rcases List.mem_append.mp hm' with h1 | h2
          · exact hni occ h1 a t hev
          · rw [List.mem_singleton.mp h2] at hev; simp [Occurrence.event?] at hev
      | emitGroup h0 t0 k0 =>
        rw [hne] at hstep; cases hstep
        refine ⟨_, hst, hpend, hmem, fun a' => ?_, ?_, ?_⟩
        · by_cases ha : a' = tsCta r pid
          · subst ha; simp [Function.update_self, tsCtaOf_tsCta, hne, Next.cursor, ghostCursorCfg, SimPCs.get_set_self]
          · simp only [Function.update_of_ne ha]; rw [hpcs a']
            cases hc' : tsCtaOf a' with
            | none => rfl
            | some rp' =>
              have hne' : rp'.1 ≠ r ∨ rp'.2 ≠ pid := by
                by_contra hall; push Not at hall
                have h1 := tsCtaOf_eq_some hc'; rw [hall.1, hall.2] at h1; exact ha h1
              simp [SimPCs.get_set_ne s.pc _ hne']
        · simp [hhist, SimEv.toOcc]
        · intro occ hm' a t hev
          rcases List.mem_append.mp hm' with h1 | h2
          · exact hni occ h1 a t hev
          · rw [List.mem_singleton.mp h2] at hev; simp [Occurrence.event?] at hev
    · -- Fire step
      simp only [ghostCursorCfg] at hpcA
      dsimp only at hstep
      cases hne : tsStepNext hasInputOff cfg p r pid pc with
      | finish => rw [hne] at hstep; cases hstep
      | emitGroup e es k =>
        rw [hne] at hstep hpcA
        obtain ⟨rfl, hact, _, _, hnoInit⟩ := tsStepNext_emits_self hasInputOff cfg p r pid pc hne
        simp only [List.isEmpty_nil, ↓reduceIte] at hstep
        simp only [Next.cursor] at hpcA
        have hacc : e.event.AccessibleBy (tsLaunchCfg hasInputOff cfg p w).symm e.actor := by
          rw [hact]; exact tsStepNext_accessible_cfg hasInputOff cfg p r pid hne
        have hnotIF : ∀ ak q m, (ak, q, m) ∈ e.event.accesses → ¬ InFlight c.toMachine.trace q :=
          fun _ q _ _ => not_inFlight_of_sim hni q
        have hnotPF : ¬ PendingFence c.toMachine e := not_pendingFence_of_nil hpend e
        have hown : ∀ x ∈ [e], x.actor.within (tsCta r pid) := by
          intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_self _
        have hni' : ∀ occ ∈ c.history ++ [Occurrence.issued (tsCta r pid) e],
            ∀ a t, occ.event? ≠ some (a, Event.initiate t) := by
          intro occ hm' a t hev
          rcases List.mem_append.mp hm' with h1 | h2
          · exact hni occ h1 a t hev
          · rw [List.mem_singleton.mp h2] at hev
            simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
            exact hnoInit t hev.2
        have hpcs' : ∀ (nextPC : TSPC) a',
            Function.update c.pc (tsCta r pid) (some (.ready nextPC)) a' =
              match tsCtaOf a' with
              | some (r', pid') => ghostCursorCfg hasInputOff cfg p r' pid'
                  ((s.pc.set r pid (some (nextPC, Bool.false))).get r' pid')
              | none => none := by
          intro nextPC a'
          by_cases ha : a' = tsCta r pid
          · subst ha; simp [Function.update_self, tsCtaOf_tsCta, ghostCursorCfg, SimPCs.get_set_self]
          · simp only [Function.update_of_ne ha]; rw [hpcs a']
            cases hc' : tsCtaOf a' with
            | none => rfl
            | some rp' =>
              have hne' : rp'.1 ≠ r ∨ rp'.2 ≠ pid := by
                by_contra hall; push Not at hall
                have h1 := tsCtaOf_eq_some hc'; rw [hall.1, hall.2] at h1; exact ha h1
              simp [SimPCs.get_set_ne s.pc _ hne']
        cases e with | mk actor ev data =>
        dsimp only at hact hstep hacc hnotIF hnotPF hown hni' hpcA ⊢
        subst hact
        cases ev with
        | access ak addr m =>
          cases ak with
          | load =>
            cases data with
            | noValue =>
              dsimp only at hstep; cases hstep
              have hfire : Fire (tsLaunchCfg hasInputOff cfg p w) c.toMachine
                  ⟨tsCta r pid, .access .load addr m, .noValue⟩ c.mem c.pending
                  (some (.of .nat (simLookup base s.updates addr))) := by
                rw [← hmem addr]; exact .load _ _ _
              exact ⟨_, .fire hpcA hown (.cons hacc hnotIF hnotPF hfire (.nil _)),
                hpend, hmem, hpcs' _, by simp [hhist, SimEv.toOcc], hni'⟩
            | _ => simp at hstep
          | store =>
            cases data with
            | store val =>
              dsimp only at hstep
              cases hv : val.readAs .nat with
              | none => rw [hv] at hstep; cases hstep
              | some v =>
                rw [hv] at hstep; cases hstep
                have hvalEq : val = .of .nat v := by
                  rcases val with ⟨dt, x⟩
                  simp only [MemCell.readAs] at hv
                  split at hv
                  · rename_i hdt; subst hdt; cases hv; rfl
                  · cases hv
                subst hvalEq
                have hfire : Fire (tsLaunchCfg hasInputOff cfg p w) c.toMachine
                    ⟨tsCta r pid, .access .store addr m, .store (.of .nat v)⟩
                    (w.put c.mem addr (.of .nat v)) c.pending none := .store _ _ _ _
                refine ⟨_, .fire hpcA hown (.cons hacc hnotIF hnotPF hfire (.nil _)),
                  hpend, fun q => ?_, hpcs' _, by simp [hhist, SimEv.toOcc], hni'⟩
                by_cases hq : q = addr
                · subst hq; simp [w.read_same, simLookup]
                · simp [w.read_other _ _ _ _ hq, simLookup, hq, hmem q]
            | _ => simp at hstep
          | update => simp at hstep
        | wait cnt cmp n m =>
          cases cnt with
          | word addr =>
            cases cmp with
            | eq =>
              cases n with
              | zero => simp at hstep
              | succ n' =>
                cases n' with
                | zero =>
                  cases data with
                  | noValue =>
                    dsimp only at hstep
                    by_cases hval1 : simLookup base s.updates addr = 1
                    · rw [if_pos hval1] at hstep; cases hstep
                      have hcnt : c.toMachine.count? (tsLaunchCfg hasInputOff cfg p w).initialCount
                          (.word addr) = some 1 := by simp [Machine.count?, hmem addr, hval1]
                      have hfire : Fire (tsLaunchCfg hasInputOff cfg p w) c.toMachine
                          ⟨tsCta r pid, .wait (.word addr) .eq 1 m, .noValue⟩ c.mem c.pending
                          (some (.of .nat 1)) := .wait _ _ _ _ _ 1 hcnt rfl
                      exact ⟨_, .fire hpcA hown (.cons hacc hnotIF hnotPF hfire (.nil _)),
                        hpend, hmem, hpcs' _, by simp [hhist, SimEv.toOcc], hni'⟩
                    · rw [if_neg hval1] at hstep; cases hstep
                  | _ => simp at hstep
                | succ _ => simp at hstep
            | _ => simp at hstep
          | _ => simp at hstep
        | fence _ | bump _ | initiate _ | complete _ => simp at hstep

private theorem simRunRepeat_sound (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params)
    (w : CellWrites) (base : Addr → Nat) (r : Fin 4) (pid : Fin 2) :
    ∀ (n : Nat) (s sf : SimState) (c : Config TSPC),
      SimMatches hasInputOff cfg p base s c →
      simRunRepeat hasInputOff cfg p base r pid n s = some sf →
      ∃ sched final,
        Run (tsLaunchCfg hasInputOff cfg p w) c sched final ∧
        SimMatches hasInputOff cfg p base sf final
  | 0, s, sf, c, hm, he => by
    simp only [simRunRepeat, Option.some.injEq] at he; subst he
    exact ⟨[], c, .nil c, hm⟩
  | n + 1, s, sf, c, hm, he => by
    simp only [simRunRepeat] at he
    cases hs1 : simStep hasInputOff cfg p base r pid s with
    | none => rw [hs1] at he; cases he
    | some s1 =>
      rw [hs1] at he
      obtain ⟨c1, hst, hm1⟩ := simStep_sound hasInputOff cfg p w base hm hs1
      obtain ⟨sched, final, hrun, hmf⟩ :=
        simRunRepeat_sound hasInputOff cfg p w base r pid n s1 sf c1 hm1 he
      exact ⟨.agent (tsCta r pid) :: sched, final, .cons hst hrun, hmf⟩

private theorem run_append_cfg {P : Type} {l : Launch P} {c1 c2 c3 : Config P}
    {s1 s2 : Schedule} (h1 : Run l c1 s1 c2) (h2 : Run l c2 s2 c3) :
    Run l c1 (s1 ++ s2) c3 := by
  induction h1 with
  | nil _ => exact h2
  | cons hst _ ih => exact .cons hst (ih h2)

theorem simRunBlocks_sound (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (w : CellWrites)
    (base : Addr → Nat) (init : DistState) (hinit : ∀ q, init.cell q = .of .nat (base q))
    (blocks : List (Fin 4 × Fin 2 × Nat)) (sf : SimState)
    (hexec : simRunBlocks hasInputOff cfg p base blocks simInit = some sf) :
    ∃ sched final,
      Run (tsLaunchCfg hasInputOff cfg p w) ((tsLaunchCfg hasInputOff cfg p w).initial init)
        sched final ∧
      SimMatches hasInputOff cfg p base sf final := by
  have go : ∀ (bs : List (Fin 4 × Fin 2 × Nat)) (s sf : SimState) (c : Config TSPC),
      SimMatches hasInputOff cfg p base s c →
      simRunBlocks hasInputOff cfg p base bs s = some sf →
      ∃ sched final,
        Run (tsLaunchCfg hasInputOff cfg p w) c sched final ∧
        SimMatches hasInputOff cfg p base sf final := by
    intro bs
    induction bs with
    | nil =>
      intro s sf c hm he
      simp only [simRunBlocks, Option.some.injEq] at he; subst he
      exact ⟨[], c, .nil c, hm⟩
    | cons blk rest ih =>
      rcases blk with ⟨r, pid, n⟩
      intro s sf c hm he
      simp only [simRunBlocks] at he
      cases hs1 : simRunRepeat hasInputOff cfg p base r pid n s with
      | none => rw [hs1] at he; cases he
      | some s1 =>
        rw [hs1] at he
        obtain ⟨sc1, c1, hr1, hm1⟩ :=
          simRunRepeat_sound hasInputOff cfg p w base r pid n s s1 c hm hs1
        obtain ⟨sc2, final, hr2, hmf⟩ := ih s1 sf c1 hm1 he
        exact ⟨sc1 ++ sc2, final, run_append_cfg hr1 hr2, hmf⟩
  exact go blocks simInit sf _ (simMatches_init hasInputOff cfg p w base init hinit) hexec

private theorem complete_of_simAllDone {hasInputOff : Bool} {cfg : TSSyncConfig} {p : Params}
    {base : Addr → Nat} {sf : SimState} {final : Config TSPC}
    (hm : SimMatches hasInputOff cfg p base sf final)
    (hdone : simAllDone sf = Bool.true) :
    Complete final := by
  refine ⟨fun a => ?_, fun o ho => by rw [hm.1] at ho; cases ho⟩
  rw [hm.2.2.1 a]
  cases hc : tsCtaOf a with
  | none => rfl
  | some rp =>
    rcases rp with ⟨r, pid⟩
    dsimp only
    simp only [simAllDone, Bool.and_eq_true, Option.isNone_iff_eq_none] at hdone
    fin_cases r <;> fin_cases pid <;> simp [SimPCs.get, hdone, ghostCursorCfg]

private theorem simEvGpuOnly_sound {evs : List SimEv} {h : History}
    (hmap : h = evs.map SimEv.toOcc)
    (hall : evs.all simEvGpuOnly = Bool.true) :
    ∀ (k : Nat) (occ : Occurrence), h[k]? = some occ →
      (∃ a rs ws, occ = Occurrence.segment a rs ws) ∨
      (∃ (a : Agent) (e : Emission), occ = Occurrence.issued a e ∧ e.actor = a ∧
        ((∃ ak addr, e.event = Event.access ak addr .plain) ∨
         (∃ ak addr ord, e.event = Event.access ak addr (.atomic .gpu ord)) ∨
         (∃ c cmp n ord, e.event = Event.wait c cmp n (.atomic .gpu ord)))) := by
  intro k occ hget
  rw [hmap, List.getElem?_map] at hget
  cases hev : evs[k]? with
  | none => rw [hev] at hget; cases hget
  | some ev =>
    rw [hev] at hget; cases hget
    have hmem : ev ∈ evs := List.mem_iff_getElem?.mpr ⟨k, hev⟩
    have hok := List.all_eq_true.mp hall ev hmem
    cases ev with
    | seg r pid => exact Or.inl ⟨tsCta r pid, ∅, ∅, rfl⟩
    | issued r pid e =>
      simp only [simEvGpuOnly, Bool.and_eq_true, decide_eq_true_eq] at hok
      obtain ⟨hact, hevOk⟩ := hok
      refine Or.inr ⟨tsCta r pid, e, rfl, hact, ?_⟩
      cases hE : e.event with
      | access ak addr m =>
        rw [hE] at hevOk
        cases m with
        | plain => exact Or.inl ⟨ak, addr, rfl⟩
        | atomic sc ord =>
          cases sc with
          | gpu => exact Or.inr (Or.inl ⟨ak, addr, ord, rfl⟩)
          | cta | sys => cases hevOk
        | shmem _ => cases hevOk
      | wait c cmp n m =>
        rw [hE] at hevOk
        cases m with
        | atomic sc ord =>
          cases sc with
          | gpu => exact Or.inr (Or.inr ⟨c, cmp, n, ord, rfl⟩)
          | cta | sys => cases hevOk
        | plain | shmem _ => cases hevOk
      | fence _ | bump _ | initiate _ | complete _ => rw [hE] at hevOk; cases hevOk

def isPlainLoadEv (r : Fin 4) (pid : Fin 2) (addr : Addr) : Option SimEv → Bool
  | some (.issued r' pid' ⟨act, .access .load addr' .plain, .noValue⟩) =>
    decide (r' = r ∧ pid' = pid ∧ act = tsCta r pid ∧ addr' = addr)
  | _ => Bool.false

def isPlainStoreEv (r : Fin 4) (pid : Fin 2) (addr : Addr) (v : Nat) : Option SimEv → Bool
  | some (.issued r' pid' ⟨act, .access .store addr' .plain, .store val⟩) =>
    decide (r' = r ∧ pid' = pid ∧ act = tsCta r pid ∧ addr' = addr ∧ val.readAs .nat = some v)
  | _ => Bool.false

private theorem isPlainLoadEv_sound {r : Fin 4} {pid : Fin 2} {addr : Addr} {oe : Option SimEv}
    (h : isPlainLoadEv r pid addr oe = Bool.true) :
    oe = some (.issued r pid ⟨tsCta r pid, .access .load addr .plain, .noValue⟩) := by
  cases oe with
  | none => cases h
  | some ev =>
    cases ev with
    | seg _ _ => cases h
    | issued r' pid' e =>
      rcases e with ⟨act, ev', data⟩
      cases ev' with
      | access ak addr' m =>
        cases ak with
        | load =>
          cases m with
          | plain =>
            cases data with
            | noValue =>
              simp only [isPlainLoadEv, decide_eq_true_eq] at h
              obtain ⟨rfl, rfl, rfl, rfl⟩ := h; rfl
            | _ => cases h
          | _ => cases h
        | _ => cases h
      | _ => cases h

private theorem isPlainStoreEv_sound {r : Fin 4} {pid : Fin 2} {addr : Addr} {v : Nat}
    {oe : Option SimEv}
    (h : isPlainStoreEv r pid addr v oe = Bool.true) :
    oe = some (.issued r pid ⟨tsCta r pid, .access .store addr .plain, .store (.of .nat v)⟩) := by
  cases oe with
  | none => cases h
  | some ev =>
    cases ev with
    | seg _ _ => cases h
    | issued r' pid' e =>
      rcases e with ⟨act, ev', data⟩
      cases ev' with
      | access ak addr' m =>
        cases ak with
        | store =>
          cases m with
          | plain =>
            cases data with
            | store val =>
              simp only [isPlainStoreEv, decide_eq_true_eq] at h
              obtain ⟨rfl, rfl, rfl, rfl, hv⟩ := h
              rcases val with ⟨dt, x⟩
              simp only [MemCell.readAs] at hv
              split at hv
              · rename_i hdt; subst hdt; cases hv; rfl
              · cases hv
            | _ => cases h
          | _ => cases h
        | _ => cases h
      | _ => cases h

/-- Reusable race extraction for Controls 1, 2, 3: given a run-length schedule `blocks` whose
computable trace places a plain load by `(r1, pid1)` at `i` (with no later event from `(r1, pid1)`)
and a plain store by `(r2, pid2)` at `j > i` on the same `addr`, produce a `DataRace` for every
`w : CellWrites`. -/
private theorem dataRace_of_simRunBlocks_last_plain {cfg : TSSyncConfig} (w : CellWrites)
    (blocks : List (Fin 4 × Fin 2 × Nat)) (i j : Nat)
    (r1 r2 : Fin 4) (pid1 pid2 : Fin 2) (addr : Addr) (v : Nat)
    (hij : i < j)
    (hcheck : (match simRunBlocks Bool.true cfg negParams negInitNat blocks simInit with
      | none => Bool.false
      | some sf =>
        let evs := sf.revLog.reverse
        isPlainLoadEv r1 pid1 addr evs[i]? &&
        isPlainStoreEv r2 pid2 addr v evs[j]? &&
        (evs.drop (i + 1)).all (fun x => decide (x.actor ≠ (r1, pid1)))) = Bool.true) :
    ∃ sched f,
      Run (tsLaunchCfg Bool.true cfg negParams w)
        ((tsLaunchCfg Bool.true cfg negParams w).initial negInit) sched f ∧
      DataRace (tsLaunchCfg Bool.true cfg negParams w) f.history := by
  cases hex : simRunBlocks Bool.true cfg negParams negInitNat blocks simInit with
  | none => rw [hex] at hcheck; cases hcheck
  | some sf =>
    rw [hex] at hcheck
    simp only [Bool.and_eq_true] at hcheck
    obtain ⟨⟨hiChk, hjChk⟩, hlastAll⟩ := hcheck
    have hiEv := isPlainLoadEv_sound hiChk
    have hjEv := isPlainStoreEv_sound hjChk
    obtain ⟨sched, f, run, hm⟩ := simRunBlocks_sound Bool.true cfg negParams w negInitNat negInit
      (fun _ => rfl) blocks sf hex
    refine ⟨sched, f, run, ?_⟩
    have hhist := hm.2.2.2.1
    have hi : f.history[i]? =
        some (.issued (tsCta r1 pid1) ⟨tsCta r1 pid1, .access .load addr .plain, .noValue⟩) := by
      rw [hhist, List.getElem?_map, hiEv]; rfl
    have hj : f.history[j]? =
        some (.issued (tsCta r2 pid2) ⟨tsCta r2 pid2, .access .store addr .plain, .store (.of .nat v)⟩) := by
      rw [hhist, List.getElem?_map, hjEv]; rfl
    refine ⟨i, j, _, _, addr, .load, .store, .plain, .plain, hij,
      hi, hj, by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
      Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
    apply no_hb_from_last_plain hi
    intro k occ hk hget hprog
    rw [hhist, List.getElem?_map] at hget
    cases hkEv : sf.revLog.reverse[k]? with
    | none => rw [hkEv] at hget; cases hget
    | some ev =>
      rw [hkEv] at hget; cases hget
      rw [SimEv.toOcc_program?] at hprog
      simp only [Option.some.injEq] at hprog
      obtain ⟨hr, hp⟩ := tsCta_inj hprog
      have hmem : ev ∈ sf.revLog.reverse.drop (i + 1) := by
        rw [List.mem_iff_getElem?]
        refine ⟨k - (i + 1), ?_⟩
        rw [List.getElem?_drop, show i + 1 + (k - (i + 1)) = k by omega]; exact hkEv
      exact of_decide_eq_true (List.all_eq_true.mp hlastAll ev hmem) (Prod.ext hr hp)

/-- Reusable race extraction for Control 4 (`gpuScopeCfg`, W6 model counterexample): given a
run-length schedule `blocks` whose trace contains ONLY `.plain`/`.atomic .gpu` events, with a plain
store by `(r1, pid1)` at `i` and a plain load by `(r2, pid2)` at `j > i` on the same `addr` with
`r1 ≠ r2`, produce a `DataRace` for every `w : CellWrites`. -/
private theorem dataRace_of_simRunBlocks_gpuOnly {cfg : TSSyncConfig} (w : CellWrites)
    (blocks : List (Fin 4 × Fin 2 × Nat)) (i j : Nat)
    (r1 r2 : Fin 4) (pid1 pid2 : Fin 2) (addr : Addr) (v : Nat)
    (hij : i < j) (hrne : r1.val ≠ r2.val)
    (hcheck : (match simRunBlocks Bool.true cfg negParams negInitNat blocks simInit with
      | none => Bool.false
      | some sf =>
        let evs := sf.revLog.reverse
        isPlainStoreEv r1 pid1 addr v evs[i]? &&
        isPlainLoadEv r2 pid2 addr evs[j]? &&
        evs.all simEvGpuOnly) = Bool.true) :
    ∃ sched f,
      Run (tsLaunchCfg Bool.true cfg negParams w)
        ((tsLaunchCfg Bool.true cfg negParams w).initial negInit) sched f ∧
      DataRace (tsLaunchCfg Bool.true cfg negParams w) f.history := by
  cases hex : simRunBlocks Bool.true cfg negParams negInitNat blocks simInit with
  | none => rw [hex] at hcheck; cases hcheck
  | some sf =>
    rw [hex] at hcheck
    simp only [Bool.and_eq_true] at hcheck
    obtain ⟨⟨hiChk, hjChk⟩, hgpuAll⟩ := hcheck
    have hiEv := isPlainStoreEv_sound hiChk
    have hjEv := isPlainLoadEv_sound hjChk
    obtain ⟨sched, f, run, hm⟩ := simRunBlocks_sound Bool.true cfg negParams w negInitNat negInit
      (fun _ => rfl) blocks sf hex
    refine ⟨sched, f, run, ?_⟩
    have hhist := hm.2.2.2.1
    have hi : f.history[i]? =
        some (.issued (tsCta r1 pid1) ⟨tsCta r1 pid1, .access .store addr .plain, .store (.of .nat v)⟩) := by
      rw [hhist, List.getElem?_map, hiEv]; rfl
    have hj : f.history[j]? =
        some (.issued (tsCta r2 pid2) ⟨tsCta r2 pid2, .access .load addr .plain, .noValue⟩) := by
      rw [hhist, List.getElem?_map, hjEv]; rfl
    refine ⟨i, j, _, _, addr, .store, .load, .plain, .plain, hij,
      hi, hj, by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
      Or.inl rfl, by simp [Mode.AtomicFor], fun hhb => ?_⟩
    have hrankEq := hb_preserves_rank_of_gpuOnly (simEvGpuOnly_sound hhist hgpuAll) hhb hi hj
    simp [Occurrence.owner, tsCta_rankOf] at hrankEq
    exact hrne hrankEq

/-- Reusable completion + memory-readback extraction for Controls 1, 2, 3. -/
private theorem complete_read2_of_simRunBlocks {cfg : TSSyncConfig} (w : CellWrites)
    (blocks : List (Fin 4 × Fin 2 × Nat)) (q1 q2 : Addr) (v1 v2 : Nat)
    (hcheck : (match simRunBlocks Bool.true cfg negParams negInitNat blocks simInit with
      | none => Bool.false
      | some sf =>
        simAllDone sf &&
        decide (simLookup negInitNat sf.updates q1 = v1) &&
        decide (simLookup negInitNat sf.updates q2 = v2)) = Bool.true) :
    ∃ sched final,
      Run (tsLaunchCfg Bool.true cfg negParams w)
        ((tsLaunchCfg Bool.true cfg negParams w).initial negInit) sched final ∧
      Complete final ∧
      final.mem.cell q1 = .of .nat v1 ∧
      final.mem.cell q2 = .of .nat v2 := by
  cases hex : simRunBlocks Bool.true cfg negParams negInitNat blocks simInit with
  | none => rw [hex] at hcheck; cases hcheck
  | some sf =>
    rw [hex] at hcheck
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcheck
    obtain ⟨⟨hdone, hv1⟩, hv2⟩ := hcheck
    obtain ⟨sched, final, run, hm⟩ := simRunBlocks_sound Bool.true cfg negParams w negInitNat negInit
      (fun _ => rfl) blocks sf hex
    exact ⟨sched, final, run, complete_of_simAllDone hm hdone,
      by rw [hm.2.1, hv1], by rw [hm.2.1, hv2]⟩

/-! ## 4. Negative Control 1 (`skipMetaWaitCfg`): Offset-Read-Before-Wait Fails -/

def skipMetaWaitRaceBlocks : List (Fin 4 × Fin 2 × Nat) :=
  [(0, 0, 15), (0, 1, 6), (0, 0, 55), (2, 0, 15), (2, 1, 6), (2, 0, 12)]

def skipMetaWaitCompleteBlocks : List (Fin 4 × Fin 2 × Nat) :=
  [(0, 0, 15), (0, 1, 6), (0, 0, 60), (2, 0, 15), (2, 1, 6), (2, 0, 12), (0, 0, 6), (0, 1, 49),
   (1, 0, 15), (1, 1, 55), (2, 0, 56), (2, 1, 49), (3, 0, 15), (3, 1, 51), (0, 0, 44), (0, 1, 2),
   (1, 0, 100), (1, 1, 14), (2, 0, 42), (2, 1, 2), (3, 0, 100), (3, 1, 14), (0, 1, 14), (1, 0, 20),
   (1, 1, 2), (2, 1, 14), (3, 0, 20), (3, 1, 2), (0, 0, 14), (1, 0, 4), (2, 0, 18), (3, 0, 8),
   (0, 0, 4), (1, 0, 4)]

theorem skipMetaWait_dataRace (w : CellWrites) :
    ∃ sched f,
      Run (tsLaunchCfg Bool.true skipMetaWaitCfg negParams w)
        ((tsLaunchCfg Bool.true skipMetaWaitCfg negParams w).initial negInit) sched f ∧
      DataRace (tsLaunchCfg Bool.true skipMetaWaitCfg negParams w) f.history :=
  dataRace_of_simRunBlocks_last_plain w skipMetaWaitRaceBlocks 75 103 0 2 0 0
    (exactRecvSplitsCell 0 0 2) 1 (by decide) (by decide)

theorem skipMetaWait_not_drf (w : CellWrites) :
    ¬ DRF (tsLaunchCfg Bool.true skipMetaWaitCfg negParams w) negInit := by
  intro hdrf
  obtain ⟨sched, f, run, hrace⟩ := skipMetaWait_dataRace w
  exact hdrf sched f run hrace

theorem skipMetaWait_not_safe (w : CellWrites) :
    ¬ Safe (tsLaunchCfg Bool.true skipMetaWaitCfg negParams w) negInit :=
  fun hsafe => skipMetaWait_not_drf w hsafe.2.1

set_option maxRecDepth 4096 in
theorem skipMetaWait_stale_wrong_output (w : CellWrites) :
    ∃ sched final,
      Run (tsLaunchCfg Bool.true skipMetaWaitCfg negParams w)
        ((tsLaunchCfg Bool.true skipMetaWaitCfg negParams w).initial negInit) sched final ∧
      Complete final ∧
      final.mem.cell (outSplitsCell 0 2) = .of .nat 0 ∧
      final.mem.cell (negParams.outputDataCell 2 0 0) = .of .nat 0 ∧
      ¬ TSPost Bool.true negParams negInit final := by
  obtain ⟨sched, final, run, hc, hsplit, hdata⟩ :=
    complete_read2_of_simRunBlocks (cfg := skipMetaWaitCfg) w skipMetaWaitCompleteBlocks
      (outSplitsCell 0 2) (negParams.outputDataCell 2 0 0) 0 0 (by decide)
  refine ⟨sched, final, run, hc, hsplit, hdata, fun hpost => ?_⟩
  have hgood := hpost.2.2.2.1 2 0 0 (by decide)
  rw [hdata] at hgood
  have h30 : negInit.cell (negParams.sendDataCell 2 0 0) = .of .nat 30 := rfl
  rw [h30] at hgood
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hgood
  simp at hnat

theorem skipMetaWait_not_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (tsLaunchCfg Bool.true skipMetaWaitCfg negParams w) negInit
        (TSPost Bool.true negParams negInit) := by
  intro himpl
  obtain ⟨sched, final, run, hc, _, _, hnotPost⟩ := skipMetaWait_stale_wrong_output w
  exact hnotPost (himpl.2 sched final run hc)

/-! ## 5. Negative Control 2 (`skipFwdWaitCfg`): Missing Hop-2 Forward Wait Fails -/

def skipFwdWaitRaceBlocks : List (Fin 4 × Fin 2 × Nat) :=
  [(0, 0, 15), (0, 1, 6), (1, 0, 15), (1, 1, 6), (2, 0, 15), (2, 1, 6), (3, 0, 15), (3, 1, 6),
   (0, 0, 42), (1, 0, 42), (2, 0, 42), (3, 0, 42), (1, 1, 49), (3, 1, 45), (3, 0, 65),
   (0, 1, 49), (2, 1, 49), (2, 0, 74)]

def skipFwdWaitCompleteBlocks : List (Fin 4 × Fin 2 × Nat) :=
  [(0, 0, 15), (0, 1, 6), (1, 0, 15), (1, 1, 6), (2, 0, 15), (2, 1, 6), (3, 0, 15), (3, 1, 6),
   (0, 0, 42), (1, 0, 42), (2, 0, 42), (3, 0, 42), (1, 1, 49), (3, 1, 45), (3, 0, 74), (3, 1, 14),
   (3, 0, 8), (0, 1, 49), (2, 1, 49), (2, 0, 74), (0, 0, 78), (0, 1, 18), (1, 0, 74), (1, 1, 14),
   (2, 1, 14), (3, 0, 2), (0, 0, 12), (1, 0, 14), (2, 0, 18), (3, 0, 8), (0, 0, 6), (1, 0, 4)]

set_option maxRecDepth 4096 in
theorem skipFwdWait_dataRace (w : CellWrites) :
    ∃ sched f,
      Run (tsLaunchCfg Bool.true skipFwdWaitCfg negParams w)
        ((tsLaunchCfg Bool.true skipFwdWaitCfg negParams w).initial negInit) sched f ∧
      DataRace (tsLaunchCfg Bool.true skipFwdWaitCfg negParams w) f.history :=
  dataRace_of_simRunBlocks_last_plain w skipFwdWaitRaceBlocks 410 561 3 2 0 0
    (negParams.recvDataCell 0 0 3 0) 14 (by decide) (by decide)

theorem skipFwdWait_not_drf (w : CellWrites) :
    ¬ DRF (tsLaunchCfg Bool.true skipFwdWaitCfg negParams w) negInit := by
  intro hdrf
  obtain ⟨sched, f, run, hrace⟩ := skipFwdWait_dataRace w
  exact hdrf sched f run hrace

theorem skipFwdWait_not_safe (w : CellWrites) :
    ¬ Safe (tsLaunchCfg Bool.true skipFwdWaitCfg negParams w) negInit :=
  fun hsafe => skipFwdWait_not_drf w hsafe.2.1

set_option maxRecDepth 4096 in
theorem skipFwdWait_stale_wrong_output (w : CellWrites) :
    ∃ sched final,
      Run (tsLaunchCfg Bool.true skipFwdWaitCfg negParams w)
        ((tsLaunchCfg Bool.true skipFwdWaitCfg negParams w).initial negInit) sched final ∧
      Complete final ∧
      final.mem.cell (negParams.outputDataCell 0 3 0) = .of .nat 0 ∧
      final.mem.cell (negParams.recvDataCell 0 0 3 0) = .of .nat 14 ∧
      ¬ TSPost Bool.true negParams negInit final := by
  obtain ⟨sched, final, run, hc, hout, hrecv⟩ :=
    complete_read2_of_simRunBlocks (cfg := skipFwdWaitCfg) w skipFwdWaitCompleteBlocks
      (negParams.outputDataCell 0 3 0) (negParams.recvDataCell 0 0 3 0) 0 14 (by decide)
  refine ⟨sched, final, run, hc, hout, hrecv, fun hpost => ?_⟩
  have hgood := hpost.2.2.2.1 0 3 0 (by decide)
  rw [hout] at hgood
  have h14 : negInit.cell (negParams.sendDataCell 0 3 0) = .of .nat 14 := rfl
  rw [h14] at hgood
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hgood
  simp at hnat

theorem skipFwdWait_not_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (tsLaunchCfg Bool.true skipFwdWaitCfg negParams w) negInit
        (TSPost Bool.true negParams negInit) := by
  intro himpl
  obtain ⟨sched, final, run, hc, _, _, hnotPost⟩ := skipFwdWait_stale_wrong_output w
  exact hnotPost (himpl.2 sched final run hc)

/-! ## 6. Negative Control 3 (`skipGridWait1Cfg`): Missing Intra-Rank GR2 Barrier Fails -/

def skipGridWait1RaceBlocks : List (Fin 4 × Fin 2 × Nat) :=
  [(0, 0, 15), (0, 1, 6), (1, 0, 15), (1, 1, 6), (2, 0, 15), (2, 1, 6), (3, 0, 15), (3, 1, 6),
   (0, 0, 42), (1, 0, 42), (2, 0, 42), (3, 0, 42), (1, 1, 49), (3, 1, 45), (1, 0, 64),
   (0, 1, 52), (0, 0, 30)]

def skipGridWait1CompleteBlocks : List (Fin 4 × Fin 2 × Nat) :=
  [(0, 0, 15), (0, 1, 6), (1, 0, 15), (1, 1, 6), (2, 0, 15), (2, 1, 6), (3, 0, 15), (3, 1, 6),
   (0, 0, 42), (1, 0, 42), (2, 0, 42), (3, 0, 42), (1, 1, 49), (3, 1, 45), (1, 0, 64), (0, 1, 61),
   (0, 0, 30), (0, 0, 4), (1, 1, 12), (2, 0, 34), (2, 1, 49), (3, 0, 60), (3, 1, 12), (0, 0, 58),
   (0, 1, 2), (1, 0, 26), (1, 1, 2), (2, 0, 42), (2, 1, 14), (3, 0, 30), (3, 1, 2), (0, 0, 2),
   (2, 0, 18), (3, 0, 4), (0, 0, 4), (1, 0, 4)]

set_option maxRecDepth 4096 in
theorem skipGridWait1_dataRace (w : CellWrites) :
    ∃ sched f,
      Run (tsLaunchCfg Bool.true skipGridWait1Cfg negParams w)
        ((tsLaunchCfg Bool.true skipGridWait1Cfg negParams w).initial negInit) sched f ∧
      DataRace (tsLaunchCfg Bool.true skipGridWait1Cfg negParams w) f.history :=
  dataRace_of_simRunBlocks_last_plain w skipGridWait1RaceBlocks 461 478 0 0 1 0
    (outSplitsCell 0 1) 1 (by decide) (by decide)

theorem skipGridWait1_not_drf (w : CellWrites) :
    ¬ DRF (tsLaunchCfg Bool.true skipGridWait1Cfg negParams w) negInit := by
  intro hdrf
  obtain ⟨sched, f, run, hrace⟩ := skipGridWait1_dataRace w
  exact hdrf sched f run hrace

theorem skipGridWait1_not_safe (w : CellWrites) :
    ¬ Safe (tsLaunchCfg Bool.true skipGridWait1Cfg negParams w) negInit :=
  fun hsafe => skipGridWait1_not_drf w hsafe.2.1

set_option maxRecDepth 4096 in
theorem skipGridWait1_stale_wrong_output (w : CellWrites) :
    ∃ sched final,
      Run (tsLaunchCfg Bool.true skipGridWait1Cfg negParams w)
        ((tsLaunchCfg Bool.true skipGridWait1Cfg negParams w).initial negInit) sched final ∧
      Complete final ∧
      final.mem.cell (negParams.outputDataCell 1 0 0) = .of .nat 0 ∧
      final.mem.cell (outSplitsCell 0 1) = .of .nat 1 ∧
      ¬ TSPost Bool.true negParams negInit final := by
  obtain ⟨sched, final, run, hc, hout, hsplit⟩ :=
    complete_read2_of_simRunBlocks (cfg := skipGridWait1Cfg) w skipGridWait1CompleteBlocks
      (negParams.outputDataCell 1 0 0) (outSplitsCell 0 1) 0 1 (by decide)
  refine ⟨sched, final, run, hc, hout, hsplit, fun hpost => ?_⟩
  have hgood := hpost.2.2.2.1 1 0 0 (by decide)
  rw [hout] at hgood
  have h20 : negInit.cell (negParams.sendDataCell 1 0 0) = .of .nat 20 := rfl
  rw [h20] at hgood
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hgood
  simp at hnat

theorem skipGridWait1_not_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (tsLaunchCfg Bool.true skipGridWait1Cfg negParams w) negInit
        (TSPost Bool.true negParams negInit) := by
  intro himpl
  obtain ⟨sched, final, run, hc, _, _, hnotPost⟩ := skipGridWait1_stale_wrong_output w
  exact hnotPost (himpl.2 sched final run hc)

/-! ## 7. Negative Control 4 (`gpuScopeCfg`): Weakened `.sys → .gpu` Scope (W6 Model Counterexample) -/

def gpuScopeRaceBlocks : List (Fin 4 × Fin 2 × Nat) :=
  [(0, 0, 15), (0, 1, 6), (1, 0, 15), (1, 1, 6), (2, 0, 15), (2, 1, 6), (3, 0, 15), (3, 1, 6),
   (0, 0, 42), (1, 0, 42), (2, 0, 42), (3, 0, 42), (0, 0, 30)]

set_option maxRecDepth 4096 in
/-- **W6 model counterexample (not a hardware observation):** when cross-rank flags use `.gpu`
scope instead of `.sys` scope (`gpuScopeCfg`), even a run where rank 2's `.gpu`-release on
`tsMetaFlagCell 0 2` completes before rank 0's `.gpu`-acquire still exhibits a `DataRace` on
`exactRecvSplitsCell 0 0 2`, because `.gpu` scope does not cover distinct ranks (`2 ≠ 0`). -/
theorem gpuScope_dataRace (w : CellWrites) :
    ∃ sched f,
      Run (tsLaunchCfg Bool.true gpuScopeCfg negParams w)
        ((tsLaunchCfg Bool.true gpuScopeCfg negParams w).initial negInit) sched f ∧
      DataRace (tsLaunchCfg Bool.true gpuScopeCfg negParams w) f.history :=
  dataRace_of_simRunBlocks_gpuOnly w gpuScopeRaceBlocks 174 272 2 0 0 0
    (exactRecvSplitsCell 0 0 2) 1 (by decide) (by decide) (by decide)

theorem gpuScope_not_drf (w : CellWrites) :
    ¬ DRF (tsLaunchCfg Bool.true gpuScopeCfg negParams w) negInit := by
  intro hdrf
  obtain ⟨sched, f, run, hrace⟩ := gpuScope_dataRace w
  exact hdrf sched f run hrace

theorem gpuScope_not_safe (w : CellWrites) :
    ¬ Safe (tsLaunchCfg Bool.true gpuScopeCfg negParams w) negInit :=
  fun hsafe => gpuScope_not_drf w hsafe.2.1

theorem gpuScope_not_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (tsLaunchCfg Bool.true gpuScopeCfg negParams w) negInit
        (TSPost Bool.true negParams negInit) :=
  fun himpl => gpuScope_not_safe w himpl.1

/-! ## 8. Axiom and trust-assumption pins -/

#axiomsClean skipMetaWait_dataRace
/--
info: Trust assumptions used by skipMetaWait_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_dataRace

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

#axiomsClean skipFwdWait_dataRace
/--
info: Trust assumptions used by skipFwdWait_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions skipFwdWait_dataRace

#axiomsClean skipFwdWait_not_safe
/--
info: Trust assumptions used by skipFwdWait_not_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions skipFwdWait_not_safe

#axiomsClean skipFwdWait_stale_wrong_output
/--
info: Trust assumptions used by skipFwdWait_stale_wrong_output:
  none
-/
#guard_msgs in
#print_trust_assumptions skipFwdWait_stale_wrong_output

#axiomsClean skipFwdWait_not_implementsAll
/--
info: Trust assumptions used by skipFwdWait_not_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions skipFwdWait_not_implementsAll

#axiomsClean skipGridWait1_dataRace
/--
info: Trust assumptions used by skipGridWait1_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait1_dataRace

#axiomsClean skipGridWait1_not_safe
/--
info: Trust assumptions used by skipGridWait1_not_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait1_not_safe

#axiomsClean skipGridWait1_stale_wrong_output
/--
info: Trust assumptions used by skipGridWait1_stale_wrong_output:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait1_stale_wrong_output

#axiomsClean skipGridWait1_not_implementsAll
/--
info: Trust assumptions used by skipGridWait1_not_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait1_not_implementsAll

#axiomsClean gpuScope_dataRace
/--
info: Trust assumptions used by gpuScope_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions gpuScope_dataRace

#axiomsClean gpuScope_not_safe
/--
info: Trust assumptions used by gpuScope_not_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions gpuScope_not_safe

#axiomsClean gpuScope_not_implementsAll
/--
info: Trust assumptions used by gpuScope_not_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions gpuScope_not_implementsAll

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
