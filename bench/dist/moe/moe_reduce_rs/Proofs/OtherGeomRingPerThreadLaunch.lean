import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomBase
import VeriTile.Dist.Assumptions
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1968 (#1590 Parts 2+4): Per-Thread Parametric Ring Launch & `SoundLaunch`

Combines the parametric general geometry of `#1740` (`G : D4Geom`, covering `numRanks ≥ 2`,
multi-token `tokensPerRank ≥ 1`, `topk ≥ 1`, `nChunks ≥ 1`, `nPerChunk ≥ 1`, `blockM ≥ 1`,
`blockN ≥ 1`, `numProdPerChunk ≥ 1`, and `numRingCtas ≥ 1` including the host's 6 ring CTAs/rank
at `moe_reduce_rs_fixed.py:768`) with the per-thread ring CTA model of `#1855` (`T ≥ 2` explicit
per-thread agents per ring CTA with explicit `T`-member intra-CTA `__syncthreads()` phase barriers).

This unsigned, gate-checked suite sits **beside** the six unchanged signed D4 rows and the
signed `OtherGeom*` rows `303–310` (neither replacing them nor claiming them as instances).

## Model summary (honest scope)
- **Agents:**
  - `G.numRanks * G.nChunks * G.numProdPerChunk` single-agent producer CTAs
    (`prodAgent G r ch p := .thread (prodCta G r ch p) 0 0`), supporting both `persist = false`
    (GPU-release flag store at `:248`) and `persist = true` (sys-release flag store at `:329`).
  - `G.numRanks * G.numRingCtas * T` explicit per-thread ring consumer agents
    (`ringThr G r pid thr := .thread (ringCta G r pid) 0 thr.val` for `thr : Fin T`, `2 ≤ T`).
- **Disjoint intra-tile thread partition:** within each `(t, cl)` cell's owning CTA
  `G.ringOwnerCta t cl : Fin G.numRingCtas`, owning thread
  `ringOwnerThr G T hT t cl := ((t % blockM) * blockN + (cl % blockN)) % T` partitions all cells
  disjointly and exhaustively across `(pid, thr)`.
- **Explicit `__syncthreads()` barriers (`RoundEdge`, zero `CountingEdge`s):**
  every ring CTA `(r, pid)` has a `T`-member phase barrier `ctaBar G r pid := .phase (ringCta G r pid) 0`
  with exact roster `ctaRoster G T r pid`. Across `G.nChunks` chunks and `G.numRanks` rounds per chunk,
  every thread executes `G.nChunks * (3 * G.numRanks - 1)` barriers:
  - Barrier A (`barRoundA G ch rid`, `rid > 0`, pinned `:691`): after thread 0's `signal_wait_until`;
  - Barrier B (`barRoundB G ch rid`, every `rid`, pinned `:724`): after all-thread `rCompute` and before
    thread 0's `rs_counter` `.atomic .sys .acqRel` RMW / `libshmem_device.fence()` / `signal_op`;
  - Barrier C (`barRoundC G ch rid`, every `rid`, pinned `:731`): closing each round.
- **Unconditional `SoundLaunch` (`ringPTGeom_sound`, `#print_trust_assumptions: none`):**
  proves full `RosterDiscipline` across all `G.nChunks * (3 * G.numRanks - 1)` barriers per CTA.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

/-! ## 1. Arithmetic & Intra-Tile Thread Partition -/

private theorem mul_add_div_eq {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, Nat.zero_add]

private theorem mul_add_mod_eq {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

/-- Thread `0` of a `T`-thread CTA (`2 ≤ T`). -/
abbrev thr0 {T : Nat} (hT : 2 ≤ T) : Fin T := ⟨0, Nat.lt_of_lt_of_le Nat.zero_lt_two hT⟩

/-- Unique thread `thr : Fin T` within CTA `G.ringOwnerCta t cl` owning cell `(t, cl)`:
row-major offset inside the `blockM × blockN` tile modulo `T`. -/
def ringOwnerThr (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) : Fin T :=
  ⟨((t.val % G.blockM) * G.blockN + (cl.val % G.blockN)) % T,
    Nat.mod_lt _ (Nat.lt_of_lt_of_le Nat.zero_lt_two hT)⟩

/-- CTA-and-thread ownership predicate for cell `(t, cl)`. -/
def ringCtaThrOwnsCell (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (pid : Fin G.numRingCtas) (thr : Fin T)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) : Prop :=
  G.ringCtaOwnsCell pid t cl ∧ ringOwnerThr G T hT t cl = thr

theorem ringCtaThrOwnsCell_iff (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (pid : Fin G.numRingCtas) (thr : Fin T)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    ringCtaThrOwnsCell G T hT pid thr t cl ↔
      G.ringOwnerCta t cl = pid ∧ ringOwnerThr G T hT t cl = thr := by
  simp [ringCtaThrOwnsCell, G.ringCtaOwnsCell_iff]

/-- **Zero write-write overlap across `(pid, thr)` pairs** (both inter-CTA and intra-CTA). -/
theorem ringCtaThr_disjoint (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    {pid₁ pid₂ : Fin G.numRingCtas} {thr₁ thr₂ : Fin T}
    (hne : (pid₁, thr₁) ≠ (pid₂, thr₂))
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    ¬ (ringCtaThrOwnsCell G T hT pid₁ thr₁ t cl ∧ ringCtaThrOwnsCell G T hT pid₂ thr₂ t cl) := by
  rintro ⟨h1, h2⟩
  rw [ringCtaThrOwnsCell_iff] at h1 h2
  exact hne (Prod.ext (h1.1.symm.trans h2.1) (h1.2.symm.trans h2.2))

/-- **Complete coverage across `(pid, thr)` pairs**: every cell `(t, cl)` is owned by a unique
`(pid, thr)` pair. -/
theorem ringCtaThr_covers (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    ∃! pt : Fin G.numRingCtas × Fin T, ringCtaThrOwnsCell G T hT pt.1 pt.2 t cl :=
  ⟨(G.ringOwnerCta t cl, ringOwnerThr G T hT t cl),
   (ringCtaThrOwnsCell_iff G T hT _ _ t cl).mpr ⟨rfl, rfl⟩,
   fun ⟨pid, thr⟩ h => by
     obtain ⟨hp, ht⟩ := (ringCtaThrOwnsCell_iff G T hT pid thr t cl).mp h
     exact Prod.ext hp.symm ht.symm⟩

/-! ## 2. Thread-Agent Global Segment Helper (`FootprintSound`) -/

private theorem threadGlobalUpdate_eq_setView (c : Cta) (t : Nat) (σ σ' : DistState)
    (hRanks : σ'.numRanks = σ.numRanks) (hCtx : σ'.context = σ.context)
    (hNonVis : ∀ p, ¬ ViewName.Visible (.thread c 0 t) p → σ'.cell p = σ.cell p) :
    ∃ b : BlockState, σ' = σ.setView (.thread c 0 t) b := by
  let b : BlockState := {
    mem := fun n i => σ'.cell (ViewName.address (.thread c 0 t) n i)
    regs := (σ.view (.thread c 0 t)).regs
    pids := (σ.view (.thread c 0 t)).pids
    undef := (σ.view (.thread c 0 t)).undef
    numPids := (σ.view (.thread c 0 t)).numPids
  }
  refine ⟨b, ?_⟩
  have h1 : (σ.setView (.thread c 0 t) b).numRanks = σ.numRanks := rfl
  have h2 : (σ.setView (.thread c 0 t) b).cell = σ'.cell := by
    funext p
    by_cases hv : ViewName.Visible (.thread c 0 t) p
    · have hsub := σ.subView_mem_after_write (w := .thread c 0 t) (r := .thread c 0 t)
        (cw := c) (cr := c) rfl rfl b p hv hv
      rw [(σ.setSubView (.thread c 0 t) b).subView_mem_visible (a := .thread c 0 t) (c := c) rfl p hv] at hsub
      change (σ.setSubView (.thread c 0 t) b).cell p = σ'.cell p
      rw [hsub]
      simp only [b, ViewName.address_name]
    · change (σ.setSubView (.thread c 0 t) b).cell p = σ'.cell p
      rw [σ.cell_setSubView_of_not_visible (.thread c 0 t) b p hv, hNonVis p hv]
  have h3 : (σ.setView (.thread c 0 t) b).context = σ.context := by
    funext a
    by_cases ha : a = .thread c 0 t
    · subst ha
      change (σ.setSubView (.thread c 0 t) b).context (.thread c 0 t) = σ.context (.thread c 0 t)
      have hself : (σ.setSubView (.thread c 0 t) (σ.subView (.thread c 0 t))).context (.thread c 0 t) =
          σ.context (.thread c 0 t) :=
        congrArg (fun s : DistState => s.context (.thread c 0 t)) (σ.setSubView_subView (.thread c 0 t))
      exact hself
    · exact σ.context_setSubView_ne ha b
  cases σ; cases σ'; dsimp only at hRanks hCtx h1 h2 h3
  subst hRanks; subst hCtx
  cases hset : ({ numRanks := _, cell := _, context := _ } : DistState).setView (.thread c 0 t) b
  rw [hset] at h1 h2 h3
  dsimp only at h1 h2 h3
  subst h1; subst h2; subst h3; rfl

/-- Build a `FootprintSound` global-memory functional segment for thread agent `.thread c 0 t`. -/
def mkThreadGlobalSeg (c : Cta) (t : Nat) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell) : Segment where
  agent := .thread c 0 t
  run σ := some { σ with cell := fun p => if memW p then upd σ p else σ.cell p }
  reads _ := R
  writes _ := {p | memW p = true}

theorem mkThreadGlobalSeg_footprintSound (c : Cta) (t : Nat) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell)
    (hGlobal : ∀ p, memW p = true → ∃ rk, p.space = .global rk)
    (hDet : ∀ σ₁ σ₂, (∀ p ∈ R, σ₁.cell p = σ₂.cell p) → ∀ p, memW p = true → upd σ₁ p = upd σ₂ p) :
    (mkThreadGlobalSeg c t R memW upd).FootprintSound where
  frame σ σ' h := by
    cases h
    intro p hp
    have hf : memW p = false := Bool.eq_false_iff.mpr hp
    simp [hf]
  confined σ σ' h := by
    cases h
    refine ⟨threadGlobalUpdate_eq_setView c t σ _ rfl rfl (fun p hnv => ?_),
      fun a _ _ => by unfold DistState.SameLocal; cases a <;> rfl⟩
    dsimp only
    cases hm : memW p with
    | false => simp
    | true =>
      obtain ⟨rk, hrk⟩ := hGlobal p hm
      have hvis : ViewName.Visible (.thread c 0 t) p := by
        cases p with
        | mk sp reg idx =>
          simp only at hrk; subst hrk
          exact ViewName.visible_global (.thread c 0 t) rk reg idx
      exact (hnv hvis).elim
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · have hm : memW p = true := hp
      dsimp only; simp only [hm, ↓reduceIte]
      exact hDet σ₁ σ₂ hag p hm
    · dsimp only [mkThreadGlobalSeg] at hloc ⊢
      have h1 : DistState.SameLocal (.thread c 0 t) σ₁
          { σ₁ with cell := fun p => if memW p = true then upd σ₁ p else σ₁.cell p } := rfl
      have h2 : DistState.SameLocal (.thread c 0 t) σ₂
          { σ₂ with cell := fun p => if memW p = true then upd σ₂ p else σ₂.cell p } := rfl
      unfold DistState.SameLocal at hloc h1 h2 ⊢
      rw [← h1, ← h2, ← hloc]

/-- Idle segment for thread agent `.thread c 0 t`. -/
def thrIdleSeg (c : Cta) (t : Nat) : Segment :=
  mkThreadGlobalSeg c t ∅ (fun _ => false) (fun σ p => σ.cell p)

theorem thrIdleSeg_footprintSound (c : Cta) (t : Nat) : (thrIdleSeg c t).FootprintSound :=
  mkThreadGlobalSeg_footprintSound c t ∅ (fun _ => false) _ (fun _ h => by cases h) (fun _ _ _ _ h => by cases h)

/-! ## 3. Agents, Barrier Roster, and Address Decoders -/

/-- Producer CTA `(r, ch, p)` on rank `r`, chunk `ch`, producer index `p`. -/
def prodCta (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Cta :=
  ⟨r.val, [0, ch.val, p.val]⟩

/-- Ring consumer CTA `(r, pid)` on rank `r`, CTA index `pid : Fin G.numRingCtas`. -/
def ringCta (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) : Cta :=
  ⟨r.val, [1, pid.val, 0]⟩

/-- Single-agent producer CTA `(r, ch, p)` (matching `#1855`). -/
def prodAgent (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Agent :=
  .thread (prodCta G r ch p) 0 0

/-- Explicit per-thread agent `thr : Fin T` of ring consumer CTA `(r, pid)`. -/
def ringThr (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) : Agent :=
  .thread (ringCta G r pid) 0 thr.val

/-- Intra-CTA `__syncthreads()` phase barrier counter for ring CTA `(r, pid)`. -/
def ctaBar (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) : Counter :=
  .phase (ringCta G r pid) 0

/-- Exact `T`-thread barrier roster for ring CTA `(r, pid)`. -/
def ctaRoster (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) : List Agent :=
  List.ofFn (fun thr : Fin T => ringThr G r pid thr)

theorem prodAgent_inj {G : D4Geom} {r₁ r₂ : Fin G.numRanks} {ch₁ ch₂ : Fin G.nChunks}
    {p₁ p₂ : Fin G.numProdPerChunk}
    (h : prodAgent G r₁ ch₁ p₁ = prodAgent G r₂ ch₂ p₂) : r₁ = r₂ ∧ ch₁ = ch₂ ∧ p₁ = p₂ := by
  simp only [prodAgent, prodCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.1, Fin.ext h.2.2⟩

theorem ringThr_inj {G : D4Geom} {T : Nat} {r₁ r₂ : Fin G.numRanks}
    {pid₁ pid₂ : Fin G.numRingCtas} {thr₁ thr₂ : Fin T}
    (h : ringThr G r₁ pid₁ thr₁ = ringThr G r₂ pid₂ thr₂) :
    r₁ = r₂ ∧ pid₁ = pid₂ ∧ thr₁ = thr₂ := by
  simp only [ringThr, ringCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1.1, Fin.ext h.1.2, Fin.ext h.2⟩

theorem prodAgent_ne_ringThr {G : D4Geom} {T : Nat} (r₁ : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) (r₂ : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) :
    prodAgent G r₁ ch p ≠ ringThr G r₂ pid thr := by
  intro h; simp [prodAgent, ringThr, prodCta, ringCta] at h

theorem ctaBar_inj {G : D4Geom} {r₁ r₂ : Fin G.numRanks} {pid₁ pid₂ : Fin G.numRingCtas}
    (h : ctaBar G r₁ pid₁ = ctaBar G r₂ pid₂) : r₁ = r₂ ∧ pid₁ = pid₂ := by
  simp only [ctaBar, ringCta, Counter.phase.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

@[simp] theorem ctaRoster_length (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    (ctaRoster G T r pid).length = T := by
  simp [ctaRoster]

theorem mem_ctaRoster_iff {G : D4Geom} {T : Nat} {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {a : Agent} :
    a ∈ ctaRoster G T r pid ↔ ∃ thr : Fin T, a = ringThr G r pid thr := by
  simp [ctaRoster, List.mem_ofFn, eq_comm]

theorem ringThr_mem_ctaRoster (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) : ringThr G r pid thr ∈ ctaRoster G T r pid :=
  mem_ctaRoster_iff.mpr ⟨thr, rfl⟩

theorem ctaRoster_nodup (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    (ctaRoster G T r pid).Nodup := by
  unfold ctaRoster
  rw [List.nodup_ofFn]
  intro t₁ t₂ h
  exact (ringThr_inj h).2.2

/-- Launch roster: only `ctaBar G r pid` has a roster, equal to all `T` threads of CTA `(r, pid)`. -/
def ptGeomRoster (G : D4Geom) (T : Nat) : Counter → Option (List Agent)
  | .phase ⟨r, [1, pid, 0]⟩ 0 =>
      if h : r < G.numRanks ∧ pid < G.numRingCtas then
        some (ctaRoster G T ⟨r, h.1⟩ ⟨pid, h.2⟩)
      else none
  | _ => none

@[simp] theorem ptGeomRoster_ctaBar (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    ptGeomRoster G T (ctaBar G r pid) = some (ctaRoster G T r pid) := by
  simp [ptGeomRoster, ctaBar, ringCta, r.isLt, pid.isLt]

theorem ptGeomRoster_eq_some_iff {G : D4Geom} {T : Nat} {c : Counter} {ms : List Agent} :
    ptGeomRoster G T c = some ms ↔
      ∃ (r : Fin G.numRanks) (pid : Fin G.numRingCtas), c = ctaBar G r pid ∧ ms = ctaRoster G T r pid := by
  constructor
  · intro h
    cases c with
    | phase cta ph =>
      rcases cta with ⟨r, pids⟩
      cases ph with
      | zero =>
        match pids with
        | [1, pid, 0] =>
          simp only [ptGeomRoster] at h
          split at h
          · rename_i hb; cases h
            exact ⟨⟨r, hb.1⟩, ⟨pid, hb.2⟩, rfl, rfl⟩
          · cases h
        | [] | [_] | [_, _] | _ :: _ :: _ :: _ :: _ | 0 :: _ | (_ + 2) :: _ | [1, _, _ + 1] =>
          simp [ptGeomRoster] at h
      | succ _ => simp [ptGeomRoster] at h
    | _ => simp [ptGeomRoster] at h
  · rintro ⟨r, pid, rfl, rfl⟩; exact ptGeomRoster_ctaBar G T r pid

/-- Launched actor identifier (`numRanks * nChunks * numProdPerChunk` producers +
`numRanks * numRingCtas * T` ring threads). -/
inductive PTGeomWho (G : D4Geom) (T : Nat) where
  | prod (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk)
  | ring (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T)
  deriving DecidableEq

def PTGeomWho.agent {G : D4Geom} {T : Nat} : PTGeomWho G T → Agent
  | .prod r ch p => prodAgent G r ch p
  | .ring r pid thr => ringThr G r pid thr

def ptGeomWho? (G : D4Geom) (T : Nat) : Agent → Option (PTGeomWho G T)
  | .thread ⟨r, [0, ch, p]⟩ 0 0 =>
      if h : r < G.numRanks ∧ ch < G.nChunks ∧ p < G.numProdPerChunk then
        some (.prod ⟨r, h.1⟩ ⟨ch, h.2.1⟩ ⟨p, h.2.2⟩)
      else none
  | .thread ⟨r, [1, pid, 0]⟩ 0 thr =>
      if h : r < G.numRanks ∧ pid < G.numRingCtas ∧ thr < T then
        some (.ring ⟨r, h.1⟩ ⟨pid, h.2.1⟩ ⟨thr, h.2.2⟩)
      else none
  | _ => none

theorem ptGeomWho?_agent {G : D4Geom} {T : Nat} (w : PTGeomWho G T) :
    ptGeomWho? G T w.agent = some w := by
  cases w with
  | prod r ch p => simp [ptGeomWho?, PTGeomWho.agent, prodAgent, prodCta, r.isLt, ch.isLt, p.isLt]
  | ring r pid thr => simp [ptGeomWho?, PTGeomWho.agent, ringThr, ringCta, r.isLt, pid.isLt, thr.isLt]

theorem eq_of_ptGeomWho? {G : D4Geom} {T : Nat} {a : Agent} {w : PTGeomWho G T}
    (h : ptGeomWho? G T a = some w) : a = w.agent := by
  unfold ptGeomWho? at h
  split at h <;> (try split at h) <;> cases h <;> rfl

/-- Decode a `gemm_out` cell on `(r, ch)` owned by producer `p`. -/
def decodeGemm (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) (a : Addr) :
    Option (Fin G.numRanks × Fin G.tokensPerRank × Fin G.topk × Fin G.nPerChunk) :=
  if a.space == .global r.val && a.region == "gemm_out" then
    let row := a.offset / G.totalN
    let col := a.offset % G.totalN
    let ch' := col / G.nPerChunk
    let cl' := col % G.nPerChunk
    let tok := row / G.topk
    let slot' := row % G.topk
    let seg' := tok / G.tokensPerRank
    let t' := tok % G.tokensPerRank
    if h : ch' = ch.val ∧ seg' < G.numRanks ∧ t' < G.tokensPerRank ∧
        slot' < G.topk ∧ cl' < G.nPerChunk then
      let segF : Fin G.numRanks := ⟨seg', h.2.1⟩
      let tF : Fin G.tokensPerRank := ⟨t', h.2.2.1⟩
      let sF : Fin G.topk := ⟨slot', h.2.2.2.1⟩
      let clF : Fin G.nPerChunk := ⟨cl', h.2.2.2.2⟩
      if G.prodOwnerCta segF tF sF clF == p then
        some (segF, tF, sF, clF)
      else none
    else none
  else none

theorem decodeGemm_eq_some_iff {G : D4Geom} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {p : Fin G.numProdPerChunk} {a : Addr} {seg : Fin G.numRanks} {t : Fin G.tokensPerRank}
    {slot : Fin G.topk} {cl : Fin G.nPerChunk} :
    decodeGemm G r ch p a = some (seg, t, slot, cl) ↔
      a = G.gemmAddr r seg t slot ch cl ∧ G.prodOwnerCta seg t slot cl = p := by
  constructor
  · intro h
    simp only [decodeGemm] at h
    split at h
    · rename_i hcond
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨hsp, hreg⟩ := hcond
      split at h
      · rename_i hlt
        split at h
        · rename_i hown
          simp only [beq_iff_eq] at hown
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl, rfl⟩ := h
          refine ⟨?_, hown⟩
          cases a with
          | mk sp reg idx =>
            simp only at hsp hreg
            subst hsp; subst hreg
            simp only [gemmAddr, flatCol, Addr.mk.injEq, true_and]
            have h1 : (idx / G.totalN / G.topk / G.tokensPerRank * G.tokensPerRank +
                idx / G.totalN / G.topk % G.tokensPerRank) = idx / G.totalN / G.topk := by
              rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
            have h2 : (idx / G.totalN / G.topk * G.topk + idx / G.totalN % G.topk) = idx / G.totalN := by
              rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
            have h3 : ch.val * G.nPerChunk + idx % G.totalN % G.nPerChunk = idx % G.totalN := by
              rw [← hlt.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            rw [h1, h2, h3, Nat.mul_comm]
            exact (Nat.div_add_mod idx G.totalN).symm
        · simp at h
      · simp at h
    · simp at h
  · rintro ⟨rfl, hown⟩
    have hrow : (G.gemmAddr r seg t slot ch cl).offset / G.totalN =
        (seg.val * G.tokensPerRank + t.val) * G.topk + slot.val :=
      mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.gemmAddr r seg t slot ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have htok : ((seg.val * G.tokensPerRank + t.val) * G.topk + slot.val) / G.topk =
        seg.val * G.tokensPerRank + t.val := mul_add_div_eq slot.isLt
    have hslot : ((seg.val * G.tokensPerRank + t.val) * G.topk + slot.val) % G.topk =
        slot.val := mul_add_mod_eq slot.isLt
    have hseg : (seg.val * G.tokensPerRank + t.val) / G.tokensPerRank = seg.val :=
      mul_add_div_eq t.isLt
    have ht : (seg.val * G.tokensPerRank + t.val) % G.tokensPerRank = t.val :=
      mul_add_mod_eq t.isLt
    have hcond : ch.val = ch.val ∧ seg.val < G.numRanks ∧ t.val < G.tokensPerRank ∧
        slot.val < G.topk ∧ cl.val < G.nPerChunk :=
      ⟨rfl, seg.isLt, t.isLt, slot.isLt, cl.isLt⟩
    simp only [decodeGemm, hrow, hcol, hch, hcl, htok, hslot, hseg, ht]
    simp [gemmAddr, hcond, hown]

/-- Decode a `symm_reduced_topk` write target on `(dst, seg, ch)` owned by `(pid, thr)`. -/
def decodeSymmBufThr (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (dst seg : Fin G.numRanks)
    (ch : Fin G.nChunks) (pid : Fin G.numRingCtas) (thr : Fin T) (a : Addr) :
    Option (Fin G.tokensPerRank × Fin G.nPerChunk) :=
  if a.space == .global dst.val && a.region == "symm_reduced_topk" then
    let tok := a.offset / G.totalN
    let col := a.offset % G.totalN
    let ch' := col / G.nPerChunk
    let cl' := col % G.nPerChunk
    let seg' := tok / G.tokensPerRank
    let t' := tok % G.tokensPerRank
    if h : seg' = seg.val ∧ ch' = ch.val ∧ t' < G.tokensPerRank ∧ cl' < G.nPerChunk then
      let tF : Fin G.tokensPerRank := ⟨t', h.2.2.1⟩
      let clF : Fin G.nPerChunk := ⟨cl', h.2.2.2⟩
      if G.ringOwnerCta tF clF == pid && ringOwnerThr G T hT tF clF == thr then
        some (tF, clF)
      else none
    else none
  else none

theorem decodeSymmBufThr_eq_some_iff {G : D4Geom} {T : Nat} {hT : 2 ≤ T}
    {dst seg : Fin G.numRanks} {ch : Fin G.nChunks}
    {pid : Fin G.numRingCtas} {thr : Fin T} {a : Addr}
    {t : Fin G.tokensPerRank} {cl : Fin G.nPerChunk} :
    decodeSymmBufThr G T hT dst seg ch pid thr a = some (t, cl) ↔
      a = G.symmBufAddr dst seg t ch cl ∧ G.ringOwnerCta t cl = pid ∧ ringOwnerThr G T hT t cl = thr := by
  constructor
  · intro h
    simp only [decodeSymmBufThr] at h
    split at h
    · rename_i hcond
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨hsp, hreg⟩ := hcond
      split at h
      · rename_i hlt
        split at h
        · rename_i hown
          simp only [Bool.and_eq_true, beq_iff_eq] at hown
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          refine ⟨?_, hown.1, hown.2⟩
          cases a with
          | mk sp reg idx =>
            simp only at hsp hreg
            subst hsp; subst hreg
            simp only [symmBufAddr, flatCol, Addr.mk.injEq, true_and]
            have h1 : seg.val * G.tokensPerRank + idx / G.totalN % G.tokensPerRank = idx / G.totalN := by
              rw [← hlt.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            have h2 : ch.val * G.nPerChunk + idx % G.totalN % G.nPerChunk = idx % G.totalN := by
              rw [← hlt.2.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            rw [h1, h2, Nat.mul_comm]
            exact (Nat.div_add_mod idx G.totalN).symm
        · simp at h
      · simp at h
    · simp at h
  · rintro ⟨rfl, hpid, hthr⟩
    have htok : (G.symmBufAddr dst seg t ch cl).offset / G.totalN =
        seg.val * G.tokensPerRank + t.val := mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.symmBufAddr dst seg t ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have hseg : (seg.val * G.tokensPerRank + t.val) / G.tokensPerRank = seg.val :=
      mul_add_div_eq t.isLt
    have ht : (seg.val * G.tokensPerRank + t.val) % G.tokensPerRank = t.val :=
      mul_add_mod_eq t.isLt
    have hcond : seg.val = seg.val ∧ ch.val = ch.val ∧ t.val < G.tokensPerRank ∧
        cl.val < G.nPerChunk := ⟨rfl, rfl, t.isLt, cl.isLt⟩
    simp only [decodeSymmBufThr, htok, hcol, hch, hcl, hseg, ht]
    simp [symmBufAddr, hcond, hpid, hthr]

/-- Decode a `moe_out` write target on `(r, ch)` owned by `(pid, thr)`. -/
def decodeOutThr (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (pid : Fin G.numRingCtas) (thr : Fin T) (a : Addr) :
    Option (Fin G.tokensPerRank × Fin G.nPerChunk) :=
  if a.space == .global r.val && a.region == "moe_out" then
    let t' := a.offset / G.totalN
    let col := a.offset % G.totalN
    let ch' := col / G.nPerChunk
    let cl' := col % G.nPerChunk
    if h : ch' = ch.val ∧ t' < G.tokensPerRank ∧ cl' < G.nPerChunk then
      let tF : Fin G.tokensPerRank := ⟨t', h.2.1⟩
      let clF : Fin G.nPerChunk := ⟨cl', h.2.2⟩
      if G.ringOwnerCta tF clF == pid && ringOwnerThr G T hT tF clF == thr then
        some (tF, clF)
      else none
    else none
  else none

theorem decodeOutThr_eq_some_iff {G : D4Geom} {T : Nat} {hT : 2 ≤ T}
    {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {pid : Fin G.numRingCtas} {thr : Fin T} {a : Addr}
    {t : Fin G.tokensPerRank} {cl : Fin G.nPerChunk} :
    decodeOutThr G T hT r ch pid thr a = some (t, cl) ↔
      a = G.outAddr r t ch cl ∧ G.ringOwnerCta t cl = pid ∧ ringOwnerThr G T hT t cl = thr := by
  constructor
  · intro h
    simp only [decodeOutThr] at h
    split at h
    · rename_i hcond
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨hsp, hreg⟩ := hcond
      split at h
      · rename_i hlt
        split at h
        · rename_i hown
          simp only [Bool.and_eq_true, beq_iff_eq] at hown
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          refine ⟨?_, hown.1, hown.2⟩
          cases a with
          | mk sp reg idx =>
            simp only at hsp hreg
            subst hsp; subst hreg
            simp only [outAddr, flatCol, Addr.mk.injEq, true_and]
            have h2 : ch.val * G.nPerChunk + idx % G.totalN % G.nPerChunk = idx % G.totalN := by
              rw [← hlt.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            rw [h2, Nat.mul_comm]
            exact (Nat.div_add_mod idx G.totalN).symm
        · simp at h
      · simp at h
    · simp at h
  · rintro ⟨rfl, hpid, hthr⟩
    have ht : (G.outAddr r t ch cl).offset / G.totalN = t.val := mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.outAddr r t ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have hcond : ch.val = ch.val ∧ t.val < G.tokensPerRank ∧ cl.val < G.nPerChunk :=
      ⟨rfl, t.isLt, cl.isLt⟩
    simp only [decodeOutThr, ht, hcol, hch, hcl]
    simp [outAddr, hcond, hpid, hthr]

/-! ## 4. Per-Thread Segments (`FootprintSound`) -/

/-- Producer post-GEMM store segment: writes all `gemmAddr r seg t slot ch cl` owned by `p`. -/
def prodStoreSeg (G : D4Geom)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Segment :=
  mkThreadGlobalSeg (prodCta G r ch p) 0 ∅
    (fun a => (decodeGemm G r ch p a).isSome)
    (fun σ a => match decodeGemm G r ch p a with
      | some (seg, t, slot, cl) => .of .fp16 (some (vals r seg t slot ch cl))
      | none => σ.cell a)

theorem prodStoreSeg_footprintSound (G : D4Geom) (vals r ch p) :
    (prodStoreSeg G vals r ch p).FootprintSound := by
  apply mkThreadGlobalSeg_footprintSound
  · intro a ha
    cases hd : decodeGemm G r ch p a with
    | none => simp [hd] at ha
    | some u =>
      rcases u with ⟨seg, t, slot, cl⟩
      rw [(decodeGemm_eq_some_iff.mp hd).1]; exact ⟨r.val, rfl⟩
  · intro σ₁ σ₂ _ a ha
    cases hd : decodeGemm G r ch p a with
    | none => simp [hd] at ha
    | some _ => simp

/-- Producer plain counter reset segment (`tl.store(counter_ptr + group_id, 0)` at `:249`/`:330`). -/
def prodResetSeg (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Segment :=
  mkThreadGlobalSeg (prodCta G r ch p) 0 ∅
    (fun a => a == G.cntAddr r ch)
    (fun _ _ => .of .nat 0)

theorem prodResetSeg_footprintSound (G : D4Geom) (r ch p) :
    (prodResetSeg G r ch p).FootprintSound := by
  apply mkThreadGlobalSeg_footprintSound
  · intro a ha; simp only [beq_iff_eq] at ha; rw [ha]; exact ⟨r.val, rfl⟩
  · intro _ _ _ _ _; rfl

/-- Read set of ring consumer thread `(r, pid, thr)` in chunk `ch`, round `rid`. -/
def ringThrReadSet (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Set Addr :=
  let seg := G.ringSegment r rid
  { a | (∃ t cl slot, G.ringOwnerCta t cl = pid ∧ ringOwnerThr G T hT t cl = thr ∧
          a = G.gemmAddr r seg t slot ch cl) ∨
        (rid.val ≠ 0 ∧ ∃ t cl, G.ringOwnerCta t cl = pid ∧ ringOwnerThr G T hT t cl = thr ∧
          a = G.symmBufAddr r seg t ch cl) }

/-- Write set of ring consumer thread `(r, pid, thr)` in chunk `ch`, round `rid`. -/
def ringThrWriteSet (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Set Addr :=
  { a | (if (rid.val + 1 == G.numRanks) then (decodeOutThr G T hT r ch pid thr a).isSome
         else (decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr a).isSome) = true }

/-- Per-thread ring consumer compute-and-store segment for `(r, pid, thr, ch, rid)`. -/
def ringComputeSeg (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Segment :=
  let seg := G.ringSegment r rid
  let isLast := rid.val + 1 == G.numRanks
  let memW : Addr → Bool := fun a =>
    if isLast then (decodeOutThr G T hT r ch pid thr a).isSome
    else (decodeSymmBufThr G T hT (G.ringPeer r) seg ch pid thr a).isSome
  let upd : DistState → Addr → MemCell := fun σ a =>
    let decoded := if isLast then decodeOutThr G T hT r ch pid thr a
                   else decodeSymmBufThr G T hT (G.ringPeer r) seg ch pid thr a
    match decoded with
    | some (t, cl) =>
      let localSum : ℝ := ∑ slot : Fin G.topk, fp16Real (σ.cell (G.gemmAddr r seg t slot ch cl))
      let total : ℝ := if rid.val = 0 then localSum
                       else fp16Real (σ.cell (G.symmBufAddr r seg t ch cl)) + localSum
      .of .fp16 (some total)
    | none => σ.cell a
  mkThreadGlobalSeg (ringCta G r pid) thr.val (ringThrReadSet G T hT r pid thr ch rid) memW upd

theorem ringComputeSeg_footprintSound (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (r pid thr ch rid) :
    (ringComputeSeg G T hT r pid thr ch rid).FootprintSound := by
  unfold ringComputeSeg
  dsimp only
  apply mkThreadGlobalSeg_footprintSound
  · intro a ha
    by_cases hlast : (rid.val + 1 == G.numRanks) = true
    · simp only [hlast, ↓reduceIte] at ha
      cases hd : decodeOutThr G T hT r ch pid thr a with
      | none => simp [hd] at ha
      | some u => rw [(decodeOutThr_eq_some_iff.mp hd).1]; exact ⟨r.val, rfl⟩
    · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at ha
      cases hd : decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr a with
      | none => simp [hd] at ha
      | some u => rw [(decodeSymmBufThr_eq_some_iff.mp hd).1]; exact ⟨(G.ringPeer r).val, rfl⟩
  · intro σ₁ σ₂ hag a ha
    have hdec : ∀ (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk),
        G.ringOwnerCta t cl = pid → ringOwnerThr G T hT t cl = thr →
        (let localSum₁ : ℝ := ∑ slot : Fin G.topk, fp16Real (σ₁.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl))
         let localSum₂ : ℝ := ∑ slot : Fin G.topk, fp16Real (σ₂.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl))
         (if rid.val = 0 then localSum₁ else fp16Real (σ₁.cell (G.symmBufAddr r (G.ringSegment r rid) t ch cl)) + localSum₁) =
         (if rid.val = 0 then localSum₂ else fp16Real (σ₂.cell (G.symmBufAddr r (G.ringSegment r rid) t ch cl)) + localSum₂)) := by
      intro t cl hpid hthr
      have hsum : (∑ slot : Fin G.topk, fp16Real (σ₁.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl))) =
          ∑ slot : Fin G.topk, fp16Real (σ₂.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl)) := by
        refine Finset.sum_congr rfl fun slot _ => ?_
        rw [hag _ (Or.inl ⟨t, cl, slot, hpid, hthr, rfl⟩)]
      by_cases hz : rid.val = 0
      · simp [hz, hsum]
      · simp [hz, hsum, hag _ (Or.inr ⟨hz, t, cl, hpid, hthr, rfl⟩)]
    by_cases hlast : (rid.val + 1 == G.numRanks) = true
    · simp only [hlast, ↓reduceIte] at ha ⊢
      cases hd : decodeOutThr G T hT r ch pid thr a with
      | none => simp [hd] at ha
      | some u =>
        rcases u with ⟨t, cl⟩
        have hinfo := decodeOutThr_eq_some_iff.mp hd
        exact congrArg (fun x => MemCell.of .fp16 (some x)) (hdec t cl hinfo.2.1 hinfo.2.2)
    · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at ha ⊢
      cases hd : decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr a with
      | none => simp [hd] at ha
      | some u =>
        rcases u with ⟨t, cl⟩
        have hinfo := decodeSymmBufThr_eq_some_iff.mp hd
        exact congrArg (fun x => MemCell.of .fp16 (some x)) (hdec t cl hinfo.2.1 hinfo.2.2)

/-! ## 5. Program Counters, Barrier Rounds, Emissions, and `ringPTGeomLaunch` -/

/-- Number of intra-CTA `__syncthreads()` barriers executed per chunk (`2` in round 0, `3` in rounds `1..R-1`). -/
def barriersPerChunk (G : D4Geom) : Nat := 3 * G.numRanks - 1

/-- Barrier round index for post-`signal_wait_until` `__syncthreads()` (`rid > 0`, pinned `:691`). -/
def barRoundA (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  ch.val * barriersPerChunk G + 3 * rid.val

/-- Barrier round index for pre-publish `__syncthreads()` (every `rid`, pinned `:724`). -/
def barRoundB (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  ch.val * barriersPerChunk G + 3 * rid.val + 1

/-- Barrier round index for round-closing `__syncthreads()` (every `rid`, pinned `:731`). -/
def barRoundC (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  ch.val * barriersPerChunk G + 3 * rid.val + 2

theorem barRoundA_pos (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) (hpos : 0 < rid.val) :
    0 < barRoundA G ch rid := by
  unfold barRoundA; omega

theorem barRoundB_pos (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    0 < barRoundB G ch rid := by
  unfold barRoundB; omega

theorem barRoundC_pos (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    0 < barRoundC G ch rid := by
  unfold barRoundC; omega

/-- Combined program counter for producer CTAs and per-thread ring consumer agents. -/
inductive RingPTPC (G : D4Geom) where
  | prodStore
  | prodSetFlag
  | prodResetCnt
  | prodDone
  | rWaitFlag (ch : Fin G.nChunks)
  | rWaitSig (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rBarAArr (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rBarAWait (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rCompute (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rBarBWait (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rRsRmw (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rFence (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rSignal (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rBarCArr (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rBarCWait (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | rDone
  deriving DecidableEq

/-- Next ring consumer PC after completing Barrier C of `(ch, rid)`. -/
def ringNextPC (G : D4Geom) {T : Nat} (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    RingPTPC G :=
  if h : rid.val + 1 < G.numRanks then
    if thr.val == 0 then .rWaitSig ch ⟨rid.val + 1, h⟩
    else .rBarAArr ch ⟨rid.val + 1, h⟩
  else if hch : ch.val + 1 < G.nChunks then
    .rWaitFlag ⟨ch.val + 1, hch⟩
  else
    .rDone

-- Producer emissions
def cntRmwEm (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Emission :=
  ⟨prodAgent G r ch p, .bump ⟨.word (G.cntAddr r ch), .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

def prodCntCont (G : D4Geom) : List (Option MemCell) → RingPTPC G
  | [some (.of .nat old)] => if old + 1 == G.numProdPerChunk then .prodSetFlag else .prodDone
  | _ => .prodDone

def flagSetEm (G : D4Geom) (persist : Bool) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Emission :=
  ⟨prodAgent G r ch p,
    .bump ⟨.word (G.flagAddr r ch), .set, 1, .atomic (if persist then .sys else .gpu) .release⟩, .noValue⟩

-- Ring thread emissions
def waitFlagEm (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) : Emission :=
  ⟨ringThr G r pid thr, .wait (.word (G.flagAddr r ch)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def barArrEm (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) : Emission :=
  ⟨ringThr G r pid thr, .bump ⟨ctaBar G r pid, .add, 1, .atomic .cta .release⟩, .noValue⟩

def barWaitEm (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (k : Nat) : Emission :=
  ⟨ringThr G r pid thr, .wait (ctaBar G r pid) .ge (k * T) (.atomic .cta .acquire), .noValue⟩

def waitSigEm (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Emission :=
  ⟨ringThr G r pid thr, .wait (.word (G.symmSigAddr r ch (G.ringSegment r rid))) .eq 1 (.shmem .acquire), .noValue⟩

def rsCntRmwEm (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Emission :=
  ⟨ringThr G r pid thr, .bump ⟨.word (G.rsCntAddr r ch (G.ringSegment r rid)), .add, 1, .atomic .sys .acqRel⟩, .noValue⟩

def rsCntCont (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : List (Option MemCell) → RingPTPC G
  | [some (.of .nat old)] => if old + 1 == G.numRingCtas then .rFence ch rid else .rBarCArr ch rid
  | _ => .rBarCArr ch rid

def fenceEm (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) : Emission :=
  ⟨ringThr G r pid thr, .fence (.shmem .release), .noValue⟩

def sigSetEm (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Emission :=
  ⟨ringThr G r pid thr,
    .bump ⟨.word (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)), .set, 1, .shmem .release⟩, .noValue⟩

/-- Producer CTA program (`persist = false` ordinary `gpu` release; `true` persistent `sys` release). -/
def prodProg (G : D4Geom) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    AgentProgram (RingPTPC G) where
  segment
    | .prodStore => prodStoreSeg G vals r ch p
    | .prodResetCnt => prodResetSeg G r ch p
    | _ => thrIdleSeg (prodCta G r ch p) 0
  next pc _ :=
    match pc with
    | .prodStore => .emitGroup (cntRmwEm G r ch p) [] (prodCntCont G)
    | .prodSetFlag => .emitGroup (flagSetEm G persist r ch p) [] (fun _ => .prodResetCnt)
    | _ => .finish

/-- Per-thread ring consumer transition function (`moe_reduce_rs_fixed.py:666–731`). -/
def ringNext (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) : RingPTPC G → Next (RingPTPC G)
  | .rWaitFlag ch =>
      .emitGroup (waitFlagEm G r pid thr ch) [] (fun _ => .rCompute ch ⟨0, G.numRanks_pos⟩)
  | .rWaitSig ch rid =>
      .emitGroup (waitSigEm G r pid thr ch rid) [] (fun _ => .rBarAArr ch rid)
  | .rBarAArr ch rid =>
      .emitGroup (barArrEm G r pid thr) [] (fun _ => .rBarAWait ch rid)
  | .rBarAWait ch rid =>
      .emitGroup (barWaitEm G T r pid thr (barRoundA G ch rid)) [] (fun _ => .rCompute ch rid)
  | .rCompute ch rid =>
      .emitGroup (barArrEm G r pid thr) [] (fun _ => .rBarBWait ch rid)
  | .rBarBWait ch rid =>
      .emitGroup (barWaitEm G T r pid thr (barRoundB G ch rid)) []
        (fun _ => if thr.val == 0 then .rRsRmw ch rid else .rBarCArr ch rid)
  | .rRsRmw ch rid =>
      .emitGroup (rsCntRmwEm G r pid thr ch rid) [] (rsCntCont G ch rid)
  | .rFence ch rid =>
      .emitGroup (fenceEm G r pid thr) [] (fun _ => .rSignal ch rid)
  | .rSignal ch rid =>
      .emitGroup (sigSetEm G r pid thr ch rid) [] (fun _ => .rBarCArr ch rid)
  | .rBarCArr ch rid =>
      .emitGroup (barArrEm G r pid thr) [] (fun _ => .rBarCWait ch rid)
  | .rBarCWait ch rid =>
      .emitGroup (barWaitEm G T r pid thr (barRoundC G ch rid)) [] (fun _ => ringNextPC G thr ch rid)
  | _ => .finish

/-- Per-thread ring consumer program for thread `(r, pid, thr)`. -/
def ringThrProg (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) :
    AgentProgram (RingPTPC G) where
  segment
    | .rCompute ch rid => ringComputeSeg G T hT r pid thr ch rid
    | _ => thrIdleSeg (ringCta G r pid) thr.val
  next pc _ := ringNext G T r pid thr pc

/-- Idle program for non-launched agents. -/
def idleProg (G : D4Geom) (a : Agent) : AgentProgram (RingPTPC G) where
  segment _ := { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Complete per-thread parametric D4 ring `Dist.Launch` over arbitrary `G : D4Geom` and `T ≥ 2`
threads per ring CTA, with explicit `T`-member CTA barrier rosters (`ptGeomRoster G T`). -/
def ringPTGeomLaunch (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) : Launch (RingPTPC G) where
  program a :=
    match ptGeomWho? G T a with
    | some (.prod r ch p) => prodProg G persist vals r ch p
    | some (.ring r pid thr) => ringThrProg G T hT r pid thr
    | none => idleProg G a
  start a :=
    match ptGeomWho? G T a with
    | some (.prod _ _ _) => some .prodStore
    | some (.ring _ _ _) => some (.rWaitFlag ⟨0, G.nChunks_pos⟩)
    | none => none
  symm := isSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster := ptGeomRoster G T
  cells := w

theorem ringPTGeomLaunch_prog_prod (G T hT persist reach w vals r ch p) :
    (ringPTGeomLaunch G T hT persist reach w vals).program (prodAgent G r ch p) =
      prodProg G persist vals r ch p := by
  unfold ringPTGeomLaunch; dsimp only
  change (match ptGeomWho? G T (PTGeomWho.prod (T := T) r ch p).agent with
    | some (.prod r ch p) => prodProg G persist vals r ch p
    | some (.ring r pid thr) => ringThrProg G T hT r pid thr
    | none => idleProg G (PTGeomWho.prod (T := T) r ch p).agent) = _
  rw [ptGeomWho?_agent]

theorem ringPTGeomLaunch_prog_ring (G T hT persist reach w vals r pid thr) :
    (ringPTGeomLaunch G T hT persist reach w vals).program (ringThr G r pid thr) =
      ringThrProg G T hT r pid thr := by
  unfold ringPTGeomLaunch; dsimp only
  change (match ptGeomWho? G T (PTGeomWho.ring r pid thr).agent with
    | some (.prod r ch p) => prodProg G persist vals r ch p
    | some (.ring r pid thr) => ringThrProg G T hT r pid thr
    | none => idleProg G (PTGeomWho.ring r pid thr).agent) = _
  rw [ptGeomWho?_agent]

/-- Initial cleared-flag precondition matching `run_moe_reduce_rs` (`:924–929`, first call). -/
structure ClearedPTGeomFlags (G : D4Geom) (s : DistState) : Prop where
  cntZero : ∀ r ch, s.cell (G.cntAddr r ch) = .of .nat 0
  flagZero : ∀ r ch, s.cell (G.flagAddr r ch) = .of .nat 0
  rsCntZero : ∀ r ch seg, s.cell (G.rsCntAddr r ch seg) = .of .nat 0
  symmSigZero : ∀ dst ch seg, s.cell (G.symmSigAddr dst ch seg) = .of .nat 0

/-! ## 6. Unconditional `SoundLaunch` (Full `RosterDiscipline` on Parametric `T`-Thread CTA Barriers) -/

/-- Number of `ctaBar G r pid` arrivals already fired by a ring thread at `pc : RingPTPC G`. -/
def barArrAt (G : D4Geom) : RingPTPC G → Nat
  | .rWaitFlag ch => ch.val * barriersPerChunk G
  | .rWaitSig ch rid => ch.val * barriersPerChunk G + (if rid.val = 0 then 0 else 3 * rid.val - 1)
  | .rBarAArr ch rid => ch.val * barriersPerChunk G + (if rid.val = 0 then 0 else 3 * rid.val - 1)
  | .rBarAWait ch rid => barRoundA G ch rid
  | .rCompute ch rid => barRoundA G ch rid
  | .rBarBWait ch rid => barRoundB G ch rid
  | .rRsRmw ch rid => barRoundB G ch rid
  | .rFence ch rid => barRoundB G ch rid
  | .rSignal ch rid => barRoundB G ch rid
  | .rBarCArr ch rid => barRoundB G ch rid
  | .rBarCWait ch rid => barRoundC G ch rid
  | .rDone => G.nChunks * barriersPerChunk G
  | _ => 0

/-- Whether a ring thread at `pc` is a valid reachable ring stage (`rid > 0` for `rWaitSig`/`rBarA*`). -/
def isValidRingPC (G : D4Geom) : RingPTPC G → Prop
  | .rWaitFlag _ => True
  | .rWaitSig _ rid | .rBarAArr _ rid | .rBarAWait _ rid => 0 < rid.val
  | .rCompute _ _ | .rBarBWait _ _ | .rRsRmw _ _ | .rFence _ _ | .rSignal _ _
  | .rBarCArr _ _ | .rBarCWait _ _ | .rDone => True
  | _ => False

/-- Whether a ring thread at `pc` has already passed its `barArrAt G pc`-th barrier wait
(meaning `barArrAt G pc = 0` or the wait event for `barArrAt G pc * T` is in the trace). -/
def waitPassedAt (G : D4Geom) : RingPTPC G → Bool
  | .rWaitFlag _ | .rWaitSig _ _ | .rBarAArr _ _
  | .rCompute _ _ | .rRsRmw _ _ | .rFence _ _ | .rSignal _ _ | .rBarCArr _ _ | .rDone => true
  | _ => false

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem trace_arrivals_append_one (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c =
      Trace.arrivals tr who c + if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

private theorem ringNextPC_props {G : D4Geom} {T : Nat} (thr : Fin T)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    isValidRingPC G (ringNextPC G thr ch rid) ∧
    barArrAt G (ringNextPC G thr ch rid) = barRoundC G ch rid ∧
    waitPassedAt G (ringNextPC G thr ch rid) = true := by
  unfold ringNextPC
  by_cases hrid : rid.val + 1 < G.numRanks
  · simp only [hrid, ↓reduceDIte]
    cases h0 : (thr.val == 0) <;> simp only [↓reduceIte, Bool.false_eq_true]
    · refine ⟨by simp [isValidRingPC], ?_, rfl⟩
      simp only [barArrAt, barRoundC]
      have hne : rid.val + 1 ≠ 0 := by omega
      simp only [hne, ↓reduceIte]; omega
    · refine ⟨by simp [isValidRingPC], ?_, rfl⟩
      simp only [barArrAt, barRoundC]
      have hne : rid.val + 1 ≠ 0 := by omega
      simp only [hne, ↓reduceIte]; omega
  · simp only [hrid, ↓reduceDIte]
    have hlast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
    have hR := G.hRanks
    by_cases hch : ch.val + 1 < G.nChunks
    · simp only [hch, ↓reduceDIte]
      refine ⟨trivial, ?_, rfl⟩
      simp only [barArrAt, barRoundC, barriersPerChunk]
      rw [Nat.add_mul, Nat.one_mul]; omega
    · simp only [hch, ↓reduceDIte]
      have hclast : ch.val + 1 = G.nChunks := by have := ch.isLt; omega
      refine ⟨trivial, ?_, rfl⟩
      simp only [barArrAt, barRoundC, barriersPerChunk]
      have hm : G.nChunks * (3 * G.numRanks - 1) = (ch.val + 1) * (3 * G.numRanks - 1) :=
        congrArg (· * _) hclast.symm
      rw [hm, Nat.add_mul, Nat.one_mul]; omega

private theorem ringNext_props {G : D4Geom} {T : Nat} {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {thr : Fin T} {p : RingPTPC G} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → RingPTPC G}
    (hv : isValidRingPC G p)
    (hnx : ringNext G T r pid thr p = .emitGroup h tl k) :
    tl = [] ∧ h.actor = ringThr G r pid thr ∧ (∀ tr, h.event ≠ .initiate tr) ∧
    (∀ vs, isValidRingPC G (k vs)) := by
  cases p <;> simp only [ringNext] at hnx <;> (try cases hnx)
  all_goals refine ⟨rfl, rfl, fun tr he => ?_, fun vs => ?_⟩
  all_goals first
    | (simp [waitFlagEm, waitSigEm, barArrEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm] at he)
    | trivial
    | exact hv
    | (split <;> trivial)
    | (unfold rsCntCont; split <;> (try split) <;> trivial)
    | exact (ringNextPC_props thr _ _).1

private theorem ringNext_barStep {G : D4Geom} {T : Nat} {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {thr : Fin T} {p : RingPTPC G} {h : Emission} {k : List (Option MemCell) → RingPTPC G}
    {tr : Trace} {vs : List (Option MemCell)}
    (hv : isValidRingPC G p)
    (hnx : ringNext G T r pid thr p = .emitGroup h [] k)
    (harr : Trace.arrivals tr (ringThr G r pid thr) (ctaBar G r pid) = barArrAt G p)
    (hwp : waitPassedAt G p = true → barArrAt G p = 0 ∨
      (ringThr G r pid thr, .wait (ctaBar G r pid) .ge (barArrAt G p * T) (.atomic .cta .acquire)) ∈ tr) :
    Trace.arrivals (tr ++ [(h.actor, h.event)]) (ringThr G r pid thr) (ctaBar G r pid) = barArrAt G (k vs) ∧
    (waitPassedAt G (k vs) = true → barArrAt G (k vs) = 0 ∨
      (ringThr G r pid thr, .wait (ctaBar G r pid) .ge (barArrAt G (k vs) * T) (.atomic .cta .acquire)) ∈
        tr ++ [(h.actor, h.event)]) := by
  rw [trace_arrivals_append_one]
  cases p <;> simp only [ringNext] at hnx <;> (try cases hnx)
  · -- rWaitFlag ch → rCompute ch 0
    refine ⟨by simp [waitFlagEm, Event.bump?, harr, barArrAt, barRoundA], fun _ => ?_⟩
    rcases hwp rfl with h0 | hmem
    · left; simpa [barArrAt, barRoundA] using h0
    · right; exact List.mem_append_left _ (by simpa [barArrAt, barRoundA] using hmem)
  · -- rWaitSig ch rid → rBarAArr ch rid
    refine ⟨by simp [waitSigEm, Event.bump?, harr, barArrAt], fun _ => ?_⟩
    rcases hwp rfl with h0 | hmem
    · left; simpa [barArrAt] using h0
    · right; exact List.mem_append_left _ (by simpa [barArrAt] using hmem)
  · -- rBarAArr ch rid → rBarAWait ch rid (arrives! rid > 0)
    have hpos : 0 < _ := hv
    have hne : _ ≠ 0 := Nat.ne_of_gt hpos
    refine ⟨by simp [barArrEm, Event.bump?, harr, barArrAt, barRoundA, hne]; omega,
            fun hf => by simp [waitPassedAt] at hf⟩
  · -- rBarAWait ch rid → rCompute ch rid (passes wait!)
    refine ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
            fun _ => .inr (by simp [barWaitEm, barArrAt])⟩
  · -- rCompute ch rid → rBarBWait ch rid (arrives!)
    refine ⟨by simp [barArrEm, Event.bump?, harr, barArrAt, barRoundA, barRoundB],
            fun hf => by simp [waitPassedAt] at hf⟩
  · -- rBarBWait ch rid → rRsRmw / rBarCArr (passes wait!)
    cases h0 : (thr.val == 0) <;> simp only [↓reduceIte, Bool.false_eq_true]
    · exact ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
             fun _ => .inr (by simp [barWaitEm, barArrAt])⟩
    · exact ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
             fun _ => .inr (by simp [barWaitEm, barArrAt])⟩
  · -- rRsRmw ch rid → rFence / rBarCArr
    rename_i ch' rid'
    have hstep : barArrAt G (rsCntCont G ch' rid' vs) = barRoundB G ch' rid' := by
      unfold rsCntCont; split
      · split <;> rfl
      · rfl
    refine ⟨by rw [hstep, harr]; simp [rsCntRmwEm, Event.bump?, ctaBar, barArrAt], fun _ => ?_⟩
    rw [hstep]
    rcases hwp rfl with h0 | hmem
    · exact .inl (by simpa [barArrAt] using h0)
    · exact .inr (List.mem_append_left _ (by simpa [barArrAt] using hmem))
  · -- rFence ch rid → rSignal ch rid
    refine ⟨by simp [fenceEm, Event.bump?, harr, barArrAt], fun _ => ?_⟩
    rcases hwp rfl with h0 | hmem
    · exact .inl (by simpa [barArrAt] using h0)
    · exact .inr (List.mem_append_left _ (by simpa [barArrAt] using hmem))
  · -- rSignal ch rid → rBarCArr ch rid
    refine ⟨by rw [harr]; simp [sigSetEm, Event.bump?, ctaBar, barArrAt], fun _ => ?_⟩
    rcases hwp rfl with h0 | hmem
    · exact .inl (by simpa [barArrAt] using h0)
    · exact .inr (List.mem_append_left _ (by simpa [barArrAt] using hmem))
  · -- rBarCArr ch rid → rBarCWait ch rid (arrives!)
    refine ⟨by simp [barArrEm, Event.bump?, harr, barArrAt, barRoundB, barRoundC],
            fun hf => by simp [waitPassedAt] at hf⟩
  · -- rBarCWait ch rid → ringNextPC (passes wait!)
    rename_i ch' rid'
    have hp := ringNextPC_props (G := G) thr ch' rid'
    refine ⟨by rw [hp.2.1]; simp [barWaitEm, Event.bump?, harr, barArrAt],
            fun _ => .inr (by rw [hp.2.1]; simp [barWaitEm])⟩

private theorem ringNext_rosterStep {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T} {p : RingPTPC G}
    {h : Emission} {k : List (Option MemCell) → RingPTPC G} {tr : Trace}
    (hv : isValidRingPC G p)
    (hnx : ringNext G T r pid thr p = .emitGroup h [] k)
    (harr : Trace.arrivals tr (ringThr G r pid thr) (ctaBar G r pid) = barArrAt G p)
    (hwp : waitPassedAt G p = true → barArrAt G p = 0 ∨
      (ringThr G r pid thr, .wait (ctaBar G r pid) .ge (barArrAt G p * T) (.atomic .cta .acquire)) ∈ tr) :
    ∀ c, c.IsBarrier →
      (∀ b, h.event.bump? = some b → b.counter = c →
        ∃ members m, (ringPTGeomLaunch G T hT persist reach w vals).roster c = some members ∧ members.Nodup ∧
          (ringPTGeomLaunch G T hT persist reach w vals).initialCount c = 0 ∧
          h.actor ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr h.actor c = 0 ∨
            ∃ m', (h.actor, .wait c .ge (Trace.arrivals tr h.actor c * members.length) m') ∈ tr)) ∧
      (∀ cmp n m members, h.event = .wait c cmp n m →
        (ringPTGeomLaunch G T hT persist reach w vals).roster c = some members →
        h.actor ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr h.actor c ∧
          n = Trace.arrivals tr h.actor c * members.length) := by
  intro c hbar
  cases p <;> simp only [ringNext] at hnx <;> (try cases hnx)
  · exact ⟨fun b hb => by simp [waitFlagEm, Event.bump?] at hb,
      fun _ _ _ _ hw _ => by simp [waitFlagEm] at hw; rcases hw with ⟨rfl, _⟩; exact hbar.elim⟩
  · exact ⟨fun b hb => by simp [waitSigEm, Event.bump?] at hb,
      fun _ _ _ _ hw _ => by simp [waitSigEm] at hw; rcases hw with ⟨rfl, _⟩; exact hbar.elim⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    refine ⟨ctaRoster G T r pid, .atomic .cta .release, ptGeomRoster_ctaBar G T r pid,
      ctaRoster_nodup G T r pid, rfl, ringThr_mem_ctaRoster G r pid thr, rfl, ?_⟩
    rcases hwp rfl with h0 | hmem
    · left; dsimp only [barArrEm]; rw [harr]; exact h0
    · right; exact ⟨.atomic .cta .acquire, by simpa [barArrEm, harr, ctaRoster_length] using hmem⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptGeomRoster G T (ctaBar G r pid) = some ms at hro
    rw [ptGeomRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm]
    exact ⟨ringThr_mem_ctaRoster G r pid thr, rfl, by rw [harr]; exact barRoundA_pos G _ _ hv,
           by rw [harr, ctaRoster_length]; rfl⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    refine ⟨ctaRoster G T r pid, .atomic .cta .release, ptGeomRoster_ctaBar G T r pid,
      ctaRoster_nodup G T r pid, rfl, ringThr_mem_ctaRoster G r pid thr, rfl, ?_⟩
    rcases hwp rfl with h0 | hmem
    · left; dsimp only [barArrEm]; rw [harr]; exact h0
    · right; exact ⟨.atomic .cta .acquire, by simpa [barArrEm, harr, ctaRoster_length] using hmem⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptGeomRoster G T (ctaBar G r pid) = some ms at hro
    rw [ptGeomRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm]
    exact ⟨ringThr_mem_ctaRoster G r pid thr, rfl, by rw [harr]; exact barRoundB_pos G _ _,
           by rw [harr, ctaRoster_length]; rfl⟩
  · exact ⟨fun b hb hbc => by
        simp only [rsCntRmwEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc; exact hbar.elim,
      fun _ _ _ _ hw _ => by simp [rsCntRmwEm] at hw⟩
  · exact ⟨fun b hb => by simp [fenceEm, Event.bump?] at hb,
      fun _ _ _ _ hw _ => by simp [fenceEm] at hw⟩
  · exact ⟨fun b hb hbc => by
        simp only [sigSetEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc; exact hbar.elim,
      fun _ _ _ _ hw _ => by simp [sigSetEm] at hw⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    refine ⟨ctaRoster G T r pid, .atomic .cta .release, ptGeomRoster_ctaBar G T r pid,
      ctaRoster_nodup G T r pid, rfl, ringThr_mem_ctaRoster G r pid thr, rfl, ?_⟩
    rcases hwp rfl with h0 | hmem
    · left; dsimp only [barArrEm]; rw [harr]; exact h0
    · right; exact ⟨.atomic .cta .acquire, by simpa [barArrEm, harr, ctaRoster_length] using hmem⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptGeomRoster G T (ctaBar G r pid) = some ms at hro
    rw [ptGeomRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm]
    exact ⟨ringThr_mem_ctaRoster G r pid thr, rfl, by rw [harr]; exact barRoundC_pos G _ _,
           by rw [harr, ctaRoster_length]; rfl⟩

/-- Auxiliary invariant for unconditional `SoundLaunch` of `ringPTGeomLaunch`. -/
private structure PTSoundInv (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (c : Config (RingPTPC G)) : Prop where
  noPending : c.pending = []
  ownerMatch : ∀ occ ∈ c.history, ∀ a, occ.program? = some a → occ.owner = a
  otherNone : ∀ a, ptGeomWho? G T a = none → c.pc a = none
  prodWait : ∀ r ch p h tl k,
    c.pc (prodAgent G r ch p) = some (.waiting h tl k) →
    tl = [] ∧ h.actor = prodAgent G r ch p ∧
    (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ ctr cmp n m, h.event = .wait ctr cmp n m → ¬ ctr.IsBarrier) ∧
    (∀ tr, h.event ≠ .initiate tr)
  ringState : ∀ r pid (thr : Fin T),
    match c.pc (ringThr G r pid thr) with
    | none => True
    | some (.ready p) =>
        isValidRingPC G p ∧
        Trace.arrivals c.trace (ringThr G r pid thr) (ctaBar G r pid) = barArrAt G p ∧
        (waitPassedAt G p = true → barArrAt G p = 0 ∨
          (ringThr G r pid thr, .wait (ctaBar G r pid) .ge (barArrAt G p * T) (.atomic .cta .acquire)) ∈ c.trace)
    | some (.waiting h tl k) =>
        ∃ p : RingPTPC G, isValidRingPC G p ∧
          ringNext G T r pid thr p = .emitGroup h tl k ∧
          Trace.arrivals c.trace (ringThr G r pid thr) (ctaBar G r pid) = barArrAt G p ∧
          (waitPassedAt G p = true → barArrAt G p = 0 ∨
            (ringThr G r pid thr, .wait (ctaBar G r pid) .ge (barArrAt G p * T) (.atomic .cta .acquire)) ∈ c.trace)
  rosterOK : RosterDiscipline (ringPTGeomLaunch G T hT persist reach w vals) c.trace

private theorem ptSoundInv_init (G T hT persist reach w vals s) :
    PTSoundInv G T hT persist reach w vals ((ringPTGeomLaunch G T hT persist reach w vals).initial s) where
  noPending := rfl
  ownerMatch := fun _ hc => by cases hc
  otherNone := fun a h => by simp [Launch.initial, ringPTGeomLaunch, h]
  prodWait := fun r ch p _ _ _ hpc => by
    change (Launch.initial (ringPTGeomLaunch G T hT persist reach w vals) s).pc
      (PTGeomWho.prod (T := T) r ch p).agent = _ at hpc
    simp [Launch.initial, ringPTGeomLaunch, ptGeomWho?_agent] at hpc
  ringState := fun r pid thr => by
    have hpc : ((ringPTGeomLaunch G T hT persist reach w vals).initial s).pc (ringThr G r pid thr) =
        some (.ready (.rWaitFlag ⟨0, G.nChunks_pos⟩)) := by
      change (Launch.initial (ringPTGeomLaunch G T hT persist reach w vals) s).pc
        (PTGeomWho.ring r pid thr).agent = _
      simp [Launch.initial, ringPTGeomLaunch, ptGeomWho?_agent]
    rw [hpc]
    refine ⟨trivial, by simp [Launch.initial, Machine.trace, Trace.arrivals, barArrAt],
            fun _ => .inl (by simp [barArrAt])⟩
  rosterOK := fun _ _ _ htr => by simp [Launch.initial, Machine.trace] at htr

private theorem ptSoundInv_step {G T hT persist reach w vals c₁ c₂ ch}
    (inv : PTSoundInv G T hT persist reach w vals c₁)
    (stp : step (ringPTGeomLaunch G T hT persist reach w vals) c₁ ch c₂) :
    PTSoundInv G T hT persist reach w vals c₂ := by
  let L := ringPTGeomLaunch G T hT persist reach w vals
  cases stp with
  | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC _ _ _ _ =>
    have htr : Machine.trace { c₁.toMachine with mem := mem', history := c₁.history ++ [.segment a (seg.reads c₁.mem) (seg.writes c₁.mem)] } = c₁.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    refine {
      noPending := inv.noPending
      ownerMatch := fun occ hocc a' ha' => by
        simp only [List.mem_append, List.mem_singleton] at hocc
        rcases hocc with h1 | rfl
        · exact inv.ownerMatch occ h1 a' ha'
        · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢; exact ha'
      otherNone := fun a' hnone => by
        dsimp only
        by_cases he : a' = a
        · subst he; rw [inv.otherNone a' hnone] at atPC; cases atPC
        · rw [Function.update_of_ne he]; exact inv.otherNone a' hnone
      prodWait := fun r ch p h tl k hpc => by
        dsimp only at hpc
        by_cases he : prodAgent G r ch p = a
        · subst he; rw [Function.update_self, ringPTGeomLaunch_prog_prod] at hpc
          cases pc <;> simp [prodProg, Next.cursor] at hpc
          · obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact ⟨rfl, rfl, fun b hb => by simp [cntRmwEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
              fun _ _ _ _ hw => by simp [cntRmwEm] at hw, fun _ hi => by simp [cntRmwEm] at hi⟩
          · obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact ⟨rfl, rfl, fun b hb => by simp [flagSetEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
              fun _ _ _ _ hw => by simp [flagSetEm] at hw, fun _ hi => by simp [flagSetEm] at hi⟩
        · rw [Function.update_of_ne he] at hpc
          exact inv.prodWait r ch p h tl k hpc
      ringState := fun r pid thr => by
        rw [htr]; dsimp only
        by_cases he : ringThr G r pid thr = a
        · subst he
          have hrs := inv.ringState r pid thr
          rw [atPC] at hrs
          obtain ⟨hv, harr, hwp⟩ := hrs
          rw [Function.update_self, ringPTGeomLaunch_prog_ring]
          cases hnx : ringNext G T r pid thr pc with
          | finish => simp [ringThrProg, hnx, Next.cursor]
          | emitGroup h tl k =>
            simp only [ringThrProg, hnx, Next.cursor]
            exact ⟨pc, hv, hnx, harr, hwp⟩
        · rw [Function.update_of_ne he]
          exact inv.ringState r pid thr
      rosterOK := by rw [htr]; exact inv.rosterOK
    }
  | @fire a h tl k final vals' atPC _ events =>
    cases hw : ptGeomWho? G T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptGeomWho? hw; subst ha
      cases who with
      | prod r ch p =>
        dsimp only [PTGeomWho.agent] at atPC ⊢
        obtain ⟨rfl, hact, hnb, hnw, hni⟩ := inv.prodWait r ch p h tl k atPC
        cases events with
        | cons _ _ _ fstep rest0 =>
          cases rest0 with
          | nil =>
            rename_i mem' pending' v' _ _ _
            have hpend : pending' = [] := by
              cases fstep with
              | initiate _ tr _ => exact (hni tr rfl).elim
              | _ => exact inv.noPending
            have htr_eq : Machine.trace { mem := mem', history := c₁.history ++ [.issued (prodAgent G r ch p) h], pending := pending' } =
                c₁.trace ++ [(h.actor, h.event)] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            refine {
              noPending := hpend
              ownerMatch := fun occ hocc a' ha' => by
                simp only [List.mem_append, List.mem_singleton] at hocc
                rcases hocc with h1 | rfl
                · exact inv.ownerMatch occ h1 a' ha'
                · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢
                  rw [← ha', hact]; rfl
              otherNone := fun a' hnone => by
                dsimp only
                have hne : a' ≠ prodAgent G r ch p := fun he => by
                  subst he; change ptGeomWho? G T (PTGeomWho.prod (T := T) r ch p).agent = none at hnone
                  rw [ptGeomWho?_agent] at hnone; cases hnone
                rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
              prodWait := fun r' ch' p' h' tl' k' hpc => by
                dsimp only at hpc
                by_cases he : prodAgent G r' ch' p' = prodAgent G r ch p
                · rw [he, Function.update_self] at hpc; cases hpc
                · rw [Function.update_of_ne he] at hpc; exact inv.prodWait r' ch' p' h' tl' k' hpc
              ringState := fun r' pid' thr' => by
                dsimp only [PTGeomWho.agent]
                rw [htr_eq, Function.update_of_ne (prodAgent_ne_ringThr r ch p r' pid' thr').symm]
                have hne_act : h.actor ≠ ringThr G r' pid' thr' := by
                  rw [hact]; exact prodAgent_ne_ringThr r ch p r' pid' thr'
                have harr_eq : Trace.arrivals (c₁.trace ++ [(h.actor, h.event)]) (ringThr G r' pid' thr') (ctaBar G r' pid') =
                    Trace.arrivals c₁.trace (ringThr G r' pid' thr') (ctaBar G r' pid') := by
                  rw [trace_arrivals_append_one]; simp [hne_act]
                have hrs := inv.ringState r' pid' thr'
                cases hc : c₁.pc (ringThr G r' pid' thr') with
                | none => trivial
                | some cur =>
                  rw [hc] at hrs
                  cases cur with
                  | ready pc' =>
                    exact ⟨hrs.1, harr_eq.trans hrs.2.1, fun hp => (hrs.2.2 hp).imp id (List.mem_append_left _)⟩
                  | waiting h' tl' k' =>
                    obtain ⟨p', hv', hnx', ha', hw'⟩ := hrs
                    exact ⟨p', hv', hnx', harr_eq.trans ha', fun hp => (hw' hp).imp id (List.mem_append_left _)⟩
              rosterOK := by
                dsimp only [PTGeomWho.agent]
                rw [htr_eq]
                intro pre x post hsplit ctr hbar
                have hlen : pre.length ≤ c₁.trace.length := by
                  have := congrArg List.length hsplit
                  simp only [List.length_append, List.length_cons, List.length_nil] at this; omega
                by_cases hlt : pre.length < c₁.trace.length
                · have htake : pre = c₁.trace.take pre.length := by
                    have := congrArg (List.take pre.length) hsplit
                    simp only [List.take_left, List.take_append_of_le_length (Nat.le_of_lt hlt)] at this
                    exact this.symm
                  have hdrop := congrArg (List.drop pre.length) hsplit
                  rw [List.drop_left, List.drop_append_of_le_length (Nat.le_of_lt hlt)] at hdrop
                  cases htl : c₁.trace.drop pre.length with
                  | nil =>
                    have := congrArg List.length htl; simp at this; omega
                  | cons y ys =>
                    rw [htl] at hdrop; simp only [List.cons_append, List.cons.injEq] at hdrop
                    obtain ⟨hy, _⟩ := hdrop
                    have htr1 : c₁.trace = pre ++ x :: ys := by
                      rw [htake, ← hy, ← htl, List.take_append_drop]
                    exact inv.rosterOK pre x ys htr1 ctr hbar
                · have hpeq : pre.length = c₁.trace.length := by omega
                  have hsplit' := List.append_inj hsplit hpeq.symm
                  obtain ⟨rfl, htail⟩ := hsplit'
                  simp only [List.cons.injEq] at htail
                  obtain ⟨rfl, _⟩ := htail
                  exact ⟨fun b hb hbc => (hnb b hb (hbc ▸ hbar)).elim,
                    fun cmp n m ms hew _ => (hnw ctr cmp n m hew hbar).elim⟩
            }
      | ring r pid thr =>
        dsimp only [PTGeomWho.agent] at atPC ⊢
        have hrs0 := inv.ringState r pid thr
        rw [atPC] at hrs0
        obtain ⟨p0, hv0, hnx0, harr0, hwp0⟩ := hrs0
        obtain ⟨rfl, hact, hni, hvalid_next⟩ := ringNext_props hv0 hnx0
        cases events with
        | cons _ _ _ fstep rest0 =>
          cases rest0 with
          | nil =>
            rename_i mem' pending' v' _ _ _
            have hpend : pending' = [] := by
              cases fstep with
              | initiate _ tr _ => exact (hni tr rfl).elim
              | _ => exact inv.noPending
            have htr_eq : Machine.trace { mem := mem', history := c₁.history ++ [.issued (ringThr G r pid thr) h], pending := pending' } =
                c₁.trace ++ [(h.actor, h.event)] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            refine {
              noPending := hpend
              ownerMatch := fun occ hocc a' ha' => by
                simp only [List.mem_append, List.mem_singleton] at hocc
                rcases hocc with h1 | rfl
                · exact inv.ownerMatch occ h1 a' ha'
                · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢
                  rw [← ha', hact]; rfl
              otherNone := fun a' hnone => by
                dsimp only
                have hne : a' ≠ ringThr G r pid thr := fun he => by
                  subst he; change ptGeomWho? G T (PTGeomWho.ring r pid thr).agent = none at hnone
                  rw [ptGeomWho?_agent] at hnone; cases hnone
                rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
              prodWait := fun r' ch' p' h' tl' k' hpc => by
                dsimp only at hpc
                rw [Function.update_of_ne (prodAgent_ne_ringThr r' ch' p' r pid thr)] at hpc
                exact inv.prodWait r' ch' p' h' tl' k' hpc
              ringState := fun r' pid' thr' => by
                dsimp only [PTGeomWho.agent]
                rw [htr_eq]
                by_cases he : ringThr G r' pid' thr' = ringThr G r pid thr
                · obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he
                  rw [Function.update_self]
                  obtain ⟨harr1, hwp1⟩ := ringNext_barStep hv0 hnx0 harr0 hwp0 (vs := _)
                  exact ⟨hvalid_next _, harr1, hwp1⟩
                · rw [Function.update_of_ne he]
                  have hne_act : h.actor ≠ ringThr G r' pid' thr' := by rw [hact]; exact Ne.symm he
                  have harr_eq : Trace.arrivals (c₁.trace ++ [(h.actor, h.event)]) (ringThr G r' pid' thr') (ctaBar G r' pid') =
                      Trace.arrivals c₁.trace (ringThr G r' pid' thr') (ctaBar G r' pid') := by
                    rw [trace_arrivals_append_one]; simp [hne_act]
                  have hrs := inv.ringState r' pid' thr'
                  cases hc : c₁.pc (ringThr G r' pid' thr') with
                  | none => trivial
                  | some cur =>
                    rw [hc] at hrs
                    cases cur with
                    | ready pc' =>
                      exact ⟨hrs.1, harr_eq.trans hrs.2.1, fun hp => (hrs.2.2 hp).imp id (List.mem_append_left _)⟩
                    | waiting h' tl' k' =>
                      obtain ⟨p', hv', hnx', ha', hw'⟩ := hrs
                      exact ⟨p', hv', hnx', harr_eq.trans ha', fun hp => (hw' hp).imp id (List.mem_append_left _)⟩
              rosterOK := by
                dsimp only [PTGeomWho.agent]
                rw [htr_eq]
                intro pre x post hsplit ctr hbar
                have hlen : pre.length ≤ c₁.trace.length := by
                  have := congrArg List.length hsplit
                  simp only [List.length_append, List.length_cons, List.length_nil] at this; omega
                by_cases hlt : pre.length < c₁.trace.length
                · have htake : pre = c₁.trace.take pre.length := by
                    have := congrArg (List.take pre.length) hsplit
                    simp only [List.take_left, List.take_append_of_le_length (Nat.le_of_lt hlt)] at this
                    exact this.symm
                  have hdrop := congrArg (List.drop pre.length) hsplit
                  rw [List.drop_left, List.drop_append_of_le_length (Nat.le_of_lt hlt)] at hdrop
                  cases htl : c₁.trace.drop pre.length with
                  | nil =>
                    have := congrArg List.length htl; simp at this; omega
                  | cons y ys =>
                    rw [htl] at hdrop; simp only [List.cons_append, List.cons.injEq] at hdrop
                    obtain ⟨hy, _⟩ := hdrop
                    have htr1 : c₁.trace = pre ++ x :: ys := by
                      rw [htake, ← hy, ← htl, List.take_append_drop]
                    exact inv.rosterOK pre x ys htr1 ctr hbar
                · have hpeq : pre.length = c₁.trace.length := by omega
                  have hsplit' := List.append_inj hsplit hpeq.symm
                  obtain ⟨rfl, htail⟩ := hsplit'
                  simp only [List.cons.injEq] at htail
                  obtain ⟨rfl, _⟩ := htail
                  exact ringNext_rosterStep (persist := persist) (reach := reach) (w := w) (vals := vals)
                    hv0 hnx0 harr0 hwp0 ctr hbar
            }

private theorem ptSoundInv_run {G T hT persist reach w vals s sched f}
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s) sched f) :
    PTSoundInv G T hT persist reach w vals f := by
  have go : ∀ {c₁ c₂ cs}, PTSoundInv G T hT persist reach w vals c₁ →
      Run (ringPTGeomLaunch G T hT persist reach w vals) c₁ cs c₂ →
      PTSoundInv G T hT persist reach w vals c₂ := by
    intro c₁ c₂ cs h r
    induction r with
    | nil => exact h
    | cons stp _ ih => exact ih (ptSoundInv_step h stp)
  exact go (ptSoundInv_init G T hT persist reach w vals s) hrun

/-- Unconditional `SoundLaunch` for the per-thread parametric D4 ring launch at arbitrary
`G : D4Geom` and `T ≥ 2` threads per CTA (zero trust assumptions: `#print_trust_assumptions: none`). -/
theorem ringPTGeom_sound (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) :
    SoundLaunch (ringPTGeomLaunch G T hT persist reach w vals) where
  localNext a pc σ τ _ _ := by
    simp only [ringPTGeomLaunch]
    cases ptGeomWho? G T a with
    | none => rfl
    | some who => cases who <;> rfl
  footprints a pc := by
    simp only [ringPTGeomLaunch]
    cases ptGeomWho? G T a with
    | none =>
      refine ⟨fun σ σ' h p _ => by cases h; rfl,
              fun σ σ' h => by
                cases h
                refine ⟨⟨σ.view a, ?_⟩, fun _ _ _ => rfl⟩
                rw [DistState.setView_eq_setSubView, DistState.view_eq_subView]
                exact (σ.setSubView_subView a).symm,
              fun σ₁ σ₂ _ hloc => ⟨rfl, rfl, fun σ₁' hrun => by
                cases hrun; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩
    | some who =>
      cases who with
      | prod r ch p =>
        cases pc
        · exact prodStoreSeg_footprintSound G vals r ch p
        · exact thrIdleSeg_footprintSound _ _
        · exact prodResetSeg_footprintSound G r ch p
        all_goals exact thrIdleSeg_footprintSound _ _
      | ring r pid thr =>
        cases pc
        case rCompute ch rid => exact ringComputeSeg_footprintSound G T hT r pid thr ch rid
        all_goals exact thrIdleSeg_footprintSound _ _
  pidLength a c hs hcta := by
    simp only [ringPTGeomLaunch] at hs ⊢
    cases hw : ptGeomWho? G T a with
    | none => rw [hw] at hs; simp at hs
    | some who =>
      have ha := eq_of_ptGeomWho? hw; subst ha
      cases who with
      | prod r ch p =>
        simp [PTGeomWho.agent, prodAgent, prodCta, Agent.cta?] at hcta
        subst hcta; rfl
      | ring r pid thr =>
        simp [PTGeomWho.agent, ringThr, ringCta, Agent.cta?] at hcta
        subst hcta; rfl
  groups a pc s h t k hnx := by
    simp only [ringPTGeomLaunch] at hnx
    cases hw : ptGeomWho? G T a with
    | none => rw [hw] at hnx; simp [idleProg] at hnx
    | some who =>
      rw [hw] at hnx
      have ha := eq_of_ptGeomWho? hw
      cases who with
      | prod r ch p =>
        cases pc <;> simp [prodProg] at hnx <;>
          (obtain ⟨rfl, rfl, _⟩ := hnx
           refine ⟨Or.inl rfl, fun x hx => ?_⟩
           simp at hx; subst hx
           simp [cntRmwEm, flagSetEm]; rw [ha]; exact actor_within_self _)
      | ring r pid thr =>
        cases pc <;> simp [ringThrProg, ringNext] at hnx <;>
          (obtain ⟨rfl, rfl, _⟩ := hnx
           refine ⟨Or.inl rfl, fun x hx => ?_⟩
           simp at hx; subst hx
           simp [waitFlagEm, waitSigEm, barArrEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm]
           rw [ha]; exact actor_within_self _)
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hinv := (ptSoundInv_run run).ownerMatch
    rw [hinv x hx a hpx, hinv y hy a hpy]
    exact Or.inl (actor_within_self a)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have hinv := (ptSoundInv_run run).ownerMatch
    have ha := hinv x hx a hpx
    have hb := hinv y hy b hpy
    rw [← ha, ← hb, hox, hoy]
  rosters s sched f run := (ptSoundInv_run run).rosterOK

end

#axiomsClean ringCtaThr_disjoint
#axiomsClean ringCtaThr_covers
#axiomsClean ringPTGeom_sound

end VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread
