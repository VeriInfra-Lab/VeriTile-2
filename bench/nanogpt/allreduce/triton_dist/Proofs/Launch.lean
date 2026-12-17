import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import bench.nanogpt.allreduce.triton_dist.Contract

/-!
# Repaired One-Shot & One-Shot TMA AllReduce Launch Model (K-N.23, #220)

Parametric Route B (per-cell) S4 distributed launch for the Q1(a)-repaired
`allreduce_one_shot_push_intra_node_kernel` (`nbi = false`, 1D tiling) and
`allreduce_one_shot_tma_push_intra_node_kernel` (`nbi = true`, 2D TMA tiling)
from `allreduce_repaired.py`.

Under Q2(b), on two H800 PCIe GPUs (Hopper `sm_90`, NVLink pairs without NVSwitch),
`is_nvshmem_multimem_supported()` is false and `has_tma()` is true, so
`get_auto_allreduce_method(nbytes)` (`AR:1105-1131`) selects `OneShot_TMA`
(`nbytes < 16 KiB`) and `OneShot` (`nbytes ≥ 16 KiB`).

Each CTA `(r, pid)` (`r : Fin G.W`, `pid : Fin G.numCtas`) executes:
1. If `pid = 0`: reset `symm_signal[0..W-1]` to `0` (`resetSig`), then
   `barrier_all_block()` (`.rendezvous 0`, `.shmem .release`/`.acquire`,
   roster = CTA 0 of every rank).
2. `barrier_on_this_grid()` (`.rendezvous (r + 1)`, `.atomic .gpu .release`/`.acquire`,
   roster = every CTA of rank `r`).
3. `for peer in range(pid, W, numCtas)`: initiate `putmem_signal(_nbi)_block`
   from `input[0..nElems)` on rank `r` to `symm_buf[r * nElems .. (r + 1) * nElems)`
   on rank `peer`, with completion `SET 1` on `symm_signal[r]` on rank `peer`.
4. Q1(a) repair `__syncthreads()` (`.phase (cta r pid) 0`).
5. Signal waits `signal_wait_until(symm_signal[src], EQ, 1)` for every `src : Fin W`,
   followed by `__syncthreads()` (`.phase (cta r pid) 1`).
6. Ring reduction (`kernel_ring_reduce_non_tma` / `kernel_ring_reduce_tma`) in the
   exact `ringOrder G.W r` order from `Contract.lean` over the elements owned by `pid`,
   storing the result to `output[e]`.

Zero `open private`, zero `CountingEdge`s, zero `.atomic .sys`, zero trust assumptions.
-/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

/-! ## Parametric Geometry -/

/-- Parametric geometry covering any rank count `W ≥ 1`, CTA count `numCtas ≥ 1`,
element count `nElems ≥ 1`, and disjoint element-to-CTA ownership partition `ownerCta`. -/
structure Geom where
  W : Nat
  numCtas : Nat
  nElems : Nat
  hW : 0 < W
  hCtas : 0 < numCtas
  hElems : 0 < nElems
  ownerCta : Fin nElems → Fin numCtas

/-- 1D tile partition matching `kernel_ring_reduce_non_tma` (`RS:649-660`, `OneShot`). -/
def Geom.oneShot1D (W numCtas nElems blockSize : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hElems : 0 < nElems) (_hBlk : 0 < blockSize) : Geom where
  W := W
  numCtas := numCtas
  nElems := nElems
  hW := hW
  hCtas := hCtas
  hElems := hElems
  ownerCta e := ⟨(e.val / blockSize) % numCtas, Nat.mod_lt _ hCtas⟩

/-- 2D `(M, N)` TMA tile partition matching `kernel_ring_reduce_tma`
(`RS:693-707`, `OneShot_TMA`, flattened as `e = m * N + n`). -/
def Geom.oneShotTMA2D (W numCtas M N blockM blockN : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hM : 0 < M) (hN : 0 < N)
    (_hBM : 0 < blockM) (_hBN : 0 < blockN) : Geom where
  W := W
  numCtas := numCtas
  nElems := M * N
  hW := hW
  hCtas := hCtas
  hElems := Nat.mul_pos hM hN
  ownerCta e :=
    let numTilesN := (N + blockN - 1) / blockN
    let m := e.val / N
    let n := e.val % N
    let tileId := (m / blockM) * numTilesN + (n / blockN)
    ⟨tileId % numCtas, Nat.mod_lt _ hCtas⟩

/-! ## Physical Addresses & Disjointness -/

def inputReg : RegionName := ⟨"ar_input"⟩
def symmBufReg : RegionName := ⟨"ar_symm_buf"⟩
def symmSigReg : RegionName := ⟨"ar_symm_sig"⟩
def outputReg : RegionName := ⟨"ar_output"⟩

def isSymm (reg : RegionName) : Bool :=
  reg == symmBufReg || reg == symmSigReg

def inputAddr (G : Geom) (r : Fin G.W) (e : Fin G.nElems) : Addr :=
  ⟨.global r.val, inputReg, e.val⟩

def symmBufAddr (G : Geom) (r : Fin G.W) (src : Fin G.W) (e : Fin G.nElems) : Addr :=
  ⟨.global r.val, symmBufReg, src.val * G.nElems + e.val⟩

def symmSigAddr (G : Geom) (r : Fin G.W) (src : Fin G.W) : Addr :=
  ⟨.global r.val, symmSigReg, src.val⟩

def outputAddr (G : Geom) (r : Fin G.W) (e : Fin G.nElems) : Addr :=
  ⟨.global r.val, outputReg, e.val⟩

theorem inputAddr_inj {G : Geom} {r₁ r₂ : Fin G.W} {e₁ e₂ : Fin G.nElems}
    (h : inputAddr G r₁ e₁ = inputAddr G r₂ e₂) : r₁ = r₂ ∧ e₁ = e₂ := by
  simp only [inputAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem symmBufAddr_inj {G : Geom} {r₁ r₂ s₁ s₂ : Fin G.W} {e₁ e₂ : Fin G.nElems}
    (h : symmBufAddr G r₁ s₁ e₁ = symmBufAddr G r₂ s₂ e₂) : r₁ = r₂ ∧ s₁ = s₂ ∧ e₁ = e₂ := by
  simp only [symmBufAddr, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hr, -, hoff⟩ := h
  have hs : s₁.val = s₂.val := by
    have he1 : e₁.val < G.nElems := e₁.isLt
    have he2 : e₂.val < G.nElems := e₂.isLt
    have h1 : (G.nElems * s₁.val + e₁.val) / G.nElems = (G.nElems * s₂.val + e₂.val) / G.nElems := by
      rw [Nat.mul_comm G.nElems s₁.val, Nat.mul_comm G.nElems s₂.val, hoff]
    rw [Nat.mul_add_div G.hElems, Nat.mul_add_div G.hElems,
      Nat.div_eq_of_lt he1, Nat.div_eq_of_lt he2] at h1
    omega
  have he : e₁.val = e₂.val := by rw [hs] at hoff; omega
  exact ⟨Fin.ext hr, Fin.ext hs, Fin.ext he⟩

theorem symmSigAddr_inj {G : Geom} {r₁ r₂ s₁ s₂ : Fin G.W}
    (h : symmSigAddr G r₁ s₁ = symmSigAddr G r₂ s₂) : r₁ = r₂ ∧ s₁ = s₂ := by
  simp only [symmSigAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem outputAddr_inj {G : Geom} {r₁ r₂ : Fin G.W} {e₁ e₂ : Fin G.nElems}
    (h : outputAddr G r₁ e₁ = outputAddr G r₂ e₂) : r₁ = r₂ ∧ e₁ = e₂ := by
  simp only [outputAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem inputAddr_ne_symmBufAddr {G : Geom} (r₁ r₂ s : Fin G.W) (e₁ e₂ : Fin G.nElems) :
    inputAddr G r₁ e₁ ≠ symmBufAddr G r₂ s e₂ := by
  intro h; simp [inputAddr, symmBufAddr, inputReg, symmBufReg] at h

theorem inputAddr_ne_symmSigAddr {G : Geom} (r₁ r₂ s : Fin G.W) (e : Fin G.nElems) :
    inputAddr G r₁ e ≠ symmSigAddr G r₂ s := by
  intro h; simp [inputAddr, symmSigAddr, inputReg, symmSigReg] at h

theorem inputAddr_ne_outputAddr {G : Geom} (r₁ r₂ : Fin G.W) (e₁ e₂ : Fin G.nElems) :
    inputAddr G r₁ e₁ ≠ outputAddr G r₂ e₂ := by
  intro h; simp [inputAddr, outputAddr, inputReg, outputReg] at h

theorem symmBufAddr_ne_symmSigAddr {G : Geom} (r₁ s₁ r₂ s₂ : Fin G.W) (e : Fin G.nElems) :
    symmBufAddr G r₁ s₁ e ≠ symmSigAddr G r₂ s₂ := by
  intro h; simp [symmBufAddr, symmSigAddr, symmBufReg, symmSigReg] at h

theorem symmBufAddr_ne_outputAddr {G : Geom} (r₁ s r₂ : Fin G.W) (e₁ e₂ : Fin G.nElems) :
    symmBufAddr G r₁ s e₁ ≠ outputAddr G r₂ e₂ := by
  intro h; simp [symmBufAddr, outputAddr, symmBufReg, outputReg] at h

theorem symmSigAddr_ne_outputAddr {G : Geom} (r₁ s r₂ : Fin G.W) (e : Fin G.nElems) :
    symmSigAddr G r₁ s ≠ outputAddr G r₂ e := by
  intro h; simp [symmSigAddr, outputAddr, symmSigReg, outputReg] at h

/-! ## Agents & Peer Assignment -/

def cta (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Cta :=
  ⟨r.val, [pid.val]⟩

def agent (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Agent :=
  .cta (cta G r pid)

theorem cta_inj {G : Geom} {r₁ r₂ : Fin G.W} {p₁ p₂ : Fin G.numCtas}
    (h : cta G r₁ p₁ = cta G r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [cta, Cta.mk.injEq, List.cons.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.1⟩

theorem agent_inj {G : Geom} {r₁ r₂ : Fin G.W} {p₁ p₂ : Fin G.numCtas}
    (h : agent G r₁ p₁ = agent G r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ :=
  cta_inj (Agent.cta.inj h)

def who? (G : Geom) : Agent → Option (Fin G.W × Fin G.numCtas)
  | .cta ⟨rk, [pid]⟩ =>
      if h : rk < G.W ∧ pid < G.numCtas then some (⟨rk, h.1⟩, ⟨pid, h.2⟩) else none
  | _ => none

theorem who?_agent (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) :
    who? G (agent G r pid) = some (r, pid) := by
  simp [who?, agent, cta, r.isLt, pid.isLt]

theorem eq_of_who? {G : Geom} {a : Agent} {r : Fin G.W} {pid : Fin G.numCtas}
    (h : who? G a = some (r, pid)) : a = agent G r pid := by
  unfold who? at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

def cta0 (G : Geom) : Fin G.numCtas := ⟨0, G.hCtas⟩

/-- Peers assigned to CTA `pid` in `for peer in range(pid, world_size, num_pid)` (`AR:365`, `AR:422`). -/
def putPeers (G : Geom) (pid : Fin G.numCtas) : List (Fin G.W) :=
  (List.finRange G.W).filter (fun peer => peer.val % G.numCtas == pid.val)

/-- Unique CTA on a rank that pushes to `peer`. -/
def peerOwner (G : Geom) (peer : Fin G.W) : Fin G.numCtas :=
  ⟨peer.val % G.numCtas, Nat.mod_lt _ G.hCtas⟩

theorem putPeers_nodup (G : Geom) (pid : Fin G.numCtas) : (putPeers G pid).Nodup :=
  (List.nodup_finRange G.W).filter _

theorem mem_putPeers_iff {G : Geom} {pid : Fin G.numCtas} {peer : Fin G.W} :
    peer ∈ putPeers G pid ↔ peerOwner G peer = pid := by
  simp only [putPeers, List.mem_filter, List.mem_finRange, true_and, beq_iff_eq, peerOwner, Fin.ext_iff]

theorem peer_mem_putPeers_owner (G : Geom) (peer : Fin G.W) :
    peer ∈ putPeers G (peerOwner G peer) :=
  mem_putPeers_iff.mpr rfl

theorem putPeers_getElem_owner {G : Geom} {pid : Fin G.numCtas} {k : Nat}
    (hk : k < (putPeers G pid).length) :
    peerOwner G ((putPeers G pid)[k]'hk) = pid :=
  mem_putPeers_iff.mp (List.getElem_mem hk)

theorem putPeers_getElem_inj {G : Geom} {pid : Fin G.numCtas} {k₁ k₂ : Nat}
    (h₁ : k₁ < (putPeers G pid).length) (h₂ : k₂ < (putPeers G pid).length)
    (heq : (putPeers G pid)[k₁]'h₁ = (putPeers G pid)[k₂]'h₂) : k₁ = k₂ :=
  (List.Nodup.getElem_inj_iff (putPeers_nodup G pid)).mp heq

/-! ## Transfers & Counters -/

/-- `putmem_signal(_nbi)_block` transfer from rank `src` to rank `dst` (`AR:366`, `AR:423`). -/
def putTransfer (G : Geom) (nbi : Bool) (src dst : Fin G.W) : Transfer where
  src := (List.finRange G.nElems).map (inputAddr G src)
  dst := (List.finRange G.nElems).map (symmBufAddr G dst src)
  nbi := nbi
  completion := some ⟨.word (symmSigAddr G dst src), .set, 1, .shmem .release⟩

theorem putTransfer_src_length (G : Geom) (nbi : Bool) (src dst : Fin G.W) :
    (putTransfer G nbi src dst).src.length = (putTransfer G nbi src dst).dst.length := by
  simp [putTransfer]

theorem mem_putTransfer_src_iff {G : Geom} {nbi : Bool} {src dst : Fin G.W} {p : Addr} :
    p ∈ (putTransfer G nbi src dst).src ↔ ∃ e : Fin G.nElems, p = inputAddr G src e := by
  simp [putTransfer, eq_comm]

theorem mem_putTransfer_dst_iff {G : Geom} {nbi : Bool} {src dst : Fin G.W} {p : Addr} :
    p ∈ (putTransfer G nbi src dst).dst ↔ ∃ e : Fin G.nElems, p = symmBufAddr G dst src e := by
  simp [putTransfer, eq_comm]

theorem putTransfer_inj {G : Geom} {nbi : Bool} {s₁ d₁ s₂ d₂ : Fin G.W}
    (h : putTransfer G nbi s₁ d₁ = putTransfer G nbi s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  have hc := congrArg Transfer.completion h
  simp only [putTransfer, Option.some.injEq, Bump.mk.injEq, Counter.word.injEq] at hc
  obtain ⟨hd, hs⟩ := symmSigAddr_inj hc.1
  exact ⟨hs, hd⟩

theorem putTransfer_dst_disjoint {G : Geom} {nbi : Bool} {s₁ d₁ s₂ d₂ : Fin G.W} {p : Addr}
    (h₁ : p ∈ (putTransfer G nbi s₁ d₁).dst) (h₂ : p ∈ (putTransfer G nbi s₂ d₂).dst) :
    s₁ = s₂ ∧ d₁ = d₂ := by
  obtain ⟨e₁, rfl⟩ := mem_putTransfer_dst_iff.mp h₁
  obtain ⟨e₂, he⟩ := mem_putTransfer_dst_iff.mp h₂
  obtain ⟨hd, hs, _⟩ := symmBufAddr_inj he
  exact ⟨hs, hd⟩

def barAllCounter : Counter := .rendezvous 0
def gridBarCounter {G : Geom} (r : Fin G.W) : Counter := .rendezvous (r.val + 1)
def preWaitPhaseCounter (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Counter :=
  .phase (cta G r pid) 0
def postWaitPhaseCounter (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Counter :=
  .phase (cta G r pid) 1

def barAllRoster (G : Geom) : List Agent :=
  (List.finRange G.W).map (fun r => agent G r (cta0 G))

def gridBarRoster (G : Geom) (r : Fin G.W) : List Agent :=
  (List.finRange G.numCtas).map (fun pid => agent G r pid)

theorem barAllRoster_nodup (G : Geom) : (barAllRoster G).Nodup :=
  (List.nodup_finRange G.W).map (fun _ _ h => (agent_inj h).1)

theorem gridBarRoster_nodup (G : Geom) (r : Fin G.W) : (gridBarRoster G r).Nodup :=
  (List.nodup_finRange G.numCtas).map (fun _ _ h => (agent_inj h).2)

theorem barAllRoster_length (G : Geom) : (barAllRoster G).length = G.W := by
  simp [barAllRoster]

theorem gridBarRoster_length (G : Geom) (r : Fin G.W) : (gridBarRoster G r).length = G.numCtas := by
  simp [gridBarRoster]

/-! ## Global-Memory Segment Infrastructure (Zero `open private`) -/

noncomputable section

/-- Memory-only update to global cells is realizable by `σ.setView (.cta c)`. -/
theorem globalUpdate_eq_setView (c : Cta) (σ σ' : DistState)
    (hRanks : σ'.numRanks = σ.numRanks)
    (hCtx : σ'.context = σ.context)
    (hNonVis : ∀ p, ¬ ViewName.Visible (.cta c) p → σ'.cell p = σ.cell p) :
    ∃ b, σ' = σ.setView (.cta c) b := by
  let b : BlockState :=
    { σ.view (.cta c) with mem := fun name i => σ'.cell (ViewName.address (.cta c) name i) }
  refine ⟨b, ?_⟩
  have h1 : (σ.setView (.cta c) b).numRanks = σ.numRanks := rfl
  have h2 : (σ.setView (.cta c) b).cell = σ'.cell := by
    funext p
    by_cases hv : ViewName.Visible (.cta c) p
    · have hsub := σ.subView_mem_after_write (w := .cta c) (r := .cta c) (cw := c) (cr := c)
        rfl rfl b p hv hv
      rw [(σ.setSubView (.cta c) b).subView_mem_visible (a := .cta c) (c := c) rfl p hv] at hsub
      change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [hsub]
      simp only [b, ViewName.address_name]
    · change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [σ.cell_setSubView_of_not_visible (.cta c) b p hv, hNonVis p hv]
  have h3 : (σ.setView (.cta c) b).context = σ.context := by
    funext t
    by_cases ht : t = .cta c
    · subst ht
      change (σ.setSubView (.cta c) b).context (.cta c) = σ.context (.cta c)
      have hself := congrArg (fun s : DistState => s.context (.cta c)) (σ.setSubView_subView (.cta c))
      exact hself
    · exact σ.context_setSubView_ne ht b
  cases σ; cases σ'; dsimp only at hRanks hCtx h1 h2 h3
  subst hRanks; subst hCtx
  congr 1; exact h2.symm; exact h3.symm

/-- Build a `FootprintSound` global-memory segment for CTA `c`. -/
def mkGlobalSeg (c : Cta) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell) : Segment where
  agent := .cta c
  run σ := some { σ with cell := fun p => if memW p then upd σ p else σ.cell p }
  reads _ := R
  writes _ := {p | memW p = true}

theorem mkGlobalSeg_footprintSound (c : Cta) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell)
    (hGlobal : ∀ p, memW p = true → ∃ rk, p.space = .global rk)
    (hDet : ∀ σ₁ σ₂, (∀ p ∈ R, σ₁.cell p = σ₂.cell p) → ∀ p, memW p = true → upd σ₁ p = upd σ₂ p) :
    (mkGlobalSeg c R memW upd).FootprintSound where
  frame σ σ' h := by
    cases h
    intro p hp
    have hf : memW p = false := Bool.eq_false_iff.mpr hp
    simp [hf]
  confined σ σ' h := by
    cases h
    refine ⟨globalUpdate_eq_setView c σ _ rfl rfl (fun p hnv => ?_),
      fun a _ _ => by unfold DistState.SameLocal; cases a <;> rfl⟩
    dsimp only
    cases hm : memW p with
    | false => simp
    | true =>
      obtain ⟨rk, hrk⟩ := hGlobal p hm
      have hvis : ViewName.Visible (.cta c) p := by
        cases p with
        | mk sp reg idx =>
          simp only at hrk; subst hrk
          exact ViewName.visible_global (.cta c) rk reg idx
      exact (hnv hvis).elim
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · have hm : memW p = true := hp
      dsimp only
      simp only [hm, ↓reduceIte]
      exact hDet σ₁ σ₂ hag p hm
    · dsimp only [mkGlobalSeg] at hloc ⊢
      have h1 : DistState.SameLocal (.cta c) σ₁
          { σ₁ with cell := fun p => if memW p = true then upd σ₁ p else σ₁.cell p } := rfl
      have h2 : DistState.SameLocal (.cta c) σ₂
          { σ₂ with cell := fun p => if memW p = true then upd σ₂ p else σ₂.cell p } := rfl
      unfold DistState.SameLocal at hloc h1 h2 ⊢
      rw [← h1, ← h2, ← hloc]

def idleSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound where
  frame _ _ h := by cases h; intro _ _; rfl
  confined σ σ' h := by
    cases h
    refine ⟨⟨σ.view a, ?_⟩, fun _ _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (σ.setBlock_block c.rank c.pid).symm
    | group c g =>
      change σ = σ.setSubView (.group c g) (σ.subView (.group c g))
      exact (σ.setSubView_subView _).symm
    | thread c g t =>
      change σ = σ.setSubView (.thread c g t) (σ.subView (.thread c g t))
      exact (σ.setSubView_subView _).symm
  reads_determine _ _ _ hloc := ⟨rfl, rfl, fun _ h => by cases h; exact ⟨_, rfl, fun _ hp => hp.elim, hloc⟩⟩

/-- Extract a real value from a `MemCell.real` cell. -/
def cellReal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some v) => v
  | _ => 0

theorem cellReal_real (v : ℝ) : cellReal (MemCell.real v) = v := rfl

/-! ## Kernel Segments -/

/-- Decodable mask for `symmSigAddr G r s` (`s : Fin G.W`). -/
def isResetSigCell (G : Geom) (r : Fin G.W) (p : Addr) : Bool :=
  p.space == .global r.val && p.region == symmSigReg && decide (p.offset < G.W)

theorem isResetSigCell_iff {G : Geom} {r : Fin G.W} {p : Addr} :
    isResetSigCell G r p = true ↔ ∃ s : Fin G.W, p = symmSigAddr G r s := by
  cases p with | mk sp reg off =>
  simp only [isResetSigCell, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, symmSigAddr]
  constructor
  · rintro ⟨⟨rfl, rfl⟩, hoff⟩; exact ⟨⟨off, hoff⟩, rfl⟩
  · rintro ⟨s, h⟩; cases h; exact ⟨⟨rfl, rfl⟩, s.isLt⟩

/-- Plain signal reset segment on CTA 0 (`AR:358-359`, `AR:416-417`): sets
`symm_signal[0..W-1]` on rank `r` to `0`. -/
def resetSigSeg (G : Geom) (r : Fin G.W) : Segment :=
  mkGlobalSeg (cta G r (cta0 G)) ∅ (isResetSigCell G r) (fun _ _ => .of .nat 0)

theorem resetSigSeg_footprintSound (G : Geom) (r : Fin G.W) :
    (resetSigSeg G r).FootprintSound :=
  mkGlobalSeg_footprintSound _ _ _ _
    (fun p hp => by obtain ⟨_, rfl⟩ := isResetSigCell_iff.mp hp; exact ⟨r.val, rfl⟩)
    (fun _ _ _ _ _ => rfl)

/-- Decodable mask for `outputAddr G r e` owned by CTA `pid`. -/
def isOwnedOutCell (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) (p : Addr) : Bool :=
  p.space == .global r.val && p.region == outputReg &&
    if h : p.offset < G.nElems then G.ownerCta ⟨p.offset, h⟩ == pid else false

theorem isOwnedOutCell_iff {G : Geom} {r : Fin G.W} {pid : Fin G.numCtas} {p : Addr} :
    isOwnedOutCell G r pid p = true ↔ ∃ e : Fin G.nElems, G.ownerCta e = pid ∧ p = outputAddr G r e := by
  cases p with | mk sp reg off =>
  simp only [isOwnedOutCell, Bool.and_eq_true, beq_iff_eq, outputAddr]
  constructor
  · rintro ⟨⟨rfl, rfl⟩, h⟩
    split at h
    · rename_i hlt
      simp only [beq_iff_eq] at h
      exact ⟨⟨off, hlt⟩, h, rfl⟩
    · cases h
  · rintro ⟨e, hown, heq⟩
    cases heq
    refine ⟨⟨rfl, rfl⟩, ?_⟩
    simp [e.isLt, hown]

/-- Read footprint of `reduceSeg`: `symm_buf[src, e]` for every `src : Fin G.W`
and every element `e` owned by `pid`. -/
def reduceReadSet (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Set Addr :=
  {p | ∃ (src : Fin G.W) (e : Fin G.nElems), G.ownerCta e = pid ∧ p = symmBufAddr G r src e}

/-- Ring-reduce segment for CTA `(r, pid)` (`kernel_ring_reduce_non_tma` / `kernel_ring_reduce_tma`):
evaluates `ringOrder G.W r` on `symm_buf[·, e]` and writes `output[e]` for each `e` owned by `pid`. -/
def reduceSeg (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Segment :=
  mkGlobalSeg (cta G r pid) (reduceReadSet G r pid) (isOwnedOutCell G r pid)
    (fun σ p =>
      if h : p.offset < G.nElems then
        let e : Fin G.nElems := ⟨p.offset, h⟩
        MemCell.real ((ringOrder G.W r).eval (fun src => cellReal (σ.cell (symmBufAddr G r src e))))
      else σ.cell p)

theorem reduceSeg_footprintSound (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) :
    (reduceSeg G r pid).FootprintSound := by
  apply mkGlobalSeg_footprintSound
  · intro p hp
    obtain ⟨_, _, rfl⟩ := isOwnedOutCell_iff.mp hp
    exact ⟨r.val, rfl⟩
  · intro σ₁ σ₂ hag p hp
    obtain ⟨e, hown, rfl⟩ := isOwnedOutCell_iff.mp hp
    simp only [outputAddr, e.isLt, ↓reduceDIte]
    congr 1
    have hfn : (fun src => cellReal (σ₁.cell (symmBufAddr G r src e))) =
        (fun src => cellReal (σ₂.cell (symmBufAddr G r src e))) := by
      funext src
      rw [hag (symmBufAddr G r src e) ⟨src, e, hown, rfl⟩]
    rw [hfn]

/-! ## Program Counter, Emissions, and Launch -/

inductive PC (G : Geom) where
  | resetSig
  | barAllWait
  | gridArrive
  | gridWait
  | put (k : Nat)
  | preWaitSyncArrive
  | preWaitSyncWait
  | waitSig (k : Nat)
  | postWaitSyncArrive
  | postWaitSyncWait
  | reduce
  deriving DecidableEq

def nextPutPC (G : Geom) (pid : Fin G.numCtas) (k : Nat) : PC G :=
  if k < (putPeers G pid).length then .put k else .preWaitSyncArrive

def nextWaitPC (G : Geom) (k : Nat) : PC G :=
  if k < G.W then .waitSig k else .postWaitSyncArrive

def barAllArriveEv (G : Geom) (r : Fin G.W) : Emission :=
  ⟨agent G r (cta0 G), .bump ⟨barAllCounter, .add, 1, .shmem .release⟩, .noValue⟩

def barAllWaitEv (G : Geom) (r : Fin G.W) : Emission :=
  ⟨agent G r (cta0 G), .wait barAllCounter .ge G.W (.shmem .acquire), .noValue⟩

def gridArriveEv (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Emission :=
  ⟨agent G r pid, .bump ⟨gridBarCounter r, .add, 1, .atomic .gpu .release⟩, .noValue⟩

def gridWaitEv (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Emission :=
  ⟨agent G r pid, .wait (gridBarCounter r) .ge G.numCtas (.atomic .gpu .acquire), .noValue⟩

def putEv (G : Geom) (nbi : Bool) (r : Fin G.W) (pid : Fin G.numCtas) (peer : Fin G.W) : Emission :=
  ⟨agent G r pid, .initiate (putTransfer G nbi r peer), .noValue⟩

def preWaitArriveEv (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Emission :=
  ⟨agent G r pid, .bump ⟨preWaitPhaseCounter G r pid, .add, 1, .atomic .cta .release⟩, .noValue⟩

def preWaitWaitEv (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Emission :=
  ⟨agent G r pid, .wait (preWaitPhaseCounter G r pid) .ge 1 (.atomic .cta .acquire), .noValue⟩

def waitSigEv (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) (src : Fin G.W) : Emission :=
  ⟨agent G r pid, .wait (.word (symmSigAddr G r src)) .eq 1 (.shmem .acquire), .noValue⟩

def postWaitArriveEv (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Emission :=
  ⟨agent G r pid, .bump ⟨postWaitPhaseCounter G r pid, .add, 1, .atomic .cta .release⟩, .noValue⟩

def postWaitWaitEv (G : Geom) (r : Fin G.W) (pid : Fin G.numCtas) : Emission :=
  ⟨agent G r pid, .wait (postWaitPhaseCounter G r pid) .ge 1 (.atomic .cta .acquire), .noValue⟩

def ctaProgram (G : Geom) (nbi : Bool) (r : Fin G.W) (pid : Fin G.numCtas) : AgentProgram (PC G) where
  segment
    | .resetSig => if pid = cta0 G then resetSigSeg G r else idleSeg (agent G r pid)
    | .reduce => reduceSeg G r pid
    | _ => idleSeg (agent G r pid)
  next pc _ :=
    match pc with
    | .resetSig =>
        if pid = cta0 G then .emitGroup (barAllArriveEv G r) [] (fun _ => .barAllWait) else .finish
    | .barAllWait =>
        if pid = cta0 G then .emitGroup (barAllWaitEv G r) [] (fun _ => .gridArrive) else .finish
    | .gridArrive => .emitGroup (gridArriveEv G r pid) [] (fun _ => .gridWait)
    | .gridWait => .emitGroup (gridWaitEv G r pid) [] (fun _ => nextPutPC G pid 0)
    | .put k =>
        if hk : k < (putPeers G pid).length then
          .emitGroup (putEv G nbi r pid ((putPeers G pid)[k]'hk)) [] (fun _ => nextPutPC G pid (k + 1))
        else .finish
    | .preWaitSyncArrive => .emitGroup (preWaitArriveEv G r pid) [] (fun _ => .preWaitSyncWait)
    | .preWaitSyncWait => .emitGroup (preWaitWaitEv G r pid) [] (fun _ => nextWaitPC G 0)
    | .waitSig k =>
        if hk : k < G.W then
          .emitGroup (waitSigEv G r pid ⟨k, hk⟩) [] (fun _ => nextWaitPC G (k + 1))
        else .finish
    | .postWaitSyncArrive => .emitGroup (postWaitArriveEv G r pid) [] (fun _ => .postWaitSyncWait)
    | .postWaitSyncWait => .emitGroup (postWaitWaitEv G r pid) [] (fun _ => .reduce)
    | .reduce => .finish

def inactiveProgram (a : Agent) : AgentProgram (PC G) where
  segment _ := idleSeg a
  next _ _ := .finish

def launchRoster (G : Geom) : Counter → Option (List Agent)
  | .rendezvous 0 => some (barAllRoster G)
  | .rendezvous (r + 1) => if hr : r < G.W then some (gridBarRoster G ⟨r, hr⟩) else none
  | .phase ⟨rk, [pid]⟩ 0 =>
      if h : rk < G.W ∧ pid < G.numCtas then some [agent G ⟨rk, h.1⟩ ⟨pid, h.2⟩] else none
  | .phase ⟨rk, [pid]⟩ 1 =>
      if h : rk < G.W ∧ pid < G.numCtas then some [agent G ⟨rk, h.1⟩ ⟨pid, h.2⟩] else none
  | _ => none

/-- Full S4 launch for the Q1(a)-repaired one-shot (`nbi = false`) or one-shot TMA
(`nbi = true`) intra-node allreduce kernel, under the D2 intra-node NVLink reading
`reach = .global`. -/
def launch (G : Geom) (nbi : Bool) (w : CellWrites) : Launch (PC G) where
  program a := match who? G a with
    | some (r, pid) => ctaProgram G nbi r pid
    | none => inactiveProgram a
  start a := match who? G a with
    | some (_, pid) => some (if pid = cta0 G then .resetSig else .gridArrive)
    | none => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := launchRoster G
  cells := w

/-! ## Static Launch Properties -/

theorem launch_program_agent (G : Geom) (nbi : Bool) (w : CellWrites)
    (r : Fin G.W) (pid : Fin G.numCtas) :
    (launch G nbi w).program (agent G r pid) = ctaProgram G nbi r pid := by
  simp [launch, who?_agent]

theorem launch_start_agent (G : Geom) (nbi : Bool) (w : CellWrites)
    (r : Fin G.W) (pid : Fin G.numCtas) :
    (launch G nbi w).start (agent G r pid) = some (if pid = cta0 G then .resetSig else .gridArrive) := by
  simp [launch, who?_agent]

theorem launch_start_none {G : Geom} {nbi : Bool} {w : CellWrites} {a : Agent}
    (h : who? G a = none) : (launch G nbi w).start a = none := by
  simp [launch, h]

theorem launch_localNext (G : Geom) (nbi : Bool) (w : CellWrites) (a : Agent) :
    ((launch G nbi w).program a).NextLocal := by
  intro pc σ τ _ _
  simp only [launch]
  cases who? G a <;> rfl

theorem launch_footprints (G : Geom) (nbi : Bool) (w : CellWrites) (a : Agent) (pc : PC G) :
    (((launch G nbi w).program a).segment pc).FootprintSound := by
  simp only [launch]
  cases h : who? G a with
  | none => exact idleSeg_footprintSound a
  | some rp =>
    rcases rp with ⟨r, pid⟩
    cases pc with
    | resetSig =>
      dsimp only [ctaProgram]
      split
      · exact resetSigSeg_footprintSound G r
      · exact idleSeg_footprintSound _
    | reduce => exact reduceSeg_footprintSound G r pid
    | _ => exact idleSeg_footprintSound _

theorem launch_pidLength (G : Geom) (nbi : Bool) (w : CellWrites) :
    ∀ a c, ((launch G nbi w).start a).isSome → a.cta? = some c →
      c.pid.length = (launch G nbi w).gridRank c.rank := by
  intro a c hstart hcta
  cases hw : who? G a with
  | none => simp [launch, hw] at hstart
  | some rp =>
    rcases rp with ⟨r, pid⟩
    have ha := eq_of_who? hw
    subst ha
    simp [agent, cta, Agent.cta?] at hcta
    subst hcta
    rfl

theorem launch_groups_actor_eq (G : Geom) (nbi : Bool) (w : CellWrites) :
    ∀ a pc s h t k, ((launch G nbi w).program a).next pc s = .emitGroup h t k →
      t = [] ∧ h.actor = a := by
  intro a pc s h t k heq
  cases hw : who? G a with
  | none => simp [launch, hw, inactiveProgram] at heq
  | some rp =>
    rcases rp with ⟨r, pid⟩
    have ha := eq_of_who? hw
    subst ha
    simp only [launch, hw, ctaProgram] at heq
    cases pc with
    | resetSig =>
      dsimp only at heq
      split at heq
      · rename_i hpid; subst hpid; cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    | barAllWait =>
      dsimp only at heq
      split at heq
      · rename_i hpid; subst hpid; cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    | gridArrive => cases heq; exact ⟨rfl, rfl⟩
    | gridWait => cases heq; exact ⟨rfl, rfl⟩
    | put idx =>
      dsimp only at heq
      split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    | preWaitSyncArrive => cases heq; exact ⟨rfl, rfl⟩
    | preWaitSyncWait => cases heq; exact ⟨rfl, rfl⟩
    | waitSig idx =>
      dsimp only at heq
      split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    | postWaitSyncArrive => cases heq; exact ⟨rfl, rfl⟩
    | postWaitSyncWait => cases heq; exact ⟨rfl, rfl⟩
    | reduce => cases heq

theorem launch_groups (G : Geom) (nbi : Bool) (w : CellWrites) :
    ∀ a pc s h t k, ((launch G nbi w).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s h t k heq
  obtain ⟨rfl, hact⟩ := launch_groups_actor_eq G nbi w a pc s h t k heq
  refine ⟨Or.inl rfl, fun x hx => ?_⟩
  simp only [List.mem_singleton] at hx
  subst hx; rw [hact]; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

theorem launch_nestedPath_uniqueThreadPath (G : Geom) (nbi : Bool) (w : CellWrites) :
    (∀ s sched f, Run (launch G nbi w) ((launch G nbi w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner) ∧
    (∀ s sched f, Run (launch G nbi w) ((launch G nbi w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b) := by
  have hown : ∀ s sched f, Run (launch G nbi w) ((launch G nbi w).initial s) sched f →
      ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ c, a = .cta c := by
    intro s sched f hrun
    suffices h : ∀ {s₀ s₁ : Config (PC G)} {cs}, Run (launch G nbi w) s₀ cs s₁ →
        (∀ x ∈ s₀.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ c, a = .cta c) →
        (∀ a h t k, s₀.pc a = some (.waiting h t k) →
          (∀ x ∈ h :: t, x.actor = a) ∧ ∃ c, a = .cta c) →
        (∀ a p, s₀.pc a = some (.ready p) → ∃ c, a = .cta c) →
        (∀ x ∈ s₁.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ c, a = .cta c) by
      refine h hrun (by simp [Launch.initial]) ?_ ?_
      · intro a h t k hp
        cases hs : (launch G nbi w).start a <;> simp [Launch.initial, hs] at hp
      · intro a p hp
        cases hw : who? G a with
        | none => simp [Launch.initial, launch, hw] at hp
        | some rp =>
          rcases rp with ⟨r, pid⟩
          exact ⟨cta G r pid, eq_of_who? hw⟩
    intro s₀ s₁ cs r
    induction r with
    | nil => intro hh _ _; exact hh
    | @cons s₀' s_mid s₁' c cs' st _ ih =>
      intro hh hw hr
      cases st with
      | @segment a pc seg mem atPC code owner _ _ =>
        have hcta := hr a pc atPC
        apply ih
        · intro x hx b hb
          simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hh x hx b hb
          · simp only [Occurrence.program?, Option.some.injEq] at hb
            subst hb; exact ⟨rfl, hcta⟩
        · intro b h t k hp
          by_cases hba : b = a
          · subst hba
            simp only [Function.update_self] at hp
            cases hnx : ((launch G nbi w).program b).next pc s₀'.mem with
            | finish => rw [hnx] at hp; cases hp
            | emitGroup h' t' k' =>
              rw [hnx] at hp
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hp
              obtain ⟨rfl, rfl, _⟩ := hp
              obtain ⟨rfl, hact⟩ := launch_groups_actor_eq G nbi w b pc s₀'.mem h' t' k' hnx
              exact ⟨fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact hact, hcta⟩
          · simp only [Function.update_of_ne hba] at hp
            exact hw b h t k hp
        · intro b p hp
          by_cases hba : b = a
          · subst hba; exact hcta
          · simp only [Function.update_of_ne hba] at hp
            exact hr b p hp
      | @fire a h t k final values atPC owned events =>
        have ⟨hact, hcta⟩ := hw a h t k atPC
        have hfg : ∀ {m₁ m₂ : Machine} {es : List Emission} {vs},
            FireGroup (launch G nbi w) a m₁ es m₂ vs →
            (∀ x ∈ es, x.actor = a) →
            (∀ x ∈ m₁.history, ∀ b, x.program? = some b → x.owner = b ∧ ∃ c, b = .cta c) →
            ∀ x ∈ m₂.history, ∀ b, x.program? = some b → x.owner = b ∧ ∃ c, b = .cta c := by
          intro m₁ m₂ es vs fg
          induction fg with
          | nil => intro _ hm; exact hm
          | cons _ _ _ _ _ ihfg =>
            intro hae hm
            apply ihfg (fun x hx => hae x (List.mem_cons_of_mem _ hx))
            intro x hx b hb
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hm x hx b hb
            · simp only [Occurrence.program?, Option.some.injEq] at hb
              subst hb
              exact ⟨hae _ List.mem_cons_self, hcta⟩
        apply ih (hfg events hact hh)
        · intro b h' t' k' hp
          by_cases hba : b = a
          · subst hba; simp at hp
          · simp only [Function.update_of_ne hba] at hp; exact hw b h' t' k' hp
        · intro b p hp
          by_cases hba : b = a
          · subst hba; exact hcta
          · simp only [Function.update_of_ne hba] at hp; exact hr b p hp
      | deliver _ _ _ _ _ _ _ =>
        apply ih _ hw hr
        intro x hx b hb
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hh x hx b hb
        · simp [Occurrence.program?] at hb
  constructor
  · intro s sched f hrun x hx y hy a hxa hya
    have ⟨hx1, _⟩ := hown s sched f hrun x hx a hxa
    have ⟨hy1, _⟩ := hown s sched f hrun y hy a hya
    rw [hx1, hy1]; exact Or.inl (by cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?])
  · intro s sched f hrun x hx _ _ c g t hxt _ a _ hxa _
    have ⟨hx1, c', hc'⟩ := hown s sched f hrun x hx a hxa
    rw [hx1, hc'] at hxt; cases hxt

theorem putTransfer_accessibleBy (G : Geom) (nbi : Bool) (src dst : Fin G.W)
    (pid : Fin G.numCtas) :
    (Event.complete (putTransfer G nbi src dst)).AccessibleBy isSymm (agent G src pid) := by
  intro k p m hmem
  simp only [Event.accesses, putTransfer, Option.map_some, Option.getD_some, Bump.accesses,
    List.mem_append, List.mem_map, List.mem_singleton] at hmem
  rcases hmem with (⟨q, hq, hqeq⟩ | hnbi) | hsig
  · obtain ⟨_, rfl, _⟩ := Prod.mk.inj hqeq
    obtain ⟨e, _, rfl⟩ := hq
    exact ⟨trivial, Or.inr (by simp [symmBufAddr, isSymm])⟩
  · cases nbi with
    | false => simp at hnbi
    | true =>
      simp only [↓reduceIte, List.mem_map] at hnbi
      obtain ⟨q, hq, hqeq⟩ := hnbi
      obtain ⟨_, rfl, _⟩ := Prod.mk.inj hqeq
      obtain ⟨e, _, rfl⟩ := hq
      exact ⟨trivial, Or.inl (by simp [agent, cta, Agent.rankOf])⟩
  · obtain ⟨_, rfl, _⟩ := Prod.mk.inj hsig
    exact ⟨trivial, Or.inr (by simp [symmSigAddr, isSymm])⟩

end
end VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs
