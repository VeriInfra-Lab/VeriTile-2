-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727
-- Licence: MIT
-- Changes: history-position invariant (`HInv`) for the 2-CTA/rank D4 ring consumer launch (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerCounter

/-! Step 2 of the D4 ring consumer (#187, Option A2): history-position invariant (`HInv`)
for the 2-CTA/rank D4 ring consumer launch (`RingConsumerSound.launch`).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

`HInv`, preserved by every step (`hinv_step`, `hinv_run`) from the launch state under
`CounterZero`, `RsCounterZero`, `ReadyClear`, and `SymmSignalClear`, records:
- every occurrence in the history is either a segment inside its stage's `(footR, footW)`
  or an emission of one of its agent's compiled groups (`OccOk`);
- producer ordering per rank `r` (`moe_reduce_rs.py:243–246, 324–327`): each producer's
  `input` store precedes its `counter[r]` RMW, each producer fires at most one RMW, the
  last producer's `ready[r]` store and `counter[r]` reset follow its RMW after the other
  producer's RMW with no reset in between (`LastAt`), and each producer writes `ready[r]`
  at most once;
- producer → ring consumer ready handshake (`moe_reduce_rs.py:664–667`): every consumer
  CTA's `ready[r]` wait follows a `ready[r]` store of its rank, and every consumer `input`
  load follows that CTA's `ready[r]` wait;
- cross-rank ring round-0 → round-1 handshake (`moe_reduce_rs.py:685–688, 723–726`): each
  consumer CTA's `symm` store precedes its round-0 `rs_counter` RMW (`CounterRepair.ring`,
  `sys` `acq_rel`), the last-arriving CTA's round-0 `signal_op` follows its RMW after the
  other CTA's RMW (`R0LastAt`), every peer round-1 `signal_wait_until` follows a round-0
  `signal_op` from the peer rank, and every round-1 `symm` bias load follows that CTA's
  round-1 `signal_wait_until`. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerHist
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile.Bench.MoeReduceRS.RingConsumerGuards
open VeriTile.Bench.MoeReduceRS.RingConsumerFoot
open VeriTile.Bench.MoeReduceRS.RingConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerFoot (prodR prodW resetW)
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter (writeAddr rmw_fire rmwEvent)
noncomputable section

/-! ### `Fin 2` peer helper and synchronizing events -/

def peerFin (r : Fin 2) : Fin 2 := ⟨1 - r.1, by omega⟩

theorem peerFin_val (r : Fin 2) : (peerFin r).1 = peerOf r.1 := by
  fin_cases r <;> rfl

theorem peerFin_invol (r : Fin 2) : peerFin (peerFin r) = r := by
  fin_cases r <;> rfl

theorem peerFin_ne (r : Fin 2) : peerFin r ≠ r := by
  fin_cases r <;> decide

theorem peerOf_eq_iff {r dst : Fin 2} : peerOf r.1 = dst.1 ↔ r = peerFin dst := by
  fin_cases r <;> fin_cases dst <;> decide

/-- Producer ready store (upstream pin `245` / `326`). -/
def readyEvent (keep : Bool) (r : Nat) : Event :=
  .access .store (readyAddr r) (.atomic (if keep then .sys else .gpu) .release)

/-- Ring consumer ready wait (`ringReady`, upstream pin `664–667`). -/
def readyWaitEvent (r : Nat) : Event :=
  .wait (.word (readyAddr r)) .eq 1 (.atomic .gpu .acquire)

/-- Ring consumer round-0 cross-rank signal (`CounterRepair.ring`, upstream pin `725`). -/
def sig0Event (r : Nat) : Event :=
  .bump ⟨.word (symmSignalAddr (peerOf r) (peerOf r)), .set, 1, .shmem .release⟩

/-- Ring consumer round-1 cross-rank signal (`CounterRepair.ring`, upstream pin `725`). -/
def sig1Event (r : Nat) : Event :=
  .bump ⟨.word (symmSignalAddr (peerOf r) r), .set, 1, .shmem .release⟩

/-- Ring consumer round-1 cross-rank signal wait (`ringReceive`, upstream pin `686`). -/
def r1WaitEvent (r : Nat) : Event :=
  .wait (.word (symmSignalAddr r r)) .eq 1 (.shmem .acquire)

/-! ### History position and occurrence predicates -/

/-- The occurrence at position `i` satisfies `P`. -/
def At (h : History) (i : Nat) (P : Occurrence → Prop) : Prop :=
  ∃ o, h[i]? = some o ∧ P o

theorem At.lt {h : History} {i : Nat} {P : Occurrence → Prop} (a : At h i P) : i < h.length := by
  obtain ⟨o, ho, -⟩ := a
  exact (List.getElem?_eq_some_iff.mp ho).1

theorem At.append {h : History} {i : Nat} {P : Occurrence → Prop} (a : At h i P) (l : History) :
    At (h ++ l) i P := by
  have hl := a.lt
  obtain ⟨o, ho, hp⟩ := a
  exact ⟨o, by rw [List.getElem?_append_left hl, ho], hp⟩

theorem At.split1 {h : History} {o : Occurrence} {i : Nat} {P : Occurrence → Prop}
    (a : At (h ++ [o]) i P) : At h i P ∨ (i = h.length ∧ P o) := by
  obtain ⟨o', ho, hp⟩ := a
  by_cases hi : i < h.length
  · exact .inl ⟨o', by rwa [List.getElem?_append_left hi] at ho, hp⟩
  · rw [List.getElem?_append_right (by omega)] at ho
    have hlt : i - h.length < 1 := by
      by_contra hn
      rw [List.getElem?_eq_none (by simp; omega)] at ho
      cases ho
    have e : i - h.length = 0 := by omega
    rw [e] at ho
    obtain rfl : o = o' := by simpa using ho
    exact .inr ⟨by omega, hp⟩

/-- Every occurrence in the history comes from a valid stage footprint or compiled group. -/
def OccOk (keep : Bool) (o : Occurrence) : Prop :=
  (∃ x p R W, o = .segment x.agent R W ∧
    (∀ q ∈ R, footR x p q = Bool.true) ∧ (∀ q ∈ W, footW x p q = Bool.true)) ∨
  (∃ x p h t e, o = .issued x.agent e ∧ grpOf keep x p = some (h, t) ∧ e ∈ h :: t)

def IsPRmw (r j : Fin 2) (o : Occurrence) : Prop :=
  ∃ v, o = .issued (prodAgent r j) ⟨prodAgent r j, rmwEvent r, v⟩

def IsRdy (keep : Bool) (r j : Fin 2) (o : Occurrence) : Prop :=
  ∃ v, o = .issued (prodAgent r j) ⟨prodAgent r j, readyEvent keep r, v⟩

def IsInW (r j : Fin 2) (o : Occurrence) : Prop :=
  ∃ R W, o = .segment (prodAgent r j) R W ∧ ∃ q ∈ W, q.region = "input"

def IsReset (r j : Fin 2) (o : Occurrence) : Prop :=
  ∃ R W, o = .segment (prodAgent r j) R W ∧ counterAddr r ∈ W

def IsReadyW (r pid : Fin 2) (o : Occurrence) : Prop :=
  o = .issued (ringAgent r pid) ⟨ringAgent r pid, readyWaitEvent r, .noValue⟩

def IsRingInR (r pid : Fin 2) (o : Occurrence) : Prop :=
  ∃ R W, o = .segment (ringAgent r pid) R W ∧ ∃ q ∈ R, q.region = "input"

def IsSymW (r pid : Fin 2) (o : Occurrence) : Prop :=
  ∃ R W, o = .segment (ringAgent r pid) R W ∧ ∃ q ∈ W, q.region = "symm"

def IsRsRmw0 (r pid : Fin 2) (o : Occurrence) : Prop :=
  ∃ v, o = .issued (ringAgent r pid) ⟨ringAgent r pid, rsRmwEvent r (peerOf r), v⟩

def IsSig0 (r pid : Fin 2) (o : Occurrence) : Prop :=
  ∃ v, o = .issued (ringAgent r pid) ⟨ringAgent r pid, sig0Event r, v⟩

def IsR1Wait (r pid : Fin 2) (o : Occurrence) : Prop :=
  o = .issued (ringAgent r pid) ⟨ringAgent r pid, r1WaitEvent r, .noValue⟩

def IsSymR (r pid : Fin 2) (o : Occurrence) : Prop :=
  ∃ R W, o = .segment (ringAgent r pid) R W ∧ ∃ q ∈ R, q.region = "symm"

/-- Producer `j` of rank `r` read 1 at `q < z` after the other producer's RMW, with no
counter reset of rank `r` in between. -/
def LastAt (h : History) (r j : Fin 2) (z : Nat) : Prop :=
  ∃ q < z, At h q (IsPRmw r j) ∧ ∀ j', j' ≠ j → ∃ q' < q, At h q' (IsPRmw r j') ∧
    ∀ k, q' < k → k < q → ∀ j'', ¬ At h k (IsReset r j'')

theorem LastAt.append {h : History} {r j : Fin 2} {z : Nat} (a : LastAt h r j z) (l : History) :
    LastAt (h ++ l) r j z := by
  obtain ⟨q, hqz, hq, ho⟩ := a
  refine ⟨q, hqz, hq.append l, fun j' hj => ?_⟩
  obtain ⟨q', hq', ha, hc⟩ := ho j' hj
  refine ⟨q', hq', ha.append l, fun k h1 h2 j'' hk => ?_⟩
  obtain ⟨o, hko, hpo⟩ := hk
  have hlt : k < h.length := by have := hq.lt; omega
  rw [List.getElem?_append_left hlt] at hko
  exact hc k h1 h2 j'' ⟨o, hko, hpo⟩

theorem LastAt.mono {h : History} {r j : Fin 2} {z z' : Nat} (a : LastAt h r j z) (hz : z ≤ z') :
    LastAt h r j z' := by
  obtain ⟨q, hqz, rest⟩ := a
  exact ⟨q, by omega, rest⟩

/-- Ring consumer CTA `(r, pid)` read 1 on round-0 `rs_counter` at `q < z`, after the
other consumer CTA of rank `r`. (`rs_counter` is never reset in-kernel.) -/
def R0LastAt (h : History) (r pid : Fin 2) (z : Nat) : Prop :=
  ∃ q < z, At h q (IsRsRmw0 r pid) ∧ ∀ pid', pid' ≠ pid → ∃ q' < q, At h q' (IsRsRmw0 r pid')

theorem R0LastAt.append {h : History} {r pid : Fin 2} {z : Nat} (a : R0LastAt h r pid z) (l : History) :
    R0LastAt (h ++ l) r pid z := by
  obtain ⟨q, hqz, hq, ho⟩ := a
  refine ⟨q, hqz, hq.append l, fun pid' hp => ?_⟩
  obtain ⟨q', hq', ha⟩ := ho pid' hp
  exact ⟨q', hq', ha.append l⟩

theorem R0LastAt.mono {h : History} {r pid : Fin 2} {z z' : Nat} (a : R0LastAt h r pid z) (hz : z ≤ z') :
    R0LastAt h r pid z' := by
  obtain ⟨q, hqz, rest⟩ := a
  exact ⟨q, by omega, rest⟩

/-! ### Cursor predicates -/

def LastPC (keep : Bool) (r j : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.prod (.rmw Bool.true))) => True
  | some (.ready (.prod .ready)) => True
  | some (.waiting h t k) =>
      grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t) ∧
      k = (stagesOf keep (.prod r j)).cont (.prod (.rmw Bool.true))
  | _ => False

def ReadyNextC (keep : Bool) (r j : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.prod (.rmw Bool.true))) => True
  | some (.waiting h t k) =>
      grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t) ∧
      k = (stagesOf keep (.prod r j)).cont (.prod (.rmw Bool.true))
  | _ => False

def RingPreReadyC (r pid : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring .ready)) => True
  | some (.waiting h t k) =>
      ringGroup r pid .ready = some (h, t) ∧
      k = (stagesOf Bool.false (.ring r pid)).cont (.ring .ready)
  | _ => False

def R0LastC (r pid : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring .r0Fence)) => True
  | some (.ready (.ring (.r0Branch Bool.true))) => True
  | some (.waiting h t k) =>
      (ringGroup r pid .r0Fence = some (h, t) ∧
       k = (stagesOf Bool.false (.ring r pid)).cont (.ring .r0Fence)) ∨
      (ringGroup r pid (.r0Branch Bool.true) = some (h, t) ∧
       k = (stagesOf Bool.false (.ring r pid)).cont (.ring (.r0Branch Bool.true)))
  | _ => False

def isPreR1Wait : RPC → Bool
  | .ready | .r0ComputePub | .r0Fence | .r0Branch _ | .r1Wait => Bool.true
  | _ => Bool.false

def RingPreR1WaitC (r pid : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring s)) => isPreR1Wait s = Bool.true
  | some (.waiting h t k) =>
      ∃ s, isPreR1Wait s = Bool.true ∧ ringGroup r pid s = some (h, t) ∧
        k = (stagesOf Bool.false (.ring r pid)).cont (.ring s)
  | _ => False

/-! ### Named clear premises -/

/-- Neither `ready[r]` word reads `1` in the launch state. -/
def ReadyClear (init : DistState) : Prop :=
  ∀ r : Fin 2, (init.cell (readyAddr r)).readAs .nat ≠ some 1

/-- Neither diagonal `symm_signal[dst, dst]` word reads `1` in the launch state. -/
def SymmSignalClear (init : DistState) : Prop :=
  ∀ dst : Fin 2, (init.cell (symmSignalAddr dst dst)).readAs .nat ≠ some 1

theorem readyClear_of_zero {init : DistState} (h : ReadyZero init) : ReadyClear init := by
  intro r; rw [h r]; decide

theorem symmSignalClear_of_zero {init : DistState} (h : SymmSignalZero init) : SymmSignalClear init := by
  intro dst; rw [h dst dst]; decide

/-! ### The history-position invariant -/

structure HInv (keep : Bool) (s : Config PC) : Prop where
  occ : ∀ o ∈ s.history, OccOk keep o
  -- Producer ordering
  inw_rmw : ∀ r j i q, At s.history i (IsInW r j) → At s.history q (IsPRmw r j) → i < q
  prmw_uniq : ∀ r j q q', At s.history q (IsPRmw r j) → At s.history q' (IsPRmw r j) → q = q'
  plast : ∀ r j z, At s.history z (IsRdy keep r j) ∨ At s.history z (IsReset r j) → LastAt s.history r j z
  rdy_uniq : ∀ r j z z', At s.history z (IsRdy keep r j) → At s.history z' (IsRdy keep r j) → z = z'
  pendP_none : ∀ r j, PendP keep s r j → ∀ q, ¬ At s.history q (IsPRmw r j)
  pfired : ∀ r j, ¬ PendP keep s r j → ∃ q, At s.history q (IsPRmw r j)
  plast_pc : ∀ r j, LastPC keep r j (s.pc (prodAgent r j)) → LastAt s.history r j s.history.length
  pendP_noreset : ∀ r, (∃ j, PendP keep s r j) → ∀ j k, ¬ At s.history k (IsReset r j)
  next_rdy : ∀ r j, ReadyNextC keep r j (s.pc (prodAgent r j)) → ∀ z, ¬ At s.history z (IsRdy keep r j)
  clear_rdy : ∀ r, (∀ j z, ¬ At s.history z (IsRdy keep r j)) → (s.mem.cell (readyAddr r)).readAs .nat ≠ some 1
  -- Producer -> Ring ready handshake
  readyw_rdy : ∀ r pid w, At s.history w (IsReadyW r pid) → ∃ j z, z < w ∧ At s.history z (IsRdy keep r j)
  inR_readyw : ∀ r pid k, At s.history k (IsRingInR r pid) → ∃ w < k, At s.history w (IsReadyW r pid)
  ring_readyw : ∀ r pid, ¬ RingPreReadyC r pid (s.pc (ringAgent r pid)) → ∃ w, At s.history w (IsReadyW r pid)
  -- Ring round 0 -> round 1 cross-rank `symm` handshake
  symw_rmw0 : ∀ r pid i q, At s.history i (IsSymW r pid) → At s.history q (IsRsRmw0 r pid) → i < q
  rmw0_uniq : ∀ r pid q q', At s.history q (IsRsRmw0 r pid) → At s.history q' (IsRsRmw0 r pid) → q = q'
  r0last : ∀ r pid z, At s.history z (IsSig0 r pid) → R0LastAt s.history r pid z
  sig0_uniq : ∀ r pid z z', At s.history z (IsSig0 r pid) → At s.history z' (IsSig0 r pid) → z = z'
  r1wait_sig0 : ∀ dst pid w, At s.history w (IsR1Wait dst pid) →
    ∃ srcPid z, z < w ∧ At s.history z (IsSig0 (peerFin dst) srcPid)
  symR_r1wait : ∀ dst pid k, At s.history k (IsSymR dst pid) → ∃ w < k, At s.history w (IsR1Wait dst pid)
  pendR0_none : ∀ r pid, PendR0 s r pid → ∀ q, ¬ At s.history q (IsRsRmw0 r pid)
  r0fired : ∀ r pid, ¬ PendR0 s r pid → ∃ q, At s.history q (IsRsRmw0 r pid)
  r0last_pc : ∀ r pid, R0LastC r pid (s.pc (ringAgent r pid)) → R0LastAt s.history r pid s.history.length
  next_sig0 : ∀ r pid, R0LastC r pid (s.pc (ringAgent r pid)) → ∀ z, ¬ At s.history z (IsSig0 r pid)
  ring_r1wait : ∀ dst pid, ¬ RingPreR1WaitC dst pid (s.pc (ringAgent dst pid)) → ∃ w, At s.history w (IsR1Wait dst pid)
  clear_sig0 : ∀ dst, (∀ srcPid z, ¬ At s.history z (IsSig0 (peerFin dst) srcPid)) →
    (s.mem.cell (symmSignalAddr dst dst)).readAs .nat ≠ some 1

/-! ### Initial configuration -/

theorem hinv_init (keep : Bool) (w : CellWrites) (init : DistState)
    (hr : ReadyClear init) (hs : SymmSignalClear init) :
    HInv keep ((launch keep w).initial init) := by
  have hpc : ∀ x : Who, ((launch keep w).initial init).pc x.agent = some (.ready (startOf x)) := by
    intro x; simp only [Launch.initial, launch, who?_agent, Option.map_some]
  have hnil : ∀ i P, ¬ At ((launch keep w).initial init).history i P := by
    intro i P ⟨o, ho, _⟩; simp [Launch.initial] at ho
  have hP : ∀ r j, PendP keep ((launch keep w).initial init) r j := fun r j => by
    change PendPC keep r j (((launch keep w).initial init).pc (Who.prod r j).agent)
    rw [hpc (.prod r j)]; trivial
  have hR0 : ∀ r pid, PendR0 ((launch keep w).initial init) r pid := fun r pid => by
    change PendR0C r pid (((launch keep w).initial init).pc (Who.ring r pid).agent)
    rw [hpc (.ring r pid)]; rfl
  refine
    { occ := fun o ho => by simp [Launch.initial] at ho
      inw_rmw := fun _ _ i _ hi => (hnil i _ hi).elim
      prmw_uniq := fun _ _ q _ hq => (hnil q _ hq).elim
      plast := fun _ _ z hz => hz.elim (fun h => (hnil z _ h).elim) (fun h => (hnil z _ h).elim)
      rdy_uniq := fun _ _ z _ hz => (hnil z _ hz).elim
      pendP_none := fun _ _ _ q hq => hnil q _ hq
      pfired := fun r j hn => (hn (hP r j)).elim
      plast_pc := fun r j hl => by
        change LastPC keep r j (((launch keep w).initial init).pc (Who.prod r j).agent) at hl
        rw [hpc (.prod r j)] at hl; exact hl.elim
      pendP_noreset := fun _ _ _ k hk => hnil k _ hk
      next_rdy := fun _ _ _ z hz => hnil z _ hz
      clear_rdy := fun r _ => hr r
      readyw_rdy := fun _ _ w hw => (hnil w _ hw).elim
      inR_readyw := fun _ _ k hk => (hnil k _ hk).elim
      ring_readyw := fun r pid h => by
        change ¬ RingPreReadyC r pid (((launch keep w).initial init).pc (Who.ring r pid).agent) at h
        rw [hpc (.ring r pid)] at h; exact (h trivial).elim
      symw_rmw0 := fun _ _ i _ hi => (hnil i _ hi).elim
      rmw0_uniq := fun _ _ q _ hq => (hnil q _ hq).elim
      r0last := fun _ _ z hz => (hnil z _ hz).elim
      sig0_uniq := fun _ _ z _ hz => (hnil z _ hz).elim
      r1wait_sig0 := fun _ _ w hw => (hnil w _ hw).elim
      symR_r1wait := fun _ _ k hk => (hnil k _ hk).elim
      pendR0_none := fun _ _ _ q hq => hnil q _ hq
      r0fired := fun r pid hn => (hn (hR0 r pid)).elim
      r0last_pc := fun r pid hl => by
        change R0LastC r pid (((launch keep w).initial init).pc (Who.ring r pid).agent) at hl
        rw [hpc (.ring r pid)] at hl; exact hl.elim
      next_sig0 := fun _ _ _ z hz => hnil z _ hz
      ring_r1wait := fun dst pid h => by
        change ¬ RingPreR1WaitC dst pid (((launch keep w).initial init).pc (Who.ring dst pid).agent) at h
        rw [hpc (.ring dst pid)] at h; exact (h rfl).elim
      clear_sig0 := fun dst _ => hs dst }

/-! ### Stage injectivity and footprint classification -/

/-- `ringGroup r pid` together with the stage continuation `cont` has a distinct `(Event, cont)`
at every stage that emits a group, except that both `.r0Branch false` (non-last-arriver skipping
`signal_op`) and `.r1Wait` emit `r1WaitEvent r` with continuation `.r1PhaseArr`. (`.r0Fence` and
`.r1Fence` emit the same `.fence (.shmem .release)` event, but have distinct continuations
`.r0Branch true` vs `.r1Branch true`.) -/
theorem ringGroup_stage_inj (r pid : Fin 2) {s s' : RPC} {h : Emission} {t : List Emission}
    (h1 : ringGroup r pid s = some (h, t)) (h2 : ringGroup r pid s' = some (h, t))
    (hk : (stagesOf Bool.false (.ring r pid)).cont (.ring s) = (stagesOf Bool.false (.ring r pid)).cont (.ring s')) :
    s = s' ∨ (s = .r0Branch Bool.false ∧ s' = .r1Wait) ∨ (s = .r1Wait ∧ s' = .r0Branch Bool.false) := by
  have hev : ∀ s1, ringGroup r pid s1 = some (h, t) →
      match s1 with
      | .ready => h.event = readyWaitEvent r
      | .r0ComputePub => h.event = rsRmwEvent r (peerOf r)
      | .r0Fence => h.event = .fence (.shmem .release)
      | .r0Branch Bool.false => h.event = r1WaitEvent r
      | .r0Branch Bool.true => h.event = sig0Event r
      | .r1Wait => h.event = r1WaitEvent r
      | .r1PhaseArr => h.event = .bump ⟨.phase ⟨r, [pid]⟩ 0, .add, 1, .atomic .cta .release⟩
      | .r1PhaseWait => h.event = .wait (.phase ⟨r, [pid]⟩ 0) .ge 1 (.atomic .cta .acquire)
      | .r1ComputePub => h.event = rsRmwEvent r r
      | .r1Fence => h.event = .fence (.shmem .release)
      | .r1Branch Bool.true => h.event = sig1Event r
      | _ => False := by
    intro s1 hs1
    cases s1 with
    | ready => simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]; rfl
    | r0ComputePub =>
      obtain ⟨f, hf, -, -⟩ := ring_rmw0_group Bool.false r pid
      change ringGroup r pid .r0ComputePub = _ at hf
      rw [hf] at hs1; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hs1); rfl
    | r0Fence => simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]
    | r0Branch b =>
      cases b <;> (simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]; rfl)
    | r1Wait => simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]; rfl
    | r1PhaseArr => simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]
    | r1PhaseWait => simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]
    | r1ComputePub =>
      obtain ⟨f, hf, -, -⟩ := ring_rmw1_group Bool.false r pid
      change ringGroup r pid .r1ComputePub = _ at hf
      rw [hf] at hs1; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hs1); rfl
    | r1Fence => simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]
    | r1Branch b =>
      cases b
      · cases hs1
      · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hs1; rw [← hs1.1]; rfl
    | done => cases hs1
    | stuck => cases hs1
  have e1 := hev s h1
  have e2 := hev s' h2
  have hne_peer : peerOf r.1 ≠ r.1 := by fin_cases r <;> decide
  cases s <;> (try rename_i b; cases b) <;> cases s' <;> (try rename_i b'; cases b') <;>
    (try exact e1.elim) <;> (try exact e2.elim) <;>
    (try exact .inl rfl) <;>
    (try exact .inr (.inl ⟨rfl, rfl⟩)) <;>
    (try exact .inr (.inr ⟨rfl, rfl⟩)) <;>
    (try (have hc := congrFun hk []; simp [stagesOf, ringPC, localStages, ringCont] at hc; done)) <;>
    (rw [e1] at e2; simp [rsRmwEvent, rsCounterAddr, hne_peer, hne_peer.symm] at e2)

theorem prodGroup_stage_ne (keep : Bool) (r j : Fin 2) {h : Emission} {t : List Emission}
    (h1 : grpOf keep (.prod r j) (.prod .start) = some (h, t))
    (h2 : grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t)) : False := by
  obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
  rw [hf] at h1; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h1)
  have hG := (prod_groups keep r j).2.1
  change prodGroup keep r j (.rmw Bool.true) = _ at h2
  rw [h2] at hG; simp [rmwEvent] at hG

theorem footW_input_inv {x : Who} {p : PC} {q : Addr} (h : footW x p q = Bool.true) (hq : q.region = "input") :
    ∃ r j, x = .prod r j ∧ p = .prod .start := by
  cases x with
  | ring r pid =>
    cases p with
    | prod _ => simp [footW] at h
    | ring s => cases s <;> simp [footW, ringR0W, ringR1W, symmAddr, outAddr] at h <;> (rw [h.2] at hq; simp at hq)
  | prod r j =>
    cases p with
    | ring _ => simp [footW] at h
    | prod s =>
      cases s <;> simp [footW, prodW, resetW, A2AConsumerCounter.counterAddr] at h
      · exact ⟨r, j, rfl, rfl⟩
      · rw [h] at hq; simp at hq

theorem footW_counter_inv {x : Who} {p : PC} {r : Fin 2} (h : footW x p (counterAddr r) = Bool.true) :
    ∃ j, x = .prod r j ∧ p = .prod .ready := by
  cases x with
  | ring r' pid =>
    cases p with
    | prod _ => simp [footW] at h
    | ring s => cases s <;> simp [footW, ringR0W, ringR1W, symmAddr, outAddr, counterAddr] at h
  | prod r' j =>
    cases p with
    | ring _ => simp [footW] at h
    | prod s =>
      cases s <;> simp [footW, prodW, resetW, counterAddr, A2AConsumerCounter.counterAddr] at h
      have he : r' = r := Fin.ext h.symm
      exact ⟨j, by rw [he], rfl⟩

theorem footW_symm_inv {x : Who} {p : PC} {q : Addr} (h : footW x p q = Bool.true) (hq : q.region = "symm") :
    ∃ r, x = .ring r 0 ∧ p = .ring .r0ComputePub := by
  cases x with
  | ring r pid =>
    cases p with
    | prod _ => simp [footW] at h
    | ring s =>
      cases s <;> simp [footW, ringR0W, ringR1W, symmAddr, outAddr] at h
      · exact ⟨r, by rw [h.1], rfl⟩
      · rw [h.2] at hq; simp at hq
  | prod r j =>
    cases p with
    | ring _ => simp [footW] at h
    | prod s =>
      cases s <;> simp [footW, prodW, resetW, A2AConsumerCounter.counterAddr] at h
      · rw [h.1.2] at hq; simp at hq
      · rw [h] at hq; simp at hq

theorem footR_input_inv {x : Who} {p : PC} {q : Addr} (h : footR x p q = Bool.true) (hq : q.region = "input") :
    ∃ r, x = .ring r 0 ∧ (p = .ring .r0ComputePub ∨ p = .ring .r1ComputePub) := by
  cases x with
  | ring r pid =>
    cases p with
    | prod _ => simp [footR] at h
    | ring s =>
      cases s <;> simp [footR, ringR0R, ringR1R, inAddr, symmAddr] at h
      · exact ⟨r, by rw [h.1], .inl rfl⟩
      · exact ⟨r, by rw [h.1], .inr rfl⟩
  | prod r j =>
    cases p with
    | ring _ => simp [footR] at h
    | prod s =>
      cases s <;> simp [footR, prodR] at h
      rw [h] at hq; simp at hq

theorem footR_symm_inv {x : Who} {p : PC} {q : Addr} (h : footR x p q = Bool.true) (hq : q.region = "symm") :
    ∃ r, x = .ring r 0 ∧ p = .ring .r1ComputePub := by
  cases x with
  | ring r pid =>
    cases p with
    | prod _ => simp [footR] at h
    | ring s =>
      cases s <;> simp [footR, ringR0R, ringR1R, inAddr, symmAddr] at h
      · rcases h.2 with e | e <;> (rw [e] at hq; simp at hq)
      · rcases h.2 with (e | e) | e
        · rw [e] at hq; simp at hq
        · rw [e] at hq; simp at hq
        · exact ⟨r, by rw [h.1], rfl⟩
  | prod r j =>
    cases p with
    | ring _ => simp [footR] at h
    | prod s =>
      cases s <;> simp [footR, prodR] at h
      rw [h] at hq; simp at hq

/-! ### Segment step preservation -/

private theorem seg_not_issued {a : Agent} {R W : Set Addr} {keep : Bool} :
    (∀ r j, ¬ IsPRmw r j (.segment a R W)) ∧
    (∀ r j, ¬ IsRdy keep r j (.segment a R W)) ∧
    (∀ r pid, ¬ IsReadyW r pid (.segment a R W)) ∧
    (∀ r pid, ¬ IsRsRmw0 r pid (.segment a R W)) ∧
    (∀ r pid, ¬ IsSig0 r pid (.segment a R W)) ∧
    (∀ r pid, ¬ IsR1Wait r pid (.segment a R W)) :=
  ⟨fun _ _ ⟨_, h⟩ => (by cases h), fun _ _ ⟨_, h⟩ => (by cases h),
   fun _ _ h => (by cases h), fun _ _ ⟨_, h⟩ => (by cases h),
   fun _ _ ⟨_, h⟩ => (by cases h), fun _ _ h => (by cases h)⟩

theorem hinv_step_seg {keep : Bool} {s : Config PC} {x : Who} {p : PC} {mem : DistState}
    (hh : HInv keep s) (hc : CInv keep s) (atPC : s.pc x.agent = some (.ready p))
    (hI : Inv keep x p (s.mem.view x.agent))
    (success : ((stagesOf keep x).program.segment p).run s.mem = some mem) :
    HInv keep { s with
      mem := mem
      history := s.history ++ [.segment x.agent (((stagesOf keep x).program.segment p).reads s.mem)
        (((stagesOf keep x).program.segment p).writes s.mem)]
      pc := Function.update s.pc x.agent
        (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor } := by
  obtain ⟨hFR, hFW⟩ := seg_foot keep x p s.mem hI
  set R := ((stagesOf keep x).program.segment p).reads s.mem
  set W := ((stagesOf keep x).program.segment p).writes s.mem
  set o : Occurrence := .segment x.agent R W
  set c' := (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor
  set pc' := Function.update s.pc x.agent c'
  have hmem_rdy : ∀ r : Fin 2, mem.cell (readyAddr r) = s.mem.cell (readyAddr r) := fun r =>
    seg_keep hI success (footW_ready x p r)
  have hmem_sig : ∀ dst : Fin 2, mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) := fun dst =>
    seg_keep hI success (footW_symmSignal x p dst dst)
  have hni := seg_not_issued (a := x.agent) (R := R) (W := W) (keep := keep)
  have old : ∀ {i : Nat} {P : Occurrence → Prop}, ¬ P o → At (s.history ++ [o]) i P → At s.history i P := by
    intro i P hn a
    rcases a.split1 with a | ⟨-, hp⟩
    · exact a
    · exact (hn hp).elim
  have hPendP : ∀ r j, PendPC keep r j (pc' (prodAgent r j)) ↔ PendP keep s r j := fun r j => by
    change PendPC keep r j (Function.update s.pc x.agent c' (Who.prod r j).agent) ↔ _
    by_cases he : (Who.prod r j).agent = x.agent
    · have hx : Who.prod r j = x := Who.agent_inj he; subst hx
      rw [Function.update_self, PendP]
      change PendPC keep r j c' ↔ PendPC keep r j (s.pc (Who.prod r j).agent)
      rw [atPC]
      cases p with
      | ring _ => exact hI.elim
      | prod sp =>
        cases sp with
        | start =>
          obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
          simp [c', fixedNext, Next.cursor, hf, PendPC]
        | rmw last =>
          cases last
          · have hg : grpOf keep (.prod r j) (.prod (.rmw Bool.false)) = none := (prod_groups keep r j).2.2.1
            simp [c', fixedNext, Next.cursor, hg, PendPC]
          · obtain ⟨h', t', hg⟩ : ∃ h' t', grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h', t') := by
              have hG := (prod_groups keep r j).2.1
              cases hg : prodGroup keep r j (.rmw Bool.true) with
              | none => rw [hg] at hG; cases hG
              | some p => exact ⟨p.1, p.2, hg⟩
            simp only [c', fixedNext, Next.cursor, hg, PendPC, iff_false]
            intro ⟨h1, _⟩; exact prodGroup_stage_ne keep r j h1 hg
        | ready =>
          have hg : grpOf keep (.prod r j) (.prod .ready) = none := (prod_groups keep r j).2.2.2.1
          simp [c', fixedNext, Next.cursor, hg, PendPC]
        | stuck => exact hI.elim
    · rw [Function.update_of_ne he]; rfl
  have hPendR0 : ∀ r pid, PendR0C r pid (pc' (ringAgent r pid)) ↔ PendR0 s r pid := fun r pid => by
    change PendR0C r pid (Function.update s.pc x.agent c' (Who.ring r pid).agent) ↔ _
    by_cases he : (Who.ring r pid).agent = x.agent
    · have hx : Who.ring r pid = x := Who.agent_inj he; subst hx
      rw [Function.update_self, PendR0]
      change PendR0C r pid c' ↔ PendR0C r pid (s.pc (Who.ring r pid).agent)
      rw [atPC]
      cases p with
      | prod _ => exact hI.elim
      | ring sr =>
        cases hg : grpOf keep (.ring r pid) (.ring sr) with
        | none =>
          simp only [c', fixedNext, Next.cursor, hg, PendR0C]
          cases sr <;> (try rename_i b; cases b) <;>
            simp [grpOf, ringGroup, isPreR0] at hg ⊢
          · obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
            change ringGroup r pid .r0ComputePub = _ at hf
            change ringGroup r pid .r0ComputePub = none at hg
            rw [hf] at hg; cases hg
        | some ht =>
          rcases ht with ⟨h', t'⟩
          simp only [c', fixedNext, Next.cursor, hg, PendR0C]
          constructor
          · rintro ⟨s', hs', hg', hk'⟩
            rcases ringGroup_stage_inj r pid hg' hg hk'.symm with rfl | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact hs'
          · intro hpre
            exact ⟨sr, hpre, hg, rfl⟩
    · rw [Function.update_of_ne he]; rfl
  have hLastPC : ∀ r j, LastPC keep r j (pc' (prodAgent r j)) → LastPC keep r j (s.pc (prodAgent r j)) := by
    intro r j hl
    change LastPC keep r j (Function.update s.pc x.agent c' (Who.prod r j).agent) at hl
    by_cases he : (Who.prod r j).agent = x.agent
    · have hx : Who.prod r j = x := Who.agent_inj he; subst hx
      rw [Function.update_self] at hl
      change LastPC keep r j (s.pc (Who.prod r j).agent); rw [atPC]
      cases p with
      | ring _ => exact hI.elim
      | prod sp =>
        cases sp with
        | start =>
          obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
          simp only [c', fixedNext, Next.cursor, hf, LastPC] at hl
          exact (prodGroup_stage_ne keep r j hf hl.1).elim
        | rmw last =>
          cases last
          · have hg : grpOf keep (.prod r j) (.prod (.rmw Bool.false)) = none := (prod_groups keep r j).2.2.1
            simp [c', fixedNext, Next.cursor, hg, LastPC] at hl
          · trivial
        | ready =>
          have hg : grpOf keep (.prod r j) (.prod .ready) = none := (prod_groups keep r j).2.2.2.1
          simp [c', fixedNext, Next.cursor, hg, LastPC] at hl
        | stuck => exact hI.elim
    · rw [Function.update_of_ne he] at hl; exact hl
  have hReadyNext : ∀ r j, ReadyNextC keep r j (pc' (prodAgent r j)) → ReadyNextC keep r j (s.pc (prodAgent r j)) := by
    intro r j hl
    change ReadyNextC keep r j (Function.update s.pc x.agent c' (Who.prod r j).agent) at hl
    by_cases he : (Who.prod r j).agent = x.agent
    · have hx : Who.prod r j = x := Who.agent_inj he; subst hx
      rw [Function.update_self] at hl
      change ReadyNextC keep r j (s.pc (Who.prod r j).agent); rw [atPC]
      cases p with
      | ring _ => exact hI.elim
      | prod sp =>
        cases sp with
        | start =>
          obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
          simp only [c', fixedNext, Next.cursor, hf, ReadyNextC] at hl
          exact (prodGroup_stage_ne keep r j hf hl.1).elim
        | rmw last =>
          cases last
          · have hg : grpOf keep (.prod r j) (.prod (.rmw Bool.false)) = none := (prod_groups keep r j).2.2.1
            simp [c', fixedNext, Next.cursor, hg, ReadyNextC] at hl
          · trivial
        | ready =>
          have hg : grpOf keep (.prod r j) (.prod .ready) = none := (prod_groups keep r j).2.2.2.1
          simp [c', fixedNext, Next.cursor, hg, ReadyNextC] at hl
        | stuck => exact hI.elim
    · rw [Function.update_of_ne he] at hl; exact hl
  have hPreReady : ∀ r pid, ¬ RingPreReadyC r pid (pc' (ringAgent r pid)) → ¬ RingPreReadyC r pid (s.pc (ringAgent r pid)) := by
    intro r pid hn hpre
    apply hn
    change RingPreReadyC r pid (Function.update s.pc x.agent c' (Who.ring r pid).agent)
    by_cases he : (Who.ring r pid).agent = x.agent
    · have hx : Who.ring r pid = x := Who.agent_inj he; subst hx
      rw [Function.update_self]
      change RingPreReadyC r pid (s.pc (Who.ring r pid).agent) at hpre; rw [atPC] at hpre
      cases p with
      | prod _ => exact hI.elim
      | ring sr =>
        cases sr <;> (try exact hpre.elim)
        simp only [c', fixedNext, Next.cursor, grpOf, RingPreReadyC]; exact ⟨rfl, rfl⟩
    · rw [Function.update_of_ne he]; exact hpre
  have hR0Last : ∀ r pid, R0LastC r pid (pc' (ringAgent r pid)) → R0LastC r pid (s.pc (ringAgent r pid)) := by
    intro r pid hl
    change R0LastC r pid (Function.update s.pc x.agent c' (Who.ring r pid).agent) at hl
    by_cases he : (Who.ring r pid).agent = x.agent
    · have hx : Who.ring r pid = x := Who.agent_inj he; subst hx
      rw [Function.update_self] at hl
      change R0LastC r pid (s.pc (Who.ring r pid).agent); rw [atPC]
      cases p with
      | prod _ => exact hI.elim
      | ring sr =>
        cases hg : grpOf keep (.ring r pid) (.ring sr) with
        | none => simp [c', fixedNext, Next.cursor, hg, R0LastC] at hl
        | some ht =>
          rcases ht with ⟨h', t'⟩
          simp only [c', fixedNext, Next.cursor, hg, R0LastC] at hl
          rcases hl with ⟨hl1, hl2⟩ | ⟨hl1, hl2⟩
          · rcases ringGroup_stage_inj r pid hl1 hg hl2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩
            · rw [← h1]; trivial
            · cases h1
            · cases h1
          · rcases ringGroup_stage_inj r pid hl1 hg hl2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩
            · rw [← h1]; trivial
            · cases h1
            · cases h1
    · rw [Function.update_of_ne he] at hl; exact hl
  have hPreR1W : ∀ dst pid, ¬ RingPreR1WaitC dst pid (pc' (ringAgent dst pid)) →
      ¬ RingPreR1WaitC dst pid (s.pc (ringAgent dst pid)) := by
    intro dst pid hn hpre
    apply hn
    change RingPreR1WaitC dst pid (Function.update s.pc x.agent c' (Who.ring dst pid).agent)
    by_cases he : (Who.ring dst pid).agent = x.agent
    · have hx : Who.ring dst pid = x := Who.agent_inj he; subst hx
      rw [Function.update_self]
      change RingPreR1WaitC dst pid (s.pc (Who.ring dst pid).agent) at hpre; rw [atPC] at hpre
      cases p with
      | prod _ => exact hI.elim
      | ring sr =>
        cases sr with
        | ready => simp only [c', fixedNext, Next.cursor, grpOf, RingPreR1WaitC]; exact ⟨.ready, rfl, rfl, rfl⟩
        | r0ComputePub =>
          obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep dst pid
          simp only [c', fixedNext, Next.cursor, hf, RingPreR1WaitC]; exact ⟨.r0ComputePub, rfl, hf, rfl⟩
        | r0Fence => simp only [c', fixedNext, Next.cursor, grpOf, RingPreR1WaitC]; exact ⟨.r0Fence, rfl, rfl, rfl⟩
        | r0Branch b =>
          cases b <;> (simp only [c', fixedNext, Next.cursor, grpOf, RingPreR1WaitC]; exact ⟨_, rfl, rfl, rfl⟩)
        | r1Wait => simp only [c', fixedNext, Next.cursor, grpOf, RingPreR1WaitC]; exact ⟨.r1Wait, rfl, rfl, rfl⟩
        | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done => simp [RingPreR1WaitC, isPreR1Wait] at hpre
        | stuck => exact hI.elim
    · rw [Function.update_of_ne he]; exact hpre
  refine
    { occ := fun o' ho' => by
        rcases List.mem_append.mp ho' with ho' | ho'
        · exact hh.occ o' ho'
        · simp only [List.mem_singleton] at ho'; subst ho'
          exact .inl ⟨x, p, R, W, rfl, hFR, hFW⟩
      inw_rmw := fun r j i q hi hq => by
        have hq' := old (hni.1 r j) hq
        rcases hi.split1 with hi' | ⟨rfl, R', W', he, q', hqW, hreg⟩
        · exact hh.inw_rmw r j i q hi' hq'
        · obtain ⟨heA, rfl, rfl⟩ := Occurrence.segment.inj he
          obtain ⟨r', j', rfl, rfl⟩ := footW_input_inv (hFW q' hqW) hreg
          have hx : Who.prod r' j' = .prod r j := Who.agent_inj heA
          cases hx
          have hp : PendP keep s r j := by
            change PendPC keep r j (s.pc (Who.prod r j).agent); rw [atPC]; trivial
          exact (hh.pendP_none r j hp q hq').elim
      prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hni.1 r j) h1) (old (hni.1 r j) h2)
      plast := fun r j z hz => by
        rcases hz with hz | hz
        · exact (hh.plast r j z (.inl (old (hni.2.1 r j) hz))).append [o]
        · rcases hz.split1 with hz' | ⟨rfl, R', W', he, hcnt⟩
          · exact (hh.plast r j z (.inr hz')).append [o]
          · obtain ⟨heA, rfl, rfl⟩ := Occurrence.segment.inj he
            obtain ⟨j', rfl, rfl⟩ := footW_counter_inv (hFW _ hcnt)
            have hx : Who.prod r j' = .prod r j := Who.agent_inj heA
            cases hx
            have hl : LastPC keep r j (s.pc (prodAgent r j)) := by
              change LastPC keep r j (s.pc (Who.prod r j).agent); rw [atPC]; trivial
            exact (hh.plast_pc r j hl).append [o]
      rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hni.2.1 r j) h1) (old (hni.2.1 r j) h2)
      pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP r j).mp hp) q (old (hni.1 r j) hq)
      pfired := fun r j hnp => by
        obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP r j).mpr hp))
        exact ⟨q, hq.append [o]⟩
      plast_pc := fun r j hl => ((hh.plast_pc r j (hLastPC r j hl)).append [o]).mono (by simp)
      pendP_noreset := fun r ⟨j0, hj0⟩ j k hk => by
        have hp0 : ∃ j', PendP keep s r j' := ⟨j0, (hPendP r j0).mp hj0⟩
        rcases hk.split1 with hk' | ⟨rfl, R', W', he, hcnt⟩
        · exact hh.pendP_noreset r hp0 j k hk'
        · obtain ⟨heA, rfl, rfl⟩ := Occurrence.segment.inj he
          obtain ⟨j', rfl, rfl⟩ := footW_counter_inv (hFW _ hcnt)
          have hx : Who.prod r j' = .prod r j := Who.agent_inj heA
          cases hx
          have hnl := hc.prodNoLast r j hp0
          change NotLastPC keep r j (s.pc (Who.prod r j).agent) at hnl
          rw [atPC] at hnl; exact hnl
      next_rdy := fun r j hn z hz => hh.next_rdy r j (hReadyNext r j hn) z (old (hni.2.1 r j) hz)
      clear_rdy := fun r hn => by
        rw [hmem_rdy r]
        exact hh.clear_rdy r (fun j z hz => hn j z (hz.append [o]))
      readyw_rdy := fun r pid w hw => by
        obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (hni.2.2.1 r pid) hw)
        exact ⟨j, z, hzw, hz.append [o]⟩
      inR_readyw := fun r pid k hk => by
        rcases hk.split1 with hk' | ⟨rfl, R', W', he, q', hqR, hreg⟩
        · obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k hk'
          exact ⟨w, hwk, hw.append [o]⟩
        · obtain ⟨heA, rfl, rfl⟩ := Occurrence.segment.inj he
          obtain ⟨r', rfl, hp⟩ := footR_input_inv (hFR q' hqR) hreg
          have hx : Who.ring r' 0 = .ring r pid := Who.agent_inj heA
          cases hx
          have hnp : ¬ RingPreReadyC r 0 (s.pc (ringAgent r 0)) := by
            change ¬ RingPreReadyC r 0 (s.pc (Who.ring r 0).agent)
            rcases hp with rfl | rfl <;> (rw [atPC]; exact id)
          obtain ⟨w, hw⟩ := hh.ring_readyw r 0 hnp
          exact ⟨w, hw.lt, hw.append [o]⟩
      ring_readyw := fun r pid hn => by
        obtain ⟨w, hw⟩ := hh.ring_readyw r pid (hPreReady r pid hn)
        exact ⟨w, hw.append [o]⟩
      symw_rmw0 := fun r pid i q hi hq => by
        have hq' := old (hni.2.2.2.1 r pid) hq
        rcases hi.split1 with hi' | ⟨rfl, R', W', he, q', hqW, hreg⟩
        · exact hh.symw_rmw0 r pid i q hi' hq'
        · obtain ⟨heA, rfl, rfl⟩ := Occurrence.segment.inj he
          obtain ⟨r', rfl, rfl⟩ := footW_symm_inv (hFW q' hqW) hreg
          have hx : Who.ring r' 0 = .ring r pid := Who.agent_inj heA
          cases hx
          have hp : PendR0 s r 0 := by
            change PendR0C r 0 (s.pc (Who.ring r 0).agent); rw [atPC]; rfl
          exact (hh.pendR0_none r 0 hp q hq').elim
      rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (hni.2.2.2.1 r pid) h1) (old (hni.2.2.2.1 r pid) h2)
      r0last := fun r pid z hz => (hh.r0last r pid z (old (hni.2.2.2.2.1 r pid) hz)).append [o]
      sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (hni.2.2.2.2.1 r pid) h1) (old (hni.2.2.2.2.1 r pid) h2)
      r1wait_sig0 := fun dst pid w hw => by
        obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w (old (hni.2.2.2.2.2 dst pid) hw)
        exact ⟨srcPid, z, hzw, hz.append [o]⟩
      symR_r1wait := fun dst pid k hk => by
        rcases hk.split1 with hk' | ⟨rfl, R', W', he, q', hqR, hreg⟩
        · obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k hk'
          exact ⟨w, hwk, hw.append [o]⟩
        · obtain ⟨heA, rfl, rfl⟩ := Occurrence.segment.inj he
          obtain ⟨r', rfl, rfl⟩ := footR_symm_inv (hFR q' hqR) hreg
          have hx : Who.ring r' 0 = .ring dst pid := Who.agent_inj heA
          cases hx
          have hnp : ¬ RingPreR1WaitC dst 0 (s.pc (ringAgent dst 0)) := by
            change ¬ RingPreR1WaitC dst 0 (s.pc (Who.ring dst 0).agent)
            rw [atPC]; simp [RingPreR1WaitC, isPreR1Wait]
          obtain ⟨w, hw⟩ := hh.ring_r1wait dst 0 hnp
          exact ⟨w, hw.lt, hw.append [o]⟩
      pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPendR0 r pid).mp hp) q (old (hni.2.2.2.1 r pid) hq)
      r0fired := fun r pid hnp => by
        obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPendR0 r pid).mpr hp))
        exact ⟨q, hq.append [o]⟩
      r0last_pc := fun r pid hl => ((hh.r0last_pc r pid (hR0Last r pid hl)).append [o]).mono (by simp)
      next_sig0 := fun r pid hn z hz => hh.next_sig0 r pid (hR0Last r pid hn) z (old (hni.2.2.2.2.1 r pid) hz)
      ring_r1wait := fun dst pid hn => by
        obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid (hPreR1W dst pid hn)
        exact ⟨w, hw.append [o]⟩
      clear_sig0 := fun dst hn => by
        rw [hmem_sig dst]
        exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (hz.append [o])) }

/-! ### Fire step preservation -/

private theorem issued_not_seg {a : Agent} {e : Emission} :
    (∀ r j, ¬ IsInW r j (.issued a e)) ∧
    (∀ r j, ¬ IsReset r j (.issued a e)) ∧
    (∀ r pid, ¬ IsRingInR r pid (.issued a e)) ∧
    (∀ r pid, ¬ IsSymW r pid (.issued a e)) ∧
    (∀ r pid, ¬ IsSymR r pid (.issued a e)) :=
  ⟨fun _ _ ⟨_, _, h, _⟩ => (by cases h), fun _ _ ⟨_, _, h, _⟩ => (by cases h),
   fun _ _ ⟨_, _, h, _⟩ => (by cases h), fun _ _ ⟨_, _, h, _⟩ => (by cases h),
   fun _ _ ⟨_, _, h, _⟩ => (by cases h)⟩

private theorem other_prod_fired {keep : Bool} {s : Config PC} {r j0 : Fin 2}
    (hp : PendP keep s r j0) (hcnt : countP keep s r = 1) :
    ∀ j, j ≠ j0 → ¬ PendP keep s r j := by
  intro j hj hpj
  fin_cases j0 <;> fin_cases j
  · exact hj rfl
  · change PendP keep s r 0 at hp; change PendP keep s r 1 at hpj
    rw [countP, if_pos hp, if_pos hpj] at hcnt; omega
  · change PendP keep s r 1 at hp; change PendP keep s r 0 at hpj
    rw [countP, if_pos hpj, if_pos hp] at hcnt; omega
  · exact hj rfl

private theorem other_ring_fired {s : Config PC} {r pid0 : Fin 2}
    (hp : PendR0 s r pid0) (hcnt : countR0 s r = 1) :
    ∀ pid, pid ≠ pid0 → ¬ PendR0 s r pid := by
  intro pid hpne hpp
  fin_cases pid0 <;> fin_cases pid
  · exact hpne rfl
  · change PendR0 s r 0 at hp; change PendR0 s r 1 at hpp
    rw [countR0, if_pos hp, if_pos hpp] at hcnt; omega
  · change PendR0 s r 1 at hp; change PendR0 s r 0 at hpp
    rw [countR0, if_pos hpp, if_pos hp] at hcnt; omega
  · exact hpne rfl

/-- Every compiled group of `RingConsumerSound.launch` is a singleton (`t = []`). -/
theorem grpOf_tail_nil {keep : Bool} {x : Who} {p : PC} {h : Emission} {t : List Emission}
    (hg : grpOf keep x p = some (h, t)) : t = [] := by
  cases x with
  | prod r j =>
    cases p with
    | ring _ => cases hg
    | prod sp =>
      have G := prod_groups keep r j
      cases sp with
      | start =>
        obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
        rw [hf] at hg; exact (Prod.mk.inj (Option.some.inj hg)).2.symm
      | rmw last =>
        cases last
        · change prodGroup keep r j (.rmw Bool.false) = _ at hg; rw [G.2.2.1] at hg; cases hg
        · change prodGroup keep r j (.rmw Bool.true) = _ at hg
          have hG := G.2.1; rw [hg] at hG
          simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hG
          exact hG.2.2
      | ready => change prodGroup keep r j .ready = _ at hg; rw [G.2.2.2.1] at hg; cases hg
      | stuck => change prodGroup keep r j .stuck = _ at hg; rw [G.2.2.2.2] at hg; cases hg
  | ring r pid =>
    cases p with
    | prod _ => cases hg
    | ring sr =>
      cases sr with
      | ready | r0Fence | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; exact hg.2.symm
      | r0Branch b =>
        cases b <;> (simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; exact hg.2.symm)
      | r0ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
        rw [hf] at hg; exact (Prod.mk.inj (Option.some.inj hg)).2.symm
      | r1ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep r pid
        rw [hf] at hg; exact (Prod.mk.inj (Option.some.inj hg)).2.symm
      | r1Branch b =>
        cases b
        · cases hg
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; exact hg.2.symm
      | done | stuck => cases hg

/-- Wait fire extracts the satisfied condition on a memory word. -/
private theorem fire_wait_word {P : Type} {l : Launch P} {s : Machine} {a : Agent} {q : Addr}
    {cmp : Cmp} {n : Nat} {m : Mode} {v : AccessValue} {mem : DistState}
    {pend : List Outstanding} {ret : Option MemCell}
    (hf : Fire l s ⟨a, .wait (.word q) cmp n m, v⟩ mem pend ret) :
    ∃ k, (s.mem.cell q).readAs .nat = some k ∧ cmp.holds k n := by
  cases hf with
  | wait _ _ _ _ _ v0 hread hholds =>
    simp [Machine.count?] at hread
    exact ⟨v0, hread, hholds⟩

theorem fireGroup_history {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {xs : List Emission} {vs : List (Option MemCell)} (g : FireGroup l a m xs final vs) :
    final.history = m.history ++ xs.map (Occurrence.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih =>
    rw [ih]; simp [List.append_assoc]

theorem hinv_step_fire {keep : Bool} {w : CellWrites} {s u : Config PC} {x : Who} {p : PC}
    {h : Emission} {t : List Emission} {final : Machine} {vs : List (Option MemCell)}
    (hh : HInv keep s) (hc : CInv keep s)
    (atPC : s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p)))
    (hgp : grpOf keep x p = some (h, t))
    (events : FireGroup (launch keep w) x.agent s.toMachine (h :: t) final vs)
    (hmem : u.mem = final.mem)
    (hhist : u.history = s.history ++ (h :: t).map (Occurrence.issued x.agent))
    (hpc : u.pc = Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs)))) :
    HInv keep u := by
  have ht : t = [] := grpOf_tail_nil hgp
  subst ht
  set o : Occurrence := .issued x.agent h
  have hhist1 : u.history = s.history ++ [o] := by simpa [o] using hhist
  have hns := issued_not_seg (a := x.agent) (e := h)
  have old : ∀ {i : Nat} {P : Occurrence → Prop}, ¬ P o → At u.history i P → At s.history i P := by
    intro i P hn a
    rw [hhist1] at a
    rcases a.split1 with a | ⟨-, hp⟩
    · exact a
    · exact (hn hp).elim
  have up : ∀ {i : Nat} {P : Occurrence → Prop}, At s.history i P → At u.history i P := fun a => by
    rw [hhist1]; exact a.append [o]
  have hocc : ∀ o' ∈ u.history, OccOk keep o' := fun o' ho' => by
    rw [hhist1] at ho'
    rcases List.mem_append.mp ho' with ho' | ho'
    · exact hh.occ o' ho'
    · simp only [List.mem_singleton] at ho'; subst ho'
      exact .inr ⟨x, p, h, [], h, rfl, hgp, by simp⟩
  have hcell_rdy : (∀ r : Fin 2, writeAddr h.event ≠ some (readyAddr r)) →
      ∀ r : Fin 2, u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) := fun hne r => by
    rw [hmem]; exact fireGroup_cell_ne events (by simpa using hne r)
  have hcell_sig : (∀ dst : Fin 2, writeAddr h.event ≠ some (symmSignalAddr dst dst)) →
      ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) := fun hne dst => by
    rw [hmem]; exact fireGroup_cell_ne events (by simpa using hne dst)
  cases x with
  | prod rx jx =>
    -- Producer fire: only `.prod .start` (counter RMW) or `.prod (.rmw true)` (ready store)
    have hPendR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
      rw [PendR0, hpc, Function.update_of_ne (by simp [ringAgent, Who.agent, prodAgent])]; rfl
    have hR0Last : ∀ r pid, R0LastC r pid (u.pc (ringAgent r pid)) ↔ R0LastC r pid (s.pc (ringAgent r pid)) := fun r pid => by
      rw [hpc, Function.update_of_ne (by simp [ringAgent, Who.agent, prodAgent])]
    have hPreRdy : ∀ r pid, RingPreReadyC r pid (u.pc (ringAgent r pid)) ↔ RingPreReadyC r pid (s.pc (ringAgent r pid)) := fun r pid => by
      rw [hpc, Function.update_of_ne (by simp [ringAgent, Who.agent, prodAgent])]
    have hPreR1W : ∀ dst pid, RingPreR1WaitC dst pid (u.pc (ringAgent dst pid)) ↔ RingPreR1WaitC dst pid (s.pc (ringAgent dst pid)) := fun dst pid => by
      rw [hpc, Function.update_of_ne (by simp [ringAgent, Who.agent, prodAgent])]
    have hring_no : (∀ r pid, ¬ IsReadyW r pid o) ∧ (∀ r pid, ¬ IsRsRmw0 r pid o) ∧
        (∀ r pid, ¬ IsSig0 r pid o) ∧ (∀ r pid, ¬ IsR1Wait r pid o) :=
      ⟨fun r pid e => (by simp [o, IsReadyW, Who.agent, prodAgent, ringAgent] at e),
       fun r pid ⟨_, e⟩ => (by simp [o, Who.agent, prodAgent, ringAgent] at e),
       fun r pid ⟨_, e⟩ => (by simp [o, Who.agent, prodAgent, ringAgent] at e),
       fun r pid e => (by simp [o, IsR1Wait, Who.agent, prodAgent, ringAgent] at e)⟩
    have hmem_sig : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
      hcell_sig fun dst hw => by
        rcases grp_writeAddr_cases hgp (by simp) hw with
          ⟨_, _, _, _, h1⟩ | ⟨_, _, _, _, h2⟩ | ⟨_, _, h3, _, _⟩ |
          ⟨_, _, h4, _, _⟩ | ⟨_, _, h5, _, _⟩ | ⟨_, _, h6, _, _⟩
        · simp [counterAddr, symmSignalAddr] at h1
        · simp [readyAddr, symmSignalAddr] at h2
        · cases h3
        · cases h4
        · cases h5
        · cases h6
    cases p with
    | ring _ => cases hgp
    | prod sp =>
      have G := prod_groups keep rx jx
      cases sp with
      | start =>
        -- Producer counter RMW
        obtain ⟨f, hf, hf0, hf1⟩ := prod_rmw_group keep rx jx
        rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
        have hPend_self : PendP keep s rx jx := by
          change PendPC keep rx jx (s.pc (Who.prod rx jx).agent); rw [atPC]; exact ⟨hf, rfl⟩
        have hcnt : s.mem.cell (A2AConsumerCounter.counterAddr rx) = .of .nat (countP keep s rx) :=
          hc.prodCnt rx ⟨jx, hPend_self⟩
        have hval : countP keep s rx = 0 ∨ countP keep s rx = 1 := by
          fin_cases jx
          · change PendP keep s rx 0 at hPend_self
            rw [countP, if_pos hPend_self]; split <;> simp
          · change PendP keep s rx 1 at hPend_self
            rw [countP, if_pos hPend_self]; split <;> simp
        obtain ⟨hvs, -, -⟩ := rmw_fire events
        have hnext_ok : (stagesOf keep (.prod rx jx)).cont (.prod .start) vs =
            .prod (.rmw (decide (countP keep s rx = 1))) := by
          rw [hvs, hcnt]
          rcases hval with h0 | h1
          · rw [h0]; simp [stagesOf, prodPC, localStages, prodCont, lastVal]
          · rw [h1]; simp [stagesOf, prodPC, localStages, prodCont, lastVal]
            intro h'; exact lastVal_ne h'
        have hno_rdy : ∀ r j, ¬ IsRdy keep r j o := by
          intro r j ⟨_, e⟩; simp [o, rmwEvent, readyEvent] at e
        have hmem_rdy : ∀ r : Fin 2, u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) :=
          hcell_rdy fun r hw => by simp [writeAddr, rmwEvent, A2AConsumerCounter.counterAddr, readyAddr] at hw
        have hPendP_upd : ∀ r j, PendP keep u r j ↔ PendP keep s r j ∧ ¬ (r = rx ∧ j = jx) := fun r j => by
          rw [PendP, hpc]
          by_cases he : (Who.prod r j).agent = (Who.prod rx jx).agent
          · have hx : Who.prod r j = .prod rx jx := Who.agent_inj he; cases hx
            rw [show prodAgent rx jx = (Who.prod rx jx).agent from rfl, Function.update_self, hnext_ok]
            rcases hval with h0 | h1
            · simp [PendPC]
            · simp [PendPC]
          · rw [show prodAgent r j = (Who.prod r j).agent from rfl, Function.update_of_ne he]
            have hne : ¬ (r = rx ∧ j = jx) := by rintro ⟨rfl, rfl⟩; exact he rfl
            simp [PendP, hne]; rfl
        refine
          { occ := hocc
            inw_rmw := fun r j i q hi hq => by
              have hi' := old (hns.1 r j) hi
              rw [hhist1] at hq
              rcases hq.split1 with hq' | ⟨rfl, _, he⟩
              · exact hh.inw_rmw r j i q hi' hq'
              · exact hi'.lt
            prmw_uniq := fun r j q q' h1 h2 => by
              rw [hhist1] at h1 h2
              rcases h1.split1 with h1' | ⟨rfl, _, he1⟩ <;> rcases h2.split1 with h2' | ⟨rfl, _, he2⟩
              · exact hh.prmw_uniq r j q q' h1' h2'
              · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) (Occurrence.issued.inj he2).1)
                exact (hh.pendP_none rx jx hPend_self q h1').elim
              · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) (Occurrence.issued.inj he1).1)
                exact (hh.pendP_none rx jx hPend_self q' h2').elim
              · rfl
            plast := fun r j z hz => by
              rw [hhist1]
              exact (hh.plast r j z (hz.imp (old (hno_rdy r j)) (old (hns.2.1 r j)))).append [o]
            rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hno_rdy r j) h1) (old (hno_rdy r j) h2)
            pendP_none := fun r j hp q hq => by
              obtain ⟨hps, hne⟩ := (hPendP_upd r j).mp hp
              rw [hhist1] at hq
              rcases hq.split1 with hq' | ⟨-, _, he⟩
              · exact hh.pendP_none r j hps q hq'
              · have hx : Who.prod rx jx = .prod r j := Who.agent_inj (Occurrence.issued.inj he).1
                cases hx; exact hne ⟨rfl, rfl⟩
            pfired := fun r j hnp => by
              by_cases he : r = rx ∧ j = jx
              · obtain ⟨rfl, rfl⟩ := he
                refine ⟨s.history.length, o, ?_, .update f, rfl⟩
                rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
              · have hnp' : ¬ PendP keep s r j := fun hp => hnp ((hPendP_upd r j).mpr ⟨hp, he⟩)
                obtain ⟨q, hq⟩ := hh.pfired r j hnp'
                exact ⟨q, up hq⟩
            plast_pc := fun r j hl => by
              rw [hpc] at hl
              by_cases he : prodAgent r j = (Who.prod rx jx).agent
              · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) he.symm)
                rw [show prodAgent rx jx = (Who.prod rx jx).agent from rfl, Function.update_self, hnext_ok] at hl
                have h1 : countP keep s rx = 1 := by
                  rcases hval with h0 | h1
                  · rw [h0] at hl; exact hl.elim
                  · exact h1
                refine ⟨s.history.length, by rw [hhist1]; simp, ⟨o, ?_, .update f, rfl⟩, fun j' hj' => ?_⟩
                · rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
                · have hnf : ¬ PendP keep s rx j' := other_prod_fired hPend_self h1 j' hj'
                  obtain ⟨q', hq'⟩ := hh.pfired rx j' hnf
                  refine ⟨q', hq'.lt, up hq', fun k h1k h2k j'' hk => ?_⟩
                  exact hh.pendP_noreset rx ⟨jx, hPend_self⟩ j'' k (old (hns.2.1 rx j'') hk)
              · rw [Function.update_of_ne he] at hl
                rw [hhist1]
                exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
            pendP_noreset := fun r ⟨j0, hj0⟩ j k hk =>
              hh.pendP_noreset r ⟨j0, ((hPendP_upd r j0).mp hj0).1⟩ j k (old (hns.2.1 r j) hk)
            next_rdy := fun r j hn z hz => by
              have hz' := old (hno_rdy r j) hz
              rw [hpc] at hn
              by_cases he : prodAgent r j = (Who.prod rx jx).agent
              · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) he.symm)
                obtain ⟨q, -, hq, -⟩ := hh.plast rx jx z (.inl hz')
                exact hh.pendP_none rx jx hPend_self q hq
              · rw [Function.update_of_ne he] at hn
                exact hh.next_rdy r j hn z hz'
            clear_rdy := fun r hn => by
              rw [hmem_rdy r]; exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
            readyw_rdy := fun r pid w hw => by
              obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (hring_no.1 r pid) hw)
              exact ⟨j, z, hzw, up hz⟩
            inR_readyw := fun r pid k hk => by
              obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk)
              exact ⟨w, hwk, up hw⟩
            ring_readyw := fun r pid hn => by
              obtain ⟨w, hw⟩ := hh.ring_readyw r pid (fun h => hn ((hPreRdy r pid).mpr h))
              exact ⟨w, up hw⟩
            symw_rmw0 := fun r pid i q hi hq => hh.symw_rmw0 r pid i q (old (hns.2.2.2.1 r pid) hi) (old (hring_no.2.1 r pid) hq)
            rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (hring_no.2.1 r pid) h1) (old (hring_no.2.1 r pid) h2)
            r0last := fun r pid z hz => by rw [hhist1]; exact (hh.r0last r pid z (old (hring_no.2.2.1 r pid) hz)).append [o]
            sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (hring_no.2.2.1 r pid) h1) (old (hring_no.2.2.1 r pid) h2)
            r1wait_sig0 := fun dst pid w hw => by
              obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w (old (hring_no.2.2.2 dst pid) hw)
              exact ⟨srcPid, z, hzw, up hz⟩
            symR_r1wait := fun dst pid k hk => by
              obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk)
              exact ⟨w, hwk, up hw⟩
            pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPendR0 r pid).mp hp) q (old (hring_no.2.1 r pid) hq)
            r0fired := fun r pid hnp => by
              obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPendR0 r pid).mpr hp))
              exact ⟨q, up hq⟩
            r0last_pc := fun r pid hl => by
              rw [hhist1]; exact ((hh.r0last_pc r pid ((hR0Last r pid).mp hl)).append [o]).mono (by simp)
            next_sig0 := fun r pid hn z hz => hh.next_sig0 r pid ((hR0Last r pid).mp hn) z (old (hring_no.2.2.1 r pid) hz)
            ring_r1wait := fun dst pid hn => by
              obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid (fun h => hn ((hPreR1W dst pid).mpr h))
              exact ⟨w, up hw⟩
            clear_sig0 := fun dst hn => by
              rw [hmem_sig dst]; exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
      | rmw last =>
        cases last
        · change prodGroup keep rx jx (.rmw Bool.false) = _ at hgp; rw [G.2.2.1] at hgp; cases hgp
        · -- Producer ready store (`IsRdy keep rx jx`)
          have hG := G.2.1
          change prodGroup keep rx jx (.rmw Bool.true) = _ at hgp
          rw [hgp] at hG; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hG
          obtain ⟨hact, hev, -⟩ := hG
          rcases h with ⟨ha', ev', v'⟩
          simp only at hact hev; subst hact hev
          have hIsRdy : IsRdy keep rx jx o := ⟨v', rfl⟩
          have hno_prmw : ∀ r j, ¬ IsPRmw r j o := by intro r j ⟨_, e⟩; simp [o, rmwEvent] at e
          have hLast_self : LastPC keep rx jx (s.pc (prodAgent rx jx)) := by
            change LastPC keep rx jx (s.pc (Who.prod rx jx).agent); rw [atPC]; exact ⟨hgp, rfl⟩
          have hRN_self : ReadyNextC keep rx jx (s.pc (prodAgent rx jx)) := by
            change ReadyNextC keep rx jx (s.pc (Who.prod rx jx).agent); rw [atPC]; exact ⟨hgp, rfl⟩
          have hnext_ok : (stagesOf keep (.prod rx jx)).cont (.prod (.rmw Bool.true)) vs = .prod .ready := rfl
          have hPendP_same : ∀ r j, PendP keep u r j ↔ PendP keep s r j := fun r j => by
            rw [PendP, hpc]
            by_cases he : prodAgent r j = (Who.prod rx jx).agent
            · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) he.symm)
              rw [show prodAgent rx jx = (Who.prod rx jx).agent from rfl, Function.update_self, hnext_ok]
              rw [PendP, show prodAgent rx jx = (Who.prod rx jx).agent from rfl, atPC]
              simp only [PendPC, false_iff]
              rintro ⟨h1, -⟩; exact prodGroup_stage_ne keep rx jx h1 hgp
            · rw [Function.update_of_ne he]; rfl
          have hmem_rdy_ne : ∀ r : Fin 2, r ≠ rx → u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) := fun r hr => by
            rw [hmem]
            exact fireGroup_cell_ne events fun e he hw => by
              simp only [List.mem_singleton] at he; subst he
              simp [writeAddr, readyAddr] at hw; exact hr (Fin.ext hw.symm)
          refine
            { occ := hocc
              inw_rmw := fun r j i q hi hq => hh.inw_rmw r j i q (old (hns.1 r j) hi) (old (hno_prmw r j) hq)
              prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hno_prmw r j) h1) (old (hno_prmw r j) h2)
              plast := fun r j z hz => by
                rw [hhist1]
                rcases hz with hz | hz
                · rw [hhist1] at hz
                  rcases hz.split1 with hz' | ⟨rfl, _, he⟩
                  · exact (hh.plast r j z (.inl hz')).append [o]
                  · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) (Occurrence.issued.inj he).1)
                    exact (hh.plast_pc rx jx hLast_self).append [o]
                · exact (hh.plast r j z (.inr (old (hns.2.1 r j) hz))).append [o]
              rdy_uniq := fun r j z z' h1 h2 => by
                rw [hhist1] at h1 h2
                rcases h1.split1 with h1' | ⟨rfl, _, he1⟩ <;> rcases h2.split1 with h2' | ⟨rfl, _, he2⟩
                · exact hh.rdy_uniq r j z z' h1' h2'
                · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) (Occurrence.issued.inj he2).1)
                  exact (hh.next_rdy rx jx hRN_self z h1').elim
                · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) (Occurrence.issued.inj he1).1)
                  exact (hh.next_rdy rx jx hRN_self z' h2').elim
                · rfl
              pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP_same r j).mp hp) q (old (hno_prmw r j) hq)
              pfired := fun r j hnp => by
                obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP_same r j).mpr hp))
                exact ⟨q, up hq⟩
              plast_pc := fun r j hl => by
                rw [hpc] at hl; rw [hhist1]
                by_cases he : prodAgent r j = (Who.prod rx jx).agent
                · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) he.symm)
                  exact ((hh.plast_pc rx jx hLast_self).append [o]).mono (by simp)
                · rw [Function.update_of_ne he] at hl
                  exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
              pendP_noreset := fun r ⟨j0, hj0⟩ j k hk =>
                hh.pendP_noreset r ⟨j0, (hPendP_same r j0).mp hj0⟩ j k (old (hns.2.1 r j) hk)
              next_rdy := fun r j hn z hz => by
                rw [hpc] at hn
                by_cases he : prodAgent r j = (Who.prod rx jx).agent
                · obtain ⟨rfl, rfl⟩ := Who.prod.inj (Who.agent_inj (w := .prod rx jx) (w' := .prod r j) he.symm)
                  rw [show prodAgent rx jx = (Who.prod rx jx).agent from rfl, Function.update_self, hnext_ok] at hn
                  exact hn.elim
                · rw [Function.update_of_ne he] at hn
                  rw [hhist1] at hz
                  rcases hz.split1 with hz' | ⟨-, _, he'⟩
                  · exact hh.next_rdy r j hn z hz'
                  · exact he (Occurrence.issued.inj he').1.symm
              clear_rdy := fun r hn => by
                by_cases hr : r = rx
                · subst hr
                  exfalso
                  refine hn jx s.history.length ⟨o, ?_, hIsRdy⟩
                  rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
                · rw [hmem_rdy_ne r hr]
                  exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
              readyw_rdy := fun r pid w hw => by
                obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (hring_no.1 r pid) hw)
                exact ⟨j, z, hzw, up hz⟩
              inR_readyw := fun r pid k hk => by
                obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk)
                exact ⟨w, hwk, up hw⟩
              ring_readyw := fun r pid hn => by
                obtain ⟨w, hw⟩ := hh.ring_readyw r pid (fun h => hn ((hPreRdy r pid).mpr h))
                exact ⟨w, up hw⟩
              symw_rmw0 := fun r pid i q hi hq => hh.symw_rmw0 r pid i q (old (hns.2.2.2.1 r pid) hi) (old (hring_no.2.1 r pid) hq)
              rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (hring_no.2.1 r pid) h1) (old (hring_no.2.1 r pid) h2)
              r0last := fun r pid z hz => by rw [hhist1]; exact (hh.r0last r pid z (old (hring_no.2.2.1 r pid) hz)).append [o]
              sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (hring_no.2.2.1 r pid) h1) (old (hring_no.2.2.1 r pid) h2)
              r1wait_sig0 := fun dst pid w hw => by
                obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w (old (hring_no.2.2.2 dst pid) hw)
                exact ⟨srcPid, z, hzw, up hz⟩
              symR_r1wait := fun dst pid k hk => by
                obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk)
                exact ⟨w, hwk, up hw⟩
              pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPendR0 r pid).mp hp) q (old (hring_no.2.1 r pid) hq)
              r0fired := fun r pid hnp => by
                obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPendR0 r pid).mpr hp))
                exact ⟨q, up hq⟩
              r0last_pc := fun r pid hl => by
                rw [hhist1]; exact ((hh.r0last_pc r pid ((hR0Last r pid).mp hl)).append [o]).mono (by simp)
              next_sig0 := fun r pid hn z hz => hh.next_sig0 r pid ((hR0Last r pid).mp hn) z (old (hring_no.2.2.1 r pid) hz)
              ring_r1wait := fun dst pid hn => by
                obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid (fun h => hn ((hPreR1W dst pid).mpr h))
                exact ⟨w, up hw⟩
              clear_sig0 := fun dst hn => by
                rw [hmem_sig dst]; exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
      | ready => change prodGroup keep rx jx .ready = _ at hgp; rw [G.2.2.2.1] at hgp; cases hgp
      | stuck => change prodGroup keep rx jx .stuck = _ at hgp; rw [G.2.2.2.2] at hgp; cases hgp
  | ring rx pidx =>
    -- Ring consumer fire: producers are untouched!
    have hprod_pc : ∀ r j, u.pc (prodAgent r j) = s.pc (prodAgent r j) := fun r j => by
      rw [hpc, Function.update_of_ne (by simp [prodAgent, Who.agent, ringAgent])]
    have hPendP : ∀ r j, PendP keep u r j ↔ PendP keep s r j := fun r j => by
      simp only [PendP, hprod_pc]
    have hprod_no : (∀ r j, ¬ IsPRmw r j o) ∧ (∀ r j, ¬ IsRdy keep r j o) :=
      ⟨fun r j ⟨_, e⟩ => (by simp [o, Who.agent, prodAgent, ringAgent] at e),
       fun r j ⟨_, e⟩ => (by simp [o, Who.agent, prodAgent, ringAgent] at e)⟩
    have hmem_rdy : ∀ r : Fin 2, u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) :=
      hcell_rdy fun r hw => by
        rcases grp_writeAddr_cases hgp (by simp) hw with
          ⟨_, _, h1, _, _⟩ | ⟨_, _, h2, _, _⟩ | ⟨_, _, _, _, h3⟩ |
          ⟨_, _, _, _, h4⟩ | ⟨_, _, _, _, h5⟩ | ⟨_, _, _, _, h6⟩
        · cases h1
        · cases h2
        · simp [rsCounterAddr, readyAddr] at h3
        · simp [symmSignalAddr, readyAddr] at h4
        · simp [rsCounterAddr, readyAddr] at h5
        · simp [symmSignalAddr, readyAddr] at h6
    cases p with
    | prod _ => cases hgp
    | ring sr =>
      -- Helper for all ring stages that do NOT touch any tracked ring history/memory invariant
      -- (`.r0Branch false`, `.r1PhaseArr`, `.r1PhaseWait`, `.r1ComputePub`, `.r1Branch true`)
      have plain_ring :
          (∀ r pid, ¬ IsReadyW r pid o) →
          (∀ r pid, ¬ IsRsRmw0 r pid o) →
          (∀ r pid, ¬ IsSig0 r pid o) →
          (∀ r pid, ¬ IsR1Wait r pid o) →
          (∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst)) →
          (∀ r pid, PendR0 u r pid ↔ PendR0 s r pid) →
          (∀ r pid, R0LastC r pid (u.pc (ringAgent r pid)) → R0LastC r pid (s.pc (ringAgent r pid))) →
          (∀ r pid, ¬ RingPreReadyC r pid (u.pc (ringAgent r pid)) → ¬ RingPreReadyC r pid (s.pc (ringAgent r pid))) →
          (∀ dst pid, ¬ RingPreR1WaitC dst pid (u.pc (ringAgent dst pid)) → ¬ RingPreR1WaitC dst pid (s.pc (ringAgent dst pid))) →
          HInv keep u := by
        intro nRW nR0 nS0 nR1W hms hPR0 hRL hPR hPR1W
        refine
          { occ := hocc
            inw_rmw := fun r j i q hi hq => hh.inw_rmw r j i q (old (hns.1 r j) hi) (old (hprod_no.1 r j) hq)
            prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hprod_no.1 r j) h1) (old (hprod_no.1 r j) h2)
            plast := fun r j z hz => by rw [hhist1]; exact (hh.plast r j z (hz.imp (old (hprod_no.2 r j)) (old (hns.2.1 r j)))).append [o]
            rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hprod_no.2 r j) h1) (old (hprod_no.2 r j) h2)
            pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP r j).mp hp) q (old (hprod_no.1 r j) hq)
            pfired := fun r j hnp => by obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP r j).mpr hp)); exact ⟨q, up hq⟩
            plast_pc := fun r j hl => by rw [hprod_pc] at hl; rw [hhist1]; exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
            pendP_noreset := fun r ⟨j0, hj0⟩ j k hk => hh.pendP_noreset r ⟨j0, (hPendP r j0).mp hj0⟩ j k (old (hns.2.1 r j) hk)
            next_rdy := fun r j hn z hz => by rw [hprod_pc] at hn; exact hh.next_rdy r j hn z (old (hprod_no.2 r j) hz)
            clear_rdy := fun r hn => by rw [hmem_rdy r]; exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
            readyw_rdy := fun r pid w hw => by obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (nRW r pid) hw); exact ⟨j, z, hzw, up hz⟩
            inR_readyw := fun r pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk); exact ⟨w, hwk, up hw⟩
            ring_readyw := fun r pid hn => by obtain ⟨w, hw⟩ := hh.ring_readyw r pid (hPR r pid hn); exact ⟨w, up hw⟩
            symw_rmw0 := fun r pid i q hi hq => hh.symw_rmw0 r pid i q (old (hns.2.2.2.1 r pid) hi) (old (nR0 r pid) hq)
            rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (nR0 r pid) h1) (old (nR0 r pid) h2)
            r0last := fun r pid z hz => by rw [hhist1]; exact (hh.r0last r pid z (old (nS0 r pid) hz)).append [o]
            sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (nS0 r pid) h1) (old (nS0 r pid) h2)
            r1wait_sig0 := fun dst pid w hw => by obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w (old (nR1W dst pid) hw); exact ⟨srcPid, z, hzw, up hz⟩
            symR_r1wait := fun dst pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk); exact ⟨w, hwk, up hw⟩
            pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPR0 r pid).mp hp) q (old (nR0 r pid) hq)
            r0fired := fun r pid hnp => by obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPR0 r pid).mpr hp)); exact ⟨q, up hq⟩
            r0last_pc := fun r pid hl => by rw [hhist1]; exact ((hh.r0last_pc r pid (hRL r pid hl)).append [o]).mono (by simp)
            next_sig0 := fun r pid hn z hz => hh.next_sig0 r pid (hRL r pid hn) z (old (nS0 r pid) hz)
            ring_r1wait := fun dst pid hn => by obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid (hPR1W dst pid hn); exact ⟨w, up hw⟩
            clear_sig0 := fun dst hn => by rw [hms dst]; exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
      cases sr with
      | ready =>
        -- Ring ready wait fires (`IsReadyW rx pidx`)
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        obtain ⟨k0, hread, hholds⟩ := by
          cases events with | cons _ _ _ f _ => exact fire_wait_word f
        simp only [Cmp.holds] at hholds; subst hholds
        have hex_rdy : ∃ j z, At s.history z (IsRdy keep rx j) := by
          by_contra hall
          push Not at hall
          exact hh.clear_rdy rx hall hread
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .ready) vs = .ring .r0ComputePub := rfl
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw => by simp [writeAddr] at hw
        have hPR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
          rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            simp only [PendR0C, isPreR0, true_iff]; exact ⟨.ready, rfl, rfl, rfl⟩
          · rw [Function.update_of_ne he]; rfl
        have hRL : ∀ r pid, R0LastC r pid (u.pc (ringAgent r pid)) → R0LastC r pid (s.pc (ringAgent r pid)) := fun r pid hl => by
          rw [hpc] at hl
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl
            exact hl.elim
          · rw [Function.update_of_ne he] at hl; exact hl
        have hPR1W : ∀ dst pid, ¬ RingPreR1WaitC dst pid (u.pc (ringAgent dst pid)) →
            ¬ RingPreR1WaitC dst pid (s.pc (ringAgent dst pid)) := fun dst pid hn hpre => by
          apply hn; rw [hpc]
          by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]; rfl
          · rw [Function.update_of_ne he]; exact hpre
        have nR0 : ∀ r pid, ¬ IsRsRmw0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, rsRmwEvent] at e
        have nS0 : ∀ r pid, ¬ IsSig0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, sig0Event] at e
        have nR1W : ∀ r pid, ¬ IsR1Wait r pid o := fun r pid e => by
          simp [o, IsR1Wait, r1WaitEvent, symmSignalAddr] at e
        refine
          { occ := hocc
            inw_rmw := fun r j i q hi hq => hh.inw_rmw r j i q (old (hns.1 r j) hi) (old (hprod_no.1 r j) hq)
            prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hprod_no.1 r j) h1) (old (hprod_no.1 r j) h2)
            plast := fun r j z hz => by rw [hhist1]; exact (hh.plast r j z (hz.imp (old (hprod_no.2 r j)) (old (hns.2.1 r j)))).append [o]
            rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hprod_no.2 r j) h1) (old (hprod_no.2 r j) h2)
            pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP r j).mp hp) q (old (hprod_no.1 r j) hq)
            pfired := fun r j hnp => by obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP r j).mpr hp)); exact ⟨q, up hq⟩
            plast_pc := fun r j hl => by rw [hprod_pc] at hl; rw [hhist1]; exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
            pendP_noreset := fun r ⟨j0, hj0⟩ j k hk => hh.pendP_noreset r ⟨j0, (hPendP r j0).mp hj0⟩ j k (old (hns.2.1 r j) hk)
            next_rdy := fun r j hn z hz => by rw [hprod_pc] at hn; exact hh.next_rdy r j hn z (old (hprod_no.2 r j) hz)
            clear_rdy := fun r hn => by rw [hmem_rdy r]; exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
            readyw_rdy := fun r pid w hw => by
              rw [hhist1] at hw
              rcases hw.split1 with hw' | ⟨rfl, he⟩
              · obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w hw'
                exact ⟨j, z, hzw, up hz⟩
              · have hx : Who.ring rx pidx = .ring r pid := Who.agent_inj (Occurrence.issued.inj he).1
                cases hx
                obtain ⟨j, z, hz⟩ := hex_rdy
                exact ⟨j, z, hz.lt, up hz⟩
            inR_readyw := fun r pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk); exact ⟨w, hwk, up hw⟩
            ring_readyw := fun r pid hn => by
              by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
                refine ⟨s.history.length, o, ?_, rfl⟩
                rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
              · rw [hpc, Function.update_of_ne he] at hn
                obtain ⟨w, hw⟩ := hh.ring_readyw r pid hn
                exact ⟨w, up hw⟩
            symw_rmw0 := fun r pid i q hi hq => hh.symw_rmw0 r pid i q (old (hns.2.2.2.1 r pid) hi) (old (nR0 r pid) hq)
            rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (nR0 r pid) h1) (old (nR0 r pid) h2)
            r0last := fun r pid z hz => by rw [hhist1]; exact (hh.r0last r pid z (old (nS0 r pid) hz)).append [o]
            sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (nS0 r pid) h1) (old (nS0 r pid) h2)
            r1wait_sig0 := fun dst pid w hw => by obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w (old (nR1W dst pid) hw); exact ⟨srcPid, z, hzw, up hz⟩
            symR_r1wait := fun dst pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk); exact ⟨w, hwk, up hw⟩
            pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPR0 r pid).mp hp) q (old (nR0 r pid) hq)
            r0fired := fun r pid hnp => by obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPR0 r pid).mpr hp)); exact ⟨q, up hq⟩
            r0last_pc := fun r pid hl => by rw [hhist1]; exact ((hh.r0last_pc r pid (hRL r pid hl)).append [o]).mono (by simp)
            next_sig0 := fun r pid hn z hz => hh.next_sig0 r pid (hRL r pid hn) z (old (nS0 r pid) hz)
            ring_r1wait := fun dst pid hn => by obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid (hPR1W dst pid hn); exact ⟨w, up hw⟩
            clear_sig0 := fun dst hn => by rw [hms dst]; exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
      | r0ComputePub =>
        -- Ring round-0 `rs_counter` RMW (`IsRsRmw0 rx pidx`)
        obtain ⟨f, hf, hf0, hf1⟩ := ring_rmw0_group keep rx pidx
        rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
        have hPend_self : PendR0 s rx pidx := by
          change PendR0C rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]
          exact ⟨.r0ComputePub, rfl, hf, rfl⟩
        have hcnt : s.mem.cell (rsCounterAddr rx (peerOf rx)) = .of .nat (countR0 s rx) := hc.rsCnt0 rx
        have hval : countR0 s rx = 0 ∨ countR0 s rx = 1 := by
          fin_cases pidx
          · change PendR0 s rx 0 at hPend_self
            rw [countR0, if_pos hPend_self]; split <;> simp
          · change PendR0 s rx 1 at hPend_self
            rw [countR0, if_pos hPend_self]; split <;> simp
        obtain ⟨hvs, -, -⟩ := rmw_fire events
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r0ComputePub) vs =
            .ring (if countR0 s rx = 1 then .r0Fence else .r0Branch Bool.false) := by
          rw [hvs, hcnt]
          rcases hval with h0 | h1
          · rw [h0]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
          · rw [h1]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
            intro h'; exact lastVal_ne h'
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw => by simp [writeAddr, rsRmwEvent, rsCounterAddr, symmSignalAddr] at hw
        have hPR0_upd : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid ∧ ¬ (r = rx ∧ pid = pidx) := fun r pid => by
          rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            split <;> simp [PendR0C, isPreR0]
          · rw [Function.update_of_ne he]
            have hne : ¬ (r = rx ∧ pid = pidx) := by rintro ⟨rfl, rfl⟩; exact he rfl
            simp [PendR0, hne]
        have hPR : ∀ r pid, ¬ RingPreReadyC r pid (u.pc (ringAgent r pid)) →
            ¬ RingPreReadyC r pid (s.pc (ringAgent r pid)) := fun r pid hn hpre => by
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre
            change ringGroup rx pidx .r0ComputePub = _ at hf
            rcases ringGroup_stage_inj rx pidx hpre.1 hf hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
        have hPR1W : ∀ dst pid, ¬ RingPreR1WaitC dst pid (u.pc (ringAgent dst pid)) →
            ¬ RingPreR1WaitC dst pid (s.pc (ringAgent dst pid)) := fun dst pid hn hpre => by
          apply hn; rw [hpc]
          by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            split <;> rfl
          · rw [Function.update_of_ne he]; exact hpre
        have nRW : ∀ r pid, ¬ IsReadyW r pid o := fun r pid e => by simp [o, IsReadyW, rsRmwEvent, readyWaitEvent] at e
        have nS0 : ∀ r pid, ¬ IsSig0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, rsRmwEvent, sig0Event] at e
        have nR1W : ∀ r pid, ¬ IsR1Wait r pid o := fun r pid e => by simp [o, IsR1Wait, rsRmwEvent, r1WaitEvent] at e
        refine
          { occ := hocc
            inw_rmw := fun r j i q hi hq => hh.inw_rmw r j i q (old (hns.1 r j) hi) (old (hprod_no.1 r j) hq)
            prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hprod_no.1 r j) h1) (old (hprod_no.1 r j) h2)
            plast := fun r j z hz => by rw [hhist1]; exact (hh.plast r j z (hz.imp (old (hprod_no.2 r j)) (old (hns.2.1 r j)))).append [o]
            rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hprod_no.2 r j) h1) (old (hprod_no.2 r j) h2)
            pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP r j).mp hp) q (old (hprod_no.1 r j) hq)
            pfired := fun r j hnp => by obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP r j).mpr hp)); exact ⟨q, up hq⟩
            plast_pc := fun r j hl => by rw [hprod_pc] at hl; rw [hhist1]; exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
            pendP_noreset := fun r ⟨j0, hj0⟩ j k hk => hh.pendP_noreset r ⟨j0, (hPendP r j0).mp hj0⟩ j k (old (hns.2.1 r j) hk)
            next_rdy := fun r j hn z hz => by rw [hprod_pc] at hn; exact hh.next_rdy r j hn z (old (hprod_no.2 r j) hz)
            clear_rdy := fun r hn => by rw [hmem_rdy r]; exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
            readyw_rdy := fun r pid w hw => by obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (nRW r pid) hw); exact ⟨j, z, hzw, up hz⟩
            inR_readyw := fun r pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk); exact ⟨w, hwk, up hw⟩
            ring_readyw := fun r pid hn => by obtain ⟨w, hw⟩ := hh.ring_readyw r pid (hPR r pid hn); exact ⟨w, up hw⟩
            symw_rmw0 := fun r pid i q hi hq => by
              have hi' := old (hns.2.2.2.1 r pid) hi
              rw [hhist1] at hq
              rcases hq.split1 with hq' | ⟨rfl, _, _⟩
              · exact hh.symw_rmw0 r pid i q hi' hq'
              · exact hi'.lt
            rmw0_uniq := fun r pid q q' h1 h2 => by
              rw [hhist1] at h1 h2
              rcases h1.split1 with h1' | ⟨rfl, _, he1⟩ <;> rcases h2.split1 with h2' | ⟨rfl, _, he2⟩
              · exact hh.rmw0_uniq r pid q q' h1' h2'
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) (Occurrence.issued.inj he2).1)
                exact (hh.pendR0_none rx pidx hPend_self q h1').elim
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) (Occurrence.issued.inj he1).1)
                exact (hh.pendR0_none rx pidx hPend_self q' h2').elim
              · rfl
            r0last := fun r pid z hz => by rw [hhist1]; exact (hh.r0last r pid z (old (nS0 r pid) hz)).append [o]
            sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (nS0 r pid) h1) (old (nS0 r pid) h2)
            r1wait_sig0 := fun dst pid w hw => by obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w (old (nR1W dst pid) hw); exact ⟨srcPid, z, hzw, up hz⟩
            symR_r1wait := fun dst pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk); exact ⟨w, hwk, up hw⟩
            pendR0_none := fun r pid hp q hq => by
              obtain ⟨hps, hne⟩ := (hPR0_upd r pid).mp hp
              rw [hhist1] at hq
              rcases hq.split1 with hq' | ⟨-, _, he⟩
              · exact hh.pendR0_none r pid hps q hq'
              · have hx : Who.ring rx pidx = .ring r pid := Who.agent_inj (Occurrence.issued.inj he).1
                cases hx; exact hne ⟨rfl, rfl⟩
            r0fired := fun r pid hnp => by
              by_cases he : r = rx ∧ pid = pidx
              · obtain ⟨rfl, rfl⟩ := he
                refine ⟨s.history.length, o, ?_, .update f, rfl⟩
                rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
              · have hnp' : ¬ PendR0 s r pid := fun hp => hnp ((hPR0_upd r pid).mpr ⟨hp, he⟩)
                obtain ⟨q, hq⟩ := hh.r0fired r pid hnp'
                exact ⟨q, up hq⟩
            r0last_pc := fun r pid hl => by
              rw [hpc] at hl
              by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
                rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl
                have h1 : countR0 s rx = 1 := by
                  rcases hval with h0 | h1
                  · rw [h0] at hl; exact hl.elim
                  · exact h1
                refine ⟨s.history.length, by rw [hhist1]; simp, ⟨o, ?_, .update f, rfl⟩, fun pid' hpne => ?_⟩
                · rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
                · obtain ⟨q', hq'⟩ := hh.r0fired rx pid' (other_ring_fired hPend_self h1 pid' hpne)
                  exact ⟨q', hq'.lt, up hq'⟩
              · rw [Function.update_of_ne he] at hl
                rw [hhist1]
                exact ((hh.r0last_pc r pid hl).append [o]).mono (by simp)
            next_sig0 := fun r pid hn z hz => by
              have hz' := old (nS0 r pid) hz
              rw [hpc] at hn
              by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
                obtain ⟨q, -, hq, -⟩ := hh.r0last rx pidx z hz'
                exact hh.pendR0_none rx pidx hPend_self q hq
              · rw [Function.update_of_ne he] at hn
                exact hh.next_sig0 r pid hn z hz'
            ring_r1wait := fun dst pid hn => by obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid (hPR1W dst pid hn); exact ⟨w, up hw⟩
            clear_sig0 := fun dst hn => by rw [hms dst]; exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
      | r0Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r0Fence) vs = .ring (.r0Branch Bool.true) := rfl
        refine plain_ring (fun _ _ e => by simp [o, IsReadyW, readyWaitEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, rsRmwEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, sig0Event] at e)
          (fun _ _ e => by simp [o, IsR1Wait, r1WaitEvent] at e)
          (hcell_sig fun _ hw => by simp [writeAddr] at hw) ?_ ?_ ?_ ?_
        · intro r pid; rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
            rintro ⟨s', hs', hg', hk'⟩
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r0Fence = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
          · rw [Function.update_of_ne he]; rfl
        · intro r pid hl; rw [hpc] at hl
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change R0LastC rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]
            exact .inl ⟨rfl, rfl⟩
          · rw [Function.update_of_ne he] at hl; exact hl
        · intro r pid hn hpre
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre
            rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx .r0Fence = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
        · intro dst pid hn hpre
          apply hn; rw [hpc]
          by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]; rfl
          · rw [Function.update_of_ne he]; exact hpre
      | r0Branch b =>
        cases b
        · -- `.r0Branch false`: non-last-arriver skips `signal_op` and fires `r1WaitEvent rx` (`IsR1Wait rx pidx`)
          simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          obtain ⟨k0, hread, hholds⟩ := by
            cases events with | cons _ _ _ f _ => exact fire_wait_word f
          simp only [Cmp.holds] at hholds; subst hholds
          have hex_sig : ∃ srcPid z, At s.history z (IsSig0 (peerFin rx) srcPid) := by
            by_contra hall
            push Not at hall
            exact hh.clear_sig0 rx hall hread
          have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring (.r0Branch Bool.false)) vs = .ring .r1PhaseArr := rfl
          have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
            hcell_sig fun dst hw => by simp [writeAddr] at hw
          have hPR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
            rw [PendR0, hpc]
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
              rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
              simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
              rintro ⟨s', hs', hg', hk'⟩
              rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx (.r0Branch Bool.false) = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · rw [Function.update_of_ne he]; rfl
          have hRL : ∀ r pid, R0LastC r pid (u.pc (ringAgent r pid)) → R0LastC r pid (s.pc (ringAgent r pid)) := fun r pid hl => by
            rw [hpc] at hl
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl
              exact hl.elim
            · rw [Function.update_of_ne he] at hl; exact hl
          have hPR : ∀ r pid, ¬ RingPreReadyC r pid (u.pc (ringAgent r pid)) →
              ¬ RingPreReadyC r pid (s.pc (ringAgent r pid)) := fun r pid hn hpre => by
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
              rw [atPC] at hpre
              rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx (.r0Branch Bool.false) = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
            · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
          have nRW : ∀ r pid, ¬ IsReadyW r pid o := fun r pid e => by
            simp [o, IsReadyW, readyWaitEvent, readyAddr] at e
          have nR0 : ∀ r pid, ¬ IsRsRmw0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, rsRmwEvent] at e
          have nS0 : ∀ r pid, ¬ IsSig0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, sig0Event] at e
          refine
            { occ := hocc
              inw_rmw := fun r j i q hi hq => hh.inw_rmw r j i q (old (hns.1 r j) hi) (old (hprod_no.1 r j) hq)
              prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hprod_no.1 r j) h1) (old (hprod_no.1 r j) h2)
              plast := fun r j z hz => by rw [hhist1]; exact (hh.plast r j z (hz.imp (old (hprod_no.2 r j)) (old (hns.2.1 r j)))).append [o]
              rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hprod_no.2 r j) h1) (old (hprod_no.2 r j) h2)
              pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP r j).mp hp) q (old (hprod_no.1 r j) hq)
              pfired := fun r j hnp => by obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP r j).mpr hp)); exact ⟨q, up hq⟩
              plast_pc := fun r j hl => by rw [hprod_pc] at hl; rw [hhist1]; exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
              pendP_noreset := fun r ⟨j0, hj0⟩ j k hk => hh.pendP_noreset r ⟨j0, (hPendP r j0).mp hj0⟩ j k (old (hns.2.1 r j) hk)
              next_rdy := fun r j hn z hz => by rw [hprod_pc] at hn; exact hh.next_rdy r j hn z (old (hprod_no.2 r j) hz)
              clear_rdy := fun r hn => by rw [hmem_rdy r]; exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
              readyw_rdy := fun r pid w hw => by obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (nRW r pid) hw); exact ⟨j, z, hzw, up hz⟩
              inR_readyw := fun r pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk); exact ⟨w, hwk, up hw⟩
              ring_readyw := fun r pid hn => by obtain ⟨w, hw⟩ := hh.ring_readyw r pid (hPR r pid hn); exact ⟨w, up hw⟩
              symw_rmw0 := fun r pid i q hi hq => hh.symw_rmw0 r pid i q (old (hns.2.2.2.1 r pid) hi) (old (nR0 r pid) hq)
              rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (nR0 r pid) h1) (old (nR0 r pid) h2)
              r0last := fun r pid z hz => by rw [hhist1]; exact (hh.r0last r pid z (old (nS0 r pid) hz)).append [o]
              sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (nS0 r pid) h1) (old (nS0 r pid) h2)
              r1wait_sig0 := fun dst pid w hw => by
                rw [hhist1] at hw
                rcases hw.split1 with hw' | ⟨rfl, he⟩
                · obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w hw'
                  exact ⟨srcPid, z, hzw, up hz⟩
                · have hx : Who.ring rx pidx = .ring dst pid := Who.agent_inj (Occurrence.issued.inj he).1
                  cases hx
                  obtain ⟨srcPid, z, hz⟩ := hex_sig
                  exact ⟨srcPid, z, hz.lt, up hz⟩
              symR_r1wait := fun dst pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk); exact ⟨w, hwk, up hw⟩
              pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPR0 r pid).mp hp) q (old (nR0 r pid) hq)
              r0fired := fun r pid hnp => by obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPR0 r pid).mpr hp)); exact ⟨q, up hq⟩
              r0last_pc := fun r pid hl => by rw [hhist1]; exact ((hh.r0last_pc r pid (hRL r pid hl)).append [o]).mono (by simp)
              next_sig0 := fun r pid hn z hz => hh.next_sig0 r pid (hRL r pid hn) z (old (nS0 r pid) hz)
              ring_r1wait := fun dst pid hn => by
                by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
                · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
                  refine ⟨s.history.length, o, ?_, rfl⟩
                  rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
                · rw [hpc, Function.update_of_ne he] at hn
                  obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid hn
                  exact ⟨w, up hw⟩
              clear_sig0 := fun dst hn => by rw [hms dst]; exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
        · -- `.r0Branch true`: round-0 `signal_op` (`IsSig0 rx pidx`)
          simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          have hIsSig0 : IsSig0 rx pidx o := ⟨.noValue, rfl⟩
          have hLast_self : R0LastC rx pidx (s.pc (ringAgent rx pidx)) := by
            change R0LastC rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]; exact .inr ⟨rfl, rfl⟩
          have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring (.r0Branch Bool.true)) vs = .ring .r1Wait := rfl
          have hPR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
            rw [PendR0, hpc]
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
              rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
              simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
              rintro ⟨s', hs', hg', hk'⟩
              rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx (.r0Branch Bool.true) = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · rw [Function.update_of_ne he]; rfl
          have hPR : ∀ r pid, ¬ RingPreReadyC r pid (u.pc (ringAgent r pid)) →
              ¬ RingPreReadyC r pid (s.pc (ringAgent r pid)) := fun r pid hn hpre => by
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
              rw [atPC] at hpre
              rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx (.r0Branch Bool.true) = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
            · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
          have hPR1W : ∀ dst pid, ¬ RingPreR1WaitC dst pid (u.pc (ringAgent dst pid)) →
              ¬ RingPreR1WaitC dst pid (s.pc (ringAgent dst pid)) := fun dst pid hn hpre => by
            apply hn; rw [hpc]
            by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]; rfl
            · rw [Function.update_of_ne he]; exact hpre
          have hms_ne : ∀ dst : Fin 2, rx ≠ peerFin dst →
              u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) := fun dst hne => by
            rw [hmem]
            exact fireGroup_cell_ne events fun e he hw => by
              simp only [List.mem_singleton] at he; subst he
              simp [writeAddr, symmSignalAddr] at hw
              exact hne (peerOf_eq_iff.mp hw)
          have nRW : ∀ r pid, ¬ IsReadyW r pid o := fun r pid e => by simp [o, IsReadyW, readyWaitEvent] at e
          have nR0 : ∀ r pid, ¬ IsRsRmw0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, rsRmwEvent] at e
          have nR1W : ∀ r pid, ¬ IsR1Wait r pid o := fun r pid e => by simp [o, IsR1Wait, r1WaitEvent] at e
          refine
            { occ := hocc
              inw_rmw := fun r j i q hi hq => hh.inw_rmw r j i q (old (hns.1 r j) hi) (old (hprod_no.1 r j) hq)
              prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hprod_no.1 r j) h1) (old (hprod_no.1 r j) h2)
              plast := fun r j z hz => by rw [hhist1]; exact (hh.plast r j z (hz.imp (old (hprod_no.2 r j)) (old (hns.2.1 r j)))).append [o]
              rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hprod_no.2 r j) h1) (old (hprod_no.2 r j) h2)
              pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP r j).mp hp) q (old (hprod_no.1 r j) hq)
              pfired := fun r j hnp => by obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP r j).mpr hp)); exact ⟨q, up hq⟩
              plast_pc := fun r j hl => by rw [hprod_pc] at hl; rw [hhist1]; exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
              pendP_noreset := fun r ⟨j0, hj0⟩ j k hk => hh.pendP_noreset r ⟨j0, (hPendP r j0).mp hj0⟩ j k (old (hns.2.1 r j) hk)
              next_rdy := fun r j hn z hz => by rw [hprod_pc] at hn; exact hh.next_rdy r j hn z (old (hprod_no.2 r j) hz)
              clear_rdy := fun r hn => by rw [hmem_rdy r]; exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
              readyw_rdy := fun r pid w hw => by obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (nRW r pid) hw); exact ⟨j, z, hzw, up hz⟩
              inR_readyw := fun r pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk); exact ⟨w, hwk, up hw⟩
              ring_readyw := fun r pid hn => by obtain ⟨w, hw⟩ := hh.ring_readyw r pid (hPR r pid hn); exact ⟨w, up hw⟩
              symw_rmw0 := fun r pid i q hi hq => hh.symw_rmw0 r pid i q (old (hns.2.2.2.1 r pid) hi) (old (nR0 r pid) hq)
              rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (nR0 r pid) h1) (old (nR0 r pid) h2)
              r0last := fun r pid z hz => by
                rw [hhist1] at hz ⊢
                rcases hz.split1 with hz' | ⟨rfl, _, he⟩
                · exact (hh.r0last r pid z hz').append [o]
                · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) (Occurrence.issued.inj he).1)
                  exact (hh.r0last_pc rx pidx hLast_self).append [o]
              sig0_uniq := fun r pid z z' h1 h2 => by
                rw [hhist1] at h1 h2
                rcases h1.split1 with h1' | ⟨rfl, _, he1⟩ <;> rcases h2.split1 with h2' | ⟨rfl, _, he2⟩
                · exact hh.sig0_uniq r pid z z' h1' h2'
                · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) (Occurrence.issued.inj he2).1)
                  exact (hh.next_sig0 rx pidx hLast_self z h1').elim
                · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) (Occurrence.issued.inj he1).1)
                  exact (hh.next_sig0 rx pidx hLast_self z' h2').elim
                · rfl
              r1wait_sig0 := fun dst pid w hw => by obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w (old (nR1W dst pid) hw); exact ⟨srcPid, z, hzw, up hz⟩
              symR_r1wait := fun dst pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk); exact ⟨w, hwk, up hw⟩
              pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPR0 r pid).mp hp) q (old (nR0 r pid) hq)
              r0fired := fun r pid hnp => by obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPR0 r pid).mpr hp)); exact ⟨q, up hq⟩
              r0last_pc := fun r pid hl => by
                rw [hpc] at hl; rw [hhist1]
                by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
                · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
                  rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl
                  exact hl.elim
                · rw [Function.update_of_ne he] at hl
                  exact ((hh.r0last_pc r pid hl).append [o]).mono (by simp)
              next_sig0 := fun r pid hn z hz => by
                rw [hpc] at hn
                by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
                · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
                  rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hn
                  exact hn.elim
                · rw [Function.update_of_ne he] at hn
                  rw [hhist1] at hz
                  rcases hz.split1 with hz' | ⟨-, _, he'⟩
                  · exact hh.next_sig0 r pid hn z hz'
                  · exact he (Occurrence.issued.inj he').1.symm
              ring_r1wait := fun dst pid hn => by obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid (hPR1W dst pid hn); exact ⟨w, up hw⟩
              clear_sig0 := fun dst hn => by
                by_cases hr : rx = peerFin dst
                · subst hr
                  exfalso
                  refine hn pidx s.history.length ⟨o, ?_, hIsSig0⟩
                  rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
                · rw [hms_ne dst hr]
                  exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
      | r1Wait =>
        -- Ring round-1 cross-rank `signal_wait_until` fires (`IsR1Wait rx pidx`)
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        obtain ⟨k0, hread, hholds⟩ := by
          cases events with | cons _ _ _ f _ => exact fire_wait_word f
        simp only [Cmp.holds] at hholds; subst hholds
        have hex_sig : ∃ srcPid z, At s.history z (IsSig0 (peerFin rx) srcPid) := by
          by_contra hall
          push Not at hall
          exact hh.clear_sig0 rx hall hread
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r1Wait) vs = .ring .r1PhaseArr := rfl
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw => by simp [writeAddr] at hw
        have hPR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
          rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
            rintro ⟨s', hs', hg', hk'⟩
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r1Wait = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
          · rw [Function.update_of_ne he]; rfl
        have hRL : ∀ r pid, R0LastC r pid (u.pc (ringAgent r pid)) → R0LastC r pid (s.pc (ringAgent r pid)) := fun r pid hl => by
          rw [hpc] at hl
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl
            exact hl.elim
          · rw [Function.update_of_ne he] at hl; exact hl
        have hPR : ∀ r pid, ¬ RingPreReadyC r pid (u.pc (ringAgent r pid)) →
            ¬ RingPreReadyC r pid (s.pc (ringAgent r pid)) := fun r pid hn hpre => by
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre
            rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx .r1Wait = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
        have nRW : ∀ r pid, ¬ IsReadyW r pid o := fun r pid e => by
          simp [o, IsReadyW, readyWaitEvent, readyAddr] at e
        have nR0 : ∀ r pid, ¬ IsRsRmw0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, rsRmwEvent] at e
        have nS0 : ∀ r pid, ¬ IsSig0 r pid o := fun r pid ⟨_, e⟩ => by simp [o, sig0Event] at e
        refine
          { occ := hocc
            inw_rmw := fun r j i q hi hq => hh.inw_rmw r j i q (old (hns.1 r j) hi) (old (hprod_no.1 r j) hq)
            prmw_uniq := fun r j q q' h1 h2 => hh.prmw_uniq r j q q' (old (hprod_no.1 r j) h1) (old (hprod_no.1 r j) h2)
            plast := fun r j z hz => by rw [hhist1]; exact (hh.plast r j z (hz.imp (old (hprod_no.2 r j)) (old (hns.2.1 r j)))).append [o]
            rdy_uniq := fun r j z z' h1 h2 => hh.rdy_uniq r j z z' (old (hprod_no.2 r j) h1) (old (hprod_no.2 r j) h2)
            pendP_none := fun r j hp q hq => hh.pendP_none r j ((hPendP r j).mp hp) q (old (hprod_no.1 r j) hq)
            pfired := fun r j hnp => by obtain ⟨q, hq⟩ := hh.pfired r j (fun hp => hnp ((hPendP r j).mpr hp)); exact ⟨q, up hq⟩
            plast_pc := fun r j hl => by rw [hprod_pc] at hl; rw [hhist1]; exact ((hh.plast_pc r j hl).append [o]).mono (by simp)
            pendP_noreset := fun r ⟨j0, hj0⟩ j k hk => hh.pendP_noreset r ⟨j0, (hPendP r j0).mp hj0⟩ j k (old (hns.2.1 r j) hk)
            next_rdy := fun r j hn z hz => by rw [hprod_pc] at hn; exact hh.next_rdy r j hn z (old (hprod_no.2 r j) hz)
            clear_rdy := fun r hn => by rw [hmem_rdy r]; exact hh.clear_rdy r (fun j z hz => hn j z (up hz))
            readyw_rdy := fun r pid w hw => by obtain ⟨j, z, hzw, hz⟩ := hh.readyw_rdy r pid w (old (nRW r pid) hw); exact ⟨j, z, hzw, up hz⟩
            inR_readyw := fun r pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.inR_readyw r pid k (old (hns.2.2.1 r pid) hk); exact ⟨w, hwk, up hw⟩
            ring_readyw := fun r pid hn => by obtain ⟨w, hw⟩ := hh.ring_readyw r pid (hPR r pid hn); exact ⟨w, up hw⟩
            symw_rmw0 := fun r pid i q hi hq => hh.symw_rmw0 r pid i q (old (hns.2.2.2.1 r pid) hi) (old (nR0 r pid) hq)
            rmw0_uniq := fun r pid q q' h1 h2 => hh.rmw0_uniq r pid q q' (old (nR0 r pid) h1) (old (nR0 r pid) h2)
            r0last := fun r pid z hz => by rw [hhist1]; exact (hh.r0last r pid z (old (nS0 r pid) hz)).append [o]
            sig0_uniq := fun r pid z z' h1 h2 => hh.sig0_uniq r pid z z' (old (nS0 r pid) h1) (old (nS0 r pid) h2)
            r1wait_sig0 := fun dst pid w hw => by
              rw [hhist1] at hw
              rcases hw.split1 with hw' | ⟨rfl, he⟩
              · obtain ⟨srcPid, z, hzw, hz⟩ := hh.r1wait_sig0 dst pid w hw'
                exact ⟨srcPid, z, hzw, up hz⟩
              · have hx : Who.ring rx pidx = .ring dst pid := Who.agent_inj (Occurrence.issued.inj he).1
                cases hx
                obtain ⟨srcPid, z, hz⟩ := hex_sig
                exact ⟨srcPid, z, hz.lt, up hz⟩
            symR_r1wait := fun dst pid k hk => by obtain ⟨w, hwk, hw⟩ := hh.symR_r1wait dst pid k (old (hns.2.2.2.2 dst pid) hk); exact ⟨w, hwk, up hw⟩
            pendR0_none := fun r pid hp q hq => hh.pendR0_none r pid ((hPR0 r pid).mp hp) q (old (nR0 r pid) hq)
            r0fired := fun r pid hnp => by obtain ⟨q, hq⟩ := hh.r0fired r pid (fun hp => hnp ((hPR0 r pid).mpr hp)); exact ⟨q, up hq⟩
            r0last_pc := fun r pid hl => by rw [hhist1]; exact ((hh.r0last_pc r pid (hRL r pid hl)).append [o]).mono (by simp)
            next_sig0 := fun r pid hn z hz => hh.next_sig0 r pid (hRL r pid hn) z (old (nS0 r pid) hz)
            ring_r1wait := fun dst pid hn => by
              by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
                refine ⟨s.history.length, o, ?_, rfl⟩
                rw [hhist1, List.getElem?_append_right (le_refl _)]; simp
              · rw [hpc, Function.update_of_ne he] at hn
                obtain ⟨w, hw⟩ := hh.ring_r1wait dst pid hn
                exact ⟨w, up hw⟩
            clear_sig0 := fun dst hn => by rw [hms dst]; exact hh.clear_sig0 dst (fun srcPid z hz => hn srcPid z (up hz)) }
      | r1PhaseArr =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r1PhaseArr) vs = .ring .r1PhaseWait := rfl
        refine plain_ring (fun _ _ e => by simp [o, IsReadyW, readyWaitEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, rsRmwEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, sig0Event] at e)
          (fun _ _ e => by simp [o, IsR1Wait, r1WaitEvent] at e)
          (hcell_sig fun _ hw => by simp [writeAddr] at hw) ?_ ?_ ?_ ?_
        · intro r pid; rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
            rintro ⟨s', hs', hg', hk'⟩
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r1PhaseArr = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
          · rw [Function.update_of_ne he]; rfl
        · intro r pid hl; rw [hpc] at hl
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl; exact hl.elim
          · rw [Function.update_of_ne he] at hl; exact hl
        · intro r pid hn hpre
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre
            rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx .r1PhaseArr = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
        · intro dst pid hn hpre
          by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
            change RingPreR1WaitC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre; obtain ⟨s', hs', hg', hk'⟩ := hpre
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r1PhaseArr = _ from rfl) hk'.symm with rfl | ⟨_, h⟩ | ⟨_, h⟩ <;> first | cases hs' | cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
      | r1PhaseWait =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r1PhaseWait) vs = .ring .r1ComputePub := rfl
        refine plain_ring (fun _ _ e => by simp [o, IsReadyW, readyWaitEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, rsRmwEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, sig0Event] at e)
          (fun _ _ e => by simp [o, IsR1Wait, r1WaitEvent] at e)
          (hcell_sig fun _ hw => by simp [writeAddr] at hw) ?_ ?_ ?_ ?_
        · intro r pid; rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
            rintro ⟨s', hs', hg', hk'⟩
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r1PhaseWait = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
          · rw [Function.update_of_ne he]; rfl
        · intro r pid hl; rw [hpc] at hl
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl; exact hl.elim
          · rw [Function.update_of_ne he] at hl; exact hl
        · intro r pid hn hpre
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre
            rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx .r1PhaseWait = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
        · intro dst pid hn hpre
          by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
            change RingPreR1WaitC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre; obtain ⟨s', hs', hg', hk'⟩ := hpre
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r1PhaseWait = _ from rfl) hk'.symm with rfl | ⟨_, h⟩ | ⟨_, h⟩ <;> first | cases hs' | cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
      | r1ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep rx pidx
        rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
        change ringGroup rx pidx .r1ComputePub = _ at hf
        have hnext_not_r0 : ∀ s1, (stagesOf keep (.ring rx pidx)).cont (.ring .r1ComputePub) vs = .ring s1 →
            isPreR0 s1 = Bool.false ∧ s1 ≠ .r0Fence ∧ s1 ≠ .r0Branch Bool.true := by
          intro s1 hs1
          simp only [stagesOf, ringPC, localStages, ringCont, PC.ring.injEq] at hs1
          split at hs1 <;> (try split at hs1) <;> subst hs1 <;> simp [isPreR0]
        refine plain_ring (fun _ _ e => by simp [o, IsReadyW, rsRmwEvent, readyWaitEvent] at e)
          (fun r pid ⟨_, e⟩ => by
            have he := (Occurrence.issued.inj e).2
            obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) (Occurrence.issued.inj e).1)
            simp [rsRmwEvent, rsCounterAddr] at he
            exact peerFin_ne rx (Fin.ext ((peerFin_val rx).trans he.1.symm)))
          (fun _ _ ⟨_, e⟩ => by simp [o, rsRmwEvent, sig0Event] at e)
          (fun _ _ e => by simp [o, IsR1Wait, rsRmwEvent, r1WaitEvent] at e)
          (hcell_sig fun _ hw => by simp [writeAddr, rsRmwEvent, rsCounterAddr, symmSignalAddr] at hw) ?_ ?_ ?_ ?_
        · intro r pid; rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self]
            rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            rcases hnext : (stagesOf keep (.ring rx pidx)).cont (.ring .r1ComputePub) vs with s1 | sp
            · have h1 := (hnext_not_r0 s1 hnext).1
              simp only [PendR0C, h1, Bool.false_eq_true, false_iff]
              rintro ⟨s', hs', hg', hk'⟩
              rcases ringGroup_stage_inj rx pidx hg' hf hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · simp [stagesOf, ringPC, localStages] at hnext
          · rw [Function.update_of_ne he]; rfl
        · intro r pid hl; rw [hpc] at hl
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self] at hl
            rcases hnext : (stagesOf keep (.ring rx pidx)).cont (.ring .r1ComputePub) vs with s1 | sp
            · rw [hnext] at hl
              obtain ⟨-, hnf, hnb⟩ := hnext_not_r0 s1 hnext
              cases s1 <;> (try rename_i b; cases b) <;> simp [R0LastC] at hl
              · exact (hnf rfl).elim
              · exact (hnb rfl).elim
            · simp [stagesOf, ringPC, localStages] at hnext
          · rw [Function.update_of_ne he] at hl; exact hl
        · intro r pid hn hpre
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre
            rcases ringGroup_stage_inj rx pidx hpre.1 hf hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
        · intro dst pid hn hpre
          by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
            change RingPreR1WaitC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre; obtain ⟨s', hs', hg', hk'⟩ := hpre
            rcases ringGroup_stage_inj rx pidx hg' hf hk'.symm with rfl | ⟨_, h⟩ | ⟨_, h⟩ <;> first | cases hs' | cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
      | r1Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r1Fence) vs = .ring (.r1Branch Bool.true) := rfl
        refine plain_ring (fun _ _ e => by simp [o, IsReadyW, readyWaitEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, rsRmwEvent] at e)
          (fun _ _ ⟨_, e⟩ => by simp [o, sig0Event] at e)
          (fun _ _ e => by simp [o, IsR1Wait, r1WaitEvent] at e)
          (hcell_sig fun _ hw => by simp [writeAddr] at hw) ?_ ?_ ?_ ?_
        · intro r pid; rw [PendR0, hpc]
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
            rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
            simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
            rintro ⟨s', hs', hg', hk'⟩
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r1Fence = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
          · rw [Function.update_of_ne he]; rfl
        · intro r pid hl; rw [hpc] at hl
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl; exact hl.elim
          · rw [Function.update_of_ne he] at hl; exact hl
        · intro r pid hn hpre
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre
            rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx .r1Fence = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
        · intro dst pid hn hpre
          by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
            change RingPreR1WaitC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
            rw [atPC] at hpre; obtain ⟨s', hs', hg', hk'⟩ := hpre
            rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx .r1Fence = _ from rfl) hk'.symm with rfl | ⟨_, h⟩ | ⟨_, h⟩ <;> first | cases hs' | cases h
          · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
      | r1Branch b =>
        cases b
        · cases hgp
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring (.r1Branch Bool.true)) vs = .ring .done := rfl
          refine plain_ring (fun _ _ e => by simp [o, IsReadyW, readyWaitEvent] at e)
            (fun _ _ ⟨_, e⟩ => by simp [o, rsRmwEvent] at e)
            (fun r pid ⟨_, e⟩ => by
              obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) (Occurrence.issued.inj e).1)
              have he := (Occurrence.issued.inj e).2
              simp [sig0Event, symmSignalAddr] at he
              exact peerFin_ne rx (Fin.ext ((peerFin_val rx).trans he.1.symm)))
            (fun _ _ e => by simp [o, IsR1Wait, r1WaitEvent] at e)
            (hcell_sig fun dst hw => by
              simp [writeAddr, symmSignalAddr] at hw
              exact peerFin_ne rx (Fin.ext ((peerFin_val rx).trans (hw.1.trans hw.2.symm)))) ?_ ?_ ?_ ?_
          · intro r pid; rw [PendR0, hpc]
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok]
              rw [PendR0, show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, atPC]
              simp only [PendR0C, isPreR0, Bool.false_eq_true, false_iff]
              rintro ⟨s', hs', hg', hk'⟩
              rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx (.r1Branch Bool.true) = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · rw [Function.update_of_ne he]; rfl
          · intro r pid hl; rw [hpc] at hl
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at hl; exact hl.elim
            · rw [Function.update_of_ne he] at hl; exact hl
          · intro r pid hn hpre
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              change RingPreReadyC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
              rw [atPC] at hpre
              rcases ringGroup_stage_inj rx pidx hpre.1 (show ringGroup rx pidx (.r1Branch Bool.true) = _ from rfl) hpre.2.symm with h | ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
            · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
          · intro dst pid hn hpre
            by_cases he : ringAgent dst pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring dst pid) he.symm)
              change RingPreR1WaitC rx pidx (s.pc (Who.ring rx pidx).agent) at hpre
              rw [atPC] at hpre; obtain ⟨s', hs', hg', hk'⟩ := hpre
              rcases ringGroup_stage_inj rx pidx hg' (show ringGroup rx pidx (.r1Branch Bool.true) = _ from rfl) hk'.symm with rfl | ⟨_, h⟩ | ⟨_, h⟩ <;> first | cases hs' | cases h
            · apply hn; rw [hpc, Function.update_of_ne he]; exact hpre
      | done => cases hgp
      | stuck => cases hgp

theorem hinv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hu : UInv keep w s) (hg : GInv keep s) (hc : CInv keep s) (hh : HInv keep s)
    (st : step (launch keep w) s ch u) : HInv keep u := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hg x; rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p atPC)
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have hgd : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem hgd
    rw [launch_program] at success
    have hres := hinv_step_seg hh hc atPC hI success
    rw [hnx]; rw [launch_program]; exact hres
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur := harr x; rw [atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    exact hinv_step_fire hh hc atPC hgp events rfl (fireGroup_history events) rfl
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

theorem hinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyClear init) (hs : SymmSignalClear init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) :
    HInv keep f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f →
      UInv keep w s → GInv keep s → CInv keep s → HInv keep s → HInv keep f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ _ _ hh => hh
    | cons st _ ih =>
      exact fun hu hg hc hh =>
        ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st) (hinv_step hu hg hc hh st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart)
    (cinv_init keep w init hz hrs) (hinv_init keep w init hr hs)

#axiomsClean hinv_step
#axiomsClean hinv_run
#print_trust_assumptions hinv_run

end
end VeriTile.Bench.MoeReduceRS.RingConsumerHist
