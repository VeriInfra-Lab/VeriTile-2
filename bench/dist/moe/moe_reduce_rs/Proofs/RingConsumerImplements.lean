-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727,922-924
-- Licence: MIT
-- Changes: no-fault, payload values, ImplementsAll against Reference.output directly on ring output, host install, and concrete first-call and non-zero payload witnesses (using moe_utils.py:396-435 at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerComplete
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Step 2 of the D4 ring consumer (#187, Option A2): `NoFault`, `Safe`, payload values,
and `ImplementsAll` against `Reference.output` directly on the ring kernel's `output`
buffer (no post-kernel `torch.sum`).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- **2-CTA scale-down:** each rank launches 2 ring consumer CTAs (`npid = 2`, `pid ∈ {0, 1}`),
  scaled down from the pinned host's 6 cooperative CTAs with `num_warps=32`
  (`moe_reduce_rs.py:764, 782–783`), alongside 2 repaired producer CTAs per rank
  (`keep = false` ordinary and `keep = true` persistent).
- **No fault (`ring_no_fault`, `ring_safe`):** under `ReadyZero` and `SymmSignalZero`,
  `ready[r]` and `symm_signal[r, r]` read as naturals along every run (`RNat`, `SNat`),
  so every ready agent runs its segment and every waiting agent either fires or satisfies
  `BlockedGroup`.
- **Direct output postcondition (`RingPost`, `ring_implements_all`):** unlike the all-to-all
  consumer (`A2AConsumerImplements`), whose postcondition applies a host `torch.sum` (pin
  `758`) to `symm`, the ring kernel's round-1 `reduceTopkBiasBody` (`moe_utils.py:396–435`,
  called at `moe_reduce_rs.py:707–718`) adds local `input` and peer-written `symm[r]`
  in-kernel and stores directly to rank `r`'s `output[0]`. `RingPost` reads `output[0]`
  directly and matches `Reference.output` in both ring order `(r + peer(r))` and canonical
  order `(0 + 1)`.
- **Host install & concrete witnesses:** `ring_implements_all_host` starts from host
  `.of .int 0` signal regions (`moe_reduce_rs.py:922–924`); `firstCall_implements_all`
  discharges all premises together on the all-zero state; `nonzero_implements_all`
  instantiates the theorem on a non-zero GEMM payload (`[2,3,5,7]` / `[11,13,17,19]`,
  producing `output[0] = 29` and `output[1] = 48`).
- **Ring fence & NVSHMEM visibility caveat:** `moe_reduce_rs_fixed.py` inserts
  `libshmem_device.fence()` inside `if value == npid - 1:` directly before `signal_op`,
  lowering as `(.fence (.shmem .release), [])` (`r0Fence` / `r1Fence`). In VeriTile's
  signed model the fence adds no edge and no write (cross-rank payload visibility still
  uses the signed `.shmem .release` / `.shmem .acquire` `Mode.Pairs` reading of
  `signal_op` / `signal_wait_until` under `.ownRank`, which NVSHMEM 3.6.5 does not
  document — neither for `signal_op` nor as an acquire on `signal_wait_until`,
  E-NV10/E-NV27/E-NV3/E-NV8/E-NV28; no "remove the fence, must fail" control exists);
  the write side (the fence on the signalling thread covers other CTAs' earlier P2P writes
  via the `acq_rel` counter chain) is A21 `d4_ring_signal_fence_cumulative` and the read side
  (the peer's loads after `signal_wait_until` see them) is A22 `d4_ring_signal_wait_acquire`;
  every theorem here that uses `ring_drf` carries both as premises `fsrc` and `wsrc`. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerImplements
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
open VeriTile.Bench.MoeReduceRS.RingConsumerHist
open VeriTile.Bench.MoeReduceRS.RingConsumerDRF
open VeriTile.Bench.MoeReduceRS.RingConsumerComplete
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter (writeAddr)
open private bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### Wait-word naturalness (`RNat`, `SNat`) and `NoFault` -/

/-- Both `ready[r]` words read as naturals. -/
def RNat (s : Config PC) : Prop :=
  ∀ r : Fin 2, ∃ n, (s.mem.cell (readyAddr r)).readAs .nat = some n

/-- Both round-1 wait slots `symm_signal[dst, dst]` read as naturals. -/
def SNat (s : Config PC) : Prop :=
  ∀ dst : Fin 2, ∃ n, (s.mem.cell (symmSignalAddr dst dst)).readAs .nat = some n

private theorem rsnat_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hu : UInv keep w s) (hg : GInv keep s) (hc : CInv keep s) (hrn : RNat s) (hsn : SNat s)
    (st : step (launch keep w) s ch u) : RNat u ∧ SNat u := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hg x; rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p atPC)
    rw [launch_program] at success
    refine ⟨fun r => ?_, fun dst => ?_⟩
    · change ∃ n, (mem.cell (readyAddr r)).readAs .nat = some n
      rw [seg_keep hI success (footW_ready x p r)]; exact hrn r
    · change ∃ n, (mem.cell (symmSignalAddr dst dst)).readAs .nat = some n
      rw [seg_keep hI success (footW_symmSignal x p dst dst)]; exact hsn dst
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur := harr x; rw [atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    have ht : t = [] := grpOf_tail_nil hgp; subst ht
    refine ⟨fun r => ?_, fun dst => ?_⟩
    · by_cases hw : writeAddr h.event = some (readyAddr r)
      · rcases grp_writeAddr_cases hgp (by simp) hw with
          ⟨r', _, _, _, he⟩ | ⟨r', j', rfl, rfl, he⟩ | ⟨r', _, _, _, he⟩ |
          ⟨r', _, _, _, he⟩ | ⟨r', _, _, _, he⟩ | ⟨r', _, _, _, he⟩
        · simp [counterAddr, readyAddr] at he
        · simp only [readyAddr, Addr.mk.injEq, Space.global.injEq] at he
          obtain rfl : r' = r := Fin.ext he.1.symm
          obtain ⟨v, hv, hv1⟩ := rdy_group keep r' j'
          rw [hv] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
          cases events with
          | cons _ _ _ hf tail =>
            cases tail; cases hf
            exact ⟨1, by rw [(launch keep w).cells.read_same]; exact hv1⟩
        · simp [rsCounterAddr, readyAddr] at he
        · simp [symmSignalAddr, readyAddr] at he
        · simp [rsCounterAddr, readyAddr] at he
        · simp [symmSignalAddr, readyAddr] at he
      · change ∃ n, (final.mem.cell (readyAddr r)).readAs .nat = some n
        rw [fireGroup_cell_ne events (fun e he => by simp only [List.mem_singleton] at he; rw [he]; exact hw)]
        exact hrn r
    · by_cases hw : writeAddr h.event = some (symmSignalAddr dst dst)
      · rcases grp_writeAddr_cases hgp (by simp) hw with
          ⟨_, _, _, _, he⟩ | ⟨_, _, _, _, he⟩ | ⟨_, _, _, _, he⟩ |
          ⟨r', pid', rfl, rfl, he⟩ | ⟨_, _, _, _, he⟩ | ⟨r', _, _, _, he⟩
        · simp [counterAddr, symmSignalAddr] at he
        · simp [readyAddr, symmSignalAddr] at he
        · simp [rsCounterAddr, symmSignalAddr] at he
        · simp only [symmSignalAddr, Addr.mk.injEq, Space.global.injEq] at he
          have hgp' : h = ⟨ringAgent r' pid', sig0Event r', .noValue⟩ := by
            simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
            exact hgp.1.symm
          subst hgp'
          cases events with
          | cons _ _ _ hf tail =>
            cases tail; cases hf
            refine ⟨1, ?_⟩
            have heq : symmSignalAddr dst dst = symmSignalAddr (peerOf r') (peerOf r') := by
              simp only [symmSignalAddr, he.1]
            rw [heq]
            simp [bumpMem, (launch keep w).cells.read_same, SignalOp.apply]
        · simp [rsCounterAddr, symmSignalAddr] at he
        · simp only [symmSignalAddr, Addr.mk.injEq, Space.global.injEq] at he
          have hne : peerOf r' ≠ (r' : Nat) := by fin_cases r' <;> decide
          exact (hne (he.1.symm.trans he.2.2)).elim
      · change ∃ n, (final.mem.cell (symmSignalAddr dst dst)).readAs .nat = some n
        rw [fireGroup_cell_ne events (fun e he => by simp only [List.mem_singleton] at he; rw [he]; exact hw)]
        exact hsn dst
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

theorem rsnat_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyZero init) (hs : SymmSignalZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) :
    UInv keep w f ∧ GInv keep f ∧ CInv keep f ∧ WInv keep w f ∧ RNat f ∧ SNat f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f →
      UInv keep w s → GInv keep s → CInv keep s → RNat s → SNat s → RNat f ∧ SNat f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ _ _ hrn hsn => ⟨hrn, hsn⟩
    | cons st _ ih =>
      intro hu hg hc hrn hsn
      obtain ⟨hrn', hsn'⟩ := rsnat_step hu hg hc hrn hsn st
      exact ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st) hrn' hsn'
  obtain ⟨hu, hg, hc, hw⟩ := winv_run hstart hz hrs run
  obtain ⟨hrn, hsn⟩ := key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart)
    (cinv_init keep w init hz hrs) (fun r => ⟨0, hr r⟩) (fun dst => ⟨0, hs dst dst⟩)
  exact ⟨hu, hg, hc, hw, hrn, hsn⟩

private theorem within_refl' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem ev_acc (keep : Bool) (w : CellWrites) (x : Who) (p : PC)
    {h : Emission} {t : List Emission} (hg : grpOf keep x p = some (h, t)) :
    h.event.AccessibleBy (launch keep w).symm h.actor := by
  intro k q m hk
  have hacc := grp_access_cases hg (by simp) hk
  have hvis_own : ∀ (a : Agent) (q : Addr), q.space = .global a.rankOf → AccessibleAt (launch keep w).symm a q := by
    intro a q hsp; rcases q with ⟨sp, reg, off⟩; cases hsp; exact ⟨trivial, .inl rfl⟩
  have hvis_symm : ∀ (a : Agent) (r' off : Nat), AccessibleAt (launch keep w).symm a (symmSignalAddr r' off) := by
    intro a r' off; exact ⟨trivial, .inr (by simp [launch, ringArgs, symmSignalAddr])⟩
  rcases hacc with ⟨r, j, -, -, hact, rfl, -, -⟩ | ⟨r, j, -, -, hact, rfl, -, -⟩ |
    ⟨r, pid, -, -, hact, rfl, -, -⟩ | ⟨r, pid, -, -, hact, rfl, -, -⟩ |
    ⟨r, pid, -, -, hact, rfl, -, -⟩ | ⟨r, pid, -, -, hact, rfl, -, -⟩ |
    ⟨r, pid, -, hact, rfl, -, -⟩ | ⟨r, pid, -, hact, rfl, -, -⟩
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_symm _ _ _
  · rw [hact]; exact hvis_symm _ _ _
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_symm _ _ _

private theorem fire1_step {keep : Bool} {w : CellWrites} {s : Config PC} {x : Who} {p : PC}
    {h : Emission} {mem : DistState} {pend : List Outstanding} {ret : Option MemCell}
    (atPC : s.pc x.agent = some (.waiting h [] ((stagesOf keep x).cont p)))
    (hgp : grpOf keep x p = some (h, [])) (hpend : s.pending = [])
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hf : Fire (launch keep w) s.toMachine h mem pend ret) :
    ∃ u, step (launch keep w) s (.agent x.agent) u := by
  have hact : h.actor = x.agent := (groupOf_ok keep x p hgp []).actor h (by simp)
  have hnpf : ¬ PendingFence s.toMachine h := by
    rintro (⟨_, ho, -⟩ | ⟨-, _, ho, -⟩) <;> (change _ ∈ s.pending at ho; rw [hpend] at ho; cases ho)
  have hfg : FireGroup (launch keep w) x.agent s.toMachine [h]
      { mem := mem, history := s.history ++ [.issued x.agent h], pending := pend } [ret] :=
    .cons (ev_acc keep w x p hgp) (fun _ q _ _ => not_inFlight_of_noInit hni q) hnpf hf (.nil _)
  exact ⟨_, .fire atPC (by intro e he; simp only [List.mem_singleton] at he; subst he; rw [hact]; exact within_refl' _) hfg⟩

private theorem wait_or_block {keep : Bool} {w : CellWrites} {s : Config PC} {x : Who} {p : PC}
    {a : Agent} {c : Counter} {cmp : Cmp} {n : Nat} {md : Mode} {actual : Nat}
    (atPC : s.pc x.agent = some (.waiting ⟨a, .wait c cmp n md, .noValue⟩ [] ((stagesOf keep x).cont p)))
    (hgp : grpOf keep x p = some (⟨a, .wait c cmp n md, .noValue⟩, []))
    (hpend : s.pending = [])
    (hni : ∀ o ∈ s.history, ∀ a' t', o.event? ≠ some (a', .initiate t'))
    (hr : s.count? (launch keep w).initialCount c = some actual) :
    (∃ u, step (launch keep w) s (.agent x.agent) u) ∨
      BlockedGroup (launch keep w) x.agent s.toMachine [⟨a, .wait c cmp n md, .noValue⟩] := by
  by_cases hhold : cmp.holds actual n
  · exact .inl (fire1_step atPC hgp hpend hni (.wait _ _ _ _ _ actual hr hhold))
  · exact .inr ⟨[], _, [], s.toMachine, [], rfl, .nil _,
      ⟨ev_acc keep w x p hgp, fun _ q _ _ => not_inFlight_of_noInit hni q,
        .inr ⟨c, cmp, n, md, actual, rfl, rfl, hr, hhold⟩⟩⟩

/-- **No reachable state faults (`ring_no_fault`).** -/
theorem ring_no_fault {keep : Bool} {w : CellWrites} {s : Config PC}
    (hinv : UInv keep w s ∧ GInv keep s ∧ CInv keep s ∧ WInv keep w s ∧ RNat s ∧ SNat s) :
    ¬ Fault (launch keep w) s := by
  obtain ⟨hu, hg, hc, hw, hrn, hsn⟩ := hinv
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  rintro (⟨a, cur, hpc, hns, hb⟩ | ⟨o, ho, -⟩)
  · obtain ⟨x, rfl⟩ := hdom a (by rw [hpc]; exact Option.some_ne_none _)
    cases cur with
    | ready p =>
      have hx := hg x; rw [hpc] at hx
      have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p hpc)
      obtain ⟨mem, hrun⟩ := seg_run_some keep x p s.mem hI
      have howner : (((launch keep w).program x.agent).segment p).agent = x.agent := by
        rw [launch_program]; cases x <;> rfl
      exact hns ⟨_, .segment hpc rfl howner (seg_access keep w x p s hI hw.noInit)
        (by rw [launch_program]; exact hrun)⟩
    | waiting h t k =>
      have hcur := harr x; rw [hpc] at hcur
      obtain ⟨p, hgp, rfl, -⟩ := hcur
      have ht : t = [] := grpOf_tail_nil hgp; subst ht
      have hown : ∀ e ∈ [h], e.actor.within x.agent := by
        intro e he; simp only [List.mem_singleton] at he
        rw [he, (groupOf_ok keep x p hgp []).actor h (by simp)]; exact within_refl' _
      have hok : (∃ u, step (launch keep w) s (.agent x.agent) u) ∨
          BlockedGroup (launch keep w) x.agent s.toMachine [h] := by
        cases x with
        | prod r j =>
          cases p with
          | ring _ => cases hgp
          | prod sp =>
            have G := prod_groups keep r j
            cases sp with
            | start =>
              obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
              rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
              exact .inl (fire1_step hpc hf hpend hw.noInit (.update _ _ _ f))
            | rmw b =>
              cases b
              · change prodGroup keep r j (.rmw Bool.false) = _ at hgp; rw [G.2.2.1] at hgp; cases hgp
              · obtain ⟨v, hv, -⟩ := rdy_group keep r j
                rw [hv] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
                exact .inl (fire1_step hpc hv hpend hw.noInit (.store _ _ _ v))
            | ready => change prodGroup keep r j .ready = _ at hgp; rw [G.2.2.2.1] at hgp; cases hgp
            | stuck => change prodGroup keep r j .stuck = _ at hgp; rw [G.2.2.2.2] at hgp; cases hgp
        | ring r pid =>
          cases p with
          | prod _ => cases hgp
          | ring sr =>
            cases sr with
            | ready =>
              simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
              obtain ⟨v, hv⟩ := hrn r
              exact wait_or_block hpc rfl hpend hw.noInit
                (by change (s.mem.cell (readyAddr r)).readAs .nat = some v; exact hv)
            | r0ComputePub =>
              obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
              rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
              exact .inl (fire1_step hpc hf hpend hw.noInit (.update _ _ _ f))
            | r0Fence =>
              simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
              exact .inl (fire1_step hpc rfl hpend hw.noInit (.fence _ _))
            | r0Branch b =>
              cases b
              · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
                obtain ⟨v, hv⟩ := hsn r
                exact wait_or_block hpc rfl hpend hw.noInit
                  (by change (s.mem.cell (symmSignalAddr r r)).readAs .nat = some v; exact hv)
              · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
                exact .inl (fire1_step hpc rfl hpend hw.noInit (.bump _ _ 0 (fun h' => by cases h')))
            | r1Wait =>
              simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
              obtain ⟨v, hv⟩ := hsn r
              exact wait_or_block hpc rfl hpend hw.noInit
                (by change (s.mem.cell (symmSignalAddr r r)).readAs .nat = some v; exact hv)
            | r1PhaseArr =>
              simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
              exact .inl (fire1_step hpc rfl hpend hw.noInit (.bump _ _ _ (fun _ => rfl)))
            | r1PhaseWait =>
              simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
              obtain ⟨k0, hk0, hge⟩ := hw.phaseVal r pid (by
                change afterPhaseCur r pid (s.pc (Who.ring r pid).agent); rw [hpc]; exact ⟨.r1PhaseWait, rfl, rfl, rfl⟩)
              exact .inl (fire1_step hpc rfl hpend hw.noInit (.wait _ _ _ _ _ k0 hk0 hge))
            | r1ComputePub =>
              obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep r pid
              rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
              exact .inl (fire1_step hpc hf hpend hw.noInit (.update _ _ _ f))
            | r1Fence =>
              simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
              exact .inl (fire1_step hpc rfl hpend hw.noInit (.fence _ _))
            | r1Branch b =>
              cases b
              · cases hgp
              · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp; obtain ⟨rfl, -⟩ := hgp
                exact .inl (fire1_step hpc rfl hpend hw.noInit (.bump _ _ 0 (fun h' => by cases h')))
            | done | stuck => cases hgp
      rcases hok with hst | hbl
      · exact hns hst
      · exact hb ⟨hown, hbl⟩
  · rw [hpend] at ho; cases ho

/-- **`Safe`:** `SoundLaunch`, `DRF` (under A21 and A22, see `ring_drf`), and no fault on any run. -/
theorem ring_safe {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyZero init) (hs : SymmSignalZero init)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Safe (launch keep w) init :=
  ⟨launch_sound keep w,
    ring_drf hstart hz hrs (readyClear_of_zero hr) (symmSignalClear_of_zero hs) fsrc wsrc,
    fun _ _ run => ring_no_fault (rsnat_run hstart hz hrs hr hs run)⟩

/-! ### FP16 payload cells and kernel-checked store equations -/

/-- The FP16 reading of a cell, as `tl.load` reads it: non-FP16 or `⊥` reads 0. -/
def fp16Val (c : MemCell) : ℝ :=
  match c.readAs .fp16 with
  | some v => FloatDType.fp16.storeValue v
  | none => 0

/-- The FP16 cell written by a store of real value `x`. -/
def fp16Cell (x : ℝ) : MemCell := .of .fp16 (FloatDType.fp16.ofReal x)

theorem fp16Val_cell (x : ℝ) : fp16Val (fp16Cell x) = x := rfl

/-- GEMM row `i` of rank `r` in the launch state `init`. -/
def gv (init : DistState) (r i : Nat) : ℝ := fp16Val (init.cell (gemmAddr r i))

theorem ldMem_eq (m : RegionName → Nat → MemCell) (n : RegionName) (i : Nat) :
    ldMem m n i = FloatDType.fp16.ofReal (fp16Val (m n i)) := by
  unfold ldMem BlockState.readMemAs fp16Val
  dsimp only [FloatDType.toTileDType]
  split <;> rename_i h <;> simp only [h]

theorem cell_view {a : Agent} {c : Cta} (hc : a.cta? = some c) (σ : DistState) (q : Addr)
    (hv : ViewName.Visible a q) :
    σ.cell q = (σ.view a).mem (ViewName.ofSpace a q.space q.region) q.offset := by
  rw [DistState.view_eq_subView]
  exact (DistState.subView_mem_visible σ hc q hv).symm

private theorem prod_vis (r j : Fin 2) (n : RegionName) (i : Nat) :
    ViewName.Visible (prodAgent r j) ⟨.global r, n, i⟩ := by
  fin_cases r <;> fin_cases j
  exacts [(by decide : ViewName.Visible (prodAgent 0 0) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (prodAgent 0 1) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (prodAgent 1 0) ⟨.global 1, "", 0⟩),
    (by decide : ViewName.Visible (prodAgent 1 1) ⟨.global 1, "", 0⟩)]

private theorem ring_vis_own (r pid : Fin 2) (n : RegionName) (i : Nat) :
    ViewName.Visible (ringAgent r pid) ⟨.global r, n, i⟩ := by
  fin_cases r <;> fin_cases pid
  exacts [(by decide : ViewName.Visible (ringAgent 0 0) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (ringAgent 0 1) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (ringAgent 1 0) ⟨.global 1, "", 0⟩),
    (by decide : ViewName.Visible (ringAgent 1 1) ⟨.global 1, "", 0⟩)]

private theorem ring_vis_peer (r pid : Fin 2) (n : RegionName) (i : Nat) :
    ViewName.Visible (ringAgent r pid) ⟨.global (peerOf r), n, i⟩ := by
  fin_cases r <;> fin_cases pid
  exacts [(by decide : ViewName.Visible (ringAgent 0 0) ⟨.global 1, "", 0⟩),
    (by decide : ViewName.Visible (ringAgent 0 1) ⟨.global 1, "", 0⟩),
    (by decide : ViewName.Visible (ringAgent 1 0) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (ringAgent 1 1) ⟨.global 0, "", 0⟩)]

private def stateOf : Option CutResult → BlockState
  | some c => c.evaluated.state
  | none => default

private theorem state_of_prepare {c : Cursor} {a : LaunchArgs} {b : BlockState} {cut : CutResult}
    (h : c.prepare a b = some cut) : cut.evaluated.state = stateOf (c.prepare a b) := by
  rw [h]; rfl

/-- Producer start stage stores GEMM row `2j + k` into rank `r`'s `input[2j + k]`. -/
@[irreducible] def GemmStore (keep : Bool) (r j k : Nat) (m : RegionName → Nat → MemCell) : Prop :=
  (stateOf ((prodCursor keep r j .start).prepare (prodArgs r j) { prodRegs j with mem := m })).mem
      (ViewName.ofSpace (prodAgent r j) (.global r) "input") (2 * j + k) =
    MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue
      (ldMem m (ViewName.ofSpace (prodAgent r j) (.global r) "gemm_out") (2 * j + k))))

private theorem gemmStore_f000 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 0 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_f001 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 0 1 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_f010 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 1 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_f011 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 1 1 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_f100 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 0 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_f101 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 0 1 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_f110 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 1 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_f111 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 1 1 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t000 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 0 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t001 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 0 1 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t010 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 1 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t011 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 1 1 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t100 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 0 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t101 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 0 1 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t110 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 1 0 m := by unfold GemmStore; kernel_rfl
private theorem gemmStore_t111 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 1 1 m := by unfold GemmStore; kernel_rfl

private theorem gemm_store (keep : Bool) (r j : Fin 2) (k : Nat) (hk : k < 2)
    (m : RegionName → Nat → MemCell) : GemmStore keep r j k m := by
  obtain rfl | rfl : k = 0 ∨ k = 1 := by omega
  all_goals cases keep <;> fin_cases r <;> fin_cases j
  exacts [gemmStore_f000 m, gemmStore_f010 m, gemmStore_f100 m, gemmStore_f110 m,
    gemmStore_t000 m, gemmStore_t010 m, gemmStore_t100 m, gemmStore_t110 m,
    gemmStore_f001 m, gemmStore_f011 m, gemmStore_f101 m, gemmStore_f111 m,
    gemmStore_t001 m, gemmStore_t011 m, gemmStore_t101 m, gemmStore_t111 m]

private theorem r0Tail_mem (r : Fin 2) (b : BlockState) :
    ((r0Tail r).prepare (ringArgs r 0) (r0PostState r 0 b)).map (fun c => c.evaluated.state.mem) =
      some (r0PostState r 0 b).mem := by
  fin_cases r <;> kernel_rfl

private theorem r1Tail_mem (r : Fin 2) (b : BlockState) :
    (ringElectedBody.start.prepare (ringArgs r 0) (r1PostState r 0 b)).map (fun c => c.evaluated.state.mem) =
      some (r1PostState r 0 b).mem := by
  fin_cases r <;> kernel_rfl

private theorem seg_base {keep : Bool} {x : Who} {p : PC} {σ σ' : DistState}
    (hI : Inv keep x p (σ.view x.agent))
    (hrun : ((stagesOf keep x).program.segment p).run σ = some σ') :
    ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).run σ = some σ' := by
  have hgd := inv_guard hI
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  rw [← hag] at hgd
  simpa [Stages.program, hgd] using hrun

private theorem prod_store (keep : Bool) (r j : Fin 2) {σ σ' : DistState}
    (hI : Inv keep (.prod r j) (.prod .start) (σ.view (prodAgent r j)))
    (hrun : ((stagesOf keep (.prod r j)).program.segment (.prod .start)).run σ = some σ')
    (k : Fin 2) :
    σ'.cell (inAddr r (2 * j + k)) = fp16Cell (fp16Val (σ.cell (gemmAddr r (2 * j + k)))) := by
  have hb := seg_base hI hrun
  obtain ⟨cut, hp, hv⟩ := A2AConsumerGuards.run_view (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hb
  change (prodCursor keep r j .start).prepare (prodArgs r j) (σ.view (prodAgent r j)) = some cut at hp
  change σ'.view (prodAgent r j) = _ at hv
  rw [cell_view (a := prodAgent r j) (c := ⟨r, [j + 1]⟩) rfl σ' (inAddr r (2 * j + k)) (prod_vis r j _ _),
    cell_view (a := prodAgent r j) (c := ⟨r, [j + 1]⟩) rfl σ (gemmAddr r (2 * j + k)) (prod_vis r j _ _)]
  change (σ'.view (prodAgent r j)).mem (ViewName.ofSpace (prodAgent r j) (.global r) "input") (2 * j + k) =
    fp16Cell (fp16Val ((σ.view (prodAgent r j)).mem (ViewName.ofSpace (prodAgent r j) (.global r) "gemm_out") (2 * j + k)))
  rw [hv]
  change σ.view (prodAgent r j) = { prodRegs j with mem := (σ.view (prodAgent r j)).mem } at hI
  generalize σ.view (prodAgent r j) = b at hI hp ⊢
  rw [hI] at hp
  rw [state_of_prepare hp]
  have F := gemm_store keep r j k k.2 b.mem
  unfold GemmStore at F
  rw [F, ldMem_eq]; rfl

private theorem r0_store (keep : Bool) (r : Fin 2) {σ σ' : DistState}
    (hI : Inv keep (.ring r 0) (.ring .r0ComputePub) (σ.view (ringAgent r 0)))
    (hrun : ((stagesOf keep (.ring r 0)).program.segment (.ring .r0ComputePub)).run σ = some σ') :
    σ'.cell (symmAddr (peerOf r) (peerOf r)) =
      fp16Cell (fp16Val (σ.cell (inAddr r (2 * peerOf r))) + fp16Val (σ.cell (inAddr r (2 * peerOf r + 1)))) := by
  have hb := seg_base hI hrun
  obtain ⟨cut, hp, hv⟩ := A2AConsumerGuards.run_view (args := ringArgs r 0) (c := ⟨r, [0]⟩) rfl hb
  change (r0Cursor r 0).prepare (ringArgs r 0) (σ.view (ringAgent r 0)) = some cut at hp
  change σ'.view (ringAgent r 0) = cut.evaluated.state at hv
  have hmem_eq : cut.evaluated.state.mem = (r0PostState r 0 (σ.view (ringAgent r 0))).mem := by
    have hfull := congrArg (Option.map fun x => x.1.mem) (r0Cursor_prepare_full r 0 (σ.view (ringAgent r 0)))
    simp only [Fin.val_zero] at hfull
    have hI' : σ.view (ringAgent r 0) = setRingRegs r 0 (peerOf r) (σ.view (ringAgent r 0)) := hI
    rw [← hI', hp] at hfull
    simp only [Option.map_map, Option.map_some] at hfull
    exact Option.some.inj (hfull.trans (r0Tail_mem r (σ.view (ringAgent r 0))))
  have hin : ∀ i, (σ.view (ringAgent r 0)).mem "input" i = σ.cell (inAddr r i) := fun i => by
    rw [cell_view (a := ringAgent r 0) (c := ⟨r, [0]⟩) rfl σ (inAddr r i) (ring_vis_own r 0 _ _)]
    have hn : ViewName.ofSpace (ringAgent r 0) (.global r) "input" = "input" := by fin_cases r <;> decide
    exact congrArg (fun nm => (σ.view (ringAgent r 0)).mem nm i) hn.symm
  rw [cell_view (a := ringAgent r 0) (c := ⟨r, [0]⟩) rfl σ' (symmAddr (peerOf r) (peerOf r)) (ring_vis_peer r 0 _ _)]
  have hnm : ViewName.ofSpace (ringAgent r 0) (.global (peerOf r)) "symm" = peerSymmView r 0 := by
    fin_cases r <;> decide
  change (σ'.view (ringAgent r 0)).mem (ViewName.ofSpace (ringAgent r 0) (.global (peerOf r)) "symm") (peerOf r) = _
  rw [hnm, hv, hmem_eq]
  fin_cases r
  · rw [(r0_mem_eq (σ.view (ringAgent 0 0))).1]
    simp only [BlockState.writeMemTyped, peerOf, peerSymmView, ldMem_eq, hin]
    rfl
  · rw [(r0_mem_eq (σ.view (ringAgent 1 0))).2]
    simp only [BlockState.writeMemTyped, peerOf, peerSymmView, ldMem_eq, hin]
    rfl

private theorem r1_store (keep : Bool) (r : Fin 2) {σ σ' : DistState}
    (hI : Inv keep (.ring r 0) (.ring .r1ComputePub) (σ.view (ringAgent r 0)))
    (hrun : ((stagesOf keep (.ring r 0)).program.segment (.ring .r1ComputePub)).run σ = some σ') :
    σ'.cell (outAddr r 0) =
      fp16Cell ((fp16Val (σ.cell (inAddr r (2 * r))) + fp16Val (σ.cell (inAddr r (2 * r + 1)))) +
                fp16Val (σ.cell (symmAddr r r))) := by
  have hb := seg_base hI hrun
  obtain ⟨cut, hp, hv⟩ := A2AConsumerGuards.run_view (args := ringArgs r 0) (c := ⟨r, [0]⟩) rfl hb
  change (r1Cursor r).prepare (ringArgs r 0) (σ.view (ringAgent r 0)) = some cut at hp
  change σ'.view (ringAgent r 0) = cut.evaluated.state at hv
  have hmem_eq : cut.evaluated.state.mem = (r1PostState r 0 (σ.view (ringAgent r 0))).mem := by
    have hfull := congrArg (Option.map fun x => x.1.mem) (r1Cursor_prepare_full r 0 (σ.view (ringAgent r 0)))
    simp only [Fin.val_zero] at hfull
    have hI' : σ.view (ringAgent r 0) = setRingRegs r 0 r (σ.view (ringAgent r 0)) := hI
    rw [← hI', hp] at hfull
    simp only [Option.map_map, Option.map_some] at hfull
    exact Option.some.inj (hfull.trans (r1Tail_mem r (σ.view (ringAgent r 0))))
  have hin : ∀ i, (σ.view (ringAgent r 0)).mem "input" i = σ.cell (inAddr r i) := fun i => by
    rw [cell_view (a := ringAgent r 0) (c := ⟨r, [0]⟩) rfl σ (inAddr r i) (ring_vis_own r 0 _ _)]
    have hn : ViewName.ofSpace (ringAgent r 0) (.global r) "input" = "input" := by fin_cases r <;> decide
    exact congrArg (fun nm => (σ.view (ringAgent r 0)).mem nm i) hn.symm
  have hsym : (σ.view (ringAgent r 0)).mem "symm" r = σ.cell (symmAddr r r) := by
    rw [cell_view (a := ringAgent r 0) (c := ⟨r, [0]⟩) rfl σ (symmAddr r r) (ring_vis_own r 0 _ _)]
    have hn : ViewName.ofSpace (ringAgent r 0) (.global r) "symm" = "symm" := by fin_cases r <;> decide
    exact congrArg (fun nm => (σ.view (ringAgent r 0)).mem nm r) hn.symm
  rw [cell_view (a := ringAgent r 0) (c := ⟨r, [0]⟩) rfl σ' (outAddr r 0) (ring_vis_own r 0 _ _)]
  have hnm : ViewName.ofSpace (ringAgent r 0) (.global r) "output" = "output" := by fin_cases r <;> decide
  change (σ'.view (ringAgent r 0)).mem (ViewName.ofSpace (ringAgent r 0) (.global r) "output") 0 = _
  rw [hnm, hv, hmem_eq]
  fin_cases r
  · rw [(r1_mem_eq (σ.view (ringAgent 0 0))).1]
    simp only [BlockState.writeMemTyped, ldMem_eq, hin, hsym]
    rfl
  · rw [(r1_mem_eq (σ.view (ringAgent 1 0))).2]
    simp only [BlockState.writeMemTyped, ldMem_eq, hin, hsym]
    rfl

/-! ### Value invariant `VInv` -/

/-- Ring CTA `(r, 0)` has not yet run its round-0 compute segment (`r0ComputePub`). -/
def PreR0Seg (r : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring .ready)) => True
  | some (.waiting h t k) =>
      ringGroup r 0 .ready = some (h, t) ∧ k = fun vs => PC.ring (ringCont .ready vs)
  | some (.ready (.ring .r0ComputePub)) => True
  | _ => False

/-- Ring CTA `(r, 0)` has not yet run its round-1 compute segment (`r1ComputePub`). -/
def PreR1Seg (r : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | some (.ready (.ring .ready)) => True
  | some (.ready (.ring .r0ComputePub)) => True
  | some (.ready (.ring .r0Fence)) => True
  | some (.ready (.ring (.r0Branch _))) => True
  | some (.ready (.ring .r1Wait)) => True
  | some (.ready (.ring .r1PhaseArr)) => True
  | some (.ready (.ring .r1PhaseWait)) => True
  | some (.ready (.ring .r1ComputePub)) => True
  | some (.waiting h t k) =>
      ∃ s0 : RPC, (s0 = .ready ∨ s0 = .r0ComputePub ∨ s0 = .r0Fence ∨ s0 = .r0Branch Bool.false ∨
        s0 = .r0Branch Bool.true ∨ s0 = .r1Wait ∨ s0 = .r1PhaseArr ∨ s0 = .r1PhaseWait) ∧
        ringGroup r 0 s0 = some (h, t) ∧ k = fun vs => PC.ring (ringCont s0 vs)
  | _ => False

private theorem preR0Seg_implies_pendR0 {s : Config PC} {r : Fin 2}
    (h : PreR0Seg r (s.pc (ringAgent r 0))) : PendR0 s r 0 := by
  change PendR0C r 0 (s.pc (ringAgent r 0))
  cases hpc : s.pc (ringAgent r 0) with
  | none => rw [hpc] at h; exact h.elim
  | some c =>
    rw [hpc] at h
    cases c with
    | ready p =>
      cases p with
      | prod _ => exact h.elim
      | ring sr => cases sr <;> first | exact h.elim | rfl
    | waiting h' t' k' =>
      obtain ⟨hg, hk⟩ := h
      exact ⟨.ready, rfl, hg, hk⟩

private theorem footW_in_eq {x : Who} {p : PC} {r j : Fin 2} {k : Fin 2}
    (h : footW x p (inAddr r (2 * j + k)) = Bool.true) : x = .prod r j ∧ p = .prod .start := by
  rcases foot_roleW h with ⟨_, _, _, he⟩ | ⟨_, _, _, he⟩ | ⟨r', j', rfl, rfl, hsp, -, hdiv⟩ | ⟨_, _, _, _, he⟩
  · simp [inAddr, symmAddr] at he
  · simp [inAddr, outAddr] at he
  · simp only [inAddr, Space.global.injEq] at hsp hdiv
    obtain rfl : r = r' := Fin.ext hsp
    have hkj : (2 * j.1 + k.1) / 2 = j.1 := by fin_cases j <;> fin_cases k <;> decide
    obtain rfl : j = j' := Fin.ext (by omega)
    exact ⟨rfl, rfl⟩
  · simp [inAddr, counterAddr] at he

private theorem footW_symm_eq {x : Who} {p : PC} {r : Fin 2}
    (h : footW x p (symmAddr (peerOf r) (peerOf r)) = Bool.true) :
    x = .ring r 0 ∧ p = .ring .r0ComputePub := by
  rcases foot_roleW h with ⟨r', rfl, rfl, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, _, _, -, hreg, -⟩ | ⟨_, _, _, _, he⟩
  · simp only [symmAddr] at he
    have hrr : r = r' := by fin_cases r <;> fin_cases r' <;> simp_all [peerOf]
    exact ⟨by subst hrr; rfl, rfl⟩
  · simp [symmAddr, outAddr] at he
  · simp [symmAddr] at hreg
  · simp [symmAddr, counterAddr] at he

private theorem footW_out_eq {x : Who} {p : PC} {r : Fin 2}
    (h : footW x p (outAddr r 0) = Bool.true) : x = .ring r 0 ∧ p = .ring .r1ComputePub := by
  rcases foot_roleW h with ⟨_, _, _, he⟩ | ⟨r', rfl, rfl, he⟩ | ⟨_, _, _, _, -, hreg, -⟩ | ⟨_, _, _, _, he⟩
  · simp [outAddr, symmAddr] at he
  · simp only [outAddr, Addr.mk.injEq, Space.global.injEq] at he
    obtain rfl : r = r' := Fin.ext he.1
    exact ⟨rfl, rfl⟩
  · simp [outAddr] at hreg
  · simp [outAddr, counterAddr] at he

private theorem grp_writeAddr_not_payload {keep : Bool} {x : Who} {p : PC} {h : Emission} {t : List Emission}
    (hgp : grpOf keep x p = some (h, t)) {q : Addr}
    (hq : q.region = "gemm_out" ∨ q.region = "input" ∨ q.region = "symm" ∨ q.region = "output") :
    writeAddr h.event ≠ some q := by
  intro hw
  rcases grp_writeAddr_cases hgp (by simp) hw with
    ⟨_, _, _, _, he⟩ | ⟨_, _, _, _, he⟩ | ⟨_, _, _, _, he⟩ |
    ⟨_, _, _, _, he⟩ | ⟨_, _, _, _, he⟩ | ⟨_, _, _, _, he⟩ <;>
    (subst he; rcases hq with hq | hq | hq | hq <;>
      simp [counterAddr, readyAddr, rsCounterAddr, symmSignalAddr] at hq)

/-- Payload value invariant along every run of the 2-CTA/rank D4 ring consumer launch. -/
structure VInv (init : DistState) (s : Config PC) : Prop where
  gemm : ∀ r i : Nat, s.mem.cell (gemmAddr r i) = init.cell (gemmAddr r i)
  inp : ∀ r j : Fin 2, s.pc (prodAgent r j) ≠ some (.ready (.prod .start)) →
    ∀ k : Fin 2, s.mem.cell (inAddr r (2 * j + k)) = fp16Cell (gv init r (2 * j + k))
  sym : ∀ r : Fin 2, ¬ PreR0Seg r (s.pc (ringAgent r 0)) →
    s.mem.cell (symmAddr (peerOf r) (peerOf r)) =
      fp16Cell (gv init r (2 * peerOf r) + gv init r (2 * peerOf r + 1))
  out : ∀ r : Fin 2, ¬ PreR1Seg r (s.pc (ringAgent r 0)) →
    s.mem.cell (outAddr r 0) =
      fp16Cell ((gv init r (2 * r) + gv init r (2 * r + 1)) +
                (gv init (peerFin r) (2 * r) + gv init (peerFin r) (2 * r + 1)))

private theorem vinv_init (keep : Bool) (w : CellWrites) (init : DistState) :
    VInv init ((launch keep w).initial init) := by
  have hpc : ∀ x : Who, ((launch keep w).initial init).pc x.agent = some (.ready (startOf x)) := by
    intro x; simp only [Launch.initial, launch, who?_agent, Option.map_some]
  refine ⟨fun _ _ => rfl, fun r j h => ?_, fun r h => ?_, fun r h => ?_⟩
  · exact (h (hpc (.prod r j))).elim
  · exfalso; apply h; rw [show ringAgent r 0 = (Who.ring r 0).agent from rfl, hpc (.ring r 0)]; trivial
  · exfalso; apply h; rw [show ringAgent r 0 = (Who.ring r 0).agent from rfl, hpc (.ring r 0)]; trivial

private theorem ring_inputs_ready {keep : Bool} {init : DistState} {s : Config PC}
    (hh : HInv keep s) (hv : VInv init s) {r : Fin 2}
    (hnotpre : ¬ RingPreReadyC r 0 (s.pc (ringAgent r 0))) (j k : Fin 2) :
    s.mem.cell (inAddr r (2 * j + k)) = fp16Cell (gv init r (2 * j + k)) := by
  obtain ⟨w0, hw0⟩ := hh.ring_readyw r 0 hnotpre
  obtain ⟨j0, z, -, hz⟩ := hh.readyw_rdy r 0 w0 hw0
  obtain ⟨q, -, hq, hother⟩ := hh.plast r j0 z (.inl hz)
  have hrmw : ∃ q', At s.history q' (IsPRmw r j) := by
    by_cases heq : j = j0
    · exact ⟨q, heq ▸ hq⟩
    · obtain ⟨q', -, hq', -⟩ := hother j heq
      exact ⟨q', hq'⟩
  obtain ⟨q', hq'⟩ := hrmw
  have hnp : ¬ PendP keep s r j := fun hp => hh.pendP_none r j hp q' hq'
  have hne : s.pc (prodAgent r j) ≠ some (.ready (.prod .start)) := fun hpc => by
    apply hnp; change PendPC keep r j (s.pc (prodAgent r j)); rw [hpc]; trivial
  exact hv.inp r j hne k

private theorem ring_symm_ready {keep : Bool} {init : DistState} {s : Config PC}
    (hh : HInv keep s) (hv : VInv init s) {r : Fin 2}
    (hnotpre : ¬ RingPreR1WaitC r 0 (s.pc (ringAgent r 0))) :
    s.mem.cell (symmAddr r r) =
      fp16Cell (gv init (peerFin r) (2 * r) + gv init (peerFin r) (2 * r + 1)) := by
  obtain ⟨w0, hw0⟩ := hh.ring_r1wait r 0 hnotpre
  obtain ⟨srcPid, z, -, hz⟩ := hh.r1wait_sig0 r 0 w0 hw0
  obtain ⟨q, -, hq, hother⟩ := hh.r0last (peerFin r) srcPid z hz
  have hrmw : ∃ q', At s.history q' (IsRsRmw0 (peerFin r) 0) := by
    by_cases heq : (0 : Fin 2) = srcPid
    · exact ⟨q, heq ▸ hq⟩
    · obtain ⟨q', -, hq'⟩ := hother 0 heq
      exact ⟨q', hq'⟩
  obtain ⟨q', hq'⟩ := hrmw
  have hnp : ¬ PendR0 s (peerFin r) 0 := fun hp => hh.pendR0_none (peerFin r) 0 hp q' hq'
  have hns : ¬ PreR0Seg (peerFin r) (s.pc (ringAgent (peerFin r) 0)) := fun h => hnp (preR0Seg_implies_pendR0 h)
  have hsym := hv.sym (peerFin r) hns
  have hpp : peerOf (peerFin r) = (r : Nat) := by fin_cases r <;> decide
  simpa only [hpp] using hsym

private theorem vinv_step {keep : Bool} {w : CellWrites} {init : DistState} {s u : Config PC} {ch : Choice}
    (hu : UInv keep w s) (hg : GInv keep s) (hc : CInv keep s) (hh : HInv keep s) (hv : VInv init s)
    (st : step (launch keep w) s ch u) : VInv init u := by
  have ⟨_, hdom, hpend, _, harr⟩ := hu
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
    refine ⟨fun r i => ?_, fun r j hne k => ?_, fun r hnot => ?_, fun r hnot => ?_⟩
    · change mem.cell (gemmAddr r i) = _
      rw [seg_keep hI success (footW_gemm x p r i)]; exact hv.gemm r i
    · change mem.cell (inAddr r (2 * j + k)) = _
      by_cases hfw : footW x p (inAddr r (2 * j + k)) = Bool.true
      · obtain ⟨rfl, rfl⟩ := footW_in_eq hfw
        rw [prod_store keep r j hI success k, hv.gemm r (2 * j + k)]; rfl
      · have hff : footW x p (inAddr r (2 * j + k)) = Bool.false := Bool.eq_false_iff.mpr hfw
        rw [seg_keep hI success hff]
        apply hv.inp r j _ k
        intro hpc0
        by_cases hx' : x = .prod r j
        · subst hx'
          change s.pc (Who.prod r j).agent = _ at hpc0
          rw [atPC] at hpc0; cases hpc0
          have : footW (.prod r j) (.prod .start) (inAddr r (2 * j + k)) = Bool.true := by
            fin_cases r <;> fin_cases j <;> fin_cases k <;> decide
          rw [this] at hff; cases hff
        · have hne_ag : prodAgent r j ≠ x.agent := fun e => hx' (Who.agent_inj e.symm)
          change Function.update s.pc x.agent _ (prodAgent r j) ≠ _ at hne
          rw [Function.update_of_ne hne_ag] at hne
          exact hne hpc0
    · change mem.cell (symmAddr (peerOf r) (peerOf r)) = _
      by_cases hfw : footW x p (symmAddr (peerOf r) (peerOf r)) = Bool.true
      · obtain ⟨rfl, rfl⟩ := footW_symm_eq hfw
        rw [r0_store keep r hI success]
        have hnr : ¬ RingPreReadyC r 0 (s.pc (ringAgent r 0)) := by
          change ¬ RingPreReadyC r 0 (s.pc (Who.ring r 0).agent); rw [atPC]; intro h; exact h
        have hi0 := ring_inputs_ready hh hv hnr (peerFin r) 0
        have hi1 := ring_inputs_ready hh hv hnr (peerFin r) 1
        have hpf : (peerFin r : Nat) = peerOf r := by fin_cases r <;> decide
        simp only [hpf, Fin.val_zero, Fin.val_one, Nat.add_zero] at hi0 hi1
        rw [hi0, hi1, fp16Val_cell, fp16Val_cell]
      · have hff : footW x p (symmAddr (peerOf r) (peerOf r)) = Bool.false := Bool.eq_false_iff.mpr hfw
        rw [seg_keep hI success hff]
        apply hv.sym r
        intro hpre
        by_cases hx' : x = .ring r 0
        · subst hx'
          change ¬ PreR0Seg r (Function.update s.pc (ringAgent r 0) _ (ringAgent r 0)) at hnot
          rw [Function.update_self, hnx] at hnot
          cases p with
          | prod _ => exact hI.elim
          | ring sr =>
            change PreR0Seg r (s.pc (Who.ring r 0).agent) at hpre
            rw [atPC] at hpre
            cases sr with
            | ready =>
              apply hnot
              change PreR0Seg r (fixedNext (fun vs => PC.ring (ringCont .ready vs)) (ringGroup r 0 .ready)).cursor
              simp [fixedNext, Next.cursor, ringGroup, PreR0Seg]
            | r0ComputePub =>
              have : footW (.ring r 0) (.ring .r0ComputePub) (symmAddr (peerOf r) (peerOf r)) = Bool.true := by
                fin_cases r <;> decide
              rw [this] at hff; cases hff
            | _ => exact hpre.elim
        · have hne_ag : ringAgent r 0 ≠ x.agent := fun e => hx' (Who.agent_inj e.symm)
          change ¬ PreR0Seg r (Function.update s.pc x.agent _ (ringAgent r 0)) at hnot
          rw [Function.update_of_ne hne_ag] at hnot
          exact hnot hpre
    · change mem.cell (outAddr r 0) = _
      by_cases hfw : footW x p (outAddr r 0) = Bool.true
      · obtain ⟨rfl, rfl⟩ := footW_out_eq hfw
        rw [r1_store keep r hI success]
        have hnr : ¬ RingPreReadyC r 0 (s.pc (ringAgent r 0)) := by
          change ¬ RingPreReadyC r 0 (s.pc (Who.ring r 0).agent); rw [atPC]; intro h; exact h
        have hnw : ¬ RingPreR1WaitC r 0 (s.pc (ringAgent r 0)) := by
          change ¬ RingPreR1WaitC r 0 (s.pc (Who.ring r 0).agent); rw [atPC]; intro h; simp [RingPreR1WaitC, isPreR1Wait] at h
        have hi0 := ring_inputs_ready hh hv hnr r 0
        have hi1 := ring_inputs_ready hh hv hnr r 1
        have hsy := ring_symm_ready hh hv hnw
        simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at hi0 hi1
        rw [hi0, hi1, hsy, fp16Val_cell, fp16Val_cell, fp16Val_cell]
      · have hff : footW x p (outAddr r 0) = Bool.false := Bool.eq_false_iff.mpr hfw
        rw [seg_keep hI success hff]
        apply hv.out r
        intro hpre
        by_cases hx' : x = .ring r 0
        · subst hx'
          change ¬ PreR1Seg r (Function.update s.pc (ringAgent r 0) _ (ringAgent r 0)) at hnot
          rw [Function.update_self, hnx] at hnot
          cases p with
          | prod _ => exact hI.elim
          | ring sr =>
            change PreR1Seg r (s.pc (Who.ring r 0).agent) at hpre
            rw [atPC] at hpre
            cases sr with
            | ready =>
              apply hnot
              change PreR1Seg r (fixedNext (fun vs => PC.ring (ringCont .ready vs)) (ringGroup r 0 .ready)).cursor
              simp only [fixedNext, Next.cursor, ringGroup, PreR1Seg]; exact ⟨.ready, .inl rfl, rfl, rfl⟩
            | r0ComputePub =>
              apply hnot
              change PreR1Seg r (fixedNext (fun vs => PC.ring (ringCont .r0ComputePub vs)) (ringGroup r 0 .r0ComputePub)).cursor
              obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r 0
              change ringGroup r 0 .r0ComputePub = some (_, []) at hf
              rw [hf]; simp only [fixedNext, Next.cursor, PreR1Seg]
              exact ⟨.r0ComputePub, by simp, hf, rfl⟩
            | r0Fence =>
              apply hnot
              change PreR1Seg r (fixedNext (fun vs => PC.ring (ringCont .r0Fence vs)) (ringGroup r 0 .r0Fence)).cursor
              simp only [fixedNext, Next.cursor, ringGroup, PreR1Seg]
              exact ⟨.r0Fence, by simp, rfl, rfl⟩
            | r0Branch b =>
              apply hnot
              change PreR1Seg r (fixedNext (fun vs => PC.ring (ringCont (.r0Branch b) vs)) (ringGroup r 0 (.r0Branch b))).cursor
              cases b
              · simp only [fixedNext, Next.cursor, ringGroup, PreR1Seg]
                exact ⟨.r0Branch Bool.false, by simp, rfl, rfl⟩
              · simp only [fixedNext, Next.cursor, ringGroup, PreR1Seg]
                exact ⟨.r0Branch Bool.true, by simp, rfl, rfl⟩
            | r1Wait =>
              apply hnot
              change PreR1Seg r (fixedNext (fun vs => PC.ring (ringCont .r1Wait vs)) (ringGroup r 0 .r1Wait)).cursor
              simp only [fixedNext, Next.cursor, ringGroup, PreR1Seg]
              exact ⟨.r1Wait, by simp, rfl, rfl⟩
            | r1PhaseArr =>
              apply hnot
              change PreR1Seg r (fixedNext (fun vs => PC.ring (ringCont .r1PhaseArr vs)) (ringGroup r 0 .r1PhaseArr)).cursor
              simp only [fixedNext, Next.cursor, ringGroup, PreR1Seg]
              exact ⟨.r1PhaseArr, by simp, rfl, rfl⟩
            | r1PhaseWait =>
              apply hnot
              change PreR1Seg r (fixedNext (fun vs => PC.ring (ringCont .r1PhaseWait vs)) (ringGroup r 0 .r1PhaseWait)).cursor
              simp only [fixedNext, Next.cursor, ringGroup, PreR1Seg]
              exact ⟨.r1PhaseWait, by simp, rfl, rfl⟩
            | r1ComputePub =>
              have : footW (.ring r 0) (.ring .r1ComputePub) (outAddr r 0) = Bool.true := by
                fin_cases r <;> decide
              rw [this] at hff; cases hff
            | _ => exact hpre.elim
        · have hne_ag : ringAgent r 0 ≠ x.agent := fun e => hx' (Who.agent_inj e.symm)
          change ¬ PreR1Seg r (Function.update s.pc x.agent _ (ringAgent r 0)) at hnot
          rw [Function.update_of_ne hne_ag] at hnot
          exact hnot hpre
  | @fire a h t k final vs atPC owned events =>
    have hnext_c := cinv_step hu hg hc (.fire atPC owned events)
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur := harr x; rw [atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    have ht : t = [] := grpOf_tail_nil hgp; subst ht
    have keepP (q : Addr) (hq : q.region = "gemm_out" ∨ q.region = "input" ∨ q.region = "symm" ∨ q.region = "output") :
        final.mem.cell q = s.mem.cell q := by
      cases events with
      | cons _ _ _ hf tail => cases tail; exact fire_cell_ne hf (grp_writeAddr_not_payload hgp hq)
    refine ⟨fun r i => by rw [keepP _ (.inl rfl)]; exact hv.gemm r i,
      fun r j hne k => ?_, fun r hnot => ?_, fun r hnot => ?_⟩
    · rw [keepP _ (.inr (.inl rfl))]
      apply hv.inp r j _ k
      intro hpc0
      by_cases hx' : x = .prod r j
      · subst hx'
        change s.pc (Who.prod r j).agent = _ at hpc0
        rw [atPC] at hpc0; cases hpc0
      · have hne_ag : prodAgent r j ≠ x.agent := fun e => hx' (Who.agent_inj e.symm)
        change Function.update s.pc x.agent _ (prodAgent r j) ≠ _ at hne
        rw [Function.update_of_ne hne_ag] at hne
        exact hne hpc0
    · rw [keepP _ (.inr (.inr (.inl rfl)))]
      apply hv.sym r
      intro hpre
      by_cases hx' : x = .ring r 0
      · subst hx'
        change ¬ PreR0Seg r (Function.update s.pc (ringAgent r 0) _ (ringAgent r 0)) at hnot
        rw [Function.update_self] at hnot
        change PreR0Seg r (s.pc (Who.ring r 0).agent) at hpre
        rw [atPC] at hpre
        obtain ⟨hg0, hk0⟩ := hpre
        cases p with
        | prod _ => cases hgp
        | ring sr =>
          rcases ringGroup_stage_inj r 0 hgp hg0 hk0 with rfl | ⟨_, h2⟩ | ⟨_, h2⟩
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR0Seg])
          · cases h2
          · cases h2
      · have hne_ag : ringAgent r 0 ≠ x.agent := fun e => hx' (Who.agent_inj e.symm)
        change ¬ PreR0Seg r (Function.update s.pc x.agent _ (ringAgent r 0)) at hnot
        rw [Function.update_of_ne hne_ag] at hnot
        exact hnot hpre
    · rw [keepP _ (.inr (.inr (.inr rfl)))]
      apply hv.out r
      intro hpre
      by_cases hx' : x = .ring r 0
      · subst hx'
        change ¬ PreR1Seg r (Function.update s.pc (ringAgent r 0) _ (ringAgent r 0)) at hnot
        rw [Function.update_self] at hnot
        change PreR1Seg r (s.pc (Who.ring r 0).agent) at hpre
        rw [atPC] at hpre
        obtain ⟨s0, hs0, hg0, hk0⟩ := hpre
        cases p with
        | prod _ => cases hgp
        | ring sr =>
          have hsr : sr = .ready ∨ sr = .r0ComputePub ∨ sr = .r0Fence ∨ sr = .r0Branch Bool.false ∨
              sr = .r0Branch Bool.true ∨ sr = .r1Wait ∨ sr = .r1PhaseArr ∨ sr = .r1PhaseWait := by
            rcases ringGroup_stage_inj r 0 hgp hg0 hk0 with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩
            · exact hs0
            · simp
            · simp
          rcases hsr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR1Seg])
          · cases hvs : ringCont .r0ComputePub vs with
            | r0Fence | r0Branch _ => exact hnot (by simp [stagesOf, ringPC, localStages, hvs, PreR1Seg])
            | stuck =>
              exfalso
              exact hnext_c.noStuck (.ring r 0) (.ring .stuck)
                (by simp [Function.update_self, stagesOf, ringPC, localStages, hvs]) trivial
            | ready | r0ComputePub | r1Wait | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done =>
              simp [ringCont] at hvs
              split_ifs at hvs
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR1Seg])
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR1Seg])
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR1Seg])
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR1Seg])
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR1Seg])
          · exact hnot (by simp [stagesOf, ringPC, localStages, ringCont, PreR1Seg])
      · have hne_ag : ringAgent r 0 ≠ x.agent := fun e => hx' (Who.agent_inj e.symm)
        change ¬ PreR1Seg r (Function.update s.pc x.agent _ (ringAgent r 0)) at hnot
        rw [Function.update_of_ne hne_ag] at hnot
        exact hnot hpre
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

theorem vinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyClear init) (hs : SymmSignalClear init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : VInv init f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f →
      UInv keep w s → GInv keep s → CInv keep s → HInv keep s → VInv init s → VInv init f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ _ _ _ hv => hv
    | cons st _ ih =>
      intro hu hg hc hh hv
      exact ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st)
        (hinv_step hu hg hc hh st) (vinv_step hu hg hc hh hv st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart)
    (cinv_init keep w init hz hrs) (hinv_init keep w init hr hs) (vinv_init keep w init)

/-! ### `RingPost` and `ImplementsAll` directly on `output` -/

/-- Ring reduction order for destination rank `r`: local contribution first (`r`), then
peer contribution (`peerFin r`) loaded from `symm[r]` as `bias_ptr` in round 1. -/
def ringOrder (r : Fin 2) (_ : Fin 1 × Fin 1) : ReduceOrder (Fin 2) :=
  .add (.input r) (.input (peerFin r))

/-- Canonical `(0 + 1)` reduction order. -/
def canonOrder (_ : Fin 2) (_ : Fin 1 × Fin 1) : ReduceOrder (Fin 2) :=
  .add (.input 0) (.input 1)

/-- The model `gemm_out` cells as the `(ranks × tokens × topk × cols)` input to `Reference.output`. -/
def rowsOf (init : DistState) : Fin 2 → Fin 2 → Fin 2 → Fin 1 → ℝ :=
  fun r tok slot _ => gv init r (2 * tok.1 + slot.1)

private theorem ringOrder_covers (r : Fin 2) (tc : Fin 1 × Fin 1) : (ringOrder r tc).Covers := by
  fin_cases r
  · exact ⟨by simp [ringOrder, peerFin, ReduceOrder.leaves], fun x => by fin_cases x <;> simp [ringOrder, peerFin, ReduceOrder.leaves]⟩
  · exact ⟨by simp [ringOrder, peerFin, ReduceOrder.leaves], fun x => by fin_cases x <;> simp [ringOrder, peerFin, ReduceOrder.leaves]⟩

private theorem canonOrder_covers (r : Fin 2) (tc : Fin 1 × Fin 1) : (canonOrder r tc).Covers :=
  ⟨by simp [canonOrder, ReduceOrder.leaves], fun x => by fin_cases x <;> simp [canonOrder, ReduceOrder.leaves]⟩

theorem ref_ringOrder_eq (init : DistState) (r : Fin 2) :
    Reference.output ringOrder (rowsOf init) r (0, 0) =
      (gv init r (2 * r) + gv init r (2 * r + 1)) +
      (gv init (peerFin r) (2 * r) + gv init (peerFin r) (2 * r + 1)) := by
  rw [Reference.output_of_covers _ _ _ _ _ (ringOrder_covers r (0, 0))]
  fin_cases r <;> (simp [rowsOf, peerFin, Fin.sum_univ_two, finProdFinEquiv]; try ring)

theorem ref_canonOrder_eq (init : DistState) (r : Fin 2) :
    Reference.output canonOrder (rowsOf init) r (0, 0) =
      (gv init r (2 * r) + gv init r (2 * r + 1)) +
      (gv init (peerFin r) (2 * r) + gv init (peerFin r) (2 * r + 1)) := by
  rw [Reference.output_of_covers _ _ _ _ _ (canonOrder_covers r (0, 0))]
  fin_cases r <;> (simp [rowsOf, peerFin, Fin.sum_univ_two, finProdFinEquiv]; try ring)

/-- **Direct-output postcondition (`RingPost`):** on every finished run, rank `r`'s kernel
`output[0]` cell (written directly by `reduceTopkBiasBody` in round `rid = 1`, with NO
post-kernel `torch.sum`) equals the exact FP16 sum of rank `r` and peer `peerFin r`'s
top-k rows, and its real reading matches `Reference.output` in both ring order and
canonical `(0 + 1)` order. -/
def RingPost (init : DistState) (f : Config PC) : Prop :=
  (∀ r : Fin 2, f.mem.cell (outAddr r 0) =
    fp16Cell ((gv init r (2 * r) + gv init r (2 * r + 1)) +
              (gv init (peerFin r) (2 * r) + gv init (peerFin r) (2 * r + 1)))) ∧
  (∀ r : Fin 2, fp16Val (f.mem.cell (outAddr r 0)) =
    Reference.output ringOrder (rowsOf init) r (0, 0)) ∧
  (∀ r : Fin 2, fp16Val (f.mem.cell (outAddr r 0)) =
    Reference.output canonOrder (rowsOf init) r (0, 0))

/-- **`ImplementsAll` against `Reference.output` directly on the ring kernel's `output`.** -/
theorem ring_implements_all {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyZero init) (hs : SymmSignalZero init)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (launch keep w) init (RingPost init) := by
  refine ⟨ring_safe hstart hz hrs hr hs fsrc wsrc, fun sched f run hdone => ?_⟩
  have hv := vinv_run hstart hz hrs (readyClear_of_zero hr) (symmSignalClear_of_zero hs) run
  have hout : ∀ r : Fin 2, f.mem.cell (outAddr r 0) =
      fp16Cell ((gv init r (2 * r) + gv init r (2 * r + 1)) +
                (gv init (peerFin r) (2 * r) + gv init (peerFin r) (2 * r + 1))) := fun r =>
    hv.out r (by rw [hdone.1 (ringAgent r 0)]; intro h; exact h)
  refine ⟨hout, fun r => ?_, fun r => ?_⟩
  · rw [hout r, fp16Val_cell, ref_ringOrder_eq]
  · rw [hout r, fp16Val_cell, ref_canonOrder_eq]

private theorem gv_ringInstalled (s : DistState) (r i : Nat) :
    gv (ringInstalled s) r i = gv s r i := by
  simp only [gv, ringInstalled, rsCounterInstalled, symmSignalInstalled]
  repeat rw [DistState.cell_putCell_ne _ (by simp [gemmAddr, counterAddr, readyAddr, symmSignalAddr, rsCounterAddr])]

/-- **From the host's `.of .int 0` first-call state (`moe_reduce_rs.py:922–924`).**
Proves that the four signed host installs (`counter`, `ready`, `symm_signal`, `rs_counter`)
succeed with `.ok (ringInstalled s)` and concludes both `ImplementsAll` against `RingPost s`
and `Completes`. -/
theorem ring_implements_all_host {keep : Bool} {w : CellWrites} (s : DistState)
    (hc : ∀ r : Fin 2, s.cell (counterAddr r) = .of .int 0)
    (hr : ∀ r : Fin 2, s.cell (readyAddr r) = .of .int 0)
    (hsym : ∀ r seg : Fin 2, s.cell (symmSignalAddr r seg) = .of .int 0)
    (hrs : ∀ r seg : Fin 2, s.cell (rsCounterAddr r seg) = .of .int 0)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (s.view x.agent))
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ringHostInstall s = .ok (ringInstalled s) ∧
    ImplementsAll (launch keep w) (ringInstalled s) (RingPost s) ∧
    Completes (launch keep w) (ringInstalled s) := by
  obtain ⟨hst, hcz, hrz, hsz, hrsz⟩ := ringInstalled_premises (keep := keep) s hstart
  have hpost : RingPost (ringInstalled s) = RingPost s := by
    have eg : gv (ringInstalled s) = gv s := funext fun r => funext fun i => gv_ringInstalled s r i
    unfold RingPost rowsOf; rw [eg]
  exact ⟨ringHostInstall_eq s hc hr hsym hrs,
    hpost ▸ ring_implements_all hst hcz hrsz hrz hsz fsrc wsrc,
    ring_completes hst hcz hrsz (readyClear_of_zero hrz) (symmSignalClear_of_zero hsz) fsrc wsrc⟩

/-- **Concrete first-call witness (`firstCall_implements_all`).**
Discharges every premise together on `ringInstalled firstCall` for both `keep = false`
(ordinary) and `keep = true` (persistent). -/
theorem firstCall_implements_all (keep : Bool) (w : CellWrites)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (launch keep w) (ringInstalled firstCall) (RingPost firstCall) ∧
    Completes (launch keep w) (ringInstalled firstCall) :=
  (ring_implements_all_host firstCall (fun _ => rfl) (fun _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    (firstCall_hstart keep) fsrc wsrc).2

/-! ### Non-zero GEMM payload concrete witness -/

/-- Concrete host state with distinct non-zero FP16 GEMM payloads:
rank 0 `gemm_out = [2, 3, 5, 7]`, rank 1 `gemm_out = [11, 13, 17, 19]`, all signal cells `.of .int 0`. -/
def nonzeroCall : DistState where
  numRanks := 2
  cell
    | ⟨.global 0, ⟨"gemm_out"⟩, 0⟩ => fp16Cell 2
    | ⟨.global 0, ⟨"gemm_out"⟩, 1⟩ => fp16Cell 3
    | ⟨.global 0, ⟨"gemm_out"⟩, 2⟩ => fp16Cell 5
    | ⟨.global 0, ⟨"gemm_out"⟩, 3⟩ => fp16Cell 7
    | ⟨.global 1, ⟨"gemm_out"⟩, 0⟩ => fp16Cell 11
    | ⟨.global 1, ⟨"gemm_out"⟩, 1⟩ => fp16Cell 13
    | ⟨.global 1, ⟨"gemm_out"⟩, 2⟩ => fp16Cell 17
    | ⟨.global 1, ⟨"gemm_out"⟩, 3⟩ => fp16Cell 19
    | _ => .of .int 0
  context := firstCall.context

private theorem nonzeroCall_hstart (keep : Bool) :
    ∀ x : Who, Inv keep x (startOf x) (nonzeroCall.view x.agent) := by
  intro x
  have hmem := inv_memFree keep x (startOf x)
  have hsame : DistState.SameLocal x.agent firstCall nonzeroCall := by
    unfold DistState.SameLocal; cases x <;> rfl
  exact hmem.sameLocal hsame (firstCall_hstart keep x)

/-- **Non-zero payload witness (`nonzero_implements_all`):**
On `nonzeroCall` (rank 0 `[2, 3, 5, 7]`, rank 1 `[11, 13, 17, 19]`), every finished run
leaves `output[0] = 29` (`(2+3)+(11+13)`) on rank 0 and `output[0] = 48` (`(5+7)+(17+19)`)
on rank 1, matching `Reference.output` and proving the payload equations are non-trivial. -/
theorem nonzero_implements_all (keep : Bool) (w : CellWrites)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (launch keep w) (ringInstalled nonzeroCall)
      (fun f => fp16Val (f.mem.cell (outAddr 0 0)) = 29 ∧
                fp16Val (f.mem.cell (outAddr 1 0)) = 48 ∧
                RingPost nonzeroCall f) ∧
    Completes (launch keep w) (ringInstalled nonzeroCall) := by
  obtain ⟨_, ⟨hsafe, hpost⟩, hcomp⟩ :=
    ring_implements_all_host (keep := keep) (w := w) nonzeroCall
      (fun r => by fin_cases r <;> rfl) (fun r => by fin_cases r <;> rfl)
      (fun r seg => by fin_cases r <;> fin_cases seg <;> rfl)
      (fun r seg => by fin_cases r <;> fin_cases seg <;> rfl)
      (nonzeroCall_hstart keep) fsrc wsrc
  refine ⟨⟨hsafe, fun sched f run hdone => ?_⟩, hcomp⟩
  have hp := hpost sched f run hdone
  refine ⟨?_, ?_, hp⟩
  · have h0 := hp.1 0; simp only [Fin.val_zero] at h0
    rw [h0, fp16Val_cell]
    change ((fp16Val (fp16Cell 2) + fp16Val (fp16Cell 3)) +
            (fp16Val (fp16Cell 11) + fp16Val (fp16Cell 13))) = 29
    simp only [fp16Val_cell]; norm_num
  · have h1 := hp.1 1; simp only [Fin.val_one] at h1
    rw [h1, fp16Val_cell]
    change ((fp16Val (fp16Cell 17) + fp16Val (fp16Cell 19)) +
            (fp16Val (fp16Cell 5) + fp16Val (fp16Cell 7))) = 48
    simp only [fp16Val_cell]; norm_num

#axiomsClean ring_no_fault
#axiomsClean ring_safe
#axiomsClean vinv_run
#axiomsClean ring_implements_all
#axiomsClean ring_implements_all_host
#axiomsClean firstCall_implements_all
#axiomsClean nonzero_implements_all
#print_trust_assumptions ring_implements_all
#print_trust_assumptions ring_implements_all_host
#print_trust_assumptions firstCall_implements_all
#print_trust_assumptions nonzero_implements_all

end
end VeriTile.Bench.MoeReduceRS.RingConsumerImplements

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.RingConsumerImplements.ring_implements_all ⊆
  [VeriTile.Bench.MoeReduceRS.RingConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.RingConsumerImplements.RingPost,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.CounterZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.PC,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.ReadyZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.RsCounterZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.SymmSignalZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.launch,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.startOf,
   VeriTile.Dist.Assumption.d4_ring_signal_fence_cumulative,
   VeriTile.Dist.Assumption.d4_ring_signal_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.view, VeriTile.Dist.ImplementsAll]
