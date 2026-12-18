import bench.tilelang.deepep_v1_combine.CombineContract

/-! # Unconditional Kernel-Checked Safety, DRF, Liveness, and `ImplementsAll` Proofs

Proves unconditionally in the Lean kernel (zero `#guard`-conditional hypotheses) on the full
7-agent, two-rank (`WORLD_SIZE = 2`), singleton-event K28 combine launch
`twoRankCombineLaunch repairedVariant`:

1. `twoRankCombine_noFault`: every reachable configuration is fault-free (`¬ Fault`);
2. `twoRankCombine_drf`: every reachable execution is data-race free (`DRF`), chaining
   program-order and `SyncEdge.hb_of_readsFrom` edges across both the intra-CTA G3 (`#636`)
   shared-array handoffs (`shared_channel_tail_idx`, `warp_retired`) and the cross-rank `sys`
   tail & G2(a) head handoffs (`channel_tail_idx`, `channel_head_idx`);
3. `twoRankCombine_safe`: `Safe (twoRankCombineLaunch repairedVariant) initialCombineState`;
4. `twoRankCombine_all_complete_runs_unconditional`: every reachable `Complete` configuration
   observes `expectedCombineObs` and satisfies `combineOfState final.mem = moeCombine twoRankOrder twoRankBack`;
5. `twoRankCombine_implementsAll`: `ImplementsAll (twoRankCombineLaunch repairedVariant)
   initialCombineState (fun f => observe combineObs f = expectedCombineObs ∧
     combineOfState f.mem = moeCombine twoRankOrder twoRankBack)`;
6. `twoRankCombine_completes`: `Completes (twoRankCombineLaunch repairedVariant) initialCombineState`;
7. `twoRankCombine_canCompleteFromEveryPrefix`: `CanCompleteFromEveryPrefix
   (twoRankCombineLaunch repairedVariant) initialCombineState` (every reachable finite prefix
   admits a finite continuation to completion without deadlock).
-/
namespace VeriTile.Bench.TileScaleDeepEPV1Combine.Proofs

open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Kernels
open VeriTile.Bench.TileScaleDeepEPV1Combine.Contract

private abbrev L := twoRankCombineLaunch repairedVariant

/-! ## Section 1: Program-Order & Reads-From Happens-Before Subset (`SimpleHB`) -/

private def SimpleDirectHB (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
     (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c, m) ∧
       ReadsFrom h i j c ∧ SyncEdge L.reach p a b))

private abbrev SimpleHB (h : History) (p : Addr) := Relation.TransGen (SimpleDirectHB h p)

private theorem simpleDirectHB_to_directHB {h : History} {p : Addr} {i j : Nat}
    (e : SimpleDirectHB h p i j) : DirectHB L h p i j := by
  obtain ⟨x, y, hx, hy, lt, hpo | hsync⟩ := e
  · exact ⟨x, y, hx, hy, lt, Or.inl hpo⟩
  · exact ⟨x, y, hx, hy, lt, Or.inr (Or.inr (Or.inr (Or.inl hsync)))⟩

private theorem simpleHB_to_hb {h : History} {p : Addr} {i j : Nat}
    (e : SimpleHB h p i j) : HB L h p i j := by
  induction e with
  | single d => exact .single (simpleDirectHB_to_directHB d)
  | tail _ d ih => exact .tail ih (simpleDirectHB_to_directHB d)

private theorem simpleDirectHB_append {h : History} {p : Addr} {i j : Nat}
    (e : SimpleDirectHB h p i j) (occ : Occurrence) : SimpleDirectHB (h ++ [occ]) p i j := by
  obtain ⟨x, y, hx, hy, lt, body⟩ := e
  have hix : i < h.length := by
    by_contra hge; simp [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hx
  have hjy : j < h.length := by
    by_contra hge; simp [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy
  refine ⟨x, y, by rw [List.getElem?_append_left hix]; exact hx,
    by rw [List.getElem?_append_left hjy]; exact hy, lt, ?_⟩
  rcases body with hpo | ⟨a, b, c, m, hax, hby, hrel, hrf, hedge⟩
  · exact Or.inl hpo
  · refine Or.inr ⟨a, b, c, m, hax, hby, hrel, ?_, hedge⟩
    obtain ⟨hlt, hext, hnb⟩ := hrf
    refine ⟨hlt, fun k z hik hkj hkz => ?_, hnb⟩
    have hkh : k < h.length := Nat.lt_trans hkj hjy
    rw [List.getElem?_append_left hkh] at hkz
    exact hext k z hik hkj hkz

private theorem simpleHB_append {h : History} {p : Addr} {i j : Nat}
    (e : SimpleHB h p i j) (occ : Occurrence) : SimpleHB (h ++ [occ]) p i j := by
  induction e with
  | single d => exact .single (simpleDirectHB_append d occ)
  | tail _ d ih => exact .tail ih (simpleDirectHB_append d occ)

private def NoWriteAfter (h : History) (i : Nat) (q : Addr) : Prop :=
  ∀ k z, i < k → k < h.length → h[k]? = some z → ∀ kd m, z.access q kd m → kd.writes = Bool.false

private theorem noWriteAfter_append {h : History} {i : Nat} {q : Addr} {occ : Occurrence}
    (hnw : NoWriteAfter h i q) (hocc : ∀ kd m, occ.access q kd m → kd.writes = Bool.false) :
    NoWriteAfter (h ++ [occ]) i q := by
  intro k z hik hk hkz kd m hacc
  by_cases hlt : k < h.length
  · rw [List.getElem?_append_left hlt] at hkz
    exact hnw k z hik hlt hkz kd m hacc
  · have heq : k = h.length := by simp at hk; omega
    subst heq; simp at hkz; subst hkz
    exact hocc kd m hacc

private theorem noWriteAfter_self (h : History) (occ : Occurrence) (q : Addr) :
    NoWriteAfter (h ++ [occ]) h.length q := by
  intro k _ hik hk
  simp at hk; omega

private theorem simpleHB_po {h : History} {p : Addr} {i : Nat} {a : Agent}
    {x y : Occurrence} (hi : i < h.length) (hx : h[i]? = some x)
    (hxa : x.program? = some a) (hya : y.program? = some a) :
    SimpleHB (h ++ [y]) p i h.length :=
  .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx,
    by simp, hi, Or.inl ⟨a, hxa, hya⟩⟩

private theorem simpleHB_sync {h : History} {p q : Addr} {i : Nat}
    {a b : Agent} {mRel : Mode} {evRel evAcq : Event} {x y : Occurrence}
    (hi : i < h.length) (hx : h[i]? = some x)
    (hxe : x.event? = some (a, evRel)) (hye : y.event? = some (b, evAcq))
    (hrel : evRel.releaseOf? = some (.word q, mRel))
    (hnw : NoWriteAfter h i q)
    (hedge : SyncEdge L.reach p (a, evRel) (b, evAcq)) :
    SimpleHB (h ++ [y]) p i h.length := by
  refine .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx,
    by simp, hi, Or.inr ⟨(a, evRel), (b, evAcq), .word q, mRel, hxe, hye, hrel, ?_, hedge⟩⟩
  refine ⟨hi, fun k z hik hkj hkz => ?_, by simp [Counter.IsBarrier]⟩
  rw [List.getElem?_append_left hkj] at hkz
  intro kd m hacc hw
  have hf := hnw k z hik hkj hkz kd m hacc
  rw [hf] at hw; cases hw

/-! ## Section 2: Single-Frontier Channel Tracking & Reachable Invariant -/

private def AgentState (a : Agent) (s : Config PC) (n : Nat) (cap : Option MemCell) : Prop :=
  n ≤ (combineScript repairedVariant a).length ∧
  (s.pc a = some (.ready (n, cap)) ∨
   (∃ (hn : n < (combineScript repairedVariant a).length),
     s.pc a = some (.waiting (((combineScript repairedVariant a)[n]'hn) cap) []
       fun vs => (n + 1, match vs with | [some x] => some x | _ => cap))) ∨
   (n = (combineScript repairedVariant a).length ∧ s.pc a = none))

private structure MemMatches (mem : DistState) (s1 w0 r1 r2 s0 u0 u1 : Nat) : Prop where
  head0 : mem.cell (channelHead 0) = .of .nat (if w0 ≥ 9 then 2 else if w0 ≥ 5 then 1 else 0)
  tail0 : mem.cell (channelTail 0) = .of .nat (if s1 ≥ 6 then 2 else if s1 ≥ 3 then 1 else 0)
  stail0 : mem.cell (sharedTail 0) = .of .nat (if w0 ≥ 7 then 2 else if w0 ≥ 2 then 1 else 0)
  whead0 : mem.cell (warpHead 0) = .of .nat (if r2 ≥ 4 then 2 else if r1 ≥ 4 then 1 else 0)
  wret0 : mem.cell (warpRetired 0) = .of .nat (if r2 ≥ 5 then 2 else if r1 ≥ 5 then 1 else 0)
  slot0 : mem.cell (channelSlot 0) = .of .nat (if s1 ≥ 5 then 5 else if s1 ≥ 2 then 3 else 99)
  out00 : mem.cell (recvOut 0 0) = .of .nat (if r1 ≥ 3 then 4 else 99)
  out01 : mem.cell (recvOut 0 1) = .of .nat (if r2 ≥ 3 then 5 else 99)
  head1 : mem.cell (channelHead 1) = .of .nat (if u0 ≥ 4 then 1 else 0)
  tail1 : mem.cell (channelTail 1) = .of .nat (if s0 ≥ 3 then 1 else 0)
  stail1 : mem.cell (sharedTail 1) = .of .nat (if u0 ≥ 2 then 1 else 0)
  whead1 : mem.cell (warpHead 1) = .of .nat (if u1 ≥ 5 then 1 else 0)
  wret1 : mem.cell (warpRetired 1) = .of .nat (if u1 ≥ 6 then 1 else 0)
  slot1 : mem.cell (channelSlot 1) = .of .nat (if s0 ≥ 2 then 2 else 99)
  out10 : mem.cell (recvOut 1 0) = .of .nat (if u1 ≥ 3 then 8 else 99)
  out11 : mem.cell (recvOut 1 1) = .of .nat (if u1 ≥ 4 then 6 else 99)

private structure PhaseOrder (s1 w0 r1 r2 s0 u0 u1 : Nat) : Prop where
  w0_1 : w0 ≥ 1 → s1 ≥ 3
  r1_1 : r1 ≥ 1 → w0 ≥ 2
  w0_3 : w0 ≥ 3 → r1 ≥ 5
  s1_4 : s1 ≥ 4 → w0 ≥ 5
  w0_6 : w0 ≥ 6 → s1 ≥ 6
  r2_1 : r2 ≥ 1 → w0 ≥ 7
  w0_8 : w0 ≥ 8 → r2 ≥ 5
  u0_1 : u0 ≥ 1 → s0 ≥ 3
  u1_1 : u1 ≥ 1 → u0 ≥ 2
  u0_3 : u0 ≥ 3 → u1 ≥ 6

/-- Single-frontier stage for Channel `1 → 0` (`channelSlot 0`, values `0..16`). -/
private def stage0 (s1 w0 r1 r2 : Nat) : Nat :=
  if r2 ≥ 2 then 16
  else if r2 ≥ 1 then 15
  else if w0 ≥ 7 then 14
  else if w0 ≥ 6 then 13
  else if s1 ≥ 6 then 12
  else if s1 ≥ 5 then 11
  else if s1 ≥ 4 then 10
  else if w0 ≥ 5 then 9
  else if w0 ≥ 3 then 8
  else if r1 ≥ 5 then 7
  else if r1 ≥ 2 then 6
  else if r1 ≥ 1 then 5
  else if w0 ≥ 2 then 4
  else if w0 ≥ 1 then 3
  else if s1 ≥ 3 then 2
  else if s1 ≥ 2 then 1
  else 0

/-- Single-frontier stage for Channel `0 → 1` (`channelSlot 1`, values `0..6`). -/
private def stage1 (s0 u0 u1 : Nat) : Nat :=
  if u1 ≥ 2 then 6
  else if u1 ≥ 1 then 5
  else if u0 ≥ 2 then 4
  else if u0 ≥ 1 then 3
  else if s0 ≥ 3 then 2
  else if s0 ≥ 2 then 1
  else 0

/-- Frontier witness for `stage0`: every prior access to `channelSlot 0` happens-before (or equals)
the single frontier index `i`, and `h[i]?` is the exact frontier event of that stage. -/
private def Frontier0 (h : History) (st : Nat) : Prop :=
  match st with
  | 0 => ∀ (k : Nat) z kd m, h[k]? = some z → ¬ z.access (channelSlot 0) kd m
  | 16 => True
  | _ => ∃ i < h.length, ∃ x, h[i]? = some x ∧
      (∀ (k : Nat) z kd m, h[k]? = some z → z.access (channelSlot 0) kd m →
        k = i ∨ SimpleHB h (channelSlot 0) k i) ∧
      match st with
      | 1 | 10 | 11 => x.program? = some sender1
      | 2 => x.event? = some (sender1, .access .store (channelTail 0) (.atomic .sys .release)) ∧
             NoWriteAfter h i (channelTail 0)
      | 3 | 8 | 13 => x.program? = some recvW0_0
      | 4 => x.event? = some (recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release)) ∧
             NoWriteAfter h i (sharedTail 0)
      | 5 | 6 => x.program? = some recvW1_0
      | 7 => x.event? = some (recvW1_0, .access .store (warpRetired 0) (.atomic .cta .release)) ∧
             NoWriteAfter h i (warpRetired 0)
      | 9 => x.event? = some (recvW0_0, .access .store (channelHead 0) (.atomic .sys .release)) ∧
             NoWriteAfter h i (channelHead 0)
      | 12 => x.event? = some (sender1, .access .store (channelTail 0) (.atomic .sys .release)) ∧
              NoWriteAfter h i (channelTail 0)
      | 14 => x.event? = some (recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release)) ∧
              NoWriteAfter h i (sharedTail 0)
      | 15 => x.program? = some recvW2_0
      | _ => True

/-- Frontier witness for `stage1` (`channelSlot 1`). -/
private def Frontier1 (h : History) (st : Nat) : Prop :=
  match st with
  | 0 => ∀ (k : Nat) z kd m, h[k]? = some z → ¬ z.access (channelSlot 1) kd m
  | 6 => True
  | _ => ∃ i < h.length, ∃ x, h[i]? = some x ∧
      (∀ (k : Nat) z kd m, h[k]? = some z → z.access (channelSlot 1) kd m →
        k = i ∨ SimpleHB h (channelSlot 1) k i) ∧
      match st with
      | 1 => x.program? = some sender0
      | 2 => x.event? = some (sender0, .access .store (channelTail 1) (.atomic .sys .release)) ∧
             NoWriteAfter h i (channelTail 1)
      | 3 => x.program? = some recvW0_1
      | 4 => x.event? = some (recvW0_1, .access .store (sharedTail 1) (.atomic .cta .release)) ∧
             NoWriteAfter h i (sharedTail 1)
      | 5 => x.program? = some recvW1_1
      | _ => True

private def isSysSyncAddr (p : Addr) : Prop :=
  p = channelHead 0 ∨ p = channelTail 0 ∨ p = channelHead 1 ∨ p = channelTail 1

private def isCta0SyncAddr (p : Addr) : Prop :=
  p = sharedTail 0 ∨ p = warpHead 0 ∨ p = warpRetired 0

private def isCta1SyncAddr (p : Addr) : Prop :=
  p = sharedTail 1 ∨ p = warpHead 1 ∨ p = warpRetired 1

private def isPlainAddr (p : Addr) : Prop :=
  p = channelSlot 0 ∨ p = channelSlot 1 ∨
  p = recvOut 0 0 ∨ p = recvOut 0 1 ∨ p = recvOut 1 0 ∨ p = recvOut 1 1

private def AccessWellTyped (occ : Occurrence) : Prop :=
  ∀ p kd m, occ.access p kd m →
    (isSysSyncAddr p ∧ ∃ o, m = .atomic .sys o) ∨
    (isCta0SyncAddr p ∧ occ.owner.cta? = some (recvCta 0) ∧ ∃ o, m = .atomic .cta o) ∨
    (isCta1SyncAddr p ∧ occ.owner.cta? = some (recvCta 1) ∧ ∃ o, m = .atomic .cta o) ∨
    (isPlainAddr p ∧ m = .plain)

private structure HistInv (h : History) (s1 w0 r1 r2 s0 u0 u1 : Nat) : Prop where
  wellTyped : ∀ (k : Nat) occ, h[k]? = some occ → AccessWellTyped occ
  out00_uniq : ∀ (i j : Nat) x y kd1 kd2 m1 m2, h[i]? = some x → h[j]? = some y →
    x.access (recvOut 0 0) kd1 m1 → y.access (recvOut 0 0) kd2 m2 → i = j
  out00_none : r1 < 3 → ∀ (k : Nat) x kd m, h[k]? = some x → ¬ x.access (recvOut 0 0) kd m
  out01_uniq : ∀ (i j : Nat) x y kd1 kd2 m1 m2, h[i]? = some x → h[j]? = some y →
    x.access (recvOut 0 1) kd1 m1 → y.access (recvOut 0 1) kd2 m2 → i = j
  out01_none : r2 < 3 → ∀ (k : Nat) x kd m, h[k]? = some x → ¬ x.access (recvOut 0 1) kd m
  out10_uniq : ∀ (i j : Nat) x y kd1 kd2 m1 m2, h[i]? = some x → h[j]? = some y →
    x.access (recvOut 1 0) kd1 m1 → y.access (recvOut 1 0) kd2 m2 → i = j
  out10_none : u1 < 3 → ∀ (k : Nat) x kd m, h[k]? = some x → ¬ x.access (recvOut 1 0) kd m
  out11_uniq : ∀ (i j : Nat) x y kd1 kd2 m1 m2, h[i]? = some x → h[j]? = some y →
    x.access (recvOut 1 1) kd1 m1 → y.access (recvOut 1 1) kd2 m2 → i = j
  out11_none : u1 < 4 → ∀ (k : Nat) x kd m, h[k]? = some x → ¬ x.access (recvOut 1 1) kd m
  front0 : Frontier0 h (stage0 s1 w0 r1 r2)
  front1 : Frontier1 h (stage1 s0 u0 u1)
  slot0_ord : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
    x.access (channelSlot 0) kd1 m1 → y.access (channelSlot 0) kd2 m2 →
    SimpleHB h (channelSlot 0) i j
  slot1_ord : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
    x.access (channelSlot 1) kd1 m1 → y.access (channelSlot 1) kd2 m2 →
    SimpleHB h (channelSlot 1) i j

private structure RepairedInvData (f : Config PC) : Type where
  s1 : Nat
  w0 : Nat
  r1 : Nat
  r2 : Nat
  s0 : Nat
  u0 : Nat
  u1 : Nat
  cs1 : Option MemCell
  cw0 : Option MemCell
  cr1 : Option MemCell
  cr2 : Option MemCell
  cs0 : Option MemCell
  cu0 : Option MemCell
  cu1 : Option MemCell
  st_s1 : AgentState sender1 f s1 cs1
  st_w0 : AgentState recvW0_0 f w0 cw0
  st_r1 : AgentState recvW1_0 f r1 cr1
  st_r2 : AgentState recvW2_0 f r2 cr2
  st_s0 : AgentState sender0 f s0 cs0
  st_u0 : AgentState recvW0_1 f u0 cu0
  st_u1 : AgentState recvW1_1 f u1 cu1
  other_none : ∀ a, a ∉ combineAgents → f.pc a = none
  pending_nil : f.pending = []
  phase : PhaseOrder s1 w0 r1 r2 s0 u0 u1
  cap_r1 : r1 ≥ 2 → cr1 = some (.of .nat 3)
  cap_r2 : r2 ≥ 2 → cr2 = some (.of .nat 5)
  cap_u1 : u1 ≥ 2 → cu1 = some (.of .nat 2)
  mem : MemMatches f.mem s1 w0 r1 r2 s0 u0 u1
  hist : HistInv f.history s1 w0 r1 r2 s0 u0 u1

private def RepairedInv (f : Config PC) : Prop := Nonempty (RepairedInvData f)

/-! ## Section 3: Generic Frontier & History-Append Lemmas -/

private theorem getElem?_snoc_self (h : History) (occ : Occurrence) :
    (h ++ [occ])[h.length]? = some occ := by
  simp

private theorem getElem?_append_cases {h : History} {occ z : Occurrence} {k : Nat}
    (hkz : (h ++ [occ])[k]? = some z) :
    (k < h.length ∧ h[k]? = some z) ∨ (k = h.length ∧ z = occ) := by
  by_cases hlt : k < h.length
  · rw [List.getElem?_append_left hlt] at hkz
    exact Or.inl ⟨hlt, hkz⟩
  · have heq : k = h.length := by
      by_contra hne
      have hge : h.length + 1 ≤ k := by omega
      have : (h ++ [occ])[k]? = none := List.getElem?_eq_none (by simp; omega)
      rw [this] at hkz; cases hkz
    subst heq; simp at hkz
    exact Or.inr ⟨rfl, hkz.symm⟩

private theorem frontier0_keep {h : History} {st : Nat} {occ : Occurrence}
    (F : Frontier0 h st)
    (hnoSlot : ∀ kd m, ¬ occ.access (channelSlot 0) kd m)
    (hnoSync :
      (st = 2 ∨ st = 12 → ∀ kd m, occ.access (channelTail 0) kd m → kd.writes = Bool.false) ∧
      (st = 4 ∨ st = 14 → ∀ kd m, occ.access (sharedTail 0) kd m → kd.writes = Bool.false) ∧
      (st = 7 → ∀ kd m, occ.access (warpRetired 0) kd m → kd.writes = Bool.false) ∧
      (st = 9 → ∀ kd m, occ.access (channelHead 0) kd m → kd.writes = Bool.false)) :
    Frontier0 (h ++ [occ]) st := by
  have keep_plain : ∀ {i : Nat},
      (∀ (k : Nat) z kd m, h[k]? = some z → z.access (channelSlot 0) kd m →
        k = i ∨ SimpleHB h (channelSlot 0) k i) →
      (∀ (k : Nat) z kd m, (h ++ [occ])[k]? = some z → z.access (channelSlot 0) kd m →
        k = i ∨ SimpleHB (h ++ [occ]) (channelSlot 0) k i) := by
    intro i hold k z kd m hkz hacc
    rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
    · exact (hold k z kd m hkz' hacc).imp id (fun e => simpleHB_append e occ)
    · exact absurd hacc (hnoSlot kd m)
  match st with
  | 0 =>
    intro k z kd m hkz hacc
    rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
    · exact F k z kd m hkz' hacc
    · exact hnoSlot kd m hacc
  | 16 => trivial
  | 1 | 3 | 5 | 6 | 8 | 10 | 11 | 13 | 15 =>
    obtain ⟨i, hi, x, hix, hold, hp⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hp⟩
  | 2 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.1 (Or.inl rfl))⟩
  | 4 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.2.1 (Or.inl rfl))⟩
  | 7 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.2.2.1 rfl)⟩
  | 9 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.2.2.2 rfl)⟩
  | 12 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.1 (Or.inr rfl))⟩
  | 14 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.2.1 (Or.inr rfl))⟩
  | _ + 17 =>
    obtain ⟨i, hi, x, hix, hold, _⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, trivial⟩

private theorem frontier1_keep {h : History} {st : Nat} {occ : Occurrence}
    (F : Frontier1 h st)
    (hnoSlot : ∀ kd m, ¬ occ.access (channelSlot 1) kd m)
    (hnoSync :
      (st = 2 → ∀ kd m, occ.access (channelTail 1) kd m → kd.writes = Bool.false) ∧
      (st = 4 → ∀ kd m, occ.access (sharedTail 1) kd m → kd.writes = Bool.false)) :
    Frontier1 (h ++ [occ]) st := by
  have keep_plain : ∀ {i : Nat},
      (∀ (k : Nat) z kd m, h[k]? = some z → z.access (channelSlot 1) kd m →
        k = i ∨ SimpleHB h (channelSlot 1) k i) →
      (∀ (k : Nat) z kd m, (h ++ [occ])[k]? = some z → z.access (channelSlot 1) kd m →
        k = i ∨ SimpleHB (h ++ [occ]) (channelSlot 1) k i) := by
    intro i hold k z kd m hkz hacc
    rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
    · exact (hold k z kd m hkz' hacc).imp id (fun e => simpleHB_append e occ)
    · exact absurd hacc (hnoSlot kd m)
  match st with
  | 0 =>
    intro k z kd m hkz hacc
    rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
    · exact F k z kd m hkz' hacc
    · exact hnoSlot kd m hacc
  | 6 => trivial
  | 1 | 3 | 5 =>
    obtain ⟨i, hi, x, hix, hold, hp⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hp⟩
  | 2 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.1 rfl)⟩
  | 4 =>
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, hev, noWriteAfter_append hnw (hnoSync.2 rfl)⟩
  | _ + 7 =>
    obtain ⟨i, hi, x, hix, hold, _⟩ := F
    exact ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix,
      keep_plain hold, trivial⟩

private theorem slot_ord_keep {h : History} {p : Addr} {occ : Occurrence}
    (Hord : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB h p i j)
    (hno : ∀ kd m, ¬ occ.access p kd m) :
    ∀ i j x y kd1 kd2 m1 m2, i < j → (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB (h ++ [occ]) p i j := by
  intro i j x y kd1 kd2 m1 m2 hlt hix hjy hx hy
  rcases getElem?_append_cases hix with ⟨_, hix'⟩ | ⟨_, rfl⟩
  · rcases getElem?_append_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
    · exact simpleHB_append (Hord i j x y kd1 kd2 m1 m2 hlt hix' hjy' hx hy) occ
    · exact absurd hy (hno kd2 m2)
  · exact absurd hx (hno kd1 m1)

private theorem slot_ord_extend {h : History} {p : Addr} {occ : Occurrence}
    (Hord : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB h p i j)
    (hprev : ∀ (k : Nat) z kd m, h[k]? = some z → z.access p kd m → SimpleHB (h ++ [occ]) p k h.length) :
    ∀ i j x y kd1 kd2 m1 m2, i < j → (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB (h ++ [occ]) p i j := by
  intro i j x y kd1 kd2 m1 m2 hlt hix hjy hx hy
  rcases getElem?_append_cases hix with ⟨hi, hix'⟩ | ⟨rfl, _⟩
  · rcases getElem?_append_cases hjy with ⟨_, hjy'⟩ | ⟨rfl, _⟩
    · exact simpleHB_append (Hord i j x y kd1 kd2 m1 m2 hlt hix' hjy' hx hy) occ
    · exact hprev i x kd1 m1 hix' hx
  · rcases getElem?_append_cases hjy with ⟨hj, _⟩ | ⟨rfl, _⟩
    · omega
    · omega

private theorem out_uniq_keep {h : History} {p : Addr} {occ : Occurrence}
    (Huniq : ∀ (i j : Nat) x y kd1 kd2 m1 m2, h[i]? = some x → h[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → i = j)
    (hno : ∀ kd m, ¬ occ.access p kd m) :
    ∀ (i j : Nat) x y kd1 kd2 m1 m2, (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → i = j := by
  intro i j x y kd1 kd2 m1 m2 hix hjy hx hy
  rcases getElem?_append_cases hix with ⟨_, hix'⟩ | ⟨_, rfl⟩
  · rcases getElem?_append_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
    · exact Huniq i j x y kd1 kd2 m1 m2 hix' hjy' hx hy
    · exact absurd hy (hno kd2 m2)
  · exact absurd hx (hno kd1 m1)

private theorem out_uniq_first {h : History} {p : Addr} {occ : Occurrence}
    (Hnone : ∀ (k : Nat) x kd m, h[k]? = some x → ¬ x.access p kd m) :
    ∀ (i j : Nat) x y kd1 kd2 m1 m2, (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → i = j := by
  intro i j x y kd1 kd2 m1 m2 hix hjy hx hy
  rcases getElem?_append_cases hix with ⟨_, hix'⟩ | ⟨rfl, _⟩
  · exact absurd hx (Hnone i x kd1 m1 hix')
  · rcases getElem?_append_cases hjy with ⟨_, hjy'⟩ | ⟨rfl, _⟩
    · exact absurd hy (Hnone j y kd2 m2 hjy')
    · rfl

private theorem out_none_keep {h : History} {p : Addr} {occ : Occurrence}
    (Hnone : ∀ (k : Nat) x kd m, h[k]? = some x → ¬ x.access p kd m)
    (hno : ∀ kd m, ¬ occ.access p kd m) :
    ∀ (k : Nat) x kd m, (h ++ [occ])[k]? = some x → ¬ x.access p kd m := by
  intro k x kd m hkx hacc
  rcases getElem?_append_cases hkx with ⟨_, hkx'⟩ | ⟨_, rfl⟩
  · exact Hnone k x kd m hkx' hacc
  · exact hno kd m hacc

private theorem wellTyped_append {h : History} {occ : Occurrence}
    (Hwt : ∀ (k : Nat) z, h[k]? = some z → AccessWellTyped z) (hocc : AccessWellTyped occ) :
    ∀ (k : Nat) z, (h ++ [occ])[k]? = some z → AccessWellTyped z := by
  intro k z hkz
  rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
  · exact Hwt k z hkz'
  · exact hocc

/-- Helper to chain `k = i ∨ SimpleHB h p k i` with `SimpleHB (h ++ [occ]) p i h.length`. -/
private theorem lift_frontier_hb {h : History} {p : Addr} {i : Nat} {occ : Occurrence}
    (hold : ∀ (k : Nat) z kd m, h[k]? = some z → z.access p kd m → k = i ∨ SimpleHB h p k i)
    (hedge : SimpleHB (h ++ [occ]) p i h.length) :
    ∀ (k : Nat) z kd m, h[k]? = some z → z.access p kd m → SimpleHB (h ++ [occ]) p k h.length := by
  intro k z kd m hkz hacc
  rcases hold k z kd m hkz hacc with rfl | hhb
  · exact hedge
  · exact Relation.TransGen.trans (simpleHB_append hhb occ) hedge

private theorem lift_frontier_all {h : History} {p : Addr} {i : Nat} {occ : Occurrence}
    (hold : ∀ (k : Nat) z kd m, h[k]? = some z → z.access p kd m → k = i ∨ SimpleHB h p k i)
    (hedge : SimpleHB (h ++ [occ]) p i h.length) :
    ∀ (k : Nat) z kd m, (h ++ [occ])[k]? = some z → z.access p kd m →
      k = h.length ∨ SimpleHB (h ++ [occ]) p k h.length := by
  intro k z kd m hkz hacc
  rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨rfl, _⟩
  · exact Or.inr (lift_frontier_hb hold hedge k z kd m hkz' hacc)
  · exact Or.inl rfl

/-! ## Section 4: Base Case & Step Preservation of `RepairedInv` -/

private theorem repairedInv_initial : RepairedInv (L.initial initialCombineState) := by
  apply Nonempty.intro
  refine {
    s1 := 0, w0 := 0, r1 := 0, r2 := 0, s0 := 0, u0 := 0, u1 := 0
    cs1 := none, cw0 := none, cr1 := none, cr2 := none, cs0 := none, cu0 := none, cu1 := none
    st_s1 := ⟨Nat.zero_le _, Or.inl (by simp [L, Launch.initial, twoRankCombineLaunch, combineAgents])⟩
    st_w0 := ⟨Nat.zero_le _, Or.inl (by simp [L, Launch.initial, twoRankCombineLaunch, combineAgents])⟩
    st_r1 := ⟨Nat.zero_le _, Or.inl (by simp [L, Launch.initial, twoRankCombineLaunch, combineAgents])⟩
    st_r2 := ⟨Nat.zero_le _, Or.inl (by simp [L, Launch.initial, twoRankCombineLaunch, combineAgents])⟩
    st_s0 := ⟨Nat.zero_le _, Or.inl (by simp [L, Launch.initial, twoRankCombineLaunch, combineAgents])⟩
    st_u0 := ⟨Nat.zero_le _, Or.inl (by simp [L, Launch.initial, twoRankCombineLaunch, combineAgents])⟩
    st_u1 := ⟨Nat.zero_le _, Or.inl (by simp [L, Launch.initial, twoRankCombineLaunch, combineAgents])⟩
    other_none := fun a ha => by simp [L, Launch.initial, twoRankCombineLaunch, ha]
    pending_nil := rfl
    phase := ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega,
              by omega, by omega, by omega⟩
    cap_r1 := by omega
    cap_r2 := by omega
    cap_u1 := by omega
    mem := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
            rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    hist := ?_
  }
  refine ⟨fun k z h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h⟩

private theorem agentState_update_ne {a b : Agent} {s : Config PC} {n : Nat} {cap : Option MemCell}
    {c : Option (Cursor PC)} {mem : DistState} {hist : History} {pend : List Outstanding}
    (hne : a ≠ b) (hs : AgentState a s n cap) :
    AgentState a { s with mem := mem, history := hist, pending := pend, pc := Function.update s.pc b c } n cap := by
  refine ⟨hs.1, ?_⟩
  rcases hs.2 with h | ⟨hn, h⟩ | ⟨hn, h⟩
  · exact Or.inl (by simpa [Function.update_of_ne hne] using h)
  · exact Or.inr (Or.inl ⟨hn, by simpa [Function.update_of_ne hne] using h⟩)
  · exact Or.inr (Or.inr ⟨hn, by simpa [Function.update_of_ne hne] using h⟩)

private theorem agentState_segment_self {a : Agent} {s : Config PC} {n : Nat} {cap : Option MemCell}
    {pc : PC} {mem : DistState} {hist : History} {pend : List Outstanding}
    (hs : AgentState a s n cap) (hat : s.pc a = some (.ready pc)) :
    AgentState a
      { s with mem := mem, history := hist, pending := pend,
               pc := Function.update s.pc a (((L.program a).next pc s.mem).cursor) } n cap := by
  have heq : pc = (n, cap) := by
    rcases hs.2 with h | ⟨_, h⟩ | ⟨_, h⟩
    · rw [hat] at h; cases h; rfl
    · rw [hat] at h; cases h
    · rw [hat] at h; cases h
  subst heq
  refine ⟨hs.1, ?_⟩
  by_cases hlt : n < (combineScript repairedVariant a).length
  · refine Or.inr (Or.inl ⟨hlt, ?_⟩)
    simp [L, twoRankCombineLaunch, combineProgram, List.getElem?_eq_getElem hlt, Next.cursor]
    rfl
  · have hge : (combineScript repairedVariant a).length ≤ n := Nat.le_of_not_lt hlt
    have heq : n = (combineScript repairedVariant a).length := Nat.le_antisymm hs.1 hge
    refine Or.inr (Or.inr ⟨heq, ?_⟩)
    simp [L, twoRankCombineLaunch, combineProgram, List.getElem?_eq_none hge, Next.cursor]

private theorem agentState_fire_self {a : Agent} {s : Config PC} {n : Nat} {cap : Option MemCell}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (hs : AgentState a s n cap) (hat : s.pc a = some (.waiting h t k)) :
    ∃ (hn : n < (combineScript repairedVariant a).length),
      h = ((combineScript repairedVariant a)[n]'hn) cap ∧
      t = [] ∧
      ∀ (mem : DistState) (hist : History) (pend : List Outstanding) (v : Option MemCell),
        AgentState a
          { s with mem := mem, history := hist, pending := pend,
                   pc := Function.update s.pc a (some (.ready (k [v]))) } (n + 1)
          (match v with | some x => some x | none => cap) := by
  rcases hs.2 with h0 | ⟨hn, h0⟩ | ⟨_, h0⟩
  · rw [hat] at h0; cases h0
  · rw [hat] at h0
    simp only [Option.some.injEq, Cursor.waiting.injEq] at h0
    obtain ⟨rfl, rfl, rfl⟩ := h0
    exact ⟨hn, rfl, rfl, fun _ _ _ v => ⟨hn, Or.inl (by simp; cases v <;> rfl)⟩⟩
  · rw [hat] at h0; cases h0

private theorem memMatches_put {mem : DistState} {s1 w0 r1 r2 s0 u0 u1 : Nat}
    {p : Addr} {v : MemCell} (_M : MemMatches mem s1 w0 r1 r2 s0 u0 u1)
    {s1' w0' r1' r2' s0' u0' u1' : Nat}
    (hhead0 : (if p = channelHead 0 then v else mem.cell (channelHead 0)) =
      .of .nat (if w0' ≥ 9 then 2 else if w0' ≥ 5 then 1 else 0))
    (htail0 : (if p = channelTail 0 then v else mem.cell (channelTail 0)) =
      .of .nat (if s1' ≥ 6 then 2 else if s1' ≥ 3 then 1 else 0))
    (hstail0 : (if p = sharedTail 0 then v else mem.cell (sharedTail 0)) =
      .of .nat (if w0' ≥ 7 then 2 else if w0' ≥ 2 then 1 else 0))
    (hwhead0 : (if p = warpHead 0 then v else mem.cell (warpHead 0)) =
      .of .nat (if r2' ≥ 4 then 2 else if r1' ≥ 4 then 1 else 0))
    (hwret0 : (if p = warpRetired 0 then v else mem.cell (warpRetired 0)) =
      .of .nat (if r2' ≥ 5 then 2 else if r1' ≥ 5 then 1 else 0))
    (hslot0 : (if p = channelSlot 0 then v else mem.cell (channelSlot 0)) =
      .of .nat (if s1' ≥ 5 then 5 else if s1' ≥ 2 then 3 else 99))
    (hout00 : (if p = recvOut 0 0 then v else mem.cell (recvOut 0 0)) =
      .of .nat (if r1' ≥ 3 then 4 else 99))
    (hout01 : (if p = recvOut 0 1 then v else mem.cell (recvOut 0 1)) =
      .of .nat (if r2' ≥ 3 then 5 else 99))
    (hhead1 : (if p = channelHead 1 then v else mem.cell (channelHead 1)) =
      .of .nat (if u0' ≥ 4 then 1 else 0))
    (htail1 : (if p = channelTail 1 then v else mem.cell (channelTail 1)) =
      .of .nat (if s0' ≥ 3 then 1 else 0))
    (hstail1 : (if p = sharedTail 1 then v else mem.cell (sharedTail 1)) =
      .of .nat (if u0' ≥ 2 then 1 else 0))
    (hwhead1 : (if p = warpHead 1 then v else mem.cell (warpHead 1)) =
      .of .nat (if u1' ≥ 5 then 1 else 0))
    (hwret1 : (if p = warpRetired 1 then v else mem.cell (warpRetired 1)) =
      .of .nat (if u1' ≥ 6 then 1 else 0))
    (hslot1 : (if p = channelSlot 1 then v else mem.cell (channelSlot 1)) =
      .of .nat (if s0' ≥ 2 then 2 else 99))
    (hout10 : (if p = recvOut 1 0 then v else mem.cell (recvOut 1 0)) =
      .of .nat (if u1' ≥ 3 then 8 else 99))
    (hout11 : (if p = recvOut 1 1 then v else mem.cell (recvOut 1 1)) =
      .of .nat (if u1' ≥ 4 then 6 else 99)) :
    MemMatches (mem.putCell p v) s1' w0' r1' r2' s0' u0' u1' := by
  have cell_eq : ∀ q, (mem.putCell p v).cell q = if p = q then v else mem.cell q := by
    intro q
    by_cases h : p = q
    · subst h; simp [DistState.cell_putCell]
    · simp [h, DistState.cell_putCell_ne _ (Ne.symm h)]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (rw [cell_eq]; assumption)

private theorem histInv_append_neutral {h : History} {s1 w0 r1 r2 s0 u0 u1 s1' w0' r1' r2' s0' u0' u1' : Nat}
    {occ : Occurrence}
    (H : HistInv h s1 w0 r1 r2 s0 u0 u1)
    (hwt : AccessWellTyped occ)
    (hs0eq : stage0 s1' w0' r1' r2' = stage0 s1 w0 r1 r2)
    (hs1eq : stage1 s0' u0' u1' = stage1 s0 u0 u1)
    (hmono : (r1' < 3 → r1 < 3) ∧ (r2' < 3 → r2 < 3) ∧ (u1' < 3 → u1 < 3) ∧ (u1' < 4 → u1 < 4))
    (hnoPlain : ∀ p kd m, isPlainAddr p → ¬ occ.access p kd m)
    (hnoW :
      (stage0 s1 w0 r1 r2 = 2 ∨ stage0 s1 w0 r1 r2 = 12 → ∀ kd m, occ.access (channelTail 0) kd m → kd.writes = Bool.false) ∧
      (stage0 s1 w0 r1 r2 = 4 ∨ stage0 s1 w0 r1 r2 = 14 → ∀ kd m, occ.access (sharedTail 0) kd m → kd.writes = Bool.false) ∧
      (stage0 s1 w0 r1 r2 = 7 → ∀ kd m, occ.access (warpRetired 0) kd m → kd.writes = Bool.false) ∧
      (stage0 s1 w0 r1 r2 = 9 → ∀ kd m, occ.access (channelHead 0) kd m → kd.writes = Bool.false) ∧
      (stage1 s0 u0 u1 = 2 → ∀ kd m, occ.access (channelTail 1) kd m → kd.writes = Bool.false) ∧
      (stage1 s0 u0 u1 = 4 → ∀ kd m, occ.access (sharedTail 1) kd m → kd.writes = Bool.false)) :
    HistInv (h ++ [occ]) s1' w0' r1' r2' s0' u0' u1' := by
  have hnoOut00 : ∀ kd m, ¬ occ.access (recvOut 0 0) kd m := fun kd m => hnoPlain _ kd m (by simp [isPlainAddr])
  have hnoOut01 : ∀ kd m, ¬ occ.access (recvOut 0 1) kd m := fun kd m => hnoPlain _ kd m (by simp [isPlainAddr])
  have hnoOut10 : ∀ kd m, ¬ occ.access (recvOut 1 0) kd m := fun kd m => hnoPlain _ kd m (by simp [isPlainAddr])
  have hnoOut11 : ∀ kd m, ¬ occ.access (recvOut 1 1) kd m := fun kd m => hnoPlain _ kd m (by simp [isPlainAddr])
  have hnoSlot0 : ∀ kd m, ¬ occ.access (channelSlot 0) kd m := fun kd m => hnoPlain _ kd m (by simp [isPlainAddr])
  have hnoSlot1 : ∀ kd m, ¬ occ.access (channelSlot 1) kd m := fun kd m => hnoPlain _ kd m (by simp [isPlainAddr])
  refine ⟨wellTyped_append H.wellTyped hwt,
    out_uniq_keep H.out00_uniq hnoOut00, fun hr => out_none_keep (H.out00_none (hmono.1 hr)) hnoOut00,
    out_uniq_keep H.out01_uniq hnoOut01, fun hr => out_none_keep (H.out01_none (hmono.2.1 hr)) hnoOut01,
    out_uniq_keep H.out10_uniq hnoOut10, fun hr => out_none_keep (H.out10_none (hmono.2.2.1 hr)) hnoOut10,
    out_uniq_keep H.out11_uniq hnoOut11, fun hr => out_none_keep (H.out11_none (hmono.2.2.2 hr)) hnoOut11,
    hs0eq ▸ frontier0_keep H.front0 hnoSlot0 ⟨hnoW.1, hnoW.2.1, hnoW.2.2.1, hnoW.2.2.2.1⟩,
    hs1eq ▸ frontier1_keep H.front1 hnoSlot1 ⟨hnoW.2.2.2.2.1, hnoW.2.2.2.2.2⟩,
    slot_ord_keep H.slot0_ord hnoSlot0,
    slot_ord_keep H.slot1_ord hnoSlot1⟩

/-- Helper tactic for discharging `AccessWellTyped` on concrete single-event emissions. -/
private theorem wt_sys (a : Agent) (ev : Event) (p : Addr) (o : MemOrder) (d : AccessValue)
    (hp : isSysSyncAddr p) (hacc : ∀ kd q m, (kd, q, m) ∈ ev.accesses → q = p ∧ m = .atomic .sys o) :
    AccessWellTyped (.issued a ⟨a, ev, d⟩) := by
  intro q kd m hq
  simp only [Occurrence.access] at hq
  obtain ⟨rfl, rfl⟩ := hacc kd q m hq
  exact Or.inl ⟨hp, o, rfl⟩

private theorem wt_cta0 (a : Agent) (ev : Event) (p : Addr) (o : MemOrder) (d : AccessValue)
    (hcta : a.cta? = some (recvCta 0)) (hp : isCta0SyncAddr p)
    (hacc : ∀ kd q m, (kd, q, m) ∈ ev.accesses → q = p ∧ m = .atomic .cta o) :
    AccessWellTyped (.issued a ⟨a, ev, d⟩) := by
  intro q kd m hq
  simp only [Occurrence.access] at hq
  obtain ⟨rfl, rfl⟩ := hacc kd q m hq
  exact Or.inr (Or.inl ⟨hp, by simpa [Occurrence.owner] using hcta, o, rfl⟩)

private theorem wt_cta1 (a : Agent) (ev : Event) (p : Addr) (o : MemOrder) (d : AccessValue)
    (hcta : a.cta? = some (recvCta 1)) (hp : isCta1SyncAddr p)
    (hacc : ∀ kd q m, (kd, q, m) ∈ ev.accesses → q = p ∧ m = .atomic .cta o) :
    AccessWellTyped (.issued a ⟨a, ev, d⟩) := by
  intro q kd m hq
  simp only [Occurrence.access] at hq
  obtain ⟨rfl, rfl⟩ := hacc kd q m hq
  exact Or.inr (Or.inr (Or.inl ⟨hp, by simpa [Occurrence.owner] using hcta, o, rfl⟩))

private theorem wt_plain (a : Agent) (ev : Event) (p : Addr) (d : AccessValue)
    (hp : isPlainAddr p) (hacc : ∀ kd q m, (kd, q, m) ∈ ev.accesses → q = p ∧ m = .plain) :
    AccessWellTyped (.issued a ⟨a, ev, d⟩) := by
  intro q kd m hq
  simp only [Occurrence.access] at hq
  obtain ⟨rfl, rfl⟩ := hacc kd q m hq
  exact Or.inr (Or.inr (Or.inr ⟨hp, rfl⟩))

private theorem fireGroup_singleton_inv {l : Launch PC} {prog : Agent} {s final : Machine}
    {x : Emission} {vs : List (Option MemCell)}
    (hg : FireGroup l prog s [x] final vs) :
    ∃ mem pending v,
      Fire l s x mem pending v ∧
      final = ⟨mem, s.history ++ [.issued prog x], pending⟩ ∧
      vs = [v] := by
  cases hg with
  | cons _ _ _ hfire htail =>
    cases htail
    exact ⟨_, _, _, hfire, rfl, rfl⟩

private theorem count_word_eq (mem : DistState) (p : Addr) (n : Nat)
    (h : mem.cell p = .of .nat n) :
    (Machine.mk mem hist pend).count? L.initialCount (.word p) = some n := by
  simp [Machine.count?, h]


private theorem combineScript_sender1 : combineScript repairedVariant sender1 = scriptSender1 repairedVariant := rfl
private theorem combineScript_recvW0_0 : combineScript repairedVariant recvW0_0 = scriptRecvW0_0 repairedVariant := rfl
private theorem combineScript_recvW1_0 : combineScript repairedVariant recvW1_0 = scriptRecvW1_0 repairedVariant := rfl
private theorem combineScript_recvW2_0 : combineScript repairedVariant recvW2_0 = scriptRecvW2_0 repairedVariant := rfl
private theorem combineScript_sender0 : combineScript repairedVariant sender0 = scriptSender0 repairedVariant := rfl
private theorem combineScript_recvW0_1 : combineScript repairedVariant recvW0_1 = scriptRecvW0_1 repairedVariant := rfl
private theorem combineScript_recvW1_1 : combineScript repairedVariant recvW1_1 = scriptRecvW1_1 repairedVariant := rfl


private theorem repairedInv_fire_sender1 {s : Config PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : RepairedInvData s)
    (atPC : s.pc sender1 = some (.waiting h t k))
    (hgroup : FireGroup L sender1 s.toMachine (h :: t) final values) :
    RepairedInv { final with pc := Function.update s.pc sender1 (some (.ready (k values))) } := by
  obtain ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩ := inv
  have hoth' : ∀ b, b ∉ combineAgents →
      Function.update s.pc sender1 (some (.ready (k values))) b = none := by
    intro b hb
    have hne : b ≠ sender1 := fun e => hb (e ▸ by simp [combineAgents])
    simpa [Function.update_of_ne hne] using hoth b hb
  have hph_s1_lt3 : s1 < 3 → w0 = 0 ∧ r1 = 0 ∧ r2 = 0 := by
    intro hs; have h1 : w0 = 0 := by by_contra h; have := hph.w0_1 (by omega); omega
    have h2 : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have h3 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2, h3⟩
  have hph_s1_lt6 : s1 < 6 → w0 < 6 ∧ r2 = 0 := by
    intro hs; have h1 : w0 < 6 := by by_contra h; have := hph.w0_6 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt5 : w0 < 5 → s1 < 4 ∧ r2 = 0 := by
    intro hw; have h1 : s1 < 4 := by by_contra h; have := hph.s1_4 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt7 : w0 < 7 → r2 = 0 := by
    intro hw; by_contra h; have := hph.r2_1 (by omega); omega
  have hph_r1_lt5 : r1 < 5 → w0 < 3 ∧ s1 < 4 ∧ r2 = 0 := by
    intro hr; have h1 : w0 < 3 := by by_contra h; have := hph.w0_3 (by omega); omega
    have ⟨h2, h3⟩ := hph_w0_lt5 (by omega)
    exact ⟨h1, h2, h3⟩
  have hph_r2_lt5 : r2 < 5 → w0 < 8 := by
    intro hr; by_contra h; have := hph.w0_8 (by omega); omega
  have hph_s0_lt3 : s0 < 3 → u0 = 0 ∧ u1 = 0 := by
    intro hs; have h1 : u0 = 0 := by by_contra h; have := hph.u0_1 (by omega); omega
    have h2 : u1 = 0 := by by_contra h; have := hph.u1_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_u0_lt2 : u0 < 2 → u1 = 0 := by
    intro hu; by_contra h; have := hph.u1_1 (by omega); omega
  have hph_u1_lt6 : u1 < 6 → u0 < 3 := by
    intro hu; by_contra h; have := hph.u0_3 (by omega); omega
  obtain ⟨hn, rfl, rfl, st'⟩ := agentState_fire_self st_s1 atPC
  obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
  have hlen : (combineScript repairedVariant sender1).length = 6 := rfl
  have hlt6 : s1 < 6 := by omega
  rcases (by omega : s1 = 0 ∨ s1 = 1 ∨ s1 = 2 ∨ s1 = 3 ∨ s1 = 4 ∨ s1 = 5) with rfl | rfl | rfl | rfl | rfl | rfl
  · -- sender1 step 0: wait head0 >= 0 (sys acq)
    simp only [combineScript_sender1] at hfire ⊢; simp only [scriptSender1, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ _ _ _ =>
    have ⟨hw0, hr1, hr2⟩ := hph_s1_lt3 (by omega)
    apply Nonempty.intro; refine ⟨1, w0, r1, r2, s0, u0, u1, _, cw0, cr1, cr2, cs0, cu0, cu1,
      (st' _ _ _ _), agentState_update_ne (by decide) st_w0, agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun h => by omega, hph.r1_1, hph.w0_3, by omega, fun h => by omega, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      histInv_append_neutral hhist
        (wt_sys sender1 _ (channelHead 0) .acquire _ (by simp [isSysSyncAddr])
          (by simp [Event.accesses]))
        (by simp [stage0, hw0, hr1, hr2]) rfl ⟨id, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, channelHead, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl⟩⟩
  · -- sender1 step 1: store channelSlot 0 := 3 (plain), stage0: 0 → 1
    simp only [combineScript_sender1] at hfire ⊢; simp only [scriptSender1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have ⟨hw0, hr1, hr2⟩ := hph_s1_lt3 (by omega)
    have hst_old : stage0 1 w0 r1 r2 = 0 := by simp [stage0, hw0, hr1, hr2]
    have hst_new : stage0 2 w0 r1 r2 = 1 := by simp [stage0, hw0, hr1, hr2]
    have hnone0 : ∀ (k : Nat) z kd m, s.history[k]? = some z → ¬ z.access (channelSlot 0) kd m := by
      simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelSlot 0 → ∀ kd m,
        ¬ (Occurrence.issued sender1 ⟨sender1, .access .store (channelSlot 0) .plain, .store (.of .nat 3)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    apply Nonempty.intro; refine ⟨2, w0, r1, r2, s0, u0, u1, _, cw0, cr1, cr2, cs0, cu0, cu1,
      (st' _ _ _ _), agentState_update_ne (by decide) st_w0, agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun h => by omega, hph.r1_1, hph.w0_3, by omega, fun h => by omega, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_plain sender1 _ (channelSlot 0) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _, ?_, rfl⟩
          intro k z kd m hkz hacc
          rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨rfl, _⟩
          · exact absurd hacc (hnone0 k z kd m hkz')
          · exact Or.inl rfl,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_extend hhist.slot0_ord (fun k z kd m hkz hacc => absurd hacc (hnone0 k z kd m hkz)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- sender1 step 2: store channelTail 0 := 1 (sys rel), stage0: 1 → 2
    simp only [combineScript_sender1] at hfire ⊢; simp only [scriptSender1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have ⟨hw0, hr1, hr2⟩ := hph_s1_lt3 (by omega)
    have hst_old : stage0 2 w0 r1 r2 = 1 := by simp [stage0, hw0, hr1, hr2]
    have hst_new : stage0 3 w0 r1 r2 = 2 := by simp [stage0, hw0, hr1, hr2]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelTail 0 → ∀ kd m,
        ¬ (Occurrence.issued sender1 ⟨sender1, .access .store (channelTail 0) (.atomic .sys .release), .store (.of .nat 1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued sender1 ⟨sender1, .access .store (channelTail 0) (.atomic .sys .release), .store (.of .nat 1)⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨3, w0, r1, r2, s0, u0, u1, _, cw0, cr1, cr2, cs0, cu0, cu1,
      (st' _ _ _ _), agentState_update_ne (by decide) st_w0, agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, hph.r1_1, hph.w0_3, by omega, fun h => by omega, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_sys sender1 _ (channelTail 0) .release _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- sender1 step 3: wait head0 >= 1 (sys acq), stage0: 9 → 10
    simp only [combineScript_sender1] at hfire ⊢; simp only [scriptSender1, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have hhead : (if w0 ≥ 9 then 2 else if w0 ≥ 5 then 1 else 0) ≥ 1 := by
      rw [count_word_eq s.mem (channelHead 0) _ hmem.head0] at hcnt
      cases hcnt; exact hcmp
    have hw0_ge5 : w0 ≥ 5 := by split_ifs at hhead <;> omega
    have ⟨hw0_lt6, hr2⟩ := hph_s1_lt6 (by omega)
    have hw0_eq : w0 = 5 := by omega
    have hr1_ge5 : r1 ≥ 5 := hph.w0_3 (by omega)
    have hst_old : stage0 3 w0 r1 r2 = 9 := by simp [stage0, hw0_eq, hr2]
    have hst_new : stage0 4 w0 r1 r2 = 10 := by simp [stage0, hw0_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelHead 0 → ∀ kd m,
        ¬ (Occurrence.issued sender1 ⟨sender1, .wait (.word (channelHead 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued sender1 ⟨sender1, .wait (.word (channelHead 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (k28_channel_head_g2a_repaired_syncEdge L.reach (channelHead 0) (channelSlot 0) 1 recvW0_0 sender1)
    apply Nonempty.intro; refine ⟨4, w0, r1, r2, s0, u0, u1, _, cw0, cr1, cr2, cs0, cu0, cu1,
      (st' _ _ _ _), agentState_update_ne (by decide) st_w0, agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, hph.r1_1, hph.w0_3, fun _ => by omega, fun h => by omega, hph.r2_1,
       hph.w0_8, hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_sys sender1 _ (channelHead 0) .acquire _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- sender1 step 4: store channelSlot 0 := 5 (plain), stage0: 10 → 11
    simp only [combineScript_sender1] at hfire ⊢; simp only [scriptSender1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hw0_ge5 : w0 ≥ 5 := hph.s1_4 (by omega)
    have ⟨hw0_lt6, hr2⟩ := hph_s1_lt6 (by omega)
    have hw0_eq : w0 = 5 := by omega
    have hst_old : stage0 4 w0 r1 r2 = 10 := by simp [stage0, hw0_eq, hr2]
    have hst_new : stage0 5 w0 r1 r2 = 11 := by simp [stage0, hw0_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelSlot 0 → ∀ kd m,
        ¬ (Occurrence.issued sender1 ⟨sender1, .access .store (channelSlot 0) .plain, .store (.of .nat 5)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued sender1 ⟨sender1, .access .store (channelSlot 0) .plain, .store (.of .nat 5)⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨5, w0, r1, r2, s0, u0, u1, _, cw0, cr1, cr2, cs0, cu0, cu1,
      (st' _ _ _ _), agentState_update_ne (by decide) st_w0, agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, hph.r1_1, hph.w0_3, fun _ => by omega, fun h => by omega, hph.r2_1,
       hph.w0_8, hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_plain sender1 _ (channelSlot 0) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_extend hhist.slot0_ord (lift_frontier_hb hold hedge),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- sender1 step 5: store channelTail 0 := 2 (sys rel), stage0: 11 → 12
    simp only [combineScript_sender1] at hfire ⊢; simp only [scriptSender1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hw0_ge5 : w0 ≥ 5 := hph.s1_4 (by omega)
    have ⟨hw0_lt6, hr2⟩ := hph_s1_lt6 (by omega)
    have hw0_eq : w0 = 5 := by omega
    have hst_old : stage0 5 w0 r1 r2 = 11 := by simp [stage0, hw0_eq, hr2]
    have hst_new : stage0 6 w0 r1 r2 = 12 := by simp [stage0, hw0_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelTail 0 → ∀ kd m,
        ¬ (Occurrence.issued sender1 ⟨sender1, .access .store (channelTail 0) (.atomic .sys .release), .store (.of .nat 2)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued sender1 ⟨sender1, .access .store (channelTail 0) (.atomic .sys .release), .store (.of .nat 2)⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨6, w0, r1, r2, s0, u0, u1, _, cw0, cr1, cr2, cs0, cu0, cu1,
      (st' _ _ _ _), agentState_update_ne (by decide) st_w0, agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, hph.r1_1, hph.w0_3, fun _ => by omega, fun _ => by omega, hph.r2_1,
       hph.w0_8, hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_sys sender1 _ (channelTail 0) .release _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩


private theorem repairedInv_fire_recvW0_0 {s : Config PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : RepairedInvData s)
    (atPC : s.pc recvW0_0 = some (.waiting h t k))
    (hgroup : FireGroup L recvW0_0 s.toMachine (h :: t) final values) :
    RepairedInv { final with pc := Function.update s.pc recvW0_0 (some (.ready (k values))) } := by
  obtain ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩ := inv
  have hoth' : ∀ b, b ∉ combineAgents →
      Function.update s.pc recvW0_0 (some (.ready (k values))) b = none := by
    intro b hb
    have hne : b ≠ recvW0_0 := fun e => hb (e ▸ by simp [combineAgents])
    simpa [Function.update_of_ne hne] using hoth b hb
  have hph_s1_lt3 : s1 < 3 → w0 = 0 ∧ r1 = 0 ∧ r2 = 0 := by
    intro hs; have h1 : w0 = 0 := by by_contra h; have := hph.w0_1 (by omega); omega
    have h2 : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have h3 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2, h3⟩
  have hph_s1_lt6 : s1 < 6 → w0 < 6 ∧ r2 = 0 := by
    intro hs; have h1 : w0 < 6 := by by_contra h; have := hph.w0_6 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt5 : w0 < 5 → s1 < 4 ∧ r2 = 0 := by
    intro hw; have h1 : s1 < 4 := by by_contra h; have := hph.s1_4 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt7 : w0 < 7 → r2 = 0 := by
    intro hw; by_contra h; have := hph.r2_1 (by omega); omega
  have hph_r1_lt5 : r1 < 5 → w0 < 3 ∧ s1 < 4 ∧ r2 = 0 := by
    intro hr; have h1 : w0 < 3 := by by_contra h; have := hph.w0_3 (by omega); omega
    have ⟨h2, h3⟩ := hph_w0_lt5 (by omega)
    exact ⟨h1, h2, h3⟩
  have hph_r2_lt5 : r2 < 5 → w0 < 8 := by
    intro hr; by_contra h; have := hph.w0_8 (by omega); omega
  have hph_s0_lt3 : s0 < 3 → u0 = 0 ∧ u1 = 0 := by
    intro hs; have h1 : u0 = 0 := by by_contra h; have := hph.u0_1 (by omega); omega
    have h2 : u1 = 0 := by by_contra h; have := hph.u1_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_u0_lt2 : u0 < 2 → u1 = 0 := by
    intro hu; by_contra h; have := hph.u1_1 (by omega); omega
  have hph_u1_lt6 : u1 < 6 → u0 < 3 := by
    intro hu; by_contra h; have := hph.u0_3 (by omega); omega
  obtain ⟨hn, rfl, rfl, st'⟩ := agentState_fire_self st_w0 atPC
  obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
  have hlen : (combineScript repairedVariant recvW0_0).length = 9 := rfl
  have hlt9 : w0 < 9 := by omega
  rcases (by omega : w0 = 0 ∨ w0 = 1 ∨ w0 = 2 ∨ w0 = 3 ∨ w0 = 4 ∨ w0 = 5 ∨ w0 = 6 ∨ w0 = 7 ∨ w0 = 8) with
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · -- recvW0_0 step 0: wait tail0 >= 1 (sys acq), stage0: 2 → 3
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have htail : (if s1 ≥ 6 then 2 else if s1 ≥ 3 then 1 else 0) ≥ 1 := by
      rw [count_word_eq s.mem (channelTail 0) _ hmem.tail0] at hcnt
      cases hcnt; exact hcmp
    have hs1_ge3 : s1 ≥ 3 := by split_ifs at htail <;> omega
    have ⟨hs1_lt4, hr2⟩ := hph_w0_lt5 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hr1_eq : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have hst_old : stage0 s1 0 r1 r2 = 2 := by simp [stage0, hs1_eq, hr1_eq, hr2]
    have hst_new : stage0 s1 1 r1 r2 = 3 := by simp [stage0, hs1_eq, hr1_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelTail 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_0 ⟨recvW0_0, .wait (.word (channelTail 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_0 ⟨recvW0_0, .wait (.word (channelTail 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (⟨.word (channelTail 0), .atomic .sys .release, .atomic .sys .acquire,
          by simp [Event.releaseOf?, AccessKind.writes], by simp [Event.acquireOf?],
          by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩)
    apply Nonempty.intro; refine ⟨s1, 1, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, fun h => by have := hph.r1_1 h; omega, by omega, by omega, by omega, by omega, by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_sys recvW0_0 _ (channelTail 0) .acquire _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_0 step 1: store sharedTail 0 := 1 (cta rel), stage0: 3 → 4
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have ⟨hs1_lt4, hr2⟩ := hph_w0_lt5 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hr1_eq : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have hst_old : stage0 s1 1 r1 r2 = 3 := by simp [stage0, hs1_eq, hr1_eq, hr2]
    have hst_new : stage0 s1 2 r1 r2 = 4 := by simp [stage0, hs1_eq, hr1_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ sharedTail 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_0 ⟨recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release), .store (.of .nat 1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_0 ⟨recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release), .store (.of .nat 1)⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, 2, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, fun _ => by omega, by omega, by omega, by omega, by omega, by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_cta0 recvW0_0 _ (sharedTail 0) .release _ rfl (by simp [isCta0SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_0 step 2: wait warpRetired 0 >= 1 (cta acq), stage0: 7 → 8
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have hwret : (if r2 ≥ 5 then 2 else if r1 ≥ 5 then 1 else 0) ≥ 1 := by
      rw [count_word_eq s.mem (warpRetired 0) _ hmem.wret0] at hcnt
      cases hcnt; exact hcmp
    have ⟨hs1_lt4, hr2⟩ := hph_w0_lt5 (by omega)
    have hr1_ge5 : r1 ≥ 5 := by simp [hr2] at hwret; split_ifs at hwret <;> omega
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hst_old : stage0 s1 2 r1 r2 = 7 := by simp [stage0, hs1_eq, hr1_ge5, hr2]
    have hst_new : stage0 s1 3 r1 r2 = 8 := by simp [stage0, hs1_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ warpRetired 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_0 ⟨recvW0_0, .wait (.word (warpRetired 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_0 ⟨recvW0_0, .wait (.word (warpRetired 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (⟨.word (warpRetired 0), .atomic .cta .release, .atomic .cta .acquire,
          by simp [Event.releaseOf?, AccessKind.writes], by simp [Event.acquireOf?],
          by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, recvW1_0, recvW0_0, Agent.cta?]⟩)
    apply Nonempty.intro; refine ⟨s1, 3, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega, by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_cta0 recvW0_0 _ (warpRetired 0) .acquire _ rfl (by simp [isCta0SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_0 step 3: wait warpHead 0 >= 1 (cta acq), stage0 stays 8
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ _ _ _ =>
    have ⟨hs1_lt4, hr2⟩ := hph_w0_lt5 (by omega)
    have hr1_ge5 : r1 ≥ 5 := hph.w0_3 (by omega)
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    apply Nonempty.intro; refine ⟨s1, 4, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega, by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      histInv_append_neutral hhist
        (wt_cta0 recvW0_0 _ (warpHead 0) .acquire _ rfl (by simp [isCta0SyncAddr])
          (by simp [Event.accesses]))
        (by simp [stage0, hs1_eq, hr2]) rfl ⟨id, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpHead, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl⟩⟩
  · -- recvW0_0 step 4: store channelHead 0 := 1 (sys rel), stage0: 8 → 9
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have ⟨hs1_lt4, hr2⟩ := hph_w0_lt5 (by omega)
    have hr1_ge5 : r1 ≥ 5 := hph.w0_3 (by omega)
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hst_old : stage0 s1 4 r1 r2 = 8 := by simp [stage0, hs1_eq, hr2]
    have hst_new : stage0 s1 5 r1 r2 = 9 := by simp [stage0, hs1_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelHead 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_0 ⟨recvW0_0, .access .store (channelHead 0) (.atomic .sys .release), .store (.of .nat 1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_0 ⟨recvW0_0, .access .store (channelHead 0) (.atomic .sys .release), .store (.of .nat 1)⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, 5, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_sys recvW0_0 _ (channelHead 0) .release _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_0 step 5: wait tail0 >= 2 (sys acq), stage0: 12 → 13
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have htail : (if s1 ≥ 6 then 2 else if s1 ≥ 3 then 1 else 0) ≥ 2 := by
      rw [count_word_eq s.mem (channelTail 0) _ hmem.tail0] at hcnt
      cases hcnt; exact hcmp
    have hs1_ge6 : s1 ≥ 6 := by split_ifs at htail <;> omega
    have hr2_eq : r2 = 0 := hph_w0_lt7 (by omega)
    have hst_old : stage0 s1 5 r1 r2 = 12 := by simp [stage0, hs1_ge6, hr2_eq]
    have hst_new : stage0 s1 6 r1 r2 = 13 := by simp [stage0, hr2_eq]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ channelTail 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_0 ⟨recvW0_0, .wait (.word (channelTail 0)) .ge 2 (.atomic .sys .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_0 ⟨recvW0_0, .wait (.word (channelTail 0)) .ge 2 (.atomic .sys .acquire), .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (⟨.word (channelTail 0), .atomic .sys .release, .atomic .sys .acquire,
          by simp [Event.releaseOf?, AccessKind.writes], by simp [Event.acquireOf?],
          by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩)
    apply Nonempty.intro; refine ⟨s1, 6, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, fun _ => by omega, fun _ => hph.w0_3 (by omega), fun _ => by omega,
       fun _ => by omega, by omega, by omega, hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_sys recvW0_0 _ (channelTail 0) .acquire _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_0 step 6: store sharedTail 0 := 2 (cta rel), stage0: 13 → 14
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hs1_ge6 : s1 ≥ 6 := hph.w0_6 (by omega)
    have hr2_eq : r2 = 0 := hph_w0_lt7 (by omega)
    have hst_old : stage0 s1 6 r1 r2 = 13 := by simp [stage0, hr2_eq]
    have hst_new : stage0 s1 7 r1 r2 = 14 := by simp [stage0, hr2_eq]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ sharedTail 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_0 ⟨recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release), .store (.of .nat 2)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_0 ⟨recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release), .store (.of .nat 2)⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, 7, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => by omega, fun _ => by omega, fun _ => hph.w0_3 (by omega), fun _ => by omega,
       fun _ => by omega, fun _ => by omega, by omega, hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_cta0 recvW0_0 _ (sharedTail 0) .release _ rfl (by simp [isCta0SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_0 step 7: wait warpRetired 0 >= 2 (cta acq), stage0 stays 16
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have hwret : (if r2 ≥ 5 then 2 else if r1 ≥ 5 then 1 else 0) ≥ 2 := by
      rw [count_word_eq s.mem (warpRetired 0) _ hmem.wret0] at hcnt
      cases hcnt; exact hcmp
    have hr2_ge5 : r2 ≥ 5 := by split_ifs at hwret <;> omega
    apply Nonempty.intro; refine ⟨s1, 8, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => hph.w0_1 (by omega), fun _ => by omega, fun _ => hph.w0_3 (by omega),
       fun _ => by omega, fun _ => hph.w0_6 (by omega), fun _ => by omega, fun _ => by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      histInv_append_neutral hhist
        (wt_cta0 recvW0_0 _ (warpRetired 0) .acquire _ rfl (by simp [isCta0SyncAddr])
          (by simp [Event.accesses]))
        (by simp [stage0, show r2 ≥ 2 by omega]) rfl ⟨id, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpRetired, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl⟩⟩
  · -- recvW0_0 step 8: store channelHead 0 := 2 (sys rel), stage0 stays 16
    simp only [combineScript_recvW0_0] at hfire ⊢; simp only [scriptRecvW0_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hr2_ge5 : r2 ≥ 5 := hph.w0_8 (by omega)
    have hst16 : stage0 s1 8 r1 r2 = 16 := by simp [stage0, show r2 ≥ 2 by omega]
    apply Nonempty.intro; refine ⟨s1, 9, r1, r2, s0, u0, u1, cs1, _, cr1, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, (st' _ _ _ _), agentState_update_ne (by decide) st_r1,
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨fun _ => hph.w0_1 (by omega), fun _ => by omega, fun _ => hph.w0_3 (by omega),
       fun _ => by omega, fun _ => hph.w0_6 (by omega), fun _ => by omega, fun _ => by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      histInv_append_neutral hhist
        (wt_sys recvW0_0 _ (channelHead 0) .release _ (by simp [isSysSyncAddr])
          (by simp [Event.accesses]))
        (by simp [stage0, show r2 ≥ 2 by omega]) rfl ⟨id, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, channelHead, channelSlot, recvOut] at hp)
        ⟨by rw [hst16]; intro h; omega,
         by rw [hst16]; intro h; omega,
         by rw [hst16]; intro h; omega,
         by rw [hst16]; intro h; omega,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc
            exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc
            exact absurd hacc.2.1 (by decide)⟩⟩


private theorem repairedInv_fire_recvW1_0 {s : Config PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : RepairedInvData s)
    (atPC : s.pc recvW1_0 = some (.waiting h t k))
    (hgroup : FireGroup L recvW1_0 s.toMachine (h :: t) final values) :
    RepairedInv { final with pc := Function.update s.pc recvW1_0 (some (.ready (k values))) } := by
  obtain ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩ := inv
  have hoth' : ∀ b, b ∉ combineAgents →
      Function.update s.pc recvW1_0 (some (.ready (k values))) b = none := by
    intro b hb
    have hne : b ≠ recvW1_0 := fun e => hb (e ▸ by simp [combineAgents])
    simpa [Function.update_of_ne hne] using hoth b hb
  have hph_s1_lt3 : s1 < 3 → w0 = 0 ∧ r1 = 0 ∧ r2 = 0 := by
    intro hs; have h1 : w0 = 0 := by by_contra h; have := hph.w0_1 (by omega); omega
    have h2 : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have h3 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2, h3⟩
  have hph_s1_lt6 : s1 < 6 → w0 < 6 ∧ r2 = 0 := by
    intro hs; have h1 : w0 < 6 := by by_contra h; have := hph.w0_6 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt5 : w0 < 5 → s1 < 4 ∧ r2 = 0 := by
    intro hw; have h1 : s1 < 4 := by by_contra h; have := hph.s1_4 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt7 : w0 < 7 → r2 = 0 := by
    intro hw; by_contra h; have := hph.r2_1 (by omega); omega
  have hph_r1_lt5 : r1 < 5 → w0 < 3 ∧ s1 < 4 ∧ r2 = 0 := by
    intro hr; have h1 : w0 < 3 := by by_contra h; have := hph.w0_3 (by omega); omega
    have ⟨h2, h3⟩ := hph_w0_lt5 (by omega)
    exact ⟨h1, h2, h3⟩
  have hph_r2_lt5 : r2 < 5 → w0 < 8 := by
    intro hr; by_contra h; have := hph.w0_8 (by omega); omega
  have hph_s0_lt3 : s0 < 3 → u0 = 0 ∧ u1 = 0 := by
    intro hs; have h1 : u0 = 0 := by by_contra h; have := hph.u0_1 (by omega); omega
    have h2 : u1 = 0 := by by_contra h; have := hph.u1_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_u0_lt2 : u0 < 2 → u1 = 0 := by
    intro hu; by_contra h; have := hph.u1_1 (by omega); omega
  have hph_u1_lt6 : u1 < 6 → u0 < 3 := by
    intro hu; by_contra h; have := hph.u0_3 (by omega); omega
  obtain ⟨hn, rfl, rfl, st'⟩ := agentState_fire_self st_r1 atPC
  obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
  have hlen : (combineScript repairedVariant recvW1_0).length = 5 := rfl
  have hlt5 : r1 < 5 := by omega
  rcases (by omega : r1 = 0 ∨ r1 = 1 ∨ r1 = 2 ∨ r1 = 3 ∨ r1 = 4) with rfl | rfl | rfl | rfl | rfl
  · -- recvW1_0 step 0: wait sharedTail 0 >= 1 (cta acq), stage0: 4 → 5
    simp only [combineScript_recvW1_0] at hfire ⊢; simp only [scriptRecvW1_0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have hstail : (if w0 ≥ 7 then 2 else if w0 ≥ 2 then 1 else 0) ≥ 1 := by
      rw [count_word_eq s.mem (sharedTail 0) _ hmem.stail0] at hcnt
      cases hcnt; exact hcmp
    have hw0_ge2 : w0 ≥ 2 := by split_ifs at hstail <;> omega
    have ⟨hw0_lt3, hs1_lt4, hr2⟩ := hph_r1_lt5 (by omega)
    have hw0_eq : w0 = 2 := by omega
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hst_old : stage0 s1 w0 0 r2 = 4 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    have hst_new : stage0 s1 w0 1 r2 = 5 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ sharedTail 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_0 ⟨recvW1_0, .wait (.word (sharedTail 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW1_0 ⟨recvW1_0, .wait (.word (sharedTail 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (⟨.word (sharedTail 0), .atomic .cta .release, .atomic .cta .acquire,
          by simp [Event.releaseOf?, AccessKind.writes], by simp [Event.acquireOf?],
          by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, recvW0_0, recvW1_0, Agent.cta?]⟩)
    apply Nonempty.intro; refine ⟨s1, w0, 1, r2, s0, u0, u1, cs1, cw0, _, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0, (st' _ _ _ _),
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, fun _ => by omega, fun h => by have := hph.w0_3 h; omega, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      by omega, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_cta0 recvW1_0 _ (sharedTail 0) .acquire _ rfl (by simp [isCta0SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out00_none (by omega)) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW1_0 step 1: load channelSlot 0 (plain), captures 3, stage0: 5 → 6
    simp only [combineScript_recvW1_0] at hfire ⊢; simp only [scriptRecvW1_0, repairedVariant] at hfire ⊢
    cases hfire with | load _ _ _ =>
    have hw0_ge2 : w0 ≥ 2 := hph.r1_1 (by omega)
    have ⟨hw0_lt3, hs1_lt4, hr2⟩ := hph_r1_lt5 (by omega)
    have hw0_eq : w0 = 2 := by omega
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hst_old : stage0 s1 w0 1 r2 = 5 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    have hst_new : stage0 s1 w0 2 r2 = 6 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hslot3 : s.mem.cell (channelSlot 0) = .of .nat 3 := by
      simpa [hs1_eq] using hmem.slot0
    have hnoOther : ∀ p, p ≠ channelSlot 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_0 ⟨recvW1_0, .access .load (channelSlot 0) .plain, .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW1_0 ⟨recvW1_0, .access .load (channelSlot 0) .plain, .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, w0, 2, r2, s0, u0, u1, cs1, cw0, _, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0, (st' _ _ _ _),
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, fun _ => by omega, fun h => by have := hph.w0_3 h; omega, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      fun _ => by simp [hslot3], hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_plain recvW1_0 _ (channelSlot 0) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out00_none (by omega)) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_extend hhist.slot0_ord (lift_frontier_hb hold hedge),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW1_0 step 2: store recvOut 0 0 := 4 (plain), stage0 stays 6
    simp only [combineScript_recvW1_0] at hfire ⊢; simp only [scriptRecvW1_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hw0_ge2 : w0 ≥ 2 := hph.r1_1 (by omega)
    have ⟨hw0_lt3, hs1_lt4, hr2⟩ := hph_r1_lt5 (by omega)
    have hw0_eq : w0 = 2 := by omega
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hcap3 : cr1 = some (.of .nat 3) := hcr1 (by omega)
    have hval4 : addNatCell 1 cr1 = .of .nat 4 := by rw [hcap3]; rfl
    have hnoOther : ∀ p, p ≠ recvOut 0 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_0 ⟨recvW1_0, .access .store (recvOut 0 0) .plain, .store (addNatCell 1 cr1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hst6 : stage0 s1 w0 2 r2 = 6 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    have hst6' : stage0 s1 w0 3 r2 = 6 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    apply Nonempty.intro; refine ⟨s1, w0, 3, r2, s0, u0, u1, cs1, cw0, _, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0, (st' _ _ _ _),
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, fun _ => by omega, fun h => by have := hph.w0_3 h; omega, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      fun _ => hcap3, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by simp [hval4])
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_plain recvW1_0 _ (recvOut 0 0) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_first (hhist.out00_none (by omega)),
       by omega,
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       hst6' ▸ hst6 ▸ frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW1_0 step 3: store warpHead 0 := 1 (cta rel), stage0 stays 6
    simp only [combineScript_recvW1_0] at hfire ⊢; simp only [scriptRecvW1_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hw0_ge2 : w0 ≥ 2 := hph.r1_1 (by omega)
    have ⟨hw0_lt3, hs1_lt4, hr2⟩ := hph_r1_lt5 (by omega)
    have hw0_eq : w0 = 2 := by omega
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hst6 : stage0 s1 w0 3 r2 = 6 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    apply Nonempty.intro; refine ⟨s1, w0, 4, r2, s0, u0, u1, cs1, cw0, _, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0, (st' _ _ _ _),
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, fun _ => by omega, fun h => by have := hph.w0_3 h; omega, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      fun _ => hcr1 (by omega), hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by simp [hr2])
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      histInv_append_neutral hhist
        (wt_cta0 recvW1_0 _ (warpHead 0) .release _ rfl (by simp [isCta0SyncAddr])
          (by simp [Event.accesses]))
        (by simp [stage0, hs1_eq, hw0_eq, hr2]) rfl ⟨by omega, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpHead, channelSlot, recvOut] at hp)
        ⟨by rw [hst6]; intro h; omega,
         by rw [hst6]; intro h; omega,
         by rw [hst6]; intro h; omega,
         by rw [hst6]; intro h; omega,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc
            exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc
            exact absurd hacc.2.1 (by decide)⟩⟩
  · -- recvW1_0 step 4: store warpRetired 0 := 1 (cta rel), stage0: 6 → 7
    simp only [combineScript_recvW1_0] at hfire ⊢; simp only [scriptRecvW1_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hw0_ge2 : w0 ≥ 2 := hph.r1_1 (by omega)
    have ⟨hw0_lt3, hs1_lt4, hr2⟩ := hph_r1_lt5 (by omega)
    have hw0_eq : w0 = 2 := by omega
    have hs1_ge3 : s1 ≥ 3 := hph.w0_1 (by omega)
    have hs1_eq : s1 = 3 := by omega
    have hst_old : stage0 s1 w0 4 r2 = 6 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    have hst_new : stage0 s1 w0 5 r2 = 7 := by simp [stage0, hs1_eq, hw0_eq, hr2]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ warpRetired 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_0 ⟨recvW1_0, .access .store (warpRetired 0) (.atomic .cta .release), .store (.of .nat 1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW1_0 ⟨recvW1_0, .access .store (warpRetired 0) (.atomic .cta .release), .store (.of .nat 1)⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, w0, 5, r2, s0, u0, u1, cs1, cw0, _, cr2, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0, (st' _ _ _ _),
      agentState_update_ne (by decide) st_r2, agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, fun _ => by omega, fun _ => by omega, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      fun _ => hcr1 (by omega), hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by simp [hr2])
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_cta0 recvW1_0 _ (warpRetired 0) .release _ rfl (by simp [isCta0SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       by omega,
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩


private theorem repairedInv_fire_recvW2_0 {s : Config PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : RepairedInvData s)
    (atPC : s.pc recvW2_0 = some (.waiting h t k))
    (hgroup : FireGroup L recvW2_0 s.toMachine (h :: t) final values) :
    RepairedInv { final with pc := Function.update s.pc recvW2_0 (some (.ready (k values))) } := by
  obtain ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩ := inv
  have hoth' : ∀ b, b ∉ combineAgents →
      Function.update s.pc recvW2_0 (some (.ready (k values))) b = none := by
    intro b hb
    have hne : b ≠ recvW2_0 := fun e => hb (e ▸ by simp [combineAgents])
    simpa [Function.update_of_ne hne] using hoth b hb
  have hph_s1_lt3 : s1 < 3 → w0 = 0 ∧ r1 = 0 ∧ r2 = 0 := by
    intro hs; have h1 : w0 = 0 := by by_contra h; have := hph.w0_1 (by omega); omega
    have h2 : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have h3 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2, h3⟩
  have hph_s1_lt6 : s1 < 6 → w0 < 6 ∧ r2 = 0 := by
    intro hs; have h1 : w0 < 6 := by by_contra h; have := hph.w0_6 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt5 : w0 < 5 → s1 < 4 ∧ r2 = 0 := by
    intro hw; have h1 : s1 < 4 := by by_contra h; have := hph.s1_4 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt7 : w0 < 7 → r2 = 0 := by
    intro hw; by_contra h; have := hph.r2_1 (by omega); omega
  have hph_r1_lt5 : r1 < 5 → w0 < 3 ∧ s1 < 4 ∧ r2 = 0 := by
    intro hr; have h1 : w0 < 3 := by by_contra h; have := hph.w0_3 (by omega); omega
    have ⟨h2, h3⟩ := hph_w0_lt5 (by omega)
    exact ⟨h1, h2, h3⟩
  have hph_r2_lt5 : r2 < 5 → w0 < 8 := by
    intro hr; by_contra h; have := hph.w0_8 (by omega); omega
  have hph_s0_lt3 : s0 < 3 → u0 = 0 ∧ u1 = 0 := by
    intro hs; have h1 : u0 = 0 := by by_contra h; have := hph.u0_1 (by omega); omega
    have h2 : u1 = 0 := by by_contra h; have := hph.u1_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_u0_lt2 : u0 < 2 → u1 = 0 := by
    intro hu; by_contra h; have := hph.u1_1 (by omega); omega
  have hph_u1_lt6 : u1 < 6 → u0 < 3 := by
    intro hu; by_contra h; have := hph.u0_3 (by omega); omega
  obtain ⟨hn, rfl, rfl, st'⟩ := agentState_fire_self st_r2 atPC
  obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
  have hlen : (combineScript repairedVariant recvW2_0).length = 5 := rfl
  have hlt5 : r2 < 5 := by omega
  rcases (by omega : r2 = 0 ∨ r2 = 1 ∨ r2 = 2 ∨ r2 = 3 ∨ r2 = 4) with rfl | rfl | rfl | rfl | rfl
  · -- recvW2_0 step 0: wait sharedTail 0 >= 2 (cta acq), stage0: 14 → 15
    simp only [combineScript_recvW2_0] at hfire ⊢; simp only [scriptRecvW2_0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have hstail : (if w0 ≥ 7 then 2 else if w0 ≥ 2 then 1 else 0) ≥ 2 := by
      rw [count_word_eq s.mem (sharedTail 0) _ hmem.stail0] at hcnt
      cases hcnt; exact hcmp
    have hw0_ge7 : w0 ≥ 7 := by split_ifs at hstail <;> omega
    have hw0_lt8 : w0 < 8 := hph_r2_lt5 (by omega)
    have hw0_eq : w0 = 7 := by omega
    have hst_old : stage0 s1 w0 r1 0 = 14 := by simp [stage0, hw0_eq]
    have hst_new : stage0 s1 w0 r1 1 = 15 := by simp [stage0]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hnoOther : ∀ p, p ≠ sharedTail 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW2_0 ⟨recvW2_0, .wait (.word (sharedTail 0)) .ge 2 (.atomic .cta .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW2_0 ⟨recvW2_0, .wait (.word (sharedTail 0)) .ge 2 (.atomic .cta .acquire), .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (⟨.word (sharedTail 0), .atomic .cta .release, .atomic .cta .acquire,
          by simp [Event.releaseOf?, AccessKind.writes], by simp [Event.acquireOf?],
          by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, recvW0_0, recvW2_0, Agent.cta?]⟩)
    apply Nonempty.intro; refine ⟨s1, w0, r1, 1, s0, u0, u1, cs1, cw0, cr1, _, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, (st' _ _ _ _), agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, fun _ => by omega, fun h => by have := hph.w0_8 h; omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, by omega, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_cta0 recvW2_0 _ (sharedTail 0) .acquire _ rfl (by simp [isCta0SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out01_none (by omega)) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW2_0 step 1: load channelSlot 0 (plain), captures 5, stage0: 15 → 16
    simp only [combineScript_recvW2_0] at hfire ⊢; simp only [scriptRecvW2_0, repairedVariant] at hfire ⊢
    cases hfire with | load _ _ _ =>
    have hw0_ge7 : w0 ≥ 7 := hph.r2_1 (by omega)
    have hs1_ge6 : s1 ≥ 6 := hph.w0_6 (by omega)
    have hst_old : stage0 s1 w0 r1 1 = 15 := by simp [stage0]
    have hst_new : stage0 s1 w0 r1 2 = 16 := by simp [stage0]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier0] using hhist.front0
    have hslot5 : s.mem.cell (channelSlot 0) = .of .nat 5 := by
      simpa [show s1 ≥ 5 by omega] using hmem.slot0
    have hnoOther : ∀ p, p ≠ channelSlot 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW2_0 ⟨recvW2_0, .access .load (channelSlot 0) .plain, .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW2_0 ⟨recvW2_0, .access .load (channelSlot 0) .plain, .noValue⟩]) (channelSlot 0) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, w0, r1, 2, s0, u0, u1, cs1, cw0, cr1, _, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, (st' _ _ _ _), agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, fun _ => by omega, fun h => by have := hph.w0_8 h; omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, fun _ => by simp [hslot5], hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_plain recvW2_0 _ (channelSlot 0) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out01_none (by omega)) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by rw [hst_new]; trivial,
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_extend hhist.slot0_ord (lift_frontier_hb hold hedge),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW2_0 step 2: store recvOut 0 1 := 5 (plain), stage0 stays 16
    simp only [combineScript_recvW2_0] at hfire ⊢; simp only [scriptRecvW2_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hcap5 : cr2 = some (.of .nat 5) := hcr2 (by omega)
    have hval5 : addNatCell 0 cr2 = .of .nat 5 := by rw [hcap5]; rfl
    have hnoOther : ∀ p, p ≠ recvOut 0 1 → ∀ kd m,
        ¬ (Occurrence.issued recvW2_0 ⟨recvW2_0, .access .store (recvOut 0 1) .plain, .store (addNatCell 0 cr2)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    apply Nonempty.intro; refine ⟨s1, w0, r1, 3, s0, u0, u1, cs1, cw0, cr1, _, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, (st' _ _ _ _), agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, fun _ => hph.r2_1 (by omega), fun h => by have := hph.w0_8 h; omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, fun _ => hcap5, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by simp [hval5])
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_plain recvW2_0 _ (recvOut 0 1) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_first (hhist.out01_none (by omega)),
       by omega,
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       by simp [stage0, Frontier0],
       frontier1_keep hhist.front1 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW2_0 step 3: store warpHead 0 := 2 (cta rel), stage0 stays 16
    simp only [combineScript_recvW2_0] at hfire ⊢; simp only [scriptRecvW2_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hst16 : stage0 s1 w0 r1 3 = 16 := by simp [stage0]
    apply Nonempty.intro; refine ⟨s1, w0, r1, 4, s0, u0, u1, cs1, cw0, cr1, _, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, (st' _ _ _ _), agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, fun _ => hph.r2_1 (by omega), fun h => by have := hph.w0_8 h; omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, fun _ => hcr2 (by omega), hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      histInv_append_neutral hhist
        (wt_cta0 recvW2_0 _ (warpHead 0) .release _ rfl (by simp [isCta0SyncAddr])
          (by simp [Event.accesses]))
        (by simp [stage0]) rfl ⟨id, by omega, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpHead, channelSlot, recvOut] at hp)
        ⟨by rw [hst16]; intro h; omega, by rw [hst16]; intro h; omega,
         by rw [hst16]; intro h; omega, by rw [hst16]; intro h; omega,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide)⟩⟩
  · -- recvW2_0 step 4: store warpRetired 0 := 2 (cta rel), stage0 stays 16
    simp only [combineScript_recvW2_0] at hfire ⊢; simp only [scriptRecvW2_0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hst16 : stage0 s1 w0 r1 4 = 16 := by simp [stage0]
    apply Nonempty.intro; refine ⟨s1, w0, r1, 5, s0, u0, u1, cs1, cw0, cr1, _, cs0, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, (st' _ _ _ _), agentState_update_ne (by decide) st_s0,
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, fun _ => hph.r2_1 (by omega), fun _ => by omega,
       hph.u0_1, hph.u1_1, hph.u0_3⟩,
      hcr1, fun _ => hcr2 (by omega), hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      histInv_append_neutral hhist
        (wt_cta0 recvW2_0 _ (warpRetired 0) .release _ rfl (by simp [isCta0SyncAddr])
          (by simp [Event.accesses]))
        (by simp [stage0]) rfl ⟨id, by omega, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpRetired, channelSlot, recvOut] at hp)
        ⟨by rw [hst16]; intro h; omega, by rw [hst16]; intro h; omega,
         by rw [hst16]; intro h; omega, by rw [hst16]; intro h; omega,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide)⟩⟩


private theorem repairedInv_fire_sender0 {s : Config PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : RepairedInvData s)
    (atPC : s.pc sender0 = some (.waiting h t k))
    (hgroup : FireGroup L sender0 s.toMachine (h :: t) final values) :
    RepairedInv { final with pc := Function.update s.pc sender0 (some (.ready (k values))) } := by
  obtain ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩ := inv
  have hoth' : ∀ b, b ∉ combineAgents →
      Function.update s.pc sender0 (some (.ready (k values))) b = none := by
    intro b hb
    have hne : b ≠ sender0 := fun e => hb (e ▸ by simp [combineAgents])
    simpa [Function.update_of_ne hne] using hoth b hb
  have hph_s1_lt3 : s1 < 3 → w0 = 0 ∧ r1 = 0 ∧ r2 = 0 := by
    intro hs; have h1 : w0 = 0 := by by_contra h; have := hph.w0_1 (by omega); omega
    have h2 : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have h3 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2, h3⟩
  have hph_s1_lt6 : s1 < 6 → w0 < 6 ∧ r2 = 0 := by
    intro hs; have h1 : w0 < 6 := by by_contra h; have := hph.w0_6 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt5 : w0 < 5 → s1 < 4 ∧ r2 = 0 := by
    intro hw; have h1 : s1 < 4 := by by_contra h; have := hph.s1_4 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt7 : w0 < 7 → r2 = 0 := by
    intro hw; by_contra h; have := hph.r2_1 (by omega); omega
  have hph_r1_lt5 : r1 < 5 → w0 < 3 ∧ s1 < 4 ∧ r2 = 0 := by
    intro hr; have h1 : w0 < 3 := by by_contra h; have := hph.w0_3 (by omega); omega
    have ⟨h2, h3⟩ := hph_w0_lt5 (by omega)
    exact ⟨h1, h2, h3⟩
  have hph_r2_lt5 : r2 < 5 → w0 < 8 := by
    intro hr; by_contra h; have := hph.w0_8 (by omega); omega
  have hph_s0_lt3 : s0 < 3 → u0 = 0 ∧ u1 = 0 := by
    intro hs; have h1 : u0 = 0 := by by_contra h; have := hph.u0_1 (by omega); omega
    have h2 : u1 = 0 := by by_contra h; have := hph.u1_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_u0_lt2 : u0 < 2 → u1 = 0 := by
    intro hu; by_contra h; have := hph.u1_1 (by omega); omega
  have hph_u1_lt6 : u1 < 6 → u0 < 3 := by
    intro hu; by_contra h; have := hph.u0_3 (by omega); omega
  obtain ⟨hn, rfl, rfl, st'⟩ := agentState_fire_self st_s0 atPC
  obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
  have hlen : (combineScript repairedVariant sender0).length = 3 := rfl
  have hlt3 : s0 < 3 := by omega
  rcases (by omega : s0 = 0 ∨ s0 = 1 ∨ s0 = 2) with rfl | rfl | rfl
  · -- sender0 step 0: wait head1 >= 0 (sys acq), stage1 stays 0
    simp only [combineScript_sender0] at hfire ⊢; simp only [scriptSender0, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ _ _ _ =>
    have ⟨hu0, hu1⟩ := hph_s0_lt3 (by omega)
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, 1, u0, u1, cs1, cw0, cr1, cr2, _, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2, (st' _ _ _ _),
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       fun h => by omega, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      histInv_append_neutral hhist
        (wt_sys sender0 _ (channelHead 1) .acquire _ (by simp [isSysSyncAddr])
          (by simp [Event.accesses]))
        rfl (by simp [stage1, hu0, hu1]) ⟨id, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, channelHead, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl⟩⟩
  · -- sender0 step 1: store channelSlot 1 := 2 (plain), stage1: 0 → 1
    simp only [combineScript_sender0] at hfire ⊢; simp only [scriptSender0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have ⟨hu0, hu1⟩ := hph_s0_lt3 (by omega)
    have hst_old : stage1 1 u0 u1 = 0 := by simp [stage1, hu0, hu1]
    have hst_new : stage1 2 u0 u1 = 1 := by simp [stage1, hu0, hu1]
    have hnone1 : ∀ (k : Nat) z kd m, s.history[k]? = some z → ¬ z.access (channelSlot 1) kd m := by
      simpa [hst_old, Frontier1] using hhist.front1
    have hnoOther : ∀ p, p ≠ channelSlot 1 → ∀ kd m,
        ¬ (Occurrence.issued sender0 ⟨sender0, .access .store (channelSlot 1) .plain, .store (.of .nat 2)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, 2, u0, u1, cs1, cw0, cr1, cr2, _, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2, (st' _ _ _ _),
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       fun h => by omega, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_plain sender0 _ (channelSlot 1) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _, ?_, rfl⟩
          intro k z kd m hkz hacc
          rcases getElem?_append_cases hkz with ⟨_, hkz'⟩ | ⟨rfl, _⟩
          · exact absurd hacc (hnone1 k z kd m hkz')
          · exact Or.inl rfl,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_extend hhist.slot1_ord (fun k z kd m hkz hacc => absurd hacc (hnone1 k z kd m hkz))⟩⟩
  · -- sender0 step 2: store channelTail 1 := 1 (sys rel), stage1: 1 → 2
    simp only [combineScript_sender0] at hfire ⊢; simp only [scriptSender0, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have ⟨hu0, hu1⟩ := hph_s0_lt3 (by omega)
    have hst_old : stage1 2 u0 u1 = 1 := by simp [stage1, hu0, hu1]
    have hst_new : stage1 3 u0 u1 = 2 := by simp [stage1, hu0, hu1]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier1] using hhist.front1
    have hnoOther : ∀ p, p ≠ channelTail 1 → ∀ kd m,
        ¬ (Occurrence.issued sender0 ⟨sender0, .access .store (channelTail 1) (.atomic .sys .release), .store (.of .nat 1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued sender0 ⟨sender0, .access .store (channelTail 1) (.atomic .sys .release), .store (.of .nat 1)⟩]) (channelSlot 1) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, 3, u0, u1, cs1, cw0, cr1, cr2, _, cu0, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2, (st' _ _ _ _),
      agentState_update_ne (by decide) st_u0, agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       fun _ => by omega, hph.u1_1, hph.u0_3⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_sys sender0 _ (channelTail 1) .release _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩


private theorem repairedInv_fire_recvW0_1 {s : Config PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : RepairedInvData s)
    (atPC : s.pc recvW0_1 = some (.waiting h t k))
    (hgroup : FireGroup L recvW0_1 s.toMachine (h :: t) final values) :
    RepairedInv { final with pc := Function.update s.pc recvW0_1 (some (.ready (k values))) } := by
  obtain ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩ := inv
  have hoth' : ∀ b, b ∉ combineAgents →
      Function.update s.pc recvW0_1 (some (.ready (k values))) b = none := by
    intro b hb
    have hne : b ≠ recvW0_1 := fun e => hb (e ▸ by simp [combineAgents])
    simpa [Function.update_of_ne hne] using hoth b hb
  have hph_s1_lt3 : s1 < 3 → w0 = 0 ∧ r1 = 0 ∧ r2 = 0 := by
    intro hs; have h1 : w0 = 0 := by by_contra h; have := hph.w0_1 (by omega); omega
    have h2 : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have h3 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2, h3⟩
  have hph_s1_lt6 : s1 < 6 → w0 < 6 ∧ r2 = 0 := by
    intro hs; have h1 : w0 < 6 := by by_contra h; have := hph.w0_6 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt5 : w0 < 5 → s1 < 4 ∧ r2 = 0 := by
    intro hw; have h1 : s1 < 4 := by by_contra h; have := hph.s1_4 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt7 : w0 < 7 → r2 = 0 := by
    intro hw; by_contra h; have := hph.r2_1 (by omega); omega
  have hph_r1_lt5 : r1 < 5 → w0 < 3 ∧ s1 < 4 ∧ r2 = 0 := by
    intro hr; have h1 : w0 < 3 := by by_contra h; have := hph.w0_3 (by omega); omega
    have ⟨h2, h3⟩ := hph_w0_lt5 (by omega)
    exact ⟨h1, h2, h3⟩
  have hph_r2_lt5 : r2 < 5 → w0 < 8 := by
    intro hr; by_contra h; have := hph.w0_8 (by omega); omega
  have hph_s0_lt3 : s0 < 3 → u0 = 0 ∧ u1 = 0 := by
    intro hs; have h1 : u0 = 0 := by by_contra h; have := hph.u0_1 (by omega); omega
    have h2 : u1 = 0 := by by_contra h; have := hph.u1_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_u0_lt2 : u0 < 2 → u1 = 0 := by
    intro hu; by_contra h; have := hph.u1_1 (by omega); omega
  have hph_u1_lt6 : u1 < 6 → u0 < 3 := by
    intro hu; by_contra h; have := hph.u0_3 (by omega); omega
  obtain ⟨hn, rfl, rfl, st'⟩ := agentState_fire_self st_u0 atPC
  obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
  have hlen : (combineScript repairedVariant recvW0_1).length = 4 := rfl
  have hlt4 : u0 < 4 := by omega
  rcases (by omega : u0 = 0 ∨ u0 = 1 ∨ u0 = 2 ∨ u0 = 3) with rfl | rfl | rfl | rfl
  · -- recvW0_1 step 0: wait tail1 >= 1 (sys acq), stage1: 2 → 3
    simp only [combineScript_recvW0_1] at hfire ⊢; simp only [scriptRecvW0_1, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have htail : (if s0 ≥ 3 then 1 else 0) ≥ 1 := by
      rw [count_word_eq s.mem (channelTail 1) _ hmem.tail1] at hcnt
      cases hcnt; exact hcmp
    have hs0_ge3 : s0 ≥ 3 := by split_ifs at htail <;> omega
    have hu1_eq : u1 = 0 := hph_u0_lt2 (by omega)
    have hst_old : stage1 s0 0 u1 = 2 := by simp [stage1, hs0_ge3, hu1_eq]
    have hst_new : stage1 s0 1 u1 = 3 := by simp [stage1, hu1_eq]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier1] using hhist.front1
    have hnoOther : ∀ p, p ≠ channelTail 1 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_1 ⟨recvW0_1, .wait (.word (channelTail 1)) .ge 1 (.atomic .sys .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_1 ⟨recvW0_1, .wait (.word (channelTail 1)) .ge 1 (.atomic .sys .acquire), .noValue⟩]) (channelSlot 1) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (⟨.word (channelTail 1), .atomic .sys .release, .atomic .sys .acquire,
          by simp [Event.releaseOf?, AccessKind.writes], by simp [Event.acquireOf?],
          by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩)
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, 1, u1, cs1, cw0, cr1, cr2, cs0, _, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, (st' _ _ _ _), agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       fun _ => by omega, by omega, by omega⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_sys recvW0_1 _ (channelTail 1) .acquire _ (by simp [isSysSyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_1 step 1: store sharedTail 1 := 1 (cta rel), stage1: 3 → 4
    simp only [combineScript_recvW0_1] at hfire ⊢; simp only [scriptRecvW0_1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hs0_ge3 : s0 ≥ 3 := hph.u0_1 (by omega)
    have hu1_eq : u1 = 0 := hph_u0_lt2 (by omega)
    have hst_old : stage1 s0 1 u1 = 3 := by simp [stage1, hu1_eq]
    have hst_new : stage1 s0 2 u1 = 4 := by simp [stage1, hu1_eq]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier1] using hhist.front1
    have hnoOther : ∀ p, p ≠ sharedTail 1 → ∀ kd m,
        ¬ (Occurrence.issued recvW0_1 ⟨recvW0_1, .access .store (sharedTail 1) (.atomic .cta .release), .store (.of .nat 1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW0_1 ⟨recvW0_1, .access .store (sharedTail 1) (.atomic .cta .release), .store (.of .nat 1)⟩]) (channelSlot 1) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, 2, u1, cs1, cw0, cr1, cr2, cs0, _, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, (st' _ _ _ _), agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       fun _ => by omega, fun _ => by omega, by omega⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_cta1 recvW0_1 _ (sharedTail 1) .release _ rfl (by simp [isCta1SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out10_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out11_none hr) (hnoOther _ (by decide)),
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl, noWriteAfter_self _ _ _⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW0_1 step 2: wait warpRetired 1 >= 1 (cta acq), stage1 stays 6
    simp only [combineScript_recvW0_1] at hfire ⊢; simp only [scriptRecvW0_1, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have hwret : (if u1 ≥ 6 then 1 else 0) ≥ 1 := by
      rw [count_word_eq s.mem (warpRetired 1) _ hmem.wret1] at hcnt
      cases hcnt; exact hcmp
    have hu1_ge6 : u1 ≥ 6 := by split_ifs at hwret <;> omega
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, 3, u1, cs1, cw0, cr1, cr2, cs0, _, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, (st' _ _ _ _), agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       fun _ => hph.u0_1 (by omega), fun _ => by omega, fun _ => by omega⟩,
      hcr1, hcr2, hcu1,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      histInv_append_neutral hhist
        (wt_cta1 recvW0_1 _ (warpRetired 1) .acquire _ rfl (by simp [isCta1SyncAddr])
          (by simp [Event.accesses]))
        rfl (by simp [stage1, show u1 ≥ 2 by omega]) ⟨id, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpRetired, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl,
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hacc.1 ▸ rfl⟩⟩
  · -- recvW0_1 step 3: store channelHead 1 := 1 (sys rel), stage1 stays 6
    simp only [combineScript_recvW0_1] at hfire ⊢; simp only [scriptRecvW0_1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hu1_ge6 : u1 ≥ 6 := hph.u0_3 (by omega)
    have hst6 : stage1 s0 3 u1 = 6 := by simp [stage1, show u1 ≥ 2 by omega]
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, 4, u1, cs1, cw0, cr1, cr2, cs0, _, cu1,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, (st' _ _ _ _), agentState_update_ne (by decide) st_u1,
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       fun _ => hph.u0_1 (by omega), fun _ => by omega, fun _ => by omega⟩,
      hcr1, hcr2, hcu1,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      histInv_append_neutral hhist
        (wt_sys recvW0_1 _ (channelHead 1) .release _ (by simp [isSysSyncAddr])
          (by simp [Event.accesses]))
        rfl (by simp [stage1, show u1 ≥ 2 by omega]) ⟨id, id, id, id⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, channelHead, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by rw [hst6]; intro h; omega, by rw [hst6]; intro h; omega⟩⟩


private theorem repairedInv_fire_recvW1_1 {s : Config PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : RepairedInvData s)
    (atPC : s.pc recvW1_1 = some (.waiting h t k))
    (hgroup : FireGroup L recvW1_1 s.toMachine (h :: t) final values) :
    RepairedInv { final with pc := Function.update s.pc recvW1_1 (some (.ready (k values))) } := by
  obtain ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩ := inv
  have hoth' : ∀ b, b ∉ combineAgents →
      Function.update s.pc recvW1_1 (some (.ready (k values))) b = none := by
    intro b hb
    have hne : b ≠ recvW1_1 := fun e => hb (e ▸ by simp [combineAgents])
    simpa [Function.update_of_ne hne] using hoth b hb
  have hph_s1_lt3 : s1 < 3 → w0 = 0 ∧ r1 = 0 ∧ r2 = 0 := by
    intro hs; have h1 : w0 = 0 := by by_contra h; have := hph.w0_1 (by omega); omega
    have h2 : r1 = 0 := by by_contra h; have := hph.r1_1 (by omega); omega
    have h3 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2, h3⟩
  have hph_s1_lt6 : s1 < 6 → w0 < 6 ∧ r2 = 0 := by
    intro hs; have h1 : w0 < 6 := by by_contra h; have := hph.w0_6 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt5 : w0 < 5 → s1 < 4 ∧ r2 = 0 := by
    intro hw; have h1 : s1 < 4 := by by_contra h; have := hph.s1_4 (by omega); omega
    have h2 : r2 = 0 := by by_contra h; have := hph.r2_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_w0_lt7 : w0 < 7 → r2 = 0 := by
    intro hw; by_contra h; have := hph.r2_1 (by omega); omega
  have hph_r1_lt5 : r1 < 5 → w0 < 3 ∧ s1 < 4 ∧ r2 = 0 := by
    intro hr; have h1 : w0 < 3 := by by_contra h; have := hph.w0_3 (by omega); omega
    have ⟨h2, h3⟩ := hph_w0_lt5 (by omega)
    exact ⟨h1, h2, h3⟩
  have hph_r2_lt5 : r2 < 5 → w0 < 8 := by
    intro hr; by_contra h; have := hph.w0_8 (by omega); omega
  have hph_s0_lt3 : s0 < 3 → u0 = 0 ∧ u1 = 0 := by
    intro hs; have h1 : u0 = 0 := by by_contra h; have := hph.u0_1 (by omega); omega
    have h2 : u1 = 0 := by by_contra h; have := hph.u1_1 (by omega); omega
    exact ⟨h1, h2⟩
  have hph_u0_lt2 : u0 < 2 → u1 = 0 := by
    intro hu; by_contra h; have := hph.u1_1 (by omega); omega
  have hph_u1_lt6 : u1 < 6 → u0 < 3 := by
    intro hu; by_contra h; have := hph.u0_3 (by omega); omega
  obtain ⟨hn, rfl, rfl, st'⟩ := agentState_fire_self st_u1 atPC
  obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
  have hlen : (combineScript repairedVariant recvW1_1).length = 6 := rfl
  have hlt6 : u1 < 6 := by omega
  rcases (by omega : u1 = 0 ∨ u1 = 1 ∨ u1 = 2 ∨ u1 = 3 ∨ u1 = 4 ∨ u1 = 5) with rfl | rfl | rfl | rfl | rfl | rfl
  · -- recvW1_1 step 0: wait sharedTail 1 >= 1 (cta acq), stage1: 4 → 5
    simp only [combineScript_recvW1_1] at hfire ⊢; simp only [scriptRecvW1_1, repairedVariant] at hfire ⊢
    cases hfire with | wait _ _ _ _ _ old hcnt hcmp =>
    have hstail : (if u0 ≥ 2 then 1 else 0) ≥ 1 := by
      rw [count_word_eq s.mem (sharedTail 1) _ hmem.stail1] at hcnt
      cases hcnt; exact hcmp
    have hu0_ge2 : u0 ≥ 2 := by split_ifs at hstail <;> omega
    have hu0_lt3 : u0 < 3 := hph_u1_lt6 (by omega)
    have hu0_eq : u0 = 2 := by omega
    have hst_old : stage1 s0 u0 0 = 4 := by simp [stage1, hu0_eq]
    have hst_new : stage1 s0 u0 1 = 5 := by simp [stage1]
    obtain ⟨i, hi, x, hix, hold, hev, hnw⟩ := by simpa [hst_old, Frontier1] using hhist.front1
    have hnoOther : ∀ p, p ≠ sharedTail 1 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_1 ⟨recvW1_1, .wait (.word (sharedTail 1)) .ge 1 (.atomic .cta .acquire), .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW1_1 ⟨recvW1_1, .wait (.word (sharedTail 1)) .ge 1 (.atomic .cta .acquire), .noValue⟩]) (channelSlot 1) i s.history.length :=
      simpleHB_sync hi hix hev rfl rfl hnw
        (⟨.word (sharedTail 1), .atomic .cta .release, .atomic .cta .acquire,
          by simp [Event.releaseOf?, AccessKind.writes], by simp [Event.acquireOf?],
          by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, recvW0_1, recvW1_1, Agent.cta?]⟩)
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, u0, 1, cs1, cw0, cr1, cr2, cs0, cu0, _,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0, (st' _ _ _ _),
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, fun _ => by omega, fun h => by have := hph.u0_3 h; omega⟩,
      hcr1, hcr2, by omega,
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_cta1 recvW1_1 _ (sharedTail 1) .acquire _ rfl (by simp [isCta1SyncAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out10_none (by omega)) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out11_none (by omega)) (hnoOther _ (by decide)),
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by rw [hst_new]; refine ⟨s.history.length, by simp, _, getElem?_snoc_self _ _,
            lift_frontier_all hold hedge, rfl⟩,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW1_1 step 1: load channelSlot 1 (plain), captures 2, stage1: 5 → 6
    simp only [combineScript_recvW1_1] at hfire ⊢; simp only [scriptRecvW1_1, repairedVariant] at hfire ⊢
    cases hfire with | load _ _ _ =>
    have hu0_ge2 : u0 ≥ 2 := hph.u1_1 (by omega)
    have hs0_ge3 : s0 ≥ 3 := hph.u0_1 (by omega)
    have hst_old : stage1 s0 u0 1 = 5 := by simp [stage1]
    have hst_new : stage1 s0 u0 2 = 6 := by simp [stage1]
    obtain ⟨i, hi, x, hix, hold, hprog⟩ := by simpa [hst_old, Frontier1] using hhist.front1
    have hslot2 : s.mem.cell (channelSlot 1) = .of .nat 2 := by
      simpa [show s0 ≥ 2 by omega] using hmem.slot1
    have hnoOther : ∀ p, p ≠ channelSlot 1 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_1 ⟨recvW1_1, .access .load (channelSlot 1) .plain, .noValue⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    have hedge : SimpleHB (s.history ++ [Occurrence.issued recvW1_1 ⟨recvW1_1, .access .load (channelSlot 1) .plain, .noValue⟩]) (channelSlot 1) i s.history.length :=
      simpleHB_po hi hix hprog rfl
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, u0, 2, cs1, cw0, cr1, cr2, cs0, cu0, _,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0, (st' _ _ _ _),
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, fun _ => by omega, fun h => by have := hph.u0_3 h; omega⟩,
      hcr1, hcr2, fun _ => by simp [hslot2],
      ⟨hmem.head0, hmem.tail0, hmem.stail0, hmem.whead0, hmem.wret0, hmem.slot0, hmem.out00,
       hmem.out01, hmem.head1, hmem.tail1, hmem.stail1, hmem.whead1, hmem.wret1, hmem.slot1,
       hmem.out10, hmem.out11⟩,
      ⟨wellTyped_append hhist.wellTyped (wt_plain recvW1_1 _ (channelSlot 1) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out10_none (by omega)) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out11_none (by omega)) (hnoOther _ (by decide)),
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by rw [hst_new]; trivial,
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_extend hhist.slot1_ord (lift_frontier_hb hold hedge)⟩⟩
  · -- recvW1_1 step 2: store recvOut 1 0 := 8 (plain), stage1 stays 6
    simp only [combineScript_recvW1_1] at hfire ⊢; simp only [scriptRecvW1_1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hcap2 : cu1 = some (.of .nat 2) := hcu1 (by omega)
    have hval8 : addNatCell 6 cu1 = .of .nat 8 := by rw [hcap2]; rfl
    have hnoOther : ∀ p, p ≠ recvOut 1 0 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_1 ⟨recvW1_1, .access .store (recvOut 1 0) .plain, .store (addNatCell 6 cu1)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, u0, 3, cs1, cw0, cr1, cr2, cs0, cu0, _,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0, (st' _ _ _ _),
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, fun _ => hph.u1_1 (by omega), fun h => by have := hph.u0_3 h; omega⟩,
      hcr1, hcr2, fun _ => hcap2,
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by simp [hval8])
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      ⟨wellTyped_append hhist.wellTyped (wt_plain recvW1_1 _ (recvOut 1 0) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_first (hhist.out10_none (by omega)),
       by omega,
       out_uniq_keep hhist.out11_uniq (hnoOther _ (by decide)),
       fun _ => out_none_keep (hhist.out11_none (by omega)) (hnoOther _ (by decide)),
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by simp [stage1, Frontier1],
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW1_1 step 3: store recvOut 1 1 := 6 (plain), stage1 stays 6
    simp only [combineScript_recvW1_1] at hfire ⊢; simp only [scriptRecvW1_1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hnoOther : ∀ p, p ≠ recvOut 1 1 → ∀ kd m,
        ¬ (Occurrence.issued recvW1_1 ⟨recvW1_1, .access .store (recvOut 1 1) .plain, .store (.of .nat 6)⟩).access p kd m := by
      intro p hp kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact hp hacc.2.1
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, u0, 4, cs1, cw0, cr1, cr2, cs0, cu0, _,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0, (st' _ _ _ _),
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, fun _ => hph.u1_1 (by omega), fun h => by have := hph.u0_3 h; omega⟩,
      hcr1, hcr2, fun _ => hcu1 (by omega),
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by simp),
      ⟨wellTyped_append hhist.wellTyped (wt_plain recvW1_1 _ (recvOut 1 1) _ (by simp [isPlainAddr]) (by simp [Event.accesses])),
       out_uniq_keep hhist.out00_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out00_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out01_uniq (hnoOther _ (by decide)),
       fun hr => out_none_keep (hhist.out01_none hr) (hnoOther _ (by decide)),
       out_uniq_keep hhist.out10_uniq (hnoOther _ (by decide)),
       by omega,
       out_uniq_first (hhist.out11_none (by omega)),
       by omega,
       frontier0_keep hhist.front0 (hnoOther _ (by decide))
         ⟨fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m),
          fun _ kd m h => absurd h (hnoOther _ (by decide) kd m)⟩,
       by simp [stage1, Frontier1],
       slot_ord_keep hhist.slot0_ord (hnoOther _ (by decide)),
       slot_ord_keep hhist.slot1_ord (hnoOther _ (by decide))⟩⟩
  · -- recvW1_1 step 4: store warpHead 1 := 1 (cta rel), stage1 stays 6
    simp only [combineScript_recvW1_1] at hfire ⊢; simp only [scriptRecvW1_1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hst6 : stage1 s0 u0 4 = 6 := by simp [stage1]
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, u0, 5, cs1, cw0, cr1, cr2, cs0, cu0, _,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0, (st' _ _ _ _),
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, fun _ => hph.u1_1 (by omega), fun h => by have := hph.u0_3 h; omega⟩,
      hcr1, hcr2, fun _ => hcu1 (by omega),
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.wret1)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      histInv_append_neutral hhist
        (wt_cta1 recvW1_1 _ (warpHead 1) .release _ rfl (by simp [isCta1SyncAddr])
          (by simp [Event.accesses]))
        rfl (by simp [stage1]) ⟨id, id, by omega, by omega⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpHead, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by rw [hst6]; intro h; omega, by rw [hst6]; intro h; omega⟩⟩
  · -- recvW1_1 step 5: store warpRetired 1 := 1 (cta rel), stage1 stays 6
    simp only [combineScript_recvW1_1] at hfire ⊢; simp only [scriptRecvW1_1, repairedVariant] at hfire ⊢
    cases hfire with | store _ _ _ _ =>
    have hst6 : stage1 s0 u0 5 = 6 := by simp [stage1]
    apply Nonempty.intro; refine ⟨s1, w0, r1, r2, s0, u0, 6, cs1, cw0, cr1, cr2, cs0, cu0, _,
      agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
      agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
      agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0, (st' _ _ _ _),
      hoth', hpend,
      ⟨hph.w0_1, hph.r1_1, hph.w0_3, hph.s1_4, hph.w0_6, hph.r2_1, hph.w0_8,
       hph.u0_1, fun _ => hph.u1_1 (by omega), fun _ => by omega⟩,
      hcr1, hcr2, fun _ => hcu1 (by omega),
      memMatches_put hmem
        (by rw [if_neg (by decide)]; simpa using hmem.head0)
        (by rw [if_neg (by decide)]; simpa using hmem.tail0)
        (by rw [if_neg (by decide)]; simpa using hmem.stail0)
        (by rw [if_neg (by decide)]; simpa using hmem.whead0)
        (by rw [if_neg (by decide)]; simpa using hmem.wret0)
        (by rw [if_neg (by decide)]; simpa using hmem.slot0)
        (by rw [if_neg (by decide)]; simpa using hmem.out00)
        (by rw [if_neg (by decide)]; simpa using hmem.out01)
        (by rw [if_neg (by decide)]; simpa using hmem.head1)
        (by rw [if_neg (by decide)]; simpa using hmem.tail1)
        (by rw [if_neg (by decide)]; simpa using hmem.stail1)
        (by rw [if_neg (by decide)]; simpa using hmem.whead1)
        (by simp)
        (by rw [if_neg (by decide)]; simpa using hmem.slot1)
        (by rw [if_neg (by decide)]; simpa using hmem.out10)
        (by rw [if_neg (by decide)]; simpa using hmem.out11),
      histInv_append_neutral hhist
        (wt_cta1 recvW1_1 _ (warpRetired 1) .release _ rfl (by simp [isCta1SyncAddr])
          (by simp [Event.accesses]))
        rfl (by simp [stage1]) ⟨id, id, by omega, by omega⟩
        (by intro p kd m hp hacc; simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨_, rfl, _⟩ := hacc; simp [isPlainAddr, warpRetired, channelSlot, recvOut] at hp)
        ⟨by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by intro _ kd m hacc; simp [Occurrence.access, Event.accesses] at hacc; exact absurd hacc.2.1 (by decide),
         by rw [hst6]; intro h; omega, by rw [hst6]; intro h; omega⟩⟩


private theorem repairedInv_step {s s' : Config PC} {c : Choice}
    (inv : RepairedInv s) (hstep : step L s c s') : RepairedInv s' := by
  obtain ⟨⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
          st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
          hcr1, hcr2, hcu1, hmem, hhist⟩⟩ := inv
  cases hstep with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    have hmem_eq : mem = s.mem := by
      simp [L, twoRankCombineLaunch, combineProgram] at hseg
      subst hseg; simp at hrun; exact hrun.symm
    subst hmem_eq
    have ha : a ∈ combineAgents := by
      by_contra hna; rw [hoth a hna] at atPC; cases atPC
    have hno : ∀ p kd m, ¬ (Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)).access p kd m := by
      simp [L, twoRankCombineLaunch, combineProgram] at hseg
      subst hseg
      intro p kd m
      cases kd <;> cases m <;> simp [Occurrence.access]
    have hhist' : HistInv (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])
        s1 w0 r1 r2 s0 u0 u1 :=
      histInv_append_neutral hhist (fun p kd m h => absurd h (hno p kd m)) rfl rfl
        ⟨id, id, id, id⟩ (fun p kd m _ => hno p kd m)
        ⟨fun _ kd m h => absurd h (hno _ kd m), fun _ kd m h => absurd h (hno _ kd m),
         fun _ kd m h => absurd h (hno _ kd m), fun _ kd m h => absurd h (hno _ kd m),
         fun _ kd m h => absurd h (hno _ kd m), fun _ kd m h => absurd h (hno _ kd m)⟩
    have hoth' : ∀ b, b ∉ combineAgents →
        Function.update s.pc a (((L.program a).next pc s.mem).cursor) b = none := by
      intro b hb
      have hne : b ≠ a := fun e => hb (e ▸ ha)
      simpa [Function.update_of_ne hne] using hoth b hb
    simp only [combineAgents, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · apply Nonempty.intro; exact ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
        agentState_segment_self st_s1 atPC, agentState_update_ne (by decide) st_w0,
        agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
        agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0,
        agentState_update_ne (by decide) st_u1, hoth', hpend, hph, hcr1, hcr2, hcu1, hmem, hhist'⟩
    · apply Nonempty.intro; exact ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
        agentState_update_ne (by decide) st_s1, agentState_segment_self st_w0 atPC,
        agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
        agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0,
        agentState_update_ne (by decide) st_u1, hoth', hpend, hph, hcr1, hcr2, hcu1, hmem, hhist'⟩
    · apply Nonempty.intro; exact ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
        agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
        agentState_segment_self st_r1 atPC, agentState_update_ne (by decide) st_r2,
        agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0,
        agentState_update_ne (by decide) st_u1, hoth', hpend, hph, hcr1, hcr2, hcu1, hmem, hhist'⟩
    · apply Nonempty.intro; exact ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
        agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
        agentState_update_ne (by decide) st_r1, agentState_segment_self st_r2 atPC,
        agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0,
        agentState_update_ne (by decide) st_u1, hoth', hpend, hph, hcr1, hcr2, hcu1, hmem, hhist'⟩
    · apply Nonempty.intro; exact ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
        agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
        agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
        agentState_segment_self st_s0 atPC, agentState_update_ne (by decide) st_u0,
        agentState_update_ne (by decide) st_u1, hoth', hpend, hph, hcr1, hcr2, hcu1, hmem, hhist'⟩
    · apply Nonempty.intro; exact ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
        agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
        agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
        agentState_update_ne (by decide) st_s0, agentState_segment_self st_u0 atPC,
        agentState_update_ne (by decide) st_u1, hoth', hpend, hph, hcr1, hcr2, hcu1, hmem, hhist'⟩
    · apply Nonempty.intro; exact ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
        agentState_update_ne (by decide) st_s1, agentState_update_ne (by decide) st_w0,
        agentState_update_ne (by decide) st_r1, agentState_update_ne (by decide) st_r2,
        agentState_update_ne (by decide) st_s0, agentState_update_ne (by decide) st_u0,
        agentState_segment_self st_u1 atPC, hoth', hpend, hph, hcr1, hcr2, hcu1, hmem, hhist'⟩
  | deliver outstanding =>
    simp [hpend] at outstanding
  | @fire a h t k final values atPC _ hgroup =>
    have ha : a ∈ combineAgents := by
      by_contra hna; rw [hoth a hna] at atPC; cases atPC
    have inv0 : RepairedInvData s :=
      ⟨s1, w0, r1, r2, s0, u0, u1, cs1, cw0, cr1, cr2, cs0, cu0, cu1,
       st_s1, st_w0, st_r1, st_r2, st_s0, st_u0, st_u1, hoth, hpend, hph,
       hcr1, hcr2, hcu1, hmem, hhist⟩
    simp only [combineAgents, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact repairedInv_fire_sender1 inv0 atPC hgroup
    · exact repairedInv_fire_recvW0_0 inv0 atPC hgroup
    · exact repairedInv_fire_recvW1_0 inv0 atPC hgroup
    · exact repairedInv_fire_recvW2_0 inv0 atPC hgroup
    · exact repairedInv_fire_sender0 inv0 atPC hgroup
    · exact repairedInv_fire_recvW0_1 inv0 atPC hgroup
    · exact repairedInv_fire_recvW1_1 inv0 atPC hgroup

private theorem repairedInv_run {sched : Schedule} {f : Config PC}
    (hrun : Run L (L.initial initialCombineState) sched f) : RepairedInv f := by
  have aux : ∀ {s t : Config PC} {cs : Schedule},
      RepairedInv s → Run L s cs t → RepairedInv t := by
    intro s t cs hs hr
    induction hr with
    | nil => exact hs
    | cons mv _ ih => exact ih (repairedInv_step hs mv)
  exact aux repairedInv_initial hrun

/-! ## Section 5: Unconditional `DRF`, `¬ Fault`, `Safe`, `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix` -/

/-- Unconditional kernel-checked data-race freedom (`DRF`) for the full 7-agent, two-rank,
singleton-event K28 combine launch (`repairedVariant`). -/
theorem twoRankCombine_drf :
    DRF (twoRankCombineLaunch repairedVariant) initialCombineState := by
  intro sched f hrun hrace
  obtain ⟨inv⟩ := repairedInv_run hrun
  obtain ⟨i, j, x, y, p, kd1, kd2, m1, m2, hlt, hix, hjy, hx, hy, _, hnotAtom, hnotHB⟩ := hrace
  have htx := inv.hist.wellTyped i x hix p kd1 m1 hx
  have hty := inv.hist.wellTyped j y hjy p kd2 m2 hy
  rcases htx with ⟨hsys1, o1, rfl⟩ | ⟨hcta0_1, ho1, o1, rfl⟩ | ⟨hcta1_1, ho1, o1, rfl⟩ | ⟨hpl1, rfl⟩
  · -- `p` is a sys sync word
    rcases hty with ⟨_, o2, rfl⟩ | ⟨hcta0_2, _, _, _⟩ | ⟨hcta1_2, _, _, _⟩ | ⟨hpl2, _⟩
    · exact hnotAtom (by simp [Mode.AtomicFor, Scope.covers])
    · simp [isSysSyncAddr, isCta0SyncAddr, channelHead, channelTail, sharedTail, warpHead, warpRetired] at hsys1 hcta0_2
      rcases hsys1 with rfl | rfl | rfl | rfl <;> simp at hcta0_2
    · simp [isSysSyncAddr, isCta1SyncAddr, channelHead, channelTail, sharedTail, warpHead, warpRetired] at hsys1 hcta1_2
      rcases hsys1 with rfl | rfl | rfl | rfl <;> simp at hcta1_2
    · simp [isSysSyncAddr, isPlainAddr, channelHead, channelTail, channelSlot, recvOut] at hsys1 hpl2
      rcases hsys1 with rfl | rfl | rfl | rfl <;> simp at hpl2
  · -- `p` is a CTA-0 shared sync word
    rcases hty with ⟨hsys2, _, _⟩ | ⟨_, ho2, o2, rfl⟩ | ⟨hcta1_2, _, _, _⟩ | ⟨hpl2, _⟩
    · simp [isCta0SyncAddr, isSysSyncAddr, channelHead, channelTail, sharedTail, warpHead, warpRetired] at hcta0_1 hsys2
      rcases hcta0_1 with rfl | rfl | rfl <;> simp at hsys2
    · exact hnotAtom (by simp [Mode.AtomicFor, Scope.covers, ho1, ho2])
    · simp [isCta0SyncAddr, isCta1SyncAddr, sharedTail, warpHead, warpRetired, recvCta] at hcta0_1 hcta1_2
      rcases hcta0_1 with rfl | rfl | rfl <;> simp at hcta1_2
    · simp [isCta0SyncAddr, isPlainAddr, sharedTail, warpHead, warpRetired, channelSlot, recvOut] at hcta0_1 hpl2
      rcases hcta0_1 with rfl | rfl | rfl <;> simp at hpl2
  · -- `p` is a CTA-1 shared sync word
    rcases hty with ⟨hsys2, _, _⟩ | ⟨hcta0_2, _, _, _⟩ | ⟨_, ho2, o2, rfl⟩ | ⟨hpl2, _⟩
    · simp [isCta1SyncAddr, isSysSyncAddr, channelHead, channelTail, sharedTail, warpHead, warpRetired] at hcta1_1 hsys2
      rcases hcta1_1 with rfl | rfl | rfl <;> simp at hsys2
    · simp [isCta1SyncAddr, isCta0SyncAddr, sharedTail, warpHead, warpRetired, recvCta] at hcta1_1 hcta0_2
      rcases hcta1_1 with rfl | rfl | rfl <;> simp at hcta0_2
    · exact hnotAtom (by simp [Mode.AtomicFor, Scope.covers, ho1, ho2])
    · simp [isCta1SyncAddr, isPlainAddr, sharedTail, warpHead, warpRetired, channelSlot, recvOut] at hcta1_1 hpl2
      rcases hcta1_1 with rfl | rfl | rfl <;> simp at hpl2
  · -- `p` is one of the 6 plain addresses
    rcases hpl1 with rfl | rfl | rfl | rfl | rfl | rfl
    · exact hnotHB (simpleHB_to_hb (inv.hist.slot0_ord i j x y kd1 kd2 .plain m2 hlt hix hjy hx hy))
    · exact hnotHB (simpleHB_to_hb (inv.hist.slot1_ord i j x y kd1 kd2 .plain m2 hlt hix hjy hx hy))
    · have := inv.hist.out00_uniq i j x y kd1 kd2 .plain m2 hix hjy hx hy; omega
    · have := inv.hist.out01_uniq i j x y kd1 kd2 .plain m2 hix hjy hx hy; omega
    · have := inv.hist.out10_uniq i j x y kd1 kd2 .plain m2 hix hjy hx hy; omega
    · have := inv.hist.out11_uniq i j x y kd1 kd2 .plain m2 hix hjy hx hy; omega

private theorem no_initiate_of_run {sched : Schedule} {f : Config PC}
    (hrun : Run L (L.initial initialCombineState) sched f) :
    ∀ ae ∈ f.trace, ∀ tr, ae.2 ≠ .initiate tr := by
  have aux : ∀ {s t : Config PC} {cs : Schedule},
      (∀ a h tl k, s.pc a = some (.waiting h tl k) → tl = [] ∧ ∀ tr, h.event ≠ .initiate tr) →
      (∀ ae ∈ s.trace, ∀ tr, ae.2 ≠ .initiate tr) →
      s.pending = [] →
      Run L s cs t →
      (∀ ae ∈ t.trace, ∀ tr, ae.2 ≠ .initiate tr) := by
    intro s t cs hw htr hpend hr
    induction hr with
    | nil => exact htr
    | cons mv _ ih =>
      cases mv with
      | @segment a pc seg mem atPC _ _ _ _ =>
        apply ih
        · intro b h tl k hpc
          by_cases e : b = a
          · subst e
            simp only [Function.update_self, L, twoRankCombineLaunch, combineProgram] at hpc
            cases hg : (combineScript repairedVariant b)[pc.1]? with
            | none => simp [hg, Next.cursor] at hpc
            | some mk =>
              simp only [hg, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              have hmem : mk ∈ combineScript repairedVariant b := List.mem_of_getElem? hg
              refine ⟨rfl, fun tr hc => ?_⟩
              unfold combineScript at hmem
              split_ifs at hmem with h1 h2 h3 h4 h5 h6 h7
              · subst h1; simp [scriptSender1, repairedVariant] at hmem
                rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;> cases hc
              · subst h2; simp [scriptRecvW0_0, repairedVariant] at hmem
                rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> cases hc
              · subst h3; simp [scriptRecvW1_0, repairedVariant] at hmem
                rcases hmem with rfl | rfl | rfl | rfl | rfl <;> cases hc
              · subst h4; simp [scriptRecvW2_0, repairedVariant] at hmem
                rcases hmem with rfl | rfl | rfl | rfl | rfl <;> cases hc
              · subst h5; simp [scriptSender0, repairedVariant] at hmem
                rcases hmem with rfl | rfl | rfl <;> cases hc
              · subst h6; simp [scriptRecvW0_1, repairedVariant] at hmem
                rcases hmem with rfl | rfl | rfl | rfl <;> cases hc
              · subst h7; simp [scriptRecvW1_1, repairedVariant] at hmem
                rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;> cases hc
              · simp at hmem
          · exact hw b h tl k (by simpa [Function.update_of_ne e] using hpc)
        · intro ae hae tr
          simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
            Occurrence.event?, List.append_nil] at hae
          exact htr ae hae tr
        · exact hpend
      | @fire a h tl k _ _ atPC _ hgroup =>
        obtain ⟨rfl, hno⟩ := hw a h tl k atPC
        obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        apply ih
        · intro b h' tl' k' hpc
          by_cases e : b = a
          · subst e; simp at hpc
          · exact hw b h' tl' k' (by simpa [Function.update_of_ne e] using hpc)
        · intro ae hae tr
          simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
            Occurrence.event?, List.mem_append, List.mem_singleton] at hae
          rcases hae with hae | rfl
          · exact htr ae hae tr
          · exact hno tr
        · cases hfire <;> first | exact hpend | exact absurd rfl (hno _)
      | deliver outstanding => simp [hpend] at outstanding
  exact aux
    (fun a h tl k hpc => by simp [L, Launch.initial, twoRankCombineLaunch] at hpc)
    (fun _ hae => by simp [Launch.initial, Machine.trace] at hae)
    rfl hrun

private theorem no_inFlight_of_run {sched : Schedule} {f : Config PC}
    (hrun : Run L (L.initial initialCombineState) sched f) (p : Addr) :
    ¬ InFlight f.trace p := by
  rintro ⟨t, hpos, _⟩
  have hzero : f.trace.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    simpa using no_initiate_of_run hrun ae hae t
  simp [Transfer.pending, hzero] at hpos

private theorem script_accessible (a : Agent) (n : Nat) (hn : n < (combineScript repairedVariant a).length)
    (cap : Option MemCell) :
    (((combineScript repairedVariant a)[n]'hn) cap).actor.within a ∧
    (((combineScript repairedVariant a)[n]'hn) cap).event.AccessibleBy L.symm
      (((combineScript repairedVariant a)[n]'hn) cap).actor := by
  have hmem0 : (combineScript repairedVariant a)[n]'hn ∈ combineScript repairedVariant a := List.getElem_mem hn
  generalize (combineScript repairedVariant a)[n]'hn = mk at hmem0 ⊢
  unfold combineScript at hmem0
  split_ifs at hmem0 with h1 h2 h3 h4 h5 h6 h7
  · subst h1; simp [scriptSender1, repairedVariant] at hmem0
    rcases hmem0 with rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨by simp [Agent.within, sender1], fun kd p m hp => by
        simp [Event.accesses, channelHead, channelSlot, channelTail] at hp
        rcases hp with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, L, twoRankCombineLaunch, repairedVariant]⟩
  · subst h2; simp [scriptRecvW0_0, repairedVariant] at hmem0
    rcases hmem0 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨by simp [Agent.within, recvW0_0], fun kd p m hp => by
        simp [Event.accesses, channelHead, channelTail, sharedTail, warpHead, warpRetired] at hp
        rcases hp with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, Agent.within, Agent.cta?, recvW0_0, L, twoRankCombineLaunch, repairedVariant]⟩
  · subst h3; simp [scriptRecvW1_0, repairedVariant] at hmem0
    rcases hmem0 with rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨by simp [Agent.within, recvW1_0], fun kd p m hp => by
        simp [Event.accesses, sharedTail, channelSlot, recvOut, warpHead, warpRetired] at hp
        rcases hp with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, Agent.within, Agent.cta?, recvW1_0, L, twoRankCombineLaunch, repairedVariant]⟩
  · subst h4; simp [scriptRecvW2_0, repairedVariant] at hmem0
    rcases hmem0 with rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨by simp [Agent.within, recvW2_0], fun kd p m hp => by
        simp [Event.accesses, sharedTail, channelSlot, recvOut, warpHead, warpRetired] at hp
        rcases hp with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, Agent.within, Agent.cta?, recvW2_0, L, twoRankCombineLaunch, repairedVariant]⟩
  · subst h5; simp [scriptSender0, repairedVariant] at hmem0
    rcases hmem0 with rfl | rfl | rfl <;>
      exact ⟨by simp [Agent.within, sender0], fun kd p m hp => by
        simp [Event.accesses, channelHead, channelSlot, channelTail] at hp
        rcases hp with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, L, twoRankCombineLaunch, repairedVariant]⟩
  · subst h6; simp [scriptRecvW0_1, repairedVariant] at hmem0
    rcases hmem0 with rfl | rfl | rfl | rfl <;>
      exact ⟨by simp [Agent.within, recvW0_1], fun kd p m hp => by
        simp [Event.accesses, channelHead, channelTail, sharedTail, warpRetired] at hp
        rcases hp with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, Agent.within, Agent.cta?, recvW0_1, L, twoRankCombineLaunch, repairedVariant]⟩
  · subst h7; simp [scriptRecvW1_1, repairedVariant] at hmem0
    rcases hmem0 with rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨by simp [Agent.within, recvW1_1], fun kd p m hp => by
        simp [Event.accesses, sharedTail, channelSlot, recvOut, warpHead, warpRetired] at hp
        rcases hp with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, Agent.within, Agent.cta?, recvW1_1, L, twoRankCombineLaunch, repairedVariant]⟩
  · simp at hmem0

/-- Helper: any `.waiting` agent of `L` in a reachable state either has an enabled `step.fire`
or is cleanly blocked on a satisfied-type `.wait (.word p) .ge n m` (`BlockedGroup`). -/
private theorem waiting_fire_or_blocked {sched : Schedule} {f : Config PC}
    (hrun : Run L (L.initial initialCombineState) sched f)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (hat : f.pc a = some (.waiting h t k)) :
    (∃ next, step L f (.agent a) next) ∨
      ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup L a f.toMachine (h :: t)) := by
  obtain ⟨inv⟩ := repairedInv_run hrun
  have hnf := no_inFlight_of_run hrun
  have hpf : ¬ PendingFence f.toMachine h := by
    simp [PendingFence, inv.pending_nil]
  have check_em : ∀ (n : Nat) (hn : n < (combineScript repairedVariant a).length)
      (cap : Option MemCell) (heq : h = ((combineScript repairedVariant a)[n]'hn) cap) (ht : t = []),
      (∃ next, step L f (.agent a) next) ∨
        ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup L a f.toMachine (h :: t)) := by
    intro n hn cap heq ht
    subst heq ht
    obtain ⟨hown, hacc⟩ := script_accessible a n hn cap
    have hownAll : ∀ x ∈ [((combineScript repairedVariant a)[n]'hn) cap], x.actor.within a := by
      intro x hx; simp at hx; subst hx; exact hown
    have fire_step : ∀ {mem' v}, Fire L f.toMachine (((combineScript repairedVariant a)[n]'hn) cap)
        mem' f.pending v → ∃ next, step L f (.agent a) next := by
      intro mem' v hf
      exact ⟨_, step.fire hat hownAll (.cons hacc (fun _ p _ _ => hnf p) hpf hf (.nil _))⟩
    have wait_case : ∀ {p : Addr} {target m old},
        (((combineScript repairedVariant a)[n]'hn) cap).event = .wait (.word p) .ge target m →
        (((combineScript repairedVariant a)[n]'hn) cap).data = .noValue →
        f.mem.cell p = .of .nat old →
        (∃ next, step L f (.agent a) next) ∨
          ((∀ x ∈ [((combineScript repairedVariant a)[n]'hn) cap], x.actor.within a) ∧
           BlockedGroup L a f.toMachine [((combineScript repairedVariant a)[n]'hn) cap]) := by
      intro p target m old hev hdat hcell
      by_cases hge : old ≥ target
      · apply Or.inl
        refine fire_step (mem' := f.mem) (v := some (.of .nat old)) ?_
        cases hem : ((combineScript repairedVariant a)[n]'hn) cap with
        | mk act ev dat =>
          simp only [hem] at hev hdat
          subst hev hdat
          exact Fire.wait (l := L) (s := f.toMachine) _ (.word p) .ge target m old (by simp [Machine.count?, hcell]) hge
      · apply Or.inr
        refine ⟨hownAll, [], ((combineScript repairedVariant a)[n]'hn) cap, [], f.toMachine, [],
          rfl, .nil _, hacc, fun _ q _ _ => hnf q,
          Or.inr ⟨.word p, .ge, target, m, old, hdat, hev,
            by simp [Machine.count?, hcell], by simpa [Cmp.holds] using hge⟩⟩
    have hcase : ∀ p v m, ((combineScript repairedVariant a)[n]'hn) cap = ⟨a, .access .store p m, .store v⟩ →
        ∃ next, step L f (.agent a) next := by
      intro p v m heq
      refine fire_step (mem' := f.mem.putCell p v) (v := none) ?_; rw [heq]; exact Fire.store _ _ _ _
    have hload : ∀ p m, ((combineScript repairedVariant a)[n]'hn) cap = ⟨a, .access .load p m, .noValue⟩ →
        ∃ next, step L f (.agent a) next := by
      intro p m heq
      refine fire_step (mem' := f.mem) (v := some (f.mem.cell p)) ?_; rw [heq]; exact Fire.load _ _ _
    -- Case split over the 7 agents and their finite scripts
    have ha : a ∈ combineAgents := by
      by_contra hna; rw [inv.other_none a hna] at hat; cases hat
    simp only [combineAgents, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · have : n < 6 := hn; interval_cases n
      · exact wait_case rfl rfl inv.mem.head0
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact wait_case rfl rfl inv.mem.head0
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
    · have : n < 9 := hn; interval_cases n
      · exact wait_case rfl rfl inv.mem.tail0
      · exact Or.inl (hcase _ _ _ rfl)
      · exact wait_case rfl rfl inv.mem.wret0
      · exact wait_case rfl rfl inv.mem.whead0
      · exact Or.inl (hcase _ _ _ rfl)
      · exact wait_case rfl rfl inv.mem.tail0
      · exact Or.inl (hcase _ _ _ rfl)
      · exact wait_case rfl rfl inv.mem.wret0
      · exact Or.inl (hcase _ _ _ rfl)
    · have : n < 5 := hn; interval_cases n
      · exact wait_case rfl rfl inv.mem.stail0
      · exact Or.inl (hload _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
    · have : n < 5 := hn; interval_cases n
      · exact wait_case rfl rfl inv.mem.stail0
      · exact Or.inl (hload _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
    · have : n < 3 := hn; interval_cases n
      · exact wait_case rfl rfl inv.mem.head1
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
    · have : n < 4 := hn; interval_cases n
      · exact wait_case rfl rfl inv.mem.tail1
      · exact Or.inl (hcase _ _ _ rfl)
      · exact wait_case rfl rfl inv.mem.wret1
      · exact Or.inl (hcase _ _ _ rfl)
    · have : n < 6 := hn; interval_cases n
      · exact wait_case rfl rfl inv.mem.stail1
      · exact Or.inl (hload _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
      · exact Or.inl (hcase _ _ _ rfl)
  have ha : a ∈ combineAgents := by
    by_contra hna; rw [inv.other_none a hna] at hat; cases hat
  simp only [combineAgents, List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · obtain ⟨hn, heq, ht, _⟩ := agentState_fire_self inv.st_s1 hat
    exact check_em inv.s1 hn inv.cs1 heq ht
  · obtain ⟨hn, heq, ht, _⟩ := agentState_fire_self inv.st_w0 hat
    exact check_em inv.w0 hn inv.cw0 heq ht
  · obtain ⟨hn, heq, ht, _⟩ := agentState_fire_self inv.st_r1 hat
    exact check_em inv.r1 hn inv.cr1 heq ht
  · obtain ⟨hn, heq, ht, _⟩ := agentState_fire_self inv.st_r2 hat
    exact check_em inv.r2 hn inv.cr2 heq ht
  · obtain ⟨hn, heq, ht, _⟩ := agentState_fire_self inv.st_s0 hat
    exact check_em inv.s0 hn inv.cs0 heq ht
  · obtain ⟨hn, heq, ht, _⟩ := agentState_fire_self inv.st_u0 hat
    exact check_em inv.u0 hn inv.cu0 heq ht
  · obtain ⟨hn, heq, ht, _⟩ := agentState_fire_self inv.st_u1 hat
    exact check_em inv.u1 hn inv.cu1 heq ht

/-- Unconditional kernel-checked fault freedom (`¬ Fault`) for every reachable configuration of
`twoRankCombineLaunch repairedVariant`. -/
theorem twoRankCombine_noFault :
    ∀ sched final,
      Run (twoRankCombineLaunch repairedVariant)
        ((twoRankCombineLaunch repairedVariant).initial initialCombineState) sched final →
      ¬ Fault (twoRankCombineLaunch repairedVariant) final := by
  intro sched f hrun hfault
  obtain ⟨inv⟩ := repairedInv_run hrun
  rcases hfault with ⟨a, cursor, hat, hnostep, hbody⟩ | ⟨o, ho, _⟩
  · cases cursor with
    | ready pc =>
      exact hnostep ⟨_, step.segment hat rfl rfl (fun _ hp => by simp [twoRankCombineLaunch, combineProgram] at hp) rfl⟩
    | waiting h t k =>
      rcases waiting_fire_or_blocked hrun hat with hstep | hblk
      · exact hnostep hstep
      · exact hbody hblk
  · simp [inv.pending_nil] at ho

/-- Unconditional kernel-checked `Safe` judgment (`SoundLaunch ∧ DRF ∧ ¬ Fault`) on the full
7-agent two-rank combine launch. -/
theorem twoRankCombine_safe :
    Safe (twoRankCombineLaunch repairedVariant) initialCombineState :=
  ⟨combineSoundLaunch repairedVariant, twoRankCombine_drf, twoRankCombine_noFault⟩

/-- Unconditional kernel-checked all-runs correctness theorem (ZERO `#guard` hypotheses): every
reachable `Complete` run of `twoRankCombineLaunch repairedVariant` observes `expectedCombineObs`
and satisfies `combineOfState final.mem = moeCombine twoRankOrder twoRankBack` (connecting the S4
final state directly to signed `VeriTile.Dist.moeCombine_of_moeDispatch`). -/
theorem twoRankCombine_all_complete_runs_unconditional
    {sched : Schedule} {final : Config PC}
    (hrun : Run (twoRankCombineLaunch repairedVariant)
      ((twoRankCombineLaunch repairedVariant).initial initialCombineState) sched final)
    (hfin : Complete final) :
    observe combineObs final = expectedCombineObs ∧
    combineOfState final.mem = moeCombine twoRankOrder twoRankBack := by
  obtain ⟨inv⟩ := repairedInv_run hrun
  have hs1 : inv.s1 = 6 := by
    rcases inv.st_s1.2 with h | ⟨_, h⟩ | ⟨hn, _⟩
    · rw [hfin.1 sender1] at h; cases h
    · rw [hfin.1 sender1] at h; cases h
    · exact hn
  have hw0 : inv.w0 = 9 := by
    rcases inv.st_w0.2 with h | ⟨_, h⟩ | ⟨hn, _⟩
    · rw [hfin.1 recvW0_0] at h; cases h
    · rw [hfin.1 recvW0_0] at h; cases h
    · exact hn
  have hr1 : inv.r1 = 5 := by
    rcases inv.st_r1.2 with h | ⟨_, h⟩ | ⟨hn, _⟩
    · rw [hfin.1 recvW1_0] at h; cases h
    · rw [hfin.1 recvW1_0] at h; cases h
    · exact hn
  have hr2 : inv.r2 = 5 := by
    rcases inv.st_r2.2 with h | ⟨_, h⟩ | ⟨hn, _⟩
    · rw [hfin.1 recvW2_0] at h; cases h
    · rw [hfin.1 recvW2_0] at h; cases h
    · exact hn
  have hs0 : inv.s0 = 3 := by
    rcases inv.st_s0.2 with h | ⟨_, h⟩ | ⟨hn, _⟩
    · rw [hfin.1 sender0] at h; cases h
    · rw [hfin.1 sender0] at h; cases h
    · exact hn
  have hu0 : inv.u0 = 4 := by
    rcases inv.st_u0.2 with h | ⟨_, h⟩ | ⟨hn, _⟩
    · rw [hfin.1 recvW0_1] at h; cases h
    · rw [hfin.1 recvW0_1] at h; cases h
    · exact hn
  have hu1 : inv.u1 = 6 := by
    rcases inv.st_u1.2 with h | ⟨_, h⟩ | ⟨hn, _⟩
    · rw [hfin.1 recvW1_1] at h; cases h
    · rw [hfin.1 recvW1_1] at h; cases h
    · exact hn
  have hobs : observe combineObs final = expectedCombineObs := by
    simp only [observe, combineObs, expectedCombineObs, List.map]
    rw [inv.mem.out00, inv.mem.out01, inv.mem.out10, inv.mem.out11,
        inv.mem.head0, inv.mem.tail0, inv.mem.head1, inv.mem.tail1]
    simp [hs1, hw0, hr1, hr2, hs0, hu0, hu1]
  exact ⟨hobs, expectedCombineObs_implies_moeCombine final hobs⟩

/-- Unconditional kernel-checked `ImplementsAll` judgment against `expectedCombineObs` and
`combineOfState f.mem = moeCombine twoRankOrder twoRankBack`. -/
theorem twoRankCombine_implementsAll :
    ImplementsAll (twoRankCombineLaunch repairedVariant) initialCombineState
      (fun f => observe combineObs f = expectedCombineObs ∧
        combineOfState f.mem = moeCombine twoRankOrder twoRankBack) :=
  ⟨twoRankCombine_safe, fun _ _ hrun hfin =>
    twoRankCombine_all_complete_runs_unconditional hrun hfin⟩

/-- Unconditional kernel-checked `Completes` judgment (completing, race-free execution). -/
theorem twoRankCombine_completes :
    Completes (twoRankCombineLaunch repairedVariant) initialCombineState := by
  obtain ⟨cs, f, hrun, hfin, _, _⟩ := twoRankCombine_completes_witness
  exact ⟨cs, f, hrun, hfin, twoRankCombine_drf cs f hrun⟩

/-! ## Section 6: Unconditional `CanCompleteFromEveryPrefix` -/

private def cursorRem (a : Agent) (c : Option (Cursor PC)) : Nat :=
  match c with
  | none => 0
  | some (.ready pc) => 2 * ((combineScript repairedVariant a).length - pc.1) + 1
  | some (.waiting _ _ k) => 2 * ((combineScript repairedVariant a).length - ((k [none]).1 - 1))

private def totalRem (f : Config PC) : Nat :=
  combineAgents.foldl (fun acc a => acc + cursorRem a (f.pc a)) 0

private theorem cursorRem_of_agentState {a : Agent} {f : Config PC} {n : Nat} {cap : Option MemCell}
    (_hs : AgentState a f n cap) :
    (f.pc a = some (.ready (n, cap)) → cursorRem a (f.pc a) = 2 * ((combineScript repairedVariant a).length - n) + 1) ∧
    (∀ (hn : n < (combineScript repairedVariant a).length),
      f.pc a = some (.waiting (((combineScript repairedVariant a)[n]'hn) cap) []
        fun vs => (n + 1, match vs with | [some x] => some x | _ => cap)) →
      cursorRem a (f.pc a) = 2 * ((combineScript repairedVariant a).length - n)) ∧
    (f.pc a = none → cursorRem a (f.pc a) = 0) :=
  ⟨fun h => by simp [cursorRem, h], fun _ h => by simp [cursorRem, h], fun h => by simp [cursorRem, h]⟩

private theorem totalRem_step_lt {f f' : Config PC} {a : Agent}
    (hstep : step L f (.agent a) f') (inv' : RepairedInv f) :
    totalRem f' < totalRem f := by
  obtain ⟨inv⟩ := inv'
  have hdec : ∀ (b : Agent) (n : Nat) (cap : Option MemCell),
      AgentState b f n cap →
      b = a →
      cursorRem b (f'.pc b) < cursorRem b (f.pc b) := by
    intro b n cap hst heq
    subst heq
    cases hstep with
    | @segment _ pc _ _ atPC _ _ _ _ =>
      have heq' : pc = (n, cap) := by
        rcases hst.2 with h | ⟨_, h⟩ | ⟨_, h⟩
        · rw [atPC] at h; cases h; rfl
        · rw [atPC] at h; cases h
        · rw [atPC] at h; cases h
      subst heq'
      have h1 : cursorRem b (f.pc b) = 2 * ((combineScript repairedVariant b).length - n) + 1 :=
        (cursorRem_of_agentState hst).1 atPC
      rw [h1]
      by_cases hlt : n < (combineScript repairedVariant b).length
      · simp [cursorRem, L, twoRankCombineLaunch, combineProgram, List.getElem?_eq_getElem hlt, Next.cursor]
      · have hge : (combineScript repairedVariant b).length ≤ n := Nat.le_of_not_lt hlt
        simp [cursorRem, L, twoRankCombineLaunch, combineProgram, List.getElem?_eq_none hge, Next.cursor]
    | @fire _ h t k final values atPC _ hgroup =>
      obtain ⟨hn, _, rfl, _⟩ := agentState_fire_self hst atPC
      obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
      rcases hst.2 with h0 | ⟨hn', h0⟩ | ⟨_, h0⟩
      · rw [atPC] at h0; cases h0
      · rw [atPC] at h0; simp only [Option.some.injEq, Cursor.waiting.injEq] at h0
        obtain ⟨_, _, rfl⟩ := h0
        simp only [cursorRem, atPC, Function.update_self, Nat.add_sub_cancel]
        omega
      · rw [atPC] at h0; cases h0
  have hother : ∀ b, b ≠ a → f'.pc b = f.pc b := by
    intro b hne
    cases hstep with
    | segment => simp [Function.update_of_ne hne]
    | fire => simp [Function.update_of_ne hne]
  have ha : a ∈ combineAgents := by
    cases hstep with
    | segment atPC => by_contra hna; rw [inv.other_none a hna] at atPC; cases atPC
    | fire atPC => by_contra hna; rw [inv.other_none a hna] at atPC; cases atPC
  simp only [totalRem, combineAgents, List.foldl]
  simp only [combineAgents, List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · have := hdec sender1 inv.s1 inv.cs1 inv.st_s1 rfl
    simp only [hother recvW0_0 (by decide), hother recvW1_0 (by decide), hother recvW2_0 (by decide),
      hother sender0 (by decide), hother recvW0_1 (by decide), hother recvW1_1 (by decide)]; omega
  · have := hdec recvW0_0 inv.w0 inv.cw0 inv.st_w0 rfl
    simp only [hother sender1 (by decide), hother recvW1_0 (by decide), hother recvW2_0 (by decide),
      hother sender0 (by decide), hother recvW0_1 (by decide), hother recvW1_1 (by decide)]; omega
  · have := hdec recvW1_0 inv.r1 inv.cr1 inv.st_r1 rfl
    simp only [hother sender1 (by decide), hother recvW0_0 (by decide), hother recvW2_0 (by decide),
      hother sender0 (by decide), hother recvW0_1 (by decide), hother recvW1_1 (by decide)]; omega
  · have := hdec recvW2_0 inv.r2 inv.cr2 inv.st_r2 rfl
    simp only [hother sender1 (by decide), hother recvW0_0 (by decide), hother recvW1_0 (by decide),
      hother sender0 (by decide), hother recvW0_1 (by decide), hother recvW1_1 (by decide)]; omega
  · have := hdec sender0 inv.s0 inv.cs0 inv.st_s0 rfl
    simp only [hother sender1 (by decide), hother recvW0_0 (by decide), hother recvW1_0 (by decide),
      hother recvW2_0 (by decide), hother recvW0_1 (by decide), hother recvW1_1 (by decide)]; omega
  · have := hdec recvW0_1 inv.u0 inv.cu0 inv.st_u0 rfl
    simp only [hother sender1 (by decide), hother recvW0_0 (by decide), hother recvW1_0 (by decide),
      hother recvW2_0 (by decide), hother sender0 (by decide), hother recvW1_1 (by decide)]; omega
  · have := hdec recvW1_1 inv.u1 inv.cu1 inv.st_u1 rfl
    simp only [hother sender1 (by decide), hother recvW0_0 (by decide), hother recvW1_0 (by decide),
      hother recvW2_0 (by decide), hother sender0 (by decide), hother recvW0_1 (by decide)]; omega

/-- Every reachable non-complete configuration of `L` has an enabled agent step. -/
private theorem progress_of_run {sched : Schedule} {f : Config PC}
    (hrun : Run L (L.initial initialCombineState) sched f) (hnot : ¬ Complete f) :
    ∃ a f', step L f (.agent a) f' := by
  obtain ⟨inv⟩ := repairedInv_run hrun
  have hnf := no_inFlight_of_run hrun
  have segStep : ∀ a pc, f.pc a = some (.ready pc) → ∃ a' f', step L f (.agent a') f' :=
    fun a pc hat => ⟨a, _, step.segment hat rfl rfl (fun _ hp => by simp [L, twoRankCombineLaunch, combineProgram] at hp) rfl⟩
  have fireWait : ∀ (a : Agent) (n : Nat) (hn : n < (combineScript repairedVariant a).length)
      (cap : Option MemCell) (hat : f.pc a = some (.waiting (((combineScript repairedVariant a)[n]'hn) cap) []
        fun vs => (n + 1, match vs with | [some x] => some x | _ => cap)))
      (p : Addr) (target : Nat) (m : Mode) (old : Nat),
      (((combineScript repairedVariant a)[n]'hn) cap) = ⟨a, .wait (.word p) .ge target m, .noValue⟩ →
      f.mem.cell p = .of .nat old → old ≥ target →
      ∃ a' f', step L f (.agent a') f' := by
    intro a n hn cap hat p target m old heq hcell hge
    obtain ⟨hown, hacc⟩ := script_accessible a n hn cap
    have hfire : Fire L f.toMachine (((combineScript repairedVariant a)[n]'hn) cap) f.mem f.pending (some (.of .nat old)) := by
      rw [heq]; exact Fire.wait (l := L) (s := f.toMachine) _ (.word p) .ge target m old (by simp [Machine.count?, hcell]) hge
    exact ⟨a, _, step.fire hat (by intro x hx; simp at hx; subst hx; exact hown)
      (.cons hacc (fun _ q _ _ => hnf q) (by simp [PendingFence, inv.pending_nil]) hfire (.nil _))⟩
  have fireStore : ∀ (a : Agent) (n : Nat) (hn : n < (combineScript repairedVariant a).length)
      (cap : Option MemCell) (hat : f.pc a = some (.waiting (((combineScript repairedVariant a)[n]'hn) cap) []
        fun vs => (n + 1, match vs with | [some x] => some x | _ => cap)))
      (p : Addr) (m : Mode) (v : MemCell),
      (((combineScript repairedVariant a)[n]'hn) cap) = ⟨a, .access .store p m, .store v⟩ →
      ∃ a' f', step L f (.agent a') f' := by
    intro a n hn cap hat p m v heq
    obtain ⟨hown, hacc⟩ := script_accessible a n hn cap
    have hfire : Fire L f.toMachine (((combineScript repairedVariant a)[n]'hn) cap) (f.mem.putCell p v) f.pending none := by
      rw [heq]; exact Fire.store _ _ _ _
    exact ⟨a, _, step.fire hat (by intro x hx; simp at hx; subst hx; exact hown)
      (.cons hacc (fun _ q _ _ => hnf q) (by simp [PendingFence, inv.pending_nil]) hfire (.nil _))⟩
  have fireLoad : ∀ (a : Agent) (n : Nat) (hn : n < (combineScript repairedVariant a).length)
      (cap : Option MemCell) (hat : f.pc a = some (.waiting (((combineScript repairedVariant a)[n]'hn) cap) []
        fun vs => (n + 1, match vs with | [some x] => some x | _ => cap)))
      (p : Addr) (m : Mode),
      (((combineScript repairedVariant a)[n]'hn) cap) = ⟨a, .access .load p m, .noValue⟩ →
      ∃ a' f', step L f (.agent a') f' := by
    intro a n hn cap hat p m heq
    obtain ⟨hown, hacc⟩ := script_accessible a n hn cap
    have hfire : Fire L f.toMachine (((combineScript repairedVariant a)[n]'hn) cap) f.mem f.pending (some (f.mem.cell p)) := by
      rw [heq]; exact Fire.load _ _ _
    exact ⟨a, _, step.fire hat (by intro x hx; simp at hx; subst hx; exact hown)
      (.cons hacc (fun _ q _ _ => hnf q) (by simp [PendingFence, inv.pending_nil]) hfire (.nil _))⟩
  -- First discharge any agent currently in `.ready` (linear 7-step check, no exponential branching)
  have mkWait : ∀ {a : Agent} {n : Nat} {cap : Option MemCell},
      AgentState a f n cap →
      (∀ pc', f.pc a ≠ some (.ready pc')) →
      (hn : n < (combineScript repairedVariant a).length) →
      f.pc a = some (.waiting (((combineScript repairedVariant a)[n]'hn) cap) []
        fun vs => (n + 1, match vs with | [some x] => some x | _ => cap)) := by
    intro a n cap hst hnr hn
    rcases hst.2 with hr | ⟨_, hw⟩ | ⟨heq, _⟩
    · exact absurd hr (hnr _)
    · exact hw
    · omega
  have mkNone : ∀ {a : Agent} {n : Nat} {cap : Option MemCell},
      AgentState a f n cap →
      (∀ pc', f.pc a ≠ some (.ready pc')) →
      n = (combineScript repairedVariant a).length →
      f.pc a = none := by
    intro a n cap hst hnr heq
    rcases hst.2 with hr | ⟨hlt, _⟩ | ⟨_, hn⟩
    · exact absurd hr (hnr _)
    · omega
    · exact hn
  by_cases hr_s1 : ∃ pc', f.pc sender1 = some (.ready pc')
  · exact segStep _ _ hr_s1.choose_spec
  by_cases hr_w0 : ∃ pc', f.pc recvW0_0 = some (.ready pc')
  · exact segStep _ _ hr_w0.choose_spec
  by_cases hr_r1 : ∃ pc', f.pc recvW1_0 = some (.ready pc')
  · exact segStep _ _ hr_r1.choose_spec
  by_cases hr_r2 : ∃ pc', f.pc recvW2_0 = some (.ready pc')
  · exact segStep _ _ hr_r2.choose_spec
  by_cases hr_s0 : ∃ pc', f.pc sender0 = some (.ready pc')
  · exact segStep _ _ hr_s0.choose_spec
  by_cases hr_u0 : ∃ pc', f.pc recvW0_1 = some (.ready pc')
  · exact segStep _ _ hr_u0.choose_spec
  by_cases hr_u1 : ∃ pc', f.pc recvW1_1 = some (.ready pc')
  · exact segStep _ _ hr_u1.choose_spec
  have hnr_s1 : ∀ pc', f.pc sender1 ≠ some (.ready pc') := fun pc' h => hr_s1 ⟨pc', h⟩
  have hnr_w0 : ∀ pc', f.pc recvW0_0 ≠ some (.ready pc') := fun pc' h => hr_w0 ⟨pc', h⟩
  have hnr_r1 : ∀ pc', f.pc recvW1_0 ≠ some (.ready pc') := fun pc' h => hr_r1 ⟨pc', h⟩
  have hnr_r2 : ∀ pc', f.pc recvW2_0 ≠ some (.ready pc') := fun pc' h => hr_r2 ⟨pc', h⟩
  have hnr_s0 : ∀ pc', f.pc sender0 ≠ some (.ready pc') := fun pc' h => hr_s0 ⟨pc', h⟩
  have hnr_u0 : ∀ pc', f.pc recvW0_1 ≠ some (.ready pc') := fun pc' h => hr_u0 ⟨pc', h⟩
  have hnr_u1 : ∀ pc', f.pc recvW1_1 ≠ some (.ready pc') := fun pc' h => hr_u1 ⟨pc', h⟩
  -- Exact script lengths
  have hL_s1 : (combineScript repairedVariant sender1).length = 6 := rfl
  have hL_w0 : (combineScript repairedVariant recvW0_0).length = 9 := rfl
  have hL_r1 : (combineScript repairedVariant recvW1_0).length = 5 := rfl
  have hL_r2 : (combineScript repairedVariant recvW2_0).length = 5 := rfl
  have hL_s0 : (combineScript repairedVariant sender0).length = 3 := rfl
  have hL_u0 : (combineScript repairedVariant recvW0_1).length = 4 := rfl
  have hL_u1 : (combineScript repairedVariant recvW1_1).length = 6 := rfl
  -- Advance the earliest unfinished topological stage!
  by_cases h1 : inv.s1 < 3
  · have hlt : inv.s1 < (combineScript repairedVariant sender1).length := by omega
    have hw := mkWait inv.st_s1 hnr_s1 hlt
    have : inv.s1 < 3 := h1; interval_cases hs1 : inv.s1
    · exact fireWait sender1 0 hlt inv.cs1 hw (channelHead 0) 0 _ _ rfl inv.mem.head0 (Nat.zero_le _)
    · exact fireStore sender1 1 hlt inv.cs1 hw _ _ _ rfl
    · exact fireStore sender1 2 hlt inv.cs1 hw _ _ _ rfl
  by_cases h2 : inv.w0 < 2
  · have hlt : inv.w0 < (combineScript repairedVariant recvW0_0).length := by omega
    have hw := mkWait inv.st_w0 hnr_w0 hlt
    have : inv.w0 < 2 := h2; interval_cases hw0 : inv.w0
    · exact fireWait recvW0_0 0 hlt inv.cw0 hw (channelTail 0) 1 _ _ rfl inv.mem.tail0 (by split_ifs <;> omega)
    · exact fireStore recvW0_0 1 hlt inv.cw0 hw _ _ _ rfl
  by_cases h3 : inv.r1 < 5
  · have hlt : inv.r1 < (combineScript repairedVariant recvW1_0).length := by omega
    have hw := mkWait inv.st_r1 hnr_r1 hlt
    have : inv.r1 < 5 := h3; interval_cases hr1 : inv.r1
    · exact fireWait recvW1_0 0 hlt inv.cr1 hw (sharedTail 0) 1 _ _ rfl inv.mem.stail0 (by split_ifs <;> omega)
    · exact fireLoad recvW1_0 1 hlt inv.cr1 hw _ _ rfl
    · exact fireStore recvW1_0 2 hlt inv.cr1 hw _ _ _ rfl
    · exact fireStore recvW1_0 3 hlt inv.cr1 hw _ _ _ rfl
    · exact fireStore recvW1_0 4 hlt inv.cr1 hw _ _ _ rfl
  by_cases h4 : inv.w0 < 5
  · have hlt : inv.w0 < (combineScript repairedVariant recvW0_0).length := by omega
    have hw := mkWait inv.st_w0 hnr_w0 hlt
    have : inv.w0 < 5 := h4; interval_cases hw0 : inv.w0
    · exact fireWait recvW0_0 2 hlt inv.cw0 hw (warpRetired 0) 1 _ _ rfl inv.mem.wret0 (by split_ifs <;> omega)
    · exact fireWait recvW0_0 3 hlt inv.cw0 hw (warpHead 0) 1 _ _ rfl inv.mem.whead0 (by split_ifs <;> omega)
    · exact fireStore recvW0_0 4 hlt inv.cw0 hw _ _ _ rfl
  by_cases h5 : inv.s1 < 6
  · have hlt : inv.s1 < (combineScript repairedVariant sender1).length := by omega
    have hw := mkWait inv.st_s1 hnr_s1 hlt
    have : inv.s1 < 6 := h5; interval_cases hs1 : inv.s1
    · exact fireWait sender1 3 hlt inv.cs1 hw (channelHead 0) 1 _ _ rfl inv.mem.head0 (by split_ifs <;> omega)
    · exact fireStore sender1 4 hlt inv.cs1 hw _ _ _ rfl
    · exact fireStore sender1 5 hlt inv.cs1 hw _ _ _ rfl
  by_cases h6 : inv.w0 < 7
  · have hlt : inv.w0 < (combineScript repairedVariant recvW0_0).length := by omega
    have hw := mkWait inv.st_w0 hnr_w0 hlt
    have : inv.w0 < 7 := h6; interval_cases hw0 : inv.w0
    · exact fireWait recvW0_0 5 hlt inv.cw0 hw (channelTail 0) 2 _ _ rfl inv.mem.tail0 (by split_ifs <;> omega)
    · exact fireStore recvW0_0 6 hlt inv.cw0 hw _ _ _ rfl
  by_cases h7 : inv.r2 < 5
  · have hlt : inv.r2 < (combineScript repairedVariant recvW2_0).length := by omega
    have hw := mkWait inv.st_r2 hnr_r2 hlt
    have : inv.r2 < 5 := h7; interval_cases hr2 : inv.r2
    · exact fireWait recvW2_0 0 hlt inv.cr2 hw (sharedTail 0) 2 _ _ rfl inv.mem.stail0 (by split_ifs <;> omega)
    · exact fireLoad recvW2_0 1 hlt inv.cr2 hw _ _ rfl
    · exact fireStore recvW2_0 2 hlt inv.cr2 hw _ _ _ rfl
    · exact fireStore recvW2_0 3 hlt inv.cr2 hw _ _ _ rfl
    · exact fireStore recvW2_0 4 hlt inv.cr2 hw _ _ _ rfl
  by_cases h8 : inv.w0 < 9
  · have hlt : inv.w0 < (combineScript repairedVariant recvW0_0).length := by omega
    have hw := mkWait inv.st_w0 hnr_w0 hlt
    have : inv.w0 < 9 := h8; interval_cases hw0 : inv.w0
    · exact fireWait recvW0_0 7 hlt inv.cw0 hw (warpRetired 0) 2 _ _ rfl inv.mem.wret0 (by split_ifs <;> omega)
    · exact fireStore recvW0_0 8 hlt inv.cw0 hw _ _ _ rfl
  by_cases h9 : inv.s0 < 3
  · have hlt : inv.s0 < (combineScript repairedVariant sender0).length := by omega
    have hw := mkWait inv.st_s0 hnr_s0 hlt
    have : inv.s0 < 3 := h9; interval_cases hs0 : inv.s0
    · exact fireWait sender0 0 hlt inv.cs0 hw (channelHead 1) 0 _ _ rfl inv.mem.head1 (Nat.zero_le _)
    · exact fireStore sender0 1 hlt inv.cs0 hw _ _ _ rfl
    · exact fireStore sender0 2 hlt inv.cs0 hw _ _ _ rfl
  by_cases h10 : inv.u0 < 2
  · have hlt : inv.u0 < (combineScript repairedVariant recvW0_1).length := by omega
    have hw := mkWait inv.st_u0 hnr_u0 hlt
    have : inv.u0 < 2 := h10; interval_cases hu0 : inv.u0
    · exact fireWait recvW0_1 0 hlt inv.cu0 hw (channelTail 1) 1 _ _ rfl inv.mem.tail1 (by split_ifs <;> omega)
    · exact fireStore recvW0_1 1 hlt inv.cu0 hw _ _ _ rfl
  by_cases h11 : inv.u1 < 6
  · have hlt : inv.u1 < (combineScript repairedVariant recvW1_1).length := by omega
    have hw := mkWait inv.st_u1 hnr_u1 hlt
    have : inv.u1 < 6 := h11; interval_cases hu1 : inv.u1
    · exact fireWait recvW1_1 0 hlt inv.cu1 hw (sharedTail 1) 1 _ _ rfl inv.mem.stail1 (by split_ifs <;> omega)
    · exact fireLoad recvW1_1 1 hlt inv.cu1 hw _ _ rfl
    · exact fireStore recvW1_1 2 hlt inv.cu1 hw _ _ _ rfl
    · exact fireStore recvW1_1 3 hlt inv.cu1 hw _ _ _ rfl
    · exact fireStore recvW1_1 4 hlt inv.cu1 hw _ _ _ rfl
    · exact fireStore recvW1_1 5 hlt inv.cu1 hw _ _ _ rfl
  by_cases h12 : inv.u0 < 4
  · have hlt : inv.u0 < (combineScript repairedVariant recvW0_1).length := by omega
    have hw := mkWait inv.st_u0 hnr_u0 hlt
    have : inv.u0 < 4 := h12; interval_cases hu0 : inv.u0
    · exact fireWait recvW0_1 2 hlt inv.cu0 hw (warpRetired 1) 1 _ _ rfl inv.mem.wret1 (by split_ifs <;> omega)
    · exact fireStore recvW0_1 3 hlt inv.cu0 hw _ _ _ rfl
  -- All 7 agents have reached script length and are not `.ready` -> `Complete f`!
  exfalso
  apply hnot
  have hlen_s1 := inv.st_s1.1
  have hlen_w0 := inv.st_w0.1
  have hlen_r1 := inv.st_r1.1
  have hlen_r2 := inv.st_r2.1
  have hlen_s0 := inv.st_s0.1
  have hlen_u0 := inv.st_u0.1
  have hlen_u1 := inv.st_u1.1
  refine ⟨fun a => ?_, by simp [inv.pending_nil]⟩
  by_cases ha : a ∈ combineAgents
  · simp only [combineAgents, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact mkNone inv.st_s1 hnr_s1 (by omega)
    · exact mkNone inv.st_w0 hnr_w0 (by omega)
    · exact mkNone inv.st_r1 hnr_r1 (by omega)
    · exact mkNone inv.st_r2 hnr_r2 (by omega)
    · exact mkNone inv.st_s0 hnr_s0 (by omega)
    · exact mkNone inv.st_u0 hnr_u0 (by omega)
    · exact mkNone inv.st_u1 hnr_u1 (by omega)
  · exact inv.other_none a ha

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {xs ys : Schedule}
    (h1 : Run l s xs t) (h2 : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction h1 with
  | nil => exact h2
  | cons mv _ ih => exact .cons mv (ih h2)

/-- Unconditional kernel-checked `CanCompleteFromEveryPrefix`: every reachable finite prefix of
`twoRankCombineLaunch repairedVariant` admits a finite continuation to completion. -/
theorem twoRankCombine_canCompleteFromEveryPrefix :
    CanCompleteFromEveryPrefix (twoRankCombineLaunch repairedVariant) initialCombineState := by
  have aux : ∀ (n : Nat) (sched : Schedule) (f : Config PC),
      Run L (L.initial initialCombineState) sched f →
      totalRem f ≤ n →
      ∃ rest g, Run L f rest g ∧ Complete g := by
    intro n
    induction n with
    | zero =>
      intro sched f hrun hle
      by_cases hc : Complete f
      · exact ⟨[], f, .nil _, hc⟩
      · obtain ⟨a, f', mv⟩ := progress_of_run hrun hc
        have hlt := totalRem_step_lt mv (repairedInv_run hrun)
        omega
    | succ k ih =>
      intro sched f hrun hle
      by_cases hc : Complete f
      · exact ⟨[], f, .nil _, hc⟩
      · obtain ⟨a, f', mv⟩ := progress_of_run hrun hc
        have hlt := totalRem_step_lt mv (repairedInv_run hrun)
        have hrun' : Run L (L.initial initialCombineState) (sched ++ [.agent a]) f' :=
          run_append hrun (.cons mv (.nil _))
        obtain ⟨rest, g, hrest, hfin⟩ := ih (sched ++ [.agent a]) f' hrun' (by omega)
        exact ⟨.agent a :: rest, g, .cons mv hrest, hfin⟩
  intro sched f hrun
  exact aux (totalRem f) sched f hrun (Nat.le_refl _)

end VeriTile.Bench.TileScaleDeepEPV1Combine.Proofs
